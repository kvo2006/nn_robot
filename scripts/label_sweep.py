"""T3: k_sl / k_tp / H sweep on train+val only (test never consulted).

PROJECT_PLAN_V2 §3: k_sl in [1.5,2.5], k_tp in [1.5,3.0], H in [1,5]; target
event rate 8-15% on daily candidates, ``b = k_tp/k_sl >= 1.7`` after costs
(linear branch by default). Parameters are chosen by EV, coverage and
year-stability -- never by test: :func:`long` / :func:`long2` mask test out.

Reads the front calendar + daily lake, re-labels every combo, evaluates on
train+val and writes:

    reports/label-sweep-<run>.json   (grid results + best + rule)
    reports/label-sweep-<run>.md
    data/processed/labels_v2/<run>/sweep/run.json

Usage:
    .\\scripts\\run.ps1 scripts\\label_sweep.py --run-id RUN-... \
        --front data/reference/front_v2/RUN-.../front_calendar.parquet \
        --daily-dir data/raw/moex_iss/RUN-.../daily
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from nn_robot.backtest.costs import CostModel, CostsConfig
from nn_robot.data.front_v2 import load_daily_lake
from nn_robot.data.ingest import make_run_id
from nn_robot.data.labels_v2 import (
    LabelsV2Config,
    SweepConfig,
    label_daily_contract,
    run_sweep,
)
from nn_robot.data.transport import repo_git_sha

logger = logging.getLogger("label_sweep")

DEFAULT_CONFIG = Path("configs/labels_v2.yaml")
DEFAULT_FAMILIES = Path("configs/contract_families.yaml")
DEFAULT_PROCESSED = Path("data/processed/labels_v2")
DEFAULT_REPORTS = Path("reports")
# backtest.yaml daily turnover tier base (configs/costs.yaml tier_1_up_to_rub)
DEFAULT_DAILY_TURNOVER = 5_000_000.0
SIDES = {"long": 1, "short": -1}
# full merged daily lake: frozen v1 + V2 ingest (later wins per SECID)
DEFAULT_DAILY = [
    Path("data/raw/moex_iss/daily/RUN-20261128-211210-3fe426b"),
    Path("data/raw/moex_iss_v2/RUN-20261130-214437-b199927/daily"),
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="T3: barrier sweep on train+val (test untouched).")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--families-config", default=str(DEFAULT_FAMILIES),
                        help="family mpp/fee for the cost-aware c_R filter")
    parser.add_argument("--front", required=True)
    parser.add_argument("--daily-dir", action="append", default=[],
                        help="daily lake root(s); repeatable, later wins")
    parser.add_argument("--side", default="long", choices=sorted(SIDES))
    parser.add_argument("--commission-basis", default=None, choices=["notional", "margin"],
                        help="override broker commission base (ADR-0018); default — из costs.yaml")
    parser.add_argument("--processed-dir", default=None, type=Path)
    parser.add_argument("--reports-dir", default=None, type=Path)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _load_families(path: str | Path) -> dict[str, tuple[float, float]]:
    """family -> (money_per_point, buy_sell_fee) for the c_R filter (T3 audit)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "families" not in raw:
        raise ValueError(f"{path}: expected top-level 'families'")
    return {str(k): (float(v["mpp"]), float(v["fee"]))
            for k, v in raw["families"].items()}


def _load_go_ratios(path: str | Path) -> dict[str, float]:
    """family -> ГО/нотионал (ADR-0018, needed when commission basis is margin)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {str(k): float(v.get("go_ratio", float("nan")))
            for k, v in raw["families"].items()}


def _attach_costs(df: pd.DataFrame, sec2asset: dict[str, str],
                  families: dict[str, tuple[float, float]],
                  cost_model: CostModel,
                  go_ratios: dict[str, float] | None = None) -> pd.DataFrame:
    """Attach ``c_R``/``c_R_cash``/``cost_ok`` (engine filter) to label rows.

    Historical ISS specs are unavailable for expired contracts, so the family
    multiplier/fee (configs/contract_families.yaml) is used as a documented
    approximation; the final serving check uses per-contract specs.

    Commission base follows ``commission_basis`` (ADR-0018): ``margin`` uses
    ``go_ratio`` (ГО/notional), ``notional`` is the legacy behaviour.
    """
    if not len(df):
        return df
    out = df.copy()
    assets = out["contract_id"].astype(str).map(sec2asset)
    mpp = assets.map(lambda a: families.get(a, (float("nan"), float("nan")))[0]).astype(float)
    fee = assets.map(lambda a: families.get(a, (float("nan"), float("nan")))[1]).astype(float)
    entry = out["entry"].astype(float)
    sl = out["sl"].astype(float)
    notional = entry * mpp
    sl_dist = (entry - sl).abs() * mpp

    # Exact vectorised mirror of CostModel.breakdown for contracts=1,
    # additional_list=False, daily_turnover at tier-1:
    #   base = notional | notional*go_ratio   (commission_basis)
    #   cash = 2*(base*tier_pct/100 + fee); slippage stays notional-based
    #   c_R = (cash + slippage) / sl_distance; rule_ok = c_R <= max_cost_r
    cfg = cost_model.config
    tier = cost_model.tier_pct(DEFAULT_DAILY_TURNOVER) / 100.0
    slip_bps = cfg.entry_bps + cfg.stop_market_bps
    base = notional
    if cfg.commission_basis == "margin":
        if not go_ratios:
            raise ValueError("commission_basis='margin' needs go_ratios (family -> ГО/notional)")
        gr = assets.map(lambda a: go_ratios.get(a, float("nan"))).astype(float)
        base = notional * gr
    cash = 2.0 * (base * tier + fee)
    c_r = (cash + notional * slip_bps / 10000.0) / sl_dist
    c_cash = cash / sl_dist
    valid = np.isfinite(mpp) & np.isfinite(fee) & np.isfinite(c_r) & (sl_dist > 0)
    if cfg.commission_basis == "margin":
        valid = valid & np.isfinite(base)
    c_r = np.where(valid, c_r, np.nan)
    c_cash = np.where(valid, c_cash, np.nan)
    ok = valid & (c_r <= float(cfg.max_cost_r))
    out["c_R"] = c_r
    out["c_R_cash"] = c_cash
    out["cost_ok"] = ok
    return out


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    labels_cfg = LabelsV2Config.from_yaml(args.config)
    sweep_cfg = SweepConfig.from_yaml(args.config)
    run_id = args.run_id or make_run_id()
    reports_dir = args.reports_dir or DEFAULT_REPORTS
    processed_root = (args.processed_dir or DEFAULT_PROCESSED) / run_id
    reports_dir.mkdir(parents=True, exist_ok=True)
    processed_root.mkdir(parents=True, exist_ok=True)

    front = pd.read_parquet(args.front)
    if not len(front):
        logger.error("front calendar is empty: %s", args.front)
        return 2
    daily_dirs = [Path(p) for p in args.daily_dir] or list(DEFAULT_DAILY)
    lake = load_daily_lake(daily_dirs)
    families = _load_families(args.families_config)
    go_ratios = _load_go_ratios(args.families_config)
    cost_model = CostModel(CostsConfig.from_yaml())
    if args.commission_basis:
        cost_model = CostModel(cost_model.config.model_copy(
            update={"commission_basis": args.commission_basis}))
    logger.info("commission_basis=%s", cost_model.config.commission_basis)
    sec2asset = dict(zip(front["secid"].astype(str), front["asset"].astype(str)))
    trade_days = pd.to_datetime(front["day"]).dt.normalize().unique()
    side = SIDES[args.side]

    def label_fn(k_sl: float, k_tp: float, h: int) -> pd.DataFrame:
        cfg = labels_cfg.model_copy(update={
            "k_sl": float(k_sl), "k_tp": float(k_tp), "h_trading_days": int(h)})
        frames = []
        for asset in sorted(front["asset"].unique()):
            fam = front[front["asset"] == asset]
            for secid in sorted(fam["secid"].dropna().unique()):
                if secid not in lake:
                    continue
                df, _ = label_daily_contract(
                    lake[secid], config=cfg, side=side,
                    contract_id=secid, front_family=fam,
                )
                if len(df):
                    frames.append(df)
        if not frames:
            return pd.DataFrame(
                columns=["day", "y", "r_multiple", "contract_id", "h",
                         "c_R", "c_R_cash", "cost_ok"])
        return _attach_costs(pd.concat(frames, ignore_index=True),
                             sec2asset, families, cost_model, go_ratios)

    report = run_sweep(
        label_fn, sweep_cfg, trade_days=trade_days,
        train_fraction=float(labels_cfg.split_fractions[0]),
        validation_fraction=float(labels_cfg.split_fractions[1]),
        test_fraction=float(labels_cfg.split_fractions[2]),
        embargo_days=int(labels_cfg.embargo_days),
        purge_days=None,  # purge = each combo's own H (V2 §4)
    )

    summary = {
        "run_id": run_id,
        "side": args.side,
        "git_sha": repo_git_sha(),
        "labels_config": labels_cfg.model_dump(),
        "sweep_config": sweep_cfg.model_dump(),
        "eligible_count": report.eligible_count,
        "best": _fmt_record(report.best) if report.best else None,
        "grid": [_fmt_record(r, full=True) for r in report.records],
        "rule": {
            "event_rate_target": [sweep_cfg.target_event_min,
                                  sweep_cfg.target_event_max],
            "min_b_net": sweep_cfg.min_b_net,
            "min_coverage": sweep_cfg.min_coverage,
            "min_cost_ok_share": sweep_cfg.min_cost_ok_share,
            "cost_model": "full CostModel c_R (cash+slippage), c_R<=0.10",
            "families_config": str(args.families_config),
            "evaluated_on": "train+val cost-ok rows (test masked out)",
        },
    }
    out_json = reports_dir / f"label-sweep-{run_id}.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                   default=str), encoding="utf-8")
    lines = [f"# Label sweep — `{run_id}`", ""]
    if report.best:
        b = report.best
        lines += [
            f"- **best**: k_sl={b.k_sl}, k_tp={b.k_tp}, H={b.h}",
            f"- event_rate={b.event_rate:.4f} (target "
            f"{sweep_cfg.target_event_min:.2f}..{sweep_cfg.target_event_max:.2f})",
            f"- b_net={b.b_net:.4f} (>= {sweep_cfg.min_b_net}), ev_net={b.ev_net:.4f}",
            f"- cost_ok_share={b.cost_ok_share:.3f} (>= {sweep_cfg.min_cost_ok_share}), "
            f"c_R_median={b.c_R_median:.4f}, n_cost_ok={b.n_cost_ok}",
            f"- coverage(train+val)={b.coverage}",
            f"- year stability (max-min)={b.year_stability:.4f}",
            "",
        ]
    else:
        lines.append("- **no eligible combo** on train+val (check coverage/event-rate/liquidity).")
    lines.append(f"- evaluated on train+val only; test never consulted.")
    report_md = reports_dir / f"label-sweep-{run_id}.md"
    report_md.write_text("\n".join(lines), encoding="utf-8")

    (processed_root / "sweep").mkdir(parents=True, exist_ok=True)
    (processed_root / "sweep" / "run.json").write_text(
        json.dumps({"run_id": run_id,
                    "best": _fmt_record(report.best) if report.best else None,
                    "git_sha": repo_git_sha()},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    print(f"REPORT: {out_json}")
    return 0


def _fmt_record(r, full: bool = False) -> dict:
    base = {
        "k_sl": r.k_sl, "k_tp": r.k_tp, "h": r.h,
        "b_net": round(r.b_net, 6), "coverage": r.coverage,
        "event_rate": round(r.event_rate, 6), "ev_net": round(r.ev_net, 6),
        "eligible": r.eligible,
        "cost_ok_share": round(float(r.cost_ok_share), 6),
        "n_cost_ok": int(r.n_cost_ok),
        "c_R_median": round(float(r.c_R_median), 6),
    }
    if full:
        base.update({
            "year_min": None if pd.isna(r.year_min) else round(float(r.year_min), 6),
            "year_max": None if pd.isna(r.year_max) else round(float(r.year_max), 6),
            "year_stability":
                None if pd.isna(r.year_stability) else round(float(r.year_stability), 6),
        })
    return base


if __name__ == "__main__":
    sys.exit(main())
