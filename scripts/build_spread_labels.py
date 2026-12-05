"""T-20261205-12 / W2 (PLAN-20261205 S3): daily triple-barrier labels on the
front/next calendar spread ``SP/v1`` (relative value) + cell economics + verdict.

Builds, per family, the spread of the OI-ranked (front, next) pair (the
features_v4 rank law), labels every feasible decision day with the ADR-0020
geometry (1.0/1.65/H30) at close resolution (see ``spread_v2``), attaches
two-leg costs (margin basis ADR-0018, no GO netting), assigns segments by the
frozen day-axis boundaries, and computes the S3 gate on **train+val only**:

    base(cost_ok, train+val) >= 0.55
        AND throughput = 3*21/hold >= 7.5/мес
        AND c_R_median (all train+val rows) <= 0.10

verdict PASS iff all three hold for a side (long and short are built and judged
separately; a single PASS hands off to T-13). Stop rule: base < 0.50 or
c_R_median > 0.10 -> NO_GO same day, no model, no retrain. **test is never
read/counted for the verdict** (segment "test" excluded before any aggregate).

Artifacts:
    data/processed/labels_spread/<run>/<side>/<asset>.parquet
    data/processed/labels_spread/<run>/<side>/all-<side>.parquet  (consolidated)
    data/processed/labels_spread/<run>/<side>/manifest.json
    data/processed/labels_spread/<run>/<side>/run.json
    reports/spread-<run>-<side>.{json,md}

Deterministic: no RNG except the fixed-seed day-block bootstrap for CI; same
--run-id -> byte-identical artifacts.

Usage:
    .\\scripts\\run.ps1 scripts\\build_spread_labels.py --run-id RUN-... \\
        --front data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet \\
        --daily-dir data/raw/moex_iss_v3/RUN-20261202-114407-209a008/daily
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from nn_robot.backtest.costs import CostModel, CostsConfig, DEFAULT_DAILY_TURNOVER
from nn_robot.backtest.first_passage import TRADING_DAYS_PER_MONTH, day_block_ci
from nn_robot.data.front_v2 import UniverseV2Config, family_of_secid, load_daily_lake
from nn_robot.data.ingest import make_run_id
from nn_robot.data.labels_v2 import LabelsV2Config, day_axis_split, split_summary
from nn_robot.data.spread_v2 import (
    attach_two_leg_costs,
    build_family_spread_inputs,
    label_family_spread,
)
from nn_robot.data.transport import repo_git_sha, sha256_file, write_manifest

logger = logging.getLogger("build_spread_labels")

DEFAULT_CONFIG = Path("configs/labels_v2.yaml")
DEFAULT_FAMILIES = Path("configs/contract_families.yaml")
DEFAULT_UNIVERSE = Path("configs/universe_v2.yaml")
DEFAULT_FRONT = Path(
    "data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet")
DEFAULT_DAILY = [
    Path("data/raw/moex_iss_v3/RUN-20261202-114407-209a008/daily"),
]
DEFAULT_PROCESSED = Path("data/processed/labels_spread")
DEFAULT_REPORTS = Path("reports")

# S3 gate (TRIALS T-20261205-12, verbatim): base on cost-ok train+val >= 0.55,
# throughput >= 7.5/мес, c_R_median <= 0.10. Stop rule: base < 0.50 or
# c_R_median > 0.10 -> NO_GO same day (no model, no retrain).
BASE_GATE = 0.55
BASE_STOP = 0.50
THROUGHPUT_GATE = 7.5
COST_R_GATE = 0.10
POSITION_CAP = 3  # risk limit: <=3 concurrent positions (labels_daily constant)
UNDERPOWERED_N = 300
BOOT_B = 2000
BOOT_SEED = 20261205
RISK_PER_TRADE = 0.004

# Deterministic created_utc for explicit run ids (A1 rerun byte-identity).
FIXED_RUN_UTC = datetime(2026, 12, 5, 0, 0, 0, tzinfo=timezone.utc)
_RUN_TS_RE = re.compile(r"RUN-(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})-")


def _run_timestamp(run_id: str) -> str:
    m = _RUN_TS_RE.match(run_id)
    if m:
        y, mo, d, h, mi, s = (int(x) for x in m.groups())
        return datetime(y, mo, d, h, mi, s, tzinfo=timezone.utc).isoformat()
    return FIXED_RUN_UTC.isoformat()


def _load_families(path: str | Path) -> dict[str, dict[str, float]]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "families" not in raw:
        raise ValueError(f"{path}: expected top-level 'families'")
    return {str(k): {kk: float(v[kk]) for kk in ("mpp", "fee", "go_ratio")}
            for k, v in raw["families"].items()}


def _dt_ns(series: pd.Series) -> np.ndarray:
    idx = pd.DatetimeIndex(pd.to_datetime(series))
    return idx.normalize().to_numpy(dtype="datetime64[ns]")


def assign_segment(labels: pd.DataFrame, split: object) -> pd.DataFrame:
    """Attach ``segment`` (train/val/test by the day-axis boundaries, recheck
    protocol -- no purge/embargo, identical to labels_daily.report_stats) and
    ``_day`` (normalized datetime64[ns]) to a copy of ``labels``."""
    out = labels.copy()
    if not len(out):
        out["segment"] = pd.Series(dtype=str)
        out["_day"] = pd.Series(dtype="datetime64[ns]")
        return out
    days = _dt_ns(out["day"])
    n_tr = int(split.n_train)
    n_va = int(split.n_val)
    seg = np.where(
        days <= split.trade_days[n_tr - 1], "train",
        np.where(days <= split.trade_days[n_tr + n_va - 1], "val", "test"))
    out["_day"] = days
    out["segment"] = seg
    return out


def label_side(
    lake: dict[str, pd.DataFrame],
    universe: UniverseV2Config,
    front: pd.DataFrame,
    config: LabelsV2Config,
    side: int,
) -> tuple[pd.DataFrame, list[dict]]:
    """Label the long (+1) or short (-1) spread side for every family."""
    per_asset: list[pd.DataFrame] = []
    entries: list[dict] = []
    for fam in sorted(universe.families, key=lambda f: f.asset):
        asset = fam.asset
        fam_front = front[front["asset"] == asset]
        axis_days = _dt_ns(fam_front["day"])
        if not len(axis_days):
            continue
        fam_frames = {
            sid: df for sid, df in lake.items()
            if family_of_secid(sid, universe) == asset
            and df is not None and len(df)
        }
        inp = build_family_spread_inputs(
            fam_frames, days=axis_days, atr_period=config.atr_period)
        df = label_family_spread(inp, config, side=side, asset=asset)
        entries.append({"asset": asset, "secids": len(inp.secids),
                        "n_labels": int(len(df)),
                        "y_rate": float(df["y"].mean()) if len(df) else None})
        if len(df):
            per_asset.append(df)
        logger.info("%s side=%+d: contracts=%d labels=%d y_rate=%s",
                    asset, side, len(inp.secids), len(df),
                    round(float(df["y"].mean()), 4) if len(df) else None)
    if not per_asset:
        return pd.DataFrame(columns=[
            "day", "asset", "side", "front_secid", "next_secid",
            "entry_spread", "sl", "tp", "y", "barrier", "fill_spread",
            "r_multiple", "atr_spread", "t1_days", "entry_front", "entry_next",
            "k_sl", "k_tp", "h"]), entries
    return pd.concat(per_asset, ignore_index=True), entries


def attach_costs(
    labels: pd.DataFrame,
    families: dict[str, dict[str, float]],
    cost_model: CostModel,
) -> pd.DataFrame:
    """Attach two-leg c_R/c_R_cash/cost_ok per family (margin basis ADR-0018).

    Tier = tier-1 daily-turnover commission /100 (mirrors
    ``attach_costs_to_labels``); slip_bps = entry + stop-market (round trip).
    """
    cfg = cost_model.config
    tier_pct = cost_model.tier_pct(DEFAULT_DAILY_TURNOVER) / 100.0
    slip_bps = float(cfg.entry_bps) + float(cfg.stop_market_bps)
    max_cost_r = float(cfg.max_cost_r)
    out: list[pd.DataFrame] = []
    for asset, grp in labels.groupby("asset", sort=True):
        fam = families.get(str(asset))
        if fam is None:
            grp = grp.copy()
            grp["c_R"] = np.nan
            grp["c_R_cash"] = np.nan
            grp["cost_ok"] = False
            out.append(grp)
            continue
        out.append(attach_two_leg_costs(
            grp, mpp=fam["mpp"], fee=fam["fee"], go_ratio=fam["go_ratio"],
            tier_pct=tier_pct, slip_bps=slip_bps, max_cost_r=max_cost_r,
            commission_basis=str(cfg.commission_basis)))
    return pd.concat(out, ignore_index=True)


def econ_side(
    labels: pd.DataFrame,
    *,
    split: object,
    n_boot: int = BOOT_B,
    boot_seed: int = BOOT_SEED,
) -> dict:
    """S3 cell economics on **train+val** rows (test excluded before anything).

    Mirrors ``geometry_econ.cell_row``: segmentation by the day-axis boundaries
    (no purge/embargo, recheck protocol); ``base_cost_ok`` = mean(y) on
    cost_ok train+val rows; ``hold`` = mean t1_days (cost_ok);
    ``throughput = POSITION_CAP*21/hold``; ``c_R_median`` on all train+val
    rows (the population cost gate); ``b_net = k_tp/k_sl - c_R_median``;
    ``ev_at_measured_p``, ``ev_at_p070``, ``required_lift = 0.70/base``,
    ``returns_quarter_pct``; day-block bootstrap CI (fixed seed).
    """
    empty = {"n_trainval": 0, "n_cost_ok": 0, "base_all": None,
             "base_cost_ok": None, "timeout_share": None, "hold": None,
             "throughput": None, "c_R_median": None, "b_net": None,
             "ev_at_measured_p": None, "ev_at_p070": None,
             "required_lift": None, "returns_quarter_pct": None,
             "gate_ok": False, "underpowered": True, "verdict": "NO_GO_EMPTY"}
    if not len(labels):
        return dict(empty)

    seg = labels["segment"].to_numpy()
    days = labels["_day"].to_numpy()

    tv = labels[seg != "test"].copy()
    if not len(tv):
        return dict(empty)
    base_all = float(tv["y"].mean())
    okm = tv["cost_ok"].fillna(False).to_numpy(bool)
    ok = tv[okm]
    out = {
        "n_trainval": int(len(tv)), "n_cost_ok": int(len(ok)),
        "base_all": round(base_all, 6), "timeout_share": None,
        "hold": None, "throughput": None, "c_R_median": None, "b_net": None,
        "ev_at_measured_p": None, "ev_at_p070": None, "required_lift": None,
        "returns_quarter_pct": None, "gate_ok": False,
        "underpowered": True, "verdict": None,
    }
    k_sl = float(labels["k_sl"].iloc[0])
    k_tp = float(labels["k_tp"].iloc[0])
    c_r_med = float(np.nanmedian(tv["c_R"]))
    out["c_R_median"] = round(c_r_med, 6)
    out["timeout_share"] = round(float((tv["barrier"] == "time").mean()), 6)
    out["underpowered"] = bool(int(len(ok)) < UNDERPOWERED_N)
    if len(ok):
        base_cost_ok = float(ok["y"].mean())
        hold = float(ok["t1_days"].mean())
        throughput = POSITION_CAP * TRADING_DAYS_PER_MONTH / hold if hold > 0 else float("nan")
        b_net = k_tp / k_sl - c_r_med
        ev_meas = base_cost_ok * b_net - (1.0 - base_cost_ok)
        ev_070 = 0.70 * b_net - 0.30
        req_lift = 0.70 / base_cost_ok if base_cost_ok > 0 else float("nan")
        ret_quarter = (100.0 * RISK_PER_TRADE * (throughput * 3) * ev_meas
                       if np.isfinite(throughput) and np.isfinite(ev_meas)
                       else float("nan"))
        out["base_cost_ok"] = round(base_cost_ok, 6)
        out["hold"] = round(hold, 3)
        out["throughput"] = round(throughput, 3)
        out["b_net"] = round(b_net, 6)
        out["ev_at_measured_p"] = round(ev_meas, 6)
        out["ev_at_p070"] = round(ev_070, 6)
        out["required_lift"] = round(req_lift, 6)
        out["returns_quarter_pct"] = round(ret_quarter, 6)
        out["base_cost_ok_ci_95"] = day_block_ci(
            ok["_day"], ok["y"].to_numpy(float), n_boot=n_boot, seed=boot_seed)
        w = ok["y"].to_numpy(float) * b_net - (1.0 - ok["y"].to_numpy(float))
        out["ev_ci_95"] = day_block_ci(
            ok["_day"], w, n_boot=n_boot, seed=boot_seed)
        gate_ok = bool(np.isfinite(throughput)
                       and throughput >= THROUGHPUT_GATE
                       and c_r_med <= COST_R_GATE)
        out["gate_ok"] = gate_ok
        # S3 verdict (T-20261205-12): PASS iff base >= 0.55 AND gate_ok.
        base_ok = base_cost_ok >= BASE_GATE
        stop = (base_cost_ok < BASE_STOP) or (c_r_med > COST_R_GATE)
        if base_ok and gate_ok:
            out["verdict"] = "PASS"
        elif stop:
            out["verdict"] = "NO_GO"
        else:
            out["verdict"] = "NO_GO"
    else:
        out["verdict"] = "NO_GO"
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="S3: daily triple-barrier labels on the front/next spread + "
                    "cell economics + verdict (T-20261205-12)")
    p.add_argument("--run-id", default=None)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--families-config", default=str(DEFAULT_FAMILIES))
    p.add_argument("--universe-config", default=str(DEFAULT_UNIVERSE))
    p.add_argument("--front", default=str(DEFAULT_FRONT))
    p.add_argument("--daily-dir", action="append", default=[],
                   help="daily lake roots; repeatable, LATER wins (pass v3 last)")
    p.add_argument("--side", default="both", choices=["long", "short", "both"])
    p.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED), type=Path)
    p.add_argument("--reports-dir", default=str(DEFAULT_REPORTS), type=Path)
    p.add_argument("--n-boot", default=BOOT_B, type=int)
    p.add_argument("--boot-seed", default=BOOT_SEED, type=int)
    p.add_argument("--no-cuda-check", action="store_true",
                   help="accepted for symmetry; this pipeline is CPU-only I/O")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def _md_report(run_id: str, side: str, econ: dict, entries: list[dict],
               split: dict) -> str:
    lines = [
        f"# spread-{run_id}-{side} — SP/v1 front/next spread labels (T-20261205-12)",
        "",
        f"- **Run:** `{run_id}` · side `{side}` · verdict **{econ['verdict']}**",
        f"- **n_trainval:** {econ['n_trainval']} · **n_cost_ok:** {econ['n_cost_ok']}",
        f"- **base_cost_ok:** {econ.get('base_cost_ok')} (gate ≥ {BASE_GATE}, stop < {BASE_STOP})",
        f"- **throughput:** {econ.get('throughput')}/мес (gate ≥ {THROUGHPUT_GATE}/мес)",
        f"- **c_R_median:** {econ.get('c_R_median')} (gate ≤ {COST_R_GATE}), "
        f"cost_ok share: {econ.get('cost_ok_share')}",
        f"- **hold:** {econ.get('hold')} дн · **b_net:** {econ.get('b_net')}",
        f"- **EV@measured:** {econ.get('ev_at_measured_p')} R "
        f"(CI {econ.get('ev_ci_95')}) · EV@0.70: {econ.get('ev_at_p070')} R",
        f"- **required_lift (0.70/base):** {econ.get('required_lift')} · "
        f"**returns_quarter_pct:** {econ.get('returns_quarter_pct')}",
        f"- **gate_ok:** {econ['gate_ok']} · underpowered(<300): {econ['underpowered']}",
        f"- **base_cost_ok_ci_95:** {econ.get('base_cost_ok_ci_95')}",
        "",
        "| asset | contracts | labels | y_rate |",
        "|---|---|---:|---:|",
    ]
    for e in entries:
        lines.append(f"| {e['asset']} | {e['secids']} | {e['n_labels']} | "
                     f"{round(e['y_rate'], 4) if e['y_rate'] is not None else '-'} |")
    lines += [
        "",
        "**Сплит:** " + json.dumps(split, ensure_ascii=False),
        "",
        "**Предположения SP/v1 (документированы):** close-resolution барьеры "
        "(интрадей high/low спреда нет), ATR вдоль фиксированной пары (front,next) "
        "на D, пара зафиксирована по OI-ранкингу дня D (закон features_v4), "
        "двух-нога издержки c_R от ГО (ADR-0018) без ГО-неттинга, entry-слиппедж "
        "в ценах ног, слиппедж round-trip в c_R.",
        "",
        "Воспроизведение:",
        "```text",
        f"  .\\scripts\\run.ps1 scripts\\build_spread_labels.py --run-id {run_id}",
        "```",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = LabelsV2Config.from_yaml(args.config)
    universe = UniverseV2Config.from_yaml(args.universe_config)
    families = _load_families(args.families_config)
    run_id = args.run_id or make_run_id()
    created_utc = _run_timestamp(run_id)
    cost_model = CostModel(CostsConfig.from_yaml())

    front = pd.read_parquet(args.front)
    daily_dirs = [Path(p) for p in args.daily_dir] or DEFAULT_DAILY
    lake = load_daily_lake(daily_dirs)
    if not lake:
        logger.error("daily lake empty")
        return 2

    sides = {"long": 1, "short": -1, "both": [1, -1]}[args.side]
    side_names = ["long", "short"] if args.side == "both" else [args.side]

    # Global day-axis split (frozen boundaries 2024-07-26 / 2025-09-26).
    split = day_axis_split(
        front["day"],
        train_fraction=float(config.split_fractions[0]),
        validation_fraction=float(config.split_fractions[1]),
        test_fraction=float(config.split_fractions[2]),
    )

    overall = {"run_id": run_id, "gate": {
        "base": BASE_GATE, "throughput": THROUGHPUT_GATE, "c_R_median": COST_R_GATE,
        "stop_base": BASE_STOP}, "sides": {}}

    for side_val, side_name in zip(([sides] if isinstance(sides, int) else sides),
                                   side_names):
        raw, entries = label_side(lake, universe, front, config, side=side_val)
        df = attach_costs(raw, families, cost_model)
        df = assign_segment(df, split)
        processed_root = args.processed_dir / run_id / side_name
        processed_root.mkdir(parents=True, exist_ok=True)

        # per-asset parquets + consolidated
        all_path = processed_root / f"all-{side_name}.parquet"
        if len(df):
            df.to_parquet(all_path, index=False)
            for asset, grp in df.groupby("asset", sort=True):
                grp.drop(columns=["_day"], errors="ignore").to_parquet(
                    processed_root / f"{asset}.parquet", index=False)
        sha = sha256_file(all_path) if all_path.exists() else None

        econ = econ_side(df, split=split, n_boot=args.n_boot,
                         boot_seed=args.boot_seed)
        cost_ok_share = (float(df[df["segment"] != "test"]["cost_ok"].mean())
                         if len(df) else None)
        econ["cost_ok_share"] = round(cost_ok_share, 6) if cost_ok_share is not None else None
        sp_summary = split_summary(config, front["day"], df) if len(df) else None

        run_doc = {
            "run_id": run_id, "side": side_name,
            "git_sha": repo_git_sha(),
            "config_hash": hashlib.sha256(
                Path(args.config).read_bytes()).hexdigest()
            if Path(args.config).exists() else None,
            "config": config.model_dump(),
            "created_utc": created_utc,
            "seed": None,
            "inputs": {
                "front": {"path": str(args.front), "rows": int(len(front))},
                "daily_dirs": [str(p) for p in daily_dirs],
            },
            "gate": overall["gate"],
            "split": sp_summary,
            "econ": econ,
            "n_labels": int(len(df)),
            "sha256": sha,
            "artifacts": {
                "all": str(all_path),
                "manifest": str(processed_root / "manifest.json"),
                "run_json": str(processed_root / "run.json"),
            },
        }
        (processed_root / "run.json").write_text(
            json.dumps(run_doc, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8")

        manifest = {
            "run_id": run_id, "side": side_name,
            "config": config.model_dump(),
            "created_utc": created_utc,
            # Deterministic override of write_manifest's wall-clock
            # ingest_ts_utc (labels_daily W0.2 pattern) so a rerun is
            # byte-identical. sha256 is passed positionally below, not here.
            "ingest_ts_utc": created_utc,
            "n_labels": int(len(df)), "n_assets": len(
                df["asset"].unique()) if len(df) else 0,
            "per_asset": entries,
        }
        write_manifest(
            processed_root, source="build_spread_labels",
            dataset="labels_spread", url="local",
            params={"config": str(args.config), "side": side_name,
                    "run_id": run_id},
            rows=int(len(df)),
            min_ts=(df["day"].min() if len(df) else None),
            max_ts=(df["day"].max() if len(df) else None),
            sha256=sha or hashlib.sha256(b"").hexdigest(),
            schema_version="1.0", git_sha=repo_git_sha(),
            overwrite=True,
            **manifest)

        report = {
            "run_id": run_id, "side": side_name, "created_utc": created_utc,
            "n_labels": int(len(df)), "sha256": sha, "econ": econ,
            "split": sp_summary, "per_asset": entries,
        }
        (args.reports_dir / f"spread-{run_id}-{side_name}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8")
        (args.reports_dir / f"spread-{run_id}-{side_name}.md").write_text(
            _md_report(run_id, side_name, econ, entries, sp_summary or {}),
            encoding="utf-8")
        overall["sides"][side_name] = econ
        logger.info("side=%s verdict=%s base_cost_ok=%s c_R_med=%s n=%d sha=%s",
                    side_name, econ["verdict"], econ.get("base_cost_ok"),
                    econ.get("c_R_median"), econ["n_cost_ok"], sha)

    overall["verdict"] = (
        "PASS" if any(overall["sides"].get(s, {}).get("verdict") == "PASS"
                      for s in side_names)
        else "NO_GO")
    (args.reports_dir / f"spread-{run_id}.json").write_text(
        json.dumps(overall, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8")
    print(json.dumps(overall, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
