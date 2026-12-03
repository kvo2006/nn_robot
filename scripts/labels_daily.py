"""T3: daily-decision triple-barrier labels for the V2 front universe.

One decision per ``(contract_id, trading day)`` (PROJECT_PLAN_V2 §3). Reads the
front calendar + the daily lake and writes valid decision rows as:

    data/processed/labels_v2/<run>/<side>/<SECID>.parquet   (schema LABELS_V2_COLUMNS)
    data/processed/labels_v2/<run>/<side>/manifest.json
    reports/labels-<run>-<side>.json    (summary + event table by month/instrument)
    data/processed/labels_v2/<run>/<side>/run.json

Deterministic: no RNG/network; identical input -> byte-identical parquet.
Usage:
    .\\scripts\\run.ps1 scripts\\labels_daily.py --run-id RUN-... \
        --front data/reference/front_v2/RUN-.../front_calendar.parquet \
        --daily-dir data/raw/moex_iss/RUN-.../daily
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

from nn_robot.backtest.costs import CostModel, CostsConfig, attach_costs_to_labels
from nn_robot.data.front_v2 import load_daily_lake
from nn_robot.data.ingest import make_run_id
from nn_robot.data.labels_v2 import (
    LabelsV2Config,
    day_axis_split,
    event_rate_table,
    label_daily_contract,
    split_summary,
)
from nn_robot.data.transport import repo_git_sha, sha256_file, write_manifest

logger = logging.getLogger("labels_daily")

SIDES = {"long": 1, "short": -1}
DEFAULT_CONFIG = Path("configs/labels_v2.yaml")
DEFAULT_FAMILIES = Path("configs/contract_families.yaml")
DEFAULT_PROCESSED = Path("data/processed/labels_v2")
DEFAULT_REPORTS = Path("reports")
# Recheck-protocol constants (mirror scripts/recheck_geometry.py §metrics_for):
POSITION_CAP = 3              # risk limit: <=3 concurrent positions
TRADING_DAYS_PER_MONTH = 21.0
DAYS_PER_MONTH = 30.44        # calendar days / month (density estimate)
YEAR_MIN_ROWS = 50            # min annual n for the per-year base table
# Deterministic created_utc for explicit (non-embedded-timestamp) run ids, so a
# relabel with the same --run-id is byte-identical (A1 rerun, W0.2 acceptance).
FIXED_RUN_UTC = datetime(2026, 12, 3, 0, 0, 0, tzinfo=timezone.utc)
_RUN_TS_RE = re.compile(r"RUN-(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})-")
# full merged daily lake: frozen v1 + V2 ingest (later wins per SECID)
DEFAULT_DAILY = [
    Path("data/raw/moex_iss/daily/RUN-20261128-211210-3fe426b"),
    Path("data/raw/moex_iss_v2/RUN-20261130-214437-b199927/daily"),
]


def _run_timestamp(run_id: str) -> str:
    """Deterministic ``created_utc`` for a run.

    Auto-generated ids (``make_run_id``: ``RUN-YYYYMMDD-HHMMSS-<sha7>``) embed
    the wall clock and are parsed back; explicit ids (deterministic relabel, A1
    rerun) get a fixed stable stamp so re-running with the same id is
    byte-identical. Provenance is carried by ``run_id``/``git_sha``/``config_hash``.
    """
    m = _RUN_TS_RE.match(run_id)
    if m:
        y, mo, d, h, mi, s = (int(x) for x in m.groups())
        return datetime(y, mo, d, h, mi, s, tzinfo=timezone.utc).isoformat()
    return FIXED_RUN_UTC.isoformat()


def _load_families(path: str | Path) -> dict[str, tuple[float, float]]:
    """family -> (money_per_point, buy_sell_fee) for the c_R filter (W0.2)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "families" not in raw:
        raise ValueError(f"{path}: expected top-level 'families'")
    return {str(k): (float(v["mpp"]), float(v["fee"]))
            for k, v in raw["families"].items()}


def _load_go_ratios(path: str | Path) -> dict[str, float]:
    """family -> ГО/notional (ADR-0018, needed when commission_basis is margin)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {str(k): float(v.get("go_ratio", float("nan")))
            for k, v in raw["families"].items()}


def _dt_ns(series: pd.Series) -> np.ndarray:
    """Datetime64[ns] normalized array; tolerates tz-aware input (labels t1_ts)."""
    idx = pd.DatetimeIndex(pd.to_datetime(series))
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.normalize().to_numpy(dtype="datetime64[ns]")


def report_stats(
    labels: pd.DataFrame,
    *,
    front: pd.DataFrame,
    config: LabelsV2Config,
    families: dict[str, tuple[float, float]],
    go_ratios: dict[str, float],
    cost_model: CostModel,
) -> dict:
    """Recheck-protocol stats for the labels report (W0.2, ADR-0020).

    Cost columns (``c_R``/``c_R_cash``/``cost_ok``) use the margin basis
    (ADR-0018) via :func:`attach_costs_to_labels`. Segments follow the day-axis
    split boundaries (date comparisons, **no** purge/embargo); ``base_cost_ok``
    = mean(y) on cost-ok train+val rows -- exactly the recheck protocol
    (``reports/recheck-geometry-RECHECK-FINAL.json``). ``t1_k`` = number of
    trading days from decision day D to t1 via the front calendar (1 = next
    trading day). Deterministic; test is only a numeric summary, never a choice.
    """
    empty = {"n_tv": 0, "n_cost_ok": 0, "base_all": None, "base_cost_ok": None,
             "timeout_share": None, "avg_holding_days": None, "c_R_median": None,
             "b_net": None, "ev_at_p070": None, "cost_ok_share": None,
             "base_by_year": {}, "year_base_min": None, "year_base_max": None,
             "capacity_per_month": None, "throughput_cap_per_month": None}
    if not len(labels):
        return dict(empty)
    sec2asset = dict(zip(front["secid"].astype(str), front["asset"].astype(str)))
    df = attach_costs_to_labels(labels, sec2asset, families, go_ratios, cost_model)
    trade_days = np.unique(_dt_ns(front["day"]))
    split = day_axis_split(
        trade_days,
        train_fraction=float(config.split_fractions[0]),
        validation_fraction=float(config.split_fractions[1]),
        test_fraction=float(config.split_fractions[2]),
    )
    df = df.copy()
    df["day"] = _dt_ns(df["day"])
    t1 = _dt_ns(df["t1_ts"])
    d_ord = np.searchsorted(trade_days, df["day"])
    t1_ord = np.searchsorted(trade_days, t1)
    df["t1_k"] = (t1_ord - d_ord).astype(float)

    # Recheck-protocol segmentation (scripts/recheck_geometry.metrics_for):
    # contiguous trading-day blocks, *no* purge/embargo. train = day <= last
    # train day, val = day <= last val day, test = the tail. This mirrors the
    # recheck hard-coded boundaries 2024-07-26/2025-09-26 (the frozen V2 split).
    n_tr = int(split.n_train)
    n_va = int(split.n_val)
    seg = np.where(
        df["day"] <= split.trade_days[n_tr - 1], "train",
        np.where(df["day"] <= split.trade_days[n_tr + n_va - 1], "val", "test"))
    df["segment"] = seg
    tv = df[df["segment"] != "test"]
    okm = tv["cost_ok"].fillna(False).to_numpy(bool)
    ok = tv[okm]

    out = dict(empty)
    out["n_tv"] = int(len(tv))
    out["n_cost_ok"] = int(len(ok))
    if len(tv):
        out["base_all"] = round(float(tv["y"].mean()), 6)
        out["cost_ok_share"] = round(float(okm.mean()), 6)
    if len(ok):
        span_months = (pd.Timestamp(ok["day"].max())
                       - pd.Timestamp(ok["day"].min())).days / DAYS_PER_MONTH
        hold = float(ok["t1_k"].mean())
        c_r_med = float(ok["c_R"].median())
        b_net = float(config.k_tp / config.k_sl) - c_r_med
        out["base_cost_ok"] = round(float(ok["y"].mean()), 6)
        out["timeout_share"] = round(float(ok["is_timeout"].mean()), 6)
        out["avg_holding_days"] = round(hold, 3)
        out["c_R_median"] = round(c_r_med, 6)
        out["b_net"] = round(b_net, 6)
        out["ev_at_p070"] = round(0.70 * b_net - 0.30, 6)
        if span_months > 0:
            out["capacity_per_month"] = round(float(len(ok) / span_months), 1)
        if hold > 0:
            out["throughput_cap_per_month"] = round(
                POSITION_CAP / (hold / TRADING_DAYS_PER_MONTH), 2)
        years = ok["day"].dt.year.to_numpy()
        ok = ok.assign(_yr=years)
        sizes = ok.groupby("_yr").size()
        keep = sizes[sizes >= YEAR_MIN_ROWS].index
        rates = (ok[ok["_yr"].isin(keep)].groupby("_yr")["y"].mean()
                 if len(keep) else pd.Series(dtype=float))
        out["base_by_year"] = {str(int(k)): round(float(v), 6)
                               for k, v in rates.items()}
        out["year_base_min"] = round(float(rates.min()), 6) if len(rates) else None
        out["year_base_max"] = round(float(rates.max()), 6) if len(rates) else None
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="T3: daily triple-barrier labels for the V2 front universe.")
    parser.add_argument("--run-id", default=None,
                        help="RUN-YYYYMMDD-HHMMSS-<sha7> (default: now)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--families-config", default=str(DEFAULT_FAMILIES),
                        help="family mpp/fee/go_ratio for the cost-aware c_R report (W0.2)")
    parser.add_argument("--front", required=True,
                        help="front_calendar.parquet produced by build_front_universe.py")
    parser.add_argument("--daily-dir", action="append", default=[],
                        help="daily lake root(s); repeatable, later wins")
    parser.add_argument("--side", default="long", choices=sorted(SIDES))
    parser.add_argument("--processed-dir", default=None, type=Path)
    parser.add_argument("--reports-dir", default=None, type=Path)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = LabelsV2Config.from_yaml(args.config)
    run_id = args.run_id or make_run_id()
    created_utc = _run_timestamp(run_id)  # deterministic (W0.2 A1 rerun)
    families = _load_families(args.families_config)
    go_ratios = _load_go_ratios(args.families_config)
    cost_model = CostModel(CostsConfig.from_yaml())
    processed_root = (args.processed_dir or DEFAULT_PROCESSED) / run_id / args.side
    reports_dir = args.reports_dir or DEFAULT_REPORTS
    processed_root.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    front = pd.read_parquet(args.front)
    if not len(front):
        logger.error("front calendar is empty: %s", args.front)
        return 2
    daily_dirs = [Path(p) for p in args.daily_dir] or list(DEFAULT_DAILY)
    lake = load_daily_lake(daily_dirs)
    if not lake:
        logger.error("daily lake empty: %s", args.daily_dir)
        return 2

    side = SIDES[args.side]
    entries: list[dict] = []
    frames: list[pd.DataFrame] = []
    for asset in sorted(front["asset"].unique()):
        fam = front[front["asset"] == asset]
        for secid in sorted(fam["secid"].dropna().unique()):
            if secid not in lake:
                logger.warning("no daily bars for %s in the lake; skipped", secid)
                continue
            df, meta = label_daily_contract(
                lake[secid], config=config, side=side,
                contract_id=secid, front_family=fam,
            )
            out_path = processed_root / f"{secid}.parquet"
            if len(df):
                df.to_parquet(out_path, index=False)
            sha = sha256_file(out_path) if out_path.exists() else None
            entry = {
                "secid": secid, "asset": asset,
                **meta,
                "sha256": sha, "rows": int(len(df)),
                "y_rate": float(df["y"].mean()) if len(df) else None,
            }
            entries.append(entry)
            if len(df):
                frames.append(df)
            logger.info("%s: labeled=%d atr_na=%d roll=%d y-rate=%s",
                        secid, meta["n_labeled"], meta["n_excluded_atr"],
                        meta["n_excluded_roll"], entry["y_rate"])

    manifest = {
        "run_id": run_id, "side": args.side,
        "config": config.model_dump(),
        "created_utc": created_utc,
        # Deterministic override of write_manifest's wall-clock ingest_ts_utc so
        # the whole manifest file is byte-identical on a rerun (W0.2 A1).
        "ingest_ts_utc": created_utc,
        "contracts": len(entries),
        "per_contract": entries,
    }
    write_manifest(
        processed_root, source="labels_daily", dataset="labels_v2",
        url="local", params={"config": str(args.config), "run_id": run_id},
        rows=sum(e["rows"] for e in entries),
        min_ts=min((f["day"].min() for f in frames if len(f)), default=None),
        max_ts=max((f["day"].max() for f in frames if len(f)), default=None),
        sha256=hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        schema_version="2.0", git_sha=repo_git_sha(),
        overwrite=True,  # deterministic relabel with the same run_id is valid (A1 rerun)
        **manifest,
    )

    if frames:
        all_df = pd.concat(frames, ignore_index=True)
        table = event_rate_table(all_df)
        recheck = report_stats(
            all_df, front=front, config=config, families=families,
            go_ratios=go_ratios, cost_model=cost_model)
        summary = {
            "run_id": run_id, "side": args.side,
            "contracts": len(entries),
            "samples_total": int(len(all_df)),
            "y_rate": float(all_df["y"].mean()),
            "timeout_share": float(all_df["is_timeout"].mean()),
            "gap_sl_share": float(all_df["is_gap_sl"].mean()),
            "r_multiple_mean": float(all_df["r_multiple"].mean()),
            "event_table": [
                {"contract_id": r["contract_id"], "month": str(r["month"]),
                 "n": int(r["n"]), "n_tp": int(r["n_tp"]),
                 "event_rate": round(float(r["event_rate"]), 6)}
                for _, r in table.iterrows()
            ],
            # W0.2 recheck-protocol stats (ADR-0020, margin basis ADR-0018):
            # cost-aware base/timeout/hold/cR/year/capacity on train+val cost-ok
            # rows, test = numeric summary only, never a choice.
            "recheck": recheck,
        }
        (reports_dir / f"labels-{run_id}-{args.side}.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        summary = {"run_id": run_id, "side": args.side,
                   "contracts": len(entries), "samples_total": 0}
        logger.warning("no labels produced; nothing written")

    # run.json (RULES §10): no RNG -> seed=None; every field lives in the artifact dir.
    run_doc = {
        "run_id": run_id,
        "side": args.side,
        "git_sha": repo_git_sha(),
        "config_hash": hashlib.sha256(
            Path(args.config).read_bytes()).hexdigest() if Path(args.config).exists() else None,
        "config": config.model_dump(),
        "created_utc": manifest["created_utc"],
        "seed": None,  # deterministic labeling, no randomness
        "split": split_summary(config, front["day"], all_df) if frames else None,
        "artifacts": {
            "manifest": str(processed_root / "manifest.json"),
            "run_json": str(processed_root / "run.json"),
        },
        "summary": summary,
    }
    (processed_root / "run.json").write_text(
        json.dumps(run_doc, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
