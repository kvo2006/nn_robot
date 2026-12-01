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

import pandas as pd

from nn_robot.data.front_v2 import load_daily_lake
from nn_robot.data.ingest import make_run_id
from nn_robot.data.labels_v2 import (
    LabelsV2Config,
    event_rate_table,
    label_daily_contract,
    split_summary,
)
from nn_robot.data.transport import repo_git_sha, sha256_file, write_manifest

logger = logging.getLogger("labels_daily")

SIDES = {"long": 1, "short": -1}
DEFAULT_CONFIG = Path("configs/labels_v2.yaml")
DEFAULT_PROCESSED = Path("data/processed/labels_v2")
DEFAULT_REPORTS = Path("reports")
# full merged daily lake: frozen v1 + V2 ingest (later wins per SECID)
DEFAULT_DAILY = [
    Path("data/raw/moex_iss/daily/RUN-20261128-211210-3fe426b"),
    Path("data/raw/moex_iss_v2/RUN-20261130-214437-b199927/daily"),
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="T3: daily triple-barrier labels for the V2 front universe.")
    parser.add_argument("--run-id", default=None,
                        help="RUN-YYYYMMDD-HHMMSS-<sha7> (default: now)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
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
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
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
