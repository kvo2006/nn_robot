"""T1: build the rolling front-contract calendar + 1m coverage report.

Usage (project root, via scripts/run.ps1):
    .\\scripts\\run.ps1 scripts\\build_front_universe.py \\
        --config configs/universe_v2.yaml \\
        [--daily-dir data/raw/moex_iss/RUN-20261128-211210-3fe426b/daily] \\
        [--candles-dir data/raw/moex_iss/RUN-20261128-211210-3fe426b/candles] \\
        [--run-id RUN-...] [--report-dir reports/front-universe]

Outputs:
- data/reference/front_v2/<run_id>/front_calendar.parquet  (+ manifest.json)
- reports/front-universe/front-<run_id>.<json|md>
- data/reference/front_v2/<run_id>/coverage_1m.parquet     (+ summary in json)

Everything is deterministic (no network, no randomness); SHA256 everywhere.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from nn_robot.data.front_v2 import (
    UniverseV2Config,
    build_front_calendar,
    config_sha256,
    coverage_report,
    load_daily_lake,
    render_front_report,
)
from nn_robot.data.ingest import make_run_id
from nn_robot.data.transport import repo_git_sha, write_manifest, sha256_file

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = Path("configs/universe_v2.yaml")
# default daily root: the V2 lake if it exists, else the merged v1 lake
DEFAULT_DAILY = [
    Path("data/raw/moex_iss/daily/RUN-20261128-211210-3fe426b"),
]
DEFAULT_CANDLES = Path("data/raw/moex_iss/candles/RUN-20261128-211210-3fe426b")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="scripts/build_front_universe.py",
        description="T1: front-contract calendar + 1m coverage (PROJECT_PLAN_V2).",
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--daily-dir", action="append", default=[],
                        help="daily lake root(s), pathed; repeatable (later wins)")
    parser.add_argument("--candles-dir", action="append", default=[],
                        help="candle lake root(s) for the 1m coverage report")
    parser.add_argument("--start", default=None,
                        help="override start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=None,
                        help="override end date (YYYY-MM-DD)")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--out", default="data/reference/front_v2",
                        help="output root (project-relative)")
    parser.add_argument("--report-dir", default="reports/front-universe")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)

    config = UniverseV2Config.from_yaml(args.config)
    run_id = args.run_id or make_run_id()

    daily_dirs = [Path(p) for p in args.daily_dir] or list(DEFAULT_DAILY)
    candle_dirs = [Path(p) for p in args.candles_dir] or [DEFAULT_CANDLES]
    out_root = Path(args.out) / run_id
    out_root.mkdir(parents=True, exist_ok=True)

    start = date.fromisoformat(args.start) if args.start else None
    end = date.fromisoformat(args.end) if args.end else None

    logger.info("loading daily lake from %s", [str(p) for p in daily_dirs])
    lake = load_daily_lake(daily_dirs)
    if not lake:
        logger.error("daily lake empty; nothing to build")
        return 2
    logger.info("lake contracts: %d", len(lake))

    # specs (BUYSELLFEE/LASTTRADEDATE) come from the securities listing + the
    # published spec json when present; else expiry falls back to observed data.
    front = build_front_calendar(
        lake, config, specs={}, start_date=start, end_date=end)
    logger.info("front rows: %d (%d families)", len(front),
                front["asset"].nunique() if len(front) else 0)

    summary = {
        "run_id": run_id,
        "git_sha": repo_git_sha(),
        "config_hash": config_sha256(config),
        "daily_dirs": [str(p) for p in daily_dirs],
        "front_rows": int(len(front)),
        "families": int(front["asset"].nunique()) if len(front) else 0,
        "distinct_contracts": int(front["secid"].nunique()) if len(front) else 0,
        "gap_days": int(front["is_gap"].sum()) if len(front) else 0,
        "start": str(front["day"].min().date()) if len(front) else None,
        "end": str(front["day"].max().date()) if len(front) else None,
    }

    # persist the front calendar
    cal_path = out_root / "front_calendar.parquet"
    front.to_parquet(cal_path, index=False)
    digest = hashlib.sha256(front.to_csv(index=False).encode("utf-8")).hexdigest()
    write_manifest(
        out_root,
        source="build_front_universe",
        dataset="front_calendar_v2",
        url="local",
        params={"config": str(args.config), "run_id": run_id},
        rows=len(front),
        min_ts=front["day"].min() if len(front) else None,
        max_ts=front["day"].max() if len(front) else None,
        sha256=digest,
        schema_version="2.0",
        git_sha=repo_git_sha(),
    )

    # 1m coverage report (may be all zeros before T2 ingest)
    coverage = coverage_report(front, candle_dirs, trading_calendar=front["day"])
    summary["coverage_rows"] = int(len(coverage))
    summary["contracts_with_1m"] = int(
        (coverage["days_with_1m"] > 0).sum()) if len(coverage) else 0
    coverage_path = out_root / "coverage_1m.parquet"
    coverage.to_parquet(coverage_path, index=False)

    # markdown report
    md = render_front_report(front, coverage, config, run_id)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"front-{run_id}.md").write_text(md, encoding="utf-8")

    # json summary + run.json
    (out_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    (report_dir / f"front-{run_id}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    (out_root / "run.json").write_text(
        json.dumps({
            "artifact": "front_calendar_v2", "run_id": run_id,
            "front_calendar.parquet": {"sha256": digest, "rows": int(len(front))},
            "coverage_1m.parquet": {"sha256": sha256_file(coverage_path),
                                    "rows": int(len(coverage))},
            "config_hash": summary["config_hash"], "git_sha": summary["git_sha"],
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    print(f"MARKDOWN: {report_dir / f'front-{run_id}.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
