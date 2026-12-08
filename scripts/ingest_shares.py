"""CLI for the S0 shares (MOEX TQBR) ingest pipeline (PLAN-20261207c-shares).

Usage (project root, via scripts/run.ps1):
    .\\scripts\\run.ps1 scripts\\ingest_shares.py --config configs/ingest_shares.yaml \\
        --stage resolve,daily,candles,qa \\
        [--out data] [--run-id RUN-...] [--dry-run] \\
        [--limit-daily N] [--limit-candles N] [--stop-on-error]

Every stage is runnable with ``--dry-run`` (prints the plan, no network/writes).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from nn_robot.data.ingest import make_run_id
from nn_robot.data.ingest_shares import SharesIngestConfig, SharesIngestRun

DEFAULT_CONFIG = "configs/ingest_shares.yaml"
DEFAULT_OUT = "data"
# lake lands at <out>/raw/moex_shares/<run_id>/


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="scripts/ingest_shares.py",
        description="MOEX TQBR shares ingest for wave S0 "
                    "(resolve/daily/candles/qa).",
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG,
                        help=f"path to ingest_shares YAML "
                             f"(default: {DEFAULT_CONFIG})")
    parser.add_argument("--stage", default=",".join(SharesIngestRun.STAGES),
                        help="comma-separated stages (allowed: "
                             f"{', '.join(SharesIngestRun.STAGES)}; "
                             "default: all)")
    parser.add_argument("--out", default=DEFAULT_OUT,
                        help="data root; lake written under "
                             f"<out>/raw/<lake>/<run_id> (default: {DEFAULT_OUT})")
    parser.add_argument("--run-id", default=None,
                        help="RUN-YYYYMMDD-HHMMSS-<sha7>; auto-generated when omitted")
    parser.add_argument("--dry-run", action="store_true",
                        help="plan the stage(s) without network or writes")
    parser.add_argument("--limit-daily", type=int, default=None,
                        help="cap the number of daily secids (smoke)")
    parser.add_argument("--limit-candles", type=int, default=None,
                        help="cap the number of candle secids (smoke)")
    parser.add_argument("--max-workers", type=int, default=None,
                        help="parallel 1m-candle sessions "
                             "(default: config max_workers, 1 if unset)",
                        )
    parser.add_argument("--stop-on-error", action="store_true",
                        help="abort the whole run on the first per-secid failure")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)
    config_path = Path(args.config)
    if not config_path.is_file():
        print(f"error: config not found: {config_path}", file=sys.stderr)
        return 2
    config = SharesIngestConfig.from_yaml(config_path)
    known = set(SharesIngestRun.STAGES)
    stages = [s.strip() for s in args.stage.split(",") if s.strip()]
    unknown = [s for s in stages if s not in known]
    if unknown:
        print(f"error: unknown stages {unknown} "
              f"(allowed: {', '.join(SharesIngestRun.STAGES)})", file=sys.stderr)
        return 2
    if args.limit_candles is not None:
        config = config.model_copy(
            update={"max_candles_securities": int(args.limit_candles)})
    if args.max_workers is not None:
        config = config.model_copy(update={"max_workers": int(args.max_workers)})
    run_id = args.run_id or make_run_id()
    run = SharesIngestRun(
        config=config, run_id=run_id,
        data_root=Path(args.out),
        ref_root=Path("data"),
        dry_run=args.dry_run,
        limit_daily=args.limit_daily,
    )
    summary = run.run(stages=stages, stop_on_error=args.stop_on_error)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0 if summary["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
