"""CLI for the V2 ISS ingest pipeline (PROJECT_PLAN_V2, T2).

Usage (project root, via scripts/run.ps1):
    .\\scripts\\run.ps1 scripts\\ingest_front.py --config configs/ingest_v2.yaml \\
        --stage resolve,daily,specs,front,candles,qa \\
        [--out data/raw/moex_iss_v2] [--run-id RUN-...] [--dry-run] \\
        [--limit-daily N] [--limit-candles N] [--no-reuse-daily] [--stop-on-error]

Every stage is runnable with ``--dry-run`` (prints the plan, no network/writes).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from nn_robot.data.ingest import make_run_id
from nn_robot.data.ingest_v2 import STAGES, IngestV2Config, IngestV2Run

DEFAULT_CONFIG = "configs/ingest_v2.yaml"
# data root: the V2 lake lands at <out>/raw/moex_iss_v2/<run_id>/
# (layout mirrors the frozen v1 lake at data/raw/moex_iss/<run_id>/).
DEFAULT_OUT = "data"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="scripts/ingest_front.py",
        description="V2 MOEX ISS ingest for the rolling front universe "
                    "(resolve/daily/specs/front/candles/qa).",
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG,
                        help=f"path to ingest_v2 YAML (default: {DEFAULT_CONFIG})")
    parser.add_argument("--stage", default=",".join(STAGES),
                        help=f"comma-separated stages "
                             f"(allowed: {', '.join(STAGES)}; default: all)")
    parser.add_argument("--out", default=DEFAULT_OUT,
                        help=f"data root; lake written under "
                             f"<out>/raw/<lake>/<run_id> (default: {DEFAULT_OUT})")
    parser.add_argument("--lake", default=None,
                        help="lake directory name under <out>/raw/ "
                             "(default: config 'lake', moex_iss_v2; the T1/A5 "
                             "daily re-ingest uses --lake moex_iss_v3)")
    parser.add_argument("--daily-families", default=None,
                        help="comma-separated families for the daily stage "
                             "(default: config 'daily_families'; empty string "
                             "= all families -> full daily re-ingest)")
    parser.add_argument("--run-id", default=None,
                        help="RUN-YYYYMMDD-HHMMSS-<sha7>; auto-generated when omitted")
    parser.add_argument("--dry-run", action="store_true",
                        help="plan the stage(s) without network or writes")
    parser.add_argument("--limit-daily", type=int, default=None,
                        help="cap the number of daily contracts (smoke)")
    parser.add_argument("--limit-candles", type=int, default=None,
                        help="cap the number of candle contracts (smoke)")
    parser.add_argument("--no-reuse-daily", dest="reuse_daily",
                        action="store_false", default=None,
                        help="do not load the frozen v1 daily lake at front")
    parser.add_argument("--stop-on-error", action="store_true",
                        help="abort the whole run on the first per-contract failure")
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
    config = IngestV2Config.from_yaml(config_path)
    known = set(STAGES)
    stages = [s.strip() for s in args.stage.split(",") if s.strip()]
    unknown = [s for s in stages if s not in known]
    if unknown:
        print(f"error: unknown stages {unknown} (allowed: {', '.join(STAGES)})",
              file=sys.stderr)
        return 2
    if args.limit_daily is not None:
        config = config.model_copy(
            update={"max_candidates_daily": int(args.limit_daily)})
    if args.limit_candles is not None:
        config = config.model_copy(
            update={"max_contracts_candles": int(args.limit_candles)})
    if args.reuse_daily is not None:
        config = config.model_copy(update={"reuse_daily": args.reuse_daily})
    if args.lake is not None:
        config = config.model_copy(update={"lake": args.lake})
    if args.daily_families is not None:
        families = ([f.strip() for f in args.daily_families.split(",")
                     if f.strip()]
                    if args.daily_families else [])
        config = config.model_copy(update={"daily_families": families})

    run_id = args.run_id or make_run_id()
    run = IngestV2Run(
        config=config, run_id=run_id,
        data_root=Path(args.out),
        ref_root=Path("data"),
        dry_run=args.dry_run,
    )
    summary = run.run(stages=stages, stop_on_error=args.stop_on_error)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0 if summary["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
