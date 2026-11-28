"""CLI for the ingest pipeline (data-ingest-cycle2 §9, T-2a).

Usage (from the project root via the project runner):
    .\\scripts\\run.ps1 scripts\\ingest.py --config configs\\ingest.yaml [--run-id RUN-...]
        [--passes 0,1,2,3] [--crosscheck] [--stop-on-error]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from nn_robot.data.ingest import IngestConfig, IngestRun, make_run_id

DEFAULT_CONFIG = "configs/ingest.yaml"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="scripts/ingest.py",
        description="MOEX FORTS history ingest from MOEX ISS (cycle 2, T-2a).",
    )
    parser.add_argument(
        "--config", default=DEFAULT_CONFIG,
        help=f"path to ingest YAML config (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--run-id", default=None,
        help="RUN-YYYYMMDD-HHMMSS-<sha7>; auto-generated when omitted",
    )
    parser.add_argument(
        "--passes", default="0,1,2,3",
        help="comma-separated pass numbers to run (0..4; default: 0,1,2,3)",
    )
    parser.add_argument(
        "--crosscheck", action="store_true",
        help="run pass 4 (ISS vs T-Invest crosscheck sample)",
    )
    parser.add_argument(
        "--stop-on-error", action="store_true",
        help="abort the whole run on the first per-contract failure",
    )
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
    config = IngestConfig.from_yaml(config_path)
    run_id = args.run_id or make_run_id()
    passes = [int(p.strip()) for p in args.passes.split(",") if p.strip()]
    run = IngestRun(config=config, run_id=run_id)
    summary = run.run(
        passes=passes,
        crosscheck=args.crosscheck,
        stop_on_error=args.stop_on_error,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0 if summary["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
