"""CLI for the ADR-0022 forward order-book/tape collection.

Usage (project root, via scripts/run.ps1):
    .\\scripts\\run.ps1 scripts\\collect_orderbook.py --date today \\
        --config configs/forward_collect.yaml \\
        [--out-root data/raw/forward] [--run-id RUN-...] [--dry-run] \\
        [--prune] [--retention-days 180] [--no-check-calendar]

Every mode is ``--dry-run``-able (prints the plan, no network/writes). Live
scheduling (a daily OS/CI job at 18:44 MSK) is NOT part of this script; the
orchestrator owns it. The token is read from env (``.env`` via the runner);
this script never sees or logs a token value. Dry-run resolves *nothing*
from the network: the front resolution is deferred to the live run.

Exit codes: 0 ok/skipped/dry-run/prune, 1 runtime/config error,
2 BLOCKED (front resolution or trading-calendar uncertainty), 3 QA gate failed.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path

from nn_robot.data import transport as tr
from nn_robot.data.forward_collect import (
    ForwardCollectConfig,
    ForwardCollector,
    FrontResolutionError,
    QAFailure,
    load_families,
)
from nn_robot.data.ingest import make_run_id
from nn_robot.data.tinkoff_rest import TinkoffRestClient

DEFAULT_CONFIG = "configs/forward_collect.yaml"
DEFAULT_OUT_ROOT = "data/raw/forward"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="scripts/collect_orderbook.py",
        description="Daily forward order-book (10/20/50) + tape collection "
                    "over 18:45-18:58 MSK for MOEX FORTS fronts (ADR-0022, "
                    "read-only contour, no orders).",
    )
    parser.add_argument("--date", default="today",
                        help="YYYY-MM-DD or 'today' (default: today, MSK)")
    parser.add_argument("--config", default=DEFAULT_CONFIG,
                        help=f"forward_collect YAML (default: {DEFAULT_CONFIG})")
    parser.add_argument("--families-config", default=None,
                        help="universe_v2 YAML with the 'families' source "
                             "(default: configs/universe_v2.yaml)")
    parser.add_argument("--out-root", default=DEFAULT_OUT_ROOT,
                        help=f"partition root; day dir <out-root>/<date> "
                             f"(default: {DEFAULT_OUT_ROOT})")
    parser.add_argument("--run-id", default=None,
                        help="RUN-YYYYMMDD-HHMMSS-<sha7>; auto when omitted")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan only: no network, no writes")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--prune", action="store_true",
                        help="remove day partitions older than retention_days "
                             "after a successful run (or standalone with "
                             "--dry-run)")
    parser.add_argument("--retention-days", type=int, default=None,
                        help="override retention_days for --prune")
    parser.add_argument("--no-check-calendar", action="store_true",
                        help="assume the date is a trading day (skip the MOEX "
                             "trading-calendar HTTP check; use only for "
                             "replay/backfill)")
    return parser.parse_args(argv)


def _resolve_date(value: str) -> date:
    if value == "today":
        return date.today()
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise SystemExit(f"invalid --date {value!r}: expected YYYY-MM-DD or "
                         f"'today' ({exc})") from exc


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger = logging.getLogger("collect_orderbook")
    day = _resolve_date(args.date)

    config_path = Path(args.config)
    if not config_path.is_file():
        print(f"ERROR: config not found: {config_path}", file=sys.stderr)
        return 1
    try:
        cfg = ForwardCollectConfig.from_yaml(config_path)
        if args.retention_days is not None:
            cfg = replace(cfg, retention_days=max(1, int(args.retention_days)))
        families = load_families(args.families_config)
    except (ValueError, OSError, KeyError) as exc:
        print(f"ERROR: config/families: {exc}", file=sys.stderr)
        return 1

    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = tr.PROJECT_ROOT / out_root

    # Default calendar check hits MOEX ISS (public, no token) with a local
    # daily-lake fallback (ADR-0024). Inject a constant True only when the
    # operator explicitly opts out (replay).
    check_trading_day = (lambda d: True) if args.no_check_calendar else None
    fallback_lake_root = None
    if check_trading_day is None and cfg.calendar_fallback_enabled \
            and cfg.daily_lake_root:
        fallback_lake_root = tr.PROJECT_ROOT / cfg.daily_lake_root

    try:
        if args.dry_run:
            # No network: use a stub market-data client that is never called.
            collector = ForwardCollector(
                cfg, _StubClient(), families=families,
                check_trading_day=lambda d: True,
                clock=lambda: datetime.now(timezone.utc), out_root=out_root,
            )
            report = collector.run(day, dry_run=True)
            print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
            if report.get("status") == "dry-run":
                print("NOTE: dry-run does not resolve fronts (no network); "
                      "front resolution runs live.", file=sys.stderr)
            if args.prune:
                removed = collector.prune(today=day, dry_run=True)
                print(f"would prune {len(removed)} day partition(s) "
                      f"(retention {cfg.retention_days} d)")
            return 0

        # Live run: the read-only T-Invest client (token from env; fail-fast).
        client = TinkoffRestClient()
        collector = ForwardCollector(cfg, client, families=families,
                                     check_trading_day=check_trading_day,
                                     out_root=out_root,
                                     fallback_lake_root=fallback_lake_root)
        run_id = args.run_id or make_run_id()
        report = collector.run(day, run_id=run_id)
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        if args.prune:
            removed = collector.prune(today=day, dry_run=False)
            print(f"pruned {len(removed)} day partition(s)")
        return 0
    except FrontResolutionError as exc:
        print(f"BLOCKED (front resolution): {exc}", file=sys.stderr)
        return 2
    except QAFailure as exc:
        print(f"QA GATE FAILED: {exc}", file=sys.stderr)
        return 3
    except tr.DataError as exc:
        # trading-calendar uncertainty / budget conflict -> BLOCKED (stop, do
        # not guess). FrontResolutionError and QAFailure are handled above.
        print(f"BLOCKED (data uncertainty): {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - top-level CLI guard
        logger.exception("collect_orderbook failed")
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


class _StubClient:
    """Market-data client used only in dry-run mode (never called by run())."""

    def get_instruments_futures(self) -> None:
        raise AssertionError("dry-run must not touch the market-data client")

    def get_orderbook_md(self, figi: str, depth: int) -> None:
        raise AssertionError("dry-run must not touch the market-data client")

    def get_last_trades(self, figi: str, from_utc, to_utc, limit: int = 1000) -> None:
        raise AssertionError("dry-run must not touch the market-data client")


if __name__ == "__main__":
    raise SystemExit(main())
