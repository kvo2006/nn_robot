"""Build the universe snapshot for one run (data-ingest-cycle2 §8).

Reads ``securities.parquet`` (live FORTS listing), ``specs/<SECID>.json`` and
``daily/<SECID>.parquet`` under ``--data-root`` for ``--run-id`` and writes:

    reports/universe-<run_id>.csv   (per-contract table, §8 columns)
    reports/universe-<run_id>.md    (tradable/excluded/deferred report)

Deterministic in its data (no randomness, no network).

Usage:  .\\scripts\\run.ps1 scripts\\universe_snapshot.py --run-id RUN-...
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from nn_robot.data import transport as tr
from nn_robot.data.universe import (
    DEFERRED_CRITERIA,
    REQUIRED_REPORT_COLUMNS,
    UniverseConfig,
    build_universe_snapshot,
    iter_spec_files,
    render_universe_markdown,
)

logger = logging.getLogger("universe_snapshot")
PROJECT_ROOT = tr.PROJECT_ROOT
DATA_ROOT_DEFAULT = PROJECT_ROOT / "data" / "raw" / "moex_iss"
REPORTS_DIR_DEFAULT = PROJECT_ROOT / "reports"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Universe snapshot for a run (data-ingest-cycle2 §8)."
    )
    parser.add_argument("--run-id", required=True, help="RUN-YYYYMMDD-HHMMSS-<sha7>")
    parser.add_argument(
        "--data-root",
        default=None,
        type=Path,
        help="moex_iss lake root (default: <project>/data/raw/moex_iss)",
    )
    parser.add_argument(
        "--reports-dir",
        default=None,
        type=Path,
        help="output reports dir (default: <project>/reports)",
    )
    parser.add_argument(
        "--reference-date",
        default=None,
        help="as-of date for days-to-expiry (default: inferred from data)",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _as_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise SystemExit(f"invalid --reference-date {value!r}: {exc}") from exc


def load_lake(data_root: Path, run_id: str) -> tuple[
    pd.DataFrame | None, dict[str, pd.DataFrame], dict[str, dict[str, Any]], dict[str, Any]
]:
    """Load securities / daily / specs for a run. Returns (securities, daily, specs, meta)."""
    data_root = Path(data_root)
    securities_df: pd.DataFrame | None = None
    sec_file = data_root / "securities" / run_id / "securities.parquet"
    if sec_file.is_file():
        securities_df = pd.read_parquet(sec_file)

    daily: dict[str, pd.DataFrame] = {}
    for path in sorted((data_root / "daily" / run_id).glob("*.parquet")):
        daily[path.stem] = pd.read_parquet(path)

    specs: dict[str, dict[str, Any]] = {}
    for path in iter_spec_files(data_root / "specs" / run_id):
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            logger.warning("unparseable spec %s: %s", path.name, exc)
            continue
        specs[path.stem] = loaded if isinstance(loaded, dict) else {}

    meta = {"run_id": run_id, "securities": sec_file.is_file(),
            "n_daily": len(daily), "n_specs": len(specs)}
    return securities_df, daily, specs, meta


def _csv_safe(value: Any) -> Any:
    """Serialize nested containers (per-year dicts, deferred lists) for CSV."""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, default=str)
    if isinstance(value, (date, pd.Timestamp)):
        return pd.Timestamp(value).date().isoformat() if isinstance(value, pd.Timestamp) else value.isoformat()
    return value


def run_universe(
    run_id: str,
    data_root: Path,
    reports_dir: Path,
    *,
    reference_date: date | None = None,
    config: UniverseConfig | None = None,
) -> dict[str, Any]:
    """Build the snapshot and write reports/universe-<run_id>.{csv,md}."""
    data_root = Path(data_root)
    reports_dir = Path(reports_dir)
    securities_df, daily, specs, meta = load_lake(data_root, run_id)
    df = build_universe_snapshot(
        securities_df, daily, specs, reference_date=reference_date, config=config
    )
    meta["n_contracts"] = int(len(df))
    meta["n_tradable"] = int(df["tradable"].sum()) if len(df) else 0
    meta["clusters"] = sorted(set(df["cluster"])) if len(df) else []

    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / f"universe-{run_id}.csv"
    md_path = reports_dir / f"universe-{run_id}.md"
    csv_df = df.copy()
    for col in ("median_turnover_rub_per_year", "deferred"):
        if col in csv_df.columns:
            csv_df[col] = csv_df[col].map(_csv_safe)
    csv_df.to_csv(csv_path, index=False)
    (md_path).write_text(render_universe_markdown(df, run_id) + "\n", encoding="utf-8")
    meta["reports"] = [str(csv_path.relative_to(PROJECT_ROOT)),
                       str(md_path.relative_to(PROJECT_ROOT))]
    logger.info(
        "universe snapshot: %d contracts, %d tradable (run %s)",
        len(df), meta["n_tradable"], run_id,
    )
    meta["deferred"] = DEFERRED_CRITERIA
    return {"universe": meta}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    data_root = Path(args.data_root) if args.data_root else DATA_ROOT_DEFAULT
    reports_dir = Path(args.reports_dir) if args.reports_dir else REPORTS_DIR_DEFAULT
    reference = _as_date(args.reference_date)
    try:
        run_universe(args.run_id, data_root, reports_dir, reference_date=reference)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"universe snapshot written for run {args.run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
