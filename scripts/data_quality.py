"""Run data-quality checks Q1-Q10 over one run directory (data-ingest-cycle2 §7).

Reads the data lake layout from §4 for ``--run-id``:

    <data-root>/securities/<run_id>/securities.parquet
    <data-root>/specs/<run_id>/<SECID>.json
    <data-root>/daily/<run_id>/<SECID>.parquet
    <data-root>/candles/<run_id>/<SECID>/1m.parquet

Writes a ``quality.json`` next to each dataset and an aggregate
``reports/data-quality-<run_id>.{json,md}``. Exit code is 1 iff any *blocking*
check (Q1/Q2/Q6/Q10) FAILs; WARN never blocks (§7). ``Q10`` schema mismatches
raise and fail the run loudly (schema stability must break the pipeline, not
be ignored).

Usage:  .\\scripts\\run.ps1 scripts\\data_quality.py --run-id RUN-...
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from nn_robot.data import transport as tr
from nn_robot.data.quality import (
    DEFAULT_SESSION_TZ,
    CheckResult,
    QualityError,
    SessionSchedule,
    build_report,
    check_q6,
    check_q7,
    check_q8,
    check_q9,
    check_q4,
    dataset_overall_status,
    render_markdown,
    run_dataset_checks,
    summarize_status,
    to_jsonable,
)
from nn_robot.data.universe import iter_spec_files

logger = logging.getLogger("data_quality")
PROJECT_ROOT = tr.PROJECT_ROOT

# Relative lake layout under <data-root> (spec §4).
DATA_ROOT_DEFAULT = PROJECT_ROOT / "data" / "raw" / "moex_iss"
REPORTS_DIR_DEFAULT = PROJECT_ROOT / "reports"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Data quality Q1-Q10 checks over a run (data-ingest-cycle2 §7)."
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
        "--session-timezone",
        default=DEFAULT_SESSION_TZ,
        help="trading-session timezone for the Q3 schedule (default Europe/Moscow)",
    )
    parser.add_argument("--verbose", action="store_true", help="INFO logs to stderr")
    return parser.parse_args(argv)


def iter_datasets(data_root: Path, run_id: str) -> list[dict[str, Any]]:
    """Discover per-run datasets in the lake (spec §4)."""
    datasets: list[dict[str, Any]] = []
    securities_dir = data_root / "securities" / run_id
    security_file = securities_dir / "securities.parquet"
    if security_file.is_file():
        datasets.append({
            "dataset_id": "securities", "kind": "securities",
            "path": security_file, "out_dir": securities_dir,
        })
    for child in sorted((data_root / "daily" / run_id).glob("*.parquet")):
        datasets.append({
            "dataset_id": f"daily/{child.stem}", "kind": "daily",
            "path": child, "out_dir": child.parent,
        })
    for child in sorted((data_root / "candles" / run_id).glob("*/1m.parquet")):
        datasets.append({
            "dataset_id": f"candles/{child.parent.name}", "kind": "candles",
            "path": child, "out_dir": child.parent,
        })
    return datasets


def load_specs(data_root: Path, run_id: str) -> dict[str, dict[str, Any]]:
    specs_dir = data_root / "specs" / run_id
    out: dict[str, dict[str, Any]] = {}
    if not specs_dir.is_dir():
        return out
    for path in iter_spec_files(specs_dir):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            logger.warning("unparseable spec %s: %s", path.name, exc)
            continue
        out[path.stem] = data if isinstance(data, dict) else {}
    return out


def run_quality(
    run_id: str,
    data_root: Path,
    reports_dir: Path,
    *,
    session_timezone: str = DEFAULT_SESSION_TZ,
    write_json: bool = True,
) -> dict[str, Any]:
    """Run all checks; persist quality.json per dataset + aggregate reports.

    Returns the aggregate report. Raises ``QualityError`` on a Q10 schema
    mismatch (fail-fast per spec).
    """
    data_root = Path(data_root)
    reports_dir = Path(reports_dir)
    schedule = SessionSchedule(timezone=session_timezone)

    datasets = iter_datasets(data_root, run_id)
    if not datasets:
        raise FileNotFoundError(f"no datasets found for run {run_id!r} under {data_root}")

    per_dataset: dict[str, dict[str, Any]] = {}
    by_dir: dict[Path, dict[str, dict[str, Any]]] = {}
    for item in datasets:
        df = pd.read_parquet(item["path"])
        checks = run_dataset_checks(
            df, kind=item["kind"], dataset_id=item["dataset_id"], schedule=schedule
        )
        overall = dataset_overall_status(checks)
        per_dataset[item["dataset_id"]] = checks  # build_report converts to JSON
        converted = {
            "status": overall,
            "checks": {qid: to_jsonable(res) for qid, res in checks.items()},
        }
        # daily parquet files live flat in one directory: same per-directory
        # quality.json collects all contracts of that dataset directory.
        out_dir = item["out_dir"]
        by_dir.setdefault(out_dir, {})[item["dataset_id"]] = converted
        logger.info(
            "%s %s: %s (%d rows)",
            item["dataset_id"], item["kind"], overall, len(df),
        )

    if write_json:
        for out_dir, group in sorted(by_dir.items(), key=lambda kv: str(kv[0])):
            _write_quality_json(out_dir, run_id, group)

    # --- summary checks -------------------------------------------------------
    time_series: dict[str, pd.DataFrame] = {}
    contracts_rows: list[dict[str, Any]] = []
    data_contracts: dict[str, tuple[Any, Any]] = {}
    live_secids: set[str] = set()

    securities_df: pd.DataFrame = pd.DataFrame()
    for item in datasets:
        df = pd.read_parquet(item["path"])
        if item["kind"] in ("candles", "daily"):
            time_series[item["dataset_id"]] = df
            secid = item["path"].parent.name if item["kind"] == "candles" else item["path"].stem
            if item["kind"] == "daily":
                dates = pd.to_datetime(df["TRADEDATE"], errors="coerce").dropna()
                if len(dates):
                    data_contracts[secid] = (dates.min().date(), dates.max().date())
        elif item["kind"] == "securities":
            securities_df = df
            if "SECID" in df.columns:
                live_secids = set(df["SECID"].dropna().astype(str))
    specs = load_specs(data_root, run_id)

    # Q7 index: FRSTTRADE/LASTTRADEDATE from listing+specs, data range from daily.
    all_contracts = sorted(set(data_contracts) | set(live_secids) | set(specs))
    info: dict[str, dict[str, Any]] = {}
    if "SECID" in securities_df.columns:
        for _, row in securities_df.iterrows():
            info[str(row["SECID"])] = {
                "ASSETCODE": row.get("ASSETCODE"),
                "FRSTTRADE": row.get("FRSTTRADE"),
                "LASTTRADEDATE": row.get("LASTTRADEDATE"),
            }
    for secid, sp in specs.items():
        info.setdefault(secid, {}).update(
            {"ASSETCODE": sp.get("ASSETCODE"), "FRSTTRADE": sp.get("FRSTTRADE"),
             "LASTTRADEDATE": sp.get("LASTTRADEDATE")}
        )
    for secid in all_contracts:
        lo, hi = data_contracts.get(secid, (None, None))
        meta = info.get(secid, {})
        contracts_rows.append({
            "SECID": secid,
            "ASSETCODE": meta.get("ASSETCODE"),
            "FRSTTRADE": meta.get("FRSTTRADE"),
            "LASTTRADEDATE": meta.get("LASTTRADEDATE"),
            "data_min": lo,
            "data_max": hi,
        })
    contracts = pd.DataFrame(contracts_rows)
    summary: dict[str, Any] = {
        "Q4": check_q4(time_series, schedule=schedule),
        "Q6": _q6_from_evidence(data_root, run_id),  # from ingest pass-4 evidence
        "Q7": check_q7(contracts),
        "Q8": check_q8(live_secids, data_contracts),
        "Q9": check_q9(),
    }

    report = build_report(run_id, per_dataset, summary)
    # Aggregate status drives the CLI / exit code (spec §7). FAIL iff any
    # per-dataset OR summary-level blocking check FAILs; Q6 is summary-only, so
    # a corrupted/crossed feed must fail the run (A2 F1). WARN never blocks.
    _status, failures = summarize_status(per_dataset, summary)
    report["_status"] = _status
    if write_json:
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / f"data-quality-{run_id}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        (reports_dir / f"data-quality-{run_id}.md").write_text(
            render_markdown(report) + "\n", encoding="utf-8"
        )
    logger.info("aggregate status: %s; failing: %s", _status, failures)
    return report


def _write_quality_json(
    out_dir: Path, run_id: str, group: dict[str, dict[str, Any]]
) -> None:
    """Write the per-directory ``quality.json`` (spec §4/§7).

    For flat dataset directories (daily/<run_id>) the file collects every
    dataset in that directory: ``{run_id, datasets: {...}}`` - same shape as
    the aggregate report.
    """
    out_dir = Path(out_dir)
    payload = {"run_id": run_id, "datasets": group}
    target = out_dir / "quality.json"
    if target.exists():
        logger.warning("overwriting %s", target)  # quality.json is derived, not raw
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
                      encoding="utf-8")


def _q6_from_evidence(data_root: Path, run_id: str) -> CheckResult:
    """Q6 (ISS vs T-Invest crosscheck) over Pass-4 evidence.

    Evidence parquets live in ``data/raw/moex_iss/crosscheck/<run_id>/*.parquet``
    with columns ``[begin, iss_open, iss_high, iss_low, iss_close, tinkoff_open,
    tinkoff_high, tinkoff_low, tinkoff_close, diff_pct]`` (written by ingest
    pass 4). Each sample is a composite "same tape" check via :func:`check_q6`
    (ADR-0009); the aggregate FAILs if any sample FAILs. With no evidence the
    check is PASS with the 'absent (optional)' note, matching spec §7 for runs
    without ``--crosscheck``.
    """
    evidence_dir = data_root / "crosscheck" / run_id
    files = sorted(evidence_dir.glob("*.parquet")) if evidence_dir.is_dir() else []
    if not files:
        return check_q6(None)  # absent (optional): PASS
    per_sample: list[tuple[str, CheckResult]] = []
    total_common = 0
    worst_diff = 0.0
    for path in files:
        ev = pd.read_parquet(path)
        label = path.stem  # e.g. SiZ6-2026
        if ev.empty:
            per_sample.append((label, check_q6(None)))
            continue
        result = check_q6(ev)
        per_sample.append((label, result))
        total_common += int(result.metrics.get("n_common", 0))
        m = result.metrics.get("max_diff_pct")
        if m is not None:
            worst_diff = max(worst_diff, float(m))
    status = "FAIL" if any(r.status == "FAIL" for _, r in per_sample) else "PASS"
    by_sample = {
        label: {"status": r.status, **{k: v for k, v in r.metrics.items()}}
        for label, r in per_sample
    }
    metrics: dict[str, Any] = {
        "n_samples": len(per_sample),
        "n_common_total": total_common,
        "max_abs_diff_pct": round(worst_diff, 6) if worst_diff else None,
        "by_sample": by_sample,
    }
    evidence: dict[str, Any] | None = None
    if status == "FAIL":
        evidence = {
            label: r.evidence
            for label, r in per_sample
            if r.status == "FAIL" and r.evidence is not None
        }
    return CheckResult("Q6", status, metrics, evidence)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    data_root = Path(args.data_root) if args.data_root else DATA_ROOT_DEFAULT
    reports_dir = Path(args.reports_dir) if args.reports_dir else REPORTS_DIR_DEFAULT
    try:
        report = run_quality(
            args.run_id,
            data_root,
            reports_dir,
            session_timezone=args.session_timezone,
        )
    except QualityError as exc:
        print(f"FAIL: Q10 schema mismatch: {exc}", file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"data quality: {report['_status']} for run {args.run_id}")
    return 0 if report["_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
