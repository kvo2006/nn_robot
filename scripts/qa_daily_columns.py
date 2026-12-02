"""QA for the enriched daily columns of a MOEX ISS daily RUN (PLAN T1/A5).

Checks that every enriched daily column (SETTLEPRICE, WAPRICE, NUMTRADES,
OPENPOSITIONVALUE) is present in >=99% of the ``daily/<SECID>.parquet`` files
and that its row-weighted NaN share is <=1% (T1 acceptance). Optionally cross
checks that all distinct front contracts of a ``front_calendar.parquet`` are
covered by the daily lake (the "523/523" acceptance).

Usage (project root, via scripts/run.ps1):
    .\\scripts\\run.ps1 scripts\\qa_daily_columns.py --daily data/raw/moex_iss_v3/<RUN>/daily
        [--front data/reference/front_v2/RUN-20261130-214437-b199927/front_calendar.parquet]
        [--out reports/ingest_v2]

Writes a JSON + Markdown report under ``<out>/<run_id>/`` and appends one
JSONL record to ``logs/ingest_v2/<run_id>.daily_columns_qa.jsonl``. Read-only
over the daily lake; exit code 0 = PASS, 1 = FAIL.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from nn_robot.data.ingest_v2 import daily_columns_qa

DEFAULT_OUT = "reports/ingest_v2"
DEFAULT_LOGS = "logs/ingest_v2"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="scripts/qa_daily_columns.py",
        description="QA enriched daily columns of a MOEX ISS daily RUN (T1/A5).",
    )
    parser.add_argument("--daily", required=True,
                        help="daily lake dir, e.g. data/raw/moex_iss_v3/<RUN>/daily")
    parser.add_argument("--front", default=None,
                        help="optional front_calendar.parquet for the "
                             "front-contract coverage check (523/523)")
    parser.add_argument("--out", default=DEFAULT_OUT,
                        help=f"reports root (default: {DEFAULT_OUT})")
    parser.add_argument("--logs", default=DEFAULT_LOGS,
                        help=f"logs root (default: {DEFAULT_LOGS})")
    return parser.parse_args(argv)


def _front_missing(qa: dict, front_path: Path) -> dict:
    """Distinct front secids absent from the daily lake (deterministic)."""
    front = pd.read_parquet(front_path)
    if not len(front) or "secid" not in front.columns:
        return {"checked": False, "message": "empty/unreadable front calendar",
                "missing": [], "contracts": 0}
    want = sorted(s for s in front["secid"].dropna().astype(str).unique() if s)
    have = {p.stem for p in Path(qa["daily_dir"]).glob("*.parquet")}
    missing = sorted(s for s in want if s not in have)
    return {"checked": True, "contracts": len(want),
            "covered": len(want) - len(missing), "missing": missing}


def _render_md(qa: dict, front: dict) -> str:
    lines = [f"# Daily columns QA — `{Path(qa['daily_dir']).parent.name}`", ""]
    lines += [
        f"- daily dir: `{qa['daily_dir']}`",
        f"- contracts: {qa['contracts']}",
        f"- total rows: {qa['rows_total']:,} "
        f"(trading-day rows: {qa.get('rows_traded', 0):,})",
        f"- thresholds: presence >= {qa['contracts_min']:.0%}, "
        f"NaN on trading rows <= {qa['nan_max']:.1%}",
        "",
        "| column | presence | NaN frac | NaN (traded) | rows | NaN | PASS |",
        "|---|---|---|---|---|---|---|",
    ]
    for col, st in qa["columns"].items():
        lines.append(
            f"| {col} | {st['presence']:.2%} | {st['nan_frac']:.2%} "
            f"| {st['nan_frac_traded']:.2%} | {st['n_total']:,} "
            f"| {st['n_nan']:,} | {'PASS' if st['pass'] else 'FAIL'} |")
    lines += [
        "",
        f"- NaN fraction, all enriched columns: {qa['nan_frac_all']:.2%} "
        f"(on trading rows: {qa.get('nan_frac_all_traded', 0.0):.2%})",
        "- NaN on zero-volume days is a market-data fact (no trades -> no "
        "WAPRICE), not a pipeline gap; the gate uses the trading-day NaN.",
    ]
    if front.get("checked"):
        lines += [
            "",
            f"- front contracts: {front['contracts']} "
            f"({front['covered']} covered, {len(front['missing'])} missing)",
        ]
        if front["missing"]:
            lines += ["- missing front secids: " + ", ".join(front["missing"])]
    if qa["read_errors"]:
        lines += ["", "unreadable files:"] + [f"- {e}" for e in qa["read_errors"]]
    lines += [f"\n**Overall: {'PASS' if qa['pass'] else 'FAIL'}**", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    daily = Path(args.daily)
    if not daily.is_dir():
        print(f"error: daily dir not found: {daily}", file=sys.stderr)
        return 2
    qa = daily_columns_qa(daily)
    front = _front_missing(qa, Path(args.front)) if args.front else {
        "checked": False}
    ok = bool(qa["pass"] and (not front.get("checked")
                              or not front["missing"]))

    run_id = daily.parent.name
    out_dir = Path(args.out) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "daily_columns_qa.json").write_text(
        json.dumps({**qa, "front": front}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    (out_dir / "daily_columns_qa.md").write_text(
        _render_md(qa, front), encoding="utf-8")

    log_dir = Path(args.logs)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{run_id}.daily_columns_qa.jsonl").open(
        "a", encoding="utf-8").write(json.dumps({
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id, "artifact": "daily_columns_qa", "pass": ok,
            "summary": {"contracts": qa["contracts"],
                        "rows_total": qa["rows_total"],
                        "rows_traded": qa["rows_traded"],
                        "nan_frac_all": qa["nan_frac_all"],
                        "nan_frac_all_traded": qa["nan_frac_all_traded"],
                        "read_errors": len(qa["read_errors"]),
                        "columns": {c: s["pass"] for c, s
                                    in qa["columns"].items()},
                        "front": front},
        }, ensure_ascii=False) + "\n")

    print(json.dumps({"pass": ok, "qa": qa, "front": front,
                      "report": str(out_dir / "daily_columns_qa.json")},
                     ensure_ascii=False, indent=2, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
