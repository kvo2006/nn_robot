"""CLI: T-F1A dividend ingest (T-Invest GetDividends) -> data/raw/dividends/.

Reads the frozen panel secid list (read-only), maps panel secid -> figi via
MOEX equity shares (TQBR/SMAL), fetches dividends 2019-01-01..2026-12-31 per
mapped name, and writes a RUN-* store (dividends.parquet / manifest.json /
run.json / coverage.json) plus a report copy under reports/.

CPU + network only. Never touches data/reference, never commits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from nn_robot.data import dividends
from nn_robot.data.tinkoff_rest import TinkoffRestClient
from nn_robot.data.transport import PROJECT_ROOT, sha256_file

DEFAULT_PANEL = (
    "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
)
DEFAULT_OUT_ROOT = "data/raw/dividends"


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="T-F1A dividend store ingest")
    ap.add_argument("--panel", default=DEFAULT_PANEL,
                    help="frozen panel parquet (secid column); default frozen")
    ap.add_argument("--out-root", default=DEFAULT_OUT_ROOT,
                    help="base dir for RUN-* stores")
    ap.add_argument("--report", default=None,
                    help="report path; default reports/dividends-ingest-<run>.json")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    panel_path = Path(args.panel)
    if not panel_path.is_absolute():
        panel_path = PROJECT_ROOT / panel_path
    panel = pd.read_parquet(panel_path, columns=["secid"])
    panel_secids = sorted(set(panel["secid"].astype(str)))
    panel_sha = sha256_file(panel_path)

    client = TinkoffRestClient()
    shares = dividends.load_shares_moex(client)
    matched = shares[shares["ticker"].isin(panel_secids)].copy()
    matched = matched[["ticker", "figi", "classCode"]].reset_index(drop=True)

    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = PROJECT_ROOT / out_root

    summary = dividends.ingest_dividends(
        out_root,
        matched,
        client=client,
        n_panel_secids=len(panel_secids),
        throttle_s=0.25,
    )

    run_id = summary["run_id"]
    report_path = (
        Path(args.report) if args.report
        else PROJECT_ROOT / "reports" / f"dividends-ingest-{run_id}.json"
    )
    report = {
        "run_id": run_id,
        "store_root": summary["store_root"],
        "panel": str(panel_path),
        "panel_sha256": panel_sha,
        "n_panel_secids": len(panel_secids),
        "coverage": {
            "n_matched": summary["n_matched"],
            "n_with_ge1_event": summary["n_with_divs"],
            "n_with_ge3_events": summary["n_with_ge3_events"],
            "gate_coverage_ok": summary["gate_coverage_ok"],
            "per_class_code_hist": summary["per_class_code_hist"],
        },
        "rows": summary["rows"],
        "dividends_parquet_sha256": summary["sha256"],
        "window": "2019-01-01T00:00:00Z..2026-12-31T00:00:00Z",
        "source": "T-Invest GetDividends",
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"store : {summary['store_root']}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
