"""A4 halt/auction flag runner (PLAN-20261202 section 3 A4, section 8 P2).

Reads frozen labels + the v3 daily lake, computes a per-label-row ``is_halt``
(days on which the contract has no completed bar = no trades), and scans the
1m lake for auction bars (``volume == 0`` and bars inside the configured
auction window). Writes a label-aligned ``halts.parquet`` + run/manifest/report.

    .\\scripts\\run.ps1 scripts\\a4_halts.py --run-id RUN-<id>
    .\\scripts\\run.ps1 scripts\\a4_halts.py --run-id smoke-p2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from nn_robot.data.halts_v3 import (
    HALTS_V3_SCHEMA,
    HaltsV3Config,
    auction_bar_mask,
    completed_trade_days,
    is_halt_mask,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HALTS_V3_YAML = PROJECT_ROOT / "configs" / "halts_v3.yaml"

logger = logging.getLogger("a4_halts")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=PROJECT_ROOT, timeout=10,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:  # pragma: no cover - best effort
        return None
    return None


def _meta(cfg: HaltsV3Config, run_id: str, yaml_path: Path) -> dict:
    return {
        "run_id": run_id,
        "feature_set": cfg.feature_set,
        "version": cfg.version,
        "block": cfg.block,
        "git_sha": _git_sha(),
        "config_sha256": _sha256(yaml_path),
        "code_sha256": {
            "scripts/a4_halts.py": _sha256(Path(__file__)),
            "src/nn_robot/data/halts_v3.py": _sha256(
                PROJECT_ROOT / "src" / "nn_robot" / "data" / "halts_v3.py"),
        },
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True,
                        help="artifact run id, e.g. RUN-<id> or smoke-<suffix>")
    parser.add_argument("--yaml", default=None, type=Path,
                        help="config yaml (default configs/halts_v3.yaml)")
    parser.add_argument("--no-candles-scan", action="store_true",
                        help="skip the 1m auction-bar scan (faster, CPU skip)")
    return parser.parse_args(argv)


def _scan_candles(cfg: HaltsV3Config, contracts: list[str]) -> dict:
    """Count 1m bars with volume==0 and bars inside the auction window.

    Reads only ``begin``/``volume`` (columnar), canonical v2 root first, then
    v1. Empty result means "no auction-minute price can feed any row".
    """
    roots = [Path(r) for r in cfg.candles_roots]
    n_bars = 0
    n_zero_vol = 0
    n_auction = 0
    n_with_1m = 0
    n_files = 0
    for secid in contracts:
        path = None
        for root in roots:
            cand = root / secid / "1m.parquet"
            if cand.is_file():
                path = cand
                break
        if path is None:
            continue
        n_files += 1
        frame = pd.read_parquet(path, columns=["begin", "volume"])
        n_bars += int(len(frame))
        n_with_1m += 1
        vol = pd.to_numeric(frame["volume"], errors="coerce").to_numpy()
        n_zero_vol += int((np.isfinite(vol) & (vol <= 0)).sum())
        if cfg.auction_minutes > 0:
            n_auction += int(auction_bar_mask(
                frame["begin"].to_numpy(),
                auction_utc_start=cfg.auction_utc_start,
                auction_minutes=cfg.auction_minutes))
    return {
        "contracts_with_1m": n_with_1m,
        "candle_files_read": n_files,
        "bars_1m": n_bars,
        "bars_volume_le0": n_zero_vol,
        "bars_auction_window": n_auction,
        "auction_price_rows": n_zero_vol + n_auction,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    yaml_path = Path(args.yaml) if args.yaml is not None else DEFAULT_HALTS_V3_YAML
    cfg = HaltsV3Config.from_yaml(yaml_path)

    labels_dir = Path(cfg.labels_dir)
    if not labels_dir.is_dir():
        raise SystemExit(f"labels_dir not found: {labels_dir}")
    files = sorted(labels_dir.glob("*.parquet"), key=lambda p: p.stem)
    if not files:
        raise SystemExit(f"no label parquets in {labels_dir}")
    labels = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    labels["day"] = pd.to_datetime(labels["day"], errors="coerce").dt.normalize()
    contracts = sorted(labels["contract_id"].unique())

    daily_dir = Path(cfg.daily_dir)
    rows: list[pd.DataFrame] = []
    n_missing_daily = 0
    for secid in contracts:
        gmask = (labels["contract_id"] == secid).to_numpy()
        gdays = labels.loc[gmask, "day"]
        daily_path = daily_dir / f"{secid}.parquet"
        if daily_path.is_file():
            completed = completed_trade_days(pd.read_parquet(daily_path))
            halt = is_halt_mask(completed, gdays)
        else:
            n_missing_daily += 1
            halt = np.ones(int(gmask.sum()), dtype=bool)
        rows.append(pd.DataFrame({
            "contract_id": secid,
            "day": gdays.to_numpy(dtype="datetime64[ns]"),
            "is_halt": halt,
        }))
    table = pd.concat(rows, ignore_index=True)
    if len(table) != len(labels):
        raise SystemExit(f"halts rows {len(table)} != label population {len(labels)}")
    table = table.sort_values(["contract_id", "day"], kind="stable").reset_index(drop=True)

    year = pd.DatetimeIndex(table["day"].to_numpy()).year.to_numpy()
    by_year = []
    for y in np.sort(np.unique(year)):
        m = year == y
        by_year.append({"year": int(y), "n": int(m.sum()),
                        "is_halt": int(table.loc[m, "is_halt"].sum())})

    scan = {} if args.no_candles_scan else _scan_candles(cfg, contracts)

    out_root = PROJECT_ROOT / cfg.out_root / cfg.version
    out_root.mkdir(parents=True, exist_ok=True)
    pq_path = out_root / "halts.parquet"
    table[HALTS_V3_SCHEMA].to_parquet(pq_path, index=False)
    pq_sha = _sha256(pq_path)

    meta = _meta(cfg, args.run_id, yaml_path)
    totals = {
        "n_labels": int(len(table)),
        "n_contracts": len(contracts),
        "n_halt_rows": int(table["is_halt"].sum()),
        "halt_ratio": round(float(table["is_halt"].mean()), 6),
    }
    auction = {**scan, "auction_utc_start": cfg.auction_utc_start,
               "auction_minutes": cfg.auction_minutes}
    run_doc = {**meta, "labels_artifact": cfg.labels_dir,
               "schema": HALTS_V3_SCHEMA, "totals": totals,
               "by_year": by_year, "auction": auction}
    (out_root / "run.json").write_text(
        json.dumps(run_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "manifest.json").write_text(
        json.dumps({
            **meta, "labels_artifact": cfg.labels_dir,
            "artifacts": {"halts.parquet": {"sha256": pq_sha,
                                            "rows": int(len(table))}},
            "totals": totals, "by_year": by_year, "auction": auction,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = PROJECT_ROOT / cfg.reports_root / (
        f"halts-{cfg.version.replace('/', '-')}-{args.run_id}.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps({**meta, "totals": totals, "by_year": by_year,
                    "auction": auction, "halts_sha256": pq_sha},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 70)
    print(f"A4 halt/auction flags  run_id={args.run_id}  version={cfg.version}")
    print(f"  labels      : {cfg.labels_dir} ({len(table)} rows, {len(contracts)} contracts)")
    print(f"  is_halt     : {totals['n_halt_rows']} rows ({totals['halt_ratio']})")
    print(f"  auction scan: bars_1m={auction.get('bars_1m', 'skipped')} "
          f"volume_le0={auction.get('bars_volume_le0', 'n/a')} "
          f"auction_window={auction.get('bars_auction_window', 'n/a')} "
          f"auction_price_rows={auction.get('auction_price_rows', 'n/a')}")
    print(f"  halts.parquet sha256: {pq_sha}")
    print(f"  artifacts   : {out_root}")
    print(f"  report      : {report_path}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
