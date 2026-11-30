"""Generate triple-barrier labels for one run from the moex_iss lake.

Reads ``candles/<run_id>/<SECID>/1m.parquet`` (+ ``daily/<run_id>/<SECID>.parquet``
for the point-in-time ATR) under ``--data-root`` and writes labeled samples
per contract to:

    data/processed/labels/<run_id>/<side>/<SECID>.parquet
    data/processed/labels/<run_id>/<side>/manifest.json
    reports/labels-<run_id>-<side>.md   (summary)

Label schema: docs/architecture/labeling.md §7 (+ secid, atr_na). Samples
with insufficient ATR history (``atr_na``) are dropped. Deterministic: no
RNG, no network; identical input -> byte-identical parquet.

Usage:  .\\scripts\\run.ps1 scripts\\label.py --run-id RUN-... --secids SiZ6 --side long
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from nn_robot.data import transport as tr
from nn_robot.data.labels import LabelsConfig, triple_barrier

logger = logging.getLogger("labels")
PROJECT_ROOT = tr.PROJECT_ROOT
DATA_ROOT_DEFAULT = PROJECT_ROOT / "data" / "raw" / "moex_iss"
PROCESSED_DEFAULT = PROJECT_ROOT / "data" / "processed" / "labels"
REPORTS_DIR_DEFAULT = PROJECT_ROOT / "reports"

# _status sentinel: label generation is expected to succeed for every requested
# contract; any contract without 1m candles is a warning, not a silent skip.
SIDES = {"long": 1, "short": -1}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Triple-barrier labels from the moex_iss lake."
    )
    parser.add_argument("--run-id", required=True, help="RUN-YYYYMMDD-HHMMSS-<sha7>")
    parser.add_argument(
        "--secids", required=True,
        help="comma-separated SECIDs to label (e.g. SiZ6,IMOEXF)",
    )
    parser.add_argument(
        "--side", default="long", choices=sorted(SIDES),
        help="position side to label (default: long)",
    )
    parser.add_argument(
        "--data-root", default=None, type=Path,
        help="moex_iss lake root (default: <project>/data/raw/moex_iss)",
    )
    parser.add_argument(
        "--processed-dir", default=None, type=Path,
        help="labels output root (default: <project>/data/processed/labels)",
    )
    parser.add_argument("--reports-dir", default=None, type=Path)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str | None:
    try:
        import subprocess
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=PROJECT_ROOT, timeout=10,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:  # pragma: no cover - best-effort
        return None
    return None


def process_contract(
    run_id: str,
    secid: str,
    side: str,
    data_root: Path,
    config: LabelsConfig,
) -> tuple[pd.DataFrame, dict]:
    """Label one contract from the lake; writes parquet, returns (df, meta)."""
    candles_path = data_root / "candles" / run_id / secid / "1m.parquet"
    daily_path = data_root / "daily" / run_id / f"{secid}.parquet"
    if not candles_path.exists():
        raise FileNotFoundError(f"no 1m lake for {secid}: {candles_path}")
    if not daily_path.exists():
        # ATR is daily-anchored (labeling.md §4); without the daily lake a
        # contract cannot be labeled point-in-time. Fail cleanly like a
        # missing candles file, never pass daily=None with garbage labels.
        raise FileNotFoundError(f"no daily lake for {secid}: {daily_path}")

    candles = pd.read_parquet(candles_path)
    daily = pd.read_parquet(daily_path)

    s = SIDES[side]
    df = triple_barrier(candles, config=config, side=s, daily=daily)
    df = df[df["atr_na"] == False].reset_index(drop=True)  # noqa: E712
    df.insert(0, "secid", secid)

    meta = {
        "run_id": run_id,
        "secid": secid,
        "side": side,
        "n_samples": int(len(df)),
        "n_bars_input": int(len(candles)),
        "counts_barrier": df["barrier"].value_counts().to_dict(),
        "y_rate": float(df["y"].mean()) if len(df) else None,
    }
    return df, meta


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    data_root = args.data_root or DATA_ROOT_DEFAULT
    run_id = args.run_id
    processed_root = (
        (args.processed_dir or PROCESSED_DEFAULT) / run_id / args.side
    )
    reports_dir = args.reports_dir or REPORTS_DIR_DEFAULT

    config = LabelsConfig.from_yaml()

    secids = [s for s in re.split(r"[\s,;]+", args.secids) if s]
    if not secids:
        raise SystemExit("--secids: no contracts parsed")
    processed_root.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict] = []
    rows: list[pd.DataFrame] = []
    for secid in secids:
        try:
            df, meta = process_contract(run_id, secid, args.side, data_root, config)
        except FileNotFoundError as exc:
            logger.warning("%s", exc)
            continue
        out = processed_root / f"{secid}.parquet"
        df.to_parquet(out, index=False)
        meta["sha256"] = _sha256(out)
        entries.append(meta)
        rows.append(df)
        logger.info(
            "%s: n=%d y-rate=%.3f barrier=%s sha256=%s",
            secid, meta["n_samples"], meta["y_rate"] or 0.0,
            meta["counts_barrier"], meta["sha256"][:8],
        )

    manifest = {
        "run_id": run_id,
        "side": args.side,
        "labeling": config.model_dump(),
        "git_sha": _git_sha(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "secids": [e["secid"] for e in entries],
        "contracts": len(entries),
        "samples_total": int(sum(e["n_samples"] for e in entries)),
        "per_contract": entries,
    }
    (processed_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if rows:
        all_df = pd.concat(rows, ignore_index=True)
        summary = {
            "run_id": run_id,
            "side": args.side,
            "contracts": len(entries),
            "samples_total": int(len(all_df)),
            "counts_barrier": all_df["barrier"].value_counts().to_dict(),
            "y_rate": float(all_df["y"].mean()),
            "r_multiple_mean": float(all_df["r_multiple"].mean()),
            "r_multiple_std": float(all_df["r_multiple"].std()),
            "gap_sl_share": float(all_df["gap_sl"].mean()),
            "timeout_share": float(all_df["is_timeout"].mean()),
        }
        (reports_dir / f"labels-{run_id}-{args.side}.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info("summary: %s", summary)
    else:
        logger.warning("no contracts labeled; nothing written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
