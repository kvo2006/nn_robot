"""Сборка ``side.parquet`` (W2, PLAN-20261206 §2): пары long/short, day <= VAL_END.

Read-only: test (day > 2025-09-26) НЕ читается. Пишет только в ``data/processed/side/v1``
и ``reports/side-<run-id>.{json,md}``. Детерминизм: повторный прогон даёт байт-идентичный
parquet/manifest (SHA256 одинаков).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from nn_robot.data.side_labels import (
    build_side_frame,
    format_side_summary,
    normalize_labels,
    side_summary,
    validate_side_frame,
)

ROOT = Path(__file__).resolve().parents[1]
LONG = ROOT / "data" / "processed" / "labels_v2" / "RUN-20261203-W02lab-1" / "long"
SHORT = ROOT / "data" / "processed" / "labels_v2" / "RUN-20261203-W03lab-short" / "short"
FRONT = ROOT / "data" / "reference" / "front_v2" / "RUN-20261201-062645-b199927" / "front_calendar.parquet"
TRAIN_END = "2024-07-26"
VAL_END = "2025-09-26"  # дальше — test, НЕ читаем

SIDE_ROOT = ROOT / "data" / "processed" / "side" / "v1"
REPORTS = ROOT / "reports"


def load_labels(path: Path) -> pd.DataFrame:
    dset = ds.dataset(path, format="parquet", exclude_invalid_files=True)
    frame = dset.to_table(columns=["contract_id", "day", "y", "r_multiple"]).to_pandas()
    frame["day"] = frame["day"].astype(str).str[:10]
    return frame[frame["day"] <= VAL_END]


def load_asset_map() -> dict[str, str]:
    front = pd.read_parquet(FRONT, columns=["secid", "asset"])
    return dict(zip(front["secid"].astype(str), front["asset"].astype(str)))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", default="W2", help="идентификатор прогона (детерминизм ×2)")
    ap.add_argument("--no-side-write", action="store_true",
                    help="не перезаписывать side.parquet (только сводка/отчёт)")
    args = ap.parse_args()

    SIDE_ROOT.mkdir(parents=True, exist_ok=True)

    long_df = load_labels(LONG)
    short_df = load_labels(SHORT)
    asset_map = load_asset_map()

    long_s = normalize_labels(long_df, prefix="long", val_end=VAL_END)
    short_s = normalize_labels(short_df, prefix="short", val_end=VAL_END)
    side = build_side_frame(long_s, short_s, asset_map, train_end=TRAIN_END)
    validate_side_frame(side)
    summary = side_summary(side)

    # детерминированный артефакт
    path = SIDE_ROOT / "side.parquet"
    if not args.no_side_write:
        side.to_parquet(path, index=False)
    blob = path.read_bytes() if path.exists() else b""
    sha = sha256_bytes(blob)

    manifest = {
        "run_id": args.run_id,
        "artifact": str(path),
        "sha256": sha,
        "n_rows": int(len(side)),
        "val_end": VAL_END,
        "train_end": TRAIN_END,
        "sources": {"long": str(LONG), "short": str(SHORT)},
        "summary": {k: (round(float(v), 6) if isinstance(v, float) else v)
                    for k, v in summary.items()},
    }
    (SIDE_ROOT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    REPORTS.mkdir(parents=True, exist_ok=True)
    rep_json = REPORTS / f"side-{args.run_id}.json"
    rep_md = REPORTS / f"side-{args.run_id}.md"
    rep_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    md = [
        f"# Side pairs (W2) — {args.run_id}",
        "",
        f"Read-only: test (day > {VAL_END}) не читается. Сплит/цель не меняются.",
        "",
        f"- **pairs {summary['n_pairs']}** (не 12 940 — теряются, где одна сторона исключена roll/gap)",
        f"- y_long {summary['y_long']:.4f} / y_short {summary['y_short']:.4f} / pooled **{summary['pooled']:.4f}**",
        f"- both {summary['both']:.4f} / neither {summary['neither']:.4f} / "
        f"oracle-side **{summary['either']:.4f} = {summary['ceiling_lift']:.2f}×**",
        f"- d_y day-share {summary['d_y_day_share']:.3f} (остальное — внутри дня)",
        f"- unknown asset: {summary['n_unknown_asset']}",
        "",
        "Инварианты: schema, y бинарны, d_y∈{-1,0,1}, день-ключ уникален — PASS (validate_side_frame).",
        "",
    ]
    rep_md.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"== side.parquet: {summary['n_pairs']} pairs / {summary['n_days']} days / "
          f"{summary['n_assets']} assets  sha256={sha}")
    print(format_side_summary(summary))
    print(f"artifact -> {path}")
    print(f"report   -> {rep_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
