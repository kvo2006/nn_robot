"""Read-only диагностика PLAN-20261206 §0: карта геометрий + асимметрия сторон.

Ничего не пишет в data/reports (только stdout) — это «калькулятор», а не прогон.
Материальные артефакты (`reports/lift-ledger.md`, `lift_ladder.py`) — волна W1.

Запуск:
    .\\scripts\\run.ps1 scripts\\diag_target_stats.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.dataset as ds

from nn_robot.backtest.target_stats import (
    lift_required,
    side_year_table,
    summarize_cells,
)

ROOT = Path(__file__).resolve().parents[1]
ECON_DEFAULT = ROOT / "reports" / "touch-grid-RUN-20261205-touchgrid1-econ.json"
LABELS_LONG = ROOT / "data" / "processed" / "labels_v2" / "RUN-20261203-W02lab-1" / "long"
LABELS_SHORT = ROOT / "data" / "processed" / "labels_v2" / "RUN-20261203-W03lab-short" / "short"


def load_cells(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["cells"]


def load_side_y(path: Path) -> dict[str, dict[str, tuple[float, float]]]:
    """`{year: {'long'|'short': (y_rate, n)}}` по frozen-меткам одной стороны."""
    if not path.is_dir():
        return {}
    dset = ds.dataset(path, format="parquet", exclude_invalid_files=True)
    cols = [c for c in ("day", "y") if c in dset.schema.names]
    if "day" not in cols or "y" not in cols:
        return {}
    frame = dset.to_table(columns=cols).to_pandas()
    frame["year"] = frame["day"].astype(str).str[:4]
    out: dict[str, dict[str, tuple[float, float]]] = {}
    for year, grp in frame.groupby("year"):
        out[str(year)] = {"y": float(grp["y"].mean()), "n": float(len(grp))}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--econ", type=Path, default=ECON_DEFAULT)
    ap.add_argument("--labels-long", type=Path, default=LABELS_LONG)
    ap.add_argument("--labels-short", type=Path, default=LABELS_SHORT)
    args = ap.parse_args()

    print("== 1. Карта геометрий (576 клеток): честность и лестница лифта ==")
    cells = load_cells(args.econ)
    summary = summarize_cells(cells)
    for key, value in summary.items():
        print(f"  {key:22s} {value:+.4f}" if key.startswith(("fairness", "max_ev")) else f"  {key:22s} {value:.4f}")
    print("  требуемый лифт L* = (1 + 7.5/N) / F:")
    for n in (10, 13, 20, 30):
        print(
            f"    N={n:2d}/мес → L* = {lift_required(n):.3f} (F=1.00), "
            f"{lift_required(n, 0.98):.3f} (F=0.98), {lift_required(n, 0.94):.3f} (F=0.94)"
        )

    print("\n== 2. Асимметрия сторон (frozen 1.0/1.65/H30) ==")
    long_tab = load_side_y(args.labels_long)
    short_tab = load_side_y(args.labels_short)
    if not long_tab or not short_tab:
        print("  [skip] frozen-метки не найдены — таблица сторон не построена")
        return 0
    years = sorted(set(long_tab) | set(short_tab))
    rows = []
    for year in years:
        yl, nl = long_tab[year]["y"], long_tab[year]["n"]
        ys, ns = short_tab[year]["y"], short_tab[year]["n"]
        rows.append((year, side_year_table(yl, nl, ys, ns)))
    tot_long = (
        sum(long_tab[y]["y"] * long_tab[y]["n"] for y in years) / sum(long_tab[y]["n"] for y in years)
    )
    tot_short = (
        sum(short_tab[y]["y"] * short_tab[y]["n"] for y in years) / sum(short_tab[y]["n"] for y in years)
    )
    print(f"  {'year':6s} {'long':>6s} {'short':>6s} {'advantage':>9s}  preferred")
    for year, row in rows:
        print(f"  {year:6s} {row['y_long']:.3f} {row['y_short']:.3f} {row['advantage']:9.3f}  {row['preferred']}")
    print(f"  {'ALL':6s} {tot_long:.3f} {tot_short:.3f} {tot_long / tot_short:9.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
