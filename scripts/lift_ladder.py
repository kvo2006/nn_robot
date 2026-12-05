"""W1 lift-ladder: единая величина L + леджджер волн (PLAN-20261206 §1).

Read-only (test не читается: day > 2025-09-26 исключается). Потребляет:
- карту экономики ``reports/touch-grid-RUN-20261205-touchgrid1-econ.json`` (576 клеток);
- frozen-метки long/short (train+val) для потолка стороны;
- леджджер ``reports/lift-ledger.json`` (реестр измеренных L/EV; при отсутствии — создаёт базу
  из уже измеренных фактов PLAN §0.5).

Пишет (детерминированно):
- ``reports/lift-ledger.json`` (source of truth; если файла не было — базовые строки);
- ``reports/lift-ledger.md`` (рендер: карта, потолок стороны, траектория по волнам);
- печатает sanity-сводку (max_ev_all/min_money_lift/pairs/either).

Запуск:
    .\\scripts\\run.ps1 scripts\\lift_ladder.py [--econ ...] [--out reports/lift-ledger.md]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyarrow.dataset as ds

from nn_robot.backtest.target_stats import summarize_cells
from nn_robot.backtest.lift_ladder import (
    F_WORKING,
    add_ledger_row,
    format_ledger_row,
    ledger_header,
    remaining_quarter_pct,
    remaining_r,
    required_lift_table,
    side_ceiling,
)

ROOT = Path(__file__).resolve().parents[1]
ECON_DEFAULT = ROOT / "reports" / "touch-grid-RUN-20261205-touchgrid1-econ.json"
LABELS_LONG = ROOT / "data" / "processed" / "labels_v2" / "RUN-20261203-W02lab-1" / "long"
LABELS_SHORT = ROOT / "data" / "processed" / "labels_v2" / "RUN-20261203-W03lab-short" / "short"
LEDGER_DEFAULT = ROOT / "reports" / "lift-ledger.json"
OUT_DEFAULT = ROOT / "reports" / "lift-ledger.md"
TRAIN_END = "2024-07-26"
VAL_END = "2025-09-26"  # дальше — test, НЕ читаем

# --- базовые строки леджера: уже измеренные факты (PLAN §0.5 / STATE), до волн W2..W6 ---
# ev/ev_ci заполняются только там, где судья v2 реально измерял EV (иначе None -> "—").
BASELINE_ROWS = [
    {
        "wave": "W1-base",
        "channel": "static side per-asset (train->val)",
        "seg": "val",
        "base": 0.3713,
        "lift": 1.008,
        "ci": "—",
        "null_p": None,
        "wfcv": "—",
        "by_year": "—",
        "ev": None,
        "ev_ci": "—",
        "f": F_WORKING,
        "rate": 10.0,
        "state": "DEAD (baseline #0)",
    },
    {
        "wave": "W1-base",
        "channel": "static side expanding-PIT (2020-2025)",
        "seg": "train+val",
        "base": 0.3699,
        "lift": 0.998,
        "ci": "—",
        "null_p": None,
        "wfcv": "—",
        "by_year": "0.925-1.086",
        "ev": None,
        "ev_ci": "—",
        "f": F_WORKING,
        "rate": 10.0,
        "state": "DEAD (baseline #0)",
    },
    {
        "wave": "W1-base",
        "channel": "M_* close_loc_ma21|hi (edge-bank A)",
        "seg": "val",
        "base": 0.4321,
        "lift": 1.199,
        "ci": "—",
        "null_p": None,
        "wfcv": "4/5 (screen)",
        "by_year": "—",
        "ev": -0.126,
        "ev_ci": "[-0.398, +0.159]",
        "f": F_WORKING,
        "rate": 10.0,
        "state": "NOT-VALIDATED (judge EV<0, CI contains 0)",
    },
    {
        "wave": "W1-base",
        "channel": "B_* b_eur_ret_21 (long)",
        "seg": "train+val",
        "base": 0.4696,
        "lift": 1.270,
        "ci": "—",
        "null_p": 0.001,
        "wfcv": "5/5",
        "by_year": "—",
        "ev": None,
        "ev_ci": "—",
        "f": F_WORKING,
        "rate": None,
        "state": "DEAD (EUR/RUB discontinued 2024-06-11)",
    },
    {
        "wave": "W1-base",
        "channel": "oracle side ceiling (either=0.7398)",
        "seg": "train+val",
        "base": 0.7398,
        "lift": 2.000,
        "ci": "—",
        "null_p": None,
        "wfcv": "—",
        "by_year": "—",
        "ev": None,
        "ev_ci": "—",
        "f": F_WORKING,
        "rate": None,
        "state": "CEILING (protocol headroom)",
    },
    {
        "wave": "W1-base",
        "channel": "map max EV cell (0.75/3.0/H60)",
        "seg": "train+val",
        "base": 0.2120,
        "lift": 1.109,
        "ci": "—",
        "null_p": None,
        "wfcv": "—",
        "by_year": "—",
        "ev": 0.037,
        "ev_ci": "—",
        "f": F_WORKING,
        "rate": None,
        "state": "MAP-EXHAUSTED (geometry only)",
    },
]


def _load_cells(path: Path) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["cells"]


def load_labels(path: Path) -> "object":
    dset = ds.dataset(path, format="parquet", exclude_invalid_files=True)
    frame = dset.to_table(columns=["contract_id", "day", "y", "r_multiple"]).to_pandas()
    frame["day"] = frame["day"].astype(str).str[:10]
    frame = frame[frame["day"] <= VAL_END]
    return frame[["contract_id", "day", "y", "r_multiple"]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--econ", type=Path, default=ECON_DEFAULT)
    ap.add_argument("--labels-long", type=Path, default=LABELS_LONG)
    ap.add_argument("--labels-short", type=Path, default=LABELS_SHORT)
    ap.add_argument("--ledger", type=Path, default=LEDGER_DEFAULT)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--run-id", default="W1", help="идентификатор прогона (детерминизм 2 × байт)")
    ap.add_argument("--no-ledger-write", action="store_true",
                    help="не перезаписывать lift-ledger.json (только рендер md)")
    args = ap.parse_args()

    # 1) карта
    cells = _load_cells(args.econ)
    summary = summarize_cells(cells)
    lstar = required_lift_table((10, 13, 20, 30), F_WORKING)

    # 2) сторона
    long_df = load_labels(args.labels_long).rename(columns={"y": "y_long"})
    short_df = load_labels(args.labels_short).rename(columns={"y": "y_short"})
    merged = long_df.merge(short_df, on=["contract_id", "day"], how="inner")
    pairs = merged[["y_long", "y_short"]].to_dict("records")
    side = side_ceiling(pairs)
    pooled = side["pooled"]
    either = side["either"]

    # 3) леджджер: источник истины — файл; базовые строки при первом запуске
    rows: list[dict] = []
    if args.ledger.exists():
        rows = json.loads(args.ledger.read_text(encoding="utf-8"))
    else:
        for base in BASELINE_ROWS:
            rows = add_ledger_row(rows, base)
        if not args.no_ledger_write:
            args.ledger.write_text(
                json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    # 4) sanity-сводка (assert'ы — ледже-регрессия волны W1)
    asserts = {
        "max_ev_all": (summary["max_ev_all"], 0.0370, 5e-4),
        "min_money_lift": (summary["min_money_lift"], 1.3876, 2e-3),
        "n_pairs": (side["n_pairs"], 10883.0, 0.5),
        "either": (either, 0.7398, 5e-4),
        "pooled": (pooled, 0.3699, 5e-4),
    }
    print("== W1 lift-ladder: sanity ==")
    for name, (got, want, tol) in asserts.items():
        ok = abs(got - want) <= tol
        print(f"  {name:14s} {got:>.4f}  (want {want:>.4f} ± {tol})  {'OK' if ok else 'FAIL'}")
        if not ok:
            print(f"  SANITY FAIL: {name}  got={got} want={want}", file=sys.stderr)
            return 2

    # 5) рендер md
    lines = [
        "# Lift-ledger — траектория к 9 %/квартал (PLAN-20261206 W1)",
        "",
        "Read-only: test (day > 2025-09-26) не читается. Цель/риск/сплит не меняются.",
        "",
        "## 1. Карта геометрий (576 клеток)",
        f"- n_cells **{summary['n_cells']:.0f}**, gate_ok **{summary['n_gate_ok']:.0f}**, "
        f"рабочая область (k_sl≥1, timeout≤10%%): **{summary['n_working']:.0f}**",
        f"- F = base·(1+b_net): среднее рабочей области **{summary['fairness_mean']:.4f}** ⇒ EV ≈ L−1",
        f"- max EV (вся карта): **{summary['max_ev_all']:+.4f} R** "
        f"(max %/кв {summary['max_quarter_pct_all']:+.3f})  — из геометрии больше не выжать",
        f"- min money-lift (278 gate_ok, без капа): **{summary['min_money_lift']:.4f}×**",
        "",
        "| N/мес | L* @ F=0.935 | EV_req (R) | p* (b_net 1.57) |",
        "|---|---:|---:|---:|",
    ]
    for n in (10, 13, 20, 30):
        lines.append(
            f"| {n} | **{lstar[n]:.3f}** | {7.5 / n:.3f} | "
            f"{(1 + 7.5 / n) / (1 + 1.569):.3f} |"
        )

    lines += [
        "",
        "## 2. Потолок стороны (Frozen 1.0/1.65/H30, train+val)",
        f"- пар **{side['n_pairs']:.0f}** (не 12 940 — теряются где одна сторона исключена roll/gap)",
        f"- y_long {side['y_long']:.4f} / y_short {side['y_short']:.4f} / pooled **{pooled:.4f}**",
        f"- both-win {side['both']:.4f} / neither-win {side['neither']:.4f} / "
        f"oracle-side **{either:.4f} = {side['ceiling_lift']:.2f}×**",
        f"- требуемая точность стороны: L=1.20 → {(1.20 * pooled / either):.3f}, "
        f"L=1.30 → {(1.30 * pooled / either):.3f}, L=1.45 → {(1.45 * pooled / either):.3f}, "
        f"L=1.60 → {(1.60 * pooled / either):.3f}",
    ]

    lines += ["", "## 3. Леджджер (каждая волна добавляет строку — даже при вкладе 0)"]
    lines += ["", "| " + ledger_header(), "|---" * len(LEDGER_FIELDS_COLS)]
    lines += ["| " + format_ledger_row(r) for r in rows]
    lines += [
        "",
        "## 4. Остаток пути",
        "Для каждого измерения с `ev` и `rate`: остаток в R = 7.5/N − EV; в %/кв = 0.4%·3N·остаток.",
        "",
    ]
    for r in rows:
        ev, rate = r.get("ev"), r.get("rate")
        if ev is None or rate is None:
            continue
        rest_r = remaining_r(float(ev), float(rate))
        rest_pct = remaining_quarter_pct(float(ev), float(rate))
        verdict = "✓ цель достигнута" if rest_pct <= 0 else f"осталось {rest_pct:+.2f}%/кв"
        lines.append(
            f"- `{r['channel']}`: EV {ev:+.3f}R @ {rate:.1f}/мес → остаток "
            f"**{rest_r:+.3f}R** = {verdict}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nledger -> {args.out}")

    # 6) детерминированный снапшот прогона (T-20261206-01: 2 прогона байт-идентичны)
    snapshot = {
        "run_id": args.run_id,
        "sanity": {k: {"got": round(v[0], 6), "want": v[1], "tol": v[2]} for k, v in asserts.items()},
        "map": {k: round(float(v), 6) for k, v in summary.items()},
        "lstar_N_F": {str(n): round(float(lst), 6) for n, lst in lstar.items()},
        "side": {k: round(float(v), 6) if isinstance(v, float) else v for k, v in side.items()},
        "side_accuracy_required": {
            str(l): round(float(l * pooled / either), 3) for l in (1.20, 1.30, 1.45, 1.60)
        },
        "ledger": rows,
    }
    snap_json = ROOT / "reports" / f"lift-ladder-{args.run_id}.json"
    snap_md = ROOT / "reports" / f"lift-ladder-{args.run_id}.md"
    snap_json.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    snap_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"snapshot -> {snap_json}")
    return 0


LEDGER_FIELDS_COLS = [
    "channel", "seg", "base", "L", "CI", "null_p", "WFCV", "by-year",
    "EV_net", "EV_CI", "F", "rate", "state",
]


if __name__ == "__main__":
    raise SystemExit(main())
