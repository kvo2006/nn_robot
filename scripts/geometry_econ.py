"""P1 (PLAN-20261205 2.5): per-cell economics of the touch-grid.

Reads the pool built by ``build_touch_grid`` and writes the 576-cell table
(one row per ``(k_sl, k_tp, H)``) on **train+val** (the test segment is excluded
before aggregation -- the report never reads test):

* ``base_all`` (all admitted rows), ``base_cost_ok`` (``c_R <= 0.10`` rows),
  ``timeout_share``, ``hold`` (mean t1 on cost-ok rows),
  ``throughput = 3*21/hold`` (POSITION_CAP=3), ``c_R_median`` (all admitted
  rows -- the population cost, meaningful gate), ``b_net = k_tp/k_sl -
  c_R_median`` (cost-additive), ``ev_at_measured_p = base_cost_ok*b_net -
  (1-base_cost_ok)``, ``ev_at_p070 = 0.70*b_net - 0.30``,
  ``required_lift = 0.70/base_cost_ok``,
  ``returns_quarter_pct = 100*0.004*(throughput*3)*ev_at_measured_p``
  (0.4% risk/trade, trades/quarter = throughput*3),
  ``n_valid_H``, ``n_cost_ok``, ``underpowered = n_cost_ok < 300``,
  day-block bootstrap CI (B=2000, fixed seed) for ``base_cost_ok`` and EV;
* gates: ``throughput >= 7.5/month`` **and** ``c_R_median <= 0.10`` ->
  ``gate_ok``; gated cells sorted by ``ev_at_measured_p``.

Refuses to run when the pool's mandatory control did not converge
(``run.json`` ``control.control_ok != true`` -- PLN-20261205 2.4).

Artifacts: ``reports/touch-grid-<run>-econ.{json,md}``.
Deterministic (fixed bootstrap seed, no other RNG).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nn_robot.backtest.first_passage import (
    TRADING_DAYS_PER_MONTH,
    day_block_ci,
    label_for_pool,
)

logger = logging.getLogger("geometry_econ")

DEFAULT_PROCESSED = Path("data/processed/touch_grid/v1")
DEFAULT_REPORTS = Path("reports")
BOOT_B = 2000
BOOT_SEED = 20261205
RISK_PER_TRADE = 0.004
POSITION_CAP = 3
GATE_THROUGHPUT = 7.5
GATE_COST_R = 0.10
UNDERPOWERED_N = 300


def cell_row(pool: pd.DataFrame, *, k_sl: float, k_tp: float, h: int,
             n_boot: int = BOOT_B, seed: int = BOOT_SEED) -> dict:
    """One economics row for a ``(k_sl, k_tp, H)`` cell (train+val only)."""
    adm = pool[f"adm_{h}"].to_numpy(dtype=bool) & (
        pool["segment"].to_numpy() != "test")
    y, barrier, t1c = label_for_pool(pool, k_sl=k_sl, k_tp=k_tp, h=h)
    n_valid = int(adm.sum())
    empty = {
        "k_sl": k_sl, "k_tp": k_tp, "h": h,
        "n_valid_H": n_valid, "n_cost_ok": 0, "underpowered": True,
        "gate_ok": False,
    }
    if n_valid == 0:
        return empty
    yv = y[adm].astype(float)
    base_all = float(np.nanmean(yv)) if np.isfinite(yv).any() else float("nan")
    barrier_v = barrier[adm]
    timeout_share = float(np.mean(barrier_v == "time")) if n_valid else float("nan")

    cr_col = f"cR_{k_sl:.2f}"
    cok_col = f"cOk_{k_sl:.2f}"
    cr = pool[cr_col].to_numpy(dtype=float)[adm]
    c_ok = pool[cok_col].to_numpy(dtype=bool)[adm]
    n_cost_ok = int(c_ok.sum())
    c_R_median = float(np.nanmedian(cr)) if n_valid else float("nan")
    underpowered = bool(n_cost_ok < UNDERPOWERED_N)

    row = {
        "k_sl": k_sl, "k_tp": k_tp, "h": h, "ratio": k_tp / k_sl,
        "n_valid_H": n_valid, "n_cost_ok": n_cost_ok,
        "base_all": base_all, "timeout_share": timeout_share,
        "c_R_median": c_R_median, "underpowered": underpowered,
        "base_cost_ok": float("nan"), "hold": float("nan"),
        "throughput": float("nan"), "b_net": float("nan"),
        "ev_at_measured_p": float("nan"), "ev_at_p070": float("nan"),
        "required_lift": float("nan"), "returns_quarter_pct": float("nan"),
        "gate_ok": False,
    }

    base_cost_ok = float("nan")
    hold = float("nan")
    throughput = float("nan")
    ev_at_measured_p = float("nan")
    ev_at_p070 = float("nan")
    required_lift = float("nan")
    returns_quarter_pct = float("nan")
    base_ci = None
    ev_ci = None
    if n_cost_ok > 0:
        y_c = yv[c_ok]
        t1_c = t1c[adm][c_ok].astype(float)
        days_c = pd.to_datetime(pool["day"].to_numpy()[adm][c_ok])
        base_cost_ok = float(np.nanmean(y_c)) if np.isfinite(y_c).any() else float("nan")
        hold = float(np.nanmean(t1_c)) if np.isfinite(t1_c).any() else float("nan")
        if np.isfinite(hold) and hold > 0:
            throughput = POSITION_CAP * TRADING_DAYS_PER_MONTH / hold
        b_net = k_tp / k_sl - c_R_median
        ev_at_measured_p = base_cost_ok * b_net - (1.0 - base_cost_ok)
        ev_at_p070 = 0.70 * b_net - 0.30
        required_lift = 0.70 / base_cost_ok if base_cost_ok > 0 else float("nan")
        if np.isfinite(throughput) and np.isfinite(ev_at_measured_p):
            returns_quarter_pct = (
                100.0 * RISK_PER_TRADE * (throughput * 3) * ev_at_measured_p)
        # day-block bootstrap CI (base_cost_ok precision and cell EV)
        base_ci = day_block_ci(days_c, y_c, n_boot=n_boot, seed=seed)
        w = y_c * b_net - (1.0 - y_c)
        ev_ci = day_block_ci(days_c, w, n_boot=n_boot, seed=seed)
        row["b_net"] = b_net
        row["hold"] = hold
        row["throughput"] = throughput
        row["ev_at_measured_p"] = ev_at_measured_p
        row["ev_at_p070"] = ev_at_p070
        row["required_lift"] = required_lift
        row["returns_quarter_pct"] = returns_quarter_pct
        row["base_cost_ok"] = base_cost_ok
        row["base_cost_ok_ci_95"] = base_ci
        row["ev_ci_95"] = ev_ci
        gate_ok = bool(throughput >= GATE_THROUGHPUT and c_R_median <= GATE_COST_R)
        row["gate_ok"] = gate_ok
    return row


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="touch-grid per-cell economics (PLAN-20261205 2.5)")
    p.add_argument("--run-id", required=True)
    p.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED))
    p.add_argument("--reports-dir", default=str(DEFAULT_REPORTS))
    p.add_argument("--n-boot", default=BOOT_B, type=int)
    p.add_argument("--boot-seed", default=BOOT_SEED, type=int)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = Path(args.processed_dir) / args.run_id
    run_path = root / "run.json"
    pool_path = root / "pool.parquet"
    if not run_path.exists() or not pool_path.exists():
        logger.error("touch-grid artifacts not found in %s", root)
        return 2
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if not run.get("control", {}).get("control_ok"):
        logger.error("pool control_ok != true; cells must not be published "
                     "(PLAN-20261205 2.4)")
        return 3
    pool = pd.read_parquet(pool_path)

    grid = run["grid"]
    ksl = [float(x) for x in grid["k_sl"]]
    ktp = [float(x) for x in grid["k_tp"]]
    hlevels = [int(x) for x in grid["h"]]
    combos = [(a, b, h) for a in ksl for b in ktp for h in hlevels]
    logger.info("econ over %d cells (train+val, test excluded)", len(combos))

    rows = [cell_row(pool, k_sl=a, k_tp=b, h=h, n_boot=args.n_boot,
                     seed=args.boot_seed) for (a, b, h) in combos]
    cells = pd.DataFrame(rows)

    # stability guard: the mandatory control cell must be a normal member and
    # its train+val base should be sane (reported, not a gate)
    ctrl = cells[(cells["k_sl"] == 1.0) & (cells["k_tp"] == 1.65)
                 & (cells["h"] == 30)]
    ctrl_rows = int(ctrl["n_valid_H"].sum()) if len(ctrl) else 0

    ordered = cells.sort_values(
        ["gate_ok", "ev_at_measured_p", "b_net"],
        ascending=[False, False, False],
    )
    out = {
        "run_id": args.run_id,
        "grid": grid,
        "n_combos": len(combos),
        "n_gate_ok": int((cells["gate_ok"] == True).sum()),  # noqa: E712
        "bootstrap": {"n_boot": args.n_boot, "seed": args.boot_seed,
                      "block": "day"},
        "control_cell_train_val": {
            "n_valid_H": ctrl_rows,
            "rows": ctrl.to_dict(orient="records"),
        },
        "n_underpowered": int((cells["underpowered"] == True).sum()),  # noqa: E712
        # All 576 cells, sorted (gate_ok first, then ev_at_measured_p, b_net).
        # A LIST (not a dict keyed by k_sl, which would collapse to 8 rows).
        "cells": ordered.to_dict(orient="records"),
    }
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"touch-grid-{args.run_id}-econ.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8")
    (reports_dir / f"touch-grid-{args.run_id}-econ.md").write_text(
        _md_report(out, ordered), encoding="utf-8")

    # console summary of gated cells
    top = ordered[ordered["gate_ok"] == True]  # noqa: E712
    logger.info("cells=%d gate_ok=%d underpowered=%d control_cell_n=%d",
                len(combos), out["n_gate_ok"], out["n_underpowered"], ctrl_rows)
    for _, r in top.head(20).iterrows():
        logger.info("  k_sl=%.2f k_tp=%.2f H=%d base=%.4f ev=%.4f thru=%.2f "
                    "b_net=%.4f rq=%.2f%%",
                    r["k_sl"], r["k_tp"], r["h"], r["base_cost_ok"],
                    r["ev_at_measured_p"], r["throughput"], r["b_net"],
                    r["returns_quarter_pct"])
    return 0


def _md_report(out: dict, cells: pd.DataFrame) -> str:
    g = out["grid"]
    lines = [
        f"# touch-grid economics — {out['run_id']}",
        f"- grid: K_SL {len(g['k_sl'])} × K_TP {len(g['k_tp'])} × H "
        f"{len(g['h'])} = **{out['n_combos']}** cells (train+val, test excluded)",
        f"- gate: throughput ≥ {GATE_THROUGHPUT}/мес **и** c_R_median ≤ "
        f"{GATE_COST_R} → gate_ok",
        f"- gate_ok cells: **{out['n_gate_ok']}**; underpowered "
        f"(n_cost_ok < {UNDERPOWERED_N}): {out['n_underpowered']}",
        f"- control cell (1.0, 1.65, 30) train+val n_valid: "
        f"{out['control_cell_train_val']['n_valid_H']}",
        "",
        "## gate_ok cells (sorted by ev_at_measured_p)",
        "| k_sl | k_tp | H | base_cost_ok | base_all | c_R_med | b_net | "
        "ev@p | ev@0.70 | hold | thru/мес | n_cost_ok | rq/%кв |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    gate = cells[cells["gate_ok"] == True]  # noqa: E712
    for _, r in gate.iterrows():
        lines.append(
            f"| {r['k_sl']:.2f} | {r['k_tp']:.2f} | {int(r['h']):d} | "
            f"{r['base_cost_ok']:.4f} | {r['base_all']:.4f} | "
            f"{r['c_R_median']:.4f} | {r['b_net']:.4f} | "
            f"{r['ev_at_measured_p']:.4f} | {r['ev_at_p070']:.4f} | "
            f"{r['hold']:.2f} | {r['throughput']:.2f} | {int(r['n_cost_ok']):d} "
            f"| {r['returns_quarter_pct']:.2f} |")
    lines += [
        "",
        "### Справка (A5 red-team, VER-20261205-001)",
        "- `ev@0.70` предполагает **селекцию с точностью ровно 0.70** (lift = required_lift×)," ,
        "  а не существующий эдж: это верхняя граница экономики при достигнутой 0.70-точности.",
        "  Наблюдённая база ≈ 0.37–0.70 < 0.70, разрыв закрывает только модель (см. required_lift).",
        "- База `ev@measured` = `p·b_net − (1−p)` при измеренной `p = base_cost_ok`: во всех",
        "  gate_ok ячейках < 0 (лучшая −0.0125, CI включает 0 — в шуме).",
        "- Границы карты: гейт по `c_R_median` на **всех** adm-строках (консервативно); при",
        "  c_R-медиане только по cost-ok строки гейт расширяется (278 → 416, +138 ячеек,",
        "  11 с EV>0, все CI∋0). Вне гейта лежат 10 ячеек с точечной EV>0 (лучшая +0.0370",
        "  @ (0.75,3.0,60), CI [−0.078,+0.163] — шум).",
        "- Карта, не кандидат: ни одна ячейка не даёт profitable «0.70» (все EV-отрицательные",
        "  либо за гейтом в шуме); требуется отдельный критерий владельца.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
