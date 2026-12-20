"""HH-P0 / W — сетка рабочей точки (H, wall_cap, SL) -> nw, EV_gross, R = nw×EV_net, хвост (val).

Воспроизводит таблицу §0.2 плана PLAN-20261220t «Цель как тождество» (факторы nw/cost/EV_gross/хвост).
Запуск: .\\scripts\\run.ps1 scripts/diag/hh_p0_hold_grid.py (требует .tmp/hh_p0_S_{all,nodiv}.npy из
hh_p0_baseline_bridge.py и scripts/diag/hh_p0_verify.py; CPU ~30 с). Столбец «3%?» — сравнение
разнородных единиц (EV_net бп vs EVneed %), не использовать; ориентир — EVneed (в %) × 100 = бп."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "diag"))
sys.path.insert(0, str(ROOT / "src"))
import hh_p0_verify as V  # noqa: E402  (sim: gap_fill/own_bar_time/liq/wall_cap, r фикс шорта)

S_nodiv, S_all, fwd8, VAL0 = V.S_nodiv, V.S_all, V.fwd8, V.VAL0
real = dict(gap_fill=True, own_bar_time=True, liq=True)
COST = 2 * 7.25 / 1e4
print(f"{'вариант':34s} {'mean':>6s} {'p5':>6s} {'worst':>6s} {'dd':>7s} {'n/m':>5s} {'EVg':>6s} "
      f"{'N*w/m':>6s} {'EVneed':>6s} {'3%?':>5s}")
rows = []
for H, caps in ((2, (4, 6)), (3, (6, 8)), (4, (6, 8, 12)), (6, (8, 12)), (8, (12, 16))):
    for cap in caps:
        for sl in (0.015, 0.02, 0.03):
            r = V.sim(S_nodiv, sl=sl, Hh=H, start=VAL0, wall_cap=cap, detail=True, **real)
            n_m = r["trades"] / r["months"]
            nw = r["trades"] * r["avg_w"] / r["months"]
            ev_net = r["ev_bp"] - COST * 1e4
            need = 3.0 / nw if nw > 0 else float("nan")
            rows.append((H, cap, sl, r))
            print(f"H={H} cap={cap:2d} SL={sl*100:.1f}%             {r['mean']:6.2f} {r['p5']:6.2f} "
                  f"{r['worst']:6.2f} {r['dd']:7.2f} {n_m:5.1f} {r['ev_bp']:6.1f} {nw:6.2f} "
                  f"{need:6.1f} {str(ev_net >= need):>5s}")
