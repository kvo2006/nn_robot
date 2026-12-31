r"""L5/L8 — горизонт/геометрия + селективность книги (PLAN-20261230 rev.3, T-20261230-L5).

Зачем (ADR-0077, план §N0.1a п.4,6): N5-книга mean 0.927 %/мес (mean = T·(r_w − c),
c = 14.5 бп RT; цель mean ≥ 3.0 при T ≤ 6.9); потолок набора r_w 36.41 бп (k=4, 24–25
33.73 бп); зазор: h24-тень без барьеров даёт 85.5 бп/сделку против r_w 48.9 — ~45 % эджа
теряется на барьерах/тайминге входов/занятости слотов ⇒ ищем геометрию (H, SL/TP) и
селективность (k, dec, guards, floor), восстанавливающие r_w при хвостах в воротах.

Вход: тот же frozen-скор trend_ret_8:xgb_md6_lr03_n800 (SHA256 491d32ee…), судья v6,
панель ≤ 2025-04-23, n_test=0 (assert). dividend-adjusted (ADR-0071), маска G3,
all_shortable 73. CPU-only, seed 20261231.

Сетка (≤12 новых точек + контроль k4/H24 для parity; прочие параметры — канон N5):
    k=2 · k=3 · H=8 · H=16 · H=32 · H=48 · k_sl=1.5 · k_sl=3.0 · tp_rule='2sl' ·
    dec=0.8 · guards=0 · floor_mtd=−3 %.

Метрика каждой точки: mean/p5/worst/maxDD/n/T/cost/r_w_bp/ev_bp/occupancy/flat_share.
Цель-1 (гипотеза): конфиг с mean > 0.927 при хвостах в воротах (p5 ≥ −3, worst ≥ −3,
maxDD ≥ −10) и T ≤ 6.9, либо r_w > 36.41 при том же/большем mean. Цель-2: лучший конфиг
по гейтнутому mean → полный протокол N5 (отдельный скрипт/режим --full).

Запуск:
    .\scripts\run.ps1 scripts\diag\g8_l5_geometry_20261231.py [--smoke]
Отчёт:  reports/g8-l5-geometry-20261231.{json,md}
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

G5N5 = ROOT / "scripts/diag/g8_n5_book_20261231.py"
G1D = ROOT / "scripts/diag/g6_n1_decay_20261230.py"
REPORT = ROOT / "reports/g8-l5-geometry-20261231"

SEED = 20261231
# Канон N5 (контроль): k=4, H=24, dec 0.65, floor −2 %, guards1, k_sl 2.0, tp '4sl', tp_mult 4
CONTROL_N5 = dict(mean=0.927, r_w=36.41, n=1350)
TOL = 0.02
GATE = dict(mean=0.927, p5=-3.0, worst=-3.0, maxDD=-10.0, T_max=6.9)

SWEEP = [
    dict(name="control_k4", k=4, H=24, guards=True, dec=0.65, floor=-0.020),
    dict(name="k2",        k=2, H=24, guards=True, dec=0.65, floor=-0.020),
    dict(name="k3",        k=3, H=24, guards=True, dec=0.65, floor=-0.020),
    dict(name="H8",        k=4, H=8,  guards=True, dec=0.65, floor=-0.020),
    dict(name="H16",       k=4, H=16, guards=True, dec=0.65, floor=-0.020),
    dict(name="H32",       k=4, H=32, guards=True, dec=0.65, floor=-0.020),
    dict(name="H48",       k=4, H=48, guards=True, dec=0.65, floor=-0.020),
    dict(name="ksl15",     k=4, H=24, guards=True, dec=0.65, floor=-0.020, k_sl=1.5),
    dict(name="ksl30",     k=4, H=24, guards=True, dec=0.65, floor=-0.020, k_sl=3.0),
    dict(name="tp2sl",     k=4, H=24, guards=True, dec=0.65, floor=-0.020, tp_rule="2sl"),
    dict(name="dec08",     k=4, H=24, guards=True, dec=0.80, floor=-0.020),
    dict(name="g0",        k=4, H=24, guards=False, dec=0.65, floor=-0.020),
    dict(name="floor30",   k=4, H=24, guards=True, dec=0.65, floor=-0.030),
]


def _import(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def book_pol(p, judge, G, *, k, H, guards, dec, floor_mtd,
             k_sl=2.0, tp_rule="4sl", tp_mult=4.0, cost_bp: float | None = None):
    """Книга судьи v6 с политикой (канон N5 = book_raw при k_sl 2.0/tp 4sl/tp_mult 4/floor −2 %)."""
    g3, b = p["g3"], p["b"]
    sh_adj, panel = p["sh_adj"], p["panel_adj"]
    Gu = g3.restrict_columns(g3.mask_score_events(
        np.array(G, dtype=np.float64, copy=True), p["eslots"]),
        p["secids"], p["shortable"])
    kw = dict(signed=True, k=int(k), liq=True, guards=bool(guards),
              sl=b.s0.SL_ATR, tp_mult=float(tp_mult), H=int(H), wall_cap=2 * int(H),
              atr=sh_adj["atr"], k_sl=float(k_sl), sl_floor=b.s0.SL_ATR, tp_rule=str(tp_rule),
              risk_sum_cap=0.05, allow=sh_adj["M_BOTH"], sizing_dec=dec,
              floor_mtd=float(floor_mtd), cluster=sh_adj["cluster_of"],
              risk_cap_nav=True, cash_break=True,
              warmup_days=int(sh_adj["warmup"]), rank_gate=True)
    if cost_bp is not None:
        kw["cost_bp"] = float(cost_bp)
    res = judge(panel, np.array(Gu, dtype=np.float64, copy=True),
                entry_map=sh_adj["ep"], **kw)
    assert res.audit["n_test_in_aggregates"] == 0, "n_test != 0"
    stats = g3._book_stats(res, sh_adj)
    stats["n_test"] = int(res.audit["n_test_in_aggregates"])
    stats["n_missed"] = int(res.n_missed_fill)
    stats["n_attempts"] = int(res.n_attempts)
    pc = np.asarray(res.pos_counts, dtype=float)
    stats["occupancy"] = round(float(pc.mean()), 2)
    stats["flat_share"] = round(float((pc == 0).mean()), 3)
    return stats, res, Gu


def fmt(f):
    return None if f is None else round(float(f), 3)


def main(argv=None) -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a = ap.parse_args(argv)
    n5 = _import(G5N5, "g8_n5_book_20261231")
    n1d = _import(G1D, "g6_n1_decay_20261230")
    ec, mod, p, judge, G = n5.fixture()

    rows = []
    for cfg in SWEEP:
        st, res, _ = book_pol(
            p, judge, G,
            k=cfg["k"], H=cfg["H"], guards=cfg["guards"], dec=cfg["dec"],
            floor_mtd=cfg["floor"],
            k_sl=cfg.get("k_sl", 2.0), tp_rule=cfg.get("tp_rule", "4sl"),
            tp_mult=cfg.get("tp_mult", 4.0))
        row = dict(name=cfg["name"], cfg={kk: cfg[kk] for kk in cfg if kk != "name"},
                   mean_pct=fmt(st["mean_pct"]), p5=fmt(st["p5"]), worst=fmt(st["worst"]),
                   maxDD=fmt(st["maxDD"]), n=int(st["n"]), T=fmt(st.get("turnover_T_Nav_per_month")),
                   cost=fmt(st["cost"]), c_bp=fmt(st["c_bp"]), r_w_bp=fmt(st["r_w_bp"]),
                   ev_bp=fmt(st.get("ev_bp")), occupancy=st["occupancy"],
                   flat_share=st["flat_share"], n_test=int(st["n_test"]))
        row["gates"] = dict(mean_gt_ctrl=bool(row["mean_pct"] > CONTROL_N5["mean"]),
                            p5=row["p5"] is None or row["p5"] >= GATE["p5"],
                            worst=row["worst"] is None or row["worst"] >= GATE["worst"],
                            maxDD=row["maxDD"] is None or row["maxDD"] >= GATE["maxDD"],
                            T=row["T"] is None or row["T"] <= GATE["T_max"])
        row["pass_gate_tails"] = bool(row["gates"]["p5"] and row["gates"]["worst"]
                                      and row["gates"]["maxDD"] and row["gates"]["T"])
        rows.append(row)
        print(f"[{time.time()-t0:6.1f}s] {cfg['name']:>10}: mean {row['mean_pct']}  "
              f"r_w {row['r_w_bp']}  n {row['n']}  T {row['T']}  p5 {row['p5']}  "
              f"worst {row['worst']}  maxDD {row['maxDD']}", flush=True)

    # parity контроля: control_k4 должен воспроизвести N5-канон (допуск 2 %)
    ctrl = rows[0]
    parity = dict(mean_diff=round(ctrl["mean_pct"] - CONTROL_N5["mean"], 4),
                  r_w_diff=round(ctrl["r_w_bp"] - CONTROL_N5["r_w"], 3),
                  n_diff=ctrl["n"] - CONTROL_N5["n"],
                  pass_=bool(abs(ctrl["mean_pct"] - CONTROL_N5["mean"]) <= 0.01
                             and abs(ctrl["r_w_bp"] - CONTROL_N5["r_w"]) <= 0.1
                             and abs(ctrl["n"] - CONTROL_N5["n"]) <= CONTROL_N5["n"] * TOL))
    if not parity["pass_"]:
        print("PARITY FAIL: control не воспроизвёл N5-канон — стоп.", flush=True)
        return 2

    # by_year для топ: прошедшие хвосты-ворота + все с r_w > ctrl, отсортированные по mean
    gate_rows = [r for r in rows[1:] if r["pass_gate_tails"]]
    gate_rows.sort(key=lambda r: r["mean_pct"], reverse=True)
    top = gate_rows[:3]
    # страховка: если прошедших <1 — взять топ-3 по r_w с хвостами; если и их нет — по mean
    if len(top) < 1:
        cands = sorted(rows[1:], key=lambda r: (r["mean_pct"], r["r_w_bp"]), reverse=True)
        top = cands[:3]
    for r in top:
        cfg = next(c for c in SWEEP if c["name"] == r["name"])
        st, res, _ = book_pol(p, judge, G, k=cfg["k"], H=cfg["H"], guards=cfg["guards"],
                              dec=cfg["dec"], floor_mtd=cfg["floor"],
                              k_sl=cfg.get("k_sl", 2.0), tp_rule=cfg.get("tp_rule", "4sl"),
                              tp_mult=cfg.get("tp_mult", 4.0))
        by = n1d.by_year(res, p["sh_adj"])
        r["by_year"] = {str(y): {kk: round(float(v), 3) if isinstance(v, float) else int(v)
                                 for kk, v in dict(by[str(y)]).items()}
                        for y in range(2019, 2026) if str(y) in by}

    best = None
    if gate_rows:
        best = gate_rows[0]["name"]

    out = dict(
        step="L5/L8 horizon+geometry+selectivity frontier (T-20261230-L5)",
        date="2026-12-31", seed=SEED, score="trend_ret_8_xgb_md6_lr03_n800",
        control_n5=CONTROL_N5, gate=GATE, parity=parity,
        n_configs=len(rows), rows=rows, top_by_year=top,
        best_gated=best, improved=bool(best and best != "control_k4"),
        verdict=dict(
            hypothesis=("CONFIRMED" if best else "NOT_CONFIRMED"),
            best=best,
            max_gated_mean=(rows[0]["mean_pct"] if best == "control_k4"
                            else (next((r["mean_pct"] for r in gate_rows
                                        if r["name"] == best), None))),
            note=("найден конфиг с mean > контроля при хвостах в воротах → полный протокол N5"
                  if (best and rows[[r["name"] for r in rows].index(best)]["mean_pct"]
                      > CONTROL_N5["mean"] + 1e-9)
                  else "улучшения по гейтнутому mean нет → честный FAIL рычага, следующий L")),
        elapsed_s=round(time.time() - t0, 1))

    REPORT.with_suffix(".json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("best_gated", "improved", "verdict", "elapsed_s")},
                     ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
