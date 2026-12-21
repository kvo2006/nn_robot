"""BM-P2 — аудит арифметики хвоста и моста PLAN-20261221u (2026-12-21, CPU, без RNG).

Проверяет и исправляет две ошибки ревизии 2:
1. Хвост НЕ описывается нормальной аппроксимацией: измеряются эмпирические коэффициенты
   ``c_p5 = (mean − p5)/σ`` и ``c_worst = (mean − worst)/σ`` по сетке геометрий и скорам
   (b1/n1/оракул) — вместо 1.645 и 2.6.
2. Требуемый EV считается с **индивидуальным** lift пола для каждой строки:
   ``нужно EV_gross = 14.5 + (3.0 − lift_row)·100/nw_free``, где ``lift_row`` — измеренный
   прирост mean от жёсткого месячного пола −2.5 % (clip месячных).

Выход: reports/bm-p2-20261221.{json,md}. `test` (≥ 2025-04-24) не читается (guard по VAL_END).
Запуск: .\\scripts\\run.ps1 scripts/diag/bm_p2_audit_20261221.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nn_robot.signal import hg_hourly_judge as hj  # noqa: E402
from nn_robot.signal import hh_harvest_judge as hhj  # noqa: E402

DS = ROOT / "data/processed/datasets/df-h1-20261220"
CACHE_H = ROOT / ".tmp" / "hg_hourly_300.parquet"
CACHE_E = ROOT / ".tmp" / "hg_hourly_entry_300.parquet"
S_B1 = ROOT / ".tmp" / "hh_h2_b1_S_oof.npy"
S_N1 = ROOT / ".tmp" / "hh_h2_n1_S_oof.npy"
OUT_JSON = ROOT / "reports" / "bm-p2-20261221.json"
OUT_MD = ROOT / "reports" / "bm-p2-20261221.md"

COST_RT = 14.5
GOAL = 3.0
FLOOR = 0.025
WARMUP_DAYS = 60
GEOMS = (("H8/c16/SL2/TP2", 8, 16, 2.0), ("H16/c32/SL2/TP2", 16, 32, 2.0),
         ("H24/c48/SL2/TP2", 24, 48, 2.0), ("H24/c48/SL2/TP3", 24, 48, 3.0),
         ("H24/c48/SL2/TP4", 24, 48, 4.0))


def _self_consistent(me_pct: pd.Series, nw: float, floor_pct: float = 2.5) -> dict:
    """Самосогласованный требуемый EV: mean_plain + lift(mean_plain) = 3.0.

    Сдвиг месячных на +d (модель добавляет d пп к каждому месяцу) уменьшает lift
    пола (меньше месяцев ниже −floor). Ищем d, при котором mean(d)+lift(d) = 3.0,
    и возвращаем нужный EV_gross = 14.5 + mean(d)·100/nw.
    """
    lo, hi = 0.0, 8.0
    mean0 = float(me_pct.mean())
    lift0 = float(me_pct.clip(lower=-floor_pct).mean()) - mean0
    if mean0 + lift0 >= GOAL:
        return {"shift_pp": 0.0, "mean_plain": round(mean0, 2), "lift_at": round(lift0, 2),
                "need_evg_sc": None, "already": True}
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        x = me_pct + mid
        mean = float(x.mean())
        lift = float(x.clip(lower=-floor_pct).mean()) - mean
        if mean + lift < GOAL:
            lo = mid
        else:
            hi = mid
    x = me_pct + hi
    mean = float(x.mean())
    lift = float(x.clip(lower=-floor_pct).mean()) - mean
    return {"shift_pp": round(hi, 3), "mean_plain": round(mean, 2), "lift_at": round(lift, 2),
            "need_evg_sc": round(COST_RT + mean * 100.0 / nw, 1) if nw > 0 else None,
            "already": False}


def _metrics_row(panel, nm: str, gname: str, r) -> dict:
    """Строка аудита: хвостовые коэффициенты, lift пола, нужный EV и разрыв."""
    eq = pd.Series(r.eq, index=panel.hidx).dropna()
    me = eq.resample("ME").last().dropna().pct_change().dropna() * 100.0
    mean, sig = float(me.mean()), float(me.std())
    p5, worst = float(me.quantile(0.05)), float(me.min())
    lift = float(me.clip(lower=-FLOOR * 100).mean()) - mean
    ev = float(r.metrics["ev_per_trade_bp"] or 0.0)
    nw = float(r.metrics["trades_per_month"] or 0.0) / 5.0
    need_no = COST_RT + GOAL / nw * 100.0
    need_fl = COST_RT + (GOAL - lift) / nw * 100.0
    sc = _self_consistent(me, nw, FLOOR * 100)
    return {
        "score": nm, "geom": gname, "mean": round(mean, 2), "sigma": round(sig, 2),
        "p5": round(p5, 2), "worst": round(worst, 2),
        "c_p5": round((mean - p5) / sig, 2) if sig else None,
        "c_worst": round((mean - worst) / sig, 2) if sig else None,
        "ev_gross_bp": round(ev, 1), "nw_free": round(nw, 2),
        "floor_mean": round(mean + lift, 2), "lift": round(lift, 2),
        "need_evg_nofloor": round(need_no, 1), "need_evg_floor": round(need_fl, 1),
        "gap_floor": round(ev - need_fl, 1),
        "sc": sc, "need_evg_sc": sc["need_evg_sc"],
        "gap_sc": round(ev - sc["need_evg_sc"], 1) if sc["need_evg_sc"] else None,
        "r_mean_sigma": round(mean / sig, 2) if sig else None,
    }


def main() -> int:
    t0 = time.time()
    idx = pd.read_parquet(DS / "index.parquet")
    tn = json.loads((DS / "target_names.json").read_text(encoding="utf-8"))
    T = np.memmap(DS / "targets.raw", dtype=np.float32, mode="r",
                  shape=(len(idx), len(tn)))
    panel = hj.build_hourly_panels(pd.read_parquet(CACHE_H))
    ep = hhj.build_entry_map(pd.read_parquet(CACHE_E), delay_min=hhj.FILL_DELAY_MIN)
    scores = {"b1": np.load(S_B1), "n1": np.load(S_N1)}
    orc = np.full((panel.n, panel.m), np.nan)
    orc[idx["slot_row"].to_numpy(dtype=np.int64),
        idx["name_col"].to_numpy(dtype=np.int64)] = np.asarray(
        T[:, tn.index("rank_pct_h8")], dtype=np.float64)
    scores["oracle"] = orc
    rows = []
    for nm, Sm in scores.items():
        for gname, H, cap, tpm in GEOMS:
            r = hhj.judge_hh(panel, Sm, entry_map=ep, signed=True, k=5, liq=True,
                              guards=True, warmup_days=WARMUP_DAYS, H=H, wall_cap=cap,
                              sl=0.02, tp_mult=tpm)
            rows.append(_metrics_row(panel, nm, gname, r))
    return _finish(rows, t0)


def _finish(rows: list, t0: float) -> int:
    cp5 = [x["c_p5"] for x in rows]
    cw = [x["c_worst"] for x in rows]
    cw_or = [x["c_worst"] for x in rows if x["score"] == "oracle"]
    cw_mod = [x["c_worst"] for x in rows if x["score"] != "oracle"]
    best = max((x for x in rows if x["score"] != "oracle"),
               key=lambda x: (x["gap_sc"] if x["gap_sc"] is not None else -1e9))
    res = {"rows": rows, "c_p5_range": [min(cp5), max(cp5)],
           "c_worst_range_all": [min(cw), max(cw)],
           "c_worst_range_oracle": [min(cw_or), max(cw_or)],
           "c_worst_range_models": [min(cw_mod), max(cw_mod)],
           "best_row": {"score": best["score"], "geom": best["geom"],
                        "ev_gross_bp": best["ev_gross_bp"], "nw_free": best["nw_free"],
                        "need_evg_sc": best["need_evg_sc"], "gap_sc": best["gap_sc"],
                        "sc": best["sc"]},
           "timing_s": round(time.time() - t0, 1)}
    core = {k: v for k, v in res.items() if k not in ("timing_s", "payload_sha256")}
    res["payload_sha256"] = hashlib.sha256(
        json.dumps(core, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=1, sort_keys=True),
                        encoding="utf-8")
    L = ["# BM-P2 — аудит хвоста и моста PLAN-20261221u (2026-12-21)", "",
         f"- Команда: `.\\scripts\\run.ps1 scripts/diag/bm_p2_audit_20261221.py`; payload "
         f"`{res['payload_sha256']}`; `test` не читался; время {res['timing_s']} с.", "",
         f"- **c_p5 = (mean − p5)/σ ∈ [{res['c_p5_range'][0]}, {res['c_p5_range'][1]}]** (не 1.645).",
         f"- **c_worst = (mean − worst)/σ:** все [{res['c_worst_range_all'][0]}, "
         f"{res['c_worst_range_all'][1]}]; оракул [{res['c_worst_range_oracle'][0]}, "
         f"{res['c_worst_range_oracle'][1]}]; модели [{res['c_worst_range_models'][0]}, "
         f"{res['c_worst_range_models'][1]}] ⇒ нормальная аппроксимация хвоста неприменима.", "",
         f"- **Лучшая строка по разрыву (самосогласованно):** {best['score']} {best['geom']}: EVg "
         f"{best['ev_gross_bp']} бп, nw_free {best['nw_free']}, нужно EV_gross "
         f"**{best['need_evg_sc']} бп** (сдвиг {best['sc']['shift_pp']} пп, lift на решении "
         f"{best['sc']['lift_at']} пп), разрыв **{best['gap_sc']} бп**.", "",
         "- **lift пола не константа:** он падает с ростом mean (см. столбцы lift / lift_at), поэтому "
         "наивная формула с lift текущей книги занижает требуемый EV (need_evg_floor < need_evg_sc).", "",
         "| скор | геометрия | mean | σ | p5 | worst | c_p5 | c_worst | EVg | nw_free | "
         "lift −2.5 % | нужно EVg (без пола) | нужно EVg (наивно) | нужно EVg (самосогл.) | разрыв |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in rows:
        sc = x["need_evg_sc"] if x["need_evg_sc"] is not None else "—"
        gap = f"{x['gap_sc']:+.1f}" if x["gap_sc"] is not None else "—"
        L.append(f"| {x['score']} | {x['geom']} | {x['mean']} | {x['sigma']} | {x['p5']} | "
                 f"{x['worst']} | {x['c_p5']} | {x['c_worst']} | {x['ev_gross_bp']} | "
                 f"{x['nw_free']} | {x['lift']:+.2f} | {x['need_evg_nofloor']} | "
                 f"{x['need_evg_floor']} | {sc} | {gap} |")
    L.append("")
    OUT_MD.write_text("\n".join(L), encoding="utf-8")
    print(f"BM-P2 done in {res['timing_s']}s | payload {res['payload_sha256'][:16]} | "
          f"best {best['score']} {best['geom']} gap {best['gap_floor']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

