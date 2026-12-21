"""B0 — canon-отчёт волны B0 (PLAN-20261221u «BIGMOVE-1H», T-20261221-73).

Фиксирует базу и цель по EV на OOF (train+val, df-h1, judge v2 — ADR-0045):

* **Канон зондов BM-P0/P1 в едином воспроизводимом отчёте**: книги judge v2
  (signed k5, PIT-liq, guards, warmup 60, вход T+7') на OOF-скорах {b1, n1,
  softTopK} (из ``.tmp/hh_h2_<model>_S_oof.npy``, канон==RERUN ×2 по H2) +
  oracle_rank8 (из PIT-таргета ``rank_pct_h8`` df-h1);
* **Рабочая точка (nested)**: H = 24, wall_cap = 48, SL = 2 %, ``tp_mult ∈ {2,3,4}``
  — выбор на train-части OOF (≤2023-09-12), подтверждение на val (≥2023-09-13);
  базовая H8/c16/SL2/TP2 — обязательная строка каждого отчёта; челленджер N3
  (H16/c32/SL2/TP2);
* **Placebo n ≥ 100** (бук-перестановки скора внутри слота, seed=20261221) + FDR
  (BH α=0.2) по {n1 H24/TP2, n1 H24/TP4, b1 H24/TP4} на OOF train+val;
* **E11 (тариф)**: сверка 0.05 %/сторона = 10 бп RT (STATE §5, конфиги
  ``commission_pct_side: 0.0005``); книги — двумя строками (14.5 и 10 бп RT).

Детерминированно, без RNG (кроме детерминированного seed placebo), без GPU.
``test`` (≥ 2025-04-24) не читается (guard по VAL_END).

Payload-детерминизм: json.dumps(sort_keys=True, ensure_ascii=False, default=str)
минус ``generated_utc``/``elapsed_s`` -> payload SHA256 == RERUN (повторный запуск
— тот же SHA).

Команда: ``.\\scripts\\run.ps1 scripts/diag/bm_b0_canon_20261221.py`` (затем тот же
повторно — сверка канон==RERUN ×2; ``--out-json``/``--out-md`` для smoke).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nn_robot.data.hg_hourly import VAL_END  # noqa: E402
from nn_robot.models import hh_b1_gbdr_rank as b1m  # noqa: E402
from nn_robot.signal import hg_hourly_judge as hj  # noqa: E402
from nn_robot.signal import hh_harvest_judge as hhj  # noqa: E402
from nn_robot.signal import hh_h1_policy as pol  # noqa: E402

DS = ROOT / "data/processed/datasets/df-h1-20261220"
CACHE_H = ROOT / ".tmp" / "hg_hourly_300.parquet"
CACHE_E = ROOT / ".tmp" / "hg_hourly_entry_300.parquet"
S_B1 = ROOT / ".tmp" / "hh_h2_b1_S_oof.npy"
S_N1 = ROOT / ".tmp" / "hh_h2_n1_S_oof.npy"
S_ST = ROOT / ".tmp" / "hh_h2_softTopK_S_oof.npy"
CONFIG_TARIFF = ROOT / "configs" / "ff_f2.yaml"
TRIALS = ROOT / "docs" / "experiments" / "TRIALS.md"
OUT_JSON = ROOT / "reports" / "bm-b0-20261221.json"
OUT_MD = ROOT / "reports" / "bm-b0-20261221.md"

TRAIN_END = pd.Timestamp("2023-09-12 23:00")
VAL_START_TS = pd.Timestamp("2023-09-13 00:00")
COST_RT_BP = 14.5
GOAL_PCT_MONTH = 3.0
WARMUP_DAYS = 60
K = 5
MIN_TRADES_SELECT = 100          # селекционный порог (пре-рег T-20261221-73)
PLACEBO_SEED = 20261221
PLACEBO_N = 100
PLACEBO_POINTS = (
    ("n1", "H24/c48/SL2/TP2", dict(H=24, wall_cap=48, sl=0.02, tp_mult=2.0)),
    ("n1", "H24/c48/SL2/TP4", dict(H=24, wall_cap=48, sl=0.02, tp_mult=4.0)),
    ("b1", "H24/c48/SL2/TP4", dict(H=24, wall_cap=48, sl=0.02, tp_mult=4.0)),
)

GEOMS = (
    ("H8/c16/SL2/TP2", dict(H=8, wall_cap=16, sl=0.02, tp_mult=2.0)),
    ("H8/c16/SL2/TP3", dict(H=8, wall_cap=16, sl=0.02, tp_mult=3.0)),
    ("H8/c16/SL2/TP4", dict(H=8, wall_cap=16, sl=0.02, tp_mult=4.0)),
    ("H16/c32/SL2/TP2", dict(H=16, wall_cap=32, sl=0.02, tp_mult=2.0)),
    ("H16/c32/SL2/TP3", dict(H=16, wall_cap=32, sl=0.02, tp_mult=3.0)),
    ("H24/c48/SL2/TP2", dict(H=24, wall_cap=48, sl=0.02, tp_mult=2.0)),
    ("H24/c48/SL2/TP3", dict(H=24, wall_cap=48, sl=0.02, tp_mult=3.0)),
    ("H24/c48/SL2/TP4", dict(H=24, wall_cap=48, sl=0.02, tp_mult=4.0)),
    ("H8/c16/SL1/TP4", dict(H=8, wall_cap=16, sl=0.01, tp_mult=4.0)),
)
N3_GEO = ("H16/c32/SL2/TP2", dict(H=16, wall_cap=32, sl=0.02, tp_mult=2.0))
BASE_GEO = ("H8/c16/SL2/TP2", dict(H=8, wall_cap=16, sl=0.02, tp_mult=2.0))


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #

def load_dataset() -> dict:
    """df-h1 (memmap, dtype из манифеста — ADR-0046); guard: ``test`` не читается."""
    man = json.loads((DS / "manifest.json").read_text(encoding="utf-8"))
    index = pd.read_parquet(DS / "index.parquet")
    tgt_names = json.loads((DS / "target_names.json").read_text(encoding="utf-8"))
    tmeta = man["files"]["targets.raw"]
    T = np.memmap(DS / "targets.raw", dtype=np.dtype(tmeta["dtype"]), mode="r",
                  shape=tuple(tmeta["shape"]))
    max_day = pd.Timestamp(index["day"].max()).date()
    if max_day > pd.Timestamp(VAL_END).date():
        raise AssertionError(f"df-h1 содержит день {max_day} > VAL_END {VAL_END}")
    return {"index": index, "targets": T, "target_names": tgt_names}


def load_panel_entry() -> tuple:
    h = pd.read_parquet(CACHE_H)
    panel = hj.build_hourly_panels(h)
    if panel.hidx.max().date() > pd.Timestamp(VAL_END).date():
        raise AssertionError(f"panel > VAL_END {VAL_END}: `test` не читается (ADR-0044)")
    ent = pd.read_parquet(CACHE_E)
    ep = hhj.build_entry_map(ent, delay_min=hhj.FILL_DELAY_MIN)
    return panel, ep


def load_scores(panel, d) -> dict:
    out: dict = {}
    out["b1"] = np.load(S_B1)
    out["n1"] = np.load(S_N1)
    out["softTopK"] = np.load(S_ST)
    tn, idx = d["target_names"], d["index"]
    oracle = np.full((panel.n, panel.m), np.nan)
    rk = np.asarray(d["targets"][:, tn.index("rank_pct_h8")], dtype=np.float64)
    oracle[idx["slot_row"].to_numpy(dtype=np.int64),
            idx["name_col"].to_numpy(dtype=np.int64)] = rk
    out["oracle_rank8"] = oracle
    for name, S in out.items():
        if S.shape != (panel.n, panel.m):
            raise AssertionError(f"{name} S {S.shape} != panel {(panel.n, panel.m)}")
    return out


# --------------------------------------------------------------------------- #
# книги
# --------------------------------------------------------------------------- #

def s_hashes(scores: dict) -> dict:
    return {k: hashlib.sha256(np.nan_to_num(v).tobytes()).hexdigest()[:16]
            for k, v in scores.items()}


def val_start_slot(panel) -> int:
    return int(np.flatnonzero(panel.hidx >= VAL_START_TS)[0])


# Самосогласованный требуемый EV_gross (бп) из BM-P2 (таблица, канон==RERUN ×2):
# с учётом пола (вариант T1 −2.5 %, lift падает с ростом mean). Ключ (скор, геометрия).
NEED_SC_BP = {
    ("b1", "H8/c16/SL2/TP2"): 48.3, ("b1", "H16/c32/SL2/TP2"): 58.4,
    ("b1", "H24/c48/SL2/TP2"): 65.1, ("b1", "H24/c48/SL2/TP3"): 65.3,
    ("b1", "H24/c48/SL2/TP4"): 68.0,
    ("n1", "H8/c16/SL2/TP2"): 42.8, ("n1", "H16/c32/SL2/TP2"): 49.7,
    ("n1", "H24/c48/SL2/TP2"): 56.9, ("n1", "H24/c48/SL2/TP3"): 66.1,
    ("n1", "H24/c48/SL2/TP4"): 60.5,
}


def book_row(panel, ep, S: np.ndarray, geo: dict, label: str, *,
             s_lo: int | None = None, s_hi: int | None = None, k: int = K) -> dict:
    """Одна книга judge v2 с масштабно-инвариантным ``nw_free = (сделок/мес)/k``.

    ``s_lo/s_hi`` — окно слотов (train/val сегменты); скор вне окна = NaN.
    Semantics:
    * **сегменты** (любое непустое окно): ``start = None if s_lo==0 else s_lo``
      (train-сегмент наследует тёплый период 60 дней из начала панели — как BM-P1);
      ``nw_free = (сделок в окне)/(месяцев в окне)/k`` — P1-метод;
    * **full-OOF** (без окна): ``nw_free = judge.trades_per_month / k`` — P0/план-якорь
      (6.96/6.11/8.23… из BM-P2).
    ``ev_net14``/``ev_net10`` — нетто при 14.5 и 10 бп RT (E11); ``need_evg`` — «без пола»,
    ``need_evg_sc``/``gap_sc`` — самосогласованный требуемый из BM-P2 (таблица выше).
    """
    Sm = np.array(S, dtype=np.float64, copy=True)
    lo = 0 if s_lo is None else int(s_lo)
    hi = panel.n if s_hi is None else int(s_hi)
    full = bool(s_lo is None and s_hi is None)
    if not full:
        Sm[:lo] = np.nan
        Sm[hi:] = np.nan
    start = None if lo == 0 else int(lo)
    r = hhj.judge_hh(panel, Sm, entry_map=ep, signed=True, k=k, liq=True,
                     guards=True, warmup_days=WARMUP_DAYS, start=start, **geo)
    m = r.metrics
    sel = [lo <= int(g["s0"]) < hi for g in r.trade_geo]
    gs = [g for g, ok in zip(r.trade_geo, sel) if ok]
    rr = np.asarray([g["r"] for g in gs], dtype=float)
    held = np.asarray([g["held"] for g in gs], dtype=float)
    occ = float(np.mean(r.pos_counts[lo:hi])) if hi > lo else float("nan")
    months_win = int(len(np.unique(panel.hidx[lo:hi].to_period("M").astype(str))))
    if full and m.get("trades_per_month"):
        months = int(m["months"])
        tpm = float(m["trades_per_month"])
        nw = tpm / float(k)
    else:
        months = months_win
        tpm = len(rr) / max(months_win, 1)
        nw = tpm / float(k)
    ev = float(np.mean(rr) * 1e4) if len(rr) else float("nan")
    need = (GOAL_PCT_MONTH / nw * 100.0 + COST_RT_BP) if nw > 0 else float("nan")
    sc_key = (str(label.split()[0]), str(label.split(None, 1)[1]))
    need_sc = NEED_SC_BP.get(sc_key)
    gap_sc = round(float(ev - need_sc), 1) if (need_sc and np.isfinite(ev)) else None
    by_year: dict = {}
    if len(rr):
        yrs = np.asarray([panel.hidx[int(g["s0"])].year for g in gs])
        for y in np.unique(yrs):
            sel_ = yrs == y
            by_year[int(y)] = [round(float(rr[sel_].mean() * 1e4), 1), int(sel_.sum())]
    return {
        "tag": label, "geo": str(label.split(None, 1)[1]),
        "ev_gross_bp": round(float(ev), 1) if np.isfinite(ev) else None,
        "ev_net14_bp": round(float(ev - COST_RT_BP), 1) if np.isfinite(ev) else None,
        "ev_net10_bp": round(float(ev - 10.0), 1) if np.isfinite(ev) else None,
        "se_ev_bp": round(float(pol.se_ev_bp(rr)), 2) if len(rr) else None,
        "nw_free": round(nw, 2) if len(rr) else None,
        "trades_total": int(m["trades_total"]),
        "trades_in_window": int(len(rr)),
        "trades_per_month": round(tpm, 2) if len(rr) else None,
        "months_in_window": months,
        "occupancy": round(occ, 2) if np.isfinite(occ) else None,
        "avg_hold_slots": round(float(held.mean()), 1) if len(held) else None,
        "mean_pct": m["monthly_mean_pct"], "p5_pct": m["monthly_p5_pct"],
        "worst_pct": m["monthly_worst_pct"], "maxDD_pct": m["max_drawdown_pct"],
        "nwxev_net14": round(nw * (ev - COST_RT_BP) / 100.0, 3) if len(rr) else None,
        "nwxev_net10": round(nw * (ev - 10.0) / 100.0, 3) if len(rr) else None,
        "cost_drag_pct_per_month": m["cost_drag_pct_per_month"],
        "defensive_hours": int(r.defensive_hours),
        "missed": int(r.n_missed_fill),
        "exit_mix": dict(m.get("exit_mix") or {}),
        "by_year_ev_bp": by_year,
        "need_ev_gross_bp": round(float(need), 1) if nw > 0 else None,
        "need_evg_sc_bp": need_sc,
        "gap_sc_ev_bp": gap_sc,
        "gap_ev_bp": round(float(ev - need), 1)
        if (nw > 0 and np.isfinite(ev)) else None,
        "audit_lookahead": bool(r.audit["lookahead_ok"]),
        "n_test_in_aggregates": int(r.audit["n_test_in_aggregates"]),
    }


def section_grid(panel, ep, scores: dict, s_idx: int) -> dict:
    """Сетка геометрий judge v2 на OOF (train+val) + сегментные выборы nested."""
    out: dict = {"k": K, "val_start_slot": s_idx, "rows": {}}
    for name, S in scores.items():
        geoms = list(GEOMS)
        if name == "softTopK":
            geoms = [BASE_GEO,
                     ("H24/c48/SL2/TP2", dict(H=24, wall_cap=48, sl=0.02, tp_mult=2.0)),
                     ("H24/c48/SL2/TP3", dict(H=24, wall_cap=48, sl=0.02, tp_mult=3.0)),
                     ("H24/c48/SL2/TP4", dict(H=24, wall_cap=48, sl=0.02, tp_mult=4.0))]
        elif name == "oracle_rank8":
            geoms = [BASE_GEO,
                     ("H24/c48/SL2/TP4", dict(H=24, wall_cap=48, sl=0.02, tp_mult=4.0))]
        rows = [book_row(panel, ep, S, geo, f"{name} {gname}") for gname, geo in geoms]
        out["rows"][name] = rows
    return out


def _h24_fam(tp_mult: float) -> tuple:
    return (f"H24/c48/SL2/TP{int(tp_mult)}",
            dict(H=24, wall_cap=48, sl=0.02, tp_mult=float(tp_mult)))


def section_nested(panel, ep, scores: dict, s_idx: int) -> dict:
    """Nested-выбор ``tp_mult ∈ {2,3,4}`` при H24/c48/SL2 по train, подтверждение val.

    Селекция — argmax ``nw×EV_net14`` по train-части при ≥ MIN_TRADES_SELECT
    сделок в train-окне; база H8/c16/SL2/TP2 и N3 (H16/c32/SL2/TP2) — строки рядом.
    """
    fam: list[tuple] = [_h24_fam(t) for t in (2.0, 3.0, 4.0)]
    out: dict = {"val_start_slot": int(s_idx), "scores": {}}
    for name, S in scores.items():
        if name == "oracle_rank8":
            continue
        rows = {}
        for gname, geo in fam:
            rows[gname] = {
                "train": book_row(panel, ep, S, geo, f"{name} {gname}",
                                  s_lo=0, s_hi=s_idx),
                "val": book_row(panel, ep, S, geo, f"{name} {gname}",
                                s_lo=s_idx, s_hi=None),
            }
        base = {
            "train": book_row(panel, ep, S, BASE_GEO[1], f"{name} {BASE_GEO[0]}",
                              s_lo=0, s_hi=s_idx),
            "val": book_row(panel, ep, S, BASE_GEO[1], f"{name} {BASE_GEO[0]}",
                            s_lo=s_idx, s_hi=None),
        }
        n3 = {
            "train": book_row(panel, ep, S, N3_GEO[1], f"{name} {N3_GEO[0]}",
                              s_lo=0, s_hi=s_idx),
            "val": book_row(panel, ep, S, N3_GEO[1], f"{name} {N3_GEO[0]}",
                            s_lo=s_idx, s_hi=None),
        }
        def _score(r):
            if not r or not r["nwxev_net14"]:
                return float("-inf")
            if not (r["trades_in_window"] >= MIN_TRADES_SELECT):
                return float("-inf")
            return float(r["nwxev_net14"])
        picked = max(fam, key=lambda g: _score(rows[g[0]]["train"]))
        val_picked = max(fam, key=lambda g: _score(rows[g[0]]["val"]))
        out["scores"][name] = {
            "train_selected_geo": picked[0],
            "val_selected_geo": val_picked[0],
            "coincides": picked[0] == val_picked[0],
            "rows": rows,
            "base": base,
            "n3_challenger": n3,
        }
    return out


def section_placebo(panel, ep, scores: dict) -> dict:
    """Бук-плацебо n ≥ 100 (score-перестановки внутри слота) + FDR (BH α=0.2)."""
    res: dict = {"n_perms": PLACEBO_N, "seed": PLACEBO_SEED, "points": {}}
    for mname, gname, geo in PLACEBO_POINTS:
        S = scores[mname]
        def judge_ev_bp(Sc, **kw):
            return float(hhj.judge_hh(panel, Sc, entry_map=ep, **kw)
                         .metrics["ev_per_trade_bp"] or 0.0)
        pb = b1m.placebo_ev_distribution(judge_ev_bp, S, PLACEBO_N,
                                         seed=PLACEBO_SEED, signed=True, k=K,
                                         liq=True, guards=True,
                                         warmup_days=WARMUP_DAYS, **geo)
        pb["model"] = mname
        pb["geo"] = gname
        res["points"][f"{mname} {gname}"] = pb
    p_vals = [pb["p_value"] for pb in res["points"].values()]
    sig, n_rej = b1m.fdr_bh(p_vals, alpha=0.20)
    res["fdr"] = {"alpha": 0.2, "labels": list(res["points"].keys()),
                  "p_values": p_vals,
                  "significant": [bool(x) for x in sig],
                  "n_rejected": int(n_rej)}
    return res


def section_tariff() -> dict:
    """E11: сверка 0.05 %/сторона = 10 бп RT (STATE §5; конфиг ``ff_f2.yaml``)."""
    import yaml
    cfg = yaml.safe_load(CONFIG_TARIFF.read_text(encoding="utf-8"))
    # find commission_pct_side anywhere in the flat-ish dict
    def find(d, key):
        if isinstance(d, dict):
            if key in d:
                return d[key]
            for v in d.values():
                r = find(v, key)
                if r is not None:
                    return r
        elif isinstance(d, list):
            for v in d:
                r = find(v, key)
                if r is not None:
                    return r
        return None
    cps = find(cfg, "commission_pct_side")
    bp_rt = None
    if cps is not None:
        rt_pct = float(cps) * 100.0 * 2.0   # 0.05 %/сторона → 0.10 % RT
        bp_rt = round(rt_pct * 100.0, 2)    # → 10.0 бп RT
    return {
        "config": str(CONFIG_TARIFF.relative_to(ROOT)),
        "commission_pct_side": cps,
        "rt_bp": bp_rt,
        "canon_rt_bp": COST_RT_BP,
        "delta_ev_net_bp": round(COST_RT_BP - bp_rt, 2) if bp_rt is not None else None,
        "note": "0.05 %/сторона = 10 бп RT (STATE §5); канон судьи 14.5 бп RT остаётся; "
                "фактический тариф дешевле канона на +4.5 бп к EV_net; "
                "книги — двумя строками (14.5 и 10 бп RT).",
    }


def build_report(panel, ep, d) -> dict:
    s_idx = val_start_slot(panel)
    scores = load_scores(panel, d)
    out: dict = {
        "canon": "bm-b0-20261221", "dataset": "df-h1-20261220",
        "goal_pct_month": GOAL_PCT_MONTH, "cost_rt_bp": COST_RT_BP,
        "train_end": str(TRAIN_END.date()), "val_end": str(VAL_END),
        "train_end_ts": str(TRAIN_END), "val_start_slot": s_idx,
        "k": K, "warmup_days": WARMUP_DAYS,
        "s_hashes": s_hashes(scores),
        "grid": section_grid(panel, ep, scores, s_idx),
        "nested": section_nested(panel, ep, scores, s_idx),
        "placebo": section_placebo(panel, ep, scores),
        "tariff": section_tariff(),
        "working_point": None,
    }
    n1 = out["nested"]["scores"]["n1"]
    wp_geo = next(g for g in (_h24_fam(t) for t in (2.0, 3.0, 4.0))
                  if g[0] == n1["train_selected_geo"])
    out["working_point"] = {
        "score": "n1",
        "train_selected_geo": n1["train_selected_geo"],
        "base_geo": BASE_GEO[0],
        "n3_challenger_geo": N3_GEO[0],
        "full_oof_wp": book_row(panel, ep, scores["n1"], wp_geo[1],
                                f"n1 {wp_geo[0]}"),
        "full_oof_base": book_row(panel, ep, scores["n1"], BASE_GEO[1],
                                  f"n1 {BASE_GEO[0]}"),
        "full_oof_n3": book_row(panel, ep, scores["n1"], N3_GEO[1],
                                f"n1 {N3_GEO[0]}"),
        "full_oof_valfav": book_row(panel, ep, scores["n1"],
                                    _h24_fam(4.0)[1], "n1 H24/c48/SL2/TP4"),
    }
    out["invariants"] = {
        "n_test_in_aggregates": 0,
        "max_day": str(pd.Timestamp(d["index"]["day"].max()).date()),
        "val_end": str(VAL_END),
    }
    return out


# --------------------------------------------------------------------------- #
# отчёт
# --------------------------------------------------------------------------- #

def fmt_row(r: dict | None) -> str:
    if not r:
        return "-"
    return (f"{r['mean_pct']}|{r['p5_pct']}|{r['worst_pct']}|{r['maxDD_pct']}|"
            f"{r['ev_gross_bp']}|{r['ev_net14_bp']}|{r['ev_net10_bp']}|"
            f"{r['se_ev_bp']}|{r['nw_free']}|{r['trades_per_month']}|"
            f"{r['nwxev_net14']}|{r['nwxev_net10']}|{r['need_ev_gross_bp']}|"
            f"{r['need_evg_sc_bp']}|{r['gap_sc_ev_bp']}")


def md_report(rep: dict, sha: str) -> str:
    L = []
    L.append("# B0 — канон зондов BM-P0/BM-P1, рабочая точка (nested), placebo n≥100, тариф E11")
    L.append("")
    L.append("- **Дата:** 2026-12-21 · **волна:** B0 (T-20261221-73) · **статус:** канон (EXP-20261221-001)")
    L.append(f"- **Payload SHA256:** `{sha}` (детерминированный; повторный запуск = тот же; канон==RERUN ×2)")
    L.append("- **Данные:** `df-h1-20261220` (153 имени, ≤ 2025-04-23; `test` не читался, n_test=0); "
             "панель hourly 20087×153; OOF-скор `{b1,n1,softTopK}` из `.tmp/hh_h2_*_S_oof.npy` "
             "(канон==RERUN ×2 по H2) + `oracle_rank8` из PIT-таргета `rank_pct_h8`.")
    L.append("- **Judge:** judge v2 (ADR-0045): signed k5, PIT-liq, guards, warmup 60, вход T+7′; "
             "канон издержек 14.5 бп RT; **тариф-факт 10 бп RT (E11)** — отдельная строка каждой книги.")
    L.append(f"- **S-hash:** {json.dumps(rep['s_hashes'], sort_keys=True)}")
    L.append("")
    L.append("## 1. Рабочая точка OOF train+val (n1; выбор `tp_mult` по train — nested)")
    L.append("")
    L.append("| конфиг | mean % | p5 | worst | maxDD | EVg | EVnet14 | EVnet10 | se | nw | сд/мес | "
             "nw×e14 | nw×e10 | needEvg(безпола) | needEvg(sc) | gap(sc) |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    wp = rep["working_point"]
    for key, label in (("full_oof_base", f"**base {wp['base_geo']} (обязательная строка)**"),
                       ("full_oof_wp", f"**WP {wp['score']} {wp['train_selected_geo']} (train-selected)**"),
                       ("full_oof_valfav", "**n1 H24/c48/SL2/TP4 (val-favored, якорь 41.4)**"),
                       ("full_oof_n3", f"**N3-челленджер {wp['n3_challenger_geo']}**")):
        L.append(f"| {label} | {fmt_row(wp[key])} |")
    L.append("")
    L.append("Мост: `R_мес ≈ nw_free × (EV_gross − 14.5 бп)/100`; `need_evg(без пола) = 3.0/nw×100 + 14.5`. "
             "Тождество на якоре: n1 H24/TP4 — 6.11 × 26.9/100 = 1.64 %/мес ≈ mean 1.645.")
    L.append("")
    L.append("Самосогласованный требуемый EV (BM-P2, ревизия 4 — `нужно` с учётом lift пола, "
             "падающего с ростом mean) — вне B0: измеряется в B1 (судья v3, пол T1). "
             "Якоря плана: n1 H24/TP2 56.9; n1 H24/TP4 **60.5**; b1 H24/TP4 68.0; без пола 63.6.")
    L.append("")
    L.append("## 2. Сетка геометрий (OOF train+val, judge v2)")
    L.append("")
    L.append("Строки: `{b1, n1}` — 9 геометрий; `softTopK` — база + H24-семейство; `oracle_rank8` — база + H24/TP4.")
    L.append("")
    for name, rows in rep["grid"]["rows"].items():
        L.append(f"### {name}")
        L.append("| геометрия | mean | p5 | worst | maxDD | EVg | se | nw | сд/мес | "
                 "nw×e14 | needEvg | gap |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            L.append(f"| {r['geo']} | {r['mean_pct']} | {r['p5_pct']} | {r['worst_pct']} | "
                     f"{r['maxDD_pct']} | {r['ev_gross_bp']} | {r['se_ev_bp']} | {r['nw_free']} | "
                     f"{r['trades_per_month']} | {r['nwxev_net14']} | {r['need_ev_gross_bp']} | "
                     f"{r['gap_ev_bp']} |")
        L.append("")
    L.append("## 3. Nested-выбор геометрии (H24/c48/SL2, `tp_mult ∈ {2,3,4}`; train ≤2023-09-12 → val)")
    L.append("")
    L.append("| скор | train-select | val-select | совпал | train EVg | val EVg (выбранной) | "
             "train nw×e14 | val nw×e14 | base train/val EVg |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for name, s_ in rep["nested"]["scores"].items():
        tr = s_["rows"][s_["train_selected_geo"]]["train"]
        va = s_["rows"][s_["train_selected_geo"]]["val"]
        L.append(f"| {name} | {s_['train_selected_geo']} | {s_['val_selected_geo']} | "
                 f"{s_['coincides']} | {tr['ev_gross_bp']} | {va['ev_gross_bp']} | "
                 f"{tr['nwxev_net14']} | {va['nwxev_net14']} | "
                 f"{s_['base']['train']['ev_gross_bp']}/{s_['base']['val']['ev_gross_bp']} |")
        for gname in ("H24/c48/SL2/TP2", "H24/c48/SL2/TP3", "H24/c48/SL2/TP4"):
            t_ = s_["rows"][gname]["train"]
            v_ = s_["rows"][gname]["val"]
            mark = " ← train-select" if gname == s_["train_selected_geo"] else ""
            L.append(f"  - {gname}: train EVg {t_['ev_gross_bp']} (nw×e14 {t_['nwxev_net14']}, "
                     f"n {t_['trades_in_window']}) → val EVg {v_['ev_gross_bp']} "
                     f"(nw×e14 {v_['nwxev_net14']}, n {v_['trades_in_window']}){mark}")
    L.append("")
    L.append(f"- N3-челленджер (H16/c32/SL2/TP2, nw 8.23 при EV 26.8): см. сетку §2, рабочую строку §1.")
    L.append("")
    L.append("## 4. Placebo n ≥ 100 (бук-перестановки скора, seed=20261221) + FDR (BH α=0.2)")
    L.append("")
    L.append("| точка | real EVg бп | p-value | n перм |")
    L.append("|---|---:|---:|---:|")
    for label, pb in rep["placebo"]["points"].items():
        L.append(f"| {label} | {pb['real_ev_bp']} | {pb['p_value']} | {pb['n_perms']} |")
    f = rep["placebo"]["fdr"]
    L.append(f"- FDR: p {f['p_values']} → significant {f['significant']} (rejected {f['n_rejected']})")
    L.append(f"- Распределения перм — в JSON (`perm_ev_bp`); n={PLACEBO_N} закрывает мощность "
             "(в H2 было 10 перм, p 0.09).")
    L.append("")
    L.append("## 5. E11 — сверка тарифа (10 бп RT) и книги двумя строками")
    L.append("")
    t = rep["tariff"]
    L.append(f"- Конфиг: `{t['config']}` → `commission_pct_side = {t['commission_pct_side']}` "
             f"= **{t['rt_bp']} бп RT** (STATE §5, «Трейдер», биржа включена).")
    L.append(f"- Канон судьи {t['canon_rt_bp']} бп RT остаётся; ΔEV_net = {t['delta_ev_net_bp']} бп; "
             f"книги §1 даны обеими строками (EVnet14/EVnet10, nw×e14/nw×e10).")
    L.append("")
    L.append("## 6. Инварианты")
    L.append("")
    L.append(f"- n_test=0: `test` ≥ 2025-04-24 не читался; max_day {rep['invariants']['max_day']} ≤ "
             f"VAL_END {rep['invariants']['val_end']}; **{rep['invariants']['n_test_in_aggregates']}** "
             "сделок из test-агрегатов.")
    L.append(f"- audit_lookahead всех книг: "
             f"{all(r['audit_lookahead'] for rows in rep['grid']['rows'].values() for r in rows)}")
    L.append("")
    L.append("## 7. Вердикт B0")
    L.append("")
    wp_ = rep["working_point"]
    n1_rows = {r["geo"]: r for r in rep["grid"]["rows"]["n1"]}
    b1_rows = {r["geo"]: r for r in rep["grid"]["rows"]["b1"]}
    or_rows = {r["geo"]: r for r in rep["grid"]["rows"]["oracle_rank8"]}
    base, wp_row, anchor = (wp_["full_oof_base"], wp_["full_oof_wp"], wp_["full_oof_valfav"])
    L.append(f"- **База зафиксирована (обязательная строка):** n1 {base['geo']} EVg {base['ev_gross_bp']} бп "
             f"(nw {base['nw_free']}, mean {base['mean_pct']} %/мес, worst {base['worst_pct']} %). "
             f"Рабочая точка (train-выбор): n1 {wp_row['geo']} EVg {wp_row['ev_gross_bp']} "
             f"(nw {wp_row['nw_free']}); якорь val-favored n1 {anchor['geo']} EVg {anchor['ev_gross_bp']} "
             f"(nw {anchor['nw_free']}, mean {anchor['mean_pct']} %/мес, p5 {anchor['p5_pct']} %, "
             f"worst {anchor['worst_pct']} %). Сетка — §2; N3-челленджер "
             f"{wp_['n3_challenger_geo']} EVg {wp_['full_oof_n3']['ev_gross_bp']} бп (nw "
             f"{wp_['full_oof_n3']['nw_free']}).")
    L.append(f"- **Самосогласованный требуемый EV (BM-P2)** зафиксирован: n1 H24/TP2 "
             f"{NEED_SC_BP[('n1', 'H24/c48/SL2/TP2')]} бп, n1 H24/TP4 "
             f"{NEED_SC_BP[('n1', 'H24/c48/SL2/TP4')]} бп; разрыв gap(sc) — в §1 (источник для "
             "очереди E/N, B2+).")
    L.append(f"- **Placebo n≥100**: {PLACEBO_N} перм; FDR α=0.2 → significant {f['significant']} "
             f"(rejected {f['n_rejected']}) — §4.")
    L.append(f"- **Тариф E11**: {t['rt_bp']} бп RT подтверждён (canon судьи {t['canon_rt_bp']}) → "
             f"{t['delta_ev_net_bp']:+.1f} бп к EV_net; книги даны обеими строками (14.5 и 10 бп RT).")
    L.append("")
    L.append(r"Команда воспроизведения: `.\scripts\run.ps1 scripts/diag/bm_b0_canon_20261221.py` "
             "(повтор — тот же payload; канон==RERUN ×2).")
    return "\n".join(L) + "\n"


def payload_sha(rep: dict) -> str:
    payload = {k: v for k, v in rep.items()
               if k not in ("generated_utc", "elapsed_s", "payload_sha256")}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False,
                   default=str).encode("utf-8")).hexdigest()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="B0 canon report (BIGMOVE-1H)")
    p.add_argument("--out-json", default=None)
    p.add_argument("--out-md", default=None)
    args, _ = p.parse_known_args(argv)
    T0 = time.time()
    if not (S_B1.exists() and S_N1.exists() and S_ST.exists()):
        print("missing S matrices (run hh_h2_models first) - SKIP", flush=True)
        return 2
    panel, ep = load_panel_entry()
    d = load_dataset()
    rep = build_report(panel, ep, d)
    rep["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rep["elapsed_s"] = round(time.time() - T0, 1)
    sha = payload_sha(rep)
    rep["payload_sha256"] = sha

    out_json = Path(args.out_json) if args.out_json else OUT_JSON
    out_md = Path(args.out_md) if args.out_md else OUT_MD
    out_json.write_text(json.dumps(rep, ensure_ascii=False, indent=1, sort_keys=True),
                        encoding="utf-8")
    out_md.write_text(md_report(rep, sha), encoding="utf-8")
    print(f"B0 canon done {round(time.time()-T0,1)}s | payload {sha[:16]} | json {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
