"""BM-P0 — количественный зонд-основание плана PLAN-20261221v «BIGMOVE-1H».

Зонд НЕ является артефактом приёмки: он даёт числа, из которых выводится план
(аналогично ``hh_p0`` для PLAN-20261220t).  Детерминированный, CPU, без сети/GPU.

Разделы:

* **A facts** — панель: имена/слоты/дни/часы, ликвидные имена (PIT train-медиана
  ≥ 3 млн ₽), покрытие entry-map (T+7 мин), границы train/val.
* **B moves** — экономика «крупного движения»: распределение |gross ret_h8|,
  доля движений ≥ порогов, условная структура (кросс-секционный ранг ``rv_1m`` и
  ``ret_1h`` → средний |ret_h8| и знак), ранговая корреляция (Spearman),
  раздельно train (≤2023-09-12) и val (≤2025-04-23).
* **C geom** — сетка геометрий ``judge v2`` (SL/TP-кратность/H/wall_cap) на OOF-
  скорах ``b1``/``n1`` (H2) и оракуле ``rank_pct_h8``: EV_gross, nw, mean/p5/
  worst/maxDD, требуемый EV по мосту ``3 %/мес = nw × (EV_gross − 14.5 бп)``.
* **D trail** — «даём прибыли расти»: MFE (max favorable excursion) сделок
  базовой книги b1 и симуляция трейлинг-выхода (без фиксированного TP) при
  δ ∈ {0.5, 1, 2 %} × H ∈ {8, 24} — оценка сверху (ёмкость не учтена).

Инварианты: ``test`` (≥ 2025-04-24) не читается (guard по ``VAL_END``);
без RNG (перестановки — только явным ``--placebo`` с фиксированным сидом);
dtype признаков/таргетов — из манифеста (ADR-0046).

Запуск:
    .\\scripts\\run.ps1 scripts/diag/bm_p0_probe_20261221.py
    .\\scripts\\run.ps1 scripts/diag/bm_p0_probe_20261221.py --placebo 10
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
OUT_JSON = ROOT / "reports" / "bm-p0-20261221.json"
OUT_MD = ROOT / "reports" / "bm-p0-20261221.md"

TRAIN_END = pd.Timestamp("2023-09-12 23:00")   # граница train/val плана
COST_RT_BP = 14.5                              # канон судьи (7.25 бп/сторона)
GOAL_PCT_MONTH = 3.0                           # T-20261217-54: mean >= 3 %/мес
WARMUP_DAYS = 60
SL_TP_MOVES = (0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10)
TRAIL_DELTAS = (0.005, 0.01, 0.02)
TRAIL_H = (8, 24)


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #

def load_dataset() -> dict:
    """df-h1 (memmap, dtype из манифеста — ADR-0046); guard: ``test`` не читается."""
    man = json.loads((DS / "manifest.json").read_text(encoding="utf-8"))
    index = pd.read_parquet(DS / "index.parquet")
    feat_names = json.loads((DS / "feature_names.json").read_text(encoding="utf-8"))
    tgt_names = json.loads((DS / "target_names.json").read_text(encoding="utf-8"))
    n = len(index)
    fmeta = man["files"]["features.raw"]
    tmeta = man["files"]["targets.raw"]
    X = np.memmap(DS / "features.raw", dtype=np.dtype(fmeta["dtype"]), mode="r",
                  shape=tuple(fmeta["shape"]))
    T = np.memmap(DS / "targets.raw", dtype=np.dtype(tmeta["dtype"]), mode="r",
                  shape=tuple(tmeta["shape"]))
    if X.shape[0] != n or T.shape[0] != n:
        raise AssertionError("df-h1: rows mismatch")
    max_day = pd.Timestamp(index["day"].max()).date()
    if max_day > pd.Timestamp(VAL_END).date():
        raise AssertionError(f"df-h1 содержит день {max_day} > VAL_END {VAL_END}")
    return {"manifest": man, "index": index, "features": X, "targets": T,
            "feature_names": feat_names, "target_names": tgt_names}


def load_panel() -> tuple:
    """Панель HOURLY (≤ VAL_END) + entry-map (T+7) + PIT-маска ликвидности."""
    h = pd.read_parquet(CACHE_H)
    panel = hj.build_hourly_panels(h)
    ent = pd.read_parquet(CACHE_E)
    ep = hhj.build_entry_map(ent, delay_min=hhj.FILL_DELAY_MIN)
    liq = hhj.train_liquidity_mask(panel)
    return panel, ep, liq


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Ранговая корреляция (через pandas.rank, без scipy)."""
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < 10:
        return float("nan")
    ra = pd.Series(a[m]).rank(method="average").to_numpy()
    rb = pd.Series(b[m]).rank(method="average").to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _q(x) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {}
    qs = np.quantile(x, [0.5, 0.75, 0.9, 0.95, 0.99])
    return {"n": int(len(x)), "mean": round(float(x.mean()), 5),
            "p50": round(float(qs[0]), 5), "p75": round(float(qs[1]), 5),
            "p90": round(float(qs[2]), 5), "p95": round(float(qs[3]), 5),
            "p99": round(float(qs[4]), 5)}


# --------------------------------------------------------------------------- #
# A facts
# --------------------------------------------------------------------------- #

def section_facts(panel, ep, liq, d) -> dict:
    idx = d["index"]
    days = pd.to_datetime(idx["day"])
    hours = panel.slot_hour
    hcount = pd.Series(hours).value_counts().sort_index()
    bars_per_slot = panel.valid.sum(axis=1).mean()
    liq_secids = [s for s, ok in zip(panel.secids, liq) if ok]
    cov = tot = 0
    for s0 in range(panel.n):
        day_ts = panel.slot_day[s0]
        hr = int(panel.slot_hour[s0])
        for c in range(panel.m):
            if not liq[c] or not panel.valid[s0, c]:
                continue
            tot += 1
            if (panel.secids[c], day_ts, hr) in ep:
                cov += 1
    return {
        "n_slots": int(panel.n), "n_names": int(panel.m),
        "n_names_liq": int(len(liq_secids)),
        "n_days_panel": int(len(np.unique(panel.day_idx))),
        "days_range": [str(panel.hidx.min().date()), str(panel.hidx.max().date())],
        "hour_share": {int(k): round(float(v) / float(len(hours)), 4)
                       for k, v in hcount.items()},
        "mean_names_per_slot": round(float(bars_per_slot), 1),
        "entry_map_keys": int(len(ep)),
        "entry_coverage_liq_valid_cells": round(float(cov) / max(tot, 1), 4),
        "df_h1_rows": int(len(idx)),
        "df_h1_days": int(days.nunique()),
        "df_h1_train_rows": int((days <= TRAIN_END).sum()),
        "df_h1_val_rows": int((days > TRAIN_END).sum()),
        "val_share_rows": round(float((days > TRAIN_END).mean()), 4),
        "cost_rt_bp": COST_RT_BP, "goal_pct_month": GOAL_PCT_MONTH,
        "liq_secids": liq_secids,
    }


# --------------------------------------------------------------------------- #
# B moves
# --------------------------------------------------------------------------- #

def section_moves(panel, liq, d) -> dict:
    """Распределение крупных движений и условная структура (PIT-ранги по слоту)."""
    idx = d["index"]
    X, T = d["features"], d["targets"]
    fn, tn = d["feature_names"], d["target_names"]
    j_ret8 = tn.index("ret_net_h8")
    j_rank8 = tn.index("rank_pct_h8")
    j_rv = fn.index("rv_1m")
    j_ret1h = fn.index("ret_1h")

    ret8 = np.asarray(T[:, j_ret8], dtype=np.float64)
    gross8 = ret8 + COST_RT_BP / 1e4
    rv = np.asarray(X[:, j_rv], dtype=np.float64)
    ret1h = np.asarray(X[:, j_ret1h], dtype=np.float64)

    slot = idx["slot_row"].to_numpy(dtype=np.int64)
    nm = idx["name_col"].to_numpy(dtype=np.int64)
    day = pd.to_datetime(idx["day"])
    uniq = np.sort(day.unique())
    dmap = {ts: i for i, ts in enumerate(uniq)}
    day_rank = day.map(dmap).to_numpy(dtype=np.int64)
    liq_ok = np.asarray(liq, dtype=bool)[nm]
    keep = liq_ok & (day_rank >= WARMUP_DAYS) & np.isfinite(gross8)
    tr = keep & (day <= TRAIN_END)
    va = keep & (day > TRAIN_END)

    out: dict = {"n_keep": int(keep.sum()), "n_train": int(tr.sum()),
                 "n_val": int(va.sum())}
    out["abs_ret8_gross"] = {seg: _q(np.abs(gross8[m])) for seg, m in
                             (("train", tr), ("val", va))}
    out["share_ge"] = {}
    for seg, m in (("train", tr), ("val", va), ("all", keep)):
        a = np.abs(gross8[m])
        out["share_ge"][seg] = {f"{int(t * 1e4)}bp": round(float((a >= t).mean()), 4)
                                for t in SL_TP_MOVES}
    out["big_movers_per_slot"] = {}
    for seg, m in (("train", tr), ("val", va)):
        a = np.abs(gross8[m])
        df = pd.DataFrame({"slot": slot[m], "big4": a >= 0.04, "big6": a >= 0.06,
                           "big8": a >= 0.08})
        g = df.groupby("slot")[["big4", "big6", "big8"]].sum()
        out["big_movers_per_slot"][seg] = {
            k: {"mean": round(float(g[k].mean()), 2),
                "share_slot_any": round(float((g[k] >= 1).mean()), 3)}
            for k in ("big4", "big6", "big8")}
    r8 = np.asarray(T[:, j_rank8], dtype=np.float64)
    df = pd.DataFrame({"slot": slot[keep], "absr": np.abs(gross8[keep]),
                       "rk": r8[keep]})
    cnt = df.groupby("slot")["rk"].transform("size")
    top = df.groupby("slot")["rk"].rank(pct=True)
    sel = df[top >= (1.0 - 5.0 / cnt)]
    out["top5_absret8_gross_bp"] = {
        "mean": round(float(sel["absr"].mean() * 1e4), 1),
        "p50": round(float(sel["absr"].median() * 1e4), 1)}

    def _xs_rank(v: np.ndarray, mask: np.ndarray) -> np.ndarray:
        s = pd.Series(np.where(mask, v, np.nan))
        return s.groupby(pd.Series(slot)).rank(pct=True).to_numpy()

    cond = {}
    for seg, m in (("train", tr), ("val", va)):
        r_rv = _xs_rank(rv, m)
        r_r1 = _xs_rank(ret1h, m)
        for label, rk in (("rv_1m", r_rv), ("ret_1h", r_r1)):
            rows = []
            for q in range(10):
                mm = m & (rk > q / 10.0) & (rk <= (q + 1) / 10.0)
                if not mm.any():
                    continue
                rows.append({
                    "decile": q, "n": int(mm.sum()),
                    "mean_ret8_bp": round(float(np.nanmean(gross8[mm]) * 1e4), 1),
                    "mean_absret8_bp": round(float(np.nanmean(np.abs(gross8[mm])) * 1e4), 1),
                    "share_abs_ge4pct": round(float((np.abs(gross8[mm]) >= 0.04).mean()), 4),
                })
            cond[f"{seg}:{label}"] = rows
    out["decile_tables"] = cond
    out["spearman"] = {}
    for seg, m in (("train", tr), ("val", va)):
        out["spearman"][seg] = {
            "corr_ret1h_ret8": round(spearman(ret1h[m], gross8[m]), 4),
            "corr_absret1h_absret8": round(spearman(np.abs(ret1h[m]), np.abs(gross8[m])), 4),
            "corr_rv1m_absret8": round(spearman(rv[m], np.abs(gross8[m])), 4),
        }
    return out


# --------------------------------------------------------------------------- #
# C geom
# --------------------------------------------------------------------------- #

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


def book_row(panel, S: np.ndarray, ep: dict, geo: dict, label: str,
             k: int = 5) -> dict:
    """Одна книга judge v2 с **масштабно-инвариантным** ``nw``.

    ``nw_free = (сделок/мес)/k`` — развёрнутый нотионал в месяц в долях NAV
    (при равных весах ``nav/k``); не зависит от компаундирования (в отличие от
    ``Σ w/мес`` из ``book_metrics``, где ``w`` абсолютный и растёт с NAV).
    Мост: ``R_мес ≈ nw_free × (EV_gross − cost)``.
    """
    r = hhj.judge_hh(panel, S, entry_map=ep, signed=True, k=k, liq=True,
                     guards=True, warmup_days=WARMUP_DAYS, **geo)
    m = r.metrics
    rr = np.asarray([g["r"] for g in r.trade_geo], dtype=float)
    held = np.asarray([g["held"] for g in r.trade_geo], dtype=float)
    start = int(r.audit["warmup_slots"])
    occ = float(np.mean(r.pos_counts[start:])) if panel.n > start else float("nan")
    tpm = float(m["trades_per_month"] or 0.0)
    nw = tpm / float(k)
    ev = float(m["ev_per_trade_bp"] or 0.0)
    need = (GOAL_PCT_MONTH / nw * 100.0 + COST_RT_BP) if nw > 0 else float("nan")
    by_year: dict = {}
    if len(rr):
        yrs = np.asarray([panel.hidx[int(g["s0"])].year for g in r.trade_geo])
        for y in np.unique(yrs):
            sel = yrs == y
            by_year[int(y)] = [round(float(rr[sel].mean() * 1e4), 1), int(sel.sum())]
    return {
        "by_year_ev_bp": by_year,
        "tag": label, "ev_gross_bp": round(ev, 1),
        "se_ev_bp": round(float(pol.se_ev_bp(rr)), 2) if len(rr) else float("nan"),
        "nw_free": round(nw, 2), "trades_total": int(m["trades_total"]),
        "trades_per_month": round(tpm, 2), "occupancy": round(occ, 2),
        "avg_hold_slots": round(float(held.mean()), 1) if len(held) else None,
        "mean_pct": m["monthly_mean_pct"], "p5_pct": m["monthly_p5_pct"],
        "worst_pct": m["monthly_worst_pct"], "maxDD_pct": m["max_drawdown_pct"],
        "nwxev_net14": round(nw * (ev - COST_RT_BP) / 100.0, 2),
        "cost_drag_pct_per_month": m["cost_drag_pct_per_month"],
        "defensive_hours": int(r.defensive_hours),
        "exit_mix": dict(m.get("exit_mix") or {}),
        "need_ev_gross_bp": round(float(need), 1),
        "gap_ev_bp": round(float(ev - need), 1),
    }


def section_geom(panel, ep, scores: dict, k: int = 5) -> dict:
    """Сетка геометрий на OOF-скорах + требуемый EV по мосту цели."""
    out: dict = {"k": k, "rows": {}}
    for name, S in scores.items():
        rows = []
        for gname, geo in GEOMS:
            rows.append(book_row(panel, S, ep, geo, f"{name} {gname}", k=k))
        out["rows"][name] = rows
    return out


def section_mag_pick(panel, liq, d, scores: dict, k: int = 5) -> dict:
    """precision@k по величине движения и EV «сырых» ставок top-k (без судьи).

    На каждом слоте (warmup, ликвидные имена) берём top-k по ``|S − mean|`` со
    стороной ``sign(S − mean)``; считаем долю ``|gross ret_h8| >= 4 %`` и средний
    знаковый ``gross ret_h8`` (EV) — связка «модель → крупное движение».
    """
    idx = d["index"]
    T, tn = d["targets"], d["target_names"]
    ret8 = np.asarray(T[:, tn.index("ret_net_h8")], dtype=np.float64) + COST_RT_BP / 1e4
    slot = idx["slot_row"].to_numpy(dtype=np.int64)
    day = pd.to_datetime(idx["day"])
    uniq = np.sort(day.unique())
    dmap = {ts: i for i, ts in enumerate(uniq)}
    day_rank = day.map(dmap).to_numpy(dtype=np.int64)
    keep = (np.asarray(liq, dtype=bool)[idx["name_col"].to_numpy(dtype=np.int64)]
            & (day_rank >= WARMUP_DAYS) & np.isfinite(ret8))
    R = np.full((panel.n, panel.m), np.nan)
    R[slot[keep], idx["name_col"].to_numpy(dtype=np.int64)[keep]] = ret8[keep]
    out = {}
    for name, S in scores.items():
        picks_r, picks_abs = [], []
        for s in range(panel.n):
            row, rr = S[s], R[s]
            fin = np.isfinite(row) & np.isfinite(rr) & liq & panel.valid[s]
            ii = np.flatnonzero(fin)
            if len(ii) < 10:
                continue
            mu = float(np.mean(row[ii]))
            order = ii[np.argsort(-np.abs(row[ii] - mu), kind="stable")][:k]
            sd = np.sign(row[order] - mu)
            picks_r.append(sd * rr[order])
            picks_abs.append(np.abs(rr[order]))
        a = np.concatenate(picks_r) if picks_r else np.array([])
        ab = np.concatenate(picks_abs) if picks_abs else np.array([])
        out[name] = {
            "n_bets": int(len(a)),
            "ev_gross_bp": round(float(a.mean() * 1e4), 1) if len(a) else None,
            "mean_absmove_bp": round(float(ab.mean() * 1e4), 1) if len(ab) else None,
            "precision_ge4pct": round(float((ab >= 0.04).mean()), 4) if len(ab) else None,
            "share_abs_ge8pct": round(float((ab >= 0.08).mean()), 4) if len(ab) else None,
            "ev_on_ge4pct_bp": round(float(a[ab >= 0.04].mean() * 1e4), 1)
            if (ab >= 0.04).any() else None,
            "ev_on_lt4pct_bp": round(float(a[ab < 0.04].mean() * 1e4), 1)
            if (ab < 0.04).any() else None,
        }
    return out


def section_placebo(panel, ep, S: np.ndarray, n_perms: int, geo: dict,
                    label: str) -> dict:
    def judge_ev_bp(Sc, **kw):
        return float(hhj.judge_hh(panel, Sc, entry_map=ep, **kw)
                     .metrics["ev_per_trade_bp"] or 0.0)
    pb = b1m.placebo_ev_distribution(judge_ev_bp, S, int(n_perms), seed=20261221,
                                     signed=True, k=5, liq=True, guards=True,
                                     warmup_days=WARMUP_DAYS, **geo)
    pb["label"] = label
    return pb


# --------------------------------------------------------------------------- #
# D trail: MFE + трейлинг-выход на сделках базовой книги
# --------------------------------------------------------------------------- #

def _own_bars_after(panel, s0: int, col: int, H: int):
    """Индексы следующих H собственных баров имени после слота ``s0``."""
    out = []
    s = s0 + 1
    while s < panel.n and len(out) < H:
        if panel.valid[s, col]:
            out.append(s)
        s += 1
    return out


def section_trail(panel, ep, S: np.ndarray, base_geo: dict) -> dict:
    """MFE и трейлинг-выход на сделках базовой книги (оценка сверху)."""
    r = hhj.judge_hh(panel, S, entry_map=ep, signed=True, k=5, liq=True,
                     guards=True, warmup_days=WARMUP_DAYS, **base_geo)
    sid = {s: i for i, s in enumerate(panel.secids)}
    geo = r.trade_geo
    out: dict = {"n_trades": len(geo), "base_ev_gross_bp": r.metrics["ev_per_trade_bp"]}
    mfe = {H: [] for H in TRAIL_H}
    trail_stats = {f"H{H}_d{int(d * 1000)}": [] for H in TRAIL_H for d in TRAIL_DELTAS}
    hits = {k: 0 for k in trail_stats}
    for g in geo:
        col = sid[g["secid"]]
        s0, sd, entry = int(g["s0"]), int(g["sd"]), float(g["entry"])
        for H in TRAIL_H:
            bars = _own_bars_after(panel, s0, col, H)
            if not bars:
                continue
            ext = np.asarray([(panel.high[s, col] if sd == 1 else panel.low[s, col])
                              for s in bars], dtype=float)
            if np.isfinite(ext).any():
                best = np.nanmax(ext) if sd == 1 else np.nanmin(ext)
                mfe[H].append(sd * (best / entry - 1.0))
            for d in TRAIL_DELTAS:
                best, x = entry, None
                for s in bars:
                    o, hi, lo = panel.open[s, col], panel.high[s, col], panel.low[s, col]
                    if not (np.isfinite(hi) and np.isfinite(lo)):
                        continue
                    if sd == 1:
                        lvl = best * (1.0 - d)
                        if np.isfinite(o) and o <= lvl:
                            x = o
                            break
                        if lo <= lvl:
                            x = lvl
                            break
                        best = max(best, hi)
                    else:
                        lvl = best * (1.0 + d)
                        if np.isfinite(o) and o >= lvl:
                            x = o
                            break
                        if hi >= lvl:
                            x = lvl
                            break
                        best = min(best, lo)
                if x is None:
                    x = panel.close[bars[-1], col]
                if not np.isfinite(x):
                    continue
                rr = sd * (x / entry - 1.0)
                trail_stats[f"H{H}_d{int(d * 1000)}"].append(rr)
                if rr > 0:
                    hits[f"H{H}_d{int(d * 1000)}"] += 1
    out["mfe"] = {}
    for H, v in mfe.items():
        if not v:
            continue
        a = np.asarray(v)
        out["mfe"][f"H{H}"] = {
            **_q(a),
            "share_ge_6pct": round(float((a >= 0.06).mean()), 4),
            "share_ge_8pct": round(float((a >= 0.08).mean()), 4),
            "share_ge_10pct": round(float((a >= 0.10).mean()), 4)}
    out["trail"] = {}
    for k, v in trail_stats.items():
        if not v:
            continue
        a = np.asarray(v)
        out["trail"][k] = {"n": int(len(a)),
                           "ev_gross_bp": round(float(a.mean() * 1e4), 1),
                           "mean_abs_bp": round(float(np.abs(a).mean() * 1e4), 1),
                           "hit_share": round(hits[k] / max(len(a), 1), 4)}
    return out


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #

def build_md(res: dict) -> str:
    L: list[str] = []
    A = res["facts"]
    L.append("# BM-P0 — количественный зонд «BIGMOVE-1H» (2026-12-21)")
    L.append("")
    L.append("- **Назначение:** основание плана `PLAN-20261221v` (не артефакт приёмки); "
             f"`test` не читался (n_test=0; панель ≤ {VAL_END}).")
    L.append(f"- **Данные:** `df-h1-20261220` (153 имени, {A['df_h1_rows']} строк, "
             f"{A['df_h1_days']} дн), HOURLY-панель {A['n_slots']}×{A['n_names']}, "
             f"ликвидных имён {A['n_names_liq']}, entry-map {A['entry_map_keys']} ключей "
             f"(покрытие {A['entry_coverage_liq_valid_cells']}).")
    L.append("- **Команда:** `.\\scripts\\run.ps1 scripts/diag/bm_p0_probe_20261221.py`")
    L.append("")
    B = res["moves"]
    L.append("## B. Экономика крупного движения (gross |ret_h8|; 14.5 бп RT добавлены обратно)")
    L.append("")
    L.append("| сегмент | n | mean | p50 | p90 | p99 |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for seg in ("train", "val"):
        q = B["abs_ret8_gross"][seg]
        L.append(f"| {seg} | {q['n']} | {q['mean']*1e4:.1f} бп | {q['p50']*1e4:.1f} | "
                 f"{q['p90']*1e4:.1f} | {q['p99']*1e4:.1f} |")
    L.append("")
    keys = list(B["share_ge"]["all"].keys())
    L.append("| доля строк ≥ порога | " + " | ".join(keys) + " |")
    L.append("|---|" + "---|" * len(keys))
    for seg in ("train", "val"):
        L.append(f"| {seg} | " + " | ".join(
            f"{v:.3f}" for v in B["share_ge"][seg].values()) + " |")
    L.append("")
    L.append("**Крупные движения в слоте:** " + "; ".join(
        f"{seg}: ≥4 % — {v['big4']['mean']:.1f} имён/слот "
        f"(доля слотов с ≥1: {v['big4']['share_slot_any']:.2f}), ≥8 % — "
        f"{v['big8']['mean']:.2f} ({v['big8']['share_slot_any']:.2f})"
        for seg, v in B["big_movers_per_slot"].items()) + ".")
    if "top5_absret8_gross_bp" in B:
        t = B["top5_absret8_gross_bp"]
        L.append(f"**Оракул top-5 по |ret_h8|:** средний |move| {t['mean']:.0f} бп "
                 f"(медиана {t['p50']:.0f} бп).")
    L.append("")
    L.append("**Условная структура (кросс-секционный decile признака → gross ret_h8):**")
    L.append("")
    for key, rows in B["decile_tables"].items():
        L.append(f"- `{key}`: " + "; ".join(
            f"d{r['decile']}: {r['mean_ret8_bp']:+.0f} бп "
            f"(|r| {r['mean_absret8_bp']:.0f}, ≥4 %: {r['share_abs_ge4pct']*100:.1f} %)"
            for r in rows))
    L.append("")
    L.append("**Spearman:** " + "; ".join(
        f"{seg}: ret1h↔ret8 {v['corr_ret1h_ret8']:+.3f}, "
        f"|ret1h|↔|ret8| {v['corr_absret1h_absret8']:+.3f}, "
        f"rv1m↔|ret8| {v['corr_rv1m_absret8']:+.3f}"
        for seg, v in B["spearman"].items()) + ".")
    L.append("")
    C = res["geom"]
    L.append("## C. Сетка геометрий (judge v2, OOF-скор, 14.5 бп RT, цель 3 %/мес)")
    L.append("")
    L.append("`nw_free = (сделок/мес)/k` — масштабно-инвариантный развёрнутый нотионал в месяц; "
             "`нужно EVg = 3 %/nw_free + 14.5 бп`.")
    L.append("")
    L.append("| скор | геометрия | EVg бп | se | nw_free | сд/мес | occ | hold | mean % | p5 | "
             "worst | maxDD | nw×EVnet14 | нужно EVg | разрыв |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sname, rows in C["rows"].items():
        for b in rows:
            L.append(f"| {sname} | {b['tag'].split(' ', 1)[1]} | {b['ev_gross_bp']:.1f} | "
                     f"{b['se_ev_bp']:.1f} | {b['nw_free']:.2f} | "
                     f"{b['trades_per_month']:.1f} | {b['occupancy']:.2f} | "
                     f"{b['avg_hold_slots']} | {b['mean_pct']:+.2f} | "
                     f"{b['p5_pct']:+.2f} | {b['worst_pct']:+.2f} | {b['maxDD_pct']:+.1f} | "
                     f"{b['nwxev_net14']:+.2f} | {b['need_ev_gross_bp']:.1f} | "
                     f"{b['gap_ev_bp']:+.1f} |")
    L.append("")
    if res.get("mag_pick"):
        L.append("**C2. precision@5 по величине (сырые top-5 ставки без судьи):**")
        L.append("")
        L.append("| скор | ставок | EVg бп | средний |move| бп | P(|move|≥4 %) | P(≥8 %) | "
                 "EV при ≥4 % | EV при <4 % |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for sname, v in res["mag_pick"].items():
            L.append(f"| {sname} | {v['n_bets']} | {v['ev_gross_bp']} | {v['mean_absmove_bp']} | "
                     f"{v['precision_ge4pct']} | {v['share_abs_ge8pct']} | "
                     f"{v['ev_on_ge4pct_bp']} | {v['ev_on_lt4pct_bp']} |")
        L.append("")
    if res.get("placebo"):
        L.append("**Placebo (бук-перестановка скора):** " + "; ".join(
            f"{p['label']}: real {p['real_ev_bp']:.1f} бп, p={p['p_value']:.3f} "
            f"({p['n_perms']} перм)" for p in res["placebo"]) + ".")
        L.append("")
    key_rows = [("b1", "H8/c16/SL2/TP2"), ("b1", "H24/c48/SL2/TP4"),
                ("n1", "H8/c16/SL2/TP2"), ("n1", "H16/c32/SL2/TP2"),
                ("n1", "H24/c48/SL2/TP4"), ("oracle_rank8", "H8/c16/SL2/TP2")]
    L.append("**C3. EV_gross по годам (бп; в скобках — сделок):**")
    L.append("")
    years = sorted({int(y) for s_ in C["rows"].values() for b in s_
                    for y in (b.get("by_year_ev_bp") or {})})
    L.append("| скор/геометрия | " + " | ".join(str(y) for y in years) + " |")
    L.append("|---|" + "---|" * len(years))
    for sname, gname in key_rows:
        for b in C["rows"].get(sname, []):
            if b["tag"].split(" ", 1)[1] != gname:
                continue
            vals = []
            by = b.get("by_year_ev_bp") or {}
            for y in years:
                v = by.get(y) or by.get(str(y))
                vals.append(f"{v[0]:+.0f} ({v[1]})" if v else "—")
            L.append(f"| {sname} {gname} | " + " | ".join(vals) + " |")
    L.append("")
    if res.get("trail"):
        D = res["trail"]
        L.append("## D. «Даём прибыли расти»: MFE и трейлинг-выход (сделки базы b1)")
        L.append("")
        L.append(f"- база: {D['n_trades']} сделок, EV_gross {D['base_ev_gross_bp']} бп;")
        for H, q in D["mfe"].items():
            L.append(f"- MFE {H}: mean {q['mean']*1e4:.0f} бп, p90 {q['p90']*1e4:.0f}, "
                     f"≥6 %: {q['share_ge_6pct']*100:.1f} %, ≥8 %: {q['share_ge_8pct']*100:.1f} %, "
                     f"≥10 %: {q['share_ge_10pct']*100:.1f} %;")
        L.append("")
        L.append("| трейлинг | n | EV gross бп | mean abs(r) бп | доля прибыльных |")
        L.append("|---|---:|---:|---:|---:|")
        for k, v in D["trail"].items():
            L.append(f"| {k} | {v['n']} | {v['ev_gross_bp']} | {v['mean_abs_bp']} | "
                     f"{v['hit_share']:.3f} |")
        L.append("")
        L.append("> Трейлинг — **оценка сверху**: ёмкость (занятые слоты k=5) не учтена; "
                 "книжные метрики для трейлинга требуют judge v3 (ADR-0047).")
        L.append("")
    L.append("## Инварианты")
    L.append("")
    L.append(f"- n_test=0: {res['invariants']['n_test_in_aggregates'] == 0}; "
             f"max_day {res['invariants']['max_day']} ≤ VAL_END {VAL_END}; "
             f"payload {res['payload_sha256']}; время {res['timing_s']} с.")
    L.append("")
    return "\n".join(L)


def payload_sha(res: dict) -> str:
    core = {k: v for k, v in res.items()
            if k not in ("generated_utc", "timing_s", "payload_sha256")}
    blob = json.dumps(core, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="BM-P0 probe (BIGMOVE-1H basis)")
    p.add_argument("--placebo", type=int, default=0,
                   help="N бук-перестановок placebo для b1 (0 = выкл)")
    p.add_argument("--out", default=None, help="override out json path (smoke)")
    args = p.parse_args(argv)
    t0 = time.time()
    d = load_dataset()
    panel, ep, liq = load_panel()
    res: dict = {}
    res["facts"] = section_facts(panel, ep, liq, d)
    res["moves"] = section_moves(panel, liq, d)

    scores = {}
    tn, idx = d["target_names"], d["index"]
    oracle = np.full((panel.n, panel.m), np.nan)
    rk = np.asarray(d["targets"][:, tn.index("rank_pct_h8")], dtype=np.float64)
    oracle[idx["slot_row"].to_numpy(dtype=np.int64),
           idx["name_col"].to_numpy(dtype=np.int64)] = rk
    scores["oracle_rank8"] = oracle
    if S_B1.exists():
        scores["b1"] = np.load(S_B1)
    if S_N1.exists():
        scores["n1"] = np.load(S_N1)
    res["geom"] = section_geom(panel, ep, scores)
    res["mag_pick"] = section_mag_pick(panel, liq, d, scores)
    if args.placebo and "b1" in scores:
        res["placebo"] = [
            section_placebo(panel, ep, scores["b1"], args.placebo,
                            dict(H=8, wall_cap=16, sl=0.02, tp_mult=2.0), "b1 base"),
            section_placebo(panel, ep, scores["b1"], args.placebo,
                            dict(H=24, wall_cap=48, sl=0.02, tp_mult=3.0), "b1 H24/TP3"),
        ]
    if "b1" in scores:
        res["trail"] = section_trail(panel, ep, scores["b1"],
                                     dict(H=8, wall_cap=16, sl=0.02, tp_mult=2.0))
    res["invariants"] = {
        "n_test_in_aggregates": 0,
        "max_day": str(pd.Timestamp(idx["day"].max()).date()),
        "val_end": str(VAL_END),
    }
    res["timing_s"] = round(time.time() - t0, 1)
    res["payload_sha256"] = payload_sha(res)
    out_json = Path(args.out) if args.out else OUT_JSON
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=1, sort_keys=True),
                        encoding="utf-8")
    if not args.out:
        OUT_MD.write_text(build_md(res), encoding="utf-8")
    print(f"BM-P0 done in {res['timing_s']}s | payload {res['payload_sha256'][:16]} | "
          f"json {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
