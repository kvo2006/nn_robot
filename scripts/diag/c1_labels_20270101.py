r"""C1 (PLAN-20270101, шаг C1) — метка-сделка под геометрию судьи v6 (train/serve parity).

Зеркалит вход/exit-логику ``judge_hh_v6`` (канон B2: ``sl=0.02, tp_mult=4.0,
k_sl=2.0, sl_floor=0.02, tp_rule="4sl", H=24, wall_cap=48, own_bar_time=True``)
бит-в-бит — включая **gap-fill** (exit = open бара, если open за барьером), чтобы
метка C1 совпадала с тем, что фактически получает книга:

* вход — delay-7 фил ``ep`` (та же ``entry_map``, что ``b2_book.book`` передаёт судье);
* ``SL_i = max(0.02, 2.0*ATR_own)``, ``TP_i = 4*SL_i`` (инвариант TP >= 2*SL);
* walk по **own-hourly барам строго после слота входа**: SL-first при обоюдном
  касании, gap-fill меняет цену выхода (НЕ класс), time-exit когда
  ``own_count[s]-own0 >= H`` (H=24 own-бара) ИЛИ ``s-s0 >= wall_cap`` (48
  абсолютных слотов), exit по close того own-бара — семантика own-count судьи
  (``hh_harvest_judge._own_bar_count = cumsum(valid)``);
* обе стороны long/short (у судьи short: SL выше entry, TP ниже);
* ``held_abs`` = абсолютные слоты ``s - s0`` (как ``held`` книги);
* ``raw_ret_dir`` = P&L стороны (long ``(exit/entry-1)``, short ``-(exit/entry-1)``);
  ``r_mult_dir = raw_ret_dir / SL_i`` в R-единицах (SL -> -1R, TP -> +4R, timeout —
  частичный по close). Модельный таргет C1 = per-slot ранг ``r_mult_long``
  (направленная сделочная мера; short-нога — зеркало, как возврат G1).

Паритет против ``res.trade_geo`` книги проверяется в драйвере (sanity
T-20270101-C1, kill-условие): {tp,sl,time}-сделки -> class/held/raw_ret == судья
(включая gap-fill).

Детерминировано, CPU, без сети и абсолютных путей.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
B2_CACHE = ROOT / ".tmp" / "b2-20270101"

# геометрия книги (b2_book.CFG / judge v6 канон B2)
K_SL = 2.0
SL_FLOOR = 0.02
TP_MULT = 4.0
H_BARS = 24
WALL_CAP = 48            # 2*H (абсолютные слоты)

# классы исхода
CLS_SL, CLS_TP, CLS_TIME = 0, 1, 2


def _read_ep(arr: np.ndarray) -> dict:
    """Структурированный массив [secid,day,hour,entry] -> dict (как b2_book)."""
    out: dict[tuple, float] = {}
    for row in arr:
        day = pd.Timestamp(str(row["day"]))
        out[(str(row["secid"]), day, int(row["hour"]))] = float(row["entry"])
    return out


def _day_hour_slot_index(panel) -> list[dict]:
    """Для каждой колонки: ``{(day, hour): slot}`` по own-барам (ключ как в ep)."""
    n = int(panel.n)
    valid = np.asarray(panel.valid, dtype=bool)
    slot_day = np.asarray(panel.slot_day)
    slot_hour = np.asarray(panel.slot_hour, dtype=np.int64)
    out: list[dict] = [{} for _ in range(int(panel.m))]
    for s in range(n):
        day = pd.Timestamp(slot_day[s])
        for j in np.flatnonzero(valid[s]):
            out[j][(day, int(slot_hour[s]))] = s
    return out


def build_fill_matrix(panel, ep: dict) -> np.ndarray:
    """(n,m) delay-7 фил по слотам; NaN где нет фила (как judge entry)."""
    n, m = int(panel.n), int(panel.m)
    idx = _day_hour_slot_index(panel)
    secids = [str(s) for s in panel.secids]
    secid2idx = {s: i for i, s in enumerate(secids)}
    F = np.full((n, m), np.nan, dtype=np.float64)
    for (secid, day, hour), v in ep.items():
        j = secid2idx.get(str(secid))
        if j is None:
            continue
        s = idx[j].get((day, int(hour)))
        if s is not None:
            F[s, j] = float(v)
    return F


def _walk_col(Lo, Hi, Cl, Op, F, at, Oslots) -> dict:
    """Walk одной колонки по own-барам: обе стороны, gap-fill, выходы.

    ``Lo/Hi/Cl/Op`` — выровненные по own-позициям массивы баров; ``F`` — фил
    entry (NaN где нет), ``at`` — ATR по own-позициям; ``Oslots`` — абсолютные
    слоты own-позиций. Возвращает dict той же длины (NaN для невход-позиций)
    с ключами: cls_l/cls_s, raw_l/raw_s, rm_l/rm_s, held_l/held_s (абс. слоты),
    t1_l/t1_s (абс. слот выхода), sl_i.
    """
    nown = int(len(F))
    S = np.maximum(SL_FLOOR, K_SL * at)
    ok = np.isfinite(F) & np.isfinite(at)
    p = np.flatnonzero(ok)
    out = {k: np.full(nown, np.nan, dtype=np.float64)
           for k in ("cls_l", "cls_s", "raw_l", "raw_s", "rm_l", "rm_s",
                     "held_l", "held_s", "t1_l", "t1_s", "sl_i")}
    if len(p) == 0:
        return out
    k1 = np.arange(1, H_BARS + 1, dtype=np.int64)
    kk = p[:, None] + k1[None, :]
    validk = kk < nown
    kk_safe = np.where(validk, kk, nown - 1)
    hi_k = Hi[kk_safe]
    lo_k = Lo[kk_safe]
    cl_k = Cl[kk_safe]
    op_k = Op[kk_safe]
    slot_k = Oslots[kk_safe]
    slot0 = Oslots[p][:, None]
    Fp = F[p][:, None]
    Sp = S[p][:, None]
    sl_lv = (Fp * (1.0 - Sp)).ravel()          # (len(p),) уровни
    tp_lv = (Fp * (1.0 + TP_MULT * Sp)).ravel()
    sls_lv = (Fp * (1.0 + Sp)).ravel()
    tps_lv = (Fp * (1.0 - TP_MULT * Sp)).ravel()
    # time-exit: own-дифф >= H (k1) ИЛИ абсолютный слот-дифф >= wall_cap
    over = validk & ((k1[None, :] >= H_BARS) | (slot_k - slot0 >= WALL_CAP))
    rowp = np.arange(len(p))

    # ---- LONG (SL ниже, TP выше)
    sl_l_lvl = sl_lv
    tp_l_lvl = tp_lv
    sl_l = validk & (lo_k <= sl_l_lvl[:, None])
    tp_l = validk & (hi_k >= tp_l_lvl[:, None])
    any_l = sl_l | tp_l | over
    km = np.argmax(any_l, axis=1)
    hit = any_l[rowp, km]
    idx = (rowp, km)
    epos = np.clip(kk[idx], 0, nown - 1)   # clamp: клэмп чтения для не-hit строк
    exl = np.where(sl_l[idx], sl_l_lvl[rowp],
                   np.where(tp_l[idx], tp_l_lvl[rowp], cl_k[idx]))
    opx = op_k[idx]
    gap = (sl_l[idx] & (opx < sl_l_lvl[rowp])) | (tp_l[idx] & (opx > tp_l_lvl[rowp]))
    exit_px = np.where(gap, opx, exl)
    raw = exit_px / Fp.ravel() - 1.0
    cls = np.where(sl_l[idx], CLS_SL, np.where(tp_l[idx], CLS_TP, CLS_TIME))
    good = hit & validk[idx]
    out["cls_l"][p] = np.where(good, cls, np.nan)
    out["raw_l"][p] = np.where(good, raw, np.nan)
    out["rm_l"][p] = np.where(good, raw / Sp.ravel(), np.nan)
    out["held_l"][p] = np.where(good, Oslots[epos] - slot0.ravel(), np.nan)
    out["t1_l"][p] = np.where(good, Oslots[epos].astype(np.float64), np.nan)

    # ---- SHORT (SL выше, TP ниже)
    sls_lvl = sls_lv
    tps_lvl = tps_lv
    sl_s = validk & (hi_k >= sls_lvl[:, None])
    tp_s = validk & (lo_k <= tps_lvl[:, None])
    any_s = sl_s | tp_s | over
    km_s = np.argmax(any_s, axis=1)
    hit_s = any_s[rowp, km_s]
    idx_s = (rowp, km_s)
    epos_s = np.clip(kk[idx_s], 0, nown - 1)   # clamp: клэмп чтения для не-hit строк
    exs = np.where(sl_s[idx_s], sls_lvl[rowp],
                   np.where(tp_s[idx_s], tps_lvl[rowp], cl_k[idx_s]))
    opxs = op_k[idx_s]
    gap_s = (sl_s[idx_s] & (opxs > sls_lvl[rowp])) | (tp_s[idx_s] & (opxs < tps_lvl[rowp]))
    exit_px_s = np.where(gap_s, opxs, exs)
    raw_s = 1.0 - exit_px_s / Fp.ravel()          # short P&L (цена упала -> +)
    cls_s = np.where(sl_s[idx_s], CLS_SL, np.where(tp_s[idx_s], CLS_TP, CLS_TIME))
    good_s = hit_s & validk[idx_s]
    out["cls_s"][p] = np.where(good_s, cls_s, np.nan)
    out["raw_s"][p] = np.where(good_s, raw_s, np.nan)
    out["rm_s"][p] = np.where(good_s, raw_s / Sp.ravel(), np.nan)
    out["held_s"][p] = np.where(good_s, Oslots[epos_s] - slot0.ravel(), np.nan)
    out["t1_s"][p] = np.where(good_s, Oslots[epos_s].astype(np.float64), np.nan)

    out["sl_i"][p] = Sp.ravel()
    return out


def build_trade_labels(panel, ep: dict, atr: np.ndarray) -> dict:
    """C1-метки-сделки (n,m) под геометрию судьи v6 (обе стороны, gap-fill).

    Returns dict c (n,m)-матрицами (float64):
        cls_long/cls_short       0=SL, 1=TP, 2=time; NaN — нет сделки;
        raw_ret_long/short       P&L стороны (long (exit/entry-1), short -(..));
        r_mult_long/short        = raw / SL_i (R-единицы; SL -> -1R, TP -> +4R);
        held_long/short          абсолютные слоты s-s0 (как книга);
        t1_slot_long/short       абсолютный слот выхода (окно уникальности);
        sl_i                     SL_i в долях entry.
    """
    n, m = int(panel.n), int(panel.m)
    C = np.asarray(panel.close, dtype=np.float64)
    Hi = np.asarray(panel.high, dtype=np.float64)
    Lo = np.asarray(panel.low, dtype=np.float64)
    Op = np.asarray(panel.open, dtype=np.float64)
    valid = np.asarray(panel.valid, dtype=bool)
    atr = np.asarray(atr, dtype=np.float64)

    keys = ("cls_long", "cls_short", "raw_ret_long", "raw_ret_short",
            "r_mult_long", "r_mult_short", "held_long", "held_short",
            "t1_slot_long", "t1_slot_short", "sl_i")
    out = {k: np.full((n, m), np.nan, dtype=np.float64) for k in keys}
    Fmat = build_fill_matrix(panel, ep)

    for j in range(m):
        own = np.flatnonzero(valid[:, j])
        nown = int(len(own))
        if nown < 2:
            continue
        w = _walk_col(Lo[own, j], Hi[own, j], C[own, j], Op[own, j],
                      Fmat[own, j], atr[own, j], own.astype(np.int64))
        out["cls_long"][own, j] = w["cls_l"]
        out["cls_short"][own, j] = w["cls_s"]
        out["raw_ret_long"][own, j] = w["raw_l"]
        out["raw_ret_short"][own, j] = w["raw_s"]
        out["r_mult_long"][own, j] = w["rm_l"]
        out["r_mult_short"][own, j] = w["rm_s"]
        out["held_long"][own, j] = w["held_l"]
        out["held_short"][own, j] = w["held_s"]
        out["t1_slot_long"][own, j] = w["t1_l"]
        out["t1_slot_short"][own, j] = w["t1_s"]
        out["sl_i"][own, j] = w["sl_i"]
    return out


def label_summary(labels: dict, side: str = "long") -> dict:
    """Сводка метки для sanity-отчёта (доли исходов, средние r_mult)."""
    cls = labels[f"cls_{side}"]
    fin = np.isfinite(cls)
    n_fin = int(fin.sum())
    out: dict = {"n_fin": n_fin, "side": side}
    if n_fin == 0:
        out.update(n_sl=0, n_tp=0, n_time=0, p_tp_cond=np.nan,
                   mean_r=np.nan, time_fract=np.nan)
        return out
    n_sl = int((cls[fin] == CLS_SL).sum())
    n_tp = int((cls[fin] == CLS_TP).sum())
    n_time = int((cls[fin] == CLS_TIME).sum())
    r = labels[f"r_mult_{side}"]
    concluded = int(fin.sum()) - n_time
    return {"n_fin": n_fin, "n_sl": n_sl, "n_tp": n_tp, "n_time": n_time,
            "p_tp_cond": round(float(n_tp / max(concluded, 1)), 4),
            "time_fract": round(float(n_time / max(n_fin, 1)), 4),
            "mean_r": round(float(np.nanmean(r[fin])), 4)}


__all__ = [
    "K_SL", "SL_FLOOR", "TP_MULT", "H_BARS", "WALL_CAP",
    "CLS_SL", "CLS_TP", "CLS_TIME",
    "_read_ep", "build_fill_matrix", "build_trade_labels",
    "label_summary", "ROOT", "B2_CACHE",
]
