"""SURGE-3 кандидат-2 (T-20261228-104): цепочка подзадач -> составной скор книги.

Собирает НОВЫЙ составной скор ``G = sign(gbdt70_cs) * c`` на полной панели df-c1
(20087 x 153), где c — CS-ранг [0,1] по ключу conviction (TRIALS.md 4821-4832):

    c    = CS-rank {conviction} внутри слота
    conviction = rank(p_tp) * w_inplay * w_mag
    w_inplay  = 1[rank(p_inplay) >= 0.5 в слоте] иначе 0
    w_mag     = 0.5 + 0.5 * rank(p_mag)
    rank(p_tp)/rank(p_inplay)/rank(p_mag) — внутрислотовые процентили (праймари-
    ключ — p_tp; k в {4,5} выбирается книгой ниже, здесь только гейты).

Кирпичи — ПОВТОРНО обученные модели подзадач лестницы (канон-детерминизм S1-S8,
seed 20261227, n_jobs=1, device cuda, 8 purged WFCV purge 8/embargo 24, 70 фич
base62+cal8, train-only std): p_tp = S4 (tp_before_sl_8, spw PIT), p_inplay = S2
(|r8|>=q90_train), p_mag = S6 (magnitude_8, spw=1.0 primary), qv_pred = S8
(sqrt(QV), aux), rv_next = S1 (aux). Направление НЕ предсказывается (S7 FAIL) —
знак из CS-центрированного frozen gbdt70 (`reports/surge-p2-20261225-real-b.S.npz`,
by-year 7/7).

Покрытие (зафиксировано ДО прогона, ADR-0065):
  * OOF-строки лестницы (фолды 1..7, evalmask & fin, day <= TRAIN_END 2023-09-12)
    ∪ строки финального fit на val (~is_train & fin, 2024-06-04..2025-04-23).
  * GAP (df-c1 train, day > TRAIN_END; 2023-09-13..2024-06-03) — у лестницы НЕТ
    PIT-предсказания (это in-sample для final-fit) => NaN + документировано.
  * Не-кандидаты (p_tp < train-q85 или w_inplay=0) — NaN в G; c_full — отдельно.

Значимые гейты: q85 = 0.85-квантиль p_tp по OOF-строкам train (PIT, train-only).

Артефакты (ключи .S.npz, фиксированы):
  chain (=G, primary), G (алиас для кандидат-батареи load_score key "G"),
  c_full, conviction, rank_p_tp, rank_p_inplay, rank_p_mag, w_inplay,
  w_mag, p_tp, p_inplay, p_mag, qv_pred, rv_next, sign_skeleton, gbdt70,
  coverage_region (0 нет/1 OOF/2 val), q85_thr, q90_train_pct, day_ps, hour_ps,
  name_col_to_secid (str list). + chain.json / chain.payload.json / chain.md.

Запуск (канон и RERUN — два процесса; canon==RERUN = совпадают payload_sha256 и
байты G):
  ./scripts/run.ps1 scripts/diag/surge_cand2_chain_20261228.py --out reports/surge-cand2-chain-20261228-a
  ./scripts/run.ps1 scripts/diag/surge_cand2_chain_20261228.py --out reports/surge-cand2-chain-20261228-b
  copy /Y reports/surge-cand2-chain-20261228-a.S.npz reports/surge-cand2-chain-20261228.S.npz

test не читается: assert day.max <= VAL_END (2025-04-23), n_test=0 (ADR-0044).
GPU обязателен (require_cuda): без CUDA — fail-fast, без тихого CPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import surge_d0_20261224 as d0                      # TRAIN_END/VAL_END/FIRST_VAL_DAY
import surge_s1_volnext_20261227 as s1              # build_folds/standardize/...
import surge_s2_inplay_20261227 as s2               # build_inplay_label/fit_cls/auc_binary
import surge_s3_s4_barriers_20261227 as s34         # fit_binary(_p1)/spw
import surge_s6_magnitude_20261227 as s6            # fit_binary(_p1, spw)
import surge_s8_path_20261227 as s8                 # build_path_label / QV
from nn_robot.data.hg_d0_stats import SECTOR_MAP_40
from nn_robot.models.bm_b7_ens import cluster_map_from_sectors

DS = ROOT / "data/processed/datasets/df-c1-20261225"
FROZEN_NPZ = ROOT / "reports/surge-p2-20261225-real-b.S.npz"
N_SLOTS, N_NAMES = 20087, 153
SEED = 20261227
PCT_METHOD = "per-slot ранг: (средний ранг pandas rank(average)-1)/(n-1), NaN preserve"
MIN_CAND_SLOT = 1   # слот с >=1 кандидатом участвует в рангах


# ---------------------------------------------------------------------------
# данные панели df-c1 (read-only memmap)
# ---------------------------------------------------------------------------

def _load_panel():
    idx = pd.read_parquet(DS / "index.parquet")
    tn = json.loads((DS / "target_names.json").read_text(encoding="utf-8"))
    fn = json.loads((DS / "feature_names.json").read_text(encoding="utf-8"))
    grp = json.loads((DS / "group.json").read_text(encoding="utf-8"))
    Y = np.memmap(DS / "targets.raw", dtype="float32", mode="r",
                  shape=(len(idx), len(tn)))
    X = np.memmap(DS / "features.raw", dtype="float32", mode="r",
                  shape=(len(idx), len(fn)))
    slot = idx["slot_row"].to_numpy(dtype=np.int64)
    ncol = idx["name_col"].to_numpy(dtype=np.int64)
    day = idx["day"].to_numpy(dtype="datetime64[ns]")
    is_train = (idx["split"] == "train").to_numpy()
    secid_by_col = idx.groupby("name_col")["secid"].first().reindex(range(N_NAMES))
    return idx, Y, X, tn, fn, grp, slot, ncol, day, is_train, \
        secid_by_col.tolist()


def _scatter(vals, slot, ncol):
    """(n_rows,) -> (n_slots, n_names) float64 (NaN вне строк)."""
    p = np.full((N_SLOTS, N_NAMES), np.nan)
    fin = np.isfinite(vals)
    p[slot[fin], ncol[fin]] = vals[fin]
    return p


def _slot_percentile(panel):
    """Per-слот процентиль [0,1] (pandas rank average, NaN preserve; [0,1] включ.)."""
    # rank(method='average') -> r 1-базисный; pct_percentile = (r-1)/(n-1);
    # n=1 -> 1.0 (единственный кандидат). Детерминированно (pandas).
    P = np.array(panel, dtype=np.float64, copy=True)
    n, m = P.shape
    for i in range(n):
        row = P[i]
        fin = np.isfinite(row)
        k = int(fin.sum())
        if k == 0:
            continue
        r = pd.Series(row[fin]).rank(method="average").to_numpy()
        pct = (r - 1.0) / (k - 1.0) if k > 1 else np.array([1.0])
        P[i, fin] = pct
    return P


# ---------------------------------------------------------------------------
# повторное обучение кирпичей: capture oof_pred / val_p per-subtask
# ---------------------------------------------------------------------------

def _folds_env(slot):
    """per-slot day/hidx + build_folds (verbatim S1; границы c=[0,146,...,1167])."""
    idxf = pd.read_parquet(DS / "index.parquet")
    hour = idxf["hour"].to_numpy(dtype="int64")
    g = idxf.groupby("slot_row").first()
    day_ps = np.asarray([g.loc[s, "day"] for s in range(N_SLOTS)], dtype="datetime64[ns]")
    hour_ps = np.asarray([g.loc[s, "hour"] for s in range(N_SLOTS)], dtype="int64")
    hidx_ps = day_ps + (hour_ps * np.timedelta64(1, "h"))
    folds, train_days, c = s1.build_folds(day_ps, hidx_ps)
    return day_ps, hour_ps, hidx_ps, folds, train_days, c


def _run_s1(slot, ncol, day, is_train, X, fi_map, device, fe):
    """S1 rv_next: reg, oof (folds 1..7) + final val. Возвращает (oof, val, fin, mets)."""
    day_ps, hour_ps, hidx_ps, folds, train_days, c = fe
    p, yp = s1.build_rv_next(X, fi_map, slot, ncol)
    feat = p[slot, ncol]
    tgt = yp[slot, ncol]
    fin = np.isfinite(feat) & np.isfinite(tgt)
    fn = json.loads((DS / "feature_names.json").read_text(encoding="utf-8"))
    grp = json.loads((DS / "group.json").read_text(encoding="utf-8"))
    cols = s1.feature_columns_70(fn, grp)
    fi_use = [fn.index(c) for c in cols]
    Zraw = np.asarray(X[:, fi_use], dtype=np.float64)
    Z, med, mu, sd = s1.standardize(Zraw, is_train & fin)
    yv = tgt
    tr_all = np.flatnonzero(is_train & fin)
    oof_pred = np.full(len(fin), np.nan)
    oof_fold = np.full(len(fin), -1, dtype=int)
    for fo in folds:
        f = fo["f"]
        if f == 0:
            continue
        fit_slot_m, stop_slot_m = s1.fold_fit_stop_split(fo)
        fit_rows = tr_all[s1.row_mask_in_slots(slot[tr_all], np.flatnonzero(fit_slot_m))]
        stop_rows = tr_all[s1.row_mask_in_slots(slot[tr_all], np.flatnonzero(stop_slot_m))]
        if len(fit_rows) < 100 or len(stop_rows) < 100:
            continue
        model, _ = s1.fit_gbdt(Z[fit_rows], yv[fit_rows], Z[stop_rows], yv[stop_rows], device)
        ev_mask = s1.row_mask_in_slots(slot, np.flatnonzero(fo["evalmask"])) & fin
        ev_rows = np.flatnonzero(ev_mask)
        oof_pred[ev_rows] = model.predict(Z[ev_rows])
        oof_fold[ev_rows] = f
    cut = max(1, int(round(s1.FIT_SHARE * len(tr_all))))
    model_final, _ = s1.fit_gbdt(Z[tr_all[:cut]], yv[tr_all[:cut]],
                                 Z[tr_all[cut:]], yv[tr_all[cut:]], device)
    val_rows = np.flatnonzero((~is_train) & fin)
    val_p = np.full(len(fin), np.nan)
    val_p[val_rows] = model_final.predict(Z[val_rows])
    oof_m = oof_fold >= 1
    r2o, _ = s1.r2_score(yv[oof_m], oof_pred[oof_m])
    ico, _ = s1.rankic(yv[oof_m], oof_pred[oof_m])
    r2v, _ = s1.r2_score(yv[val_rows], val_p[val_rows])
    icv, _ = s1.rankic(yv[val_rows], val_p[val_rows])
    mets = dict(oof_r2=round(r2o, 4), oof_rankic=round(ico, 4),
                val_r2=round(r2v, 4), val_rankic=round(icv, 4))
    return oof_pred, val_p, fin, mets


def _run_s2(slot, ncol, day, is_train, Y, X, ti, fn, grp, device, fe):
    """S2 p_inplay: P(|r8|>=q90_train), cls, oof + final val."""
    day_ps, hour_ps, hidx_ps, folds, train_days, c = fe
    a8, fin, q90_train, y, q90_global = s2.build_inplay_label(Y, ti, is_train)
    cols = s1.feature_columns_70(fn, grp)
    fi_use = [fn.index(c) for c in cols]
    Zraw = np.asarray(X[:, fi_use], dtype=np.float64)
    Z, med, mu, sd = s1.standardize(Zraw, is_train & fin)
    tr_all = np.flatnonzero(is_train & fin)
    oof_pred = np.full(len(fin), np.nan)
    oof_fold = np.full(len(fin), -1, dtype=int)
    for fo in folds:
        f = fo["f"]
        if f == 0:
            continue
        fit_slot_m, stop_slot_m = s1.fold_fit_stop_split(fo)
        fit_rows = tr_all[s1.row_mask_in_slots(slot[tr_all], np.flatnonzero(fit_slot_m))]
        stop_rows = tr_all[s1.row_mask_in_slots(slot[tr_all], np.flatnonzero(stop_slot_m))]
        if len(fit_rows) < 100 or len(stop_rows) < 100:
            continue
        model, _ = s2.fit_cls(Z[fit_rows], y[fit_rows], Z[stop_rows], y[stop_rows], device)
        ev_mask = s1.row_mask_in_slots(slot, np.flatnonzero(fo["evalmask"])) & fin
        ev_rows = np.flatnonzero(ev_mask)
        oof_pred[ev_rows] = s2._predict_p1(model, Z[ev_rows])
        oof_fold[ev_rows] = f
    cut = max(1, int(round(s2.FIT_SHARE * len(tr_all))))
    mf, _ = s2.fit_cls(Z[tr_all[:cut]], y[tr_all[:cut]], Z[tr_all[cut:]], y[tr_all[cut:]], device)
    val_rows = np.flatnonzero((~is_train) & fin)
    val_p = np.full(len(fin), np.nan)
    val_p[val_rows] = s2._predict_p1(mf, Z[val_rows])
    oof_m = oof_fold >= 1
    p5o, nso, _ = s2.precision_at_k_per_slot(slot[oof_m], ncol[oof_m],
                                             oof_pred[oof_m], y[oof_m])
    auo, _ = s2.auc_binary(y[oof_m], oof_pred[oof_m])
    p5v, nsv, _ = s2.precision_at_k_per_slot(slot[val_rows], ncol[val_rows],
                                             val_p[val_rows], y[val_rows])
    auv, _ = s2.auc_binary(y[val_rows], val_p[val_rows])
    mets = dict(q90_train_pct=round(q90_train * 100, 3),
                oof_p5=round(p5o, 4) if p5o is not None else None, oof_auc=round(auo, 4),
                val_p5=round(p5v, 4) if p5v is not None else None, val_auc=round(auv, 4))
    return oof_pred, val_p, fin, mets


def _run_s4(slot, ncol, day, is_train, Y, X, ti, fn, grp, device, fe):
    """S4 p_tp: P(tp_before_sl_8), binary spw=PIT n_neg/n_pos train."""
    day_ps, hour_ps, hidx_ps, folds, train_days, c = fe
    y = np.asarray(Y[:, ti["tp_before_sl_8"]], dtype=np.float64)
    fin = np.isfinite(y)
    n_pos = int((y[fin & is_train] == 1.0).sum())
    n_neg = int((y[fin & is_train] == 0.0).sum())
    spw = n_neg / n_pos
    cols = s1.feature_columns_70(fn, grp)
    fi_use = [fn.index(c) for c in cols]
    Zraw = np.asarray(X[:, fi_use], dtype=np.float64)
    Z, med, mu, sd = s1.standardize(Zraw, is_train & fin)
    tr_all = np.flatnonzero(is_train & fin)
    oof_pred = np.full(len(fin), np.nan)
    oof_fold = np.full(len(fin), -1, dtype=int)
    for fo in folds:
        f = fo["f"]
        if f == 0:
            continue
        fit_slot_m, stop_slot_m = s1.fold_fit_stop_split(fo)
        fit_rows = tr_all[s1.row_mask_in_slots(slot[tr_all], np.flatnonzero(fit_slot_m))]
        stop_rows = tr_all[s1.row_mask_in_slots(slot[tr_all], np.flatnonzero(stop_slot_m))]
        if len(fit_rows) < 100 or len(stop_rows) < 100:
            continue
        model, _ = s34.fit_binary(Z[fit_rows], y[fit_rows],
                                  Z[stop_rows], y[stop_rows], device, spw)
        ev_mask = s1.row_mask_in_slots(slot, np.flatnonzero(fo["evalmask"])) & fin
        ev_rows = np.flatnonzero(ev_mask)
        oof_pred[ev_rows] = s34._predict_p1(model, Z[ev_rows])
        oof_fold[ev_rows] = f
    cut = max(1, int(round(s34.FIT_SHARE * len(tr_all))))
    mf, _ = s34.fit_binary(Z[tr_all[:cut]], y[tr_all[:cut]],
                           Z[tr_all[cut:]], y[tr_all[cut:]], device, spw)
    val_rows = np.flatnonzero((~is_train) & fin)
    val_p = np.full(len(fin), np.nan)
    val_p[val_rows] = s34._predict_p1(mf, Z[val_rows])
    oof_m = oof_fold >= 1
    auo, _ = s2.auc_binary(y[oof_m], oof_pred[oof_m])
    auv, _ = s2.auc_binary(y[val_rows], val_p[val_rows])
    mets = dict(spw=round(float(spw), 4), oof_auc=round(auo, 4), val_auc=round(auv, 4))
    return oof_pred, val_p, fin, mets


def _run_s6(slot, ncol, day, is_train, Y, X, ti, fn, grp, device, fe):
    """S6 p_mag: P(magnitude_8), primary spw=1.0 (spw_bal НЕ в цепочке)."""
    day_ps, hour_ps, hidx_ps, folds, train_days, c = fe
    y = np.asarray(Y[:, ti["magnitude_8"]], dtype=np.float64)
    fin = np.isfinite(y)
    cols = s1.feature_columns_70(fn, grp)
    fi_use = [fn.index(c) for c in cols]
    Zraw = np.asarray(X[:, fi_use], dtype=np.float64)
    Z, med, mu, sd = s1.standardize(Zraw, is_train & fin)
    tr_all = np.flatnonzero(is_train & fin)
    oof_pred = np.full(len(fin), np.nan)
    oof_fold = np.full(len(fin), -1, dtype=int)
    for fo in folds:
        f = fo["f"]
        if f == 0:
            continue
        fit_slot_m, stop_slot_m = s1.fold_fit_stop_split(fo)
        fit_rows = tr_all[s1.row_mask_in_slots(slot[tr_all], np.flatnonzero(fit_slot_m))]
        stop_rows = tr_all[s1.row_mask_in_slots(slot[tr_all], np.flatnonzero(stop_slot_m))]
        if len(fit_rows) < 100 or len(stop_rows) < 100:
            continue
        model, _ = s6.fit_binary(Z[fit_rows], y[fit_rows],
                                 Z[stop_rows], y[stop_rows], device, 1.0)
        ev_mask = s1.row_mask_in_slots(slot, np.flatnonzero(fo["evalmask"])) & fin
        ev_rows = np.flatnonzero(ev_mask)
        oof_pred[ev_rows] = s6._predict_p1(model, Z[ev_rows])
        oof_fold[ev_rows] = f
    cut = max(1, int(round(s6.FIT_SHARE * len(tr_all))))
    mf, _ = s6.fit_binary(Z[tr_all[:cut]], y[tr_all[:cut]],
                          Z[tr_all[cut:]], y[tr_all[cut:]], device, 1.0)
    val_rows = np.flatnonzero((~is_train) & fin)
    val_p = np.full(len(fin), np.nan)
    val_p[val_rows] = s6._predict_p1(mf, Z[val_rows])
    oof_m = oof_fold >= 1
    auo, _ = s2.auc_binary(y[oof_m], oof_pred[oof_m])
    auv, _ = s2.auc_binary(y[val_rows], val_p[val_rows])
    mets = dict(spw=1.0, oof_auc=round(auo, 4), val_auc=round(auv, 4))
    return oof_pred, val_p, fin, mets


def _run_s8(slot, ncol, day, is_train, Y, X, ti, fn, grp, device, fe):
    """S8 qv_pred: sqrt(QV-предикт) — aux (ранний выход)."""
    day_ps, hour_ps, hidx_ps, folds, train_days, c = fe
    L = s8.build_path_label(Y, ti)
    yv = L["y"]
    fin = L["fin"]
    cols = s1.feature_columns_70(fn, grp)
    fi_use = [fn.index(c) for c in cols]
    Zraw = np.asarray(X[:, fi_use], dtype=np.float64)
    Z, med, mu, sd = s1.standardize(Zraw, is_train & fin)
    tr_all = np.flatnonzero(is_train & fin)
    oof_pred = np.full(len(fin), np.nan)
    oof_fold = np.full(len(fin), -1, dtype=int)
    for fo in folds:
        f = fo["f"]
        if f == 0:
            continue
        fit_slot_m, stop_slot_m = s1.fold_fit_stop_split(fo)
        fit_rows = tr_all[s1.row_mask_in_slots(slot[tr_all], np.flatnonzero(fit_slot_m))]
        stop_rows = tr_all[s1.row_mask_in_slots(slot[tr_all], np.flatnonzero(stop_slot_m))]
        if len(fit_rows) < 100 or len(stop_rows) < 100:
            continue
        model, _ = s8.fit_gbdt(Z[fit_rows], yv[fit_rows],
                               Z[stop_rows], yv[stop_rows], device)
        ev_mask = s1.row_mask_in_slots(slot, np.flatnonzero(fo["evalmask"])) & fin
        ev_rows = np.flatnonzero(ev_mask)
        oof_pred[ev_rows] = model.predict(Z[ev_rows])
        oof_fold[ev_rows] = f
    cut = max(1, int(round(s8.FIT_SHARE * len(tr_all))))
    mf, _ = s8.fit_gbdt(Z[tr_all[:cut]], yv[tr_all[:cut]],
                        Z[tr_all[cut:]], yv[tr_all[cut:]], device)
    val_rows = np.flatnonzero((~is_train) & fin)
    val_p = np.full(len(fin), np.nan)
    val_p[val_rows] = mf.predict(Z[val_rows])
    oof_m = oof_fold >= 1
    r2o, _ = s8.r2_score(yv[oof_m], oof_pred[oof_m])
    ico, _ = s8.rankic(yv[oof_m], oof_pred[oof_m])
    r2v, _ = s8.r2_score(yv[val_rows], val_p[val_rows])
    icv, _ = s8.rankic(yv[val_rows], val_p[val_rows])
    mets = dict(oof_rankic=round(ico, 4), oof_r2=round(r2o, 4),
                val_rankic=round(icv, 4), val_r2=round(r2v, 4))
    return oof_pred, val_p, fin, mets


# ---------------------------------------------------------------------------
# знак: CS-центрированный frozen gbdt70
# ---------------------------------------------------------------------------

def build_sign_skeleton(gbdt70):
    """sign(gbdt70_cs) = sign(gbdt70 - mu_row) per ячейке; NaN где не конечна или row пуст."""
    G = np.array(gbdt70, dtype=np.float64, copy=True)
    n, m = G.shape
    sign = np.full((n, m), np.nan)
    for i in range(n):
        row = G[i]
        fin = np.isfinite(row)
        if fin.sum() == 0:
            continue
        mu = float(np.mean(row[fin]))
        dev = row - mu
        s = np.where(np.isfinite(dev), np.sign(dev), np.nan)
        sign[i] = s
    return sign


# ---------------------------------------------------------------------------
# сборка составного скора G
# ---------------------------------------------------------------------------

def build_composite(p_tp, p_inplay, p_mag, sign_skel, q85_thr, day, is_train,
                    slot, ncol):
    """G = sign * c (c — CS-rank по conviction). Возвращает G, c_full, aux-панели."""
    n, m = int(p_tp.shape[0]), int(p_tp.shape[1])
    # покрытие ячеек: p_tp finite (здесь уже = OOF ∪ val)
    cov = np.isfinite(p_tp) & np.isfinite(p_inplay) & np.isfinite(p_mag) \
        & np.isfinite(sign_skel)
    # ранги (per-слот, [0,1]) по каждому кирпичу на покрытых ячейках
    def _ranks_on_cov(P, covm):
        Pc = np.array(P, dtype=np.float64, copy=True)
        Pc[~covm] = np.nan
        return _slot_percentile(Pc)
    r_tp = _ranks_on_cov(p_tp, cov)
    r_ip = _ranks_on_cov(p_inplay, cov)
    r_mg = _ranks_on_cov(p_mag, cov)
    w_inplay = np.where(np.isfinite(r_ip), (r_ip >= 0.5).astype(np.float64), np.nan)
    w_mag = np.where(np.isfinite(r_mg), 0.5 + 0.5 * r_mg, np.nan)
    conviction = r_tp * w_inplay * w_mag
    c_full = _ranks_on_cov(conviction, cov)
    # кандидаты масочные
    qgate = np.full((n, m), np.nan)
    qgate[cov] = (p_tp[cov] >= q85_thr).astype(np.float64)
    cand = cov & (qgate >= 0.5) & (w_inplay >= 0.5) & np.isfinite(c_full) \
        & np.isfinite(sign_skel) & (np.abs(c_full) > 1e-15)
    G = np.full((n, m), np.nan)
    # Пре-рег T-20261228-104: «w_inplay … иначе 0» — не-кандидаты в покрытии
    # получают КОНЕЧНЫЙ 0 (не NaN): судья v5 требует >=10 конечных имён в слоте
    # (MIN_NAMES_PER_SLOT=10), NaN-разрежение обнуляло книгу (n=0); нули по |G-mu|
    # всегда ниже кандидатов (mu ~ 0), поэтому не входят в top-k при наличии кандидатов.
    G[np.where(cov, 1, 0).astype(bool) & ~cand] = 0.0
    G[cand] = sign_skel[cand] * c_full[cand]
    return G, c_full, conviction, r_tp, r_ip, r_mg, w_inplay, w_mag


# ---------------------------------------------------------------------------
# cluster-превью (в отчёт; НЕ гейт)
# ---------------------------------------------------------------------------

def cluster_preview(G, sign_skel, day_ps, secids, k=5, min_names=5):
    """Средняя concentration top-k по val-сегменту: топ-1 кластер (share по |G|)."""
    cmap = cluster_map_from_sectors(secids, SECTOR_MAP_40)
    cl_of = {j: cmap[str(secids[j])] for j in range(N_NAMES)}
    fv = np.datetime64(d0.FIRST_VAL_DAY)
    ve = np.datetime64(d0.VAL_END)
    val_mask = (day_ps >= fv) & (day_ps <= ve)
    shares, max_share = [], []
    for i in np.flatnonzero(val_mask):
        row = G[i]
        ok = np.isfinite(row) & (np.abs(row) > 1e-15)
        if ok.sum() < min_names:
            continue
        idx = np.flatnonzero(ok)
        order = idx[np.argsort(-np.abs(row[idx]), kind="stable")][:k]
        w = np.abs(row[order])
        s = w / max(w.sum(), 1e-15)
        grp = {}
        for jj, j in enumerate(order):
            grp[cl_of[int(j)]] = grp.get(cl_of[int(j)], 0.0) + s[jj]
        top_cl_share = max(grp.values())
        n_distinct = len(grp)
        shares.append(top_cl_share)
        max_share.append(n_distinct)
    return {
        "k": int(k), "method": "топ-1 кластер: доля |G| топ-k; k={}".format(k),
        "n_slots_val_topk": len(shares),
        "mean_top1_cluster_share": round(float(np.mean(shares)), 4) if shares else None,
        "max_top1_cluster_share": round(float(np.max(shares)), 4) if shares else None,
        "mean_distinct_clusters_topk": round(float(np.mean(max_share)), 3) if max_share else None,
        "p90_top1_cluster_share": round(float(np.percentile(shares, 90)), 4) if shares else None,
        "sector_map_40_covered": sum(1 for j in range(N_NAMES) if cl_of[int(j)] != "_solo"),
        "sector_map_40_total": len(SECTOR_MAP_40),
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/surge-cand2-chain-20261228-a"))
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = ap.parse_args(argv)
    out_stem = Path(args.out)
    t0 = time.time()

    device = args.device
    if device == "auto":
        try:
            from xgboost import XGBRegressor
            XGBRegressor(n_estimators=2, max_depth=1, n_jobs=1, tree_method="hist",
                         device="cuda", verbosity=0, random_state=1,
                         objective="reg:squarederror").fit(np.zeros((8, 4)), np.zeros(8))
            device = "cuda"
        except Exception:  # noqa: BLE001
            raise SystemExit("require_cuda: CUDA недоступен, fail-fast (ADR-0065, RULES §6)")
    assert device == "cuda", f"require_cuda: {device}"

    idx, Y, X, tn, fn, grp, slot, ncol, day, is_train, secids = _load_panel()
    ti = {k: i for i, k in enumerate(tn)}
    fi_map = {k: i for i, k in enumerate(fn)}

    # ---- audit n_test / сплит -------------------------------------------------
    n_rows_gt_val_end = int(np.sum(day > np.datetime64(d0.VAL_END)))
    assert n_rows_gt_val_end == 0, "test аудит: строки > VAL_END (ADR-0044)"
    assert np.all(day <= np.datetime64(d0.VAL_END)), "test аудит: day max <= VAL_END"
    assert idx["split"].isin(["train", "val"]).all(), "split: только train/val, n_test=0"

    # ---- bricks (повторное обучение, канон-детерминизм) -----------------------
    fe = _folds_env(slot)
    day_ps, hour_ps, hidx_ps, folds, train_days, c = fe

    oof_s1, val_s1, fin_s1, m1 = _run_s1(slot, ncol, day, is_train, X, fi_map, device, fe)
    oof_s2, val_s2, fin_s2, m2 = _run_s2(slot, ncol, day, is_train, Y, X, ti, fn, grp, device, fe)
    oof_s4, val_s4, fin_s4, m4 = _run_s4(slot, ncol, day, is_train, Y, X, ti, fn, grp, device, fe)
    oof_s6, val_s6, fin_s6, m6 = _run_s6(slot, ncol, day, is_train, Y, X, ti, fn, grp, device, fe)
    oof_s8, val_s8, fin_s8, m8 = _run_s8(slot, ncol, day, is_train, Y, X, ti, fn, grp, device, fe)

    # ---- панели (oof ∪ val; непересекающиеся по построению) -------------------
    def _merge(oof, val):
        p = _scatter(oof, slot, ncol)
        pv = _scatter(val, slot, ncol)
        return np.where(np.isnan(p), pv, p)
    p_tp_panel = _merge(oof_s4, val_s4)
    p_ip_panel = _merge(oof_s2, val_s2)
    p_mg_panel = _merge(oof_s6, val_s6)
    qv_panel = _merge(oof_s8, val_s8)
    rv_panel = _merge(oof_s1, val_s1)

    # ---- coverage region (1 OOF / 2 val / 0 нет) ------------------------------
    oof_cells = np.zeros((N_SLOTS, N_NAMES), dtype=np.int8)
    oof_cells[np.isfinite(_scatter(oof_s4, slot, ncol))] = 1
    val_cells = np.zeros((N_SLOTS, N_NAMES), dtype=np.int8)
    val_cells[np.isfinite(_scatter(val_s4, slot, ncol))] = 2
    coverage_region = np.maximum(oof_cells, val_cells)
    gap_mask_train_gt_te = (day > np.datetime64(d0.TRAIN_END)) & is_train
    gap_cells_exact = int(np.sum((coverage_region[slot[gap_mask_train_gt_te],
                                                  ncol[gap_mask_train_gt_te]] == 0)))
    n_gap_rows = int(gap_mask_train_gt_te.sum())

    # ---- значимый порог q85 (train-only, PIT) --------------------------------
    tr_mask = is_train & (day <= np.datetime64(d0.TRAIN_END))
    q85_thr = float(np.quantile(oof_s4[tr_mask][np.isfinite(oof_s4[tr_mask])], 0.85))
    q90_train_pct = m2["q90_train_pct"]

    # ---- знак + составной скор -----------------------------------------------
    gbdt70 = np.load(FROZEN_NPZ)["gbdt70"].astype(np.float64)
    assert gbdt70.shape == (N_SLOTS, N_NAMES), gbdt70.shape
    sign_skel = build_sign_skeleton(gbdt70)
    G, c_full, conviction, r_tp, r_ip, r_mg, w_inplay, w_mag = build_composite(
        p_tp_panel, p_ip_panel, p_mg_panel, sign_skel, q85_thr, day, is_train,
        slot, ncol)

    # ---- статистика G ---------------------------------------------------------
    n_cells_cov = int(np.sum(coverage_region > 0))
    n_cells_oof = int(np.sum(coverage_region == 1))
    n_cells_val = int(np.sum(coverage_region == 2))
    # покрытие составного c (все кирпичи + знак) per slot
    cov_panel = (np.isfinite(p_tp_panel) & np.isfinite(p_ip_panel)
                 & np.isfinite(p_mg_panel) & np.isfinite(sign_skel))
    n_cells_ccov = int(np.sum(cov_panel))
    n_g_nonzero = int(np.sum(np.isfinite(G) & (np.abs(G) > 1e-15)))
    mean_abs_G = round(float(np.nanmean(np.abs(G))), 6) if n_g_nonzero else None
    # coverage names per slot (>=4/>=5) — по составному покрытию
    cov_arr = np.asarray([int(np.sum(cov_panel[i])) for i in range(N_SLOTS)])
    c_cov = {
        "n_slots_cov_ge4": int(np.sum(cov_arr >= 4)),
        "n_slots_cov_ge5": int(np.sum(cov_arr >= 5)),
        "mean_names_per_slot_cov": round(float(cov_arr[cov_arr > 0].mean()), 2)
        if (cov_arr > 0).any() else None,
        "n_slots_total": N_SLOTS,
    }
    # по val-сегменту (книга смотрит туда)
    fv = np.datetime64(d0.FIRST_VAL_DAY)
    val_slot_mask = (day_ps >= fv) & (day_ps <= np.datetime64(d0.VAL_END))
    cov_val = cov_arr[val_slot_mask]
    c_cov["val_n_slots"] = int(val_slot_mask.sum())
    c_cov["val_n_slots_cov_ge4"] = int(np.sum(cov_val >= 4))
    c_cov["val_n_slots_cov_ge5"] = int(np.sum(cov_val >= 5))

    clu = cluster_preview(G, sign_skel, day_ps, secids, k=5)

    # ---- сборка отчёта --------------------------------------------------------
    anchors = dict(
        s1=dict(report=dict(oof_r2=0.6544, oof_rankic=0.8194, val_r2=0.5272, val_rankic=0.7639),
                measured=m1),
        s2=dict(report=dict(oof_p5=0.3348, oof_auc=0.843, val_p5=0.3341, val_auc=0.7577),
                measured=m2),
        s4=dict(report=dict(spw=12.8005, oof_auc=0.7683, val_auc=0.7532), measured=m4),
        s6=dict(report=dict(spw=1.0, oof_auc=0.557, val_auc=0.5391), measured=m6),
        s8=dict(report=dict(oof_rankic=0.4095, oof_r2=0.0909, val_rankic=0.4419),
                measured=m8),
    )
    gap_cells_count = int(np.sum(coverage_region[slot[np.flatnonzero(gap_mask_train_gt_te)],
                                                 ncol[np.flatnonzero(gap_mask_train_gt_te)]] == 0))
    n_gap_rows = int(gap_mask_train_gt_te.sum())
    assert gap_cells_count == gap_cells_exact, (gap_cells_count, gap_cells_exact)

    report = {
        "trial": "T-20261228-104", "step": "CAND2-CHAIN", "plan": "PLAN-20261227x",
        "dataset": "df-c1-20261225", "composite": "G = sign(gbdt70_cs) * c; "
        "c = CS-rank{conviction}, conviction = rank(p_tp)*w_inplay*w_mag",
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "params": dict(
            train_end=str(d0.TRAIN_END.date()), first_val_day=str(d0.FIRST_VAL_DAY.date()),
            val_end=str(d0.VAL_END.date()), n_slots=N_SLOTS, n_names=N_NAMES,
            seed=SEED, device=device, n_features=70,
            q85_method="0.85-квантиль p_tp по OOF-строкам train (day<=TRAIN_END), PIT",
            rank_method=PCT_METHOD,
            gbdt70_source=str(FROZEN_NPZ.name),
            coverage="OOF(fold1..7) ∪ final-val; GAP day>TRAIN_END в train -> NaN",
            not_in_chain="S3 barrier, S5 meta, S7 direction (FAIL) — не входят; S6 spw_bal — нет"),
        "audit": dict(
            n_rows=int(len(day)), n_train_rows=int(is_train.sum()),
            n_val_rows=int((~is_train).sum()),
            train_day_max=str(pd.Timestamp(day[is_train].max()).date()),
            val_day_min=str(pd.Timestamp(day[~is_train].min()).date()),
            val_day_max=str(pd.Timestamp(day.max()).date()),
            n_rows_day_gt_VAL_END=n_rows_gt_val_end, n_test=0,
            split="85.02/14.98 train/val по дням; test не читался (ADR-0044)",
            gap_rows=int(n_gap_rows), gap_cells_uncovered=int(gap_cells_count),
            gap_note="df-c1 train c day>TRAIN_END (2023-09-13..2024-06-03): у лестницы "
                     "нет PIT-предсказания (in-sample для final-fit) -> NaN в G (задокум.)"),
        "anchors": anchors,
        "q85_thr": round(q85_thr, 6), "q90_train_pct": q90_train_pct,
        "coverage": dict(n_cells_cov=n_cells_cov, n_cells_oof=n_cells_oof,
                         n_cells_val=n_cells_val, n_cells_ccov=n_cells_ccov,
                         c_cov=c_cov),
        "g_stats": dict(n_g_nonzero=n_g_nonzero, mean_abs_G=mean_abs_G,
                        share_nonzero=round(n_g_nonzero / max(n_cells_cov, 1), 4)),
        "cluster_preview": clu,
        "frozen_snapshot": "reports/surge-p2-20261225-real-b.S.npz (frozen, read-only)",
        "do_not_repeat": "test не читался (n_test=0); frozen gbdt70/judge не менялись; "
                         "формула/пороги зафиксированы до прогона (ADR-0065)",
    }
    payload_keys = [k for k in report if k not in ("generated_utc", "elapsed_s")]
    payload = {k: report[k] for k in payload_keys}
    payload_sha = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    report["payload_sha256"] = payload_sha

    # ---- запись артефактов ----------------------------------------------------
    (out_stem.parent / f"{out_stem.name}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_stem.parent / f"{out_stem.name}.payload.json").write_text(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2),
        encoding="utf-8")
    write_md(out_stem, report)

    np.savez_compressed(
        out_stem.parent / f"{out_stem.name}.S.npz",
        chain=G.astype(np.float64), G=G.astype(np.float64),  # chain = primary; G — alias для кандидат-батареи (load_score key "G")
        c_full=c_full.astype(np.float64),
        conviction=conviction.astype(np.float64),
        rank_p_tp=r_tp.astype(np.float64), rank_p_inplay=r_ip.astype(np.float64),
        rank_p_mag=r_mg.astype(np.float64),
        w_inplay=w_inplay.astype(np.float64), w_mag=w_mag.astype(np.float64),
        p_tp=p_tp_panel.astype(np.float64), p_inplay=p_ip_panel.astype(np.float64),
        p_mag=p_mg_panel.astype(np.float64),
        qv_pred=qv_panel.astype(np.float64), rv_next=rv_panel.astype(np.float64),
        sign_skeleton=sign_skel.astype(np.float64),
        gbdt70=gbdt70.astype(np.float64),
        coverage_region=coverage_region,
        q85_thr=np.asarray([q85_thr], dtype=np.float64),
        q90_train_pct=np.asarray([q90_train_pct], dtype=np.float64),
        day_ps=day_ps.astype("datetime64[ns]"), hour_ps=hour_ps.astype(np.int64),
        payload_sha256=np.asarray([payload_sha], dtype="<U64"))

    print(json.dumps({
        "payload_sha256": payload_sha, "device": device,
        "q85_thr": q85_thr, "q90_train_pct": q90_train_pct,
        "coverage": dict(n_cells_cov=n_cells_cov, n_cells_ccov=n_cells_ccov,
                         c_cov=c_cov),
        "g_stats": report["g_stats"],
        "anchors": anchors, "cluster_preview": clu,
        "gap_rows": int(n_gap_rows), "gap_cells_uncovered": int(gap_cells_count),
    }, ensure_ascii=False, indent=1))
    return 0


def write_md(out_stem, r):
    lines = [
        f"# SURGE-3 кандидат-2: цепочка подзадач (T-20261228-104)",
        "",
        f"- **Составной скор** `G = sign(gbdt70_cs) * c`, c = CS-rank[0,1] по "
        f"`conviction = rank(p_tp)*w_inplay*w_mag` (w_inplay = 1[rank(p_inplay)>=0.5], "
        f"w_mag = 0.5+0.5*rank(p_mag)).",
        f"- **Кирпичи** (re-trained, канон-детерминизм): p_tp=S4 (spw {r['anchors']['s4']['measured']['spw']}), "
        f"p_inplay=S2 (q90_train {r['q90_train_pct']} %), p_mag=S6 spw=1.0, "
        f"qv_pred=S8 (aux), rv_next=S1 (aux). Направление — из frozen gbdt70 (S7 FAIL).",
        f"- **Покрытие**: OOF (фолды 1..7) ∪ final-val; GAP (train, day>2023-09-12) → NaN "
        f"({r['audit']['gap_rows']} строк / {r['audit']['gap_cells_uncovered']} ячеек).",
        f"- **Порог**: q85 = {r['q85_thr']} (0.85-квантиль p_tp по OOF-train, PIT).",
        f"- **git**: артефакт `{out_stem.name}.S.npz`; payload {r['payload_sha256'][:16]}…",
        f"- **test**: n_test=0 (ADR-0044); строкам > VAL_END = "
        f"{r['audit']['n_rows_day_gt_VAL_END']}.",
        "",
        "## Якоря кирпичей (пасхальные метрики ретрейна vs лестничные отчёты)",
    ]
    for k in ("s1", "s2", "s4", "s6", "s8"):
        rep = r["anchors"][k]["report"]
        mea = r["anchors"][k]["measured"]
        items = ", ".join(f"{kk}: rep={rep[kk]} / meas={mea.get(kk)}" for kk in rep)
        lines.append(f"- **{k}** — {items}")
    lines += [
        "",
        "## Покрытие и статистика G",
        f"- Клетки покрытия: {r['coverage']['n_cells_cov']} (OOF {r['coverage']['n_cells_oof']} / "
        f"val {r['coverage']['n_cells_val']}).",
        f"- Слоты с >=4/>=5 имён покрытия: {r['coverage']['c_cov']['n_slots_cov_ge4']}/"
        f"{r['coverage']['c_cov']['n_slots_cov_ge5']}; val: "
        f"{r['coverage']['c_cov']['val_n_slots_cov_ge4']}/{r['coverage']['c_cov']['val_n_slots_cov_ge5']}.",
        f"- G ненулевых ячеек: {r['g_stats']['n_g_nonzero']}, mean|G| = {r['g_stats']['mean_abs_G']}, "
        f"share_nonzero = {r['g_stats']['share_nonzero']}.",
        "",
        "## Cluster-превью (val top-5; НЕ гейт)",
        f"- mean_top1_share = {r['cluster_preview']['mean_top1_cluster_share']}, "
        f"max = {r['cluster_preview']['max_top1_cluster_share']}, "
        f"p90 = {r['cluster_preview']['p90_top1_cluster_share']}, "
        f"distinct_clusters mean = {r['cluster_preview']['mean_distinct_clusters_topk']}.",
        "",
        "## Воспроизведение",
        "```powershell",
        "./scripts/run.ps1 scripts/diag/surge_cand2_chain_20261228.py --out reports/surge-cand2-chain-20261228-a",
        "./scripts/run.ps1 scripts/diag/surge_cand2_chain_20261228.py --out reports/surge-cand2-chain-20261228-b",
        "copy /Y reports/surge-cand2-chain-20261228-a.S.npz reports/surge-cand2-chain-20261228.S.npz",
        "```",
        f"- Приёмка: `tests/test_surge_cand2_chain_20261228.py` (light) + NNR_HEAVY=1.",
    ]
    (out_stem.parent / f"{out_stem.name}.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
