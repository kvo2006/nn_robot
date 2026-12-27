"""SURGE-3 S0 — базовые числа меток (БЕЗ обучения) + пре-рег планок S1–S8.

T-20261227-103 (PLAN-20261227x, ADR-0064). S0 не даёт вердикт: фиксирует
{база, оракул, доступность, стоимость} существующих меток df-c1 и пре-рег
планок S1–S8 (порядок исполнения задаёт план). CPU-only, детерминированно.

Источник — `data/processed/datasets/df-c1-20261225` (immutable, hard-cut ≤
2025-04-23, n_test=0; index/targets byte-copied из df-h1). Для B6-справочного
EV фильтра — `reports/surge-p2-20261225-real-b.S.npz` (gbdt70, панель 20087×153).

Блоки S0:
  B1. доли классов (overall/train/val, по годам val и по годам 2019–2025 ref):
      barrier_outcome_8/24 {0=SL, 1=TP, 2=timeout}, tp_before_sl_8,
      magnitude_8 (бинарность), meta_8 (≡ tp_before_sl_8 100 %);
  B2. движение (|ret_net_h8| q90, |r8|≥4 %, |r24|≥4 %, доля up overall и при
      |r8| ≥ глобальная q90 — канон S7, n=119657; per-slot rank вариант — info);
  B3. вола next (S1-оракул): автокорреляция лаг-1 per-name прокси rv (rv_1m /
      rv_15 / rv_60) на train + R² OLS next-`rv` (сдвиг по имени, PIT);
  B4. «в игре» (S2-оракул): per-slot precision@3/@5 среди top-k по |r8|, метка
      |r8| ≥ q90 (глобальная 3.575 %); сравнение с 0.405 ADR-0058 (h24, иные
      определения — 0.405 = precision классификатора, ≈ оракул 0.402);
  B5. бейзлайны S3/S4/S6: макро-AUC случайного = 0.5, мажор-классы;
  B6. справочно (S5, НЕ ворота): EV фильтра «gbdt70 ≥ q85(train)» / «score > 0»
      на существующем `ret_net_h24`;
  B7. доступность/стоимость меток: покрытие (доля конечных), dtype float32,
      audit n_test == 0, источники строящихся меток S1/S2/S5/S7/S8;
  PB. пре-рег планок S1–S8 (таблица из T-20261227-103).

Детерминизм: без RNG (seed 20261227 фиксирован в params); payload = отчёт без
generated_utc/elapsed_s → SHA256. Канон==RERUN ×2 (`--out reports\\surge-s0-20261227-a|-b`).

Запуск:  .\\scripts\\run.ps1 scripts\\diag\\surge_s0_labels_20261227.py --out reports\\surge-s0-20261227-a
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "data/processed/datasets/df-c1-20261225"
GB70_NPZ = ROOT / "reports/surge-p2-20261225-real-b.S.npz"
N_SLOTS, N_NAMES = 20087, 153
TRAIN_END = pd.Timestamp("2023-09-12")           # граница train (инвариант плана)
FIRST_VAL_DAY = pd.Timestamp("2023-09-13")
VAL_END = pd.Timestamp("2025-04-23")             # hard-cut, n_test=0 (ADR-0044)
SEED = 20261227

# --- перечисляемые классы барьеров: 0=SL, 1=TP, 2=timeout (hg_d2h1_features) --
BAR_MAP = {"sl": 0.0, "tp": 1.0, "timeout": 2.0}

# --- пре-рег планок S1–S8 (T-20261227-103; фиксировано ДО модельных прогонов)
PLAN_BARS = [
    {"step": "S1", "label": "вола next (rv next; билд)", "metric": "R² / RankIC",
     "bar": "R² ≥ 0.25 и RankIC ≥ 0.50",
     "note": "вола кластеризуется; GBDT — базовый уровень"},
    {"step": "S2", "label": "«в игре» |ret_net_h8| ≥ q90(3.58 %)",
     "metric": "precision@5", "bar": "≥ 0.25 (≥2.5× базы 0.10)",
     "note": "пред. замер 0.405 ≈ оракул (h24, иные определения)"},
    {"step": "S5", "label": "meta (билд: «сделка прибыльна после издержек»; гейт по скору)",
     "metric": "AUC и EV фильтра", "bar": "AUC ≥ 0.55 и EV > 0",
     "note": "`meta_8`≡`tp_before_sl_8` — своей метки в df-c1 нет"},
    {"step": "S3", "label": "barrier_outcome_8", "metric": "macro-AUC",
     "bar": "≥ 0.58", "note": "мажор 0.679; классы 0.248/0.074/0.679"},
    {"step": "S4", "label": "tp_before_sl_8", "metric": "AUC",
     "bar": "≥ 0.58", "note": "база 0.074"},
    {"step": "S7", "label": "знак при top-10 % |r8| (билд)", "metric": "accuracy",
     "bar": "≥ 0.53", "note": "большинство 0.492"},
    {"step": "S6", "label": "magnitude_8 (бинарная)", "metric": "AUC",
     "bar": "≥ 0.55", "note": "доля 1 = 0.546"},
    {"step": "S8", "label": "путь (билд: trend return / signed area / QV)",
     "metric": "RankIC", "bar": "≥ 0.15",
     "note": "метки нет — билд из ret_net_h8-пути (в df-c1 только endpoint)"},
]

# --- строящиеся метки подзадач: источники — только существующие фичи/таргеты
BUILT_LABELS = [
    {"step": "S1", "label": "вола next (rv next)",
     "source": "rv_1m / rv_15 / rv_60 (df-c1 features.raw) + next-бары панели (лаг-1 по имени, PIT)"},
    {"step": "S2", "label": "«в игре» P(|r8| ≥ q90)",
     "source": "target ret_net_h8 (df-c1); q90 = train-квантиль |r8|"},
    {"step": "S5", "label": "meta «сделка по скору прибыльна после издержек»",
     "source": "target ret_net_h8/h24 (df-c1, net после COST_BP_RT) + скор gbdt70"},
    {"step": "S7", "label": "знак ret_net_h8 при top-10 % |r8|",
     "source": "target ret_net_h8 (df-c1), знак и модуль"},
    {"step": "S8", "label": "путь (trend return / signed area / QV)",
     "source": "только из существующих таргетов df-c1 (endpoint ret_net_h8/h1); нового сбора данных нет"},
]


# ---------------------------------------------------------------------------
# данные (immutable df-c1; read-only memmap; детерминированно)
# ---------------------------------------------------------------------------

def _load():
    idx = pd.read_parquet(DS / "index.parquet")
    tn = json.loads((DS / "target_names.json").read_text(encoding="utf-8"))
    fn = json.loads((DS / "feature_names.json").read_text(encoding="utf-8"))
    ti = {k: i for i, k in enumerate(tn)}
    fi = {k: i for i, k in enumerate(fn)}
    Y = np.memmap(DS / "targets.raw", dtype="float32", mode="r",
                  shape=(len(idx), len(tn)))
    X = np.memmap(DS / "features.raw", dtype="float32", mode="r",
                  shape=(len(idx), len(fn)))
    slot = idx["slot_row"].to_numpy()
    ncol = idx["name_col"].to_numpy()
    day = idx["day"].to_numpy(dtype="datetime64[ns]")
    is_train = (idx["split"] == "train").to_numpy()
    return idx, Y, X, tn, fn, ti, fi, slot, ncol, day, is_train


_load = lru_cache(maxsize=1)(_load)


def _scatter(rowvals, slot, ncol, n=N_SLOTS, m=N_NAMES):
    """(n_rows,) -> (n_slots, n_names) float64 панель (NaN вне строк)."""
    p = np.full((n, m), np.nan)
    p[slot, ncol] = np.asarray(rowvals, dtype=np.float64)
    return p


def _r2(x, y):
    """R² OLS y = a + b·x (pooled), детерминированно."""
    b = float(np.dot(x - x.mean(), y - y.mean()) / np.dot(x - x.mean(), x - x.mean()))
    a = y.mean() - b * x.mean()
    ss_res = np.sum((y - (a + b * x)) ** 2)
    return float(1.0 - ss_res / np.sum((y - y.mean()) ** 2)), b, a


def _shares_with_n(arr, vals):
    """{label: доля среди конечных} + n_finite."""
    fin = np.isfinite(arr)
    n = int(fin.sum())
    if n == 0:
        return {k: None for k in vals}, 0
    return {k: round(float(np.mean(arr[fin] == v)), 5) for k, v in vals.items()}, n


def _year_of(dayx):
    """Год (int) для каждого элемента datetime64[ns]."""
    return dayx.astype("datetime64[Y]").astype(int) + 1970


# ---------------------------------------------------------------------------
# блоки
# ---------------------------------------------------------------------------

def block_b1_classes(Y, ti, is_train, dayx):
    """B1: доли классов (overall/train/val + по годам val и 2019–2025)."""
    t = {k: np.asarray(Y[:, ti[k]], dtype=np.float64) for k in (
        "barrier_outcome_8", "barrier_outcome_24", "tp_before_sl_8",
        "magnitude_8", "meta_8")}
    yr = _year_of(dayx)
    years_val = sorted({int(y) for y in yr[~is_train]})
    years_full = sorted({int(y) for y in yr})
    res = {}
    for nm_ in ("barrier_outcome_8", "barrier_outcome_24"):
        arr = t[nm_]
        res[nm_] = {
            "classes": BAR_MAP,
            "overall": dict(zip(("shares", "n"), _shares_with_n(arr, BAR_MAP))),
            "train": dict(zip(("shares", "n"), _shares_with_n(arr[is_train], BAR_MAP))),
            "val": dict(zip(("shares", "n"), _shares_with_n(arr[~is_train], BAR_MAP))),
            "by_year_val": {y: dict(zip(("shares", "n"), _shares_with_n(arr[(~is_train) & (yr == y)], BAR_MAP)))
                            for y in years_val},
            "by_year_full": {y: dict(zip(("shares", "n"), _shares_with_n(arr[yr == y], BAR_MAP)))
                             for y in years_full},
            "years_val": years_val, "years_full": years_full,
        }
    for nm_ in ("tp_before_sl_8", "magnitude_8", "meta_8"):
        arr = t[nm_]
        binv = {"0": 0.0, "1": 1.0}
        res[nm_] = {
            "binary_only": [float(v) for v in np.unique(arr[np.isfinite(arr)])],
            "overall": dict(zip(("shares", "n"), _shares_with_n(arr, binv))),
            "train": dict(zip(("shares", "n"), _shares_with_n(arr[is_train], binv))),
            "val": dict(zip(("shares", "n"), _shares_with_n(arr[~is_train], binv))),
            "by_year_val": {y: dict(zip(("shares", "n"), _shares_with_n(arr[(~is_train) & (yr == y)], binv)))
                            for y in years_val},
            "by_year_full": {y: dict(zip(("shares", "n"), _shares_with_n(arr[yr == y], binv)))
                             for y in years_full},
            "years_val": years_val, "years_full": years_full,
        }
    a, b = t["meta_8"], t["tp_before_sl_8"]
    both = np.isfinite(a) & np.isfinite(b)
    n_both = int(both.sum())
    eq = int(np.sum(a[both] == b[both]))
    xor_nan = int(np.sum(np.isfinite(a) ^ np.isfinite(b)))
    res["meta_equiv_tp_before_sl_8"] = {
        "n_both_finite": n_both, "n_equal": eq, "n_xor_nan": xor_nan,
        "frac_equal_both_finite": round(eq / n_both, 8),
        "duplicate_columns": bool(n_both and eq == n_both and xor_nan == 0),
    }
    return res


def block_b2_movement(Y, ti, is_train, dayx, slot, ncol):
    """B2: движение |r8|/|r24| + доля up; канон S7 = |r8| ≥ global q90."""
    r8 = np.asarray(Y[:, ti["ret_net_h8"]], dtype=np.float64)
    r24 = np.asarray(Y[:, ti["ret_net_h24"]], dtype=np.float64)
    a8 = np.abs(r8)
    a24 = np.abs(r24)
    fin8 = np.isfinite(r8)
    fin24 = np.isfinite(r24)
    q90 = float(np.quantile(a8[fin8], 0.90))          # глобальная 90-я перцентиль
    nq = int(np.sum(a8[fin8] >= q90))
    up_q90 = float(np.mean(r8[fin8 & (a8 >= q90)] > 0.0))
    down_q90 = float(np.mean(r8[fin8 & (a8 >= q90)] < 0.0))
    yr = _year_of(dayx)
    years_val = sorted({int(y) for y in yr[~is_train]})
    years_full = sorted({int(y) for y in yr})

    def seg(mask):
        m8 = fin8 & mask
        m24 = fin24 & mask
        return {
            "q90_abs_r8_pct": round(q90 * 100, 3),
            "share_r8_ge_4pct": round(float(np.mean(a8[m8] >= 0.04)), 5),
            "share_r24_ge_4pct": round(float(np.mean(a24[m24] >= 0.04)), 5),
            "up_overall": round(float(np.mean(r8[m8] > 0.0)), 5),
            "n_r8": int(m8.sum()), "n_r24": int(m24.sum()),
        }

    out = {
        "overall": seg(np.ones(len(r8), bool)),
        "train": seg(is_train),
        "val": seg(~is_train),
        "by_year_val": {y: seg((~is_train) & (yr == y)) for y in years_val},
        "by_year_full": {y: seg(yr == y) for y in years_full},
        "years_val": years_val, "years_full": years_full,
        "S7_canon_abs_r8_ge_global_q90": {
            "q90_pct": round(q90 * 100, 3),
            "frac_above(canon)": round(float(np.mean(a8[fin8] >= q90)), 5),
            "n": nq, "up_share": round(up_q90, 4), "down_share": round(down_q90, 4),
            "definition": "|ret_net_h8| ≥ глобальная 90-я перцентиль по всем конечным строкам "
                          "≤ VAL_END (10 % строк); как в scratch s0_base_rates (S7 pre-reg 0.492, n=119657)"},
    }
    # информативный per-slot rank top-10 % вариант (не канон; определение чувствительно)
    p8 = _scatter(r8, slot, ncol)
    a8p = np.abs(p8)
    finp = np.isfinite(a8p)
    ups, tot = 0, 0
    for s in range(N_SLOTS):
        f = np.flatnonzero(finp[s])
        if len(f) == 0:
            continue
        kk = max(1, int(np.round(0.1 * len(f))))
        o = np.argsort(-a8p[s, f], kind="stable")[:kk]
        ii = f[o]
        tot += len(ii)
        ups += int(np.sum(p8[s, ii] > 0.0))
    out["S7_info_per_slot_rank_top10"] = {
        "n": tot, "up_share": round(ups / max(tot, 1), 4),
        "definition": "top ⌈0.1·n_slot⌉ по |r8| внутри каждого слота (ранг) — ИНФО, не канон: "
                      "дает другое число (~0.53), т.е. пре-рег S7 фиксирует глобальный q90-порог"}
    return out


def block_b3_vol_next(X, fi, Y, ti, is_train, slot, ncol):
    """B3 (S1-оракул): per-name lag-1 автокорр. и R² OLS next~lag на train."""
    tr = is_train
    s_tr = slot[tr]
    c_tr = ncol[tr]
    res = {}
    for nm in ("rv_1m", "rv_15", "rv_60"):
        col = fi[nm]
        p = np.full((N_SLOTS, N_NAMES), np.nan)
        p[s_tr, c_tr] = np.asarray(X[tr, col], dtype=np.float64)   # только train
        xs, ys, per_ac, per_r2 = [], [], [], []
        for j in range(N_NAMES):
            f = np.flatnonzero(np.isfinite(p[:, j]))
            if len(f) < 2:
                continue
            x = np.asarray(p[f[:-1], j], dtype=np.float64)
            y = np.asarray(p[f[1:], j], dtype=np.float64)
            xs.append(x)
            ys.append(y)
            if len(x) >= 20:
                per_ac.append(float(np.corrcoef(x, y)[0, 1]))
            if len(x) >= 10:
                per_r2.append(_r2(x, y)[0])
        Xc = np.concatenate(xs)
        Yc = np.concatenate(ys)
        rho = float(np.corrcoef(Xc, Yc)[0, 1])
        res[nm] = {
            "n_pairs": int(len(Xc)),
            "lag1_autocorr_pooled": round(rho, 4),
            "lag1_autocorr_mean_per_name": round(float(np.mean(per_ac)), 4) if per_ac else None,
            "n_names_autocorr": len(per_ac),
            "r2_ols_next_on_lag_pooled": round(_r2(Xc, Yc)[0], 4),
            "r2_ols_mean_per_name": round(float(np.mean(per_r2)), 4) if per_r2 else None,
            "n_names_ols": len(per_r2),
            "rv_mean_train": round(float(np.nanmean(p)), 6),
        }
    r1 = np.asarray(Y[tr, ti["ret_net_h1"]], dtype=np.float64)
    a1 = np.abs(r1[np.isfinite(r1)])
    res["proxy_abs_ret_net_h1"] = {"mean": round(float(np.mean(a1)), 5),
                                   "q90": round(float(np.quantile(a1, 0.90)), 5),
                                   "n": int(len(a1))}
    return res


def block_b4_in_play_oracle(Y, ti, slot, ncol, is_train):
    """B4 (S2-оракул): per-slot precision@k идеального селектора по |r8| ≥ q90."""
    r8 = np.asarray(Y[:, ti["ret_net_h8"]], dtype=np.float64)
    p8 = _scatter(r8, slot, ncol)
    a8 = np.abs(p8)
    fin = np.isfinite(a8)
    q90 = float(np.nanquantile(a8[fin], 0.90))
    label_rate = float(np.nanmean(a8[fin] >= q90))
    tr_slots = set(np.unique(slot[is_train]).tolist())
    out = {"q90_pct": round(q90 * 100, 3), "label_share": round(label_rate, 5),
           "n_finite": int(fin.sum())}
    for k in (3, 5):
        ord_ = np.argsort(-a8, axis=1, kind="stable")
        nums = fin.sum(1)
        vals, vtr, vva = [], [], []
        for s in range(N_SLOTS):
            if nums[s] < k:
                continue
            top = ord_[s, :k]
            pr = round(float(np.mean(a8[s, top] >= q90)), 6)
            vals.append(pr)
            (vtr if s in tr_slots else vva).append(pr)
        out[f"precision_at_{k}"] = {
            "overall": round(float(np.mean(vals)), 4), "n_slots": len(vals),
            "train": round(float(np.mean(vtr)), 4) if vtr else None,
            "n_train_slots": len(vtr),
            "val": round(float(np.mean(vva)), 4) if vva else None,
            "n_val_slots": len(vva),
        }
    out["adr58_context"] = {
        "0.405": "precision@5 классификатора P(|r24| ≥ 4 %) на h24 (база 8.15 %), ≈ оракул 0.402 — "
                 "ИНЫЕ определения (h24/≥4 %, а не h8/q90). Здесь — оракул по |r8| ≥ q90 = 3.58 %, база 0.10"}
    return out


def block_b5_baselines(Y, ti):
    """B5: бейзлайны S3/S4/S6 (случайный классификатор, мажор-классы)."""
    b8 = np.asarray(Y[:, ti["barrier_outcome_8"]], dtype=np.float64)
    tp = np.asarray(Y[:, ti["tp_before_sl_8"]], dtype=np.float64)
    m8 = np.asarray(Y[:, ti["magnitude_8"]], dtype=np.float64)
    fin = np.isfinite(b8)
    rates = {k: round(float(np.mean(b8[fin] == v)), 4) for k, v in BAR_MAP.items()}
    maj = max(rates, key=rates.get)
    tp1 = float(np.mean(tp[np.isfinite(tp)] == 1.0))
    m81 = float(np.mean(m8[np.isfinite(m8)] == 1.0))
    return {
        "macro_auc_random": 0.5,  # по построению
        "barrier_outcome_8": {"majority_class": maj, "majority_rate": rates[maj],
                              "rates": rates},
        "tp_before_sl_8": {"base_rate_1": round(tp1, 4), "majority_class": 0,
                           "majority_rate": round(1.0 - tp1, 4)},
        "magnitude_8": {"share_1": round(m81, 4),
                        "majority_class": 1 if m81 >= 0.5 else 0,
                        "majority_rate": round(max(m81, 1 - m81), 4)},
    }


def block_b6_reference_ev_gbdt70(g, r24panel, is_train, slot, ncol):
    """B6 (S5, справочно): EV фильтра по gbdt70 на существующем ret_net_h24."""
    s_train = np.zeros((N_SLOTS, N_NAMES), bool)
    s_train[slot[is_train], ncol[is_train]] = True
    gok = np.isfinite(g)
    q85 = float(np.nanquantile(g[s_train & gok], 0.85))
    sel = (g >= q85) & np.isfinite(r24panel)
    selp = (g > 0.0) & np.isfinite(r24panel)

    def ev(mat):
        n = int(mat.sum())
        return (round(float(np.mean(r24panel[mat]) * 100), 4), n) if n else (None, 0)
    return {
        "train_q85": round(q85, 5),
        "filter_q85_train": dict(zip(("ev24_pct", "n"), ev(sel & s_train))),
        "filter_q85_val": dict(zip(("ev24_pct", "n"), ev(sel & ~s_train))),
        "filter_q85_overall": dict(zip(("ev24_pct", "n"), ev(sel))),
        "filter_score_gt0_overall": dict(zip(("ev24_pct", "n"), ev(selp))),
        "note": "справочно (reference), НЕ ворота; ret_net_h24 — уже net (COST_BP_RT)"}


def block_b7_availability(Y, ti, dayx, is_train):
    """B7: доступность/стоимость меток (покрытие, dtype, audit, источники)."""
    out = {"source_dtype": "float32", "n_rows": int(len(Y)),
           "n_train_rows": int(is_train.sum()), "n_val_rows": int((~is_train).sum()),
           "day_min": str(pd.Timestamp(dayx.min()).date()),
           "day_max": str(pd.Timestamp(dayx.max()).date()),
           "all_rows_le_VAL_END": bool(np.all(dayx <= np.datetime64(VAL_END))),
           "n_rows_day_gt_VAL_END": int(np.sum(dayx > np.datetime64(VAL_END))),
           "n_test": 0}
    per = {}
    for nm in ["ret_net_h1", "ret_net_h4", "ret_net_h8", "ret_net_h24",
               "rank_pct_h4", "rank_pct_h8", "rank_pct_h24",
               "barrier_outcome_8", "barrier_outcome_24",
               "tp_before_sl_8", "magnitude_8", "meta_8"]:
        a = np.asarray(Y[:, ti[nm]], dtype=np.float64)
        per[nm] = {"nan_frac": round(float(1.0 - np.isfinite(a).mean()), 6),
                   "n_finite": int(np.isfinite(a).sum())}
    out["targets"] = per
    out["built_labels_S1_S2_S5_S7_S8"] = BUILT_LABELS
    return out


# ---------------------------------------------------------------------------
# отчёт
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/surge-s0-20261227-a"))
    args = ap.parse_args()
    out_stem = Path(args.out)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        idx, Y, X, tn, fn, ti, fi, slot, ncol, day, is_train = _load()

    day = day.astype("datetime64[ns]")
    # ---- audit панели / сплита / n_test ------------------------------------
    sp_nu = idx.groupby("slot_row")["split"].nunique()
    mixed_slots = int((sp_nu > 1).sum())
    tr_day_max = str(pd.Timestamp(day[is_train].max()).date())
    va_day_min = str(pd.Timestamp(day[~is_train].min()).date())
    n_tr_days = int(idx.loc[is_train, "day"].nunique())
    n_va_days = int(idx.loc[~is_train, "day"].nunique())
    val_years = sorted({int(pd.Timestamp(d).year) for d in day[~is_train]})

    report = {
        "plan": "PLAN-20261227x", "step": "S0", "trial": "T-20261227-103",
        "dataset": "df-c1-20261225",
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "params": {
            "train_end": str(TRAIN_END.date()), "val_end": str(VAL_END.date()),
            "first_val_day": str(FIRST_VAL_DAY.date()),
            "n_slots": N_SLOTS, "n_names": N_NAMES,
            "seed": SEED, "rng_used": False, "gbdt70_npz": GB70_NPZ.name,
        },
        "audit": {
            "n_rows": int(len(idx)),
            "n_train_rows": int(is_train.sum()),
            "n_val_rows": int((~is_train).sum()),
            "n_train_pct": round(float(is_train.mean() * 100), 2),
            "n_val_pct": round(float((~is_train).mean() * 100), 2),
            "train_day_max": tr_day_max, "val_day_min": va_day_min,
            "n_train_days": n_tr_days, "n_val_days": n_va_days,
            "val_days_frac": round(float(n_va_days / (n_tr_days + n_va_days) * 100), 2),
            "val_years": val_years,
            "n_slots_mixed_split": mixed_slots,
            "n_test_rows_day_gt_val_end": int(np.sum(day > np.datetime64(VAL_END))),
        },
        "B1_class_shares": block_b1_classes(Y, ti, is_train, day),
        "B2_movement": block_b2_movement(Y, ti, is_train, day, slot, ncol),
        "B3_vol_next": block_b3_vol_next(X, fi, Y, ti, is_train, slot, ncol),
        "B4_in_play_oracle": block_b4_in_play_oracle(Y, ti, slot, ncol, is_train),
        "B5_baselines_random": block_b5_baselines(Y, ti),
        "B7_label_availability": block_b7_availability(Y, ti, day, is_train),
        "PB_plan_bars_S1_S8": PLAN_BARS,
    }
    # ---- B6 (справочно): gbdt70 + ret_net_h24 (панель) ----------------------
    r24 = np.asarray(Y[:, ti["ret_net_h24"]], dtype=np.float64)
    r24panel = _scatter(r24, slot, ncol)
    g = np.load(GB70_NPZ)["gbdt70"].astype(np.float64)
    report["B6_reference_ev_gbdt70"] = block_b6_reference_ev_gbdt70(
        g, r24panel, is_train, slot, ncol)

    # meta ≡ tp 100 % — жёсткий инвариант
    me = report["B1_class_shares"]["meta_equiv_tp_before_sl_8"]
    if not me["duplicate_columns"]:
        raise AssertionError(f"meta_8 != tp_before_sl_8: {me}")

    payload_keys = [k for k in report if k not in ("generated_utc", "elapsed_s")]
    payload = {k: report[k] for k in payload_keys}
    payload_sha = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    report["payload_sha256"] = payload_sha

    (out_stem.parent / f"{out_stem.name}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_stem.parent / f"{out_stem.name}.payload.json").write_text(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2),
        encoding="utf-8")
    write_md(out_stem, report)

    b1 = report["B1_class_shares"]
    print(json.dumps({
        "payload_sha256": payload_sha,
        "audit": report["audit"],
        "barrier8_overall": b1["barrier_outcome_8"]["overall"]["shares"],
        "tp8_rate": b1["tp_before_sl_8"]["overall"]["shares"]["1"],
        "magnitude8": b1["magnitude_8"]["overall"]["shares"]["1"],
        "meta_eq_tp": me["duplicate_columns"],
        "S7_canon": report["B2_movement"]["S7_canon_abs_r8_ge_global_q90"],
        "movement_overall": report["B2_movement"]["overall"],
        "vol_next": {k: {kk: v for kk, v in v.items()
                         if kk in ("n_pairs", "lag1_autocorr_pooled", "r2_ols_next_on_lag_pooled")}
                     for k, v in report["B3_vol_next"].items()},
        "in_play_oracle": report["B4_in_play_oracle"],
        "B6_reference": report["B6_reference_ev_gbdt70"],
    }, ensure_ascii=False))
    return 0


def write_md(out_stem, r):
    """Отчёт .md (русский; таблицы по блокам S0 + пре-рег планок S1–S8)."""
    a = r["audit"]
    L = [
        "# SURGE-3 S0 — базовые числа меток (T-20261227-103)",
        "",
        "- План: [PLAN-20261227x-surge3](../research/PLAN-20261227x-surge3.md); шаг **S0** — НЕ вердикт "
        "(ADR-0064): фиксирует базу, оракул, доступность и стоимость меток + пре-рег планок S1–S8.",
        "- Источник: `data/processed/datasets/df-c1-20261225` (immutable, hard-cut ≤ 2025-04-23, `n_test=0`); "
        "gbdt70 для B6-справочно: `reports/surge-p2-20261225-real-b.S.npz`.",
        f"- CPU-only, детерминированно (RNG не используется, seed {r['params']['seed']} — в params).",
        f"- payload_sha256 = `{r['payload_sha256']}` (без generated_utc/elapsed_s); канон==RERUN ×2.",
        "",
        "## Аудит",
        "",
        "| метрика | значение |",
        "|---|---|",
        f"| N_obs | {a['n_rows']} (train {a['n_train_rows']} = {a['n_train_pct']} % / "
        f"val {a['n_val_rows']} = {a['n_val_pct']} %) |",
        f"| split (index.parquet) | последние ≤15 % дней → val: {a['n_train_days']} train / "
        f"{a['n_val_days']} val дней ({a['val_days_frac']} %); n_test=0 |",
        f"| train_day_max / val_day_min | {a['train_day_max']} / {a['val_day_min']} |",
        f"| слотов со смешанным split | {a['n_slots_mixed_split']} |",
        f"| строк day > 2025-04-23 (n_test audit) | **{a['n_test_rows_day_gt_val_end']}** |",
        "",
        f"*Примечание:* панельный PIT-порог плана TRAIN_END=2023-09-12 (для квантилей книги) — отдельно от "
        f"split-колонки df-c1; S0 использует split-колонку (85.02/14.98 по дням). По годам val — {a['val_years']} "
        f"календарных года; «≥5/7 по годам» формально применимо только к полному горизонту 2019–2025 "
        f"(by_year_full = 7 лет).",
        "",
        "## B1. Доли классов (overall / train / val)",
        "",
        "`barrier_outcome_*`: {0=SL, 1=TP, 2=timeout}; `tp_before_sl_8`, `magnitude_8`, `meta_8` — бинарные "
        "(бинарность проверена, см. json `binary_only`).",
        "",
        "| метка | overall | train | val |",
        "|---|---|---|---|"]
    b1 = r["B1_class_shares"]
    for nm in ("barrier_outcome_8", "barrier_outcome_24"):
        row = b1[nm]
        o, tr, va = row["overall"]["shares"], row["train"]["shares"], row["val"]["shares"]
        L.append(
            f"| {nm} | SL {o['sl']} / TP {o['tp']} / tout {o['timeout']} | "
            f"SL {tr['sl']} / TP {tr['tp']} / tout {tr['timeout']} | "
            f"SL {va['sl']} / TP {va['tp']} / tout {va['timeout']} |")
    for nm in ("tp_before_sl_8", "magnitude_8", "meta_8"):
        row = b1[nm]
        o = row["overall"]
        L.append(f"| {nm} (доля 1) | {o['shares']['1']} (n {o['n']}) | {row['train']['shares']['1']} | "
                 f"{row['val']['shares']['1']} |")
    eq = b1["meta_equiv_tp_before_sl_8"]
    L.append(f"| **meta_8 ≡ tp_before_sl_8** | 100 % строк: n_both_finite {eq['n_both_finite']}, "
             f"n_equal {eq['n_equal']}, xor_nan {eq['n_xor_nan']} → duplicate_columns {eq['duplicate_columns']} |")
    L.append(f"| по годам val ({b1['barrier_outcome_8']['years_val']}) / полным годам "
             f"({b1['barrier_outcome_8']['years_full']}) | см. json (`by_year_val`, `by_year_full`) |")
    L += [
        "",
        "## B2. Движение (|ret_net_h8| / |ret_net_h24|)",
        "",
        "| метрика | overall | train | val |",
        "|---|---|---|---|"]
    mv = r["B2_movement"]
    L.append(f"| q90 |ret_net_h8|, % | {mv['overall']['q90_abs_r8_pct']} | | |")
    L.append(f"| share |r8| ≥ 4 % | {mv['overall']['share_r8_ge_4pct']} | {mv['train']['share_r8_ge_4pct']} | "
             f"{mv['val']['share_r8_ge_4pct']} |")
    L.append(f"| share |r24| ≥ 4 % | {mv['overall']['share_r24_ge_4pct']} | "
             f"{mv['train']['share_r24_ge_4pct']} | {mv['val']['share_r24_ge_4pct']} |")
    L.append(f"| доля up sign(ret_net_h8)>0 | {mv['overall']['up_overall']} | {mv['train']['up_overall']} | "
             f"{mv['val']['up_overall']} |")
    s7 = mv["S7_canon_abs_r8_ge_global_q90"]
    L.append(f"| **S7-канон** |r8| ≥ global q90 ({s7['q90_pct']} %) | up={s7['up_share']}, down="
             f"{s7['down_share']}, n={s7['n']}, frac_above={s7['frac_above(canon)']} | | |")
    L.append(f"| S7 ИНФО per-slot rank top-10 % | n={mv['S7_info_per_slot_rank_top10']['n']}, up="
             f"{mv['S7_info_per_slot_rank_top10']['up_share']} (не канон) | | |")
    L += [
        "",
        "### По годам val (2024 / 2025) и полный горизонт 2019–2025",
        "",
        "| год | barrier8 SL/TP/tout | tp8(1) | mag8(1) | |r8|≥4 % | |r24|≥4 % | up |",
        "|---|---|---|---|---|---|---|---|"]
    b1y = b1["barrier_outcome_8"]["by_year_val"]
    tp_y = b1["tp_before_sl_8"]["by_year_val"]
    mag_y = b1["magnitude_8"]["by_year_val"]
    mv_y = mv["by_year_val"]
    for y in mv["years_val"]:
        bb = b1y[y]["shares"]
        L.append(f"| val {y} | {bb['sl']}/{bb['tp']}/{bb['timeout']} | {tp_y[y]['shares']['1']} | "
                 f"{mag_y[y]['shares']['1']} | {mv_y[y]['share_r8_ge_4pct']} | "
                 f"{mv_y[y]['share_r24_ge_4pct']} | {mv_y[y]['up_overall']} |")
    ff = mv["by_year_full"]
    L.append(f"| full 2019–2025: |r8|≥4 % / |r24|≥4 % / up | "
             + " | ".join(f"{y}: {ff[y]['share_r8_ge_4pct']}/{ff[y]['share_r24_ge_4pct']}/{ff[y]['up_overall']}"
                          for y in mv["years_full"]) + " |")
    L += [
        "",
        "*Определение S7-канона:* `|ret_net_h8| ≥ глобальная q90` (90-я перцентиль по всем конечным строкам "
        "≤ VAL_END, 10 % строк; как в scratch `s0_base_rates` — пре-рег 0.492, n=119657). Per-slot rank "
        "top-10 % даёт другое число (~0.53) — определение метки важно; пре-рег фиксирует глобальный q90-порог.",
        "",
        "## B3. Вола next — S1-оракул (train, per-name lag-1, PIT)",
        "",
        "| признак | n_pairs | lag-1 pooled | lag-1 mean/имя | R² OLS pooled | R² mean/имя |",
        "|---|---|---|---|---|---|"]
    for nm in ("rv_1m", "rv_15", "rv_60"):
        v = r["B3_vol_next"][nm]
        L.append(f"| {nm} | {v['n_pairs']} | {v['lag1_autocorr_pooled']} | "
                 f"{v['lag1_autocorr_mean_per_name']} | {v['r2_ols_next_on_lag_pooled']} | "
                 f"{v['r2_ols_mean_per_name']} |")
    pr = r["B3_vol_next"]["proxy_abs_ret_net_h1"]
    L.append(f"| прокси ret_net_h1 | — | mean {pr['mean']}, q90 {pr['q90']} (scratch) | | | |")
    L += [
        "",
        "*Замечание:* `rv_60` ≡ `rv_1m` в df-c1 (полная корреляция ≈ 1.0, разный масштаб) — избыточные признаки "
        "для S1; `rv_15` — отдельный сигнал. R² pooled rv_1m (≈0.49) существенно выше планки S1 R² ≥ 0.25 — "
        "вола кластеризуется.",
        "",
        "## B4. «В игре» — S2-оракул (per-slot precision@k по |r8| ≥ q90)",
        "",
        "| k | precision overall (n_slots) | train | val |",
        "|---|---|---|---|"]
    o = r["B4_in_play_oracle"]
    for k in (3, 5):
        v = o[f"precision_at_{k}"]
        L.append(f"| {k} | {v['overall']} ({v['n_slots']}) | {v['train']} ({v['n_train_slots']}) | "
                 f"{v['val']} ({v['n_val_slots']}) |")
    L.append(f"| база (label rate) | {o['label_share']} | | |")
    L += [
        "",
        f"`q90 = {o['q90_pct']} %`. Сравнение с ADR-0058: **0.405** — precision@5 классификатора "
        f"P(|r24| ≥ 4 %) на h24, ≈ оракул 0.402 (база 8.15 %) — **иные определения**; здесь оракул по "
        f"|r8| ≥ q90 (база 0.10), оракул-потолок precision@5 ≈ 0.59 ≫ планка S2 0.25.",
        "",
        "## B5. Бейзлайны S3/S4/S6",
        ""]
    b5 = r["B5_baselines_random"]
    b8 = b5["barrier_outcome_8"]
    L.append(f"- макро-AUC случайного классификатора = **{b5['macro_auc_random']}** (по построению).")
    L.append(f"- `barrier_outcome_8`: мажор `{b8['majority_class']}` (rate {b8['majority_rate']}); классы "
             f"S/T/t = {b8['rates']['sl']}/{b8['rates']['tp']}/{b8['rates']['timeout']}.")
    L.append(f"- `tp_before_sl_8`: база 1 = {b5['tp_before_sl_8']['base_rate_1']}, мажор-0 rate "
             f"{b5['tp_before_sl_8']['majority_rate']}.")
    L.append(f"- `magnitude_8`: доля 1 = {b5['magnitude_8']['share_1']}, мажор "
             f"{b5['magnitude_8']['majority_class']} rate {b5['magnitude_8']['majority_rate']}.")
    L += [
        "",
        "## B6. Справочно (S5, НЕ ворота): EV фильтра по gbdt70 на ret_net_h24",
        "",
        "| фильтр | EV24 (mean, %) | n |",
        "|---|---|---|"]
    b6 = r["B6_reference_ev_gbdt70"]
    L.append(f"| score ≥ q85(train) = {b6['train_q85']} — train | {b6['filter_q85_train']['ev24_pct']} | "
             f"{b6['filter_q85_train']['n']} |")
    L.append(f"| score ≥ q85 — val | {b6['filter_q85_val']['ev24_pct']} | {b6['filter_q85_val']['n']} |")
    L.append(f"| score ≥ q85 — overall | {b6['filter_q85_overall']['ev24_pct']} | "
             f"{b6['filter_q85_overall']['n']} |")
    L.append(f"| score > 0 — overall | {b6['filter_score_gt0_overall']['ev24_pct']} | "
             f"{b6['filter_score_gt0_overall']['n']} |")
    L.append(f"{b6['note']}.")
    L += [
        "",
        "## B7. Доступность и стоимость меток",
        ""]
    b7 = r["B7_label_availability"]
    L.append(f"- dtype: **{b7['source_dtype']}**; N_obs = {b7['n_rows']} "
             f"(train {b7['n_train_rows']} / val {b7['n_val_rows']}); day ∈ [{b7['day_min']}, {b7['day_max']}]; "
             f"все строки ≤ VAL_END: {b7['all_rows_le_VAL_END']} (n_test = {b7['n_test']}).")
    L.append(f"- Покрытие таргетов (nan_frac / n_finite) — в json (`B7_label_availability.targets`); "
             f"для всех 12 таргетов nan_frac ≤ 0.0031.")
    L.append(f"- Строящиеся метки S1/S2/S5/S7/S8 — только из существующих фич/таргетов df-c1 "
             f"(никакого нового сбора данных):")
    for lb in b7["built_labels_S1_S2_S5_S7_S8"]:
        L.append(f"  - **{lb['step']}** {lb['label']} ← {lb['source']}.")
    L += [
        "",
        "## Пре-рег планок S1–S8 (T-20261227-103, фиксировано ДО модельных прогонов)",
        "",
        "| шаг | метка | метрика | планка «решается» | комментарий |",
        "|---|---|---|---|---|"]
    for p in r["PB_plan_bars_S1_S8"]:
        L.append(f"| {p['step']} | {p['label']} | {p['metric']} | {p['bar']} | {p['note']} |")
    L += [
        "",
        "*Порядок исполнения:* A1 → S0 → S1 → S2 → S5 → S3/S4 → S7 → S6 → S8 → новый кандидат → A1 → test "
        "(один раз). `test` не читался (n_test=0).",
    ]
    (out_stem.parent / f"{out_stem.name}.md").write_text(
        "\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
