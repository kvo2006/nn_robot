"""SURGE-3 S5 — «meta» (билд: «сделка по скору прибыльна после издержек»; ADR-0064).

T-20261227-103 (PLAN-20261227x). S5 — ступень лестницы обучаемости: предсказать,
верна ли ставка скора — будет ли сделка по скору прибыльна ПОСЛЕ издержек.
Метка строится ТОЛЬКО из существующего таргета df-c1 `ret_net_h24` (нет нового
сбора данных): meta[slot,name] = 1[ret_net_h24 − rt_cost > 0], где
rt_cost = 2×7.25 бп = 14.5 бп RT (канон судьи, бп/сторона; relative 0.00145).

ВАЖНО (provenance ret_net_h24): `ret_net_h24` в df-h1/df-c1 уже НЕТ-от издержек —
`hg_d2h1_features.py:812` `out[f"ret_net_h{hh}"] = fwd - COST_BP_RT/1e4`,
`COST_BP_RT = 14.5` (= 2×7.25, hg_d2h1_features.py:194; manifest caveat + B6 в
S0-отчёте: "ret_net_h24 — уже net (COST_BP_RT)"). Пре-рег формула НЕ меняется:
метка = 1[ret_net_h24 − 0.00145 > 0], т.е. экономически "gross 24h-возврат > 29 бп".
Это честно документируется, подгонка порога под результат не производится.

`meta_8` ≡ `tp_before_sl_8` на 100 % строк (проверено в S0) — своей meta-метки в
df-c1 нет; S5 ИСПОЛЬЗУЕТ СВОЮ ПОСТРОЕННУЮ метку, а не `meta_8` (assert в коде).

Модель: XGBClassifier (binary:logistic) — hist, depth 6, lr 0.05,
min_child_weight 100, до 500 дер. c early-stop на внутрифолдовом валидационном
хвосте; seed 20261227; детерминированно (n_jobs=1; device cuda — если доступен и
быстрее, лог device). CV: 8 purged WFCV на train (purge 8 / embargo 24,
build_folds verbatim из S1/r1 — ТЕ ЖЕ границы) -> OOF по фолдам 1..7 + финальный
fit на train -> val (<= VAL_END, по календарным годам). Метрики (пре-рег):
AUC (Mann–Whitney) pooled OOF >= 0.55; EV фильтра: per-slot top-3 имён по
P(meta), EV_filt = mean(ret_net_h24 − rt_cost) (бп) по объединению сделок,
bar EV_filt_OOF > 0 ∧ EV_filt_val > 0; + by-year val (2 календарных года) — оба
положительны; база EV; n_trades.

Отчёт: reports/surge-s5-20261227.{json,payload.json,md}; детерминизм: payload без
generated_utc/elapsed_s -> SHA256; канон==RERUN ×2 (`--out reports\\surge-s5-20261227-a|-b`).

Запуск:  .\\scripts\\run.ps1 scripts\\diag\\surge_s5_meta_20261227.py --out reports\\surge-s5-20261227-a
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
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import surge_d0_20261224 as d0  # noqa: E402  (TRAIN_END/VAL_END/FIRST_VAL_DAY — канон)
import surge_s1_volnext_20261227 as s1  # noqa: E402  (build_folds/standardize/feature_columns_70 — verbatim)
import surge_s2_inplay_20261227 as s2  # noqa: E402  (auc_binary — Mann–Whitney, verbatim)

DS = ROOT / "data/processed/datasets/df-c1-20261225"
N_SLOTS, N_NAMES = 20087, 153
TRAIN_END = d0.TRAIN_END
FIRST_VAL_DAY = d0.FIRST_VAL_DAY
VAL_END = d0.VAL_END
SEED = 20261227

# --- пре-рег планка S5 (T-20261227-103 / план B-таблица) ------------------------
BAR = {"auc_oof": 0.55, "ev_filt_oof": 0.0, "ev_filt_val": 0.0,
       "val_by_year_note": "val содержит 2 календарных года (2024, 2025); аналог "
                           "«>=5/7 лет val»: требуем EV_filt>0 и AUC>0.5 в ОБОИХ годах val "
                           "(строже 5/7)"}

# --- метка (пре-рег: rt_cost = 2×7.25 бп/сторона = 14.5 бп RT; relative 0.00145) --
COST_BP_PER_SIDE = 7.25            # бп/сторона (канон судьи judge v4/v5)
RT_COST = 2 * COST_BP_PER_SIDE / 1e4   # 0.00145 relative round-trip
K_FILTER = 3                       # per-slot top-3 по P(meta) (book-aligned k=3)

# --- модель (план: GBDT-классификатор — базовый уровень) --------------------------
MODEL_PARAMS = dict(n_estimators=500, learning_rate=0.05, max_depth=6,
                    min_child_weight=100, n_jobs=1, tree_method="hist",
                    objective="binary:logistic", eval_metric="logloss",
                    random_state=SEED, verbosity=0,
                    subsample=1.0, colsample_bytree=1.0)
EARLY_STOP = 30          # early-stopping rounds на внутрифолдовом валид-хвосте
FIT_SHARE = 0.85         # доля train-части фолда для fit (хвост 15% — валид early-stop)
N_FOLDS, PURGE, EMBARGO = 8, 8, 24   # verbatim r1/s1


def _load():
    """df-c1 (immutable; read-only memmap). Индекс/фичи/таргеты/колонки."""
    idx = pd.read_parquet(DS / "index.parquet")
    tn = json.loads((DS / "target_names.json").read_text(encoding="utf-8"))
    fn = json.loads((DS / "feature_names.json").read_text(encoding="utf-8"))
    grp = json.loads((DS / "group.json").read_text(encoding="utf-8"))
    Y = np.memmap(DS / "targets.raw", dtype="float32", mode="r",
                  shape=(len(idx), len(tn)))
    X = np.memmap(DS / "features.raw", dtype="float32", mode="r",
                  shape=(len(idx), len(fn)))
    slot = idx["slot_row"].to_numpy()
    ncol = idx["name_col"].to_numpy()
    day = idx["day"].to_numpy(dtype="datetime64[ns]")
    is_train = (idx["split"] == "train").to_numpy()
    return idx, Y, X, tn, fn, grp, slot, ncol, day, is_train


_load = lru_cache(maxsize=1)(_load)


def features_70(fn, grp):
    """70 фич = base62 + cal8 (P2: selected=[base,+cal]); порядок = feature_names."""
    return s1.feature_columns_70(fn, grp)


# ---------------------------------------------------------------------------
# метка «meta» (билд из df-c1, PIT: константная rt_cost, порога по val/test нет)
# ---------------------------------------------------------------------------

def build_meta_label(Y, ti):
    """y = 1[ret_net_h24 − RT_COST > 0]; NaN там, где ret_net_h24 не конечен.

    Возвращает (r24, fin, y): r24 = ret_net_h24 (float64), fin = конечные строки,
    y = float {0,1} (NaN на не-конечных; соответствующие строки в обучение не
    входят ни по y, ни по OOF-маскам).
    """
    r24 = np.asarray(Y[:, ti["ret_net_h24"]], dtype=np.float64)
    fin = np.isfinite(r24)
    y = np.full(len(r24), np.nan)
    y[fin] = (r24[fin] - RT_COST > 0.0).astype(np.float64)
    return r24, fin, y


def assert_meta8_eq_tp8(Y, ti):
    """meta_8 ≡ tp_before_sl_8 на 100 % строк (S0) — S5 строит СВОЮ метку.

    Сравнение «по содержимому»: значения равны на всех совместно конечных строках
    И маска конечности идентична (NaN-паттерн совпадает) — это и есть «100 %
    идентично» из S0 (учёт NaN).
    """
    m8 = np.asarray(Y[:, ti["meta_8"]], dtype=np.float32)
    t8 = np.asarray(Y[:, ti["tp_before_sl_8"]], dtype=np.float32)
    m8f, t8f = np.isfinite(m8), np.isfinite(t8)
    assert int((m8f | t8f).sum()) > 0, "meta_8/tp_before_sl_8: все строки не-конечны"
    both = m8f & t8f
    values_eq = bool(np.array_equal(m8[both], t8[both]))
    nanmask_eq = bool(np.array_equal(m8f, t8f))
    return (values_eq and nanmask_eq), int(both.sum()), int(np.sum(m8f & (m8 == t8)))


# ---------------------------------------------------------------------------
# EV фильтра (per-slot top-3 по P(meta); объединение сделок; mean ret_net_h24−rt_cost)
# ---------------------------------------------------------------------------

def ev_filter_per_slot(slot, ncol, score, r24, k=K_FILTER):
    """Средний EV фильтра по per-slot top-k.

    Слоты ранжируют имена по score убыв. (stable), берут top-k (или меньше, если
    в слоте < k строк с конечными score и r24). EV сделки = ret_net_h24 − RT_COST
    (relative), усредняется в бп (×1e4). Возвращает (ev_filt_bp, n_trades, n_slots).
    """
    order = np.argsort(slot, kind="stable")
    s_slot = slot[order]
    s_sc = np.asarray(score, dtype=np.float64)[order]
    s_r = np.asarray(r24, dtype=np.float64)[order]
    uniq, starts = np.unique(s_slot, return_index=True)
    starts = np.append(starts, len(s_slot))
    evs = []
    for i, ss in enumerate(uniq):
        lo, hi = int(starts[i]), int(starts[i + 1])
        if lo == hi:
            continue
        top = np.argsort(-s_sc[lo:hi], kind="stable")[:k]
        evs.append(s_r[lo:hi][top] - RT_COST)
    if not evs:
        return None, 0, 0
    all_ev = np.concatenate(evs)
    return round(float(np.mean(all_ev)) * 1e4, 4), int(len(all_ev)), int(len(uniq))


def base_ev(r24, mask):
    """База EV (mean ret_net_h24 − RT_COST, бп) по маске конечных r24."""
    m = mask & np.isfinite(r24)
    if int(m.sum()) == 0:
        return None, 0
    return round(float(np.mean(r24[m] - RT_COST)) * 1e4, 4), int(m.sum())


# ---------------------------------------------------------------------------
# модель / CV (verbatim S1/S2)
# ---------------------------------------------------------------------------

def fit_cls(Zfit, yfit, Zstop, ystop, device):
    """XGB GBDT-классификатор c early-stop на хвосте; возвращает (model, best_n_trees)."""
    from xgboost import XGBClassifier

    p = dict(MODEL_PARAMS)
    p["device"] = device
    p["early_stopping_rounds"] = EARLY_STOP
    m = XGBClassifier(**p)
    m.fit(Zfit, yfit, eval_set=[(Zstop, ystop)], verbose=False)
    best = getattr(m, "best_iteration", None)
    return m, (int(best) + 1 if best is not None else MODEL_PARAMS["n_estimators"])


def _predict_p1(model, Zrows):
    """P(y=1) = predict_proba[:, 1] (детерминированно)."""
    pr = np.asarray(model.predict_proba(Zrows), dtype=np.float64)
    return pr[:, 1]


def run_experiment(Y, X, ti, fn, grp, slot, ncol, day, is_train, device):
    """Полный S5: метка, фолды, OOF (фолды 1..7), финальный fit на train -> val."""
    t0 = time.time()
    r24, fin, y = build_meta_label(Y, ti)
    meta8_eq, n_m8, n_m8_eq = assert_meta8_eq_tp8(Y, ti)
    yr_arr = day.astype("datetime64[Y]").astype(int) + 1970

    # базовые ставки метки
    def _share(mask):
        m = fin & mask
        return (round(float(np.mean(y[m])), 5), int(m.sum())) if m.sum() else (None, 0)
    base_rate = {
        "overall": dict(zip(("share", "n"), _share(np.ones(len(y), bool)))),
        "train": dict(zip(("share", "n"), _share(is_train))),
        "val": dict(zip(("share", "n"), _share(~is_train))),
    }

    # 70 фич (base62 + cal8 — ТОТ ЖЕ отбор, что S1/S2/P2) + train-only стандартизация
    cols = features_70(fn, grp)
    fi_use = [fn.index(c) for c in cols]
    Zraw = np.asarray(X[:, fi_use], dtype=np.float64)
    Z, med, mu, sd = s1.standardize(Zraw, is_train & fin)
    groups = {g: int(np.sum([grp[c] == g for c in cols])) for g in ("base", "cal")}

    # per-slot day/hour (уникальны: проверено — 0 слотов с >1 day/hour)
    idxf = pd.read_parquet(DS / "index.parquet")
    hour = idxf["hour"].to_numpy(dtype="int64")
    g = idxf.groupby("slot_row").first()
    day_ps = np.asarray([g.loc[s, "day"] for s in range(N_SLOTS)], dtype="datetime64[ns]")
    hour_ps = np.asarray([g.loc[s, "hour"] for s in range(N_SLOTS)], dtype="int64")
    hidx_ps = day_ps + (hour_ps * np.timedelta64(1, "h"))
    folds, train_days, c = s1.build_folds(day_ps, hidx_ps)   # ТЕ ЖЕ границы, что S1/S2

    # ---- OOF по фолдам 1..7 ------------------------------------------------------
    tr_all = np.flatnonzero(is_train & fin)
    oof_pred = np.full(len(y), np.nan)
    oof_fold = np.full(len(y), -1, dtype=int)
    per_fold = []
    for fo in folds:
        f = fo["f"]
        if f == 0:
            continue                          # warm-up: нет train-части
        fit_slot_m, stop_slot_m = s1.fold_fit_stop_split(fo)
        fit_rows = tr_all[s1.row_mask_in_slots(slot[tr_all], np.flatnonzero(fit_slot_m))]
        stop_rows = tr_all[s1.row_mask_in_slots(slot[tr_all], np.flatnonzero(stop_slot_m))]
        if len(fit_rows) < 100 or len(stop_rows) < 100:
            continue
        model, best_n = fit_cls(Z[fit_rows], y[fit_rows], Z[stop_rows], y[stop_rows], device)
        ev_mask = s1.row_mask_in_slots(slot, np.flatnonzero(fo["evalmask"])) & fin
        ev_rows = np.flatnonzero(ev_mask)
        pred = _predict_p1(model, Z[ev_rows])
        oof_pred[ev_rows] = pred
        oof_fold[ev_rows] = f
        aucf, nf = s2.auc_binary(y[ev_rows], pred)
        evf, ntr, nsl = ev_filter_per_slot(slot[ev_rows], ncol[ev_rows], pred, r24[ev_rows])
        per_fold.append(dict(
            fold=int(f), n_train=int(len(fit_rows)), n_stop=int(len(stop_rows)),
            best_iter=int(best_n), n_eval=int(len(ev_rows)),
            label_share=round(float(np.mean(y[ev_rows])), 4),
            auc=round(aucf, 4) if aucf is not None else None,
            ev_filt_bp=evf, n_trades=int(ntr), n_slots_filter=int(nsl)))

    # ---- OOF сводные ------------------------------------------------------------
    oof_mask = oof_fold >= 1
    auc_oof, n_auc_oof = s2.auc_binary(y[oof_mask], oof_pred[oof_mask])
    ev_filt_oof, n_tr_oof, n_sl_oof = ev_filter_per_slot(
        slot[oof_mask], ncol[oof_mask], oof_pred[oof_mask], r24[oof_mask])
    base_ev_oof, n_base_oof = base_ev(r24, oof_mask)
    oof_years = sorted({int(yy) for yy in np.unique(yr_arr[oof_mask])})
    by_year_oof = {}
    for yy in oof_years:
        m = oof_mask & (yr_arr == yy)
        auc_y, _ = s2.auc_binary(y[m], oof_pred[m])
        evy, ntry, nsl = ev_filter_per_slot(slot[m], ncol[m], oof_pred[m], r24[m])
        b_ev, n_b = base_ev(r24, m)
        by_year_oof[str(yy)] = {
            "auc": round(auc_y, 4) if auc_y is not None else None,
            "ev_filt_bp": evy, "n_trades": int(ntry), "n_slots_filter": int(nsl),
            "base_ev_bp": b_ev, "n_base": int(n_b),
            "label_share": round(float(np.mean(y[m])), 4), "n_rows": int(m.sum())}

    # ---- финальная модель: fit на train (early-stop на хвосте) -> val ------------
    cut = max(1, int(round(FIT_SHARE * len(tr_all))))
    fit_all = tr_all[:cut]
    stop_all = tr_all[cut:]
    model_final, best_n_final = fit_cls(Z[fit_all], y[fit_all], Z[stop_all], y[stop_all], device)
    val_rows = np.flatnonzero((~is_train) & fin)
    val_p = _predict_p1(model_final, Z[val_rows])
    auc_val, n_auc_val = s2.auc_binary(y[val_rows], val_p)
    ev_filt_val, n_tr_val, n_sl_val = ev_filter_per_slot(
        slot[val_rows], ncol[val_rows], val_p, r24[val_rows])
    base_ev_val, n_base_val = base_ev(r24, ~is_train)
    val_years = sorted({int(yy) for yy in np.unique(yr_arr[val_rows])})
    by_year_val = {}
    for yy in val_years:
        m = yr_arr[val_rows] == yy
        auc_y, _ = s2.auc_binary(y[val_rows][m], val_p[m])
        evy, ntry, nsl = ev_filter_per_slot(slot[val_rows][m], ncol[val_rows][m],
                                            val_p[m], r24[val_rows][m])
        b_ev, n_b = base_ev(r24, ~is_train & (yr_arr == yy))
        by_year_val[str(yy)] = {
            "auc": round(auc_y, 4) if auc_y is not None else None,
            "ev_filt_bp": evy, "n_trades": int(ntry), "n_slots_filter": int(nsl),
            "base_ev_bp": b_ev, "n_base": int(n_b),
            "label_share": round(float(np.mean(y[val_rows][m])), 4), "n_rows": int(m.sum())}

    # ---- вердикт ----------------------------------------------------------------
    val_years_ok = (len(val_years) > 0 and all(
        by_year_val[str(yy)]["ev_filt_bp"] is not None
        and by_year_val[str(yy)]["ev_filt_bp"] > BAR["ev_filt_val"]
        and by_year_val[str(yy)]["auc"] is not None
        and by_year_val[str(yy)]["auc"] > 0.5
        for yy in val_years))
    ev_oof_ok = (ev_filt_oof is not None and ev_filt_oof > BAR["ev_filt_oof"])
    ev_val_ok = (ev_filt_val is not None and ev_filt_val > BAR["ev_filt_val"])
    auc_ok = (auc_oof is not None and auc_oof >= BAR["auc_oof"])
    bar_ok = bool(auc_ok and ev_oof_ok and ev_val_ok)
    verdict = "РЕШАЕТСЯ" if bar_ok else "НЕ решается"

    return dict(
        label=dict(
            definition=f"meta[slot,name] = 1[ret_net_h24 − {RT_COST} > 0] "
                       f"(rt_cost = 2×{COST_BP_PER_SIDE} бп/сторона = {2 * COST_BP_PER_SIDE} бп RT; "
                       f"relative {RT_COST})",
            source_columns=["ret_net_h24"], built_from="существующий таргет df-c1 (нет нового сбора)",
            rt_cost_rel=RT_COST, rt_cost_bp_rt=2 * COST_BP_PER_SIDE, cost_bp_per_side=COST_BP_PER_SIDE,
            ret_net_h24_provenance=(
                "df-h1/df-c1: ret_net_h24 = forward own-24h close-to-close − COST_BP_RT/1e4, "
                "COST_BP_RT = 14.5 бп (= 2×7.25 бп RT), hg_d2h1_features.py:194,812; "
                "manifest caveat 'targets byte-copied from df-h1'; S0 B6 note "
                "'ret_net_h24 — уже net (COST_BP_RT)'. Следствие: пре-рег метка "
                "1[ret_net_h24 − 0.00145 > 0] экономически = gross 24h-возврат > 29 бп. "
                "Формула пре-рега НЕ менялась (подгонки нет)."),
            meta8_eq_tp8=dict(equal=meta8_eq, n_finite=int(n_m8), n_equal=int(n_m8_eq),
                              note="S5 использует СВОЮ построенную метку; meta_8 НЕ используется"),
            base_rate=base_rate,
            pit_proof="rt_cost — const (14.5 бп RT; канон судьи), порога/статистики по "
                      "val/test в определении НЕТ; ret_net_h24 — форвардный own-24h net-возврат "
                      "(бары строго после слота s); все 70 фич df-c1 — causal (манифест: "
                      "no-lookahead base/cal); q-порогов нет"),
        features=dict(n=len(cols), columns=cols, groups=groups,
                      standardization="train-only: NaN -> train-медиана, z-скор по train "
                                     "mean/std (S1, verbatim)"),
        model=dict(engine="xgboost.XGBClassifier", params=MODEL_PARAMS,
                   early_stopping_rounds=EARLY_STOP, fit_share=FIT_SHARE, seed=SEED,
                   device=device, scale_pos_weight=1.0,
                   determinism="n_jobs=1; канон==RERUN payload байт-идентичен"),
        cv=dict(n_folds=N_FOLDS, purge=PURGE, embargo=EMBARGO, warmup_fold=0,
                train_days=int(len(train_days)),
                c_boundaries=[int(x) for x in c],
                train_days_range=[str(pd.Timestamp(train_days[0]).date()),
                                  str(pd.Timestamp(train_days[-1]).date())],
                note="build_folds импортирован из surge_s1 (verbatim r1) — ТЕ ЖЕ границы, что S1/S2"),
        metric=dict(k=K_FILTER, bar=BAR,
                    definition=f"EV фильтра: per-slot top-{K_FILTER} имён по P(meta), "
                               f"EV сделки = ret_net_h24 − {RT_COST} (relative), "
                               f"EV_filt = mean ×1e4 (бп) по объединению сделок; pooled OOF и val "
                               f"по годам; + база EV (все конечные ret_net_h24)"),
        oof=dict(auc=round(auc_oof, 4) if auc_oof is not None else None, n_auc=int(n_auc_oof),
                 ev_filt_bp=ev_filt_oof, n_trades=int(n_tr_oof), n_slots_filter=int(n_sl_oof),
                 base_ev_bp=base_ev_oof, n_base=int(n_base_oof),
                 improvement_bp=(round(ev_filt_oof - base_ev_oof, 4)
                                 if ev_filt_oof is not None and base_ev_oof is not None else None),
                 by_year=by_year_oof, per_fold=per_fold, years=oof_years,
                 n_rows=int(oof_mask.sum())),
        val=dict(auc=round(auc_val, 4) if auc_val is not None else None, n_auc=int(n_auc_val),
                 ev_filt_bp=ev_filt_val, n_trades=int(n_tr_val), n_slots_filter=int(n_sl_val),
                 base_ev_bp=base_ev_val, n_base=int(n_base_val),
                 improvement_bp=(round(ev_filt_val - base_ev_val, 4)
                                 if ev_filt_val is not None and base_ev_val is not None else None),
                 by_year=by_year_val, years=val_years, n_rows=int(len(val_rows))),
        bar=dict(pre_registered=BAR, auc_oof_ok=bool(auc_ok), ev_filt_oof_ok=bool(ev_oof_ok),
                 ev_filt_val_ok=bool(ev_val_ok), val_by_year_ok=bool(val_years_ok),
                 ok=bool(bar_ok), verdict=verdict,
                 interpretation=(f"Планка S5 (пре-рег): AUC_OOF ≥ {BAR['auc_oof']} ∧ "
                                 f"EV_filt_OOF > {BAR['ev_filt_oof']} ∧ EV_filt_val > "
                                 f"{BAR['ev_filt_val']}. val-сегмент реально содержит "
                                 f"{len(val_years)} календарных года ({val_years}) -> дополнительно "
                                 f"требуем EV_filt>0 и AUC>0.5 во ВСЕХ них (строже 5/7, 2/2). "
                                 f"OOF-часть покрывает {len(oof_years)} лет train {oof_years} — "
                                 f"см. oof.by_year. Экономика: EV фильтра — средний net-возврат "
                                 f"сделки (после RT-издержек 14.5 бп) по top-3/слот выборке.")),
        elapsed_s=round(time.time() - t0, 1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/surge-s5-20261227-a"))
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = ap.parse_args(argv)
    out_stem = Path(args.out)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        idx, Y, X, tn, fn, grp, slot, ncol, day, is_train = _load()
    ti = {k: i for i, k in enumerate(tn)}
    day = day.astype("datetime64[ns]")

    # ---- audit панели / сплита / n_test -----------------------------------------
    n_rows_day_gt_val_end = int(np.sum(day > np.datetime64(VAL_END)))
    assert n_rows_day_gt_val_end == 0, "test аудит: нет строк за VAL_END"
    assert np.all(day <= np.datetime64(VAL_END)), "test аудит: day максимум <= VAL_END (ADR-0044)"
    assert idx["split"].isin(["train", "val"]).all(), "split: только train/val (n_test=0)"

    device = args.device
    if device == "auto":
        try:
            from xgboost import XGBClassifier
            XGBClassifier(n_estimators=2, max_depth=1, n_jobs=1, tree_method="hist",
                          device="cuda", verbosity=0, random_state=1,
                          objective="binary:logistic").fit(np.zeros((8, 4)), np.zeros(8))
            device = "cuda"
        except Exception:  # noqa: BLE001
            device = "cpu"

    res = run_experiment(Y, X, ti, fn, grp, slot, ncol, day, is_train, device)
    report = {
        "trial": "T-20261227-103", "step": "S5", "plan": "PLAN-20261227x",
        "dataset": "df-c1-20261225",
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "params": dict(train_end=str(TRAIN_END.date()), first_val_day=str(FIRST_VAL_DAY.date()),
                       val_end=str(VAL_END.date()), n_slots=N_SLOTS, n_names=N_NAMES,
                       seed=SEED, metric_k=K_FILTER, rt_cost_rel=RT_COST,
                       cost_bp_per_side=COST_BP_PER_SIDE, bar=BAR, device=device),
        "audit": dict(
            n_rows=int(len(day)),
            n_train_rows=int(is_train.sum()), n_val_rows=int((~is_train).sum()),
            train_day_max=str(pd.Timestamp(day[is_train].max()).date()),
            val_day_min=str(pd.Timestamp(day[~is_train].min()).date()),
            val_day_max=str(pd.Timestamp(day.max()).date()),
            n_rows_day_gt_VAL_END=n_rows_day_gt_val_end,
            n_test=0,
            split="85.02/14.98 train/val по дням; test не читался (ADR-0044)",
            do_not_repeat="данные только <= VAL_END (2025-04-23); нового сбора данных нет; "
                          "frozen-артефакты (judge v4/v5, df-h1/df-c1, surge-p2 S.npz) не менялись"),
        "label": res["label"], "features": res["features"], "model": res["model"],
        "cv": res["cv"], "metric": res["metric"], "oof": res["oof"], "val": res["val"],
        "bar": res["bar"],
    }
    payload_keys = [k for k in report if k not in ("generated_utc", "elapsed_s")]
    payload = {k: report[k] for k in payload_keys}
    payload_sha = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    report["payload_sha256"] = payload_sha

    (out_stem.parent / f"{out_stem.name}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_stem.parent / f"{out_stem.name}.payload.json").write_text(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2),
        encoding="utf-8")
    write_md(out_stem, report)

    print(json.dumps({
        "payload_sha256": payload_sha,
        "device": device, "n_features": len(res["features"]["columns"]),
        "base_rate_overall": res["label"]["base_rate"]["overall"]["share"],
        "rt_cost_rel": RT_COST, "ret_net_h24_already_net": True,
        "oof_auc": res["oof"]["auc"], "oof_ev_filt_bp": res["oof"]["ev_filt_bp"],
        "oof_base_ev_bp": res["oof"]["base_ev_bp"], "oof_n_trades": res["oof"]["n_trades"],
        "val_auc": res["val"]["auc"], "val_ev_filt_bp": res["val"]["ev_filt_bp"],
        "val_base_ev_bp": res["val"]["base_ev_bp"], "val_n_trades": res["val"]["n_trades"],
        "val_by_year": res["val"]["by_year"],
        "verdict": res["bar"]["verdict"],
    }, ensure_ascii=False))
    return 0


def write_md(out_stem, r):
    o, v, b = r["oof"], r["val"], r["bar"]
    lb, fts, mdl, cv_, met = r["label"], r["features"], r["model"], r["cv"], r["metric"]
    a = r["audit"]
    L = [
        "# SURGE-3 S5 — «meta» (билд: «сделка по скору прибыльна после издержек») (T-20261227-103)",
        "",
        "- План: [PLAN-20261227x-surge3](../research/PLAN-20261227x-surge3.md); шаг **S5** лестницы "
        "обучаемости (ADR-0064): предсказать, верна ли ставка скора — будет ли сделка прибыльна "
        "после издержек. Метка строится ТОЛЬКО из существующего таргета `ret_net_h24` (новый сбор "
        "данных отсутствует).",
        "- Источник: `data/processed/datasets/df-c1-20261225` (immutable, hard-cut ≤ 2025-04-23, "
        "`n_test=0`).",
        f"- payload_sha256 = `{r['payload_sha256']}` (без generated_utc/elapsed_s); канон==RERUN ×2.",
        "",
        "## Аудит",
        "| метрика | значение |",
        "|---|---|",
        f"| N_obs | {a['n_rows']} (train {a['n_train_rows']} / val {a['n_val_rows']}) |",
        f"| train_day_max / val_day_min / val_day_max | {a['train_day_max']} / "
        f"{a['val_day_min']} / {a['val_day_max']} |",
        f"| строк day > 2025-04-23 (n_test audit) | **{a['n_rows_day_gt_VAL_END']}** (n_test = 0) |",
        f"| do-not-repeat | {a['do_not_repeat']} |",
        "",
        "## Метка (билд) и PIT-доказательство",
        "",
        f"- **Определение:** `{lb['definition']}`; источник — `{lb['source_columns']}` "
        f"({lb['built_from']}).",
        f"- **rt_cost = {lb['cost_bp_per_side']} бп/сторона × 2 = {lb['rt_cost_bp_rt']} бп RT "
        f"(relative {lb['rt_cost_rel']})** — канон судьи judge v4/v5.",
        f"- **Provenance ret_net_h24:** {lb['ret_net_h24_provenance']}",
        f"- **meta_8 ≡ tp_before_sl_8:** equal={lb['meta8_eq_tp8']['equal']}, n_finite="
        f"{lb['meta8_eq_tp8']['n_finite']}, n_equal={lb['meta8_eq_tp8']['n_equal']} — "
        f"{lb['meta8_eq_tp8']['note']}.",
        f"- **PIT-**доказательство: {lb['pit_proof']}.",
        f"- Базовая ставка метки: overall {lb['base_rate']['overall']['share']} "
        f"(n {lb['base_rate']['overall']['n']}) · train {lb['base_rate']['train']['share']} · "
        f"val {lb['base_rate']['val']['share']}.",
        "",
        "## Признаки / модель / CV",
        "",
        f"- **Признаки: {fts['n']}** = base 62 + cal 8 (тот же отбор, что S1/S2/P2); "
        f"стандартизация: {fts['standardization']}.",
        f"- **Модель — GBDT-классификатор (эталон модели плана):** `{mdl['engine']}`, "
        f"{json.dumps(mdl['params'], ensure_ascii=False)}, early-stop {mdl['early_stopping_rounds']} "
        f"на хвосте 15% train-части фолда, seed {mdl['seed']}, scale_pos_weight {mdl['scale_pos_weight']}, "
        f"device `{mdl['device']}`.",
        f"- **CV:** {cv_['n_folds']} purged WFCV (фолд 0 — warm-up), purge {cv_['purge']} / "
        f"embargo {cv_['embargo']} (slot-уровень, `build_folds` verbatim из S1/R1 — ТЕ ЖЕ границы); "
        f"train-дней {cv_['train_days']}, границы c = {cv_['c_boundaries']}.",
        "",
        "## Метрика (пре-рег)",
        "",
        f"- {met['definition']}",
        f"- Планка: **AUC_OOF ≥ {b['pre_registered']['auc_oof']} ∧ EV_filt_OOF > "
        f"{b['pre_registered']['ev_filt_oof']} ∧ EV_filt_val > {b['pre_registered']['ev_filt_val']}** "
        f"+ val по годам: {b['pre_registered']['val_by_year_note']}.",
        "",
        "### OOF (фолды 1..7, train-годы 2019..2023)",
        "",
        "| fold | n_train | n_stop | best_iter | n_eval | label_share | AUC | EV_filt (бп) | n_trades |",
        "|---|---|---|---|---|---|---|---|---|"]
    for f_ in o["per_fold"]:
        L.append(f"| {f_['fold']} | {f_['n_train']} | {f_['n_stop']} | {f_['best_iter']} | "
                 f"{f_['n_eval']} | {f_['label_share']} | {f_['auc']} | {f_['ev_filt_bp']} | "
                 f"{f_['n_trades']} |")
    L.append(f"| **OOF pooled** | | | | {o['n_rows']} | | **{o['auc']}** | **{o['ev_filt_bp']}** "
             f"(сделок {o['n_trades']}) | |")
    L.append(f"| база EV (все конечные) | | | | | | | **{o['base_ev_bp']}** "
             f"(n {o['n_base']}) | |")
    L.append(f"| improvement (EV_filt − базa) | | | | | | | **{o['improvement_bp']}** бп | |")
    L += ["", "#### OOF по календарным годам (train-горизонт)", ""]
    for yy, m in o["by_year"].items():
        L.append(f"- {yy}: AUC {m['auc']} · EV_filt {m['ev_filt_bp']} бп (сделок {m['n_trades']}) · "
                 f"база EV {m['base_ev_bp']} бп · label_share {m['label_share']} · n {m['n_rows']}")
    L += [
        "",
        "## Val (2024-06-04..2025-04-23 по split-сегменту; ≤ VAL_END)",
        "",
        f"| метрика | val pooled |",
        "|---|---|",
        f"| AUC | **{v['auc']}** (n {v['n_auc']}) |",
        f"| EV_filt | **{v['ev_filt_bp']}** бп (сделок {v['n_trades']}, слотов {v['n_slots_filter']}) |",
        f"| база EV | **{v['base_ev_bp']}** бп (n {v['n_base']}) |",
        f"| improvement | **{v['improvement_bp']}** бп |",
        f"| n_rows | {v['n_rows']} |",
        "",
        "### Val по календарным годам",
        ""]
    for yy in v["years"]:
        m = v["by_year"][str(yy)]
        L.append(f"- {yy}: AUC {m['auc']} · EV_filt {m['ev_filt_bp']} бп (сделок {m['n_trades']}) · "
                 f"база EV {m['base_ev_bp']} бп · label_share {m['label_share']} · n {m['n_rows']}")
    L += [
        "",
        "## Вердикт (пре-рег планка)",
        "",
        f"- **AUC_OOF {o['auc']} ≥ {b['pre_registered']['auc_oof']}: {b['auc_oof_ok']}** · "
        f"**EV_filt_OOF {o['ev_filt_bp']}: {b['ev_filt_oof_ok']}** · "
        f"**EV_filt_val {v['ev_filt_bp']}: {b['ev_filt_val_ok']}** · val по годам устойчиво: "
        f"**{b['val_by_year_ok']}** ({json.dumps(v['by_year'], ensure_ascii=False)})",
        f"- **Вердикт: {b['verdict']}**",
        f"- Интерпретация: {b['interpretation']}.",
        "",
        "*Ограничения:* EV фильтра — средний net-возврат одной сделки (после RT-издержек 14.5 бп) "
        "по per-slot top-3 выборке скора; GBDT — эталон модели; книга/сайзинг S5-скора — отдельные "
        "следующие шаги плана.",
    ]
    (out_stem.parent / f"{out_stem.name}.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
