"""SURGE-3 S3/S4 — «барьеры» (существующие метки df-c1): обучаемость (ADR-0064).

T-20261227-103 (PLAN-20261227x). S3 и S4 — ступени лестницы обучаемости на СУЩЕСТВУЮЩИХ
метках df-c1 (нового сбора данных нет):
  S3: `barrier_outcome_8` (3 класса: 0=SL, 1=TP, 2=timeout; мажор 0.679, доли
      ≈ 0.248/0.074/0.679 по S0) — XGBClassifier (multi:softprob, num_class=3),
      метрика macro-AUC = среднее по классам one-vs-rest ROC-AUC на pooled OOF;
      планка «решается»: macro-AUC_OOF ≥ 0.58 (пре-рег T-20261227-103).
  S4: `tp_before_sl_8` (бинарная; база 0.074) — XGBClassifier (binary:logistic),
      метрика AUC (Mann–Whitney) pooled OOF; планка: AUC_OOF ≥ 0.58.

Общий пайплайн (один скрипт, две ступени): строки = все конечные строки df-c1
(фины обоих таргетов совпадают — проверено); 70 фич = base62 + cal8 (P1/P2 selected),
train-only стандартизация; 8 purged WFCV verbatim (build_folds из S1/r1, purge 8 /
embargo 24, фолд 0 — warm-up) -> pooled OOF по фолдам 1..7 + финальный fit на train ->
val (≤ VAL_END, по календарным годам). Оба класса моделей — GBDT, hist, depth 6,
lr 0.05, min_child_weight 100, до 500 дер. c early-stop на внутрифолдовом хвосте 15 %;
seed 20261227, n_jobs=1, детерминированно; device cuda — если доступен.

S4 — дисбаланс (база 0.074): scale_pos_weight = n_neg/n_pos по TRAIN-строкам
(PIT; единая константа для всех фолдов) — задокументировано.

val по годам: 2 календарных года {2024, 2025}; аналог «>=5/7 лет val» — требуем
AUC > 0.5 в ОБОИХ (стабильность-заметка, НЕ гейт; гейт — только планка на OOF).

Отчёт: reports/surge-s3_s4-20261227.{json,payload.json,md}; детерминизм: payload без
generated_utc/elapsed_s -> SHA256; канон==RERUN ×2 (`--out ...-a` / `...-b`).

Запуск:  .\\scripts\\run.ps1 scripts\\diag\\surge_s3_s4_barriers_20261227.py --out reports\\surge-s3_s4-20261227-a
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

# --- перечисляемые классы барьеров: 0=SL, 1=TP, 2=timeout (hg_d2h1_features) --
BAR_CLASSES = [0, 1, 2]
CLASS_NAMES = {0: "SL", 1: "TP", 2: "timeout"}

# --- пре-рег планки S3/S4 (T-20261227-103 / план B-таблица) --------------------
BAR_S3 = {"macro_auc_oof": 0.58,
          "val_by_year_note": "val содержит 2 календарных года (2024, 2025); аналог "
                              "«>=5/7 лет val»: требуем per-class AUC>0.5 во ВСЕХ них "
                              "(стабильность-заметка, НЕ гейт; гейт — macro-AUC_OOF)"
          }
BAR_S4 = {"auc_oof": 0.58,
          "val_by_year_note": "val содержит 2 календарных года (2024, 2025); аналог "
                              "«>=5/7 лет val»: требуем AUC>0.5 во ВСЕХ них "
                              "(стабильность-заметка, НЕ гейт; гейт — AUC_OOF)"
          }

# --- модель (план: GBDT-классификаторы — базовый уровень, один семейство) -------
MODEL_PARAMS_COMMON = dict(n_estimators=500, learning_rate=0.05, max_depth=6,
                           min_child_weight=100, n_jobs=1, tree_method="hist",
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


# ---------------------------------------------------------------------------
# метрики: one-vs-rest AUC (S3) / макро-AUC / AUC (S4)
# ---------------------------------------------------------------------------

def one_vs_rest_auc(y, prob, cls):
    """ROC-AUC one-vs-rest для класса cls: (auc, n_pos, n_neg) | (None,...)."""
    ybin = (np.asarray(y, dtype=np.float64) == cls).astype(np.float64)
    auc, _ = s2.auc_binary(ybin, np.asarray(prob, dtype=np.float64))
    n_pos = int(np.sum(ybin == 1.0))
    n_neg = int(np.sum(ybin == 0.0))
    return (float(auc) if auc is not None else None), n_pos, n_neg


def macro_auc(y, P, classes=BAR_CLASSES):
    """Макро-AUC = среднее one-vs-rest AUC по классам (pooled; классы с 1+ pos/neg).

    Если класс отсутствует (0 pos ИЛИ 0 neg) — его вклад исключается; макро = None,
    если ни одного класса не оценено (в pooled OOF/val все 3 класса присутствуют).
    Возвращает (macro, per_class) с per_class['<cls>'] = {auc, n_pos, n_neg}.
    """
    per_class = {}
    total, count = 0.0, 0
    for cls in classes:
        auc, n_pos, n_neg = one_vs_rest_auc(y, P[:, cls], cls)
        per_class[str(cls)] = {
            "auc": round(auc, 4) if auc is not None else None,
            "n_pos": int(n_pos), "n_neg": int(n_neg)}
        if auc is not None and n_pos > 0 and n_neg > 0:
            total += auc
            count += 1
    return (round(total / count, 4) if count else None), per_class  # noqa: E501


def _year_of(dayx):
    return dayx.astype("datetime64[Y]").astype(int) + 1970


# ---------------------------------------------------------------------------
# модель / CV (verbatim S1/S2: build_folds, fold_fit_stop_split, row_mask_in_slots)
# ---------------------------------------------------------------------------

def fit_multiclass(Zfit, yfit, Zstop, ystop, device):
    """XGBClassifier (multi:softprob, num_class=3) c early-stop; (model, best_n)."""
    from xgboost import XGBClassifier

    p = dict(MODEL_PARAMS_COMMON)
    p["objective"] = "multi:softprob"
    p["num_class"] = len(BAR_CLASSES)
    p["eval_metric"] = "mlogloss"
    p["device"] = device
    p["early_stopping_rounds"] = EARLY_STOP
    m = XGBClassifier(**p)
    m.fit(Zfit, yfit, eval_set=[(Zstop, ystop)], verbose=False)
    best = getattr(m, "best_iteration", None)
    return m, (int(best) + 1 if best is not None else MODEL_PARAMS_COMMON["n_estimators"])


def fit_binary(Zfit, yfit, Zstop, ystop, device, spw):
    """XGBClassifier (binary:logistic, scale_pos_weight=spw) c early-stop."""
    from xgboost import XGBClassifier

    p = dict(MODEL_PARAMS_COMMON)
    p["objective"] = "binary:logistic"
    p["eval_metric"] = "logloss"
    p["scale_pos_weight"] = float(spw)
    p["device"] = device
    p["early_stopping_rounds"] = EARLY_STOP
    m = XGBClassifier(**p)
    m.fit(Zfit, yfit, eval_set=[(Zstop, ystop)], verbose=False)
    best = getattr(m, "best_iteration", None)
    return m, (int(best) + 1 if best is not None else MODEL_PARAMS_COMMON["n_estimators"])


def _predict_p3(model, Zrows, n_cls):
    """predict_proba -> (n_rows, n_cls) float64; классы сортируются по значению."""
    pr = np.asarray(model.predict_proba(Zrows), dtype=np.float64)
    out = np.empty((pr.shape[0], n_cls), dtype=np.float64)
    for j, c in enumerate(model.classes_):
        out[:, int(c)] = pr[:, j]
    return out


def _predict_p1(model, Zrows):
    pr = np.asarray(model.predict_proba(Zrows), dtype=np.float64)
    return pr[:, 1]


# ---------------------------------------------------------------------------
# эксперимент: S3 + S4 в одном проходе (общие фолды/фичи/стандартизация)
# ---------------------------------------------------------------------------

def run_experiment(Y, X, ti, fn, grp, slot, ncol, day, is_train, device):
    """Полный S3/S4: данные, фолды, OOF (фолды 1..7), финальный fit -> val."""
    t0 = time.time()

    # --- таргеты (существующие метки df-c1; без построения) --------------------
    y3 = np.asarray(Y[:, ti["barrier_outcome_8"]], dtype=np.float64)
    y4 = np.asarray(Y[:, ti["tp_before_sl_8"]], dtype=np.float64)
    fin3 = np.isfinite(y3)
    fin4 = np.isfinite(y4)
    assert np.array_equal(fin3, fin4), "S3/S4: фины таргетов должны совпадать (проверено продюром)"
    fin = fin3

    # --- классы barrier_outcome_8: ровно {0,1,2} -------------------------------
    uniq = np.unique(y3[fin])
    assert set(float(v) for v in uniq) == {float(c) for c in BAR_CLASSES}, uniq
    class_shares = {str(int(c)): round(float(np.mean(y3[fin] == float(c))), 5)
                    for c in BAR_CLASSES}
    s0_ref = {"sl": 0.2475, "tp": 0.0741, "timeout": 0.6785}   # S0 (T-20261227-103)

    def _share_target(mask):
        m = fin & mask
        n = int(m.sum())
        return (round(float(np.mean(y4[m])), 5), n) if n else (None, 0)

    base_rate = {
        "overall": dict(zip(("share", "n"), _share_target(np.ones(len(y4), bool)))),
        "train": dict(zip(("share", "n"), _share_target(is_train))),
        "val": dict(zip(("share", "n"), _share_target(~is_train))),
    }
    # S4: scale_pos_weight из TRAIN-строк (PIT; единая константа для всех фолдов)
    n_pos = int((y4[fin & is_train] == 1.0).sum())
    n_neg = int((y4[fin & is_train] == 0.0).sum())
    spw = n_neg / n_pos

    # --- 70 фич (base62 + cal8) + train-only стандартизация (общая для S3/S4) ---
    cols = s1.feature_columns_70(fn, grp)
    fi_use = [fn.index(c) for c in cols]
    Zraw = np.asarray(X[:, fi_use], dtype=np.float64)
    Z, med, mu, sd = s1.standardize(Zraw, is_train & fin)
    groups = {g: int(np.sum([grp[c] == g for c in cols])) for g in ("base", "cal")}

    # --- per-slot day/hour (уникальны: 0 слотов с >1 day/hour) ------------------
    idxf = pd.read_parquet(DS / "index.parquet")
    hour = idxf["hour"].to_numpy(dtype="int64")
    g = idxf.groupby("slot_row").first()
    day_ps = np.asarray([g.loc[s, "day"] for s in range(N_SLOTS)], dtype="datetime64[ns]")
    hour_ps = np.asarray([g.loc[s, "hour"] for s in range(N_SLOTS)], dtype="int64")
    hidx_ps = day_ps + (hour_ps * np.timedelta64(1, "h"))
    folds, train_days, c = s1.build_folds(day_ps, hidx_ps)   # ТЕ ЖЕ границы, что S1/S2/S5

    # --- общая структура OOF для обеих ступеней ---------------------------------
    y3i = y3.astype(np.int64)         # метки barrier (0/1/2)
    tr_all = np.flatnonzero(is_train & fin)
    oof_p3 = np.full((len(y3), len(BAR_CLASSES)), np.nan)
    oof_p4 = np.full(len(y4), np.nan)
    oof_fold = np.full(len(y3), -1, dtype=int)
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
        m3, best3 = fit_multiclass(Z[fit_rows], y3i[fit_rows],
                                   Z[stop_rows], y3i[stop_rows], device)
        m4, best4 = fit_binary(Z[fit_rows], y4[fit_rows],
                               Z[stop_rows], y4[stop_rows], device, spw)
        ev_mask = s1.row_mask_in_slots(slot, np.flatnonzero(fo["evalmask"])) & fin
        ev_rows = np.flatnonzero(ev_mask)
        oof_p3[ev_rows] = _predict_p3(m3, Z[ev_rows], len(BAR_CLASSES))
        oof_p4[ev_rows] = _predict_p1(m4, Z[ev_rows])
        oof_fold[ev_rows] = f
        auc4f, n4f = s2.auc_binary(y4[ev_rows], oof_p4[ev_rows])
        cls_sh = {str(c): round(float(np.mean(y3i[ev_rows] == c)), 4) for c in BAR_CLASSES}
        per_fold.append(dict(
            fold=int(f), n_train=int(len(fit_rows)), n_stop=int(len(stop_rows)),
            best_iter_s3=int(best3), best_iter_s4=int(best4), n_eval=int(len(ev_rows)),
            barrier_shares=cls_sh, s4_label_share=round(float(np.mean(y4[ev_rows])), 4),
            s4_auc=round(auc4f, 4) if auc4f is not None else None))

    # ---- OOF pooled (S3) --------------------------------------------------------
    oof_mask = oof_fold >= 1
    macro_oof3, per_class_oof3 = macro_auc(y3[oof_mask], oof_p3[oof_mask])
    auc_oof4, n_auc_oof4 = s2.auc_binary(y4[oof_mask], oof_p4[oof_mask])
    yr_arr = _year_of(day)
    oof_years = sorted({int(y) for y in np.unique(yr_arr[oof_mask])})
    by_year_oof = {}
    for yy in oof_years:
        m = oof_mask & (yr_arr == yy)
        macro3y, pc3y = macro_auc(y3[m], oof_p3[m])
        auc4y, _ = s2.auc_binary(y4[m], oof_p4[m])
        by_year_oof[str(yy)] = {
            "s3_macro_auc": round(macro3y, 4) if macro3y is not None else None,
            "s3_per_class": pc3y,
            "s4_auc": round(auc4y, 4) if auc4y is not None else None,
            "s4_label_share": round(float(np.mean(y4[m])), 4), "n_rows": int(m.sum())}

    # ---- финальный fit на train -> val (S3 и S4) --------------------------------
    cut = max(1, int(round(FIT_SHARE * len(tr_all))))
    fit_all = tr_all[:cut]
    stop_all = tr_all[cut:]
    m3_final, best3_final = fit_multiclass(Z[fit_all], y3i[fit_all],
                                           Z[stop_all], y3i[stop_all], device)
    m4_final, best4_final = fit_binary(Z[fit_all], y4[fit_all],
                                       Z[stop_all], y4[stop_all], device, spw)
    val_rows = np.flatnonzero((~is_train) & fin)
    val_p3 = _predict_p3(m3_final, Z[val_rows], len(BAR_CLASSES))
    val_p4 = _predict_p1(m4_final, Z[val_rows])
    macro_val3, per_class_val3 = macro_auc(y3[val_rows], val_p3)
    auc_val4, n_auc_val4 = s2.auc_binary(y4[val_rows], val_p4)
    val_years = sorted({int(y) for y in np.unique(yr_arr[val_rows])})
    by_year_val = {}
    for yy in val_years:
        m = yr_arr[val_rows] == yy
        macro3y, pc3y = macro_auc(y3[val_rows][m], val_p3[m])
        auc4y, _ = s2.auc_binary(y4[val_rows][m], val_p4[m])
        by_year_val[str(yy)] = {
            "s3_macro_auc": round(macro3y, 4) if macro3y is not None else None,
            "s3_per_class": pc3y,
            "s4_auc": round(auc4y, 4) if auc4y is not None else None,
            "s4_label_share": round(float(np.mean(y4[val_rows][m])), 4),
            "n_rows": int(m.sum())}

    # ---- вердикты (независимые) --------------------------------------------------
    s3_bar_ok = macro_oof3 is not None and macro_oof3 >= BAR_S3["macro_auc_oof"]
    s4_bar_ok = auc_oof4 is not None and auc_oof4 >= BAR_S4["auc_oof"]
    s3_val_ok = len(val_years) > 0 and all(
        by_year_val[str(yy)]["s3_macro_auc"] is not None
        and by_year_val[str(yy)]["s3_macro_auc"] > 0.5 for yy in val_years)
    s4_val_ok = len(val_years) > 0 and all(
        by_year_val[str(yy)]["s4_auc"] is not None
        and by_year_val[str(yy)]["s4_auc"] > 0.5 for yy in val_years)

    return dict(
        data=dict(
            barrier8=dict(
                classes=CLASS_NAMES, mapping={str(c): CLASS_NAMES[c] for c in BAR_CLASSES},
                shares_overall=class_shares, s0_reference=s0_ref,
                n_finite=int(fin.sum()),
                n_train=int((fin & is_train).sum()), n_val=int((fin & ~is_train).sum())),
            tp8=dict(base_rate=base_rate, s0_reference_share=0.0741, spw=float(spw),
                     n_pos_train=int(n_pos), n_neg_train=int(n_neg))),
        features=dict(n=len(cols), columns=cols, groups=groups,
                      standardization="train-only: NaN -> train-медиана, z-скор по train "
                                     "mean/std (S1, verbatim)"),
        model=dict(
            s3=dict(engine="xgboost.XGBClassifier", params=dict(
                MODEL_PARAMS_COMMON, objective="multi:softprob",
                num_class=len(BAR_CLASSES), eval_metric="mlogloss"),
                early_stopping_rounds=EARLY_STOP, fit_share=FIT_SHARE, seed=SEED,
                device=device,
                determinism="n_jobs=1; канон==RERUN payload байт-идентичен"),
            s4=dict(engine="xgboost.XGBClassifier", params=dict(
                MODEL_PARAMS_COMMON, objective="binary:logistic",
                eval_metric="logloss", scale_pos_weight=round(float(spw), 4)),
                early_stopping_rounds=EARLY_STOP, fit_share=FIT_SHARE, seed=SEED,
                device=device, scale_pos_weight=round(float(spw), 4),
                scale_pos_weight_note="n_neg/n_pos по TRAIN-строкам (PIT, единая константа)",
                determinism="n_jobs=1; канон==RERUN payload байт-идентичен")),
        cv=dict(n_folds=N_FOLDS, purge=PURGE, embargo=EMBARGO, warmup_fold=0,
                train_days=int(len(train_days)),
                c_boundaries=[int(x) for x in c],
                train_days_range=[str(pd.Timestamp(train_days[0]).date()),
                                  str(pd.Timestamp(train_days[-1]).date())],
                note="build_folds импортирован из surge_s1 (verbatim r1) — ТЕ ЖЕ границы, "
                     "что S1/S2/S5"),
        s3=dict(
            label=dict(target="barrier_outcome_8", classes=CLASS_NAMES,
                       source="существующая метка df-c1 (нового сбора данных нет)",
                       pit_proof="таргет hg_d2h1_features triple-barrier (фьючерсный горизонт "
                                 "8ч после слота; PIT); все 70 фич df-c1 — causal (манифест: "
                                 "no-lookahead base/cal)"),
            metric=dict(definition="macro-AUC = среднее one-vs-rest ROC-AUC по 3 классам "
                                   "({0,1,2}) на pooled OOF; per-class AUC тоже отчётом",
                        bar=BAR_S3),
            oof=dict(macro_auc=round(macro_oof3, 4) if macro_oof3 is not None else None,
                     per_class=per_class_oof3, n_rows=int(oof_mask.sum()),
                     by_year=by_year_oof, years=oof_years, per_fold=per_fold,
                     random_baseline=0.5),
            val=dict(macro_auc=round(macro_val3, 4) if macro_val3 is not None else None,
                     per_class=per_class_val3, years=val_years,
                     n_rows=int(len(val_rows)), by_year=by_year_val),
            bar=dict(pre_registered=BAR_S3,
                     macro_auc_oof_ok=bool(s3_bar_ok), val_by_year_ok=bool(s3_val_ok),
                     ok=bool(s3_bar_ok),
                     verdict=("РЕШАЕТСЯ" if s3_bar_ok else "НЕ решается"),
                     interpretation=(f"Планка S3 (пре-рег): macro-AUC_OOF ≥ "
                                     f"{BAR_S3['macro_auc_oof']} (мажор 0.679; классы "
                                     f"0.248/0.074/0.679). val-сегмент реально содержит "
                                     f"{len(val_years)} календарных года ({val_years}) -> "
                                     f"стабильность-заметка (НЕ гейт): macro-AUC>0.5 во всех; "
                                     f"OOF-часть покрывает {len(oof_years)} лет train "
                                     f"{oof_years}. Гейт — только macro-AUC_OOF."))),
        s4=dict(
            label=dict(target="tp_before_sl_8", base_rate=base_rate,
                       source="существующая метка df-c1 (нового сбора данных нет)",
                       pit_proof="таргет hg_d2h1_features (TP раньше SL, горизонт 8ч; PIT); "
                                 "все 70 фич df-c1 — causal (манифест)"),
            metric=dict(definition="AUC (Mann–Whitney) P(TP раньше SL) на pooled OOF",
                        bar=BAR_S4),
            oof=dict(auc=round(auc_oof4, 4) if auc_oof4 is not None else None,
                     n=int(n_auc_oof4), by_year=by_year_oof, years=oof_years,
                     n_rows=int(oof_mask.sum()), random_baseline=0.5),
            val=dict(auc=round(auc_val4, 4) if auc_val4 is not None else None,
                     n=int(n_auc_val4), years=val_years, n_rows=int(len(val_rows)),
                     by_year=by_year_val),
            bar=dict(pre_registered=BAR_S4,
                     auc_oof_ok=bool(s4_bar_ok), val_by_year_ok=bool(s4_val_ok),
                     ok=bool(s4_bar_ok),
                     verdict=("РЕШАЕТСЯ" if s4_bar_ok else "НЕ решается"),
                     interpretation=(f"Планка S4 (пре-рег): AUC_OOF ≥ {BAR_S4['auc_oof']} "
                                     f"(база 0.074; scale_pos_weight=spw). val-сегмент "
                                     f"содержит {len(val_years)} календарных года "
                                     f"({val_years}) -> стабильность-заметка (НЕ гейт): "
                                     f"AUC>0.5 во всех; OOF-часть покрывает {len(oof_years)} "
                                     f"лет train {oof_years}. Гейт — только AUC_OOF."))),
        elapsed_s=round(time.time() - t0, 1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/surge-s3_s4-20261227-a"))
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = ap.parse_args(argv)
    out_stem = Path(args.out)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        idx, Y, X, tn, fn, grp, slot, ncol, day, is_train = _load()
    ti = {k: i for i, k in enumerate(tn)}
    day = day.astype("datetime64[ns]")

    # ---- audit панели / сплита / n_test ------------------------------------------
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
        "trial": "T-20261227-103", "step": "S3/S4", "plan": "PLAN-20261227x",
        "dataset": "df-c1-20261225",
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "params": dict(train_end=str(TRAIN_END.date()), first_val_day=str(FIRST_VAL_DAY.date()),
                       val_end=str(VAL_END.date()), n_slots=N_SLOTS, n_names=N_NAMES,
                       seed=SEED, bar_s3=BAR_S3, bar_s4=BAR_S4, device=device),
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
        "data": res["data"], "features": res["features"], "model": res["model"],
        "cv": res["cv"], "s3": res["s3"], "s4": res["s4"],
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
        "spw": res["data"]["tp8"]["spw"],
        "s3_oof_macro_auc": res["s3"]["oof"]["macro_auc"],
        "s3_oof_per_class": res["s3"]["oof"]["per_class"],
        "s3_val_by_year": res["s3"]["val"]["by_year"],
        "s3_verdict": res["s3"]["bar"]["verdict"],
        "s4_oof_auc": res["s4"]["oof"]["auc"],
        "s4_val_by_year": res["s4"]["val"]["by_year"],
        "s4_verdict": res["s4"]["bar"]["verdict"],
    }, ensure_ascii=False))
    return 0


def _md_audit(a):
    return [f"| N_obs | {a['n_rows']} (train {a['n_train_rows']} / val {a['n_val_rows']}) |",
            f"| train_day_max / val_day_min / val_day_max | {a['train_day_max']} / "
            f"{a['val_day_min']} / {a['val_day_max']} |",
            f"| строк day > 2025-04-23 (n_test audit) | **{a['n_rows_day_gt_VAL_END']}** "
            f"(n_test = 0) |",
            f"| do-not-repeat | {a['do_not_repeat']} |"]


def write_md(out_stem, r):
    a, d, fts, cv_ = r["audit"], r["data"], r["features"], r["cv"]
    md_ = r["model"], r["s3"], r["s4"]
    L = [
        "# SURGE-3 S3/S4 — «барьеры» (barrier_outcome_8 / tp_before_sl_8) (T-20261227-103)",
        "",
        "- План: [PLAN-20261227x-surge3](../research/PLAN-20261227x-surge3.md); ступени "
        "лестницы обучаемости (ADR-0064) на **существующих** метках df-c1 — новый сбор данных "
        "отсутствует. Один общий пайплайн, две независимые ступени и две независимые планки.",
        f"- Источник: `data/processed/datasets/df-c1-20261225` (immutable, hard-cut ≤ 2025-04-23, "
        f"`n_test=0`).",
        f"- payload_sha256 = `{r['payload_sha256']}` (без generated_utc/elapsed_s); канон==RERUN ×2.",
        "",
        "## Аудит",
        "| метрика | значение |",
        "|---|---|",
        *_md_audit(a),
        "",
        "## Данные (существующие метки df-c1)",
        "",
        f"- **barrier_outcome_8:** классы {d['barrier8']['classes']}; mapping "
        f"{json.dumps(d['barrier8']['mapping'], ensure_ascii=False)}; доли overall "
        f"{json.dumps(d['barrier8']['shares_overall'], ensure_ascii=False)} "
        f"(S0-справка {json.dumps(d['barrier8']['s0_reference'], ensure_ascii=False)}). "
        f"finite n = {d['barrier8']['n_finite']} (train {d['barrier8']['n_train']} / "
        f"val {d['barrier8']['n_val']}).",
        f"- **tp_before_sl_8:** база overall {d['tp8']['base_rate']['overall']['share']} · "
        f"train {d['tp8']['base_rate']['train']['share']} · val {d['tp8']['base_rate']['val']['share']}"
        f" (S0 0.0741). scale_pos_weight (S4) = {d['tp8']['spw']} = n_neg/n_pos по train "
        f"({d['tp8']['n_neg_train']}/{d['tp8']['n_pos_train']}, PIT).",
        "",
        "## Признаки / модели / CV (общий пайплайн)",
        "",
        f"- **Признаки: {fts['n']}** = base 62 + cal 8 (тот же отбор, что S1/S2/P2); "
        f"стандартизация: {fts['standardization']}.",
        f"- **CV:** {cv_['n_folds']} purged WFCV (фолд 0 — warm-up), purge {cv_['purge']} / "
        f"embargo {cv_['embargo']} (slot-уровень, `build_folds` verbatim из S1/R1 — ТЕ ЖЕ "
        f"границы); train-дней {cv_['train_days']}, границы c = {cv_['c_boundaries']}.",
        "",
    ]
    m3, s3, s4 = md_
    L += [
        "## S3 — `barrier_outcome_8` (3 класса; macro-AUC)",
        "",
        f"- **Модель:** `{m3['s3']['engine']}`, "
        f"{json.dumps(m3['s3']['params'], ensure_ascii=False)}, early-stop "
        f"{m3['s3']['early_stopping_rounds']} на хвосте 15% train-части фолда, seed "
        f"{m3['s3']['seed']}, device `{m3['s3']['device']}`.",
        f"- **Метрика (пре-рег):** {s3['metric']['definition']}; планка "
        f"`macro-AUC_OOF ≥ {s3['metric']['bar']['macro_auc_oof']}`.",
        "",
        "### OOF pooled (фолды 1..7)",
        "",
        "| fold | n_train | n_stop | best_iter | n_eval | доли классов SL/TP/tout |",
        "|---|---|---|---|---|---|"]
    for fo in s3["oof"]["per_fold"]:
        L.append(f"| {fo['fold']} | {fo['n_train']} | {fo['n_stop']} | {fo['best_iter_s3']} | "
                 f"{fo['n_eval']} | {json.dumps(fo['barrier_shares'], ensure_ascii=False)} |")
    L.append(f"| **OOF pooled** | | | | {s3['oof']['n_rows']} | |")
    L += [
        f"- **macro-AUC OOF = {s3['oof']['macro_auc']}** (random baseline 0.5).",
        f"- per-class one-vs-rest AUC (OOF): "
        f"{json.dumps(s3['oof']['per_class'], ensure_ascii=False)}.",
        "",
        "#### OOF по календарным годам (train-горизонт)",
        ""]
    for yy, m_ in s3["oof"]["by_year"].items():
        L.append(f"- {yy}: macro-AUC {m_['s3_macro_auc']} · per-class "
                 f"{json.dumps(m_['s3_per_class'], ensure_ascii=False)}")
    L += ["", "### Val (2024..2025, ≤ VAL_END)", ""]
    L.append(f"- **macro-AUC val = {s3['val']['macro_auc']}** · per-class "
             f"{json.dumps(s3['val']['per_class'], ensure_ascii=False)} · n {s3['val']['n_rows']}.")
    for yy in s3["val"]["years"]:
        m_ = s3["val"]["by_year"][str(yy)]
        L.append(f"- {yy}: macro-AUC {m_['s3_macro_auc']} · per-class "
                 f"{json.dumps(m_['s3_per_class'], ensure_ascii=False)}")
    L += ["", "### Вердикт S3", "",
          f"- Планка: macro-AUC_OOF ≥ {s3['bar']['pre_registered']['macro_auc_oof']}; "
          f"OOF macro-AUC {s3['oof']['macro_auc']} → (✓/✗) `{s3['bar']['macro_auc_oof_ok']}`. "
          f"val-stability (заметка): `{s3['bar']['val_by_year_ok']}`.",
          f"- **Вердикт: {s3['bar']['verdict']}**",
          f"- Интерпретация: {s3['bar']['interpretation']}",
          "",
          "## S4 — `tp_before_sl_8` (бинарная; AUC)",
          "",
          f"- **Модель:** `{m3['s4']['engine']}`, "
          f"{json.dumps(m3['s4']['params'], ensure_ascii=False)} (scale_pos_weight "
          f"{m3['s4']['scale_pos_weight']}, {m3['s4']['scale_pos_weight_note']}), early-stop "
          f"{m3['s4']['early_stopping_rounds']} на хвосте 15%, seed {m3['s4']['seed']}, "
          f"device `{m3['s4']['device']}`.",
          f"- **Метрика (пре-рег):** {s4['metric']['definition']}; планка `AUC_OOF ≥ "
          f"{s4['metric']['bar']['auc_oof']}` (база 0.074).",
          "",
          "### OOF pooled (фолды 1..7)",
          ""]
    L.append("| fold | n_train | n_stop | best_iter | n_eval | label_share | AUC |"
             "\n|---|---|---|---|---|---|---|")
    for fo in s3["oof"]["per_fold"]:
        L.append(f"| {fo['fold']} | {fo['n_train']} | {fo['n_stop']} | {fo['best_iter_s4']} | "
                 f"{fo['n_eval']} | {fo['s4_label_share']} | {fo['s4_auc']} |")
    L.append(f"| **OOF pooled** | | | | {s4['oof']['n_rows']} | | **{s4['oof']['auc']}** |")
    L += ["", "#### OOF по календарным годам (train-горизонт)", ""]
    for yy, m_ in s3["oof"]["by_year"].items():
        L.append(f"- {yy}: AUC {m_['s4_auc']} · label_share {m_['s4_label_share']}")
    L += ["", "### Val (2024..2025, ≤ VAL_END)", ""]
    L.append(f"- **AUC val = {s4['val']['auc']}** (n {s4['val']['n']}) · n_rows "
             f"{s4['val']['n_rows']}.")
    for yy in s4["val"]["years"]:
        m_ = s4["val"]["by_year"][str(yy)]
        L.append(f"- {yy}: AUC {m_['s4_auc']} · label_share {m_['s4_label_share']}")
    L += ["", "### Вердикт S4", "",
          f"- Планка: AUC_OOF ≥ {s4['bar']['pre_registered']['auc_oof']}; OOF AUC "
          f"{s4['oof']['auc']} → (✓/✗) `{s4['bar']['auc_oof_ok']}`. val-stability "
          f"(заметка): `{s4['bar']['val_by_year_ok']}`.",
          f"- **Вердикт: {s4['bar']['verdict']}**",
          f"- Интерпретация: {s4['bar']['interpretation']}",
          "",
          "*Ограничения:* метрики макро-AUC (S3) / AUC (S4) — ранжирование на pooled OOF; "
          "GBDT — эталон модели; экономика/порог издержек (SL/TP, EV) — отдельные шаги плана "
          "(S6/S7/S8, книга); OOF-часть покрывает train 2019..2023, val — 2024..2025.",
    ]
    (out_stem.parent / f"{out_stem.name}.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
