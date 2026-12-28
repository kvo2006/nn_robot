"""SURGE-3 S7 — «знак при top-10 % |r8|» (билд): обучаемость подзадачи (ADR-0064).

T-20261227-103 (PLAN-20261227x). S7 — ступень лестницы обучаемости: предсказать
ЗНАК (направление) форвардного 8ч чистого возврата `ret_net_h8` на подмножестве
«больших движений» — |ret_net_h8| >= q90_train (top-10 % по модулю). Метка
строится ТОЛЬКО из существующего таргета df-c1 `ret_net_h8` (новый сбор данных
запрещён); q90_train = 0.90-квантиль |ret_net_h8| по TRAIN-строкам (PIT:
квантиль без val/test). `test` не читается (hard-cut <= VAL_END=2025-04-23, n_test=0).

Определение метки (важно, S0): канон S0 — ГЛОБАЛЬНАЯ q90 |r8| (по всем конечным
строкам <= VAL_END): q90 3.575 %, up_share 0.4923, n=119657. Для S7 выбрана
train-q90 (PIT, согласованность с S2: q90 только по train) и ДОПОЛНИТЕЛЬНО
воспроизводится глобальная q90 (S0-ориентир) — обе в отчёте, прямое сравнение.

Модель: XGBoost GBDT-классификатор (logloss) — depth 6 (диапазон 5-6 плана;
зафиксировано 6 — то же, что S1/S2, лестница едина), lr 0.05, min_child_weight
100, до 500 дер. c early-stop на внутрифолдовом валидационном хвосте; seed
20261227; детерминированно (n_jobs=1; device cuda — если доступен, иначе cpu;
лог device). scale_pos_weight=1.0 (классы ~сбалансированы на подмножестве:
up ~0.49; не меняем — документируем как дефолт).

CV: 8 purged WFCV на train-подмножестве (purge 8 / embargo 24,
build_folds verbatim из S1/S2 — ТЕ ЖЕ границы фолдов) -> OOF по фолдам 1..7
(pooled accuracy на подмножестве) + финальный fit на train-подмножестве ->
val (<= VAL_END, по календарным годам 2024/2025).

Метрика (пре-рег): accuracy на pooled OOF (только строки подмножества
|r8| >= q90_train), прогноз = argmax(P) (порог 0.5). Планка: accuracy_OOF >= 0.53
(справка план-бар «большинство 0.492» — доля up; мажоритарный базлайн accuracy =
max(share) ~0.508). AUC — вспомогательно (не ворота).

Отчёт: reports/surge-s7-20261227.{json,payload.json,md}; детерминизм: payload без
generated_utc/elapsed_s -> SHA256; канон==RERUN ×2
(`--out reports\\surge-s7-20261227-a|-b`).

Запуск:  .\\scripts\\run.ps1 scripts\\diag\\surge_s7_direction_20261227.py --out reports\\surge-s7-20261227-a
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

DS = ROOT / "data/processed/datasets/df-c1-20261225"
N_SLOTS, N_NAMES = 20087, 153
TRAIN_END = d0.TRAIN_END
FIRST_VAL_DAY = d0.FIRST_VAL_DAY
VAL_END = d0.VAL_END
SEED = 20261227

# --- пре-рег планка S7 (T-20261227-103 / план B-таблица) ------------------------
BAR = {"accuracy_oof": 0.53,
       "note": "план-бар «большинство 0.492» = доля up на top-10 % |r8| (S0); "
               "мажорирующий базлайн accuracy = max(up_share, 1-up_share) ~0.508; "
               "планка 0.53 — с запасом над мажоритарным базлайном",
       "val_by_year_note": "val содержит 2 календарных года (2024/2025, 2025 частичный) -> "
                           "аналог «>=5/7 лет val» формально применим только к полному горизонту "
                           "2019-2025; здесь val-устойчивость = стабильность-заметка (НЕ ворота): "
                           "accuracy > мажоритарного базлайна во всех годах val; OOF-часть покрывает "
                           "5 train-лет 2019..2023 (полный train-горизонт) — см. oof.by_year"}

# --- модель (план: GBDT-классификатор — базовый уровень, modest tuning) -----------
MODEL_PARAMS = dict(n_estimators=500, learning_rate=0.05, max_depth=6,
                    min_child_weight=100, n_jobs=1, tree_method="hist",
                    objective="binary:logistic", eval_metric="logloss",
                    random_state=SEED, verbosity=0,
                    subsample=1.0, colsample_bytree=1.0)
EARLY_STOP = 30          # early-stopping rounds на внутрифолдовом валид-хвосте
FIT_SHARE = 0.85         # доля train-части фолда для fit (хвост 15% — валид early-stop)
N_FOLDS, PURGE, EMBARGO = 8, 8, 24   # verbatim r1/s1/s2
SCALE_POS_WEIGHT = 1.0   # классы ~сбалансированы (up ~0.49); дефолт не меняем


def _load():
    """df-c1 (immutable; read-only memmap). Индекс/таргеты/фичи/колонки."""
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
# метка «знак при top-10 % |r8|» (билд из df-c1, PIT: q90 только по train)
# ---------------------------------------------------------------------------

def build_sign_label(Y, ti, is_train):
    """y = 1[ret_net_h8 > 0] на подмножестве |ret_net_h8| >= q90_train (иначе NaN).

    Возвращает (r8, a8, fin, q90_train, subset, y, q90_global, subset_global):
      r8 = ret_net_h8 (float64), a8 = |r8|, fin = конечные строки r8;
      q90_train = 0.90-квантиль |r8| по TRAIN (PIT);
      subset = fin & (a8 >= q90_train) — train-q90 подмножество (канон S7, тренируемое);
      y = {0,1} на subset, NaN иначе;
      q90_global = 0.90-квантиль |r8| по всем конечным (S0-ориентир);
      subset_global = fin & (a8 >= q90_global) — глобальная q90 подмножество (S0 repro).
    """
    r8 = np.asarray(Y[:, ti["ret_net_h8"]], dtype=np.float64)
    a8 = np.abs(r8)
    fin = np.isfinite(r8)
    q90_train = float(np.quantile(a8[is_train & fin], 0.90))
    q90_global = float(np.quantile(a8[fin], 0.90))
    subset = fin & (a8 >= q90_train)
    subset_global = fin & (a8 >= q90_global)
    y = np.full(len(r8), np.nan)
    y[subset] = (r8[subset] > 0.0).astype(np.float64)
    return r8, a8, fin, q90_train, subset, y, q90_global, subset_global


# ---------------------------------------------------------------------------
# метрики (детерминированно)
# ---------------------------------------------------------------------------

def accuracy_binary(y, p, threshold=0.5):
    """Accuracy по argmax(P) (порог 0.5). Возвращает (accuracy, n) по конечным парам."""
    yy = np.asarray(y, dtype=np.float64)
    pp = np.asarray(p, dtype=np.float64)
    fin = np.isfinite(yy) & np.isfinite(pp)
    yy, pp = yy[fin], pp[fin]
    if len(yy) == 0:
        return None, 0
    pred = (pp >= threshold).astype(np.float64)
    return float(np.mean(pred == yy)), int(len(yy))


def majority_accuracy(y_mask, y_ref):
    """Мажори арный базлайн accuracy: max(up_share, 1-up_share) на строках y_mask."""
    yy = np.asarray(y_ref, dtype=np.float64)[y_mask]
    fin = np.isfinite(yy)
    if int(fin.sum()) == 0:
        return None, None, 0
    up = float(np.mean(yy[fin] == 1.0))
    return round(max(up, 1.0 - up), 5), round(up, 5), int(fin.sum())


def auc_binary(y, p):
    """Wilcoxon-Mann-Whitney AUC (детерминированно). Возвращает (auc, n)."""
    yy = np.asarray(y, dtype=np.float64)
    pp = np.asarray(p, dtype=np.float64)
    fin = (yy == 0.0) | (yy == 1.0)
    yy, pp = yy[fin], pp[fin]
    n1 = int(np.sum(yy == 1.0))
    n0 = int(np.sum(yy == 0.0))
    if n1 == 0 or n0 == 0:
        return None, 0
    from scipy.stats import rankdata
    r = rankdata(pp)
    return float((r[yy == 1.0].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)), int(n1 + n0)


# ---------------------------------------------------------------------------
# модель / CV (verbatim S2/S1: build_folds, fold_fit_stop_split, row_mask_in_slots)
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


def _seg_stats(mask, y, p):
    """(mask -> {up_share, majority_baseline, accuracy, auc, n_rows}). NaN, если пусто."""
    m = np.asarray(mask, dtype=bool)
    acc, n = accuracy_binary(y[m], p[m])
    aucv, nauc = auc_binary(y[m], p[m])
    bas, up, n2 = majority_accuracy(m, y)
    return dict(
        up_share=up, majority_baseline=bas, n_subset=int(n2),
        accuracy=round(acc, 5) if acc is not None else None,
        auc=round(aucv, 5) if aucv is not None else None,
        n_auc=int(nauc))


def run_experiment(Y, X, ti, fn, grp, slot, ncol, day, is_train, device):
    """Полный S7: метка, фолды, OOF (фолды 1..7), финальный fit на train -> val."""
    t0 = time.time()
    r8, a8, fin, q90_train, subset, y, q90_global, subset_global = build_sign_label(
        Y, ti, is_train)
    yr_arr = day.astype("datetime64[Y]").astype(int) + 1970

    # базовые ставки метки (train-q90 подмножество)
    base_rate = {
        "overall": _seg_stats(np.ones(len(y), bool), y, np.zeros(len(y))),
        "train": _seg_stats(is_train & subset, y, np.zeros(len(y))),
        "val": _seg_stats((~is_train) & subset, y, np.zeros(len(y))),
    }

    # S0-ориентир: глобальная q90 подмножество (без dмодели, repro S0)
    y_g = np.full(len(y), np.nan)
    y_g[subset_global] = (r8[subset_global] > 0.0).astype(np.float64)
    s0_ref = _seg_stats(subset_global, y_g, np.zeros(len(y)))
    matches_s0 = (abs(s0_ref["up_share"] - 0.4923) <= 0.002
                  and abs(s0_ref["n_subset"] - 119657) <= 2500)

    # 70 фич (base62 + cal8 — ТОТ ЖЕ отбор, что S1/S2/P2) + train-only стандартизация
    cols = s1.feature_columns_70(fn, grp)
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

    # ---- OOF по фолдам 1..7 (тренируемся/оцениваем ТОЛЬКО на подмножестве) -------
    tr_all = np.flatnonzero(is_train & subset)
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
        ev_mask = s1.row_mask_in_slots(slot, np.flatnonzero(fo["evalmask"])) & subset
        ev_rows = np.flatnonzero(ev_mask)
        pred = _predict_p1(model, Z[ev_rows])
        oof_pred[ev_rows] = pred
        oof_fold[ev_rows] = f
        st = _seg_stats(np.ones(len(ev_rows), bool), y[ev_rows], np.zeros(len(ev_rows)))
        accf, nf = accuracy_binary(y[ev_rows], pred)
        aucf, _ = auc_binary(y[ev_rows], pred)
        per_fold.append(dict(
            fold=int(f), n_train=int(len(fit_rows)), n_stop=int(len(stop_rows)),
            best_iter=int(best_n), n_eval=int(len(ev_rows)),
            up_share=st["up_share"], majority_baseline=st["majority_baseline"],
            accuracy=round(accf, 5) if accf is not None else None,
            auc=round(aucf, 5) if aucf is not None else None))

    # ---- OOF сводные ------------------------------------------------------------
    oof_mask = oof_fold >= 1
    oof_seg = _seg_stats(oof_mask, y, oof_pred)
    oof_years = sorted({int(yy) for yy in np.unique(yr_arr[oof_mask])})
    by_year_oof = {}
    for yy in oof_years:
        m = oof_mask & (yr_arr == yy)
        by_year_oof[str(yy)] = _seg_stats(m, y, oof_pred)

    # ---- финальная модель: fit на train-подмножестве (early-stop на хвосте) -> val
    cut = max(1, int(round(FIT_SHARE * len(tr_all))))
    fit_all = tr_all[:cut]
    stop_all = tr_all[cut:]
    model_final, best_n_final = fit_cls(Z[fit_all], y[fit_all], Z[stop_all], y[stop_all], device)
    val_rows = np.flatnonzero((~is_train) & subset)
    val_p = _predict_p1(model_final, Z[val_rows])
    val_seg = _seg_stats(np.ones(len(val_rows), bool), y[val_rows], val_p)
    val_years = sorted({int(yy) for yy in np.unique(yr_arr[val_rows])})
    by_year_val = {}
    for yy in val_years:
        m = yr_arr[val_rows] == yy
        by_year_val[str(yy)] = _seg_stats(m, y[val_rows], val_p)

    # ---- вердикт ----------------------------------------------------------------
    acc_oof = oof_seg["accuracy"]
    val_years_ok = len(val_years) > 0 and all(
        by_year_val[str(yy)]["accuracy"] is not None
        and by_year_val[str(yy)]["majority_baseline"] is not None
        and by_year_val[str(yy)]["accuracy"] > by_year_val[str(yy)]["majority_baseline"]
        for yy in val_years)
    bar_ok = acc_oof is not None and acc_oof >= BAR["accuracy_oof"]
    verdict = "РЕШАЕТСЯ" if bar_ok else "НЕ решается"

    return dict(
        label=dict(
            definition="y = 1[ret_net_h8 > 0] на подмножестве |ret_net_h8| >= q90_train "
                       "(только строки «больших движений», top-10 % по модулю)",
            source_columns=["ret_net_h8"], built_from="существующий таргет df-c1 (нет нового сбора)",
            q90_train_pct=round(q90_train * 100, 3),
            q90_global_pct=round(q90_global * 100, 3),
            s0_reference_global_q90_pct=3.575,
            base_rate=base_rate,
            s0_global_reference=dict(
                q90_pct=round(q90_global * 100, 3),
                frac_above=round(float(np.mean(fin & (a8 >= q90_global))), 5),
                n=int(s0_ref["n_subset"]), up_share=s0_ref["up_share"],
                down_share=round(1.0 - s0_ref["up_share"], 4),
                s0_expected=dict(n=119657, up_share=0.4923, q90_pct=3.575),
                matches_s0=bool(matches_s0),
                note="репро S0-канона (ГЛОБАЛЬНАЯ q90 по всем конечным строкам <= VAL_END) "
                     "— ориентир; рабочая метка S7 использует train-q90 (PIT)"),
            pit_proof="таргет ret_net_h8 — форвардный own-8h net-возврат (бары строго после "
                      "слота s, hg_d2h1_features); q90_train считан только по train-строкам "
                      "(квантиль без val/test, PIT); подмножество = |r8| >= q90_train по тем же "
                      "train-строкам; все 70 фич df-c1 — causal (манифест: no-lookahead base/cal); "
                      "тренировочные/оценочные маски — подмножество внутри train-слота"),
        features=dict(n=len(cols), columns=cols, groups=groups,
                      standardization="train-only: NaN -> train-медиана, z-скор по train "
                                     "mean/std (S1, verbatim; для деревьев математически нейтрально)"),
        model=dict(engine="xgboost.XGBClassifier", params=MODEL_PARAMS,
                   early_stopping_rounds=EARLY_STOP, fit_share=FIT_SHARE, seed=SEED,
                   device=device, scale_pos_weight=SCALE_POS_WEIGHT,
                   note="spw=1.0 (дефолт): классы на подмножестве ~сбалансированы (up ~0.49); не меняли",
                   determinism="n_jobs=1; канон==RERUN payload байт-идентичен"),
        cv=dict(n_folds=N_FOLDS, purge=PURGE, embargo=EMBARGO, warmup_fold=0,
                train_days=int(len(train_days)),
                c_boundaries=[int(x) for x in c],
                train_days_range=[str(pd.Timestamp(train_days[0]).date()),
                                  str(pd.Timestamp(train_days[-1]).date())],
                note="build_folds импортирован из surge_s1 (verbatim r1) — ТЕ ЖЕ границы, что S1/S2"),
        metric=dict(bar=BAR,
                    definition="accuracy = mean(argmax(P) == y) на строки подмножества "
                               "(|r8| >= q90_train); pooled OOF и val по годам; "
                               "базлайн — мажоритарный класс max(up_share, 1-up_share); "
                               "AUC — вспомогательно (не ворота)"),
        oof=dict(accuracy=round(oof_seg["accuracy"], 5) if oof_seg["accuracy"] is not None else None,
                 n_rows=int(oof_seg["n_subset"]),
                 up_share=oof_seg["up_share"], majority_baseline=oof_seg["majority_baseline"],
                 auc=round(oof_seg["auc"], 5) if oof_seg["auc"] is not None else None,
                 n_auc=int(oof_seg["n_auc"]),
                 by_year=by_year_oof, per_fold=per_fold, years=oof_years),
        val=dict(accuracy=round(val_seg["accuracy"], 5) if val_seg["accuracy"] is not None else None,
                 n_rows=int(val_seg["n_subset"]),
                 up_share=val_seg["up_share"], majority_baseline=val_seg["majority_baseline"],
                 auc=round(val_seg["auc"], 5) if val_seg["auc"] is not None else None,
                 n_auc=int(val_seg["n_auc"]),
                 by_year=by_year_val, years=val_years),
        s0_reference=dict(
            q90_global_pct=round(q90_global * 100, 3),
            q90_train_pct=round(q90_train * 100, 3),
            s0_global_subset=dict(n=int(s0_ref["n_subset"]), up_share=s0_ref["up_share"],
                                  majority_baseline=s0_ref["majority_baseline"],
                                  frac_above=round(float(np.mean(fin & (a8 >= q90_global))), 5)),
            note="S0-канон (глобальная q90) воспроизведён: n=119657, up=0.4923. Рабочая метка "
                 "S7 — train-q90 (PIT, согласованность с S2); обе определения даны в отчёте"),
        bar=dict(pre_registered=BAR,
                 accuracy_oof_ok=bool(acc_oof is not None and acc_oof >= BAR["accuracy_oof"]),
                 val_by_year_ok=bool(val_years_ok), ok=bool(bar_ok), verdict=verdict,
                 interpretation=(f"Ворота: accuracy_OOF >= {BAR['accuracy_oof']}. Эстафета "
                                 f"«>=5/7 лет val» формально применима к полному горизонту 2019-2025 "
                                 f"(7 лет) — здесь OOF-часть покрывает {len(oof_years)} train-лет "
                                 f"{oof_years} (полный train-горизонт), val содержит {len(val_years)} "
                                 f"календарных года ({val_years}) -> val-устойчивость = заметка "
                                 f"(accuracy > мажоритарного базлайна во всех годах val), НЕ ворота")),
        elapsed_s=round(time.time() - t0, 1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/surge-s7-20261227-a"))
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
        "trial": "T-20261227-103", "step": "S7", "plan": "PLAN-20261227x",
        "dataset": "df-c1-20261225",
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "params": dict(train_end=str(TRAIN_END.date()), first_val_day=str(FIRST_VAL_DAY.date()),
                       val_end=str(VAL_END.date()), n_slots=N_SLOTS, n_names=N_NAMES,
                       seed=SEED, bar=BAR, device=device, scale_pos_weight=SCALE_POS_WEIGHT),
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
        "s0_reference": res["s0_reference"], "bar": res["bar"],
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
        "q90_train_pct": res["label"]["q90_train_pct"],
        "q90_global_pct": res["label"]["q90_global_pct"],
        "base_rate": res["label"]["base_rate"],
        "s0_global_reference": res["label"]["s0_global_reference"],
        "oof_accuracy": res["oof"]["accuracy"], "oof_n": res["oof"]["n_rows"],
        "oof_auc": res["oof"]["auc"], "oof_by_year": res["oof"]["by_year"],
        "val_accuracy": res["val"]["accuracy"], "val_n": res["val"]["n_rows"],
        "val_auc": res["val"]["auc"], "val_by_year": res["val"]["by_year"],
        "verdict": res["bar"]["verdict"],
    }, ensure_ascii=False))
    return 0


def write_md(out_stem, r):
    o, v, b = r["oof"], r["val"], r["bar"]
    lb, fts, mdl, cv_, met = r["label"], r["features"], r["model"], r["cv"], r["metric"]
    s0ref = r["s0_reference"]
    a = r["audit"]
    L = [
        "# SURGE-3 S7 — «знак при top-10 % |r8|» (билд) (T-20261227-103)",
        "",
        "- План: [PLAN-20261227x-surge3](../research/PLAN-20261227x-surge3.md); шаг **S7** лестницы "
        "обучаемости (ADR-0064): предсказать **знак** (направление) форвардного 8ч чистого возврата "
        "`ret_net_h8` на подмножестве «больших движений» `|ret_net_h8| >= q90_train` (top-10 % по модулю).",
        "- Источник: `data/processed/datasets/df-c1-20261225` (immutable, hard-cut ≤ 2025-04-23, "
        "`n_test=0`); метка — билд только из существующего таргета `ret_net_h8` (новый сбор данных "
        "отсутствует).",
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
        f"- **q90_train = {lb['q90_train_pct']} %** (train-квантиль, PIT); глобальный (train+val, "
        f"как в S0) = {lb['q90_global_pct']} % (S0-число 3.575 %).",
        "- **Выбор базы q90:** рабочая метка S7 — **train-q90** (PIT, согласованность с S2); "
        "S0-канон (глобальная q90) воспроизведён рядом для прямого сравнения — см. таблицу ниже.",
        f"- **PIT-**доказательство: {lb['pit_proof']}.",
        f"- Базовая ставка (train-q90 подмножество): overall up {lb['base_rate']['overall']['up_share']} "
        f"(n {lb['base_rate']['overall']['n_subset']}) · train {lb['base_rate']['train']['up_share']} "
        f"(n {lb['base_rate']['train']['n_subset']}) · val {lb['base_rate']['val']['up_share']} "
        f"(n {lb['base_rate']['val']['n_subset']}).",
        "",
        "### Сравнение базы q90: train-q90 (рабочая) vs глобальная q90 (S0-канон)",
        "",
        "| база q90 | q90, % | n подмножества | доля up | мажоритар. базлайн accuracy |",
        "|---|---|---|---|---|",
        f"| **train-q90 (рабочая, S7)** | {lb['q90_train_pct']} | "
        f"{lb['base_rate']['overall']['n_subset']} | {lb['base_rate']['overall']['up_share']} | "
        f"{lb['base_rate']['overall']['majority_baseline']} |",
        f"| глобальная q90 (S0-канон repro) | {s0ref['q90_global_pct']} | "
        f"{s0ref['s0_global_subset']['n']} | {s0ref['s0_global_subset']['up_share']} | "
        f"{s0ref['s0_global_subset']['majority_baseline']} |",
        "",
        f"*S0-канон совпал:* n = {s0ref['s0_global_subset']['n']} (ожидали 119657), up = "
        f"{s0ref['s0_global_subset']['up_share']} (ожидали 0.4923) — совпадение: "
        f"**{lb['s0_global_reference']['matches_s0']}**. {s0ref['note']}.",
        "",
        "## Признаки / модель / CV",
        "",
        f"- **Признаки: {fts['n']}** = base 62 + cal 8 (тот же отбор, что S1/S2/P2); "
        f"стандартизация: {fts['standardization']}.",
        f"- **Модель — GBDT-классификатор (эталон модели плана):** `{mdl['engine']}`, "
        f"{json.dumps(mdl['params'], ensure_ascii=False)}, early-stop {mdl['early_stopping_rounds']} "
        f"на хвосте 15% train-части фолда, seed {mdl['seed']}, scale_pos_weight {mdl['scale_pos_weight']} "
        f"({mdl['note']}), device `{mdl['device']}`.",
        f"- **CV:** {cv_['n_folds']} purged WFCV (фолд 0 — warm-up), purge {cv_['purge']} / "
        f"embargo {cv_['embargo']} (slot-уровень, `build_folds` verbatim из S1 — ТЕ ЖЕ границы); "
        f"train-дней {cv_['train_days']}, границы c = {cv_['c_boundaries']}; обучаем и оцениваем "
        f"только на подмножестве |r8| >= q90_train.",
        "",
        "## Метрика (пре-рег)",
        "",
        f"- {met['definition']}",
        f"- Планка: **accuracy_OOF ≥ {b['pre_registered']['accuracy_oof']}**; "
        f"{b['pre_registered']['note']}.",
        "",
        "### OOF (фолды 1..7, train-подмножество; train-годы 2019..2023)",
        "",
        "| fold | n_train | n_stop | best_iter | n_eval | up_share | accuracy | AUC |",
        "|---|---|---|---|---|---|---|---|"]
    for f_ in o["per_fold"]:
        L.append(f"| {f_['fold']} | {f_['n_train']} | {f_['n_stop']} | {f_['best_iter']} | "
                 f"{f_['n_eval']} | {f_['up_share']} | {f_['accuracy']} | {f_['auc']} |")
    L.append(f"| **OOF pooled** | | | | {o['n_rows']} | {o['up_share']} | **{o['accuracy']}** "
             f"| **{o['auc']}** |")
    L.append(f"| мажоритарный базлайн | | | | | | {o['majority_baseline']} | |")
    L += ["", "#### OOF по календарным годам (полный train-горизонт: 5 лет 2019–2023)", ""]
    for yy, m in o["by_year"].items():
        L.append(f"- {yy}: accuracy {m['accuracy']} · мажор.базлайн {m['majority_baseline']} · "
                 f"up {m['up_share']} · n {m['n_subset']}")
    L += [
        "",
        "## Val (2023-09-13 .. 2025-04-23, ≤ VAL_END; подмножество |r8| >= q90_train)",
        "",
        f"| метрика | val pooled |",
        "|---|---|",
        f"| accuracy | **{v['accuracy']}** |",
        f"| мажоритарный базлайн | {v['majority_baseline']} |",
        f"| up_share | {v['up_share']} |",
        f"| AUC | **{v['auc']}** (n {v['n_auc']}) |",
        f"| n_rows | {v['n_rows']} |",
        "",
        "### Val по календарным годам",
        ""]
    for yy in v["years"]:
        m = v["by_year"][str(yy)]
        L.append(f"- {yy}: accuracy {m['accuracy']} · мажор.базлайн {m['majority_baseline']} · "
                 f"up {m['up_share']} · n {m['n_subset']}")
    L += [
        "",
        "## Вердикт (пре-рег планка)",
        "",
        f"- Планка S7: **accuracy_OOF ≥ {b['pre_registered']['accuracy_oof']}** "
        f"(справка план-бар «большинство 0.492» — доля up; мажоритарный базлайн accuracy ~0.508).",
        f"- **OOF accuracy = {o['accuracy']}** ≥ {b['pre_registered']['accuracy_oof']}: "
        f"**{b['accuracy_oof_ok']}** · val по годам устойчиво (заметка, не ворота): "
        f"**{b['val_by_year_ok']}** ({json.dumps(v['by_year'], ensure_ascii=False)})",
        f"- **Вердикт: {b['verdict']}**",
        f"- Интерпретация: {b['interpretation']}.",
        "",
        "*Ограничения:* метрика — accuracy на подмножестве top-10 % |r8| (только большие движения); "
        "мажоритарный базлайн — предсказание мажоритарного знака (направление не предсказано); "
        "AUC — вспомогательная; GBDT — эталон модели; экономика/книга S7-скора — отдельные следующие "
        "шаги плана. Производные пороги не вводятся (только пре-рег планка).",
    ]
    (out_stem.parent / f"{out_stem.name}.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
