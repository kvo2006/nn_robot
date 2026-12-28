"""SURGE-3 S2 — «в игре» (|ret_net_h8| >= q90; билд): обучаемость подзадачи (ADR-0064).

T-20261227-103 (PLAN-20261227x). S2 — ступень лестницы обучаемости: предсказать, какие
имена слота «в игре» — у кого модуль форвардного 8ч чистого возврата |ret_net_h8| >= q90_train
(null-канон |r8|-хвост). Метка строится ТОЛЬКО из существующего таргета df-c1 `ret_net_h8`
(нет нового сбора данных); q90_train = 0.90-квантиль |ret_net_h8| по TRAIN-строкам (PIT:
квантиль без val/test). `test` не читается (hard-cut <= VAL_END=2025-04-23, n_test=0).

Модель: XGBoost GBDT-классификатор (logloss) — hist, depth 6, lr 0.05, min_child_weight 100,
до 500 дер. c early-stop на внутрифолдовом валидационном хвосте; seed 20261227;
детерминированно (n_jobs=1; device cuda — если доступен и быстрее, лог device).
CV: 8 purged WFCV на train (purge 8 / embargo 24, build_folds verbatim из S1/r1 — ТЕ ЖЕ
границы фолдов) -> OOF по фолдам 1..7 + финальный fit на train -> val (<= VAL_END, по
календарным годам). Метрика (пре-рег): per-slot precision@5 среди top-5 имён по
предсказанной вероятности; слоты с >= 5 кандидатами (конечные y и pred) — знаменатель.
Планка: precision@5_OOF >= 0.25 (>=2.5x базы 0.10) + val по годам устойчиво.

Отчёт: reports/surge-s2-20261227.{json,payload.json,md}; детерминизм: payload без
generated_utc/elapsed_s -> SHA256; канон==RERUN ×2 (`--out reports\\surge-s2-20261227-a|-b`).

Запуск:  .\\scripts\\run.ps1 scripts\\diag\\surge_s2_inplay_20261227.py --out reports\\surge-s2-20261227-a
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

# --- пре-рег планка S2 (T-20261227-103 / план B-таблица) ------------------------
BAR = {"precision5_oof": 0.25, "val_by_year_prec5": 0.15,
       "val_by_year_note": "val содержит <=3 календарных года; аналог «>=5/7 лет val»: требуем "
                           "precision@5 > 0.15 во ВСЕХ годах val (строже 5/7; база ≈ 0.10)"}

# --- модель (план: GBDT-классификатор — базовый уровень, modest tuning) -----------
MODEL_PARAMS = dict(n_estimators=500, learning_rate=0.05, max_depth=6,
                    min_child_weight=100, n_jobs=1, tree_method="hist",
                    objective="binary:logistic", eval_metric="logloss",
                    random_state=SEED, verbosity=0,
                    subsample=1.0, colsample_bytree=1.0)
EARLY_STOP = 30          # early-stopping rounds на внутрифолдовом валид-хвосте
FIT_SHARE = 0.85         # доля train-части фолда для fit (хвост 15% — валид early-stop)
N_FOLDS, PURGE, EMBARGO = 8, 8, 24   # verbatim r1/s1
K = 5                    # precision@5 (планка T-20261227-103)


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
# метка «в игре» (билд из df-c1, PIT: q90 только по train)
# ---------------------------------------------------------------------------

def build_inplay_label(Y, ti, is_train):
    """y = 1[|ret_net_h8| >= q90_train]; q90_train = 0.90-квантиль |r8| по TRAIN.

    Возвращает (a8, fin, q90_train, y, q90_global): a8 = |r8| (float64), fin = конечные
    строки r8, y = float {0,1} (0 на не-конечных — они исключаются маской fin), q90_train —
    train-квантиль (PIT), q90_global — справочно (вся панель <= VAL_END, как в S0 3.575 %).
    """
    r8 = np.asarray(Y[:, ti["ret_net_h8"]], dtype=np.float64)
    a8 = np.abs(r8)
    fin = np.isfinite(r8)
    q90_train = float(np.quantile(a8[is_train & fin], 0.90))
    q90_global = float(np.quantile(a8[fin], 0.90))
    y = np.zeros(len(r8), dtype=np.float64)
    y[fin] = (a8[fin] >= q90_train).astype(np.float64)
    return a8, fin, q90_train, y, q90_global


# ---------------------------------------------------------------------------
# per-slot precision@k (детерминированно; слоты с < k кандидатов — пропуск)
# ---------------------------------------------------------------------------

def precision_at_k_per_slot(slot, ncol, score, y, k=K):
    """Средняя per-slot precision@k: слоты ранжируют имена по score убыв., топ-k.

    Включаются только слоты c >= k строк (конечных y и score — обязаны совпадать перед
    вызовом). Возвращает (pooled, n_slots, per_slot_list). Детерминированно (stable sort).
    """
    order = np.argsort(slot, kind="stable")
    s_slot = slot[order]
    s_sc = np.asarray(score, dtype=np.float64)[order]
    s_y = np.asarray(y, dtype=np.float64)[order]
    uniq, starts = np.unique(s_slot, return_index=True)
    starts = np.append(starts, len(s_slot))
    vals = []
    for i, s in enumerate(uniq):
        lo, hi = int(starts[i]), int(starts[i + 1])
        if hi - lo < k:
            continue
        top = np.argsort(-s_sc[lo:hi], kind="stable")[:k]
        vals.append(float(np.mean(s_y[lo:hi][top])))
    pooled = float(np.mean(vals)) if vals else None
    return pooled, len(vals), vals


def auc_binary(y, p):
    """Wilcoxon-Mann-Whitney AUC (детерминированно; аналог ROC-AUC). Возвращает (auc, n)."""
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
# модель / CV (verbatim S1: build_folds, fold_fit_stop_split, row_mask_in_slots)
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
    """Полный S2: метка, фолды, OOF (фолды 1..7), финальный fit на train -> val."""
    t0 = time.time()
    a8, fin, q90_train, y, q90_global = build_inplay_label(Y, ti, is_train)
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

    # 70 фич (base62 + cal8 — ТОТ ЖЕ отбор, что в S1/P2) + train-only стандартизация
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
    folds, train_days, c = s1.build_folds(day_ps, hidx_ps)   # ТЕ ЖЕ границы, что S1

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
        p5, ns5, _ = precision_at_k_per_slot(slot[ev_rows], ncol[ev_rows], pred, y[ev_rows])
        aucv, nauc = auc_binary(y[ev_rows], pred)
        per_fold.append(dict(
            fold=int(f), n_train=int(len(fit_rows)), n_stop=int(len(stop_rows)),
            best_iter=int(best_n), n_eval=int(len(ev_rows)),
            label_share=round(float(np.mean(y[ev_rows])), 4),
            precision_at_5=round(p5, 4) if p5 is not None else None,
            n_slots_p5=int(ns5), auc=round(aucv, 4) if aucv is not None else None))

    # ---- OOF сводные ------------------------------------------------------------
    oof_mask = oof_fold >= 1
    p5_oof, n_slots_oof, _ = precision_at_k_per_slot(
        slot[oof_mask], ncol[oof_mask], oof_pred[oof_mask], y[oof_mask])
    auc_oof, n_auc_oof = auc_binary(y[oof_mask], oof_pred[oof_mask])
    oof_years = sorted({int(yy) for yy in np.unique(yr_arr[oof_mask])})
    by_year_oof = {}
    for yy in oof_years:
        m = oof_mask & (yr_arr == yy)
        p5y, nslots, _ = precision_at_k_per_slot(slot[m], ncol[m], oof_pred[m], y[m])
        by_year_oof[str(yy)] = {
            "precision_at_5": round(p5y, 4) if p5y is not None else None,
            "n_slots": int(nslots),
            "label_share": round(float(np.mean(y[m])), 4), "n_rows": int(m.sum())}

    # oracle по |r8| (та же метка q90_train; потолок ранжирования)
    p5_oracle_oof, ns_oracle_oof, _ = precision_at_k_per_slot(
        slot[oof_mask], ncol[oof_mask], a8[oof_mask], y[oof_mask])

    # ---- финальная модель: fit на train (early-stop на хвосте) -> val ------------
    cut = max(1, int(round(FIT_SHARE * len(tr_all))))
    fit_all = tr_all[:cut]
    stop_all = tr_all[cut:]
    model_final, best_n_final = fit_cls(Z[fit_all], y[fit_all], Z[stop_all], y[stop_all], device)
    val_rows = np.flatnonzero((~is_train) & fin)
    val_p = _predict_p1(model_final, Z[val_rows])
    p5_val, n_slots_val, _ = precision_at_k_per_slot(slot[val_rows], ncol[val_rows], val_p, y[val_rows])
    auc_val, n_auc_val = auc_binary(y[val_rows], val_p)
    val_years = sorted({int(yy) for yy in np.unique(yr_arr[val_rows])})
    by_year_val = {}
    for yy in val_years:
        m = yr_arr[val_rows] == yy
        p5y, nslots, _ = precision_at_k_per_slot(slot[val_rows][m], ncol[val_rows][m], val_p[m], y[val_rows][m])
        by_year_val[str(yy)] = {
            "precision_at_5": round(p5y, 4) if p5y is not None else None,
            "n_slots": int(nslots),
            "label_share": round(float(np.mean(y[val_rows][m])), 4), "n_rows": int(m.sum())}
    p5_oracle_val, ns_oracle_val, _ = precision_at_k_per_slot(
        slot[val_rows], ncol[val_rows], a8[val_rows], y[val_rows])

    # S0-справка: оракул с ГЛОБАЛЬНЫМ q90 (train+val), как в S0 (0.5947 при k=5)
    y_global = np.zeros(len(y), dtype=np.float64)
    y_global[fin] = (a8[fin] >= q90_global).astype(np.float64)
    p3_oracle_s0, _, _ = precision_at_k_per_slot(
        slot[fin], ncol[fin], a8[fin], y_global[fin], k=3)
    p5_oracle_s0_global, n_s5, _ = precision_at_k_per_slot(
        slot[fin], ncol[fin], a8[fin], y_global[fin], k=5)

    # ---- вердикт ----------------------------------------------------------------
    val_years_ok = (len(val_years) > 0 and all(
        by_year_val[str(yy)]["precision_at_5"] is not None
        and by_year_val[str(yy)]["precision_at_5"] > BAR["val_by_year_prec5"]
        for yy in val_years))
    bar_ok = (p5_oof is not None and p5_oof >= BAR["precision5_oof"] and val_years_ok)
    verdict = "РЕШАЕТСЯ" if bar_ok else "НЕ решается"

    return dict(
        label=dict(
            definition="y[slot,name] = 1, если |ret_net_h8| >= q90_train, иначе 0; "
                       "q90_train = 0.90-квантиль |ret_net_h8| по TRAIN-строкам",
            source_columns=["ret_net_h8"], built_from="существующий таргет df-c1 (нет нового сбора)",
            q90_train_pct=round(q90_train * 100, 3),
            q90_global_pct=round(q90_global * 100, 3),
            s0_reference_global_q90_pct=3.575,
            base_rate=base_rate,
            per_slot_filter="в precision@5 включаются слоты с >= {k} конечными (y и pred) строками; "
                            "слоты с меньшим числом кандидатов исключаются из среднего".format(k=K),
            pit_proof="таргет ret_net_h8 — форвардный own-8h net-возврат (бары строго после слота s, "
                      "hg_d2h1_features); q90_train считан только по train-строкам (квантиль без "
                      "val/test, PIT); все 70 фич df-c1 — causal (манифест: no-lookahead base/cal)"),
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
                note="build_folds импортирован из surge_s1 (verbatim r1) — ТЕ ЖЕ границы, что S1"),
        metric=dict(k=K, bar=BAR,
                    definition="per-slot precision@5 = доля y=1 среди топ-5 имён по P(y=1); "
                               "среднее по слотам с >= 5 кандидатами; pooled OOF и val по годам"),
        oof=dict(precision_at_5=round(p5_oof, 4) if p5_oof is not None else None,
                 n_slots=int(n_slots_oof), auc=round(auc_oof, 4) if auc_oof is not None else None,
                 n_auc=int(n_auc_oof),
                 oracle_by_abs_r8=dict(precision_at_5=round(p5_oracle_oof, 4) if p5_oracle_oof is not None else None,
                                       n_slots=int(ns_oracle_oof),
                                       note="потолок: ранжирование по фактическому |r8|, та же метка q90_train"),
                 by_year=by_year_oof, per_fold=per_fold, years=oof_years,
                 n_rows=int(oof_mask.sum())),
        val=dict(precision_at_5=round(p5_val, 4) if p5_val is not None else None,
                 n_slots=int(n_slots_val), auc=round(auc_val, 4) if auc_val is not None else None,
                 n_auc=int(n_auc_val),
                 oracle_by_abs_r8=dict(precision_at_5=round(p5_oracle_val, 4) if p5_oracle_val is not None else None,
                                       n_slots=int(ns_oracle_val)),
                 by_year=by_year_val, years=val_years, n_rows=int(len(val_rows))),
        s0_reference=dict(
            q90_global_pct=round(q90_global * 100, 3), label_share_overall=base_rate["overall"]["share"],
            oracle_global_q90=dict(precision_at_3=round(p3_oracle_s0, 4) if p3_oracle_s0 is not None else None,
                                   precision_at_5=round(p5_oracle_s0_global, 4) if p5_oracle_s0_global is not None else None,
                                   n_slots=int(n_s5)),
            oracle_same_label_oof=round(p5_oracle_oof, 4) if p5_oracle_oof is not None else None,
            note="здесь воспроизведён оракул с глобальным q90 (oracle_global_q90, как в S0 0.6988/0.5947) "
                 "и дан оракул с той же train-q90 меткой, что и модель (oracle_same_label)"),
        bar=dict(pre_registered=BAR, precision5_oof_ok=bool(p5_oof is not None and p5_oof >= BAR["precision5_oof"]),
                 val_by_year_ok=bool(val_years_ok), ok=bool(bar_ok), verdict=verdict,
                 interpretation=(f"Эстафета «>=5/7 лет val»: формально применимо к полному горизонту "
                                 f"2019–2025 (7 лет). val-сегмент реально содержит {len(val_years)} "
                                 f"календарных года ({val_years}) -> требуем precision@5 > "
                                 f"{BAR['val_by_year_prec5']} во ВСЕХ них (строже 5/7; база ≈ 0.10). "
                                 f"OOF-часть покрывает {len(oof_years)} лет train {oof_years} — "
                                 f"см. oof.by_year")),
        elapsed_s=round(time.time() - t0, 1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/surge-s2-20261227-a"))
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
        "trial": "T-20261227-103", "step": "S2", "plan": "PLAN-20261227x",
        "dataset": "df-c1-20261225",
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "params": dict(train_end=str(TRAIN_END.date()), first_val_day=str(FIRST_VAL_DAY.date()),
                       val_end=str(VAL_END.date()), n_slots=N_SLOTS, n_names=N_NAMES,
                       seed=SEED, metric_k=K, bar=BAR, device=device),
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
        "base_rate_overall": res["label"]["base_rate"]["overall"]["share"],
        "oof_precision_at_5": res["oof"]["precision_at_5"],
        "oof_oracle_by_abs_r8": res["oof"]["oracle_by_abs_r8"]["precision_at_5"],
        "oof_by_year": res["oof"]["by_year"],
        "val_precision_at_5": res["val"]["precision_at_5"],
        "val_oracle_by_abs_r8": res["val"]["oracle_by_abs_r8"]["precision_at_5"],
        "val_by_year": res["val"]["by_year"],
        "s0_reference": res["s0_reference"],
        "verdict": res["bar"]["verdict"],
    }, ensure_ascii=False))
    return 0


def write_md(out_stem, r):
    o, v, b = r["oof"], r["val"], r["bar"]
    lb, fts, mdl, cv_, met = r["label"], r["features"], r["model"], r["cv"], r["metric"]
    s0ref = r["s0_reference"]
    a = r["audit"]
    L = [
        "# SURGE-3 S2 — «в игре» (|ret_net_h8| ≥ q90; билд) (T-20261227-103)",
        "",
        "- План: [PLAN-20261227x-surge3](../research/PLAN-20261227x-surge3.md); шаг **S2** лестницы "
        "обучаемости (ADR-0064): предсказать, какие имена слота «в игре» (модуль форвардного 8ч "
        "чистого возврата |ret_net_h8| ≥ q90_train). Одна метка, одна планка, один экономический смысл.",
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
        f"- **PIT-**доказательство: {lb['pit_proof']}.",
        f"- Фильтр пер-слота: {lb['per_slot_filter']}.",
        f"- Базовая ставка метки: overall {lb['base_rate']['overall']['share']} "
        f"(n {lb['base_rate']['overall']['n']}) · train {lb['base_rate']['train']['share']} · "
        f"val {lb['base_rate']['val']['share']}.",
        "",
        "## Признаки / модель / CV",
        "",
        f"- **Признаки: {fts['n']}** = base 62 + cal 8 (тот же отбор, что S1/P2); "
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
        f"- Планка: **precision@5_OOF ≥ {b['pre_registered']['precision5_oof']}** и val по годам: "
        f"{b['pre_registered']['val_by_year_note']}.",
        "",
        "### OOF (фолды 1..7, train-годы 2019..2023)",
        "",
        "| fold | n_train | n_stop | best_iter | n_eval | label_share | precision@5 | AUC |",
        "|---|---|---|---|---|---|---|---|"]
    for f_ in o["per_fold"]:
        L.append(f"| {f_['fold']} | {f_['n_train']} | {f_['n_stop']} | {f_['best_iter']} | "
                 f"{f_['n_eval']} | {f_['label_share']} | {f_['precision_at_5']} | {f_['auc']} |")
    L.append(f"| **OOF pooled** | | | | {o['n_rows']} | | **{o['precision_at_5']}** "
             f"(слотов {o['n_slots']}) | **{o['auc']}** |")
    L.append(f"| оракул по |r8| (потолок) | | | | | | "
             f"**{o['oracle_by_abs_r8']['precision_at_5']}** (слотов {o['oracle_by_abs_r8']['n_slots']}) | |")
    L += ["", "#### OOF по календарным годам (train-горизонт)", ""]
    for yy, m in o["by_year"].items():
        L.append(f"- {yy}: precision@5 {m['precision_at_5']} (слотов {m['n_slots']}) · "
                 f"label_share {m['label_share']} · n_rows {m['n_rows']}")
    L += [
        "",
        "## Val (2023-09-13..2025-04-23 по split-сегменту; ≤ VAL_END)",
        "",
        f"| метрика | val pooled | оракул по |r8| |",
        "|---|---|---|",
        f"| precision@5 | **{v['precision_at_5']}** (слотов {v['n_slots']}) | "
        f"**{v['oracle_by_abs_r8']['precision_at_5']}** (слотов {v['oracle_by_abs_r8']['n_slots']}) |",
        f"| AUC | **{v['auc']}** (n {v['n_auc']}) | |",
        f"| n_rows | {v['n_rows']} | |",
        "",
        "### Val по календарным годам",
        ""]
    for yy in v["years"]:
        m = v["by_year"][str(yy)]
        L.append(f"- {yy}: precision@5 {m['precision_at_5']} (слотов {m['n_slots']}) · "
                 f"label_share {m['label_share']} · n_rows {m['n_rows']}")
    L += [
        "",
        "## Справочно (S0-оракул) и вердикт",
        "",
        f"- S0 (глобальный q90 = {s0ref['q90_global_pct']} %, train+val): оракул precision@3 "
        f"{s0ref['oracle_global_q90']['precision_at_3']} / @5 {s0ref['oracle_global_q90']['precision_at_5']} "
        f"(n_slots {s0ref['oracle_global_q90']['n_slots']}); label_share {s0ref['label_share_overall']}. "
        f"{s0ref['note']}.",
        f"- **OOF precision@5 = {o['precision_at_5']}** ≥ {b['pre_registered']['precision5_oof']}: "
        f"**{b['precision5_oof_ok']}** · val по годам устойчиво: **{b['val_by_year_ok']}** "
        f"({json.dumps(v['by_year'], ensure_ascii=False)})",
        f"- **Вердикт: {b['verdict']}**",
        f"- Интерпретация: {b['interpretation']}.",
        "",
        "*Ограничения:* метрика — per-slot ранжирование имён по P(y=1) (top-5), слоты с < 5 "
        "кандидатами исключены; GBDT — эталон модели; экономика/книга S2-скора — отдельные следующие "
        "шаги плана.",
    ]
    (out_stem.parent / f"{out_stem.name}.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
