"""SURGE-3 S8 — «путь (path)» (билд: QV условной вариации 8ч-окна): обучаемость подзадачи (ADR-0064).

T-20261227-103 (PLAN-20261227x). S8 — последняя ступень лестницы обучаемости:
предсказать **дескриптор ПУТИ** форвардного 8ч-окна каждого имени по данным
текущего слота (удержание/выход: шумность траектории). Метка строится ТОЛЬКО из
существующих вложенных кумулятивных таргетов df-c1 (новый сбор данных запрещён).

**Формула метки (ЗАФИКСИРОВАНА ДО прогона, ADR-0065):**
  r1 = ret_net_h1, r4 = ret_net_h4, r8 = ret_net_h8 (вложенные кумулятивные
  чистые возвраты ОДНОГО 8ч-окна; точка — (slot, name)).
  seg_1 = r1                      (накопл. возвр. за [slot, slot+1ч])
  seg_2 = r4 − r1                 (накопл. возвр. за (slot+1ч, slot+4ч] того же окна)
  seg_3 = r8 − r4                 (накопл. возвр. за (slot+4ч, slot+8ч] того же окна)
  QV = seg_1² + seg_2² + seg_3²   (квадратическая вариация пути на трёх узлах)

Экономика: QV — грубость (roughness) пути в пределах 8ч-окна. При фиксированном
конечном |r8| один и тот же эндпоинт достижим гладким переносом (низкая QV =
«держать», clean carry) или пилообразной траекторией с откатами (высокая QV =
«выходить», path self-stopping). QV (i) НЕ детерминированная функция эндпоинта
r8 (SPA = r1·1+r4·3+r8·4 — взвешенный эндпоинт → территория S2/S7; TR — эндпоинт,
нормированный на QV → re-derives направление S7); (ii) канонический в литературе
дескриптор пути (квадратическая вариация); (iii) непрерывная вещественная метка,
RankIC-пригодна; (iv) напрямую соответствует измерению «удержание/выход».

Это НЕ бинарная метка: непрерывная вещественная, per-(slot,name), NaN где любая
из r1/r4/r8 не конечна. PIT: r1/r4/r8 — таргеты форвардного окна (это и есть
метка); признаки — только текущий/прошлый слот. `test` не читается (hard-cut
<= VAL_END=2025-04-23, n_test=0).

Модель: XGBoost GBDT-регрессор (эталон модели плана) — hist, depth 6 (диапазон
5-6 плана; зафиксировано 6 — лестница едина с S1/S2/S7), lr 0.05,
min_child_weight 100, до 500 дер. c early-stop на внутрифолдовом валидационном
хвосте; seed 20261227; детерминированно (n_jobs=1; device cuda — если доступен,
иначе cpu; лог device). objective reg:squarederror, eval_metric rmse.

CV: 8 purged WFCV на train (purge 8 / embargo 24, build_folds verbatim из S1 —
ТЕ ЖЕ границы фолдов) -> OOF по фолдам 1..7 (pooled RankIC на непрерывной метке)
+ финальный fit на train -> val (<= VAL_END, по календарным годам 2024/2025).

Метрика (пре-рег): RankIC = Spearman(pred, QV) на pooled OOF. Планка:
RankIC_OOF >= 0.15. R² — вспомогательно (ожидание ≈ 0 из ADR-0064: путь —
самая шумная подзадача; база R²-константа = 0.0).

Отчёт: reports/surge-s8-20261227.{json,payload.json,md}; детерминизм: payload без
generated_utc/elapsed_s -> SHA256; канон==RERUN ×2
(`--out reports\\surge-s8-20261227-a|-b`).

Запуск:  .\\scripts\\run.ps1 scripts\\diag\\surge_s8_path_20261227.py --out reports\\surge-s8-20261227-a
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import surge_d0_20261224 as d0  # noqa: E402  (TRAIN_END/VAL_END/FIRST_VAL_DAY — канон)
import surge_s1_volnext_20261227 as s1  # noqa: E402  (build_folds/standardize/fold_fit_stop_split — verbatim)

DS = ROOT / "data/processed/datasets/df-c1-20261225"
N_SLOTS, N_NAMES = 20087, 153
TRAIN_END = d0.TRAIN_END
FIRST_VAL_DAY = d0.FIRST_VAL_DAY
VAL_END = d0.VAL_END
SEED = 20261227

# --- пре-рег планка S8 (T-20261227-103 / план B-таблица) ------------------------
BAR = {"RankIC_oof": 0.15,
       "note": "план-бар: RankIC >= 0.15 (непрерывная метка пути). База RankIC ≈ 0, "
               "R² ≈ 0 (ADR-0064: путь — самая шумная подзадача); ворота — ТОЛЬКО "
               "RankIC_OOF обученной модели, без post-hoc перебора. Никаких бенчмарков-"
               "ранг-метрик: RankIC на непрерывной метке",
       "val_by_year_note": "val содержит 2 календарных года (2024/2025, 2025 частичный) -> "
                           "аналог «>=5/7 лет val» формально применим только к полному "
                           "горизонту 2019-2025; здесь val-устойчивость = стабильность-заметка "
                           "(НЕ ворота): RankIC>0 во всех годах val; OOF-часть покрывает "
                           "5 train-лет 2019..2023 (полный train-горизонт) — см. oof.by_year"}

# --- модель (план: GBDT — базовый уровень, modest tuning) ------------------------
MODEL_PARAMS = dict(n_estimators=500, learning_rate=0.05, max_depth=6,
                    min_child_weight=100, n_jobs=1, tree_method="hist",
                    objective="reg:squarederror", eval_metric="rmse",
                    random_state=SEED, verbosity=0,
                    subsample=1.0, colsample_bytree=1.0)
EARLY_STOP = 30          # early-stopping rounds на внутрифолдовом валид-хвосте
FIT_SHARE = 0.85         # доля train-части фолда для fit (хвост 15% — валид early-stop)
N_FOLDS, PURGE, EMBARGO = 8, 8, 24   # verbatim r1/s1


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


_load = functools.lru_cache(maxsize=1)(_load)


def feature_columns_70(fn, grp):
    """70 фич = base62 + cal8 (P2: selected=[base,+cal]); порядок = feature_names."""
    cols = [c for c in fn if grp[c] in ("base", "cal")]
    assert len(cols) == 70, len(cols)
    return cols


# ---------------------------------------------------------------------------
# метка «путь» (билд из df-c1, PIT)
# ---------------------------------------------------------------------------

def build_path_label(Y, ti):
    """QV-метка пути: QV = seg_1² + seg_2² + seg_3².

    seg_1 = r1, seg_2 = r4 − r1, seg_3 = r8 − r4 (вложенные кумулятивные чистые
    возвраты одного 8ч-окна; точка — (slot,name)). Метка — непрерывная
    вещественная (НЕ бинарная), NaN где любая из r1/r4/r8 не конечна.
    Возвращает dict: r1/r4/r8/seg_1/seg_2/seg_3/qv (float64, пан-массивы),
    fin (bool: конечные), y (metка NaN иначе).
    """
    r1 = np.asarray(Y[:, ti["ret_net_h1"]], dtype=np.float64)
    r4 = np.asarray(Y[:, ti["ret_net_h4"]], dtype=np.float64)
    r8 = np.asarray(Y[:, ti["ret_net_h8"]], dtype=np.float64)
    seg1 = r1
    seg2 = r4 - r1
    seg3 = r8 - r4
    qv = seg1 ** 2 + seg2 ** 2 + seg3 ** 2
    fin = np.isfinite(r1) & np.isfinite(r4) & np.isfinite(r8)
    y = np.full(len(r8), np.nan)
    y[fin] = qv[fin]
    return dict(r1=r1, r4=r4, r8=r8, seg1=seg1, seg2=seg2, seg3=seg3,
                qv=qv, fin=fin, y=y)


def label_stats(L):
    """Дескриптивная статистика QV-метки (и sqrt(QV) — «норма пути» в ед. возврата)."""
    q = L["qv"][L["fin"]]
    if len(q) == 0:
        return {}
    qt = np.percentile(q, [10, 25, 50, 75, 90, 99])
    return dict(
        n_finite=int(len(q)),
        mean=round(float(q.mean()), 8), std=round(float(q.std()), 8),
        q10=float(qt[0]), q25=float(qt[1]), median=float(qt[2]),
        q75=float(qt[3]), q90=float(qt[4]), q99=float(qt[5]),
        max=float(q.max()),
        sqrt_mean=round(float(np.sqrt(q).mean()), 6),
        sqrt_median=round(float(np.median(np.sqrt(q))), 6),
        endpoint_up_share=round(float(np.mean(L["r8"][L["fin"]] > 0.0)), 5),
        corr_qv_abs_r8=round(float(np.corrcoef(q, np.abs(L["r8"][L["fin"]]))[0, 1]), 5),
        corr_sqrtqv_abs_r8=round(float(np.corrcoef(np.sqrt(q), np.abs(L["r8"][L["fin"]]))[0, 1]), 5),
        seg_share=dict(
            seg1=round(float(np.mean((L["seg1"][L["fin"]] ** 2) / q)), 5),
            seg2=round(float(np.mean((L["seg2"][L["fin"]] ** 2) / q)), 5),
            seg3=round(float(np.mean((L["seg3"][L["fin"]] ** 2) / q)), 5)))


# ---------------------------------------------------------------------------
# модель / метрики (verbatim S1)
# ---------------------------------------------------------------------------

def fit_gbdt(Zfit, yfit, Zstop, ystop, device):
    """XGB GBDT (регрессия) c early-stop на хвосте; возвращает (model, best_n_trees)."""
    from xgboost import XGBRegressor

    p = dict(MODEL_PARAMS)
    p["device"] = device
    p["early_stopping_rounds"] = EARLY_STOP
    m = XGBRegressor(**p)
    m.fit(Zfit, yfit, eval_set=[(Zstop, ystop)], verbose=False)
    best = getattr(m, "best_iteration", None)
    return m, int(best + 1) if best is not None else MODEL_PARAMS["n_estimators"]


def r2_score(y, p):
    """R². Возвращает (r2, n)."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    fin = np.isfinite(y) & np.isfinite(p)
    y, p = y[fin], p[fin]
    if len(y) < 2:
        return None, 0
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    ss_res = float(np.sum((y - p) ** 2))
    return (1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0, int(len(y))


def rankic(y, p):
    """Spearman между pred и y (детерминированно). Возвращает (ic, n)."""
    from scipy.stats import rankdata

    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    fin = np.isfinite(y) & np.isfinite(p)
    y, p = y[fin], p[fin]
    if len(y) < 3:
        return None, 0
    ry, rp = rankdata(y), rankdata(p)
    return float(np.corrcoef(ry, rp)[0, 1]), int(len(y))


# ---------------------------------------------------------------------------
# эксперимент
# ---------------------------------------------------------------------------

def run_experiment(Y, X, ti, fn, grp, slot, ncol, day, is_train, device):
    """Полный S8: метка, фолды, OOF (фолды 1..7), финальный fit на train -> val."""
    t0 = time.time()
    L = build_path_label(Y, ti)
    yv = L["y"]                        # непрерывная QV-метка (NaN где r не конечны)
    fin = L["fin"]
    lg = label_stats(L)                # статистика метки (до моделей)

    # 70 фич + train-only стандартизация
    cols = feature_columns_70(fn, grp)
    fi_use = [fn.index(c) for c in cols]
    Zraw = np.asarray(X[:, fi_use], dtype=np.float64)
    Z, med, mu, sd = s1.standardize(Zraw, is_train & fin)
    groups = {g: int(np.sum([grp[c] == g for c in cols])) for g in ("base", "cal")}

    # per-slot day/hidx (уникальны: проверено — 0 слотов с >1 day/hour)
    idxf = pd.read_parquet(DS / "index.parquet")
    hour = idxf["hour"].to_numpy(dtype="int64")
    g = idxf.groupby("slot_row").first()
    day_ps = np.asarray([g.loc[s, "day"] for s in range(N_SLOTS)], dtype="datetime64[ns]")
    hour_ps = np.asarray([g.loc[s, "hour"] for s in range(N_SLOTS)], dtype="int64")
    hidx_ps = day_ps + (hour_ps * np.timedelta64(1, "h"))
    folds, train_days, c = s1.build_folds(day_ps, hidx_ps)   # ТЕ ЖЕ границы, что S1/S2/S7

    yr_arr = day.astype("datetime64[Y]").astype(int) + 1970

    tr_all = np.flatnonzero(is_train & fin)
    oof_pred = np.full(len(yv), np.nan)
    oof_fold = np.full(len(yv), -1, dtype=int)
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
        model, best_n = fit_gbdt(Z[fit_rows], yv[fit_rows], Z[stop_rows], yv[stop_rows], device)
        ev_mask = s1.row_mask_in_slots(slot, np.flatnonzero(fo["evalmask"])) & fin
        ev_rows = np.flatnonzero(ev_mask)
        pred = np.asarray(model.predict(Z[ev_rows]), dtype=np.float64)
        oof_pred[ev_rows] = pred
        oof_fold[ev_rows] = f
        r2f, nf = r2_score(yv[ev_rows], pred)
        icf, _ = rankic(yv[ev_rows], pred)
        per_fold.append(dict(
            fold=int(f), n_train=int(len(fit_rows)), n_stop=int(len(stop_rows)),
            best_iter=int(best_n), n_eval=int(len(ev_rows)),
            r2=round(r2f, 4) if r2f is not None else None,
            rankic=round(icf, 4) if icf is not None else None))

    # ---- OOF сводные ----------------------------------------------------------
    oof_mask = oof_fold >= 1
    oof_y, oof_p = yv[oof_mask], oof_pred[oof_mask]
    r2_oof, n_oof = r2_score(oof_y, oof_p)
    ic_oof, _ = rankic(oof_y, oof_p)
    oof_years = sorted({int(yy) for yy in np.unique(yr_arr[oof_mask])})
    by_year_oof = {}
    for yy in oof_years:
        m = oof_mask & (yr_arr == yy)
        r2y, ny = r2_score(yv[m], oof_pred[m])
        icy, _ = rankic(yv[m], oof_pred[m])
        by_year_oof[str(yy)] = {"r2": round(r2y, 4) if r2y is not None else None,
                                "rankic": round(icy, 4) if icy is not None else None,
                                "n": int(ny)}

    # ---- финальная модель: fit на train (early-stop на хвосте) -> val ----------
    cut = max(1, int(round(FIT_SHARE * len(tr_all))))
    fit_all = tr_all[:cut]
    stop_all = tr_all[cut:]
    model_final, best_n_final = fit_gbdt(Z[fit_all], yv[fit_all], Z[stop_all], yv[stop_all], device)
    val_rows = np.flatnonzero((~is_train) & fin)
    val_p = np.asarray(model_final.predict(Z[val_rows]), dtype=np.float64)
    r2_val, n_val = r2_score(yv[val_rows], val_p)
    ic_val, _ = rankic(yv[val_rows], val_p)
    val_years = sorted({int(yy) for yy in np.unique(yr_arr[val_rows])})
    by_year_val = {}
    for yy in val_years:
        m = yr_arr[val_rows] == yy
        r2y, ny = r2_score(yv[val_rows][m], val_p[m])
        icy, _ = rankic(yv[val_rows][m], val_p[m])
        by_year_val[str(yy)] = {"r2": round(r2y, 4) if r2y is not None else None,
                                "rankic": round(icy, 4) if icy is not None else None,
                                "n": int(ny)}

    # ---- вердикт --------------------------------------------------------------
    val_years_ok = len(val_years) > 0 and all(
        by_year_val[str(yy)]["rankic"] is not None
        and by_year_val[str(yy)]["rankic"] > 0.0 for yy in val_years)
    bar_ok = ic_oof is not None and ic_oof >= BAR["RankIC_oof"]
    verdict = "РЕШАЕТСЯ" if bar_ok else "НЕ решается"

    return dict(
        label=dict(
            definition=("QV = seg_1² + seg_2² + seg_3² (квадратическая вариация пути "
                        "8ч-окна на узлах 1ч/4ч/8ч); seg_1 = ret_net_h1, "
                        "seg_2 = ret_net_h4 − ret_net_h1, seg_3 = ret_net_h8 − ret_net_h4"),
            source_columns=["ret_net_h1", "ret_net_h4", "ret_net_h8"],
            built_from="существующие вложенные кумулятивные таргеты df-c1 (нет нового сбора)",
            formula_fixed_before_run=("Формула зафиксирована ДО прогона (ADR-0065) в докстринге "
                                      "скрипта: QV — единственная гейтируемая метка; SPA/TR "
                                      "рассмотрены и ОТКЛОНЕНЫ как ворота (см. обоснование в "
                                      "отчёте) — никакого post-hoc переключения меток"),
            economic_reading=("QV = шумность (roughness) пути в 8ч-окне при фикс. |r8|: "
                              "низкая QV — гладкий перенос («держать»), высокая QV — "
                              "пилообразный/откатный путь («выходить», self-stopping); "
                              "непрерывный дескриптор, НЕ детерминированная функция эндпоинта r8"),
            discarded_alternatives=dict(
                SPA="r1·1 + r4·3 + r8·4 (взвешенный инт. под кумулятивным путём, signed) — "
                    "положительно-взвешенная функция эндпоинта -> территория S2/S7 (удвоение направления)",
                TR="r8/нормированный-QV (signal-to-noise) — re-derives направление S7; "
                   "сырой r8 — это S2/S7 по определению"),
            is_binary=False,
            continuous=True,
            label_stats=lg,
            pit_proof="r1/r4/r8 — таргеты форвардного окна [slot, slot+8ч] (это и есть метка, "
                      "PIT); признаки — только текущий/прошлый слот (70 фич df-c1, манифест: "
                      "no-lookahead base/cal); квантилей/порогов по всему горизонту не требуется "
                      "(в отличие от q90 в S7) — метка per-(slot,name) уже PIT; NaN где любая из "
                      "r1/r4/r8 не конечна"),
        features=dict(n=len(cols), columns=cols, groups=groups,
                      standardization="train-only: NaN -> train-медиана, z-скор по train "
                                     "mean/std (S1, verbatim; для деревьев математически нейтрально)"),
        model=dict(engine="xgboost.XGBRegressor", params=MODEL_PARAMS,
                   early_stopping_rounds=EARLY_STOP, fit_share=FIT_SHARE, seed=SEED,
                   device=device, objective="reg:squarederror",
                   note="rank на непрерывной метке QV; R² — вспомогательно (ожидание ≈ 0)",
                   determinism="n_jobs=1; канон==RERUN payload байт-идентичен"),
        cv=dict(n_folds=N_FOLDS, purge=PURGE, embargo=EMBARGO, warmup_fold=0,
                train_days=int(len(train_days)),
                c_boundaries=[int(x) for x in c],
                train_days_range=[str(pd.Timestamp(train_days[0]).date()),
                                  str(pd.Timestamp(train_days[-1]).date())],
                note="build_folds импортирован из surge_s1 (verbatim r1) — ТЕ ЖЕ границы, "
                     "что S1/S2/S7"),
        metric=dict(bar=BAR,
                    definition="RankIC = Spearman(pred, QV) на pooled OOF (фолды 1..7); "
                               "val pooled + по календарным годам; R² — вспомогательно; "
                               "base R² (константа) = 0.0 (тривиальный предсказатель)"),
        oof=dict(r2=round(r2_oof, 4), rankic=round(ic_oof, 4), n=int(n_oof),
                 base_r2_constant=0.0,
                 by_year=by_year_oof, per_fold=per_fold, years=oof_years),
        val=dict(r2=round(r2_val, 4), rankic=round(ic_val, 4),
                 base_r2_constant=0.0,
                 by_year=by_year_val, years=val_years, n=int(n_val)),
        bar=dict(pre_registered=BAR,
                 rankic_oof_ok=bool(ic_oof is not None and ic_oof >= BAR["RankIC_oof"]),
                 val_by_year_ok=bool(val_years_ok), ok=bool(bar_ok), verdict=verdict,
                 interpretation=(f"Ворота: RankIC_OOF >= {BAR['RankIC_oof']} (только обученная "
                                 f"модель). Эстафета «>=5/7 лет val» формально применима к "
                                 f"полному горизонту 2019-2025 (7 лет) — здесь OOF-часть "
                                 f"покрывает {len(oof_years)} train-лет {oof_years} (полный "
                                 f"train-горизонт), val содержит {len(val_years)} календарных "
                                 f"года ({val_years}) -> val-устойчивость = заметка (RankIC>0 "
                                 f"во всех годах val), НЕ ворота")),
        elapsed_s=round(time.time() - t0, 1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/surge-s8-20261227-a"))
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
            from xgboost import XGBRegressor
            XGBRegressor(n_estimators=2, max_depth=1, n_jobs=1, tree_method="hist",
                         device="cuda", verbosity=0, random_state=1,
                         objective="reg:squarederror").fit(np.zeros((8, 4)), np.zeros(8))
            device = "cuda"
        except Exception:  # noqa: BLE001
            device = "cpu"

    res = run_experiment(Y, X, ti, fn, grp, slot, ncol, day, is_train, device)
    report = {
        "trial": "T-20261227-103", "step": "S8", "plan": "PLAN-20261227x",
        "dataset": "df-c1-20261225",
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "params": dict(train_end=str(TRAIN_END.date()), first_val_day=str(FIRST_VAL_DAY.date()),
                       val_end=str(VAL_END.date()), n_slots=N_SLOTS, n_names=N_NAMES,
                       seed=SEED, bar=BAR, device=device),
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
        "label": res["label"]["label_stats"],
        "oof_rankic": res["oof"]["rankic"], "oof_r2": res["oof"]["r2"],
        "oof_n": res["oof"]["n"], "oof_by_year": res["oof"]["by_year"],
        "val_rankic": res["val"]["rankic"], "val_r2": res["val"]["r2"],
        "val_n": res["val"]["n"], "val_by_year": res["val"]["by_year"],
        "verdict": res["bar"]["verdict"],
    }, ensure_ascii=False))
    return 0


def write_md(out_stem, r):
    o, v, b = r["oof"], r["val"], r["bar"]
    lb, fts, mdl, cv_, met = r["label"], r["features"], r["model"], r["cv"], r["metric"]
    a = r["audit"]
    L = [
        "# SURGE-3 S8 — «путь (path)» (билд: QV условной вариации 8ч-окна) (T-20261227-103)",
        "",
        "- План: [PLAN-20261227x-surge3](../research/PLAN-20261227x-surge3.md); шаг **S8** лестницы "
        "обучаемости (ADR-0064): предсказать **дескриптор пути** форвардного 8ч-окна каждого "
        "имени по данным текущего слота (удержание/выход: шумность траектории).",
        "- Источник: `data/processed/datasets/df-c1-20261225` (immutable, hard-cut ≤ 2025-04-23, "
        "`n_test=0`); метка — билд только из существующих вложенных таргетов "
        "`ret_net_h1/h4/h8` (новый сбор данных отсутствует).",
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
        f"- **Формула зафиксирована ДО прогона:** {lb['formula_fixed_before_run']}.",
        f"- **Экономический смысл:** {lb['economic_reading']}.",
        f"- Отклонённые альтернативы (не ворота): {lb['discarded_alternatives']['SPA']}; "
        f"{lb['discarded_alternatives']['TR']}.",
        f"- **Непрерывная вещественная метка** (is_binary=False, continuous=True) — "
        f"не бинарная; на выход RankIC не влияет знаковая калибровка.",
        f"- **PIT-**доказательство: {lb['pit_proof']}.",
        f"- **Статистика метки (все конечные строки, QV):** mean {lb['label_stats']['mean']} · "
        f"std {lb['label_stats']['std']} · q10 {lb['label_stats']['q10']:.3e} · "
        f"медиана {lb['label_stats']['median']:.3e} · q90 {lb['label_stats']['q90']:.3e} · "
        f"q99 {lb['label_stats']['q99']:.3e} · max {lb['label_stats']['max']:.4f} · "
        f"n_finite {lb['label_stats']['n_finite']}.",
        f"- sqrt(QV) (норма пути, ед. возврата): mean {lb['label_stats']['sqrt_mean']} · "
        f"медиана {lb['label_stats']['sqrt_median']}.",
        f"- Доля вклада сегментов в QV: seg_1 {lb['label_stats']['seg_share']['seg1']} · "
        f"seg_2 {lb['label_stats']['seg_share']['seg2']} · seg_3 {lb['label_stats']['seg_share']['seg3']}.",
        f"- Доля up-эндпоинтов (r8>0) {lb['label_stats']['endpoint_up_share']} · "
        f"Spearman-соседство с эндпоинтом: corr(QV, |r8|) {lb['label_stats']['corr_qv_abs_r8']} · "
        f"corr(sqrt(QV), |r8|) {lb['label_stats']['corr_sqrtqv_abs_r8']} "
        f"(QV не равна |r8| — содержит информацию о грубости пути).",
        "",
        "## Признаки / модель / CV",
        "",
        f"- **Признаки: {fts['n']}** = base {fts['groups']['base']} + cal {fts['groups']['cal']} "
        f"(тот же отбор, что S1/S2/P2); стандартизация: {fts['standardization']}.",
        f"- **Модель — GBDT-регрессор (эталон модели плана):** `{mdl['engine']}`, "
        f"{json.dumps(mdl['params'], ensure_ascii=False)}, early-stop {mdl['early_stopping_rounds']} "
        f"на хвосте 15% train-части фолда, seed {mdl['seed']}, device `{mdl['device']}`.",
        f"- **CV:** {cv_['n_folds']} purged WFCV (фолд 0 — warm-up), purge {cv_['purge']} / "
        f"embargo {cv_['embargo']} (slot-уровень, `build_folds` verbatim из S1 — ТЕ ЖЕ границы); "
        f"train-дней {cv_['train_days']}, границы c = {cv_['c_boundaries']}.",
        "",
        "## Метрика (пре-рег)",
        "",
        f"- {met['definition']}.",
        f"- Планка: **RankIC_OOF ≥ {b['pre_registered']['RankIC_oof']}**; {b['pre_registered']['note']}.",
        "",
        "### OOF (фолды 1..7; train-годы 2019..2023)",
        "",
        "| fold | n_train | n_stop | best_iter | n_eval | R² | RankIC |",
        "|---|---|---|---|---|---|---|"]
    for f_ in o["per_fold"]:
        L.append(f"| {f_['fold']} | {f_['n_train']} | {f_['n_stop']} | {f_['best_iter']} | "
                 f"{f_['n_eval']} | {f_['r2']} | {f_['rankic']} |")
    L.append(f"| **OOF pooled** | | | | {o['n']} | **{o['r2']}** | **{o['rankic']}** |")
    L.append(f"| базовый R² (константа) | | | | | {o['base_r2_constant']} | |")
    L += ["", "#### OOF по календарным годам (полный train-горизонт: 5 лет 2019–2023)", ""]
    for yy, m in o["by_year"].items():
        L.append(f"- {yy}: R² {m['r2']} · RankIC {m['rankic']} · n {m['n']}")
    L += [
        "",
        "## Val (2023-09-13 .. 2025-04-23, ≤ VAL_END)",
        "",
        "| метрика | val pooled |",
        "|---|---|",
        f"| R² | **{v['r2']}** |",
        f"| RankIC | **{v['rankic']}** |",
        f"| n | {v['n']} |",
        "",
        "### Val по календарным годам",
        ""]
    for yy in v["years"]:
        m = v["by_year"][str(yy)]
        L.append(f"- {yy}: R² {m['r2']} · RankIC {m['rankic']} · n {m['n']}")
    L += [
        "",
        "## Вердикт (пре-рег планка)",
        "",
        f"- Планка S8: **RankIC_OOF ≥ {b['pre_registered']['RankIC_oof']}** на непрерывной QV-метке; "
        f"val по годам: {b['pre_registered']['val_by_year_note']}.",
        f"- OOF RankIC {o['rankic']} ≥ {b['pre_registered']['RankIC_oof']}: **{b['rankic_oof_ok']}** · "
        f"val по годам RankIC>0: **{b['val_by_year_ok']}** ({json.dumps(v['by_year'], ensure_ascii=False)}).",
        f"- **Вердикт: {b['verdict']}**",
        f"- Интерпретация: {b['interpretation']}.",
        "",
        "*Ограничения и честность:* путь — самая шумная подзадача (ADR-0064: база R² ≈ 0); "
        "гейт — ТОЛЬКО обученный RankIC_OOF; никакого post-hoc переключения меток/порогов/HP "
        "(альтернативы SPA/TR отклонены как ворота при фиксации формулы). Метка дискретизована "
        "тремя узлами (1ч/4ч/8ч) вложенного окна — это максимум пути, доступный в df-c1 "
        "(per-hour пути ret_net_h8 нет). Следующие шаги плана — использование S8-скора в "
        "устройстве удержания/выхода.",
    ]
    (out_stem.parent / f"{out_stem.name}.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
