"""SURGE-3 S6 — «magnitude_8» (существующая метка df-c1): обучаемость (ADR-0064).

T-20261227-103 (PLAN-20261227x). S6 — ступень лестницы обучаемости на СУЩЕСТВУЮЩЕЙ
метке df-c1 `magnitude_8` (бинарная; нового сбора данных нет, построение не требуется):
  S6: `magnitude_8` (бинарная; доля 1 ≈ 0.546 по S0 — классы ~сбалансированы) —
      XGBClassifier (binary:logistic, scale_pos_weight=1.0 — дефолт, НЕ меняем,
      документируем; ДОПОЛНИТЕЛЬНО robustness-вариант spw = n_neg/n_pos по train, PIT),
      метрика AUC (Mann–Whitney) на pooled OOF; планка «решается»: AUC_OOF ≥ 0.55.

Общий пайплайн (verbatim S3/S4 — идентичная форма: существующий бинарный таргет):
строки = все конечные строки df-c1; 70 фич = base62 + cal8 (P1/P2 selected),
train-only стандартизация; 8 purged WFCV verbatim (build_folds из S1/r1, purge 8 /
embargo 24, фолд 0 — warm-up) -> pooled OOF по фолдам 1..7 + финальный fit на train ->
val (≤ VAL_END, по календарным годам). Модель — GBDT, hist, depth 6 (диапазон 5-6
плана; зафиксировано 6 — то же, что S1/S2/S3/S4, лестница едина), lr 0.05,
min_child_weight 100, до 500 дер. c early-stop на внутрифолдовом хвосте 15 %;
seed 20261227, n_jobs=1, детерминированно; device — cuda если доступен (логируется).

val по годам: 2 календарных года {2024, 2025}; аналог «>=5/7 лет val» — требуем
AUC > 0.5 в ОБОИХ (стабильность-заметка, НЕ гейт; гейт — только планка на OOF:
AUC_OOF ≥ 0.55). Вердикт «РЕШАЕТСЯ/НЕ» — ТОЛЬКО по обученной модели (ADR-0064).

Отчёт: reports/surge-s6-20261227.{json,payload.json,md}; детерминизм: payload без
generated_utc/elapsed_s -> SHA256; канон==RERUN ×2 (`--out ...-a` / `...-b`).

Запуск:  .\\scripts\\run.ps1 scripts\\diag\\surge_s6_magnitude_20261227.py --out reports\\surge-s6-20261227-a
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

# --- пре-рег планка S6 (T-20261227-103 / план B-таблица) ------------------------
BAR = {"auc_oof": 0.55,
       "note": "доля 1 = 0.546 (S0) — классы ~сбалансированы; scale_pos_weight=1.0 "
               "(дефолт, документируем как фиксированную константу)",
       "val_by_year_note": "val содержит 2 календарных года (2024, 2025); аналог "
                           "«>=5/7 лет val»: требуем AUC>0.5 во ВСЕХ них "
                           "(стабильность-заметка, НЕ гейт; гейт — AUC_OOF ≥ 0.55)"}

# --- модель (план: GBDT-классификатор — базовый уровень, один семейство) -------
MODEL_PARAMS_COMMON = dict(n_estimators=500, learning_rate=0.05, max_depth=6,
                           min_child_weight=100, n_jobs=1, tree_method="hist",
                           random_state=SEED, verbosity=0,
                           subsample=1.0, colsample_bytree=1.0)
EARLY_STOP = 30          # early-stopping rounds на внутрифолдовом валид-хвосте
FIT_SHARE = 0.85         # доля train-части фолда для fit (хвост 15% — валид early-stop)
N_FOLDS, PURGE, EMBARGO = 8, 8, 24   # verbatim r1/s1

SPW = 1.0                # primary: near-balanced (доля 1 ≈ 0.546) — дефолт, не меняем
SPW_NOTE = ("доля 1 ≈ 0.546 (S0) — классы ~сбалансированы; scale_pos_weight=1.0 "
            "(фиксированная константа, документирована). Дополнительно — robustness "
            "вариант spw_bal = n_neg/n_pos по TRAIN-строкам (PIT, единая константа): "
            "планка (гейт) считается ТОЛЬКО по primary spw=1.0.")
S0_REF = {"share1_overall": 0.54622, "share1_train": 0.5399, "share1_val": 0.56788}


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


def _year_of(dayx):
    return dayx.astype("datetime64[Y]").astype(int) + 1970


# ---------------------------------------------------------------------------
# модель / CV (verbatim S1/S2/S3/S4: build_folds, fold_fit_stop_split,
# row_mask_in_slots, auc_binary)
# ---------------------------------------------------------------------------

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


def _predict_p1(model, Zrows):
    pr = np.asarray(model.predict_proba(Zrows), dtype=np.float64)
    return pr[:, 1]


# ---------------------------------------------------------------------------
# эксперимент: S6 (primary spw=1.0 + robustness spw_bal) в одном проходе
# ---------------------------------------------------------------------------

def run_experiment(Y, X, ti, fn, grp, slot, ncol, day, is_train, device):
    """Полный S6: данные, фолды, OOF (фолды 1..7), финальный fit -> val.

    Два варианта spw (одинаковые фолды/фичи/стандартизация/структура model.fit ->
    кандидат==RERUN детерминирован), primary (гейт) = spw=1.0.
    """
    t0 = time.time()

    # --- таргет (существующая метка df-c1; без построения) ----------------------
    y = np.asarray(Y[:, ti["magnitude_8"]], dtype=np.float64)
    fin = np.isfinite(y)
    uniq = np.unique(y[fin])
    assert set(float(v) for v in uniq) == {0.0, 1.0}, \
        f"magnitude_8 должен быть бинарным, получено {uniq}"
    shares = {
        "overall": round(float(np.mean(y[fin])), 5),
        "train": round(float(np.mean(y[fin & is_train])), 5),
        "val": round(float(np.mean(y[fin & ~is_train])), 5),
    }
    n_pos_train = int((y[fin & is_train] == 1.0).sum())
    n_neg_train = int((y[fin & is_train] == 0.0).sum())
    spw_bal = n_neg_train / n_pos_train      # robustness (PIT, train-only)
    variants = {"spw": (SPW, "primary (гейт)"),
                "spw_bal": (float(spw_bal), "robustness (n_neg/n_pos по train, PIT)")}

    # --- 70 фич (base62 + cal8) + train-only стандартизация ----------------------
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

    # --- структура OOF для обоих вариантов ---------------------------------------
    tr_all = np.flatnonzero(is_train & fin)
    oof_p = {k: np.full(len(y), np.nan) for k in variants}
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
        ev_mask = s1.row_mask_in_slots(slot, np.flatnonzero(fo["evalmask"])) & fin
        ev_rows = np.flatnonzero(ev_mask)
        rec = dict(fold=int(f), n_train=int(len(fit_rows)), n_stop=int(len(stop_rows)),
                   n_eval=int(len(ev_rows)),
                   label_share=round(float(np.mean(y[ev_rows])), 4))
        for k, (spwv, _label) in variants.items():
            m, best = fit_binary(Z[fit_rows], y[fit_rows],
                                 Z[stop_rows], y[stop_rows], device, spwv)
            oof_p[k][ev_rows] = _predict_p1(m, Z[ev_rows])
            aucf, _n = s2.auc_binary(y[ev_rows], oof_p[k][ev_rows])
            rec[f"best_iter_{k}"] = int(best)
            rec[f"auc_{k}"] = round(aucf, 4) if aucf is not None else None
        oof_fold[ev_rows] = f
        per_fold.append(rec)

    # ---- OOF pooled (общие строки для обоих вариантов) --------------------------
    oof_mask = oof_fold >= 1
    yr_arr = _year_of(day)
    oof_years = sorted({int(yy) for yy in np.unique(yr_arr[oof_mask])})
    val_rows = np.flatnonzero((~is_train) & fin)
    val_years = sorted({int(yy) for yy in np.unique(yr_arr[val_rows])})
    by_year_oof, by_year_val = {}, {}
    for k in variants:
        by_year_oof[k], by_year_val[k] = {}, {}
    for yy in oof_years:
        m = oof_mask & (yr_arr == yy)
        for k in variants:
            auc_y, _n = s2.auc_binary(y[m], oof_p[k][m])
            by_year_oof[k][str(yy)] = {
                "auc": round(auc_y, 4) if auc_y is not None else None,
                "label_share": round(float(np.mean(y[m])), 4), "n_rows": int(m.sum())}

    # ---- финальный fit на train -> val (pooled + по годам; один проход на вариант) --
    oof_results, val_results = {}, {}
    cut = max(1, int(round(FIT_SHARE * len(tr_all))))
    for k, (spwv, _label) in variants.items():
        auc_oof, n_oof = s2.auc_binary(y[oof_mask], oof_p[k][oof_mask])
        oof_results[k] = {"auc": round(auc_oof, 4) if auc_oof is not None else None,
                          "n": int(n_oof), "spw": float(spwv)}
        m_final, best_final = fit_binary(Z[tr_all[:cut]], y[tr_all[:cut]],
                                         Z[tr_all[cut:]], y[tr_all[cut:]], device, spwv)
        val_p = _predict_p1(m_final, Z[val_rows])
        auc_val, n_val = s2.auc_binary(y[val_rows], val_p)
        val_results[k] = {"auc": round(auc_val, 4) if auc_val is not None else None,
                          "n": int(n_val), "best_iter": int(best_final)}
        for yy in val_years:
            m = yr_arr[val_rows] == yy
            auc_y, _n = s2.auc_binary(y[val_rows][m], val_p[m])
            by_year_val[k][str(yy)] = {
                "auc": round(auc_y, 4) if auc_y is not None else None,
                "label_share": round(float(np.mean(y[val_rows][m])), 4),
                "n_rows": int(m.sum())}

    # ---- вердикт (primary spw=1.0) -------------------------------------------------
    auc_oof_primary = oof_results["spw"]["auc"]
    ok = auc_oof_primary is not None and auc_oof_primary >= BAR["auc_oof"]
    val_ok = len(val_years) > 0 and all(
        by_year_val["spw"][str(yy)]["auc"] is not None
        and by_year_val["spw"][str(yy)]["auc"] > 0.5 for yy in val_years)

    return dict(
        data=dict(
            magnitude_8=dict(
                binary_only=[0.0, 1.0], shares=shares, s0_reference=S0_REF,
                n_finite=int(fin.sum()),
                n_train=int((fin & is_train).sum()), n_val=int((fin & ~is_train).sum()),
                spw=float(SPW), spw_bal=round(float(spw_bal), 4),
                n_pos_train=int(n_pos_train), n_neg_train=int(n_neg_train))),
        features=dict(n=len(cols), columns=cols, groups=groups,
                      standardization="train-only: NaN -> train-медиана, z-скор по train "
                                     "mean/std (S1, verbatim)"),
        model=dict(
            s6=dict(engine="xgboost.XGBClassifier", params=dict(
                MODEL_PARAMS_COMMON, objective="binary:logistic",
                eval_metric="logloss", scale_pos_weight=float(SPW)),
                early_stopping_rounds=EARLY_STOP, fit_share=FIT_SHARE, seed=SEED,
                device=device,
                scale_pos_weight=float(SPW), scale_pos_weight_note=SPW_NOTE,
                determinism="n_jobs=1; канон==RERUN payload байт-идентичен")),
        cv=dict(n_folds=N_FOLDS, purge=PURGE, embargo=EMBARGO, warmup_fold=0,
                train_days=int(len(train_days)),
                c_boundaries=[int(x) for x in c],
                train_days_range=[str(pd.Timestamp(train_days[0]).date()),
                                  str(pd.Timestamp(train_days[-1]).date())],
                note="build_folds импортирован из surge_s1 (verbatim r1) — ТЕ ЖЕ границы, "
                     "что S1/S2/S5"),
        s6=dict(
            label=dict(target="magnitude_8", shares=shares,
                       source="существующая метка df-c1 (нового сбора данных нет; без построения)",
                       pit_proof="таргет hg_d2h1_features — magnitude (|ret|>=ATR-порог) на "
                                 "горизонте 8ч после слота; PIT; все 70 фич df-c1 — causal "
                                 "(манифест: no-lookahead base/cal)"),
            metric=dict(definition="AUC (Mann–Whitney) P(positive) на pooled OOF",
                        bar=BAR),
            oof=dict(
                spw=dict(auc=oof_results["spw"]["auc"], n=oof_results["spw"]["n"],
                         spw=float(SPW), by_year=by_year_oof["spw"],
                         years=oof_years, random_baseline=0.5),
                spw_bal=dict(auc=oof_results["spw_bal"]["auc"],
                             n=oof_results["spw_bal"]["n"],
                             spw=round(float(spw_bal), 4),
                             by_year=by_year_oof["spw_bal"],
                             years=oof_years, random_baseline=0.5),
                n_rows=int(oof_mask.sum()), per_fold=per_fold),
            val=dict(
                spw=dict(auc=val_results["spw"]["auc"], n=val_results["spw"]["n"],
                         best_iter=val_results["spw"]["best_iter"],
                         by_year=by_year_val["spw"], years=val_years,
                         n_rows=int(len(val_rows))),
                spw_bal=dict(auc=val_results["spw_bal"]["auc"],
                             n=val_results["spw_bal"]["n"],
                             best_iter=val_results["spw_bal"]["best_iter"],
                             by_year=by_year_val["spw_bal"], years=val_years,
                             n_rows=int(len(val_rows)))),
            bar=dict(pre_registered=BAR,
                     auc_oof_ok=bool(ok), val_by_year_ok=bool(val_ok),
                     ok=bool(ok),
                     primary="auc на OOF по spw=1.0 (гейт); spw_bal — robustness-справка, "
                             "НЕ гейт",
                     verdict=("РЕШАЕТСЯ" if ok else "НЕ решается"),
                     interpretation=(f"Планка S6 (пре-рег): AUC_OOF ≥ "
                                     f"{BAR['auc_oof']} (доля 1 = 0.546 — классы "
                                     f"~сбалансированы, spw=1.0 не меняем). val-сегмент "
                                     f"реально содержит {len(val_years)} календарных года "
                                     f"({val_years}) -> стабильность-заметка (НЕ гейт): "
                                     f"AUC>0.5 во всех; OOF-часть покрывает {len(oof_years)} "
                                     f"лет train {oof_years}. Гейт — только AUC_OOF "
                                     f"(по spw=1.0)."))),
        elapsed_s=round(time.time() - t0, 1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/surge-s6-20261227-a"))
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
        "trial": "T-20261227-103", "step": "S6", "plan": "PLAN-20261227x",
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
        "data": res["data"], "features": res["features"], "model": res["model"],
        "cv": res["cv"], "s6": res["s6"],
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
        "spw": res["data"]["magnitude_8"]["spw"],
        "spw_bal": res["data"]["magnitude_8"]["spw_bal"],
        "s6_oof_auc_spw": res["s6"]["oof"]["spw"]["auc"],
        "s6_oof_auc_spw_bal": res["s6"]["oof"]["spw_bal"]["auc"],
        "s6_val_auc": res["s6"]["val"]["spw"]["auc"],
        "s6_val_by_year_spw": res["s6"]["val"]["spw"]["by_year"],
        "s6_verdict": res["s6"]["bar"]["verdict"],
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
    m6, s6 = r["model"]["s6"], r["s6"]
    L = [
        "# SURGE-3 S6 — «magnitude_8» (существующая метка df-c1) (T-20261227-103)",
        "",
        "- План: [PLAN-20261227x-surge3](../research/PLAN-20261227x-surge3.md); ступени "
        "лестницы обучаемости (ADR-0064) на **существующих** метках df-c1 — новый сбор данных "
        "отсутствует, построение не требуется.",
        f"- Источник: `data/processed/datasets/df-c1-20261225` (immutable, hard-cut ≤ 2025-04-23, "
        f"`n_test=0`).",
        f"- payload_sha256 = `{r['payload_sha256']}` (без generated_utc/elapsed_s); канон==RERUN ×2.",
        "",
        "## Аудит",
        "| метрика | значение |",
        "|---|---|",
        *_md_audit(a),
        "",
        "## Данные (существующая метка df-c1 — `magnitude_8`)",
        "",
        f"- **magnitude_8:** бинарная {d['magnitude_8']['binary_only']}; доля 1 = "
        f"{d['magnitude_8']['shares']['overall']} overall / {d['magnitude_8']['shares']['train']} "
        f"train / {d['magnitude_8']['shares']['val']} val "
        f"(S0-справка {json.dumps(S0_REF, ensure_ascii=False)}). "
        f"finite n = {d['magnitude_8']['n_finite']} (train {d['magnitude_8']['n_train']} / "
        f"val {d['magnitude_8']['n_val']}).",
        f"- **scale_pos_weight:** primary {d['magnitude_8']['spw']} (дефолт — классы ~сбалансированы); "
        f"robustness spw_bal {d['magnitude_8']['spw_bal']} = n_neg/n_pos по train "
        f"({d['magnitude_8']['n_neg_train']}/{d['magnitude_8']['n_pos_train']}, PIT).",
        "",
        "## Признаки / модель / CV",
        "",
        f"- **Признаки: {fts['n']}** = base 62 + cal 8 (тот же отбор, что S1/S2/P2); "
        f"стандартизация: {fts['standardization']}.",
        f"- **CV:** {cv_['n_folds']} purged WFCV (фолд 0 — warm-up), purge {cv_['purge']} / "
        f"embargo {cv_['embargo']} (slot-уровень, `build_folds` verbatim из S1/R1 — ТЕ ЖЕ "
        f"границы); train-дней {cv_['train_days']}, границы c = {cv_['c_boundaries']}.",
        f"- **Модель:** `{m6['engine']}`, {json.dumps(m6['params'], ensure_ascii=False)}, "
        f"early-stop {m6['early_stopping_rounds']} на хвосте 15% train-части фолда, seed "
        f"{m6['seed']}, device `{m6['device']}`. {m6['scale_pos_weight_note']}",
        f"- **Метрика (пре-рег):** {s6['metric']['definition']}; планка `AUC_OOF ≥ "
        f"{s6['metric']['bar']['auc_oof']}` (доля 1 = 0.546).",
        "",
        "### OOF pooled (фолды 1..7)",
        ""]
    L.append("| fold | n_train | n_stop | best_iter(spw) | best_iter(spw_bal) | n_eval | "
             "label_share | AUC(spw) | AUC(spw_bal) |"
             "\n|---|---|---|---|---|---|---|---|---|")
    for fo in s6["oof"]["per_fold"]:
        L.append(f"| {fo['fold']} | {fo['n_train']} | {fo['n_stop']} | "
                 f"{fo['best_iter_spw']} | {fo['best_iter_spw_bal']} | {fo['n_eval']} | "
                 f"{fo['label_share']} | {fo['auc_spw']} | {fo['auc_spw_bal']} |")
    L.append(f"| **OOF pooled** | | | | | {s6['oof']['n_rows']} | | "
             f"**{s6['oof']['spw']['auc']}** | {s6['oof']['spw_bal']['auc']} |")
    L += [
        f"- **AUC OOF (spw=1.0, гейт) = {s6['oof']['spw']['auc']}** (random baseline 0.5).",
        f"- **AUC OOF (spw_bal, robustness) = {s6['oof']['spw_bal']['auc']}** "
        f"(spw {s6['oof']['spw_bal']['spw']}).",
        "",
        "#### OOF по календарным годам (train-горизонт)",
        ""]
    for yy in s6["oof"]["spw"]["years"]:
        m_spw = s6["oof"]["spw"]["by_year"][str(yy)]
        m_bal = s6["oof"]["spw_bal"]["by_year"][str(yy)]
        L.append(f"- {yy}: AUC(spw) {m_spw['auc']} · AUC(spw_bal) {m_bal['auc']} · "
                 f"label_share {m_spw['label_share']}")
    L += ["", "### Val (2024..2025, ≤ VAL_END)", ""]
    v1, v2 = s6["val"]["spw"], s6["val"]["spw_bal"]
    L.append(f"- **AUC val (spw=1.0) = {v1['auc']}** · robustness AUC val (spw_bal) = "
             f"{v2['auc']} · n_rows {v1['n_rows']}.")
    for yy in v1["years"]:
        L.append(f"- {yy}: AUC(spw) {v1['by_year'][str(yy)]['auc']} · label_share "
                 f"{v1['by_year'][str(yy)]['label_share']}"
                 f" · AUC(spw_bal) {v2['by_year'][str(yy)]['auc']}")
    L += ["", "### Вердикт S6", "",
          f"- Планка: AUC_OOF ≥ {s6['bar']['pre_registered']['auc_oof']}; OOF AUC (spw=1.0) "
          f"{s6['oof']['spw']['auc']} → (✓/✗) `{s6['bar']['auc_oof_ok']}` "
          f"(primary/gate; spw_bal — robustness-справка, НЕ гейт). val-stability "
          f"(заметка): `{s6['bar']['val_by_year_ok']}`.",
          f"- **Вердикт: {s6['bar']['verdict']}**",
          f"- Интерпретация: {s6['bar']['interpretation']}",
          "",
          "*Ограничения:* метрика AUC (Mann–Whitney) — ранжирование на pooled OOF; GBDT — "
          "эталон модели; экономика/порог издержек — отдельные шаги плана (S7/S8, книга); "
          "OOF-часть покрывает train 2019..2023, val — 2024..2025.",
    ]
    (out_stem.parent / f"{out_stem.name}.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
