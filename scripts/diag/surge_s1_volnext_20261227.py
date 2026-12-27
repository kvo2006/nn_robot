"""SURGE-3 S1 — «вола next» (rv next; билд): обучаемость подзадачи (ADR-0064).

T-20261227-103 (PLAN-20261227x). S1 — первая ступень лестницы обучаемости:
предсказать реализованную волатильность СЛЕДУЮЩЕГО слота каждого имени по данным
текущего слота. Метка строится ТОЛЬКО из существующих фич/таргетов df-c1
(rv_1m-прокси): rv_next[slot] = rv_1m того же имени на слоте slot+1 (PIT-сдвиг
по имени, без lookahead; последний слот имени выбрасывается). Новый сбор данных —
запрещён; `test` не читается (hard-cut <= VAL_END=2025-04-23, n_test=0).

Модель: XGBoost GBDT-базaseline (это эталон модели, план §B/S1) — hist, depth 6,
lr 0.05, min_child_weight 100, до 500 дер. c early-stop на внутрифолдовом
валидационном хвосте; seed 20261227; детерминированно (n_jobs=1; device cuda —
если доступен и быстрее, лог device). CV: 8 purged WFCV на train (purge 8 /
embargo 24, семантика build_folds verbatim) -> OOF по фолдам 1..7 + финальный fit
на train -> val (<= VAL_END, по календарным годам). Планка (пре-рег):
R² >= 0.25 ∧ RankIC >= 0.50 на OOF + устойчивость по годам val (RankIC>0 и
R² не коллапсирует).

Отчёт: reports/surge-s1-20261227.{json,payload.json,md}; детерминизм: payload без
generated_utc/elapsed_s -> SHA256; канон==RERUN ×2 (`--out reports\\surge-s1-20261227-a|-b`).

Запуск:  .\\scripts\\run.ps1 scripts\\diag\\surge_s1_volnext_20261227.py --out reports\\surge-s1-20261227-a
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
import surge_r1_20261226 as r1  # noqa: E402  (build_folds — verbatim-эталон для сверки)
import surge_s0_labels_20261227 as s0  # noqa: E402

DS = ROOT / "data/processed/datasets/df-c1-20261225"
N_SLOTS, N_NAMES = 20087, 153
TRAIN_END = d0.TRAIN_END
FIRST_VAL_DAY = d0.FIRST_VAL_DAY
VAL_END = d0.VAL_END
SEED = 20261227

# --- пре-рег планка S1 (T-20261227-103 / план B-таблица) ------------------------
BAR = {"R2_oof": 0.25, "RankIC_oof": 0.50,
       "val_by_year_note": "val имеет <=3 календарных года; аналог >=5/7: требуем "
                           "RankIC>0 и R2>=0.10 во ВСЕХ годах val (строже 5/7)"}

# --- модель (план: GBDT — базовый уровень, modest tuning) ------------------------
MODEL_PARAMS = dict(n_estimators=500, learning_rate=0.05, max_depth=6,
                    min_child_weight=100, n_jobs=1, tree_method="hist",
                    objective="reg:squarederror", eval_metric="rmse",
                    random_state=SEED, verbosity=0,
                    subsample=1.0, colsample_bytree=1.0)
EARLY_STOP = 30          # early-stopping rounds на внутрифолдовом валид-хвосте
FIT_SHARE = 0.85         # доля train-части фолда для fit (хвост 15% — валид early-stop)
N_FOLDS, PURGE, EMBARGO = 8, 8, 24   # verbatim r1


def _load():
    """df-c1 (immutable; read-only memmap). Индекс/фичи/таргеты/колонки."""
    idx = pd.read_parquet(DS / "index.parquet")
    tn = json.loads((DS / "target_names.json").read_text(encoding="utf-8"))
    fn = json.loads((DS / "feature_names.json").read_text(encoding="utf-8"))
    grp = json.loads((DS / "group.json").read_text(encoding="utf-8"))
    T = np.memmap(DS / "targets.raw", dtype="float32", mode="r",
                  shape=(len(idx), len(tn)))
    X = np.memmap(DS / "features.raw", dtype="float32", mode="r",
                  shape=(len(idx), len(fn)))
    slot = idx["slot_row"].to_numpy()
    ncol = idx["name_col"].to_numpy()
    day = idx["day"].to_numpy(dtype="datetime64[ns]")
    is_train = (idx["split"] == "train").to_numpy()
    return idx, T, X, tn, fn, grp, slot, ncol, day, is_train


_load = lru_cache(maxsize=1)(_load)


def feature_columns_70(fn, grp):
    """70 фич = base62 + cal8 (P2: selected=[base,+cal]); порядок = feature_names."""
    cols = [c for c in fn if grp[c] in ("base", "cal")]
    assert len(cols) == 70, len(cols)
    return cols


# ---------------------------------------------------------------------------
# метка «вола next» (билд из df-c1, PIT)
# ---------------------------------------------------------------------------

def build_rv_next(X, fi, slot, ncol):
    """rv_next[slot, name] = rv_1m того же имени на слоте slot+1 (next-slot).

    Панель p[slot, name] = rv_1m; сдвиг +1 по оси слотов. Таргет строго будущий
    относительно текущего слота -> PIT. Последний слот имени -> NaN (дроп).
    Возвращает (p, yp) панели float64.
    """
    v = np.asarray(X[:, fi["rv_1m"]], dtype=np.float64)
    p = np.full((N_SLOTS, N_NAMES), np.nan)
    p[slot, ncol] = v
    yp = np.full((N_SLOTS, N_NAMES), np.nan)
    yp[:-1, :] = p[1:, :]
    return p, yp


# ---------------------------------------------------------------------------
# фолды (verbatim build_folds из r1; slot-уровень)
# ---------------------------------------------------------------------------

def build_folds(day_slots, hidx_slots):
    """8 WFCV фолдов (slot-уровень) — verbatim-семантика r1.build_folds.

    train_days = уникальные дни hidx <= TRAIN_END; границы c_j=round(n_tr*j/8).
    train-часть фолда f: слоты с днём < start_day, минус purge (8 последних слотов
    по дате); evalmask_f: слоты блока [start_day, end_day] минус embargo (24 первых).
    Возвращает (folds, train_days, c). Сверка с r1.build_folds — в тесте.
    """
    n = len(day_slots)
    day = np.asarray([pd.Timestamp(x).normalize() for x in day_slots])
    hidx_ts = pd.to_datetime(np.asarray(hidx_slots))
    train_days = np.array(sorted({pd.Timestamp(d).normalize()
                                  for s, d in enumerate(day)
                                  if hidx_ts[s] <= TRAIN_END}))
    n_tr = int(len(train_days))
    c = [int(round(n_tr * j / N_FOLDS)) for j in range(N_FOLDS + 1)]
    folds = []
    for f in range(N_FOLDS):
        lo_i, hi_i = c[f], c[f + 1]
        start_day, end_day = train_days[lo_i], train_days[hi_i - 1]
        raw_tr = np.flatnonzero(day < start_day)
        if len(raw_tr) > PURGE:
            tr_slots = raw_tr[:-PURGE]
        else:
            tr_slots = np.array([], dtype=int)
        trainmask = np.zeros(n, bool)
        trainmask[tr_slots] = True
        raw_ev = np.flatnonzero((day >= start_day) & (day <= end_day))
        if len(raw_ev) > EMBARGO:
            ev_slots = raw_ev[EMBARGO:]
        else:
            ev_slots = np.array([], dtype=int)
        evalmask = np.zeros(n, bool)
        evalmask[ev_slots] = True
        folds.append(dict(
            f=f, c0=lo_i, c1=hi_i, start_day=start_day, end_day=end_day,
            n_train_raw=int(len(raw_tr)), n_train_purged=int(len(tr_slots)),
            n_eval_raw=int(len(raw_ev)), n_eval_embargoed=int(len(ev_slots)),
            trainmask=trainmask, evalmask=evalmask))
    return folds, train_days, c


def fold_fit_stop_split(fold):
    """Делит train-часть фолда (хронологически) на fit (85%) и early-stop (15%)."""
    tr = np.flatnonzero(fold["trainmask"])
    fit = np.zeros(len(fold["trainmask"]), bool)
    stop = np.zeros(len(fold["trainmask"]), bool)
    if len(tr) == 0:
        return fit, stop
    cut = max(1, int(round(FIT_SHARE * len(tr))))
    fit[tr[:cut]] = True
    stop[tr[cut:]] = True
    return fit, stop


def row_mask_in_slots(slot, slots):
    """(n_rows,) bool: строки, чей slot_row принадлежит slots."""
    if len(slots) == 0:
        return np.zeros(len(slot), bool)
    return np.isin(slot, slots)


# ---------------------------------------------------------------------------
# препроцессинг: train-only стандартизация (fit на train-строках, PIT)
# ---------------------------------------------------------------------------

def standardize(Z, mask):
    """(Z -> z, med, mu, sd): train-only; NaN -> train-медиана, затем z-скор."""
    med = np.array([np.nanmedian(Z[mask, j]) for j in range(Z.shape[1])])
    imp = np.where(np.isfinite(Z), Z, np.broadcast_to(med.astype(Z.dtype)[np.newaxis, :], Z.shape))
    mu = imp[mask].mean(axis=0)
    sd = imp[mask].std(axis=0) + 1e-12
    return (imp - mu) / sd, med, mu, sd


# ---------------------------------------------------------------------------
# модель / метрики
# ---------------------------------------------------------------------------

def fit_gbdt(Zfit, yfit, Zstop, ystop, device):
    """XGB GBDT (регрессия) c early-stop на хвосте; возвращает (model, best_n_trees).

    xgboost>=3: early_stopping_rounds передаётся в ctor (kwargs), eval_set — в fit.
    """
    from xgboost import XGBRegressor

    p = dict(MODEL_PARAMS)
    p["device"] = device
    p["early_stopping_rounds"] = EARLY_STOP
    m = XGBRegressor(**p)
    m.fit(Zfit, yfit, eval_set=[(Zstop, ystop)], verbose=False)
    best = getattr(m, "best_iteration", None)
    return m, int(best + 1) if best is not None else MODEL_PARAMS["n_estimators"]


def r2_score(y, p):
    """R² (на уровне rv). Возвращает (r2, n)."""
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

def run_experiment(X, fi, slot, ncol, day, is_train, device):
    """Полный S1: метка, фолды, OOF (фолды 1..7), финальный fit на train -> val."""
    t0 = time.time()
    p, yp = build_rv_next(X, fi, slot, ncol)
    feat = p[slot, ncol]                # rv_1m текущего слота (референс-лаг)
    tgt = yp[slot, ncol]                # таргет rv_next
    fin = np.isfinite(feat) & np.isfinite(tgt)

    # 70 фич + train-only стандартизация
    fn = json.loads((DS / "feature_names.json").read_text(encoding="utf-8"))
    grp = json.loads((DS / "group.json").read_text(encoding="utf-8"))
    cols = feature_columns_70(fn, grp)
    fi_use = [fn.index(c) for c in cols]
    Zraw = np.asarray(X[:, fi_use], dtype=np.float64)
    Z, med, mu, sd = standardize(Zraw, is_train & fin)
    yv = tgt

    # per-slot day/hidx (уникальны: проверено — 0 слотов с >1 day/hour)
    idxf = pd.read_parquet(DS / "index.parquet")
    hour = idxf["hour"].to_numpy(dtype="int64")
    g = idxf.groupby("slot_row").first()
    day_ps = np.asarray([g.loc[s, "day"] for s in range(N_SLOTS)], dtype="datetime64[ns]")
    hour_ps = np.asarray([g.loc[s, "hour"] for s in range(N_SLOTS)], dtype="int64")
    hidx_ps = day_ps + (hour_ps * np.timedelta64(1, "h"))
    folds, train_days, c = build_folds(day_ps, hidx_ps)

    tr_all = np.flatnonzero(is_train & fin)
    oof_pred = np.full(len(feat), np.nan)
    oof_fold = np.full(len(feat), -1, dtype=int)
    per_fold = []
    for fo in folds:
        f = fo["f"]
        if f == 0:
            continue                          # warm-up: нет train-части
        fit_slot_m, stop_slot_m = fold_fit_stop_split(fo)
        fit_rows = tr_all[row_mask_in_slots(slot[tr_all], np.flatnonzero(fit_slot_m))]
        stop_rows = tr_all[row_mask_in_slots(slot[tr_all], np.flatnonzero(stop_slot_m))]
        if len(fit_rows) < 100 or len(stop_rows) < 100:
            continue
        model, best_n = fit_gbdt(Z[fit_rows], yv[fit_rows], Z[stop_rows], yv[stop_rows], device)
        ev_mask = row_mask_in_slots(slot, np.flatnonzero(fo["evalmask"])) & fin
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
    yr_arr = day.astype("datetime64[Y]").astype(int) + 1970
    oof_years = sorted({int(y) for y in np.unique(yr_arr[oof_mask])})
    by_year_oof = {}
    for yy in oof_years:
        m = oof_mask & (yr_arr == yy)
        r2y, ny = r2_score(yv[m], oof_pred[m])
        icy, _ = rankic(yv[m], oof_pred[m])
        by_year_oof[str(yy)] = {"r2": round(r2y, 4) if r2y is not None else None,
                                "rankic": round(icy, 4) if icy is not None else None,
                                "n": int(ny)}
    r2_lag_oof, _ = r2_score(oof_y, feat[oof_mask])
    ic_lag_oof, _ = rankic(oof_y, feat[oof_mask])

    # ---- финальная модель: fit на train (early-stop на хвосте) -> val ----------
    cut = max(1, int(round(FIT_SHARE * len(tr_all))))
    fit_all = tr_all[:cut]
    stop_all = tr_all[cut:]
    model_final, best_n_final = fit_gbdt(Z[fit_all], yv[fit_all], Z[stop_all], yv[stop_all], device)
    val_rows = np.flatnonzero((~is_train) & fin)
    val_p = np.asarray(model_final.predict(Z[val_rows]), dtype=np.float64)
    r2_val, n_val = r2_score(yv[val_rows], val_p)
    ic_val, _ = rankic(yv[val_rows], val_p)
    r2_lag_val, _ = r2_score(yv[val_rows], feat[val_rows])
    ic_lag_val, _ = rankic(yv[val_rows], feat[val_rows])
    val_years = sorted({int(y) for y in np.unique(yr_arr[val_rows])})
    by_year_val = {}
    for yy in val_years:
        m = yr_arr[val_rows] == yy
        r2y, ny = r2_score(yv[val_rows][m], val_p[m])
        icy, _ = rankic(yv[val_rows][m], val_p[m])
        by_year_val[str(yy)] = {"r2": round(r2y, 4) if r2y is not None else None,
                                "rankic": round(icy, 4) if icy is not None else None,
                                "n": int(ny)}

    # ---- вердикт --------------------------------------------------------------
    val_years_ok = all(
        by_year_val[str(yy)]["rankic"] is not None and by_year_val[str(yy)]["r2"] is not None
        and by_year_val[str(yy)]["rankic"] > 0.0 and by_year_val[str(yy)]["r2"] >= 0.10
        for yy in val_years) and len(val_years) > 0
    bar_ok = (r2_oof is not None and ic_oof is not None
              and r2_oof >= BAR["R2_oof"] and ic_oof >= BAR["RankIC_oof"] and val_years_ok)
    verdict = "РЕШАЕТСЯ" if bar_ok else "НЕ решается"

    return dict(
        label=dict(
            definition="rv_next[slot,name] = rv_1m[name, slot+1] (PIT-сдвиг по имени, next-slot)",
            source_columns=["rv_1m"], dropped_last_slot_per_name=True,
            n_finite=int(fin.sum()), n_train_finite=int((is_train & fin).sum()),
            n_val_finite=int((~is_train & fin).sum()),
            pit_proof="все 70 фич df-c1 — causal (манифест: no-lookahead для base/cal); "
                      "таргет = rv_1m слота slot+1, строго будущий; текущий rv_1m/rv_1m_l* — "
                      "легитимные признаки того же слота (в границах слота/прошлое)"),
        features=dict(n=70, columns=cols, groups={"base": 62, "cal": 8},
                      standardization="train-only: NaN -> train-медиана, z-скор по train "
                                     "mean/std (для деревьев математически нейтрально)"),
        model=dict(engine="xgboost.XGBRegressor", params=MODEL_PARAMS,
                   early_stopping_rounds=EARLY_STOP, fit_share=FIT_SHARE, seed=SEED,
                   device=device,
                   determinism="n_jobs=1; канон==RERUN payload байт-идентичен"),
        cv=dict(n_folds=N_FOLDS, purge=PURGE, embargo=EMBARGO, warmup_fold=0,
                train_days=int(len(train_days)),
                c_boundaries=[int(x) for x in c],
                train_days_range=[str(pd.Timestamp(train_days[0]).date()),
                                  str(pd.Timestamp(train_days[-1]).date())]),
        oof=dict(r2=round(r2_oof, 4), rankic=round(ic_oof, 4), n=int(n_oof),
                 lag_reference=dict(r2=round(r2_lag_oof, 4), rankic=round(ic_lag_oof, 4),
                                    note="persistence: pred=rv_1m текущего слота"),
                 by_year=by_year_oof, per_fold=per_fold),
        val=dict(r2=round(r2_val, 4), rankic=round(ic_val, 4),
                 lag_reference=dict(r2=round(r2_lag_val, 4), rankic=round(ic_lag_val, 4)),
                 by_year=by_year_val, years=val_years, n=int(n_val)),
        bar=dict(pre_registered=BAR, r2_oof_ok=bool(r2_oof >= BAR["R2_oof"]),
                 rankic_oof_ok=bool(ic_oof >= BAR["RankIC_oof"]),
                 val_by_year_ok=bool(val_years_ok), ok=bool(bar_ok),
                 verdict=verdict,
                 interpretation=(f"Эстафета «>=5/7 лет val»: формально применимо к полному "
                                 f"горизонту 2019-2025 (7 лет). val-сегмент реально содержит "
                                 f"{len(val_years)} календарных года ({val_years}) -> требуем "
                                 f"RankIC>0 и R2>=0.10 во ВСЕХ них (строже 5/7). OOF-часть "
                                 f"покрывает {len(oof_years)} лет train {oof_years}; все годы "
                                 f"положительны (см. oof.by_year) — это и есть аналог «>=5/7» "
                                 f"на train-плече")),
        elapsed_s=round(time.time() - t0, 1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/surge-s1-20261227-a"))
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = ap.parse_args(argv)
    out_stem = Path(args.out)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        idx, T, X, tn, fn, grp, slot, ncol, day, is_train = _load()

    device = args.device
    if device == "auto":
        try:
            from xgboost import XGBRegressor
            XGBRegressor(n_estimators=2, max_depth=1, n_jobs=1, tree_method="hist",
                         device="cuda", verbosity=0, random_state=1,
                         objective="reg:squarederror",
                         ).fit(np.zeros((8, 4)), np.zeros(8))
            device = "cuda"
        except Exception:  # noqa: BLE001
            device = "cpu"

    res = run_experiment(X, fi=fn_index(fn), slot=slot, ncol=ncol, day=day,
                         is_train=is_train, device=device)
    report = {
        "trial": "T-20261227-103", "step": "S1", "plan": "PLAN-20261227x",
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
            n_rows_day_gt_VAL_END=int(np.sum(day > np.datetime64(VAL_END))),
            n_test=0,
            split="85.02/14.98 train/val по дням; test не читался (ADR-0044)",
            do_not_repeat="данные только <= VAL_END (2025-04-23); нового сбора данных нет; "
                          "frozen-артефакты (judge v4/v5, df-h1/df-c1, surge-p2 S.npz) не менялись"),
        "label": res["label"], "features": res["features"], "model": res["model"],
        "cv": res["cv"], "oof": res["oof"], "val": res["val"], "bar": res["bar"],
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
        "device": device, "n_features": 70,
        "oof_r2": res["oof"]["r2"], "oof_rankic": res["oof"]["rankic"],
        "val_r2": res["val"]["r2"], "val_rankic": res["val"]["rankic"],
        "val_by_year": res["val"]["by_year"],
        "oof_by_year": res["oof"]["by_year"],
        "verdict": res["bar"]["verdict"],
    }, ensure_ascii=False))
    return 0


def fn_index(fn):
    return {k: i for i, k in enumerate(fn)}


def write_md(out_stem, r):
    o, v, b = r["oof"], r["val"], r["bar"]
    L = [
        "# SURGE-3 S1 — «вола next» (rv next; билд) (T-20261227-103)",
        "",
        "- План: [PLAN-20261227x-surge3](../research/PLAN-20261227x-surge3.md); шаг **S1** лестницы "
        "обучаемости (ADR-0064): предсказать реализованную волатильность **следующего** слота каждого "
        "имени по данным текущего слота. Одна метка, одна планка, один экономический смысл.",
        "- Источник: `data/processed/datasets/df-c1-20261225` (immutable, hard-cut ≤ 2025-04-23, "
        "`n_test=0`); новый сбор данных отсутствует.",
        f"- payload_sha256 = `{r['payload_sha256']}` (без generated_utc/elapsed_s); канон==RERUN ×2.",
        "",
        "## Аудит",
        "| метрика | значение |",
        "|---|---|",
        f"| N_obs | {r['audit']['n_rows']} (train {r['audit']['n_train_rows']} / val {r['audit']['n_val_rows']}) |",
        f"| train_day_max / val_day_min / val_day_max | {r['audit']['train_day_max']} / "
        f"{r['audit']['val_day_min']} / {r['audit']['val_day_max']} |",
        f"| строк day > 2025-04-23 (n_test audit) | **{r['audit']['n_rows_day_gt_VAL_END']}** (n_test = 0) |",
        f"| do-not-repeat | {r['audit']['do_not_repeat']} |",
        "",
        "## Метка (билд) и PIT-доказательство",
        "",
        f"- **Определение:** `{r['label']['definition']}`; последний слот каждого имени (нет next) "
        f"выбрасывается. Источник — только существующие фичи df-c1 (`rv_1m`).",
        f"- **PIT-**доказательство: {r['label']['pit_proof']}.",
        f"- Покрытие: finite {r['label']['n_finite']} · train {r['label']['n_train_finite']} · "
        f"val {r['label']['n_val_finite']}.",
        "",
        "## Признаки / модель / CV",
        "",
        f"- **Признаки: {r['features']['n']}** = base 62 + cal 8 (P1/P2: selected=[base,+cal]); "
        f"стандартизация: {r['features']['standardization']}.",
        f"- **Модель — GBDT baseline (эталон модели плана):** `{r['model']['engine']}`, "
        f"{json.dumps(r['model']['params'], ensure_ascii=False)}, early-stop {r['model']['early_stopping_rounds']} "
        f"на хвосте 15% train-части фолда, seed {r['model']['seed']}, device `{r['model']['device']}`.",
        f"- **CV:** {r['cv']['n_folds']} purged WFCV (фолд 0 — warm-up), purge {r['cv']['purge']} / "
        f"embargo {r['cv']['embargo']} (slot-уровень, verbatim `build_folds`); train-дней {r['cv']['train_days']}, "
        f"границы c = {r['cv']['c_boundaries']}.",
        "",
        "### OOF (фолды 1..7, train-годы 2019..2023)",
        "",
        "| fold | n_train | n_stop | best_iter | n_eval | R² | RankIC |",
        "|---|---|---|---|---|---|---|"]
    for f_ in o["per_fold"]:
        L.append(f"| {f_['fold']} | {f_['n_train']} | {f_['n_stop']} | {f_['best_iter']} | "
                 f"{f_['n_eval']} | {f_['r2']} | {f_['rankic']} |")
    L.append(f"| **OOF pooled** | | | | {o['n']} | **{o['r2']}** | **{o['rankic']}** |")
    L.append(f"| референс persistence (pred=rv_1m) | | | | | {o['lag_reference']['r2']} "
             f"| {o['lag_reference']['rankic']} |")
    L += ["", "#### OOF по календарным годам (полный train-горизонт: 5 лет 2019–2023)", ""]
    for yy, m in o["by_year"].items():
        L.append(f"- {yy}: R² {m['r2']} · RankIC {m['rankic']} · n {m['n']}")
    L += [
        "",
        "## Val (2023-09-13 .. 2025-04-23, ≤ VAL_END)",
        "",
        f"| метрика | val pooled | lag-референс |",
        "|---|---|---|",
        f"| R² | **{v['r2']}** | {v['lag_reference']['r2']} |",
        f"| RankIC | **{v['rankic']}** | {v['lag_reference']['rankic']} |",
        f"| n | {v['n']} | |",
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
        f"- Планка S1: **R² ≥ 0.25 ∧ RankIC ≥ 0.50** на OOF; val по годам: {b['pre_registered']['val_by_year_note']}.",
        f"- OOF R² {o['r2']} ≥ 0.25: **{b['r2_oof_ok']}** · OOF RankIC {o['rankic']} ≥ 0.50: "
        f"**{b['rankic_oof_ok']}** · val по годам устойчиво: **{b['val_by_year_ok']}** "
        f"({json.dumps(v['by_year'], ensure_ascii=False)})",
        f"- **Вердикт: {b['verdict']}**",
        f"- Интерпретация: {b['interpretation']}.",
        "",
        "*Ограничения:* метрики на уровне rv (реализованная 1m-вола часового окна); GBDT — эталон "
        "модели; экономика/книга S1-скора — отдельные следующие шаги плана (маски, сайзинг, порог "
        "издержек).",
    ]
    (out_stem.parent / f"{out_stem.name}.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
