"""B1 — GBDT rank for HARVESTER-1H (PLAN-20261220t, H2, pre-reg T-20261220-69).

Волна H2: OOF-скор двух моделей — B1 (GBDT-rank) и N1 (MLP multitask) — на
train+val с оценкой EV_gross на purged OOF-книге.  Здесь — движок B1 и чистые
helper'ы *селекционного харнесса* (OOF→S-матрица, placebo, FDR, книга судьи),
общие для B1/N1/softTopK (используются ``scripts/diag/hh_h2_models_20261221.py``
и ``tests/test_hh_h2_harness.py``).

B1 — GBDT-ранкер по перекрёстному рангу ``rank_pct_h8`` (query group =
торг-час слот ``slot_row``; только слоты с >= 2 финитными строками).  Заморозка
(пре-рег): lr 0.05, num_leaves 63, min_child_samples 200, subsample 0.8,
colsample 0.8, n_estimators <= 400, БЕЗ раннего стопа по eval (OOF честный).

GPU обязателен (RULES 6).  Штатный pip-билд LightGBM 4.7.0 НЕ содержит GPU
Tree Learner (проверено: ``GPU Tree Learner was not enabled in this build``),
поэтому авто-выбор движка: ``lightgbm`` (device='gpu') если собран с GPU, иначе
``xgboost`` (``rank:pairwise``, ``device='cuda'``, ``tree_method='hist'``) — тот
же класс GBDT-rank на CUDA с маппингом замороженных гиперпараметров
(num_leaves 63 -> max_depth 6, min_child_samples -> min_child_weight 200).
Никакого тихого перехода на CPU: без GPU-движка — fail-fast.
``device='cpu'`` допустим только явно (тесты/короткие проверки).

``test`` >= 2025-04-24 не читается (панель guard в judge; данные hard-cut).
"""
from __future__ import annotations

import numpy as np

from nn_robot.models.tcn_v3 import cuda_available_torch

# ---------------------------------------------------------------------------
# frozen B1 hyper-parameters (pre-reg T-20261220-69; do not tune)
# ---------------------------------------------------------------------------

LR = 0.05
NUM_LEAVES = 63                   # LightGBM num_leaves (XGB fallback -> max_depth 6)
MIN_CHILD_SAMPLES = 200           # lgb min_child_samples / xgb min_child_weight
SUBSAMPLE = 0.8
COLSAMPLE = 0.8
N_ESTIMATORS = 400                # upper bound (<= 400)
N_GRADES = 32                     # rank_pct -> integer lambdarank relevance grades
MIN_ROWS_PER_GROUP = 2            # слота с 1 финитной строкой не участвуют
RANK_SEED = 0


# ---------------------------------------------------------------------------
# GPU capability (RULES 6: fail-fast, no silent CPU)
# ---------------------------------------------------------------------------

_lgb_gpu_cache: bool | None = None


def lightgbm_gpu_supported() -> bool:
    """True iff the installed LightGBM binary was built with the GPU learner.

    Пип-билды обычно НЕ содержат GPU Tree Learner; запрос ``device='gpu'``
    вызывает ``[LightGBM] [Fatal]`` на C-уровне ``fprintf(stderr)``, который
    Python'овский ``redirect_stderr`` не перехватывает — на время пробы stderr-fd
    временно перенаправляется в ``os.devnull`` (один раз на процесс, кеш).
    """
    global _lgb_gpu_cache
    if _lgb_gpu_cache is not None:
        return _lgb_gpu_cache
    if not cuda_available_torch():
        _lgb_gpu_cache = False
        return False
    import sys
    try:
        import os
        import lightgbm as lgb
        X = np.random.RandomState(0).normal(size=(64, 4)).astype(np.float32)
        y = np.random.RandomState(1).randint(0, 4, size=64)
        sys.stderr.flush()
        fd_saved = os.dup(2)
        try:
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, 2)
            os.close(devnull)
            d = lgb.Dataset(X, y, group=np.array([64], dtype=np.int64))
            lgb.train({"objective": "lambdarank", "device": "gpu", "verbose": -1,
                       "label_gain": list(range(4))}, d, num_boost_round=2)
            _lgb_gpu_cache = True
        finally:
            os.dup2(fd_saved, 2)
            os.close(fd_saved)
            sys.stderr.flush()
    except Exception:
        _lgb_gpu_cache = False
    return _lgb_gpu_cache


def xgboost_gpu_supported() -> bool:
    """True iff XGBoost can run on CUDA (device='cuda' + tree_method='hist')."""
    if not cuda_available_torch():
        return False
    try:
        import xgboost as xgb
        _ = xgb  # noqa: F841
        X = np.random.RandomState(0).normal(size=(64, 4)).astype(np.float32)
        y = np.random.RandomState(1).randint(0, 4, size=64)
        d = xgb.DMatrix(X, y, group=np.array([64], dtype=np.int64))
        xgb.train({"objective": "rank:pairwise", "tree_method": "hist",
                   "device": "cuda", "verbosity": 0}, d, num_boost_round=2)
        return True
    except Exception:
        return False


def best_gpu_rank_engine() -> str:
    """Выбрать GPU-ранкер: 'lightgbm' (если GPU-собран) иначе 'xgboost'."""
    if lightgbm_gpu_supported():
        return "lightgbm"
    if xgboost_gpu_supported():
        return "xgboost"
    raise RuntimeError(
        "B1: ни LightGBM-GPU, ни XGBoost-GPU не доступны на этом хосте; "
        "тихий переход на CPU запрещён (RULES 6).")


# ---------------------------------------------------------------------------
# rank target -> integer relevance grades (lambdarank требует int-метки)
# ---------------------------------------------------------------------------

def rank_to_grades(rank_pct: np.ndarray, n_grades: int = N_GRADES) -> np.ndarray:
    """``rank_pct`` ∈ [0, 1] -> int ∈ [0, n_grades-1], монотонно (floor*clip).

    ``rank_pct=1.0`` (максимум слота) → ``n_grades-1``; NaN → NaN.  Порядок строк
    сохраняется.  Детерминированно, без RNG.
    """
    g = np.floor(np.asarray(rank_pct, dtype=np.float64) * n_grades)
    g = np.clip(g, 0.0, n_grades - 1.0)
    out = np.asarray(g, dtype=np.float64)
    out[~np.isfinite(np.asarray(rank_pct, dtype=np.float64))] = np.nan
    return out


def build_rank_groups(slot_of: np.ndarray, ok: np.ndarray,
                      min_rows: int = MIN_ROWS_PER_GROUP) -> tuple:
    """Фильтр query-групп и порядок строк для lambdarank.

    Returns ``(selected_ids, group_sizes)``: ``selected_ids`` — строки (в порядке
    по ``slot_of``, внутри слота стабильно по row-id), которые входят в группы с
    ``>= min_rows`` финитными строками; ``group_sizes`` — (n_groups,) размеры
    групп (логический порядок: сумма == len(selected_ids)).  Детерминированно.
    """
    slot_of = np.asarray(slot_of, dtype=np.int64)
    ok = np.asarray(ok, dtype=bool)
    keep = np.flatnonzero(ok)
    if len(keep) == 0:
        raise ValueError("build_rank_groups: нет строк с финитным таргетом")
    ks = slot_of[keep]
    order = np.lexsort((keep, ks))
    ks, kr = ks[order], keep[order]
    bounds = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    starts = bounds[:-1]
    ends = bounds[1:]
    sizes = ends - starts
    good = sizes >= int(min_rows)
    sel_bounds = np.flatnonzero(good)
    if len(sel_bounds) == 0:
        raise ValueError(
            f"build_rank_groups: нет слотов с >= {min_rows} финитными строками")
    ids = np.concatenate([kr[starts[t]:ends[t]] for t in sel_bounds])
    gs = sizes[sel_bounds]
    return ids, gs


# ---------------------------------------------------------------------------
# rank engines
# ---------------------------------------------------------------------------

def fit_lambdarank_lgb(X_tr, y_rank, slot_tr, X_pr, *, n_estimators=N_ESTIMATORS,
                       seed: int = RANK_SEED, device: str = "gpu",
                       lr: float = LR, num_leaves: int = NUM_LEAVES,
                       min_child_samples: int = MIN_CHILD_SAMPLES,
                       subsample: float = SUBSAMPLE,
                       colsample: float = COLSAMPLE) -> tuple:
    """LightGBM ``objective='lambdarank'`` на GPU (fail-fast), pre-reg параметры.

    Возвращает ``(pred, meta)``: ``pred`` — ranking score прогноза по ``X_pr``;
    ``meta`` — {n_est, groups, n_fit, engine, device}.  Никакого раннего стопа
    (OOF честный): ровно ``n_estimators`` деревьев.
    """
    import lightgbm as lgb
    ok = np.isfinite(y_rank)
    ids, gs = build_rank_groups(slot_tr, ok, min_rows=MIN_ROWS_PER_GROUP)
    if device == "gpu" and not lightgbm_gpu_supported():
        raise RuntimeError(
            "LightGBM не собран с GPU Tree Learner; device='gpu' недоступен "
            "(RULES 6). Используйте движок 'xgboost' (GPU) или device='cpu' "
            "только явно.")
    gr = rank_to_grades(np.asarray(y_rank, dtype=np.float64)[ids], N_GRADES)
    Xs = np.ascontiguousarray(np.asarray(X_tr, dtype=np.float32)[ids])
    d = lgb.Dataset(Xs, label=gr.astype(np.int32), group=gs,
                    params={"verbose": -1})
    params = {
        "objective": "lambdarank",
        "learning_rate": float(lr),
        "num_leaves": int(num_leaves),
        "min_child_samples": int(min_child_samples),
        "subsample": float(subsample),
        "subsample_freq": 1,
        "colsample_bytree": float(colsample),
        "device": device,
        "seed": int(seed),
        "verbose": -1,
        "label_gain": list(range(N_GRADES)),
    }
    m = lgb.train(params, d, num_boost_round=int(n_estimators))
    pred = m.predict(np.ascontiguousarray(np.asarray(X_pr, dtype=np.float32)))
    return pred, {"engine": "lightgbm", "device": device,
                  "n_est": int(n_estimators), "groups": int(len(gs)),
                  "n_fit": int(len(ids))}


def fit_lambdarank_xgb(X_tr, y_rank, slot_tr, X_pr, *, n_estimators=N_ESTIMATORS,
                       seed: int = RANK_SEED, device: str = "gpu",
                       lr: float = LR, max_depth: int = 6,
                       min_child_weight: float = MIN_CHILD_SAMPLES,
                       subsample: float = SUBSAMPLE,
                       colsample: float = COLSAMPLE) -> tuple:
    """XGBRanker ``rank:pairwise`` на CUDA (маппинг заморозки B1).

    Fallback-движок GPU, когда pip-LightGBM без GPU-learner'а.  query group —
    те же слоты (>= 2 финитных строки); ранк-таргет — те же int-грейды, чтобы
    движки были сравнимыми.  Без раннего стопа (ровно n_estimators).
    """
    import xgboost as xgb
    from xgboost import XGBRanker
    ok = np.isfinite(y_rank)
    ids, gs = build_rank_groups(slot_tr, ok, min_rows=MIN_ROWS_PER_GROUP)
    gr = rank_to_grades(np.asarray(y_rank, dtype=np.float64)[ids], N_GRADES)
    Xs = np.ascontiguousarray(np.asarray(X_tr, dtype=np.float32)[ids])
    # XGBoost 3.x словарь: 'gpu' -> 'cuda' (протокол использует 'gpu'; CUDA обязателен)
    xgb_device = "cuda" if str(device).lower() in ("gpu", "cuda") else str(device).lower()
    if xgb_device == "cuda" and not cuda_available_torch():
        raise RuntimeError("B1: XGBoost device='cuda' запрошен, но CUDA недоступна (RULES 6)")
    m = XGBRanker(objective="rank:pairwise", n_estimators=int(n_estimators),
                  learning_rate=float(lr), max_depth=int(max_depth),
                  min_child_weight=float(min_child_weight),
                  subsample=float(subsample),
                  colsample_bytree=float(colsample),
                  tree_method="hist", device=xgb_device,
                  verbosity=0, random_state=int(seed))
    m.fit(Xs, gr.astype(np.float64), group=np.asarray(gs, dtype=np.int64))
    pred = m.predict(np.ascontiguousarray(np.asarray(X_pr, dtype=np.float32)))
    return pred, {"engine": "xgboost", "device": str(device),
                  "n_est": int(n_estimators), "groups": int(len(gs)),
                  "n_fit": int(len(ids))}


def fit_predict_gbdt_rank(X_tr, y_rank, slot_tr, X_pr, *,
                          n_estimators: int = N_ESTIMATORS, seed: int = RANK_SEED,
                          engine: str = "auto", device: str = "gpu") -> tuple:
    """B1: GBDT-rank OOF-прогноз по train-блокам (общий вход).

    ``engine`` ∈ {'auto', 'lightgbm', 'xgboost'}: 'auto' → ``best_gpu_rank_engine``
    (GPU обязателен, fail-fast).  ``device`` ∈ {'gpu', 'cpu'} — CPU только явно.
    Возвращает ``(pred, meta)``.
    """
    if engine not in ("auto", "lightgbm", "xgboost"):
        raise ValueError(f"unknown B1 engine {engine!r}")
    if device not in ("gpu", "cpu"):
        raise ValueError(f"unknown B1 device {device!r}")
    if device == "gpu" and not cuda_available_torch():
        raise RuntimeError(
            "B1: device='gpu' запрошен, но CUDA недоступна (RULES 6); "
            "тихий переход на CPU запрещён")
    eng = best_gpu_rank_engine() if engine == "auto" else engine
    if device == "gpu" and eng == "xgboost" and not xgboost_gpu_supported():
        raise RuntimeError("B1: XGBoost-GPU недоступен на этом хосте (RULES 6)")
    if eng == "lightgbm":
        if device == "gpu" and not lightgbm_gpu_supported():
            raise RuntimeError("B1: LightGBM-GPU недоступен (RULES 6)")
        return fit_lambdarank_lgb(X_tr, y_rank, slot_tr, X_pr,
                                  n_estimators=n_estimators, seed=seed,
                                  device=device)
    return fit_lambdarank_xgb(X_tr, y_rank, slot_tr, X_pr,
                              n_estimators=n_estimators, seed=seed,
                              device=device)


# ---------------------------------------------------------------------------
# selection harness helpers (shared by B1/N1/softTopK)
# ---------------------------------------------------------------------------

def build_oof_score_matrix(oof: np.ndarray, slot_row: np.ndarray,
                           name_col: np.ndarray, n_slots: int,
                           m_names: int) -> np.ndarray:
    """OOF-вектор -> ``(n_slots, m_names)`` матрица скоров S (NaN = нет кандидата).

    Несколько ячеек одного (slot, name) не бывает (индекс канонический, одна
    строка на (slot, name)); если такое случится форсится последнее значение.
    """
    oof = np.asarray(oof, dtype=np.float64)
    slot_row = np.asarray(slot_row, dtype=np.int64)
    name_col = np.asarray(name_col, dtype=np.int64)
    if slot_row.max() >= n_slots or name_col.max() >= m_names:
        raise ValueError("build_oof_score_matrix: index вне (n_slots, m_names)")
    S = np.full((n_slots, m_names), np.nan)
    fin = np.isfinite(oof)
    if fin.any():
        S[slot_row[fin], name_col[fin]] = oof[fin]
    return S


def placebo_scores(S: np.ndarray, n_perms: int, seed: int) -> list[np.ndarray]:
    """Перестановки S ВНУТРИ слота (бук-плацебо: тот же score-дистрибьютор).

    Для каждого слота финитные скоры перемешиваются по именам — проверяется,
    даёт ли РЕАЛЬНЫЙ выбор при том же дистрибьюторе скоров EV, недостижимый
    для случайного назначения.  NaN-паттерн сохраняется побуквенно.
    Детерминированно (rng = default_rng(seed)).
    """
    rng = np.random.default_rng(int(seed))
    out: list[np.ndarray] = []
    for _ in range(int(n_perms)):
        Sp = np.array(S, dtype=np.float64, copy=True)
        for s in range(Sp.shape[0]):
            row = Sp[s]
            idx = np.flatnonzero(np.isfinite(row))
            if len(idx) > 1:
                row[idx] = row[rng.permutation(idx)]
        out.append(Sp)
    return out


def placebo_pvalue(real_ev: float, perm_ev: np.ndarray) -> float:
    """Двусторонний эмпирический p-value: доля |perm EV| >= |real EV| + 1 (псевдо-счёт)."""
    pev = np.asarray(perm_ev, dtype=float)
    if len(pev) == 0:
        return 1.0
    return float((1.0 + np.sum(np.abs(pev) >= abs(float(real_ev)))) / (len(pev) + 1.0))


def placebo_ev_distribution(judge_fn, S: np.ndarray, n_perms: int, seed: int,
                            **judge_kw) -> dict:
    """EV-дистрибьютор бук-плацебо: реальный EV + пермутированные.

    ``judge_fn(panel_or...)`` — любые ``judge_kw`` кроме S; функция получает S и
    возвращает EV_gross (бп).  Возвращает real_ev_bp, perm_ev_bp (list), p_value,
    n_perms.  Экономно: judge пермутаций = judge_kw только с S.
    """
    real = float(judge_fn(S, **judge_kw))
    perms = placebo_scores(S, int(n_perms), int(seed))
    perm_ev = np.array([float(judge_fn(Sp, **judge_kw)) for Sp in perms])
    return {
        "real_ev_bp": round(real, 2),
        "perm_ev_bp": [round(float(v), 2) for v in perm_ev],
        "p_value": round(placebo_pvalue(real, perm_ev), 4),
        "n_perms": int(n_perms),
    }


def fdr_bh(p_values: list[float], alpha: float = 0.20) -> tuple:
    """Benjamini–Hochberg по p-value конфигов {b1, n1, softTopK}.

    Returns ``(significant_array, n_rejected)``: ``significant_array[i]`` — True
    для конфигов, прошедших FDR на уровне ``alpha`` (по порядку входного списка).
    """
    p = np.asarray([float(x) for x in p_values])
    n = len(p)
    if n == 0:
        return np.zeros(0, dtype=bool), 0
    order = np.argsort(p, kind="stable")
    ranked = p[order]
    thr = alpha * np.arange(1, n + 1) / n
    below = np.flatnonzero(ranked <= thr)
    k = int(below[-1] + 1) if len(below) else 0
    sig = np.zeros(n, dtype=bool)
    sig[:k] = True
    out = np.empty(n, dtype=bool)
    out[order] = sig
    return out, k


def book_metrics(panel, S, entry_map, *, tag: str, **kw) -> dict:
    """Одна OOF-книга judge v2 (рабочая точка / политика) + nw / se / тождество.

    Повторяет метрик-блок H1 (``scripts/diag/hh_h1_20261220.py:book``) как
    переиспользуемый helper: judge r — БРУТТО (комиссия в cash отдельно);
    EV_net14 (14.5 бп RT) и EV_net10 (тариф-факт 10 бп RT).  Детерминированно.
    """
    from nn_robot.signal import hh_harvest_judge as hhj
    from nn_robot.signal import hh_h1_policy as pol

    if S.shape != (panel.n, panel.m):
        raise ValueError(
            f"book_metrics: S {S.shape} != panel {(panel.n, panel.m)}")
    r = hhj.judge_hh(panel, S, entry_map=entry_map, **kw)
    m = r.metrics
    rr = np.asarray([g["r"] for g in r.trade_geo], dtype=float)
    month_of = np.asarray(pd_factorize_month(panel), dtype=np.int64)
    w_by_month: list[list[float]] = [[] for _ in range(int(month_of.max() or 0) + 1)]
    for g in r.trade_geo:
        w_by_month[int(month_of[int(g["s0"])])].append(float(g["w"]))
    nw = pol.nw_mean(w_by_month)
    ev_g = float(m["ev_per_trade_bp"] or 0.0)
    ev_net14 = ev_g - 2.0 * hhj.COST_BP_PER_SIDE
    ev_net10 = ev_g - 10.0
    return {
        "tag": tag,
        "mean_pct": m["monthly_mean_pct"], "p5_pct": m["monthly_p5_pct"],
        "worst_pct": m["monthly_worst_pct"], "maxDD_pct": m["max_drawdown_pct"],
        "ev_gross_bp": round(float(ev_g), 1),
        "ev_net14_bp": round(float(ev_net14), 1),
        "ev_net10_bp": round(float(ev_net10), 1),
        "se_ev_bp": round(pol.se_ev_bp(rr), 2),
        "trades_total": m["trades_total"], "trades_per_month": m["trades_per_month"],
        "nw_per_month": round(nw, 3),
        "nwxev_net14": round(nw * ev_net14 / 100.0, 3),
        "nwxev_net10": round(nw * ev_net10 / 100.0, 3),
        "cost_drag_pct_per_month": m["cost_drag_pct_per_month"],
        "costs": round(float(r.costs), 6),
        "missed": int(r.n_missed_fill),
        "defensive_hours": int(r.defensive_hours),
        "exit_mix": dict(m.get("exit_mix") or {}),
        "audit_lookahead": bool(r.audit["lookahead_ok"]),
        "n_test_in_aggregates": int(r.audit["n_test_in_aggregates"]),
    }


def pd_factorize_month(panel) -> np.ndarray:
    """(n_slots,) int — 0-ранжированный месяц (year-month) каждого слота панели."""
    import pandas as pd
    return np.asarray(pd.factorize(panel.hidx.to_period("M").astype(str))[0],
                      dtype=np.int64)


__all__ = [
    "LR", "NUM_LEAVES", "MIN_CHILD_SAMPLES", "SUBSAMPLE", "COLSAMPLE",
    "N_ESTIMATORS", "N_GRADES", "MIN_ROWS_PER_GROUP", "RANK_SEED",
    "lightgbm_gpu_supported", "xgboost_gpu_supported", "best_gpu_rank_engine",
    "rank_to_grades", "build_rank_groups",
    "fit_lambdarank_lgb", "fit_lambdarank_xgb", "fit_predict_gbdt_rank",
    "build_oof_score_matrix", "placebo_scores", "placebo_pvalue",
    "placebo_ev_distribution", "fdr_bh", "book_metrics", "pd_factorize_month",
]
