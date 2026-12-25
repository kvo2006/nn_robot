"""SURGE P2 — канон-раннер моделей v3 (tuned GBDT + MLP + constrained-стек) на
df-c1 (PLAN-20261224v, P2, пре-рег T-20261224-84 + AMEND-4, 2026-12-25).

Протокол (AMEND-4, §0.1c п.2 — метод исполнителя):

1. **df-c1** — immutable артефакт ``data/processed/datasets/df-c1-20261225``
   (features float32 [1 197 785 × 103], group.json — единый источник истины;
   read-only; hard-cut <= VAL_END 2025-04-23; n_test=0).  **Рабочий конфиг —
   base+cal (70 = 62 base + 8 cal); micro/cross ИСКЛЮЧЕНЫ (ADR-0053).**  Колонка
   без группы в ``group.json`` -> raise (D1, не тихий 'other').

2. **CV**: ``cv_folds(n_folds=8, purge_own=8, embargo_own=24)`` (fold 0 warm-up;
   relabel split->train, как P1/H2).  Impute: fold-train median; **GBDT
   standardize=False, MLP standardize=True (z-score)** — раздельные пути.

3. **Вложенный выбор hp (GBDT+MLP) и стек-веса — ОДИН раз на train-части
   внешнего fold 1** (``folds[1].train_mask``): внутренние purged-срезы 80/20 по
   T (purge/embargo 8/24 own-bar внутри среза); отбор по внутреннему
   перслот-ранговому IC (``select_gbdt_hyperparams`` / ``select_mlp_hyperparams``);
   стек-веса выпуклого симплекса ``stack_simplex_weights`` по вложенным
   OOF-скорам обеих компонент (mean по 5 сидам) на финитных ячейках среза.
   Замороженные hp/веса применяются ко ВСЕМ внешним фолдам.

4. **Внешние фолды 1..7** -> OOF: ``S_gbdt70``, ``S_mlp70``, ``S_gbdt62``
   (абляция cal внутри v3; те же tuned-hp), rank-CE контроль ``S_m0b70``
   (``bm_m0_baseline.fit_predict_m0b``, M0B-заморозка, вне стека), ``S_n1`` =
   frozen ``.tmp/hh_h2_n1_S_oof.npy``.  **``S_stack70`` = ``apply_stack_score``
   на фолдах 2..7** (веса никогда не касаются внешнего eval; fold 1
   зарезервирован под вложенный отбор): ячейки fold 1 -> NaN.

5. **IC**: ``rank_ic(z(S) + λ·z(orc), ret24)`` (λ=0.10, orc=rank_pct_h8,
   ret24=ret_net_h24, min_names=20; метод канона P0/P1).  **Первичная таблица —
   на покрытии фолдов 2..7** (согласовано с S_stack70); ``ic_full`` (1..7) —
   диагностика для не-стековых конфигов.  fold_ics — для парного bootstrap.

6. **Ворота** (primary = ``stack70``):
   - **G1** = IC(stack70) >= 0.117;
   - **G2** = IC(stack70) >= 0.135 **И** парный bootstrap stack70 vs n1
     (B=1000, seed=20261225, fold-IC на фолдах 2..7): ΔIC > 0 и CI ∌ 0.
   - Отчётные ΔIC (не ворота): stack70−gbdt62, stack70−gbdt70, stack70−mlp70
     (покрытие 2..7), m0b70−n1 (покрытие 1..7).

7. **--verify-canon-table**: λ→IC таблица канона P0 на реальных входных
   (df-h1 + frozen n1 S) — метод-эталон.

8. **--compare**: RERUN — байтовое равенство payload + S до tolerance
   (1e-3, GPU-движок); при расхождении exit != 0 (D2 fail-fast, ADR-0053 п.5).

9. **D3** (ADR-0053): юнит-тесты ``compare_runs``/``_payload``/невырожденного
   bootstrap в ``tests/test_surge_p2.py``.

Если df-c1 отсутствует — синтетический smoke (ready=false) на клоне
``.tmp/df-c1-synth-p2`` (генератор P1 ``make_synthetic_clone``); полный
протокол; отчёт ``reports/surge-p2-20261225-smoke-*``.  Модельный модуль
``src/nn_robot/models/surge_model.py`` может ещё отсутствовать (пишет
параллельный агент) — для smoke/тестов задаётся ``--stub-models``
(детерминированные локальные test-doubles контракта; в отчёте
``models_api: "stub"``; РЕАЛЬНЫЙ результат даёт только surge_model).

Запуск (smoke, синтетика, CPU):
  $env:PYTHONPATH="src;scripts"
  .\\scripts\\run.ps1 scripts/diag/surge_p2_20261225.py --out reports/surge-p2-20261225-smoke-a --stub-models
Полный (df-c1, GPU, после появления surge_model):
  .\\scripts\\run.ps1 scripts/diag/surge_p2_20261225.py --out reports/surge-p2-20261225-real-a
  .\\scripts\\run.ps1 scripts/diag/surge_p2_20261225.py --out reports/surge-p2-20261225-real-b \\
      --compare reports/surge-p2-20261225-real-a
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "diag"))

import numpy as np
import pandas as pd

from nn_robot.data import hg_d3_cv as cvm                       # noqa: E402
from nn_robot.models import bm_m0_baseline as bm                # noqa: E402
from nn_robot.models import hh_b1_gbdr_rank as b1m              # noqa: E402
from nn_robot.signal.hg_portfolio_metrics import VAL_END        # noqa: E402
from surge_p1_20261225 import (                                 # noqa: F401,E402
    _json_read, load_group, load_dataset, config_indices,
    make_synthetic_clone, make_folds, slot_fold_map,
    rank_ic, _rank_ic_raw, blend_score, fold_ics, paired_bootstrap,
    _payload, write_reports, verify_canon_ic_table, compare_runs,
    CANON_LAMBDA_TABLE, DS_REAL, DS_H1, S_H2_N1, SYNTH_DIR,
)

# ---------------------------------------------------------------------------
# канонические константы (фиксация до вычислений; пре-рег T-20261224-84 + AMEND-4)
# ---------------------------------------------------------------------------
WAVE, TRIAL, AMEND = "P2", "T-20261224-84", "AMEND-4"
PLAN = "PLAN-20261224v"
SYNTH_DIR_P2 = ROOT / ".tmp/df-c1-synth-p2"

LAMBDA = 0.10                       # blended score λ (канон P0/P1)
MIN_NAMES = 20                      # rank_ic (канон P0)
RANK_TARGET = "rank_pct_h8"         # y_rank (обучение rank) и orc (канон P0)
ORC_TARGET = RANK_TARGET
RET24_TARGET = "ret_net_h24"        # таргет IC (R1-определение)

N_FOLDS, PURGE_OWN, EMBARGO_OWN = 8, 8, 24
BOOT_B, BOOT_SEED = 1000, 20261225
G1_GATE = 0.117                     # AMEND-4: контроль волны
G2_GATE = 0.135                     # AMEND-4: цель candidate
STACK_MIN_FOLD = 2                  # стек покрывает внешние фолды 2..7
S_TOL = 1e-3                        # max|ΔS| допуск RERUN (GPU-движок)
IC_TOL = 1e-3                       # |ΔIC| допуск RERUN / canon-table

# Вложенный отбор (шаг 3 протокола).  Документируются срезы в run.json.
NESTED_SEED = 20261225
NESTED_TR_FRAC = 0.80               # внутренний срез: 80 % train / 20 % val по T
NESTED_PURGE = PURGE_OWN
NESTED_EMBARGO = EMBARGO_OWN
STACK_MAX_ITER = 3000

# M0b-контроль (заморозка bm_m0_baseline; вне стека).  Поля y-словаря из df-c1:
# barrier/magnitude — прямые колонки; direction — производный sign(ret_net_h8)
# (в df-c1 нет колонки dir_h24, которая была в B6/df-b1); ev = z(ret_net_h24).
M0B_BARRIER_T = "barrier_outcome_8"
M0B_MAG_T = "magnitude_8"
M0B_DIR_RET_T = "ret_net_h8"
M0B_EV_T = RET24_TARGET

VAL_END_DATE = pd.Timestamp(VAL_END).normalize().date()


# ---------------------------------------------------------------------------
# D1 (ADR-0053 п.5): колонка без группы -> raise; конфиги base / base+cal
# ---------------------------------------------------------------------------

def assert_all_columns_grouped(feature_names, group) -> list:
    """D1: колонка без группы в ``group.json`` -> AssertionError (не 'other')."""
    missing = [c for c in feature_names if group.get(c) is None]
    if missing:
        raise AssertionError(
            f"D1 (ADR-0053): колонки без группы в group.json: "
            f"{missing[:8]}{' …' if len(missing) > 8 else ''} "
            f"(микро/кросс не получают тихого 'other')")
    return missing


def p2_config_indices(feature_names, group) -> dict:
    """П2-конфиги из group.json: ``base`` (группа base) и ``base_cal`` (base+cal).

    micro/cross ИСКЛЮЧЕНЫ (ADR-0053); D1-guard обязателен ДО составления.
    """
    assert_all_columns_grouped(feature_names, group)
    base = [i for i, c in enumerate(feature_names) if group.get(c) == "base"]
    cal = [i for i, c in enumerate(feature_names) if group.get(c) == "cal"]
    if not base:
        raise ValueError("group.json: нет колонок группы 'base'")
    both = base + cal
    if len(both) != len(set(both)):
        raise AssertionError("base+cal: дубли колонок (group.json пересечения)")
    for i in both:
        g = group.get(feature_names[i])
        if g not in ("base", "cal"):
            raise AssertionError(f"P2: сторонняя группа {g!r} в рабочем конфиге "
                                 f"({feature_names[i]})")
    return {"base": list(base), "base_cal": list(both)}


# ---------------------------------------------------------------------------
# вложенный purged-срез 80/20 по T внутри train-части внешнего fold 1
# ---------------------------------------------------------------------------

def nested_inner_split(index, fold1_train_rows, *, tr_frac: float = NESTED_TR_FRAC,
                       purge: int = NESTED_PURGE, embargo: int = NESTED_EMBARGO,
                       seed: int = NESTED_SEED) -> dict:
    """Внутренний purged-срез (детерминированный, без RNG).

    ``fold1_train_rows`` — строки ``folds[1].train_mask`` (данные строго до
    границы внешнего fold 1).  Торг-дни среза делятся 80/20 хронологически;
    на границе применяются purge/embargo по own-барам (как ``cv_folds``).
    Возвращает ``{tr, val, boundary_day, n_days_tr, n_days_val, ...}`` — row-ids
    в глобальном индексе.
    """
    dr = cvm._day_rank(index)
    pos = cvm.own_positions(index)
    name = index["name_col"].to_numpy(dtype=np.int64)
    rows = np.asarray(fold1_train_rows, dtype=np.int64)
    if rows.ndim != 1 or len(rows) == 0:
        raise AssertionError("nested: пустая train-часть внешнего fold 1")
    day = dr[rows]
    uniq = np.unique(day)
    if len(uniq) < 3:
        raise AssertionError(
            f"nested: слишком мало торг-дней в train-части fold 1 ({len(uniq)})")
    k = int(np.clip(int(round(len(uniq) * tr_frac)), 1, len(uniq) - 1))
    bnd = int(uniq[k])
    before = rows[day < bnd]
    after = rows[day >= bnd]

    # purge: последние `purge` own-bar каждого имени перед границей -> из tr
    tr_keep = []
    pb = pos[before]
    nb = name[before]
    for j in np.unique(nb):
        sel = np.flatnonzero(nb == j)
        order = np.argsort(pb[sel], kind="stable")
        keep = len(sel) - int(purge)
        tr_keep.extend(before[sel[order][:max(0, keep)]])
    tr_rows = np.asarray(sorted(tr_keep), dtype=np.int64)

    # embargo: первые `embargo` own-bar каждого имени блока -> из val
    val_keep = []
    pa = pos[after]
    na = name[after]
    for j in np.unique(na):
        sel = np.flatnonzero(na == j)
        order = np.argsort(pa[sel], kind="stable")
        val_keep.extend(after[sel[order][int(embargo):]])
    val_rows = np.asarray(sorted(val_keep), dtype=np.int64)

    if len(tr_rows) == 0 or len(val_rows) == 0:
        raise AssertionError("nested: пустая внутренняя часть (tr/val)")
    return {
        "tr": tr_rows, "val": val_rows,
        "boundary_day": int(bnd),
        "n_days_tr": int(k), "n_days_val": int(len(uniq) - k),
        "n_tr": int(len(tr_rows)), "n_val": int(len(val_rows)),
        "tr_frac": float(tr_frac), "purge_own": int(purge),
        "embargo_own": int(embargo), "seed": int(seed),
        "coverage": "train-часть внешнего fold 1 (строго до его границы)",
    }


# ---------------------------------------------------------------------------
# детерминированные test-doubles контракта surge_model (ТОЛЬКО smoke/тесты)
# ---------------------------------------------------------------------------

def _stub_ridge_beta(X, y, reg: float = 1.0) -> np.ndarray:
    X = np.where(np.isfinite(np.asarray(X, dtype=np.float64)),
                 np.asarray(X, dtype=np.float64), 0.0)
    y = np.nan_to_num(np.asarray(y, dtype=np.float64))
    G = X.T @ X + float(reg) * np.eye(X.shape[1])
    return np.linalg.solve(G, X.T @ y)


def _stub_inner_ic(pred, y_rank_val, slot_of_val, min_names: int = 2) -> float:
    """Перслот-ранговый IC прогноза vs y_rank на вложенных строках (stub)."""
    so = np.asarray(slot_of_val, dtype=np.int64)
    p = np.nan_to_num(np.asarray(pred, dtype=np.float64))
    y = np.nan_to_num(np.asarray(y_rank_val, dtype=np.float64))
    slots = np.unique(so)
    if len(slots) < 2:
        return 0.0
    width = int(np.bincount(so - so.min()).max())
    P = np.full((len(slots), width), np.nan)
    T = np.full((len(slots), width), np.nan)
    for k, s in enumerate(slots):
        sel = np.flatnonzero(so == s)
        P[k, :len(sel)] = p[sel]
        T[k, :len(sel)] = y[sel]
    return float(_rank_ic_raw(P, T, min_names=min_names))


def _stub_fit_ridge_rank(X_tr, y_rank, X_pr, *, seed_offset: int,
                          n_seeds: int) -> np.ndarray:
    Xa = np.where(np.isfinite(np.asarray(X_tr, dtype=np.float64)),
                  np.asarray(X_tr, dtype=np.float64), 0.0)
    y = np.nan_to_num(np.asarray(y_rank, dtype=np.float64))
    Xp = np.where(np.isfinite(np.asarray(X_pr, dtype=np.float64)),
                  np.asarray(X_pr, dtype=np.float64), 0.0)
    pred = np.zeros(Xp.shape[0], dtype=np.float64)
    for sd in range(int(n_seeds)):
        rng = np.random.default_rng(int(seed_offset) + int(sd))
        pert = rng.normal(size=Xa.shape[1]) * 0.01   # детерминированный seed-сдвиг
        pred = pred + Xp @ _stub_ridge_beta(Xa + pert, y)
    return np.asarray(pred / max(1, int(n_seeds)), dtype=np.float32)


def _stub_select_gbdt(X, y_rank, slot_of, tr, val, *, engine="auto",
                      device="gpu", grid=None, seed=20261225):
    tr = np.asarray(tr, dtype=np.int64)
    val = np.asarray(val, dtype=np.int64)
    grid = list(grid) if grid is not None else [
        {"max_depth": d, "lr": lr, "min_child_weight": mc}
        for d in (4, 6) for lr in (0.03, 0.05) for mc in (50, 200)]
    Xa = np.where(np.isfinite(np.asarray(X, dtype=np.float64)),
                  np.asarray(X, dtype=np.float64), 0.0)
    y = np.nan_to_num(np.asarray(y_rank, dtype=np.float64))
    best, best_ic, scores = None, -np.inf, []
    for g in grid:
        beta = _stub_ridge_beta(Xa[tr], y[tr])
        icv = _stub_inner_ic(Xa[val] @ beta, y_rank[val], slot_of[val])
        scores.append({"hp": g, "ic": round(float(icv), 6)})
        if float(icv) > best_ic:
            best_ic, best = float(icv), g
    best = best or grid[0]
    rep = {"method": "stub-ridge-ic", "engine": "stub",
           "device": device, "n_candidates": int(len(grid)),
           "best_ic": round(float(best_ic), 6), "scores": scores,
           "seed": int(seed), "stub": True}
    return best, rep


def _stub_select_mlp(X, y_rank, slot_of, tr, val, *, device="gpu", grid=None,
                     seed=20261225):
    tr = np.asarray(tr, dtype=np.int64)
    val = np.asarray(val, dtype=np.int64)
    grid = list(grid) if grid is not None else [
        {"lr": lr, "epochs": ep, "dropout": 0.0}
        for lr in (1e-3,) for ep in (4, 8)]
    Xa = np.where(np.isfinite(np.asarray(X, dtype=np.float64)),
                  np.asarray(X, dtype=np.float64), 0.0)
    y = np.nan_to_num(np.asarray(y_rank, dtype=np.float64))
    best, best_ic, scores = None, -np.inf, []
    for g in grid:
        beta = _stub_ridge_beta(Xa[tr], y[tr], reg=2.0)
        icv = _stub_inner_ic(Xa[val] @ beta, y_rank[val], slot_of[val])
        scores.append({"hp": g, "ic": round(float(icv), 6)})
        if float(icv) > best_ic:
            best_ic, best = float(icv), g
    best = best or grid[0]
    rep = {"method": "stub-ridge-ic", "engine": "stub",
           "device": device, "n_candidates": int(len(grid)),
           "best_ic": round(float(best_ic), 6), "scores": scores,
           "seed": int(seed), "stub": True}
    return best, rep


def _stub_fit_gbdt_rank_v3(X_tr, y_rank, slot_of_tr, X_pr, hp, *,
                           seeds=(0, 1, 2, 3, 4), engine="auto", device="gpu"):
    pred = _stub_fit_ridge_rank(
        X_tr, y_rank, X_pr, seed_offset=1000, n_seeds=len(seeds))
    return pred, {"engine": "stub-gbdt", "device": device,
                  "seeds": list(seeds), "hp": hp, "stub": True}


def _stub_fit_mlp_rank(X_tr, y_rank, slot_of_tr, X_pr, hp, *,
                       seeds=(7, 11, 15, 19, 23), device="gpu"):
    pred = _stub_fit_ridge_rank(
        X_tr, y_rank, X_pr, seed_offset=2000, n_seeds=len(seeds))
    return pred, {"engine": "stub-mlp", "device": device,
                  "seeds": list(seeds), "hp": hp, "stub": True}


def _stub_stack_simplex_weights(oof_gbdt, oof_mlp, y_rank, *, w0=None,
                                max_iter=3000):
    og = np.asarray(np.nan_to_num(np.asarray(oof_gbdt, dtype=np.float64)),
                    dtype=np.float64)
    om = np.asarray(np.nan_to_num(np.asarray(oof_mlp, dtype=np.float64)),
                    dtype=np.float64)
    ok = np.isfinite(np.asarray(oof_gbdt, dtype=np.float64)) \
        & np.isfinite(np.asarray(oof_mlp, dtype=np.float64))
    if int(np.count_nonzero(ok)) == 0:
        raise AssertionError("стек: нет финитных ячеек обеих компонент")
    yz = np.nan_to_num(np.asarray(y_rank, dtype=np.float64))[ok]

    def z(a):
        a = np.asarray(a, dtype=np.float64)
        return (a - a.mean()) / (a.std() + 1e-12)

    g, m, yt = z(og[ok]), z(om[ok]), z(yz)
    best_a, best_e = 0.5, np.inf
    for a in np.linspace(0.0, 1.0, 101):
        e = float(np.mean((a * g + (1.0 - a) * m - yt) ** 2))
        if e < best_e:
            best_e, best_a = e, float(a)
    w = np.asarray([best_a, 1.0 - best_a], dtype=np.float64)
    info = {"method": "stub-simplex-grid", "loss": round(float(best_e), 6),
            "n_finite": int(np.count_nonzero(ok)), "a_star": best_a,
            "max_iter": int(max_iter), "stub": True}
    return w, info


def _stub_apply_stack_score(S_gbdt, S_mlp, w):
    g = np.asarray(np.nan_to_num(np.asarray(S_gbdt, dtype=np.float64)),
                   dtype=np.float64)
    m = np.asarray(np.nan_to_num(np.asarray(S_mlp, dtype=np.float64)),
                   dtype=np.float64)
    mask = np.isfinite(np.asarray(S_gbdt, dtype=np.float64)) \
        & np.isfinite(np.asarray(S_mlp, dtype=np.float64))
    out = w[0] * g + w[1] * m
    return np.where(mask, out, np.nan)


def _make_stub_api() -> dict:
    """Детерминированные test-doubles контракта ``surge_model`` (smoke/тесты)."""
    return {
        "SEEDS_GBDT": (0, 1, 2, 3, 4),
        "SEEDS_MLP": (7, 11, 15, 19, 23),
        "select_gbdt_hyperparams": _stub_select_gbdt,
        "fit_predict_gbdt_rank_v3": _stub_fit_gbdt_rank_v3,
        "select_mlp_hyperparams": _stub_select_mlp,
        "fit_predict_mlp_rank": _stub_fit_mlp_rank,
        "stack_simplex_weights": _stub_stack_simplex_weights,
        "apply_stack_score": _stub_apply_stack_score,
    }


_MODEL_API_NAMES = ("SEEDS_GBDT", "SEEDS_MLP", "select_gbdt_hyperparams",
                    "fit_predict_gbdt_rank_v3", "select_mlp_hyperparams",
                    "fit_predict_mlp_rank", "stack_simplex_weights",
                    "apply_stack_score")


def _resolve_model_api(use_stub: bool) -> dict:
    """Реальный ``surge_model`` (восемь контрактных имён) ИЛИ stub-набор."""
    if use_stub:
        return _make_stub_api()
    try:
        from nn_robot.models import surge_model as sm
    except Exception as exc:  # модуль пишет параллельный агент
        raise RuntimeError(
            "surge_model недоступен (src/nn_robot/models/surge_model.py): "
            f"{exc}. РЕАЛЬНЫЙ прогон — после появления модуля; механизм-smoke — "
            "флагом --stub-models.") from exc
    missing = [n for n in _MODEL_API_NAMES if not hasattr(sm, n)]
    if missing:
        raise RuntimeError(f"surge_model: нет контрактных имён: {missing}")
    return {n: getattr(sm, n) for n in _MODEL_API_NAMES}


def make_synthetic_clone_p2(out: Path, *, n_names: int = 24, n_days: int = 384,
                            hours=(10, 11, 12, 13), seed: int = 42) -> Path:
    """P2-клон: тот же генератор P1, но с бОльшим ``n_days``.

    Вложенный отбор требует, чтобы inner-val (последние ~20 % торг-дней
    train-части внешнего fold 1) имел > embargo_own=24 own-баров на имя.
    При ``n_folds=8`` train-часть fold 1 ≈ n_days/8 дней; ``n_days=384`` ->
    inner-val ≈ 10 дней x 4 часа = 40 баров/имя > 24.  READY=false scratch.
    """
    return make_synthetic_clone(out, n_names=n_names, n_days=n_days,
                                hours=hours, seed=seed)


# ---------------------------------------------------------------------------
# M0b-контроль (rank-CE, вне стека)
# ---------------------------------------------------------------------------

def _m0b_targets(data) -> dict:
    tgt = {tn: i for i, tn in enumerate(data["target_names"])}
    Y = np.asarray(data["Y"], dtype=np.float32)
    # df-c1 не имеет колонки dir_h24 (в B6 она есть); направление выводится
    # из знака ret_net_h8 (NaN-сoхраняющее) — семантика «сторона 8ч-движения».
    ret8 = Y[:, tgt[M0B_DIR_RET_T]]
    direction = np.where(np.isfinite(ret8), (ret8 > 0.0).astype(np.float32),
                         np.nan)
    return {
        "barrier": Y[:, tgt[M0B_BARRIER_T]],
        "magnitude": Y[:, tgt[M0B_MAG_T]],
        "direction": direction,
        "ev": Y[:, tgt[M0B_EV_T]],
    }


def _run_m0b_oof(Xc, y_rank, slot_row, trm, evm, *, m0b_targets, device,
                 m0b_epochs: int):
    """Один фолд M0b (bm_m0_baseline): impute z-score + 5 сидов, ev-скор."""
    stats = cvm.fold_stats(Xc, trm)
    Xp = cvm.impute(Xc, stats, standardize=True)
    yy = {"barrier": m0b_targets["barrier"],
          "magnitude": m0b_targets["magnitude"],
          "direction": m0b_targets["direction"]}
    y_ev_z, _, _ = bm.m0b_zscore_ev(m0b_targets["ev"], np.flatnonzero(trm))
    yy["ev"] = y_ev_z
    preds, mt = bm.fit_predict_m0b(
        Xp, tr=np.flatnonzero(trm), pr=np.flatnonzero(evm), y=yy,
        slot_of=slot_row, seeds=bm.M0B_SEEDS, device=device,
        n_epochs=int(m0b_epochs))
    return preds, mt


# ---------------------------------------------------------------------------
# внешние OOF-фолды компонент/контроля
# ---------------------------------------------------------------------------

def model_oof_cv(Xc, y_rank, slot_row, trained, hp, *, which: str, api: dict,
                 device: str, engine: str, m0b_epochs: int,
                 m0b_targets=None) -> tuple:
    """OOF-скор одной модели по внешним фолдам 1..7 (детерминированно)."""
    oof = np.full(len(Xc), np.nan, dtype=np.float32)
    metas = {}
    t0 = time.time()
    for f in trained:
        fold = int(f["fold"])
        trm = f["train_mask"] & np.isfinite(y_rank)
        evm = f["eval_mask"]
        if which == "gbdt":
            stats = cvm.fold_stats(Xc, trm)
            Xp = cvm.impute(Xc, stats, standardize=False)
            preds, mt = api["fit_predict_gbdt_rank_v3"](
                Xp[trm], y_rank[trm], slot_row[trm], Xp[evm], hp,
                seeds=api["SEEDS_GBDT"], engine=engine, device=device)
        elif which == "mlp":
            stats = cvm.fold_stats(Xc, trm)
            Xp = cvm.impute(Xc, stats, standardize=True)
            preds, mt = api["fit_predict_mlp_rank"](
                Xp[trm], y_rank[trm], slot_row[trm], Xp[evm], hp,
                seeds=api["SEEDS_MLP"], device=device)
        elif which == "m0b":
            if m0b_targets is None:
                raise AssertionError("m0b: нужны m0b_targets")
            preds, mt = _run_m0b_oof(Xc, y_rank, slot_row, trm, evm,
                                     m0b_targets=m0b_targets, device=device,
                                     m0b_epochs=m0b_epochs)
        else:
            raise ValueError(f"unknown model {which!r}")
        oof[evm] = np.asarray(preds, dtype=np.float32)
        metas[fold] = {
            "n_eval": int(evm.sum()),
            "meta": mt if not isinstance(mt, dict) else {k: v for k, v in mt.items()
                                                         if k != "seeds"},
        }
    return oof, metas, (time.time() - t0)


def _synthetic_n1(S_base, *, seed: int = 20261225, noise_scale: float = 0.15
                  ) -> np.ndarray:
    """Детерминированный n1-референс для smoke/синтетики (real n1 shape не совпадает).

    Слабая модификация базового S (gbdt62): прибавляет фиксированный шум
    ``N(0, noise_scale)`` (seed фиксирован) — ΔIC(stack vs n1) невырожденный.
    ТОЛЬКО для ready=false; на реальном df-c1 всегда грузится замороженный
    ``.tmp/hh_h2_n1_S_oof.npy``.
    """
    base = np.where(np.isfinite(np.asarray(S_base, dtype=np.float64)),
                    np.asarray(S_base, dtype=np.float64), 0.0)
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, float(noise_scale), size=base.shape)
    out = base + noise
    return np.where(np.isfinite(np.asarray(S_base, dtype=np.float32)),
                    out.astype(np.float32), np.nan)


def build_S(oof, slot_row, name_col, n_slots, m_names) -> np.ndarray:
    return b1m.build_oof_score_matrix(oof, slot_row, name_col, n_slots, m_names)


# ---------------------------------------------------------------------------
# вложенный отбор hp + стек-веса (один раз, на train-части внешнего fold 1)
# ---------------------------------------------------------------------------

def stack_weight_selection(index, f1, X70, y_rank, slot_row, *, api: dict,
                           device: str, engine: str) -> dict:
    """hp GBDT/MLP + веса стека на вложенном purged-срезе fold 1.

    Возвращает hp (заморозка на все внешние фолды), w (веса стека), rep-инфо и
    вложенные OOF-скор векторы обеих компонент (для прозрачного отчёта).
    """
    rows = np.flatnonzero(f1["train_mask"] & np.isfinite(y_rank))
    inner = nested_inner_split(index, rows)

    g_stats = cvm.fold_stats(X70, inner["tr"])
    Xg = cvm.impute(X70, g_stats, standardize=False)       # GBDT-путь
    m_stats = cvm.fold_stats(X70, inner["tr"])
    Xm = cvm.impute(X70, m_stats, standardize=True)        # MLP-путь (z-score)

    hp_g, rep_g = api["select_gbdt_hyperparams"](
        Xg, y_rank, slot_row, inner["tr"], inner["val"],
        engine=engine, device=device, grid=None, seed=NESTED_SEED)
    hp_m, rep_m = api["select_mlp_hyperparams"](
        Xm, y_rank, slot_row, inner["tr"], inner["val"],
        device=device, grid=None, seed=NESTED_SEED)

    oof_g, _ = api["fit_predict_gbdt_rank_v3"](
        Xg[inner["tr"]], y_rank[inner["tr"]], slot_row[inner["tr"]],
        Xg[inner["val"]], hp_g, seeds=api["SEEDS_GBDT"],
        engine=engine, device=device)
    oof_m, _ = api["fit_predict_mlp_rank"](
        Xm[inner["tr"]], y_rank[inner["tr"]], slot_row[inner["tr"]],
        Xm[inner["val"]], hp_m, seeds=api["SEEDS_MLP"], device=device)

    w, info = api["stack_simplex_weights"](
        np.asarray(oof_g, dtype=np.float64),
        np.asarray(oof_m, dtype=np.float64),
        np.asarray(y_rank, dtype=np.float64)[inner["val"]],
        w0=None, max_iter=STACK_MAX_ITER)

    return {
        "inner": inner, "hp_gbdt": hp_g, "hp_mlp": hp_m,
        "w": list(np.asarray(w, dtype=np.float64).tolist()),
        "stack_info": info, "rep_gbdt": rep_g, "rep_mlp": rep_m,
        "oof_gbdt_nested": np.asarray(oof_g, dtype=np.float64),
        "oof_mlp_nested": np.asarray(oof_m, dtype=np.float64),
    }


# ---------------------------------------------------------------------------
# ворота
# ---------------------------------------------------------------------------

def gate_verdict(ic_stack: float, boot: dict, *, g1: float = G1_GATE,
                 g2: float = G2_GATE) -> dict:
    """G1/G2 из IC и парного bootstrap (чистая логика, тестируемая без раннера)."""
    g1_pass = bool(float(ic_stack) >= g1)
    ci_excl = bool(boot["ci_lo"] > 0.0 or boot["ci_hi"] < 0.0)
    g2_ic_ok = bool(float(ic_stack) >= g2)
    g2_pass = bool(g2_ic_ok and boot["delta_ic"] > 0.0 and ci_excl)
    return {"g1": g1_pass, "g1_threshold": float(g1),
            "g2": g2_pass, "g2_threshold": float(g2),
            "g2_ic_ok": g2_ic_ok, "ci_excludes_zero": ci_excl,
            "delta_ic": boot["delta_ic"], "ci_lo": boot["ci_lo"],
            "ci_hi": boot["ci_hi"]}


# ---------------------------------------------------------------------------
# основной протокол
# ---------------------------------------------------------------------------

def run_p2(data: dict, *, api: dict, device: str, engine: str = "auto",
           m0b_epochs: int = 8, min_fold: int = STACK_MIN_FOLD,
           run_m0b: bool = True, smoke: bool = False) -> dict:
    """Полный протокол P2 для загруженного датасета (df-c1 или клон).

    ``smoke=True`` (ready=false): n1-референс синтезируется из gbdt62
    детерминированным шумом (real frozen n1 не применим к синтетической пенели).
    Возвращает отчётные структуры + ``"S"`` (dict конфиг -> S-матрица).
    Детерминированно (RNG только в парном bootstrap, фикс-сед).
    """
    feature_names = data["feature_names"]
    group = data["group"]
    assert_all_columns_grouped(feature_names, group)        # D1
    cfgs = p2_config_indices(feature_names, group)
    idx70 = cfgs["base_cal"]
    idx62 = cfgs["base"]

    Xmem = np.asarray(data["X"], dtype=np.float32)
    X70 = Xmem[:, idx70].astype(np.float32, copy=True)
    rank70 = {fd: j for j, fd in enumerate(idx70)}
    X62 = X70[:, [rank70[i] for i in idx62]].astype(np.float32, copy=True)

    y_rank = data["y_rank"]
    slot_row = data["slot_row"]
    name_col = data["name_col"]
    n_slots, m_names = data["n_slots"], data["m_names"]
    orc, ret24 = data["orc"], data["ret24"]
    ret24f = np.asarray(ret24, dtype=np.float64)

    folds, trained = make_folds(data["index"])
    slot_fold = slot_fold_map(slot_row, trained)
    f1 = folds[1]

    # ---- вложенный отбор (один раз, fold 1 train-часть) -------------------
    sel = stack_weight_selection(data["index"], f1, X70, y_rank, slot_row,
                                 api=api, device=device, engine=engine)

    # ---- внешние OOF фолды 1..7 --------------------------------------------
    S = {}
    metas, fits = {}, {}
    m0b_targets = _m0b_targets(data) if run_m0b else None

    oof_g70, mg70, t_g70 = model_oof_cv(
        X70, y_rank, slot_row, trained, sel["hp_gbdt"], which="gbdt",
        api=api, device=device, engine=engine, m0b_epochs=m0b_epochs)
    S["gbdt70"] = build_S(oof_g70, slot_row, name_col, n_slots, m_names)
    metas["gbdt70"], fits["gbdt70"] = mg70, t_g70

    oof_m70, mm70, t_m70 = model_oof_cv(
        X70, y_rank, slot_row, trained, sel["hp_mlp"], which="mlp",
        api=api, device=device, engine=engine, m0b_epochs=m0b_epochs)
    S["mlp70"] = build_S(oof_m70, slot_row, name_col, n_slots, m_names)
    metas["mlp70"], fits["mlp70"] = mm70, t_m70

    oof_g62, mg62, t_g62 = model_oof_cv(
        X62, y_rank, slot_row, trained, sel["hp_gbdt"], which="gbdt",
        api=api, device=device, engine=engine, m0b_epochs=m0b_epochs)
    S["gbdt62"] = build_S(oof_g62, slot_row, name_col, n_slots, m_names)
    metas["gbdt62"], fits["gbdt62"] = mg62, t_g62

    if run_m0b:
        oof_m0b, mm0b, t_m0b = model_oof_cv(
            X70, y_rank, slot_row, trained, None, which="m0b",
            api=api, device=device, engine=engine, m0b_epochs=m0b_epochs,
            m0b_targets=m0b_targets)
        S["m0b70"] = build_S(oof_m0b, slot_row, name_col, n_slots, m_names)
        metas["m0b70"], fits["m0b70"] = mm0b, t_m0b
    else:
        S["m0b70"] = np.full((n_slots, m_names), np.nan)
        metas["m0b70"], fits["m0b70"] = {"note": "skipped (тест)"}, 0.0

    # стек: apply_stack на фолдах 2..7 (fold 1 -> NaN)
    S["stack70"] = api["apply_stack_score"](S["gbdt70"], S["mlp70"], sel["w"])
    S["stack70"] = np.where(slot_fold[:, None] >= min_fold,
                            S["stack70"], np.nan)
    S["n1"] = np.load(S_H2_N1)
    if S["n1"].shape != (n_slots, m_names):
        if smoke:
            # реальный frozen n1 (df-h1 панель) не применим к синтетическому
            # клону; используем детерминированный n1-референс от gbdt62
            S["n1"] = _synthetic_n1(S["gbdt62"])
            print("[smoke] n1-референс синтезирован из gbdt62 "
                  f"({S['n1'].shape})")
        else:
            raise AssertionError(
                f"S n1 {S['n1'].shape} != панель {(n_slots, m_names)}")

    # ---- blends + IC (покрытие фолдов >= min_fold; ic_full — 1..7) ---------
    def _cov_blend(Si, min_fold):
        b = blend_score(Si, orc, lam=LAMBDA)
        return np.where((slot_fold[:, None] >= min_fold) & np.isfinite(b),
                        b, np.nan)

    blends = {cfg: blend_score(S[cfg], orc, lam=LAMBDA) for cfg in S}
    ic_table = {}
    fold_ics_map = {}
    for cfg in S:
        ic_table[cfg] = {
            "ic": rank_ic(_cov_blend(S[cfg], min_fold), ret24f),
            "n_finite_S": int(np.isfinite(S[cfg]).sum()),
        }
        if cfg != "stack70":
            ic_table[cfg]["ic_full"] = rank_ic(blends[cfg], ret24f)
            fold_ics_map[cfg] = fold_ics(blends[cfg], ret24f, slot_fold, trained)
        else:
            ic_table[cfg]["ic_full"] = None
            fold_ics_map[cfg] = {
                k: v for k, v in
                fold_ics(blends[cfg], ret24f, slot_fold, trained).items()
                if k >= min_fold}

    # n1 fold-IC согласованы с покрытием стека (фолды >= min_fold)
    n1_fold_all = fold_ics(blends["n1"], ret24f, slot_fold, trained)
    n1_fold_gated = {k: v for k, v in n1_fold_all.items() if k >= min_fold}

    # ---- ворота (первичный конфиг = stack70) ------------------------------
    boot_stack_n1 = paired_bootstrap(n1_fold_gated, fold_ics_map["stack70"])
    gates = {"stack_vs_n1": boot_stack_n1,
             "verdict": gate_verdict(ic_table["stack70"]["ic"], boot_stack_n1)}

    # ---- отчётные ΔIC (не ворота) ------------------------------------------
    def _delta(name_base, fold_base, name_x, fold_x, folds_used):
        return {f"pair": f"{name_base} -> {name_x}",
                "folds": folds_used,
                "bootstrap": paired_bootstrap(fold_base, fold_x),
                "ic_base": ic_table[name_base]["ic"],
                "ic_x": ic_table[name_x]["ic"]}

    deltas = {
        "stack70_vs_gbdt62": _delta(
            "gbdt62", {k: v for k, v in fold_ics_map["gbdt62"].items()
                       if k >= min_fold},
            "stack70", fold_ics_map["stack70"], f"{min_fold}..{N_FOLDS - 1}"),
        "stack70_vs_gbdt70": _delta(
            "gbdt70", {k: v for k, v in fold_ics_map["gbdt70"].items()
                       if k >= min_fold},
            "stack70", fold_ics_map["stack70"], f"{min_fold}..{N_FOLDS - 1}"),
        "stack70_vs_mlp70": _delta(
            "mlp70", {k: v for k, v in fold_ics_map["mlp70"].items()
                      if k >= min_fold},
            "stack70", fold_ics_map["stack70"], f"{min_fold}..{N_FOLDS - 1}"),
        "m0b70_vs_n1": _delta(
            "n1", n1_fold_all, "m0b70", fold_ics_map["m0b70"],
            f"1..{N_FOLDS - 1}"),
    }

    # ---- детали для отчёта -------------------------------------------------
    config_info = {}
    for cfg, idx in (("base62", idx62), ("base_cal70", idx70)):
        cols = [feature_names[i] for i in idx]
        config_info[cfg] = {
            "n_cols": int(len(idx)),
            "groups": sorted({group.get(c) for c in cols}),
            "col_names": cols,
        }
    ic_table["stack70"]["verdict"] = (
        "PASS" if gates["verdict"]["g2"]
        else ("G1" if gates["verdict"]["g1"] else "FAIL"))
    for cfg in ("gbdt70", "mlp70", "gbdt62"):
        ic_table[cfg]["verdict"] = "component"
    ic_table["m0b70"]["verdict"] = "control"
    ic_table["n1"]["verdict"] = "reference"

    return {
        "dataset": data["ds"],
        "configs": config_info,
        "ic_table": ic_table,
        "fold_ics": {cfg: {k: round(float(v), 4)
                           for k, v in fold_ics_map[cfg].items()}
                     for cfg in S},
        "gates": gates,
        "deltas": deltas,
        "nested": {
            "inner": {k: v for k, v in sel["inner"].items()
                      if k not in ("tr", "val")},
            "hp_gbdt": sel["hp_gbdt"], "hp_mlp": sel["hp_mlp"],
            "stack_w": sel["w"], "stack_info": sel["stack_info"],
            "rep_gbdt": _stable(sel["rep_gbdt"]),
            "rep_mlp": _stable(sel["rep_mlp"]),
        },
        "models": metas,
        "fit_time_s": {k: round(v, 1) for k, v in fits.items()},
        "S": S,
    }


def _stable(x):
    """Recursive serializer for rep dicts (arrays -> lists; safe for JSON)."""
    if isinstance(x, dict):
        return {str(k): _stable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_stable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


# ---------------------------------------------------------------------------
# отчёт
# ---------------------------------------------------------------------------

def _payload_p2(report: dict) -> tuple:
    """payload, стабильный между RERUN: исключаем ``gpu`` (VRAM дрожит) +
    ``rerun_failed`` (артефакт сравнения, не вычислительный результат)."""
    rep = {k: v for k, v in report.items()
           if k not in ("gpu", "rerun_failed")}
    return _payload(rep)


def write_reports_p2(report: dict, out_stem: Path) -> None:
    payload, sha = _payload_p2(report)
    report["payload_sha256"] = sha
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    (out_stem.parent / f"{out_stem.name}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_stem.parent / f"{out_stem.name}.payload.json").write_text(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2),
        encoding="utf-8")
    # SLA: run.json — git SHA, seeds, manifest SHA, GPU/VRAM, device, fit_time.
    run_json = dict(report.get("run") or {})
    run_json["gpu"] = report.get("gpu") or {}
    run_json["manifest_sha"] = {
        f: report["input_sha"][f] for f in report.get("input_sha", {})}
    (out_stem.parent / f"{out_stem.name}.run.json").write_text(
        json.dumps(run_json, ensure_ascii=False, indent=2), encoding="utf-8")


def compare_runs_ok(Ss: dict, other_stem: Path, ic_table: dict) -> dict:
    """D2: RERUN-сверка (адаптация ``compare_runs`` P1) + флаг ok (exit != 0).

    FAIL не только при расхождении S (байтово на CPU / до ``S_TOL`` на GPU),
    но и при материальном расхождении IC любого конфига (|Δ| > ``IC_TOL``).
    """
    cmp = compare_runs(Ss, other_stem, ic_table)
    s_ok = bool(cmp.get("byte_equal") or cmp.get("up_to_tolerance"))
    ic_diffs = cmp.get("ic_diffs") or {}
    ic_ok = not ic_diffs or all(
        abs((d.get("diff") or 0.0)) <= IC_TOL for d in ic_diffs.values())
    ok = bool(s_ok and ic_ok)
    cmp["fail_fast"] = not ok
    cmp["s_ok"] = bool(s_ok)
    cmp["ic_ok"] = bool(ic_ok)
    cmp["ic_tolerance"] = IC_TOL
    return {"compare": cmp, "ok": ok}


def _git_sha() -> str:
    import subprocess
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"],
                             capture_output=True, text=True, cwd=str(ROOT),
                             timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _gpu_info() -> dict:
    info = {"device": None}
    try:
        import torch
        if torch.cuda.is_available():
            info["device"] = torch.cuda.get_device_name(0)
            info["total_mem_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 2)
            import subprocess
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10)
                info["vram_used_mb"] = int(out.stdout.strip().splitlines()[0])
            except Exception:
                info["vram_used_mb"] = None
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=utilization.gpu",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10)
                info["util_pct"] = int(out.stdout.strip().splitlines()[0])
            except Exception:
                info["util_pct"] = None
        return info
    except Exception:
        return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SURGE P2 — модели v3 df-c1")
    ap.add_argument("--out", default=str(ROOT / "reports/surge-p2-20261225-real-a"))
    ap.add_argument("--dataset", default=None,
                    help="путь к df-c1 (по умолчанию data/processed/datasets/df-c1-20261225)")
    ap.add_argument("--synthetic", action="store_true",
                    help="принудительно синтетический клон (.tmp/df-c1-synth-p2)")
    ap.add_argument("--synthetic-dir", default=str(SYNTH_DIR_P2))
    ap.add_argument("--stub-models", action="store_true",
                    help="детерминированные test-doubles контракта surge_model "
                         "(только smoke/тесты; в отчёте models_api: stub)")
    ap.add_argument("--n-est", type=int, default=None,
                    help="кап n_estimators для stub-сеток / passthrough (реальный выбор — в surge_model)")
    ap.add_argument("--m0b-epochs", type=int, default=int(bm.M0B_EPOCHS))
    ap.add_argument("--engine", default="auto",
                    help="'auto' (GPU fail-fast) | 'lightgbm' | 'xgboost'")
    ap.add_argument("--device", default=None,
                    help="'gpu' (fail-fast) | 'cpu' (явно); default: gpu если df-c1 есть, иначе cpu")
    ap.add_argument("--compare", default=None,
                    help="другое out-stem для RERUN-сверки (канон == RERUN; mismatch -> exit!=0)")
    ap.add_argument("--verify-canon-table", action="store_true",
                    help="сверка λ→IC таблицы с каноном P0 на df-h1 + H2-n1 S")
    args = ap.parse_args(argv)
    out_stem = Path(args.out)
    t0 = time.time()

    canon_ver = None
    if args.verify_canon_table:
        canon_ver = verify_canon_ic_table()

    # ---- выбор датасета (как P1, но свой scratch-клон) ---------------------
    if args.dataset:
        ds = Path(args.dataset)
    elif args.synthetic:
        ds = Path(args.synthetic_dir)
    else:
        ds = DS_REAL if (DS_REAL / "manifest.json").exists() else SYNTH_DIR_P2
    ready = bool(ds == DS_REAL and (ds / "manifest.json").exists())
    if ds == SYNTH_DIR_P2:
        make_synthetic_clone_p2(ds)              # свежий scratch (READY=false)
    elif not (ds / "manifest.json").exists():
        raise FileNotFoundError(f"dataset отсутствует: {ds}")

    device = args.device or ("gpu" if ready else "cpu")
    if device not in ("gpu", "cpu"):
        raise ValueError(f"bad device {device}")
    if device == "gpu":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError(
                "device='gpu' запрошен, но CUDA недоступна (RULES 6); "
                "тихий переход на CPU запрещён")

    api = _resolve_model_api(use_stub=bool(args.stub_models))
    api_kind = "stub" if args.stub_models else "surge_model"

    data = load_dataset(ds)
    res = run_p2(data, api=api, device=device, engine=args.engine,
                 m0b_epochs=args.m0b_epochs, smoke=not ready)
    Ss = res.pop("S")

    impute_str = ("fold-train median; GBDT standardize=False, MLP/M0b "
                  "standardize=True (z-score) — раздельные пути моделей")

    run = {
        "run_id": out_stem.name, "wave": WAVE, "trial": TRIAL,
        "dataset": data["ds"], "ready": bool(ready),
        "synthetic": bool(not ready), "device": device,
        "models_api": api_kind, "engine": args.engine,
        "n1_reference": ("synthetic" if not ready else "frozen-h2"),
        "seeds": {"nested": NESTED_SEED,
                  "gbdt": list(api["SEEDS_GBDT"]),
                  "mlp": list(api["SEEDS_MLP"]),
                  "m0b": list(bm.M0B_SEEDS),
                  "bootstrap": BOOT_SEED},
        "git_sha": _git_sha(),
        "impute": impute_str,
        "nested": {"seed": NESTED_SEED, "tr_frac": NESTED_TR_FRAC,
                   "purge_own": NESTED_PURGE, "embargo_own": NESTED_EMBARGO,
                   "coverage": "train-часть внешнего fold 1",
                   "stack_folds": f"{STACK_MIN_FOLD}..{N_FOLDS - 1}"},
        "fit_time_s": res["fit_time_s"],
    }

    report = {
        "plan": PLAN, "wave": WAVE, "trial": TRIAL, "amend": AMEND,
        "ready": bool(ready), "dataset": data["ds"], "models_api": api_kind,
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "input_sha": {f: data["manifest"]["files"][f]["sha256"]
                      for f in data["manifest"].get("files", {})},
        "manifest_payload_sha256": data["manifest"].get("payload_sha256"),
        "params": {
            "lambda": LAMBDA, "min_names": MIN_NAMES, "orc": ORC_TARGET,
            "ret24": RET24_TARGET, "n_folds": N_FOLDS,
            "purge_own": PURGE_OWN, "embargo_own": EMBARGO_OWN,
            "bootstrap_B": BOOT_B, "bootstrap_seed": BOOT_SEED,
            "g1_gate": G1_GATE, "g2_gate": G2_GATE,
            "stack_min_fold": STACK_MIN_FOLD, "stack_max_iter": STACK_MAX_ITER,
            "engine": args.engine, "device": device, "n_est_cap": args.n_est,
            "m0b_epochs": args.m0b_epochs,
        },
        "configs": res["configs"],
        "ic_table": res["ic_table"],
        "fold_ics": res["fold_ics"],
        "gates": _stable(res["gates"]),
        "deltas": _stable(res["deltas"]),
        "nested": _stable(res["nested"]),
        "models": res["models"],
        "fit_time_s": res["fit_time_s"],
        "canon_table": canon_ver,
        "run": run,
        "gpu": _gpu_info(),
    }
    exit_code = 0
    if args.compare:
        other = Path(args.compare)
        res_cmp = compare_runs_ok(Ss, other, res["ic_table"])
        report["rerun"] = res_cmp["compare"]
        if not res_cmp["ok"]:
            report["rerun_failed"] = True
            exit_code = 2            # D2 (ADR-0053): fail-fast при расхождении

    write_reports_p2(report, out_stem)
    np.savez(out_stem.parent / f"{out_stem.name}.S.npz",
             **{k: v for k, v in Ss.items()})
    # D2 (ADR-0053): байтовое равенство payload также обязательно
    if args.compare:
        orep_path = Path(args.compare).parent / f"{Path(args.compare).name}.json"
        opayload_sha = None
        if orep_path.exists():
            orep = json.loads(orep_path.read_text(encoding="utf-8"))
            opayload_sha = orep.get("payload_sha256")
        payload_eq = (opayload_sha is None) or \
            (opayload_sha == report.get("payload_sha256"))
        if not payload_eq:
            report["rerun_failed"] = True
            exit_code = 2
            print(f"[D2] payload_sha256 mismatch: {opayload_sha} (other) vs "
                  f"{report['payload_sha256']} (current) — fail-fast exit=2")
    build_md(report, out_stem, ready)

    print(json.dumps({
        "payload_sha256": report["payload_sha256"],
        "ready": bool(ready), "dataset": data["ds"],
        "models_api": api_kind, "device": device,
        "ic": {k: v["ic"] for k, v in res["ic_table"].items()},
        "gates": report["gates"]["verdict"],
        "stack_w": report["nested"]["stack_w"],
        "deltas": {k: v["bootstrap"]["delta_ic"]
                   for k, v in res["deltas"].items()},
        "canon_table": (canon_ver or {}).get("overall"),
        "rerun_ok": (report.get("rerun") or {}).get("fail_fast", None) is False
                    or args.compare is None,
        "fit_time_s": res["fit_time_s"],
    }, ensure_ascii=False))
    return exit_code


def build_md(report: dict, out_stem: Path, ready: bool) -> None:
    L = []
    L.append(f"# SURGE P2 — модели v3 (GBDT+MLP+стек) на df-c1 ({TRIAL}, {AMEND})")
    L.append("")
    L.append(f"- **Ready:** `{str(ready).lower()}` — {report['dataset']}"
             f" · **models_api:** `{report['models_api']}`")
    L.append(f"- **payload_sha256:** `{report['payload_sha256']}`")
    L.append(f"- **generated_utc:** {report['generated_utc']} · **elapsed_s:** "
             f"{report['elapsed_s']}")
    L.append("")
    L.append("## Параметры (пре-рег, заморожены)")
    L.append("")
    L.append("| параметр | значение |")
    L.append("|---|---|")
    for k in sorted(report["params"]):
        L.append(f"| {k} | {json.dumps(report['params'][k], ensure_ascii=False)} |")
    L.append("")
    L.append("## Рабочие конфиги (из group.json; micro/cross исключены)")
    L.append("")
    L.append("| конфиг | колонок | группы |")
    L.append("|---|---|---|")
    for k, v in report["configs"].items():
        L.append(f"| {k} | {v['n_cols']} | {', '.join(v['groups'])} |")
    L.append("")
    L.append("## Вложенный отбор hp + стек-веса (один раз, train-часть fold 1)")
    L.append("")
    nst = report["nested"]
    L.append(f"- inner: `{json.dumps(nst['inner'], ensure_ascii=False)}`")
    L.append(f"- hp_gbdt: `{json.dumps(nst['hp_gbdt'], ensure_ascii=False)}`")
    L.append(f"- hp_mlp: `{json.dumps(nst['hp_mlp'], ensure_ascii=False)}`")
    L.append(f"- stack_w: `{json.dumps(nst['stack_w'], ensure_ascii=False)}` "
             f"(info: `{json.dumps(nst['stack_info'], ensure_ascii=False)}`)")
    L.append("")
    L.append("## IC конфигов (покрытие фолдов ≥ %d; ic_full — 1..7)"
             % STACK_MIN_FOLD)
    L.append("")
    L.append("| конфиг | IC | IC_full | n_finite_S | вердикт |")
    L.append("|---|---:|---:|---:|---|")
    for k, v in report["ic_table"].items():
        full = v.get("ic_full")
        full_s = "—" if full is None else f"{full}"
        L.append(f"| {k} | {v['ic']} | {full_s} | {v['n_finite_S']} "
                 f"| {v.get('verdict','')} |")
    L.append("")
    L.append("## Ворота (primary = stack70)")
    L.append("")
    gv = report["gates"]["verdict"]
    L.append(f"- IC(stack70) = **{report['ic_table']['stack70']['ic']}** "
             f"(G1 ≥ {report['params']['g1_gate']} → **{gv['g1']}**)")
    bt = report["gates"]["stack_vs_n1"]
    L.append(f"- stack70 vs n1: ΔIC = **{bt['delta_ic']}** "
             f"CI [{bt['ci_lo']}, {bt['ci_hi']}] (B={report['params']['bootstrap_B']})"
             f" · IC ≥ {report['params']['g2_gate']} → **{gv['g2_ic_ok']}** "
             f"· CI ∌ 0 → **{gv['ci_excludes_zero']}**")
    L.append(f"- **G1: {gv['g1']} · G2: {gv['g2']}**")
    L.append("")
    L.append("## Отчётные ΔIC (не ворота)")
    L.append("")
    L.append("| пара | ΔIC | CI 2.5–97.5 % | CI∌0 | folds |")
    L.append("|---|---:|---|---|---|")
    for k, v in report["deltas"].items():
        b = v["bootstrap"]
        ci_excl = b["ci_lo"] > 0 or b["ci_hi"] < 0
        L.append(f"| {v['pair']} | **{b['delta_ic']}** | "
                 f"[{b['ci_lo']}, {b['ci_hi']}] | {ci_excl} | {v['folds']} |")
    L.append("")
    if report.get("canon_table"):
        ct = report["canon_table"]
        L.append("## Сверка метода с каноном P0 (λ→IC таблица)")
        L.append("")
        L.append("| λ | ожид. | измер. | pass |")
        L.append("|---|---:|---:|---|")
        for r in ct["rows"]:
            L.append(f"| {r['lambda']} | {r['ic_exp']} | {r['ic_measured']} "
                     f"| {r['pass']} |")
        L.append(f"- overall: **{ct['overall']}**")
        L.append("")
    L.append(f"- **Run.json:** {json.dumps(report['run'], ensure_ascii=False)}")
    L.append(f"- **GPU:** {json.dumps(report.get('gpu') or {}, ensure_ascii=False)}")
    L.append("- **Reproduce:** `$env:PYTHONPATH=\\\"src;scripts\\\"; "
             ".\\\\scripts\\\\run.ps1 scripts/diag/surge_p2_20261225.py "
             f"--out reports/{out_stem.name}` (+ `--compare` <другое-stem> для RERUN; "
             "smoke на синтетике — `--stub-models`)")
    (out_stem.parent / f"{out_stem.name}.md").write_text("\n".join(L) + "\n",
                                                         encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
