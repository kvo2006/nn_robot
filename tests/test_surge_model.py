"""SURGE-P2 — тесты моделей v3 волны P2 (PLAN-20261224v, AMEND-4,
пре-рег T-20261224-84).  Только МОДЕЛИ `src/nn_robot/models/surge_model.py`.

Проверяем (8 новых тестов, CPU-короткие, на маленьком синтетическом генераторе
ранга с плантацией сигнала; полный df-c1 НЕ читается/НЕ строится):
1. **zscore_finite** — финитные z ~ (0, 1), NaN сохраняются / константа -> NaN;
2. **slot_rank_ic** — независимый per-slot-pandas rank-Pearson как кросс-проверка
   и тривиальный монотонный случай = 1.0, NaN-исключение, min_names-фильтр;
3. **inner_purged_split** — хронология (train < eval), disjoint, purge/embargo;
4. **select_gbdt_hyperparams + fit_predict_gbdt_rank_v3** — ключи hp/rep,
   детерминизм двух вызовов select (== hp), форма/мета/детерминизм pred;
5. **fit_predict_mlp_rank selectivity + select_mlp_hyperparams** — байт-детерминизм
   двух вызовов, форма pred/meta, ключи hp/rep;
6. **stack_simplex_weights** — w на симплексе, минимизация MSE (идеальный oof ->
   вес ~1 на него), info {loss, solver, n_iter, w};
7. **apply_stack_score** — согласованность с ручным w0*z+w1*z (NaN-aware),
   ошибка на не-симплексном w;
8. **CUDA fail-fast** — device='gpu' без CUDA (monkeypatch) -> RuntimeError
   для GBDT и MLP; device='cpu' работает (нет тихого GPU-требования).

Без сети/GPU-зависимости: все фиты — device='cpu' (ЯВНО), engine='xgboost'.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from nn_robot.models import surge_model as S            # noqa: E402


# ---------------------------------------------------------------------------
# маленький синтетический генератор ранга (плантация сигнала, детерминизм)
# ---------------------------------------------------------------------------

def _synth(*, n_slots: int = 200, m_names: int = 24, n_feat: int = 6,
           train_frac: float = 0.85, seed: int = 0) -> tuple:
    """X (N, n_feat) f32, y_rank (N,), slot_of (N,) int64, tr/val bool-маски.

    Слоты хронологичны (slot-major порядок строк, как канонический клон).
    ``y_rank`` — перслотовый ранговый прокси латентного сигнала, с которым
    коррелирует X[:, 0]: модели способны выучить ненулевой IC.
    """
    rng = np.random.default_rng(seed)
    rows = n_slots * m_names
    slot_of = np.repeat(np.arange(n_slots, dtype=np.int64), m_names)
    X = rng.normal(size=(rows, n_feat)).astype(np.float32)
    u = np.zeros(rows)
    for s in range(n_slots):
        sl = slice(s * m_names, (s + 1) * m_names)
        lat = rng.normal(size=m_names)
        u[sl] = 0.8 * lat + 0.2 * rng.normal(size=m_names)
        X[sl, 0] = (0.6 * u[sl] + 0.4 * rng.normal(size=m_names)).astype(np.float32)
    y_rank = np.zeros(rows, dtype=np.float64)
    for s in range(n_slots):
        sl = slice(s * m_names, (s + 1) * m_names)
        y_rank[sl] = (np.argsort(np.argsort(u[sl])) + 1) / m_names
    tr = slot_of < int(n_slots * train_frac)
    return X, y_rank, slot_of, tr, ~tr


GBDT_HP = {"max_depth": 3, "learning_rate": 0.05, "min_child_weight": 50,
           "n_estimators": 20}
MLP_HP = {"n_epochs": 3, "lr": 1e-3, "dropout": 0.1}


def _ref_slot_rank_ic(score, y_rank, slot_of, mask, min_names: int) -> float:
    """Независимая per-slot реализация (pandas rank pct + Pearson) — кросс-проверка."""
    s = np.asarray(score, float)
    t = np.asarray(y_rank, float)
    sl = np.asarray(slot_of, np.int64)
    m = np.asarray(mask, bool)
    ics = []
    for sid in np.unique(sl[m & np.isfinite(s) & np.isfinite(t)]):
        sel = (sl == sid) & m & np.isfinite(s) & np.isfinite(t)
        x = pd.Series(s[sel]).rank(pct=True).to_numpy(dtype=float)
        y = pd.Series(t[sel]).rank(pct=True).to_numpy(dtype=float)
        if len(x) < min_names:
            continue
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            continue
        ics.append(float(np.corrcoef(x, y)[0, 1]))
    if not ics:
        raise ValueError("ref: нет слотов")
    return float(np.mean(ics))


# ---------------------------------------------------------------------------
# 1. zscore_finite
# ---------------------------------------------------------------------------

def test_zscore_finite_nan_aware():
    v = np.array([1.0, 2.0, 3.0, np.nan, 4.0])
    z = S.zscore_finite(v)
    fin = z[np.isfinite(z)]
    assert np.isnan(z[3])                              # NaN сохраняется
    assert len(fin) == 4
    assert abs(float(fin.mean())) < 1e-9               # mean ~ 0
    assert abs(float(np.std(fin)) - 1.0) < 1e-9        # std ~ 1
    # константный вход -> полностью NaN (сигнала нет)
    assert not np.isfinite(S.zscore_finite(np.full(5, 3.0))).any()
    # всё-NaN -> всё-NaN
    assert not np.isfinite(S.zscore_finite([np.nan, np.nan])).any()


# ---------------------------------------------------------------------------
# 2. slot_rank_ic
# ---------------------------------------------------------------------------

def test_slot_rank_ic_correct():
    # монотонный случай: перслотовый ранг совпадает -> IC = 1.0
    score = np.concatenate([np.arange(1, 7), np.array([9, 8, 7])])  # 6 + 3
    y = np.concatenate([np.arange(2, 14, 2), np.array([1, 2, 3])])
    slot_of = np.array([0] * 6 + [1] * 3, dtype=np.int64)
    mask = np.ones(len(score), dtype=bool)
    mask[2] = False                                          # NaN в score
    score = score.astype(float)
    score[2] = np.nan
    # слот 0 (5 финитных) -> IC 1.0; слот 1 (3) ниже min_names=5 -> исключён
    ic = S.slot_rank_ic(score, y, slot_of, mask=mask, min_names=5)
    assert abs(float(ic) - 1.0) < 1e-9

    # кросс-проверка на синтетике: независимый цикл == наша функция
    X, y_rank, slot_of2, tr, _ = _synth(n_slots=60, m_names=24, seed=3)
    mask = tr.copy()
    ref = _ref_slot_rank_ic(X[:, 0], y_rank, slot_of2, mask, min_names=S.MIN_NAMES)
    got = S.slot_rank_ic(X[:, 0], y_rank, slot_of2, mask=mask,
                         min_names=S.MIN_NAMES)
    assert abs(ref - got) < 1e-9


# ---------------------------------------------------------------------------
# 3. inner_purged_split
# ---------------------------------------------------------------------------

def test_inner_purged_split_chronology():
    X, y_rank, slot_of, tr, _ = _synth(seed=5)
    itr, iev = S.inner_purged_split(slot_of, tr)
    tr_slots = np.unique(slot_of[itr])
    ev_slots = np.unique(slot_of[iev])
    assert tr_slots.max() < ev_slots.min()              # хронология: train < eval
    assert not set(tr_slots) & set(ev_slots)            # disjoint
    assert set(tr_slots) | set(ev_slots) <= set(np.unique(slot_of[tr]))  # внутри tr
    # embargo: eval не начинается с самых первых слотов внутреннего eval-набора
    all_ev = set(np.unique(slot_of[tr])) - set(tr_slots)
    assert ev_slots.min() >= min(all_ev) + S.INNER_EMBARGO_SLOTS
    # purge: train-срез обрезан с хвоста (нет самых поздних слотов tr)
    assert tr_slots.max() < max(np.unique(slot_of[tr])) - S.INNER_PURGE_SLOTS + 1


# ---------------------------------------------------------------------------
# 4. select_gbdt_hyperparams + fit_predict_gbdt_rank_v3
# ---------------------------------------------------------------------------

def test_select_gbdt_hyperparams_and_fit_gbdt():
    X, y_rank, slot_of, tr, val = _synth(seed=11)
    grid = {"max_depth": [3, 5], "learning_rate": [0.05],
            "min_child_weight": [50], "n_estimators": [20]}
    hp1, rep1 = S.select_gbdt_hyperparams(
        X, y_rank, slot_of, tr, val, engine="xgboost", device="cpu", grid=grid)
    hp2, rep2 = S.select_gbdt_hyperparams(
        X, y_rank, slot_of, tr, val, engine="xgboost", device="cpu", grid=grid)
    assert set(hp1) == {"max_depth", "learning_rate", "min_child_weight",
                        "n_estimators"}
    assert 1 <= hp1["n_estimators"] <= 400
    for k in ("grid", "inner_ic", "best_ic", "n_folds", "n_candidates"):
        assert k in rep1, f"rep не содержит {k}"
    assert rep1["n_candidates"] == 2 and rep1["n_folds"] == 1
    assert np.isfinite(rep1["best_ic"])
    assert hp1 == hp2                                  # детерминизм отбора (==)
    assert rep1["best_ic"] == rep2["best_ic"]

    Xtr, ytr, slt = X[tr], y_rank[tr], slot_of[tr]
    Xpr = X[val]
    pred1, meta1 = S.fit_predict_gbdt_rank_v3(
        Xtr, ytr, slt, Xpr, GBDT_HP, seeds=(0, 1), engine="xgboost",
        device="cpu")
    pred2, _ = S.fit_predict_gbdt_rank_v3(
        Xtr, ytr, slt, Xpr, GBDT_HP, seeds=(0, 1), engine="xgboost",
        device="cpu")
    assert pred1.shape == (len(Xpr),)
    assert np.isfinite(pred1).all()
    for k in ("hp", "engine", "device", "seeds", "groups", "n_fit"):
        assert k in meta1, f"meta не содержит {k}"
    assert meta1["engine"] == "xgboost" and meta1["seeds"] == (0, 1)
    assert meta1["groups"] >= 2 and meta1["n_fit"] >= 100
    assert np.allclose(pred1, pred2, atol=1e-9)        # детерминизм pred (==)


# ---------------------------------------------------------------------------
# 5. fit_predict_mlp_rank + select_mlp_hyperparams
# ---------------------------------------------------------------------------

def test_fit_predict_mlp_rank_determinism_shape_and_select():
    X, y_rank, slot_of, tr, val = _synth(seed=21)
    Xtr, ytr, slt = X[tr], y_rank[tr], slot_of[tr]
    Xpr = X[val]
    pred1, meta1 = S.fit_predict_mlp_rank(
        Xtr, ytr, slt, Xpr, MLP_HP, seeds=(7, 11), device="cpu")
    pred2, meta2 = S.fit_predict_mlp_rank(
        Xtr, ytr, slt, Xpr, MLP_HP, seeds=(7, 11), device="cpu")
    assert pred1.shape == (len(Xpr),)
    assert np.isfinite(pred1).all()
    assert np.array_equal(pred1, pred2)                # байт-детерминизм (==)
    assert meta1["device"] == "cpu"
    assert meta1["seeds"] == (7, 11)
    assert meta1["n_hidden"] == S.MLP_HIDDEN
    assert len(meta1["per_seed"]) == 2

    # отбор hp MLP: ключи и структура rep, детерминизм
    grid = {"n_epochs": [2, 3], "lr": [1e-3], "dropout": [0.0]}
    hp1, rep1 = S.select_mlp_hyperparams(
        X, y_rank, slot_of, tr, val, device="cpu", grid=grid)
    hp2, rep2 = S.select_mlp_hyperparams(
        X, y_rank, slot_of, tr, val, device="cpu", grid=grid)
    assert set(hp1) == {"n_epochs", "lr", "dropout"}
    for k in ("grid", "inner_ic", "best_ic", "n_folds", "n_candidates"):
        assert k in rep1
    assert rep1["n_candidates"] == 2
    assert hp1 == hp2 and rep1["best_ic"] == rep2["best_ic"]


# ---------------------------------------------------------------------------
# 6. stack_simplex_weights
# ---------------------------------------------------------------------------

def test_stack_simplex_weights_properties():
    rng = np.random.default_rng(42)
    n = 500
    sig = rng.normal(size=n)
    y_rank = sig + 0.1 * rng.normal(size=n)
    oof_gbdt = y_rank.copy()                          # идеальная компонента
    oof_mlp = rng.normal(size=n)                      # чистый шум
    w, info = S.stack_simplex_weights(oof_gbdt, oof_mlp, y_rank, max_iter=3000)
    assert w.shape == (2,) and w.min() >= 0.0
    assert abs(float(w.sum()) - 1.0) < 1e-9
    assert w[0] > w[1] and w[0] > 0.9                 # минимизация: вес ~1 на идеал
    for k in ("loss", "solver", "n_iter", "w"):
        assert k in info, f"info не содержит {k}"
    assert info["loss"] == "mse" and info["solver"] == "projected_gradient"
    assert abs(sum(info["w"]) - 1.0) < 1e-9

    # NaN-паттерн: учитываются ТОЛЬКО общие финитные ячейки (idx2 и idx4)
    a = np.array([1.0, np.nan, 3.0, np.nan, 2.0])
    b = np.array([np.nan, 2.0, 3.0, np.nan, 4.0])
    yy = np.array([0.1, 0.2, 0.3, np.nan, 0.4])
    w2, info2 = S.stack_simplex_weights(a, b, yy)
    assert info2["n_common"] == 2                    # idx2, idx4 (общие у всех)
    assert abs(float(w2.sum()) - 1.0) < 1e-9
    assert w2.min() >= 0.0


# ---------------------------------------------------------------------------
# 7. apply_stack_score
# ---------------------------------------------------------------------------

def test_apply_stack_score_blend_consistency():
    S1 = np.array([[1.0, np.nan, 3.0], [4.0, 5.0, np.nan]])
    S2 = np.array([[2.0, np.nan, 1.0], [0.0, 9.0, np.nan]])
    w = np.array([0.4, 0.6])
    out = S.apply_stack_score(S1, S2, w)
    z1 = S.zscore_finite(S1)
    z2 = S.zscore_finite(S2)
    both = np.isfinite(z1) & np.isfinite(z2)
    exp = np.full_like(z1, np.nan)
    exp[both] = w[0] * z1[both] + w[1] * z2[both]
    assert np.allclose(out, exp, equal_nan=True)      # согласованность с блендом
    # NaN там, где хотя бы одна компонента не финитна
    assert not np.isfinite(out[0, 1]).any() and not np.isfinite(out[1, 2]).any()
    # не-симплексный w -> ValueError
    with pytest.raises(ValueError):
        S.apply_stack_score(S1, S2, np.array([0.8, 0.8]))


# ---------------------------------------------------------------------------
# 8. CUDA fail-fast (без тихого CPU)
# ---------------------------------------------------------------------------

def test_cuda_fail_fast_no_silent_cpu(monkeypatch):
    X, y_rank, slot_of, tr, val = _synth(seed=31)
    Xtr, ytr, slt = X[tr], y_rank[tr], slot_of[tr]
    Xpr = X[val]
    # имитируем отсутствие CUDA на уровне модулей, где делается проверка
    import nn_robot.models.hh_n1_multitask as n1m
    import nn_robot.models.surge_model as sm
    monkeypatch.setattr(n1m, "cuda_available_torch", lambda: False)
    monkeypatch.setattr(sm, "cuda_available_torch", lambda: False)
    with pytest.raises(RuntimeError):
        S.fit_predict_mlp_rank(Xtr, ytr, slt, Xpr, MLP_HP, seeds=(7,),
                               device="gpu")
    with pytest.raises(RuntimeError):
        S.fit_predict_gbdt_rank_v3(Xtr, ytr, slt, Xpr, GBDT_HP, seeds=(0,),
                                   engine="xgboost", device="gpu")
    # явный cpu — работает (не «тихий GPU»)
    p1, _ = S.fit_predict_mlp_rank(Xtr, ytr, slt, Xpr, MLP_HP, seeds=(7,),
                                   device="cpu")
    assert np.isfinite(p1).all()
    p2, _ = S.fit_predict_gbdt_rank_v3(Xtr, ytr, slt, Xpr, GBDT_HP, seeds=(0,),
                                       engine="xgboost", device="cpu")
    assert np.isfinite(p2).all()
