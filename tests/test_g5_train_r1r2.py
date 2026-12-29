"""G5 R1+R2 классы — быстрый гейт (T-20261230-G5): чистые функции без тяжёлых данных.

Проверяются (Tier 1, всегда):
* ridge closed-form  ≡ sklearn Ridge (fit_intercept=False);
* GPU FISTA elastic-net ≡ sklearn ElasticNet (скоуп-параметры совпадают);
* impute/impute_std/fold_stats — PIT-семантика (train-only медиана, std-guard);
* OOF → (20087,153) матрица + CS-центрирование (mean≈0 внутри слота);
* вердикт T-20261230-G5 (r_w≥50 ∧ mean>0 ∧ ≥5/7 лет).

Tier 2 (skipif без датасета): read-only проверка footprint загрузчика
(n_features/фолды/assert max-day ≤ 2025-04-23, n_test=0) — без полных копий.
В Royal-данные `data/processed/datasets` тесты НЕ пишут (заморожено, ADR-0071).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import sklearn
from sklearn.linear_model import ElasticNet, Ridge

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/diag/g5_train_r1r2_20261230.py"
G5_DIR = ROOT / "data/processed/datasets/g5-20261230"

HAVE_G5 = (G5_DIR / "manifest.json").is_file()
needs_g5 = pytest.mark.skipif(not HAVE_G5, reason="g5-20261230 absent")


@pytest.fixture(scope="module")
def g5r():
    spec = importlib.util.spec_from_file_location(
        "g5_train_r1r2_20261230", str(SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g5_train_r1r2_20261230"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def synth():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(400, 10)).astype(np.float64)
    w = rng.normal(size=10)
    y = X @ w + rng.normal(scale=0.1, size=400)
    Xs = (X - X.mean(axis=0)) / X.std(axis=0)
    return Xs, y


def _torch_on_cpu(g5r, X, y, kind, **kw):
    import torch
    Xt = torch.as_tensor(X, dtype=torch.float64)
    yt = torch.as_tensor(y, dtype=torch.float64)
    if kind == "ridge":
        return g5r.ridge_weights(Xt, yt, float(kw["alpha"])).detach().cpu().numpy()
    return g5r.fista_elastic(Xt, yt, float(kw["alpha"]), float(kw["l1_ratio"]),
                             n_iter=int(kw.get("n_iter", 8000)),
                             tol=float(kw.get("tol", 1e-11))).detach().cpu().numpy()


def test_ridge_matches_sklearn(g5r, synth):
    X, y = synth
    for alpha in (10.0, 1.0):
        w_ours = _torch_on_cpu(g5r, X, y, "ridge", alpha=alpha)
        m = Ridge(alpha=alpha, fit_intercept=False, solver="cholesky")
        m.fit(X, y)
        assert np.max(np.abs(w_ours - m.coef_)) < 1e-6, alpha


def test_fista_elastic_matches_sklearn(g5r, synth):
    """FISTA (α в моей несмасштабированной нотации) ≡ sklearn ElasticNet
    (sklearn делит MSE на n): my α = n·sklearn_α при том же l1_ratio."""
    X, y = synth
    n = float(len(X))
    for ratio in (0.9, 0.5):
        sk = ElasticNet(alpha=1.0, l1_ratio=ratio, fit_intercept=False,
                        max_iter=100000, tol=1e-12)
        sk.fit(X, y)
        w_ours = _torch_on_cpu(g5r, X, y, "elastic", alpha=n, l1_ratio=ratio,
                               n_iter=30000, tol=1e-13)
        assert np.max(np.abs(X @ w_ours - X @ sk.coef_)) < 1e-6, ratio
        assert np.max(np.abs(w_ours - sk.coef_)) < 1e-6, ratio


def test_fista_sparse_structure_l1_09(g5r, synth):
    """l1_ratio=0.9 сильнее регyляризации L1 => больше нулевых весов, чем l1=.5."""
    X, y = synth
    n = float(len(X))
    w9 = _torch_on_cpu(g5r, X, y, "elastic", alpha=n, l1_ratio=0.9)
    w5 = _torch_on_cpu(g5r, X, y, "elastic", alpha=n, l1_ratio=0.5)
    assert int((np.abs(w9) < 1e-6).sum()) >= int((np.abs(w5) < 1e-6).sum())


def test_fold_stats_median_impute(g5r):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 4))
    X[::7, 1] = np.nan
    st = g5r.fold_stats(X)
    assert np.allclose(st["med"][1], np.nanmedian(X[:, 1]))
    Xi = g5r.impute(X, st)
    assert np.isfinite(Xi).all()
    # NaN-ячейки заполняются train-медианой
    assert np.allclose(Xi[0, 1], st["med"][1])
    Xz = g5r.impute_std(X, st)
    assert np.isfinite(Xz).all()
    assert abs(float(Xz[:, 0].mean())) < 1e-2               # z-центрирование (колонка без NaN)
    assert abs(float(Xz[:, 0].std()) - 1.0) < 1e-2
    # колонка с NaN: после impute медианой дисперсия чуть падает, но остаётся ~1
    assert 0.5 < float(np.nanstd(Xz[:, 1])) < 1.5


def test_fold_stats_constant_col_guard(g5r):
    X = np.zeros((50, 3), dtype=np.float64)
    X[:, 2] = 5.0
    st = g5r.fold_stats(X)
    assert st["std"][2] == 1.0                       # std-guard (без /0)
    Xi = g5r.impute_std(X, st)
    assert np.isfinite(Xi).all()


def test_build_g_matrix_and_cs_center(g5r):
    rng = np.random.default_rng(3)
    n = 2000
    slot = rng.integers(0, 50, size=n)
    name = rng.integers(0, 20, size=n)
    val = rng.normal(size=n)
    val[rng.random(n) < 0.05] = np.nan
    S = g5r.build_g_matrix(val, slot, name)
    assert S.shape == (g5r.N_SLOTS, g5r.N_NAMES)
    G = g5r.cs_center(S)
    assert G.shape == S.shape
    # CS-центрирование: среднее по конечным именам в каждом слоте ≈ 0
    mu = np.full(S.shape[0], np.nan)
    mu[np.isfinite(G).any(axis=1)] = np.nanmean(G[np.isfinite(G).any(axis=1)], axis=1)
    ok = ~np.isnan(mu)
    assert np.all(np.abs(mu[ok]) < 1e-12)
    # NaN-паттерн без изменений
    assert np.array_equal(np.isfinite(S), np.isfinite(G))


def test_verdict_gate(g5r):
    def row(mean, rw, years):
        return {"book_adj": {"mean_pct": mean, "r_w_bp": rw},
                "by_year": {str(y): {"mean_pct": (m if m is not None else None)}
                            for y, m in years.items()}}
    # PASS: r_w≥50 ∧ mean>0 ∧ 5+ лет >0
    rows = {"a": row(1.0, 60.0, {"2019": 1.0, "2020": 1.0, "2021": 1.0,
                                  "2022": 1.0, "2023": 1.0, "2024": 0.0, "2025": -1.0})}
    v = g5r.verdict(rows)
    assert v["pass"] is True and v["best_config"] == "a"
    # FAIL: r_w < 50
    rows2 = {"a": row(1.0, 40.0, {"2019": 1.0, "2020": 1.0, "2021": 1.0,
                                   "2022": 1.0, "2023": 1.0, "2024": 0.0, "2025": -1.0})}
    assert g5r.verdict(rows2)["pass"] is False
    # FAIL: mean ≤ 0
    rows3 = {"a": row(-0.2, 60.0, {"2019": 1.0, "2020": 1.0, "2021": 1.0,
                                    "2022": 1.0, "2023": 1.0, "2024": 0.0, "2025": -1.0})}
    assert g5r.verdict(rows3)["pass"] is False
    # FAIL: только 4 года >0
    rows4 = {"a": row(1.0, 60.0, {"2019": 1.0, "2020": 1.0, "2021": 1.0,
                                   "2022": -1.0, "2023": 1.0, "2024": 0.0, "2025": -1.0})}
    assert g5r.verdict(rows4)["pass"] is False


def test_config_registration(g5r):
    cfgs = g5r._configs()
    tags = [c["tag"] for c in cfgs]
    assert len(tags) == 6
    assert len(set(tags)) == 6
    cls = [c["cls"] for c in cfgs]
    assert cls.count("R1") == 4 and cls.count("R2") == 2
    # DSR: ровно ridge α{10,1} · elastic l1{0.9,0.5} · xgb 2 конфига
    assert sorted(tags) == sorted([
        "r1_ridge_a10", "r1_ridge_a1", "r1_el_09", "r1_el_05",
        "xgb_md6_lr03", "xgb_md4_lr05"])


@needs_g5
def test_loader_footprint_readonly(g5r):
    """read-only footprint загрузчика: n_features/фолды/assert max-day/n_test=0."""
    data = g5r.load_dataset()
    man = json.loads((G5_DIR / "manifest.json").read_text("utf-8"))
    assert data["n_features"] == man["n_features"] == 51
    assert data["n_obs"] == man["N_obs"]
    assert set(data["folds"].keys()) == set(range(1, 8))
    for f in range(1, 8):
        for k in ("train", "fit", "stop", "eval"):
            assert data["folds"][f][k].ndim == 1, (f, k)
    assert data["i_main"] == man["targets"]["order"].index("ret_net_h8")
    assert data["target_main"] == "ret_net_h8"
    assert data["target_ref"] == "rank_pct_h8"
    assert data["payload_sha256"] == "c0669c9447b5dc2163fb588db1031071b42caf26bc31d00cee54c60ac3b09a9d"


def test_sklearn_available():
    assert int(sklearn.__version__.split(".")[0]) >= 1
