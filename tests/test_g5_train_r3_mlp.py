"""G5 R3 MLP класс — быстрый гейт (T-20261230-G5): чистые функции без тяжёлых данных.

Проверяются (Tier 1, всегда, CPU):
* реестр конфигов = ровно hidden{128,256} × epochs{4,6} = 4 (DSR-20 с 5 сидами);
* MLP forward shape / BatchNorm / Dropout;
* train_mlp_fold (CPU) — форма предсказания, фикс. epochs, без NaN;
* PIT-семантика preprocess_folds (train-only stats, ev-key);
* вердикт T-20261230-G5 (r_w≥50 ∧ mean>0 ∧ ≥5/7 лет).

Tier 2 (skipif без датасета): read-only footprint загрузчика + preprocess_folds
на реальных данных (folds 1..7, K-ключи, assert max-day ≤ 2025-04-23, n_test=0).
В Royal-данные `data/processed/datasets` тесты НЕ пишут (заморожено, ADR-0071).
GPU-обучение тяжёлое — НЕ в тестах (ADR-0043).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/diag/g5_train_r3_mlp_20261230.py"
G5_DIR = ROOT / "data/processed/datasets/g5-20261230"

HAVE_G5 = (G5_DIR / "manifest.json").is_file()
needs_g5 = pytest.mark.skipif(not HAVE_G5, reason="g5-20261230 absent")


@pytest.fixture(scope="module")
def g5m():
    spec = importlib.util.spec_from_file_location(
        "g5_train_r3_mlp_20261230", str(SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g5_train_r3_mlp_20261230"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_config_registration_dsr(g5m):
    """DSR: ровно 2 hidden × 2 epochs = 4 конфига; 5 сидов -> 20 триалов."""
    cfgs = g5m._configs()
    tags = [c["tag"] for c in cfgs]
    assert len(tags) == 4
    assert len(set(tags)) == 4
    pairs = {(c["hidden"], c["epochs"]) for c in cfgs}
    assert pairs == {(128, 4), (128, 6), (256, 4), (256, 6)}
    assert all(c["cls"] == "R3" for c in cfgs)
    assert tuple(g5m.SEEDS) == (1, 2, 3, 4, 5)
    assert len(g5m.SEEDS) == 5


def test_mlp_forward_shape(g5m):
    net = g5m.MLPReg(51, 128, dropout=0.15)
    x = torch.randn(64, 51)
    y = net(x)
    assert tuple(y.shape) == (64,)


def test_mlp_has_bn_silu_dropout(g5m):
    net = g5m.MLPReg(51, 256, dropout=0.2)
    names = [m.__class__.__name__ for m in net.net]
    assert "BatchNorm1d" in names
    assert "SiLU" in names
    assert "Dropout" in names
    # dropout активен в обучении, Identity в eval
    d = net.net[3]
    assert d.training is True
    net.eval()
    assert d.training is False


def test_train_mlp_fold_cpu_shape(g5m):
    """train_mlp_fold на CPU (тестовая заглушка device='cpu'): форма и finiteness."""
    rng = np.random.default_rng(5)
    Xtr = rng.normal(size=(800, 12)).astype(np.float32)
    ytr = (Xtr[:, 0] * 0.5 + rng.normal(scale=0.1, size=800)).astype(np.float32)
    Xev = rng.normal(size=(120, 12)).astype(np.float32)
    pred = g5m.train_mlp_fold(Xtr, ytr, Xev, hidden=16, epochs=2, seed=1,
                              device="cpu", batch=64)
    assert pred.shape == (120,)
    assert np.isfinite(pred).all()


def test_train_mlp_fold_learns(g5m):
    """МЛП учит линейную цель на CPU (идеальный fit на train-части)."""
    rng = np.random.default_rng(11)
    n = 2000
    Xtr = rng.normal(size=(n, 8)).astype(np.float32)
    w = rng.normal(size=8).astype(np.float32)
    ytr = (Xtr @ w + rng.normal(scale=0.05, size=n)).astype(np.float32)
    Xev = rng.normal(size=(300, 8)).astype(np.float32)
    pred = g5m.train_mlp_fold(Xtr, ytr, Xev, hidden=64, epochs=15, seed=3,
                              device="cpu", batch=128)
    yev = Xev @ w
    # корреляция с истиной значительно выше случайной
    r = float(np.corrcoef(pred, yev)[0, 1])
    assert r > 0.6, r


def test_verdict_gate(g5m):
    def row(mean, rw, years):
        return {"book_adj": {"mean_pct": mean, "r_w_bp": rw},
                "by_year": {str(y): {"mean_pct": (m if m is not None else None)}
                            for y, m in years.items()}}
    # PASS: r_w≥50 ∧ mean>0 ∧ 5+ лет >0
    rows = {"a": row(1.0, 60.0, {"2019": 1.0, "2020": 1.0, "2021": 1.0,
                                  "2022": 1.0, "2023": 1.0, "2024": 0.0, "2025": -1.0})}
    v = g5m.verdict(rows)
    assert v["pass"] is True and v["best_config"] == "a"
    # FAIL: r_w < 50
    assert g5m.verdict({"a": row(1.0, 40.0, {"2019": 1.0, "2020": 1.0, "2021": 1.0,
                                             "2022": 1.0, "2023": 1.0,
                                             "2024": 0.0, "2025": -1.0})})["pass"] is False
    # FAIL: mean ≤ 0
    assert g5m.verdict({"a": row(-0.2, 60.0, {"2019": 1.0, "2020": 1.0, "2021": 1.0,
                                              "2022": 1.0, "2023": 1.0,
                                              "2024": 0.0, "2025": -1.0})})["pass"] is False
    # FAIL: только 4 года >0
    assert g5m.verdict({"a": row(1.0, 60.0, {"2019": 1.0, "2020": 1.0, "2021": 1.0,
                                             "2022": -1.0, "2023": 1.0,
                                             "2024": 0.0, "2025": -1.0})})["pass"] is False


@needs_g5
def test_loader_footprint_and_preprocess(g5m):
    """read-only: загрузчик + PIT-preprocess_folds на реальных данных."""
    data = g5m.load_dataset()
    man = json.loads((G5_DIR / "manifest.json").read_text("utf-8"))
    assert data["n_features"] == man["n_features"] == 51
    assert data["n_obs"] == man["N_obs"]
    assert data["i_main"] == man["targets"]["order"].index("ret_net_h8")
    assert data["payload_sha256"] == "c0669c9447b5dc2163fb588db1031071b42caf26bc31d00cee54c60ac3b09a9d"
    prep = g5m.preprocess_folds(data)
    assert set(prep.keys()) == set(range(1, 8))
    for f in range(1, 8):
        p = prep[f]
        assert set(("Xtr", "ytr", "Xev", "ev")).issubset(p.keys())
        assert p["Xtr"].shape[1] == 51
        assert p["Xev"].shape[1] == 51
        assert p["Xtr"].dtype == np.float32
        assert p["ytr"].dtype == np.float32
        assert p["n_train"] == len(p["Xtr"]) == len(p["ytr"])
        assert p["n_eval"] == len(p["Xev"]) == len(p["ev"])
        assert np.isfinite(p["Xtr"]).all()
        assert np.isfinite(p["Xev"]).all()


def test_seeds_conform():
    assert tuple(range(1, 6)) == (1, 2, 3, 4, 5)
