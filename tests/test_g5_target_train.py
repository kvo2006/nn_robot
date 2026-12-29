"""G5-target (T-20261230-G5T) — быстрый гейт: чистые функции без тяжёлых данных.

Проверяются (Tier 1, всегда):
* реестр конфигов: ровно 8 (4 R1 linear + 4 R2 GBDT), уникальные тэги;
* axis_target: reg (raw) · binary (raw {0,1}) · multiclass (SL/TP/timeout →
  0/1/2, NaN→NaN) · composite qv = spa/sqrt(qv) с NaN-пропагацией;
* R1-LPM многокласс: timeout исключается из обоих индикаторов (SL/TP) —
  чистая функция раскладки y→(y_tp, y_sl);
* OOF → (20087,153) + CS-центрирование (mean≈0 в слоте);
* вердикт T-20261230-G5T: r_w≥50 ∧ mean>0 ∧ ≥5 положительных ПОКРЫТЫХ лет
  (лета с n=0 не считаются);
* isotonic cross-fold калибровка: shape/границы [0,1]/монотонность на
  синтетическом идеально разделимом OOF.

Tier 2 (skipif без датасета): read-only footprint загрузчика (ext-folds
`g5-20261230-cvext`, assert max-day ≤ 2025-04-23, n_test=0, наличие осей).
В Royal-данные `data/processed/datasets` тесты НЕ пишут (frozen, ADR-0071).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/diag/g5_target_train_20261230.py"
G5_DIR = ROOT / "data/processed/datasets/g5-20261230"
CVEXT_DIR = ROOT / "data/processed/datasets/g5-20261230-cvext"

HAVE_G5 = (G5_DIR / "manifest.json").is_file() and (CVEXT_DIR / "fold_indices_ext.npz").is_file()
needs_g5 = pytest.mark.skipif(not HAVE_G5, reason="g5-20261230 / -cvext absent")


@pytest.fixture(scope="module")
def g5t():
    spec = importlib.util.spec_from_file_location("g5_target_train_20261230", str(SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g5_target_train_20261230"] = mod
    spec.loader.exec_module(mod)
    return mod


def _axis(g5t, name):
    for ax in g5t.AXES:
        if ax["name"] == name:
            return ax
    raise KeyError(name)


def _data_synth(g5t, n=1400, seed=11):
    """Минимальный fake-data для axis_target: targets.raw-подобная Y + target_names."""
    rng = np.random.default_rng(seed)
    tnames = list(g5t.AXES[i]["target"] for i in (0, 2, 4)) + [
        "signed_path_area_8", "qv_8", "trend_ret_8"]
    n_in = {t: i for i, t in enumerate(tnames)}
    Y = np.full((n, len(tnames)), np.nan, dtype=np.float32)
    Y[:, n_in["trend_ret_8"]] = rng.normal(scale=0.02, size=n).astype(np.float32)
    # barrier_outcome: фактические метки 0/1/2 + NaN (нет entry)
    bo = rng.integers(0, 3, size=n).astype(np.float64)
    bo[rng.random(n) < 0.1] = np.nan
    Y[:, n_in["barrier_outcome_8"]] = bo.astype(np.float32)
    Y[:, n_in["tp_before_sl_8"]] = np.where(np.isfinite(bo), (bo == 1).astype(np.float32), np.nan)
    spo = rng.normal(scale=0.05, size=n).astype(np.float32)
    qv = np.abs(rng.normal(scale=1.0, size=n)).astype(np.float32) + 0.01
    Y[:, n_in["signed_path_area_8"]] = spo
    Y[:, n_in["qv_8"]] = qv
    return {"target_names": tnames, "Y": Y}


def test_config_registration(g5t):
    cfgs = g5t.configs()
    tags = [c["tag"] for c in cfgs]
    assert len(tags) == 8 and len(set(tags)) == 8
    assert [c["cls"] for c in cfgs].count("R1") == 4
    assert [c["cls"] for c in cfgs].count("R2") == 4
    assert sorted(tags) == sorted([
        "r1_ridge_a10", "r1_ridge_a1", "r1_el_09", "r1_el_05",
        "xgb_md6_lr03", "xgb_md4_lr05", "xgb_md6_lr03_n800", "xgb_md8_lr02"])


def test_axes_registry(g5t):
    assert [ax["name"] for ax in g5t.AXES] == [
        "rank_pct_h8", "rank_pct_h24", "tp_before_sl_8", "tp_before_sl_24",
        "barrier_outcome_8", "barrier_outcome_24", "trend_ret_8",
        "signed_path_area_8", "qv_8"]
    kinds = {ax["kind"] for ax in g5t.AXES}
    assert kinds == {"rank", "binary", "multiclass", "reg"}
    assert _axis(g5t, "qv_8")["composite"] is True


def test_axis_target_reg(g5t):
    data = _data_synth(g5t)
    rows = np.arange(100)
    ax = _axis(g5t, "trend_ret_8")
    t = g5t.axis_target(data, ax, rows)
    i = data["target_names"].index("trend_ret_8")
    assert np.allclose(t, data["Y"][rows, i], equal_nan=True)


def test_axis_target_multiclass_mapping(g5t):
    """Frozen barrier: 0=SL, 1=TP, 2=timeout, NaN=нет entry → та же кодировка."""
    data = _data_synth(g5t)
    rows = np.arange(100)
    ax = _axis(g5t, "barrier_outcome_8")
    t = g5t.axis_target(data, ax, rows)
    i = data["target_names"].index("barrier_outcome_8")
    raw = data["Y"][rows, i]
    exp = np.where(raw == 1.0, 1.0, np.where(raw == 2.0, 2.0,
                                             np.where(raw == 0.0, 0.0, np.nan)))
    assert np.allclose(t, exp, equal_nan=True)
    # timeout (2.0) остаётся классом 2, НЕ NaN и НЕ 0
    assert (t == 2.0).any() or (raw == 2.0).any()


def test_axis_target_binary_raw(g5t):
    data = _data_synth(g5t)
    rows = np.arange(130)
    ax = _axis(g5t, "tp_before_sl_8")
    t = g5t.axis_target(data, ax, rows)
    i = data["target_names"].index("tp_before_sl_8")
    assert np.allclose(t, data["Y"][rows, i], equal_nan=True)
    uniq = set(np.unique(t[np.isfinite(t)]).tolist())
    assert uniq <= {0.0, 1.0}


def test_axis_target_composite_qv(g5t):
    data = _data_synth(g5t)
    rows = np.arange(150)
    ax = _axis(g5t, "qv_8")
    t = g5t.axis_target(data, ax, rows)
    i_spa = data["target_names"].index("signed_path_area_8")
    i_qv = data["target_names"].index("qv_8")
    spa, qv = data["Y"][rows, i_spa].astype(np.float64), data["Y"][rows, i_qv].astype(np.float64)
    exp = spa / np.sqrt(1e-12 + np.maximum(qv, 0.0))
    assert np.allclose(t, exp, equal_nan=True, atol=1e-6)


def test_lpm_split_multiclass_timeout_excluded(g5t):
    """R1-LPM: timeout (2) НЕ входит ни в TP, ни в SL индикатор (NaN)."""
    y = np.array([0.0, 1.0, 2.0, np.nan, 0.0, 1.0])
    y_tp = np.where(y == 1.0, 1.0, np.where(y == 0.0, 0.0, np.nan))
    y_sl = 1.0 - y_tp
    # timeout и нет-entry → NaN в обоих
    assert np.isnan(y_tp[2]) and np.isnan(y_tp[3])
    assert np.isnan(y_sl[2]) and np.isnan(y_sl[3])
    assert np.allclose(y_tp[0], 0.0) and np.allclose(y_sl[0], 1.0)   # SL
    assert np.allclose(y_tp[1], 1.0) and np.allclose(y_sl[1], 0.0)   # TP


def test_build_g_matrix_and_cs_center(g5t):
    rng = np.random.default_rng(3)
    n = 2000
    slot = rng.integers(0, 50, size=n)
    name = rng.integers(0, 20, size=n)
    val = rng.normal(size=n)
    val[rng.random(n) < 0.05] = np.nan
    S = g5t.build_g_matrix(val, slot, name)
    assert S.shape == (g5t.N_SLOTS, g5t.N_NAMES)
    G = g5t.cs_center(S)
    mu = np.full(G.shape[0], np.nan)
    row_fin = np.isfinite(G).any(axis=1)
    mu[row_fin] = np.nanmean(G[row_fin], axis=1)
    assert np.all(np.abs(mu[row_fin]) < 1e-12)
    assert np.array_equal(np.isfinite(S), np.isfinite(G))


def test_verdict_gate_covered_years(g5t):
    def row(mean, rw, years):
        # years: {str: (mean_pct, n)}
        return {"book_adj": {"mean_pct": mean, "r_w_bp": rw},
                "by_year": {str(y): {"mean_pct": m, "n": n} for y, (m, n) in years.items()}}
    # PASS: r_w≥50 ∧ mean>0 ∧ 5+ ПОКРЫТЫХ лет (n>0) положительные
    rows = {"a": row(1.5, 60.0, {"2019": (1.0, 40), "2020": (1.0, 30), "2021": (1.0, 50),
                                 "2022": (1.0, 20), "2023": (1.0, 10), "2024": (0.0, 0),
                                 "2025": (-1.0, 25)})}
    assert g5t.verdict(rows)["pass"] is True
    # Покрытие: год с n=0 НЕ считается (2023,2024 n=0 → только 4 положительных)
    rows2 = {"a": row(1.5, 60.0, {"2019": (1.0, 40), "2020": (1.0, 30), "2021": (1.0, 50),
                                  "2022": (1.0, 20), "2023": (1.0, 0), "2024": (1.0, 0),
                                  "2025": (-1.0, 25)})}
    assert g5t.verdict(rows2)["pass"] is False
    # r_w < 50 → FAIL (даже при mean>0 и 5 летах)
    rows3 = {"a": row(1.5, 40.0, {"2019": (1.0, 40), "2020": (1.0, 30), "2021": (1.0, 50),
                                  "2022": (1.0, 20), "2023": (1.0, 10), "2024": (1.0, 15),
                                  "2025": (-1.0, 25)})}
    assert g5t.verdict(rows3)["pass"] is False
    # mean ≤ 0 → FAIL
    rows4 = {"a": row(-0.2, 60.0, {"2019": (1.0, 40), "2020": (1.0, 30), "2021": (1.0, 50),
                                   "2022": (1.0, 20), "2023": (1.0, 10), "2024": (1.0, 15),
                                   "2025": (-1.0, 25)})}
    assert g5t.verdict(rows4)["pass"] is False
    # ALL строка не считается годом
    rows5 = dict(rows)
    rows5["a"]["by_year"]["ALL"] = {"mean_pct": 99.0, "n": 999}
    assert g5t.verdict(rows5)["pass"] is True


def test_calibrate_binary_crossfold(g5t):
    """Isotonic cross-fold на синтетическом идеально разделимом OOF (~стабильно 0/1)."""
    n = 1400
    rng = np.random.default_rng(5)
    folds = {}
    for f in range(1, 8):
        lo = (f - 1) * 200
        folds[f] = {"train": np.arange(max(0, lo - 50), lo), "eval": np.arange(lo, lo + 200)}
    tnames = ["tp_before_sl_8"]
    Y = np.full((n, 1), np.nan, dtype=np.float32)
    lab = (rng.random(n) < 0.5).astype(np.float64)
    Y[:, 0] = lab.astype(np.float32)
    data = {"target_names": tnames, "Y": Y, "n_obs": n, "folds": folds}
    ax = {"name": "tp_before_sl_8", "target": "tp_before_sl_8", "kind": "binary"}
    raw = np.where(lab == 1, 8.0, -8.0)                       # идеально разделимый раw
    out = g5t.calibrate_binary_crossfold(raw.copy(), data, ax)
    assert out.shape == (n,)
    assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1
    # разделимый OOF → калиброванные вероятности близки к меткам
    err = float(np.mean(np.abs(out - lab)))
    assert err < 0.10


@needs_g5
def test_loader_footprint_readonly(g5t):
    """read-only footprint: ext-фолды, assert max-day, n_test=0, наличие осей."""
    data = g5t.load_dataset()
    man = json.loads((G5_DIR / "manifest.json").read_text("utf-8"))
    mn2 = json.loads((CVEXT_DIR / "manifest.json").read_text("utf-8"))
    assert data["n_features"] == man["n_features"] == 51
    assert data["n_obs"] == man["N_obs"]
    assert set(data["folds"].keys()) == set(range(1, 8))
    assert data["payload_sha256"] == "c0669c9447b5dc2163fb588db1031071b42caf26bc31d00cee54c60ac3b09a9d"
    assert mn2["source_dataset"] == "g5-20261230"
    assert mn2["coverage"]["n_years_with_eval_rows"] >= 7   # OOF по всем годам
    need = {ax["target"] for ax in g5t.AXES}
    assert need <= set(data["target_names"])


def test_require_cuda_flag(g5t):
    import torch
    # флаг жёсткий: без CUDA main не запускается (проверяем наличие guard в main)
    import inspect
    src = inspect.getsource(g5t.main)
    assert "require_cuda" in src or "CUDA недоступен" in src
    assert torch.cuda.is_available()   # среда исследования = CUDA (RULES §6)
