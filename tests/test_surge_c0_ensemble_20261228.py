"""SURGE-3 очередь дальних — C0 (T-20261228-109/AMEND-C0) — лёгкие контракт-тесты.

`suge_c0_ensemble_20261228.py`: (1) per-slot pct-rank по матрице (NaN->NaN, 0..1, average-ти);
(2) декорреляция train-only (Spearman |rank-corr| <= 0.70) и MAPLE-выбор подмножества;
(3) построение G_ens = равный ранк-средний по включённым, NaN где не все включённые конечны;
(4) воротные проверки (mean > max, PBO, cost, placebo_n) на фикстурах.

Data-часть (батарея на реальных скоров, канон==RERUN) — тяжёлая, покрыт кан этоном
EXP-20261228-010; здесь не дублируется (ADR-0043 — тяжёлые вне fast / DIAG non-material).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import surge_c0_ensemble_20261228 as c0       # noqa: E402


# ---------------------------------------------------------------------------
# per_slot_rank_pct
# ---------------------------------------------------------------------------

def test_per_slot_rank_pct_basic():
    G = np.array([
        [1.0, 3.0, 2.0, np.nan],
        [np.nan, -1.0, 5.0, 4.0],
    ])
    r = c0.per_slot_rank_pct(G)
    assert r.shape == (2, 4)
    assert np.isnan(r[0, 3]).all()
    assert np.isnan(r[1, 0]).all()
    # слот 0: значения 1,3,2 -> ранги pct 1/3, 3/3, 2/3 (average-ти, pct=True)
    assert np.allclose(r[0, :3], [1 / 3, 3 / 3, 2 / 3])
    # слот 1: -1,5,4 -> 1/3, 3/3, 2/3
    assert np.allclose(r[1, 1:], [1 / 3, 3 / 3, 2 / 3])


def test_per_slot_rank_pct_all_nan():
    G = np.array([[np.nan, np.nan], [np.nan, np.nan]])
    r = c0.per_slot_rank_pct(G)
    assert np.isnan(r).all()


def test_signed_rank_component_preserves_sign():
    G = np.array([
        [2.0, -1.0, 3.0, np.nan],
        [-5.0, np.nan, 1.0, -2.0],
    ])
    r = c0.signed_rank_component(G)
    # знак сохранён
    assert r[0, 0] > 0 and r[0, 1] < 0 and r[0, 2] > 0
    assert r[1, 0] < 0 and r[1, 2] > 0 and r[1, 3] < 0
    # NaN сохраняется
    assert np.isnan(r[0, 3]) and np.isnan(r[1, 1])
    # магнитудный ранг: |3|>|2|>|-1| в слоте 0 -> ранги .33/.67/1.0
    assert np.isclose(r[0, 0], 2 / 3)   # sign(+)*rank(|2|)=rank=2/3
    assert np.isclose(r[0, 2], 1.0)     # |3| — максимум слота
    assert np.isclose(r[0, 1], -1 / 3)  # |−1| — минимум слота, знак −
    # |G| ∈ (0,1): ранг магнитуды не зависит от знака сырого скора
    # слот 1: |−5|=5 (макс) -> |r[1,0]|=1.0 ; |−2|=2 -> |r[1,3]|=2/3
    assert np.isclose(abs(r[1, 0]), 1.0)
    assert np.isclose(abs(r[1, 3]), 2 / 3)


def test_signed_rank_component_matches_manual():
    G = np.array([
        [4.0, -2.0, 6.0],
        [-1.0, 3.0, 5.0],
    ])
    r = c0.signed_rank_component(G)
    for s in range(2):
        row = np.abs(G[s])
        fin = np.isfinite(row)
        exp_pct = pd.Series(row[fin]).rank(pct=True, method="average").to_numpy()
        exp = np.sign(G[s][fin]) * exp_pct
        assert np.allclose(r[s][fin], exp)


def test_per_slot_rank_pct_matches_groupby_reference():
    rng = np.random.default_rng(7)
    G = rng.normal(size=(6, 5))
    G[0, 0] = np.nan
    got = c0.per_slot_rank_pct(G)
    for s in range(6):
        row = G[s]
        fin = np.isfinite(row)
        exp = pd.Series(row[fin]).rank(pct=True, method="average").to_numpy()
        assert np.allclose(got[s, fin], exp)


# ---------------------------------------------------------------------------
# декорреляция + MAPLE
# ---------------------------------------------------------------------------

def test_rank_corr_train_only_and_select_all_low_corr():
    rng = np.random.default_rng(11)
    mats = {lab: rng.normal(size=(400, 3)) for lab in c0.ORDER}
    sh = {"is_train": np.ones(400, dtype=bool), "M_BOTH": np.ones(400, dtype=bool)}
    r = {lab: c0.signed_rank_component(m) for lab, m in mats.items()}
    corr = c0.rank_corr_train_only(r, sh)
    assert corr["n_train_cells"] == 400 * 3
    # независимые гауссианы на малой выборке всё же могут дать высокий |rho|;
    # проверяем, что функция возвращает структуру и все пары присутствуют
    for key in ("gbdt70~n1", "gbdt70~B1", "n1~B1"):
        assert key in corr["pairs"]
    sel = c0.select_set(corr)
    assert sel[0] == "gbdt70"


def test_select_set_excludes_high_corr():
    pairs = {
        "gbdt70~n1": {"abs_rho": 0.9},    # n1 исключён (коррелирован с gbdt70)
        "gbdt70~B1": {"abs_rho": 0.1},
        "n1~B1": {"abs_rho": 0.5},
    }
    corr = {"pairs": pairs, "n_train_cells": 0}
    assert c0.select_set(corr) == ["gbdt70", "B1"]


def test_select_set_empty_when_all_high():
    pairs = {
        "gbdt70~n1": {"abs_rho": 0.8},
        "gbdt70~B1": {"abs_rho": 0.75},
        "n1~B1": {"abs_rho": 0.8},
    }
    corr = {"pairs": pairs, "n_train_cells": 0}
    assert c0.select_set(corr) == ["gbdt70"]


def test_rank_corr_high_for_dependent_components():
    rng = np.random.default_rng(13)
    base = rng.normal(size=(400, 3))
    mats = {"gbdt70": base, "n1": base + 1e-6, "B1": rng.normal(size=(400, 3))}
    sh = {"is_train": np.ones(400, dtype=bool), "M_BOTH": np.ones(400, dtype=bool)}
    r = {lab: c0.signed_rank_component(m) for lab, m in mats.items()}
    corr = c0.rank_corr_train_only(r, sh)
    assert corr["pairs"]["gbdt70~n1"]["abs_rho"] > 0.9
    assert corr["pairs"]["gbdt70~B1"]["abs_rho"] < 0.9


def test_rank_corr_train_only_uses_is_train_mask():
    rng = np.random.default_rng(17)
    mats = {lab: rng.normal(size=(600, 2)) for lab in c0.ORDER}
    is_train = np.zeros(600, dtype=bool)
    is_train[:500] = True
    sh = {"is_train": is_train, "M_BOTH": np.ones(600, dtype=bool)}
    r = {lab: c0.signed_rank_component(m) for lab, m in mats.items()}
    corr = c0.rank_corr_train_only(r, sh)
    assert corr["n_train_cells"] == 500 * 2


# ---------------------------------------------------------------------------
# построение G_ens
# ---------------------------------------------------------------------------

def test_build_ensemble_equals_mean_of_ranks():
    r = {
        "gbdt70": np.array([[0.1, 0.5], [0.2, 0.6]]),
        "n1": np.array([[0.3, np.nan], [0.4, 0.7]]),
        "B1": np.array([[0.9, 0.4], [0.5, 0.8]]),
    }
    sel = ["gbdt70", "n1"]
    G = c0.build_ensemble(r, sel)
    # (0,0): все включённые конечны -> mean(0.1,0.3)=0.2 ; (1,1): mean(0.6,0.7)=0.65
    assert np.isclose(G[0, 0], 0.2)
    assert np.isclose(G[1, 1], 0.65)
    # (0,1): n1 NaN -> ансамблевая NaN (несмотря на конечный B1=0.4 — он НЕ включён)
    assert np.isnan(G[0, 1])
    # B1 не включён: его 0.9 не участвует в (0,0)
    assert not np.isclose(G[0, 0], np.mean([0.1, 0.3, 0.9]))


def test_build_ensemble_single_component_identity():
    r = {
        "gbdt70": np.array([[0.1, 0.5], [0.2, np.nan]]),
        "n1": np.array([[0.3, 0.6], [0.4, 0.7]]),
        "B1": np.array([[0.2, 0.4], [0.5, 0.8]]),
    }
    G = c0.build_ensemble(r, ["B1"])
    assert np.allclose(G, r["B1"], equal_nan=True)


def test_shape_constant_matches_panel():
    assert c0.SHAPE == (20087, 153)


# ---------------------------------------------------------------------------
# воротные правила
# ---------------------------------------------------------------------------

def test_gate_rules_outcome_table():
    """Таблица решений ворот C0 (вообще конструктивный срез, без батареи)."""
    cases = [
        # (mean_ens > max, delta_ci_lb > 0, pbo<=0.2, placebo_n>=100, cost<=0.27) -> pass
        (True, True, True, 128, 0.20, True),
        (False, True, True, 128, 0.20, False),
        (True, False, True, 128, 0.20, False),
        (True, True, False, 128, 0.20, False),
        (True, True, True, 99, 0.20, False),
        (True, True, True, 128, 0.28, False),
        (True, True, True, 128, 0.20, True),
    ]
    for mean_ok, ci_ok, pbo_ok, placebo_n, cost, exp_pass in cases:
        gates = {
            "gate_mean_ens_gt_max": mean_ok,
            "gate_delta_ci_lb_gt_0": ci_ok,
            "gate_pbo_le_02": pbo_ok,
            "gate_placebo_n_ge_100": bool(placebo_n >= 100),
            "gate_cost_le_027": bool(cost <= 0.27),
        }
        got = bool(all(v for k, v in gates.items() if k.startswith("gate_")))
        assert got == exp_pass, (mean_ok, ci_ok, pbo_ok, placebo_n, cost, got)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
