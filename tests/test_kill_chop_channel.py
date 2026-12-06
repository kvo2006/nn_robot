"""Tests for W0.5 kill-test (PLAN-20261206b, TRIALS T-20261206-07b).

Covers the pure helpers of `scripts.kill_chop_channel`: empirical percentile rank,
signed-feature model score, train-quantile selection, day-block bootstrap LB, and the
pre-registered verdict mapping. Synthetic data only; test split never used.
"""
from __future__ import annotations

import numpy as np

from scripts.kill_chop_channel import (
    ANCHOR,
    FRAC_MAIN,
    day_block_levels,
    model_scores,
    percentile_rank,
    select_low,
    verdict,
)


# ---------------------------------------------------------------------------
# percentile_rank
# ---------------------------------------------------------------------------


def test_percentile_rank_basic():
    ref = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
    x = np.array([1.0, 5.0, 9.0, 0.0])
    r = percentile_rank(ref, x)
    # documented semantics: rank = #(finite ref strictly < x)/n via searchsorted(side='left')
    #   [1,3,5,7,9]: 1->0/5, 5->2/5, 9->4/5, 0->0/5
    np.testing.assert_allclose(r, [0.0, 0.4, 0.8, 0.0], atol=1e-12)


def test_percentile_rank_ties_stable():
    ref = np.array([2.0, 2.0, 2.0, 5.0])
    x = np.array([2.0, 5.0, 1.0])
    r = percentile_rank(ref, x)
    # #(<2)=0 -> 0/4=0.0; #(<5)=3 -> 0.75; #(<1)=0 -> 0.0
    np.testing.assert_allclose(r, [0.0, 0.75, 0.0], atol=1e-12)


def test_percentile_rank_nan_in_ref():
    ref = np.array([1.0, np.nan, 3.0, 5.0])
    x = np.array([2.0, np.nan, 6.0])
    r = percentile_rank(ref, x)
    # finite ref = [1,3,5]; 2 -> 1/3, nan -> nan, 6 -> 3/3
    assert np.isnan(r[1])
    np.testing.assert_allclose(r[[0, 2]], [1.0 / 3.0, 1.0], atol=1e-12)


def test_percentile_rank_all_nan_ref():
    ref = np.array([np.nan, np.nan])
    r = percentile_rank(ref, np.array([1.0, 2.0]))
    # denominator forced to 1; searchsorted on empty -> 0
    np.testing.assert_allclose(r, [0.0, 0.0], atol=1e-12)


# ---------------------------------------------------------------------------
# model_scores / selection
# ---------------------------------------------------------------------------


def test_model_scores_mean_of_ranks():
    tr = {
        "a": np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
        "b": np.array([4.0, 3.0, 2.0, 1.0, 0.0]),
    }
    va = {
        "a": np.array([2.0, 0.0]),
        "b": np.array([2.0, 0.0]),
    }
    tr_s, va_s = model_scores(tr, va, ["a", "b"])
    # train ranks for a: percentile_rank(a,a) -> [0, .2, .4, .6, .8]
    # train ranks for b (reverse): percentile_rank(b,b) -> [.8, .6, .4, .2, 0]
    #   => every row mean = constant 0.4
    np.testing.assert_allclose(tr_s, [0.4, 0.4, 0.4, 0.4, 0.4], atol=1e-12)
    # val a=2.0 -> rank vs train(a): <2 => 2/5=.4; b=2.0 -> <2 in train(b) => 2/5=.4 -> mean .4
    # val a=0.0 -> 0.0; b=0.0 vs train(b) -> 0.0 -> mean 0.0
    np.testing.assert_allclose(va_s, [0.4, 0.0], atol=1e-12)


def test_model_scores_val_uses_train_reference():
    # reference distribution is TRAIN only (PIT); val is never part of ref
    tr = {"a": np.array([0.0, 1.0, 2.0, 3.0, 4.0])}
    va = {"a": np.array([4.0, 3.0])}
    tr_s, va_s = model_scores(tr, va, ["a"])
    np.testing.assert_allclose(tr_s, [0.0, 0.2, 0.4, 0.6, 0.8], atol=1e-12)
    np.testing.assert_allclose(va_s, [0.8, 0.6], atol=1e-12)


def test_model_scores_nan_propagates():
    tr = {"a": np.array([1.0, 2.0, 3.0]), "b": np.array([1.0, 2.0, 3.0])}
    va = {"a": np.array([2.0, np.nan]), "b": np.array([2.0, 2.0])}
    _, va_s = model_scores(tr, va, ["a", "b"])
    assert np.isnan(va_s[1])


def test_select_low_train_quantile():
    tr_s = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    va_s = np.array([0.05, 0.25, 0.55, np.nan])
    thr, sel = select_low(tr_s, va_s, 0.13)
    # q13 of train score ~ intercept(0.13*(n+1)-1)=~0.23 -> <= 0.2..2
    assert 0.13 <= thr <= 0.30
    assert sel.sum() >= 1
    assert not sel[3]  # nan never selected


# ---------------------------------------------------------------------------
# day_block_levels / verdict
# ---------------------------------------------------------------------------


def test_day_block_levels_seed_determinism():
    rng = np.random.default_rng(123)
    n = 300
    days = np.repeat(np.arange(30), 10)
    t = rng.random(n)
    _, lb1, _ = day_block_levels(t, days, n_boot=200, seed=42)
    _, lb2, _ = day_block_levels(t, days, n_boot=200, seed=42)
    assert lb1 == lb2


def test_day_block_levels_lb_below_mean():
    rng = np.random.default_rng(7)
    n = 200
    days = np.repeat(np.arange(20), 10)
    t = rng.random(n)
    reps, lb, dq = day_block_levels(t, days, n_boot=500, seed=1)
    assert 0.0 <= lb <= float(t.mean()) + 1e-9
    assert dq.shape == (2,)


def test_day_block_levels_single_cluster_small():
    # degenerate: single day -> all bootstrap levels equal point mean
    t = np.array([0.0, 1.0, 0.0, 1.0])
    days = np.array([5, 5, 5, 5])
    reps, lb, _ = day_block_levels(t, days, n_boot=50, seed=3)
    np.testing.assert_allclose(reps, 0.5)
    assert lb == 0.5


# ---------------------------------------------------------------------------
# verdict (pre-registered gate)
# ---------------------------------------------------------------------------


def test_verdict_lead():
    assert verdict(0.86, 0.82) == "LEAD"
    assert verdict(0.85, 0.8000001) == "LEAD"


def test_verdict_paired():
    assert verdict(0.84, 0.82) == "PAIRED"
    assert verdict(0.80, 0.70) == "PAIRED"


def test_verdict_pivot():
    assert verdict(0.79, 0.70) == "PIVOT"
    assert verdict(0.74, 0.68) == "PIVOT"


def test_verdict_lb_gate_binding():
    # even with index > 0.85, LB must exceed 0.80
    assert verdict(0.87, 0.79) != "LEAD"


# ---------------------------------------------------------------------------
# anchors config sanity
# ---------------------------------------------------------------------------


def test_anchor_constants_consistent():
    assert FRAC_MAIN == 0.13
    assert ANCHOR["n_train_adm"] + ANCHOR["n_val_adm"] == 10883
    assert ANCHOR["single_ret_vol_corr_21_013"] > ANCHOR["single_x_vol_percentile_252_013"]
