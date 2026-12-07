"""Tests for W4-GATE screen (PLAN-20261206b, TRIALS T-20261206-13, amended 7a77138).

Covers the pure helpers of `scripts.hazard_trend_screen`: hazard-trend component,
train-referenced percentile-rank score, train-quantile selection, day-block bootstrap,
within-day permutation null, chronological purged WFCV folds + per-fold gate, the
ban-assert (race_times outcome / F4 label-target columns), and the economic ceiling
arithmetic (reported separately from the gate verdict).  Synthetic data only; the
test split is never used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.hazard_trend_screen import (
    ANCHOR,
    ALT1_FEATURES,
    ALT2_FEATURES,
    BANNED_SUBSTR,
    CONTROL_FEATURES,
    EITHER_POOLED,
    EMBARGO_DAYS,
    F_F_CEIL,
    FRAC_MAIN,
    POOLED_BASE,
    PRIMARY_FEATURES,
    PURGE_DAYS,
    THR_FOLD,
    WFCV_FOLDS,
    check_ban,
    day_block_levels,
    fold_gate,
    htz_component,
    model_scores,
    percentile_rank,
    row_score,
    score_components,
    select_low,
    wfcv_folds,
    within_day_null,
    _by_year,
)


# ---------------------------------------------------------------------------
# constants / pre-registration anchors
# ---------------------------------------------------------------------------


def test_pre_reg_anchors():
    assert ANCHOR == {
        "n_train_adm": 8769, "n_val_adm": 2114,
        "T_train": 0.7406, "T_val": 0.7365,
        "saw_T_013": 0.8421, "saw_n_013": 190,
    }
    assert FRAC_MAIN == 0.13
    assert THR_FOLD == 0.84
    assert WFCV_FOLDS == 5
    assert PRIMARY_FEATURES == ("ret_vol_corr_21", "x_vol_percentile_252", "htz")
    assert CONTROL_FEATURES == ("ret_vol_corr_21", "x_vol_percentile_252")
    assert EITHER_POOLED == pytest.approx(0.7398, abs=1e-6)
    assert POOLED_BASE == pytest.approx(0.3699, abs=1e-6)
    # F = fairness(base=0.3699, b_net=1.569) is the ceiling fairness (from JSON)
    assert F_F_CEIL == pytest.approx(0.950273, abs=2e-6)


# ---------------------------------------------------------------------------
# htz_component (score feature 3): htz = -|ret_21|/(atr_pct*sqrt(21))
# ---------------------------------------------------------------------------


def test_htz_values_and_sign():
    ret = np.array([0.05, -0.05, 0.0])
    atr = np.array([0.02, 0.02, 0.02])
    h = htz_component(ret, atr)
    expected = -np.abs(ret) / (atr * np.sqrt(21.0))
    np.testing.assert_allclose(h, expected, atol=1e-12)
    # sign-agnostic direction persistence: both signs give the same (negative) value
    assert h[0] == pytest.approx(h[1], abs=1e-12)
    assert h[0] < 0
    assert h[2] == pytest.approx(0.0, abs=1e-12)


def test_htz_nan_guards():
    # atr <= 0 and any-NaN input -> NaN (not a division-by-zero degenerate value)
    h = htz_component(np.array([0.05, 0.05, np.nan, 0.05]),
                      np.array([0.0, -0.01, 0.02, np.nan]))
    assert np.all(np.isnan(h))


# ---------------------------------------------------------------------------
# percentile_rank / model_scores / row_score (train-referenced ranks)
# ---------------------------------------------------------------------------


def test_percentile_rank_basic():
    ref = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
    r = percentile_rank(ref, np.array([1.0, 5.0, 9.0, 0.0]))
    # #(finite ref < x)/n via searchsorted(side='left'): 1->0/5, 5->2/5, 9->4/5, 0->0/5
    np.testing.assert_allclose(r, [0.0, 0.4, 0.8, 0.0], atol=1e-12)


def test_percentile_rank_nan_propagation():
    ref = np.array([1.0, np.nan, 3.0, 5.0])
    r = percentile_rank(ref, np.array([2.0, np.nan, 6.0]))
    assert np.isnan(r[1])
    np.testing.assert_allclose(r[[0, 2]], [1.0 / 3.0, 1.0], atol=1e-12)


def test_model_scores_train_referenced_and_nan():
    # train-referenced percentiles; mean across components (raw component dicts)
    tr_comp = {"f1": np.array([1.0, 2.0, 3.0, 4.0]),
               "f2": np.array([4.0, 3.0, 2.0, 1.0])}
    va_comp = {"f1": np.array([2.5, np.nan]),
               "f2": np.array([2.5, 3.0])}
    ts, vs = model_scores(tr_comp, va_comp, ("f1", "f2"))
    # train ranks of f1=[0,0.25,0.5,0.75] and f2=[0.75,0.5,0.25,0] -> row mean 0.375 const
    np.testing.assert_allclose(ts, np.full(4, 0.375), atol=1e-9)
    # val: f1=2.5 -> rank 2/4=0.5, f2=2.5 -> rank 2/4=0.5 -> mean 0.5
    assert vs[0] == pytest.approx(0.5, abs=1e-9)
    # NaN in any component -> row NaN
    assert np.isnan(vs[1])


def test_row_score_any_nan_poisons_row():
    comp = {
        "a": np.array([0.1, 0.2, np.nan]),
        "b": np.array([0.9, 0.8, 0.7]),
    }
    s = row_score(comp, ("a", "b"))
    assert s[0] == pytest.approx(0.5, abs=1e-9)
    assert s[1] == pytest.approx(0.5, abs=1e-9)
    assert np.isnan(s[2])


# ---------------------------------------------------------------------------
# select_low (train-quantile threshold applied to val)
# ---------------------------------------------------------------------------


def test_select_low_threshold_from_train():
    s_tr = np.array([0.05, 0.10, 0.20, 0.40, 0.70, 0.90])
    s_va = np.array([0.08, 0.25, 0.99, np.nan])
    thr, sel = select_low(s_tr, s_va, 0.13)
    # 13% quantile of train scores: ~0.10 (between 0.05 and 0.20)
    assert sel[0] and not sel[1] and not sel[2]
    assert not sel[3]  # NaN never selected
    assert thr <= 0.2
    assert sel.dtype == np.dtype(bool)


# ---------------------------------------------------------------------------
# day_block_levels (day-block bootstrap, deterministic)
# ---------------------------------------------------------------------------


def test_day_block_levels_deterministic_and_bounds():
    days = pd.date_range("2024-01-01", periods=10, freq="2D").to_numpy(
        dtype="datetime64[ns]")
    days = np.repeat(days, 2)            # 10 unique day-blocks, 20 rows
    # deterministic seeds
    t = np.array([1.0] * 10 + [0.0] * 10)
    reps1, lb1, dq1 = day_block_levels(t, days, n_boot=50, seed=20261206)
    reps2, lb2, dq2 = day_block_levels(t, days, n_boot=50, seed=20261206)
    np.testing.assert_array_equal(reps1, reps2)
    # block-mean is a weighted mean of block means -> within [0,1]
    assert lb1 >= 0.0 and lb1 <= 1.0
    assert np.all(reps1 >= 0.0) and np.all(reps1 <= 1.0)
    assert dq1[0] <= dq1[1]
    # constant selected either=1 -> every bootstrap level is 1.0
    reps_c, lb_c, _ = day_block_levels(np.ones(8), np.array(pd.date_range(
        "2024-01-01", periods=8).values), n_boot=20, seed=20261206)
    np.testing.assert_allclose(reps_c, 1.0, atol=1e-12)
    assert lb_c == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# within_day_null (exact within-day permutation of `either` on FIXED selection)
# ---------------------------------------------------------------------------


def test_within_day_null_deterministic_and_p_bounds():
    rng = np.random.default_rng(7)
    days = np.array(pd.date_range("2024-01-01", periods=8).values)
    days = np.repeat(days, 3)            # 8 days x 3 adm rows
    either = rng.integers(0, 2, size=24).astype(float)
    sel = np.zeros(24, dtype=bool)
    sel[:6] = True                       # fixed selection: rows of days 0 and 1
    observed = float(either[sel].mean())
    n1, p1 = within_day_null(either, days, sel, observed, n_null=50, seed=20261206)
    n2, p2 = within_day_null(either, days, sel, observed, n_null=50, seed=20261206)
    np.testing.assert_array_equal(n1, n2)
    assert 0.0 < p1 <= 1.0
    assert p1 == pytest.approx(p2, abs=1e-12)
    # null levels are means over the same selected-count -> within [min,max] of either
    assert np.all((n1 >= 0.0) & (n1 <= 1.0))


def test_within_day_null_observed_at_max_is_small():
    # every day has one 1 placed on a fixed row; observed=1.0 is the all-correct
    # within-day permutation (probability (1/2)^8) -> p small
    days = np.array(pd.date_range("2024-01-01", periods=8).values)
    days = np.repeat(days, 2)            # 8 days x 2 rows
    either = np.array([1, 0] * 8)
    sel = np.array([True, False] * 8)
    _, p = within_day_null(either, days, sel, 1.0, n_null=999, seed=20261206)
    assert 0.0 < p <= 0.05


# ---------------------------------------------------------------------------
# wfcv_folds / fold_gate (chronological purged expanding folds)
# ---------------------------------------------------------------------------


def test_wfcv_folds_structure_and_expansion():
    days = np.array(pd.date_range("2024-01-01", periods=120).values)
    folds = wfcv_folds(days, n_folds=5, purge=30, embargo=5)
    assert len(folds) == 5
    # expanding train: each later fold train_ord is a superset of the earlier
    for k in range(1, 5):
        prev = set(folds[k - 1]["train_ord"])
        cur = set(folds[k]["train_ord"])
        assert cur.issuperset(prev)
    for f in folds:
        ev = f["eval_ord"]
        lo, hi = f["lo"], f["hi"]
        assert len(ev) > 0
        # eval block stays inside [lo, hi) and drops the first `embargo` ordinals
        assert ev.min() >= lo + EMBARGO_DAYS
        assert ev.max() < hi
        # train never includes eval block nor the purge window right before it
        tr = set(f["train_ord"])
        assert not (tr & set(ev))
        assert not (tr & set(range(lo - PURGE_DAYS, lo)))
    # eval blocks are chronological and disjoint across folds
    los = [f["lo"] for f in folds]
    assert los == sorted(los)
    assert len({tuple(f["eval_ord"].tolist()) for f in folds}) == 5


def test_wfcv_folds_too_few_days_raises():
    days = np.array(pd.date_range("2024-01-01", periods=4).values)
    with pytest.raises(ValueError):
        wfcv_folds(days, n_folds=5)


def test_fold_gate_requires_4_of_5_with_enough_rows():
    def stats(ts, ns):
        return [{"n_selected": n, "T_prime": t} for t, n in zip(ts, ns)]

    # 5/5 PASS with n>=30 -> ok
    r = fold_gate(stats([0.85, 0.86, 0.87, 0.84, 0.90], [50] * 5))
    assert r["gate_ok"] and r["n_pass"] == 5 and r["n_used"] == 5
    # 3/5 PASS -> fail
    r = fold_gate(stats([0.85, 0.86, 0.70, 0.60, 0.90], [50] * 5))
    assert not r["gate_ok"] and r["n_pass"] == 3
    # 4/5 PASS but one fold under-powered (n<30) -> 4 used -> n_used<5 -> fail
    r = fold_gate(stats([0.85, 0.86, 0.87, 0.84, 0.10], [50, 50, 50, 50, 10]))
    assert not r["gate_ok"] and r["n_used"] == 4
    # every fold above threshold but too few used -> fail (guard)
    r = fold_gate(stats([0.90, 0.91], [40, 40]))
    assert not r["gate_ok"] and r["n_used"] == 2


# ---------------------------------------------------------------------------
# check_ban (race_times outcome / label-target columns are lookahead)
# ---------------------------------------------------------------------------


def test_check_ban_banned_columns_raise():
    for bad in ("t_up", "t_down", "dt", "up_first", "resolved", "censored",
                "observed", "t_exit", "hazard", "t1_ts", "y", "barrier",
                "r_multiple", "foo_t_up_bar"):
        with pytest.raises(AssertionError, ):
            check_ban([bad])
    # substring ban: distinctive race prefixes only
    for bad in BANNED_SUBSTR:
        with pytest.raises(AssertionError):
            check_ban([f"x{bad}y"])


def test_check_ban_legit_pit_features_pass():
    # the actual score feature sets (incl e_* naming that contains no race substring)
    check_ban(list(PRIMARY_FEATURES) + list(CONTROL_FEATURES)
              + list(ALT1_FEATURES) + list(ALT2_FEATURES))
    check_ban(["time_to_first_1pct_move_ma21", "htz", "e_tp_over_exp_park"])


# ---------------------------------------------------------------------------
# _by_year (year-level T' on full val arrays; regression for the subset-index bug)
# ---------------------------------------------------------------------------


def test_by_year_uses_full_t_val():
    day_va = np.array(pd.to_datetime(
        ["2024-01-01", "2024-01-02", "2025-01-01", "2025-01-02"]).to_numpy())
    t_val = np.array([1.0, 0.0, 1.0, 1.0])
    sel = np.array([True, False, True, True])
    by = _by_year(day_va, sel, t_val)
    assert by["2024"] == {"n": 1, "T_prime": 1.0}
    assert by["2025"] == {"n": 2, "T_prime": 1.0}
    # no selected rows in a year -> NaN (matches degenerate ALT-2 path)
    sel2 = np.zeros(4, dtype=bool)
    sel2[1] = True
    by2 = _by_year(day_va, sel2, t_val)
    assert by2["2024"]["n"] == 1 and by2["2024"]["T_prime"] == 0.0
    assert np.isnan(by2["2025"]["T_prime"])


# ---------------------------------------------------------------------------
# economic ceiling (reported SEPARATELY from the gate verdict; coin side U'=0.50)
# ---------------------------------------------------------------------------


def _ceiling(t_prime: float) -> dict[str, float]:
    l_t = t_prime / EITHER_POOLED
    ev = l_t * F_F_CEIL - 1.0
    p = t_prime * 0.50
    n_min = 7.5 / ev if ev > 0 else float("inf")
    return {"L": l_t, "EV": ev, "p": p, "N_min": n_min, "q29": 0.4 * 3.0 * 29.0 * ev}


def test_ceiling_even_at_pass_gate_is_not_a_path_to_goal():
    # Pre-reg: even PASS (T'=0.87) => only ~4.1%/q @29, EV +0.1175R, N_min ~64 >> 29
    c = _ceiling(0.87)
    assert c["L"] == pytest.approx(1.1760, abs=1e-4)
    assert c["EV"] == pytest.approx(0.1175, abs=5e-4)
    assert c["p"] == pytest.approx(0.435, abs=1e-6)
    assert c["N_min"] == pytest.approx(63.8, abs=0.5)
    assert c["q29"] == pytest.approx(4.09, abs=0.05)
    assert c["EV"] * 29.0 < 7.5  # path_to_goal = False even at PASS


def test_ceiling_measured_primary():
    # measured T'@13% = 0.8122 -> L 1.098, EV +0.0433R, N_min 173, @29 +1.51%/q
    c = _ceiling(0.812206572769953)
    assert c["L"] == pytest.approx(1.0979, abs=1e-4)
    assert c["EV"] == pytest.approx(0.04328, abs=1e-4)
    assert c["N_min"] == pytest.approx(173.3, abs=0.5)
    assert c["q29"] == pytest.approx(1.506, abs=1e-3)
    assert c["EV"] * 29.0 < 7.5
