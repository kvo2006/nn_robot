"""Tests for src/nn_robot/models/trend_state.py (PLAN-20261207 P0-a,
T-20261207-01): rank-based top-frac selection, WFCV day-fold stability with
min-n guards, within-day permutation null (fixed selected rows), Brier skill,
monotonicity-direction bookkeeping, max-cell null and the PASS/PARTIAL/FAIL
verdict tree -- all on deterministic synthetic data.

Real-pool numbers are asserted by the canonical CLI run (train_trend_state.py)
and the A1/A2 wave verification.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import nn_robot.models.trend_state as ts

D0 = np.datetime64("2024-01-01", "ns")
DAY = np.timedelta64(1, "D")


def _days(codes: np.ndarray) -> np.ndarray:
    return (D0 + codes * DAY.astype("timedelta64[ns]")).astype("datetime64[ns]")


# ---------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------


def test_select_top_k_basic():
    p = np.array([0.1, 0.9, 0.5, np.nan, 0.8, 0.95])
    c = np.array(["a", "b", "a", "c", "b", "a"])
    d = np.array([3, 1, 2, 4, 5, 6], dtype=np.int64)
    sel = ts.select_top_k(p, (c, d), k=3)
    # top-3 finite p: 0.95(a6), 0.9(b1), 0.8(b5); NaN never selected
    assert sel.tolist() == [False, True, False, False, True, True]
    assert int(sel.sum()) == 3


def test_select_top_k_tiebreak():
    p = np.array([0.5, 0.5, 0.5], dtype=float)
    c = np.array(["c", "a", "b"])
    d = np.array([3, 1, 2], dtype=np.int64)
    sel = ts.select_top_k(p, (c, d), k=2)
    # tie on p: lexsort by (contract asc, day asc) -> (a,1),(b,2)
    assert sel.tolist() == [False, True, True]


def test_select_top_k_nan_and_k0():
    p = np.array([np.nan, 1.0])
    assert ts.select_top_k(p, (np.array(["a", "b"]), np.array([1, 2])), k=1).tolist() == [False, True]
    assert ts.select_top_k(p, (np.array(["a", "b"]), np.array([1, 2])), k=0).tolist() == [False, False]
    assert ts.select_top_k(np.array([np.nan, np.nan]), (np.array(["a", "b"]), np.array([1, 2])),
                           k=1).tolist() == [False, False]


# ---------------------------------------------------------------------------
# WFCV stability
# ---------------------------------------------------------------------------


def test_wfcv_stability_pass():
    # 100 days x 10 rows: a clear day-level signal -> per-fold T' high
    rng = np.random.default_rng(11)
    n_rows = 1000
    codes = np.repeat(np.arange(100), 10)
    day = _days(codes)
    # strong discriminating score: top rows all T=1
    p = rng.uniform(0, 1, n_rows)
    T = (p > 0.5).astype(float)
    keys = (np.arange(n_rows).astype(str), codes)
    out = ts.wfcv_stability(p, T, day, keys, frac=0.2, folds=5)
    assert out["folds_n"] == 5
    assert out["n_pass"] >= 4  # near-perfect score -> stable high T'
    assert out["gate_ok"]
    for r in out["fold_rows"]:
        assert r["k"] > 0 and r["n_pop"] > 0


def test_wfcv_stability_guard_k13():
    # tiny population: k < 13 in every fold -> fold PASS False
    rng = np.random.default_rng(12)
    codes = np.repeat(np.arange(10), 10)  # 100 rows, ~20/fold
    day = _days(codes)
    p = rng.uniform(0, 1, 100)
    T = (p > 0.5).astype(float)
    keys = (np.arange(100).astype(str), codes)
    out = ts.wfcv_stability(p, T, day, keys, frac=0.2, folds=5, k_min=13, n_min=100)
    assert out["folds_n"] == 5
    assert out["n_pass"] == 0
    assert not out["gate_ok"]
    assert all(not r["pass"] for r in out["fold_rows"])


def test_wfcv_stability_deterministic():
    rng = np.random.default_rng(13)
    n = 500
    codes = np.repeat(np.arange(50), 10)
    day = _days(codes)
    p = rng.uniform(0, 1, n)
    T = (p > 0.6).astype(float)
    keys = (np.arange(n).astype(str), codes)
    a = ts.wfcv_stability(p, T, day, keys, frac=0.2, folds=5)
    b = ts.wfcv_stability(p, T, day, keys, frac=0.2, folds=5)
    assert a == b


# ---------------------------------------------------------------------------
# within-day null
# ---------------------------------------------------------------------------


def test_within_day_null_fixed_selection():
    rng = np.random.default_rng(21)
    n_days = 30
    rows_per_day = 8
    n = n_days * rows_per_day
    codes = np.repeat(np.arange(n_days), rows_per_day)
    day = _days(codes)
    T = rng.binomial(1, 0.7, n).astype(float)
    # select exactly the row with the highest p per... use global top-k
    p = rng.uniform(0, 1, n)
    sel = ts.select_top_k(p, (np.arange(n).astype(str), codes), k=int(round(0.2 * n)))
    out = ts.within_day_null(T, sel, day, n_null=199, seed=20261206, k_min=13)
    assert out["guard_fail"] is False
    assert 0.0 <= out["p"] <= 1.0
    assert 0.0 <= out["p_plus1"] <= 1.0
    assert out["n_sel"] == int(sel.sum())
    assert len(out["levels_sha"]) == 16
    # obs T' consistent
    assert np.isclose(out["obs_T_prime"], T[sel].mean())


def test_within_day_null_guard():
    T = np.array([1.0, 1.0, 0.0, 0.0])
    day = np.array([_days(np.array([1, 1, 2, 2]))])[0]
    sel = np.array([True, True, False, False])  # k=2 < 13
    out = ts.within_day_null(T, sel, day, n_null=50, seed=1, k_min=13)
    assert out["guard_fail"] is True
    assert out["p"] == 1.0


def test_within_day_null_perm_partition():
    # T varies WITHIN each day (3 of 6 rows T=1), selection = the row at position 0.
    # Within-day permutation is then non-trivial: it randomizes which positions carry
    # T=1 inside each day, so the selected-row T' drops toward ~0.5 (signal destroyed).
    n_days = 20
    rows = 6
    n = n_days * rows
    codes = np.repeat(np.arange(n_days), rows)
    day = _days(codes)
    within = np.tile(np.arange(rows), n_days)      # position inside each day
    T = (within < 3).astype(float)                 # rows 0..2 of a day are T=1
    sel = within == 0                              # one selected row/day, always T=1
    out = ts.within_day_null(T, sel, day, n_null=199, seed=20261206, k_min=13)
    assert out["guard_fail"] is False
    assert np.isclose(out["obs_T_prime"], 1.0)
    # after within-day shuffling the selected position carries T=1 only ~half the time
    assert out["random_mean"] < 0.75
    assert 0.0 <= out["p"] <= 1.0


# ---------------------------------------------------------------------------
# Brier skill
# ---------------------------------------------------------------------------


def test_brier_skill_perfect():
    y = np.array([1.0, 0.0, 1.0, 0.0])
    pm = np.array([1.0, 0.0, 1.0, 0.0])
    pa = np.array([0.6, 0.5, 0.6, 0.5])
    out = ts.brier_skill(pm, pa, y)
    assert out["n"] == 4
    assert np.isclose(out["brier_main"], 0.0, atol=1e-12)
    assert out["skill"] > 0.0


def test_brier_skill_equal_baseline_zero():
    y = np.array([1.0, 1.0, 0.0, 0.0])
    p = np.array([0.7, 0.6, 0.4, 0.3])
    out = ts.brier_skill(p, p, y)
    assert np.isclose(out["skill"], 0.0, atol=1e-12)


def test_brier_skill_nan_rows_excluded():
    y = np.array([1.0, 0.0, 1.0, 0.0])
    pm = np.array([1.0, np.nan, 1.0, 0.0])
    pa = np.array([0.6, 0.5, np.nan, 0.5])
    out = ts.brier_skill(pm, pa, y)
    assert out["n"] == 2
    assert np.isclose(out["brier_main"], 0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# logistic fit / direction bookkeeping
# ---------------------------------------------------------------------------


def test_fit_main_logistic_recovers_sign_and_classes():
    rng = np.random.default_rng(31)
    n = 800
    x1 = rng.normal(0, 1, n)
    logit = 0.8 * x1 - 0.2
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit)))
    X = np.column_stack([x1, rng.normal(0, 1, n), rng.normal(0, 1, n),
                         rng.normal(0, 1, n), rng.normal(0, 1, n)])
    mdl = ts.fit_main_logistic(X, y)
    pm = ts.model_params(mdl)
    assert abs(pm["log_width"] - 0.8) < 0.15
    assert isinstance(mdl, LogisticRegression)
    p = ts.predict_p(mdl, X)
    assert np.all((p >= 0.0) & (p <= 1.0))
    assert not np.isnan(p).any()
    # deterministic: refit identical params
    mdl2 = ts.fit_main_logistic(X, y)
    assert ts.model_params(mdl2) == ts.model_params(mdl)


def test_fit_main_logistic_nan_rows_dropped():
    X = np.array([[0.0, 1.0, 2.0, 3.0, 4.0],
                  [np.nan, 1.0, 2.0, 3.0, 4.0],
                  [1.0, 1.0, 2.0, 3.0, 4.0],
                  [0.0, 0.0, 0.0, 0.0, 0.0]])
    y = np.array([1.0, 1.0, 0.0, 0.0])
    mdl = ts.fit_main_logistic(X, y)
    p = ts.predict_p(mdl, X)
    assert np.isnan(p[1])
    assert not np.isnan(p[0])


def test_width_direction_ok():
    c = {"beta0": 0.1, "log_width": 0.5, "jump_share": 0.1, "vr_5_21": 0.1,
         "vol_of_vol": 0.1, "xcorr_21": 0.1}
    ok, b = ts.width_direction_ok(c)
    assert ok and b == 0.5
    c2 = dict(c)
    c2["log_width"] = -0.3
    ok2, b2 = ts.width_direction_ok(c2)
    assert (not ok2) and b2 == -0.3


def test_build_family_dummies_reference_drop_and_determinism():
    codes = np.array(["Si", "AF", "Si", "CR", "AF"], dtype=object)
    d1, names1 = ts.build_family_dummies(codes)
    d2, names2 = ts.build_family_dummies(codes)
    assert np.array_equal(d1, d2)
    assert names1 == names2
    # 3 unique sorted families (AF, CR, Si) - reference (AF) dropped -> 2 dummies
    assert len(names1) == 2
    assert names1[0] == "fam_CR" and names1[-1] == "fam_Si"
    assert d1.shape == (5, 2)
    assert np.all(np.isfinite(d1))
    # reference family row is all-zero; row with Si has fam_Si == 1 only
    assert np.array_equal(d1[1], [0.0, 0.0])            # AF (= reference)
    assert np.array_equal(d1[0], [0.0, 1.0])            # Si
    assert np.array_equal(d1[3], [1.0, 0.0])            # CR
    # at most one active dummy per row
    assert np.all(d1.sum(axis=1) <= 1.0)
    # families arg (explicit universe) is deterministic and may be wider
    d3, names3 = ts.build_family_dummies(codes, families=["BR", "AF", "CR", "Si"])
    assert names3 == ["fam_BR", "fam_CR", "fam_Si"]
    # BR never in codes -> all-zero column
    assert np.all(d3[:, 0] == 0.0)


def test_fit_atr_only_logistic():
    rng = np.random.default_rng(41)
    x = rng.uniform(0.005, 0.03, 500)
    y = (x > 0.015).astype(float)
    mdl = ts.fit_atr_only_logistic(x, y)
    assert mdl.coef_[0][0] > 0
    p = ts.predict_p(mdl, x)
    assert np.all((p >= 0.0) & (p <= 1.0))


# ---------------------------------------------------------------------------
# report-only auxiliaries
# ---------------------------------------------------------------------------


def test_max_cell_null_runs():
    rng = np.random.default_rng(51)
    n = 600
    codes = np.repeat(np.arange(60), 10)
    day = _days(codes)
    T = rng.binomial(1, 0.6, n).astype(float)
    feats = {f: rng.uniform(0, 1, n) for f in ts.FEATURES}
    out = ts.max_cell_null(feats, T, day, frac=0.13, n_perm=49, seed=20261206)
    assert out["n_cells"] == 10
    assert 0.0 <= out["p"] <= 1.0
    assert out["obs_max"] >= T.mean() - 1e-12


def test_by_year_prime():
    n = 730
    codes = np.arange(n)                    # unique days spanning 2024-01-01 .. 2025-12-31
    day = _days(codes)
    yr = pd.DatetimeIndex(day).year
    sel = np.zeros(n, dtype=bool)
    sel[yr == 2025] = True
    T = np.ones(n)
    out = ts.by_year_prime(T, sel, day)
    assert out["n_years"] >= 2
    d = {r["year"]: r for r in out["years"]}
    assert 2024 in d and 2025 in d
    assert d[2025]["n"] > 0 and np.isclose(d[2025]["T_prime"], 1.0)
    assert d[2024]["n"] == 0                # no selected rows in 2024
    assert out["n_years_ge_0_80"] == 1


# ---------------------------------------------------------------------------
# verdict tree (TRIALS amendment 5)
# ---------------------------------------------------------------------------


def test_verdict_pass_partial_fail():
    assert ts.verdict(0.90, 0.82, True, 0.01, 0.05) == "PASS"
    assert ts.verdict(0.86, 0.81, True, 0.01, 0.05) == "PARTIAL"
    assert ts.verdict(0.83, 0.82, True, 0.01, 0.05) == "FAIL"      # T' < 0.84
    assert ts.verdict(0.90, 0.79, True, 0.01, 0.05) == "FAIL"      # LB < 0.80
    assert ts.verdict(0.90, 0.82, False, 0.01, 0.05) == "FAIL"     # WFCV bit fails
    assert ts.verdict(0.84, 0.80, True, 0.01, 0.05) == "PARTIAL"   # boundary inclusive
    assert ts.verdict(0.87, 0.80, True, 0.05, 0.0) == "FAIL"       # skill == 0 not > 0


# ---------------------------------------------------------------------------
# constants parity
# ---------------------------------------------------------------------------


def test_feature_names_no_banned_substrings():
    for f in ts.FEATURES:
        assert not any(b in f for b in ts.BANNED_SUBSTRINGS)
    assert "log_width" in ts.FEATURES
    assert "intercept" not in ts.FEATURES  # intercept is a separate bias
