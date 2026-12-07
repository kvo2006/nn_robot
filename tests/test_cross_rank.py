"""Tests for src/nn_robot/data/cross_rank.py (PLAN-20261207 P1-a,
T-20261207-03).

Pure synthetic (no parquet IO): crosses the cross-sectional relative-rank
arithmetic (within-day average-rank -> [0,1] composite -> median-split side),
the geometric-null gate (P0-b lesson) and the FAIL/PASS verdict paths with
deterministic RNG.  Real-pool numbers are asserted by the canonical CLI run
and the A1/A2 wave verification.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.cross_rank import (
    B_NET,
    FILL8,
    GOAL_LAW,
    P_LONG_GEO,
    P_SHORT_GEO,
    T_SAW,
    assign_sides,
    by_year_u,
    cross_sectional_gate,
    smile_rank_corr,
    tercile_split,
    within_day_composite,
)
from nn_robot.models.side_selector import (
    SIDE_ABSTAIN,
    SIDE_LONG,
    SIDE_SHORT,
    side_correct,
)

D0 = np.datetime64("2024-01-02", "ns")
DAY_NS = 24 * 60 * 60 * 10**9
SIGNAL = ("carry_z_252", "x_ret_21_raw")


def _day(n: int) -> np.datetime64:
    return np.datetime64(int(D0) + n * DAY_NS, "ns")


def _syn_features(n_day: int = 60, rows_per_day: int = 10) -> pd.DataFrame:
    """Ranked cross-section: within each day carry ranks 0..n-1 (distinct),
    momentum = reverse order (distinct). Both features fully finite."""
    n = n_day * rows_per_day
    carry = np.tile(np.arange(rows_per_day, dtype=float), n_day)
    mom = np.tile(np.arange(rows_per_day - 1, -1, -1, dtype=float), n_day)
    return pd.DataFrame({"carry_z_252": carry, "x_ret_21_raw": mom})


def _syn_day(n_day: int = 60, rows_per_day: int = 10) -> np.ndarray:
    return np.repeat([_day(d) for d in range(n_day)], rows_per_day)


def test_p_long_short_geo_anchors() -> None:
    assert P_LONG_GEO == pytest.approx(1.0 / 2.65)
    assert P_SHORT_GEO == pytest.approx(1.65 / 2.65)
    assert P_LONG_GEO + P_SHORT_GEO == pytest.approx(1.0)


def test_within_day_composite_rank_normalization() -> None:
    f = _syn_features(n_day=2, rows_per_day=4)
    day = _syn_day(n_day=2, rows_per_day=4)
    comp, n_pd, elig = within_day_composite(f, day, SIGNAL)
    # per day carry ranks -> normalized (0, 1/3, 2/3, 1)
    carry01 = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
    # momentum reversed -> normalized (1, 2/3, 1/3, 0)
    mom01 = np.array([1.0, 2.0 / 3.0, 1.0 / 3.0, 0.0])
    expect = 0.5 * (carry01 + mom01)  # (0.5, 0.5, 0.5, 0.5) -> all 0.5!
    assert np.allclose(comp, np.tile(expect, 2))
    assert n_pd.tolist() == [4] * 8
    assert elig.tolist() == [True] * 8


def test_within_day_composite_ties_average_rank() -> None:
    # tie on carry -> average rank; composite still well-defined
    f = pd.DataFrame({
        "carry_z_252": [2.0, 2.0, 1.0, 3.0],
        "x_ret_21_raw": [0.0, 0.0, 0.0, 0.0],   # constant -> rank 0.5
    })
    day = np.array([_day(0)] * 4)
    comp, n_pd, elig = within_day_composite(f, day, SIGNAL)
    # carry rows (2,2,1,3) -> average ranks (2.5,2.5,1,4) -> to-01 in row order
    # (0.5,0.5,0.0,1.0); momentum constant -> rank 0.5.
    expect = 0.5 * (np.array([0.5, 0.5, 0.0, 1.0]) + 0.5)
    assert np.allclose(comp, expect)
    assert elig.tolist() == [True, True, True, True]


def test_within_day_composite_nan_and_sparse_day() -> None:
    f = pd.DataFrame({
        "carry_z_252": [1.0, 2.0, 3.0, np.nan, 1.0],
        "x_ret_21_raw": [3.0, 2.0, 1.0, 1.0, np.nan],
    })
    day = np.array([_day(0)] * 3 + [_day(0)] + [_day(1)])  # day1: 1 pair
    comp, n_pd, elig = within_day_composite(f, day, SIGNAL)
    # day0 has 3 finite rows -> eligible; the NaN row -> NaN; day1 (1 pair) -> NaN
    assert elig.tolist() == [True, True, True, False, False]
    assert np.isfinite(comp[0]) and not np.isfinite(comp[3]) and not np.isfinite(comp[4])


def test_assign_sides_threshold() -> None:
    dec = assign_sides([0.5, 0.75, 0.0, 0.49, 1.0, np.nan, 0.5])
    assert dec.tolist() == [SIDE_LONG, SIDE_LONG, SIDE_SHORT,
                            SIDE_SHORT, SIDE_LONG, SIDE_ABSTAIN, SIDE_LONG]


def test_cross_sectional_gate_strong_signal_pass() -> None:
    """Synthetic real signal: top-half LONG wins w.p. 0.8, bottom-half SHORT
    wins w.p. 0.8 -- far above the geo-null (0.377/0.623) -> PASS.

    NOTE: ``_syn_features`` gives composite == 0.5 everywhere, so the assigned
    side is LONG for every pair; the geo-null correctly stays at
    ``P_LONG_GEO = 0.3774`` (it does NOT silently assume a 50/50 mix), which is
    exactly what makes the excess positive.
    """
    rng = np.random.default_rng(11)
    f = _syn_features()
    day = _syn_day()
    comp, _, _ = within_day_composite(f, day, SIGNAL)
    dec = assign_sides(comp)
    dy = np.where(rng.random(len(dec)) < 0.8,
                  dec.astype(float), -dec.astype(float))
    g = cross_sectional_gate(day=day, features=f, dy=dy, signal_cols=SIGNAL)
    assert g["n_pop"] == len(comp)
    assert g["u_prime"] == pytest.approx(0.8, abs=0.05)
    assert g["u0_geo"] == pytest.approx(P_LONG_GEO, abs=0.01)
    assert g["excess"] > 0.15
    assert g["ci_lb"] > 0.0
    assert g["primary_ok"] is True
    assert g["verdict"] == "PASS"


def test_cross_sectional_gate_zero_information_fail() -> None:
    """No signal: correctness == Bernoulli(geo p_i) -> obs == U0geo, CI contains
    0 -> FAIL."""
    rng = np.random.default_rng(12)
    f = _syn_features(n_day=120, rows_per_day=10)
    day = _syn_day(n_day=120, rows_per_day=10)
    comp, _, _ = within_day_composite(f, day, SIGNAL)
    dec = assign_sides(comp)
    p = np.where(dec == SIDE_LONG, P_LONG_GEO, P_SHORT_GEO)
    correct = rng.random(len(dec)) < p
    dy = np.where(correct, dec.astype(float), -dec.astype(float))
    g = cross_sectional_gate(day=day, features=f, dy=dy, signal_cols=SIGNAL)
    assert abs(g["excess"]) < 0.05
    assert g["contains_zero"] is True or g["ci_lb"] <= 0.0
    assert g["primary_ok"] is False
    assert g["verdict"] == "FAIL"


def test_cross_sectional_gate_all_long_always_correct() -> None:
    """Worst-case absurd signal: every LONG-assigned pair is a long win -->
    U'=1.0; geo-null U0 = P_LONG_GEO (all assigned LONG) -> excess strongly
    positive, CI excludes 0, WFCV all positive."""
    f = _syn_features(n_day=40, rows_per_day=10)
    day = _syn_day(n_day=40, rows_per_day=10)
    comp, _, _ = within_day_composite(f, day, SIGNAL)
    dec = assign_sides(comp)
    dy = dec.astype(float)  # decision == winner (absurd oracle)
    g = cross_sectional_gate(day=day, features=f, dy=dy, signal_cols=SIGNAL)
    assert g["u_prime"] == pytest.approx(1.0)
    assert g["u0_geo"] == pytest.approx(P_LONG_GEO, abs=0.01)
    assert g["primary_ok"] is True
    assert g["wfcv"]["n_pass"] == g["wfcv"]["folds_n"]
    assert g["wfcv"]["gate_ok"] is True
    assert g["econ_ok"] is True
    assert g["verdict"] == "PASS"


def test_cross_sectional_gate_economics_arithmetic() -> None:
    """Law arithmetic: p_comp = T'_saw * U'; lhs = fill * ((1+b_net)*p - 1)."""
    fy = pd.DataFrame({
        "carry_z_252": [3.0, 2.0, 1.0, -1.0, -2.0, -3.0],
        "x_ret_21_raw": [3.0, 2.0, 1.0, -1.0, -2.0, -3.0],
    })
    day = np.array([_day(0)] * 6)
    dy = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
    g = cross_sectional_gate(day=day, features=fy, dy=dy, signal_cols=SIGNAL)
    law = g["law"]
    assert law["t_saw"] == T_SAW
    assert law["p_comp"] == pytest.approx(T_SAW * g["u_prime"])
    assert law["lhs"] == pytest.approx(
        FILL8 * ((1.0 + B_NET) * law["p_comp"] - 1.0))
    assert law["need"] == GOAL_LAW
    assert law["ok"] == (law["lhs"] >= GOAL_LAW)


def test_cross_sectional_gate_deterministic() -> None:
    f = _syn_features(n_day=30, rows_per_day=8)
    day = _syn_day(n_day=30, rows_per_day=8)
    rng = np.random.default_rng(5)
    comp, _, _ = within_day_composite(f, day, SIGNAL)
    dec = assign_sides(comp)
    dy = np.where(rng.random(len(dec)) < 0.7, 1.0, -1.0) * dec.astype(float)
    g1 = cross_sectional_gate(day=day, features=f, dy=dy, signal_cols=SIGNAL)
    g2 = cross_sectional_gate(day=day, features=f, dy=dy, signal_cols=SIGNAL)
    s1 = json.dumps(g1, ensure_ascii=False, sort_keys=True)
    s2 = json.dumps(g2, ensure_ascii=False, sort_keys=True)
    assert s1 == s2


def test_by_year_u() -> None:
    f = _syn_features(n_day=2, rows_per_day=10)
    day = np.array([_day(0)] * 10 + [_day(400)] * 10)  # 400 days later -> 2025
    comp, _, elig = within_day_composite(f, day, SIGNAL)
    dec = assign_sides(comp)
    dy = dec.astype(float)
    rows = by_year_u(day=day, features=f, dy=dy, signal_cols=SIGNAL)
    yrs = {r["year"]: r for r in rows}
    assert set(yrs) == {2024, 2025}
    assert yrs[2024]["n"] == 10 and yrs[2024]["u_prime"] == pytest.approx(1.0)
    assert yrs[2025]["n"] == 10 and yrs[2025]["u_prime"] == pytest.approx(1.0)


def test_tercile_split_report_only() -> None:
    # Non-degenerate cross-section: carry == momentum (rank 0..1 per day),
    # 9 rows/day -> top/bottom thirds of 3; dy matches the assigned side so
    # every selected pair wins -> U' = 1.0 over the 60 tercile pairs.
    vals = np.tile(np.arange(9.0), 10)
    f = pd.DataFrame({"carry_z_252": vals, "x_ret_21_raw": vals.copy()})
    day = _syn_day(n_day=10, rows_per_day=9)
    comp, _, _ = within_day_composite(f, day, SIGNAL)
    dec = assign_sides(comp)          # LONG for composite >= 0.5 (vals 4..8)
    dy = np.where(dec == SIDE_LONG, 1.0, -1.0)
    t = tercile_split(day=day, features=f, dy=dy, signal_cols=SIGNAL,
                      min_pairs_day=4)
    # 10 days * 9 rows, top+bottom thirds = 6 of 9 per day -> 60 rows
    assert t["n"] == 60
    assert t["u_prime"] == pytest.approx(1.0)
    assert t["excess"] > 0.3


# ---------------------------------------------------------------------------
# P1-b (T-20261207-04): single-column options-side signal o_rr_25d with the
# "__const" column (composite reduces to the feature's own cross-sectional
# rank -> median split) and the fixed direction (LOW rr -> LONG / HIGH rr ->
# SHORT) implemented as feeding -(o_rr_25d).
# ---------------------------------------------------------------------------

def test_p1b_single_col_const_reduces_to_feature_rank() -> None:
    """With a single real column + ``__const`` (rank 0.5), composite is the
    feature's own within-day normalized rank shifted to [0.25, 0.75]; the
    median split at 0.5 is equivalent to rank >= 0.5."""
    f = pd.DataFrame({
        "o_rr_25d": [0.3, 0.1, 0.9, 0.5],
        "__const": [1.0] * 4,
    })
    day = np.array([_day(0)] * 4)
    comp, n_pd, elig = within_day_composite(f, day, ("o_rr_25d", "__const"))
    r = np.array([1.0 / 3.0, 0.0, 1.0, 2.0 / 3.0])   # rank of 0.1/0.3/0.9/0.5
    assert np.allclose(comp, 0.5 * (r + 0.5))
    assert n_pd.tolist() == [4] * 4
    assert elig.tolist() == [True] * 4


def test_p1b_negation_reverses_rank_and_direction() -> None:
    """P1-b implementation: feed -(o_rr_25d) so LOW rr (call skew) -> LONG.
    Negation must reverse the within-day normalized rank (distinct values) and
    hence flip which half is LONG; the gate must read correctness against the
    assigned side, so the same (dy == assigned) data yields U'=1 through the
    negated ranking and U'=0 through the un-negated ranking."""
    rr = np.array([0.3, 0.1, 0.9, 0.5])          # distinct within the day
    day = np.array([_day(0)] * 4 + [_day(1)] * 4)
    rr2 = np.tile(rr, 2)
    f_pos = pd.DataFrame({"o_rr_25d": rr2, "__const": np.ones(8, dtype=float)})
    f_neg = pd.DataFrame({"o_rr_25d": -rr2, "__const": np.ones(8, dtype=float)})
    comp_pos, _, _ = within_day_composite(f_pos, day, ("o_rr_25d", "__const"))
    comp_neg, _, _ = within_day_composite(f_neg, day, ("o_rr_25d", "__const"))
    assert np.allclose(comp_neg, 1.0 - comp_pos)      # rank reversal
    dec_neg = assign_sides(comp_neg)                  # LOW rr -> LONG
    assert (dec_neg[rr2 <= 0.3] == SIDE_LONG).all()
    assert (dec_neg[rr2 >= 0.5] == SIDE_SHORT).all()
    dy = dec_neg.astype(float)                        # assigned == correct
    g = cross_sectional_gate(day=day, features=f_neg, dy=dy,
                             signal_cols=("o_rr_25d", "__const"),
                             n_boot=200, boot_seed=1)
    assert g["n_pop"] == 8
    assert g["u_prime"] == pytest.approx(1.0)
    assert g["excess"] > 0.3
    g_pos = cross_sectional_gate(day=day, features=f_pos, dy=dy,
                                 signal_cols=("o_rr_25d", "__const"),
                                 n_boot=200, boot_seed=1)
    assert g_pos["u_prime"] == pytest.approx(0.0)


def test_smile_rank_corr_nondirectional() -> None:
    """Report-only curvature measure: within-day rank vs dy Spearman + a
    within-day permutation null.  A synthetically rank-correlated smile must
    come out significant; a shuffle must not (perm p near 1)."""
    rng = np.random.default_rng(7)
    n_day, n_row = 40, 8
    # smile rank strongly correlated with the winner within each day
    smile = np.tile(np.arange(n_row, dtype=float), n_day)
    day = _syn_day(n_day=n_day, rows_per_day=n_row)
    dy = np.where(smile >= n_row // 2, 1.0, -1.0)   # high-rank smile -> long win
    c = smile_rank_corr(day=day, smile=smile, dy=dy,
                        n_perm=99, seed=5)
    assert c["n"] == n_day * n_row
    assert c["spearman"] is not None and c["spearman"] > 0.85
    assert c["perm_p"] is not None and c["perm_p"] <= 0.02
    # shuffle dy across everything (destroying within-day coupling) -> NS
    noise = rng.permutation(dy)
    c0 = smile_rank_corr(day=day, smile=smile, dy=noise,
                         n_perm=99, seed=6)
    assert c0["spearman"] is not None and abs(c0["spearman"]) < 0.2
    # NaN/insufficient rows -> None fields
    c_nan = smile_rank_corr(day=day[:3], smile=smile[:3], dy=dy[:3],
                            n_perm=9, seed=7)
    assert c_nan["n"] == 3
    assert c_nan["spearman"] is None and c_nan["perm_p"] is None
