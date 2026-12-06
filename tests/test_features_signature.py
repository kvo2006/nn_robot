"""Tests for the W5 SG_* log-signature / path-order feature block.

Covers the pre-registered correctness obligations (TRIALS W5, T-20261206-05
items 2-4): shuffle-product identities of the exact signature, Chen
closed-form equivalence, Levy-area anti-symmetry under increment reversal,
PIT (no bar begin >= 16:05 UTC enters the window), thin-day -> sg_na=1,
determinism, within-day permutation-null invariants (level-1 preserved, order
terms change) and a small synthetic end-to-end smoke.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.features_signature import (
    SIGNATURE_FEATURES,
    SIG_FLAG,
    SignatureConfig,
    attach_signatures_to_grid,
    closed_form_signature_levels,
    five_min_increments,
    market_path_from_day,
    per_day_signature_frame,
    sequential_chen_signature,
    shuffle_signatures,
    signature_day_features_from_increments,
    signature_dict_from_increments,
)

_MINUTE = 60 * 10**9
FIVE = 5 * _MINUTE
DAY_NS = 24 * 3600 * 10**9


def _incr_matrix(d: np.ndarray) -> np.ndarray:
    return np.column_stack((d, np.abs(d)))


def _det_path(n: int = 40, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1e-3, n)


# ---------------------------------------------------------------------------
# 1. Exact signature: shuffle-product identities
# ---------------------------------------------------------------------------

def test_shuffle_identity_s12_plus_s21():
    d = _det_path(50)
    sig = signature_dict_from_increments(_incr_matrix(d))
    lhs = sig["sig_L2_12"] + sig["sig_L2_21"]
    rhs = sig["sig_L1_1"] * sig["sig_L1_2"]
    assert lhs == pytest.approx(rhs, rel=1e-9)


def test_shuffle_identity_s1_times_s12():
    """Group-like shuffle identities pinning level-3.

    Exact: S^1*S^{12} = 2*S^{112} + S^{121} (letter 1 interleaved into word "12"
    gives 112 twice, 121 once). The pre-registered TRIALS identity
    "S^{112}+S^{121}+S^{211}" corresponds to the other shuffling, S^2*S^{11}
    (letter "2" into word "11" -- three distinct words) -- checked below.
    """
    d = _det_path(50, seed=11)
    sig = signature_dict_from_increments(_incr_matrix(d))
    lhs = sig["sig_L1_1"] * sig["sig_L2_12"]
    rhs = 2.0 * sig["sig_L3_112"] + sig["sig_L3_121"]
    assert lhs == pytest.approx(rhs, rel=1e-9)

    lhs2 = sig["sig_L1_2"] * sig["sig_L2_11"]
    rhs2 = (sig["sig_L3_112"] + sig["sig_L3_121"] + sig["sig_L3_211"])
    assert lhs2 == pytest.approx(rhs2, rel=1e-9)


def test_chen_closed_form_equivalence():
    """Closed form == literal sequential Chen concat-exponential fold."""
    rng = np.random.default_rng(20261205)
    for _ in range(5):
        d = rng.normal(0, 1e-2, int(rng.integers(3, 80)))
        a = signature_dict_from_increments(_incr_matrix(d))
        b = sequential_chen_signature(_incr_matrix(d))
        for k in SIGNATURE_FEATURES[:14]:
            assert a[k] == pytest.approx(b[k], rel=1e-9, abs=1e-12)


# ---------------------------------------------------------------------------
# 2. Levy area flips sign under increment reversal (order != aggregates)
# ---------------------------------------------------------------------------

def test_levy_area_sign_flip_on_reversal():
    d = _det_path(45, seed=13)
    m = _incr_matrix(d)
    a = signature_dict_from_increments(m)
    area = 0.5 * (a["sig_L2_12"] - a["sig_L2_21"])
    b = signature_dict_from_increments(_incr_matrix(d[::-1]))
    area_rev = 0.5 * (b["sig_L2_12"] - b["sig_L2_21"])
    # same final displacement (level-1 invariant under any permutation),
    # antisymmetric Levy area must change sign
    assert b["sig_L1_1"] == pytest.approx(a["sig_L1_1"], rel=1e-12)
    assert b["sig_L1_2"] == pytest.approx(a["sig_L1_2"], rel=1e-12)
    assert area_rev == pytest.approx(-area, rel=1e-9, abs=1e-14)


# ---------------------------------------------------------------------------
# 3. PIT: no bar with begin >= 16:05 UTC enters the window
# ---------------------------------------------------------------------------

def test_pit_cutoff_16_05():
    cfg = SignatureConfig(min_bars_for_features=30)
    day = pd.Timestamp("2024-03-11")
    offs = np.arange(120, dtype=np.int64) * FIVE + 1000  # 120 bars, 00:10..10:05
    close = 100.0 * np.exp(np.cumsum(np.r_[0.0, np.random.default_rng(5)
                                           .normal(0, 1e-3, 119)]))
    bars = pd.DataFrame({
        "begin": [day.value + int(o) for o in offs],
        "close": close,
    })
    base = per_day_signature_frame(bars, {}, cfg)
    assert len(base) == 1
    row0 = base.iloc[0]

    # append bars with begin >= 16:05 UTC of the same day -- must NOT change
    # any feature (the PIT window cuts at 16:05, non-tz-naive ns timestamps)
    offs2 = np.arange(16 * 3600 + 300, 24 * 3600, 300) * 10**9 + 500
    bars2 = pd.concat([
        bars,
        pd.DataFrame({"begin": [day.value + int(o) for o in offs2],
                      "close": [101.0] * len(offs2)}),
    ], ignore_index=True)
    with_extra = per_day_signature_frame(bars2, {}, cfg)
    assert len(with_extra) == 1
    row1 = with_extra.iloc[0]
    for c in SIGNATURE_FEATURES:
        a, b = row0[c], row1[c]
        if pd.isna(a) and pd.isna(b):
            continue
        assert a == pytest.approx(b, rel=1e-12, abs=1e-12), c
    assert row0[SIG_FLAG] == row1[SIG_FLAG]


# ---------------------------------------------------------------------------
# 4. Thin day -> all-NaN + sg_na=1
# ---------------------------------------------------------------------------

def test_thin_day_sets_sg_na():
    cfg = SignatureConfig(min_bars_for_features=30)
    day = pd.Timestamp("2024-03-11")
    rng = np.random.default_rng(3)
    offs = np.arange(10, dtype=np.int64) * FIVE + 1000  # only 10 bars, thin
    close = 100.0 * np.exp(np.cumsum(np.r_[0.0, rng.normal(0, 1e-3, 9)]))
    bars = pd.DataFrame({"begin": [day.value + int(o) for o in offs],
                         "close": close})
    frame = per_day_signature_frame(bars, {}, cfg)
    assert len(frame) == 1
    row = frame.iloc[0]
    assert row[SIG_FLAG] == 1
    assert all(pd.isna(row[c]) for c in SIGNATURE_FEATURES)
    # direct check through five_min_increments
    assert five_min_increments(close, np.asarray(offs), cfg) is None


def test_degenerate_market_puts_sg_na():
    """A single-family day (fewer than min_families_for_market=2) produces NaN
    lead-lag corr and therefore sg_na=1."""
    cfg = SignatureConfig(min_bars_for_features=30, min_families_for_market=2)
    d = _det_path(60, seed=6)
    b = np.arange(1, len(d) + 1, dtype=np.int64)
    feats = signature_day_features_from_increments(d, b, market=None, cfg=cfg)
    assert all(pd.isna(feats[k]) for k in
               ("sig_corr_m", "sig_corr_mlead", "sig_corr_mlag", "sig_ll_asym"))
    assert any(pd.isna(v) for v in feats.values())


# ---------------------------------------------------------------------------
# 5. Determinism
# ---------------------------------------------------------------------------

def test_determinism():
    cfg = SignatureConfig()
    d = _det_path(55, seed=21)
    b = np.arange(1, len(d) + 1, dtype=np.int64)
    mk = np.sin(np.arange(len(d) + 2) / 7.0)
    a = signature_day_features_from_increments(d, b, mk, cfg)
    for _ in range(3):
        b_feats = signature_day_features_from_increments(d, b, mk, cfg)
        assert a == b_feats


# ---------------------------------------------------------------------------
# 6. Shuffle null: level-1 invariant, order terms change
# ---------------------------------------------------------------------------

def test_shuffle_preserves_level1_changes_order():
    cfg = SignatureConfig()
    rng = np.random.default_rng(2026120601)
    d = _det_path(70, seed=99)
    b = np.arange(1, len(d) + 1, dtype=np.int64)
    mk = np.zeros(len(d) + 2)  # flat market -> corr NaN, order terms unchanged path
    real = signature_day_features_from_increments(d, b, mk, cfg)
    shuf = shuffle_signatures(d, b, mk, rng, cfg)

    assert shuf["sig_L1_1"] == pytest.approx(real["sig_L1_1"], rel=1e-12)
    assert shuf["sig_L1_2"] == pytest.approx(real["sig_L1_2"], rel=1e-12)

    order_terms = ["sig_L2_12", "sig_L2_21", "sig_L3_112", "sig_L3_211",
                   "sig_up_run_len", "sig_ac1"]
    assert any(shuf[k] != pytest.approx(real[k], rel=1e-9, abs=1e-14)
               for k in order_terms)


def test_shuffle_levy_area_changes():
    cfg = SignatureConfig()
    rng = np.random.default_rng(2026120609)
    d = _det_path(64, seed=4)
    b = np.arange(1, len(d) + 1, dtype=np.int64)
    feats = signature_day_features_from_increments(d, b, None, cfg)
    shuf = shuffle_signatures(d, b, None, rng, cfg)
    area = 0.5 * (feats["sig_L2_12"] - feats["sig_L2_21"])
    area_shuf = 0.5 * (shuf["sig_L2_12"] - shuf["sig_L2_21"])
    assert area_shuf != pytest.approx(area, rel=1e-9, abs=1e-14)


# ---------------------------------------------------------------------------
# 7. Market path
# ---------------------------------------------------------------------------

def test_market_path_mean_and_min_families():
    d1 = np.array([1.0, 2.0, 3.0])
    b1 = np.array([1, 2, 3])
    d2 = np.array([-1.0, 0.0, 1.0])
    b2 = np.array([1, 2, 3])
    M = market_path_from_day([(d1, b1), (d2, b2)], n_buckets=6, min_families=2)
    assert M[0] != M[0]  # no families at bucket 0 -> NaN
    assert M[1] == pytest.approx(0.0)   # (1 + (-1))/2
    assert M[2] == pytest.approx(1.0)   # (2 + 0)/2
    assert M[3] == pytest.approx(2.0)   # (3 + 1)/2
    assert np.isnan(M[4]) and np.isnan(M[5])
    # min_families=3 -> all NaN (only 2 families)
    M3 = market_path_from_day([(d1, b1), (d2, b2)], n_buckets=6, min_families=3)
    assert all(np.isnan(M3))


# ---------------------------------------------------------------------------
# 8. End-to-end smoke on a small synthetic grid (no full lake)
# ---------------------------------------------------------------------------

def test_end_to_end_small_grid_smoke():
    cfg = SignatureConfig(min_bars_for_features=10)
    day = pd.Timestamp("2024-03-11")
    rng = np.random.default_rng(31)

    def mk_bars(day_ns: int, close_path: np.ndarray) -> pd.DataFrame:
        offs = np.arange(60, dtype=np.int64) * FIVE + 1000
        return pd.DataFrame({"begin": [day_ns + int(o) for o in offs],
                             "close": close_path})

    close_path = 100.0 * np.exp(np.cumsum(np.r_[0.0, rng.normal(0, 1e-3, 59)]))
    bars_c1 = mk_bars(day.value, close_path)
    bars_c2 = mk_bars(day.value, close_path)

    # market path for the day from both families
    d1, b1, _ = five_min_increments(bars_c1["close"].to_numpy(),
                                    np.asarray(bars_c1["begin"].astype("int64")
                                               - day.value), cfg)
    d2, b2, _ = five_min_increments(bars_c2["close"].to_numpy(),
                                    np.asarray(bars_c2["begin"].astype("int64")
                                               - day.value), cfg)
    n_buckets = max(int(b1.max()), int(b2.max())) + 1
    M = market_path_from_day([(d1, b1), (d2, b2)], n_buckets,
                             cfg.min_families_for_market)

    f1 = per_day_signature_frame(bars_c1, {day: M}, cfg)
    f2 = per_day_signature_frame(bars_c2, {day: M}, cfg)
    assert len(f1) == 1 and len(f2) == 1

    keys = pd.DataFrame({
        "contract_id": ["A1", "A2"],
        "day": [day, day],
    })
    grid1 = attach_signatures_to_grid(keys.iloc[:1], f1, cfg)
    grid2 = attach_signatures_to_grid(keys.iloc[1:], f2, cfg)
    assert len(grid1) == 1 and len(grid2) == 1
    assert set(grid1.columns) == {"contract_id", "day", *SIGNATURE_FEATURES, SIG_FLAG}
    for df_ in (grid1, grid2):
        assert df_["day"].iloc[0] == day
        # identical leaves from twins -> identical signatures
        assert grid1[SIGNATURE_FEATURES].iloc[0].equals(
            grid2[SIGNATURE_FEATURES].iloc[0])
        assert int(grid1[SIG_FLAG].iloc[0]) == int(grid2[SIG_FLAG].iloc[0])
        assert any(pd.notna(df_[c].iloc[0]) for c in SIGNATURE_FEATURES)


def test_bucket_count_invariants():
    """5-min buckets of [00:00, 16:05) are 0..192 (<= 193 points)."""
    cfg = SignatureConfig(min_bars_for_features=2)
    day = pd.Timestamp("2024-03-11")
    offs = np.arange(0, 16 * 3600, 300, dtype=np.int64) * 10**9  # 00:00..15:55 step 5m
    close = 100.0 * np.exp(np.arange(len(offs)) * 1e-4)
    res = five_min_increments(close, offs[: len(offs)], cfg)
    assert res is not None
    d, b, n = res
    assert b.max() < 193  # strictly before 16:05 the last bucket is 192
