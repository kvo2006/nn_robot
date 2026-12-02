"""Tests for the F3/v1 cross-section & regimes X-block (features_v3.py) --
synthetic fixtures only (PLAN-20261202 section 3 B3, section 8 P3).

Covers:
- golden formulas: family log-returns and the vol percentile rank window;
- day-regime frame: market 21/60-day trend, fx carry spread, cross-sectional
  dispersion/eigenvalues on a controlled 2-family synthetic;
- per-family X frame: beta, lead-lag and the cross-sectional rank/jackknife
  (hand-computed anchors);
- PIT: a future-day / decision-day-D shock never changes the row at D; a shock
  on a completed day < D does; as-of alignment uses the last day t < D;
- macro columns are all-NaN + ``x_macro_na`` (no source, P1-ready);
- no label row is dropped (rows == len(labels)) and schema == X_V3_SCHEMA;
- determinism: same input -> byte-identical parquet;
- x_coverage_report totals.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from nn_robot.data.features_v3 import (
    X_FAMILY_FRAME_COLUMNS,
    X_MACRO_COLUMNS,
    X_REGIME_COLUMNS,
    X_V3_SCHEMA,
    XSectionV3Config,
    acceptance_stats,
    attach_x_to_labels,
    day_regime_frame,
    family_log_returns,
    family_vol_percentile,
    family_x_frame,
    model_columns_from_acceptance,
    wide_family_frame,
    x_coverage_report,
)


def _carry_frame(days, ffront, roll):
    """Minimal carry frame (subset of CARRY_FRAME_COLUMNS) needed by X core."""
    return pd.DataFrame({
        "day": pd.DatetimeIndex(pd.to_datetime(days)).normalize(),
        "F_front": [float(x) for x in ffront],
        "roll_yield_ann": [float(x) for x in roll],
    })


def _biz_days(n: int, start: str = "2019-01-02") -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n)


def _two_families(n: int = 25, noise: float = 0.0):
    """Two families with constant daily drifts (ln(1.01) / ln(1.005)).

    ``noise`` > 0 adds a small multiplicative sinusoid so the daily returns vary
    (finite vol/correlation) while preserving the deterministic structure.
    """
    days = _biz_days(n)
    t = np.arange(n, dtype=float)
    wave = 1.0 + noise * np.sin(2.0 * np.pi * t / 7.0)
    fa = 100.0 * (1.01 ** t) * wave
    fb = 100.0 * (1.005 ** t) * wave
    rolla = np.linspace(0.12, 0.10, n)   # Si-like
    rollb = np.linspace(0.02, 0.01, n)   # CR-like
    return {
        "Si": _carry_frame(days, fa, rolla),
        "CR": _carry_frame(days, fb, rollb),
    }


# ---------------------------------------------------------------------------
# Golden formulas
# ---------------------------------------------------------------------------


def test_family_log_returns_golden():
    days = _biz_days(4)
    ff = _carry_frame(days, [100.0, 110.0, 121.0, 133.1], [0.0] * 4)
    r = family_log_returns(ff)
    arr = r.to_numpy(dtype=float)
    assert math.isnan(arr[0])
    assert arr[1] == pytest.approx(math.log(1.1))
    assert arr[2] == pytest.approx(math.log(1.1))
    assert arr[3] == pytest.approx(math.log(1.1))
    assert pd.Timestamp(r.index[1]).normalize() == pd.Timestamp(days[1]).normalize()


def test_family_vol_percentile_golden():
    idx = _biz_days(6)
    v = pd.Series([1.0, 2.0, 3.0, 2.0, 3.0, 5.0], index=idx)
    out = family_vol_percentile(v, window=3, min_periods=1).to_numpy(dtype=float)
    # t=0: window [1], 1/1 = 1.0 ; t=2: [1,2,3] -> 3/3 = 1.0
    assert out[0] == pytest.approx(1.0)
    assert out[2] == pytest.approx(1.0)
    # t=3: [2,3,2] -> values <= 2 -> 2/3
    assert out[3] == pytest.approx(2.0 / 3.0)
    # t=5: [2,3,5] -> values <= 5 -> 3/3 = 1.0
    assert out[5] == pytest.approx(1.0)


def test_wide_family_frame_shape_and_returns():
    frames = _two_families(25)
    wide1, wide21, wide_roll, wide_vol = wide_family_frame(frames, XSectionV3Config())
    # the leading NaN log-return day is dropped -> n-1 rows, 2 families
    assert wide1.shape == (24, 2)
    assert list(wide1.columns) == ["Si", "CR"]  # insertion order of the frames dict
    # daily return of Si at index 1 == ln(1.01) (the first *finite* row is day[1])
    assert wide1["Si"].iloc[1] == pytest.approx(math.log(1.01))
    # 21-day trailing sum of the constant drift == ln(1.01^21)
    assert wide21["Si"].iloc[-1] == pytest.approx(math.log(1.01 ** 21))
    assert wide_vol["Si"].iloc[-1] == pytest.approx(0.0, abs=1e-12)  # constant drift
    assert wide_roll["Si"].iloc[-1] == pytest.approx(0.10)
    assert wide_roll["CR"].iloc[-1] == pytest.approx(0.01)


def test_day_regime_frame_golden_trend_and_spread():
    frames = _two_families(70, noise=0.002)
    cfg = XSectionV3Config()
    wide1, wide21, wide_roll, wide_vol = wide_family_frame(frames, cfg)
    regime = day_regime_frame(wide1, wide21, wide_roll, cfg)
    last = _biz_days(70)[-1]
    row = regime.loc[pd.Timestamp(last).normalize()]
    mkt1 = wide1.mean(axis=1, skipna=True)
    assert row["mkt_ret_21"] == pytest.approx(mkt1.iloc[-21:].sum(), abs=1e-12)
    assert row["mkt_trend_60"] == pytest.approx(mkt1.iloc[-60:].sum(), abs=1e-12)
    assert row["fx_carry_spread"] == pytest.approx(0.10 - 0.01, abs=1e-12)
    assert 0.0 <= row["dispersion16"] <= 1.0
    assert 0.0 <= row["eig1_21"] <= 1.0
    assert 0.0 <= row["eig2_21"] <= 1.0
    assert set(regime.columns) == set(X_REGIME_COLUMNS)
    assert len(regime) == len(wide1)  # n-1 days (leading NaN log-return dropped)


def test_family_x_frame_rank_jack_golden():
    frames = _two_families(30)
    cfg = XSectionV3Config()
    wide1, wide21, wide_roll, wide_vol = wide_family_frame(frames, cfg)
    mkt1 = wide1.mean(axis=1, skipna=True)
    fSi = family_x_frame(frames["Si"], "Si", mkt1, wide21, cfg)
    fCR = family_x_frame(frames["CR"], "CR", mkt1, wide21, cfg)
    # last day: Si 21-day return > CR -> rank 1.0 ; jack = ret - ret_other
    row_si = fSi.iloc[-1]
    row_cr = fCR.iloc[-1]
    assert row_si["rank_ret_21"] == pytest.approx(1.0)
    assert row_cr["rank_ret_21"] == pytest.approx(0.0)
    assert row_si["jack_ret_21"] == pytest.approx(
        math.log(1.01 ** 21) - math.log(1.005 ** 21), abs=1e-9)
    assert row_cr["jack_ret_21"] == pytest.approx(
        math.log(1.005 ** 21) - math.log(1.01 ** 21), abs=1e-9)
    assert row_si["ret_21_raw"] == pytest.approx(math.log(1.01 ** 21))
    # beta of a constant-drift family vs a constant-drift market is degenerate:
    # numerically 0.0 (cov=0, tiny/0 var) or NaN -- never a spurious value
    b = float(row_si["beta_21"])
    assert math.isnan(b) or abs(b) < 1e-6
    assert list(fSi.columns) == X_FAMILY_FRAME_COLUMNS


def test_family_x_frame_beta_well_defined_with_variance():
    """Beta is a real number (close to the hand-computed ratio) once the market
    return has variance and the family is its 2x copy."""
    days = _biz_days(40)
    mkt = pd.Series(
        np.sin(np.arange(40, dtype=float) / 3.0) * 0.005 + 0.0002,
        index=pd.DatetimeIndex(days).normalize())
    # family returns == 2.0 * market returns exactly
    fam_ret = 2.0 * mkt.to_numpy(dtype=float)
    ff = pd.DataFrame({
        "day": pd.DatetimeIndex(days).normalize(),
        "F_front": 100.0 * np.exp(np.cumsum(fam_ret)),
        "roll_yield_ann": np.zeros(40),
    })
    cfg = XSectionV3Config(ret_window=21, min_obs_in_window=10)
    wide21 = pd.DataFrame(
        {"Si": pd.Series(np.nan, index=pd.DatetimeIndex(days[1:]).normalize())})
    out = family_x_frame(ff, "Si", mkt, wide21, cfg)
    b = float(out["beta_21"].iloc[-1])
    assert abs(b - 2.0) < 1e-6


# ---------------------------------------------------------------------------
# PIT (as-of alignment)
# ---------------------------------------------------------------------------


def test_attach_x_asof_and_no_drop():
    cfg = XSectionV3Config(ret_window=2, trend_window=2, eig_window=2,
                           vol_percentile_window=21, min_obs_in_window=2,
                           min_families_for_regime=2)
    days = _biz_days(10)
    fa = 100.0 * (1.01 ** np.arange(6, dtype=float))
    ff = _carry_frame(days[:6], fa, np.linspace(0.1, 0.1, 6))
    frames = {"Si": ff}
    wide1, wide21, wide_roll, wide_vol = wide_family_frame(frames, cfg)
    mkt1 = wide1.mean(axis=1, skipna=True)
    fam = family_x_frame(ff, "Si", mkt1, wide21, cfg)
    regime = day_regime_frame(wide1, wide21, wide_roll, cfg)

    # labels at day D=day[6]: the as-of family day is day[5] (largest < D)
    labels = pd.DataFrame({
        "day": pd.DatetimeIndex([days[6]]).normalize(),
        "contract_id": ["SiZ0"],
    })
    out_base = attach_x_to_labels(labels, "Si", fam, regime, cfg)
    assert len(out_base) == 1  # no drop
    assert out_base["x_ret_21_raw"].iloc[0] == fam["ret_21_raw"].iloc[5]

    # shock ON day D (a completed run arrives the same day): D's row must not
    # change because the as-of lookup is strictly day < D
    ffD = _carry_frame(days[:7], np.concatenate([fa, [999.0]]),
                       np.linspace(0.1, 0.1, 7))
    famD = family_x_frame(ffD, "Si", mkt1, wide21, cfg)
    out_d = attach_x_to_labels(labels, "Si", famD, regime, cfg)
    assert out_d["x_ret_21_raw"].iloc[0] == out_base["x_ret_21_raw"].iloc[0]

    # shock on a completed day < D DOES change the as-of row
    fa2 = fa.copy()
    fa2[5] = fa2[5] * 1.5
    ff2 = _carry_frame(days[:6], fa2, np.linspace(0.1, 0.1, 6))
    fam2 = family_x_frame(ff2, "Si", mkt1, wide21, cfg)
    out2 = attach_x_to_labels(labels, "Si", fam2, regime, cfg)
    assert out2["x_ret_21_raw"].iloc[0] != out_base["x_ret_21_raw"].iloc[0]


def test_attach_x_macro_na_and_schema():
    cfg = XSectionV3Config(ret_window=2, trend_window=2, eig_window=2,
                           min_obs_in_window=2, min_families_for_regime=2)
    days = _biz_days(6)
    ff = _carry_frame(days, 100.0 * (1.01 ** np.arange(6, dtype=float)),
                      np.zeros(6))
    frames = {"Si": ff}
    wide1, wide21, wide_roll, wide_vol = wide_family_frame(frames, cfg)
    regime = day_regime_frame(wide1, wide21, wide_roll, cfg)
    fam = family_x_frame(ff, "Si", wide1.mean(axis=1), wide21, cfg)
    labels = pd.DataFrame({
        "day": pd.DatetimeIndex([days[-1]]).normalize(),
        "contract_id": ["SiZ0"],
    })
    out = attach_x_to_labels(labels, "Si", fam, regime, cfg)
    assert out["x_macro_na"].all()
    for col in ("x_key_rate", "x_key_rate_chg_3m", "x_ofz10y", "x_ofz_slope"):
        assert out[col].isna().all()
    assert list(out.columns) == X_V3_SCHEMA

def test_attach_x_empty_family_keeps_rows_with_na_flag():
    cfg = XSectionV3Config()
    labels = pd.DataFrame({
        "day": pd.DatetimeIndex(_biz_days(3)).normalize(),
        "contract_id": ["SiZ0"] * 3,
    })
    regime = pd.DataFrame(index=_biz_days(3))
    fam = pd.DataFrame(columns=X_FAMILY_FRAME_COLUMNS)
    out = attach_x_to_labels(labels, "Si", fam, regime, cfg)
    assert len(out) == 3
    assert out["x_na"].all()
    for col in ("x_ret_21_raw", "x_vol_21_raw", "x_beta_21"):
        assert out[col].isna().all()


def test_acceptance_no_data_macro_excluded_and_raw_kept():
    cfg = XSectionV3Config(ret_window=2, trend_window=2, eig_window=2,
                           min_obs_in_window=2, min_families_for_regime=2)
    days = _biz_days(6)
    ff = _carry_frame(days, 100.0 * (1.01 ** np.arange(6, dtype=float)),
                      np.zeros(6))
    frames = {"Si": ff}
    wide1, wide21, wide_roll, wide_vol = wide_family_frame(frames, cfg)
    regime = day_regime_frame(wide1, wide21, wide_roll, cfg)
    fam = family_x_frame(ff, "Si", wide1.mean(axis=1), wide21, cfg)
    labels = pd.DataFrame({
        "day": pd.DatetimeIndex([days[-1]]).normalize(),
        "contract_id": ["SiZ0"],
    })
    out = attach_x_to_labels(labels, "Si", fam, regime, cfg)
    acc = acceptance_stats(out, X_V3_SCHEMA)
    by = {r["column"]: r for r in acc.to_dict("records")}
    for col in X_MACRO_COLUMNS:
        assert by[col]["gate"] == "fail" and by[col]["reason"] == "no_data"
        assert by[col]["n_finite"] == 0
    model_cols = model_columns_from_acceptance(acc)
    assert set(X_MACRO_COLUMNS).isdisjoint(model_cols)
    # raw macro columns keep living in the artifact for P1
    assert set(X_MACRO_COLUMNS) <= set(out.columns)


# ---------------------------------------------------------------------------
# Determinism + coverage
# ---------------------------------------------------------------------------


def test_determinism_repeat_is_byte_identical():
    cfg = XSectionV3Config(ret_window=2, trend_window=2, eig_window=2,
                           min_obs_in_window=2, min_families_for_regime=2)
    days = _biz_days(8)
    frames = _two_families(8, noise=0.01)
    wide1, wide21, wide_roll, wide_vol = wide_family_frame(frames, cfg)
    mkt1 = wide1.mean(axis=1, skipna=True)
    regime = day_regime_frame(wide1, wide21, wide_roll, cfg)
    famA = family_x_frame(frames["Si"], "Si", mkt1, wide21, cfg)
    famB = family_x_frame(frames["CR"], "CR", mkt1, wide21, cfg)
    labels = pd.DataFrame({
        "day": pd.DatetimeIndex(days).normalize(),
        "contract_id": ["SiZ0"] * 4 + ["CRZ0"] * 4,
    })
    t1 = pd.concat([
        attach_x_to_labels(labels.iloc[:4], "Si", famA, regime, cfg),
        attach_x_to_labels(labels.iloc[4:], "CR", famB, regime, cfg),
    ], ignore_index=True).sort_values(["contract_id", "day"]).reset_index(drop=True)
    t2 = pd.concat([
        attach_x_to_labels(labels.iloc[:4], "Si", family_x_frame(
            frames["Si"], "Si", wide1.mean(axis=1), wide21, cfg), regime, cfg),
        attach_x_to_labels(labels.iloc[4:], "CR", family_x_frame(
            frames["CR"], "CR", wide1.mean(axis=1), wide21, cfg), regime, cfg),
    ], ignore_index=True).sort_values(["contract_id", "day"]).reset_index(drop=True)
    assert_frame_equal(t1, t2)
    assert t1[X_V3_SCHEMA].to_parquet() == t2[X_V3_SCHEMA].to_parquet()


def test_x_coverage_report_totals():
    xtable = pd.DataFrame({
        "contract_id": ["SI0", "SI0", "CR0", "CR0", "CR0"],
        "day": pd.to_datetime(["2019-01-02"] * 5),
        "x_na": [False, False, True, True, True],
    })
    cov = x_coverage_report(xtable, {"SI0": "Si", "CR0": "CR"})
    by = {r["asset"]: r for r in cov.to_dict("records")}
    assert by["Si"]["n_rows"] == 2 and by["Si"]["n_covered"] == 2
    assert by["Si"]["coverage"] == pytest.approx(1.0)
    assert by["CR"]["n_rows"] == 3 and by["CR"]["n_covered"] == 0
    total = by["TOTAL"]
    assert total["n_rows"] == 5 and total["n_covered"] == 2
    assert total["coverage"] == pytest.approx(2.0 / 5.0)
