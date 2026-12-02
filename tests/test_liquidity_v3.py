"""Tests for the A3 PIT liquidity filter (liquidity_v3.py) -- synthetic
fixtures only (PLAN-20261202 section 3 A3, section 8 P2).

Covers: series construction (turnover / Amihud, placeholder-drop), as-of-D-1
window PIT (never reads a bar on or after D), early-history min_periods, the
three gates + NaN handling, train-only Amihud threshold, and the per-year /
per-segment drop_stats report.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.liquidity_v3 import (
    LiquidityV3Config,
    amihud_threshold,
    contract_window_stats,
    liquidity_drop_stats,
    liquidity_pass_mask,
    liquidity_series,
)


def _daily(days, *, close=None, volume=None, numtrades=None, rng_seed=0):
    n = len(days)
    rng = np.random.default_rng(rng_seed)
    close = close if close is not None else 100.0 + np.arange(n) * 1.0
    volume = volume if volume is not None else 1000.0 + np.zeros(n)
    numtrades = numtrades if numtrades is not None else 2000.0 + np.zeros(n)
    return pd.DataFrame({
        "TRADEDATE": np.asarray(days),
        "OPEN": np.asarray(close, dtype=float),
        "HIGH": np.asarray(close, dtype=float) + 1.0,
        "LOW": np.asarray(close, dtype=float) - 1.0,
        "CLOSE": np.asarray(close, dtype=float),
        "VOLUME": np.asarray(volume, dtype=float),
        "NUMTRADES": np.asarray(numtrades, dtype=float),
    })


def _bdays(n, start="2019-01-02"):
    return np.array(pd.bdate_range(start=start, periods=n).normalize())


def test_liquidity_series_smoke():
    days = _bdays(30)
    df = _daily(days)
    s = liquidity_series(df)
    assert list(s.columns) == ["TRADEDATE", "close", "volume", "numtrades",
                               "turnover", "amihud"]
    assert len(s) == len(df)
    assert np.allclose(s["turnover"], s["close"] * s["volume"])
    # amihud row i = |close_i/close_{i-1} - 1| / turnover_i
    exp_ami = np.abs(s["close"].to_numpy()[1:] / s["close"].to_numpy()[:-1] - 1.0) \
        / s["turnover"].to_numpy()[1:]
    assert np.allclose(s["amihud"].to_numpy()[1:], exp_ami)
    assert np.isnan(s["amihud"].to_numpy()[0])


def test_liquidity_series_drops_placeholder_rows():
    days = _bdays(30)
    df = _daily(days)
    # inject an all-NaN placeholder day (a weekend, not in the series) -- dropped
    placeholder = pd.DataFrame({
        "TRADEDATE": [pd.Timestamp("2019-01-05")],
        "OPEN": [np.nan], "HIGH": [np.nan], "LOW": [np.nan], "CLOSE": [np.nan],
        "VOLUME": [0.0], "NUMTRADES": [0.0],
    })
    df = pd.concat([df, placeholder], ignore_index=True).sort_values("TRADEDATE")
    s = liquidity_series(df)
    assert len(s) == 30
    assert pd.Timestamp("2019-01-05") not in pd.DatetimeIndex(s["TRADEDATE"])


def test_window_stats_pit_excludes_day_D():
    days = _bdays(60)
    df = _daily(days)
    s = liquidity_series(df)
    D = days[25]
    st = contract_window_stats(s, [D], window=20)
    # window = 20 bars strictly before D: indices [5, 25)
    exp_to = np.median(s["turnover"].to_numpy()[5:25])
    exp_nt = np.median(s["numtrades"].to_numpy()[5:25])
    assert np.isclose(st[0, 0], exp_to)
    assert np.isclose(st[0, 1], exp_nt)
    assert np.isfinite(st[0, 2])


def test_window_stats_pit_substitution_of_future_days():
    days = _bdays(60)
    base = _daily(days)
    s = contract_window_stats(liquidity_series(base), [days[25]], window=20)
    # shocking every bar on/after D must not change the window stats
    future = base.copy()
    shock = np.where(np.asarray(future["TRADEDATE"]) >= pd.Timestamp(days[25]), 1e6, 1.0)
    future["CLOSE"] = future["CLOSE"].to_numpy(dtype=float) * shock
    future["VOLUME"] = future["VOLUME"].to_numpy(dtype=float) * shock
    s2 = contract_window_stats(liquidity_series(future), [days[25]], window=20)
    assert np.allclose(s2, s, equal_nan=True)


def test_window_stats_early_history_min_periods():
    days = _bdays(10)
    df = _daily(days)
    s = liquidity_series(df)
    # D at index 5 -> only 5 completed bars before it; min_periods=1 uses them
    st = contract_window_stats(s, [days[5]], window=20)
    exp_to = np.median(s["turnover"].to_numpy()[:5])
    assert np.isclose(st[0, 0], exp_to)


def test_window_stats_no_prior_bar_nan():
    days = _bdays(10)
    df = _daily(days)
    s = liquidity_series(df)
    # decision before any bar
    st = contract_window_stats(s, [pd.Timestamp("2018-12-01")], window=20)
    assert np.all(np.isnan(st[0]))


def test_pass_mask_gates_and_nan():
    stats = pd.DataFrame({
        "med_turnover": [1e9, 1e9, 1e7, 1e9, np.nan],
        "med_numtrades": [1000.0, 100.0, 1000.0, 1000.0, 1000.0],
        "mean_amihud": [1e-10, 1e-10, 1e-10, 9e-10, 1e-10],
    })
    ok = liquidity_pass_mask(stats, min_median_turnover=50e6,
                             min_median_numtrades=500.0, amihud_cutoff=1e-9)
    assert ok.tolist() == [True, False, False, True, False]


def test_amihud_threshold_train_only():
    stats = pd.DataFrame({"mean_amihud": [1.0, 2.0, 3.0, 4.0, 100.0]})
    # reference rows = train only (mask)
    ref = np.array([True, True, True, True, False])
    cut = amihud_threshold(stats, ref, quantile=0.75)
    assert np.isclose(cut, np.quantile([1.0, 2.0, 3.0, 4.0], 0.75))
    with pytest.raises(ValueError):
        amihud_threshold(stats, np.array([False, False, False, False, False]),
                         quantile=0.75)


def test_drop_stats_years_and_segments():
    n = 100
    stats = pd.DataFrame({"med_turnover": np.full(n, 1e9)})
    seg = np.array(["train"] * 50 + ["val"] * 30 + ["test"] * 20)
    year = np.array([2020] * 40 + [2021] * 30 + [2022] * 30)
    pm = np.arange(n) % 2 == 0
    pm[40:70] = pm[40:70] & (year[40:70] != 2021)  # 2021 drops every other row
    rep = liquidity_drop_stats(stats, segment=seg, year=year,
                               pass_mask=pm, tolerance_pp=5.0)
    assert rep["population"] == n
    assert rep["kept"] == int(pm.sum())
    assert len(rep["by_year"]) == 3
    y2020 = rep["by_year"][0]
    assert y2020["n"] == 40 and y2020["kept"] == int(pm[:40].sum())
    assert rep["by_segment"]["train"]["n"] == 50
    # 2020 and 2021 keep ratios differ enough -> spread > tolerance -> not stable
    ratios = [r["keep_ratio"] for r in rep["by_year"]]
    assert abs(max(ratios) - min(ratios)) * 100 > 5.0
    assert rep["stability_ok"] is False
    with pytest.raises(ValueError):
        liquidity_drop_stats(stats, segment=seg[:5], year=year, pass_mask=pm,
                             tolerance_pp=5.0)


def test_config_defaults_from_yaml_structure():
    cfg = LiquidityV3Config()
    assert cfg.min_median_turnover == 50.0e6
    assert cfg.min_median_numtrades == 500.0
    assert cfg.turnover_window == 20
    assert cfg.amihud_reference == "train"
    assert cfg.stability_tolerance_pp == 5.0
