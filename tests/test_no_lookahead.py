"""No-lookahead / point-in-time tests for triple-barrier labels (labeling.md §4, §10).

Shock-and-rebuild checks:
- mutating bars *strictly after* the sample's t1 never changes that sample;
- the decision-bar's ATR excludes today's daily close (D_ref = previous day);
- a window that crosses the end of data is handled without error and uses no
  future beyond the data.

Only the sample under test is compared: other samples legitimately react to a
shock (their t1 may move), which is exactly the PIT behavior we want to keep.
"""
from __future__ import annotations

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from nn_robot.data.labels import LABELS_COLUMNS, LabelsConfig, triple_barrier

BDAYS = list(pd.bdate_range("2026-01-01", periods=20))

CFG = LabelsConfig.from_yaml()


def make_daily(days=None, open_=100.0, high=101.0, low=99.0, close=100.0) -> pd.DataFrame:
    days = list(days) if days is not None else BDAYS
    return pd.DataFrame(
        {
            "TRADEDATE": [pd.Timestamp(d).normalize() for d in days],
            "OPEN": [float(open_)] * len(days),
            "HIGH": [float(high)] * len(days),
            "LOW": [float(low)] * len(days),
            "CLOSE": [float(close)] * len(days),
            "VOLUME": [1000] * len(days),
            "OPENPOSITION": [1] * len(days),
        }
    )


def bar_begin(day_idx: int, hour: int = 10, minute: int = 0) -> pd.Timestamp:
    return pd.Timestamp(BDAYS[day_idx]).tz_localize("UTC") + pd.Timedelta(
        hours=hour, minutes=minute
    )


def make_candles(begins, opens, highs, lows, closes) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "begin": [pd.Timestamp(b) for b in begins],
            "open": list(opens),
            "high": list(highs),
            "low": list(lows),
            "close": list(closes),
        }
    )


def assert_same_sample(left: pd.DataFrame, right: pd.DataFrame, idx: int) -> None:
    """Row ``idx`` of both label frames must be byte-identical (labeling.md §7)."""
    assert_frame_equal(left.iloc[[idx]], right.iloc[[idx]], check_like=False)


def test_shock_after_t1_does_not_change_label() -> None:
    # TP is hit on the first bar after the decision; every following bar is
    # violently shocked -> the sample must stay identical.
    begins = [bar_begin(15), bar_begin(16), bar_begin(17), bar_begin(18)]
    candles = make_candles(
        begins,
        opens=[100.0, 100.0, 100.0, 100.0],
        highs=[101.0, 107.5, 101.0, 101.0],
        lows=[99.0, 99.0, 99.0, 99.0],
        closes=[100.0, 106.0, 100.0, 100.0],
    )
    daily = make_daily()
    baseline = triple_barrier(candles, config=CFG, side=1, daily=daily)
    row = baseline.iloc[0]
    assert row["barrier"] == "tp" and row["y"] == 1
    assert row["t1"] == pd.Timestamp(bar_begin(16))  # t1 = first bar after decision

    shocked = candles.copy()
    mask = candles["begin"] > row["t1"]
    shocked.loc[mask, ["open", "high", "low", "close"]] = [1.0, 150.0, 1.0, 80.0]
    rebuilt = triple_barrier(shocked, config=CFG, side=1, daily=daily)
    assert_same_sample(baseline, rebuilt, 0)


def test_shock_inside_window_but_after_first_hit_does_not_change_label() -> None:
    # t1 = first hit bar; later bars are still *inside* the H-window, but the
    # scan stops at the first touch, so they cannot flip the outcome.
    begins = [bar_begin(15), bar_begin(16), bar_begin(17), bar_begin(18)]
    candles = make_candles(
        begins,
        opens=[100.0, 100.0, 105.0, 105.0],
        highs=[101.0, 107.5, 150.0, 150.0],
        lows=[99.0, 99.0, 40.0, 40.0],  # would SL on day 17/18 if reached
        closes=[100.0, 106.0, 120.0, 120.0],
    )
    daily = make_daily()
    baseline = triple_barrier(candles, config=CFG, side=1, daily=daily)
    row = baseline.iloc[0]
    assert row["barrier"] == "tp" and row["y"] == 1

    shocked = candles.copy()
    mask = candles["begin"] > row["t1"]
    shocked.loc[mask, ["open", "high", "low", "close"]] = [1.0, 1.0, 1.0, 1.0]
    rebuilt = triple_barrier(shocked, config=CFG, side=1, daily=daily)
    assert_same_sample(baseline, rebuilt, 0)


def test_shock_beyond_h_window_does_not_change_timeout() -> None:
    # Decision day 15 -> window covers days 16..18; day 19 has a gap through SL
    # but lies outside the vertical barrier, so the timeout label is untouched.
    begins = [bar_begin(15), bar_begin(16), bar_begin(17),
              bar_begin(18), bar_begin(19)]
    candles = make_candles(
        begins,
        opens=[100.0, 100.0, 99.0, 98.0, 95.0],
        highs=[101.0, 99.5, 98.5, 97.5, 96.0],
        lows=[99.0, 98.5, 97.0, 96.5, 95.0],
        closes=[100.0, 99.0, 98.0, 97.0, 95.0],
    )
    daily = make_daily()
    baseline = triple_barrier(candles, config=CFG, side=1, daily=daily)
    row = baseline.iloc[0]
    assert row["barrier"] == "time" and row["is_timeout"] == True  # noqa: E712
    assert row["t1"] == pd.Timestamp(bar_begin(18))

    shocked = candles.copy()
    shocked.loc[shocked["begin"] > row["t1"],
                ["open", "high", "low", "close"]] = [1.0, 1.0, 1.0, 1.0]
    rebuilt = triple_barrier(shocked, config=CFG, side=1, daily=daily)
    assert_same_sample(baseline, rebuilt, 0)


def test_atr_pct_excludes_todays_daily_close() -> None:
    # Decision bar on day 15, sample uses ATR of day 14 (D_ref = prev day).
    begins = [bar_begin(15), bar_begin(16), bar_begin(17)]
    candles = make_candles(
        begins,
        opens=[100.0, 100.0, 100.0],
        highs=[101.0, 100.5, 100.5],
        lows=[99.0, 98.5, 98.5],
        closes=[100.0, 99.0, 99.0],
    )
    daily = make_daily()
    baseline = triple_barrier(candles, config=CFG, side=1, daily=daily)
    assert baseline.iloc[0]["atr_pct"] == pytest.approx(2.0 / 100.0)

    # Make day 15 (the decision day) an insane daily bar. It is NOT the D_ref
    # for a decision at time t on day 15 (that day's bar is not closed yet),
    # so the day-15 sample's atr_pct (and all its levels) must not change.
    distorted = daily.copy()
    idx = daily["TRADEDATE"] == pd.Timestamp(BDAYS[15])
    distorted.loc[idx, ["OPEN", "HIGH", "LOW", "CLOSE"]] = [150.0, 200.0, 50.0, 120.0]
    rebuilt = triple_barrier(candles, config=CFG, side=1, daily=distorted)
    assert_same_sample(baseline, rebuilt, 0)

    # Sanity: the distortion DID take effect for the day-16 decision, whose
    # D_ref *is* day 15 (the day-16 sample reacts -- correct PIT behavior).
    assert rebuilt.iloc[1]["atr_pct"] != pytest.approx(baseline.iloc[1]["atr_pct"])


def test_atr_uses_strictly_prior_days_all_bars_of_day() -> None:
    # Two decisions in the SAME session (day 15) share the same D_ref (day 14),
    # so both must report the same atr_pct. A shock to day 14 (the actual
    # D_ref) DOES move them both through the Wilder recursion.
    begins = [bar_begin(15, 10), bar_begin(15, 11), bar_begin(16), bar_begin(17)]
    candles = make_candles(
        begins,
        opens=[100.0, 100.0, 100.0, 100.0],
        highs=[101.0, 101.0, 100.5, 100.5],
        lows=[99.0, 99.0, 98.5, 98.5],
        closes=[100.0, 100.0, 99.0, 99.0],
    )
    daily = make_daily()
    out = triple_barrier(candles, config=CFG, side=1, daily=daily)
    assert out.loc[0, "atr_pct"] == pytest.approx(0.02)
    assert out.loc[1, "atr_pct"] == pytest.approx(0.02)

    # TR(day14) becomes 22 -> ATR(day14) = (ATR(day13)*13 + 22)/14 by Wilder.
    distorted = daily.copy()
    idx = daily["TRADEDATE"] == pd.Timestamp(BDAYS[14])
    distorted.loc[idx, ["HIGH", "LOW"]] = [111.0, 89.0]
    out2 = triple_barrier(candles, config=CFG, side=1, daily=distorted)
    expected = (2.0 * 13 + 22.0) / 14.0 / 100.0
    assert out2.loc[0, "atr_pct"] == pytest.approx(expected)
    assert out2.loc[1, "atr_pct"] == pytest.approx(expected)


def test_window_crossing_end_of_data_is_handled_without_future() -> None:
    # Decision on day 17 with next bar on day 18: H=3 would need day 19/20, but
    # data ends at day 18 -> timeout on the last available bar, no error, no
    # reading beyond the data.
    begins = [bar_begin(17), bar_begin(18)]
    candles = make_candles(
        begins,
        opens=[100.0, 100.0], highs=[101.0, 100.5],
        lows=[99.0, 98.5], closes=[100.0, 99.0],
    )
    daily = make_daily()
    out = triple_barrier(candles, config=CFG, side=1, daily=daily)
    assert len(out) == 1
    row = out.iloc[0]
    assert row["barrier"] == "time" and row["is_timeout"] == True  # noqa: E712
    assert row["t1"] == pd.Timestamp(bar_begin(18))
    assert row["fill_price"] == pytest.approx(99.0)
    assert row["atr_na"] == False  # noqa: E712


def test_sample_columns_are_exact_schema() -> None:
    begins = [bar_begin(15), bar_begin(16), bar_begin(17)]
    candles = make_candles(
        begins,
        opens=[100.0, 100.0, 99.0], highs=[101.0, 100.5, 98.5],
        lows=[99.0, 98.5, 97.0], closes=[100.0, 99.0, 97.0],
    )
    out = triple_barrier(candles, config=CFG, side=1, daily=make_daily())
    assert out.columns.tolist() == LABELS_COLUMNS
