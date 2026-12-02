"""Tests for the A4 halt/auction flags (halts_v3.py) -- synthetic fixtures
only (PLAN-20261202 section 3 A4, section 8 P2).

Covers: completed-day extraction (placeholder drop), halt mask semantics,
the auction-minute mask (window boundaries, per-day independence, disabled by
default), and the acceptance "0 rows with an auction-minute price" behaviour
on a feed that *contains* an auction bar (the mask must exclude it and leave
every other bar intact).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nn_robot.data.halts_v3 import (
    HaltsV3Config,
    auction_bar_mask,
    completed_trade_days,
    is_halt_mask,
)


def _daily_with_placeholder(n=30, start="2019-01-02"):
    days = pd.bdate_range(start=start, periods=n).normalize()
    df = pd.DataFrame({
        "TRADEDATE": np.asarray(days),
        "OPEN": 100.0, "HIGH": 101.0, "LOW": 99.0, "CLOSE": 100.5,
        "VOLUME": 1000.0, "OPENPOSITION": 5e6,
    })
    # one all-NaN placeholder (no-trade) day -> removed by the shared cleanup
    # (2019-01-05 is a Saturday, never a business day)
    p = pd.DataFrame({
        "TRADEDATE": [pd.Timestamp("2019-01-05")],
        "OPEN": [np.nan], "HIGH": [np.nan], "LOW": [np.nan], "CLOSE": [np.nan],
        "VOLUME": [0.0], "OPENPOSITION": [np.nan],
    })
    return pd.concat([df, p], ignore_index=True).sort_values("TRADEDATE")


def test_completed_trade_days_drops_placeholder():
    df = _daily_with_placeholder()
    comp = completed_trade_days(df)
    assert comp.dtype.kind == "M"
    assert len(comp) == 30
    assert pd.Timestamp("2019-01-05") not in pd.DatetimeIndex(comp)


def test_is_halt_mask_present_and_absent():
    comp = np.array(
        [pd.Timestamp("2019-01-02"), pd.Timestamp("2019-01-03"),
         pd.Timestamp("2019-01-04")], dtype="datetime64[ns]")
    decision = [pd.Timestamp("2019-01-02"), pd.Timestamp("2019-01-05")]
    mask = is_halt_mask(comp, decision)
    assert mask.tolist() == [False, True]


def test_is_halt_mask_empty_completed():
    mask = is_halt_mask(np.empty(0, dtype="datetime64[ns]"),
                        [pd.Timestamp("2019-01-02")])
    assert mask.tolist() == [True]


def test_auction_bar_mask_disabled_by_default():
    begin = np.array([
        np.datetime64("2019-01-02T06:05:00"),
        np.datetime64("2019-01-02T07:00:00"),
        np.datetime64("2019-01-02T16:04:59"),
    ])
    out = auction_bar_mask(begin, auction_utc_start="06:00", auction_minutes=0)
    assert out.tolist() == [False, False, False]


def test_auction_bar_mask_window_boundaries():
    begin = np.array([
        np.datetime64("2019-01-02T06:00:00"),   # window start, inclusive
        np.datetime64("2019-01-02T06:20:59"),   # inside
        np.datetime64("2019-01-02T06:21:00"),   # window end, exclusive
        np.datetime64("2019-01-03T06:05:00"),   # next day, evaluated per-day
        np.datetime64("2019-01-02T05:59:59"),   # before start
        np.datetime64("2019-01-02T15:00:00"),   # far outside
    ])
    out = auction_bar_mask(begin, auction_utc_start="06:00", auction_minutes=21)
    assert out.tolist() == [True, True, False, True, False, False]


def test_auction_bar_mask_excludes_only_auction_bar():
    """Acceptance: a feed containing an auction-minute price must not leak it.

    With a configured window, the auction bar at 06:00 (volume==0) is flagged
    while every genuinely traded bar stays un-flagged -- the exclusion is a
    boolean flip, and on the real lake the count is 0 (no such bars).
    """
    begin = np.array([
        np.datetime64("2020-06-01T06:00:00"),  # auction minute
        np.datetime64("2020-06-01T06:01:00"),
        np.datetime64("2020-06-01T06:22:00"),
        np.datetime64("2020-06-01T16:05:00"),
    ])
    out = auction_bar_mask(begin, auction_utc_start="06:00", auction_minutes=1)
    assert out.tolist() == [True, False, False, False]


def test_config_defaults():
    cfg = HaltsV3Config()
    assert cfg.auction_utc_start == "06:00"
    assert cfg.auction_minutes == 0  # ISS already excludes auction minutes
