"""A2 (MED-1 F2, VER-20261201-009): unified daily-bar cleaning.

Tests the shared ``daily_common.normalize_daily`` used by BOTH ``labels_v2``
and ``features_v2`` (RULES §7 single cleaning path). Covers the 4 defect cases
that previously diverged: (1) dup TRADEDATE -> keep first, (2) all-NaN
placeholder rows -> drop, (3) OHLC invariants (low<=open,close<=high) -- kept
by default (matches the 6-wave-verified PIT shock tests) and dropped in strict
``enforce_invariants=True`` QA mode, (4) OPEN==0 row kept numeric so the
gap_d0/intraday site guards yield NaN, never a silent 0/close-1 == -1. A clean
real-like frame passes through unchanged; warm-up proves byte-identity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.daily_common import DAILY_REQUIRED, normalize_daily


def make_daily(n: int = 6, start: str = "2026-01-02") -> pd.DataFrame:
    days = pd.bdate_range(start=start, periods=n).normalize()
    close = np.linspace(100.0, 110.0, n)
    open_ = close * 0.99
    high = close * 1.01
    low = close * 0.98
    return pd.DataFrame({"TRADEDATE": days, "OPEN": open_, "HIGH": high,
                         "LOW": low, "CLOSE": close, "VOLUME": np.arange(1, n + 1) * 100.0,
                         "OPENPOSITION": 100_000 + np.arange(n) * 500.0})


def test_clean_frame_passes_through_unchanged():
    df = make_daily()
    out = normalize_daily(df)
    assert len(out) == len(df)
    assert list(out["TRADEDATE"]) == list(df["TRADEDATE"])
    assert list(out.columns) == list(df.columns)
    # dates normalized to midnight
    assert (out["TRADEDATE"].dt.normalize() == out["TRADEDATE"]).all()
    # values intact (row-for-row, same order)
    np.testing.assert_allclose(out["CLOSE"].to_numpy(), df["CLOSE"].to_numpy())
    np.testing.assert_allclose(out["OPEN"].to_numpy(), df["OPEN"].to_numpy())


def test_dup_tradedate_keeps_first():
    df = make_daily(n=3)
    dup = pd.concat([df, df.iloc[[1]].copy()], ignore_index=True)
    dup.loc[len(dup) - 1, "CLOSE"] = 999.0  # second occurrence of the same date
    out = normalize_daily(dup)
    assert len(out) == 3
    doubles = out["TRADEDATE"].duplicated().sum()
    assert doubles == 0
    # keep FIRST occurrence (the original CLOSE, not the 999 mutating one)
    first_close = df["CLOSE"].iloc[1]
    got = out.loc[out["TRADEDATE"] == dup["TRADEDATE"].iloc[1], "CLOSE"]
    assert len(got) == 1 and float(got.iloc[0]) == pytest.approx(first_close)


def test_all_nan_placeholder_dropped():
    df = make_daily(n=3)  # 2026-01-02, 01-05, 01-06
    placeholder = pd.DataFrame({"TRADEDATE": [pd.Timestamp("2026-01-07")],
                                "OPEN": [np.nan], "HIGH": [np.nan],
                                "LOW": [np.nan], "CLOSE": [np.nan],
                                "VOLUME": [np.nan], "OPENPOSITION": [np.nan]})
    out = normalize_daily(pd.concat([df, placeholder], ignore_index=True))
    assert len(out) == 3
    assert pd.Timestamp("2026-01-07") not in set(out["TRADEDATE"])


def test_open_zero_kept_numeric_for_site_guard():
    df = make_daily(n=3)
    dirty = pd.DataFrame({"TRADEDATE": [pd.Timestamp("2026-01-07")],
                          "OPEN": [0.0], "HIGH": [106.0],
                          "LOW": [104.0], "CLOSE": [105.0],  # CLOSE != 0 -> row survives
                          "VOLUME": [500.0], "OPENPOSITION": [100_000.0]})
    out = normalize_daily(pd.concat([df, dirty], ignore_index=True))
    # MED-2: the OPEN==0 row must SURVIVE unchanged (numeric 0) -- label rows
    # align to it and atr_wilder must not desync. The NaN gap is produced by the
    # gap_d0/intraday site guards (features_v2.py:841-845, verified by the
    # existing test_med2_open_zero_gives_gap_nan), never a silent 0/close-1==-1.
    assert len(out) == 4
    row = out.loc[out["TRADEDATE"] == pd.Timestamp("2026-01-07")]
    assert len(row) == 1
    assert row["OPEN"].iloc[0] == pytest.approx(0.0)
    assert row["CLOSE"].iloc[0] == pytest.approx(105.0)


def test_open_zero_with_close_zero_still_dropped():
    df = make_daily(n=3)
    both = pd.DataFrame({"TRADEDATE": [pd.Timestamp("2026-01-07")],
                         "OPEN": [0.0], "HIGH": [0.0],
                         "LOW": [0.0], "CLOSE": [0.0],
                         "VOLUME": [0.0], "OPENPOSITION": [np.nan]})
    out = normalize_daily(pd.concat([df, both], ignore_index=True))
    # CLOSE==0 dirty-feed row dropped by the zero-close filter, so the mapped
    # OPEN==0 row never reaches the feature build.
    assert len(out) == 3
    assert pd.Timestamp("2026-01-07") not in set(out["TRADEDATE"])


def test_ohlc_violation_kept_by_default_enforced_drop():
    df = make_daily(n=4)  # 01-02, 01-05, 01-06, 01-07
    # broken bar on a distinct date: LOW(120) > OPEN(100) -> violates low <= open
    broken = pd.DataFrame({"TRADEDATE": [pd.Timestamp("2026-01-08")],
                           "OPEN": [100.0], "HIGH": [125.0],
                           "LOW": [120.0], "CLOSE": [110.0],
                           "VOLUME": [500.0], "OPENPOSITION": [100_000.0]})
    # DEFAULT (feature/label path): the bar is kept unchanged -- the PIT
    # field-isolation tests rely on it, and the gap_d0/intraday guards handle
    # residual values. The 2022-04-27-type defect is filtered at 1m/lake QA.
    out = normalize_daily(pd.concat([df, broken], ignore_index=True))
    assert len(out) == 5
    row = out.loc[out["TRADEDATE"] == pd.Timestamp("2026-01-08")]
    assert len(row) == 1
    assert row["OPEN"].iloc[0] == pytest.approx(100.0)
    assert row["LOW"].iloc[0] == pytest.approx(120.0)
    # STRICT QA mode: the violating bar is dropped (0 rows on the frozen lake).
    out_strict = normalize_daily(
        pd.concat([df, broken], ignore_index=True), enforce_invariants=True)
    assert len(out_strict) == 4
    assert pd.Timestamp("2026-01-08") not in set(out_strict["TRADEDATE"])


def test_not_a_dataframe_raises():
    with pytest.raises(TypeError):
        normalize_daily([1, 2, 3])  # type: ignore[arg-type]


def test_missing_required_col_raises():
    df = make_daily().drop(columns=["HIGH"])
    with pytest.raises(ValueError):
        normalize_daily(df)


def test_required_columns_tuple():
    assert DAILY_REQUIRED == ("TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE")
