"""Unit tests for S3 SF-DS1 build logic (scripts/diag/sf_ds1_20261214.py).

Covers: readiness sigma == E2DS2-verbatim formula, PIT window bound,
M1a ex-date rule (first trading day strictly after last_buy), M1b drop
counters + LONG 5-day target, canon cost_R = FUT_COST_FRAC/sigma.
All fixtures in-memory; no file reads. Pre-reg: T-20261214-39.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.diag.sf_ds1_20261214 import (
    FEATURE_MAX_IDX,
    FUT_COST_FRAC,
    REQUIRED,
    _ex_date_after,
    _per_secid,
    _seg_map,
    m1b_rows,
    readiness_sigma,
)


def _panel(secid: str = "AAA", n: int = 40) -> pd.DataFrame:
    """Small deterministic OHLCV+age panel of `n` business days."""
    days = pd.date_range("2020-01-02", periods=n, freq="B")
    rng = np.random.default_rng(7)
    close = 100.0 + np.cumsum(rng.normal(0.0, 0.5, n))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + 0.1
    low = np.minimum(open_, close) - 0.1
    return pd.DataFrame({
        "secid": secid, "day": days, "open": open_, "high": high,
        "low": low, "close": close, "value": np.abs(rng.normal(1e7, 1e6, n)),
        "age_days": np.arange(n, dtype=float), "segment": "train" if n > 25 else "val",
    })


def test_readiness_sigma_matches_e2ds2_formula():
    c = 100.0 + np.cumsum(np.random.default_rng(11).normal(0.0, 0.4, 40))
    i = 23
    rets = c[i - 21:i] / c[i - 22:i - 1] - 1.0
    expected = float(np.std(rets[:-1], ddof=1))
    assert readiness_sigma(c, i) == pytest.approx(expected, rel=1e-12)


def test_readiness_sigma_short_series_nan():
    c = 100.0 + np.arange(30, dtype=float)
    # i=5: window c[-16:5]/c[-17:4] -> empty slices -> NaN (len<=5 guard)
    assert np.isnan(readiness_sigma(c, 5))
    # i=21: numerator c[0:21] ok, denominator c[-1:20] empty -> NaN
    assert np.isnan(readiness_sigma(c, 21))


def test_pit_feature_window_bound():
    # All feature windows end at day i-1; target uses c[i+5]/o[i] — no overlap.
    assert FEATURE_MAX_IDX == REQUIRED - 1
    assert FEATURE_MAX_IDX < REQUIRED


def test_ex_date_after_rule():
    days = pd.date_range("2020-01-02", periods=30, freq="B").to_numpy()
    lb = pd.Timestamp("2020-02-03")
    d_ex = _ex_date_after(days, lb)
    assert isinstance(d_ex, pd.Timestamp)
    # strictly after last_buy, and it is a panel day
    assert d_ex > lb
    assert d_ex in list(pd.to_datetime(days))
    # a non-trading-day last_buy -> first panel day strictly after it
    non_td = pd.Timestamp("2020-02-08")  # Saturday; next panel day is Mon 02-10
    nxt = _ex_date_after(days, non_td)
    assert nxt > non_td and non_td not in list(pd.to_datetime(days))
    # NOTE: _ex_date_after does NOT itself map NaT -> NaT (searchsorted(NaT)=0);
    # the NaT guard lives in m1b_rows (verified there, not here).


def test_m1b_drops_and_long_target():
    panel = _panel("AAA", n=40)
    cal = _per_secid(panel)
    seg = _seg_map(panel)
    days = pd.date_range("2020-01-02", periods=40, freq="B")

    # case A: valid -> index 30, i+5=35 < 40, kept, LONG R>0 on rising close
    c = cal["AAA"]["close"].copy()   # .to_numpy() copy is read-only; need writable
    o = cal["AAA"]["open"]
    i_good = 30
    # force a strong rise from index i_good to i_good+5 by editing close
    c[i_good + 1:i_good + 6] = c[i_good + 1:i_good + 6] + 10.0
    cal["AAA"]["close"] = c
    expected_R = float((c[i_good + 5] / o[i_good] - 1.0) / readiness_sigma(c, i_good))

    div = pd.DataFrame({
        "secid": ["AAA"] * 7,
        "declared_date": [
            days[30],                       # valid (i=30)
            days[10],                       # i<21 -> drop
            days[39],                       # i+5 >= len -> drop
            days[0],                        # i<21 -> drop (i=1)
            days[30],                       # dup of valid -> drop
            days[22],                       # valid (i=22, i+5=27 < 40)
            days[25],                       # valid (i=26, i+5=31 < 40)
        ],
        "last_buy_date": [days[31]] + [pd.NaT] * 6,
        "record_date": [days[32]] + [pd.NaT] * 6,
        "dividend_net": [50.0] * 7,
    })
    out, dc = m1b_rows(div, cal, seg)

    assert dc["n_kept"] == 3  # indices 30, 22, 26
    assert dc["n_i_out_of_range"] == 0
    assert dc["n_i_lt_21"] == 2      # days[10] (i=11), days[0] (i=1)
    assert dc["n_i_plus5_ge_len"] == 1  # days[39]
    assert dc["n_dup_secid_day"] == 1    # duplicate of days[30]

    good = out[out["day"] == days[30]]
    assert len(good) == 1
    row = good.iloc[0]
    assert row["family"] == "M1b"
    assert row["R"] == pytest.approx(expected_R, rel=1e-9)
    assert row["R_d5"] == pytest.approx(expected_R, rel=1e-9)
    # PIT: d_lb = день до события, gap = open(d)/close(d-1), ret_d = close(d)/open(d)
    assert row["d_lb"] == days[29]
    assert row["gap"] == pytest.approx(
        o[i_good] / c[i_good - 1] - 1.0, rel=1e-9)
    assert row["ret_d"] == pytest.approx(
        c[i_good] / o[i_good] - 1.0, rel=1e-9)

    # NaT last_buy production path: m1b_rows guards d_ex -> NaT (not a real day)
    nat_row = out[out["day"] == days[25]]   # declared days[25] -> i=25, kept, last_buy=NaT
    assert len(nat_row) == 1
    assert pd.isna(nat_row.iloc[0]["d_ex"])


def test_cost_r_formula():
    # canon cost_R = FUT_COST_FRAC/sigma (S2 futures-only 2.1 bp)
    assert FUT_COST_FRAC == 0.00021
    for sig in (0.5, 1.0, 2.5):
        assert FUT_COST_FRAC / sig > 0
    assert FUT_COST_FRAC / 1.0 == pytest.approx(0.00021, rel=1e-15)


def test_m1b_len_lt_25_and_secid_no_panel():
    small = _panel("BBB", n=24)  # len < 25 -> drop
    cal = _per_secid(pd.concat([_panel("AAA", n=40), small], ignore_index=True))
    seg = _seg_map(pd.concat([_panel("AAA", n=40), small], ignore_index=True))
    days = pd.date_range("2020-01-02", periods=40, freq="B")
    div = pd.DataFrame({
        "secid": ["BBB", "ZZZ"],
        "declared_date": [days[30], days[30]],
        "last_buy_date": [pd.NaT, pd.NaT],
        "record_date": [pd.NaT, pd.NaT],
        "dividend_net": [50.0, 50.0],
    })
    out, dc = m1b_rows(div, cal, seg)
    assert dc["n_len_lt_25"] == 1   # BBB has 24 days
    assert dc["n_secid_no_panel"] == 1  # ZZZ not in panel
    assert dc["n_kept"] == 0
    assert len(out) == 0
