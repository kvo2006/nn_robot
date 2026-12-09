"""S2b unit tests for the family-wide signals (pre-reg T-20261208-13).

Pure/CPU, no panel, no network, no test segment: fixtures are hand-crafted or
use a *fixed* RNG (no seed drift).  Together with ``test_xsec_eval.py`` and
``test_xsec_s2a.py`` they form the wave's regression surface.

Covered: rolling z-score degenerate edge (std==0 -> NaN), F4a sign / first
bar-of-day exclusion / zero-sum handling, F6a month-end flags + NaN off-event,
F5a PIT (future observations never affect earlier rows), no-flip truth table,
ΣIR² arithmetic, F1a cross-sectional tilt, and an ``evaluate_signal`` smoke.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.xsec_eval import build_book, evaluate_signal, next_return
from nn_robot.data.xsec_families import (MIN_IC_DAYS, month_end_flags,
                                         month_end_signal, no_flip,
                                         rate_beta_signal, signed_value_share_1m,
                                         signal_pass_bits, size_signal, sum_ir2,
                                         zscore)


def _days(n: int, start: str = "2024-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="B")


def _wide(n_days: int, n_secs: int = 3, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = _days(n_days)
    cols = [f"S{i:02d}" for i in range(n_secs)]
    data = rng.uniform(90.0, 110.0, size=(n_days, n_secs))
    return pd.DataFrame(data, index=idx, columns=cols).round(4)


# ---------------------------------------------------------------------------
# 1-2. zscore
# ---------------------------------------------------------------------------
def test_zscore_std0_to_nan():
    x = pd.DataFrame(np.full((8, 2), 5.0), index=_days(8), columns=["a", "b"])
    z = zscore(x, window=3, min_periods=2)
    assert np.isnan(z.to_numpy()).all()  # constant window -> sd=0 -> NaN


def test_zscore_known_values():
    x = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]},
                     index=_days(6))
    z = zscore(x, window=3, min_periods=2)
    got = z["a"].to_numpy()
    expected = [
        np.nan,                 # only 1 obs -> min_periods=2 not met
        (2.0 - 1.5) / 0.5,      # window [1,2]
        (3.0 - 2.0) / np.sqrt(2.0 / 3.0),
        (4.0 - 3.0) / np.sqrt(2.0 / 3.0),
        (5.0 - 4.0) / np.sqrt(2.0 / 3.0),
        (6.0 - 5.0) / np.sqrt(2.0 / 3.0),
    ]
    assert np.allclose(got[1:], expected[1:], atol=1e-12) and np.isnan(got[0])


# ---------------------------------------------------------------------------
# 3. F4a signed value share
# ---------------------------------------------------------------------------
def test_signed_value_share_first_bar_excluded_and_sign():
    days = ["2024-01-02 09:00:00", "2024-01-02 09:01:00", "2024-01-02 09:02:00",
            "2024-01-03 09:00:00", "2024-01-03 09:01:00"]
    begin = pd.to_datetime(days).tz_localize("UTC")
    frame = pd.DataFrame({
        "begin": begin,
        "close": [10.0, 11.0, 10.5, 20.0, 19.0],
        "value": [100.0, 50.0, 60.0, 70.0, 30.0],
    })
    flow = signed_value_share_1m(frame)
    # day 1: 3 bars, first excluded entirely -> signs: bar2 +1*50, bar3 -1*60
    #         => signed -10 over value 110 (bar1's 100 not counted)
    # day 2: 2 bars, first excluded -> bar5 close 19 < prev 20 => signed -30
    #         over value 30 (bar4's 70 not counted)
    assert len(flow) == 2
    assert flow.iloc[0] == pytest.approx(-10.0 / 110.0, abs=1e-12)
    assert flow.iloc[1] == pytest.approx(-30.0 / 30.0, abs=1e-12)
    assert str(flow.index[0])[:10] == "2024-01-02"


def test_signed_value_share_zero_sum_is_nan():
    begin = pd.to_datetime(["2024-01-02 09:00:00", "2024-01-02 09:01:00"]
                           ).tz_localize("UTC")
    frame = pd.DataFrame({"begin": begin, "close": [5.0, 6.0], "value": [0.0, 0.0]})
    flow = signed_value_share_1m(frame)
    assert len(flow) == 1 and np.isnan(flow.iloc[0])


# ---------------------------------------------------------------------------
# 4-5. F6a month-end
# ---------------------------------------------------------------------------
def test_month_end_flags_last_three_days():
    idx = pd.DatetimeIndex([
        "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",  # 5 d
        "2024-02-01", "2024-02-02", "2024-02-03", "2024-02-04",                # 4 d
        "2024-03-01", "2024-03-02", "2024-03-03",                              # 3 d (<=n)
    ])
    flags = month_end_flags(idx, n_days=3)
    expected = [0, 0, 1, 1, 1,   0, 1, 1, 1,   1, 1, 1]
    assert flags.to_numpy().tolist() == expected


def test_month_end_signal_nan_off_events():
    close = _wide(n_days=12, n_secs=3, seed=11)
    # make trailing 5-day returns non-degenerate from day 6 onward
    close = close * 0.0 + np.arange(12.0)[:, None] + 100.0
    sig = month_end_signal(close, window=3, min_periods=2)
    flags = month_end_flags(close.index, n_days=3).to_numpy()
    off = np.asarray(flags == 0)
    assert np.isnan(sig.to_numpy()[off]).all()   # off-event days -> NaN
    # an event day after the pct_change(5)/z warm-up carries finite values
    fin_event = [i for i in range(12) if flags[i] == 1 and i >= 6]
    assert fin_event and np.isfinite(sig.to_numpy()[fin_event]).all()


# ---------------------------------------------------------------------------
# 6. F5a rate-beta PIT (future never affects earlier rows)
# ---------------------------------------------------------------------------
def test_rate_beta_pit_no_future():
    idx = _days(8)
    close = _wide(8, n_secs=2, seed=3)
    rgb = pd.Series(np.linspace(500.0, 510.0, 8), index=idx)
    rgb_alt = rgb.copy()
    rgb_alt.iloc[6] = 900.0           # perturb row 6 (not the last)
    a = rate_beta_signal(close, rgb, window=3, min_periods=2,
                         z_window=3, z_min=2)
    b = rate_beta_signal(close, rgb_alt, window=3, min_periods=2,
                         z_window=3, z_min=2)
    # row t's signal = z(beta up to t-1): rows 0..6 must be untouched by a
    # change at row 6 (it can only shift the row-7 value forward).
    assert np.allclose(a.to_numpy()[:7], b.to_numpy()[:7],
                       atol=1e-12, equal_nan=True)
    assert not np.allclose(a.to_numpy()[7], b.to_numpy()[7],
                           atol=1e-9, equal_nan=True)   # change propagated fwd, not back
    assert np.isnan(a.to_numpy()[0]).all()  # beta requires >= min_periods window
    assert np.isnan(a.to_numpy()[1]).all()  # shifted beta still warming up


# ---------------------------------------------------------------------------
# 7. no_flip truth table
# ---------------------------------------------------------------------------
def test_no_flip_edges():
    assert no_flip(+8.13, -3.25) is True          # up positive -> never flip
    assert no_flip(-1.37, +8.13) is True          # up<=0 but |up| <= down (lowturn canon)
    assert no_flip(-27.9, +14.28) is False        # up<=0 and |up| > down (lowrange canon)
    assert no_flip(-10.0, -20.0) is False         # up<=0, |up|=10 > down=-20 -> flip
    assert no_flip(0.0, 5.0) is True              # up==0 -> not(0<=0 and 0>5)
    assert no_flip(-5.0, 5.0) is True             # |up|=5 not > down=5 -> no flip
    assert no_flip(-6.0, 5.0) is False            # |up|=6 > 5 -> flip


# ---------------------------------------------------------------------------
# 8. ΣIR² arithmetic
# ---------------------------------------------------------------------------
def test_sum_ir2_math():
    comps = {"A": 0.30, "B": 0.25, "C": 0.10, "D": None, "E": 0.5}
    val, used = sum_ir2(comps, threshold=0.25)
    assert val == pytest.approx(0.3 ** 2 + 0.25 ** 2 + 0.5 ** 2, abs=1e-9)
    assert used == ["A", "B", "E"]
    # gate 0.676 from the plan (=0.822^2) fails on this weak set
    assert val < 0.676
    assert sum_ir2({"X": 0.9})[0] == pytest.approx(0.81)


# ---------------------------------------------------------------------------
# 9. F1a size tilt
# ---------------------------------------------------------------------------
def test_size_signal_tilt():
    close = _wide(n_days=6, n_secs=4, seed=5)
    issuesize = {"S00": 1_000_000.0, "S01": 1_000_000_000.0, "S02": 0.0}
    sig = size_signal(issuesize, close)
    # constant per name across days; NaN for missing/zero names
    assert np.isfinite(sig["S00"].to_numpy()).all()
    assert np.allclose(np.diff(sig["S00"].to_numpy()), 0.0, atol=1e-12)
    assert np.isnan(sig["S02"].to_numpy()).all()        # zero size
    assert np.isnan(sig["S03"].to_numpy()).all()        # not in mapping
    assert sig["S00"].iloc[0] == pytest.approx(np.log(1e6), abs=1e-12)


# ---------------------------------------------------------------------------
# 10. evaluate_signal smoke (synthetic judge 2-way split)
# ---------------------------------------------------------------------------
def test_evaluate_signal_smoke_no_test():
    rng = np.random.default_rng(123)
    n_days = 160                  # ~7 calendar months so each segment has >= 2
    idx = _days(n_days)
    cols = [f"S{i:02d}" for i in range(10)]
    close = pd.DataFrame(100 + rng.standard_normal((n_days, 10)).cumsum(0),
                         index=idx, columns=cols).clip(1.0, None)
    openw, high, low = (close * 0.999, close * 1.01, close * 0.99)
    waprice = close * 1.0001
    el = pd.DataFrame(True, index=idx, columns=cols)
    active = el.sum(axis=1) >= 2
    seg = pd.Series("train", index=idx)
    n_train = int(n_days * 0.7)
    seg.iloc[n_train:] = "val"
    r_next = next_return(close)
    months = pd.Series(idx, index=idx).dt.to_period("M")
    mkt = r_next.where(el).median(axis=1)

    from nn_robot.data.xsec_families import oc_signal
    sig = oc_signal(close, openw, high, low, window=5, min_periods=3)
    res = evaluate_signal(sig, r_next, el, active, seg, months, mkt,
                          cost=0.0007, hold=2, min_names_for_stat=2)
    # only train/val are ever produced (hard-mask; no test key)
    assert set(res.keys()) == {"train", "val"}
    for st in res.values():
        for k in ("rank_ic", "rank_ic_t", "rank_ic_days", "rank_ic_by_year",
                  "monotonicity", "gross_bps_day", "turnover_day",
                  "net_sharpe_mo", "pnl_bps_down", "pnl_bps_up"):
            assert k in st
    # judge gate bits run end-to-end
    ok, bits = signal_pass_bits(res)
    assert set(bits.keys()) == {"train", "val"} and isinstance(ok, bool)
    # build_book smoke on the same signal (used by the cross-corr)
    book = build_book(sig, el, active, hold=2)
    assert book.shape == sig.shape
