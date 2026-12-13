"""Minimal unit tests for the S1e weekly-position book engine (signal/s1e.py).

Covers managed_R first-touch semantics (SL-first in a bar), short day leg,
monthly book 0-fill over the month grid, delta bootstrap CI, within-month
placebo, FDR, and the cap-3 greedy (report-only). Non-material beyond these."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.signal import s1e


def _arr(*xs: float) -> np.ndarray:
    return np.asarray(xs, dtype=float)


def test_managed_r_sl_first_in_same_bar() -> None:
    # entry 100 -> sl 95, tp1 105. One bar where low 94 and high 106: SL wins (SL-first).
    R, off = s1e.managed_r(100.0, [_arr(106.0)], [_arr(94.0)], 100.0)
    assert R == -1.0 and off == 0


def test_managed_r_half_tp1_then_be_on_remainder() -> None:
    # entry 100; day0 hi 106 (TP1 +5 % = +1R, half out); day1 lo 100 (BE on rest).
    R, off = s1e.managed_r(100.0, [_arr(105.0), _arr(100.0)], [_arr(96.0), _arr(100.0)], 100.0)
    assert R == pytest.approx(0.5 * (s1e.TP1 / s1e.SL))  # 0.5 R
    assert off == 1


def test_managed_r_tp2_full() -> None:
    # entry 100; day0 hi 106 (TP1, half out, lo stays above BE); day2 hi 116 (TP2 +15 % on rest).
    R, off = s1e.managed_r(100.0, [_arr(106.0), _arr(100.5), _arr(116.0)],
                           [_arr(96.0), _arr(101.0), _arr(101.0)], 100.0)
    assert R == pytest.approx(0.5 * (s1e.TP1 / s1e.SL) + 0.5 * (s1e.TP2 / s1e.SL))
    assert off == 2


def test_managed_r_timeout_marks_to_close() -> None:
    # No barrier touched; final close +10 % -> full position marked (no half taken).
    R, off = s1e.managed_r(100.0, [_arr(101.0), _arr(102.0)], [_arr(99.0), _arr(98.0)], 110.0)
    assert R == pytest.approx((110.0 / 100.0 - 1.0) / s1e.SL)
    assert off == s1e.H - 1


def test_managed_r_timeout_after_half() -> None:
    # Day0 TP1 (half out), nothing after; final close = entry -> rest 0 -> total 0.5 R.
    R, _ = s1e.managed_r(100.0, [_arr(106.0), _arr(101.0), _arr(102.0)],
                         [_arr(96.0), _arr(99.0), _arr(98.0)], 100.0)
    assert R == pytest.approx(0.5 * (s1e.TP1 / s1e.SL))


def test_managed_r_nan_entry() -> None:
    R, off = s1e.managed_r(np.nan, [_arr(101.0)], [_arr(99.0)], 100.0)
    assert np.isnan(R) and off == -1


def test_shortday_r() -> None:
    # Short 100, exit 96 -> (100-96)/100/0.05 = +0.8 R.
    assert s1e.shortday_r(100.0, 96.0) == pytest.approx(0.8)


def test_book_series_zero_fill() -> None:
    months = s1e.month_grid("2020-01", "2020-03")  # 3 months
    t = pd.DataFrame([
        {"month": "2020-01", "value": 10.0, "R": 1.0},
        {"month": "2020-01", "value": 1.0, "R": -0.5},
        {"month": "2020-03", "value": 5.0, "R": 0.5},
    ])
    b = s1e.book_series(t, months, top=2)
    # Jan: top-2 by value = (1.0 + -0.5) net -> 0.5 - 2*cost; Mar: single trade -> 0.5 - cost.
    expect_jan = (1.0 + -0.5 - 2 * s1e.COST_R) * s1e.RISK * 100.0
    assert b["2020-02"] == 0.0
    assert b["2020-01"] == pytest.approx(expect_jan)
    assert b["2020-03"] == pytest.approx((0.5 - 1 * s1e.COST_R) * s1e.RISK * 100.0)


def test_delta_bootstrap_ci_lb() -> None:
    months = s1e.month_grid("2020-01", "2020-03")
    # Every month positive -> bootstrap LB is exactly 1.0 > 0 (clean, non-flaky).
    b0 = pd.Series([0.0, 0.0, 0.0], index=months)
    bf = pd.Series([2.0, 1.0, 1.0], index=months)
    d = s1e.delta_bootstrap(bf, b0, months, nboot=500, seed=1)
    assert d["delta_pct_month"] == pytest.approx(4.0 / 3.0, abs=1e-4)
    assert d["ci_lb"] == pytest.approx(1.0, abs=1e-4)
    assert d["ci_lb_gt_0"] is True
    assert d["p_positive"] == pytest.approx(1.0)


def test_placebo_p_deterministic_and_bounded() -> None:
    months = s1e.month_grid("2020-01", "2020-02")
    rng = np.random.default_rng(0)
    rows = []
    for m in months:
        for _ in range(5):
            rows.append({"month": m, "value": float(rng.random()), "R": float(rng.random() - 0.3)})
    t = pd.DataFrame(rows)
    p1 = s1e.placebo_p(t, b=50, seed=7)
    p2 = s1e.placebo_p(t, b=50, seed=7)
    assert p1 == p2
    assert 0.0 <= p1 <= 1.0


def test_fdr_bh_bounds() -> None:
    q = s1e.fdr_bh({"a": 0.001, "b": 0.02, "c": 0.1})
    assert q["a"] <= 0.005
    assert 0.0 <= q["b"] <= 1.0


def test_cap3_greedy_respects_max_positions() -> None:
    months = s1e.month_grid("2020-01", "2020-02")
    # 4 trades starting same day: only 3 slots, 4th skipped.
    t = pd.DataFrame([
        {"entry_day": pd.Timestamp("2020-01-06"), "exit_day": pd.Timestamp("2020-01-10"),
         "value": 10.0, "R": 1.0},
        {"entry_day": pd.Timestamp("2020-01-06"), "exit_day": pd.Timestamp("2020-01-10"),
         "value": 9.0, "R": 1.0},
        {"entry_day": pd.Timestamp("2020-01-06"), "exit_day": pd.Timestamp("2020-01-10"),
         "value": 8.0, "R": 1.0},
        {"entry_day": pd.Timestamp("2020-01-06"), "exit_day": pd.Timestamp("2020-01-10"),
         "value": 7.0, "R": 1.0},
    ])
    b = s1e.cap3_greedy(t, months, max_pos=3)
    expect = (3 * (1.0 - s1e.COST_R)) * s1e.RISK * 100.0
    assert b["2020-01"] == pytest.approx(expect)


def test_screen_cond_fires_on_quiet_selloff() -> None:
    # Deterministic recipe: calm low-vol tail + gentle 6-day selloff. At the signal
    # day (penultimate) rev5<=-0.02, mom20<=-0.02, dist52>=-0.12, vol_z<=0.5 all hold.
    n = 340
    rng = np.random.default_rng(11)
    ret = rng.normal(0, 0.006, n)
    ret[-100:] = rng.normal(0, 0.002, 100)
    for j in range(6):
        ret[n - 1 - j] += -0.005
    close = (1 + ret).cumprod() * 100
    high = close * 1.004
    out = s1e.screen_cond(pd.Series(close), pd.Series(high))
    assert bool(out.iloc[-2]) is True
    assert bool(out.iloc[-3]) is False  # cascade only at the very end


def test_screen_cond_no_signal_on_flat_short_history() -> None:
    c = pd.Series(np.full(100, 100.0))
    out = s1e.screen_cond(c, pd.Series(np.full(100, 101.0)))
    assert bool(out.dropna().any()) is False
