"""Tests for src/nn_robot/data/intraday_confirm.py (PLAN-20261207 P0-b,
T-20261207-02).

Pure-math/synthetic only (no 1m-parquet IO in *.py tests): the real-pool
coverage/gate facts are asserted by the canonical CLI run and the A1/A2 wave
verification.  These unit tests lock the intraday-confirmation arithmetic:
per-window first-open/last-close over the ``begin < 16:05 UTC`` window,
forward-session lookup, honesty (rd>k) filtering and the gate bits.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.intraday_confirm import (
    DECISION_HHMM,
    DAY_NS,
    SIDE_LONG,
    SIDE_SHORT,
    chronological_fold_u,
    confirm_decisions,
    contract_calendar,
    decision_ns,
    geometric_null_summary,
    geometric_null_u,
    resolution_day,
    session_window_stats,
    u_prime_metrics,
)

D0 = np.datetime64("2024-01-02", "ns")


def _day(n: int) -> np.datetime64:
    return np.datetime64(int(D0) + n * DAY_NS, "ns")


def test_decision_ns() -> None:
    assert decision_ns("16:05") == ((16 * 60 + 5) * 60 * 10**9)
    assert decision_ns("00:00") == 0
    assert decision_ns("23:59") == (23 * 60 + 59) * 60 * 10**9
    with pytest.raises(ValueError):
        decision_ns("24:00")
    with pytest.raises(ValueError):
        decision_ns("16:60")
    with pytest.raises(ValueError):
        decision_ns("16")


def test_session_window_stats_cuts_after_decision() -> None:
    # day D0: bars at 09:00, 09:01, 16:04 and 16:06 (the 16:06 bar must be cut)
    # day D1: single bar at 10:00
    begin = pd.Series([
        pd.Timestamp("2024-01-02 09:00:00"),
        pd.Timestamp("2024-01-02 09:01:00"),
        pd.Timestamp("2024-01-02 16:04:00"),
        pd.Timestamp("2024-01-02 16:06:00"),
        pd.Timestamp("2024-01-03 10:00:00"),
    ]).dt.tz_localize("UTC")
    o = [100.0, 101.0, 103.0, 999.0, 200.0]
    c = [101.0, 102.0, 108.0, 999.0, 201.0]
    days, first, last, nb = session_window_stats(begin, o, c)
    # note: session_window_stats returns 3 arrays (days, first, last)
    assert len(days) == 2
    assert first[0] == 100.0 and last[0] == 108.0  # 16:06 bar excluded
    assert first[1] == 200.0 and last[1] == 201.0


def test_session_window_stats_missing_day_nan() -> None:
    begin = pd.Series([pd.Timestamp("2024-01-02 10:00")],
                      dtype="datetime64[ns]")
    o = [100.0]
    c = [101.0]
    days, first, last, _ = session_window_stats(begin, o, c)
    assert len(days) == 1
    assert first[0] == 100.0 and last[0] == 101.0


def test_session_window_stats_empty() -> None:
    days, first, last, nb = session_window_stats([], [], [])
    assert len(days) == 0 and len(first) == 0 and len(last) == 0


def test_contract_calendar_sorted_unique() -> None:
    pool = pd.DataFrame({
        "contract_id": ["A", "A", "A", "B", "B", "A"],
        "day": [_day(3), _day(1), _day(3), _day(2), _day(2), _day(5)],
    })
    cal = contract_calendar(pool)
    assert cal["A"].tolist() == [int(_day(1)), int(_day(3)), int(_day(5))]
    assert cal["B"].tolist() == [int(_day(2))]


def test_confirm_decisions_forward_k() -> None:
    cal = {"X": np.array([int(_day(i)) for i in range(6)], dtype=np.int64)}
    # session first-open / last-close: monotonic index so ret>0 for k>=1
    sd = {c: np.array([int(_day(i)) for i in range(6)], dtype="datetime64[ns]")
          for c in ("X",)}
    sf = {c: np.array([100.0 + i for i in range(6)]) for c in ("X",)}
    sl = {c: np.array([105.0 + i for i in range(6)]) for c in ("X",)}
    days = [_day(0), _day(1), _day(2), _day(3)]
    dec, ret, cov = confirm_decisions(sd, sf, sl, cal, ["X"] * 4, days, k=1)
    assert cov.tolist() == [True, True, True, True]
    assert dec.tolist() == [SIDE_LONG] * 4
    assert np.allclose(ret, [106.0 / 101.0 - 1, 107.0 / 102.0 - 1,
                             108.0 / 103.0 - 1, 109.0 / 104.0 - 1])
    # k=2 needs 2 future sessions: row on day 4 (pos=4 -> pos+2==6 >= 6) -> abort
    dec2, ret2, cov2 = confirm_decisions(sd, sf, sl, cal, ["X"], [_day(4)], k=2)
    assert cov2.tolist() == [False]
    assert dec2.tolist() == [0]


def test_confirm_decisions_abstain_ret_zero() -> None:
    cal = {"X": np.array([int(_day(i)) for i in range(4)], dtype=np.int64)}
    sd = {c: np.array([int(_day(i)) for i in range(4)], dtype="datetime64[ns]")
          for c in ("X",)}
    # day1 session: first==last -> ret 0 -> abstain but window present
    sf = {"X": np.array([100.0, 110.0, 120.0, 130.0])}
    sl = {"X": np.array([105.0, 110.0, 125.0, 135.0])}
    dec, ret, cov = confirm_decisions(sd, sf, sl, cal, ["X"], [_day(0)], k=1)
    assert cov.tolist() == [True]     # window present
    assert dec.tolist() == [0]        # ret==0 -> abstain
    assert np.isnan(ret[0])


def test_confirm_decisions_missing_session_day() -> None:
    cal = {"X": np.array([int(_day(i)) for i in range(4)], dtype=np.int64)}
    # session map missing day2 -> P_k unavailable -> abstain (no bars)
    sd = {"X": np.array([int(_day(0)), int(_day(1)), int(_day(3))],
                        dtype="datetime64[ns]")}
    sf = {"X": np.array([100.0, 110.0, 130.0])}
    sl = {"X": np.array([105.0, 115.0, 135.0])}
    dec, ret, cov = confirm_decisions(sd, sf, sl, cal, ["X"], [_day(0)], k=2)
    assert cov.tolist() == [False]
    assert dec.tolist() == [0]


def test_resolution_day() -> None:
    rd = resolution_day([1.0, 5.0, 30.0, np.nan],
                        [3.0, 2.0, 7.0, 8.0])
    assert rd.tolist() == [1, 2, 7, 31]  # non-finite -> H+1 sentinel


def test_confirm_decisions_long_short() -> None:
    cal = {"X": np.array([int(_day(i)) for i in range(6)], dtype=np.int64)}
    sd = {c: np.array([int(_day(i)) for i in range(6)], dtype="datetime64[ns]")
          for c in ("X",)}
    # k=1 reads session D+1: open sf[1]=101 > close sl[1]=99 -> ret<0 -> short
    sf = {"X": np.array([100.0 + i for i in range(6)])}
    sl = {"X": np.array([105.0, 99.0, 103.0, 104.0, 105.0, 106.0])}
    dec, ret, cov = confirm_decisions(sd, sf, sl, cal, ["X"], [_day(0)], k=1)
    assert cov.tolist() == [True]
    assert dec.tolist() == [SIDE_SHORT]


def _syn_pop(n_day: int = 6, rows_per_day: int = 4) -> pd.DataFrame:
    """Synthetic honest population (deterministic): per day rows 0..3 are
    long-wins with dec=long (correct), row 4 is a short-win with dec=short
    (correct). U' = 1.0, acc_naive = P(long) = 0.8, dL = 1/4. rd = 3 for all
    (resolution strictly after k=1)."""
    days, dec, dy, rd = [], [], [], []
    for d in range(n_day):
        for r in range(rows_per_day):
            days.append(_day(d))
            dec.append(SIDE_LONG)
            dy.append(1.0)
            rd.append(3)
        days.append(_day(d))
        dec.append(SIDE_SHORT)
        dy.append(-1.0)
        rd.append(3)
    return pd.DataFrame({"day": days, "dec": dec, "dy": dy, "rd": rd})


def test_u_prime_metrics_basic() -> None:
    df = _syn_pop()
    m = u_prime_metrics(
        day=df["day"], dec=df["dec"], dy=df["dy"], rd=df["rd"], k=1,
        train_dy=df["dy"])  # pinned long
    assert m["n_pop"] == len(df)
    assert m["u_prime"] == pytest.approx(1.0)
    assert m["pinned_side"] == SIDE_LONG
    assert m["acc_naive"] == pytest.approx(0.8)   # 4 longs + 1 short per day
    assert m["dL"] == pytest.approx((1.0 - 0.8) / 0.8)
    assert 0.0 < m["null_p"] <= 1.0
    assert m["wfcv"]["folds_n"] == 5
    assert m["pass"] is True


def test_u_prime_metrics_honesty_excludes_resolved() -> None:
    df = _syn_pop()
    # first half resolves inside the window -> out of the honest population
    df.loc[: len(df) // 2, "rd"] = 1
    m = u_prime_metrics(day=df["day"], dec=df["dec"], dy=df["dy"], rd=df["rd"],
                        k=1, train_dy=df["dy"])
    assert m["n_pop"] == int((df["rd"].to_numpy() > 1).sum())


def test_u_prime_metrics_abstain() -> None:
    df = _syn_pop()
    df.loc[3, "dec"] = 0  # abstained row -> outside population
    m = u_prime_metrics(day=df["day"], dec=df["dec"], dy=df["dy"], rd=df["rd"],
                        k=1, train_dy=df["dy"])
    assert m["n_pop"] == len(df) - 1


def test_chronological_fold_u() -> None:
    day = np.array([_day(i) for i in [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]])
    correct = np.array([True, True] * 7)
    fu, st = chronological_fold_u(day, correct, n_folds=5, floor=0.52)
    assert st["folds_n"] == 5
    assert st["n_pass"] == 5
    assert all(f >= 0.52 for f in fu)


def test_geometric_null_u_exact() -> None:
    # barriers 1.0/1.65; P(hit +tp before -sl from x) = (sl+x)/(sl+tp)
    a, b = 1.0, 1.65
    x = np.array([0.0, 0.5, -0.5, np.nan])
    dec = np.array([SIDE_LONG, SIDE_LONG, SIDE_SHORT, SIDE_LONG])
    p = geometric_null_u(dec, x, sl_distance=a, tp_distance=b)
    assert p[0] == pytest.approx(a / (a + b))          # (1.0)/(2.65)
    assert p[1] == pytest.approx((a + 0.5) / (a + b))
    assert p[2] == pytest.approx(1.0 - (a - 0.5) / (a + b))  # short flips
    assert np.isnan(p[3])                               # NaN x -> NaN
    # abstain -> NaN
    p2 = geometric_null_u(np.array([0]), np.array([0.1]))
    assert np.isnan(p2[0])
    # monotonicity: larger |x| toward a barrier -> higher P(that side wins)
    up = geometric_null_u(np.array([SIDE_LONG, SIDE_LONG]),
                          np.array([0.1, 0.8]))
    assert up[1] > up[0]
    down = geometric_null_u(np.array([SIDE_SHORT, SIDE_SHORT]),
                            np.array([0.1, 0.8]))
    assert down[0] > down[1]  # moving toward +tp lowers the short-side odds


def test_geometric_null_summary_observed_matched() -> None:
    # A synthetic honest population where observed U' is EXACTLY the geometric
    # null (zero-information): correctness per row == P(win | geometry).
    rng = np.random.default_rng(3)
    n = 200
    day = np.array([_day(i % 10) for i in range(n)])
    # draw x from (-1, 1.65), assign dec so a row is correct w.p. P(win|x)
    x = rng.uniform(-0.9, 1.5, size=n)
    dec = np.where(rng.random(n) < 0.5, SIDE_LONG, SIDE_SHORT)
    p = geometric_null_u(dec, x)
    correct = rng.random(n) < p                      # bernoulli(p_i)
    s = geometric_null_summary(day, dec, x, correct)
    assert s["n"] == n
    # obs is within a couple se of the constructed u0
    assert abs(s["obs"] - s["u0"]) < 3.0 * max(s["se"], 1e-9)
    # z stays small (|z| < 3) since obs was drawn from the geometric null
    assert abs(s["z"]) < 3.0
    assert s["ci_lb"] <= s["ci_ub"]


def test_geometric_null_summary_clearly_below_null() -> None:
    # A population where observed U' is far ABOVE every geometric P(win) -> the
    # excess must be strongly positive and its CI must exclude zero.
    n = 400
    day = np.array([_day(i % 20) for i in range(n)])
    x = np.linspace(-0.5, 1.0, n)
    # dec = long everywhere; P(win|geometry) = (1+x)/2.65 <= (2)/2.65 ~= 0.755
    dec = np.full(n, SIDE_LONG, dtype=np.int64)
    # make the winner ALWAYS long (correct == True for every row)
    correct = np.ones(n, dtype=bool)
    s = geometric_null_summary(day, dec, x, correct)
    assert s["obs"] == 1.0
    assert s["u0"] < 0.76
    assert s["excess"] > 0.2
    assert s["ci_lb"] > 0.0            # residual CI excludes zero
    assert s["contains_zero"] is False
