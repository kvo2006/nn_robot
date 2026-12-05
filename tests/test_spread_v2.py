"""Tests for ``nn_robot.data.spread_v2`` -- W2 (T-20261205-12) SP/v1
front/next spread labels: pair isolation (no-lookahead), barrier geometry,
expiry-forced close, two-leg costs mirror/monotonicity, determinism.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.labels_v2 import LabelsV2Config
from nn_robot.data.spread_v2 import (
    ATR_MIN,
    attach_two_leg_costs,
    build_family_spread_inputs,
    label_family_spread,
)


def cfg(**kw) -> LabelsV2Config:
    data = dict(
        k_sl=1.0, k_tp=1.65, h_trading_days=30, atr_period=14,
        entry_slippage_bps=0.0, gap_slippage_bps=10.0, roll_days_before_expiry=5,
        window_utc_min=["15:45", "16:05"], split_fractions=[0.70, 0.15, 0.15],
        purge_horizon="H", embargo_days=5,
    )
    data.update(kw)
    return LabelsV2Config.model_validate(data)


def fdays(n: int, start: str = "2026-01-01") -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.bdate_range(start, periods=n))


def frame(days: pd.DatetimeIndex, closes: np.ndarray, oi: np.ndarray,
          secid: str) -> pd.DataFrame:
    """Daily bars with OPEN==CLOSE (no gap) over ``days``; NaN/absent days are
    simply omitted (the contract does not trade then)."""
    rows = []
    for t, d in enumerate(days):
        c = float(closes[t])
        if not np.isfinite(c) or c <= 0:
            continue
        rows.append({"TRADEDATE": d, "OPEN": c, "HIGH": c, "LOW": c,
                     "CLOSE": c, "OPENPOSITION": float(oi[t])})
    return pd.DataFrame(rows, columns=[
        "TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE", "OPENPOSITION"])


def _trend(n: int, amp: float) -> np.ndarray:
    g = np.empty(n)
    for t in range(n):
        g[t] = amp * t / n
    return g


# ---------------------------------------------------------------------------
# 1) Pair isolation: a third (never ranked) contract cannot contaminate the
#    (front, next) pair's spread/ATR, and the label follows the actual SECIDs
#    of the pair fixed at the decision day (the core no-lookahead design).
# ---------------------------------------------------------------------------

def test_pair_isolation_no_lookahead() -> None:
    days = fdays(60)
    n = len(days)
    g = _trend(n, 0.02)
    # A = front (largest OI), B = next. C is a poison contract with OI so small
    # it is never ranked 0/1, but with violent prices that WOULD corrupt any
    # global per-day spread array if the pair identity were not fixed.
    a_close = 100.0 * (1.0 + g)
    b_close = 101.0 * (1.0 + 0.5 * g)
    c_close = 200.0 * (1.0 + 10.0 * g)
    frames_without = {"A": frame(days, a_close, np.full(n, 100.0), "A"),
                      "B": frame(days, b_close, np.full(n, 50.0), "B")}
    frames_with = dict(frames_without)
    frames_with["C"] = frame(days, c_close, np.full(n, 1.0), "C")

    out_no = build_family_spread_inputs(frames_without, days=days, atr_period=5)
    out_yes = build_family_spread_inputs(frames_with, days=days, atr_period=5)
    key = out_no.pair_of(10)
    assert key is not None
    assert key == (0, 1)  # A, B
    np.testing.assert_array_equal(out_no.pair_spread[key], out_yes.pair_spread[key])
    np.testing.assert_array_equal(out_no.pair_atr[key], out_yes.pair_atr[key])

    lab_no = label_family_spread(out_no, cfg(h_trading_days=10, atr_period=5),
                                 side=1, asset="Si")
    lab_yes = label_family_spread(out_yes, cfg(h_trading_days=10, atr_period=5),
                                  side=1, asset="Si")
    assert lab_no.equals(lab_yes)
    assert len(lab_yes) > 0
    assert set(lab_yes["front_secid"]) == {"A"}
    assert set(lab_yes["next_secid"]) == {"B"}


def test_pair_switch_follows_actual_secids() -> None:
    days = fdays(50)
    n = len(days)
    # A front the whole time; B is next while it has OI (days 0..29), then its
    # OI drops to 0 and C (liquid from day 20) becomes next -- the label must
    # reference (A,B) before the switch and (A,C) after.
    a_close = 100.0 * (1.0 + _trend(n, 0.01))
    b_close = 101.0 * (1.0 + 0.5 * _trend(n, 0.01))  # different drift -> (A,B) spread is volatile
    c_close = 102.0 * (1.0 + _trend(n, 0.005))
    oi_b = np.where(np.arange(n) <= 29, 80.0, 0.0)
    oi_c = np.where(np.arange(n) >= 20, 70.0, 0.0)
    frames = {
        "A": frame(days, a_close, np.full(n, 100.0), "A"),
        "B": frame(days, b_close, oi_b, "B"),
        "C": frame(days, c_close, oi_c, "C"),
    }
    out = build_family_spread_inputs(frames, days=days, atr_period=3)
    lab = label_family_spread(out, cfg(h_trading_days=10, atr_period=3),
                              side=1, asset="Si")
    assert len(lab) > 0
    ab = lab[lab["next_secid"] == "B"]
    ac = lab[lab["next_secid"] == "C"]
    assert len(ab) > 0 and len(ac) > 0
    # B can only be the paired next on decision days 0..29 (OI_B > OI_C there).
    assert ab["day"].max() <= pd.Timestamp(days[29]).normalize()
    assert ac["day"].min() > pd.Timestamp(days[29]).normalize()
    # Every (A,B) decision day must precede every (A,C) decision day.
    assert ac["day"].min() > ab["day"].max()
    assert (ab["front_secid"] == "A").all()
    assert (ac["front_secid"] == "A").all()


# ---------------------------------------------------------------------------
# 2) Barrier geometry: monotone-widening spread -> every long window hits TP
#    at exactly +k_tp/k_sl R; the short mirror hits SL at exactly -1.0 R.
# ---------------------------------------------------------------------------

def test_monotone_widening_spread_tp_and_short_sl() -> None:
    days = fdays(80)
    n = len(days)
    h = 30
    g = _trend(n, 0.03)
    frames = {
        "A": frame(days, 100.0 * (1.0 + g), np.full(n, 100.0), "A"),
        "B": frame(days, np.full(n, 101.0), np.full(n, 50.0), "B"),
    }
    out = build_family_spread_inputs(frames, days=days, atr_period=3)
    conf = cfg(h_trading_days=h, atr_period=3)
    long_ = label_family_spread(out, conf, side=1, asset="Si")
    short = label_family_spread(out, conf, side=-1, asset="Si")
    assert len(long_) > 0 and len(short) > 0
    # Tail decisions (day index > n-h-1) have truncated windows: the spread may
    # not reach a barrier before the data ends, so they can be 'time'/y=0.
    # Assert the full-window interior only.
    cutoff = pd.Timestamp(days[n - h - 1]).normalize()
    li = long_[long_["day"] <= cutoff]
    si = short[short["day"] <= cutoff]
    assert len(li) > 0 and len(si) > 0
    assert (li["y"] == 1).all()
    assert (li["barrier"] == "tp").all()
    np.testing.assert_allclose(li["r_multiple"], 1.65, rtol=0, atol=1e-9)
    assert (si["y"] == 0).all()
    assert (si["barrier"] == "sl").all()
    np.testing.assert_allclose(si["r_multiple"], -1.0, rtol=0, atol=1e-9)
    # long/short are exact mirrors of each other row-for-row (side swap)
    assert len(long_) == len(short)
    assert (long_["t1_days"] == short["t1_days"]).all()


# ---------------------------------------------------------------------------
# 3) Expiry-forced close: a leg disappearing inside the window forces a close
#    at the last observable spread with barrier 'expiry', y=0.
# ---------------------------------------------------------------------------

def test_expiry_forced_close() -> None:
    days = fdays(50)
    n = len(days)
    # A and B both drift (so ATR > ATR_MIN); B trades only through day 30
    # (its dataframe ends there) -> a window crossing day 30 is forced closed.
    a_close = 100.0 * (1.0 + _trend(n, 0.01))
    b_close = np.where(np.arange(n) <= 30,
                       101.0 * (1.0 + 0.5 * _trend(n, 0.01)), np.nan)
    oi_b = np.where(np.arange(n) <= 30, 50.0, np.nan)
    frames = {
        "A": frame(days, a_close, np.full(n, 100.0), "A"),
        "B": frame(days, b_close, oi_b, "B"),
    }
    out = build_family_spread_inputs(frames, days=days, atr_period=3)
    sp_ab = out.pair_spread[out.pair_of(5)]
    lab = label_family_spread(out, cfg(h_trading_days=30, atr_period=3),
                              side=1, asset="Si")
    exp = lab[lab["barrier"] == "expiry"]
    assert len(exp) > 0
    # Every forced close: y=0, marked-to the LAST observable spread of the pair
    # (day 30 -- B's final bar), never a TP/SL fill.
    assert (exp["y"] == 0).all()
    np.testing.assert_allclose(
        exp["fill_spread"].to_numpy(float), float(sp_ab[30]), rtol=0, atol=1e-12)
    # The last feasible decision day (B still has an entry open on D+1 = day 30)
    # must be an expiry one: its 1-day window hits the missing leg exactly.
    tail_row = exp[exp["day"] == pd.Timestamp(days[29]).normalize()]
    assert len(tail_row) == 1
    tail_row = tail_row.iloc[0]
    assert tail_row["y"] == 0
    assert tail_row["t1_days"] == 30 - 29  # forced close on the last bar
    assert tail_row["fill_spread"] == pytest.approx(float(sp_ab[30]))


# ---------------------------------------------------------------------------
# 4) Two-leg costs: exact mirror formula, monotonicity, cost_ok gate, and a
#    hard error on the notional basis (ADR-0018 margin basis only).
# ---------------------------------------------------------------------------

def _cost_labels() -> pd.DataFrame:
    return pd.DataFrame({
        "entry_front": [100.0], "entry_next": [101.0],
        "atr_spread": [0.02], "k_sl": [1.0],
    })


def test_two_leg_costs_mirror_formula() -> None:
    out = attach_two_leg_costs(
        _cost_labels(), mpp=1000.0, fee=1.0, go_ratio=0.08,
        tier_pct=0.0004, slip_bps=12.0, max_cost_r=0.10)
    r = out.iloc[0]
    # manual mirror (no GO netting): two legs, each with its own notional/base
    nf, nn_ = r["entry_front"] * 1000.0, r["entry_next"] * 1000.0
    slf, sln = 1.0 * 0.02 * nf, 1.0 * 0.02 * nn_
    cash_f = 2.0 * (nf * 0.08 * 0.0004 + 1.0)
    cash_n = 2.0 * (nn_ * 0.08 * 0.0004 + 1.0)
    slip_f, slip_n = nf * 12.0 / 1e4, nn_ * 12.0 / 1e4
    c_r = (cash_f + cash_n + slip_f + slip_n) / (slf + sln)
    c_cash = (cash_f + cash_n) / (slf + sln)
    assert r["c_R"] == pytest.approx(c_r)
    assert r["c_R_cash"] == pytest.approx(c_cash)
    assert r["cost_ok"] == bool(c_r <= 0.10)
    assert r["c_R"] > 0 and r["c_R_cash"] > 0 and r["c_R_cash"] < r["c_R"]


def test_two_leg_costs_monotonic_and_gate() -> None:
    base = _cost_labels()
    lo = attach_two_leg_costs(base, mpp=1000.0, fee=1.0, go_ratio=0.08,
                              tier_pct=0.0004, slip_bps=2.0, max_cost_r=0.10)
    hi = attach_two_leg_costs(base, mpp=1000.0, fee=1.0, go_ratio=0.08,
                              tier_pct=0.0004, slip_bps=50.0, max_cost_r=0.10)
    assert float(hi["c_R"].iloc[0]) > float(lo["c_R"].iloc[0])
    # wider stop (larger ATR) strictly lowers c_R (cost-per-risk dilution)
    wide = attach_two_leg_costs(base.assign(atr_spread=[0.05]),
                                mpp=1000.0, fee=1.0, go_ratio=0.08,
                                tier_pct=0.0004, slip_bps=2.0, max_cost_r=0.10)
    assert float(wide["c_R"].iloc[0]) < float(lo["c_R"].iloc[0])
    # tiny stop -> c_R beyond the gate -> cost_ok False
    tiny = attach_two_leg_costs(base.assign(atr_spread=[1e-4]),
                                mpp=1000.0, fee=1.0, go_ratio=0.08,
                                tier_pct=0.0004, slip_bps=2.0, max_cost_r=0.10)
    assert not bool(tiny["cost_ok"].iloc[0])
    assert bool(lo["cost_ok"].iloc[0])


def test_two_leg_costs_rejects_notional_basis() -> None:
    with pytest.raises(ValueError):
        attach_two_leg_costs(_cost_labels(), mpp=1000.0, fee=1.0, go_ratio=0.08,
                             tier_pct=0.0004, slip_bps=2.0, max_cost_r=0.10,
                             commission_basis="notional")


# ---------------------------------------------------------------------------
# 5) Determinism & guards
# ---------------------------------------------------------------------------

def test_label_determinism_and_side_guard() -> None:
    days = fdays(40)
    n = len(days)
    frames = {
        "A": frame(days, 100.0 * (1.0 + _trend(n, 0.02)), np.full(n, 100.0), "A"),
        "B": frame(days, 101.0 * (1.0 + _trend(n, 0.01)), np.full(n, 50.0), "B"),
    }
    out = build_family_spread_inputs(frames, days=days, atr_period=5)
    one = label_family_spread(out, cfg(h_trading_days=10, atr_period=5), side=1,
                              asset="Si")
    two = label_family_spread(out, cfg(h_trading_days=10, atr_period=5), side=1,
                              asset="Si")
    assert one.equals(two)
    with pytest.raises(ValueError):
        label_family_spread(out, cfg(h_trading_days=10), side=0, asset="Si")


def test_atr_min_filters_zero_vol_pairs() -> None:
    # a perfectly constant spread gives a ~1e-17 ATR -> below ATR_MIN -> no
    # tradeable rows, instead of degenerate barriers collapsed onto entry
    days = fdays(30)
    n = len(days)
    frames = {
        "A": frame(days, np.full(n, 100.0), np.full(n, 100.0), "A"),
        "B": frame(days, np.full(n, 101.0), np.full(n, 50.0), "B"),
    }
    out = build_family_spread_inputs(frames, days=days, atr_period=3)
    lab = label_family_spread(out, cfg(h_trading_days=10, atr_period=3),
                              side=1, asset="Si")
    assert len(lab) == 0
    assert ATR_MIN > 0.0
