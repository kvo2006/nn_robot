"""Golden + property tests for the Black-76 module (PLAN-20261204 step 2).

The golden numbers below were computed once from the module's own formula (which
is the standard Black-76 closed form on the forward with a constant discount
rate, using ``math.erf``) and are fixed here as regression anchors; the
round-trip and put-call-parity properties are the independent check that the
formula and the bisection inversion are correct (a sign/direction error would
break parity, monotonicity or the round-trip).
"""
from __future__ import annotations

import math

import pytest

from nn_robot.data.options_iv import (
    IV_MAX,
    IV_MIN,
    black76_price,
    implied_vol,
    straddle_price,
)

CALL_ATM = 3.8893029936346095   # F=K=100, sig=0.2, T=0.25, r=0.10
CALL_OTM = 4.868486376978612    # F=100, K=105, sig=0.25, T=0.5, r=0.05
PUT_OTM = 9.745035937120274     # F=100, K=105, sig=0.25, T=0.5, r=0.05
CALL_ITM = 16.520728314197022   # F=120, K=110, sig=0.3, T=0.75, r=0.08
PUT_ITM = 7.103082978354528     # F=120, K=110, sig=0.3, T=0.75, r=0.08


def test_black76_golden_anchors():
    assert black76_price(100, 100, 0.2, 0.25, 0.10, "C") == pytest.approx(
        CALL_ATM, rel=1e-12)
    assert black76_price(100, 100, 0.2, 0.25, 0.10, "P") == pytest.approx(
        CALL_ATM, rel=1e-12)  # F=K => call == put
    assert black76_price(100, 105, 0.25, 0.5, 0.05, "C") == pytest.approx(
        CALL_OTM, rel=1e-12)
    assert black76_price(100, 105, 0.25, 0.5, 0.05, "P") == pytest.approx(
        PUT_OTM, rel=1e-12)
    assert black76_price(120, 110, 0.3, 0.75, 0.08, "C") == pytest.approx(
        CALL_ITM, rel=1e-12)
    assert black76_price(120, 110, 0.3, 0.75, 0.08, "P") == pytest.approx(
        PUT_ITM, rel=1e-12)


def test_put_call_parity():
    for f, k, sig, t, r in [(100, 90, 0.2, 0.5, 0.1), (120, 130, 0.3, 0.25, 0.05),
                            (50, 50, 0.4, 0.75, 0.15), (500, 480, 0.15, 1.0, 0.0)]:
        c = black76_price(f, k, sig, t, r, "C")
        p = black76_price(f, k, sig, t, r, "P")
        parity = p - c + math.exp(-r * t) * (f - k)
        assert parity == pytest.approx(0.0, abs=1e-9), (f, k, sig, t, r)


def test_price_monotone_in_sigma_and_expiry():
    # call price increases in sigma; put price increases in sigma.
    sigmas = [0.1, 0.25, 0.4, 0.6, 0.9]
    cs = [black76_price(100, 95, s, 0.5, 0.1, "C") for s in sigmas]
    ps = [black76_price(100, 95, s, 0.5, 0.1, "P") for s in sigmas]
    assert cs == sorted(cs)
    assert ps == sorted(ps)
    # OTM call: wider sigma strictly raises the price.
    assert black76_price(100, 130, 0.1, 0.5, 0.1, "C") < black76_price(
        100, 130, 0.6, 0.5, 0.1, "C")


def test_price_bounds():
    for f, k, sig, t, r in [(100, 90, 0.2, 0.5, 0.1), (80, 100, 0.5, 0.3, 0.05)]:
        for typ in ("C", "P"):
            v = black76_price(f, k, sig, t, r, typ)
            assert 0.0 <= v <= f, (f, k, sig, t, r, typ, v)


def test_price_nan_degenerate():
    assert math.isnan(black76_price(100, 100, 0.0, 0.5, 0.10, "C"))
    assert math.isnan(black76_price(100, 100, -0.1, 0.5, 0.10, "C"))
    assert math.isnan(black76_price(100, 100, 0.2, 0.0, 0.10, "C"))
    assert math.isnan(black76_price(0, 100, 0.2, 0.5, 0.10, "C"))
    assert math.isnan(black76_price(100, 0, 0.2, 0.5, 0.10, "C"))
    assert math.isnan(black76_price(100, 100, 0.2, 0.5, 0.10, "Q"))  # bad type
    assert math.isnan(black76_price(float("inf"), 100, 0.2, 0.5, 0.10, "C"))


def test_implied_vol_round_trip():
    # round-trip for ATM/OTM/ITM and both types, several sigma/T combos.
    for f, k, typ in [(100, 100, "C"), (100, 105, "C"), (100, 95, "C"),
                      (100, 105, "P"), (100, 95, "P"), (120, 110, "C")]:
        for sig in (0.05, 0.2, 0.45):
            t, r = 0.33, 0.06
            prem = black76_price(f, k, sig, t, r, typ)
            iv = implied_vol(prem, f, k, t, r, typ)
            assert iv == pytest.approx(sig, rel=1e-6, abs=1e-6), (f, k, typ, sig)


def test_implied_vol_no_arbitrage_nan():
    # deep-ITM premium below intrinsic -> not invertible -> NaN (not a crash).
    assert math.isnan(implied_vol(1.0, 100, 90, 0.5, 0.10, "C"))
    assert math.isnan(implied_vol(1.0, 100, 110, 0.5, 0.10, "P"))
    assert math.isnan(implied_vol(-1.0, 100, 100, 0.5, 0.10, "C"))
    assert math.isnan(implied_vol(5.0, 100, 100, 0.0, 0.10, "C"))
    assert math.isnan(implied_vol(5.0, 100, 0, 0.5, 0.10, "C"))
    assert math.isnan(implied_vol(5.0, 100, 100, 0.5, 0.10, "Q"))
    assert math.isnan(implied_vol(float("nan"), 100, 100, 0.5, 0.10, "C"))


def test_implied_vol_bounded_and_monotone():
    low = implied_vol(black76_price(100, 100, 0.15, 0.5, 0.1, "C"),
                      100, 100, 0.5, 0.1, "C")
    high = implied_vol(black76_price(100, 100, 0.55, 0.5, 0.1, "C"),
                       100, 100, 0.5, 0.1, "C")
    assert IV_MIN <= low < high <= IV_MAX
    # higher premium -> higher IV (monotone inversion)
    assert implied_vol(2.0, 100, 100, 0.5, 0.1, "C") < implied_vol(
        8.0, 100, 100, 0.5, 0.1, "C")


def test_straddle_price():
    assert straddle_price(100, 100, 0.2, 0.25, 0.10) == pytest.approx(
        7.778605987269219, rel=1e-12)
    assert math.isnan(straddle_price(100, 100, 0.0, 0.25, 0.10))
