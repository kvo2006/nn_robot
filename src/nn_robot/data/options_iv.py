"""Black-76 option valuation and implied-vol inversion for the O_* block
(PLAN-20261204 step 2, ADR-0023, docs/architecture/options-o-block.md §4).

Standard Black-76 on the FORWARD ``F`` with a constant discount rate ``r``
(config default 0.10, documented approximation -- at H<=30 the IV sensitivity
to ``r`` is small, see the EXP):

    d1 = (ln(F/K) + 0.5*sigma^2*T) / (sigma*sqrt(T))
    d2 = d1 - sigma*sqrt(T)
    call = exp(-r*T) * (F*Phi(d1) - K*Phi(d2))
    put  = exp(-r*T) * (K*Phi(-d2) - F*Phi(-d1))

``T`` is calendar time to expiry in years (spec §3: (LASTTRADEDATE - D)/365.25).
``implied_vol`` inverts the observed SETTLEPRICE premium with a bounded,
deterministic bisection -- no randomness, NaN on no-arbitrage violation /
non-positive premium / degenerate inputs.

Pure module: numpy-only, deterministic, import-safe.
"""
from __future__ import annotations

import math

import numpy as np

R_DEFAULT = 0.10
IV_MIN = 1e-4
IV_MAX = 10.0
IV_TOL = 1e-10
IV_ITERS = 120


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black76_price(f: float, k: float, sigma: float, t: float, r: float,
                  option_type: str) -> float | None:
    """Black-76 price of a European option on forward ``f``. NaN on degenerate
    inputs (t<=0, sigma<0, F/K<=0)."""
    if (not np.isfinite(f) or not np.isfinite(k) or not np.isfinite(sigma)
            or not np.isfinite(t) or not np.isfinite(r)
            or f <= 0 or k <= 0 or t <= 0 or sigma <= 0):
        return math.nan
    d1 = (math.log(f / k) + 0.5 * sigma * sigma * t) / (sigma * math.sqrt(t))
    d2 = d1 - sigma * math.sqrt(t)
    disc = math.exp(-r * t)
    if option_type in ("C", "c", "CALL", "call"):
        return disc * (f * _norm_cdf(d1) - k * _norm_cdf(d2))
    if option_type in ("P", "p", "PUT", "put"):
        return disc * (k * _norm_cdf(-d2) - f * _norm_cdf(-d1))
    return math.nan


def implied_vol(premium: float, f: float, k: float, t: float, r: float,
                option_type: str) -> float:
    """Bisection inversion of :func:`black76_price` to match ``premium``.

    Deterministic (fixed bounds/tolerance/iterations). Returns NaN when the
    premium lies outside the no-arbitrage range (price <= intrinsic value for
    in-the-money, price <= 0, or time <= 0) -- inverted-variance failure does
    NOT reduce the O_* amount (NaN-not-drop, spec §4).
    """
    if not (np.isfinite(premium) and np.isfinite(f) and np.isfinite(k)
            and np.isfinite(t) and np.isfinite(r)):
        return math.nan
    if premium <= 0.0 or t <= 0.0 or f <= 0.0 or k <= 0.0:
        return math.nan
    # Zero-volatility floor: e^{-r*T} * max(F-K, 0) for calls under Black-76 on
    # the forward; the discount multiplies both legs, so this is NOT
    # F*e^{-rT}-K (which would reject invertible deep-ITM series at r>0).
    disc = math.exp(-r * t)
    floor = disc * max(0.0, (f - k) if option_type in ("C", "c") else (k - f))
    if premium < floor:
        return math.nan
    lo, hi = IV_MIN, IV_MAX
    p_lo = black76_price(f, k, lo, t, r, option_type)
    if not np.isfinite(p_lo) or p_lo > premium:
        return math.nan
    p_hi = black76_price(f, k, hi, t, r, option_type)
    if not np.isfinite(p_hi) or p_hi < premium:
        return math.nan
    for _ in range(IV_ITERS):
        mid = 0.5 * (lo + hi)
        p_mid = black76_price(f, k, mid, t, r, option_type)
        if p_mid > premium:
            hi = mid
        else:
            lo = mid
        if (hi - lo) < 2.0 * IV_TOL:
            break
    return 0.5 * (lo + hi)


def straddle_price(f: float, k: float, sigma: float, t: float, r: float) -> float:
    """ATM call+put combined price at a fixed IV (o_straddle_ratio numerator)."""
    c = black76_price(f, k, sigma, t, r, "C")
    p = black76_price(f, k, sigma, t, r, "P")
    if not (np.isfinite(c) and np.isfinite(p)):
        return math.nan
    return c + p


__all__ = [
    "R_DEFAULT", "IV_MIN", "IV_MAX", "IV_TOL", "IV_ITERS",
    "black76_price", "implied_vol", "straddle_price",
]
