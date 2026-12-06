"""Synthetic tests for the W3 risk-neutral-density fit
(PLAN-20261206 T-20261206-03; TRIALS W3 §1-§4) -- ``rn_density.py``.

Covers: deterministic front-expiry selection (>=45d, >=6 quoted strikes,
nearest), put-rule at K<=F / call-rule at K>F IV smile with flat-smile recovery,
Breeden-Litzenberger density (positive, normalized, trapezoid weights),
2-lognormal mixture with the RN martingale constraint (mu2 derived),
single-lognormal fallback for <fit_min_strikes, NaN-not-drop (empty/unmappable),
and byte determinism (no RNG -- same inputs, identical parameters).

No network, no GPU, no RNG.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.options_iv import black76_price
from nn_robot.data.rn_density import (
    FIT_MIN_STRIKES,
    MIN_STRIKES_DEFAULT,
    SurfaceResult,
    breeden_litzenberger_density,
    compute_surface,
    _mu2_of,
    mixture_pdf,
    quoted_strikes_per_expiry,
    select_front_expiry,
    single_lognormal,
)

F = 1000.0
SIGMA = 0.25
T = 0.20
R = 0.10
OBS = pd.Timestamp("2025-01-15")
EXPIRY = OBS + pd.Timedelta(days=round(T * 365.25))  # ~2025-07-27


def _expiry_day(year: int, month: int, day: int) -> str:
    return f"{year:04d}-{month:02d}-{day:02d}"


def synthetic_rows(
    *,
    n_strikes: int = 15,
    log_money_max: float = 0.35,
    sigma: float = SIGMA,
    t: float = T,
    expiry: str | None = None,
    r: float = R,
) -> pd.DataFrame:
    """Option rows for a flat Black-76 smile around ``F``: every strike carries
    its rule-side premium (put at K<=F, call at K>F) -- exactly what
    ``compute_surface`` consumes (OTM/ATM rule). Both types are emitted per
    strike; the rule side filters the other one."
    """
    x = np.linspace(-log_money_max, log_money_max, n_strikes)
    strikes = F * np.exp(x)
    lastdel = expiry if expiry is not None else EXPIRY.strftime("%Y-%m-%d")
    rows: list[dict] = []
    for k in strikes:
        for otype in ("C", "P"):
            pm = black76_price(F, float(k), sigma, t, r, otype)
            rows.append({
                "STRIKE": float(k),
                "OPTIONTYPE": otype,
                "LASTDELDATE": lastdel,
                "SETTLEPRICE": float(pm),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Front-expiry selection
# ---------------------------------------------------------------------------


def test_single_lognormal_satisfies_martingale():
    sigma = 0.20 * np.sqrt(0.30)  # sigma = ATM_IV*sqrt(T)
    mu, s = single_lognormal(0.20, 0.30)
    assert s == pytest.approx(sigma, abs=1e-12)
    assert mu == pytest.approx(-0.5 * sigma * sigma, abs=1e-12)
    # E[e^x] = exp(mu + sigma^2/2) == 1 by construction.
    assert math_exp(mu, s) == pytest.approx(1.0, abs=1e-9)


def math_exp(mu: float, sigma: float) -> float:
    return float(np.exp(mu + 0.5 * sigma * sigma))


def test_mu2_derived_martingale():
    w, mu1, s1, s2 = 0.4, -0.005, 0.08, 0.12
    mu2 = _mu2_of(w, mu1, s1, s2)
    assert mu2 is not None
    lhs = w * np.exp(mu1 + 0.5 * s1 ** 2) + (1 - w) * np.exp(mu2 + 0.5 * s2 ** 2)
    assert lhs == pytest.approx(1.0, abs=1e-9)


def test_mu2_infeasible_returns_none():
    # w=0.98 with a big first-component drift can drive (1 - w*e^{...}) < 0.
    assert _mu2_of(0.98, 0.5, 0.8, 0.05) is None


def test_quoted_strikes_per_expiry_groups_by_expiry():
    r1 = synthetic_rows(expiry="2025-07-27")
    r2 = synthetic_rows(expiry="2025-10-24")
    df = pd.concat([r1, r2], ignore_index=True)
    per = quoted_strikes_per_expiry(df)
    assert set(per) == {np.datetime64("2025-07-27", "ns"),
                        np.datetime64("2025-10-24", "ns")}
    assert len(per[np.datetime64("2025-07-27", "ns")]) == 15


def test_select_front_expiry_nearest_eligible():
    # 3 expiries: too-soon (<45d), eligible (>=45d), far.
    today = pd.Timestamp("2025-01-15")
    rows = pd.concat([
        synthetic_rows(expiry=_expiry_day(2025, 2, 21)),   # 37d -> skipped
        synthetic_rows(expiry=_expiry_day(2025, 3, 21)),   # 65d -> nearest eligible
        synthetic_rows(expiry=_expiry_day(2025, 6, 19)),   # 155d
    ], ignore_index=True)
    sel = select_front_expiry(rows, today)
    assert sel is not None
    ld, te = sel
    assert pd.Timestamp(ld) == pd.Timestamp("2025-03-21")
    assert 60 / 365.25 < te < 70 / 365.25


def test_select_front_expiry_none_below_min_strikes():
    rows = synthetic_rows(n_strikes=3, expiry="2025-03-21")
    assert select_front_expiry(rows, OBS, min_strikes=MIN_STRIKES_DEFAULT) is None
    # but with the threshold lowered the same rows qualify (fallback path test).
    sel = select_front_expiry(rows, OBS, min_strikes=2)
    assert sel is not None


# ---------------------------------------------------------------------------
# Surface fit
# ---------------------------------------------------------------------------


def test_compute_surface_flat_smile_recovers_atm_and_fits():
    rows = synthetic_rows()
    surf = compute_surface(rows, F, OBS, r=R)
    assert isinstance(surf, SurfaceResult)
    assert surf.ok and surf.fitted
    assert surf.mode in ("mixture", "single_lognormal")
    assert surf.atm_iv == pytest.approx(SIGMA, abs=0.02)
    assert surf.T_exp == pytest.approx(T, abs=0.01)
    assert surf.n_strikes >= 2
    assert 0.0 < surf.w < 1.0
    assert np.isfinite(surf.mu1) and np.isfinite(surf.s1) and surf.s1 > 0
    if surf.mode == "mixture":
        assert np.isfinite(surf.mu2) and np.isfinite(surf.s2) and surf.s2 > 0
    # RN martingale of the fitted mixture (TRIALS §4) holds to tolerance.
    lhs = (surf.w * np.exp(surf.mu1 + 0.5 * surf.s1 ** 2)
           + (1 - surf.w) * np.exp(surf.mu2 + 0.5 * surf.s2 ** 2))
    assert lhs == pytest.approx(1.0, abs=1e-3)


def test_compute_surface_single_lognormal_fallback_few_strikes():
    # 3 eligible strikes but < FIT_MIN_STRIKES -> deterministic single-lognormal
    # fallback with sigma = ATM_IV*sqrt(T) (TRIALS §4).
    rows = synthetic_rows(n_strikes=3)
    surf = compute_surface(rows, F, OBS, r=R, min_strikes=2)
    assert surf.ok and surf.fitted
    assert surf.mode == "single_lognormal"
    assert surf.w == pytest.approx(1.0, abs=1e-12)
    assert surf.s1 == pytest.approx(SIGMA * np.sqrt(T), abs=0.02)
    assert surf.mu1 == pytest.approx(-0.5 * surf.s1 ** 2, abs=1e-9)
    assert surf.mu2 is None and surf.s2 is None


def test_compute_surface_empty_rows_is_none():
    surf = compute_surface(pd.DataFrame(columns=["STRIKE", "OPTIONTYPE"]), F, OBS)
    assert not surf.ok
    assert surf.mode == "none"


def test_compute_surface_bad_f_is_none():
    rows = synthetic_rows()
    assert not compute_surface(rows, np.nan, OBS).ok
    assert not compute_surface(rows, -1.0, OBS).ok


def test_compute_surface_deterministic():
    rows = synthetic_rows()
    a = compute_surface(rows, F, OBS, r=R)
    b = compute_surface(rows, F, OBS, r=R)
    for k in ("mode", "w", "mu1", "s1", "mu2", "s2", "T_exp",
              "n_strikes", "atm_iv", "F"):
        assert a.as_record()[k] == b.as_record()[k] or (
            a.as_record()[k] is None and b.as_record()[k] is None)


# ---------------------------------------------------------------------------
# Breeden-Litzenberger density (pure helper)
# ---------------------------------------------------------------------------


def test_breeden_litzenberger_positive_normalized():
    strikes = np.array([900.0, 920.0, 940.0, 960.0, 980.0, 1000.0, 1020.0,
                        1040.0, 1060.0, 1080.0, 1100.0])
    # Convex call curve -> second derivative > 0 -> valid density.
    calls = (strikes - 950.0) ** 2 + 5.0
    x, p, wts = breeden_litzenberger_density(strikes, calls)
    assert len(x) == len(strikes) - 2
    assert len(wts) == len(x)
    assert np.all(p >= 0)
    assert np.all(wts > 0)
    assert np.sum(p) == pytest.approx(1.0, abs=1e-9)


def test_breeden_litzenberger_empty_on_concave():
    strikes = np.array([900.0, 920.0, 940.0, 960.0, 980.0])
    calls = -(strikes - 950.0) ** 2 + 5000.0  # concave -> g clipped to 0
    x, p, wts = breeden_litzenberger_density(strikes, calls)
    assert len(x) == 0


# ---------------------------------------------------------------------------
# Mixture pdf / RN constraint sanity
# ---------------------------------------------------------------------------


def test_mixture_pdf_integrates_to_one():
    w, mu1, s1, mu2, s2 = 0.5, -0.008, 0.07, 0.004, 0.11
    grid = np.linspace(-1.0, 1.0, 20001)
    dx = grid[1] - grid[0]
    integral = float(np.trapezoid(mixture_pdf(grid, w, mu1, s1, mu2, s2), grid))
    assert integral == pytest.approx(1.0, abs=1e-3)


def test_mixture_pdf_positive_and_shape():
    grid = np.linspace(-0.5, 0.5, 101)
    vals = mixture_pdf(grid, 0.5, -0.01, 0.05, 0.01, 0.05)
    assert np.all(vals > 0)
    assert float(np.max(vals)) > 1.0  # concentrated near x=0


# ---------------------------------------------------------------------------
# Implied-vol round trip (Black-76 source of the OTM/ATM rule)
# ---------------------------------------------------------------------------


def test_implied_vol_round_trip():
    from nn_robot.data.options_iv import implied_vol
    for k, otype in ((F * 0.95, "P"), (F * 1.05, "C")):
        pm = black76_price(F, k, SIGMA, T, R, otype)
        iv = implied_vol(pm, F, k, T, R, otype)
        assert iv == pytest.approx(SIGMA, abs=1e-6)
