"""Risk-neutral density (RND) extraction from the ISS options surface -- W3
``q_rn`` (PLAN-20261206 T-20261206-03, method pre-registered in
``docs/experiments/TRIALS.md``).

Pipeline (pure, deterministic; numpy/scipy only -- no network, no RNG, no GPU):

1. ``select_front_expiry`` -- per (asset, obs-day ``D``) pick the nearest expiry
   ``E`` with calendar ``T_exp=(LASTDELDATE-D)/365.25 >= 45/365.25`` and ``>= 6``
   strikes with a quoted premium on the as-of options day (rows with
   ``TRADEDATE < D``; the caller passes exactly that day's rows).
2. ``compute_surface`` -- given the chosen expiry's rows, ``F`` (front-futures
   settle, PIT <= D-1) and ``r=0.10``:

   - IV smile: put-IV at ``K<=F``, call-IV at ``K>F`` (OTM/ATM rule) via
     ``options_iv.implied_vol`` (Black-76 on the forward); strikes with
     non-finite / no-arbitrage-violating premiums are dropped;
   - ATM band ``|ln(K/F)| <= 3*sigma_atm*sqrt(T_exp)``;
   - call-price curve: ``C=P + e^{-rT}(F-K)`` (put-call parity) for ``K<=F``,
     raw mean call premium for ``K>F``;
   - Breeden--Litzenberger density ``g ~= d^2C/dK^2`` (irregular-grid central
     difference on the strike grid), clip >= 0, normalize to a probability
     vector ``p`` over the interior strikes;
   - calibrate a 2-lognormal mixture in log-moneyness ``x = ln(K/F)``,
     ``w*N(mu1,s1^2) + (1-w)*N(mu2,s2^2)``, with the risk-neutral martingale
     constraint ``w*e^(mu1+s1^2/2) + (1-w)*e^(mu2+s2^2/2) = 1`` (mu2 is a
     derived parameter), by deterministic weighted least squares
     (fixed init / bounds / max_nfev, ``scipy.optimize.least_squares``).

Fallback (deterministic): a single ATM lognormal with ``sigma=ATM_IV*sqrt(T)``
when fewer than 2 finite strikes, not enough strikes for a 2-component fit, or
the LSQ returns an infeasible/non-finite solution. ``SurfaceResult.mode``
records ``mixture`` / ``single_lognormal`` / ``none``; ``none`` keeps the
feature NaN (0-drop, NaN-not-drop contract).

Determinism: no randomness anywhere; same inputs -> identical parameters.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from nn_robot.data.options_iv import R_DEFAULT, implied_vol

R = R_DEFAULT
# TRIALS T-20261206-03 fixed threshold & selection constants.
MIN_T_DAYS_DEFAULT = 45.0
MIN_STRIKES_DEFAULT = 6
WINDOW_SIGMA = 3.0
# Attempt a 2-component mixture only with >= this many finite strikes after the
# window (>= 2 interior B-L points); 2-3 finite strikes -> single lognormal
# directly (documented, deterministic -- avoids degenerate 2-point fits).
FIT_MIN_STRIKES = 4
# Fixed LSQ setup (determinism).
FIT_MAX_NFEV = 200
FIT_W0 = 0.6
FIT_MU1_LO, FIT_MU1_HI = -0.5, 0.5
FIT_S_LO, FIT_S_HI = 0.003, 1.0
FIT_W_LO, FIT_W_HI = 0.02, 0.98
# Feasibility window for the derived mu2 (log-moneyness units).
MU2_MAX_ABS = 2.0


@dataclass
class SurfaceResult:
    """Fitted RND surface for one (asset, obs-day). ``ok=False`` (``mode`` =
    ``"none"``) -> the feature stays NaN unless a fallback applies."""

    ok: bool
    mode: str = "none"  # "mixture" | "single_lognormal" | "none"
    w: float | None = None
    mu1: float | None = None
    s1: float | None = None
    mu2: float | None = None
    s2: float | None = None
    T_exp: float | None = None
    expiry: Any | None = None
    n_strikes: int = 0
    atm_iv: float | None = None
    F: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def fitted(self) -> bool:
        return self.mode in ("mixture", "single_lognormal") and self.mu1 is not None

    def as_record(self) -> dict[str, float | None]:
        """Flat feature record (q_rn block inputs). Never exposes internals."""
        return {
            "mode": self.mode,
            "w": self.w, "mu1": self.mu1, "s1": self.s1,
            "mu2": self.mu2, "s2": self.s2,
            "T_exp": self.T_exp, "n_strikes": self.n_strikes,
            "atm_iv": self.atm_iv, "F": self.F,
        }


def t_exp(last_del: Any, obs_day: Any) -> float:
    """Calendar time to expiry in years: ``(LASTDELDATE - D)/365.25``."""
    ld = pd.Timestamp(pd.to_datetime(last_del, errors="coerce"))
    d = pd.Timestamp(pd.to_datetime(obs_day, errors="coerce"))
    if pd.isna(ld) or pd.isna(d):
        return math.nan
    return float((ld - d) / pd.Timedelta(days=365.25))


def quoted_strikes_per_expiry(rows: pd.DataFrame) -> dict[Any, list[float]]:
    """Distinct strikes with a quoted (finite, >0) premium, grouped by expiry.

    ``rows`` : one as-of options day (TRADEDATE constant), identity-joined
    (columns STRIKE, OPTIONTYPE, LASTDELDATE, SETTLEPRICE).
    """
    out: dict[Any, list[float]] = {}
    if len(rows) == 0 or "STRIKE" not in rows.columns:
        return out
    prem = pd.to_numeric(rows.get("SETTLEPRICE"), errors="coerce").to_numpy(dtype=float)
    strike = pd.to_numeric(rows["STRIKE"], errors="coerce").to_numpy(dtype=float)
    lastdel = pd.to_datetime(rows["LASTDELDATE"], errors="coerce").to_numpy(
        dtype="datetime64[ns]")
    for i in range(len(rows)):
        k = strike[i]
        ld = lastdel[i]
        if not math.isfinite(k) or np.isnat(ld) or not math.isfinite(prem[i]) \
                or prem[i] <= 0:
            continue
        out.setdefault(ld, set()).add(float(k))
    return {k: sorted(v) for k, v in out.items()}


def select_front_expiry(
    rows: pd.DataFrame,
    obs_day: Any,
    *,
    min_T_days: float = MIN_T_DAYS_DEFAULT,
    min_strikes: int = MIN_STRIKES_DEFAULT,
) -> tuple[Any, float] | None:
    """Nearest expiry with ``T_exp >= 45/365.25`` and ``>= 6`` quoted strikes.

    Returns ``(LASTDELDATE, T_exp)`` or None when no expiry qualifies.
    """
    per = quoted_strikes_per_expiry(rows)
    best: tuple[Any, float] | None = None
    for ld, strikes in per.items():
        te = t_exp(ld, obs_day)
        if not math.isfinite(te) or te < min_T_days / 365.25:
            continue
        if len(strikes) < int(min_strikes):
            continue
        if best is None or pd.Timestamp(ld) < pd.Timestamp(best[0]):
            best = (ld, te)
    return best


def _safe_finite_mean(values: np.ndarray) -> float:
    vals = values[np.isfinite(values)]
    return float(np.mean(vals)) if len(vals) else math.nan


def _side_for(k: float, F: float) -> str:
    return "P" if k <= F else "C"


def mixture_pdf(x: np.ndarray, w: float, mu1: float, s1: float,
                mu2: float, s2: float) -> np.ndarray:
    """Normal pdf of the 2-lognormal mixture in log-moneyness ``x``."""
    x = np.asarray(x, dtype=float)
    a = w / (s1 * math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * ((x - mu1) / s1) ** 2)
    b = (1.0 - w) / (s2 * math.sqrt(2.0 * math.pi)) \
        * np.exp(-0.5 * ((x - mu2) / s2) ** 2)
    return a + b


def _mu2_of(w: float, mu1: float, s1: float, s2: float) -> float | None:
    """Derived second-component drift from the martingale constraint
    ``w*e^(mu1+s1^2/2)+(1-w)*e^(mu2+s2^2/2)=1``. None when infeasible."""
    arg = (1.0 - w * math.exp(mu1 + 0.5 * s1 * s1)) / (1.0 - w)
    if not math.isfinite(arg) or arg <= 0.0:
        return None
    mu2 = math.log(arg) - 0.5 * s2 * s2
    return mu2 if math.isfinite(mu2) else None


def fit_mixture(
    x: np.ndarray,
    p: np.ndarray,
    wts: np.ndarray,
    init_sigma_h: float,
) -> tuple[float, float, float, float, float] | None:
    """Deterministic weighted least-squares calibration of the 2-component
    mixture to the (normalized) B-L density ``p`` on the log-moneyness grid.

    Free params ``(w, mu1, s1, s2)``; ``mu2`` derived from the martingale
    constraint. Fixed init/bounds/max_nfev -> byte-reproducible on rerun.
    Returns ``(w, mu1, s1, mu2, s2)`` or None (LSQ failed/infeasible).
    """
    from scipy.optimize import least_squares

    if len(x) < 2:
        return None
    if not (math.isfinite(init_sigma_h) and init_sigma_h > 0):
        init_sigma_h = 0.15
    x = np.asarray(x, dtype=float)
    p = np.asarray(p, dtype=float)
    wts = np.asarray(wts, dtype=float)
    sqrt_w = np.sqrt(np.clip(wts, 1e-12, None))

    def resid(params: np.ndarray) -> np.ndarray:
        w, mu1, s1, s2 = (float(t) for t in params)
        mu2 = _mu2_of(w, mu1, s1, s2)
        if mu2 is None or abs(mu2) > MU2_MAX_ABS:
            # Penalty direction: push the optimizer back into the feasible set.
            return np.full(len(x), 2.0 + abs(mu1) if mu2 is None else 2.0)
        return sqrt_w * (mixture_pdf(x, w, mu1, s1, mu2, s2) - p)

    sig = float(init_sigma_h)
    x0 = np.array([FIT_W0, -0.5 * sig * sig, sig, sig * 1.25], dtype=float)
    lb = np.array([FIT_W_LO, FIT_MU1_LO, FIT_S_LO, FIT_S_LO])
    ub = np.array([FIT_W_HI, FIT_MU1_HI, FIT_S_HI, FIT_S_HI])
    try:
        sol = least_squares(resid, x0, bounds=(lb, ub), method="trf",
                            max_nfev=FIT_MAX_NFEV, xtol=1e-12, ftol=1e-12,
                            gtol=1e-12)
    except Exception:  # noqa: BLE001 - any scipy path failure -> fallback
        return None
    w, mu1, s1, s2 = (float(t) for t in sol.x)
    mu2 = _mu2_of(w, mu1, s1, s2)
    if mu2 is None or not np.all(np.isfinite(sol.x)):
        return None
    if not (FIT_W_LO < w < FIT_W_HI and FIT_S_LO <= s1 <= FIT_S_HI
            and FIT_S_LO <= s2 <= FIT_S_HI):
        return None
    return w, mu1, s1, mu2, s2


def breeden_litzenberger_density(strikes: np.ndarray,
                                 call_prices: np.ndarray
                                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interior-strike density ``g ~= d^2C/dK^2`` (irregular-grid central
    difference), clip >= 0, normalized probabilities ``p``.

    Returns ``(x_interior, p, wts)`` where ``wts`` is the trapezoid mass of
    each interior point (the deterministic LSQ weighting).
    """
    order = np.argsort(strikes, kind="stable")
    kk = strikes[order].astype(float)
    cc = call_prices[order].astype(float)
    ks = kk[:-2]
    km = kk[1:-1]
    ku = kk[2:]
    cs = cc[:-2]
    cm = cc[1:-1]
    cu = cc[2:]
    # second derivative on an irregular grid (central).
    num = (cu - cm) / (ku - km) - (cm - cs) / (km - ks)
    g = 2.0 * num / (ku - ks)
    g = np.clip(g, 0.0, None)
    total = float(np.sum(g))
    if total <= 0.0 or not np.isfinite(total):
        return (np.array([], dtype=float), np.array([], dtype=float),
                np.array([], dtype=float))
    # trapezoid mass of each interior point (deterministic LSQ weighting).
    wts = 0.5 * (ku - ks)
    wmean = float(np.mean(wts))
    if not math.isfinite(wmean) or wmean <= 0:
        return (np.array([], dtype=float), np.array([], dtype=float),
                np.array([], dtype=float))
    return km, g / total, wts / wmean


def single_lognormal(atm_iv: float, t: float) -> tuple[float, float]:
    """Driftless single-lognormal component: ``mu=-0.5*sigma^2`` satisfies the
    martingale ``E[e^x]=1``; ``sigma = ATM_IV*sqrt(T)`` (fallback mode)."""
    sigma = atm_iv * math.sqrt(t)
    return -0.5 * sigma * sigma, sigma


def compute_surface(
    rows: pd.DataFrame,
    F: float,
    obs_day: Any,
    *,
    r: float = R,
    min_T_days: float = MIN_T_DAYS_DEFAULT,
    min_strikes: int = MIN_STRIKES_DEFAULT,
    window_sigma: float = WINDOW_SIGMA,
    fit_min_strikes: int = FIT_MIN_STRIKES,
) -> SurfaceResult:
    """Build the RND surface for one (asset, obs-day) from the as-of option rows.

    ``rows`` : identity-joined as-of day rows (TRADEDATE < obs_day), columns
    STRIKE/OPTIONTYPE/LASTDELDATE/SETTLEPRICE; ``F`` : front settle (PIT).
    """
    none = SurfaceResult(ok=False)
    if not (math.isfinite(F) and F > 0) or rows is None or len(rows) == 0:
        return none
    sel = select_front_expiry(rows, obs_day, min_T_days=min_T_days,
                              min_strikes=min_strikes)
    if sel is None:
        return none
    expiry, te = sel
    sub = rows[pd.to_datetime(rows["LASTDELDATE"], errors="coerce").to_numpy(
        dtype="datetime64[ns]") == np.datetime64(pd.Timestamp(expiry), "ns")].copy()
    if len(sub) == 0 or not math.isfinite(te) or te <= 0:
        return none

    strike = pd.to_numeric(sub["STRIKE"], errors="coerce").to_numpy(dtype=float)
    prem = pd.to_numeric(sub.get("SETTLEPRICE"), errors="coerce").to_numpy(dtype=float)
    otype = sub["OPTIONTYPE"].astype(str).str.upper().str[0].to_numpy()
    # rule side per strike (call above F, put at/below F).
    side = np.where(strike <= F, "P", "C")

    # per-strike quoted premium mean on the rule side.
    by_strike: dict[float, list[float]] = {}
    for i in range(len(sub)):
        k = float(strike[i])
        if not math.isfinite(k) or otype[i] != side[i]:
            continue
        if not math.isfinite(prem[i]) or prem[i] <= 0:
            continue
        by_strike.setdefault(k, []).append(float(prem[i]))

    surface: dict[float, tuple[str, float]] = {}  # K -> (side, iv)
    for k, ps in sorted(by_strike.items()):
        s = _side_for(k, F)
        iv = implied_vol(_safe_finite_mean(np.asarray(ps, dtype=float)),
                         F, k, te, r, s)
        if math.isfinite(iv):
            surface[k] = (s, iv)
    if len(surface) == 0:
        return none

    ks = np.array(sorted(surface), dtype=float)
    ivs = np.array([surface[k][1] for k in ks], dtype=float)
    # ATM IV at the strike nearest F.
    j_atm = int(np.argmin(np.abs(ks - F)))
    atm_iv = float(ivs[j_atm])
    if not math.isfinite(atm_iv) or atm_iv <= 0:
        return none
    sig_h = atm_iv * math.sqrt(te)
    # moneyness window.
    lnk = np.log(ks / F)
    mask = np.abs(lnk) <= window_sigma * sig_h
    ks, ivs, lnk = ks[mask], ivs[mask], lnk[mask]
    n_finite = int(len(ks))
    if n_finite == 0:
        return none

    base = SurfaceResult(ok=False, T_exp=te, expiry=pd.Timestamp(expiry).isoformat(),
                         n_strikes=n_finite, atm_iv=atm_iv, F=F)

    def _fallback() -> SurfaceResult:
        # TRIALS §4 deterministic single-lognormal: sigma = ATM_IV*sqrt(T).
        if not (math.isfinite(atm_iv) and atm_iv > 0) or \
                not (math.isfinite(te) and te > 0):
            return none
        mu, sigma = single_lognormal(atm_iv, te)
        return SurfaceResult(ok=True, mode="single_lognormal", w=1.0,
                             mu1=mu, s1=sigma, mu2=None, s2=None,
                             T_exp=te, expiry=base.expiry, n_strikes=n_finite,
                             atm_iv=atm_iv, F=F)

    if n_finite < fit_min_strikes:
        return _fallback()

    # call-price curve (mean premium on the rule side; parity for K<=F).
    calls = np.empty(len(ks), dtype=float)
    for j, k in enumerate(ks):
        s = _side_for(float(k), F)
        ps = by_strike[float(k)]
        pm = _safe_finite_mean(np.asarray(ps, dtype=float))
        if s == "C":
            calls[j] = pm
        else:
            calls[j] = pm + math.exp(-r * te) * (F - k)
    if not np.all(np.isfinite(calls)) or not np.all(calls > 0):
        return _fallback()

    xi, p, wts = breeden_litzenberger_density(ks, calls)
    if len(xi) < 2 or len(p) == 0 or float(np.sum(p)) <= 0:
        return _fallback()

    fitted = fit_mixture(xi, p, wts, sig_h)
    if fitted is None:
        return _fallback()
    w, mu1, s1, mu2, s2 = fitted
    details = base.details
    details.update({"n_interior": int(len(xi)),
                    "x_min": float(np.min(xi)), "x_max": float(np.max(xi))})
    res = SurfaceResult(ok=True, mode="mixture", w=w, mu1=mu1, s1=s1,
                        mu2=mu2, s2=s2, T_exp=te, expiry=base.expiry,
                        n_strikes=n_finite, atm_iv=atm_iv, F=F,
                        details=details)
    return res


def build_surface(
    rows: pd.DataFrame,
    F: float,
    obs_day: Any,
    r: float = R,
) -> SurfaceResult:
    """Convenience wrapper (defaults per TRIALS)."""
    return compute_surface(rows, F, obs_day, r=r)


__all__ = [
    "R", "MIN_T_DAYS_DEFAULT", "MIN_STRIKES_DEFAULT", "WINDOW_SIGMA",
    "FIT_MIN_STRIKES", "SurfaceResult",
    "t_exp", "quoted_strikes_per_expiry", "select_front_expiry",
    "mixture_pdf", "_mu2_of", "fit_mixture", "breeden_litzenberger_density",
    "single_lognormal", "compute_surface", "build_surface",
]
