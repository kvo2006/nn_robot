"""F2 implied-prior leg (PLAN-20261211i §4.3 / wave F2, T-20261211-22).

The M1 (dividend ex-date) latent is estimated twice independently:

  1. fundamental -- the dividend lake ``dividend_net`` / ``dyield`` (PIT, known
     long before the ex-date);
  2. implied     -- CPS (put-call) parity from the options lake: the implied
     dividend ``D̂ = S - F·exp(-rT)`` of the front expiry that *straddles* the
     ex-date (LASTDELDATE > d_ex), measured as of ``d_lb`` (last trading day
     before the ex-date, PIT strictly before the event); ``F`` is the
     undiscounted CPS forward ``F = K + exp(rT)·(C - P)`` (equiv. plan §4.3
     ``F·exp(-rT) = C - P + K·exp(-rT)``).

The implied leg is a **consensus FILTER**, not a ranking feature (unlike the dead
O_*/q_rn ranking attempts): ``trade`` only when both estimates agree in sign and
their difference is within a train-estimated q75 threshold; otherwise ``abstain``.

Wave gate (verbatim plan §4.3 / F2 / tree §8, TRIALS T-20261211-22):

  * coverage:      how many M1 events have options (SBRF/GAZR/LKOH/AFLT);
  * ``ΔEV ≥ +0.10R`` on the options subset   AND ``R²(implied D̂ → gap) ≥ 0.20``;
  * kill:          ``ΔEV < +0.05R`` -> leg off, F3 runs without it.

Pure / deterministic module: numpy/pandas only, no network, no live RNG
(the only RNG is the caller-seeded day-block bootstrap). Reuses
:mod:`rn_density` for the Breeden-Litzenberger mixture of the *same* straddling
expiry (secondary deliverable, F3 prior on sigma-hat / lambda-hat).

Notes (reported, not excuses):
  * D̂ from a single front expiry is contaminated by bid/ask of both sides, by
    any *other* dividend in (obs_day, expiry] and by the repo/borrow basis;
  * The options lake mixes, on the same expiry, per-share and legacy pre-split
    ×100-scale series (SBER/GAZP 2024 post-split).  CPS parity is defined on ONE
    price scale, so ``strike_pairs``/``event_implied``/``surface_for_event``
    apply a spot-moneyness band ``[0.25·S, 4·S]`` (``SPOT_MONEYNESS_LO/HI``) as
    a scale-consistency guard; events with only legacy-scale quotes honestly
    abstain (AFLT 2019);
  * The band alone is NOT enough: for LKOH the legacy pre-multiplier-change
    contract-premium scale lives INSIDE the same moneyness band as the genuine
    per-share series (genuine strikes ≈ 0.8-1.2·S and ≥ 3·S coexist with the
    ×10-scale series on one expiry, e.g. 2023-12).  Both scales share the
    band; they differ in the CPS residual: a per-share dividend cannot exceed
    the share price, so ``event_implied``/``select_straddle_expiry`` additionally
    require ``|D̂/S| ≤ MAX_ABS_YIELD`` (default 1.0 = a 100% dividend yield
    ceiling) per strike.  Strikes whose parity implies |D̂| > S are scale
    artifacts and are dropped before the median (LKOH pre-split events where the
    whole series is contract-scale honestly abstain -- there is no usable
    per-share CPS measure);
  * Gate R² is the letter-faithful ``R²(impl_D → gap)`` (absolute implied
    dividend against the relative ex-date gap column); the scale-correct
    ``impl_yield → gap`` and absolute ``impl_D → gap·pre`` variants are reported
    as reference (``gate_metrics``);
  * ``r`` is the documented 0.10 approximation (options_iv.R_DEFAULT) -- at
    T <= ~0.1 the ``exp(-rT)`` factor is ~0.99, sensitivity is small.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from nn_robot.data.options_iv import R_DEFAULT
from nn_robot.data.rn_density import (
    SurfaceResult,
    compute_surface,
    t_exp,
)

# Share secid (dividend lake / panel) -> ISS options ASSETCODE (options lake).
SHARE_TO_ASSETCODE: dict[str, str] = {
    "SBER": "SBRF",
    "GAZP": "GAZR",
    "LKOH": "LKOH",
    "AFLT": "AFLT",
}
ASSETCODE_TO_SHARE: dict[str, str] = {v: k for k, v in SHARE_TO_ASSETCODE.items()}

MIN_BOTH_STRIKES = 3      # min strikes with BOTH a call and a put premium
MAX_SCAN_DAYS_BACK = 12   # back-off window for the as-of option trading day

# Spot-moneyness band (scale-consistency guard).  The options lake mixes, on the
# SAME expiry, per-share series with legacy pre-split series whose strikes are
# ~100x the spot scale (e.g. SBER 2024: per-share 240-370 vs legacy 24250-34750
# with spot 316.68; GAZP 2024: 90-180 vs 5750-19750).  CPS parity is only defined
# on ONE price scale, so mixing two incommensurable scales pulls the median D̂ to
# an absurd value.  Only strikes inside ``[lo*S, hi*S]`` participate; the wide
# band keeps every genuine series while dropping the legacy-scale one (and as a
# bonus the near-zero-liquidity deep-ITM/OTM quotes).
SPOT_MONEYNESS_LO = 0.25
SPOT_MONEYNESS_HI = 4.0

# Dividend-yield ceiling (measurement-integrity guard on top of the band).  A
# per-share dividend D̂ (or, worse, a negative one) can never be more than the
# share price: ``|D̂/S| > MAX_ABS_YIELD`` is by construction a scale artifact
# (LKOH legacy pre-multiplier contract-premium series co-located inside the
# moneyness band).  Default 1.0 = a 100% dividend-yield ceiling -- far above any
# genuine MOEX dividend (max special ~33% for LKOH 2024), safely fail-closed.
MAX_ABS_YIELD = 1.0


def _moneyness_band_ok(k: float, spot: float | None,
                       lo: float, hi: float) -> bool:
    """Is strike ``k`` usable with spot ``S``?  True when no spot is given."""
    if spot is None or not (math.isfinite(spot) and spot > 0.0):
        return True
    return bool(lo * spot <= k <= hi * spot)


# ---------------------------------------------------------------------------
# CPS-parity core (pure scalar math)
# ---------------------------------------------------------------------------

def fwd_discount(c: float, p: float, k: float, r: float, T: float) -> float:
    """Plan §4.3 discounted forward ``F = C - P + K·exp(-rT)``."""
    return c - p + k * math.exp(-r * T)


def d_hat(s: float, c: float, p: float, k: float, r: float, T: float) -> float:
    """Plan §4.3 implied dividend ``D̂ = S - F·exp(-rT)``.

    With ``F_disc = C - P + K·exp(-rT)`` this is exactly
    ``D̂ = S - K·exp(-rT) - (C - P)`` -- the standard parity identity.
    """
    return s - fwd_discount(c, p, k, r, T)


def _finite_gt0(x: float) -> bool:
    return bool(math.isfinite(x)) and x > 0.0


def _usable_pairs(spot: float, ks: np.ndarray, cs: np.ndarray, ps: np.ndarray,
                  ds: np.ndarray, *, max_abs_yield: float,
                  min_keep: int) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                          np.ndarray] | None:
    """Drop scale-artifact strikes (|D̂| > max_abs_yield·S) from a parity set.

    ``ds`` are the per-strike implied dividends (same order as ``ks/cs/ps``).
    Returns the filtered arrays in the same order, or None when fewer than
    ``min_keep`` finite sane strikes remain.
    """
    ok = np.isfinite(ds) & (np.abs(ds) <= float(max_abs_yield) * float(spot))
    idx = np.flatnonzero(ok)
    if len(idx) < int(min_keep):
        return None
    return ks[idx], cs[idx], ps[idx], ds[idx]


# ---------------------------------------------------------------------------
# Surface helpers over identity-joined as-of rows
# ---------------------------------------------------------------------------

def strike_pairs(rows: pd.DataFrame, *,
                 spot: float | None = None,
                 moneyness_lo: float = SPOT_MONEYNESS_LO,
                 moneyness_hi: float = SPOT_MONEYNESS_HI,
                 ) -> dict[float, tuple[float, float]]:
    """Mean call & put premium (both >0, finite) per strike.

    ``rows``: identity-joined rows for ONE (asset, trading day, expiry) --
    columns ``STRIKE``, ``OPTIONTYPE`` (C/P), ``SETTLEPRICE``. Duplicate rows
    (rare) are averaged per (K, side). Only strikes with BOTH sides present are
    kept -- F2 needs both, unlike ``rn_density``'s one-side rule.

    ``spot`` (optional): scale-consistency guard -- only strikes inside the
    spot-moneyness band ``[lo*S, hi*S]`` are kept (see module doc-var
    ``SPOT_MONEYNESS_LO/HI``); without ``spot`` every both-side strike is used.
    """
    out: dict[float, tuple[float, float]] = {}
    if rows is None or len(rows) == 0:
        return out
    strike = pd.to_numeric(rows.get("STRIKE"), errors="coerce").to_numpy(dtype=float)
    prem = pd.to_numeric(rows.get("SETTLEPRICE"), errors="coerce").to_numpy(dtype=float)
    otype = rows["OPTIONTYPE"].astype(str).str.upper().str[0].to_numpy()
    c: dict[float, list[float]] = {}
    p: dict[float, list[float]] = {}
    for i in range(len(rows)):
        k = float(strike[i])
        if not math.isfinite(k) or not math.isfinite(prem[i]) or prem[i] <= 0:
            continue
        if not _moneyness_band_ok(k, spot, moneyness_lo, moneyness_hi):
            continue
        t = otype[i]
        (c if t == "C" else p).setdefault(k, []).append(float(prem[i]))
    for k in sorted(set(c) & set(p)):
        cm = float(np.mean(c[k]))
        pm = float(np.mean(p[k]))
        if _finite_gt0(cm) and _finite_gt0(pm):
            out[k] = (cm, pm)
    return out


def select_straddle_expiry(
    day_rows: pd.DataFrame,
    d_ex: Any,
    *,
    min_strikes: int = MIN_BOTH_STRIKES,
    spot: float | None = None,
    moneyness_lo: float = SPOT_MONEYNESS_LO,
    moneyness_hi: float = SPOT_MONEYNESS_HI,
    max_abs_yield: float = MAX_ABS_YIELD,
    r: float = R_DEFAULT,
) -> Any | None:
    """Expiry of the nearest series strictly AFTER ``d_ex`` with both-side strikes.

    Returns the ``LASTDELDATE`` timestamp, or None when no qualifying series.
    ``spot`` is forwarded to :func:`strike_pairs` as the scale-consistency guard;
    when ``spot`` is given, an expiry additionally needs ``>= min_strikes``
    strikes whose parity implies ``|D̂| <= max_abs_yield·S`` (scale artifacts with
    |D̂| > S, e.g. the LKOH legacy contract-premium series, do not qualify), so
    the selection uses the SAME usable-strike rule as the measurement.
    """
    if day_rows is None or len(day_rows) == 0:
        return None
    lds = pd.to_datetime(day_rows.get("LASTDELDATE"), errors="coerce").to_numpy(
        dtype="datetime64[ns]")
    ex = np.datetime64(pd.Timestamp(d_ex), "ns")
    ob = last_of(day_rows, "TRADEDATE")
    for exp in sorted({pd.Timestamp(ld) for ld in lds
                       if not np.isnat(ld) and ld > ex}):
        sub = day_rows[
            pd.to_datetime(day_rows["LASTDELDATE"], errors="coerce").to_numpy(
                dtype="datetime64[ns]") == np.datetime64(pd.Timestamp(exp), "ns")
        ]
        pairs = strike_pairs(sub, spot=spot, moneyness_lo=moneyness_lo,
                             moneyness_hi=moneyness_hi)
        if len(pairs) < int(min_strikes):
            continue
        if spot is None or ob is None:
            return exp                      # no yield rule without a spot
        T = t_exp(exp, ob)
        if not math.isfinite(T) or T <= 0:
            continue
        ks = np.array(sorted(pairs), dtype=float)
        cs = np.array([pairs[k][0] for k in ks], dtype=float)
        ps = np.array([pairs[k][1] for k in ks], dtype=float)
        ds = np.array([d_hat(spot, ci, pi, ki, r=r, T=T)
                       for ki, ci, pi in zip(ks, cs, ps)], dtype=float)
        used = _usable_pairs(spot, ks, cs, ps, ds, max_abs_yield=max_abs_yield,
                             min_keep=int(min_strikes))
        if used is not None:
            return exp
    return None


def as_of_day_rows(
    asset_rows: pd.DataFrame,
    obs_day: Any,
    *,
    max_scan_back: int = MAX_SCAN_DAYS_BACK,
) -> pd.DataFrame:
    """Identity-joined rows of the last option trading day <= ``obs_day``."""
    if asset_rows is None or len(asset_rows) == 0 or "TRADEDATE" not in asset_rows.columns:
        return pd.DataFrame()
    days = pd.to_datetime(asset_rows["TRADEDATE"], errors="coerce").dt.normalize()
    asset_rows = asset_rows.assign(_td=days)
    ob = pd.Timestamp(pd.to_datetime(obs_day)).normalize()
    pool = asset_rows[asset_rows["_td"] <= ob]
    if len(pool) == 0:
        return pd.DataFrame()
    uniq = np.sort(pd.unique(pool["_td"].to_numpy(dtype="datetime64[ns]")))
    for j, day in enumerate(reversed(uniq), start=1):
        sub = pool[pool["_td"] == np.datetime64(day, "ns")]
        if len(sub) > 0:
            return sub.drop(columns=["_td"])
        if j >= int(max_scan_back):
            break
    return pd.DataFrame()


@dataclass
class ImpliedDivResult:
    """Implied forward / dividend for one (asset, d_lb, d_ex). ``ok=False`` -> NaN."""

    ok: bool
    obs_day: Any = None
    expiry: Any = None
    T: float = math.nan
    n_both: int = 0
    F: float = math.nan        # undiscounted forward, median across strikes
    D_hat: float = math.nan    # implied dividend per share, median across strikes
    details: dict[str, Any] = field(default_factory=dict)

    def as_row(self) -> dict[str, float | None | Any]:
        return {
            "impl_ok": bool(self.ok),
            "impl_obs_day": (None if self.obs_day is None
                             else str(pd.Timestamp(self.obs_day).date())),
            "impl_expiry": (None if self.expiry is None
                            else str(pd.Timestamp(self.expiry).date())),
            "impl_T": (None if not math.isfinite(self.T) else round(float(self.T), 6)),
            "impl_n_both": int(self.n_both),
            "impl_F": None if not math.isfinite(self.F) else float(self.F),
            "impl_D": None if not math.isfinite(self.D_hat) else float(self.D_hat),
        }


def event_implied(
    asset_rows: pd.DataFrame,
    d_lb: Any,
    d_ex: Any,
    spot: float,
    *,
    r: float = R_DEFAULT,
    min_strikes: int = MIN_BOTH_STRIKES,
    max_scan_back: int = MAX_SCAN_DAYS_BACK,
    spot_moneyness_lo: float = SPOT_MONEYNESS_LO,
    spot_moneyness_hi: float = SPOT_MONEYNESS_HI,
    max_abs_yield: float = MAX_ABS_YIELD,
) -> ImpliedDivResult:
    """Full event record: CPS forward and implied dividend (median over strikes).

    ``asset_rows``: identity-joined rows of ONE ASSETCODE (all days); ``spot``
    = share close at ``d_lb`` (S). PIT: only rows with TRADEDATE <= d_lb.
    ``spot_moneyness_lo/hi``: scale-consistency band (see ``SPOT_MONEYNESS_HI``);
    legacy pre-split ×100-scale strikes that cannot be used with ``S`` are
    dropped, otherwise the CPS median is contaminated (absurd D̂).
    ``max_abs_yield``: dividend-yield ceiling (see ``MAX_ABS_YIELD``) -- strikes
    whose parity implies ``|D̂| > max_abs_yield·S`` are scale artifacts and are
    dropped before the median; events with no usable strikes honestly abstain.
    """
    none = ImpliedDivResult(ok=False)
    if not _finite_gt0(spot):
        return none
    if asset_rows is None or len(asset_rows) == 0:
        return none
    day = as_of_day_rows(asset_rows, d_lb, max_scan_back=max_scan_back)
    if len(day) == 0:
        return none
    ob = last_of(day, "TRADEDATE")
    expiry = select_straddle_expiry(day, d_ex, min_strikes=min_strikes, spot=spot,
                                    moneyness_lo=spot_moneyness_lo,
                                    moneyness_hi=spot_moneyness_hi,
                                    max_abs_yield=max_abs_yield, r=r)
    if expiry is None or ob is None:
        return none
    T = t_exp(expiry, ob)
    if not math.isfinite(T) or T <= 0:
        return none
    sub = day[
        pd.to_datetime(day["LASTDELDATE"], errors="coerce").to_numpy(
            dtype="datetime64[ns]") == np.datetime64(pd.Timestamp(expiry), "ns")
    ]
    pairs = strike_pairs(sub, spot=spot, moneyness_lo=spot_moneyness_lo,
                         moneyness_hi=spot_moneyness_hi)
    if len(pairs) < int(min_strikes):
        return none
    ks = np.array(sorted(pairs), dtype=float)
    cs = np.array([pairs[k][0] for k in ks], dtype=float)
    ps = np.array([pairs[k][1] for k in ks], dtype=float)
    n_pair_total = int(len(ks))
    ds = np.array([d_hat(spot, ci, pi, ki, r, T)
                   for ki, ci, pi in zip(ks, cs, ps)], dtype=float)
    used = _usable_pairs(spot, ks, cs, ps, ds, max_abs_yield=max_abs_yield,
                         min_keep=int(min_strikes))
    if used is None:
        return none
    ks, cs, ps, ds = used
    fs = np.array([ki + math.exp(r * T) * (ci - pi)
                   for ki, ci, pi in zip(ks, cs, ps)], dtype=float)
    dmed = float(np.median(ds[np.isfinite(ds)]))
    fmed = float(np.median(fs[np.isfinite(fs)]))
    if not math.isfinite(dmed):
        return none
    return ImpliedDivResult(
        ok=True,
        obs_day=ob,
        expiry=pd.Timestamp(expiry),
        T=float(T),
        n_both=int(len(ks)),
        F=float(fmed),
        D_hat=float(dmed),
        details={"n_pairs": int(len(ks)), "spot": float(spot), "r": float(r),
                 "k_lo": float(spot * spot_moneyness_lo),
                 "k_hi": float(spot * spot_moneyness_hi),
                 "max_abs_yield": float(max_abs_yield),
                 "n_dropped_yield": int(n_pair_total - len(ks))},
    )


def last_of(rows: pd.DataFrame, col: str) -> Any:
    if rows is None or len(rows) == 0 or col not in rows.columns:
        return None
    v = pd.to_datetime(rows[col], errors="coerce").dropna()
    return v.max() if len(v) else None


# ---------------------------------------------------------------------------
# BL-density on the SAME straddling expiry (F3 prior, report-only deliverable)
# ---------------------------------------------------------------------------

def surface_for_event(
    asset_rows: pd.DataFrame,
    d_lb: Any,
    d_ex: Any,
    spot: float,
    *,
    r: float = R_DEFAULT,
    min_strikes: int = MIN_BOTH_STRIKES,
    spot_moneyness_lo: float = SPOT_MONEYNESS_LO,
    spot_moneyness_hi: float = SPOT_MONEYNESS_HI,
    max_abs_yield: float = MAX_ABS_YIELD,
) -> SurfaceResult:
    """BL mixture of the front straddling-expiry rows (reuses ``rn_density``).

    The undiscounted CPS forward ``F`` from :func:`event_implied` is the input to
    ``compute_surface``; only the straddling-expiry rows are fed so its
    ``select_front_expiry`` (with min_T_days=0) is forced to that series.  The
    same spot-moneyness band and dividend-yield ceiling as the parity estimate
    are applied so the BL density reflects the same (spot-scale) series.
    """
    none = SurfaceResult(ok=False)
    if asset_rows is None or len(asset_rows) == 0:
        return none
    ev = event_implied(asset_rows, d_lb, d_ex, spot, r=r,
                       min_strikes=min_strikes,
                       spot_moneyness_lo=spot_moneyness_lo,
                       spot_moneyness_hi=spot_moneyness_hi,
                       max_abs_yield=max_abs_yield)
    if not ev.ok or not _finite_gt0(ev.F):
        return none
    day = as_of_day_rows(asset_rows, d_lb)
    if len(day) == 0:
        return none
    sub = day[
        pd.to_datetime(day["LASTDELDATE"], errors="coerce").to_numpy(
            dtype="datetime64[ns]") == np.datetime64(pd.Timestamp(ev.expiry), "ns")
    ].copy()
    keep = _event_usable_strikes(sub, spot, ev, r=r,
                                 moneyness_lo=spot_moneyness_lo,
                                 moneyness_hi=spot_moneyness_hi,
                                 max_abs_yield=max_abs_yield,
                                 min_strikes=int(min_strikes))
    if keep is not None and len(sub):
        sk = pd.to_numeric(sub.get("STRIKE"), errors="coerce").to_numpy(dtype=float)
        sub = sub[np.isin(sk, np.asarray(sorted(keep), dtype=float))].reset_index(drop=True)
    return compute_surface(sub, float(ev.F), ev.obs_day, r=r,
                           min_T_days=0.0, min_strikes=int(min_strikes))


def _event_usable_strikes(
    sub: pd.DataFrame, spot: float, ev: ImpliedDivResult, *,
    r: float, moneyness_lo: float, moneyness_hi: float,
    max_abs_yield: float, min_strikes: int,
) -> set[float] | None:
    """Strikes usable for the BL surface: band + yield-ceiling rule of the parity."""
    pairs = strike_pairs(sub, spot=spot, moneyness_lo=moneyness_lo,
                         moneyness_hi=moneyness_hi)
    if len(pairs) < int(min_strikes):
        return None
    T = ev.T if math.isfinite(ev.T) and ev.T > 0 else t_exp(ev.expiry, ev.obs_day)
    if not math.isfinite(T) or T <= 0:
        return None
    ks = np.array(sorted(pairs), dtype=float)
    cs = np.array([pairs[k][0] for k in ks], dtype=float)
    ps = np.array([pairs[k][1] for k in ks], dtype=float)
    ds = np.array([d_hat(spot, ci, pi, ki, r, T)
                   for ki, ci, pi in zip(ks, cs, ps)], dtype=float)
    used = _usable_pairs(spot, ks, cs, ps, ds, max_abs_yield=max_abs_yield,
                         min_keep=int(min_strikes))
    return None if used is None else {float(k) for k in used[0]}


def mixture_tail_probs(surf: SurfaceResult, x1: float = 1.0,
                       x2: float = 2.0) -> dict[str, float | None]:
    """``P(|move| > x)`` from the fitted 2-lognormal mixture (report-only)."""
    if not surf.fitted or surf.mu1 is None or surf.s1 is None or not _finite_gt0(surf.s1):
        return {"p_gt_1s": None, "p_gt_2s": None, "skew": None, "atm_iv": surf.atm_iv}
    from scipy import stats
    w = float(surf.w)
    mu1, s1 = float(surf.mu1), float(surf.s1)
    has2 = surf.mu2 is not None and surf.s2 is not None and _finite_gt0(surf.s2)
    skew = (float(surf.mu2) - mu1) if (has2 and surf.mu2 is not None) else None

    def _tail(x: float) -> float | None:
        if has2:
            mu2, s2 = float(surf.mu2), float(surf.s2)
            f = (w * stats.norm.cdf((x - mu1) / s1)
                 + (1.0 - w) * stats.norm.cdf((x - mu2) / s2)
                 - w * stats.norm.cdf((-x - mu1) / s1)
                 - (1.0 - w) * stats.norm.cdf((-x - mu2) / s2))
        else:
            f = stats.norm.cdf((x - mu1) / s1) - stats.norm.cdf((-x - mu1) / s1)
        return float(max(0.0, min(1.0, 1.0 - f)))
    return {"p_gt_1s": _tail(x1), "p_gt_2s": _tail(x2),
            "skew": skew, "atm_iv": surf.atm_iv}


# ---------------------------------------------------------------------------
# Consensus rule + wave gate
# ---------------------------------------------------------------------------

def consensus_mask(
    df: pd.DataFrame,
    *,
    threshold: float,
    impl_col: str = "impl_yield",
    fund_col: str = "fund_yield",
    impl_d_col: str = "impl_D",
    fund_net_col: str = "dividend_net",
) -> np.ndarray:
    """Trade mask: sign agreement AND |implied - fundamental| <= threshold.

    Rows without a valid implied estimate are ``False`` (abstain).
    """
    impl = df[impl_col].to_numpy(dtype=float)
    fund = df[fund_col].to_numpy(dtype=float)
    idi = df[impl_d_col].to_numpy(dtype=float)
    fdn = df[fund_net_col].to_numpy(dtype=float)
    m = np.zeros(len(df), dtype=bool)
    for i in range(len(df)):
        if not (math.isfinite(impl[i]) and math.isfinite(fund[i])
                and math.isfinite(idi[i]) and math.isfinite(fdn[i])):
            continue
        if impl[i] == 0.0 or fdn[i] == 0.0:
            continue
        sign_agree = bool((np.sign(impl[i]) * np.sign(fdn[i])) > 0)
        m[i] = sign_agree and (abs(impl[i] - fund[i]) <= float(threshold))
    return m


def _day_block_ci(x: np.ndarray, days: np.ndarray, *, seed: int, B: int,
                  alpha: float = 0.05) -> tuple[float, float]:
    """Day-block bootstrap 95% CI of the mean (fixed seed, deterministic)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(days)
    day_of = {d: i for i, d in enumerate(uniq)}
    idx = np.array([day_of[d] for d in days])
    means = np.empty(B)
    for b in range(B):
        pick = rng.choice(len(uniq), size=len(uniq), replace=True)
        sel = np.concatenate([np.flatnonzero(idx == j) for j in pick])
        means[b] = float(np.mean(x[sel])) if len(sel) else math.nan
    means = means[np.isfinite(means)]
    if len(means) == 0:
        return math.nan, math.nan
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def gate_metrics(
    df: pd.DataFrame,
    *,
    seed: int = 20261211,
    B: int = 2000,
    q_train_threshold: float = 0.75,
    net_col: str = "net_R",
    gap_col: str = "gap",
    day_col: str = "d_ex",
    seg_col: str = "seg",
    impl_col: str = "impl_yield",
    fund_col: str = "fund_yield",
    impl_d_col: str = "impl_D",
    pre_col: str = "pre",
) -> dict[str, Any]:
    """F2 gate: ΔEV (leg vs blind on the same subset) + R²(implied D̂ → gap).

    ``df`` must already carry ``impl_ok/impl_D/impl_yield/fund_yield/net_R/d_ex/
    gap/seg`` (+ ``pre`` for the absolute-gap variant).  The q75 difference
    threshold is estimated on the train subset only (OOF rule).

    Gate R² (letter-faithful "implied D̂ → фактический гэп", TRIALS
    T-20261211-22 / PLAN §4.3): x = the **absolute** implied dividend
    ``impl_D`` (per-share RUB), y = the relative ex-date gap ``gap`` (= gap
    ledger column open(d_ex)/pre − 1).  Report-only reference variants are also
    emitted: ``r2_yield_gap`` (scale-correct relative impl_yield → gap) and
    ``r2_dhat_gap_abs`` (absolute impl_D → absolute per-share gap = gap·pre).
    """
    out: dict[str, Any] = {}
    d = df.dropna(subset=[net_col]).copy()
    out["n_subset"] = int(len(d))
    impl_ok = d[d[impl_col].notna() & d["impl_ok"].fillna(False)]
    out["n_impl_ok"] = int(len(impl_ok))

    # difference threshold from train
    train = d[d[seg_col] == "train"].dropna(subset=[impl_col, fund_col])
    if len(train):
        diff = train[impl_col].to_numpy(dtype=float) - train[fund_col].to_numpy(dtype=float)
        thr = float(np.quantile(np.abs(diff), q_train_threshold))
    else:
        thr = math.nan
    out["q_diff_threshold"] = None if not math.isfinite(thr) else round(thr, 6)

    # EV: leg vs blind-on-the-same-events
    ev_base = float(np.mean(d[net_col].to_numpy(dtype=float)))
    out["ev_base"] = round(ev_base, 6)
    if math.isfinite(thr):
        mask = consensus_mask(d, threshold=thr)
        traded = d[mask]
        out["n_traded"] = int(len(traded))
        out["n_abstain"] = int(len(d) - len(traded))
        ev_leg = (float(np.mean(traded[net_col].to_numpy(dtype=float)))
                  if len(traded) else math.nan)
        out["ev_leg"] = None if not math.isfinite(ev_leg) else round(ev_leg, 6)
        de = ev_leg - ev_base if math.isfinite(ev_leg) else math.nan
        out["delta_ev"] = None if not math.isfinite(de) else round(de, 6)
        if len(traded):
            lo, hi = _day_block_ci(traded[net_col].to_numpy(dtype=float),
                                   traded[day_col].to_numpy(dtype="datetime64[D]"),
                                   seed=seed, B=B)
            out["delta_ev_ci95"] = [round(lo - ev_base, 6), round(hi - ev_base, 6)]
        else:
            out["delta_ev_ci95"] = [None, None]
    else:
        out["n_traded"] = 0
        out["n_abstain"] = int(len(d))
        out["ev_leg"] = None
        out["delta_ev"] = None
        out["delta_ev_ci95"] = [None, None]

    def _ols_r2(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        x = x.astype(float)
        y = y.astype(float)
        xm, ym = x - x.mean(), y - y.mean()
        denom = float(xm @ xm)
        if not (denom > 0) or not math.isfinite(denom):
            return math.nan, math.nan
        slope = float(xm @ ym / denom)
        yhat = slope * xm + y.mean()
        ss_tot = float(((y - y.mean()) ** 2).sum())
        ss_res = float(((y - yhat) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else math.nan
        return (math.nan if not math.isfinite(r2) else float(r2),
                math.nan if not math.isfinite(slope) else float(slope))

    # GATE: R²(impl_D → gap) on events with a valid implied estimate.
    g = impl_ok.dropna(subset=[impl_d_col, gap_col])
    out["n_r2"] = int(len(g))
    if len(g) >= 3:
        r2, sl = _ols_r2(g[impl_d_col].to_numpy(dtype=float),
                         g[gap_col].to_numpy(dtype=float))
        out["r2_dhat_gap"] = None if not math.isfinite(r2) else round(r2, 6)
        out["r2_gap_slope"] = None if not math.isfinite(sl) else round(sl, 6)
    else:
        out["r2_dhat_gap"] = None
        out["r2_gap_slope"] = None

    # report-only (a): scale-correct relative form impl_yield → gap.
    g2 = impl_ok.dropna(subset=[impl_col, gap_col])
    out["n_r2_yield"] = int(len(g2))
    if len(g2) >= 3:
        r2, sl = _ols_r2(g2[impl_col].to_numpy(dtype=float),
                         g2[gap_col].to_numpy(dtype=float))
        out["r2_yield_gap"] = None if not math.isfinite(r2) else round(r2, 6)
        out["r2_yield_gap_slope"] = None if not math.isfinite(sl) else round(sl, 6)
    else:
        out["r2_yield_gap"] = None
        out["r2_yield_gap_slope"] = None

    # report-only (b): absolute impl_D → absolute per-share gap (= gap·pre).
    g3 = impl_ok.dropna(subset=[impl_d_col, gap_col, pre_col])
    out["n_r2_gap_abs"] = int(len(g3))
    if len(g3) >= 3:
        r2, sl = _ols_r2(g3[impl_d_col].to_numpy(dtype=float),
                         (g3[gap_col] * g3[pre_col]).to_numpy(dtype=float))
        out["r2_dhat_gap_abs"] = None if not math.isfinite(r2) else round(r2, 6)
        out["r2_dhat_gap_abs_slope"] = None if not math.isfinite(sl) else round(sl, 6)
    else:
        out["r2_dhat_gap_abs"] = None
        out["r2_dhat_gap_abs_slope"] = None

    # report-only: does the instrument track the fundamental dividend at all?
    h = impl_ok.dropna(subset=[impl_col, fund_col])
    out["n_r2_fund"] = int(len(h))
    if len(h) >= 3:
        r2, sl = _ols_r2(h[impl_col].to_numpy(dtype=float),
                         h[fund_col].to_numpy(dtype=float))
        out["r2_dhat_fund"] = None if not math.isfinite(r2) else round(r2, 6)
    else:
        out["r2_dhat_fund"] = None

    nm: dict[str, dict] = {}
    for sid, g in d.groupby("secid", sort=True):
        nm[str(sid)] = {
            "n": int(len(g)),
            "n_impl_ok": int(g[impl_col].notna().sum()),
            "mean_net_R": round(float(g[net_col].mean()), 6),
            "mean_gap_pct": round(float(g[gap_col].mean() * 100.0), 4),
        }
    out["by_name"] = nm
    out["bootstrap"] = {"seed": int(seed), "B": int(B)}
    return out


__all__ = [
    "SHARE_TO_ASSETCODE", "ASSETCODE_TO_SHARE", "MIN_BOTH_STRIKES",
    "MAX_SCAN_DAYS_BACK", "SPOT_MONEYNESS_LO", "SPOT_MONEYNESS_HI",
    "MAX_ABS_YIELD",
    "fwd_discount", "d_hat", "strike_pairs",
    "select_straddle_expiry", "as_of_day_rows", "event_implied",
    "last_of", "surface_for_event", "mixture_tail_probs",
    "consensus_mask", "gate_metrics", "ImpliedDivResult",
]
