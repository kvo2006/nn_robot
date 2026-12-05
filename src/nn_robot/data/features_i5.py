"""I5 block -- ``I5_*`` full-curve term-structure features (T-20261205-16).

The S_*/K_* blocks (``features_v4.py``) rank only the front..4th contracts
(``n_contracts = 4``).  The pre-registered hypothesis (TRIALS.md
T-20261205-16) is that information lives **beyond** the 3rd/4th: the tail of
the futures curve (5th contract, 6th, 10th and the last finite rank) carries
term-structure / co-variation / OI-profile content that none of the existing
blocks measure.  This module builds the ``I5_*`` block over the **full** v3
daily curve (all ~1490 lake contracts; per family the ranks are 1..K with K =
number of live contracts of that completed day, up to ``n_contracts``).

Curve ranks (identical law to S/K/C, ``features_v4``): on each completed day
``t`` the family's contracts are ranked by ``(OPENPOSITION desc, SECID asc)``
read at ``t``; rank 0 = front, 1 = next, ..., rank ``r`` = the ``(r+1)``-th
contract.  Every function here is pure (I/O and RNG live in the CLIs only).

Formulas (documented in ``configs/features_i5.yaml``)
------------------------------------------------------
On a completed day ``t`` (``F_r``/``OI_r`` = CLOSE/OPENPOSITION of rank ``r``,
``dte_r`` = calendar days ``t`` -> expiry of the rank-``r`` contract, ``last``
= the largest rank ``< k`` with a finite ``F``):

slopes to the far ranks (NOT in K, which stops at ranks 3/4):
- ``i5_basis_5        = F_4/F_0 - 1``            (5th-contract basis)
- ``i5_basis_6        = F_5/F_0 - 1``            (6th-contract basis)
- ``i5_basis_10       = F_9/F_0 - 1``            (10th-contract basis)
- ``i5_basis_far      = F_last/F_0 - 1``         (end-of-curve basis)
- ``i5_roll_yield_far5= ln(F_4/F_0) * 365/dte_4  (annualized, rank's own dte)
- ``i5_roll_yield_far = ln(F_last/F_0)*365/dte_last

dispersion / shape of the cross-sectional curve:
- ``i5_cv_price       = std(F_r)/mean(F_r)``     (CV of the price curve)
- ``i5_cv_oi          = std(OI_r)/mean(OI_r)``   (CV of the OI curve)
- ``i5_skew_price     = (mean(F)-median(F))/std(F)``  (Pearson skew)
- ``i5_curvature_far  = (F_0 - F_1 - F_4 + F_5)/F_0`` (far skew 1/2/5/6)
- ``i5_slope_far_vs_mid = (F_last - F_4)/(F_4 - F_0)`` (continuation 4th->last)

OI profile of the far tail:
- ``i5_oi_far_share     = sum_{r>=4} OI_r / oi_tot``   (share outside top-4)
- ``i5_oi_far_front_ratio = sum_{r>=4} OI_r / OI_0
- ``i5_oi_hhi_far       = sum_{r>=4} (OI_r/oi_tot_far)^2`` (tail concentration)
- ``i5_oi_depth_share   = (# finite-OI ranks) / n_contracts`` (curve filling)
- ``i5_oi_total_rank5   = OI_4 / oi_tot

forward slope / maturity span:
- ``i5_dte_span         = dte_last - dte_0``     (maturity span of the curve)

co-variation across ranks (rolling window, PIT):
- ``i5_ret_cs_std       = std_r ln(F_r(t)/F_r(t-1))``  (cross-sectional dive)
- ``i5_corr_1_4         = rolling corr(ln dF_1, ln dF_4)`` (window 21)
- ``i5_corr_1_far       = rolling corr(ln dF_1, ln dF_last)
- ``i5_corr_4_far       = rolling corr(ln dF_4, ln dF_last)

level / slope z-scores (trailing ``ma_window`` completed days):
- ``i5_far_basis_z      = z21(i5_basis_far)
- ``i5_mid_oiw_z        = z21(ln(oiw_all))``   (OI-weighted mid over ALL ranks)
- ``i5_slope_z          = z21(basis_far)

Missing values propagate as NaN (never a row drop); alignment to the label
rows preserves every row (rows == len(labels), the W0.2 grid of 12 940).
A decision at ``D`` uses the last family row with ``day < D`` (``<= D-1``
only) -- the same PIT rule as S/K (``attach_curve_to_labels``).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from nn_robot.data.features_v4 import (
    _day_ordinal,
    _expiry_of_df,
    _log_ratio,
    _normalize_daily,
    _ret,
    _safe_ratio,
    _zscore,
    attach_curve_to_labels,
    curve_coverage_report,
)
from nn_robot.data.front_v2 import UniverseV2Config, family_of_secid

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FEATURES_I5_YAML = PROJECT_ROOT / "configs" / "features_i5.yaml"

# ---------------------------------------------------------------------------
# Pre-registered feature set (fixed ordering => deterministic artifact bytes)
# ---------------------------------------------------------------------------
I5_FEATURES: list[str] = [
    # far slopes
    "i5_basis_5", "i5_basis_6", "i5_basis_10", "i5_basis_far",
    "i5_roll_yield_far5", "i5_roll_yield_far",
    # dispersion / shape
    "i5_cv_price", "i5_cv_oi", "i5_skew_price",
    "i5_curvature_far", "i5_slope_far_vs_mid",
    # OI profile of the far tail
    "i5_oi_far_share", "i5_oi_far_front_ratio", "i5_oi_hhi_far",
    "i5_oi_depth_share", "i5_oi_total_rank5",
    # forward slope / maturity span
    "i5_dte_span",
    # co-variation
    "i5_ret_cs_std", "i5_corr_1_4", "i5_corr_1_far", "i5_corr_4_far",
    # level / slope z-scores
    "i5_far_basis_z", "i5_mid_oiw_z", "i5_slope_z",
]

I5_SCHEMA: list[str] = ["contract_id", "day", *I5_FEATURES]

# Per-(family, completed day) intermediate frame (not a final table).
I5_FRAME_COLUMNS: list[str] = ["day", *I5_FEATURES]

# curve depth cap (ranks 0..n_contracts-1); BR reaches ~15 live contracts
N_CONTRACTS_DEFAULT = 12
# far tail starts at the 5th contract (rank index 4) -- S/K stop at rank 3
FAR_START_DEFAULT = 4
# "10th contract" reference rank index (used by basis_10 / roll_yield_far5-10)
FAR_REF_DEFAULT = 9
# z-score / correlation trailing window (completed family days, full window)
MA_WINDOW_DEFAULT = 21
DAYS_PER_YEAR_DEFAULT = 365


class I5Config:
    """Numeric knobs for the I5 block (mirrors features_v4 constants).

    Attributes
    ----------
    n_contracts : max number of ranks to consider (curve depth cap).
    far_start : rank index where the "far tail" begins (5th contract = 4).
    far_ref : rank index of the "10th contract" reference.
    ma_window : full-window length for z-scores and correlations.
    days_per_year : annualization constant for roll yields.
    """

    def __init__(
        self,
        n_contracts: int = N_CONTRACTS_DEFAULT,
        far_start: int = FAR_START_DEFAULT,
        far_ref: int = FAR_REF_DEFAULT,
        ma_window: int = MA_WINDOW_DEFAULT,
        days_per_year: int = DAYS_PER_YEAR_DEFAULT,
    ) -> None:
        if n_contracts < 6:
            raise ValueError(f"n_contracts must be >= 6, got {n_contracts}")
        if not (2 <= far_start < far_ref < n_contracts):
            raise ValueError(
                f"need 2 <= far_start < far_ref < n_contracts: "
                f"({far_start}, {far_ref}, {n_contracts})")
        if ma_window < 2 or days_per_year <= 0:
            raise ValueError(f"bad window/period knobs: {ma_window}, "
                             f"{days_per_year}")
        self.n_contracts = int(n_contracts)
        self.far_start = int(far_start)
        self.far_ref = int(far_ref)
        self.ma_window = int(ma_window)
        self.days_per_year = int(days_per_year)


def _rolling_corr(a: np.ndarray, b: np.ndarray, window: int) -> np.ndarray:
    """Trailing Pearson correlation of two series over a strict full window."""
    sa = pd.Series(a.astype(float))
    sb = pd.Series(b.astype(float))
    return sa.rolling(int(window), min_periods=int(window)).corr(
        sb).to_numpy(dtype=np.float64)


def family_curve_frame_i5(
    contracts: Mapping[str, pd.DataFrame],
    cfg: I5Config | None = None,
) -> pd.DataFrame:
    """I5_* values for one family, one row per completed trading day.

    ``contracts`` : ``{SECID: daily_frame}`` of a single family (raw frames are
    normalised inside).  Row ``t`` = the I5 values known after the close of
    day ``t``; ranks are picked by the OPENPOSITION of day ``t`` (the OI of a
    later day is never read).  A decision at ``D`` consumes the last row with
    ``day < D`` via ``attach_curve_to_labels``.  Missing far contracts yield
    NaN on their features (no row is dropped).

    Columns: ``day`` + :data:`I5_FEATURES`.
    """
    cfg = cfg if cfg is not None else I5Config()
    n_contracts = cfg.n_contracts
    far_start = cfg.far_start
    ma_window = cfg.ma_window
    days_per_year = cfg.days_per_year

    norm: dict[str, pd.DataFrame] = {
        sid: _normalize_daily(df) for sid, df in (contracts or {}).items()
        if df is not None and len(df)
    }
    if not norm:
        return pd.DataFrame(columns=I5_FRAME_COLUMNS)

    expiry = {sid: e for sid, df in norm.items()
              if (e := _expiry_of_df(df)) is not None}
    secids = sorted(norm)                       # deterministic (SECID asc)
    days = np.sort(np.unique(np.concatenate([
        norm[sid]["TRADEDATE"].astype("datetime64[ns]").to_numpy()
        for sid in secids])))
    n_days = len(days)
    n_sec = len(secids)

    # wide matrices (day x contract)
    wide: dict[str, np.ndarray] = {}
    for col in ("CLOSE", "OPENPOSITION"):
        w = np.full((n_days, n_sec), np.nan, dtype=np.float64)
        for j, sid in enumerate(secids):
            dts = norm[sid]["TRADEDATE"].to_numpy(dtype="datetime64[ns]")
            pos = np.searchsorted(days, dts, side="left")
            w[pos, j] = norm[sid][col].to_numpy(dtype=np.float64)
        wide[col] = w

    # per-day rank: descending OI, NaN last; stable => OI ties by SECID asc
    with np.errstate(invalid="ignore"):
        order = np.argsort(-wide["OPENPOSITION"], axis=1, kind="stable")
    k = min(int(n_contracts), n_sec)
    top = order[:, :k]
    rows = np.arange(n_days)[:, None]
    rank_close = [wide["CLOSE"][rows, top[:, r:r + 1]].ravel()
                  for r in range(k)]
    rank_oi = [wide["OPENPOSITION"][rows, top[:, r:r + 1]].ravel()
               for r in range(k)]

    # per-rank dte (calendar days t -> expiry of the rank-r contract)
    exp_ord = np.array(
        [_day_ordinal(expiry[s]) if s in expiry else 0 for s in secids],
        dtype=np.int64)
    day_ord = np.array([_day_ordinal(d) for d in days], dtype=np.int64)
    dte_r = np.stack(
        [(exp_ord[top[:, r]] - day_ord).astype(np.float64) for r in range(k)],
        axis=1)

    F0 = rank_close[0]
    f0_pos = np.isfinite(F0) & (F0 != 0)
    # last finite price rank per day
    Fmat = np.stack(rank_close, axis=1)          # (n_days, k)
    finite_price = np.isfinite(Fmat)
    k_last = np.where(finite_price.any(axis=1),
                      np.max(np.where(finite_price, np.arange(k), -1), axis=1),
                      -1).astype(np.int64)        # -1 when no finite price

    def _at(F_r: np.ndarray) -> np.ndarray:
        return np.where(np.isfinite(F_r), F_r, np.nan)

    F_far_start = _at(rank_close[far_start]) if far_start < k \
        else np.full(n_days, np.nan)
    F_far_ref = _at(rank_close[cfg.far_ref]) if cfg.far_ref < k \
        else np.full(n_days, np.nan)
    # the last finite-price value (per day)
    F_last = np.full(n_days, np.nan)
    dte_last = np.full(n_days, np.nan)
    ok_last = k_last >= far_start
    take_last = np.clip(k_last, 0, k - 1)
    F_last[ok_last] = Fmat[ok_last, take_last[ok_last]]
    dte_last[ok_last] = dte_r[ok_last, take_last[ok_last]]
    dte_last[~ok_last] = np.nan

    out = pd.DataFrame(index=np.arange(n_days))
    out["day"] = pd.to_datetime(days).normalize()

    # --- far slopes ---------------------------------------------------------
    def _basis(F_r: np.ndarray) -> np.ndarray:
        return np.where(f0_pos & np.isfinite(F_r),
                        _safe_ratio(F_r, F0) - 1.0, np.nan)

    s5 = _basis(F_far_start)
    s6 = _basis(rank_close[5]) if k > 5 else np.full(n_days, np.nan)
    s10 = _basis(F_far_ref)
    s_far = _basis(F_last)
    out["i5_basis_5"] = s5
    out["i5_basis_6"] = s6
    out["i5_basis_10"] = s10
    out["i5_basis_far"] = s_far

    def _roll_yield(F_r: np.ndarray, dte_rr: np.ndarray) -> np.ndarray:
        dte_ok = np.isfinite(dte_rr) & (dte_rr > 0) & np.isfinite(F_r) & f0_pos
        with np.errstate(divide="ignore", invalid="ignore"):
            ann = _log_ratio(F_r, F0) * days_per_year / np.where(
                dte_ok, dte_rr, np.nan)
        return np.where(dte_ok, ann, np.nan)

    out["i5_roll_yield_far5"] = _roll_yield(
        F_far_start, dte_r[:, far_start]) if far_start < k \
        else np.full(n_days, np.nan)
    out["i5_roll_yield_far"] = _roll_yield(F_last, dte_last)
    out["i5_dte_span"] = np.where(np.isfinite(dte_last) & np.isfinite(dte_r[:, 0]),
                                  dte_last - dte_r[:, 0], np.nan)

    # --- dispersion / shape -------------------------------------------------
    def _cv(M: np.ndarray) -> np.ndarray:
        """CV of a (n_days, k) matrix per row (>=2 finite values)."""
        with np.errstate(invalid="ignore"):
            mu = np.nanmean(M, axis=1)
            sd = np.nanstd(M, axis=1)
            nv = np.sum(np.isfinite(M), axis=1)
        out = np.full(n_days, np.nan)
        ok = (nv >= 2) & np.isfinite(mu) & (mu != 0) & np.isfinite(sd)
        out[ok] = sd[ok] / np.abs(mu[ok])
        return out

    with np.errstate(invalid="ignore"):
        mu_price = np.nanmean(Fmat, axis=1)
        med_price = np.nanmedian(Fmat, axis=1)
        sd_price = np.nanstd(Fmat, axis=1)
        nv_price = np.sum(finite_price, axis=1)
    out["i5_cv_price"] = _cv(Fmat)
    out["i5_cv_oi"] = _cv(np.stack(rank_oi, axis=1))
    skew = np.full(n_days, np.nan)
    ok_sk = (nv_price >= 3) & np.isfinite(sd_price) & (sd_price > 0) \
        & np.isfinite(mu_price) & np.isfinite(med_price)
    skew[ok_sk] = (mu_price[ok_sk] - med_price[ok_sk]) / sd_price[ok_sk]
    out["i5_skew_price"] = skew

    F1 = _at(rank_close[1]) if k > 1 else np.full(n_days, np.nan)
    F5 = _at(rank_close[5]) if k > 5 else np.full(n_days, np.nan)
    out["i5_curvature_far"] = np.where(
        f0_pos, _safe_ratio(F0 - F1 - F_far_start + F5, F0), np.nan)
    # continuation of the slope 0-th -> far_start beyond far_start -> last
    denom = F_far_start - F0
    num = F_last - F_far_start
    out["i5_slope_far_vs_mid"] = np.where(
        np.isfinite(denom) & (denom != 0) & np.isfinite(num) & f0_pos,
        _safe_ratio(num, denom), np.nan)

    # --- OI profile of the far tail -----------------------------------------
    oi_mat = np.stack(rank_oi, axis=1)           # (n_days, k)
    with np.errstate(invalid="ignore"):
        oi_tot = np.nansum(np.where(np.isfinite(oi_mat), oi_mat, 0.0), axis=1)
    has_far = k > far_start
    if has_far:
        far_oi = oi_mat[:, far_start:]
        far_mask = np.isfinite(far_oi)
        with np.errstate(invalid="ignore"):
            far_sum = np.nansum(np.where(far_mask, far_oi, 0.0), axis=1)
            far_tot = np.nansum(np.where(far_mask, far_oi, 0.0), axis=1)
            hhi_far = np.nansum(
                np.where(far_mask,
                         (far_oi / np.maximum(far_tot[:, None], 1.0)) ** 2, 0.0),
                axis=1)
            far_n = far_mask.sum(axis=1)
    else:
        flat_nan = np.full(n_days, np.nan)
        far_sum = far_tot = flat_nan
        hhi_far = flat_nan
        far_n = np.zeros(n_days, dtype=np.int64)
    tot_ok = np.isfinite(oi_tot) & (oi_tot != 0) & (far_n > 0)
    out["i5_oi_far_share"] = np.where(
        tot_ok, _safe_ratio(far_sum, oi_tot), np.nan)
    out["i5_oi_far_front_ratio"] = np.where(
        tot_ok, _safe_ratio(far_sum, rank_oi[0]), np.nan)
    out["i5_oi_hhi_far"] = np.where(
        (far_n > 0) & (far_tot > 0) & np.isfinite(hhi_far), hhi_far, np.nan)
    oi_finite = np.isfinite(oi_mat).sum(axis=1)
    out["i5_oi_depth_share"] = oi_finite.astype(float) / float(n_contracts)
    if has_far:
        out["i5_oi_total_rank5"] = np.where(
            tot_ok, _safe_ratio(rank_oi[far_start], oi_tot), np.nan)
    else:
        out["i5_oi_total_rank5"] = np.full(n_days, np.nan)

    # --- co-variation --------------------------------------------------------
    # per-rank day-over-day log returns (rolling-rank convention, PIT)
    logF = np.full((n_days, k), np.nan)
    np.log(Fmat, out=logF, where=np.isfinite(Fmat) & (Fmat > 0))
    lret = logF[1:] - logF[:-1]                   # (n_days-1, k)
    lret_full = np.full((n_days, k), np.nan)
    lret_full[1:] = lret
    with np.errstate(invalid="ignore"):
        ret_cs = np.nanstd(lret_full, axis=1)
    out["i5_ret_cs_std"] = ret_cs

    def _corr(r1: int, r2: int) -> np.ndarray:
        if r1 >= k or r2 >= k:
            return np.full(n_days, np.nan)
        return _rolling_corr(lret_full[:, r1], lret_full[:, r2], ma_window)

    out["i5_corr_1_4"] = _corr(1, far_start)
    # corr_1_far / corr_4_far: fixed near rank vs the day's *last* finite rank
    # (per-day label, so the far series is built by looking up each day's own
    # last-rank column -- the "rolling last-rank portfolio" convention).
    out["i5_corr_1_far"] = _corr_from_last(1, lret_full, k_last,
                                           far_start, ma_window)
    out["i5_corr_4_far"] = _corr_from_last(far_start, lret_full, k_last,
                                           far_start + 1, ma_window)

    # --- level / slope z-scores ---------------------------------------------
    out["i5_far_basis_z"] = _zscore(s_far, ma_window, ma_window)
    oiw_all = np.where(tot_ok, np.nansum(
        np.where(np.isfinite(Fmat) & np.isfinite(oi_mat),
                 Fmat * oi_mat, 0.0), axis=1) / np.maximum(oi_tot, 1.0), np.nan)
    out["i5_mid_oiw_z"] = _zscore(
        np.where(oiw_all > 0, np.log(np.maximum(oiw_all, 1e-12)), np.nan),
        ma_window, ma_window)
    out["i5_slope_z"] = _zscore(s_far, ma_window, ma_window)

    return out[I5_FRAME_COLUMNS].reset_index(drop=True)


def _corr_from_last(
    r_ref: int, lret_full: np.ndarray, k_last: np.ndarray,
    min_r: int, window: int) -> np.ndarray:
    """Rolling correlation of rank ``r_ref`` with the day's last finite rank.

    ``lret_full`` : (n_days, k) per-rank log-return matrix (NaN absent).
    ``k_last`` : per-day last finite rank (no finite rank -> -1).  The "far"
    series ``v_far[i] = lret_full[i, k_last[i]]`` is a per-day-labeled
    last-rank portfolio series (a rank that shifts across days is the
    conventional rolling-rank approximation, PIT-safe).  ``min_r`` excludes
    last ranks that are not really "far" for the chosen reference.
    """
    n_days, k = lret_full.shape
    out = np.full(n_days, np.nan, dtype=np.float64)
    if r_ref >= k or window < 2:
        return out
    far = np.full(n_days, np.nan, dtype=np.float64)
    ok = (k_last >= min_r) & (k_last < k)
    idx = np.clip(k_last, 0, k - 1)
    far[ok] = lret_full[ok, idx[ok]]
    ref = pd.Series(lret_full[:, r_ref].astype(float))
    far_s = pd.Series(far.astype(float))
    with np.errstate(invalid="ignore"):
        corr = ref.rolling(int(window), min_periods=int(window)).corr(
            far_s).to_numpy(dtype=np.float64)
    return np.where(np.isfinite(corr), corr, np.nan).astype(np.float64)


def build_all_family_frames_i5(
    lake: Mapping[str, pd.DataFrame],
    config: UniverseV2Config,
    cfg: I5Config | None = None,
) -> dict[str, pd.DataFrame]:
    """Per-asset :func:`family_curve_frame_i5` for every family of ``config``.

    ``lake`` : merged daily lake (``{SECID: daily_frame}``); every contract
    owned by a family is used -- the full curve, not only the front.
    """
    frames: dict[str, pd.DataFrame] = {}
    for fam in config.families:
        fam_contracts = {
            sid: df for sid, df in lake.items()
            if family_of_secid(sid, config) == fam.asset
            and df is not None and len(df)
        }
        frames[fam.asset] = family_curve_frame_i5(fam_contracts, cfg)
    return frames


__all__ = [
    "I5_FEATURES", "I5_SCHEMA", "I5_FRAME_COLUMNS", "I5Config",
    "N_CONTRACTS_DEFAULT", "FAR_START_DEFAULT", "FAR_REF_DEFAULT",
    "MA_WINDOW_DEFAULT", "DAYS_PER_YEAR_DEFAULT", "PROJECT_ROOT",
    "DEFAULT_FEATURES_I5_YAML", "family_curve_frame_i5",
    "build_all_family_frames_i5",
]
