"""W2 (PLAN-20261206 SS2): PIT drift features for side-selection pairs.

Decision day ``D`` = the pair's ``day``. Every feature uses only data
``<= D-1`` (last completed trading day strictly before ``D``):

- **contract-level** (computed on the pair's own front contract daily series
  ``TRADEDATE <= D-1``): ATR%, 5/21/63-day momentum in ATR units, volatility
  adjusted trend, 21-day corridor position;
- **family-level** (attached as-of ``D-1`` via ``searchsorted(day < D)``, the
  same PIT rule as the committed C/K blocks): carry rank / roll yield / z,
  basis slope of the front..3rd curve, ``k_curvature``/``k_basis_3``/
  ``k_steepness_4``, ``dte_front``, cross-sectional 21d momentum, FX proxies
  (front 21d momentum of Si/EU/CR -- the currency families).

Missing data propagates as NaN (no row drops, no imputation here). The only
difference from the committed F2/F3/F4 stores: this module is scoped to the
*side* frames (pairs) and adds the drift set; the heavy family frames are
recomputed with the same pure builders (``family_carry_frame`` /
``family_curve_frame``) so C/K values are identical to the committed stores.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from nn_robot.data.features_v3 import (
    CarryV3Config,
    family_carry_frame,
)
from nn_robot.data.features_v4 import (
    family_curve_frame,
)
from nn_robot.data.labels import atr_wilder

# ---------------------------------------------------------------------------
# Column schema (fixed order => deterministic artefact bytes)
# ---------------------------------------------------------------------------

# 18 drift features, all PIT <= D-1.
DRIFT_RAW_FEATURES: list[str] = [
    # contract-level (own daily series)
    "atr_pct",                 # Wilder ATR(14)/CLOSE at the last bar <= D-1
    "mom_5_atr",               # (C_t - C_{t-5}) / ATR_t
    "mom_21_atr",              # (C_t - C_{t-21}) / ATR_t
    "mom_63_atr",              # (C_t - C_{t-63}) / ATR_t
    "vol_adj_trend",           # (C_t - SMA21_t) / ATR_t
    "corr_pos_21",             # (C_t - min21) / (max21 - min21) in [0,1]
    # family-level (as-of D-1) -- C block
    "carry_rank",              # cross-sectional carry rank, [0,1]
    "roll_yield_ann",          # annualised roll yield
    "carry_z_252",             # z of roll yield over 252d
    "basis_slope",             # (F3-F1)/(F2-F1) curve slope front..3rd
    "dte_front",               # days to expiry of the front contract
    # family-level (as-of D-1) -- K block (curve shape)
    "k_curvature",             # (F0 - 2F1 + F2)/F0
    "k_basis_3",               # F2/F0 - 1
    "k_steepness_4",           # (F3-F0)/(F1-F0)
    # family-level (as-of D-1) -- cross-section / FX
    "cross_mom_21",            # own family 21d front return - cross median
    "fx_si_mom_21",            # Si (USD) front 21d return
    "fx_eu_mom_21",            # EU (EUR) front 21d return
    "fx_cr_mom_21",            # CR (CNY) front 21d return
]

DRIFT_SCHEMA: list[str] = ["contract_id", "day", *DRIFT_RAW_FEATURES]

# FX proxy families (currency assets present in the universe V2 config).
FX_PROXY_ASSETS: tuple[str, ...] = ("Si", "EU", "CR")
CROSS_MOM_MIN_FAMILIES: int = 5
TREND_SMA: int = 21
MOM_WINDOWS: tuple[int, ...] = (5, 21, 63)
CONTRACT_FEATURE_COLS: list[str] = [
    "atr_pct", "mom_5_atr", "mom_21_atr", "mom_63_atr",
    "vol_adj_trend", "corr_pos_21",
]

# ---------------------------------------------------------------------------
# Contract-level daily features (vectorised, pure)
# ---------------------------------------------------------------------------


def _normalize_daily_bars(daily: pd.DataFrame) -> pd.DataFrame:
    """Trading-day bars: numeric OHLC, drop NaN/zero-close rows, dedupe dates."""
    if not isinstance(daily, pd.DataFrame):
        raise TypeError(f"daily must be a pandas DataFrame, got {type(daily)!r}")
    out = daily[["TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE"]].copy()
    for col in ("OPEN", "HIGH", "LOW", "CLOSE"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out[out["CLOSE"] > 0.0]
    out["TRADEDATE"] = pd.to_datetime(out["TRADEDATE"], errors="coerce")
    out = out.dropna(subset=["TRADEDATE"])
    out = out.drop_duplicates(subset=["TRADEDATE"], keep="first")
    return out.sort_values("TRADEDATE").reset_index(drop=True)


def contract_daily_features(
    daily: pd.DataFrame,
    *,
    atr_period: int = 14,
    trend_sma: int = TREND_SMA,
    mom_windows: Sequence[int] = MOM_WINDOWS,
) -> pd.DataFrame:
    """Per-``TRADEDATE`` drift features of a single contract's daily series.

    Returns a DataFrame indexed by ``TRADEDATE`` (datetime64[ns]) with columns
    :data:`CONTRACT_FEATURE_COLS`. All values at row ``t`` use only bars
    ``<= t`` (the windows are trailing), so attaching row ``t`` to a decision
    ``D`` with ``t < D`` is strictly PIT. Empty/too-short series yield NaN
    (no rows dropped).
    """
    bars = _normalize_daily_bars(daily)
    n = len(bars)
    dates = bars["TRADEDATE"].to_numpy(dtype="datetime64[ns]")
    out = pd.DataFrame(index=pd.DatetimeIndex(dates))
    if n == 0:
        for c in CONTRACT_FEATURE_COLS:
            out[c] = np.full(0, np.nan, dtype=float)
        return out

    close = bars["CLOSE"].to_numpy(dtype=float)
    atr = atr_wilder(bars, int(atr_period))
    atr_val = atr["atr"].to_numpy(dtype=float)
    lp = np.log(close)
    # ATR in price units at t (NaN where ATR undefined)
    safe_atr = np.where(np.isfinite(atr_val) & (atr_val > 0.0), atr_val, np.nan)

    out["atr_pct"] = np.where(np.isfinite(close) & (close > 0.0), atr_val / close, np.nan)

    for k in mom_windows:
        log_k = np.full(n, np.nan, dtype=float)
        if n > int(k):
            log_k[int(k):] = lp[int(k):] - lp[:-int(k)]
        # momentum in ATR units: price move over k days / ATR today
        out[f"mom_{k}_atr"] = (np.exp(log_k) - 1.0) * close / safe_atr

    # volatility-adjusted trend: distance of close from SMA in ATR units
    sma = pd.Series(close).rolling(int(trend_sma), min_periods=2).mean().to_numpy()
    out["vol_adj_trend"] = (close - sma) / safe_atr

    # 21-day corridor position
    lo_21 = pd.Series(close).rolling(int(trend_sma), min_periods=2).min().to_numpy()
    hi_21 = pd.Series(close).rolling(int(trend_sma), min_periods=2).max().to_numpy()
    rng = hi_21 - lo_21
    with np.errstate(divide="ignore", invalid="ignore"):
        pos = np.where(np.isfinite(rng) & (rng > 0.0), (close - lo_21) / rng, np.nan)
    out["corr_pos_21"] = np.clip(pos, 0.0, 1.0)
    return out[CONTRACT_FEATURE_COLS]


# ---------------------------------------------------------------------------
# Family-level PIT attach (as-of D-1, searchsorted side='left' - 1)
# ---------------------------------------------------------------------------


def build_family_front_frame(
    lake: Mapping[str, pd.DataFrame],
    asset_map: Mapping[str, str],
    *,
    carry_cfg: CarryV3Config | None = None,
) -> pd.DataFrame:
    """Per-family completed-day table with drift-relevant family signals.

    Reuses :func:`family_carry_frame` (C block) and :func:`family_curve_frame`
    (K/S block) so the C/K columns are identical to the committed stores.
    Adds ``front_mom_21`` (21d log-return of ``F_front``, trailing) and
    ``front_ret_5/21/63`` for the FX proxies and cross-sectional momentum.

    Columns: day + [asset, secid_front, F_front, *C carry columns not present
    twice*, plus curve k_* and the front-return columns].
    """
    cfg = carry_cfg if carry_cfg is not None else CarryV3Config()
    per_family: list[pd.DataFrame] = []
    for asset in sorted(asset_map.values()):
        fam_contracts = {
            sid: df for sid, df in lake.items()
            if asset_map.get(sid) == asset and df is not None and len(df)
        }
        cf = family_carry_frame(fam_contracts, cfg)
        kv = family_curve_frame(
            fam_contracts, n_contracts=4, ma_window=21, days_per_year=365)
        if len(cf) == 0:
            continue
        day = pd.to_datetime(cf["day"]).dt.normalize()
        ff = pd.DataFrame({
            "day": day,
            "asset": asset,
            "secid_front": cf["secid_front"].astype(str),
            "F_front": pd.to_numeric(cf["F_front"], errors="coerce"),
            "roll_yield_ann": pd.to_numeric(cf["roll_yield_ann"], errors="coerce"),
            "carry_z_252": pd.to_numeric(cf["carry_z_252"], errors="coerce"),
            "basis_slope": pd.to_numeric(cf["basis_slope"], errors="coerce"),
            "dte_front": pd.to_numeric(cf["dte_front"], errors="coerce"),
        })
        if len(kv):
            kv_day = pd.to_datetime(kv["day"]).dt.normalize()
            kv_idx = kv.set_index(kv_day)
            for col in ("k_curvature", "k_basis_3", "k_steepness_4"):
                s = pd.Series(pd.to_numeric(kv[col], errors="coerce").to_numpy(),
                              index=kv_idx.index)
                ff[col] = ff["day"].map(s).to_numpy(dtype=float)
        else:
            for col in ("k_curvature", "k_basis_3", "k_steepness_4"):
                ff[col] = np.nan
        # front continuous returns (trailing)
        f = ff["F_front"].to_numpy(dtype=float)
        lp = np.log(f)
        n = len(lp)
        r5 = np.full(n, np.nan, dtype=float)
        r21 = np.full(n, np.nan, dtype=float)
        r63 = np.full(n, np.nan, dtype=float)
        if n > 5:
            r5[5:] = lp[5:] - lp[:-5]
        if n > 21:
            r21[21:] = lp[21:] - lp[:-21]
        if n > 63:
            r63[63:] = lp[63:] - lp[:-63]
        ff["front_ret_5"] = r5
        ff["front_ret_21"] = r21
        ff["front_ret_63"] = r63
        ff["front_mom_21"] = r21
        per_family.append(ff)

    if not per_family:
        return pd.DataFrame()
    out = pd.concat(per_family, ignore_index=True)
    out["day"] = pd.to_datetime(out["day"]).dt.normalize()
    out = out.sort_values(["asset", "day"], kind="stable").reset_index(drop=True)
    return out


def _day_xs_median(table: pd.DataFrame, col: str) -> pd.Series:
    """Cross-sectional median of ``col`` per day over assets (min-families gate)."""
    grp = table.groupby("day")[col]
    med = grp.median()
    cnt = grp.count()
    med[cnt < CROSS_MOM_MIN_FAMILIES] = np.nan
    return med


def attach_family_features(
    pairs: pd.DataFrame,
    family_table: pd.DataFrame,
    *,
    fxs: Sequence[str] = FX_PROXY_ASSETS,
) -> pd.DataFrame:
    """Attach family-level drift features (as-of day < D) to the side pairs.

    For each pair's ``(asset, day)`` the last family-table row with
    ``day < D`` is used (searchsorted side='left' - 1). Adds
    :data:`DRIFT_RAW_FEATURES[6:]` to ``pairs``; rows == len(pairs).
    """
    n = len(pairs)
    out = pairs[["contract_id", "day", "asset"]].copy()
    pday = (pd.to_datetime(pairs["day"], errors="coerce").dt.normalize()
            .astype("datetime64[ns]").to_numpy())
    fday = family_table["day"].to_numpy(dtype="datetime64[ns]")
    fasset = family_table["asset"].astype(str).to_numpy()

    fam_cols = [
        "roll_yield_ann", "carry_z_252", "basis_slope", "dte_front",
        "k_curvature", "k_basis_3", "k_steepness_4",
    ]
    result: dict[str, np.ndarray] = {}
    for c in DRIFT_RAW_FEATURES[6:]:
        result[c] = np.full(n, np.nan, dtype=float)

    xs_med = _day_xs_median(family_table, "front_ret_21").to_frame("cross_med")["cross_med"]
    xs_med_days = xs_med.index.to_numpy(dtype="datetime64[ns]")
    xs_med_vals = xs_med.to_numpy(dtype=float)

    # per-(fx family) lookup: as-of front_ret_21 per day
    fx_lookup: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for fx in fxs:
        fx_mask = fasset == fx
        if not fx_mask.any():
            continue
        fx_days = fday[fx_mask]
        fx_vals = family_table["front_ret_21"].to_numpy(dtype=float)[fx_mask]
        fx_lookup[fx] = (fx_days, fx_vals)

    for asset in pd.unique(fasset):
        mask = (pairs["asset"].astype(str) == asset).to_numpy()
        if not mask.any():
            continue
        fm = fasset == asset
        fd = fday[fm]
        base_pos = np.searchsorted(fd, pday[mask], side="left") - 1
        ok = base_pos >= 0
        pos = base_pos[ok]
        rows = np.flatnonzero(mask)[ok]

        # direct value arrays (family-table rows of this asset, in index order)
        ts = np.flatnonzero(fm)
        for c in fam_cols:
            arr = family_table[c].to_numpy(dtype=float)[ts]
            out_c = result[c]
            if len(pos):
                out_c[rows] = np.where(pos <= len(arr) - 1, arr[np.clip(pos, 0, len(arr) - 1)], np.nan)
                out_c[rows] = np.where(np.isfinite(pos), out_c[rows], np.nan)

        # cross-sectional momentum (own - cross median at as-of day)
        own_r21 = family_table["front_ret_21"].to_numpy(dtype=float)[ts]
        for r, p in zip(rows, pos):
            if p > len(own_r21) - 1:
                result["cross_mom_21"][r] = np.nan
                continue
            own = own_r21[p]
            d = fd[p]
            k = int(np.searchsorted(xs_med_days, d, side="right")) - 1
            cross = xs_med_vals[k] if k >= 0 else np.nan
            result["cross_mom_21"][r] = (own - cross) if (np.isfinite(own) and
                                                           np.isfinite(cross)) else np.nan

        # FX proxies: currency family's front_ret_21 at the as-of day (<= d)
        for fx, (fx_days, fx_vals) in fx_lookup.items():
            colname = f"fx_{fx.lower()}_mom_21"
            for r, p in zip(rows, pos):
                if p > len(own_r21) - 1:
                    continue
                d = fd[p]
                k = int(np.searchsorted(fx_days, d, side="right")) - 1
                if k >= 0:
                    result[colname][r] = fx_vals[k]

    # carry_rank from the rank frame (C block, as-of D-1)
    rank = _cross_sectional_rank_values(family_table)
    for asset in pd.unique(fasset):
        mask = (pairs["asset"].astype(str) == asset).to_numpy()
        if not mask.any():
            continue
        fm = fasset == asset
        fd = fday[fm]
        ts = np.flatnonzero(fm)
        rv = rank[ts]
        pos = np.searchsorted(fd, pday[mask], side="left") - 1
        rows = np.flatnonzero(mask)[pos >= 0]
        pos_ok = pos[pos >= 0]
        if len(rows):
            result["carry_rank"][rows] = rv[np.clip(pos_ok, 0, len(rv) - 1)]

    for c in DRIFT_RAW_FEATURES[6:]:
        out[c] = result[c]
    return out[["contract_id", "day", *DRIFT_RAW_FEATURES[6:]]]


def _cross_sectional_rank_values(family_table: pd.DataFrame) -> np.ndarray:
    """Cross-sectional rank [0,1] of roll_yield_ann per family-table day.

    Returns a float array (same length/order as ``family_table``) with NaN
    where fewer than two families have a valid value that day.
    """
    g = family_table.groupby("day")["roll_yield_ann"]
    rank = g.rank(method="average")
    cnt = g.transform("count")
    valid = family_table["roll_yield_ann"].notna()
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(valid & (cnt > 1), (rank - 1.0) / (cnt - 1.0), np.nan)
    return out.astype(float)


def attach_contract_features(
    pairs: pd.DataFrame,
    lake: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Attach contract-level drift features (section 1-6) to the pairs.

    For each pair the own front contract's daily features are attached at the
    last bar strictly before ``D`` (``TRADEDATE < D``). Missing contracts/NaN
    propagate; rows == len(pairs)."""
    n = len(pairs)
    out = pairs[["contract_id", "day"]].copy()
    for c in CONTRACT_FEATURE_COLS:
        out[c] = np.full(n, np.nan, dtype=float)

    pday = (pd.to_datetime(pairs["day"], errors="coerce").dt.normalize()
            .astype("datetime64[ns]").to_numpy())
    pcontract = pairs["contract_id"].astype(str).to_numpy()

    for cid in pd.unique(pcontract):
        mask = pcontract == cid
        daily = lake.get(cid)
        if daily is None:
            continue
        feats = contract_daily_features(daily)
        if len(feats) == 0:
            continue
        fd = feats.index.to_numpy(dtype="datetime64[ns]")
        pos = np.searchsorted(fd, pday[mask], side="left") - 1
        ok = pos >= 0
        if not ok.any():
            continue
        vals = {c: feats[c].to_numpy(dtype=float) for c in CONTRACT_FEATURE_COLS}
        for c in CONTRACT_FEATURE_COLS:
            arr = vals[c]
            out.loc[mask, c] = np.where(ok, arr[np.clip(pos, 0, len(arr) - 1)], np.nan)
    return out[["contract_id", "day", *CONTRACT_FEATURE_COLS]]


def build_drift_frame(
    pairs: pd.DataFrame,
    lake: Mapping[str, pd.DataFrame],
    asset_map: Mapping[str, str],
    *,
    carry_cfg: CarryV3Config | None = None,
    fxs: Sequence[str] = FX_PROXY_ASSETS,
) -> pd.DataFrame:
    """Full drift store for the side pairs (schema :data:`DRIFT_SCHEMA`).

    ``pairs`` must carry ``contract_id``/``day``/``asset``. Contract features
    come from the own front contract's daily series (``TRADEDATE < D``);
    family features are attached as-of ``D-1`` via :func:`attach_family_features`.
    Rows == len(pairs); NaN propagates (no drops).
    """
    if pairs.empty:
        return pd.DataFrame(columns=DRIFT_SCHEMA)
    need = {"contract_id", "day", "asset"}
    if not need.issubset(pairs.columns):
        raise ValueError(f"pairs must have columns {sorted(need)}, got {list(pairs.columns)}")

    cfeats = attach_contract_features(pairs, lake)[["contract_id", "day", *CONTRACT_FEATURE_COLS]]
    fam = build_family_front_frame(lake, asset_map, carry_cfg=carry_cfg)
    ffeats = attach_family_features(pairs, fam, fxs=fxs)

    out = pairs[["contract_id", "day"]].merge(
        cfeats, on=["contract_id", "day"], how="left", suffixes=("", "_c"))
    out = out.merge(ffeats, on=["contract_id", "day"], how="left", suffixes=("", "_f"))
    out = out[DRIFT_SCHEMA]
    out["day"] = pd.to_datetime(out["day"]).dt.strftime("%Y-%m-%d")
    return out


def validate_drift_frame(frame: pd.DataFrame) -> None:
    """Invariants of the drift artifact: schema, day-key unique, no test rows."""
    if list(frame.columns) != DRIFT_SCHEMA:
        raise ValueError(f"drift schema mismatch:\n  got  {list(frame.columns)}\n  want {DRIFT_SCHEMA}")
    if frame.empty:
        raise ValueError("drift frame is empty")
    if len(frame) != frame.groupby(["contract_id", "day"]).ngroups:
        raise ValueError("duplicate (contract_id, day) in drift frame")
    if not set(pd.unique(frame["day"])).issubset(
            {d for d in frame["day"] if d <= "2025-09-26"}):
        raise ValueError("drift frame contains test rows (day > 2025-09-26)")


__all__ = [
    "DRIFT_RAW_FEATURES", "DRIFT_SCHEMA", "CONTRACT_FEATURE_COLS",
    "FX_PROXY_ASSETS", "CROSS_MOM_MIN_FAMILIES",
    "contract_daily_features", "build_family_front_frame",
    "attach_contract_features", "attach_family_features", "build_drift_frame",
    "validate_drift_frame",
]
