"""F4/v1 settlement/OI-flow ``S_*`` and curve 3rd/4th ``K_*`` feature blocks (W1).

Built from the **already-downloaded** v3 daily lake (11-column
``DAILY_HISTORY_COLUMNS`` with ``SETTLEPRICE`` / ``WAPRICE`` / ``NUMTRADES`` /
``OPENPOSITIONVALUE``), merged with v1/v2 later-wins so every label front keeps
full history. One row per ``(family, completed trading day t)`` = the S/K values
known after ``t``'s close. A decision at ``D`` uses the last family row with
``day < D`` (``<= D-1`` only); substituting future days never changes the value
at ``D`` (PIT, covered by the harness's PIT tests).

Curve ranks (consistent with the C block, ``features_v3.family_carry_frame``):
on each completed day ``t`` the family's contracts are ranked by
``(OPENPOSITION desc, SECID asc)`` read at ``t``; rank 0 = front, 1 = next,
2 = 3rd, 3 = 4th (``n_contracts = 4``). Every function in this module is pure
(I/O and RNG live in the CLIs only).

Formulas (also documented in ``configs/features_v4.yaml``)
----------------------------------------------------------
On a completed day ``t`` (``F_r``/``OI_r``/``ST_r``/``W_r``/``NT_r``/``OPV_r`` =
CLOSE/OPENPOSITION/SETTLEPRICE/WAPRICE/NUMTRADES/OPENPOSITIONVALUE of rank
``r``, ``dte`` = calendar days ``t``->front expiry, ``oi_tot = sum_r OI_r``):

S_* (settlement / OI-flow pressure over the curve):
- ``s_settle_dev_f1   = settle/front close - 1``          (late-session pressure)
- ``s_settle_ret_f1   = settle(t)/settle(t-1) - 1``
- ``s_oi_flow_f1..f3  = OI_r(t)/OI_r(t-1) - 1``          (r = front/next/3rd)
- ``s_oi_hhi          = sum_r (OI_r/oi_tot)^2``          (curve OI concentration)
- ``s_front_share     = OI_0/oi_tot``
- ``s_wap_dev_f1      = wap/front close - 1``            (VWAP vs close)
- ``s_ntrades_rel_f1  = NT_0 / mean21(NT_0) - 1``
- ``s_opv_ret_f1      = OPV_0(t)/OPV_0(t-1) - 1``        (money-at-stake flow)
- ``s_roll_pressure   = (OI_1 - OI_0)/OI_0``             (roll out of front)
- z-scores (trailing 21 completed days, current value included):
  ``s_settle_dev_z_f1``, ``s_oi_flow_z_f1``, ``s_roll_pressure_z``

K_* (3rd/4th contract of the curve + curvature/OIW):
- ``oiw_mid = sum_r OI_r*F_r / oi_tot``
- ``k_mid_oiw_rel     = oiw_mid/front - 1``
- ``k_mid_oiw_ret     = oiw_mid(t)/oiw_mid(t-1) - 1``
- ``k_curvature       = (F_0 - 2 F_1 + F_2)/F_0``        (front..3rd 2nd diff)
- ``k_curvature_4     = (F_0 - F_1 - F_2 + F_3)/F_0``    (front..4th skew)
- ``k_roll_yield_f3/f4 = ln(F_2/F_0 | F_3/F_0) * 365/dte``
- ``k_basis_3/k_basis_4 = F_2/F_0 - 1 | F_3/F_0 - 1``
- ``k_steepness_4     = (F_3 - F_0)/(F_1 - F_0)``        (slope continuation)
- ``k_far_basis_z``  (z of ``k_basis_4``, 21d)
- ``k_36_oi_ratio    = OI_2/OI_3``

Missing values propagate as NaN (never a row drop); the alignment to label rows
preserves every row (rows == len(labels)).
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from nn_robot.data.front_v2 import UniverseV2Config, family_of_secid
from nn_robot.data.moex_iss import DAILY_HISTORY_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SK_FEATURES_V4_YAML = PROJECT_ROOT / "configs" / "features_v4.yaml"

_DAY_NS = 86_400 * 10**9

# ---------------------------------------------------------------------------
# Column schemas (fixed order => deterministic artefact bytes)
# ---------------------------------------------------------------------------

S_V4_FEATURES: list[str] = [
    # settlement / close pressure (front)
    "s_settle_dev_f1", "s_settle_dev_z_f1", "s_settle_ret_f1",
    # OI flow of the near ranks
    "s_oi_flow_f1", "s_oi_flow_z_f1", "s_oi_flow_f2", "s_oi_flow_f3",
    # curve OI structure
    "s_oi_hhi", "s_front_share",
    # VWAP / turnover / money-at-stake
    "s_wap_dev_f1", "s_ntrades_rel_f1", "s_opv_ret_f1",
    # roll pressure front -> next
    "s_roll_pressure", "s_roll_pressure_z",
]

K_V4_FEATURES: list[str] = [
    "k_mid_oiw_rel", "k_mid_oiw_ret",
    "k_curvature", "k_curvature_4",
    "k_roll_yield_f3", "k_roll_yield_f4",
    "k_basis_3", "k_basis_4", "k_steepness_4", "k_far_basis_z",
    "k_36_oi_ratio",
]

S_V4_SCHEMA: list[str] = ["contract_id", "day", *S_V4_FEATURES]
K_V4_SCHEMA: list[str] = ["contract_id", "day", *K_V4_FEATURES]

# Per-(family, completed day) intermediate frame (not a final table).
CURVE_V4_COLUMNS: list[str] = [
    "day",
    "secid_front", "secid_next", "secid_third", "secid_fourth",
    "dte_front",
    *S_V4_FEATURES,
    *K_V4_FEATURES,
]

# curve depth: front/next/3rd/4th = ranks 1..4 by OPENPOSITION (ties by SECID)
N_CONTRACTS_DEFAULT = 4
# z-score / relative-turnover trailing window (completed family days)
MA_WINDOW_DEFAULT = 21
DAYS_PER_YEAR_DEFAULT = 365


# ---------------------------------------------------------------------------
# Raw helpers
# ---------------------------------------------------------------------------


def _normalize_daily(daily: pd.DataFrame) -> pd.DataFrame:
    """Completed bars over the full 11-column daily schema.

    Numeric columns, drop NaN-TRADEDATE / NaN- or zero-CLOSE rows, drop
    duplicate dates, sort by date. Keeps OI/price columns NaN-safe (a row with
    OI but no close is not a completed bar).
    """
    if not isinstance(daily, pd.DataFrame):
        raise TypeError(f"daily must be a pandas DataFrame, got {type(daily)!r}")
    df = daily.copy()
    df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"], errors="coerce").dt.normalize()
    for col in DAILY_HISTORY_COLUMNS[1:]:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["TRADEDATE", "CLOSE"])
    df = df[df["CLOSE"] != 0]
    df = df.drop_duplicates(subset=["TRADEDATE"])
    return df.sort_values("TRADEDATE").reset_index(drop=True)


def expiry_of_contract(daily: pd.DataFrame) -> date | None:
    """Contract expiry = its last observed completed ``TRADEDATE`` (front_v2
    fallback); a calendar-date property of the contract, known in advance."""
    days = daily["TRADEDATE"].dropna()
    if not len(days):
        return None
    return pd.Timestamp(days.max()).date()


def _day_ordinal(value: Any) -> int:
    """Civil-day ordinal (int) of a date/datetime."""
    return pd.Timestamp(value).to_pydatetime().date().toordinal()


def _safe_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a/b`` with NaN propagation on non-finite / zero denominator."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a.astype(float) / b.astype(float)
    ok = np.isfinite(a.astype(float)) & np.isfinite(b.astype(float)) & (b != 0)
    return np.where(ok, out, np.nan)


def _log_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``ln(a/b)`` with NaN propagation for non-finite / <=0 values."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log(a.astype(float) / b.astype(float))
    ok = np.isfinite(a.astype(float)) & np.isfinite(b.astype(float)) \
        & (a > 0) & (b > 0)
    return np.where(ok, out, np.nan)


def _ret(x: np.ndarray) -> np.ndarray:
    """``x(t)/x(t-1) - 1`` (period return; NaN on missing prev)."""
    xf = x.astype(float)
    prev = np.roll(xf, 1)
    prev[0] = np.nan
    ok = np.isfinite(xf) & np.isfinite(prev) & (prev != 0)
    out = np.full(len(xf), np.nan, dtype=np.float64)
    out[ok] = xf[ok] / prev[ok] - 1.0
    return out


def _rolling_mean(x: np.ndarray, window: int, min_periods: int) -> np.ndarray:
    return pd.Series(x.astype(float)).rolling(
        window, min_periods=min_periods).mean().to_numpy(dtype=np.float64)


def _zscore(x: np.ndarray, window: int, min_periods: int) -> np.ndarray:
    """Trailing z-score (current value included in its window), std ddof=1;
    NaN when history too short / std == 0 / non-finite (features_v3 style)."""
    s = pd.Series(x.astype(float))
    m = s.rolling(window, min_periods=min_periods).mean().to_numpy(dtype=float)
    sd = s.rolling(window, min_periods=min_periods).std(ddof=1).to_numpy(dtype=float)
    z = np.full(len(x), np.nan, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(m) & np.isfinite(sd) & (sd != 0.0)
    z[ok] = (x[ok] - m[ok]) / sd[ok]
    return z


# ---------------------------------------------------------------------------
# Per-family curve frame (one row per completed trading day)
# ---------------------------------------------------------------------------


def family_curve_frame(
    contracts: Mapping[str, pd.DataFrame],
    *,
    n_contracts: int = N_CONTRACTS_DEFAULT,
    ma_window: int = MA_WINDOW_DEFAULT,
    days_per_year: int = DAYS_PER_YEAR_DEFAULT,
) -> pd.DataFrame:
    """S_*/K_* values for one family, one row per completed trading day.

    ``contracts`` : ``{SECID: daily_frame}`` of a single family (raw frames are
    normalised inside). Row ``t`` = the S/K values known after the close of
    day ``t``; front/next/3rd/4th are picked by the OPENPOSITION of day ``t``
    (the OI of a later day is never read). A decision at ``D`` consumes the
    last row with ``day < D`` (``<= D-1`` only). Missing farther contracts
    yield NaN on their features (no row is dropped).

    Columns: :data:`CURVE_V4_COLUMNS`.
    """
    n_contracts = int(n_contracts)
    if n_contracts < 2:
        raise ValueError(f"n_contracts must be >= 2, got {n_contracts}")
    norm: dict[str, pd.DataFrame] = {
        sid: _normalize_daily(df) for sid, df in (contracts or {}).items()
        if df is not None and len(df)
    }
    if not norm:
        return pd.DataFrame(columns=CURVE_V4_COLUMNS)

    expiry = {sid: e for sid, df in norm.items()
              if (e := _expiry_of_df(df)) is not None}
    secids = sorted(norm)  # deterministic column order (ties by SECID)
    days = np.sort(np.unique(np.concatenate([
        norm[sid]["TRADEDATE"].astype("datetime64[ns]").to_numpy()
        for sid in secids])))
    n_days = len(days)
    n_sec = len(secids)

    # wide matrices: (day x contract) per numeric column
    wide: dict[str, np.ndarray] = {}
    for col in ("CLOSE", "OPENPOSITION", "SETTLEPRICE", "WAPRICE",
                "NUMTRADES", "OPENPOSITIONVALUE"):
        w = np.full((n_days, n_sec), np.nan, dtype=np.float64)
        for j, sid in enumerate(secids):
            dts = norm[sid]["TRADEDATE"].to_numpy(dtype="datetime64[ns]")
            pos = np.searchsorted(days, dts, side="left")
            w[pos, j] = norm[sid][col].to_numpy(dtype=np.float64)
        wide[col] = w

    # per-day rank: descending OI, NaN last; stable => OI ties by SECID asc.
    with np.errstate(invalid="ignore"):
        order = np.argsort(-wide["OPENPOSITION"], axis=1, kind="stable")
    k = min(int(n_contracts), n_sec)
    top = order[:, :k]
    rows = np.arange(n_days)[:, None]

    rank_close = [wide["CLOSE"][rows, top[:, r:r + 1]].ravel() for r in range(k)]
    rank_oi = [wide["OPENPOSITION"][rows, top[:, r:r + 1]].ravel()
               for r in range(k)]
    rank_settle = [wide["SETTLEPRICE"][rows, top[:, r:r + 1]].ravel()
                   for r in range(k)]
    rank_wap = [wide["WAPRICE"][rows, top[:, r:r + 1]].ravel() for r in range(k)]
    rank_ntrades = [wide["NUMTRADES"][rows, top[:, r:r + 1]].ravel()
                    for r in range(k)]
    rank_opv = [wide["OPENPOSITIONVALUE"][rows, top[:, r:r + 1]].ravel()
                for r in range(k)]

    # front expiry (calendar days from t); expire never before the row day.
    exp_ord = np.array(
        [_day_ordinal(expiry[s]) if s in expiry else 0 for s in secids],
        dtype=np.int64)
    day_ord = np.array([_day_ordinal(d) for d in days], dtype=np.int64)
    dte = (exp_ord[top[:, 0]] - day_ord).astype(np.float64)

    # --- OI totals/weights ---------------------------------------------------
    with np.errstate(invalid="ignore"):
        oi_stack = np.stack(rank_oi, axis=1) if k else np.full((n_days, 0), np.nan)
        oi_tot = np.nansum(oi_stack, axis=1)
    f_pos = np.isfinite(rank_close[0]) & (rank_close[0] != 0)

    # --- S features ----------------------------------------------------------
    s = {}
    settle_dev = _safe_ratio(rank_settle[0], rank_close[0]) - 1.0
    s["s_settle_dev_f1"] = np.where(f_pos, settle_dev, np.nan)
    s["s_settle_dev_z_f1"] = _zscore(s["s_settle_dev_f1"], ma_window, ma_window)
    s["s_settle_ret_f1"] = _ret(rank_settle[0])
    for name, r in (("f1", 0), ("f2", 1), ("f3", 2)):
        if r < k:
            s[f"s_oi_flow_{name}"] = _ret(rank_oi[r])
        else:
            s[f"s_oi_flow_{name}"] = np.full(n_days, np.nan)
    s["s_oi_flow_z_f1"] = _zscore(s["s_oi_flow_f1"], ma_window, ma_window)
    tot_ok = np.isfinite(oi_tot) & (oi_tot != 0) & np.isfinite(rank_oi[0])
    with np.errstate(invalid="ignore"):
        wgt = np.where(
            np.isfinite(oi_stack) & (oi_tot[:, None] != 0),
            np.where(np.isfinite(oi_stack), oi_stack, 0.0) / np.maximum(oi_tot[:, None], 1.0),
            np.nan)
        hhi = np.nansum(wgt ** 2, axis=1)
    s["s_oi_hhi"] = np.where(np.isfinite(hhi), hhi, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        s["s_front_share"] = np.where(tot_ok, rank_oi[0] / oi_tot, np.nan)
    wap_dev = _safe_ratio(rank_wap[0], rank_close[0]) - 1.0
    s["s_wap_dev_f1"] = np.where(f_pos, wap_dev, np.nan)
    s["s_ntrades_rel_f1"] = _safe_ratio(
        rank_ntrades[0], _rolling_mean(rank_ntrades[0], ma_window, ma_window)) - 1.0
    s["s_opv_ret_f1"] = _ret(rank_opv[0])
    roll_pressure = _safe_ratio(
        np.where(np.isfinite(rank_oi[1]), rank_oi[1], np.nan) - rank_oi[0],
        rank_oi[0]) if k >= 2 else np.full(n_days, np.nan)
    s["s_roll_pressure"] = roll_pressure
    s["s_roll_pressure_z"] = _zscore(roll_pressure, ma_window, ma_window)

    # --- K features ----------------------------------------------------------
    F0 = rank_close[0] if k >= 1 else np.full(n_days, np.nan)
    with np.errstate(invalid="ignore"):
        oi_prod = np.where(np.isfinite(oi_stack), oi_stack, np.nan) * np.stack([
            rank_close[r].astype(float) for r in range(k)], axis=1)
        num = np.nansum(np.where(np.isfinite(oi_prod), oi_prod, np.nan), axis=1)
    oiw_mid = np.where(tot_ok, num / np.maximum(oi_tot, 1.0), np.nan)
    kdict: dict[str, np.ndarray] = {}
    kdict["k_mid_oiw_rel"] = np.where(f_pos, _safe_ratio(oiw_mid, F0) - 1.0, np.nan)
    kdict["k_mid_oiw_ret"] = _ret(oiw_mid)

    def _g(F_r, F_s) -> np.ndarray:
        return np.where(np.isfinite(F_r), F_r, np.nan)

    F1 = _g(rank_close[1], None) if k >= 2 else np.full(n_days, np.nan)
    F2 = _g(rank_close[2], None) if k >= 3 else np.full(n_days, np.nan)
    F3 = _g(rank_close[3], None) if k >= 4 else np.full(n_days, np.nan)
    F0f = _g(F0, None)
    kdict["k_curvature"] = _safe_ratio(F0f - 2 * F1 + F2, F0f)
    kdict["k_curvature_4"] = _safe_ratio(F0f - F1 - F2 + F3, F0f)
    dte_ok = np.isfinite(dte) & (dte > 0) & np.isfinite(F0f)
    kdict["k_roll_yield_f3"] = np.where(
        dte_ok, _log_ratio(F2, F0f) * days_per_year / np.maximum(dte, 1.0), np.nan)
    kdict["k_roll_yield_f4"] = np.where(
        dte_ok, _log_ratio(F3, F0f) * days_per_year / np.maximum(dte, 1.0), np.nan)
    kdict["k_basis_3"] = np.where(np.isfinite(F2) & f_pos,
                                  _safe_ratio(F2, F0f) - 1.0, np.nan)
    kdict["k_basis_4"] = np.where(np.isfinite(F3) & f_pos,
                                  _safe_ratio(F3, F0f) - 1.0, np.nan)
    kdict["k_steepness_4"] = _safe_ratio(F3 - F0f, F1 - F0f)
    kdict["k_far_basis_z"] = _zscore(kdict["k_basis_4"], ma_window, ma_window)
    OI2 = rank_oi[2] if k >= 3 else np.full(n_days, np.nan)
    OI3 = rank_oi[3] if k >= 4 else np.full(n_days, np.nan)
    kdict["k_36_oi_ratio"] = _safe_ratio(OI2, OI3)

    out = pd.DataFrame(index=np.arange(n_days))
    out["day"] = pd.to_datetime(days).normalize()
    secid_arr = np.asarray(secids, dtype=object)
    for r, col in ((0, "secid_front"), (1, "secid_next"),
                   (2, "secid_third"), (3, "secid_fourth")):
        out[col] = (secid_arr[top[:, r]] if r < k
                    else np.full(n_days, None, dtype=object))
    out["dte_front"] = dte
    for name in S_V4_FEATURES:
        out[name] = s[name]
    for name in K_V4_FEATURES:
        out[name] = kdict[name]
    return out[CURVE_V4_COLUMNS].reset_index(drop=True)


def _expiry_of_df(df: pd.DataFrame) -> date | None:
    return expiry_of_contract(df)


# ---------------------------------------------------------------------------
# Alignment to label rows
# ---------------------------------------------------------------------------


def attach_curve_to_labels(
    labels: pd.DataFrame,
    asset: str,
    frames: Mapping[str, pd.DataFrame],
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    """Align the S or K block to ``labels`` rows of one contract (no drops).

    For each decision day ``D`` the last family row with ``day < D`` is used
    (data ``<= D-1`` only), via ``searchsorted(..., side='left') - 1`` -- the
    same PIT rule as the C block. Output schema = ``['contract_id', 'day'] +
    feature_columns``; rows == len(labels) (missing data -> NaN, never dropped).
    """
    if "day" not in labels.columns or "contract_id" not in labels.columns:
        raise ValueError("labels must have 'day' and 'contract_id' columns")
    if asset not in frames or frames[asset] is None or len(frames[asset]) == 0:
        ff = pd.DataFrame(columns=CURVE_V4_COLUMNS)
    else:
        ff = frames[asset]
    missing = [c for c in feature_columns if c not in ff.columns]
    if len(ff) and missing:
        raise ValueError(f"curve frame missing column(s): {missing}")

    n = len(labels)
    day_v = (pd.to_datetime(labels["day"], errors="coerce").dt.normalize()
             .astype("datetime64[ns]").to_numpy())
    if len(ff) == 0:
        fdays = np.array([], dtype="datetime64[ns]")
        pos = np.full(n, -1, dtype=np.int64)
    else:
        fdays = ff["day"].to_numpy(dtype="datetime64[ns]")
        pos = np.searchsorted(fdays, day_v, side="left") - 1
    ok = pos >= 0

    def _take(col: str) -> np.ndarray:
        if len(ff) == 0:
            return np.full(n, np.nan, dtype=np.float64)
        arr = ff[col].to_numpy(dtype=float)
        return np.where(ok, arr[np.clip(pos, 0, len(ff) - 1)], np.nan)

    out = pd.DataFrame(index=np.arange(n))
    out["contract_id"] = labels["contract_id"].astype(str).to_numpy()
    out["day"] = day_v
    for col in feature_columns:
        out[col] = _take(col)
    return out[["contract_id", "day", *feature_columns]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Family slicing
# ---------------------------------------------------------------------------


def build_all_family_frames(
    lake: Mapping[str, pd.DataFrame],
    config: UniverseV2Config,
    *,
    n_contracts: int = N_CONTRACTS_DEFAULT,
    ma_window: int = MA_WINDOW_DEFAULT,
    days_per_year: int = DAYS_PER_YEAR_DEFAULT,
) -> dict[str, pd.DataFrame]:
    """Per-asset :func:`family_curve_frame` for every family of ``config``.

    ``lake`` : merged daily lake (``{SECID: daily_frame}``); every contract
    owned by a family (``family_of_secid``) is used -- the full curve
    (front, next, 3rd, 4th, ...), not only the front.
    """
    frames: dict[str, pd.DataFrame] = {}
    for fam in config.families:
        fam_contracts = {
            sid: df for sid, df in lake.items()
            if family_of_secid(sid, config) == fam.asset
            and df is not None and len(df)
        }
        frames[fam.asset] = family_curve_frame(
            fam_contracts, n_contracts=n_contracts, ma_window=ma_window,
            days_per_year=days_per_year)
    return frames


# ---------------------------------------------------------------------------
# Coverage report
# ---------------------------------------------------------------------------


def curve_coverage_report(
    table: pd.DataFrame,
    family_of: Mapping[str, str],
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    """Per-asset coverage of a label-aligned S/K table.

    A row is "covered" when at least one block feature is finite; a feature is
    "finite share" per family = mean of ``notna(feature)``. ``asset`` is
    recovered from ``contract_id`` via ``family_of``; the TOTAL row aggregates
    the whole table.
    """
    if not len(table):
        return pd.DataFrame(columns=["asset", "n_rows", "n_covered", "coverage"])
    asset = table["contract_id"].astype(str).map(family_of)
    rows = pd.DataFrame({
        "asset": asset, "covered": np.any(
            pd.concat([table[c].notna() for c in feature_columns], axis=1),
            axis=1),
    })
    per_family = rows.groupby("asset", sort=True).agg(
        n_rows=("covered", "size"),
        n_covered=("covered", "sum"),
    )
    out = per_family.reset_index()
    out["coverage"] = out["n_covered"] / out["n_rows"]
    total = pd.DataFrame({
        "asset": ["TOTAL"],
        "n_rows": [int(len(table))],
        "n_covered": [int(rows["covered"].sum())],
        "coverage": [float(rows["covered"].mean())],
    })
    per_feature = pd.DataFrame({
        "feature": feature_columns,
        "finite_share": [float(table[c].notna().mean()) for c in feature_columns],
    })
    out = pd.concat([out, total], ignore_index=True)
    return out


__all__ = [
    "S_V4_FEATURES", "K_V4_FEATURES", "S_V4_SCHEMA", "K_V4_SCHEMA",
    "CURVE_V4_COLUMNS", "N_CONTRACTS_DEFAULT", "MA_WINDOW_DEFAULT",
    "DAYS_PER_YEAR_DEFAULT", "PROJECT_ROOT", "DEFAULT_SK_FEATURES_V4_YAML",
    "_normalize_daily", "expiry_of_contract", "family_curve_frame",
    "attach_curve_to_labels", "build_all_family_frames",
    "curve_coverage_report",
]
