"""Structural roughness / volatility-forecast features for P0-a (PLAN-20261207
goal-path, trial T-20261207-01; source spec PLAN-20261206b W1 + TRIALS amendment).

One row per pool-grid ``(contract_id, day)`` pair (``day`` = the pool row's entry
open day, ``D``).  **All features are point-in-time**: they use only daily bars of
the lake with ``TRADEDATE`` strictly before ``D`` (windows END at ``D - 1``).  A
feature at row ``D`` never uses day-``D`` data by construction -- the value is read
at ``t* = the last trading day strictly before D`` (``searchsorted(side='left') - 1``).

No 1m lake, no options lake, no F4 store are read (the TRIALS amendment records
this deviation: RV/BV is built from DAILY bars, not the 1m lake -- cheaper and
PIT-clean; if the signal exists, 1m refinement is a later step).

Cleaning (amendment): ``load_clean_daily`` pre-fills ``CLOSE`` NaN/0 from
``SETTLEPRICE`` (only) and then delegates to ``daily_common.normalize_daily``
(dup->first, all-NaN drop, OPEN==0 guard).  A bar with no usable close is dropped;
the pool row reading it gets NaN features and is never selected (TRIALS).

Features (all at ``t*``):
- ``rv_5`` / ``rv_21`` : rolling 5d / 21d sums of squared close-to-close returns;
- ``bv_21`` : rolling 21d bi-power variation ``(pi/2) * sum |r_i * r_{i-1}|``;
- ``jump_share`` = ``max(0, 1 - BV_21/RV_21)`` (0 on a flat path);
- ``vr_5_21`` : variance ratio ``(RV_21/21) / (RV_5/5)``;
- ``vol_of_vol`` : rolling std of ``log(RV_21)`` over the trailing 21d;
- ``xcorr_21`` : trailing-21d corr of the contract's close returns with the
  family-mean return (family = the pool ``asset`` group; the mean is over that
  asset's pool contracts that trade the day);

HAR-RV one-step forecast (fit on TRAIN rows only, pooled across contracts):
- ``logrv_d / logrv_w / logrv_m`` = ``log(RV_d)``, ``log(RV_5/5)``,
  ``log(RV_21/21)`` at ``t*``;
- ``logrv_next`` = ``log(RV_d)`` at the next trading day after ``t*`` (the OLS
  target for the train fit; NaN on the last bar / no next day);
- ``fit_har_log_ols`` -> ``sigma_hat_H = sqrt(H * exp(forecast))`` (H=30);
  monotonicity/k-sign details are in ``models/trend_state.py``.

Determinism: pure functions over deterministic inputs; the CLI feeds cleaned
frames keyed by the exact lake SECID filenames in sorted order.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from nn_robot.data.daily_common import normalize_daily as cleaning_normalize_daily

RV_WINDOW = 21          # long variance window (trading days)
RV5_WINDOW = 5          # short variance window
BV_FACTOR = 0.5 * np.pi
MIN_PERIODS_SUM = 10    # rolling sums (RV/BV) tolerance for thin history
MIN_PERIODS_LOG = 5     # rolling std of log(RV_21)
MIN_PERIODS_CORR = 10   # xcorr rolling correlation window tolerance

VOL_FEATURE_COLUMNS: tuple[str, ...] = (
    "rv_5", "rv_21", "bv_21", "jump_share", "vr_5_21", "vol_of_vol",
    "xcorr_21", "logrv_d", "logrv_w", "logrv_m", "logrv_next",
)


def _ns(series) -> np.ndarray:
    """Normalized ``datetime64[ns]`` int64 array (naive calendar dates)."""
    idx = pd.DatetimeIndex(pd.to_datetime(series, errors="coerce"))
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.normalize().to_numpy(dtype="datetime64[ns]").astype("int64")


def load_clean_daily(raw: pd.DataFrame, *, settleprice_fallback: bool = True) -> pd.DataFrame:
    """Clean one contract's daily lake frame for roughness features.

    Close resolution (TRIALS amendment): ``CLOSE`` when finite and > 0, else
    ``SETTLEPRICE`` when finite and > 0 (no WAPRICE fallback).  The pre-filled
    frame is then passed to ``daily_common.normalize_daily`` (dup->first, all-NaN
    drop, ``OPEN==0`` guard, zero-CLOSE drop).  Returns a ``TRADEDATE``-sorted
    frame with ``TRADEDATE`` (datetime64[ns]) + ``CLOSE`` (+ passthrough cols).
    """
    if not isinstance(raw, pd.DataFrame) or len(raw) == 0:
        return pd.DataFrame(columns=["TRADEDATE", "CLOSE"])
    df = raw.copy()
    c = pd.to_numeric(df.get("CLOSE"), errors="coerce")
    if settleprice_fallback and "SETTLEPRICE" in df.columns:
        s = pd.to_numeric(df["SETTLEPRICE"], errors="coerce")
        use_s = ~(np.isfinite(c) & (c > 0.0)) & np.isfinite(s) & (s > 0.0)
        c = c.mask(use_s, s)
    df["CLOSE"] = c
    df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"], errors="coerce").dt.normalize()
    for col in ("OPEN", "HIGH", "LOW"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    out = cleaning_normalize_daily(df, enforce_invariants=False)
    keep = ["TRADEDATE", "CLOSE"] + [c for c in ("OPEN", "HIGH", "LOW") if c in out.columns]
    return out[keep].reset_index(drop=True)


def build_rolling(clean: pd.DataFrame, *, rv_window: int = RV_WINDOW,
                  rv5_window: int = RV5_WINDOW) -> pd.DataFrame:
    """Per-contract rolling roughness statistics aligned to each trading day.

    Values at day ``t`` use only bars ``<= t`` (PIT).  ``clean`` must have
    ``TRADEDATE`` + ``CLOSE`` (output of :func:`load_clean_daily`).  Columns
    (index dates): ``r, r2, rv_5, rv_21, bv_21, jump_share, vr_5_21, vol_of_vol,
    logrv_d, logrv_w, logrv_m``.
    """
    d = clean.set_index("TRADEDATE").sort_index()
    close = d["CLOSE"].to_numpy(dtype=float)
    r = pd.Series(np.where(np.isfinite(close), np.append(np.nan, close[1:] / close[:-1] - 1.0), np.nan),
                  index=d.index)
    r2 = r * r
    abs_prod = (r * r.shift(1)).abs()
    rv_5 = r2.rolling(int(rv5_window), min_periods=3).sum()
    rv_21 = r2.rolling(int(rv_window), min_periods=MIN_PERIODS_SUM).sum()
    bv_21 = BV_FACTOR * abs_prod.rolling(int(rv_window), min_periods=MIN_PERIODS_SUM).sum()

    rv21_v = rv_21.to_numpy(dtype=float)
    bv21_v = bv_21.to_numpy(dtype=float)
    j = np.full(len(rv21_v), np.nan, dtype=np.float64)
    ok = np.isfinite(rv21_v) & (rv21_v > 0.0)
    j[ok] = np.clip(1.0 - bv21_v[ok] / rv21_v[ok], 0.0, None)
    j[~ok & np.isfinite(rv21_v)] = 0.0  # flat path -> no jumps

    rv5_v = rv_5.to_numpy(dtype=float)
    vr = np.full(len(rv5_v), np.nan, dtype=np.float64)
    m = np.isfinite(rv21_v) & np.isfinite(rv5_v) & (rv5_v > 0.0) & (rv21_v > 0.0)
    vr[m] = (rv21_v[m] / rv_window) / (rv5_v[m] / rv5_window)

    logrv_d = np.full(len(r2), np.nan, dtype=np.float64)
    r2v = r2.to_numpy(dtype=float)
    ok2 = np.isfinite(r2v) & (r2v > 0.0)
    logrv_d[ok2] = np.log(r2v[ok2])
    with np.errstate(divide="ignore", invalid="ignore"):
        logrv_w = np.where(np.isfinite(rv5_v) & (rv5_v > 0.0), np.log(rv5_v / rv5_window), np.nan)
        logrv_m = np.where(np.isfinite(rv21_v) & (rv21_v > 0.0), np.log(rv21_v / rv_window), np.nan)
    vol_of_vol = pd.Series(logrv_m, index=d.index).rolling(
        int(rv_window), min_periods=MIN_PERIODS_LOG).std()

    return pd.DataFrame({
        "r": r, "r2": r2, "rv_5": rv_5, "rv_21": rv_21, "bv_21": bv_21,
        "jump_share": j, "vr_5_21": vr, "vol_of_vol": vol_of_vol,
        "logrv_d": logrv_d, "logrv_w": logrv_w, "logrv_m": logrv_m,
    }, index=d.index)


def _clean_series(daily: pd.DataFrame) -> pd.Series | None:
    if daily is None or len(daily) == 0:
        return None
    d = daily.set_index("TRADEDATE").sort_index()
    close = d["CLOSE"].to_numpy(dtype=float)
    r = pd.Series(np.where(np.isfinite(close), np.append(np.nan, close[1:] / close[:-1] - 1.0), np.nan),
                  index=d.index)
    return r


def family_mean_series(clean_frames: Mapping[str, pd.DataFrame],
                       asset_of: Mapping[str, str],
                       contracts: Sequence[str]) -> dict[str, pd.Series]:
    """{asset: mean close-to-close return series} over the asset's pool contracts.

    For each asset and each date the mean is over that asset's contracts that
    trade the date (skipna over present contracts).  Deterministic (sorted
    contract iteration).
    """
    fam: dict[str, list[pd.Series]] = {}
    for c in sorted({str(x) for x in contracts}):
        a = str(asset_of.get(str(c))) if asset_of.get(str(c)) else ""
        if not a:
            continue
        r = _clean_series(clean_frames.get(str(c)))
        if r is None:
            continue
        fam.setdefault(a, []).append(r.rename(a))
    out: dict[str, pd.Series] = {}
    for a, parts in fam.items():
        if len(parts) >= 1:
            df = pd.concat(parts, axis=1)
            out[a] = df.mean(axis=1, skipna=True)
    return out


def contract_xcorr(clean: pd.DataFrame, fam: pd.Series | None, *,
                   rv_window: int = RV_WINDOW) -> np.ndarray:
    """Trailing-21d correlation of the contract returns with the family mean.

    Computed on the contract's own trading calendar; values at ``t`` use only
    bars ``<= t`` (PIT).  Empty family -> all NaN.
    """
    if clean is None or len(clean) == 0:
        return np.full(0, np.nan, dtype=np.float64)
    d = clean.set_index("TRADEDATE").sort_index()
    close = d["CLOSE"].to_numpy(dtype=float)
    r = pd.Series(np.where(np.isfinite(close), np.append(np.nan, close[1:] / close[:-1] - 1.0), np.nan),
                  index=d.index)
    if fam is None or len(fam) == 0:
        return np.full(len(d), np.nan, dtype=np.float64)
    f = fam.reindex(d.index)
    corr = r.rolling(int(rv_window), min_periods=MIN_PERIODS_CORR).corr(f)
    return corr.to_numpy(dtype=float)


def build_vol_features(grid: pd.DataFrame, clean_frames: Mapping[str, pd.DataFrame],
                       asset_of: Mapping[str, str], *,
                       rv_window: int = RV_WINDOW, rv5_window: int = RV5_WINDOW) -> pd.DataFrame:
    """Grid ``(contract_id, day)`` -> one row of PIT roughness features.

    ``grid`` : DataFrame with ``contract_id`` (str) and ``day`` (datetime64).
    ``clean_frames`` : {secid: cleaned daily frame} (output of ``load_clean_daily``).
    ``asset_of`` : {contract_id: asset} (the pool ``asset`` column).

    Returns a frame with columns ``VOL_FEATURE_COLUMNS`` (+ ``contract_id``,
    ``day``), one row per grid row (order preserved).  Rows with no history
    before ``D`` get all-NaN (coverage is reported by the CLI, not dropped).
    """
    g = grid.reset_index(drop=True).copy()
    g["_day_i"] = _ns(g["day"])
    g["_contract"] = g["contract_id"].astype(str)
    contracts = sorted({str(c) for c in g["_contract"].unique()})
    fam = family_mean_series(clean_frames, asset_of, contracts)

    out_blocks: list[pd.DataFrame] = []
    for c in contracts:
        rows = np.flatnonzero(g["_contract"].to_numpy() == c)
        gd = g["_day_i"].to_numpy()
        n = len(rows)
        cols = {k: np.full(n, np.nan, dtype=np.float64) for k in VOL_FEATURE_COLUMNS}
        clean = clean_frames.get(c)
        if clean is not None and len(clean) > 0:
            roll = build_rolling(clean, rv_window=rv_window, rv5_window=rv5_window)
            xc = contract_xcorr(clean, fam.get(str(asset_of.get(c))), rv_window=rv_window)
            roll["xcorr_21"] = xc
            tdays = roll.index.to_numpy(dtype="datetime64[ns]").astype("int64")
            pos = np.searchsorted(tdays, gd[rows], side="left") - 1
            valid = pos >= 0
            if valid.any():
                rp = np.clip(pos[valid], 0, len(tdays) - 1)
                sub = roll.iloc[rp]
                for k in VOL_FEATURE_COLUMNS:
                    if k == "logrv_next":
                        nxt = rp + 1
                        vals = np.full(int(valid.sum()), np.nan, dtype=np.float64)
                        has_next = nxt < len(tdays)
                        vals[has_next] = roll["logrv_d"].to_numpy(dtype=float)[nxt[has_next]]
                        cols[k][valid] = vals
                    else:
                        cols[k][valid] = sub[k].to_numpy(dtype=float)
        blocks = pd.DataFrame({
            "contract_id": g["contract_id"].to_numpy()[rows],
            "day": g["day"].to_numpy()[rows],
            **cols,
        })
        out_blocks.append(blocks)

    out = pd.concat(out_blocks, ignore_index=True) if out_blocks else \
        pd.DataFrame(columns=["contract_id", "day", *VOL_FEATURE_COLUMNS])
    return out.reindex(columns=["contract_id", "day", *VOL_FEATURE_COLUMNS])


# ---------------------------------------------------------------------------
# HAR-RV one-step forecast (fit on TRAIN only)
# ---------------------------------------------------------------------------


def fit_har_log_ols(rows: pd.DataFrame, *, har_window: int = 30) -> dict[str, float]:
    """OLS one-step HAR on log(RV_daily), pooled across contracts.

    ``rows`` : DataFrame with ``logrv_d, logrv_w, logrv_m`` (predictors at
    ``t*``, i.e. the HAR features at ``<= D-1``) and ``logrv_next`` (target =
    ``log(RV_d)`` at the next trading day after ``t*``).  Rows with any NaN are
    dropped.  Returns ``{"beta0","beta_d","beta_w","beta_m","n"}``; ``n == 0``
    returns NaNs (caller must fail-fast on ``n < 20``).
    """
    need = ["logrv_d", "logrv_w", "logrv_m", "logrv_next"]
    sub = rows[need].dropna()
    n = len(sub)
    if n == 0:
        return {"beta0": float("nan"), "beta_d": float("nan"),
                "beta_w": float("nan"), "beta_m": float("nan"), "n": 0}
    X = np.column_stack([np.ones(n), sub["logrv_d"].to_numpy(float),
                         sub["logrv_w"].to_numpy(float), sub["logrv_m"].to_numpy(float)])
    y = sub["logrv_next"].to_numpy(float)
    coef, *_rest = np.linalg.lstsq(X, y, rcond=None)
    return {"beta0": float(coef[0]), "beta_d": float(coef[1]),
            "beta_w": float(coef[2]), "beta_m": float(coef[3]), "n": int(n)}


def har_predict_log(coefs: Mapping[str, float], logrv_d: np.ndarray, logrv_w: np.ndarray,
                    logrv_m: np.ndarray) -> np.ndarray:
    """``log(RV_hat_daily) = b0 + bd*logrv_d + bw*logrv_w + bm*logrv_m``."""
    return (float(coefs["beta0"]) + float(coefs["beta_d"]) * np.asarray(logrv_d, dtype=float)
            + float(coefs["beta_w"]) * np.asarray(logrv_w, dtype=float)
            + float(coefs["beta_m"]) * np.asarray(logrv_m, dtype=float))


def sigma_h_from_har(coefs: Mapping[str, float], logrv_d: np.ndarray, logrv_w: np.ndarray,
                     logrv_m: np.ndarray, *, h: int = 30) -> np.ndarray:
    """Forecast stdev over ``h`` days: ``sqrt(h * exp(log RV_hat_daily))``."""
    logp = har_predict_log(coefs, logrv_d, logrv_w, logrv_m)
    return np.sqrt(float(h)) * np.exp(0.5 * logp)


__all__ = [
    "VOL_FEATURE_COLUMNS",
    "load_clean_daily", "build_rolling", "family_mean_series", "contract_xcorr",
    "build_vol_features", "fit_har_log_ols", "har_predict_log", "sigma_h_from_har",
    "_ns",
]
