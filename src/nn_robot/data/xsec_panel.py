"""Frozen cross-sectional share panel ``(secid, day)`` for the xsec alpha
factory (PLAN-20261208d W0).

The panel fixes the S0 split defect (per-name 70/15/15 -> global trading-day
axis) and freezes the row-level unit the W1 feature factory and the S1 labels
consume: one row per ``(secid, day)`` with daily OHLC/liquidity, forward
returns, event/age/liquidity flags and the segment/excluded tags.

``panel.parquet`` schema (stable, byte-deterministic):
    secid            str
    day              datetime64[ns]   (normalized MOEX trading day)
    open/high/low/close   float64
    value           float64  (rub turnover)
    volume          float64  (shares)
    numtrades       float64  (number of trades)
    waprice         float64  (volume-weighted price)
    fwd_ret_1/3/5/10/21            float64  raw h-day forward return
    fwd_ret_mkt_1/3/5/10/21        float64  market-adjusted vs IMOEX
    bad_event       bool     |1-day close return| > 25% (corp-day marker)
    age_days        int64    trading days (valid close) since first row
    liquid20        bool     median 20-day VALUE >= 50M rub and age >= 120
    segment         str      train|val|test (global day-axis split)
    excluded        bool     purge/embargo window tag

Semantics (match the recheck probe, PLAN §0.0 and §2):
- one row per ``(secid, trading day)`` with a valid positive close (the
  reference universe: 583,262 rows / 496 names / 2749 days on the S0 lake);
- ``fwd_ret_h = close[t+h]/close[t] - 1`` on the name's own contiguous
  close sequence; masked to NaN when the reference day itself is a
  ``bad_event`` day or any of the h window days is (no contaminated forward
  return, no compound through a corporate-action gap);
- ``fwd_ret_mkt_h = (1 + raw_h) / (1 + imoex_h) - 1`` where ``imoex_h`` is the
  IMOEX forward return over the *same* trading-day positions (IMOEX close
  forward-filled onto the name's days), so a name that pauses trading does
  not get a mis-aligned market adjustment;
- ``segment``/``excluded`` come from :func:`nn_robot.data.split.split_day_grid`
  on the union of all ``(secid, day)`` rows (NOT per name), purge = H + 1 = 11
  and embargo = 5 trading-day windows -- ``chronology_ok`` holds by
  construction: ``max(train_day) < min(val_day)`` and train/val/test never
  share a calendar day (cross-sectional leakage fix).

Pure + deterministic: no RNG, no network. The caller supplies the normalized
daily frame and the cached IMOEX reference (``scripts/fetch_imoex.py``).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from nn_robot.data.split import DEFAULT_PURGE_TRADING_DAYS, split_day_grid

# Panel / factory tuning constants (fixed by the W0 recheck, PLAN §0.0).
FORWARD_H: tuple[int, ...] = (1, 3, 5, 10, 21)
BAD_EVENT_THRESHOLD = 0.25          # |1-day close return| corporate marker
MIN_VALUE_20 = 50e6                 # median 20-day rub turnover
VALUE_WINDOW = 20                   # VALUE rolling window (trading days)
VALUE_MIN_PERIODS = 12
MIN_AGE_DAYS = 120                  # history warm-up (days with a close)
FORWARD_COVERAGE_MIN = 0.95         # done_when: coverage for h <= 10

# Ordered output columns (stable schema -> byte-identical reruns).
RAW_FEATURE = ["open", "high", "low", "close", "value", "volume",
               "numtrades", "waprice"]
PANEL_COLUMNS = [
    "secid", "day", *RAW_FEATURE,
    *[f"fwd_ret_{h}" for h in FORWARD_H],
    *[f"fwd_ret_mkt_{h}" for h in FORWARD_H],
    "bad_event", "age_days", "liquid20", "segment", "excluded",
]

DAILY_REQUIRED = ["SECID", "TRADEDATE", "BOARDID", "CLOSE"]


def normalize_daily(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize one S0 daily lake frame (or the concat) to the panel's
    long ``(secid, day)`` unit with stable dtypes.

    Keeps TQBR rows, one row per ``(SECID, TRADEDATE)`` (first wins), a
    normalized ``day`` and lower-cased float feature columns. Does NOT drop
    OHLC-bad rows here: the split must be laid on the full grid first (caller
    merges segment/excluded, then :func:`build_feature_rows` keeps only
    close-valid rows).
    """
    df = pd.DataFrame(raw)
    missing = [c for c in DAILY_REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"daily frame missing columns {missing}")
    if "BOARDID" in df.columns:
        df = df[df["BOARDID"] == "TQBR"].copy()
    df["day"] = pd.to_datetime(df["TRADEDATE"], errors="raise").dt.normalize()
    if df["day"].isna().any():
        raise ValueError("daily frame contains NaT TRADEDATE rows")
    df["SECID"] = df["SECID"].astype(str)
    df = (df.drop_duplicates(subset=["SECID", "day"])
            .sort_values(["SECID", "day"], kind="mergesort")
            .reset_index(drop=True))
    out = pd.DataFrame({"secid": df["SECID"], "day": df["day"]})
    for col in RAW_FEATURE:
        src = "CLOSE" if col == "close" else col.upper()
        out[col] = pd.to_numeric(df[src], errors="coerce").astype("float64")
    return out


def _ohlc_valid(df: pd.DataFrame) -> pd.Series:
    """Per-row OHLC quality mask: open/high/low/close all > 0 and notna.

    Mirrors the recheck probe (universe 583,262). Rows failing this mask are
    dropped from the panel; ``build_panel`` also builds its split calendar
    from these rows *only*, so market-closure placeholder rows (MOEX halt
    2022-02-28..2022-03-23 carry no valid OHLC yet inflate the raw day union)
    never enter the 70/15/15 day-axis split.
    """
    return ((df["close"] > 0) & (df["open"] > 0) & (df["high"] > 0)
            & (df["low"] > 0)
            & df[["open", "high", "low"]].notna().all(axis=1))


def _fwd_returns(close: pd.Series, h_list: tuple[int, ...],
                 ) -> tuple[dict[int, pd.Series], pd.Series]:
    """Per-name forward returns ``close[t+h]/close[t]-1`` with a contamination
    mask: NaN when the reference day itself is a ``bad_event`` day or any of
    the h window days is. Returns ``(fwd_by_h, bad_event)``.
    ``close`` is the name's contiguous close-valid series (no gaps)."""
    r1 = close.pct_change()
    bad = (r1.abs() > BAD_EVENT_THRESHOLD).fillna(False).astype(bool)
    cum_bad = bad.astype("float64").cumsum()
    fwd: dict[int, pd.Series] = {}
    for h in h_list:
        f = close.shift(-h) / close - 1.0
        window_bad = cum_bad.shift(-h) - cum_bad      # bad pairs in (t, t+h]
        f = f.where(window_bad.eq(0) & ~bad)           # clean window + clean ref
        fwd[h] = f.astype("float64")
    return fwd, bad


def _imoex_forward(day: pd.Series, closes: pd.Series, h_list: tuple[int, ...],
                   ) -> dict[int, pd.Series]:
    """IMOEX forward returns aligned to the name's own day sequence (IMOEX
    close forward-filled onto ``day``, then same-position shifts)."""
    ff = closes.reindex(pd.DatetimeIndex(day), method="ffill")
    r1 = ff.pct_change()
    bad = (r1.abs() > BAD_EVENT_THRESHOLD).fillna(False).astype(bool)
    cum_bad = bad.astype("float64").cumsum()
    fwd: dict[int, pd.Series] = {}
    for h in h_list:
        im = ff.shift(-h) / ff - 1.0
        window_bad = cum_bad.shift(-h) - cum_bad
        im = im.where(window_bad.eq(0) & ~bad)
        fwd[h] = im.astype("float64")
    return fwd


def build_feature_rows(norm: pd.DataFrame, imoex: pd.DataFrame,
                       ) -> pd.DataFrame:
    """Compute per-name features and return the close-valid rows only.

    ``norm`` -- output of :func:`normalize_daily` (must already carry
    ``segment``/``excluded`` merged from the day-axis split).
    ``imoex`` -- cached IMOEX reference ``(TRADEDATE, CLOSE)``.
    """
    imoex_df = pd.DataFrame(imoex)
    imoex_close = pd.Series(
        pd.to_numeric(imoex_df["CLOSE"], errors="coerce").to_numpy(),
        index=pd.DatetimeIndex(
            pd.to_datetime(imoex_df["TRADEDATE"], errors="raise").dt.normalize()),
        dtype="float64",
    ).dropna().sort_index()
    if len(imoex_close) < 2:
        raise ValueError("IMOEX reference has < 2 rows -- cannot adjust")

    out: list[pd.DataFrame] = []
    order = norm.sort_values(["secid", "day"], kind="mergesort")
    for secid, sub in order.groupby("secid", sort=False):
        sub = sub.reset_index(drop=True)
        # OHLC quality filter mirrors the recheck probe (universe 583,262).
        keep = _ohlc_valid(sub)
        valid = sub.loc[keep].reset_index(drop=True)
        if len(valid) < 2:
            continue
        close = valid["close"].astype("float64")
        age = np.arange(1, len(valid) + 1, dtype="int64")
        value20 = valid["value"].rolling(
            VALUE_WINDOW, min_periods=VALUE_MIN_PERIODS).median()
        fwd, bad = _fwd_returns(close, FORWARD_H)
        im_fwd = _imoex_forward(valid["day"], imoex_close, FORWARD_H)

        frame = pd.DataFrame({"secid": secid}, index=range(len(valid)))
        frame["day"] = valid["day"].to_numpy()
        for col in RAW_FEATURE:
            frame[col] = valid[col].to_numpy()
        for h in FORWARD_H:
            raw_fwd = fwd[h].to_numpy()
            frame[f"fwd_ret_{h}"] = raw_fwd
            # numpy alignment (NOT Series alignment -- fwd has RangeIndex,
            # im_fwd a DatetimeIndex after the ffill reindex, which would
            # broadcast into a 2x array of NaN).
            mkt0 = im_fwd[h].to_numpy()
            frame[f"fwd_ret_mkt_{h}"] = (1.0 + raw_fwd) / (1.0 + mkt0) - 1.0
        frame["bad_event"] = bad.to_numpy()
        frame["age_days"] = age
        frame["liquid20"] = ((value20 >= MIN_VALUE_20)
                             & (age >= MIN_AGE_DAYS)).to_numpy()
        frame["segment"] = valid["segment"].to_numpy()
        frame["excluded"] = valid["excluded"].to_numpy()
        out.append(frame)
    if not out:
        return pd.DataFrame(columns=PANEL_COLUMNS)
    panel = pd.concat(out, ignore_index=True)
    return panel[PANEL_COLUMNS].reset_index(drop=True)


def build_panel(raw_all: pd.DataFrame, imoex: pd.DataFrame, *,
                purge: int = DEFAULT_PURGE_TRADING_DAYS, embargo: int = 5,
                ) -> pd.DataFrame:
    """End-to-end panel builder: normalize -> global day-axis split -> features.

    Returns the frozen ``panel.parquet`` frame (schema in module docstring).
    """
    norm = normalize_daily(raw_all)
    # Split calendar = real trading days only. Placeholder rows on market
    # closures (MOEX halt 2022-02-28..2022-03-23) carry no valid OHLC yet are
    # part of the per-secid TRADEDATE union; splitting on them inflated
    # val/test to 415/2767 = 0.15096 > 0.15 of the real trading days. Restrict
    # the grid to rows passing the same quality mask as build_feature_rows.
    norm = norm.loc[_ohlc_valid(norm)].reset_index(drop=True)
    grid = norm.loc[:, ["secid", "day"]].drop_duplicates()
    split = split_day_grid(grid, purge=purge, embargo=embargo)
    norm = norm.merge(
        split[["secid", "day", "segment", "excluded"]],
        on=["secid", "day"], how="left",
    )
    if norm["segment"].isna().any():
        raise ValueError("panel split merge left NaN segments -- grid mismatch")
    return build_feature_rows(norm, imoex)


def panel_summary(panel: pd.DataFrame, *, imoex_sha: str | None = None,
                  purge: int = DEFAULT_PURGE_TRADING_DAYS, embargo: int = 5,
                  imoex_path: str | None = None) -> dict[str, Any]:
    """W0 done_when metrics over the frozen panel (test not read elsewhere)."""
    n = int(len(panel))
    split = panel[~panel["excluded"]]
    days = {s: set(panel.loc[panel["segment"] == s, "day"])
            for s in ("train", "val", "test")}
    train_days, val_days, test_days = (
        days.get("train", set()), days.get("val", set()),
        days.get("test", set()))
    # The 70/15/15 caps are on the *time* axis (days). Row shares drift with
    # universe growth (full S0 lake: 62/16/22 rows vs 70/15/15 days).
    all_days = panel["day"].drop_duplicates()
    day_frac = {s: (round(float(all_days.isin(days[s]).mean()), 4)
                    if len(all_days) else 0.0)
                for s in ("train", "val", "test")}
    row_frac = {s: round(float((split["segment"] == s).mean()), 4)
                if len(split) else 0.0
                for s in ("train", "val", "test")}
    max_train = max(train_days) if train_days else None
    min_val = min(val_days) if val_days else None
    n_test_overlap = len(test_days & train_days)
    n_val_overlap = len(val_days & train_days)
    seq = panel.sort_values("day", kind="mergesort")["segment"].astype(str)
    codes = seq.astype("category").cat.codes.to_numpy()
    day_axis_block_changes = int((codes[1:] != codes[:-1]).sum())
    order = panel.sort_values(["secid", "day"], kind="mergesort")
    max_per_name_changes, total_per_name_changes = 0, 0
    for _, gr in order.groupby("secid", sort=False):
        gcodes = gr["segment"].astype("category").cat.codes.to_numpy()
        name_changes = (int((gcodes[1:] != gcodes[:-1]).sum())
                        if len(gcodes) else 0)
        max_per_name_changes = max(max_per_name_changes, name_changes)
        total_per_name_changes += name_changes
    block_changes = max(day_axis_block_changes, max_per_name_changes)
    coverage: dict[int, float] = {}
    for h in FORWARD_H:
        denom = int(len(split))
        coverage[h] = (round(float(split[f"fwd_ret_{h}"].notna().sum()) / denom, 4)
                       if denom else 0.0)
    return {
        "rows": n,
        "secids": int(panel["secid"].nunique()),
        "days": int(panel["day"].nunique()),
        "date_min": str(panel["day"].min().date()),
        "date_max": str(panel["day"].max().date()),
        "purge": purge, "embargo": embargo,
        "n_excluded": int(len(panel) - len(split)),
        "fractions": row_frac, "day_fractions": day_frac,
        "val_ok": float(day_frac.get("val", 0.0)) <= 0.15 + 1e-9,
        "test_ok": float(day_frac.get("test", 0.0)) <= 0.15 + 1e-9,
        "train_day_max": str(max_train.date()) if max_train is not None else None,
        "val_day_min": str(min_val.date()) if min_val is not None else None,
        "n_test_days": len(test_days),
        "n_test_days_overlap_train": n_test_overlap,
        "n_val_days_overlap_train": n_val_overlap,
        "day_axis_block_changes": day_axis_block_changes,
        "block_changes": block_changes,
        "block_changes_max_per_name": max_per_name_changes,
        "chronology_ok": bool(
            ((max_train is None or min_val is None) or max_train < min_val)
            and n_test_overlap == 0 and block_changes <= 2),
        "forward_coverage": coverage,
        "forward_coverage_ok": {h: coverage[h] >= FORWARD_COVERAGE_MIN
                                for h in FORWARD_H if h <= 10},
        "imoex_sha256": imoex_sha,
        "imoex_path": imoex_path,
    }


__all__ = [
    "FORWARD_H", "BAD_EVENT_THRESHOLD", "MIN_VALUE_20", "MIN_AGE_DAYS",
    "PANEL_COLUMNS", "normalize_daily", "build_feature_rows", "build_panel",
    "panel_summary",
]
