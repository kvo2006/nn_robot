"""Shared daily-bar cleaning for the V2 pipeline (``labels_v2`` / ``features_v2``).

RULES §7 requires ONE code path for labels and features (no train/serve skew).
Before this module each pipeline had its own ``_normalize_daily`` that drifted
(MED-1 F2, VER-20261201-009): ``labels_v2`` kept duplicate ``TRADEDATE`` rows,
``features_v2`` already deduplicated and passed ``OPEN==0`` through to the
``gap_d0`` site (guarded to NaN there, MED-2). This module is the single
implementation; both pipelines delegate to it.

Cleaning behaviour (identical bytes to the pre-existing features path):

- ``TRADEDATE`` coerced to ``datetime64`` and normalized to midnight;
- ``OPEN/HIGH/LOW/CLOSE`` coerced numeric; optional ``VOLUME``/``OPENPOSITION``
  coerced when present (NaN-safe pass-through);
- rows with any NaN in TRADEDATE/OPEN/HIGH/LOW/CLOSE dropped -- this removes the
  **all-NaN placeholder rows** the lake carries for days with no trades, and
  matches the old ``dropna`` semantics exactly;
- zero-``CLOSE`` rows dropped (dirty-feed rows; on the real lake these are the
  same rows as ``OPEN==0`` and are dropped here, never reaching ``OPEN``);
- duplicate ``TRADEDATE`` -> keep **first** (MED-1; the old features path already
  did this, the old labels path did not -- real data has 0 dups);
- ``OPEN == 0`` rows are **kept unchanged** (numeric ``0``): the row must survive
  (the features PIT path and its tests require it), and the ``gap_d0`` site
  (features_v2.py:841-845) plus the intraday ``OPEN>0`` guard turn it into NaN,
  never a silent ``0/close - 1 == -1``;
- sorted by ``TRADEDATE``, index reset.

OHLC invariants (``low <= open`` and ``close <= high``) are NOT enforced by
default: the 6-wave-verified feature build intentionally keeps bars that a PIT
"field-isolation" shock can make look inconsistent (e.g. only ``CLOSE`` of day D
shocked), and no defect survives to the build -- the only known OHLC defect
(2022-04-27 1m minute) is filtered by the 1m/lake QA and the real daily lake has
0 violations. ``enforce_invariants=True`` is the strict QA mode: it additionally
drops bars violating the invariants (0 rows on the frozen lake).

On the real frozen daily lake every anomaly branch is a no-op (measured: 0
duplicate TRADEDATE, 0 ``OPEN==0`` with ``CLOSE!=0``, 0 OHLC violations, 0 timed
TRADEDATE; ``OPEN==0`` rows all already have ``CLOSE==0``). The warm-up proof
rebuilds the frozen labels ``RUN-20261201-112000-b4cbe99`` (519/519 parquet
SHA256) and the F2/v1b store ``F2/v1b`` (515/515) byte-identically.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DAILY_REQUIRED = ("TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE")
OPTIONAL_DAILY_COLS = ("VOLUME", "OPENPOSITION")


def normalize_daily(
    daily: pd.DataFrame,
    *,
    enforce_invariants: bool = False,
) -> pd.DataFrame:
    """Return a cleaned, ``TRADEDATE``-sorted copy of ``daily`` (module doc).

    ``enforce_invariants=True`` additionally drops bars with ``low > open`` or
    ``low > close`` or ``high < open`` or ``high < close`` (strict QA mode; on
    the frozen lake this drops 0 rows).
    """
    if not isinstance(daily, pd.DataFrame):
        raise TypeError(f"daily must be a pandas DataFrame, got {type(daily)!r}")
    for col in DAILY_REQUIRED:
        if col not in daily.columns:
            raise ValueError(f"daily must have a {col!r} column")
    df = daily.copy()
    df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"], errors="coerce").dt.normalize()
    for col in DAILY_REQUIRED[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in OPTIONAL_DAILY_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    # all-NaN placeholder rows (no OHLC content) fall out of this dropna, as do
    # partial-NaN rows -- exactly the old features dropna semantics.
    df = df.dropna(subset=list(DAILY_REQUIRED))
    df = df[df["CLOSE"] != 0]
    df = df.drop_duplicates(subset=["TRADEDATE"], keep="first")
    if enforce_invariants:
        o = df["OPEN"].to_numpy(dtype=float)
        h = df["HIGH"].to_numpy(dtype=float)
        lo = df["LOW"].to_numpy(dtype=float)
        c = df["CLOSE"].to_numpy(dtype=float)
        bad = (lo > o) | (lo > c) | (h < o) | (h < c)
        if bad.any():
            df = df.loc[~bad]
    # OPEN==0 rows pass through unchanged (numeric 0): the gap_d0/intraday sites
    # guard them to NaN, never a silent 0/close-1 == -1. Mapping here to NaN
    # would desync atr_wilder (which drops NaN-OPEN rows) -- rejected.
    return df.sort_values("TRADEDATE").reset_index(drop=True)


__all__ = ["normalize_daily", "DAILY_REQUIRED", "OPTIONAL_DAILY_COLS"]
