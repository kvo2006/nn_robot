"""Options history ingest (ISS ``history/.../options/securities.json``) — PLAN-20261204
step 2 (ADR-0023), T-20261204-01/02.

Fetches the FORTS options *daily settlement* row set per (asset, trading day) for
the 13 F4 families that have options (PT/PD/MMI = none). ISS honors only the
``date=`` parameter for this endpoint (the ``from``/``till`` range is ignored:
a range request returns the latest day, verified 2026-12-04), so each (asset,
day) is one fetch with ``start`` pagination (limit=100) until a short page.

Layout (``data/raw/options_history/<run>/<AC>/...``):
- ``<YYYY>.parquet``          — consolidated yearly table (fixed 17-column schema,
                               sorted by TRADEDATE, SECID; deterministic bytes).
- ``days/<YYYY-MM-DD>.parquet`` — raw per-day chunk (the resume unit; a day whose
                               fetch returned 0 rows is recorded, not written).
- ``run.json`` / ``manifest.json`` (SHA256 of every yearly parquet).

PIT contract: rows are keyed by their own ``TRADEDATE``; consumers align as-of
(``TRADEDATE < D``). Nothing here reads the decision grid — the grid lives in the
feature builder.

Pure module: network + I/O only in ``scripts/ingest_options.py``; functions here
are import-safe and testable.
"""
from __future__ import annotations

import hashlib
import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

# Raw ISS column order for the options history block (verified 2026-12-04).
OPTIONS_HISTORY_COLUMNS: list[str] = [
    "BOARDID", "TRADEDATE", "SECID", "OPEN", "LOW", "HIGH", "CLOSE",
    "OPENPOSITIONVALUE", "VALUE", "VOLUME", "OPENPOSITION", "SETTLEPRICE",
    "WAPRICE", "CHANGE", "QTY", "NUMTRADES", "THEOR_PRICE",
]

_OPTI_NUMERIC_COLUMNS: list[str] = [
    "OPEN", "LOW", "HIGH", "CLOSE", "OPENPOSITIONVALUE", "VALUE", "VOLUME",
    "OPENPOSITION", "SETTLEPRICE", "WAPRICE", "CHANGE", "QTY", "NUMTRADES",
    "THEOR_PRICE",
]

_RUN_TS_RE = re.compile(r"RUN-(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})-")

# F4 asset -> options ASSETCODE on ISS (options-o-block.md §1; PT/PD/MMI = none).
OPTIONS_ASSETCODE: dict[str, str] = {
    "Si": "Si", "RI": "RTS", "BR": "BR", "GD": "GOLD", "SV": "SILV",
    "SR": "SBRF", "GZ": "GAZR", "EU": "EU", "AF": "AFLT", "LK": "LKOH",
    "CR": "CNY", "NA": "NASD", "SF": "SPYF",
}
# Assets with options (no MMI/PT/PD).
OPTIONS_ASSETS: list[str] = list(OPTIONS_ASSETCODE)

PAGE_LIMIT_DEFAULT = 100
RATE_PER_MINUTE_DEFAULT = 30
RETRY_DEFAULTS = {"attempts": 4, "base_delay_s": 0.5, "max_delay_s": 8.0}
FIXED_RUN_UTC = datetime(2026, 12, 4, 0, 0, 0, tzinfo=timezone.utc)


def run_timestamp(run_id: str) -> str:
    """Deterministic ``created_utc`` from the RUN-... timestamp (labels_daily
    convention; falls back to a fixed epoch)."""
    m = _RUN_TS_RE.match(str(run_id))
    if m:
        y, mo, d, h, mi, s = (int(x) for x in m.groups())
        return datetime(y, mo, d, h, mi, s, tzinfo=timezone.utc).isoformat()
    return FIXED_RUN_UTC.isoformat()


def trading_days_from_front(front_calendar: pd.DataFrame,
                            start: date, end: date) -> list[date]:
    """Unique FORTS trading days in ``[start, end]`` from the front calendar.

    ``front_calendar`` : the project's ``front_calendar.parquet`` (has ``day``).
    Returns sorted python dates.
    """
    if not len(front_calendar) or "day" not in front_calendar.columns:
        raise ValueError("front calendar has no 'day' column")
    days = pd.to_datetime(front_calendar["day"], errors="coerce").dropna()
    days = days.dt.tz_localize(None) if days.dt.tz is not None else days
    dts = days.dt.normalize()
    mask = (dts >= pd.Timestamp(start)) & (dts <= pd.Timestamp(end))
    uniq = sorted({d.date() for d in dts[mask]})
    return uniq


def normalize_day_frame(rows: Sequence[Sequence[Any]],
                        columns: Sequence[str]) -> pd.DataFrame:
    """Raw ISS page rows for one day (all pages) -> canonical day frame.

    Numeric columns coerced to float64, TRADEDATE -> datetime64[ns], SECID ->
    str; sorted by (TRADEDATE, SECID); reindexed to the fixed 17-column schema.
    Deterministic.
    """
    if not rows:
        return pd.DataFrame(columns=OPTIONS_HISTORY_COLUMNS)
    df = pd.DataFrame(rows, columns=list(columns))
    for col in _OPTI_NUMERIC_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    if "TRADEDATE" not in df.columns:
        df["TRADEDATE"] = pd.NaT
    df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"], errors="coerce").dt.normalize()
    if "SECID" not in df.columns:
        df["SECID"] = ""
    df["SECID"] = df["SECID"].astype(str)
    df = (df.drop_duplicates(subset=["TRADEDATE", "SECID"])
            .sort_values(["TRADEDATE", "SECID"], kind="stable"))
    return df.reindex(columns=OPTIONS_HISTORY_COLUMNS).reset_index(drop=True)


def consolidate_year(day_files: Iterable[Path]) -> pd.DataFrame:
    """Concatenate per-day parquet chunks (sorted) into a deterministic yearly
    frame with the fixed column order."""
    paths = sorted(Path(p) for p in day_files)
    if not paths:
        return pd.DataFrame(columns=OPTIONS_HISTORY_COLUMNS)
    parts = [pd.read_parquet(p) for p in paths]
    df = pd.concat(parts, ignore_index=True)
    df = (df.drop_duplicates(subset=["TRADEDATE", "SECID"])
            .sort_values(["TRADEDATE", "SECID"], kind="stable"))
    return df.reindex(columns=OPTIONS_HISTORY_COLUMNS).reset_index(drop=True)


def _day_list_for_year(year: int, asset_parquet: Path) -> list[date]:
    """Completed day-classes of ``data/raw/options_history/<run>/<AC>/days/``."""
    days_dir = asset_parquet / "days"
    out: list[date] = []
    if not days_dir.is_dir():
        return out
    for p in sorted(days_dir.glob("*.parquet")):
        try:
            out.append(date.fromisoformat(p.stem))
        except ValueError:
            continue
    return out


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


__all__ = [
    "OPTIONS_HISTORY_COLUMNS", "OPTIONS_ASSETCODE", "OPTIONS_ASSETS",
    "PAGE_LIMIT_DEFAULT", "RATE_PER_MINUTE_DEFAULT", "RETRY_DEFAULTS",
    "run_timestamp", "trading_days_from_front", "normalize_day_frame",
    "consolidate_year", "_day_list_for_year", "sha256_bytes", "sha256_file",
]
