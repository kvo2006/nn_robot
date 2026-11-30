"""Deterministic baseline decision policies (phase 2, step 7) -- pure functions.

Spec: docs/architecture/backtest-engine.md section 4 (policies), backtest.yaml
``backtest.baselines``. Every policy is a pure function producing a boolean
*mask* on the rows of the (daily-selected) label table; the engine applies the
mask and takes over side/portfolio logic. No RNG is used except the explicit
``random_entries`` control (deterministic seed); all functions are I/O-free.

Label-table schema (labeling.md section 7): rows carry at least ``secid`` and
``t0`` (UTC datetime of the decision begin-bar). Time handling is UTC; the
daily decision bar is chosen at 15:55 UTC (= 18:55 MSK).
"""
from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

# Mirrors configs/backtest.yaml ``backtest.decision``.
DEFAULT_TIME_UTC = "15:55"
DEFAULT_WINDOW_UTC_MIN = ("15:45", "16:05")

_RE_TIME = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$")


def _time_to_seconds(value: Any) -> int:
    """Parse ``"HH:MM"`` / ``"HH:MM:SS"`` / ``datetime.time`` into seconds-since-midnight."""
    if isinstance(value, str):
        m = _RE_TIME.match(value.strip())
        if not m:
            raise ValueError(f"time must be 'HH:MM' or 'HH:MM:SS', got {value!r}")
        h, mi, s = int(m.group(1)), int(m.group(2)), int(m.group(3) or "0")
    elif hasattr(value, "hour") and hasattr(value, "minute"):
        h, mi, s = value.hour, value.minute, getattr(value, "second", 0)
    else:
        raise TypeError(f"time must be a str or datetime.time, got {value!r}")
    if not (0 <= h <= 23 and 0 <= mi <= 59 and 0 <= s <= 59):
        raise ValueError(f"time out of range: {value!r}")
    return h * 3600 + mi * 60 + s


def _validate_df(df: Any) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"df must be a pandas DataFrame, got {type(df)!r}")
    missing = {"secid", "t0"} - set(df.columns)
    if missing:
        raise ValueError(f"df missing required columns {sorted(missing)}; got {list(df.columns)}")
    if len(df) == 0:
        return df
    ts = pd.to_datetime(df["t0"], errors="raise", utc=True)
    if ts.isna().any():
        raise ValueError("df['t0'] contains NaT timestamps")
    return df


def select_daily_candidates(
    df: pd.DataFrame,
    time_utc: Any = DEFAULT_TIME_UTC,
    window_utc_min: Sequence[Any] = DEFAULT_WINDOW_UTC_MIN,
) -> pd.DataFrame:
    """Choose exactly one decision bar per ``(secid, calendar day of t0)``.

    For each ``(secid, day)`` only bars whose UTC time-of-day falls inside the
    window ``[window_utc_min[0], window_utc_min[1]]`` are eligible; if the
    window contains no bar the day is skipped. Among the eligible bars the one
    whose ``t0`` time-of-day is closest to ``time_utc`` (in absolute seconds)
    is selected; ties keep the chronologically earlier bar (deterministic).

    Returns a subset of ``df`` preserving its original row order (a copy). The
    candidates of the engine's daily decision channel (backtest-engine.md §4).
    """
    df = _validate_df(df)
    if len(window_utc_min) != 2:
        raise ValueError(f"window_utc_min must be (start, end), got {window_utc_min!r}")
    target = _time_to_seconds(time_utc)
    w_start = _time_to_seconds(window_utc_min[0])
    w_end = _time_to_seconds(window_utc_min[1])
    if w_start > w_end:
        raise ValueError(
            f"window start {window_utc_min[0]} must not be after end {window_utc_min[1]}"
        )

    ts = pd.to_datetime(df["t0"], errors="raise", utc=True)
    secs = ts.dt.hour * 3600 + ts.dt.minute * 60 + ts.dt.second

    in_window = (secs.to_numpy(dtype=np.int64) >= w_start) & (
        secs.to_numpy(dtype=np.int64) <= w_end
    )
    pos = np.flatnonzero(in_window)
    if len(pos) == 0:
        return df.iloc[0:0].copy()

    keys = (
        df["secid"].astype(str).to_numpy()[pos]
        + "@"
        + ts.dt.normalize().astype(str).to_numpy()[pos]
    )
    dist = (secs.to_numpy(dtype=np.int64)[pos] - target).__abs__()
    # One candidate per (secid, day): the closest bar to the target, ties ->
    # first in scan order (stable via np.lexsort on position).
    order = np.lexsort((pos, dist))
    keep: list[int] = []
    seen: set[str] = set()
    for j in order:
        key = keys[j]
        if key not in seen:
            seen.add(key)
            keep.append(pos[j])
    return df.iloc[np.sort(keep)].copy()


def apply_mask(df: pd.DataFrame, mask: Any) -> pd.DataFrame:
    """Boolean mask applied to ``df`` rows (positional alignment, no I/O)."""
    df = _validate_df(df)
    m = np.asarray(mask)
    if m.dtype != bool:
        raise TypeError(f"mask must be boolean, got dtype {m.dtype}")
    if m.ndim != 1 or len(m) != len(df):
        raise ValueError(
            f"mask length {len(m)} does not match df length {len(df)}"
        )
    return df[m]


def always_long_mask(daily_candidates: pd.DataFrame) -> np.ndarray:
    """All daily candidates are long entries (every row True).

    The engine combines this mask with ``side == +1`` label filtering to obtain
    the always-long policy (backtest-engine.md section 4). Returns a boolean
    numpy array of length ``len(daily_candidates)``.
    """
    df = _validate_df(daily_candidates)
    return np.ones(len(df), dtype=bool)


def momentum_mask(
    daily_candidates: pd.DataFrame,
    daily_closes: Mapping[str, pd.Series],
    lookback: int = 5,
    threshold: float = 0.0,
) -> np.ndarray:
    """Point-in-time momentum (long: ``mom >= threshold``) over daily candidates.

    For a candidate with decision day ``D`` (day of ``t0``):

        mom = close(D-1) / close(D-1-lookback) - 1

    where ``D-1`` is the *last trading day strictly before* ``D`` in the
    contract's own close series and ``D-1-lookback`` is ``lookback`` positions
    before it. Only completed past days are used -- the close of day ``D`` is
    never read (no lookahead; adding/changing ``close(D)`` cannot change the
    mask). A candidate whose contract lacks the required history (or is absent
    from ``daily_closes``) gets ``False`` (no signal).

    ``daily_closes`` maps ``secid`` -> ``pd.Series`` of close values indexed by
    ``TRADEDATE`` (datetime-like). Deterministic.
    """
    df = _validate_df(daily_candidates)
    if not isinstance(daily_closes, Mapping):
        raise TypeError(
            f"daily_closes must be a Mapping[str, pd.Series], got {type(daily_closes)!r}"
        )
    if isinstance(lookback, bool) or not isinstance(lookback, (int, np.integer)):
        raise TypeError(f"lookback must be an int, got {lookback!r}")
    if lookback < 1:
        raise ValueError(f"lookback must be >= 1, got {lookback}")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError(f"threshold must be a number, got {threshold!r}")
    if not math.isfinite(threshold):
        raise ValueError(f"threshold must be finite, got {threshold!r}")

    ts = pd.to_datetime(df["t0"], errors="raise", utc=True)
    day_D = ts.dt.normalize().to_numpy(dtype="datetime64[ns]")
    secids = df["secid"].astype(str).to_numpy()

    # Pre-normalise each contract's close history once: sorted unique dates and
    # values, with searchsorted used for point-in-time lookups.
    histories: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for secid, s in daily_closes.items():
        if not isinstance(s, pd.Series):
            raise TypeError(f"daily_closes[{secid!r}] must be a pd.Series")
        idx = pd.to_datetime(s.index, errors="raise", utc=True)
        norm = idx.normalize().to_numpy(dtype="datetime64[ns]")
        order = np.argsort(norm, kind="stable")
        dates = norm[order]
        vals = np.asarray(s.to_numpy(), dtype=float)[order]
        if np.any(~np.isfinite(vals)):
            raise ValueError(f"daily_closes[{secid!r}] contains non-finite values")
        histories[str(secid)] = (dates, vals)

    out = np.zeros(len(df), dtype=bool)
    for i in range(len(df)):
        hist = histories.get(secids[i])
        if hist is None:
            continue
        dates, vals = hist
        # Position of day D in the sorted close calendar (left insert).
        insert = int(np.searchsorted(dates, day_D[i], side="left"))
        prev_pos = insert - 1                    # last trading day strictly < D
        base_pos = prev_pos - lookback
        if prev_pos < 0 or base_pos < 0:
            continue                             # not enough history -> no signal
        denom = vals[base_pos]
        if denom <= 0.0:
            continue                             # degenerate close -> no signal
        mom = vals[prev_pos] / denom - 1.0
        out[i] = bool(mom >= threshold)
    return out


def random_entries_mask(
    daily_candidates: pd.DataFrame,
    fraction: float,
    seed: int,
) -> np.ndarray:
    """Deterministic random control: keep each candidate with prob ``fraction``.

    Uses ``numpy.random.default_rng(seed)`` (independent Bernoulli per row), so
    the same seed reproduces the exact mask and different seeds differ
    (backtest-engine.md section 4: luck control against gap synchrony).
    """
    df = _validate_df(daily_candidates)
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        raise TypeError(f"fraction must be a number, got {fraction!r}")
    if not math.isfinite(fraction) or not (0.0 <= fraction <= 1.0):
        raise ValueError(f"fraction must be in [0, 1], got {fraction!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an int, got {seed!r}")
    rng = np.random.default_rng(int(seed))
    return rng.random(len(df)) < fraction


__all__ = [
    "DEFAULT_TIME_UTC",
    "DEFAULT_WINDOW_UTC_MIN",
    "select_daily_candidates",
    "apply_mask",
    "always_long_mask",
    "momentum_mask",
    "random_entries_mask",
]
