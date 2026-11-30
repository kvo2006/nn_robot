"""Triple-barrier labeling + meta-label target (docs/architecture/labeling.md, ADR-0002).

Per-contract 1m candles become labeled samples with the exact output schema of
labeling.md §7 (plus ``atr_na``, task T-3a)::

    t0, t1, side, entry, sl, tp, y, barrier, is_timeout, gap_sl,
    atr_pct, fill_price, r_multiple, atr_na

ATR is Wilder-RMA over the contract's **daily** bars, used point-in-time:
``D_ref`` is the last completed trading day *strictly before* the decision
bar's date (labeling.md §4), so a sample never reads today's daily close.

Point-in-time / no-lookahead guarantees:
- entry is the ``open`` of the bar immediately after the decision bar, with an
  adverse entry-slippage applied (costs.yaml ``entry_bps``);
- TP/SL barriers are scanned on bars *strictly after* the decision bar, up to
  H trading days (vertical barrier); bars after the sample's ``t1`` never
  affect it (the shock-rebuild test in tests/test_no_lookahead.py checks this);
- ATR uses only daily bars before the decision bar's date.

Determinism: there is no RNG, no seed, no network -- identical input always
produces a byte-identical DataFrame. All tunables come from
:class:`LabelsConfig` (configs/labels.yaml); magic numbers are forbidden.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

# Project root, computed from this file (src/nn_robot/data/labels.py):
# parents[0]=data, [1]=nn_robot, [2]=src, [3]=<project root>.
# Never hard-code absolute paths (e.g. Windows drive letters) anywhere.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LABELS_YAML = PROJECT_ROOT / "configs" / "labels.yaml"

# Basis points per unit (1 bps = 1e-4).
_BPS = 1e4

# Exact output schema of labeling.md §7 (+ atr_na), in column order.
LABELS_COLUMNS: list[str] = [
    "t0", "t1", "side", "entry", "sl", "tp", "y", "barrier",
    "is_timeout", "gap_sl", "atr_pct", "fill_price", "r_multiple", "atr_na",
]

# Required raw-candle columns (labeling.md §2); volume/value are not needed.
_CANDLE_REQUIRED = ("begin", "open", "high", "low", "close")
_DAILY_REQUIRED = ("TRADEDATE", "CLOSE")


class AtrConfig(BaseModel):
    """ATR parameters (labels.yaml ``labeling.atr``, labeling.md §4)."""

    period: int = Field(default=14, ge=1)
    anchor: str = "daily"
    point_in_time: str = "prev_day_close"


class LabelsConfig(BaseModel):
    """Triple-barrier parameters (configs/labels.yaml, labeling.md §3).

    All thresholds live here; the code below reads them, so changing an
    assumption is a config + ADR change, never a magic-number edit.
    """

    k_sl: float = Field(default=2.0, gt=0.0)
    k_tp: float = Field(default=3.4, gt=0.0)
    h_trading_days: int = Field(default=3, ge=1)
    timeout_is_loss: bool = True
    atr: AtrConfig = Field(default_factory=AtrConfig)
    entry_slippage_bps: float = Field(default=2.0, ge=0.0)
    stop_gap_slippage_bps: float = Field(default=10.0, ge=0.0)
    tp_limit_slippage_bps: float = Field(default=0.0, ge=0.0)
    decide_every: str = "1m"

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "LabelsConfig":
        """Load ``labeling`` from configs/labels.yaml (root resolved from __file__).

        ``path`` is only overridden in tests; production always uses the
        project-local config.
        """
        import yaml

        cfg_path = Path(path) if path is not None else DEFAULT_LABELS_YAML
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "labeling" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'labeling' key")
        return cls.model_validate(raw["labeling"])


# ---------------------------------------------------------------------------
# Daily / ATR primitives (labeling.md §4)
# ---------------------------------------------------------------------------


def _daily_bars(daily_series: pd.DataFrame) -> pd.DataFrame:
    """Normalized trading-day bars: rows with a usable close, sorted by date.

    ISS daily rows for non-trading days carry NaN (or a 0 sentinel) CLOSE
    (ingest cycle-2 §5); such rows are dropped so they never distort ATR
    (C_prev is the previous *trading* day's close).
    """
    if not isinstance(daily_series, pd.DataFrame):
        raise ValueError("daily_series must be a pandas DataFrame")
    for col in _DAILY_REQUIRED:
        if col not in daily_series.columns:
            raise ValueError(f"daily_series must have a {col!r} column")
    df = daily_series.copy()
    df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"], errors="coerce")
    for col in ("OPEN", "HIGH", "LOW", "CLOSE"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE"])
    df = df[df["CLOSE"] != 0]
    return df.sort_values("TRADEDATE").reset_index(drop=True)


def trading_days(daily_series: pd.DataFrame) -> np.ndarray:
    """The contract's trading days: unique ``TRADEDATE`` with a non-zero close.

    Returns a sorted ``np.ndarray`` of ``datetime64[ns]`` (labeling.md §4).
    """
    bars = _daily_bars(daily_series)
    if len(bars) == 0:
        return np.array([], dtype="datetime64[ns]")
    return np.unique(bars["TRADEDATE"].astype("datetime64[ns]").to_numpy())


def _wilder_rma(values: np.ndarray, period: int) -> np.ndarray:
    """Wilder RMA: seed = mean of the first ``period`` values, then
    ``x_D = (x_{D-1}*(period-1) + v_D) / period``. Returns NaN before the seed.
    """
    out = np.full(len(values), np.nan, dtype=float)
    if period > len(values):
        return out
    out[period - 1] = float(np.mean(values[:period]))
    for i in range(period, len(values)):
        out[i] = (out[i - 1] * (period - 1) + values[i]) / period
    return out


def atr_wilder(daily_series: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Wilder-RMA average true range over the contract's trading-day bars.

    ``TR(D) = max(H-L, |H - C_prev|, |L - C_prev|)`` on true (non-NaN) daily
    bars; missing non-trading rows do not distort the value because C_prev is
    the previous trading day's close (labeling.md §4).

    Returns a DataFrame indexed by ``TRADEDATE`` (datetime64[ns]) with columns
    ``atr`` and ``atr_pct = atr / CLOSE(D)``. Rows before the first ``period``
    TRs have NaN ATR -- decision bars whose ``D_ref`` falls there yield
    ``atr_na`` samples (insufficient history).
    """
    if int(period) < 1:
        raise ValueError(f"period must be >= 1, got {period!r}")
    bars = _daily_bars(daily_series)
    dates = (
        bars["TRADEDATE"].astype("datetime64[ns]").to_numpy()
        if len(bars)
        else np.array([], dtype="datetime64[ns]")
    )
    out = pd.DataFrame({"atr": pd.Series(dtype=float), "atr_pct": pd.Series(dtype=float)},
                       index=pd.DatetimeIndex([], dtype="datetime64[ns]"))
    if len(bars) == 0:
        return out
    close = bars["CLOSE"].to_numpy(dtype=float)
    high = bars["HIGH"].to_numpy(dtype=float)
    low = bars["LOW"].to_numpy(dtype=float)
    prev_close = np.empty_like(close)
    prev_close[0] = np.nan
    prev_close[1:] = close[:-1]
    tr = np.maximum.reduce([
        high - low,
        np.abs(high - prev_close),
        np.abs(low - prev_close),
    ])
    tr[0] = high[0] - low[0]  # no prior close on the very first bar
    atr = _wilder_rma(tr, int(period))
    out = pd.DataFrame(
        {"atr": atr, "atr_pct": atr / close},
        index=pd.DatetimeIndex(dates),
    )
    return out


# ---------------------------------------------------------------------------
# Point-in-time bar bookkeeping
# ---------------------------------------------------------------------------


def _validate_candles(candles: pd.DataFrame) -> pd.DataFrame:
    """Check the raw-candle contract (labeling.md §2) and normalize OHLC.

    ``begin`` must be strictly monotonic (no duplicates) -- this is the PIT
    backbone every sample scans along; violations fail fast rather than being
    silently re-ordered.
    """
    if not isinstance(candles, pd.DataFrame):
        raise ValueError("candles must be a pandas DataFrame")
    for col in _CANDLE_REQUIRED:
        if col not in candles.columns:
            raise ValueError(f"candles must have a {col!r} column")
    out = candles.copy()
    out["begin"] = pd.to_datetime(out["begin"], errors="raise", utc=True)
    for col in ("open", "high", "low", "close"):
        out[col] = pd.to_numeric(out[col], errors="raise")
    begins = out["begin"]
    if not begins.is_monotonic_increasing or begins.duplicated().any():
        raise ValueError("candles 'begin' must be strictly monotonic (unique)")
    return out


def _day_ordinals(candles: pd.DataFrame, trade_days: np.ndarray) -> np.ndarray:
    """Per-bar index of its own trading day in the contract calendar.

    Uses ``last trading day <= date(bar)`` (a bar on a non-trading date maps to
    the nearest preceding trading day); bars before all trading days get -1.
    """
    n = len(candles)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if len(trade_days) == 0:
        return np.full(n, -1, dtype=np.int64)
    day_dates = (
        candles["begin"].dt.tz_localize(None)
        .astype("datetime64[ns]").dt.normalize().to_numpy()
    )
    pos = np.searchsorted(trade_days, day_dates, side="left")
    m = len(trade_days)
    exact = np.zeros(n, dtype=bool)
    exact = np.where(pos < m, trade_days[np.clip(pos, 0, m - 1)] == day_dates, False)
    return np.where(exact & (pos < m), pos, pos - 1).astype(np.int64)


def _atr_lookup(candles: pd.DataFrame, atr_frame: pd.DataFrame,
               day_ord: np.ndarray) -> np.ndarray:
    """Point-in-time atr_pct per bar: value at ``D_ref = own day - 1``.

    Bars on the first trading day (no D_ref) or whose D_ref has no ATR yet
    (fewer than ``period`` TRs) get NaN -> ``atr_na`` samples.
    """
    n = len(candles)
    values = (
        atr_frame["atr_pct"].to_numpy(dtype=float)
        if len(atr_frame)
        else np.array([], dtype=float)
    )
    atr_pct = np.full(n, np.nan, dtype=float)
    if len(values) == 0:
        return atr_pct
    d_ref = day_ord - 1
    usable = d_ref >= 0
    atr_pct[usable] = values[np.clip(d_ref[usable].astype(np.int64), 0, len(values) - 1)]
    return atr_pct


def _prepare(candles: pd.DataFrame, config: LabelsConfig,
             daily: pd.DataFrame | None) -> pd.DataFrame:
    """Attach point-in-time per-bar columns: day ordinal, atr_pct, usable flag.

    When ``daily`` is given, the trading-day calendar and the Wilder ATR come
    from the contract's daily bars. When ``daily`` is None, the caller has
    pre-joined a point-in-time ``atr_pct`` column onto ``candles`` and the
    trading-day calendar is taken as the unique bar dates of ``candles`` (the
    minimal ``triple_barrier(candles, *, config, side)`` calling convention).
    """
    work = candles.copy()
    if daily is not None:
        atr_frame = atr_wilder(daily, config.atr.period)
        trade_days = (
            atr_frame.index.to_numpy(dtype="datetime64[ns]")
            if len(atr_frame) else np.array([], dtype="datetime64[ns]")
        )
        day_ord = _day_ordinals(work, trade_days)
        work["atr_pct"] = _atr_lookup(work, atr_frame, day_ord)
    else:
        if "atr_pct" not in work.columns:
            raise ValueError(
                "triple_barrier/meta_label need `daily` (for daily-anchored ATR) "
                "or a point-in-time `atr_pct` column on candles"
            )
        work["atr_pct"] = pd.to_numeric(work["atr_pct"], errors="coerce")
        trade_days = np.unique(
            work["begin"].dt.tz_localize(None)
            .astype("datetime64[ns]").dt.normalize().to_numpy()
        )
        day_ord = _day_ordinals(work, trade_days)
    work["day_ord"] = day_ord
    work["atr_ok"] = work["atr_pct"].notna() & (work["day_ord"] >= 0)
    return work


# ---------------------------------------------------------------------------
# Triple-barrier core
# ---------------------------------------------------------------------------


def _label_samples(candles: pd.DataFrame, config: LabelsConfig,
                   sides: np.ndarray, daily: pd.DataFrame | None) -> pd.DataFrame:
    """Build §7 samples for every bar ``t`` in ``1 .. len-1`` with the given
    per-bar side (constant for triple_barrier, per-sample for meta_label)."""
    # Fewer than 2 bars -> no candidate has a next bar (`next_open`), so there
    # are never any samples; return the empty §7 frame before requiring an ATR
    # source (degenerate inputs must not fail on the daily dependency).
    if len(candles) < 2:
        return _build_frame([])
    work = _prepare(candles, config, daily)
    n = len(work)
    begins = work["begin"].to_numpy()
    opens = work["open"].to_numpy(dtype=float)
    highs = work["high"].to_numpy(dtype=float)
    lows = work["low"].to_numpy(dtype=float)
    closes = work["close"].to_numpy(dtype=float)
    day_ord = work["day_ord"].to_numpy(dtype=np.int64)
    atr_pct = work["atr_pct"].to_numpy(dtype=float)
    atr_ok = work["atr_ok"].to_numpy(dtype=bool)

    h = int(config.h_trading_days)
    entry_slip = float(config.entry_slippage_bps) / _BPS
    gap_slip = float(config.stop_gap_slippage_bps) / _BPS

    records: list[dict[str, Any]] = []
    for i in range(0, n - 1):  # candidate needs a next bar (next_open)
        nb = i + 1
        t0 = begins[i]
        side = int(sides[i])
        if not (atr_ok[i] and day_ord[nb] >= 0):
            records.append(_na_record(t0, side))
            continue

        entry = opens[nb] * (1.0 + side * entry_slip)
        atr = atr_pct[i]
        sl = entry * (1.0 - side * config.k_sl * atr)
        tp = entry * (1.0 + side * config.k_tp * atr)

        # Vertical barrier: scan from the entry bar through the H-th trading
        # day (counting the entry bar's day as day 1), inclusive.
        deadline_ord = day_ord[nb] + h - 1
        end = int(np.searchsorted(day_ord, deadline_ord, side="right")) - 1
        if end > n - 1:
            end = n - 1
        if end < nb:
            end = nb

        w_high = highs[nb:end + 1]
        w_low = lows[nb:end + 1]
        w_open = opens[nb:end + 1]
        if side == 1:  # long
            tp_hit = w_high >= tp
            sl_hit = w_low <= sl
        else:  # short (mirrored)
            tp_hit = w_low <= tp
            sl_hit = w_high >= sl

        any_hit = tp_hit | sl_hit
        if not any_hit.any():
            k = end
            barrier = "time"
            is_timeout = True
            gap_sl = False
            fill = closes[k]
            y = 0
        else:
            k = nb + int(np.argmax(any_hit))  # first bar touching a barrier
            if sl_hit[k - nb]:
                # Conservative ambiguity rule (ADR-0002): same-bar both -> SL.
                barrier = "sl"
                is_timeout = False
                if side == 1:
                    gap_sl = bool(w_open[k - nb] <= sl)
                else:
                    gap_sl = bool(w_open[k - nb] >= sl)
                if gap_sl:
                    # Gap through SL: fill at open shifted adversely.
                    fill = w_open[k - nb] * (1.0 - side * gap_slip)
                else:
                    fill = sl  # stop-market touch fill at the level (§5.5)
                y = 0
            else:
                barrier = "tp"
                is_timeout = False
                gap_sl = False
                fill = tp  # limit fill at the TP level (§5.6)
                y = 1

        denom = abs(entry - sl)
        r_multiple = side * (fill - entry) / denom if denom > 0.0 else np.nan
        records.append(
            {
                "t0": t0, "t1": begins[k], "side": side,
                "entry": entry, "sl": sl, "tp": tp, "y": y,
                "barrier": barrier, "is_timeout": is_timeout, "gap_sl": gap_sl,
                "atr_pct": atr, "fill_price": fill, "r_multiple": r_multiple,
                "atr_na": False,
            }
        )

    return _build_frame(records)


def _na_record(t0: Any, side: int) -> dict[str, Any]:
    """Placeholder row for a sample we cannot label (insufficient ATR history).

    ``barrier='na'`` and ``y=0`` are non-labels; downstream must filter
    ``atr_na == False`` before training (labeling.md §4).
    """
    return {
        "t0": t0, "t1": pd.NaT, "side": side,
        "entry": np.nan, "sl": np.nan, "tp": np.nan, "y": 0,
        "barrier": "na", "is_timeout": False, "gap_sl": False,
        "atr_pct": np.nan, "fill_price": np.nan, "r_multiple": np.nan,
        "atr_na": True,
    }


def _build_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Assemble §7 DataFrame in exact column order with fixed dtypes."""
    out = pd.DataFrame(records, columns=LABELS_COLUMNS)
    out["t0"] = pd.to_datetime(out["t0"], errors="coerce", utc=True)
    out["t1"] = pd.to_datetime(out["t1"], errors="coerce", utc=True)
    out["side"] = out["side"].astype("int8")
    out["y"] = out["y"].astype("int8")
    out["is_timeout"] = out["is_timeout"].astype(bool)
    out["gap_sl"] = out["gap_sl"].astype(bool)
    out["atr_na"] = out["atr_na"].astype(bool)
    for col in ("entry", "sl", "tp", "atr_pct", "fill_price", "r_multiple"):
        out[col] = out[col].astype("float64")
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def triple_barrier(
    candles: pd.DataFrame,
    *,
    config: LabelsConfig,
    side: int,
    daily: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Triple-barrier labels for one contract (labeling.md §5).

    Parameters
    ----------
    candles : 1m candles with ``begin`` (UTC, strictly monotonic) and
        ``open/high/low/close`` columns (labeling.md §2).
    config : :class:`LabelsConfig`.
    side : +1 (long) or -1 (short).
    daily : contract daily bars (TRADEDATE/OHLC). Required for the
        daily-anchored, point-in-time ATR; when omitted, ``candles`` must carry
        a pre-joined point-in-time ``atr_pct`` column.

    Returns
    -------
    DataFrame with the exact §7 schema + ``atr_na`` (see :data:`LABELS_COLUMNS`).
    """
    candles = _validate_candles(candles)
    if int(side) not in (1, -1):
        raise ValueError(f"side must be +1 or -1, got {side!r}")
    sides = np.full(len(candles), int(side), dtype=np.int8)
    return _label_samples(candles, config, sides, daily)


def meta_label(
    candles: pd.DataFrame,
    *,
    side_array: np.ndarray | list[int],
    config: LabelsConfig,
    daily: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Meta-label target: triple-barrier with a per-sample side (labeling.md §6).

    ``side_array`` is aligned to ``candles`` (one side per bar; only positions
    1..len-1 are used). The meta-target is the same ``y`` (TP-before-SL) --
    building the meta model itself is Phase 3; here we only construct the
    target and validate it.
    """
    candles = _validate_candles(candles)
    sides = np.asarray(side_array).astype(np.int8)
    if sides.ndim != 1 or len(sides) != len(candles):
        raise ValueError(
            f"side_array must be 1-D with length == len(candles) ({len(candles)}), "
            f"got shape {sides.shape}"
        )
    if not np.isin(sides, (1, -1)).all():
        raise ValueError("side_array values must be +1 or -1")
    return _label_samples(candles, config, sides, daily)


__all__ = [
    "LABELS_COLUMNS",
    "PROJECT_ROOT",
    "DEFAULT_LABELS_YAML",
    "AtrConfig",
    "LabelsConfig",
    "trading_days",
    "atr_wilder",
    "triple_barrier",
    "meta_label",
]
