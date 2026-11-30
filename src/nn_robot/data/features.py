"""Point-in-time feature builder for one contract (docs/architecture/features.md §3).

Every function in this module is *pure* -- no I/O, no network, no RNG. The
only loaders live in ``scripts/features.py``. Features are computed vectorized
on the whole contract (no per-row Python loops), per RULES §4 / spec §3.

Point-in-time contract (spec §3, §4 -- "changed bar of the decision changes
nothing"):

- ``D`` = calendar day (UTC) of the label decision time ``t0``;
- **daily**: rows with ``TRADEDATE <= D-1`` (``D-1`` = last completed trading
  day strictly before ``D`` in the contract's daily series); the **open** of
  day ``D`` is used for ``gap_d0`` and nothing else from day ``D`` is read
  (never ``CLOSE[D]``);
- **intraday**: bars of day ``D`` with ``begin < t0`` -- i.e. bars *completed*
  before the decision. The decision bar itself (``begin == t0``) is **never**
  read: its OHLC/close lie in the future at ``t0``. Changing the decision
  bar's close therefore changes no feature (spec §4 no-lookahead test);
  ``L`` (PIT) = last bar with ``begin < t0``, ``B0`` = first bar of day ``D``
  with ``begin < t0``.

For every feature the docstring of :func:`build_features_for_contract` names
exactly which guarantee keeps it point-in-time.

NaN semantics: incomplete windows produce ``NaN`` plus, for the four spec §3.4
signals, a ``*_na`` flag column. Non-finite values (e.g. division by a zero
std) are coerced to ``NaN`` so downstream consumers see a clean missingness
mask. Imputation is deliberately NOT done here (spec §5: XGBoost handles NaN
natively, logit imputes on train later -- T-8b).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

# Project root, computed from this file (src/nn_robot/data/features.py):
# parents[0]=data, [1]=nn_robot, [2]=src, [3]=<project root>.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FEATURES_YAML = PROJECT_ROOT / "configs" / "features.yaml"

_LN2 = float(math.log(2.0))

# Contract columns of the feature/serving schema (features.md §2).
_DAILY_REQUIRED = ("TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "OPENPOSITION")
_CANDLE_REQUIRED = ("begin", "open", "high", "low", "close", "volume", "value")
_LABEL_REQUIRED = ("secid", "t0", "t1", "side", "y", "barrier", "is_timeout", "gap_sl",
                   "atr_pct", "atr_na")

# Final column order of the per-contract feature frame (spec §6 schema minus
# segment/weights, which dataset.py adds). Order is fixed for reproducibility.
DATASET_COLUMNS: list[str] = [
    # --- identity / label carry-through (features.md §6) ---------------------
    "secid", "t0", "t1", "side", "y", "barrier", "is_timeout", "gap_sl",
    # --- daily features §3.1 ---------------------------------------------------
    "ret_1", "ret_5", "ret_20", "ret_60",
    "vol_daily_5", "vol_daily_20",
    "parkinson_5", "garman_klass_5", "range_5",
    "gap_d0", "vol_z_5", "oi_z_5", "atr_pct",
    # --- intraday features §3.2 ------------------------------------------------
    "intra_ret_d0", "intra_vol_d0", "intra_range_d0", "vwap_dev_d0",
    "cum_vol_ratio_d0", "time_since_open_min", "vol_1m_5d",
    # --- contract meta §3.3 -----------------------------------------------------
    "cluster", "contract_age_days", "money_per_point_log10", "go_log10", "buy_sell_fee",
    # --- missingness flags §3.4 -------------------------------------------------
    "vol_z_na", "oi_z_na", "vwap_dev_na", "atr_na",
    # --- PIT liquidity-gate auxiliaries (spec §5; used by dataset.py) -----------
    "n_daily_closed", "n_bars_d0",
]

# Numeric features handed to models (everything except identity/flag/gate cols).
FEATURE_NAMES: list[str] = [
    "ret_1", "ret_5", "ret_20", "ret_60",
    "vol_daily_5", "vol_daily_20", "parkinson_5", "garman_klass_5", "range_5",
    "gap_d0", "vol_z_5", "oi_z_5", "atr_pct",
    "intra_ret_d0", "intra_vol_d0", "intra_range_d0", "vwap_dev_d0",
    "cum_vol_ratio_d0", "time_since_open_min", "vol_1m_5d",
    "contract_age_days", "money_per_point_log10", "go_log10", "buy_sell_fee",
]
FLAG_COLUMNS: list[str] = ["vol_z_na", "oi_z_na", "vwap_dev_na", "atr_na"]
GATE_COLUMNS: list[str] = ["n_daily_closed", "n_bars_d0"]


# ---------------------------------------------------------------------------
# Configuration (configs/features.yaml)
# ---------------------------------------------------------------------------


class InputsConfig(BaseModel):
    """inputs: run_id/side/secids of the labelled lake read by the CLI."""

    run_id: str = ""
    side: str = "long"
    secids: list[str] = Field(default_factory=list)


class LiquidityGateConfig(BaseModel):
    """liquidity_gate (features.md §5, ADR-0009 Q6) -- PIT, tune via ADR."""

    min_bars_day_before_decision: int = Field(default=5, ge=0)
    min_daily_days: int = Field(default=1, ge=0)


class FeatureWindowsConfig(BaseModel):
    """feature_windows (features.md §3) -- all lookbacks, no magic numbers."""

    daily_returns: list[int] = Field(default_factory=lambda: [1, 5, 20, 60])
    vol_daily_windows: list[int] = Field(default_factory=lambda: [5, 20])
    parkinson_window: int = Field(default=5, ge=1)
    garman_klass_window: int = Field(default=5, ge=1)
    range_window: int = Field(default=5, ge=1)
    vol_z_window: int = Field(default=20, ge=1)
    oi_z_window: int = Field(default=20, ge=1)
    intraday_vol_5d: int = Field(default=5, ge=1)


class SplitConfig(BaseModel):
    """split (features.md §7). Mirrors split.py defaults; a test pins both."""

    train_fraction: float = Field(default=0.70, gt=0.0, lt=1.0)
    validation_fraction: float = Field(default=0.15, gt=0.0, le=0.15)
    test_fraction: float = Field(default=0.15, gt=0.0, le=0.15)
    embargo_trading_days: int = Field(default=5, ge=0)


class WeightsConfig(BaseModel):
    """weights (features.md §7 / features.yaml)."""

    au: bool = True
    class_weights: bool = True
    time_decay: bool = False


class FeatureConfig(BaseModel):
    """Full step-8 dataset config (configs/features.yaml top level)."""

    feature_set: str = "F1"
    version: str = "v1"
    inputs: InputsConfig = Field(default_factory=InputsConfig)
    decision_time_utc: str = "15:55"
    window_utc_min: tuple[str, str] = ("15:45", "16:05")
    liquidity_gate: LiquidityGateConfig = Field(default_factory=LiquidityGateConfig)
    feature_windows: FeatureWindowsConfig = Field(default_factory=FeatureWindowsConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    weights: WeightsConfig = Field(default_factory=WeightsConfig)

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "FeatureConfig":
        """Load the whole configs/features.yaml (top-level keys == fields).

        ``path`` is only overridden in tests; production always uses the
        project-local config.
        """
        import yaml

        cfg_path = Path(path) if path is not None else DEFAULT_FEATURES_YAML
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"{cfg_path}: expected a YAML mapping")
        return cls.model_validate(raw)


# ---------------------------------------------------------------------------
# Daily (completed days <= D-1, + open[D])
# ---------------------------------------------------------------------------


def _normalize_daily(daily: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Clean trading-day bars of one contract; return (frame, dates).

    Rows without a usable OHLC close (NaN or 0 sentinel -- ISS non-trading
    days, ingest cycle-2 §5) are dropped so a "completed day" is a day whose
    close is real. Returns the frame sorted by date and the aligned
    ``datetime64[ns]`` (naive, UTC calendar) date array.
    """
    if not isinstance(daily, pd.DataFrame):
        raise TypeError(f"daily must be a pandas DataFrame, got {type(daily)!r}")
    for col in _DAILY_REQUIRED:
        if col not in daily.columns:
            raise ValueError(f"daily must have a {col!r} column")
    d = daily.copy()
    d["TRADEDATE"] = pd.to_datetime(d["TRADEDATE"], errors="coerce")
    for col in ("OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "OPENPOSITION"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=["TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE"])
    d = d[d["CLOSE"] != 0]
    d = d.sort_values("TRADEDATE").reset_index(drop=True)
    dates = (
        d["TRADEDATE"].dt.normalize().astype("datetime64[ns]").to_numpy()
        if len(d) else np.array([], dtype="datetime64[ns]")
    )
    return d, dates


def _daily_feature_frame(d: pd.DataFrame, fw: FeatureWindowsConfig) -> pd.DataFrame:
    """Per-trading-day feature frame (positional index 0..ndays-1).

    All columns are aligned to the position of the day they describe; they are
    looked up at ``prev = pos(D) - 1`` (or today's open for ``gap_d0``), which
    is the only PIT use. Rolling windows use ``min_periods == window`` so an
    incomplete history yields ``NaN`` (carried by the missingness flags), never
    a partially-populated estimate.
    """
    close = d["CLOSE"].to_numpy(dtype=float)
    opn = d["OPEN"].to_numpy(dtype=float)
    hi = d["HIGH"].to_numpy(dtype=float)
    lo = d["LOW"].to_numpy(dtype=float)
    vol = d["VOLUME"].to_numpy(dtype=float)
    oi = d["OPENPOSITION"].to_numpy(dtype=float)
    n = len(d)

    r = pd.DataFrame({"close": close, "open": opn, "vol": vol}, index=np.arange(n))
    ret = np.full(n, np.nan, dtype=float)
    if n > 1:
        ret[1:] = close[1:] / close[:-1] - 1.0
    r["ret"], _ = _finite(ret)

    for k in fw.daily_returns:
        r[f"ret_{k}"] = _shifted_ratio(close, k)

    for w in fw.vol_daily_windows:
        r[f"vol_daily_{w}"] = r["ret"].rolling(w).std(ddof=1)

    pk = (np.log(hi) - np.log(lo)) ** 2 / (4.0 * _LN2)
    r["parkinson_5"] = np.sqrt(
        np.fmax(pd.Series(pk).rolling(fw.parkinson_window).mean(), 0.0)
    )
    gk = 0.5 * (np.log(hi) - np.log(lo)) ** 2 - (2.0 * _LN2 - 1.0) * (
        np.log(close) - np.log(opn)
    ) ** 2
    # Garman-Klass can go negative on degenerate days (CLOSE far off OPEN in the
    # surviving OHLC); the realized-vol standard floors the square root at 0.
    r["garman_klass_5"] = np.sqrt(
        np.fmax(pd.Series(gk).rolling(fw.garman_klass_window).mean(), 0.0)
    )
    r["range_5"] = pd.Series((hi - lo) / close).rolling(fw.range_window).mean()

    vmean = pd.Series(vol).rolling(fw.vol_z_window).mean()
    vstd = pd.Series(vol).rolling(fw.vol_z_window).std(ddof=1)
    r["vol_z_5"] = _safe_z(vol, vmean, vstd)
    r["vol_mean_20"] = vmean.to_numpy(dtype=float)

    omean = pd.Series(oi).rolling(fw.oi_z_window).mean()
    ostd = pd.Series(oi).rolling(fw.oi_z_window).std(ddof=1)
    r["oi_z_5"] = _safe_z(oi, omean, ostd)

    # map any residual non-finite (0 std -> inf) to NaN == "missing"
    for col in ("vol_z_5", "oi_z_5"):
        r[col] = np.where(np.isfinite(r[col]), r[col], np.nan)
    return r


def _shifted_ratio(close: np.ndarray, k: int) -> np.ndarray:
    """``close[j]/close[j-k] - 1`` for every j; NaN when ``j - k < 0``."""
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    if n > k:
        out[k:] = close[k:] / close[:-k] - 1.0
    return out


def _safe_z(values: np.ndarray, mean: pd.Series, std: pd.Series) -> np.ndarray:
    """Standardized score with NaN on missing/zero-std (PIT-safe)."""
    m = mean.to_numpy(dtype=float)
    s = std.to_numpy(dtype=float)
    z = np.full(len(values), np.nan, dtype=float)
    ok = np.isfinite(m) & np.isfinite(s) & (s != 0.0)
    z[ok] = (values[ok] - m[ok]) / s[ok]
    return z


def _finite(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (values with non-finite -> NaN, isnan-flag)."""
    v = np.where(np.isfinite(values), values, np.nan)
    return v, ~np.isfinite(v)


# ---------------------------------------------------------------------------
# Intraday (day D, bars with begin < t0)
# ---------------------------------------------------------------------------


def _normalize_candles(candles: pd.DataFrame) -> pd.DataFrame:
    """Validate and decorate 1m candles with a UTC calendar-day column ``day``.

    ``begin`` must be strictly monotonic (the PIT backbone; violations fail
    fast, never silently re-ordered -- same contract as labels.py).
    """
    if not isinstance(candles, pd.DataFrame):
        raise TypeError(f"candles must be a pandas DataFrame, got {type(candles)!r}")
    for col in _CANDLE_REQUIRED:
        if col not in candles.columns:
            raise ValueError(f"candles must have a {col!r} column")
    m = candles.copy()
    m["begin"] = pd.to_datetime(m["begin"], errors="raise", utc=True)
    if not m["begin"].is_monotonic_increasing or m["begin"].duplicated().any():
        raise ValueError("candles 'begin' must be strictly monotonic (unique)")
    for col in ("open", "high", "low", "close", "volume", "value"):
        m[col] = pd.to_numeric(m[col], errors="raise").astype("float64")
    m["day"] = (
        m["begin"].dt.tz_convert("UTC").dt.tz_localize(None)
        .dt.normalize().astype("datetime64[ns]")
    )
    return m.reset_index(drop=True)


def _intraday_feature_arrays(m: pd.DataFrame) -> dict[str, np.ndarray]:
    """Vectorized per-bar "state at the close of that bar" feature arrays.

    Each array has one value per 1m bar and is *monotone within a day*: the
    value at bar ``j`` is exactly the feature as seen at the close of bar ``j``
    (all bars of the day up to and including ``j``). A label whose decision
    bar sits at index ``i`` reads the value at ``i-1`` (the last *completed*
    bar) -- never at ``i``.
    """
    begin = m["begin"]  # Series, datetime64[us, UTC]
    day = m["day"].to_numpy()
    close = m["close"].to_numpy(dtype=float)
    opn = m["open"].to_numpy(dtype=float)
    hi = m["high"].to_numpy(dtype=float)
    lo = m["low"].to_numpy(dtype=float)
    vol = m["volume"].to_numpy(dtype=float)
    val = m["value"].to_numpy(dtype=float)
    n = len(m)

    # within-day 1m log returns (NaN on the first bar of each day)
    lc = np.log(close)
    lr = np.full(n, np.nan, dtype=float)
    if n > 1:
        lr[1:] = lc[1:] - lc[:-1]
        lr[1:] = np.where(day[1:] == day[:-1], lr[1:], np.nan)

    # streamed within-day cumsum/cumcount (vectorized, no per-row loop)
    lr0 = np.where(np.isnan(lr), 0.0, lr)
    lr_cum = pd.Series(lr0).groupby(day).cumsum().to_numpy()
    lr2_cum = pd.Series(lr0 ** 2).groupby(day).cumsum().to_numpy()
    cnt = pd.Series(np.isfinite(lr)).groupby(day).cumsum().to_numpy()
    denom = cnt - 1.0
    ok = cnt >= 2
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.where(ok, (lr2_cum - lr_cum ** 2 / cnt) / denom, np.nan)
    intra_var = np.clip(raw, 0.0, None)
    intra_vol = np.sqrt(intra_var)

    maxh = pd.Series(hi).groupby(day).cummax().to_numpy()
    minl = pd.Series(lo).groupby(day).cummin().to_numpy()
    cumvol = pd.Series(vol).groupby(day).cumsum().to_numpy()
    cumval = pd.Series(val).groupby(day).cumsum().to_numpy()
    first_open = pd.Series(opn).groupby(day).transform("first").to_numpy()
    first_begin = begin.groupby(m["day"]).transform("first")
    day_pos = pd.Series(np.arange(n)).groupby(day).cumcount().to_numpy()

    intra_ret = close / first_open - 1.0
    vwap = np.where(cumvol > 0.0, cumval / cumvol, np.nan)
    mins = (begin - first_begin).dt.total_seconds().to_numpy() / 60.0

    return {
        "intra_ret": intra_ret,
        "intra_vol": intra_vol,
        "maxh": maxh,
        "minl": minl,
        "cumvol": cumvol,
        "vwap": vwap,
        "mins": mins,
        "day_pos": day_pos,
    }


def _take(arr: np.ndarray, index: np.ndarray, ok: np.ndarray, fill: float = np.nan
          ) -> np.ndarray:
    """Vectorized fancy take; ``~ok`` positions get ``fill`` (no python loop)."""
    cj = np.clip(index, 0, len(arr) - 1)
    return np.where(ok, arr[cj], fill)


# ---------------------------------------------------------------------------
# Contract feature builder
# ---------------------------------------------------------------------------


def build_features_for_contract(
    labels_df: pd.DataFrame,
    minute_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    meta: Mapping[str, Any],
    *,
    config: FeatureConfig | None = None,
) -> pd.DataFrame:
    """Point-in-time features for every label row of one contract (spec §3).

    Parameters
    ----------
    labels_df : labeling schema (features.md §2) -- one row per decision;
        ``t0`` must be a 1m bar begin of ``minute_df`` (labels were built on
        these exact candles) and ``t1`` must be non-NaT.
    minute_df : 1m candles (``begin`` UTC strictly monotonic + OHLCV/value).
    daily_df : ISS daily bars (TRADEDATE + OHLCV + OPENPOSITION).
    meta : mapping with ``secid``, ``cluster``, ``money_per_point``, ``go``,
        ``buy_sell_fee`` (from configs/contracts.yaml).
    config : optional :class:`FeatureConfig` (windows/labels lookup); defaults
        mirror ``configs/features.yaml`` with no I/O.

    Returns
    -------
    DataFrame in :data:`DATASET_COLUMNS` order, aligned to ``labels_df`` rows.

    The PIT guarantee per feature (spec §3/§4, no-lookahead):
    - ``ret_*``/``vol_daily_*``/``parkinson_5``/``garman_klass_5``/``range_5``
      /``vol_z_5``/``oi_z_5``/``vol_1m_5d`` read only completed daily rows
      ``<= D-1`` (looked up at ``prev = pos(D)-1``) -- the close of day ``D``
      is never touched;
    - ``gap_d0`` = ``OPEN[D]/close[D-1] - 1`` -- the only day-D daily field,
      known by the decision time;
    - ``atr_pct`` is carried from the label (was computed PIT by labeling on
      the same daily rows);
    - intraday features read only bars with ``begin < t0`` (completed before
      the decision); the decision bar itself is excluded;
    - ``cluster``/``contract_age_days``/``money_per_point_log10``/``go_log10``
      /``buy_sell_fee`` are static per contract (age uses only the first bar's
      date and day D);
    - missingness flags ``vol_z_na``/``oi_z_na``/``vwap_dev_na``/``atr_na``
      mark NaN (spec §3.4); gate auxiliaries ``n_daily_closed``/``n_bars_d0``
      expose the completeness used by ``dataset.apply_liquidity_gate``.
    """
    cfg = config if config is not None else FeatureConfig()
    fw = cfg.feature_windows

    # ---- inputs -----------------------------------------------------------
    if not isinstance(labels_df, pd.DataFrame):
        raise TypeError(f"labels_df must be a pandas DataFrame, got {type(labels_df)!r}")
    for col in _LABEL_REQUIRED:
        if col not in labels_df.columns:
            raise ValueError(f"labels_df must have a {col!r} column")
    if "secid" not in meta or str(meta["secid"]) != str(labels_df["secid"].iloc[0]):
        raise ValueError(
            f"meta['secid'] {meta.get('secid')!r} != labels secid "
            f"{labels_df['secid'].iloc[0]!r}"
        )
    for key in ("cluster", "money_per_point", "go", "buy_sell_fee"):
        if key not in meta:
            raise ValueError(f"meta missing required key {key!r}")

    day_d, dates = _normalize_daily(daily_df)
    r = _daily_feature_frame(day_d, fw) if len(day_d) else _empty_daily_frame(fw)
    ndays = len(r)

    m = _normalize_candles(minute_df)
    intra = _intraday_feature_arrays(m)
    nbars = len(m)
    begins = m["begin"].to_numpy()
    bar_day = m["day"].to_numpy()

    # ---- label alignment: t0 -> decision-bar index --------------------------
    t0s = pd.to_datetime(labels_df["t0"], errors="raise", utc=True)
    t1s = pd.to_datetime(labels_df["t1"], errors="raise", utc=True)
    if t1s.isna().any():
        raise ValueError("labels_df['t1'] contains NaT -- label population must be labeled")
    nlab = len(labels_df)
    t0n = t0s.to_numpy()  # datetime64[us, UTC] like `begins`
    pos_i = np.searchsorted(begins, t0n, side="left")
    pos_i = np.clip(pos_i, 0, nbars - 1)
    if not np.array_equal(begins[pos_i], t0n):
        bad = np.flatnonzero(begins[pos_i] != t0n)
        raise ValueError(
            f"{meta['secid']}: {len(bad)} label t0 not found in 1m begins "
            f"(first bad: {t0n[bad[0]] if len(bad) else ''})"
        )
    i = pos_i  # decision-bar index per label

    # completed-bar index j = i-1 only if the previous bar is the same day
    same = (i > 0) & (bar_day[i] == bar_day[i - 1])
    j = np.where(same, i - 1, -1)
    j_len = len(intra["intra_ret"])

    def take_intra(arr: np.ndarray) -> np.ndarray:
        return _take(arr, np.clip(j, 0, j_len - 1), same)

    # ---- day index on the daily calendar ------------------------------------
    day_naive = (
        t0s.dt.tz_convert("UTC").dt.tz_localize(None)
        .dt.normalize().astype("datetime64[ns]").to_numpy()
    )
    pos_d = np.searchsorted(dates, day_naive, side="left") if ndays else np.zeros(nlab, dtype=np.int64)
    pos_d = np.asarray(pos_d, dtype=np.int64)
    has_bar_d = pos_d < ndays
    if ndays:
        has_bar_d &= dates[np.clip(pos_d, 0, ndays - 1)] == day_naive
    prev = pos_d - 1
    ok_prev = prev >= 0

    def take_daily(col: str) -> np.ndarray:
        arr = r[col].to_numpy(dtype=float) if ndays else np.array([], dtype=float)
        return _take(arr, np.clip(prev, 0, ndays - 1), ok_prev)

    close_prev = take_daily("close")
    open_day = np.full(nlab, np.nan, dtype=float)
    if ndays:
        open_day[has_bar_d] = r["open"].to_numpy(dtype=float)[
            np.clip(pos_d[has_bar_d], 0, ndays - 1)
        ]

    # ---- assemble feature columns -------------------------------------------
    feats: dict[str, np.ndarray] = {}

    # daily §3.1
    for k in fw.daily_returns:
        feats[f"ret_{k}"] = take_daily(f"ret_{k}")
    for w in fw.vol_daily_windows:
        feats[f"vol_daily_{w}"] = take_daily(f"vol_daily_{w}")
    feats["parkinson_5"] = take_daily("parkinson_5")
    feats["garman_klass_5"] = take_daily("garman_klass_5")
    feats["range_5"] = take_daily("range_5")
    gap = np.full(nlab, np.nan, dtype=float)
    ok_gap = ok_prev & has_bar_d & np.isfinite(close_prev) & (close_prev != 0.0)
    gap[ok_gap] = open_day[ok_gap] / close_prev[ok_gap] - 1.0
    feats["gap_d0"] = gap

    vol_z = take_daily("vol_z_5")
    oi_z = take_daily("oi_z_5")
    feats["vol_z_5"] = vol_z
    feats["oi_z_5"] = oi_z
    feats["atr_pct"] = pd.to_numeric(labels_df["atr_pct"], errors="coerce").to_numpy(dtype=float)

    # intraday §3.2 (read completed bar j)
    feat_intra_ret = take_intra(intra["intra_ret"])
    feats["intra_ret_d0"] = feat_intra_ret
    feats["intra_vol_d0"] = take_intra(intra["intra_vol"])
    close_l = _take(m["close"].to_numpy(dtype=float), np.clip(j, 0, j_len - 1), same)
    feats["intra_range_d0"] = np.where(
        np.isfinite(close_l) & (close_l != 0.0),
        (take_intra(intra["maxh"]) - take_intra(intra["minl"])) / close_l,
        np.nan,
    )
    vwap_dev = np.full(nlab, np.nan, dtype=float)
    vwap_l = take_intra(intra["vwap"])
    ok_vwap = same & np.isfinite(vwap_l) & (vwap_l != 0.0)
    vwap_dev[ok_vwap] = close_l[ok_vwap] / vwap_l[ok_vwap] - 1.0
    # Σvalue == 0 => VWAP was 0/NaN => NaN + flag (spec §3.2, "Σvalue==0 → NaN→флаг")
    feats["vwap_dev_d0"] = vwap_dev
    cum_vol_l = take_intra(intra["cumvol"])
    vol_mean_prev = take_daily("vol_mean_20")
    ratio = np.full(nlab, np.nan, dtype=float)
    ok_ratio = np.isfinite(cum_vol_l) & np.isfinite(vol_mean_prev) & (vol_mean_prev != 0.0)
    ratio[ok_ratio] = cum_vol_l[ok_ratio] / vol_mean_prev[ok_ratio]
    feats["cum_vol_ratio_d0"] = ratio
    feats["time_since_open_min"] = take_intra(intra["mins"])

    # intraday micro-vol over the 5 completed days (spec §3.2 vol_1m_5d)
    day_std = pd.Series(
        _within_day_lr_std(m), index=pd.Index(m["day"]), name="std"
    ).groupby(level=0).first()
    ds_on_daily = day_std.reindex(dates).to_numpy() if ndays else np.array([], dtype=float)
    v5 = np.full(nlab, np.nan, dtype=float)
    if ndays:
        roll5 = pd.Series(ds_on_daily).rolling(fw.intraday_vol_5d).mean().to_numpy()
        v5 = _take(roll5, np.clip(prev, 0, ndays - 1), ok_prev)
    feats["vol_1m_5d"] = v5

    # meta §3.3
    secid = str(meta["secid"])
    cluster = str(meta["cluster"])
    mpp = float(meta["money_per_point"])
    go = float(meta["go"])
    fee = float(meta["buy_sell_fee"])
    first_day = m["day"].to_numpy()[0] if nbars else pd.NaT
    age = np.full(nlab, np.nan, dtype=float)
    if nbars:
        age = (day_naive - first_day) / np.timedelta64(1, "D")
    feats["cluster"] = np.full(nlab, cluster, dtype=object)
    feats["contract_age_days"] = age
    feats["money_per_point_log10"] = np.full(nlab, math.log10(mpp), dtype=float)
    feats["go_log10"] = np.full(nlab, math.log10(go), dtype=float)
    feats["buy_sell_fee"] = np.full(nlab, fee, dtype=float)

    # ---- assemble output frame (fixed column order) ---------------------------
    out = pd.DataFrame(index=range(nlab))
    out["secid"] = np.full(nlab, secid, dtype=object)
    out["t0"] = t0s.to_numpy()
    out["t1"] = t1s.to_numpy()
    out["side"] = labels_df["side"].to_numpy()
    out["y"] = labels_df["y"].to_numpy()
    out["barrier"] = labels_df["barrier"].to_numpy()
    out["is_timeout"] = labels_df["is_timeout"].to_numpy()
    out["gap_sl"] = labels_df["gap_sl"].to_numpy()
    for col in FEATURE_NAMES:
        out[col] = feats[col] if col in feats else np.full(nlab, np.nan, dtype=float)
    out["cluster"] = feats["cluster"]
    # flags §3.4
    out["vol_z_na"] = ~np.isfinite(feats["vol_z_5"])
    out["oi_z_na"] = ~np.isfinite(feats["oi_z_5"])
    out["vwap_dev_na"] = ~np.isfinite(feats["vwap_dev_d0"])
    out["atr_na"] = labels_df["atr_na"].astype(bool).to_numpy()
    # gate auxiliaries
    out["n_daily_closed"] = np.where(ok_prev, prev + 1, 0).astype(np.int64)
    n_bars = np.zeros(nlab, dtype=np.int64)
    in_range = (i >= 0) & (i < nbars)
    n_bars[in_range] = intra["day_pos"][np.clip(i[in_range], 0, nbars - 1)].astype(np.int64)
    out["n_bars_d0"] = n_bars

    # coerce feature dtypes and macro-validate NaN propagation
    for col in FEATURE_NAMES:
        vals = out[col]
        if not np.issubdtype(vals.dtype, np.number):
            raise TypeError(f"feature {col!r} is not numeric: dtype={vals.dtype}")
        arr = vals.to_numpy(dtype=np.float64, copy=False)
        out[col] = np.where(np.isfinite(arr) | np.isnan(arr), arr, np.nan).astype("float64")
    for col in FLAG_COLUMNS:
        out[col] = out[col].astype(bool)

    return out[DATASET_COLUMNS].reset_index(drop=True)


def _within_day_lr_std(m: pd.DataFrame) -> np.ndarray:
    """Per-1m-day std (ddof=1) of within-day 1m log-close returns."""
    n = len(m)
    if n == 0:
        return np.array([], dtype=float)
    lc = np.log(m["close"].to_numpy(dtype=float))
    day = m["day"].to_numpy()
    lr = np.full(n, np.nan, dtype=float)
    if n > 1:
        lr[1:] = lc[1:] - lc[:-1]
        lr[1:] = np.where(day[1:] == day[:-1], lr[1:], np.nan)
    return pd.Series(lr).groupby(day).std(ddof=1).reindex(m["day"]).to_numpy()


def _empty_daily_frame(fw: FeatureWindowsConfig) -> pd.DataFrame:
    """An empty daily frame with the expected set of columns (deterministic)."""
    cols = ["close", "open", "vol", "ret"]
    cols += [f"ret_{k}" for k in fw.daily_returns]
    cols += [f"vol_daily_{w}" for w in fw.vol_daily_windows]
    cols += ["parkinson_5", "garman_klass_5", "range_5", "vol_z_5", "vol_mean_20", "oi_z_5"]
    return pd.DataFrame({c: pd.Series(dtype="float64") for c in cols})


__all__ = [
    "PROJECT_ROOT",
    "DEFAULT_FEATURES_YAML",
    "DATASET_COLUMNS",
    "FEATURE_NAMES",
    "FLAG_COLUMNS",
    "GATE_COLUMNS",
    "InputsConfig",
    "LiquidityGateConfig",
    "FeatureWindowsConfig",
    "SplitConfig",
    "WeightsConfig",
    "FeatureConfig",
    "build_features_for_contract",
]
