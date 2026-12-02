"""F2/v1 (+ additive F2/v1b) point-in-time tabular features (features-v2.md,
f2-v1b-intraday.md). One decision per ``(contract_id, trading day)``;
decision_ts = 16:05 UTC of day D. Every function in this module is *pure* -- no
I/O, no network, no RNG. The only loaders live in ``scripts/features_v2.py``.
Features are computed vectorized on the whole contract (no per-row Python
loops), per RULES §4 / spec §1-§2.

Point-in-time contract (spec §1, §4):
- ``D`` = label decision day (``labels.day``, normalized UTC midnight);
- **daily**: only rows ``TRADEDATE <= D-1`` (last completed trading day strictly
  before ``D``); the **open** of day ``D`` is used for ``gap_d0`` and nothing
  else from day ``D`` is read (never ``CLOSE[D]``/``HIGH[D]``/``LOW[D]``);
- **intraday (G4, F2/v1b)**: enabled by ``include_intraday=true`` (ADR-0016).
  Uses the contract's 1m bars strictly before ``decision_ts`` of day D (never
  ``>= decision_ts``, so no evening leakage), normalized by the *daily*
  ``OPEN[D]`` (the same value ``gap_d0`` uses); a ``(secid, year)`` coverage
  gate plus a per-day minute threshold gate derived 1m signals; rows are NOT
  dropped -- a failed gate yields NaN + ``intraday_na`` (population preserved);
- **front metadata**: ``days_to_expiry``/``is_roll_window`` are calendar-knowledge
  of day ``D`` (spec §1.4) and read at ``D``; ``front_switch_lag1`` reads the
  *family* front calendar strictly at ``D-1`` (PIT). ``oi/volume`` of day ``D``
  are never used as features;
- **cross-asset (G3)**: the per-asset front-close series is read strictly at
  ``<= D-1`` (row ``D-1`` of the cross calendar), so a day-``D`` close can never
  leak into the decision features.

NaN semantics (spec §1.5): incomplete windows produce ``NaN`` plus a ``*_na``
flag column for the key signals (``volume_z_na``/``oi_z_na``/``vol_atr_na``/
``cross_na``). Imputation is deliberately NOT done here (XGBoost handles NaN
natively; logit imputes on train later).

ATR consistency QA (spec §2 G1 ``vol_atr``): :func:`build_features_for_contract`
recomputes Wilder ATR(14)/CLOSE on the *normalized* daily rows ``<= D-1`` with the
exact same formula as the labeler (``nn_robot.data.labels.atr_wilder``) and
asserts it equals the carried label ``atr_pct`` within ``atr_qc_tol`` (1e-6) on
every row -- a whole-series data/alignment check, failing loudly on mismatch.

The G2 ``cluster`` feature: the spec lists "cluster one-hot"; building dummy
columns per contract is degenerate (every row of one contract has the same
cluster), so ``cluster`` is carried as a categorical column (the model one-hots /
ordinal-encodes it at fit time) exactly as in the v1 store (features.py). The
literal ``cluster`` column of spec §5 schema is this categorical.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from nn_robot.data.labels import atr_wilder

# Project root, computed from this file (src/nn_robot/data/features_v2.py):
# parents[0]=data, [1]=nn_robot, [2]=src, [3]=<project root>.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FEATURES_V2_YAML = PROJECT_ROOT / "configs" / "features_v2.yaml"

_DAY_NS = pd.Timedelta(days=1).value  # ns in one calendar day

_DAILY_REQUIRED = ("TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE")
_LABEL_REQUIRED = (
    "day", "decision_ts", "contract_id", "side", "y", "r_multiple", "barrier",
    "is_timeout", "is_gap_sl", "t1_ts", "atr_pct",
)
_FRONT_META_REQUIRED = ("days_to_expiry", "is_roll_window", "front_switch")

FAMILY_REQUIRED = ("asset", "cluster", "mpp", "fee")

CROSS_LOOKBACKS = (1, 5, 21)
G3_COLUMNS: list[str] = [
    "fret_asset_1", "fret_asset_5", "fret_asset_21",
    "fret_mkt_1", "fret_mkt_5", "fret_mkt_21",
    "spread_1", "spread_5", "corr_asset_vs_mkt_21",
]


# ---------------------------------------------------------------------------
# Column schemas (fixed order => deterministic artefact bytes)
# ---------------------------------------------------------------------------


# Numeric model features handed to the dataset: G1 daily + G2 contract/front +
# G3 cross-asset (spec §2). ``cluster`` is categorical and kept out; flags/gate
# are not features.
FEATURE_V2_NAMES: list[str] = [
    # G1 daily (<= D-1; gap_d0 = OPEN[D]/CLOSE[D-1]-1)
    "ret_1", "ret_2", "ret_5", "ret_10", "ret_21",
    "abs_ret_21", "ret_std_21", "vol_atr",
    "range_1", "range_5", "range_21", "range_avg_21",
    "gap_d0", "volume_z", "vol_ratio", "oi_z", "oi_ratio",
    "ret_vol_corr_21", "body_1", "body_3", "body_5", "upbar_ratio_21", "atr_pct",
    # G2 contract / front (from front calendar day D + families)
    "days_to_expiry", "ln_days_to_expiry", "is_roll_window", "roll_days_left",
    "ln_mpp", "ln_fee", "contract_age_days", "front_switch_lag1",
    # G3 cross-asset (front-close <= D-1)
    *G3_COLUMNS,
]

# Missingness flags for the key signals (spec §1.5, v1 pattern).
FLAG_COLUMNS_V2: list[str] = ["volume_z_na", "oi_z_na", "vol_atr_na", "cross_na"]

# PIT gate auxiliaries (consumed by dataset_v2.apply_liquidity_gate).
GATE_COLUMNS_V2: list[str] = ["n_daily_closed"]

# ---------------------------------------------------------------------------
# G4 intraday (1m) features -- additive F2/v1b (ADR-0016, f2-v1b-intraday.md
# section 2). Seven numeric signals per label row (decision day D) from the
# contract's 1m bars strictly before decision_ts of D. ``intraday_na`` marks
# rows where the intraday basis is unusable (coverage-gate fail / fewer than
# ``min_intraday_minutes`` bars / no bars at all); such rows are kept with
# NaN (population preserved), never dropped.
# ---------------------------------------------------------------------------
G4_COLUMNS: list[str] = [
    "intraday_ret",
    "intraday_realized_vol",
    "intraday_range",
    "intraday_vol_sum",
    "intraday_close_loc",
    "intraday_vwap_dev",
    "intraday_count",
]

# v1b numeric feature names = v1 names (frozen, byte-identical) + G4 appended.
FEATURE_V2B_NAMES: list[str] = [*FEATURE_V2_NAMES, *G4_COLUMNS]
# v1b missingness flags = the 4 v1 flags + ``intraday_na``.
FLAG_COLUMNS_V2B: list[str] = [*FLAG_COLUMNS_V2, "intraday_na"]

# Final fixed per-contract feature schema (spec §5 minus segment/au/cls_w,
# which dataset_v2 adds). Order is part of the contract.
FEATURES_V2_SCHEMA: list[str] = [
    "contract_id", "day", "decision_ts", "side", "y", "r_multiple", "barrier",
    "is_timeout", "is_gap_sl",
    *FEATURE_V2_NAMES,
    "cluster",
    *FLAG_COLUMNS_V2,
    *GATE_COLUMNS_V2,
]

# v1b per-contract feature schema (spec section 3.1): identity/labels, G1..G3,
# G4, ``cluster``, the 4 v1 flags + ``intraday_na``, then the gate column.
# G4 sits *before* ``cluster``; ``intraday_na`` sits inside the flag block.
FEATURES_V2B_SCHEMA: list[str] = [
    "contract_id", "day", "decision_ts", "side", "y", "r_multiple", "barrier",
    "is_timeout", "is_gap_sl",
    *FEATURE_V2_NAMES,
    *G4_COLUMNS,
    "cluster",
    *FLAG_COLUMNS_V2,
    "intraday_na",
    *GATE_COLUMNS_V2,
]


# ---------------------------------------------------------------------------
# Configuration (configs/features_v2.yaml -> ``features_v2`` section)
# ---------------------------------------------------------------------------


class FeatureV2Config(BaseModel):
    """F2 daily-first feature config (features_v2.yaml ``features_v2``).

    Paths live in the same YAML section but are only used by the CLI; the pure
    module reads the numeric knobs. Defaults mirror the committed config so a
    bare :class:`FeatureV2Config` is a valid test config.
    """

    feature_set: str = "F2"
    version: str = "F2/v1"
    include_intraday: bool = False
    daily_lookbacks: list[int] = Field(default_factory=lambda: [1, 2, 5, 10, 21])
    atr_period: int = Field(default=14, ge=1)
    z_window: int = Field(default=21, ge=1)
    corr_window: int = Field(default=21, ge=1)
    min_daily_days: int = Field(default=30, ge=0)
    coverage_min: float = Field(default=0.95, gt=0.0, le=1.0)
    # 1m coverage gate scope (MED-2 A3 fix, VER-20261201-011). ``legacy`` (default)
    # reproduces F2/v1b byte-identically: coverage of the whole (secid, year) from
    # qa/coverage.parquet. ``as_of_trailing`` is the PIT gate: per decision day D
    # the share of the contract's own front days in the trailing window
    # ``(D-coverage_trailing_days, D)`` (exclusive D) that have >=1 1m bar with
    # ``begin < decision_utc_time``; an empty window (first front day) passes.
    coverage_mode: Literal["legacy", "as_of_trailing"] = "legacy"
    coverage_trailing_days: int = Field(default=168, ge=1, le=3650)
    # 1m coverage/day-minute gate for G4 (F2/v1b): fewer than this many
    # completed intraday bars on decision day D -> G4-derived = NaN + flag.
    min_intraday_minutes: int = Field(default=30, ge=0)
    decision_utc_time: str = "16:05"
    split_fractions: list[float] = Field(default_factory=lambda: [0.70, 0.15, 0.15])
    purge_days: int = Field(default=7, ge=0)
    embargo_days: int = Field(default=5, ge=0)
    cls_weight_method: str = "balanced"
    # cross-series forward-fill limit: PIT survival-bias guard against
    # forward-filling closes across long (multi-week) gaps.
    cross_ffill_limit: int = Field(default=10, ge=0)
    # roll window config (matches universe_v2.yaml roll.days_before_expiry);
    # only used to derive ``roll_days_left``.
    roll_days_before_expiry: int = Field(default=5, ge=1)
    # ATR QC gate: |vol_atr - atr_pct| must be <= this on every labeled row.
    atr_qc_tol: float = Field(default=1e-6, gt=0.0)
    # input paths (used by scripts/features_v2.py)
    labels_dir: str = ""
    front_calendar: str = ""
    daily_dirs: list[str] = Field(default_factory=list)
    coverage_path: str = ""
    candles_roots: list[str] = Field(default_factory=list)
    contract_families: str = ""
    out_root: str = "data/processed/features_v2"
    reports_root: str = "reports"

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "FeatureV2Config":
        """Load the ``features_v2`` section of configs/features_v2.yaml."""
        import yaml

        cfg_path = Path(path) if path is not None else DEFAULT_FEATURES_V2_YAML
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "features_v2" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'features_v2' key")
        return cls.model_validate(raw["features_v2"])

    def check_intraday_flag(self) -> None:
        """G4/intraday is implemented in F2/v1b (ADR-0016); this is a no-op.

        Kept as an interface hook: the CLI and :func:`build_features_for_contract`
        decide G4 purely by ``include_intraday`` (false => byte-identical v1).
        """


# ---------------------------------------------------------------------------
# Schema selectors (v1 set at ``include_intraday=false`` -> byte-identical v1
# repeat; v1b set at true; defaults mirror the committed configs)
# ---------------------------------------------------------------------------


def features_schema(cfg: FeatureV2Config | None = None) -> list[str]:
    """Per-contract feature schema; v1 set for ``include_intraday=false``."""
    c = cfg if cfg is not None else FeatureV2Config()
    return list(FEATURES_V2B_SCHEMA) if c.include_intraday else list(FEATURES_V2_SCHEMA)


def feature_names(cfg: FeatureV2Config | None = None) -> list[str]:
    """Numeric feature names (v1 frozen; v1b appends the 7 G4 columns)."""
    c = cfg if cfg is not None else FeatureV2Config()
    return list(FEATURE_V2B_NAMES) if c.include_intraday else list(FEATURE_V2_NAMES)


def flag_columns(cfg: FeatureV2Config | None = None) -> list[str]:
    """Missingness flag names (4 v1 flags; v1b adds ``intraday_na``)."""
    c = cfg if cfg is not None else FeatureV2Config()
    return list(FLAG_COLUMNS_V2B) if c.include_intraday else list(FLAG_COLUMNS_V2)


# ---------------------------------------------------------------------------
# Daily (completed days <= D-1, + open[D])
# ---------------------------------------------------------------------------


def _normalize_daily(daily: pd.DataFrame) -> pd.DataFrame:
    """Trading-day bars: numeric OHLC, drop NaN/zero-close rows, drop dupes.

    Matches the labeler's normalization (``daily_common.normalize_daily`` /
    ``labels_v2._normalize_daily``) so ``vol_atr`` is exactly comparable to the
    carried ``atr_pct``. Shared cleaning (MED-1 F2): dup ``TRADEDATE`` keep
    first, all-NaN placeholder rows drop, ``OPEN==0`` rows kept numeric (the
    ``gap_d0``/intraday sites guard them to NaN, never a silent -1); OHLC
    invariants are enforced only via ``enforce_invariants=True`` (strict QA, 0
    rows on the frozen lake); ``VOLUME``/``OPENPOSITION`` pass NaN-safe.
    """
    from nn_robot.data.daily_common import normalize_daily

    return normalize_daily(daily)


def _shifted_log_ratio(log_close: np.ndarray, k: int) -> np.ndarray:
    """``log(close[j]/close[j-k])`` for every j; NaN when ``j - k < 0``."""
    n = len(log_close)
    out = np.full(n, np.nan, dtype=float)
    if n > k:
        out[k:] = log_close[k:] - log_close[:-k]
    return out


def _safe_z(values: np.ndarray, mean: pd.Series, std: pd.Series) -> np.ndarray:
    """Standardized score with NaN on missing/zero-std (PIT-safe)."""
    m = mean.to_numpy(dtype=float)
    s = std.to_numpy(dtype=float)
    z = np.full(len(values), np.nan, dtype=float)
    ok = np.isfinite(m) & np.isfinite(s) & (s != 0.0)
    z[ok] = (values[ok] - m[ok]) / s[ok]
    return z


def _finite(values: np.ndarray) -> np.ndarray:
    """Coerce any non-finite (incl. +/-inf from 0 division) to NaN."""
    return np.where(np.isfinite(values), values, np.nan)


def _daily_feature_frame(d: pd.DataFrame, cfg: FeatureV2Config) -> pd.DataFrame:
    """Per-trading-day feature frame (positional index 0..ndays-1).

    Every column describes the day at its position; features are looked up at
    ``prev = pos(D) - 1`` (or today's open for ``gap_d0``) by the caller, which
    is the only PIT use. Windows use ``min_periods == window`` so an incomplete
    history yields NaN (carried by the flags), never a partial estimate.
    """
    n = len(d)
    close = d["CLOSE"].to_numpy(dtype=float)
    opn = d["OPEN"].to_numpy(dtype=float)
    hi = d["HIGH"].to_numpy(dtype=float)
    lo = d["LOW"].to_numpy(dtype=float)
    vol = d["VOLUME"].to_numpy(dtype=float) if "VOLUME" in d else np.full(n, np.nan)
    oi = d["OPENPOSITION"].to_numpy(dtype=float) if "OPENPOSITION" in d else np.full(n, np.nan)

    r = pd.DataFrame(index=np.arange(n))
    r["close"] = close
    r["open"] = opn

    lc = np.log(close)
    ret = np.full(n, np.nan, dtype=float)
    if n > 1:
        ret[1:] = lc[1:] - lc[:-1]
    ret_s = pd.Series(_finite(ret), dtype=float)
    for k in cfg.daily_lookbacks:
        r[f"ret_{k}"] = _finite(_shifted_log_ratio(lc, k))
    r["abs_ret_21"] = _rolling_mean(ret_s.abs(), cfg.z_window).to_numpy(dtype=float)
    r["ret_std_21"] = ret_s.rolling(
        cfg.z_window, min_periods=cfg.z_window).std(ddof=1).to_numpy(dtype=float)

    # ATR (same Wilder-RMA formula as labels; QA vs atr_pct in the builder).
    atr = atr_wilder(d, cfg.atr_period)
    if len(atr) != n:
        raise ValueError(
            f"atr_wilder returned {len(atr)} rows for {n} daily bars -- misalignment"
        )
    r["vol_atr"] = atr["atr_pct"].to_numpy(dtype=float)

    rng = (hi - lo) / close
    r["range_1"] = _finite(rng)
    r["range_5"] = _rolling_mean(pd.Series(rng), 5).to_numpy(dtype=float)
    r["range_21"] = _finite(
        ((pd.Series(hi).rolling(cfg.z_window, min_periods=cfg.z_window).max()
          - pd.Series(lo).rolling(cfg.z_window, min_periods=cfg.z_window).min())
         / close).to_numpy(dtype=float)
    )
    r["range_avg_21"] = _rolling_mean(pd.Series(rng), cfg.z_window).to_numpy(dtype=float)

    vmean = pd.Series(vol).rolling(cfg.z_window, min_periods=cfg.z_window).mean()
    vstd = pd.Series(vol).rolling(cfg.z_window, min_periods=cfg.z_window).std(ddof=1)
    r["volume_z"] = _safe_z(vol, vmean, vstd)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(np.isfinite(vmean.to_numpy()) & (vmean.to_numpy() != 0.0),
                         vol / vmean.to_numpy(), np.nan)
    r["vol_ratio"] = _finite(ratio)

    omean = pd.Series(oi).rolling(cfg.z_window, min_periods=cfg.z_window).mean()
    ostd = pd.Series(oi).rolling(cfg.z_window, min_periods=cfg.z_window).std(ddof=1)
    r["oi_z"] = _safe_z(oi, omean, ostd)
    with np.errstate(divide="ignore", invalid="ignore"):
        oratio = np.where(np.isfinite(omean.to_numpy()) & (omean.to_numpy() != 0.0),
                          oi / omean.to_numpy(), np.nan)
    r["oi_ratio"] = _finite(oratio)

    lvol = np.log(np.maximum(vol, 1e-9))
    r["ret_vol_corr_21"] = (
        ret_s.rolling(cfg.corr_window, min_periods=cfg.corr_window)
        .corr(pd.Series(lvol)).to_numpy(dtype=float)
    )

    body1 = np.full(n, np.nan, dtype=float)
    rng_ok = rng > 0.0
    body1[rng_ok] = np.abs(close[rng_ok] - opn[rng_ok]) / rng[rng_ok]
    r["body_1"] = _finite(body1)
    r["body_3"] = _rolling_mean(pd.Series(body1), 3).to_numpy(dtype=float)
    r["body_5"] = _rolling_mean(pd.Series(body1), 5).to_numpy(dtype=float)
    r["upbar_ratio_21"] = _rolling_mean(
        pd.Series((close >= opn).astype(float)), cfg.z_window
    ).to_numpy(dtype=float)

    # non-finite residual -> NaN for every feature column
    for col in r.columns:
        if col in ("close", "open"):
            continue
        r[col] = np.where(np.isfinite(r[col]), r[col], np.nan)
    return r


def _rolling_mean(s: pd.Series, window: int) -> pd.Series:
    """Rolling mean with full-window min_periods (incomplete -> NaN)."""
    return s.rolling(window, min_periods=window).mean()


def _take(arr: np.ndarray, index: np.ndarray, ok: np.ndarray,
          fill: float = np.nan) -> np.ndarray:
    """Vectorized fancy take; ``~ok`` positions get ``fill`` (no python loop)."""
    if len(arr) == 0:
        return np.full(len(index), fill, dtype=float)
    cj = np.clip(index, 0, len(arr) - 1)
    return np.where(ok, np.asarray(arr, dtype=float)[cj], fill)


# ---------------------------------------------------------------------------
# G3 cross-asset (front-close series, all bars <= D-1)
# ---------------------------------------------------------------------------


def build_cross_asset_series(
    front_close: pd.DataFrame,
    asset: str,
    cfg: FeatureV2Config,
) -> pd.DataFrame:
    """G3 features for one asset from its per-day front-close series.

    ``front_close`` : DataFrame indexed by normalized trading days (sorted
    union of front days), one column per asset family (value = front contract
    close on that day; NaN allowed for gaps). ``asset`` : the asset whose G3
    features are wanted.

    All outputs are row-aligned to ``front_close.index``; row ``T`` holds the
    features *using closes <= T*. The feature builder reads row ``D-1`` (the last
    front day strictly before the decision day), so a day-``D`` close can never
    leak (spec §2 G3, §1.1).

    PIT-safe forward fill: a missing close is back-filled only from the past
    (``limit=cross_ffill_limit``) so a gap day keeps market continuity without
    inventing future data; long gaps stay NaN.
    """
    if not isinstance(front_close, pd.DataFrame):
        raise TypeError("front_close must be a DataFrame indexed by day")
    if asset not in front_close.columns:
        raise ValueError(f"front_close has no asset column {asset!r} "
                         f"(have {sorted(front_close.columns)})")
    idx = pd.DatetimeIndex(pd.to_datetime(front_close.index)).normalize()
    if not idx.is_monotonic_increasing:
        raise ValueError("front_close.index must be sorted ascending")
    f = front_close.copy()
    f.index = idx
    n = len(f)
    if n == 0:
        return pd.DataFrame({c: pd.Series(dtype="float64") for c in G3_COLUMNS})

    assets = sorted(f.columns)
    f = f[assets].astype("float64")
    # ffill: a missing close is filled from the past only (PIT-safe, spec §1.1)
    f = f.ffill(limit=cfg.cross_ffill_limit)
    lc = pd.DataFrame(
        np.log(f.where(f > 0.0)), index=f.index, columns=assets
    )  # NaN where close missing/nonpositive
    ret = lc.diff()                      # per-day 1-step log return per asset
    mkt1 = ret.mean(axis=1, skipna=True)  # market per-day mean return

    out = pd.DataFrame(index=f.index)
    for k in CROSS_LOOKBACKS:
        out[f"fret_asset_{k}"] = lc[asset].diff(k)          # k-day log return, asset
        out[f"fret_mkt_{k}"] = lc.diff(k).mean(axis=1, skipna=True)  # mean k-day log return, market
    out["spread_1"] = out["fret_asset_1"] - out["fret_mkt_1"]
    out["spread_5"] = out["fret_asset_5"] - out["fret_mkt_5"]
    out["corr_asset_vs_mkt_21"] = (
        ret[asset].rolling(cfg.corr_window, min_periods=cfg.corr_window)
        .corr(mkt1).to_numpy(dtype=float)
    )
    for col in G3_COLUMNS:
        out[col] = np.where(np.isfinite(out[col]), out[col], np.nan)
    return out[G3_COLUMNS]


# ---------------------------------------------------------------------------
# Contract feature builder
# ---------------------------------------------------------------------------


def _norm_front_row(
    front_row: pd.Series | pd.DataFrame | None,
) -> pd.DataFrame | None:
    """Normalize the front metadata to a DataFrame indexed by day.

    Accepts: ``None`` (no front data -> all G2 NaNs), a DataFrame (family slice)
    indexed by day with ``days_to_expiry``/``is_roll_window``/``front_switch``,
    or a single-row Series (one decision day) with the same columns.
    """
    if front_row is None:
        return None
    if isinstance(front_row, pd.Series):
        if front_row.name is not None and front_row.name not in (None, ""):
            s = front_row.to_frame().T
            s.index = pd.DatetimeIndex([front_row.name]).normalize()
        else:
            raise ValueError(
                "front_row Series must have a 'name' = decision day "
                "(or pass a DataFrame indexed by day)")
    elif isinstance(front_row, pd.DataFrame):
        s = front_row.copy()
    else:
        raise TypeError(f"front_row must be a Series/DataFrame/None, got {type(front_row)!r}")
    for col in _FRONT_META_REQUIRED:
        if col not in s.columns:
            raise ValueError(f"front_row must have a {col!r} column")
    s.index = pd.DatetimeIndex(pd.to_datetime(s.index)).normalize()
    for col in _FRONT_META_REQUIRED:
        s[col] = pd.to_numeric(s[col], errors="coerce")
    return s.sort_index()


def _check_atr_qc(vol_atr: np.ndarray, atr_pct: np.ndarray, contract_id: str,
                  tol: float) -> int:
    """Whole-series ATR QA: every labeled row must satisfy |vol_atr - atr_pct|.

    Returns the number of matched rows. A row where the label has finite
    ``atr_pct`` but our independent ATR is NaN/off-tolerance is a data or
    alignment error and raises (fail-fast, never silent).
    """
    lab = np.asarray(atr_pct, dtype=float)
    own = np.asarray(vol_atr, dtype=float)
    assert len(lab) == len(own)
    exp = np.isfinite(lab) & np.isfinite(own)
    n_exp = int(exp.sum())
    if n_exp:
        diff = np.abs(own[exp] - lab[exp])
        if float(diff.max()) > tol:
            bad = int(np.flatnonzero(diff > tol)[0])
            raise ValueError(
                f"{contract_id}: ATR QC FAIL on {int((diff > tol).sum())} rows "
                f"(first: row {bad}: vol_atr={own[exp][bad]:.10g} "
                f"atr_pct={lab[exp][bad]:.10g} tol={tol}) -- daily lake does not "
                f"match the labeler's daily series"
            )
    lab_only = np.isfinite(lab) & ~np.isfinite(own)
    if lab_only.any():
        bad = int(np.flatnonzero(lab_only)[0])
        raise ValueError(
            f"{contract_id}: ATR QC FAIL on {int(lab_only.sum())} rows -- label "
            f"has finite atr_pct but the lake's vol_atr is NaN (row {bad})"
        )
    return n_exp


def _decision_cutoff(hm: str) -> pd.Timedelta:
    """''HH:MM'' (UTC) -> Timedelta since midnight (bar cutoff for day D)."""
    hour_s, minute_s = str(hm).split(":")
    return pd.Timedelta(hours=int(hour_s), minutes=int(minute_s))


def as_of_trailing_coverage_ok(
    label_days: Sequence[Any],
    front_days: np.ndarray,
    bars: pd.DataFrame | None,
    window: int,
    coverage_min: float = 0.95,
    decision_utc_time: str = "16:05",
) -> np.ndarray:
    """Per-decision-day as-of 1m-coverage gate (``coverage_mode=as_of_trailing``).

    For every decision day ``D`` the coverage is the share of the contract's own
    front days in the trailing window ``(D-window, D)`` -- i.e. the up-to
    ``window`` most recent *completed* front days strictly before ``D`` -- that
    have at least one 1m bar with ``begin < decision_utc_time`` on that day. An
    empty window (the contract's first front day) is not penalized: the gate
    passes, because the legacy full-year gate also has no basis to fail a
    contract at its tenure start.

    Point-in-time guarantees (the MED-2 A3 fix, VER-20261201-011):
    - only bars with ``begin < decision_utc_time`` of UTC days ``<= D-1`` ever
      contribute to the decision for ``D`` (bars of day ``D`` or later, and bars
      at/after the cutoff of day ``D-1``, are out);
    - the denominator window ends *strictly before* ``D``, so no future day can
      inflate the gate.

    Pure function: no I/O, no RNG.
    """
    window = int(window)
    cutoff = _decision_cutoff(decision_utc_time)
    front = np.asarray(front_days, dtype="datetime64[ns]").reshape(-1)
    if front.ndim != 1 or len(front) == 0:
        raise ValueError("front_days must be a non-empty 1-D datetime64 array")
    if not np.issubdtype(front.dtype, np.datetime64):
        raise ValueError("front_days must be datetime64")
    order = np.argsort(front, kind="stable")
    front = front[order]

    # presence: UTC dates with >=1 bar begin < cutoff (strictly before 16:05).
    present: set = set()
    if bars is not None and len(bars) > 0:
        b = bars["begin"]
        idx = pd.DatetimeIndex(pd.to_datetime(b, errors="coerce", utc=True).dropna())
        if len(idx):
            daypart = idx - idx.normalize()
            keep = daypart < cutoff
            present = set(pd.DatetimeIndex(idx[keep].tz_convert(None)).normalize().date)

    days = pd.DatetimeIndex(pd.to_datetime(list(label_days), errors="coerce"))
    if days.tz is not None:
        days = days.tz_localize(None)
    days = days.normalize()
    days_ns = days.to_numpy(dtype="datetime64[ns]")
    pos = np.searchsorted(front, days_ns, side="left")
    lo = np.maximum(0, pos - window)
    n = pos - lo
    out = np.empty(len(days_ns), dtype=bool)
    for i in range(len(days_ns)):
        if n[i] == 0:
            out[i] = True  # no completed front days yet (first front day)
            continue
        win = front[lo[i]:pos[i]]
        wd = {d.date() for d in pd.DatetimeIndex(win)}
        if not wd:
            out[i] = True
            continue
        covered = float(len(wd & present)) / float(len(wd))
        out[i] = covered >= float(coverage_min)
    return out


def build_intraday_features(
    bars: pd.DataFrame | None,
    label_days: pd.Series | Sequence[Any],
    decision_ts: pd.Series | Sequence[Any],
    coverage_ok: Sequence[bool],
    cfg: FeatureV2Config | None = None,
    open_day: Sequence[float] | None = None,
) -> dict[str, np.ndarray]:
    """G4 (1m) features per label row from a contract's intraday bars (§2).

    Parameters
    ----------
    bars : the contract's 1m bars with ``begin`` (tz-aware UTC), ``open``,
        ``high``, ``low``, ``close``, ``volume`` (only those columns are read).
        ``None`` or empty -> every row all-NaN + ``intraday_na=True``.
    label_days : per-label-row decision day, normalized UTC (naive).
    decision_ts : per-label-row decision timestamp (16:05 UTC of day D),
        tz-aware UTC.
    coverage_ok : per-row bool -- the (secid, year) 1m coverage gate
        (``coverage >= cfg.coverage_min``), computed by the CLI.
    cfg : :class:`FeatureV2Config`; ``min_intraday_minutes`` is the per-day
        minute threshold.
    open_day : per-label-row daily ``OPEN[D]`` -- the §2 normalization base
        (the same value ``gap_d0`` uses; PIT, known long before decision).
        Required; ``OPEN[D] <= 0`` -> ``intraday_ret``/``intraday_range`` NaN.

    Returns a dict mapping the 7 ``G4_COLUMNS`` float64 arrays + ``intraday_na``
    (bool) to the label rows.

    PIT (spec §1, §2): only bars with ``begin < decision_ts`` of day D are used
    (a bar with ``begin == decision_ts`` is not yet closed); the day allocation
    uses the bar's UTC date. Coverage-gate / minute-threshold failures produce
    NaN rather than a drop; ``intraday_count`` is preserved whenever bars exist.
    Pure -- no I/O, no RNG.
    """
    if cfg is None:
        cfg = FeatureV2Config()
    min_minutes = int(cfg.min_intraday_minutes)
    nlab = len(list(label_days))
    out = {c: np.full(nlab, np.nan, dtype=np.float64) for c in G4_COLUMNS}
    na = np.ones(nlab, dtype=bool)
    cov = np.asarray(list(coverage_ok), dtype=bool)
    if len(cov) != nlab:
        raise ValueError("coverage_ok must align with the label rows")
    if open_day is None:
        raise ValueError(
            "build_intraday_features needs open_day (the daily OPEN[D] used by gap_d0)")
    opn = np.asarray(open_day, dtype=float)
    if len(opn) != nlab:
        raise ValueError("open_day must align with the label rows")

    day_ns = pd.to_datetime(pd.Series(list(label_days)), errors="coerce",
                            utc=True).dt.tz_convert(None).astype(
        "datetime64[ns]").to_numpy(dtype="datetime64[ns]").view("int64")
    dec_ns = pd.to_datetime(pd.Series(list(decision_ts)), errors="coerce",
                            utc=True).dt.tz_convert(None).astype(
        "datetime64[ns]").to_numpy(dtype="datetime64[ns]").view("int64")

    if bars is None or len(bars) == 0:
        return {**out, "intraday_na": na}
    required = ("begin", "open", "high", "low", "close", "volume")
    missing = [c for c in required if c not in bars.columns]
    if missing:
        raise ValueError(f"bars missing required columns {missing}")

    b = bars.copy()
    keep = ~pd.isna(b["begin"])
    b = b.loc[keep]
    if len(b) == 0:
        return {**out, "intraday_na": na}
    begin_ns = b["begin"].dt.tz_convert(None).astype(
        "datetime64[ns]").to_numpy(dtype="datetime64[ns]").view("int64")
    order = np.argsort(begin_ns, kind="stable")
    sb = begin_ns[order]
    open_b = pd.to_numeric(b["open"], errors="coerce").to_numpy(dtype=float)[order]
    high_b = pd.to_numeric(b["high"], errors="coerce").to_numpy(dtype=float)[order]
    low_b = pd.to_numeric(b["low"], errors="coerce").to_numpy(dtype=float)[order]
    close_b = pd.to_numeric(b["close"], errors="coerce").to_numpy(dtype=float)[order]
    vol_b = pd.to_numeric(b["volume"], errors="coerce").to_numpy(dtype=float)[order]
    typ = (high_b + low_b + close_b) / 3.0

    for i in range(nlab):
        lo = int(np.searchsorted(sb, int(day_ns[i]), side="left"))
        hi = int(np.searchsorted(sb, int(dec_ns[i]), side="left"))
        if hi <= lo:  # no bars at all on day D before the decision -> all NaN
            continue
        n = hi - lo
        c = close_b[lo:hi]
        h = high_b[lo:hi]
        l = low_b[lo:hi]
        v = vol_b[lo:hi]
        t = typ[lo:hi]
        out["intraday_count"][i] = float(n)
        if not (cov[i] and n >= min_minutes):
            continue  # gate/minute-threshold fail: count preserved, rest NaN
        na[i] = False
        op = opn[i]
        last_close = c[-1]
        if op > 0.0 and last_close > 0.0:
            out["intraday_ret"][i] = float(math.log(last_close / op))
        if n >= 2:
            log_close = np.where(c > 0.0, np.log(np.where(c > 0.0, c, np.nan)), np.nan)
            d = np.diff(log_close)
            m = np.isfinite(d)
            if m.any():
                out["intraday_realized_vol"][i] = float(np.sqrt(float(np.sum(d[m] ** 2))))
        if op > 0.0:
            out["intraday_range"][i] = float((float(h.max()) - float(l.min())) / op)
        vs = float(v.sum())
        out["intraday_vol_sum"][i] = vs if np.isfinite(vs) else float("nan")
        rng = float(h.max()) - float(l.min())
        if np.isfinite(rng) and rng != 0.0:
            loc = (last_close - float(l.min())) / rng
            out["intraday_close_loc"][i] = float(np.clip(loc, 0.0, 1.0))
        if vs != 0.0 and np.isfinite(vs):
            vwap = float(np.sum(t * v) / vs)
            if np.isfinite(vwap) and vwap > 0.0:
                out["intraday_vwap_dev"][i] = last_close / vwap - 1.0
    return {**out, "intraday_na": na}


def build_features_for_contract(
    daily: pd.DataFrame,
    labels: pd.DataFrame,
    front_row: pd.Series | pd.DataFrame | None,
    family: Mapping[str, Any],
    cross: dict[str, Any] | None,
    cfg: FeatureV2Config | None = None,
    *,
    intraday: pd.DataFrame | None = None,
    coverage_ok: Sequence[bool] | None = None,
) -> pd.DataFrame:
    """Point-in-time F2 features for every label row of one contract (spec §1-§2).

    Parameters
    ----------
    daily : the contract's daily bars (TRADEDATE/OPEN/HIGH/LOW/CLOSE +
        optional VOLUME/OPENPOSITION). Normalized inside (NaN/zero-close rows
        dropped) -- the same normalization the labeler used.
    labels : labels schema (LABELS_V2_COLUMNS subset) -- one row per decision;
        ``day`` must be a TRADEDATE of ``daily``.
    front_row : family front slice: a DataFrame indexed by day with
        ``days_to_expiry``/``is_roll_window``/``front_switch`` (or a one-row
        Series named by the decision day, or ``None``).
    family : mapping with ``asset``, ``cluster``, ``mpp``, ``fee``
        (from configs/contract_families.yaml + front calendar cluster).
    cross : ``{"close": DataFrame(index=day, columns=asset), "asset": str}`` or
        ``None``. Built by the CLI from the front calendar + daily lake.
    cfg : optional :class:`FeatureV2Config`; defaults mirror
        ``configs/features_v2.yaml`` with no I/O.
    intraday : optional contract 1m bars (``begin`` tz-aware UTC + OHLCV);
        **required** when ``cfg.include_intraday`` is true (G4 build) -- else
        ignored and the output is byte-identical to F2/v1.
    coverage_ok : optional per-label-row bool of the (secid, year) 1m coverage
        gate; required together with ``intraday``.

    Returns :data:`FEATURES_V2_SCHEMA` (v1) or :data:`FEATURES_V2B_SCHEMA`
    (v1b) ordered frame aligned to ``labels`` rows.

    PIT guarantees (spec §1): all daily features read ``<= D-1`` (looked up at
    the D-1 position); ``gap_d0 = OPEN[D]/CLOSE[D-1]-1`` is the only day-D daily
    field; front ``days_to_expiry``/``is_roll_window`` read the day-D calendar
    knowledge; ``front_switch_lag1`` reads the family calendar at ``D-1``;
    cross-asset features read the D-1 row of the front-close series. For G4,
    only 1m bars with ``begin < decision_ts`` of D are read and ``OPEN[D]`` is
    the normalization base (same as ``gap_d0``).
    """
    if cfg is None:
        cfg = FeatureV2Config()
    cfg.check_intraday_flag()

    # ---- inputs -------------------------------------------------------------
    if not isinstance(labels, pd.DataFrame):
        raise TypeError(f"labels must be a pandas DataFrame, got {type(labels)!r}")
    missing_lab = [c for c in _LABEL_REQUIRED if c not in labels.columns]
    if missing_lab:
        raise ValueError(f"labels missing required columns {missing_lab}")
    for key in FAMILY_REQUIRED:
        if key not in family:
            raise ValueError(f"family missing required key {key!r}")
    nlab = len(labels)
    contract_id = str(family.get("secid", str(labels["contract_id"].iloc[0])
                                  if nlab else "") or "")

    # ---- daily alignment -----------------------------------------------------
    d = _normalize_daily(daily)
    n_days = len(d)
    dates = d["TRADEDATE"].to_numpy(dtype="datetime64[ns]")
    r = _daily_feature_frame(d, cfg) if n_days else pd.DataFrame(
        {c: pd.Series(dtype="float64") for c in _daily_columns(cfg)})

    day_v = (pd.to_datetime(labels["day"], errors="coerce").dt.normalize()
             .astype("datetime64[ns]").to_numpy())
    pos_d = np.searchsorted(dates, day_v, side="left") if n_days else np.zeros(nlab, dtype=np.int64)
    pos_d = np.asarray(pos_d, dtype=np.int64)
    has_bar = pos_d < n_days
    if n_days:
        has_bar &= dates[np.clip(pos_d, 0, n_days - 1)] == day_v
    if not bool(has_bar.all()):
        bad = np.flatnonzero(~has_bar)
        raise ValueError(
            f"{contract_id}: {len(bad)} label days absent from the daily series "
            f"(first: {day_v[bad[0]] if len(bad) else ''})"
        )
    prev = pos_d - 1
    ok_prev = prev >= 0

    def take_daily(col: str) -> np.ndarray:
        arr = r[col].to_numpy(dtype=float) if n_days else np.array([], dtype=float)
        return _take(arr, prev, ok_prev)

    close_prev = take_daily("close")
    open_day = np.full(nlab, np.nan, dtype=float)
    if n_days:
        open_day = r["open"].to_numpy(dtype=float)[np.clip(pos_d, 0, n_days - 1)]

    feats: dict[str, np.ndarray] = {}
    for col in ("ret_1", "ret_2", "ret_5", "ret_10", "ret_21", "abs_ret_21",
                "ret_std_21", "vol_atr", "range_1", "range_5", "range_21",
                "range_avg_21", "volume_z", "vol_ratio", "oi_z", "oi_ratio",
                "ret_vol_corr_21", "body_1", "body_3", "body_5", "upbar_ratio_21"):
        feats[col] = take_daily(col)

    gap = np.full(nlab, np.nan, dtype=float)
    # MED-2 guard: an OPEN==0 row (dirty feed) is NOT a valid base -- a bare
    # ``0/close-1`` would quietly produce -1.0. Real data has 0 such rows
    # (identical to CLOSE==0, dropped upstream), but a broken synthetic feed is
    # guarded to NaN.
    ok_gap = ok_prev & np.isfinite(close_prev) & (close_prev != 0.0) \
        & np.isfinite(open_day) & (open_day > 0.0)
    if ok_gap.any():
        gap[ok_gap] = open_day[ok_gap] / close_prev[ok_gap] - 1.0
    feats["gap_d0"] = gap

    atr_pct = pd.to_numeric(labels["atr_pct"], errors="coerce").to_numpy(dtype=float)
    feats["atr_pct"] = atr_pct
    n_atr_ok = _check_atr_qc(feats["vol_atr"], atr_pct, contract_id, cfg.atr_qc_tol)
    feats["_n_atr_ok"] = np.full(nlab, float(n_atr_ok))

    # ---- G2 front metadata ---------------------------------------------------
    ff = _norm_front_row(front_row)
    if ff is None or len(ff) == 0:
        dte = np.full(nlab, np.nan, dtype=float)
        is_roll = np.zeros(nlab, dtype=np.int64)
        switch_lag1 = np.zeros(nlab, dtype=np.int64)
    else:
        fdays = ff.index.to_numpy(dtype="datetime64[ns]")
        pos_f = np.searchsorted(fdays, day_v, side="left")
        pos_f = np.asarray(pos_f, dtype=np.int64)
        ok_f = (pos_f < len(fdays)) & (fdays[np.clip(pos_f, 0, len(fdays) - 1)] == day_v)
        if not bool(ok_f.all()):
            bad = np.flatnonzero(~ok_f)
            raise ValueError(
                f"{contract_id}: {len(bad)} label days absent from the family front "
                f"calendar (first: {day_v[bad[0]] if len(bad) else ''})"
            )
        dte = _take(ff["days_to_expiry"].to_numpy(dtype=float), pos_f, ok_f)
        roll = ff["is_roll_window"].to_numpy(dtype=float)[np.clip(pos_f, 0, len(fdays) - 1)]
        is_roll = np.where(ok_f, np.isfinite(roll) & (roll != 0.0), False).astype(np.int64)
        base = pos_f - 1
        ok_base = base >= 0
        sw = _take(ff["front_switch"].to_numpy(dtype=float), base, ok_base)
        switch_lag1 = np.where(ok_base & np.isfinite(sw) & (sw != 0.0), 1, 0).astype(np.int64)
    feats["days_to_expiry"] = dte
    with np.errstate(divide="ignore", invalid="ignore"):
        feats["ln_days_to_expiry"] = np.where(dte > 0.0, np.log(dte), np.nan)
    feats["is_roll_window"] = is_roll.astype(np.float64)
    with np.errstate(invalid="ignore"):
        roll_left = np.where(np.isfinite(dte),
                             np.clip(cfg.roll_days_before_expiry - dte, 0.0, None), np.nan)
    feats["roll_days_left"] = roll_left

    # ---- G2 family constants ---------------------------------------------------
    mpp = float(family["mpp"])
    fee = float(family["fee"])
    feats["ln_mpp"] = np.full(nlab, math.log(mpp), dtype=float) if mpp > 0 else \
        np.full(nlab, np.nan, dtype=float)
    feats["ln_fee"] = np.full(nlab, math.log(fee), dtype=float) if fee > 0 else \
        np.full(nlab, np.nan, dtype=float)
    if n_days:
        first_trd = dates[0]
        age = (day_v - first_trd) / np.timedelta64(1, "D")
        feats["contract_age_days"] = age.astype(float)
    else:
        feats["contract_age_days"] = np.full(nlab, np.nan, dtype=float)
    feats["front_switch_lag1"] = switch_lag1.astype(np.float64)

    # ---- G3 cross-asset -------------------------------------------------------
    # ``cross`` may carry:
    #   {"close": DataFrame(index=day, columns=asset), "asset": str}  -- raw
    #       closes; the frame is computed here (per contract);
    #   {"g3": DataFrame(index=day, columns=G3_COLUMNS), "asset": str} -- already
    #       built by the CLI (once per asset); both are pure/PIT (bars <= D-1).
    if cross is None or not isinstance(cross, dict) or not (
            "close" in cross or "g3" in cross):
        for col in G3_COLUMNS:
            feats[col] = np.full(nlab, np.nan, dtype=float)
        cross_na = np.ones(nlab, dtype=bool)
    else:
        asset = str(cross.get("asset") or family.get("asset") or "")
        if not asset:
            raise ValueError("cross['asset'] missing and family has no 'asset'")
        if "g3" in cross and cross["g3"] is not None:
            g3 = cross["g3"]
            if not isinstance(g3, pd.DataFrame):
                raise TypeError("cross['g3'] must be a DataFrame indexed by day")
            missing_g3 = set(G3_COLUMNS).difference(g3.columns)
            if missing_g3:
                raise ValueError("cross['g3'] is missing G3 columns "
                                 f"({sorted(missing_g3)})")
            g3 = g3[G3_COLUMNS].copy()
        else:
            g3 = build_cross_asset_series(cross.get("close"), asset, cfg)
        if len(g3) == 0:
            for col in G3_COLUMNS:
                feats[col] = np.full(nlab, np.nan, dtype=float)
            cross_na = np.ones(nlab, dtype=bool)
        else:
            cdays = g3.index.to_numpy(dtype="datetime64[ns]")
            take_row = np.searchsorted(cdays, day_v, side="left") - 1
            ok_c = take_row >= 0
            g3_np = {col: g3[col].to_numpy(dtype=float) for col in G3_COLUMNS}
            for col in G3_COLUMNS:
                feats[col] = _take(g3_np[col], take_row, ok_c)
            stack = np.stack([feats[c] for c in G3_COLUMNS], axis=1)
            cross_na = np.any(~np.isfinite(stack), axis=1)
    feats["cross_na"] = cross_na

    # ---- G4 intraday (F2/v1b; ignored for byte-identical v1) ------------------
    # ``intraday=None`` is tolerated (== no 1m bars at all: every G4 field is
    # NaN + ``intraday_na=True``, spec section 2 rule 6); the CLI only passes a
    # frame when the file exists (missing file = SystemExit there).
    decision_ts_utc = pd.to_datetime(labels["decision_ts"], errors="coerce", utc=True)
    g4_feats: dict[str, np.ndarray] | None = None
    if cfg.include_intraday:
        if coverage_ok is None or len(list(coverage_ok)) != nlab:
            raise ValueError(
                f"{contract_id}: include_intraday=true needs coverage_ok aligned "
                f"to {nlab} label rows"
            )
        g4_feats = build_intraday_features(
            bars=intraday, label_days=day_v, decision_ts=decision_ts_utc,
            coverage_ok=coverage_ok, cfg=cfg, open_day=open_day,
        )

    # ---- flags ---------------------------------------------------------------
    feats["volume_z_na"] = ~np.isfinite(feats["volume_z"])
    feats["oi_z_na"] = ~np.isfinite(feats["oi_z"])
    feats["vol_atr_na"] = ~np.isfinite(feats["vol_atr"])
    feats["n_daily_closed"] = np.where(ok_prev, prev + 1, 0)

    # ---- assemble output frame (fixed column order, fixed dtypes) ------------
    out = pd.DataFrame(index=range(nlab))
    out["contract_id"] = labels["contract_id"].astype(str).to_numpy()
    out["day"] = day_v
    out["decision_ts"] = decision_ts_utc.to_numpy()
    out["side"] = labels["side"].to_numpy()
    out["y"] = labels["y"].to_numpy()
    out["r_multiple"] = pd.to_numeric(labels["r_multiple"], errors="coerce").to_numpy(dtype=float)
    out["barrier"] = labels["barrier"].astype(str).to_numpy()
    out["is_timeout"] = labels["is_timeout"].astype(bool).to_numpy()
    out["is_gap_sl"] = labels["is_gap_sl"].astype(bool).to_numpy()
    cluster = str(family["cluster"])
    for col in feature_names(cfg):
        if col in G4_COLUMNS:
            vals = g4_feats[col] if g4_feats is not None else None
            if vals is None:
                raise ValueError(f"{contract_id}: G4 feature {col!r} missing")
        else:
            vals = feats[col]
        if not np.issubdtype(np.asarray(vals).dtype, np.number):
            raise TypeError(f"feature {col!r} is not numeric: dtype={np.asarray(vals).dtype}")
        out[col] = np.where(np.isfinite(np.asarray(vals, dtype=float))
                            | np.isnan(np.asarray(vals, dtype=float)),
                            np.asarray(vals, dtype=float), np.nan).astype("float64")
    out["cluster"] = np.full(nlab, cluster, dtype=object)
    for col in flag_columns(cfg):
        if col in G4_COLUMNS or col == "intraday_na":
            if g4_feats is None:
                raise ValueError(f"{contract_id}: flag {col!r} missing for intraday")
            out[col] = g4_feats[col].astype(bool)
        else:
            out[col] = feats[col].astype(bool)
    out["n_daily_closed"] = feats["n_daily_closed"].astype(np.int64)

    # life checks
    if not out["day"].notna().all():
        raise ValueError(f"{contract_id}: day column contains NaT")
    if not out["decision_ts"].notna().all():
        raise ValueError(f"{contract_id}: decision_ts contains NaT")

    return out[features_schema(cfg)].reset_index(drop=True)


def _daily_columns(cfg: FeatureV2Config) -> list[str]:
    """Column set of the per-position daily frame (for the empty case)."""
    return ["close", "open"]


__all__ = [
    "PROJECT_ROOT", "DEFAULT_FEATURES_V2_YAML",
    "FEATURES_V2_SCHEMA", "FEATURES_V2B_SCHEMA",
    "FEATURE_V2_NAMES", "FEATURE_V2B_NAMES",
    "FLAG_COLUMNS_V2", "FLAG_COLUMNS_V2B", "G4_COLUMNS",
    "GATE_COLUMNS_V2", "G3_COLUMNS", "CROSS_LOOKBACKS",
    "FeatureV2Config",
    "features_schema", "feature_names", "flag_columns",
    "build_features_for_contract", "build_cross_asset_series",
    "build_intraday_features", "as_of_trailing_coverage_ok",
]
