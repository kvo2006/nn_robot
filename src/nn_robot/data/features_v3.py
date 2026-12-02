"""F3/v1 carry / term-structure features (B1, PLAN-20261202 section 3 B1, 8 T2).

Built from the two existing daily lakes (no re-ingest; merged later-roots-win as
``front_v2.load_daily_lake``). One row per ``(family, completed trading day)`` --
the value of the C block known after that day's close. Every function here is
*pure* (no I/O, no network, no RNG); the only loaders live in
``scripts/features_v3.py``.

Formulas (also documented in ``configs/features_v3.yaml``)
----------------------------------------------------------
On a completed trading day ``t`` (data of day ``t``; PIT for any decision on a
later day ``D > t``, i.e. data ``<= D-1``):

- front / next / third = ranks 1/2/3 of the family's contracts by
  ``(OPENPOSITION desc, SECID asc)`` read at day ``t`` (the OI of the day that
  is being **scored** is never used; only the last completed day before it).
- ``F_x`` = CLOSE of contract ``x`` on day ``t`` (``F_front`` = rank 1, etc.).
- ``dte_front = (expiry[front] - t).days`` -- calendar days from ``t`` to the
  front's last observed trading day (= its expiry, the front_v2 fallback).
- ``roll_yield_ann  = ln(F_next / F_front) * days_per_year / dte_front``
- ``cal_spread      = F_next / F_front - 1``
- ``dte_norm_spread = cal_spread / dte_front``
- ``basis_slope     = (F_third - F_front) / (F_next - F_front)``
  (computed on front-normalised prices; identical to ``(F3-F1)/(F2-F1)``)
- ``carry_z_252 = (roll_yield_ann - mean) / std`` over the last ``z_window``
  completed days of the family (``min_periods`` window, ``std`` ddof=1,
  requires ``std != 0``; the current value is included in its own window).
- ``carry_rank = (rank - 1) / (n_valid - 1)`` per day across the families with a
  valid ``roll_yield_ann`` (``method='average'``), NaN when fewer than
  ``min_cross_families`` are valid that day.
- Missing ``next`` / non-finite ``F`` / ``dte_front <= 0`` -> all weight NaN +
  ``carry_na=True`` (**the row is never dropped**).

Scoring at decision day ``D`` (label rows): take the family row with the largest
``day < D`` (the last completed day strictly before the decision). Therefore all
C features at ``D`` use only data at days ``<= D-1`` and substituting future days
never changes the value at ``D`` (covered by the PIT tests).
"""
from __future__ import annotations

import math
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from nn_robot.data.front_v2 import UniverseV2Config, family_of_secid

# Project root, computed from this file (src/nn_robot/data/features_v3.py):
# parents[0]=data, [1]=nn_robot, [2]=src, [3]=<project root>.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FEATURES_V3_YAML = PROJECT_ROOT / "configs" / "features_v3.yaml"
DEFAULT_MICROSTRUCTURE_V3_YAML = PROJECT_ROOT / "configs" / "microstructure_v3.yaml"
DEFAULT_XSECTION_V3_YAML = PROJECT_ROOT / "configs" / "xsection_v3.yaml"
DEFAULT_CALENDAR_V3_YAML = PROJECT_ROOT / "configs" / "calendar_v3.yaml"
DEFAULT_TARGET_DISTANCE_V3_YAML = PROJECT_ROOT / "configs" / "target_distance_v3.yaml"

# Number of nanoseconds in a civil UTC day.
_DAY_NS = 86_400 * 10**9
# Barndorff-Nielsen & Shephard bipower constant: mu1 = E|Z| = sqrt(2/pi), so the
# BV estimator multiplies the adjacent-absolute return sum by mu1^-2 = pi/2.
_BIPOWER_CONST = math.pi / 2.0


# ---------------------------------------------------------------------------
# Column schemas (fixed order => deterministic artefact bytes)
# ---------------------------------------------------------------------------

# Identity + the six C features + the missingness flag (final label-aligned
# table written by the CLI).
C_V3_SCHEMA: list[str] = [
    "contract_id", "day",
    "roll_yield_ann", "cal_spread", "carry_z_252", "carry_rank",
    "basis_slope", "dte_norm_spread", "carry_na",
]

# Per-(family, completed day) intermediate frame (not the final table).
CARRY_FRAME_COLUMNS: list[str] = [
    "day", "secid_front", "secid_next", "secid_third",
    "F_front", "F_next", "F_third", "dte_front",
    "roll_yield_ann", "cal_spread", "dte_norm_spread", "basis_slope",
    "carry_z_252", "carry_na",
]

# --- M block (B2, microstructure 1m) --------------------------------------------
# The 12 raw per-day microstructure metrics computed from a contract's 1m bars in
# the PIT window ``[day 00:00 UTC, day 16:05 UTC)`` (bar begin < decision_ts).
# Column order below is the schema order (determinism).
MICRO_RAW_COLUMNS: list[str] = [
    "rv_1m", "bv_1m", "jump_share",
    "signed_volume_imbalance", "vwap_dev", "close_loc",
    "amihud_intraday", "volume_share_last_hour", "open_range_break",
    "bars_above_vwap_share", "max_abs_ret_z", "time_to_first_1pct_move",
]
# Trailing moving averages (PIT: window strictly before the decision day).
MICRO_MA_WINDOWS: list[int] = [5, 10, 21]

# Final label-aligned M table written by the CLI (identity + raw + MAs + flag).
M_V3_SCHEMA: list[str] = (
    ["contract_id", "day"]
    + MICRO_RAW_COLUMNS
    + [f"{c}_ma{w}" for c in MICRO_RAW_COLUMNS for w in MICRO_MA_WINDOWS]
    + ["micro_na"]
)

# Per-(contract, day) intermediate raw frame (not the final table).
MICRO_DAY_COLUMNS: list[str] = ["day", "n_bars", *MICRO_RAW_COLUMNS]

_DAILY_REQUIRED = ("TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE", "OPENPOSITION")


# ---------------------------------------------------------------------------
# Configuration (configs/features_v3.yaml -> ``features_v3`` section)
# ---------------------------------------------------------------------------


class CarryV3Config(BaseModel):
    """Carry/term-structure block config (``features_v3.yaml``).

    Paths live in the same section but are only used by the CLI; the pure module
    reads the numeric knobs. Defaults mirror the committed config so a bare
    :class:`CarryV3Config` is a valid test config.
    """

    feature_set: str = "F3"
    version: str = "C/v1"
    block: str = "C"
    # curve depth: front/next/third = ranks 1/2/3 by OPENPOSITION (ties by SECID)
    n_contracts: int = Field(default=3, ge=2)
    min_contracts_for_next: int = Field(default=2, ge=2)
    # z-score of the daily roll yield over completed family days
    z_window: int = Field(default=252, ge=2)
    z_min_periods: int = Field(default=252, ge=2)
    # annualisation of the roll yield
    days_per_year: int = Field(default=365, ge=30)
    # cross-sectional rank needs at least this many valid families per day
    min_cross_families: int = Field(default=2, ge=2)
    # input paths (used by scripts/features_v3.py only)
    labels_dir: str = ""
    daily_dirs: list[str] = Field(default_factory=list)
    out_root: str = "data/processed/features_v3"
    reports_root: str = "reports"

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "CarryV3Config":
        """Load the ``features_v3`` section of configs/features_v3.yaml."""
        import yaml

        cfg_path = Path(path) if path is not None else DEFAULT_FEATURES_V3_YAML
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "features_v3" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'features_v3' key")
        return cls.model_validate(raw["features_v3"])


class MicrostructureV3Config(BaseModel):
    """Microstructure 1m block config (``configs/microstructure_v3.yaml``).

    Paths live in the same section but are only used by the CLI; the pure module
    reads the numeric knobs. Defaults mirror the committed config so a bare
    :class:`MicrostructureV3Config` is a valid test config.
    """

    feature_set: str = "F3"
    version: str = "M/v1"
    block: str = "M"
    # decision time (UTC) of the label rows -- bars with ``begin`` at this
    # instant are NOT yet closed and are excluded (PIT, strict <).
    decision_utc_time: str = "16:05"
    # a day with fewer bars (begin < decision) is "thin" -> raw NaN + micro_na
    min_bars_for_features: int = Field(default=30, ge=2)
    # "last hour" length for volume_share_last_hour (minutes before decision)
    last_hour_minutes: int = Field(default=60, ge=1)
    # open range = first open_range_first_bars bars of the day window
    open_range_first_bars: int = Field(default=30, ge=1)
    # time_to_first_1pct_move threshold on |cumret from open|
    pct_move: float = Field(default=0.01, gt=0.0)
    # max_abs_ret_z: share of |r| > z_threshold * sigma
    z_threshold: float = Field(default=3.0, gt=0.0)
    # trailing moving averages (PIT: window strictly before the decision day)
    ma_windows: list[int] = Field(default_factory=lambda: [5, 10, 21])
    # input paths (used by scripts/features_v3.py only)
    labels_dir: str = ""
    candles_roots: list[str] = Field(default_factory=list)
    out_root: str = "data/processed/features_v3"
    reports_root: str = "reports"

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "MicrostructureV3Config":
        """Load the ``microstructure_v3`` section of configs/microstructure_v3.yaml."""
        import yaml

        cfg_path = Path(path) if path is not None else DEFAULT_MICROSTRUCTURE_V3_YAML
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "microstructure_v3" not in raw:
            raise ValueError(
                f"{cfg_path}: expected a top-level 'microstructure_v3' key")
        return cls.model_validate(raw["microstructure_v3"])


# ---------------------------------------------------------------------------
# Daily normalization / expiry
# ---------------------------------------------------------------------------


def _normalize_daily(daily: pd.DataFrame) -> pd.DataFrame:
    """Completed bars: numeric OHLCVOI, drop NaN/zero-close rows, drop dupes.

    Mirrors the F2 normalisation (features_v2._normalize_daily) so the curve
    closes are comparable to the labeler's series. ``OPENPOSITION`` stays
    NaN-safe (a row with OI but no close is not a completed bar).
    """
    if not isinstance(daily, pd.DataFrame):
        raise TypeError(f"daily must be a pandas DataFrame, got {type(daily)!r}")
    for col in _DAILY_REQUIRED:
        if col not in daily.columns:
            raise ValueError(f"daily must have a {col!r} column")
    df = daily.copy()
    df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"], errors="coerce").dt.normalize()
    for col in _DAILY_REQUIRED[1:]:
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
    """Civil-day ordinal (int) of a date/datetime, e.g. ``date(2019,1,2)``."""
    return pd.Timestamp(value).to_pydatetime().date().toordinal()


# ---------------------------------------------------------------------------
# Per-family carry frame (one row per completed trading day)
# ---------------------------------------------------------------------------


def family_carry_frame(
    contracts: Mapping[str, pd.DataFrame],
    cfg: CarryV3Config | None = None,
) -> pd.DataFrame:
    """C-block values for one family, one row per completed trading day.

    ``contracts`` : ``{SECID: daily_frame}`` of a single family (raw frames are
    normalised inside). Row ``t`` = the carry values known after the close of
    day ``t``; front/next/third picked by the OPENPOSITION of day ``t`` (the
    OI is **never** read from a later day). A decision at ``D`` uses the last
    row with ``day < D``, so only data ``<= D-1`` is consumed.

    Missing ``next`` yields NaN on the weight features + ``carry_na=True``;
    no row is dropped. Columns: :data:`CARRY_FRAME_COLUMNS`.
    """
    cfg = cfg if cfg is not None else CarryV3Config()
    k_max = int(cfg.n_contracts)
    norm: dict[str, pd.DataFrame] = {
        sid: _normalize_daily(df) for sid, df in (contracts or {}).items()
    }
    norm = {sid: df for sid, df in norm.items() if len(df)}
    if not norm:
        return pd.DataFrame(columns=CARRY_FRAME_COLUMNS)

    expiry = {sid: e for sid, df in norm.items()
              if (e := expiry_of_contract(df)) is not None}
    secids = sorted(norm)  # deterministic column order (ties by SECID)
    days = np.sort(np.unique(np.concatenate([
        norm[sid]["TRADEDATE"].astype("datetime64[ns]").to_numpy()
        for sid in secids])))
    n_days = len(days)
    n_sec = len(secids)

    # wide OPENPOSITION / CLOSE matrices (day x contract)
    oi_wide = np.full((n_days, n_sec), np.nan, dtype=np.float64)
    close_wide = np.full((n_days, n_sec), np.nan, dtype=np.float64)
    for j, sid in enumerate(secids):
        dts = norm[sid]["TRADEDATE"].to_numpy(dtype="datetime64[ns]")
        pos = np.searchsorted(days, dts, side="left")
        oi_wide[pos, j] = norm[sid]["OPENPOSITION"].to_numpy(dtype=float)
        close_wide[pos, j] = norm[sid]["CLOSE"].to_numpy(dtype=float)

    # per-day rank: descending OI, NaN last; columns are pre-sorted by SECID so
    # a stable argsort breaks OI ties by the lexicographically smaller SECID.
    with np.errstate(invalid="ignore"):
        order = np.argsort(-oi_wide, axis=1, kind="stable")
    k = min(k_max, n_sec)
    top = order[:, :k]
    rows = np.arange(n_days)[:, None]
    f = close_wide[rows, top]                       # (n_days, k) closes of ranks
    top_sec = np.asarray(secids, dtype=object)[top]  # (n_days, k) SECIDs

    f1 = f[:, 0].astype(np.float64)
    f2 = f[:, 1] if k >= 2 else np.full(n_days, np.nan, dtype=np.float64)
    f3 = f[:, 2] if k >= 3 else np.full(n_days, np.nan, dtype=np.float64)

    exp_ord = np.array(
        [_day_ordinal(expiry[s]) if s in expiry else 0 for s in secids],
        dtype=np.int64)
    day_ord = np.array([_day_ordinal(d) for d in days], dtype=np.int64)
    dte = (exp_ord[top[:, 0]] - day_ord).astype(np.float64)  # calendar days

    pos_f1 = np.isfinite(f1) & (f1 > 0.0)
    pos_f2 = np.isfinite(f2) & (f2 > 0.0)
    has_next = pos_f1 & pos_f2 & np.isfinite(dte) & (dte > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        roll = np.where(has_next, np.log(f2 / f1) * cfg.days_per_year / dte, np.nan)
        cal = np.where(has_next, f2 / f1 - 1.0, np.nan)
        dte_norm = np.where(has_next, (f2 / f1 - 1.0) / dte, np.nan)
        denom = f2 - f1
        base_ok = pos_f1 & pos_f2 & np.isfinite(f3) & (denom != 0.0)
        basis = np.where(base_ok, (f3 - f1) / denom, np.nan)

    out = pd.DataFrame(index=np.arange(n_days))
    out["day"] = pd.to_datetime(days).normalize()
    out["secid_front"] = top_sec[:, 0]
    out["secid_next"] = top_sec[:, 1] if k >= 2 else pd.Series(
        [None] * n_days, dtype="object").to_numpy()
    out["secid_third"] = top_sec[:, 2] if k >= 3 else pd.Series(
        [None] * n_days, dtype="object").to_numpy()
    out["F_front"] = f1
    out["F_next"] = f2
    out["F_third"] = f3
    out["dte_front"] = dte
    out["roll_yield_ann"] = roll
    out["cal_spread"] = cal
    out["dte_norm_spread"] = dte_norm
    out["basis_slope"] = basis
    out["carry_na"] = ~has_next

    # z-score of the daily roll yield over the trailing z_window completed days
    # (min_periods == window -> incomplete history yields NaN, features_v2 style;
    # the current value is included in its own window).
    win = int(cfg.z_window)
    mp = min(int(cfg.z_min_periods), win)
    sr = pd.Series(roll, index=np.arange(n_days))
    rmean = sr.rolling(win, min_periods=mp).mean()
    rstd = sr.rolling(win, min_periods=mp).std(ddof=1)
    mmean = rmean.to_numpy(dtype=float)
    mstd = rstd.to_numpy(dtype=float)
    z = np.full(n_days, np.nan, dtype=np.float64)
    okz = np.isfinite(mmean) & np.isfinite(mstd) & (mstd != 0.0) & np.isfinite(roll)
    z[okz] = (roll[okz] - mmean[okz]) / mstd[okz]
    out["carry_z_252"] = z
    return out[CARRY_FRAME_COLUMNS].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Cross-sectional rank
# ---------------------------------------------------------------------------


def cross_sectional_rank(
    wide_roll: pd.DataFrame,
    cfg: CarryV3Config | None = None,
) -> pd.DataFrame:
    """Per-day cross-sectional rank in [0, 1] across families.

    ``wide_roll`` : DataFrame indexed by day, one column per family, values =
    ``roll_yield_ann`` (NaN allowed). For each row: ``rank = (position - 1) /
    (n_valid - 1)`` by ``pandas.rank(method='average')`` -- a higher roll yields
    a higher rank (1.0 = max carry). NaN when the family has no value that day
    or fewer than ``min_cross_families`` families are valid. Deterministic.
    """
    cfg = cfg if cfg is not None else CarryV3Config()
    if not isinstance(wide_roll, pd.DataFrame) or len(wide_roll) == 0 \
            or len(wide_roll.columns) == 0:
        return pd.DataFrame()
    min_fam = int(cfg.min_cross_families)
    valid = wide_roll.notna()
    # rows -> float array (NOT a day-indexed Series: mixing a Series whose index
    # is days with a day-indexed DataFrame would outer-join on the columns)
    cnt = valid.sum(axis=1).to_numpy(dtype=np.float64)
    enough = cnt >= min_fam
    rank = wide_roll.rank(axis=1, method="average")
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (rank - 1.0) / (cnt[:, None] - 1.0)
    out = out.where(valid.to_numpy() & enough[:, None]).astype(np.float64)
    return out


def build_rank_frame(
    frames: Mapping[str, pd.DataFrame],
    cfg: CarryV3Config | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(wide_roll, rank_wide) from per-asset :func:`family_carry_frame`.

    ``wide_roll`` : day-indexed, one column per asset with a non-empty frame
    (value = ``roll_yield_ann``, day rows with no value are NaN). ``rank_wide``
    : :func:`cross_sectional_rank` of ``wide_roll`` (same index/columns).
    """
    cfg = cfg if cfg is not None else CarryV3Config()
    series: list[pd.Series] = []
    for asset, ff in frames.items():
        if ff is None or len(ff) == 0 or "roll_yield_ann" not in ff.columns:
            continue
        s = pd.Series(ff["roll_yield_ann"].to_numpy(dtype=float),
                      index=ff["day"].to_numpy(dtype="datetime64[ns]"))
        s = s[~s.index.duplicated(keep="first")]
        s = s[~pd.isna(s)]
        if len(s):
            series.append(s.rename(str(asset)))
    if not series:
        return pd.DataFrame(), pd.DataFrame()
    wide = pd.concat(series, axis=1).sort_index()
    ranks = cross_sectional_rank(wide, cfg)
    return wide, ranks


# ---------------------------------------------------------------------------
# Alignment to label rows
# ---------------------------------------------------------------------------


def attach_carry_to_labels(
    labels: pd.DataFrame,
    asset: str,
    frames: Mapping[str, pd.DataFrame],
    rank_wide: pd.DataFrame,
    cfg: CarryV3Config | None = None,
) -> pd.DataFrame:
    """Align the C block to ``labels`` rows of one contract (no drops).

    For each decision day ``D`` the last family row with ``day < D`` is used
    (the last completed day strictly before ``D``), so OI/closes are read at
    days ``<= D-1`` only. ``carry_rank`` is read from ``rank_wide`` at the same
    as-of day. Output schema :data:`C_V3_SCHEMA`; rows == len(labels).
    """
    cfg = cfg if cfg is not None else CarryV3Config()
    if "day" not in labels.columns or "contract_id" not in labels.columns:
        raise ValueError("labels must have 'day' and 'contract_id' columns")
    if asset not in frames:
        raise ValueError(f"no carry frame for family {asset!r}")
    ff = frames[asset]
    n = len(labels)
    day_v = (pd.to_datetime(labels["day"], errors="coerce").dt.normalize()
             .astype("datetime64[ns]").to_numpy())
    if ff is None or len(ff) == 0:
        fdays = np.array([], dtype="datetime64[ns]")
        pos = np.full(n, -1, dtype=np.int64)
    else:
        fdays = ff["day"].to_numpy(dtype="datetime64[ns]")
        pos = np.searchsorted(fdays, day_v, side="left") - 1
    ok = pos >= 0

    def _take(col: str, fill: float = np.nan) -> np.ndarray:
        if len(ff) == 0:
            return np.full(n, fill, dtype=np.float64)
        arr = ff[col].to_numpy(dtype=float)
        return np.where(ok, arr[np.clip(pos, 0, len(ff) - 1)], fill).astype(np.float64)

    out = pd.DataFrame(index=np.arange(n))
    out["contract_id"] = labels["contract_id"].astype(str).to_numpy()
    out["day"] = day_v
    out["roll_yield_ann"] = _take("roll_yield_ann")
    out["cal_spread"] = _take("cal_spread")
    out["carry_z_252"] = _take("carry_z_252")
    out["basis_slope"] = _take("basis_slope")
    out["dte_norm_spread"] = _take("dte_norm_spread")

    na = np.ones(n, dtype=bool)
    if len(ff):
        na_arr = ff["carry_na"].to_numpy(dtype=bool)
        na = ~ok | na_arr[np.clip(pos, 0, len(ff) - 1)]
    out["carry_na"] = na

    rank_val = np.full(n, np.nan, dtype=np.float64)
    if len(ff) and len(rank_wide) and asset in rank_wide.columns:
        rdays = rank_wide.index.to_numpy(dtype="datetime64[ns]")
        rvals = rank_wide[asset].to_numpy(dtype=float)
        asof = fdays[np.clip(pos, 0, len(ff) - 1)]
        rp = np.searchsorted(rdays, asof, side="left")
        rok = (rp < len(rdays)) & (rdays[np.clip(rp, 0, len(rdays) - 1)] == asof)
        take_r = (ok & rok)
        if take_r.any():
            rank_val[take_r] = rvals[np.clip(rp, 0, len(rdays) - 1)][take_r]
    out["carry_rank"] = rank_val
    return out[C_V3_SCHEMA].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Family slicing
# ---------------------------------------------------------------------------


def build_all_family_frames(
    lake: Mapping[str, pd.DataFrame],
    config: UniverseV2Config,
    cfg: CarryV3Config | None = None,
) -> dict[str, pd.DataFrame]:
    """Per-asset :func:`family_carry_frame` for every family of ``config``.

    ``lake`` : merged daily lake (``{SECID: daily_frame}``); only contracts
    owned by a family (``family_of_secid``) are used.
    """
    cfg = cfg if cfg is not None else CarryV3Config()
    frames: dict[str, pd.DataFrame] = {}
    for fam in config.families:
        subs = {sid: df for sid, df in lake.items()
                if family_of_secid(sid, config) == fam.asset}
        frames[fam.asset] = family_carry_frame(subs, cfg)
    return frames


def coverage_report(
    ctable: pd.DataFrame,
    family_of: Mapping[str, str],
) -> pd.DataFrame:
    """Per-family C-block coverage over the label rows.

    ``family_of`` : ``{contract_id: asset}``. Coverage per family = share of
    that family's rows where ``carry_na == False`` (i.e. a ``next`` exists and
    the C features were computed); totals over all rows included as a row with
    ``asset == 'TOTAL'``.
    """
    if not isinstance(ctable, pd.DataFrame) or len(ctable) == 0:
        return pd.DataFrame(columns=["asset", "n_rows", "n_covered", "coverage"])
    rows = ctable.copy()
    rows["asset"] = rows["contract_id"].map(family_of).fillna("UNKNOWN")
    g = rows.groupby("asset", sort=True).agg(
        n_rows=("day", "size"),
        n_covered=("carry_na", lambda s: int((~s).sum())),
    ).reset_index()
    ok_cov = g["n_rows"] > 0
    g["coverage"] = np.where(ok_cov, g["n_covered"] / g["n_rows"], np.nan)
    total = pd.DataFrame([{
        "asset": "TOTAL", "n_rows": int(len(rows)),
        "n_covered": int((~rows["carry_na"]).sum()),
        "coverage": float((~rows["carry_na"]).mean()) if len(rows) else np.nan,
    }])
    return pd.concat([g, total], ignore_index=True)


# ---------------------------------------------------------------------------
# M block (B2) -- microstructure 1m features
# ---------------------------------------------------------------------------


def _utc_hhmm_ns(hhmm: str) -> int:
    """Offset in ns from UTC midnight of a ``"HH:MM"`` wall-clock string."""
    try:
        hour, minute = (int(x) for x in hhmm.split(":"))
    except (ValueError, AttributeError) as exc:  # pragma: no cover - config error
        raise ValueError(f"decision_utc_time must be 'HH:MM', got {hhmm!r}") from exc
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"decision_utc_time out of range: {hhmm!r}")
    return (hour * 60 + minute) * 60 * 10**9


def micro_features_from_window(
    open_b: Sequence[float],
    high_b: Sequence[float],
    low_b: Sequence[float],
    close_b: Sequence[float],
    volume_b: Sequence[float],
    begin_off_ns: Sequence[int],
    cfg: MicrostructureV3Config | None = None,
) -> dict[str, float]:
    """The 12 raw M metrics of one day's 1m window.

    ``open_b/high_b/low_b/close_b/volume_b`` : OHLCV of the day's bars **with
    ``begin`` strictly before the decision** (the caller is responsible for the
    PIT slice); ``begin_off_ns`` : per-bar offset from the day's UTC midnight
    (used for the ``volume_share_last_hour`` window). Arrays are the aligned,
    begin-sorted window of day D; order is preserved (bar 0 = first bar).

    Formulas (documented in ``configs/microstructure_v3.yaml``)::

        r_t       = ln(close_t/close_{t-1})    # log returns on bars 1..n-1
        rv_1m     = sum r_t^2
        bv_1m     = (pi/2) * sum |r_t|*|r_{t-1}|   # BNS bipower, mu1=sqrt(2/pi)
        jump_share = (rv - bv) / rv               # NaN on rv<=0; can be < 0
        signed_volume_imbalance = sum(s_t*vol_t)/sum(vol_t)   # tick rule
        vwap_dev  = close_last / vwap - 1         # vwap over the whole window
        close_loc = clip((close_last - low_min)/(high_max - low_min), 0, 1)
        amihud_intraday = mean(|r_t|/vol_t)       # ISS value=0 -> VOLUME-based
        volume_share_last_hour = vol[last hour] / vol[window]
        open_range_break = (close_last - mid_OR)/(high_OR - low_OR)
        bars_above_vwap_share = mean(close_t > vwap)
        max_abs_ret_z = mean(|r| > 3*sigma_r)     # heavy-tail/jump frequency
        time_to_first_1pct_move = minute of first |close/open_0 - 1| >= 1%

    Returns a dict of ``MICRO_RAW_COLUMNS``; a day with fewer than
    ``min_bars_for_features`` bars yields all-NaN (the caller raises the
    ``micro_na`` flag). Pure -- no I/O, no RNG.
    """
    cfg = cfg if cfg is not None else MicrostructureV3Config()
    nan = float("nan")
    out = {c: nan for c in MICRO_RAW_COLUMNS}
    o = np.asarray(open_b, dtype=float)
    h = np.asarray(high_b, dtype=float)
    l = np.asarray(low_b, dtype=float)
    c = np.asarray(close_b, dtype=float)
    v = np.asarray(volume_b, dtype=float)
    boff = np.asarray(begin_off_ns, dtype=np.int64)
    n = len(c)
    if n < int(cfg.min_bars_for_features) or len(h) != n or len(l) != n \
            or len(o) != n or len(v) != n or len(boff) != n:
        return out

    # ---- log returns on bars 1..n-1 ----------------------------------------
    with np.errstate(divide="ignore", invalid="ignore"):
        logc = np.where(c > 0.0, np.log(np.where(c > 0.0, c, np.nan)), np.nan)
    r = np.diff(logc)
    rf = np.isfinite(r)

    if rf.any():
        rv = float(np.sum(r[rf] ** 2))
        out["rv_1m"] = rv
        # bipower over adjacent finite return pairs
        pair_fin = rf[:-1] & rf[1:]
        if pair_fin.any():
            bv = _BIPOWER_CONST * float(
                np.sum(np.abs(r[:-1][pair_fin]) * np.abs(r[1:][pair_fin])))
            out["bv_1m"] = float(bv)
            if rv != 0.0:
                out["jump_share"] = float((rv - bv) / rv)

    # ---- signed volume imbalance (tick rule, volume-weighted) ----------------
    dc = np.diff(c)                              # len n-1
    sig = np.sign(dc)
    nz = np.flatnonzero(sig)
    if len(nz):
        pos = np.searchsorted(nz, np.arange(n - 1), side="right") - 1
        carry = np.where(pos >= 0, sig[nz[np.clip(pos, 0, len(nz) - 1)]], 0.0)
    else:
        carry = np.zeros(max(n - 1, 0), dtype=float)
    num = float(np.sum(carry * v[1:]))
    den = float(np.sum(v[1:]))
    if math.isfinite(num) and math.isfinite(den) and den != 0.0:
        out["signed_volume_imbalance"] = float(np.clip(num / den, -1.0, 1.0))

    # ---- vwap + vwap_dev + bars_above_vwap_share ------------------------------
    vs = float(np.sum(v))
    if math.isfinite(vs) and vs != 0.0:
        typ = (h + l + c) / 3.0
        vwap = float(np.sum(typ * v)) / vs
        if math.isfinite(vwap) and vwap > 0.0:
            out["vwap_dev"] = float(c[-1] / vwap - 1.0)
        out["bars_above_vwap_share"] = float(np.mean(
            np.isfinite(c) & (c > vwap))) if np.isfinite(c).any() else nan

    # ---- close_loc -------------------------------------------------------------
    hi = float(np.nanmax(h)); lo = float(np.nanmin(l))
    rng = hi - lo
    if math.isfinite(rng) and rng > 0.0 and np.isfinite(c[-1]):
        out["close_loc"] = float(np.clip((float(c[-1]) - lo) / rng, 0.0, 1.0))

    # ---- amihud intraday: mean(|r_t| / vol_t) over bars with vol > 0 -----------
    if rf.any() and n - 1:
        vv = v[1:]
        with np.errstate(divide="ignore", invalid="ignore"):
            ami = np.abs(r) / np.where(vv > 0.0, vv, np.nan)
        fin = rf & (vv > 0.0) & np.isfinite(ami)
        if fin.any():
            out["amihud_intraday"] = float(np.mean(ami[fin]))

    # ---- volume_share_last_hour -------------------------------------------------
    decide_off = _utc_hhmm_ns(cfg.decision_utc_time)
    last_start = decide_off - int(cfg.last_hour_minutes) * 60 * 10**9
    in_last = boff >= last_start
    vol_all = float(np.sum(v))
    vol_last = float(np.sum(v[in_last]))
    if math.isfinite(vol_all) and math.isfinite(vol_last) and vol_all != 0.0:
        out["volume_share_last_hour"] = float(vol_last / vol_all)

    # ---- open_range_break -------------------------------------------------------
    k = min(int(cfg.open_range_first_bars), n)
    if k >= 1:
        oh = float(np.nanmax(h[:k])); ol = float(np.nanmin(l[:k]))
        orng = oh - ol
        if math.isfinite(orng) and orng > 0.0 and np.isfinite(c[-1]):
            out["open_range_break"] = float(
                (float(c[-1]) - (oh + ol) / 2.0) / orng)

    # ---- max_abs_ret_z (share of |r| > z_threshold * sigma_r) -------------------
    r_fin = r[rf]
    m = len(r_fin)
    if m >= 2:
        sd = float(np.std(r_fin, ddof=1))
        if math.isfinite(sd) and sd > 0.0:
            out["max_abs_ret_z"] = float(np.mean(
                np.abs(r_fin) > float(cfg.z_threshold) * sd))

    # ---- time_to_first_1pct_move ------------------------------------------------
    if n and math.isfinite(float(o[0])) and o[0] > 0.0:
        with np.errstate(divide="ignore", invalid="ignore"):
            cum = c / o[0] - 1.0
        reached = np.flatnonzero(np.isfinite(cum)
                                 & (np.abs(cum) >= float(cfg.pct_move)))
        if len(reached):
            out["time_to_first_1pct_move"] = float(reached[0])
    return out


def per_day_micro_frame(
    bars: pd.DataFrame | None,
    cfg: MicrostructureV3Config | None = None,
) -> pd.DataFrame:
    """One row per (contract trading day with enough 1m data), raw M metrics.

    ``bars`` : the contract's 1m bars with ``begin`` (tz-aware UTC) and OHLCV.
    A day = the bar's UTC civil date; its window is the bars with ``begin`` in
    ``[day 00:00 UTC, day + decision_utc_time)`` (strictly before the decision).
    Only days with ``>= min_bars_for_features`` bars enter the frame (no-bars
    and thin days are missing rows; the caller maps them to NaN + ``micro_na``).

    Columns: :data:`MICRO_DAY_COLUMNS` (``day`` naive UTC, ``n_bars``, raw M
    features), sorted by day. Deterministic (no RNG; stable sorts).
    """
    cfg = cfg if cfg is not None else MicrostructureV3Config()
    empty = pd.DataFrame(columns=MICRO_DAY_COLUMNS)
    if bars is None or len(bars) == 0:
        return empty
    required = ("begin", "open", "high", "low", "close", "volume")
    missing = [col for col in required if col not in bars.columns]
    if missing:
        raise ValueError(f"bars missing required columns {missing}")

    b = bars.copy()
    begin = pd.to_datetime(b["begin"], errors="coerce", utc=True)
    keep = (~begin.isna()).to_numpy()
    if not bool(keep.any()):
        return empty
    begin = begin[keep].dt.tz_convert(None)
    b = b.loc[keep]
    ns = begin.astype("datetime64[ns]").to_numpy(dtype="datetime64[ns]").view("int64")
    order = np.argsort(ns, kind="stable")
    ns = ns[order]
    o = pd.to_numeric(b["open"], errors="coerce").to_numpy(dtype=float)[order]
    h = pd.to_numeric(b["high"], errors="coerce").to_numpy(dtype=float)[order]
    l = pd.to_numeric(b["low"], errors="coerce").to_numpy(dtype=float)[order]
    c = pd.to_numeric(b["close"], errors="coerce").to_numpy(dtype=float)[order]
    v = pd.to_numeric(b["volume"], errors="coerce").to_numpy(dtype=float)[order]

    day_ns = (ns // _DAY_NS) * _DAY_NS
    unique_days = np.unique(day_ns)  # sorted, deterministic
    decide_off = _utc_hhmm_ns(cfg.decision_utc_time)
    min_bars = int(cfg.min_bars_for_features)
    records: list[dict[str, Any]] = []
    for d in unique_days:
        lo = int(np.searchsorted(ns, d, side="left"))
        hi = int(np.searchsorted(ns, d + decide_off, side="left"))
        if hi - lo < min_bars:
            continue
        feats = micro_features_from_window(
            o[lo:hi], h[lo:hi], l[lo:hi], c[lo:hi], v[lo:hi],
            ns[lo:hi] - d, cfg)
        rec: dict[str, Any] = {
            "day": pd.Timestamp(d, unit="ns").normalize(),
            "n_bars": int(hi - lo),
        }
        rec.update(feats)
        records.append(rec)
    if not records:
        return empty
    out = pd.DataFrame(records)
    return out[MICRO_DAY_COLUMNS].sort_values("day").reset_index(drop=True)


def _rolling_prev_mean(values: Sequence[float], w: int) -> np.ndarray:
    """Trailing observable-window mean, one position past the end included.

    ``out[k]`` for ``k`` in ``0..n`` = mean of the observable (finite) values in
    ``values[k-w:k]`` (the ``w`` rows ending just before ``k``), or NaN when
    fewer than ``w`` observables lie in that window (NaN entries are skipped).
    Length ``n + 1`` so an insertion index of ``n`` (a decision day after the
    frame's last day) still yields the last-w-days mean. Deterministic.
    """
    v = np.asarray(values, dtype=float)
    n = len(v)
    out = np.full(n + 1, np.nan, dtype=np.float64)
    if n == 0 or w <= 0:
        return out
    fin = np.isfinite(v)
    ccount = np.concatenate([[0], np.cumsum(fin)])
    csum = np.concatenate([[0.0], np.cumsum(np.where(fin, v, 0.0))])
    ks = np.arange(w, n + 1)
    cnt = ccount[ks] - ccount[ks - w]
    ok = cnt >= w
    if ok.any():
        sums = csum[ks] - csum[ks - w]
        out[ks[ok]] = sums[ok] / cnt[ok].astype(float)
    return out


def attach_micro_to_labels(
    labels: pd.DataFrame,
    day_frame: pd.DataFrame,
    cfg: MicrostructureV3Config | None = None,
) -> pd.DataFrame:
    """Align the M block to ``labels`` rows of one contract (no drops).

    For each decision day ``D``: raw M metrics are read **from day D's own 1m
    window** (bars with ``begin < 16:05 UTC`` of D) via the frame row at exactly
    ``D``; moving averages are computed over the contract's trading days with
    intraday data **strictly before D** (``_rolling_prev_mean``, min_periods =
    ``w``). A day with no/too-few bars is not in ``day_frame`` -> raw NaN +
    ``micro_na=True`` (the row is never dropped). Output schema
    :data:`M_V3_SCHEMA`; rows == len(labels).
    """
    cfg = cfg if cfg is not None else MicrostructureV3Config()
    if "day" not in labels.columns or "contract_id" not in labels.columns:
        raise ValueError("labels must have 'day' and 'contract_id' columns")
    missing = [col for col in MICRO_RAW_COLUMNS if col not in day_frame.columns]
    if len(day_frame) and missing:
        raise ValueError(f"day_frame missing column(s) {missing}")

    n = len(labels)
    day_v = (pd.to_datetime(labels["day"], errors="coerce").dt.normalize()
             .astype("datetime64[ns]").to_numpy())
    out = pd.DataFrame(index=np.arange(n))
    out["contract_id"] = labels["contract_id"].astype(str).to_numpy()
    out["day"] = day_v

    if len(day_frame) == 0:
        for col in MICRO_RAW_COLUMNS:
            out[col] = np.full(n, np.nan, dtype=np.float64)
            for w in MICRO_MA_WINDOWS:
                out[f"{col}_ma{w}"] = np.full(n, np.nan, dtype=np.float64)
        out["micro_na"] = np.ones(n, dtype=bool)
        return out[M_V3_SCHEMA].reset_index(drop=True)

    fdays = day_frame["day"].astype("datetime64[ns]").to_numpy()
    day_i = day_v.astype("int64")
    j = np.searchsorted(fdays.astype("int64"), day_i, side="left")
    in_frame = (j < len(fdays)) & (fdays[np.clip(j, 0, len(fdays) - 1)] == day_v)

    for col in MICRO_RAW_COLUMNS:
        vals = day_frame[col].to_numpy(dtype=float)
        raw = np.where(in_frame, vals[np.clip(j, 0, len(fdays) - 1)], np.nan)
        out[col] = raw
        for w in MICRO_MA_WINDOWS:
            prev = _rolling_prev_mean(vals, int(w))
            out[f"{col}_ma{w}"] = prev[j]
    out["micro_na"] = ~in_frame
    return out[M_V3_SCHEMA].reset_index(drop=True)


def micro_coverage_report(
    mtable: pd.DataFrame,
    family_of: Mapping[str, str],
) -> pd.DataFrame:
    """Per-family M-block coverage over the label rows.

    Coverage per family = share of that family's rows where ``micro_na == False``
    (the day-D 1m window had enough bars), i.e. the raw M features exist; a
    TOTAL row over all rows is appended. Columns:
    ``asset, n_rows, n_covered, coverage``.
    """
    if not isinstance(mtable, pd.DataFrame) or len(mtable) == 0:
        return pd.DataFrame(columns=["asset", "n_rows", "n_covered", "coverage"])
    rows = mtable.copy()
    rows["asset"] = rows["contract_id"].map(family_of).fillna("UNKNOWN")
    g = rows.groupby("asset", sort=True).agg(
        n_rows=("day", "size"),
        n_covered=("micro_na", lambda s: int((~s).sum())),
    ).reset_index()
    ok_cov = g["n_rows"] > 0
    g["coverage"] = np.where(ok_cov, g["n_covered"] / g["n_rows"], np.nan)
    total = pd.DataFrame([{
        "asset": "TOTAL", "n_rows": int(len(rows)),
        "n_covered": int((~rows["micro_na"]).sum()),
        "coverage": float((~rows["micro_na"]).mean()) if len(rows) else np.nan,
    }])
    return pd.concat([g, total], ignore_index=True)


# ---------------------------------------------------------------------------
# P3 (PLAN-20261202 section 3 B3/B4/B5): X (cross-section/regime), R (calendar),
# E (distance-to-barrier) blocks. Additive; frozen labels/artefacts untouched.
# ---------------------------------------------------------------------------

# --- X block (B3, cross-section & regimes) -------------------------------------
# Family-specific columns (one row per (family, completed day), day = as-of day
# ``t``; a decision at ``D`` uses the row with the largest ``t < D``).
X_FAMILY_COLUMNS: list[str] = [
    "ret_21_raw", "vol_21_raw", "vol_percentile_252", "beta_21",
    "ll_fam_lag_1", "ll_mkt_lag_1", "ll_fam_lag_5", "ll_mkt_lag_5",
    "rank_ret_21", "jack_ret_21",
]

# Day-level regime columns (identical across families for a given day).
X_REGIME_COLUMNS: list[str] = [
    "mkt_ret_21", "mkt_trend_60", "dispersion16", "fx_carry_spread",
    "eig1_21", "eig2_21",
]

# Macro columns with NO source in the project (not ingested, network forbidden).
# They are all-NaN + ``x_macro_na=True`` (P1-ready; the CLI documents them).
X_MACRO_COLUMNS: list[str] = [
    "x_key_rate", "x_key_rate_chg_3m", "x_ofz10y", "x_ofz_slope",
]

# Final label-aligned X table written by the CLI.
X_V3_SCHEMA: list[str] = (
    ["contract_id", "day"]
    + X_REGIME_COLUMNS
    + X_MACRO_COLUMNS
    + ["x_" + c for c in X_FAMILY_COLUMNS]
    + ["x_na", "x_macro_na"]
)

# Intermediate per-(family, day) X frame (not the final table).
X_FAMILY_FRAME_COLUMNS: list[str] = ["day", *X_FAMILY_COLUMNS]


# --- R block (B4, calendar) -----------------------------------------------------
# Final label-aligned R table written by the CLI. ``r_calendar_na`` is True while
# the curated macro/CBR calendar in the config is empty (P1-ready); the pure
# trading-calendar features below are always computed.
R_V3_SCHEMA: list[str] = [
    "contract_id", "day",
    "r_days_to_expiry", "r_days_to_expiry_trading", "r_is_roll_week",
    "r_is_month_end", "r_is_quarter_end", "r_days_to_month_end",
    "r_month", "r_index_div_season",
    "r_cbr_meeting_days_to", "r_cbr_meeting",
    "r_calendar_na",
]


# --- E block (B5, distance to barrier) ------------------------------------------
# Per PLAN-20261202 section 12 re-check: sigma_ref in per-day std units and the
# distances in units of expected move (sigma_ref*sqrt(H)), NOT constants k/sqrt(H).
# ``e_na`` = True when neither sigma estimate nor atr_pct is finite (rare).
E_V3_SCHEMA: list[str] = [
    "contract_id", "day",
    "e_sigma_ref_park", "e_sigma_ref_rv", "e_expected_park", "e_expected_rv",
    "e_tp_over_exp_park", "e_tp_over_exp_rv",
    "e_sl_over_exp_park", "e_sl_over_exp_rv",
    "e_edge_room_R", "e_cost_share", "e_c_R",
    "e_na",
]


class XSectionV3Config(BaseModel):
    """X block (B3, cross-section/regime) config (``configs/xsection_v3.yaml``).

    Defaults mirror the committed config so a bare instance is a valid test
    config. Windows are in completed trading days of the family (as-of day
    included, exactly like the C block's carry_z_252).
    """

    feature_set: str = "F3"
    version: str = "X/v1"
    block: str = "X"
    ret_window: int = Field(default=21, ge=2)        # vol/beta/leadlag/rank window
    trend_window: int = Field(default=60, ge=2)      # market 60-day trend
    vol_percentile_window: int = Field(default=252, ge=2)
    eig_window: int = Field(default=21, ge=2)        # correlation-matrix window
    min_obs_in_window: int = Field(default=10, ge=2)
    min_families_for_regime: int = Field(default=2, ge=2)
    # input paths (used by scripts/features_v3.py only)
    labels_dir: str = ""
    daily_dirs: list[str] = Field(default_factory=list)
    out_root: str = "data/processed/features_v3"
    reports_root: str = "reports"

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "XSectionV3Config":
        import yaml
        cfg_path = Path(path) if path is not None else DEFAULT_XSECTION_V3_YAML
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "xsection_v3" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'xsection_v3' key")
        return cls.model_validate(raw["xsection_v3"])


class CalendarV3Config(BaseModel):
    """R block (B4, calendar) config (``configs/calendar_v3.yaml``).

    ``cbr_meeting_dates`` is the *public* CBR key-rate meeting calendar frozen as
    of P3 (P1-ready: not ingested from the network; empty now -> the two CBR
    columns are NaN + ``r_calendar_na=True``). ``index_div_season_months`` /
    ``index_div_families`` define the index/single-stock dividend season flag.
    """

    feature_set: str = "F3"
    version: str = "R/v1"
    block: str = "R"
    roll_days_before_expiry: int = Field(default=5, ge=0)  # == universe_v2.roll
    index_div_season_months: list[int] = Field(
        default_factory=lambda: [4, 5, 6, 7])
    index_div_families: list[str] = Field(
        default_factory=lambda: ["RI", "SR", "GZ", "AF", "LK"])
    cbr_meeting_dates: list[str] = Field(default_factory=list)  # ISO yyyy-mm-dd
    labels_dir: str = ""
    daily_dirs: list[str] = Field(default_factory=list)
    out_root: str = "data/processed/features_v3"
    reports_root: str = "reports"

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "CalendarV3Config":
        import yaml
        cfg_path = Path(path) if path is not None else DEFAULT_CALENDAR_V3_YAML
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "calendar_v3" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'calendar_v3' key")
        return cls.model_validate(raw["calendar_v3"])


class TargetDistanceV3Config(BaseModel):
    """E block (B5, distance-to-barrier) config (``configs/target_distance_v3.yaml``).

    ``k_sl``/``k_tp``/``h`` are read from each frozen label row (1.5/3.0/7, ADR-0015);
    this config only tunes the sigma windows and the cost inputs used by the CLI.
    """

    feature_set: str = "F3"
    version: str = "E/v1"
    block: str = "E"
    parkinson_window: int = Field(default=21, ge=2)
    daily_turnover_rub: float = Field(default=5_000_000.0, ge=0.0)  # tier-1 (E1)
    labels_dir: str = ""
    daily_dirs: list[str] = Field(default_factory=list)
    micro_parquet: str = "data/processed/features_v3/M/v1/micro.parquet"
    families_config: str = "configs/contract_families.yaml"
    out_root: str = "data/processed/features_v3"
    reports_root: str = "reports"

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "TargetDistanceV3Config":
        import yaml
        cfg_path = Path(path) if path is not None else DEFAULT_TARGET_DISTANCE_V3_YAML
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "target_distance_v3" not in raw:
            raise ValueError(
                f"{cfg_path}: expected a top-level 'target_distance_v3' key")
        return cls.model_validate(raw["target_distance_v3"])


# ---------------------------------------------------------------------------
# X block (B3) -- pure core
# ---------------------------------------------------------------------------


def family_log_returns(ff: pd.DataFrame) -> pd.Series:
    """Daily log returns of ``F_front`` of a carry frame, day-indexed (PIT).

    ``ret[t] = ln(F_front_t / F_front_{t-1})``; the first finite return of the
    frame is at its second row. Non-finite F_front -> NaN (never dropped).
    """
    if ff is None or len(ff) == 0 or "day" not in ff.columns \
            or "F_front" not in ff.columns:
        return pd.Series(dtype=np.float64)
    df = ff.sort_values("day").reset_index(drop=True)
    f = pd.to_numeric(df["F_front"], errors="coerce").to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log(f / np.concatenate([[np.nan], f[:-1]]))
    return pd.Series(r, index=pd.DatetimeIndex(df["day"]).normalize(), dtype=float)


def _roll_sum(series: pd.Series, w: int) -> pd.Series:
    """Trailing ``w``-day sum (min_periods == w, NaN otherwise), pandas C core."""
    return series.rolling(int(w), min_periods=int(w)).sum()


def _roll_std(series: pd.Series, w: int, min_periods: int) -> pd.Series:
    return series.rolling(int(w), min_periods=int(min_periods)).std(ddof=1)


def _roll_corr(s1: pd.Series, s2: pd.Series, w: int,
               min_periods: int) -> pd.Series:
    return s1.rolling(int(w), min_periods=int(min_periods)).corr(
        s2.reindex(s1.index))


def _roll_cov(s1: pd.Series, s2: pd.Series, w: int,
              min_periods: int) -> pd.Series:
    return s1.rolling(int(w), min_periods=int(min_periods)).cov(
        s2.reindex(s1.index))


def family_vol_percentile(vol21: pd.Series, window: int,
                          min_periods: int) -> pd.Series:
    """Percentile rank (0..1) of vol21[t] within its trailing-``window`` values.

    ``pct[t] = (# finite values in [t-window+1, t] that are <= vol21[t]) / n``;
    NaN when fewer than ``min_periods`` finite values in the window. Pure,
    deterministic (permutation-free).
    """
    v = vol21.to_numpy(dtype=float, na_value=np.nan)
    n = len(v)
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - int(window) + 1)
        win = v[lo:i + 1]
        fin = win[np.isfinite(win)]
        if len(fin) >= int(min_periods) and np.isfinite(v[i]):
            out[i] = float(np.mean(fin <= v[i]))
    return pd.Series(out, index=vol21.index, dtype=float)


def wide_family_frame(
    frames: Mapping[str, pd.DataFrame],
    cfg: XSectionV3Config | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Wide per-day family return/volatility matrices for the X block.

    Returns ``(ret1, ret21, roll, vol21)`` -- day-indexed ``(n_days x n_families)``
    DataFrames (NaN where a family has no value that day). ``ret1`` = daily log
    returns of ``F_front``; ``ret21`` = trailing 21-day sum; ``roll`` = the C
    block's ``roll_yield_ann``; ``vol21`` = trailing 21-day std (min_periods =
    ``min_obs_in_window``). Families without a non-empty frame are skipped; the
    day index is the sorted union of all family days (deterministic).
    """
    cfg = cfg if cfg is not None else XSectionV3Config()
    ret1s: list[pd.Series] = []
    roll_s: list[pd.Series] = []
    for asset, ff in (frames or {}).items():
        if ff is None or len(ff) == 0:
            continue
        r1 = family_log_returns(ff)
        if not len(r1):
            continue
        r1 = r1[~r1.index.duplicated(keep="first")]
        r1 = r1[~pd.isna(r1)]
        if not len(r1):
            continue
        ret1s.append(r1.rename(str(asset)))
        roll = pd.Series(
            pd.to_numeric(ff["roll_yield_ann"], errors="coerce").to_numpy(float),
            index=pd.DatetimeIndex(ff["day"]).normalize())
        roll = roll[~roll.index.duplicated(keep="first")]
        roll_s.append(roll.rename(str(asset)))
    if not ret1s:
        empty = pd.DataFrame()
        return empty, empty, empty, empty
    wide1 = pd.concat(ret1s, axis=1).sort_index()
    w = int(cfg.ret_window)
    mp = int(cfg.min_obs_in_window)
    wide21 = wide1.rolling(int(w), min_periods=int(w)).sum()
    wide_vol = wide1.rolling(int(w), min_periods=mp).std(ddof=1)
    wide_roll = pd.concat(roll_s, axis=1).sort_index()
    # wide1 drops the leading NaN log-return day, so wide_roll must be aligned
    # to the same day index (day_regime_frame/family_x_frame rely on identical
    # lengths of wide1/wide_roll).
    wide_roll = wide_roll.reindex(wide1.index)
    return wide1, wide21, wide_roll, wide_vol


def day_regime_frame(
    wide1: pd.DataFrame,
    wide21: pd.DataFrame,
    wide_roll: pd.DataFrame,
    cfg: XSectionV3Config | None = None,
) -> pd.DataFrame:
    """Day-level X regime features, one row per day ``t`` (data <= ``t``).

    Columns = ``X_REGIME_COLUMNS`` (day-indexed). All statistics use only the
    completed days up to and including ``t``; a decision at ``D`` reads the row
    at the last ``t < D`` (PIT). Deterministic (no RNG).
    """
    cfg = cfg if cfg is not None else XSectionV3Config()
    if len(wide1) == 0:
        return pd.DataFrame(columns=X_REGIME_COLUMNS)
    idx = wide1.index
    arr21 = wide21.to_numpy(dtype=float)
    arr1 = wide1.to_numpy(dtype=float)
    fams = list(wide1.columns)

    mkt1 = wide1.mean(axis=1, skipna=True)
    mkt21 = _roll_sum(mkt1, cfg.ret_window)
    mkt60 = _roll_sum(mkt1, cfg.trend_window)
    mkt21 = mkt21.reindex(idx)
    mkt60 = mkt60.reindex(idx)

    # cross-sectional rank (method='average', >= min_families) of ret21
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(arr21)
        cnt = valid.sum(axis=1).astype(float)
        rank = np.apply_along_axis(
            lambda a: pd.Series(a).rank(method="average").to_numpy(float),
            axis=1, arr=arr21)
        rank = np.where(valid, rank, np.nan)
        enough = cnt >= cfg.min_families_for_regime
        norm = np.where(cnt > 1, cnt - 1.0, np.nan)
        rank_norm = np.where(valid & enough[:, None],
                             (rank - 1.0) / norm[:, None], np.nan)
        dispersion = np.where(enough, np.nanstd(rank_norm, axis=1), np.nan)

    # fx_carry_spread = carry(Si) - carry(CR) (both from C block roll yield)
    fx = np.full(len(idx), np.nan, dtype=float)
    if "Si" in wide_roll.columns and "CR" in wide_roll.columns:
        si = wide_roll["Si"].to_numpy(dtype=float)
        cr = wide_roll["CR"].to_numpy(dtype=float)
        both = np.isfinite(si) & np.isfinite(cr)
        fx[both] = si[both] - cr[both]

    # eigenvalues of the rolling 21-day cross-family correlation matrix
    n_days = len(idx)
    ew = int(cfg.eig_window)
    mp = int(cfg.min_obs_in_window)
    mf = int(cfg.min_families_for_regime)
    eig1 = np.full(n_days, np.nan, dtype=float)
    eig2 = np.full(n_days, np.nan, dtype=float)
    for i in range(n_days):
        lo = max(0, i - ew + 1)
        blk = arr1[lo:i + 1]  # (w, n_fam)
        with np.errstate(invalid="ignore"):
            fin = np.isfinite(blk)
            usable = (fin.sum(axis=0) >= mp)
            cols = np.flatnonzero(usable)
        k = len(cols)
        if k < mf:
            continue
        sub = pd.DataFrame(blk[:, cols])
        corr = sub.corr().to_numpy(dtype=float)
        if not np.all(np.isfinite(corr)):
            continue
        ev = np.linalg.eigvalsh(corr)
        ev = np.sort(ev)[::-1][:2]
        if ev.size >= 2:
            eig1[i] = float(ev[0] / k)
            eig2[i] = float(ev[1] / k)
        elif ev.size == 1:
            eig1[i] = float(ev[0] / k)

    out = pd.DataFrame(index=idx)
    out.index.name = None
    out["mkt_ret_21"] = mkt21.to_numpy(dtype=float)
    out["mkt_trend_60"] = mkt60.to_numpy(dtype=float)
    out["dispersion16"] = dispersion
    out["fx_carry_spread"] = fx
    out["eig1_21"] = eig1
    out["eig2_21"] = eig2
    return out[X_REGIME_COLUMNS]


def family_x_frame(
    ff: pd.DataFrame,
    asset: str,
    mkt1: pd.Series,
    wide21: pd.DataFrame,
    cfg: XSectionV3Config | None = None,
) -> pd.DataFrame:
    """Per-family X features, one row per completed day ``t`` (data <= ``t``).

    ``ff`` : the family's carry frame; ``asset`` : the family name (column key in
    ``wide21``); ``mkt1`` : day-indexed market log-return series; ``wide21`` :
    day x family 21-day-return matrix (for the cross-sectional rank/jackknife).
    Columns: :data:`X_FAMILY_FRAME_COLUMNS`. Rank/jack stay NaN when the family
    has no value that day or fewer than ``min_families_for_regime`` families are
    valid; other columns are NaN until enough history (``min_obs_in_window``).
    """
    cfg = cfg if cfg is not None else XSectionV3Config()
    if ff is None or len(ff) == 0:
        return pd.DataFrame(columns=X_FAMILY_FRAME_COLUMNS)
    w = int(cfg.ret_window)
    mp = int(cfg.min_obs_in_window)
    r1 = family_log_returns(ff)
    if not len(r1):
        return pd.DataFrame(columns=X_FAMILY_FRAME_COLUMNS)
    days = pd.DatetimeIndex(r1.index).normalize()
    mkt = mkt1.reindex(days)

    vol21 = _roll_std(r1, w, mp)
    vol_pct = family_vol_percentile(vol21, cfg.vol_percentile_window, mp)
    mkt_std = _roll_std(mkt, w, mp)
    beta = np.full(len(days), np.nan, dtype=float)
    mkt_var = mkt_std.to_numpy(dtype=float) ** 2
    cov = _roll_cov(r1, mkt, w, mp).to_numpy(dtype=float)
    okb = np.isfinite(cov) & np.isfinite(mkt_var) & (mkt_var > 0)
    beta[okb] = cov[okb] / mkt_var[okb]
    ll_fam1 = _roll_corr(r1.shift(1), mkt, w, mp).to_numpy(dtype=float)
    ll_mkt1 = _roll_corr(r1, mkt.shift(1), w, mp).to_numpy(dtype=float)
    ll_fam5 = _roll_corr(r1.shift(5), mkt, w, mp).to_numpy(dtype=float)
    ll_mkt5 = _roll_corr(r1, mkt.shift(5), w, mp).to_numpy(dtype=float)

    # cross-sectional rank / jackknife of the family's 21-day return within day
    rank_v = np.full(len(days), np.nan, dtype=float)
    jack_v = np.full(len(days), np.nan, dtype=float)
    if len(wide21) and asset in wide21.columns:
        day_i = pd.DatetimeIndex(wide21.index).normalize().to_numpy(
            dtype="datetime64[ns]")
        wide_arr = wide21.to_numpy(dtype=float)
        cols = list(wide21.columns)
        my_col = int(cols.index(asset))
        pos = np.searchsorted(day_i, days.to_numpy(dtype="datetime64[ns]"),
                              side="left")
        hit = (pos < len(day_i)) & (
            day_i[np.clip(pos, 0, len(day_i) - 1)]
            == days.to_numpy(dtype="datetime64[ns]"))
        for k in range(len(days)):
            if not hit[k]:
                continue
            p = int(pos[k])
            row = wide_arr[p]
            self_val = row[my_col]
            if not np.isfinite(self_val):
                continue
            nv = int(np.isfinite(row).sum())
            if nv < int(cfg.min_families_for_regime):
                continue
            rank_series = pd.Series(row).rank(method="average").to_numpy(float)
            rank_v[k] = (rank_series[my_col] - 1.0) / (nv - 1.0)
            with np.errstate(invalid="ignore"):
                sum_others = float(np.nansum(
                    np.where(np.arange(len(row)) == my_col, np.nan, row)))
            if nv - 1 > 0:
                jack_v[k] = self_val - sum_others / (nv - 1)

    out = pd.DataFrame(index=np.arange(len(days)))
    out["day"] = days
    out["ret_21_raw"] = _roll_sum(r1, w).to_numpy(dtype=float)
    out["vol_21_raw"] = vol21.to_numpy(dtype=float)
    out["vol_percentile_252"] = vol_pct.to_numpy(dtype=float)
    out["beta_21"] = beta
    out["ll_fam_lag_1"] = ll_fam1
    out["ll_mkt_lag_1"] = ll_mkt1
    out["ll_fam_lag_5"] = ll_fam5
    out["ll_mkt_lag_5"] = ll_mkt5
    out["rank_ret_21"] = rank_v
    out["jack_ret_21"] = jack_v
    return out[X_FAMILY_FRAME_COLUMNS]


def _asof_array(values: np.ndarray, days_idx: np.ndarray,
                query_days: np.ndarray, fill: float = np.nan,
                fill_int: int | None = None) -> np.ndarray:
    """As-of lookup: value at the largest index < each query day.

    ``values`` / ``days_idx`` : sorted (day, value) pair of the frame;
    ``query_days`` : decision days (datetime64[ns]). Returns float64 (or int64
    when ``fill_int`` is given and all values are int-like).
    """
    pos = np.searchsorted(days_idx, query_days, side="left") - 1
    ok = pos >= 0
    if fill_int is not None:
        out = np.full(len(query_days), fill_int, dtype=np.int64)
        if ok.any():
            out[ok] = values[np.clip(pos[ok], 0, len(values) - 1)]
        return out
    out = np.full(len(query_days), np.nan, dtype=np.float64)
    if ok.any():
        out[ok] = values[np.clip(pos[ok], 0, len(values) - 1)]
    return out


def attach_x_to_labels(
    labels: pd.DataFrame,
    asset: str,
    fam_frame: pd.DataFrame,
    regime_frame: pd.DataFrame,
    cfg: XSectionV3Config | None = None,
) -> pd.DataFrame:
    """Align the X block to ``labels`` rows of one contract (no drops).

    For each decision day ``D`` the as-of rows (largest day < D) of the family
    frame and the regime frame are used; macro columns are all-NaN +
    ``x_macro_na=True`` (no source, P1-ready). Output schema :data:`X_V3_SCHEMA`;
    rows == len(labels).
    """
    cfg = cfg if cfg is not None else XSectionV3Config()
    if "day" not in labels.columns or "contract_id" not in labels.columns:
        raise ValueError("labels must have 'day' and 'contract_id' columns")
    n = len(labels)
    day_v = (pd.to_datetime(labels["day"], errors="coerce").dt.normalize()
             .astype("datetime64[ns]").to_numpy())
    q = day_v.astype("datetime64[ns]")
    out = pd.DataFrame(index=np.arange(n))
    out["contract_id"] = labels["contract_id"].astype(str).to_numpy()
    out["day"] = day_v

    if regime_frame is None or len(regime_frame) == 0:
        rd = np.array([], dtype="datetime64[ns]")
    else:
        rd = regime_frame.index.to_numpy(dtype="datetime64[ns]")
    for col in X_REGIME_COLUMNS:
        if len(rd) == 0 or col not in regime_frame.columns:
            out[col] = np.full(n, np.nan, dtype=np.float64)
        else:
            out[col] = _asof_array(
                regime_frame[col].to_numpy(dtype=float, na_value=np.nan), rd, q)
    for col in X_MACRO_COLUMNS:
        out[col] = np.full(n, np.nan, dtype=np.float64)
    out["x_macro_na"] = np.ones(n, dtype=bool)

    if fam_frame is None or len(fam_frame) == 0:
        fd = np.array([], dtype="datetime64[ns]")
        for col in X_FAMILY_COLUMNS:
            out["x_" + col] = np.full(n, np.nan, dtype=np.float64)
        out["x_na"] = np.ones(n, dtype=bool)
        return out[X_V3_SCHEMA].reset_index(drop=True)
    fd = fam_frame["day"].to_numpy(dtype="datetime64[ns]")
    for col in X_FAMILY_COLUMNS:
        out["x_" + col] = _asof_array(
            pd.to_numeric(fam_frame[col], errors="coerce").to_numpy(dtype=float,
                                                                    na_value=np.nan),
            fd, q)
    fam_vals = np.stack([out["x_" + c].to_numpy(dtype=float)
                         for c in X_FAMILY_COLUMNS], axis=1)
    fam_ok = np.isfinite(fam_vals).any(axis=1)
    out["x_na"] = ~fam_ok
    return out[X_V3_SCHEMA].reset_index(drop=True)


def x_coverage_report(
    xtable: pd.DataFrame,
    family_of: Mapping[str, str],
) -> pd.DataFrame:
    """Per-family X-block coverage over the label rows.

    ``n_covered`` = rows of the family with at least one finite core X feature
    (``x_na == False``); a TOTAL row is appended. Columns: ``asset, n_rows,
    n_covered, coverage``.
    """
    if not isinstance(xtable, pd.DataFrame) or len(xtable) == 0:
        return pd.DataFrame(columns=["asset", "n_rows", "n_covered", "coverage"])
    rows = xtable.copy()
    rows["asset"] = rows["contract_id"].map(family_of).fillna("UNKNOWN")
    g = rows.groupby("asset", sort=True).agg(
        n_rows=("day", "size"),
        n_covered=("x_na", lambda s: int((~s).sum())),
    ).reset_index()
    ok_cov = g["n_rows"] > 0
    g["coverage"] = np.where(ok_cov, g["n_covered"] / g["n_rows"], np.nan)
    total = pd.DataFrame([{
        "asset": "TOTAL", "n_rows": int(len(rows)),
        "n_covered": int((~rows["x_na"]).sum()),
        "coverage": float((~rows["x_na"]).mean()) if len(rows) else np.nan,
    }])
    return pd.concat([g, total], ignore_index=True)


# ---------------------------------------------------------------------------
# R block (B4) -- pure core
# ---------------------------------------------------------------------------


def trading_days_calendar(daily_lake: Mapping[str, pd.DataFrame]) -> np.ndarray:
    """Sorted array of every contract's TRADEDATE (union, datetime64[ns])."""
    days: list[np.ndarray] = []
    for sid, df in (daily_lake or {}).items():
        if df is None or len(df) == 0:
            continue
        d = pd.to_datetime(df["TRADEDATE"], errors="coerce").dropna()
        if len(d):
            days.append(d.to_numpy(dtype="datetime64[ns]").astype("datetime64[D]"))
    if not days:
        return np.array([], dtype="datetime64[D]")
    return np.unique(np.concatenate(days))


def contract_expiry_day(contract_daily: pd.DataFrame) -> pd.Timestamp | None:
    """Contract expiry = its last observed completed TRADEDATE (front_v2 fallback).

    Uses the raw contract frame; a calendar property known in advance (PIT-safe).
    """
    if contract_daily is None or len(contract_daily) == 0 \
            or "TRADEDATE" not in contract_daily.columns:
        return None
    d = pd.to_datetime(contract_daily["TRADEDATE"], errors="coerce").dropna()
    if not len(d):
        return None
    return pd.Timestamp(d.max()).normalize()


def _month_end_ord(day_ts: pd.Timestamp, cal: np.ndarray) -> pd.Timestamp | None:
    """Last trading day of ``day_ts``'s month (from ``cal``), or None."""
    cal_ts = pd.DatetimeIndex(cal)
    same = cal_ts[(cal_ts.year == day_ts.year) & (cal_ts.month == day_ts.month)]
    if not len(same):
        return None
    return pd.Timestamp(same.max()).normalize()


def attach_r_to_labels(
    labels: pd.DataFrame,
    daily_lake: Mapping[str, pd.DataFrame],
    trading_calendar: np.ndarray,
    family_of: Mapping[str, str],
    cfg: CalendarV3Config | None = None,
) -> pd.DataFrame:
    """Align the R (calendar) block to ``labels`` rows (no drops).

    Uses only calendar facts known in advance: the label contract's own expiry
    (last TRADEDATE in the lake), month/quarter ends and the fixed public
    macro/CBR calendar from the config (empty -> CBR columns NaN +
    ``r_calendar_na=True``). Output schema :data:`R_V3_SCHEMA`.
    """
    cfg = cfg if cfg is not None else CalendarV3Config()
    if "day" not in labels.columns or "contract_id" not in labels.columns:
        raise ValueError("labels must have 'day' and 'contract_id' columns")
    n = len(labels)
    days = pd.to_datetime(labels["day"], errors="coerce").dt.normalize()
    day_v = days.astype("datetime64[ns]").to_numpy()
    cids = labels["contract_id"].astype(str).to_numpy()
    cal = np.asarray(trading_calendar, dtype="datetime64[D]")
    cal_ts = pd.DatetimeIndex(cal) if len(cal) else pd.DatetimeIndex([])
    has_cal = len(cal_ts) > 0

    cbr = sorted({pd.Timestamp(d).normalize() for d in cfg.cbr_meeting_dates})
    has_cbr = len(cbr) > 0
    cbr_arr = np.array(sorted(x.value for x in cbr), dtype=np.int64) \
        if has_cbr else np.array([], dtype=np.int64)

    expiry_of: dict[str, pd.Timestamp | None] = {}
    for cid in np.unique(cids):
        expiry_of[cid] = contract_expiry_day(daily_lake.get(cid))

    dte_cal = np.full(n, np.nan, dtype=np.float64)
    dte_trade = np.full(n, np.nan, dtype=np.float64)
    is_roll = np.zeros(n, dtype=bool)
    is_me = np.zeros(n, dtype=bool)
    is_qe = np.zeros(n, dtype=bool)
    dte_me = np.full(n, np.nan, dtype=np.float64)
    div_season = np.zeros(n, dtype=bool)
    months = np.array([ts.month for ts in pd.DatetimeIndex(day_v)], dtype=np.int64)
    div_fams = set(cfg.index_div_families)
    div_season_months = set(int(m) for m in cfg.index_div_season_months)

    for i in range(n):
        _cid = cids[i]
        d = pd.Timestamp(day_v[i]).normalize()
        exp = expiry_of.get(_cid)
        if exp is not None:
            dte_cal[i] = float((exp - d).days)
            if has_cal and exp >= d:
                lo = int(np.searchsorted(cal, np.datetime64(d, "D"), side="right"))
                hi = int(np.searchsorted(cal, np.datetime64(exp, "D"), side="right"))
                dte_trade[i] = float(max(0, hi - lo))
                is_roll[i] = bool(
                    0 <= dte_trade[i] <= cfg.roll_days_before_expiry)
        if has_cal:
            me = _month_end_ord(d, cal)
            if me is not None:
                is_me[i] = bool(me == d)
                if me >= d:
                    lo = int(np.searchsorted(cal, np.datetime64(d, "D"), side="right"))
                    hi = int(np.searchsorted(cal, np.datetime64(me, "D"), side="right"))
                    dte_me[i] = float(max(0, hi - lo))
            qm = ((d.month - 1) // 3) * 3 + 3
            qcal = cal_ts[(cal_ts.year == d.year) & (cal_ts.month == qm)]
            if len(qcal):
                is_qe[i] = bool(pd.Timestamp(qcal.max()).normalize() == d)
        fam = family_of.get(_cid, "?")
        if fam in div_fams and months[i] in div_season_months:
            div_season[i] = True

    out = pd.DataFrame(index=np.arange(n))
    out["contract_id"] = cids
    out["day"] = day_v
    out["r_days_to_expiry"] = dte_cal
    out["r_days_to_expiry_trading"] = dte_trade
    out["r_is_roll_week"] = is_roll
    out["r_is_month_end"] = is_me
    out["r_is_quarter_end"] = is_qe
    out["r_days_to_month_end"] = dte_me
    out["r_month"] = months
    out["r_index_div_season"] = div_season

    # CBR meetings from the fixed public calendar (config); empty -> NaN + flag
    days_ns = pd.DatetimeIndex(day_v).asi8.copy()
    cbr_days_to = np.full(n, np.nan, dtype=np.float64)
    cbr_meet = np.zeros(n, dtype=bool)
    if has_cbr:
        nxt = np.searchsorted(cbr_arr, days_ns + 1, side="left")
        nxt_ok = nxt < len(cbr_arr)
        cbr_meet = np.isin(days_ns, cbr_arr)
        cbr_days_to = np.where(
            nxt_ok, (cbr_arr[np.clip(nxt, 0, len(cbr_arr) - 1)] - days_ns)
            / np.int64(86_400_000_000_000), np.nan)
    out["r_cbr_meeting_days_to"] = cbr_days_to
    out["r_cbr_meeting"] = cbr_meet
    out["r_calendar_na"] = np.ones(n, dtype=bool) if not has_cbr else \
        np.zeros(n, dtype=bool)
    return out[R_V3_SCHEMA].reset_index(drop=True)


def r_coverage_report(
    rtable: pd.DataFrame,
    family_of: Mapping[str, str],
) -> pd.DataFrame:
    """Per-family R-block coverage over the label rows.

    ``n_covered`` = rows with a finite ``r_days_to_expiry`` (the pure calendar
    features); CBR/macro columns may be NaN for all rows while ``r_calendar_na``
    is True (P1-ready) -- reported separately, not as coverage failure.
    """
    if not isinstance(rtable, pd.DataFrame) or len(rtable) == 0:
        return pd.DataFrame(columns=["asset", "n_rows", "n_covered", "coverage"])
    rows = rtable.copy()
    rows["asset"] = rows["contract_id"].map(family_of).fillna("UNKNOWN")
    covered = pd.to_numeric(rows["r_days_to_expiry"], errors="coerce").notna()
    g = rows.groupby("asset", sort=True).agg(
        n_rows=("day", "size"),
        n_covered=("day", lambda s: int(covered.loc[s.index].sum())),
    ).reset_index()
    ok_cov = g["n_rows"] > 0
    g["coverage"] = np.where(ok_cov, g["n_covered"] / g["n_rows"], np.nan)
    total = pd.DataFrame([{
        "asset": "TOTAL", "n_rows": int(len(rows)),
        "n_covered": int(covered.sum()),
        "coverage": float(covered.mean()) if len(rows) else np.nan,
    }])
    return pd.concat([g, total], ignore_index=True)


# ---------------------------------------------------------------------------
# E block (B5) -- pure core
# ---------------------------------------------------------------------------


def parkinson_sigma(
    contract_daily: pd.DataFrame,
    asof_day: pd.Timestamp | None,
    window: int,
    min_periods: int | None = None,
) -> float:
    """Parkinson daily volatility of a contract over trailing-``window`` days.

    ``sigma = sqrt( (1/(4 ln 2)) * mean(ln(H/L)^2) )`` over the last ``window``
    completed days with ``TRADEDATE < asof_day`` (PIT: strictly before the
    decision); NaN when fewer than ``min_periods`` (default ``window``)
    valid (H>L>0, finite) rows are available.
    """
    window = int(window)
    mp = int(min_periods) if min_periods is not None else window
    if contract_daily is None or len(contract_daily) == 0:
        return float("nan")
    df = contract_daily.copy()
    df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"], errors="coerce").dt.normalize()
    if asof_day is not None:
        # Compare as datetimes (unit-agnostic): pandas 2.x stores datetime64[us]
        # on Windows, so an int64 cast would silently compare µs vs ns and never
        # filter. The mask must be strictly ``TRADEDATE < asof_day`` (PIT).
        mask = df["TRADEDATE"] < pd.Timestamp(asof_day).normalize()
        df = df[mask]
    if len(df) == 0 or not {"HIGH", "LOW"}.issubset(df.columns):
        return float("nan")
    h = pd.to_numeric(df["HIGH"], errors="coerce").to_numpy(dtype=float)
    l = pd.to_numeric(df["LOW"], errors="coerce").to_numpy(dtype=float)
    take = df.tail(min(window, len(df)))
    h = h[-len(take):]
    l = l[-len(take):]
    with np.errstate(divide="ignore", invalid="ignore"):
        hl = np.log(h / l)
    ok = np.isfinite(hl) & (h > 0) & (l > 0)
    if ok.sum() < mp:
        return float("nan")
    return float(np.sqrt(np.mean(hl[ok] ** 2) / (4.0 * math.log(2.0))))


def cost_c_R(
    cost_model: Any,
    mpp: float,
    buy_sell_fee: float,
    go_ratio: float,
    entry: float,
    sl: float,
    daily_turnover: float,
) -> float:
    """Per-trade full cost fraction ``c_R`` (ADR-0010/0018, base = ГО).

    Uses the canonical :class:`CostModel.breakdown` with ``contracts=1`` and
    ``commission_basis`` from ``configs/costs.yaml`` (margin): the broker fee is
    charged from the initial margin ``entry*mpp*go_ratio``; entry/exit slippage
    is notional-based. Returns ``bd.c_R`` (cash + slippage) or NaN when any
    required input is missing.
    """
    if not all(np.isfinite(x) for x in (mpp, buy_sell_fee, go_ratio, entry, sl)) \
            or entry <= 0 or mpp <= 0:
        return float("nan")
    notional = entry * mpp
    sl_dist = abs(entry - sl) * mpp
    if not (sl_dist > 0):
        return float("nan")
    bd = cost_model.breakdown(
        notional=notional, daily_turnover=float(daily_turnover),
        buy_sell_fee=float(buy_sell_fee), sl_distance_rub=sl_dist, contracts=1,
        additional_list=False, margin_per_contract=notional * go_ratio)
    return float(bd.c_R)


def attach_e_to_labels(
    labels: pd.DataFrame,
    daily_lake: Mapping[str, pd.DataFrame],
    micro_rv_ma: Mapping[tuple[str, pd.Timestamp], float],
    family_params: Mapping[str, tuple[float, float, float]],
    family_of: Mapping[str, str],
    cost_model: Any,
    cfg: TargetDistanceV3Config | None = None,
) -> pd.DataFrame:
    """Align the E block to ``labels`` rows (no drops).

    Per row: ``sigma_ref`` = Parkinson(daily, ``parkinson_window``) [:math:`<= D-1`]
    or ``sqrt(rv_1m_ma21)`` (the M-block's 21-day mean of prior-day RV, <= D-1);
    ``expected = sigma_ref * sqrt(h)``; distances in units of ``expected``;
    ``edge_room_R = (k_tp/k_sl) - 1 - c_R``; ``cost_share = c_R / (k_tp/k_sl)``.
    ``c_R`` from :func:`cost_c_R`. Output schema :data:`E_V3_SCHEMA`.
    """
    cfg = cfg if cfg is not None else TargetDistanceV3Config()
    if "day" not in labels.columns or "contract_id" not in labels.columns:
        raise ValueError("labels must have 'day' and 'contract_id' columns")
    n = len(labels)
    day_v = (pd.to_datetime(labels["day"], errors="coerce").dt.normalize())
    days_arr = day_v.astype("datetime64[ns]").to_numpy()
    cids = labels["contract_id"].astype(str).to_numpy()
    entry = pd.to_numeric(labels["entry"], errors="coerce").to_numpy(dtype=float)
    sl = pd.to_numeric(labels["sl"], errors="coerce").to_numpy(dtype=float)
    atr_pct = pd.to_numeric(labels["atr_pct"], errors="coerce").to_numpy(dtype=float)
    k_sl = pd.to_numeric(labels["k_sl"], errors="coerce").to_numpy(dtype=float)
    k_tp = pd.to_numeric(labels["k_tp"], errors="coerce").to_numpy(dtype=float)
    h = pd.to_numeric(labels["h"], errors="coerce").to_numpy(dtype=float)

    sig_park = np.full(n, np.nan, dtype=float)
    sig_rv = np.full(n, np.nan, dtype=float)
    c_r = np.full(n, np.nan, dtype=float)
    for i in range(n):
        dd = pd.Timestamp(days_arr[i]).normalize()
        daily = daily_lake.get(cids[i])
        sig_park[i] = parkinson_sigma(daily, dd, cfg.parkinson_window)
        key = (cids[i], dd)
        rv = micro_rv_ma.get(key, float("nan"))
        if np.isfinite(rv) and rv >= 0:
            sig_rv[i] = float(np.sqrt(rv))
        fam = family_of.get(cids[i])
        if fam is not None and fam in family_params:
            mpp, fee, go = family_params[fam]
            c_r[i] = cost_c_R(cost_model, mpp, fee, go, entry[i], sl[i],
                              cfg.daily_turnover_rub)

    out = pd.DataFrame(index=np.arange(n))
    out["contract_id"] = cids
    out["day"] = days_arr
    out["e_sigma_ref_park"] = sig_park
    out["e_sigma_ref_rv"] = sig_rv
    for prefix, sig_arr in (("park", sig_park), ("rv", sig_rv)):
        expected = np.where(np.isfinite(sig_arr) & np.isfinite(h) & (h > 0),
                            sig_arr * np.sqrt(h), np.nan)
        out[f"e_expected_{prefix}"] = expected
        with np.errstate(divide="ignore", invalid="ignore"):
            tp_o = np.where(np.isfinite(atr_pct) & np.isfinite(k_tp)
                            & np.isfinite(expected) & (expected > 0),
                            k_tp * atr_pct / expected, np.nan)
            sl_o = np.where(np.isfinite(atr_pct) & np.isfinite(k_sl)
                            & np.isfinite(expected) & (expected > 0),
                            k_sl * atr_pct / expected, np.nan)
        out[f"e_tp_over_exp_{prefix}"] = tp_o
        out[f"e_sl_over_exp_{prefix}"] = sl_o

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(np.isfinite(k_sl) & (k_sl > 0), k_tp / k_sl, np.nan)
        out["e_edge_room_R"] = np.where(np.isfinite(ratio) & np.isfinite(c_r),
                                        ratio - 1.0 - c_r, np.nan)
        out["e_cost_share"] = np.where(np.isfinite(ratio) & (ratio != 0)
                                       & np.isfinite(c_r), c_r / ratio, np.nan)
    out["e_c_R"] = c_r
    na = ~(np.isfinite(sig_park) | np.isfinite(sig_rv))
    na |= ~np.isfinite(atr_pct)
    na |= ~np.isfinite(c_r)
    out["e_na"] = na
    return out[E_V3_SCHEMA].reset_index(drop=True)


def e_coverage_report(
    etable: pd.DataFrame,
    family_of: Mapping[str, str],
) -> pd.DataFrame:
    """Per-family E-block coverage over the label rows.

    ``n_covered`` = rows with ``e_na == False`` (>= 1 finite sigma and finite
    atr_pct and c_R); a TOTAL row is appended.
    """
    if not isinstance(etable, pd.DataFrame) or len(etable) == 0:
        return pd.DataFrame(columns=["asset", "n_rows", "n_covered", "coverage"])
    rows = etable.copy()
    rows["asset"] = rows["contract_id"].map(family_of).fillna("UNKNOWN")
    g = rows.groupby("asset", sort=True).agg(
        n_rows=("day", "size"),
        n_covered=("e_na", lambda s: int((~s).sum())),
    ).reset_index()
    ok_cov = g["n_rows"] > 0
    g["coverage"] = np.where(ok_cov, g["n_covered"] / g["n_rows"], np.nan)
    total = pd.DataFrame([{
        "asset": "TOTAL", "n_rows": int(len(rows)),
        "n_covered": int((~rows["e_na"]).sum()),
        "coverage": float((~rows["e_na"]).mean()) if len(rows) else np.nan,
    }])
    return pd.concat([g, total], ignore_index=True)


# ---------------------------------------------------------------------------
# P3 acceptance statistics (variance > 0, |corr(feature, day)| < 0.1)
# ---------------------------------------------------------------------------


def acceptance_stats(
    table: pd.DataFrame,
    schema: Sequence[str],
    skip_columns: Sequence[str] = (),
    collinear_columns: Sequence[str] = (),
) -> pd.DataFrame:
    """Per-column acceptance screen for the F3 model feature set.

    For every numeric feature of ``schema`` (identity/meta/flag columns skipped)
    computes ``n_finite``, ``variance`` (``np.nanvar``, ddof=0) and Pearson
    ``corr_day`` with the day ordinal, then assigns the plan-ticket gate
    (PLAN-20261202 section 7 P3 -- a SCREEN: constant / time-trend / no-data
    columns are "not a signal" and must not enter the model feature set).
    Columns named in ``collinear_columns`` are additionally flagged
    ``collinear_with_c_R=True`` and never enter the model feature set (their
    ``gate``/``reason`` still reflect the raw screen -- E's c_R transforms).

    Screen rules (raw columns stay in the artifact; only the *model* subset
    is filtered):
    - ``n_finite < 2``          -> ``gate=fail, reason=no_data``
    - ``variance == 0``         -> ``gate=fail, reason=constant``
    - ``|corr_day| >= 0.1``     -> ``gate=fail, reason=time_trend``
    - otherwise                 -> ``gate=pass``

    Returns a DataFrame with columns ``column, n_finite, variance, corr_day,
    gate, reason, collinear_with_c_R`` in ``schema`` order (deterministic).
    The model-facing subset is :func:`model_columns_from_acceptance`.
    """
    rows: list[dict[str, Any]] = []
    day_ord = pd.to_datetime(table["day"], errors="coerce")
    if len(day_ord) and pd.api.types.is_datetime64_any_dtype(day_ord.dtype):
        day_arr = day_ord.astype("int64").to_numpy(dtype=np.float64)
    elif len(day_ord):
        day_arr = pd.to_numeric(day_ord, errors="coerce").to_numpy(dtype=np.float64)
    else:
        day_arr = np.array([], dtype=np.float64)
    day_ok = pd.notna(day_ord).to_numpy()
    collinear = set(str(c) for c in collinear_columns)
    skip = set(skip_columns) | {"contract_id", "day"}
    for col in schema:
        if col in skip or str(col).endswith("_na"):
            continue
        is_coll = str(col) in collinear
        x = pd.to_numeric(table[col], errors="coerce")
        fin_idx = pd.notna(x).to_numpy() & day_ok
        fin = np.flatnonzero(fin_idx)
        if int(fin.size) < 2:
            rows.append({"column": col, "n_finite": int(fin.size),
                         "variance": np.nan, "corr_day": np.nan,
                         "gate": "fail", "reason": "no_data",
                         "collinear_with_c_R": is_coll})
            continue
        vals = pd.to_numeric(x, errors="coerce").to_numpy(dtype=np.float64)[fin]
        v = float(np.nanvar(vals))
        dst = day_arr[fin]
        if np.nanstd(vals) > 0 and np.nanstd(dst) > 0:
            corr = float(np.corrcoef(dst, vals)[0, 1])
        else:
            corr = np.nan
        if v == 0.0:
            gate, reason = "fail", "constant"
        elif corr is not None and not np.isnan(corr) and abs(corr) >= 0.1:
            gate, reason = "fail", "time_trend"
        else:
            gate, reason = "pass", ""
        rows.append({"column": col, "n_finite": int(fin.size),
                     "variance": v, "corr_day": corr,
                     "gate": gate, "reason": reason,
                     "collinear_with_c_R": is_coll})
    return pd.DataFrame(rows, columns=[
        "column", "n_finite", "variance", "corr_day",
        "gate", "reason", "collinear_with_c_R"])


def model_columns_from_acceptance(acc: pd.DataFrame) -> list[str]:
    """Deterministic (schema-order) model feature set: gate-passing columns
    that are not collinear cost transforms. Raw columns stay in the artifact.
    """
    if acc is None or len(acc) == 0:
        return []
    coll = acc.get(
        "collinear_with_c_R", pd.Series(False, index=acc.index))
    mask = (acc["gate"] == "pass") & (~coll.fillna(False).astype(bool))
    return [str(c) for c in acc.loc[mask, "column"]]


__all__ = [
    "PROJECT_ROOT", "DEFAULT_FEATURES_V3_YAML",
    "DEFAULT_MICROSTRUCTURE_V3_YAML",
    "C_V3_SCHEMA", "CARRY_FRAME_COLUMNS",
    "MICRO_RAW_COLUMNS", "MICRO_MA_WINDOWS", "M_V3_SCHEMA", "MICRO_DAY_COLUMNS",
    "CarryV3Config", "MicrostructureV3Config",
    "_normalize_daily", "expiry_of_contract",
    "family_carry_frame", "cross_sectional_rank", "build_rank_frame",
    "attach_carry_to_labels", "build_all_family_frames", "coverage_report",
    "micro_features_from_window", "per_day_micro_frame",
    "_rolling_prev_mean", "attach_micro_to_labels", "micro_coverage_report",
    "X_FAMILY_COLUMNS", "X_REGIME_COLUMNS", "X_MACRO_COLUMNS",
    "X_V3_SCHEMA", "X_FAMILY_FRAME_COLUMNS",
    "R_V3_SCHEMA", "E_V3_SCHEMA",
    "XSectionV3Config", "CalendarV3Config", "TargetDistanceV3Config",
    "family_log_returns", "wide_family_frame", "day_regime_frame",
    "family_x_frame", "attach_x_to_labels", "x_coverage_report",
    "trading_days_calendar", "contract_expiry_day", "attach_r_to_labels",
    "r_coverage_report",
    "parkinson_sigma", "cost_c_R", "attach_e_to_labels", "e_coverage_report",
    "acceptance_stats", "model_columns_from_acceptance",
]
