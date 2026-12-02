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
]
