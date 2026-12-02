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

from datetime import date
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from nn_robot.data.front_v2 import UniverseV2Config, family_of_secid

# Project root, computed from this file (src/nn_robot/data/features_v3.py):
# parents[0]=data, [1]=nn_robot, [2]=src, [3]=<project root>.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FEATURES_V3_YAML = PROJECT_ROOT / "configs" / "features_v3.yaml"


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


__all__ = [
    "PROJECT_ROOT", "DEFAULT_FEATURES_V3_YAML",
    "C_V3_SCHEMA", "CARRY_FRAME_COLUMNS",
    "CarryV3Config",
    "_normalize_daily", "expiry_of_contract",
    "family_carry_frame", "cross_sectional_rank", "build_rank_frame",
    "attach_carry_to_labels", "build_all_family_frames", "coverage_report",
]
