"""W1 blocks ``B_*`` (basis to spot/rates) and ``V_*`` (cross-venue underlyings).

PLAN-20261203 §W1 (trials T-20261203-09 / T-20261203-10). Pure functions only:
no network, no RNG -- the CLI ``scripts/build_b_v.py`` fetches & caches the raw
series (ISS for B; external free source, Yahoo chart API as a *documented proxy*
for the blocked stooq CSV channel, for V) and then calls these.

Alignment contract (shared with the W1 lift-harness, ``scripts/w1_lift_harness.py``):
one row per grid ``(contract_id, day)`` of the canonical labels (the union of
``RUN-20261203-W02lab-1/long`` and ``RUN-20261203-W03lab-short/short`` keys);
**no row is dropped** (n_rows == len(grid)); missing values propagate as NaN
(never a row drop), exactly like the S/K blocks of the same harness
(``src/nn_robot/data/features_v4.py``) -- coverage is *reported* per family and
per feature in run.json/manifest/report, it is not a stored boolean column
(any non-identity column in the block parquet is treated as a feature by the
harness).

PIT (both blocks use only data strictly before the decision day ``D``):
- B: a decision at ``D`` reads the last completed MOEX day ``t < D``
  (``side='left'`` as-of), so only closes ``<= D-1`` are consumed. The basis
  uses the *exact same completed day* for the front close and the spot
  reference (all B references -- SBER/GAZP/LKOH/IMOEX/RGBI/RGBITR/USDRUB/
  CNYRUB/EURRUB -- are MOEX instruments on the MOEX trading calendar).
- V: a decision at ``D`` reads the last completed US daily bar ``t < D`` (the
  task's "PIT <= 15:55 UTC of day D"; a US daily bar dated ``t`` only completes
  after 15:55 UTC of ``t``, so bars with date ``< D`` are exactly the complete
  ones -- no intraday-day-D information leaks).

Formulas (also documented in the CLI report):
```
r_k = ln(c[t]/c[t-k])            # k trading days back, same-series (spot/front)
b_basis_log   = ln(front_close[t] / ref_close[t])            # exact same day t
b_basis_dm_21 = b_basis_log[t] - mean(b_basis_log, trailing 21 contract days)
b_basis_rd_k  = front r_k - ref r_k                          # basis slope, 21d
v_commodity_21 / v_equity_21 = mean of the commodity/equity 21d returns
v_risk_off_21 = v_commodity_21 - v_equity_21                 # risk-on/off spread
v_growth_21   = v_ndx_ret_21 - v_spx_ret_21                  # growth vs market
```

Families without a MOEX spot reference (commodities BR/GD/SV/PT/PD, cross-venue
indices NA/SF, airline AF) get NaN in every ``b_basis_*`` column (coverage 0);
the day-level spot columns ``b_<ref>_*`` are still computed for every row.

Determinism: every function is pure over its inputs (cached raws + grid + lake);
the CLI writes the project-standard run/manifest JSONs and a byte-identical
parquet (SHA256 in manifest/report; only ``created_utc`` -- derived from the
run-id -- is fixed).
"""
from __future__ import annotations

from datetime import date
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

# --- column schemas (fixed order => deterministic artefact bytes) -------------

RET_WINDOWS: tuple[int, ...] = (1, 5, 21)

B_REF_KEYS: list[str] = ["sber", "gazp", "lkoh", "imoex", "usd", "cny", "eur"]
B_RATE_KEYS: list[str] = ["rgbi", "rgbitr"]

B_SPOT_COLUMNS: list[str] = (
    [f"b_{k}_ret_{w}" for k in B_REF_KEYS for w in RET_WINDOWS]
    + [f"b_{k}_ret_21" for k in B_RATE_KEYS]
)

B_BASIS_COLUMNS: list[str] = [
    "b_basis_log", "b_basis_dm_21",
    "b_basis_rd_1", "b_basis_rd_5", "b_basis_rd_21",
]

B_SCHEMA: list[str] = [
    "contract_id", "day", *B_SPOT_COLUMNS, *B_BASIS_COLUMNS,
]

V_SYMBOLS: list[str] = [
    "brn", "gld", "slv", "ng", "plt", "spx", "ndx", "eurusd",
]
V_COMMODITY_SYMBOLS: list[str] = ["brn", "gld", "slv", "ng", "plt"]
V_EQUITY_SYMBOLS: list[str] = ["spx", "ndx"]

V_RET_COLUMNS: list[str] = [
    f"v_{k}_ret_{w}" for k in V_SYMBOLS for w in RET_WINDOWS
]
V_REGIME_COLUMNS: list[str] = [
    "v_commodity_21", "v_equity_21", "v_risk_off_21", "v_growth_21",
]
V_SCHEMA: list[str] = [
    "contract_id", "day", *V_RET_COLUMNS, *V_REGIME_COLUMNS,
]


class W1BasisConfig(BaseModel):
    """B block knobs (defaults mirror the CLI; a bare instance is a valid test
    config -- paths live in ``scripts/build_b_v.py`` only)."""

    ret_windows: tuple[int, ...] = RET_WINDOWS
    dm_window: int = Field(default=21, ge=2, description="basis demean window")
    # family -> MOEX spot reference RAW key. Families with no entry have no
    # basis (NaN b_basis_* columns; coverage 0).
    family_ref: dict[str, str] = Field(
        default_factory=lambda: {
            "Si": "usd", "CR": "cny", "EU": "eur",
            "SR": "sber", "GZ": "gazp", "LK": "lkoh",
            "RI": "imoex", "MMI": "imoex",
        }
    )


class W1VenueConfig(BaseModel):
    """V block knobs (pure side; source/cache path live in the CLI)."""

    ret_windows: tuple[int, ...] = RET_WINDOWS


# ---------------------------------------------------------------------------
# Raw normalisation
# ---------------------------------------------------------------------------


def normalize_spot(
    raw: pd.DataFrame,
    date_col: str = "TRADEDATE",
    close_col: str = "CLOSE",
) -> pd.DataFrame:
    """Completion of a raw spot series: (TRADEDATE naive, CLOSE float64).

    Drops rows with NaT/NaN/zero/non-positive CLOSE, dedups on TRADEDATE
    (first wins), sorts ascending. Bytes-deterministic. ``date_col``/``close_col``
    let callers pass ISS (TRADEDATE/CLOSE) or Yahoo (Date/Close) frames.
    """
    if not isinstance(raw, pd.DataFrame) or len(raw) == 0:
        return pd.DataFrame(columns=["TRADEDATE", "CLOSE"])
    if date_col not in raw.columns or close_col not in raw.columns:
        raise ValueError(
            f"normalize_spot requires {date_col!r} and {close_col!r} columns")
    out = pd.DataFrame({
        "TRADEDATE": pd.to_datetime(raw[date_col], errors="coerce").dt.normalize(),
        "CLOSE": pd.to_numeric(raw[close_col], errors="coerce"),
    })
    out = out.dropna(subset=["TRADEDATE", "CLOSE"])
    out = out[out["CLOSE"] > 0.0]
    out = out.drop_duplicates(subset=["TRADEDATE"], keep="first")
    out = out.sort_values("TRADEDATE").reset_index(drop=True)
    return out[["TRADEDATE", "CLOSE"]]


def log_ret(close: np.ndarray, k: int) -> np.ndarray:
    """``r[t] = ln(c[t]/c[t-k])`` over the same series; NaN at the first ``k``
    rows / where either price is not finite-positive."""
    c = np.asarray(close, dtype=float)
    n = len(c)
    out = np.full(n, np.nan, dtype=np.float64)
    if n > k:
        tail = c[k:]
        prev = c[:-k]
        ok = (np.isfinite(tail) & np.isfinite(prev) & (tail > 0.0) & (prev > 0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            out[k:] = np.where(ok, np.log(tail / prev), np.nan)
    return out


def spot_returns_frame(spot: pd.DataFrame, windows: Sequence[int]) -> pd.DataFrame:
    """Per-day spot frame: ``day, close, r_<w>`` columns (r = trading-day log
    returns). PIT: values at day ``t`` only use days ``<= t``."""
    win = [int(w) for w in windows]
    c = spot["CLOSE"].to_numpy(dtype=float)
    out = pd.DataFrame({
        "day": spot["TRADEDATE"].to_numpy(),
        "close": c,
        **{f"r_{w}": log_ret(c, w) for w in win},
    })
    return out


def _ns(series) -> np.ndarray:
    """Trading-day-normalized datetime64[ns] int64 array (naive)."""
    idx = pd.DatetimeIndex(pd.to_datetime(series))
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.normalize().to_numpy(dtype="datetime64[ns]").astype("int64")


def asof_pos(frame_days: np.ndarray, grid_days: np.ndarray) -> np.ndarray:
    """Index of the last ``frame_days`` entry strictly before each ``grid_days``
    value, or -1 when none exists (``side='left'`` as-of). Pure/monotone."""
    fdays = np.asarray(frame_days, dtype=np.int64)
    if fdays.ndim == 0:
        fdays = fdays.reshape(1)
    pos = np.searchsorted(fdays, np.asarray(grid_days, dtype=np.int64), side="left") - 1
    return pos.astype(np.int64)


# ---------------------------------------------------------------------------
# B block (pure core)
# ---------------------------------------------------------------------------


def _basis_series(
    contract_daily: pd.DataFrame,
    ref: pd.DataFrame,
    cfg: W1BasisConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-contract-day basis log, its trailing-21 mean, contract returns, and
    the contract day ordinals.

    ``contract_daily`` : normalized (TRADEDATE, CLOSE) of one contract.
    ``ref`` : spot_returns_frame of the family reference.
    Returns ``(basis, basis_dm, cr, c_days)`` with ``cr`` = dict w -> ndarray.
    """
    c_days = _ns(contract_daily["TRADEDATE"])
    c_close = contract_daily["CLOSE"].to_numpy(dtype=float)
    rdays = _ns(ref["day"])
    rclose = ref["close"].to_numpy(dtype=float)
    n = len(c_days)

    rp = np.searchsorted(rdays, c_days, side="right") - 1
    rp_c = np.clip(rp, 0, len(rdays) - 1)
    same = (rp >= 0) & (rdays[rp_c] == c_days)
    basis = np.full(n, np.nan, dtype=np.float64)
    ref_close = rclose[rp_c]
    ok_pos = same & np.isfinite(c_close) & (c_close > 0.0) & np.isfinite(ref_close) & (ref_close > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        basis[ok_pos] = np.log(c_close[ok_pos] / ref_close[ok_pos])

    s = pd.Series(basis, dtype=float)
    mean_s = s.rolling(int(cfg.dm_window), min_periods=int(cfg.dm_window)).mean()
    basis_dm = basis - mean_s.to_numpy()

    cr = {w: log_ret(c_close, w) for w in cfg.ret_windows}
    return basis, basis_dm, cr, c_days


def build_b_table(
    grid: pd.DataFrame,
    spot_frames: Mapping[str, pd.DataFrame],
    contract_frames: Mapping[str, pd.DataFrame],
    family_of: Mapping[str, str],
    cfg: W1BasisConfig | None = None,
) -> pd.DataFrame:
    """The full B table (one row per grid row), columns :data:`B_SCHEMA`.

    ``grid`` : DataFrame with ``contract_id`` (str) and ``day`` (datetime64).
    ``spot_frames`` : {ref_key: normalized (TRADEDATE, CLOSE) frame} for every
    reference key (keys with empty frames are simply skipped).
    ``contract_frames`` : {secid: lake daily frame with TRADEDATE/CLOSE}.
    ``family_of`` : {contract_id: family asset}.
    """
    cfg = cfg if cfg is not None else W1BasisConfig()
    n = len(grid)
    if n == 0:
        return pd.DataFrame(columns=B_SCHEMA)

    ref_ok = [k for k in B_REF_KEYS if k in spot_frames and len(spot_frames[k])]
    rate_ok = [k for k in B_RATE_KEYS if k in spot_frames and len(spot_frames[k])]
    spot_ret: dict[str, pd.DataFrame] = {}
    for k in list(ref_ok) + list(rate_ok):
        spot_ret[k] = spot_returns_frame(spot_frames[k], cfg.ret_windows)

    gdays = _ns(grid["day"])
    n = len(gdays)
    out = pd.DataFrame(index=np.arange(n))
    out["contract_id"] = grid["contract_id"].astype(str).to_numpy()
    out["day"] = pd.to_datetime(grid["day"], errors="coerce").dt.normalize()

    # ---- day-level spot columns (identical across contracts on a day) ------
    for k in ref_ok + rate_ok:
        rf = spot_ret[k]
        fdays = _ns(rf["day"])
        pos = asof_pos(fdays, gdays)
        ok = pos >= 0
        for w in cfg.ret_windows:
            col = f"b_{k}_ret_{w}"
            if col not in B_SPOT_COLUMNS:
                continue  # rate keys only have the 21-day column
            arr = rf[f"r_{w}"].to_numpy(dtype=float)
            vals = np.full(n, np.nan, dtype=np.float64)
            if ok.any():
                take = ok & np.isfinite(arr[np.clip(pos, 0, len(arr) - 1)])
                vals[take] = arr[np.clip(pos[take], 0, len(arr) - 1)]
            out[col] = vals

    # ---- contract-level basis columns (per family ref) ----------------------
    for col in B_BASIS_COLUMNS:
        out[col] = np.full(n, np.nan, dtype=np.float64)

    for secid, cidx in grid.groupby("contract_id", sort=True).indices.items():
        family = family_of.get(str(secid))
        ref = cfg.family_ref.get(family) if family else None
        cdf = contract_frames.get(str(secid))
        cdf_n = normalize_spot(cdf) if (cdf is not None and len(cdf)) else None
        if ref is None or ref not in spot_ret or cdf_n is None or len(cdf_n) == 0:
            continue

        basis, basis_dm, cr, c_days = _basis_series(cdf_n, spot_ret[ref], cfg)
        rows = np.asarray(cidx, dtype=np.int64)
        gd = gdays[rows]
        ref_rf = spot_ret[ref]
        rdays = _ns(ref_rf["day"])

        t = np.searchsorted(c_days, gd, side="left") - 1
        ok = t >= 0
        tc = np.clip(t, 0, len(c_days) - 1)
        b_log = np.where(ok, basis[tc], np.nan)
        b_dm = np.where(
            ok & np.isfinite(basis[tc]) & np.isfinite(basis_dm[tc]),
            basis_dm[tc], np.nan)
        out.loc[rows, "b_basis_log"] = b_log
        out.loc[rows, "b_basis_dm_21"] = b_dm

        rd = np.searchsorted(rdays, gd, side="left") - 1
        okr = rd >= 0
        rdc = np.clip(rd, 0, len(rdays) - 1)
        # return-diff requires the front as-of day == ref as-of day (both < D)
        same_td = ok & okr & (c_days[tc] == rdays[rdc])
        for w in cfg.ret_windows:
            col = f"b_basis_rd_{w}"
            fc = np.where(ok, cr[w][tc], np.nan)
            rv = np.where(okr, ref_rf[f"r_{w}"].to_numpy(dtype=float)[rdc], np.nan)
            vals = np.where(same_td & np.isfinite(fc) & np.isfinite(rv), fc - rv, np.nan)
            out.loc[rows, col] = vals

    return out.reindex(columns=B_SCHEMA).reset_index(drop=True)


# ---------------------------------------------------------------------------
# V block (pure core)
# ---------------------------------------------------------------------------


def build_v_table(
    grid: pd.DataFrame,
    venue_frames: Mapping[str, pd.DataFrame],
    cfg: W1VenueConfig | None = None,
) -> pd.DataFrame:
    """The full V table (one row per grid row), columns :data:`V_SCHEMA`.

    ``venue_frames`` : {symbol: normalized (TRADEDATE, CLOSE) frame}.
    PIT: each symbol's last completed bar strictly before ``D``.
    """
    cfg = cfg if cfg is not None else W1VenueConfig()
    n = len(grid)
    if n == 0:
        return pd.DataFrame(columns=V_SCHEMA)

    gdays = _ns(grid["day"])
    out = pd.DataFrame(index=np.arange(n))
    out["contract_id"] = grid["contract_id"].astype(str).to_numpy()
    out["day"] = pd.to_datetime(grid["day"], errors="coerce").dt.normalize()

    avail: dict[str, pd.DataFrame] = {}
    for k in V_SYMBOLS:
        f = venue_frames.get(k)
        if f is not None and len(f) > 0:
            avail[k] = f

    any_col: dict[str, np.ndarray] = {}
    for k in V_SYMBOLS:
        if k not in avail:
            for w in cfg.ret_windows:
                out[f"v_{k}_ret_{w}"] = np.full(n, np.nan, dtype=np.float64)
            continue
        rf = spot_returns_frame(avail[k], cfg.ret_windows)
        fdays = _ns(rf["day"])
        pos = asof_pos(fdays, gdays)
        ok = pos >= 0
        for w in cfg.ret_windows:
            arr = rf[f"r_{w}"].to_numpy(dtype=float)
            vals = np.full(n, np.nan, dtype=np.float64)
            if ok.any():
                take = ok & np.isfinite(arr[np.clip(pos, 0, len(arr) - 1)])
                vals[take] = arr[np.clip(pos[take], 0, len(arr) - 1)]
            out[f"v_{k}_ret_{w}"] = vals
        any_col[k] = ok

    # --- cross-asset regime (means over available symbols, NaN-propagating) --
    def _mean21(syms: Sequence[str]) -> np.ndarray:
        cols = [out[f"v_{s}_ret_21"].to_numpy(dtype=float)
                for s in syms if s in avail]
        if not cols:
            return np.full(n, np.nan, dtype=np.float64)
        m = np.stack(cols)
        with np.errstate(invalid="ignore"):
            return np.where(np.isnan(m), np.nan, m).mean(axis=0)

    com = _mean21(V_COMMODITY_SYMBOLS)
    eq = _mean21(V_EQUITY_SYMBOLS)
    out["v_commodity_21"] = com
    out["v_equity_21"] = eq
    fin = np.isfinite(com) & np.isfinite(eq)
    spread = np.full(n, np.nan, dtype=np.float64)
    spread[fin] = com[fin] - eq[fin]
    out["v_risk_off_21"] = spread

    gcol = np.full(n, np.nan, dtype=np.float64)
    if "ndx" in avail and "spx" in avail:
        nd = out["v_ndx_ret_21"].to_numpy(dtype=float)
        sp = out["v_spx_ret_21"].to_numpy(dtype=float)
        both = np.isfinite(nd) & np.isfinite(sp)
        gcol[both] = nd[both] - sp[both]
    out["v_growth_21"] = gcol

    return out.reindex(columns=V_SCHEMA).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Coverage / alignment helpers (used by CLI and tests)
# ---------------------------------------------------------------------------


def alignment_stats(table: pd.DataFrame, grid: pd.DataFrame) -> dict[str, int]:
    """0 left-only / 0 right-only vs the grid's ``(contract_id, day)`` keys."""

    def _key(df: pd.DataFrame) -> set[tuple[str, str]]:
        return set(zip(
            df["contract_id"].astype(str),
            pd.to_datetime(df["day"]).dt.strftime("%Y-%m-%d")))

    tk = _key(table)
    gk = _key(grid)
    return {"n_table": len(table), "n_grid": len(grid),
            "left_only": len(tk - gk), "right_only": len(gk - tk)}


def coverage_by_family(
    table: pd.DataFrame,
    family_of: Mapping[str, str],
    covered: np.ndarray | None = None,
    feature_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Per-family coverage of a row-level ``covered`` mask + per-feature finite
    share (optional). ``covered`` default: any of ``feature_cols`` finite."""
    if len(table) == 0:
        return pd.DataFrame(columns=["asset", "n_rows", "n_covered", "coverage"])
    rows = table.copy()
    if covered is None:
        feats = list(feature_cols or [])
        covered = rows[feats].notna().any(axis=1).to_numpy() if feats else \
            np.zeros(len(rows), dtype=bool)
    rows["_cov"] = covered
    rows["asset"] = rows["contract_id"].map(family_of).fillna("UNKNOWN")
    g = rows.groupby("asset", sort=True).agg(
        n_rows=("day", "size"),
        n_covered=("_cov", "sum"),
    ).reset_index()
    g["coverage"] = np.where(g["n_rows"] > 0, g["n_covered"] / g["n_rows"], np.nan)
    total = pd.DataFrame([{
        "asset": "TOTAL", "n_rows": int(len(rows)),
        "n_covered": int(int(covered.sum())),
        "coverage": float(covered.mean()) if len(rows) else np.nan,
    }])
    return pd.concat([g, total], ignore_index=True)


__all__ = [
    "B_SCHEMA", "B_SPOT_COLUMNS", "B_BASIS_COLUMNS",
    "V_SCHEMA", "V_RET_COLUMNS", "V_REGIME_COLUMNS",
    "V_SYMBOLS", "V_COMMODITY_SYMBOLS", "V_EQUITY_SYMBOLS",
    "B_REF_KEYS", "B_RATE_KEYS", "RET_WINDOWS",
    "W1BasisConfig", "W1VenueConfig",
    "normalize_spot", "log_ret", "spot_returns_frame", "asof_pos", "_ns",
    "build_b_table", "build_v_table",
    "alignment_stats", "coverage_by_family",
]
