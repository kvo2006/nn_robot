"""B1 stage-1: deterministic PIT cross-sectional feature factory for MOEX TQBR shares.

Part of ``xsec-alpha-factory`` (W1 of PLAN-20261208d).  This module is the **fixed
API** that the stage-2 grid engine (``family -> transform -> h -> weight ->
condition``, 2 240 cells) is built on top of.  It computes **daily** (per
``(secid, day)``) PIT features plus a few **market** (per-``day`` scalar)
features, and returns a long ``pandas.DataFrame``.

Families (8, 90 features total, registry fixed in ``list_features()``):

* ``mom``    (17): returns 1/2/3/5/10/21/42/63 d, market-adj 1/2/3/5/10/21/63 d,
  ``ret_12_1 = C[t-21]/C[t-252]-1``, ``ret_6_1 = C[t-21]/C[t-126]-1``.
* ``onin``    (8): overnight / intraday (``O/C_prev-1``, ``C/O-1``, 5/21-d log
  accumulation, on-id difference, on5-on21 difference).
* ``liq``    (13): log VALUE, VALUE z20/60/252, log NUMTRADES, NUMTRADES z20/60,
  Amihud 5/10/21/63, turnover proxy, VWAP deviation.
* ``risk``   (16): vol20/63, vol_ratio, max21, min21, skew21/63, excess
  kurtosis21/63, Parkinson 20, Garman-Klass 20/63, range21/63, semivol,
  maxDD21.
* ``pos``    (14): close-loc 21/63, near 126/252-max, MA5/21/63 deviation,
  252-d range position, 21/63 slope, dist-to-hi5/21, dist-to-lo10/21, trend.
* ``gap``    (8): ``gap=O/C_prev-1``, gap_fill, first-30-min ret/range, daily
  C/O-1, intraday range, last-30-min mid reversal, gap-vs-range.
* ``volpro`` (8): first/last-30-min volume share, 1m VWAP deviation, tick-rule
  signed volume share, POC distance, 30-min-bucket HHI, VWAP-dev z20,
  last-5-min close imbalance.
* ``regime`` (6, per-day scalars, NOT cross-section): imoex_ret21/5,
  imoex_sig20, xsec dispersion (mean |z21|), breadth (fraction ret1>0),
  IMOEX turnover proxy.

PIT rule
---------
Value on day D uses **only data <= D**:

* returns/volatilities: trailing rolling/shift windows *including* D;
* market features: IMOEX return over the same trailing horizon, broadcast per day;
* 1m features: bars with ``begin`` in ``[D 00:00 UTC, D + 16:05 UTC)`` --
  evening-session bars (``begin >= 16:05 UTC``) are excluded;
* ``fwd_ret_*`` columns of the input panel are **targets and are never
  returned** by this module.

Determinism
-----------
No RNG, no network, no GPU.  Panel is re-sorted by ``(secid, day)``; every
group-wise op is over the sorted per-secid series; the registry and the output
columns are sorted.  Identical inputs -> byte-identical frame.

Universe/eligibility (mask columns, not features)
-------------------------------------------------
``value20`` = rolling 20-d median of VALUE; ``eligible`` =
``value20 >= min_value_20 ∧ history >= min_history ∧ (liquid20 if liquid20_flag)``.
``bad_event`` / ``excluded`` are carried as flags and only used as masks by the
grid; they never alter feature numerics.

Contract notes
--------------
* ``list_features()`` returns ``list[(name, family)]`` (>= 90, 8 families).
* ``build_all_features(...)`` returns columns ``AUX_COLUMNS + feature names``;
  one float column per raw feature, long ``(secid, day)`` layout.
* Registry must be stable -- stage-2 ``run.json`` freezes it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# module-level constants
# ---------------------------------------------------------------------------
PIT_CUTOFF_UTC = "16:05"          # 1m bars must begin strictly before D+16:05 UTC
MIN_BARS_1M = 30                  # min 1m bars for a day-window to produce features
DEFAULT_MIN_VALUE_20 = 50e6       # median 20-d VALUE (RUB) for universe eligibility
DEFAULT_MIN_HISTORY = 120         # min days of valid close history
TINY = 1e-12

#: registry: (name, family), sorted by (family, name) -- DO NOT change after freeze.
#: 8 families, 90 features total.
_FEATURE_REGISTRY: list[tuple[str, str]] = [
    # mom (17)
    ("ret_1", "mom"), ("ret_2", "mom"), ("ret_3", "mom"), ("ret_5", "mom"),
    ("ret_10", "mom"), ("ret_21", "mom"), ("ret_42", "mom"), ("ret_63", "mom"),
    ("mkt_ret_1", "mom"), ("mkt_ret_2", "mom"), ("mkt_ret_3", "mom"),
    ("mkt_ret_5", "mom"), ("mkt_ret_10", "mom"), ("mkt_ret_21", "mom"),
    ("mkt_ret_63", "mom"), ("ret_12_1", "mom"), ("ret_6_1", "mom"),
    # onin (8)
    ("on", "onin"), ("id", "onin"), ("on5", "onin"), ("on21", "onin"),
    ("id5", "onin"), ("id21", "onin"), ("onid_ratio", "onin"),
    ("on5_on21_diff", "onin"),
    # liq (13)
    ("ln_value", "liq"), ("value_z20", "liq"), ("value_z60", "liq"),
    ("value_z252", "liq"), ("numtrades_ln", "liq"), ("numtrades_z20", "liq"),
    ("numtrades_z60", "liq"), ("amihud_5", "liq"), ("amihud_10", "liq"),
    ("amihud_21", "liq"), ("amihud_63", "liq"), ("turnover_proxy", "liq"),
    ("vwap_dev", "liq"),
    # risk (16)
    ("vol20", "risk"), ("vol63", "risk"), ("vol_ratio_20_63", "risk"),
    ("max21", "risk"), ("min21", "risk"), ("skew21", "risk"), ("skew63", "risk"),
    ("kurt21", "risk"), ("kurt63", "risk"), ("parkinson20", "risk"),
    ("gkm20", "risk"), ("gkm63", "risk"), ("range21", "risk"), ("range63", "risk"),
    ("semivol", "risk"), ("maxdd21", "risk"),
    # pos (14)
    ("closeloc21", "pos"), ("closeloc63", "pos"), ("near126", "pos"),
    ("near252", "pos"), ("mad5", "pos"), ("mad21", "pos"), ("mad63", "pos"),
    ("rngpos52", "pos"), ("trend21_63", "pos"), ("dist_hi5", "pos"),
    ("dist_hi21", "pos"), ("dist_lo10", "pos"), ("dist_lo21", "pos"),
    ("slope21", "pos"),
    # gap (8)
    ("gap", "gap"), ("gap_fill", "gap"), ("ret30_first", "gap"),
    ("rng30_first", "gap"), ("id_daily", "gap"), ("intraday_range", "gap"),
    ("mid_rev", "gap"), ("gap_vs_range", "gap"),
    # volpro (8)
    ("share_first30", "volpro"), ("share_last30", "volpro"), ("vwdev1m", "volpro"),
    ("signed_vol_share", "volpro"), ("poc_dist", "volpro"), ("hhi30", "volpro"),
    ("vwdev_z", "volpro"), ("imb_close", "volpro"),
    # regime (6)
    ("imoex_ret21", "regime"), ("imoex_ret5", "regime"), ("imoex_sig20", "regime"),
    ("xsec_disp", "regime"), ("breadth", "regime"), ("imoex_turnover", "regime"),
]

FEATURE_NAMES: tuple[str, ...] = tuple(n for n, _ in _FEATURE_REGISTRY)
FAMILY_BY_FEATURE: dict[str, str] = dict(_FEATURE_REGISTRY)
FAMILIES: tuple[str, ...] = tuple(
    f for f in sorted(set(f for _, f in _FEATURE_REGISTRY)))

#: identifier/metadata columns returned alongside features (never treated as features).
AUX_COLUMNS: tuple[str, ...] = (
    "secid", "day", "segment", "excluded", "bad_event", "age_days", "liquid20",
    "value20", "eligible", "n_eligible_day",
)

_REQUIRED_PANEL_COLUMNS = (
    "secid", "day", "open", "high", "low", "close", "value", "volume",
    "numtrades", "waprice", "segment",
)

_1M_COLUMNS = ("begin", "open", "high", "low", "close", "volume", "value")


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def load_panel(path: str | Path, segments: Sequence[str] | None = None) -> pd.DataFrame:
    """Load the frozen xsec panel (long ``secid/day`` OHLCV), sorted and clean.

    ``segments`` (e.g. ``("train",)``) optionally restricts rows; ``fwd_ret_*``
    target columns are kept (the grid uses them) but never returned by
    ``build_all_features``.
    """
    df = pd.read_parquet(path)
    df = _prepare_panel(df)
    if segments is not None:
        wanted = set(segments)
        df = df[df["segment"].isin(wanted)].copy()
    return _resort(df)


def load_imoex_close(path: str | Path) -> pd.DataFrame:
    """Load IMOEX daily close -> DataFrame with normalized ``date`` and ``close``.

    Source: ``data/raw/imoex/<run>/imoex_daily.parquet`` (TRADEDATE, CLOSE).
    """
    raw = pd.read_parquet(path)
    if "TRADEDATE" in raw.columns and "CLOSE" in raw.columns:
        out = pd.DataFrame({
            "date": pd.to_datetime(raw["TRADEDATE"]).dt.normalize(),
            "close": raw["CLOSE"].astype(float),
        })
    else:
        raise ValueError(
            f"imoex file {path!s} lacks TRADEDATE/CLOSE; got {list(raw.columns)}")
    out = out.dropna(subset=["close"])
    out = out[out["close"] > 0]
    out = out.drop_duplicates(subset=["date"], keep="last")
    return out.sort_values("date").reset_index(drop=True)


def list_features() -> list[tuple[str, str]]:
    """Return the frozen feature registry (name, family). Sort order: (family, name)."""
    return list(_FEATURE_REGISTRY)


def build_all_features(
    panel: pd.DataFrame,
    lake_1m: str | Path,
    imoex_close: pd.DataFrame,
    *,
    min_value_20: float = DEFAULT_MIN_VALUE_20,
    min_history: int = DEFAULT_MIN_HISTORY,
    liquid20_flag: bool = True,
    restrict_secids: Sequence[str] | None = None,
    debug_days: Sequence[str | pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Build the full PIT feature frame from an already-loaded frozen panel.

    Parameters
    ----------
    panel : long ``(secid, day, OHLCV, value, volume, numtrades, waprice,
        segment[, bad_event, age_days, liquid20, excluded])`` frame.
    lake_1m : root of the 1m candles lake
        (``.../candles/<SECID>/1m.parquet`` canonical files).
    imoex_close : DataFrame from :func:`load_imoex_close`.

    Returns
    -------
    Long frame sorted by ``(secid, day)`` with ``AUX_COLUMNS`` followed by one
    float column per feature (registry order).  Deterministic & PIT (see module
    docstring).  ``fwd_ret_*`` columns are NOT returned.
    """
    df = _prepare_panel(panel)
    if restrict_secids is not None:
        wanted = set(restrict_secids)
        df = df[df["secid"].isin(wanted)].copy()
    if debug_days is not None:
        wanted_days = {pd.Timestamp(d).normalize() for d in debug_days}
        df = df[df["day"].isin(wanted_days)].copy()
    df = _resort(df)
    if len(df) == 0:
        return df[list(AUX_COLUMNS) + list(FEATURE_NAMES)].copy()

    # --- market-return series (PIT, imoex own calendar) ---------------------
    imoex = _imoex_ret_series(imoex_close, max_h=63)

    # --- eligibility / universe mask columns --------------------------------
    df = _attach_eligibility(df, min_value_20, min_history, liquid20_flag)

    # --- cross-sectional per-day scalars needed by regime -------------------
    regime_scalars = _compute_regime_scalars(df, imoex)

    # --- daily features (per secid, PIT rolling/shift) ----------------------
    daily = _compute_daily_features(df, imoex)

    # --- 1m features (per secid/day, bars begin < D+16:05 UTC) --------------
    one_m = _compute_1m_features(
        df, lake_1m, restrict_secids=restrict_secids, debug_days=debug_days)

    # --- assemble -----------------------------------------------------------
    available_aux = [c for c in AUX_COLUMNS if c in df.columns]
    missing_aux = [c for c in AUX_COLUMNS if c not in df.columns]
    out = df[available_aux].copy()
    for name in FEATURE_NAMES:
        series = daily.get(name)
        if series is not None:
            out[name] = series.reset_index(drop=True).astype(float)
    for name in FEATURE_NAMES:
        if name in one_m:
            out[name] = one_m[name].reset_index(drop=True).astype(float)
    for name, scalar in regime_scalars.items():
        if name not in FEATURE_NAMES:
            continue
        out[name] = df["day"].map(scalar).astype(float)
    out["n_eligible_day"] = (
        df["day"].map(regime_scalars["_n_eligible_day"]).astype(float))
    for name in missing_aux:
        out[name] = np.nan
    if "vwdev1m" in out.columns:
        out["vwdev_z"] = _own_history_z(out, "vwdev1m", 20, 8)
    # deterministically fixed column order
    out = _resort(out)
    out = out[list(AUX_COLUMNS) + list(FEATURE_NAMES)].copy()
    return out


# ---------------------------------------------------------------------------
# panel preparation / helpers
# ---------------------------------------------------------------------------
def _prepare_panel(panel: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in _REQUIRED_PANEL_COLUMNS if c not in panel.columns]
    if missing:
        raise ValueError(f"panel missing required columns: {missing}")
    out = panel.copy()
    out["day"] = pd.to_datetime(out["day"]).dt.normalize()
    for col, default in (("bad_event", False), ("age_days", np.nan),
                         ("liquid20", True), ("excluded", False)):
        if col not in out.columns:
            out[col] = default
    out["bad_event"] = out["bad_event"].fillna(False).astype(bool)
    out["liquid20"] = out["liquid20"].fillna(True).astype(bool)
    out["excluded"] = out["excluded"].fillna(False).astype(bool)
    for col in ("open", "high", "low", "close", "value", "volume", "numtrades",
                "waprice"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def _resort(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["secid", "day"], kind="mergesort").reset_index(drop=True)


def _rol(df: pd.DataFrame, col: str | pd.Series, w: int, minp: int, kind: str,
         ddof: int = 1) -> pd.Series:
    """Group-aware (per-secid) trailing rolling window, aligned to DataFrame index.

    ``col`` may be a column name or an already-computed Series.  PIT: window
    includes current row (data <= D).  Deterministic because the DataFrame is
    pre-sorted by (secid, day).
    """
    if isinstance(col, str):
        ser = df[col]
    else:
        ser = pd.Series(col).reindex(df.index)
    grouper = ser.groupby(df["secid"].to_numpy(), sort=False)
    if kind == "mean":
        r = grouper.rolling(w, min_periods=minp).mean()
    elif kind == "median":
        r = grouper.rolling(w, min_periods=minp).median()
    elif kind == "std":
        r = grouper.rolling(w, min_periods=minp).std(ddof=ddof)
    elif kind == "max":
        r = grouper.rolling(w, min_periods=minp).max()
    elif kind == "min":
        r = grouper.rolling(w, min_periods=minp).min()
    elif kind == "sum":
        r = grouper.rolling(w, min_periods=minp).sum()
    elif kind == "skew":
        r = grouper.rolling(w, min_periods=minp).skew()
    elif kind == "kurt":
        r = grouper.rolling(w, min_periods=minp).kurt()
    else:
        raise ValueError(f"unknown rolling kind: {kind}")
    return r.reset_index(level=0, drop=True)


def _gshift(df: pd.DataFrame, col: str | pd.Series, h: int) -> pd.Series:
    ser = df[col] if isinstance(col, str) else pd.Series(col).reindex(df.index)
    return ser.groupby(df["secid"].to_numpy(), sort=False).shift(h).reset_index(level=0,
                                                                                drop=True)


def _gdiff(df: pd.DataFrame, col: str | pd.Series) -> pd.Series:
    ser = df[col] if isinstance(col, str) else pd.Series(col).reindex(df.index)
    return ser.groupby(df["secid"].to_numpy(), sort=False).diff().reset_index(level=0,
                                                                              drop=True)


def _gpc(df: pd.DataFrame, col: str, h: int) -> pd.Series:
    return (df.groupby("secid", sort=False)[col]
              .pct_change(h, fill_method=None)
              .reset_index(level=0, drop=True))


def _safe_div(a: pd.Series, b: pd.Series, tiny: float = TINY) -> pd.Series:
    b = b.where(b.abs() > tiny, np.nan)
    return a / b


def _zscore(s: pd.Series, mu: pd.Series, sd: pd.Series) -> pd.Series:
    sd = sd.where(sd > TINY, np.nan)
    return (s - mu) / sd


def _log(x: pd.Series) -> pd.Series:
    return np.log(x.where(x > 0))


def _imoex_ret_series(imoex_close: pd.DataFrame, max_h: int) -> dict[int, pd.Series]:
    """Per-horizon PIT IMOEX returns indexed by date (imoex own calendar)."""
    im = imoex_close.copy()
    im["date"] = pd.to_datetime(im["date"]).dt.normalize()
    s = im.set_index("date")["close"].sort_index()
    s = s[~s.index.duplicated(keep="last")]
    out: dict[int, pd.Series] = {}
    for h in (1, 2, 3, 5, 10, 21, 42, 63):
        if h <= max_h:
            out[h] = s.pct_change(h, fill_method=None)
    # log-return for imoex_sig20
    lr = _log(s).diff()
    out["_lr"] = lr
    return out


def _imoex_vol20(imoex: dict[int, pd.Series]) -> pd.Series:
    lr = imoex["_lr"]
    return lr.rolling(20, min_periods=12).std(ddof=0)


def _attach_eligibility(df: pd.DataFrame, min_value_20: float,
                        min_history: int, liquid20_flag: bool) -> pd.DataFrame:
    df = df.copy()
    close_ok = df["close"].notna().astype(int)
    hist = df.groupby("secid", sort=False)["close"].apply(
        lambda s: s.notna().cumsum()).reset_index(level="secid", drop=True)
    df["value20"] = _rol(df, "value", 20, 12, "median").astype(float)
    df["_hist_n"] = hist.astype(float)
    liq_ok = df["liquid20"] if liquid20_flag else pd.Series(True, index=df.index)
    df["eligible"] = (
        (df["value20"] >= min_value_20) & (hist >= min_history) & liq_ok)
    df["eligible"] = df["eligible"].astype(bool)
    return df


# ---------------------------------------------------------------------------
# regime (per-day scalars)
# ---------------------------------------------------------------------------
def _compute_regime_scalars(df: pd.DataFrame,
                            imoex: dict[int, pd.Series]) -> dict[str, pd.Series]:
    """Market-level scalars broadcast to all rows of a day (PIT)."""
    days = df["day"].drop_duplicates().sort_values()
    idx = pd.Index(days, name="date")
    # IMOEX scalars on imoex calendar, then reindex to panel days
    imoex_ret5 = imoex[5].reindex(idx).astype(float)
    imoex_ret21 = imoex[21].reindex(idx).astype(float)
    imoex_sig20 = _imoex_vol20(imoex).reindex(idx).astype(float)

    # cross-sectional dispersion / breadth from ret_21 / ret_1 over eligible
    ret21 = df["ret_21"] if "ret_21" in df.columns else _gpc(df, "close", 21)
    ret1 = df["ret_1"] if "ret_1" in df.columns else _gpc(df, "close", 1)
    wide_r21 = _wide_by_day(df, ret21)
    wide_r1 = _wide_by_day(df, ret1)
    elig_w = _wide_by_day(df, df["eligible"].astype(float))
    n_elig = elig_w.sum(axis=1)
    mu = wide_r21.mean(axis=1)
    sd = wide_r21.std(axis=1, ddof=0).replace(0, np.nan)
    z = (wide_r21 - mu.values[:, None]) / sd.values[:, None]
    disp = z.abs().mean(axis=1)
    breadth = (wide_r1 > 0).mean(axis=1)

    # IMOEX turnover: day-total VALUE / rolling-mean252 of day-total VALUE
    total_v = df.groupby("day", sort=True)["value"].sum()
    total_v = total_v.reindex(idx)
    turnover = _safe_div(total_v, total_v.rolling(252, min_periods=126).mean())
    n_elig_ser = n_elig.reindex(idx).astype(float)

    out = {
        "imoex_ret5": imoex_ret5,
        "imoex_ret21": imoex_ret21,
        "imoex_sig20": imoex_sig20,
        "xsec_disp": disp.reindex(idx),
        "breadth": breadth.reindex(idx),
        "imoex_turnover": turnover,
        "_n_eligible_day": n_elig_ser,
    }
    return out


def _wide_by_day(df: pd.DataFrame, values: pd.Series) -> pd.DataFrame:
    """One column per secid on a day grid; rows sorted by day, cols sorted."""
    tmp = pd.DataFrame({"day": df["day"].values, "secid": df["secid"].values,
                        "v": values.to_numpy()})
    w = tmp.pivot(index="day", columns="secid", values="v")
    return w.sort_index().sort_index(axis=1)


# ---------------------------------------------------------------------------
# daily features
# ---------------------------------------------------------------------------
def _compute_daily_features(df: pd.DataFrame,
                            imoex: dict[int, pd.Series]) -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    close = df["close"]
    open_ = df["open"]

    # base return series
    ret: dict[int, pd.Series] = {}
    for h in (1, 2, 3, 5, 10, 21, 42, 63):
        ret[h] = _gpc(df, "close", h)
    ret1 = ret[1]
    logc = _log(close)
    lr1 = _gdiff(df, logc)  # daily log return

    # ---- mom ----
    for h in (1, 2, 3, 5, 10, 21, 42, 63):
        out[f"ret_{h}"] = ret[h]
    for h in (1, 2, 3, 5, 10, 21, 63):
        mkt = imoex[h]
        out[f"mkt_ret_{h}"] = ret[h] - df["day"].map(mkt)
    out["ret_12_1"] = _safe_div(_gshift(df, "close", 21), _gshift(df, "close", 252)) - 1.0
    out["ret_6_1"] = _safe_div(_gshift(df, "close", 21), _gshift(df, "close", 126)) - 1.0

    # ---- onin ----
    prev_close = _gshift(df, "close", 1)
    on = _safe_div(open_, prev_close) - 1.0
    id_ = _safe_div(close, open_) - 1.0
    out["on"] = on
    out["id"] = id_
    out["on5"] = np.expm1(_rol(df, np.log1p(on.where(on > -1.0)), 5, 3, "sum"))
    out["on21"] = np.expm1(_rol(df, np.log1p(on.where(on > -1.0)), 21, 12, "sum"))
    out["id5"] = np.expm1(_rol(df, np.log1p(id_.where(id_ > -1.0)), 5, 3, "sum"))
    out["id21"] = np.expm1(_rol(df, np.log1p(id_.where(id_ > -1.0)), 21, 12, "sum"))
    out["onid_ratio"] = out["on21"] - out["id21"]
    out["on5_on21_diff"] = out["on5"] - out["on21"]

    # ---- liq ----
    value = df["value"]
    ln_value = _log(value)
    numtrades = df["numtrades"]
    ln_nt = _log(numtrades)
    out["ln_value"] = ln_value
    out["numtrades_ln"] = ln_nt
    for w in (20, 60, 252):
        out[f"value_z{w}"] = _zscore(ln_value, _rol(df, ln_value, w, max(6, w // 3), "mean"),
                                     _rol(df, ln_value, w, max(6, w // 3), "std", ddof=0))
    for w in (20, 60):
        out[f"numtrades_z{w}"] = _zscore(ln_nt, _rol(df, ln_nt, w, max(6, w // 3), "mean"),
                                         _rol(df, ln_nt, w, max(6, w // 3), "std", ddof=0))
    amihud_d = ret1.abs() / value.where(value > 0)
    for w in (5, 10, 21, 63):
        out[f"amihud_{w}"] = _rol(df, amihud_d, w, max(3, w // 2), "mean")
    out["turnover_proxy"] = _safe_div(value, _rol(df, "value", 252, 126, "mean"))
    out["vwap_dev"] = _safe_div(close, df["waprice"]) - 1.0

    # ---- risk ----
    out["vol20"] = _rol(df, lr1, 20, 12, "std", ddof=1)
    out["vol63"] = _rol(df, lr1, 63, 40, "std", ddof=1)
    out["vol_ratio_20_63"] = _safe_div(out["vol20"], out["vol63"])
    out["max21"] = _rol(df, ret1, 21, 15, "max")
    out["min21"] = _rol(df, ret1, 21, 15, "min")
    out["skew21"] = _rol(df, ret1, 21, 15, "skew")
    out["skew63"] = _rol(df, ret1, 63, 40, "skew")
    out["kurt21"] = _rol(df, ret1, 21, 15, "kurt")
    out["kurt63"] = _rol(df, ret1, 63, 40, "kurt")
    lnhl = np.log(df["high"].where(df["high"] > 0)
                  / df["low"].where(df["low"] > 0)) ** 2
    with np.errstate(invalid="ignore"):
        out["parkinson20"] = np.sqrt(
            _rol(df, lnhl, 20, 12, "mean") / (4.0 * np.log(2.0)))
        gk = 0.5 * np.log(df["high"] / df["low"]) ** 2 - (
            2.0 * np.log(2.0) - 1.0) * np.log(df["close"] / df["open"]) ** 2
        out["gkm20"] = np.sqrt(_rol(df, gk, 20, 12, "mean").clip(lower=0.0))
        out["gkm63"] = np.sqrt(_rol(df, gk, 63, 40, "mean").clip(lower=0.0))
        neg = np.where(lr1 < 0, lr1 * lr1, 0.0)   # downside semi-deviation
        out["semivol"] = np.sqrt(_rol(df, neg, 63, 40, "mean"))
    out["range21"] = _rol(df, (df["high"] - df["low"]) / close, 21, 15, "mean")
    out["range63"] = _rol(df, (df["high"] - df["low"]) / close, 63, 40, "mean")
    past_max = _gshift(df, _rol(df, logc, 21, 5, "max"), 1)   # per-secid PIT
    out["maxdd21"] = logc - past_max.where(past_max.notna())

    # ---- pos ----
    rmax = {w: _rol(df, "close", w, w, "max") for w in (5, 21, 63, 126, 252)}
    rmin = {w: _rol(df, "close", w, w, "min") for w in (10, 21, 63, 126, 252)}
    sma = {w: _rol(df, "close", w, w, "mean") for w in (5, 21, 63)}
    out["closeloc21"] = _safe_div(close - rmin[21], rmax[21] - rmin[21]).clip(0.0, 1.0)
    out["closeloc63"] = _safe_div(close - rmin[63], rmax[63] - rmin[63]).clip(0.0, 1.0)
    out["near126"] = _safe_div(close, rmax[126])
    out["near252"] = _safe_div(close, rmax[252])
    out["mad5"] = _safe_div(close, sma[5]) - 1.0
    out["mad21"] = _safe_div(close, sma[21]) - 1.0
    out["mad63"] = _safe_div(close, sma[63]) - 1.0
    out["rngpos52"] = _safe_div(close - rmin[252], rmax[252] - rmin[252]).clip(0.0, 1.0)
    out["trend21_63"] = _safe_div(sma[21], sma[63]) - 1.0
    out["dist_hi5"] = _safe_div(close, rmax[5]) - 1.0
    out["dist_hi21"] = _safe_div(close, rmax[21]) - 1.0
    out["dist_lo10"] = _safe_div(close, rmin[10]) - 1.0
    out["dist_lo21"] = _safe_div(close, rmin[21]) - 1.0
    out["slope21"] = _slope_21(df, logc)

    # ---- gap (daily part; 1m part is added separately) ----
    out["gap"] = on
    gap_px = open_ - prev_close
    denom = gap_px.abs()
    fill = _safe_div(close - open_, gap_px).clip(-2.0, 3.0)
    out["gap_fill"] = fill.where(denom > TINY, 0.0)
    out["id_daily"] = id_
    out["intraday_range"] = _safe_div(df["high"] - df["low"], close)
    out["gap_vs_range"] = (
        _safe_div(out["gap"], out["intraday_range"]).clip(-5.0, 5.0)
        .where(out["intraday_range"].abs() > TINY, np.nan))
    return out


def _slope_21(df: pd.DataFrame, logc: pd.Series) -> pd.Series:
    """OLS slope of log-price vs group-position over trailing 21 rows (PIT)."""
    x = df.groupby("secid", sort=False).cumcount().astype(float)
    n = 21
    minp = 12
    Sx = _rol(df, x, n, minp, "sum")
    Sy = _rol(df, logc, n, minp, "sum")
    Sxx = _rol(df, x * x, n, minp, "sum")
    Sxy = _rol(df, x * logc, n, minp, "sum")
    m = _rol(df, pd.Series(1.0, index=df.index), n, minp, "sum")
    denom = (Sxx - Sx * Sx / m).where((Sxx - Sx * Sx / m).abs() > TINY)
    return (Sxy - Sx * Sy / m) / denom


# ---------------------------------------------------------------------------
# 1m features
# ---------------------------------------------------------------------------
def _compute_1m_features(df: pd.DataFrame, lake_1m: str | Path,
                         restrict_secids: Sequence[str] | None,
                         debug_days: Sequence[str | pd.Timestamp] | None,
                         ) -> dict[str, pd.Series]:
    """Per-(secid, day) 1m features from canonical ``<lake>/<SECID>/1m.parquet``.

    Only bars with ``begin`` in ``[D 00:00 UTC, D + 16:05 UTC)`` are used
    (evening-session bars excluded).  Returns dict name -> long Series aligned
    on the DataFrame index (NaN for name/day without 1m data).
    """
    lake = Path(lake_1m)
    days_set = None
    if debug_days is not None:
        days_set = {pd.Timestamp(d).normalize() for d in debug_days}

    meta = df[["secid", "day"]].copy()
    day_level: dict[str, pd.Series] = {c: [] for c in (
        "ret30_first", "rng30_first", "mid_rev", "share_first30", "share_last30",
        "vwdev1m", "signed_vol_share", "poc_dist", "hhi30", "imb_close")}
    idx_sec: list[str] = []
    idx_day: list[pd.Timestamp] = []

    secids = sorted(df["secid"].unique())
    for sec in secids:
        path = lake / str(sec) / "1m.parquet"
        if not path.exists():
            continue
        try:
            bars = pd.read_parquet(path)
        except Exception:  # pragma: no cover - corrupt file
            continue
        if "begin" not in bars.columns:
            continue
        b = pd.to_datetime(bars["begin"], utc=True)
        if b.dt.tz is None:
            b = b.dt.tz_localize("UTC")
        bars = bars.copy()
        bars["begin"] = b
        date = b.dt.normalize()
        cutoff = date + pd.Timedelta(hours=16, minutes=5)
        pit = b < cutoff          # strict: begin < D + 16:05 UTC
        bars = bars[pit]
        date = date[pit]
        day_key = date.dt.tz_localize(None)  # exchange day as naive date (== panel day)
        for dkey, g in bars.groupby(day_key, sort=True):
            if days_set is not None and dkey not in days_set:
                continue
            feats = _day_1m_features(g)  # dict of raw 1m feats (may be NaN)
            idx_sec.append(sec)
            idx_day.append(dkey)
            for c, v in feats.items():
                day_level[c].append(v)

    index = pd.MultiIndex.from_arrays([idx_sec, idx_day], names=["secid", "day"])
    dt = pd.DataFrame(
        {c: pd.Series(vals, index=index, dtype="float64")
         for c, vals in day_level.items()})
    dt = dt.reset_index()
    dt["day"] = pd.to_datetime(dt["day"]).dt.normalize()

    # align long series onto the panel index (NaN for rows without coverage)
    out: dict[str, pd.Series] = {}
    joined = meta.merge(dt, on=["secid", "day"], how="left", sort=False)
    for c in day_level:
        out[c] = pd.Series(joined[c].to_numpy(), index=df.index, dtype="float64")
    return out


def _day_1m_features(g: pd.DataFrame) -> dict[str, float]:
    """1m features for a single (secid, day) window of PIT bars.

    ``g`` is sorted by ``begin``.  Returns NaN dict when too few bars.
    """
    n = len(g)
    if n < MIN_BARS_1M:
        return {c: np.nan for c in (
            "ret30_first", "rng30_first", "mid_rev", "share_first30",
            "share_last30", "vwdev1m", "signed_vol_share", "poc_dist", "hhi30",
            "imb_close")}
    o = g["open"].to_numpy(dtype=float)
    h = g["high"].to_numpy(dtype=float)
    l = g["low"].to_numpy(dtype=float)
    c = g["close"].to_numpy(dtype=float)
    v = g["volume"].to_numpy(dtype=float)
    t0 = g["begin"].iloc[0]
    tmin = (g["begin"] - t0).dt.total_seconds().to_numpy() / 60.0
    total_v = float(v.sum())

    first30 = tmin < 30.0
    last30 = tmin >= (tmin.max() - 30.0)
    last5 = tmin >= (tmin.max() - 5.0)

    def _safe(ret: float) -> float:
        return float(ret) if np.isfinite(ret) else np.nan

    out: dict[str, float] = {}
    if first30.any():
        out["ret30_first"] = _safe(c[first30][-1] / o[0] - 1.0)
        out["rng30_first"] = _safe((h[first30].max() - l[first30].min()) / o[0])
    else:
        out["ret30_first"] = np.nan
        out["rng30_first"] = np.nan
    if total_v > 0:
        out["share_first30"] = _safe(v[first30].sum() / total_v) if first30.any() else np.nan
        out["share_last30"] = _safe(v[last30].sum() / total_v) if last30.any() else np.nan
        out["imb_close"] = _safe(v[last5].sum() / total_v) if last5.any() else np.nan
        tp = (h + l + c) / 3.0
        vwap = float((tp * v).sum() / total_v)
        out["vwdev1m"] = _safe(c[-1] / vwap - 1.0)
        sc = np.diff(np.insert(c, 0, c[0]))
        sign = np.sign(sc)
        out["signed_vol_share"] = _safe(float((sign * v).sum() / total_v))
        imax = int(np.argmax(v))
        price_poc = tp[imax]
        out["poc_dist"] = _safe(abs(c[-1] - price_poc) / c[-1])
        buckets = (tmin / 30.0).astype(int)
        shares = np.zeros(buckets.max() + 1)
        np.add.at(shares, buckets, v / total_v)
        out["hhi30"] = _safe(float((shares ** 2).sum()))
    else:
        out["share_first30"] = out["share_last30"] = out["imb_close"] = np.nan
        out["vwdev1m"] = out["signed_vol_share"] = out["poc_dist"] = out["hhi30"] = np.nan
    mid = tmin <= (tmin.max() - 30.0)
    if mid.any() and (tmin.max() > 30.0):
        out["mid_rev"] = _safe(c[-1] / c[mid][-1] - 1.0)
    else:
        out["mid_rev"] = np.nan
    return out


def _own_history_z(df: pd.DataFrame, col: str, w: int, minp: int) -> pd.Series:
    """Own-history z-score of a per-(secid, day) column (PIT rolling)."""
    mu = _rol(df, col, w, minp, "mean")
    sd = _rol(df, col, w, minp, "std", ddof=0)
    return _zscore(df[col], mu, sd)
