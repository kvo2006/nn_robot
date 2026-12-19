"""D2 features — PLAN-20261219s (pre-reg T-20261219-63, «Признаки и таргеты под зоны D1»).

Builds the frozen :data:`FEATURE_NAMES` panel (37 columns) over the **153u**
hourly obs-grid — **one row per valid hourly bar** of the input ``hourly`` cache
(``.tmp/hg_hourly_300.parquet``: 153 names, 2019-01-03…2025-04-23, `test`
≥ 2025-04-24 is never read — asserted).  The row index is a MultiIndex
``(secid, day, hour)`` sorted lexicographically; columns are exactly
:data:`FEATURE_NAMES` in order; dtype float (NaN allowed).

PIT contract (frozen in the pre-reg): every feature is computable at the close
of slot ``s`` using only data with ``begin <= end-of-hour of s`` (the 1m bucket
is the MSK wall-clock hour of the 1m ``begin``; a 1m bar beginning at/after
``h+1:00`` belongs to slot ``h+1``, so it can never change a feature at slot
``h``).  Details:

* 1m microstructure (rv/skew/kurt/jumps/active-minute density) is bucketed by
  the MSK hour of the 1m ``begin`` and aggregated *within* the bucket (returns
  = differences of consecutive 1m closes inside the same MSK hour).
* own-bar rollings (``vol_z``/``val_z`` over ``VOLZ_WINDOW=200`` own bars,
  ``VOLZ_MINP=50``) are backward-only along each name's own-bar sequence
  (rolling windows end at the current own bar; no future values).
* IMOEX 20d return is shifted 1 trading day (``ret20`` as of the previous IMOEX
  trading day, as-of mapped onto the panel day calendar — exactly the D0
  ``_immoex_pit`` convention); the quartile bins are computed over the panel
  window pit values (D0 parity, `test` excluded).
* dividend / expiration windows are measured in TRADING days via
  ``panel.day_idx``: ex = ``last_buy_date + 1 day`` mapped to the first panel
  trading day ≥ ex; expiration = the current calendar month's 3rd Thursday.
* cross-sectional percentile ranks (0..1) are per slot over the slot-valid
  names; sector demeaning applies to ``SECTOR_MAP_40`` names only.

Every feature is derived from data strictly at/before the slot close; no RNG,
stable sort keys only, deterministic (``canon == RERUN``).  CPU/I/O only — no
GPU.  The signature :func:`build_feature_frame` is the **frozen contract**
consumed by the parallel dataset builder ``hg_d2_dataset.py`` — do not change
it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from nn_robot.data.hg_d0_stats import (
    D0_COST_BP_RT,                    # 14.5 bp round-trip (re-used by targets)
    HOUR_LABELS,                       # MSK hour -> session label
    SECTOR_GROUPS,                     # 6 static sector groups
    SECTOR_MAP_40,                     # 40u -> sector (static, diagnostic)
    VOLZ_WINDOW,                       # own-bar roll window for vol_z/val_z
    VOLZ_MINP,                         # own-bar roll min periods
    first_of_day_mask,
    own_hourly_returns,
    own_prev_close,
)
from nn_robot.data.hg_hourly import VAL_END
from nn_robot.data.options_implied import SHARE_TO_ASSETCODE
from nn_robot.signal.hg_hourly_judge import HourlyPanel

# ---------------------------------------------------------------------------
# frozen feature list (pre-reg T-20261219-63; names/order == feature_names.json)
# ---------------------------------------------------------------------------

FEATURE_NAMES: list[str] = [
    # 1m microstructure (MSK-hour buckets from candles/<SECID>/1m.parquet)
    "rv_1m", "skew_1m", "kurt_1m", "jump_max_1m", "jump_n_3sig",
    "vwap_dev", "active_min_density", "range_pos", "hour_dir",
    "ret_intraday", "log_value",
    # own-bar (hourly cache, rolling backward only)
    "ret_1h", "ret_overnight", "vol_z", "val_z", "hour_int",
    "hour_MORN", "hour_OPEN", "hour_MID", "hour_PM", "hour_CLOSE", "hour_EVE",
    # market / residual / cross-sectional ranks
    "imx_ret20_pit", "imx_ret20_q", "ret_xs_mkt", "ret_xs_sector",
    "rank_ret_1h", "rank_vwap_dev", "rank_vol_z",
    # events / calendar / coverage
    "days_to_div", "div_pre_window", "div_ex_day",
    "days_to_exp", "exp_window",
    "sector_id", "sector_cov", "opts_cov",
]

HOUR_LABEL_ORDER = ("MORN", "OPEN", "MID", "PM", "CLOSE", "EVE")

# PIT / geometry parameters (frozen; pre-reg D2)
MSK_OFFSET_H = 3                # MSK = UTC+3 (as in the hourly entry table)
MINUTES_PER_HOUR = 60
_DAY_US = 86_400_000_000        # microseconds per day (D0 `_dord` convention)
_SLOT_KEY_MUL = 1000            # sparse (day_ord, hour) key multiplier
DIV_PRE_LO, DIV_PRE_HI = 1, 5   # H-div-pre zone: days_to_div in [1, 5]
EXP_WIN_DAYS = 3                # expiration window: |days_to_exp| <= 3
IMX_RET20_WIN = 20              # IMOEX 20d return window

_EPS = 1e-12

# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _dord(ts: Any) -> int:
    """Trading-day ordinal (days since epoch) of a date-like value."""
    return int(np.datetime64(pd.Timestamp(ts).date(), "D").astype("int64"))


def _ordarr(x: np.ndarray) -> np.ndarray:
    """Microsecond datetime64 array -> days-since-epoch int64 array."""
    return np.asarray(x, dtype="datetime64[us]").astype("int64") // _DAY_US


def _third_thursday(year: int, month: int) -> pd.Timestamp:
    """Third Thursday of ``(year, month)`` (deterministic; D0 parity)."""
    start = pd.Timestamp(year, month, 1)
    for dd in range(14, 21):                # calendar days 15..21
        ts = start + pd.Timedelta(days=dd)
        if ts.weekday() == 3:
            return ts
    raise AssertionError(f"no 3rd Thursday in {year}-{month:02d}")


def _fold_apply(X: np.ndarray, fn) -> np.ndarray:
    """Apply ``fn`` to each column's own (finite) subsequence and scatter back.

    Identical semantics to ``hg_d0_stats._own_mapped``: per name, the rolling/
    transform is evaluated over the name's own-bar sequence (missing slots
    skipped) and the result is placed back at the valid bars.
    """
    X = np.asarray(X, dtype=float)
    n, m = X.shape
    out = np.full((n, m), np.nan)
    for j in range(m):
        col = X[:, j]
        own = np.flatnonzero(np.isfinite(col))
        if len(own) == 0:
            continue
        out[own, j] = fn(col[own])
    return out


def _own_z(X: np.ndarray, window: int, minp: int) -> np.ndarray:
    """Own-bar z-score of ``log(max(X, 1e-9))`` over a backward rolling window."""
    logx = np.log(np.maximum(np.asarray(X, dtype=float), 1e-9))
    mean = _fold_apply(logx, lambda x: pd.Series(x).rolling(window, minp).mean().to_numpy())
    std = _fold_apply(logx, lambda x: pd.Series(x).rolling(window, minp).std().to_numpy())
    return (logx - mean) / (std + _EPS)


def _slot_pct_rank(A: np.ndarray) -> np.ndarray:
    """Per-slot cross-sectional percentile rank in [0, 1] (valid names only)."""
    out = np.full_like(np.asarray(A, dtype=float), np.nan)
    for s in range(A.shape[0]):
        row = out[s]
        vals = np.asarray(A[s], dtype=float)
        fin = np.isfinite(vals)
        k = int(fin.sum())
        if k == 0:
            continue
        if k == 1:
            row[fin] = 0.0
            continue
        r = rankdata(vals[fin])                 # average ranks, 1..k
        row[fin] = (r - 1.0) / (k - 1.0)
    return out


def _coords(h: pd.DataFrame, panel: HourlyPanel) -> tuple[np.ndarray, np.ndarray]:
    """Map every row of ``h`` to its ``(slot_row, name_col)`` panel cell."""
    day_ord = _ordarr(pd.to_datetime(h["day"]).to_numpy(dtype="datetime64[us]"))
    hourv = h["hour"].to_numpy(dtype=np.int64)
    slot_of: dict[int, int] = {}
    for s in range(panel.n):
        key = int(_ordarr(np.array([pd.Timestamp(panel.slot_day[s]).normalize()]))[0]) \
            * _SLOT_KEY_MUL + int(panel.slot_hour[s])
        slot_of[key] = s
    secid_idx = {sid: j for j, sid in enumerate(panel.secids)}
    missing = sorted(set(h["secid"].astype(str).unique()) - set(panel.secids))
    if missing:
        raise ValueError(f"hourly rows for secids not in panel: {missing[:10]}")
    keys = day_ord * _SLOT_KEY_MUL + hourv
    ri = np.array([slot_of.get(int(k), -1) for k in keys], dtype=np.int64)
    ci = np.array([secid_idx[sid] for sid in h["secid"].astype(str)], dtype=np.int64)
    if int((ri < 0).sum()):
        raise ValueError("hourly contains (day, hour) slots absent from panel")
    return ri, ci


# ---------------------------------------------------------------------------
# per-name 1m microstructure (MSK hour buckets, one pass per file)
# ---------------------------------------------------------------------------


def _empty_bucket_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=["rv_1m", "skew_1m", "kurt_1m", "jump_max_1m", "jump_n_3sig",
                 "active_min_density"],
        index=pd.MultiIndex.from_arrays([np.array([], dtype=np.int64),
                                         np.array([], dtype=np.int64)],
                                        names=["day_ord", "hour"]),
    )


def _name_1m_features(c: pd.DataFrame, val_dord: int) -> pd.DataFrame:
    """Within-hour 1m microstructure for ONE secid (all buckets ≤ ``val_dord``).

    ``c`` carries ``begin`` (UTC), ``close``, ``volume``.  A bucket is the MSK
    wall-clock hour of the 1m ``begin``; only rows with ``begin < end-of-hour``
    (= the hour of ``begin``) contribute — a bar at ``h+1:00`` belongs to hour
    ``h+1``.  In-bucket log-returns are differences of consecutive 1m closes
    whose bars are inside the SAME hour.  Returns a frame indexed by
    ``(day_ord, hour)``.
    """
    if c is None or len(c) == 0:
        return _empty_bucket_frame()
    dex = pd.to_datetime(c["begin"], utc=True) + pd.Timedelta(hours=MSK_OFFSET_H)
    msk_hour = dex.dt.hour.to_numpy(dtype=np.int64)          # MSK wall-clock hour
    msk_min = (dex.dt.hour * 60 + dex.dt.minute).to_numpy(dtype=np.int64)
    day_na = dex.dt.normalize().dt.tz_localize(None)         # naive MSK midnight
    day_ord = _ordarr(day_na.to_numpy(dtype="datetime64[us]"))
    closes = c["close"].to_numpy(float)
    vols = c["volume"].to_numpy(float)
    keep = (day_ord <= val_dord) & np.isfinite(closes) & np.isfinite(vols)
    if not bool(np.any(keep)):
        return _empty_bucket_frame()
    day_ord = day_ord[keep]
    msk_hour = msk_hour[keep]
    msk_min = msk_min[keep]
    close = closes[keep]
    volume = vols[keep]

    tkey = day_ord * 60 * 24 + msk_min
    order = np.argsort(tkey, kind="stable")
    day_ord = day_ord[order]
    msk_hour = msk_hour[order]
    msk_min = msk_min[order]
    close = close[order]
    volume = volume[order]
    bucket = day_ord * _SLOT_KEY_MUL + msk_hour

    # in-bucket log-close differences (first bar of each hour has no left
    # neighbour inside the hour -> dropped; boundary diffs across hours too)
    lc = np.log(np.maximum(close, 1e-12))
    diff_all = np.diff(lc)
    same_bucket = np.diff(bucket) == 0
    bdx = bucket[1:][same_bucket]
    dx = diff_all[same_bucket]
    if len(dx) == 0:
        return _empty_bucket_frame()
    adx = np.abs(dx)

    ddx = pd.DataFrame({"bucket": bdx, "dx": dx, "adx": adx})
    ddx["x2"] = ddx["dx"] ** 2
    ddx["x3"] = ddx["dx"] ** 3
    ddx["x4"] = ddx["dx"] ** 4
    g = ddx.groupby("bucket")
    n = g.size().astype(float)
    s1 = g["dx"].sum()
    s2 = g["x2"].sum()
    s3 = g["x3"].sum()
    s4 = g["x4"].sum()
    mx = g["adx"].max()

    # active minute density: distinct MSK minutes of the hour with volume > 0
    act = np.zeros(len(n), dtype=float)
    if bool(np.any(volume > 0)):
        dact = pd.DataFrame({"bucket": bucket, "volume": volume, "minute": msk_min})
        dact = dact[dact["volume"] > 0][["bucket", "minute"]]
        if len(dact):
            pairs = np.unique(dact.to_numpy(dtype=np.int64), axis=0)
            act_df = pd.DataFrame({"bucket": pairs[:, 0]}).groupby("bucket").size()
            act = act_df.reindex(n.index).fillna(0.0).to_numpy(float)

    st = pd.concat([n.rename("n"), s1.rename("s1"), s2.rename("s2"),
                    s3.rename("s3"), s4.rename("s4"), mx.rename("mx")], axis=1)
    nn = st["n"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        m2 = st["s2"].to_numpy(float) - st["s1"].to_numpy(float) ** 2 / nn
        m3 = (st["s3"].to_numpy(float)
              - 3 * st["s1"].to_numpy(float) * st["s2"].to_numpy(float) / nn
              + 2 * st["s1"].to_numpy(float) ** 3 / nn ** 2)
        m4 = (st["s4"].to_numpy(float)
              - 4 * st["s1"].to_numpy(float) * st["s3"].to_numpy(float) / nn
              + 6 * st["s1"].to_numpy(float) ** 2 * st["s2"].to_numpy(float)
              / nn ** 2
              - 3 * st["s1"].to_numpy(float) ** 4 / nn ** 3)
        den = np.where(nn >= 2, nn - 1, np.nan)
        var = np.where(nn >= 2, m2 / den, np.nan)
        rv = np.sqrt(np.maximum(var, 0.0))           # sample σ (ddof=1), log units
        skew = np.where(nn >= 3,
                        (nn / ((nn - 1) * (nn - 2))) * m3 / rv ** 3, np.nan)
        kurt = np.where(nn >= 4,
                        (nn * (nn + 1) / ((nn - 1) * (nn - 2) * (nn - 3)))
                        * m4 / rv ** 4
                        - 3 * (nn - 1) ** 2 / ((nn - 2) * (nn - 3)), np.nan)
        rv_bp = rv * 1e4
        # jumps above 3σ of the same hour (per-bucket threshold)
        rv_of_row = pd.Series(rv, index=st.index).reindex(ddx["bucket"])
        thr = (3.0 * rv_of_row).to_numpy(float)
        isj = np.isfinite(ddx["dx"].to_numpy(float)) & (ddx["adx"].to_numpy(float) > thr)
        j3 = ddx[isj].groupby("bucket").size().reindex(st.index).fillna(0.0)
        j3 = j3.where(pd.Series(np.isfinite(rv), index=st.index))

    out = pd.DataFrame({
        "rv_1m": rv_bp,
        "skew_1m": skew,
        "kurt_1m": kurt,
        "jump_max_1m": mx.to_numpy(float) * 1e4,
        "jump_n_3sig": j3.to_numpy(float),
        "active_min_density": act / MINUTES_PER_HOUR,
    }, index=st.index)
    bk = st.index.to_numpy(dtype=np.int64)
    out.index = pd.MultiIndex.from_arrays(
        [bk // _SLOT_KEY_MUL, bk % _SLOT_KEY_MUL], names=["day_ord", "hour"])
    return out


# ---------------------------------------------------------------------------
# day-level PIT panels (IMOEX / dividends / expiration / coverage)
# ---------------------------------------------------------------------------


def _imx_pit_day(panel: HourlyPanel, imoex_daily: Any) -> tuple[np.ndarray, np.ndarray]:
    """(day-)level IMOEX-20d PIT value and quartile over the panel trading days.

    ``imoex_daily`` is a DataFrame with ``TRADEDATE``/``CLOSE`` or a path to a
    parquet with those columns.  ``ret20`` = ``CLOSE.pct_change(20)`` (shift-1:
    the value known at the start of the day = computed from closes ≤ previous
    IMOEX trading day), as-of mapped onto the panel trading-day calendar.
    Quartile bins are computed over the panel-window pit values (D0 parity).
    """
    days = sorted({pd.Timestamp(d).date() for d in set(panel.slot_day)})
    n_days = len(days)
    tord = np.array([_dord(d) for d in days], dtype=np.int64)
    empty = (np.full(n_days, np.nan), np.full(n_days, np.nan))
    if imoex_daily is None:
        return empty
    if isinstance(imoex_daily, (str, Path)):
        im = pd.read_parquet(Path(imoex_daily))
    else:
        im = imoex_daily
    if im is None or len(im) == 0:
        return empty
    im = im.copy()
    im["day"] = pd.to_datetime(im["TRADEDATE"])
    im = im.sort_values("day").reset_index(drop=True)
    imord = _ordarr(im["day"].to_numpy(dtype="datetime64[us]"))
    cls = im["CLOSE"].to_numpy(float)
    ret20 = np.full(len(im), np.nan)
    if len(im) > IMX_RET20_WIN:
        ret20[IMX_RET20_WIN:] = cls[IMX_RET20_WIN:] / cls[:-IMX_RET20_WIN] - 1.0
    pit_im = np.full(len(im), np.nan)
    pit_im[1:] = ret20[:-1]                      # shift(1): value known one day later
    idx = np.searchsorted(imord, tord, side="right") - 1
    ok = idx >= 0
    pit = np.full(n_days, np.nan)
    pit[ok] = pit_im[np.clip(idx, 0, None)][ok]
    qv = np.full(n_days, np.nan)
    q = np.nanquantile(pit, [0.25, 0.5, 0.75])
    if np.isfinite(q).all():
        gd = ok & np.isfinite(pit)
        qv[gd] = np.digitize(pit[gd], q) + 1.0
    return pit, qv


def _div_day(panel: HourlyPanel, div_src: Any,
             tord: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(day × name) dividend window arrays (trading-day distances).

    ex = ``last_buy_date`` + 1 day mapped to the first panel trading day ≥ ex
    (announcement PIT caveat is recorded in the manifest, not modelled here —
    D0 parity).  Returns ``(days_to_div, div_pre_window, div_ex_day)``.
    """
    n_days = len(tord)
    m = panel.m
    dd = np.full((n_days, m), np.nan)
    if div_src is None:
        return dd, np.zeros((n_days, m)), np.zeros((n_days, m))
    if isinstance(div_src, (str, Path)):
        dv = pd.read_parquet(Path(div_src))
    else:
        dv = div_src
    if dv is None or len(dv) == 0:
        return dd, np.zeros((n_days, m)), np.zeros((n_days, m))
    dv = dv.copy()
    dv["secid"] = dv["secid"].astype(str)
    ranks = np.arange(n_days, dtype=np.int64)
    for j, sid in enumerate(panel.secids):
        sub = dv[dv["secid"] == sid]
        if len(sub) == 0:
            continue
        ex = pd.to_datetime(sub["last_buy_date"]) + pd.Timedelta(days=1)
        ex = ex[ex.notna()]                      # drop NaT/non-dates (e.g. None)
        if len(ex) == 0:
            continue
        ex_ord = _ordarr(ex.to_numpy(dtype="datetime64[us]"))
        er = np.searchsorted(tord, ex_ord, side="left")
        er = np.unique(er[er < n_days])
        if len(er) == 0:
            continue
        pos = np.searchsorted(er, ranks, side="left")
        ahead = pos < len(er)
        dd[:, j] = np.where(ahead, er[np.clip(pos, 0, len(er) - 1)] - ranks, np.nan)
    pre = np.where((dd >= DIV_PRE_LO) & (dd <= DIV_PRE_HI), 1.0, 0.0)
    exd = np.where(dd == 0, 1.0, 0.0)
    return dd, pre, exd


def _exp_day(panel: HourlyPanel, tord: np.ndarray,
             dates: list) -> tuple[np.ndarray, np.ndarray]:
    """(day-)level distance to the current month's 3rd Thursday (trading days)."""
    n_days = len(tord)
    dexp = np.full(n_days, np.nan)
    for i, d in enumerate(dates):
        ts = pd.Timestamp(d)
        exp3 = _third_thursday(ts.year, ts.month)
        r = int(np.searchsorted(tord, _dord(exp3), side="left"))
        dexp[i] = float(r - i) if r < n_days else float(n_days - i)
    ewin = np.where(np.abs(dexp) <= EXP_WIN_DAYS, 1.0, 0.0)
    return dexp, ewin


# ---------------------------------------------------------------------------
# the frozen entry point
# ---------------------------------------------------------------------------


def build_feature_frame(hourly: pd.DataFrame, panel: HourlyPanel,
                        candles_root: str | Path,
                        imx_daily: pd.DataFrame | str | Path | None,
                        div_path: str | Path | pd.DataFrame | None, *,
                        val_end=VAL_END) -> pd.DataFrame:
    """Frozen D2 feature frame over the 153u hourly obs-grid (pre-reg T-20261219-63).

    Args:
        hourly: hourly cache DataFrame (cols ``day, hour, open, close, high,
            low, value, volume, secid, ...``), one row per valid bar.
        panel: :class:`HourlyPanel` built from ``hourly`` via
            ``build_hourly_panels`` (union daily/hour slots, OHLCV/value/valid/
            day_idx/hbp/secids).
        candles_root: root ``.../candles`` containing one ``<SECID>/1m.parquet``
            per name (cols ``begin`` UTC, ``close``, ``volume``).
        imx_daily: IMOEX daily DataFrame (``TRADEDATE``/``CLOSE``) or a path to
            such a parquet; ``None`` → NaN columns.
        div_path: dividends parquet path (cols ``secid``, ``last_buy_date``) or
            DataFrame; ``None`` → NaN dividend columns.
        val_end: hard cutoff (default ``VAL_END`` = 2025-04-23); asserted.

    Returns:
        DataFrame with a sorted MultiIndex ``(secid, day, hour)``, columns
        EXACTLY ``FEATURE_NAMES``, dtype float, one row per valid bar of
        ``hourly``.  Deterministic (no RNG); CPU-only.
    """
    h = hourly.copy()
    h["day"] = pd.to_datetime(h["day"])
    if h["day"].max() > pd.Timestamp(val_end):
        raise AssertionError(
            f"hourly cache contains days > val_end ({val_end}): {h['day'].max()}")
    if set(h["secid"].astype(str).unique()) != set(panel.secids):
        raise ValueError("hourly secids do not match panel.secids")
    ri, ci = _coords(h, panel)
    n, m = int(panel.n), int(panel.m)
    C, H, Lo, Op = panel.close, panel.high, panel.low, panel.open

    feats: dict[str, np.ndarray] = {}

    # ---- own-bar features ------------------------------------------------
    ret1h = own_hourly_returns(C)
    feats["ret_1h"] = ret1h
    prev_close = own_prev_close(C)
    first = first_of_day_mask(panel)
    ov = np.full((n, m), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ov[first] = Op[first] / prev_close[first] - 1.0
    feats["ret_overnight"] = ov

    vol = np.full((n, m), np.nan)
    val = np.full((n, m), np.nan)
    vol[ri, ci] = h["volume"].to_numpy(float)
    val[ri, ci] = h["value"].to_numpy(float)
    feats["vol_z"] = _own_z(vol, VOLZ_WINDOW, VOLZ_MINP)
    feats["val_z"] = _own_z(val, VOLZ_WINDOW, VOLZ_MINP)

    # ---- bar geometry / liquidity (hourly cache) -------------------------
    with np.errstate(divide="ignore", invalid="ignore"):
        # vwap_hour = value / volume (aggregates, same as 1m Σvalue/Σvolume)
        vw = np.where((vol > 0) & (val > 0), val / np.maximum(vol, _EPS), np.nan)
        feats["vwap_dev"] = (C / vw - 1.0) * 1e4
        rng = H - Lo
        feats["range_pos"] = np.where(rng > _EPS, (C - Lo) / np.maximum(rng, _EPS), 0.0)
        feats["hour_dir"] = (C - Op) / (rng + _EPS)
        feats["ret_intraday"] = np.where(Op > 0, C / Op - 1.0, np.nan)
        feats["log_value"] = np.log1p(np.where(np.isfinite(val), val, 0.0))

    # ---- time-of-day ------------------------------------------------------
    hour_int = np.broadcast_to(
        np.asarray(panel.slot_hour, dtype=float)[:, None], (n, m)).copy()
    feats["hour_int"] = hour_int
    oh = np.zeros((n, len(HOUR_LABEL_ORDER)), dtype=float)
    for s in range(n):
        lab = HOUR_LABELS.get(str(int(panel.slot_hour[s])))
        if lab is not None:
            oh[s, HOUR_LABEL_ORDER.index(lab)] = 1.0
    for i, lab in enumerate(HOUR_LABEL_ORDER):
        feats[f"hour_{lab}"] = np.broadcast_to(oh[:, i][:, None], (n, m)).copy()

    # ---- market / residual / ranks ---------------------------------------
    xs_mkt = np.full((n, m), np.nan)
    for s in range(n):
        row = ret1h[s]
        fin = np.isfinite(row)
        if bool(fin.any()):
            xs_mkt[s] = row - float(np.nanmean(row[fin]))
    feats["ret_xs_mkt"] = xs_mkt

    sid_name = np.array([
        SECTOR_GROUPS.index(SECTOR_MAP_40[s]) + 1 if s in SECTOR_MAP_40 else 0
        for s in panel.secids], dtype=float)
    xs_sec = np.full((n, m), np.nan)
    for s in range(n):
        row = ret1h[s]
        for g in range(1, len(SECTOR_GROUPS) + 1):
            cols = np.flatnonzero((sid_name == g) & np.isfinite(row))
            if len(cols):
                mu = float(np.nanmean(row[cols]))
                xs_sec[s, cols] = row[cols] - mu
    feats["ret_xs_sector"] = xs_sec
    feats["rank_ret_1h"] = _slot_pct_rank(ret1h)
    feats["rank_vwap_dev"] = _slot_pct_rank(feats["vwap_dev"])
    feats["rank_vol_z"] = _slot_pct_rank(feats["vol_z"])

    # ---- IMOEX (shift-1 PIT) ----------------------------------------------
    tord, trading_dates = _trading_day_ord(panel)
    impit, imq = _imx_pit_day(panel, imx_daily)
    slot_di = np.asarray(panel.day_idx, dtype=np.int64)
    impit_slot = impit[slot_di]
    imq_slot = imq[slot_di]
    feats["imx_ret20_pit"] = np.broadcast_to(impit_slot[:, None], (n, m)).copy()
    feats["imx_ret20_q"] = np.broadcast_to(imq_slot[:, None], (n, m)).copy()

    # ---- events / coverage -------------------------------------------------
    dd_div, dpre, dvd = _div_day(panel, div_path, tord)
    feats["days_to_div"] = dd_div[slot_di]
    feats["div_pre_window"] = dpre[slot_di]
    feats["div_ex_day"] = dvd[slot_di]
    dexp, ewin = _exp_day(panel, tord, trading_dates)
    feats["days_to_exp"] = dexp[slot_di][:, None] * np.ones(m, dtype=float)
    feats["exp_window"] = ewin[slot_di][:, None] * np.ones(m, dtype=float)

    feats["sector_id"] = np.broadcast_to(sid_name[None, :], (n, m)).copy()
    feats["sector_cov"] = np.broadcast_to(
        np.asarray([1.0 if s in SECTOR_MAP_40 else 0.0 for s in panel.secids])[None, :],
        (n, m)).copy()
    feats["opts_cov"] = np.broadcast_to(
        np.asarray([1.0 if s in SHARE_TO_ASSETCODE else 0.0 for s in panel.secids])[None, :],
        (n, m)).copy()

    # ---- input cutoff for 1m-micro features --------------------------------
    val_dord = _dord(pd.Timestamp(val_end))
    root = Path(candles_root)
    slot_of = _slot_map(panel)
    for cnt, col in enumerate(("rv_1m", "skew_1m", "kurt_1m", "jump_max_1m",
                               "jump_n_3sig", "active_min_density")):
        feats[col] = np.full((n, m), np.nan)
    for j, sid in enumerate(panel.secids):
        p = root / sid / "1m.parquet"
        if not p.is_file():
            continue
        c = pd.read_parquet(p, columns=["begin", "close", "volume"])
        bf = _name_1m_features(c, val_dord)
        if bf.empty:
            continue
        _dot = bf.index.get_level_values("day_ord").to_numpy(dtype=np.int64)
        _hou = bf.index.get_level_values("hour").to_numpy(dtype=np.int64)
        brows = np.array([slot_of.get(int(d) * _SLOT_KEY_MUL + int(hh), -1)
                          for d, hh in zip(_dot, _hou)], dtype=np.int64)
        msk = brows >= 0
        rows = brows[msk]
        if len(rows) == 0:
            continue
        for col in bf.columns:
            feats[col][rows, j] = bf[col].to_numpy(float)[msk]

    # ---- assemble the output frame ----------------------------------------
    L = len(h)
    data = np.empty((len(FEATURE_NAMES), L), dtype=np.float64)
    for k, name in enumerate(FEATURE_NAMES):
        data[k] = feats[name][ri, ci]
    Sarr = h["secid"].astype(str).to_numpy()
    Darr = h["day"].to_numpy(dtype="datetime64[us]")
    Harr = h["hour"].to_numpy(dtype=np.int64)
    order = np.lexsort((Harr, Darr, Sarr))
    idx = pd.MultiIndex.from_arrays([Sarr[order], Darr[order], Harr[order]],
                                    names=["secid", "day", "hour"])
    return pd.DataFrame(data[:, order].T, index=idx, columns=list(FEATURE_NAMES))


def _trading_day_ord(panel: HourlyPanel) -> tuple[np.ndarray, list]:
    """Sorted panel trading-day ordinals + dates (trading-day calendar)."""
    dates = sorted({pd.Timestamp(d).date() for d in set(panel.slot_day)})
    return np.array([_dord(d) for d in dates], dtype=np.int64), dates


def _slot_map(panel: HourlyPanel) -> dict[int, int]:
    """(day_ord*1000 + hour) -> panel slot row (union-slot key)."""
    slot_of: dict[int, int] = {}
    for s in range(panel.n):
        key = int(_ordarr(np.array([pd.Timestamp(panel.slot_day[s]).normalize()]))[0]) \
            * _SLOT_KEY_MUL + int(panel.slot_hour[s])
        slot_of[key] = s
    return slot_of


__all__ = [
    "FEATURE_NAMES", "VAL_END", "D0_COST_BP_RT", "build_feature_frame",
]
