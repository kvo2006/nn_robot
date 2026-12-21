"""H2 df-h1 PIT features + targets — PLAN-20261220t (pre-reg T-20261220-69).

Builds the frozen :data:`FEATURE_NAMES` panel (62 columns) over the **153u**
hourly obs-grid — **one row per valid hourly bar** of the input ``hourly`` cache
(``.tmp/hg_hourly_300.parquet``: 153 names, 2019-01-03…2025-04-23, `test`
≥ 2025-04-24 is never read — asserted).  Row index = sorted MultiIndex
``(secid, day, hour)``; columns exactly :data:`FEATURE_NAMES` in order; float.

The **base 34 features are the canonical df-d2 features** — they are built by
importing :func:`nn_robot.data.hg_d2_features.build_feature_frame` (with the
dividend lake disabled) and selecting the non-dividend columns; this guarantees
byte-level parity with df-d2 for the shared columns (H1 OOF B0 basis).  The
three df-d2 dividend features with forward-PIT caveat (``days_to_div`` /
``div_pre_window`` / ``div_ex_day`` built on ``last_buy_date``) are **replaced**
by the PIT dividend block below.

New PIT blocks (all computable at the close of slot ``s`` from data with
``begin <= end-of-hour of s``):

* **1m microstructure (one extra pass over the 1m lake):** ``bvc_signed_vol``
  (Easley–López de Prado–O'Hara 2012 sign classification buy/sell per 1m bar
  via close-vs-open with the tick-rule carry for zero moves, volume-signed sum
  per MSK hour), ``vpin_proxy`` (|buy−sell|/(buy+sell) per hour),
  ``auc_open_vol_share``/``auc_open_ret`` (opening auction = the 1m bar at
  10:00: volume share of the 10:00–11:00 hour and its intrabar return),
  ``auc_close_vol_share``/``auc_close_ret`` (closing-auction proxy = the last
  5 1m bars of the main session (18:45–18:49, minutes 1125–1129 …) as share of
  the 18:00–19:00 hour volume and their intrabar return).  ``amihud`` =
  |ret_1h|/hourly-value (no 1m needed).  ``ret_tod_z`` = per-name per-hour-of-day
  own rolling z of the hourly return (a name's own history of that hour).
* **Cross-asset (per slot, PIT):** ``ew_mkt_ret_1h`` (slot EW mean of the hourly
  returns), ``ew_mkt_vol_z`` (rolling z of the EW market return over the slot
  axis), ``breadth`` (share of names with ret_1h>0), ``dispersion``
  (cross-sectional std of ret_1h), ``overnight_gap_z`` (per-name day-level
  rolling z of the overnight gap, broadcast to the whole (name, day)).
  IMOEX: **no hourly IMOEX source exists** (verified 2026-12-21) → the daily
  ``imx_ret20_pit``/``imx_ret20_q`` (shift-1 PIT, df-d2 convention) are kept and
  the hourly market motion is carried by the hourly EW-market proxy (recorded
  in the manifest).
* **Dividends PIT** (rule: at slot ``s`` an event is visible iff
  ``declared_date <= hidx[s]``; ex-dates are mechanics only, not features):
  ``div_days_since_decl`` (trading days since the last declared dividend;
  NaN if none), ``div_decl_yield`` (``dividend_net / close`` at the declaration
  date, the close being the name's last close on the last panel trading day ≤
  the declaration date — PIT), ``div_decl_yield_z`` (static universe
  percentile of the declared yield, D0-parity convention like ``imx_ret20_q``:
  the static rank transform is computed over all panel-window
  (≤ VAL_END) events).
* **Lag group:** backward own-bar lags 1–3 of ``ret_1h``, ``rv_1m``, ``vwap_dev``,
  ``vol_z`` (``_LAG_FEATURES``) — after-d3-order features; the d2 own-bar
  rollings themselves are backward-only (unchanged).

Every feature is derived from data strictly at/before the slot close; no RNG,
stable sort keys only, deterministic (``canon == RERUN`` ×2 in the runner).
CPU/I-O only — no GPU.

**Targets** (:data:`TARGET_NAMES`, 12) follow the H2 pre-reg: forward own-H
net close-to-close returns (minus :data:`COST_BP_RT` = 14.5 bp RT), per-slot
percentile ranks of the net H∈{4,8,24} returns, SL 2 %/TP 4 % (TP = 2×SL)
barrier outcomes over the next up-to-8/24 **own** hourly bars strictly after
the decision slot with the canonical delay-7 fill entry
(``{0=SL, 1=TP, 2=timeout}``, SL-first on a both-touch bar — ADR-0002/ADR-0045
geometry), the ``tp_before_sl``/``meta`` setup-success flags, and the
``magnitude`` label (|ret_net_h8| ≥ 1× own-bar ATR).  All labels at slot ``s``
use only bars strictly after ``s`` (no lookahead).

The split is the df-d2 canonical one (``hg_d2_dataset.split_labels``) — last
≤15 % trading days → ``val``, ``n_test=0``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from nn_robot.data import hg_d2_features as _d2
from nn_robot.data.hg_d0_stats import (
    _own_mapped,
    D0_COST_BP_RT,
    forward_own_returns,
    own_hourly_returns,
    own_prev_close,
)
from nn_robot.data.hg_hourly import VAL_END
from nn_robot.signal.hg_hourly_judge import HourlyPanel

# re-export the trading-day helpers reused from df-d2 (deterministic)
_dord = _d2._dord
_ordarr = _d2._ordarr
_coords = _d2._coords
_slot_map = _d2._slot_map
_own_z = _d2._own_z
_slot_pct_rank = _d2._slot_pct_rank
_trading_day_ord = _d2._trading_day_ord
_MSK_OFFSET_H = _d2.MSK_OFFSET_H
_SLOT_KEY_MUL = _d2._SLOT_KEY_MUL
_EPS = _d2._EPS

# ---------------------------------------------------------------------------
# frozen feature list (pre-reg T-20261220-69; order == feature_names.json)
# ---------------------------------------------------------------------------

# non-dividend df-d2 base columns (34) — canonical parity for the shared cols
_KEEP_BASE = tuple(
    c for c in _d2.FEATURE_NAMES
    if c not in ("days_to_div", "div_pre_window", "div_ex_day")
)
# the events/coverage columns re-appear at the very end of FEATURE_NAMES
_END_BLOCK = ("days_to_exp", "exp_window", "sector_id", "sector_cov", "opts_cov")
_BASE_PREFIX = tuple(c for c in _KEEP_BASE if c not in _END_BLOCK)

# new PIT dividend block (replaces the 3 df-d2 div lookahead features)
_DIV_PIT_FEATURES = (
    "div_days_since_decl",
    "div_decl_yield",
    "div_decl_yield_z",
)

# new 1m microstructure block
_MICRO_FEATURES = (
    "bvc_signed_vol",
    "vpin_proxy",
    "amihud",
    "auc_open_vol_share",
    "auc_open_ret",
    "auc_close_vol_share",
    "auc_close_ret",
    "ret_tod_z",
)

# new cross-asset block
_CROSS_FEATURES = (
    "ew_mkt_ret_1h",
    "ew_mkt_vol_z",
    "breadth",
    "dispersion",
    "overnight_gap_z",
)

# lag group: own-bar backward lags 1..3 of the key hourly features
_LAG_FEATURES = ("ret_1h", "rv_1m", "vwap_dev", "vol_z")
_LAG_ORDER = (1, 2, 3)

FEATURE_NAMES: list[str] = [
    # base df-d2 (29, canonical, no div lookahead, events/cov appended at the end)
    *_BASE_PREFIX,
    # new cross-asset (5)
    *_CROSS_FEATURES,
    # new 1m microstructure (8)
    *_MICRO_FEATURES,
    # lag group (12)
    *(f"{f}_l{k}" for f in _LAG_FEATURES for k in _LAG_ORDER),
    # PIT dividends (3)
    *_DIV_PIT_FEATURES,
    # df-d2 events / coverage (5)
    *_END_BLOCK,
]

# ---------------------------------------------------------------------------
# frozen feature / target parameters (pre-reg T-20261220-69; do not tune)
# ---------------------------------------------------------------------------

# microstructure / auctions
OPEN_AUC_MINUTE = 600             # 10:00 MSK: opening auction 1m bar
MAIN_MIN_LO, MAIN_MIN_HI = 600, 1139   # main session minutes (10:00-18:59 MSK)
CLOSE_AUC_LAST_MIN = 1125         # terminal main-session bar >= 18:45 counts
CLOSE_AUC_WIN = 5                 # last 5 main-session minutes as close-auction
TOD_Z_WINDOW = 60                 # time-of-day z: own same-hour rolling window
TOD_Z_MINP = 10
VOL_VALUE_EPS = 1e-9              # amihud floor

# cross-asset
EW_VOLZ_WINDOW = 200              # EW market return rolling z window (slots)
EW_VOLZ_MINP = 50
OVN_Z_WINDOW = 60                 # overnight-gap rolling z window (a name's days)
OVN_Z_MINP = 20

# targets
TARGET_NAMES: list[str] = [
    "ret_net_h1", "ret_net_h4", "ret_net_h8", "ret_net_h24",
    "rank_pct_h4", "rank_pct_h8", "rank_pct_h24",
    "barrier_outcome_8", "barrier_outcome_24", "tp_before_sl_8",
    "magnitude_8", "meta_8",
]
RET_HORIZONS: tuple[int, ...] = (1, 4, 8, 24)
RANK_HORIZONS: tuple[int, ...] = (4, 8, 24)
BARRIER_HORIZONS: tuple[int, ...] = (8, 24)
BARRIER_SL = 0.02                 # SL = entry·(1 − 0.02)
BARRIER_TP = 0.04                 # TP = entry·(1 + 0.04); TP = 2×SL
FILL_DELAY_MIN = 7                # canonical entry fill (ADR-0040)
COST_BP_RT = 14.5                 # = D0_COST_BP_RT (net returns subtract)
ATR_WINDOW = 20                   # own-bar average-true-range rolling
ATR_MINP = 8


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _own_lag(A: np.ndarray, k: int) -> np.ndarray:
    """Backward own-bar lag ``k`` (value k own bars ago; NaN at the head)."""
    def f(x: np.ndarray) -> np.ndarray:
        o = np.full(len(x), np.nan)
        if len(x) > k:
            o[k:] = x[:-k]
        return o
    return _own_mapped(np.asarray(A, dtype=float), f)


def _day_last_close(panel: HourlyPanel) -> np.ndarray:
    """(n_days, m) last own close of each name on each panel trading day."""
    n_days = int(np.max(panel.day_idx)) + 1
    m = int(panel.m)
    out = np.full((n_days, m), np.nan)
    C, di = panel.close, panel.day_idx
    for j in range(m):
        col = C[:, j]
        own = np.flatnonzero(np.isfinite(col))
        if len(own) == 0:
            continue
        d = di[own]
        vals = col[own]
        last = np.ones(len(d), dtype=bool)
        last[1:] = d[1:] != d[:-1]           # last own bar of each day
        out[d[last], j] = vals[last]
    return out


def _ret_tod_z(ret1h: np.ndarray, slot_hour: np.ndarray) -> np.ndarray:
    """Per-name per-hour-of-day own rolling z of the hourly return."""
    ret1h = np.asarray(ret1h, dtype=float)
    n, m = ret1h.shape
    out = np.full((n, m), np.nan)
    for j in range(m):
        col = ret1h[:, j]
        own = np.flatnonzero(np.isfinite(col))
        if len(own) == 0:
            continue
        hours = slot_hour[own]
        vals = col[own]
        for hh in np.unique(hours):
            sel = np.flatnonzero(hours == hh)
            seq = vals[sel]
            s = pd.Series(seq)
            mu = s.rolling(TOD_Z_WINDOW, TOD_Z_MINP).mean().to_numpy()
            sd = s.rolling(TOD_Z_WINDOW, TOD_Z_MINP).std().to_numpy()
            with np.errstate(divide="ignore", invalid="ignore"):
                z = (seq - mu) / (sd + _EPS)
            out[own[sel], j] = z
    return out


def _ew_market_features(panel: HourlyPanel,
                        ret1h: np.ndarray) -> dict[str, np.ndarray]:
    """EW market return, its rolling z, breadth, dispersion (per slot)."""
    n = int(panel.n)
    mkt = np.full(n, np.nan)
    breadth = np.full(n, np.nan)
    disp = np.full(n, np.nan)
    for s in range(n):
        row = ret1h[s]
        fin = np.isfinite(row)
        k = int(fin.sum())
        if k == 0:
            continue
        mkt[s] = float(np.mean(row[fin]))
        breadth[s] = float(np.mean(row[fin] > 0.0))
        if k >= 2:
            disp[s] = float(np.std(row[fin], ddof=1))
    mkt_z = _slot_axis_rolling_z(mkt, EW_VOLZ_WINDOW, EW_VOLZ_MINP)
    ones = np.ones(int(panel.m), dtype=float)
    return {
        "ew_mkt_ret_1h": np.broadcast_to(mkt[:, None], (n, panel.m)).copy(),
        "ew_mkt_vol_z": np.broadcast_to(mkt_z[:, None], (n, panel.m)).copy(),
        "breadth": np.broadcast_to(breadth[:, None], (n, panel.m)).copy(),
        "dispersion": np.broadcast_to(disp[:, None], (n, panel.m)).copy(),
    }


def _slot_axis_rolling_z(x: np.ndarray, window: int, minp: int) -> np.ndarray:
    """Rolling z over the chronological panel slot axis (backward only)."""
    s = pd.Series(np.asarray(x, dtype=float))
    mu = s.rolling(window, minp).mean().to_numpy()
    sd = s.rolling(window, minp).std().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return (np.asarray(x, dtype=float) - mu) / (sd + _EPS)


def _overnight_gap_z(panel: HourlyPanel, ret_overnight: np.ndarray) -> np.ndarray:
    """Day-level per-name rolling z of the overnight gap, broadcast to the day."""
    n_days = int(np.max(panel.day_idx)) + 1
    m = int(panel.m)
    n = int(panel.n)
    ov = np.asarray(ret_overnight, dtype=float)
    day_ov = np.full((n_days, m), np.nan)
    for j in range(m):
        col = ov[:, j]
        own = np.flatnonzero(np.isfinite(col))
        if len(own) == 0:
            continue
        d = panel.day_idx[own]
        vals = col[own]
        s = pd.Series(vals)
        mu = s.rolling(OVN_Z_WINDOW, OVN_Z_MINP).mean().to_numpy()
        sd = s.rolling(OVN_Z_WINDOW, OVN_Z_MINP).std().to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (vals - mu) / (sd + _EPS)
        day_ov[d, j] = z
    di = panel.day_idx
    return day_ov[np.clip(di, 0, n_days - 1), :] if n_days else day_ov


# ---------------------------------------------------------------------------
# 1m microstructure — new H2 block (one extra pass over the 1m lake)
# ---------------------------------------------------------------------------


def _empty_h1_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=["bvc_signed_vol", "vpin_proxy", "auc_open_vol_share",
                 "auc_open_ret", "auc_close_vol_share", "auc_close_ret"],
        index=pd.MultiIndex.from_arrays([np.array([], dtype=np.int64),
                                         np.array([], dtype=np.int64)],
                                        names=["day_ord", "hour"]),
    )


def _bvc_sign(open_p: np.ndarray, close_p: np.ndarray,
              volume: np.ndarray) -> np.ndarray:
    """Per-bar buy/sell sign: +1 buy, −1 sell (0 for unmatched) — close-vs-open
    with the tick-rule carry for zero-move bars (Easley–LdP–O'Hara 2012)."""
    sign = np.where(close_p > open_p, 1.0,
                    np.where(close_p < open_p, -1.0, np.nan))
    s = pd.Series(sign)
    sign_f = s.ffill().to_numpy()
    sign_f = np.where(np.isfinite(sign_f), sign_f, 0.0)
    return sign_f


def _name_1m_h1(c: pd.DataFrame, val_dord: int) -> pd.DataFrame:
    """New H2 1m-micro features for ONE secid (all buckets ≤ ``val_dord``).

    ``c`` carries ``begin`` (UTC), ``open``, ``close``, ``volume``.  A bucket is
    the MSK wall-clock hour of the 1m ``begin`` (a bar at ``h+1:00`` belongs to
    hour ``h+1``).  Returns a frame indexed by ``(day_ord, hour)`` with the
    columns of :func:`_empty_h1_frame`.
    """
    if c is None or len(c) == 0:
        return _empty_h1_frame()
    dex = pd.to_datetime(c["begin"], utc=True) + pd.Timedelta(
        hours=_MSK_OFFSET_H)
    msk_min = (dex.dt.hour * 60 + dex.dt.minute).to_numpy(dtype=np.int64)
    msk_hour = dex.dt.hour.to_numpy(dtype=np.int64)
    day_na = dex.dt.normalize().dt.tz_localize(None)
    day_ord = _ordarr(day_na.to_numpy(dtype="datetime64[us]"))
    open_p = c["open"].to_numpy(float)
    close_p = c["close"].to_numpy(float)
    vols = c["volume"].to_numpy(float)
    keep = ((day_ord <= val_dord) & np.isfinite(open_p)
            & np.isfinite(close_p) & np.isfinite(vols) & (vols > 0))
    if not bool(np.any(keep)):
        return _empty_h1_frame()
    day_ord = day_ord[keep]
    msk_min = msk_min[keep]
    msk_hour = msk_hour[keep]
    open_p = open_p[keep]
    close_p = close_p[keep]
    vols = vols[keep]

    tkey = day_ord * 1440 + msk_min
    order = np.argsort(tkey, kind="stable")
    day_ord, msk_min = day_ord[order], msk_min[order]
    msk_hour, open_p, close_p = msk_hour[order], open_p[order], close_p[order]
    vols = vols[order]
    bucket = day_ord * _SLOT_KEY_MUL + msk_hour

    sign = _bvc_sign(open_p, close_p, vols)
    sv = sign * vols

    # --- hourly buckets -----------------------------------------------------
    d = pd.DataFrame({"bucket": bucket, "sv": sv, "vol": vols, "min": msk_min,
                      "mn": msk_hour, "o": open_p, "c": close_p,
                      "dord": day_ord})
    g = d.groupby("bucket")
    vsum = g["vol"].sum()
    ssum = g["sv"].sum()
    bvc = (ssum / vsum).astype(float)
    vpin = (ssum.abs() / vsum).astype(float)
    out = pd.DataFrame({"bvc_signed_vol": bvc, "vpin_proxy": vpin},
                       index=bvc.index)

    # --- opening auction (1m bar at 10:00) ---------------------------------
    oa = d[d["min"] == OPEN_AUC_MINUTE]
    if len(oa):
        oa_bucket = oa["bucket"].to_numpy(dtype=np.int64)
        oa_vol = oa["vol"].to_numpy(float)
        oa_ret = (oa["c"].to_numpy(float) / oa["o"].to_numpy(float) - 1.0)
        # hour volume of the 10:00-11:00 bucket (same bucket key: hour==10)
        hv = vsum.reindex(oa_bucket).to_numpy(float)
        share = np.where(hv > 0, oa_vol / np.maximum(hv, _EPS), np.nan)
        oa_s = pd.Series(share, index=oa_bucket)
        oa_r = pd.Series(oa_ret, index=oa_bucket)
        out["auc_open_vol_share"] = oa_s
        out["auc_open_ret"] = oa_r

    # --- closing-auction proxy (last 5 main-session bars -> hour-18 bucket) -
    # per (day): main minutes [600, 1139]; terminal window = last 5 with vol>0;
    # assigned to the 18:00-19:00 bucket (msk_hour==18).
    main = d[(d["min"] >= MAIN_MIN_LO) & (d["min"] <= MAIN_MIN_HI)]
    close_rows: dict[int, tuple[float, float]] = {}
    if len(main):
        for dord, sub in main.groupby("dord"):
            m_last = int(sub["min"].max())
            if m_last < CLOSE_AUC_LAST_MIN:
                continue
            win = sub[(sub["min"] >= m_last - (CLOSE_AUC_WIN - 1))
                      & (sub["min"] <= m_last)]
            if len(win) == 0:
                continue
            win_vol = float(win["vol"].sum())
            win_ret = float(win["c"].iloc[-1] / win["o"].iloc[0] - 1.0)
            close_rows[int(dord)] = (win_vol, win_ret)
    if close_rows:
        ca_bucket = np.array([int(dord) * _SLOT_KEY_MUL + 18 for dord in
                              close_rows], dtype=np.int64)
        ca_vol = np.array([v[0] for v in close_rows.values()], dtype=float)
        ca_ret = np.array([v[1] for v in close_rows.values()], dtype=float)
        hv = vsum.reindex(ca_bucket).to_numpy(float)
        share = np.where(hv > 0, ca_vol / np.maximum(hv, _EPS), np.nan)
        out["auc_close_vol_share"] = pd.Series(share, index=ca_bucket)
        out["auc_close_ret"] = pd.Series(ca_ret, index=ca_bucket)

    bk = out.index.to_numpy(dtype=np.int64)
    out.index = pd.MultiIndex.from_arrays(
        [bk // _SLOT_KEY_MUL, bk % _SLOT_KEY_MUL], names=["day_ord", "hour"])
    return out


# ---------------------------------------------------------------------------
# PIT dividends (declared_date <= hidx[s]; ex-dates are mechanics only)
# ---------------------------------------------------------------------------


def _div_pit_day(panel: HourlyPanel, div_src: Any,
                 tord: np.ndarray, dayclose: np.ndarray,
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(day × name) PIT dividend arrays: days-since-decl, declared yield, z.

    An event is visible at a slot iff ``declared_date <= hidx[s]``; the
    declaration day is mapped to the first panel trading day ≥ declared_date.
    ``decl_yield = dividend_net / last close on the last panel trading day
    ≤ declared_date``.  ``decl_yield_z`` = static universe percentile of the
    declared yield (D0-parity convention, computed over panel events
    ≤ VAL_END).  Returns ``(days_since, decl_yield, decl_yield_z)`` day-level.
    """
    n_days = len(tord)
    m = int(panel.m)
    days_since = np.full((n_days, m), np.nan)
    decl_yield = np.full((n_days, m), np.nan)
    decl_z = np.full((n_days, m), np.nan)
    if div_src is None:
        return days_since, decl_yield, decl_z
    if isinstance(div_src, (str, Path)):
        dv = pd.read_parquet(Path(div_src))
    else:
        dv = div_src
    if dv is None or len(dv) == 0:
        return days_since, decl_yield, decl_z
    dv = dv.copy()
    dv["secid"] = dv["secid"].astype(str)
    if "declared_date" not in dv.columns or "dividend_net" not in dv.columns:
        return days_since, decl_yield, decl_z
    dl = pd.to_datetime(dv["declared_date"], errors="coerce")
    net = dv["dividend_net"].to_numpy(float)
    sid = dv["secid"].to_numpy()

    events: dict[int, list[tuple[int, float, int]]] = {j: [] for j in range(m)}
    sid_idx = {s: j for j, s in enumerate(panel.secids)}
    decl_ord = np.array([_dord(x) if pd.notna(x) else -1
                         for x in dl.to_list()], dtype=np.int64)
    for k in range(len(dv)):
        j = sid_idx.get(sid[k])
        if j is None or decl_ord[k] < 0 or not np.isfinite(net[k]):
            continue
        dr = int(np.searchsorted(tord, decl_ord[k], side="left"))
        if dr >= n_days:                       # declared after the panel window
            continue
        ci = int(np.searchsorted(tord, decl_ord[k], side="right")) - 1
        close_px = float(dayclose[ci, j]) if 0 <= ci < n_days else np.nan
        y = float(net[k] / close_px) if np.isfinite(close_px) and close_px > 0 \
            else np.nan
        events[j].append((dr, y, k))           # k = stable tie-break order

    # static universe percentile of the declared yields (D0-parity convention).
    # Deterministic order = per-name sorted by (decl_rank, k) — the SAME order
    # used later to walk the visible-events pointer (consistent mapping).
    order_events: list[tuple[int, float, int]] = []
    for j in range(m):
        order_events.extend(sorted(events[j], key=lambda e: (e[0], e[2])))
    fin_events = [e for e in order_events if np.isfinite(e[1])]
    pct_arr = np.array([], dtype=float)
    if fin_events:
        yy = np.asarray([e[1] for e in fin_events], dtype=float)
        ranks = rankdata(yy, method="average")
        pct_arr = (ranks - 1.0) / max(len(yy) - 1, 1)
    y_pct: dict[int, float] = {e[2]: float(pct_arr[p])
                               for p, e in enumerate(fin_events)}

    for j in range(m):
        evs = sorted(events[j], key=lambda e: (e[0], e[2]))
        if not evs:
            continue
        e = 0
        cur: tuple[int, float, int] | None = None
        cur_pct = np.nan
        for i in range(n_days):
            while e < len(evs) and evs[e][0] <= i:
                cur = evs[e]
                kk = cur[2]
                cur_pct = y_pct.get(kk, np.nan)
                e += 1
            if cur is not None:
                days_since[i, j] = float(i - cur[0])
                decl_yield[i, j] = float(cur[1])
                decl_z[i, j] = float(cur_pct)
    return days_since, decl_yield, decl_z


# ---------------------------------------------------------------------------
# the frozen entry point (features)
# ---------------------------------------------------------------------------


def build_feature_frame(hourly: pd.DataFrame, panel: HourlyPanel,
                        candles_root: str | Path,
                        imx_daily: pd.DataFrame | str | Path | None,
                        div_path: str | Path | pd.DataFrame | None, *,
                        val_end=VAL_END) -> pd.DataFrame:
    """Frozen df-h1 feature frame over the 153u hourly obs-grid.

    Args:
        hourly: hourly cache DataFrame (cols ``day, hour, open, close, high,
            low, value, volume, secid, ...``), one row per valid bar.
        panel: :class:`HourlyPanel` built via ``build_hourly_panels``.
        candles_root: root ``.../candles`` containing one ``<SECID>/1m.parquet``
            per name (cols ``begin`` UTC, ``open``, ``close``, ``volume``).
        imx_daily: IMOEX daily (``TRADEDATE``/``CLOSE``) or a path; passed on to
            the df-d2 PIT path verbatim (``imx_ret20_pit``/``imx_ret20_q``).
        div_path: dividends parquet path (cols ``secid``, ``declared_date``,
            ``dividend_net``) or DataFrame.
        val_end: hard cutoff (default ``VAL_END`` = 2025-04-23); asserted.

    Returns:
        DataFrame with a sorted MultiIndex ``(secid, day, hour)``, columns
        EXACTLY ``FEATURE_NAMES`` (62), dtype float, one row per valid bar.
        Deterministic; CPU-only.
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

    # ---- base df-d2 features (canonical; div lake disabled) ----------------
    base = _d2.build_feature_frame(h, panel, candles_root, imx_daily, None,
                                   val_end=val_end)
    keep = list(_KEEP_BASE)
    if list(base.columns) != _d2.FEATURE_NAMES or len(base) != len(h):
        raise AssertionError("unexpected df-d2 base frame")
    src_rows: dict[str, np.ndarray] = {
        name: base[name].to_numpy() for name in keep
    }
    base_idx = base.index

    Sarr = h["secid"].astype(str).to_numpy()
    Darr = h["day"].to_numpy(dtype="datetime64[us]")
    Harr = h["hour"].to_numpy(dtype=np.int64)
    order = np.lexsort((Harr, Darr, Sarr))

    def set_col(name: str, A: np.ndarray) -> None:
        A = np.asarray(A, dtype=float)
        src_rows[name] = A[ri[order], ci[order]]

    # ---- hourly bases shared by the new blocks ------------------------------
    ret1h = own_hourly_returns(panel.close)
    vol = np.full((n, m), np.nan)
    val = np.full((n, m), np.nan)
    vol[ri, ci] = h["volume"].to_numpy(float)
    val[ri, ci] = h["value"].to_numpy(float)

    # ---- cross-asset --------------------------------------------------------
    xs = _ew_market_features(panel, ret1h)
    set_col("ew_mkt_ret_1h", xs["ew_mkt_ret_1h"])
    set_col("ew_mkt_vol_z", xs["ew_mkt_vol_z"])
    set_col("breadth", xs["breadth"])
    set_col("dispersion", xs["dispersion"])

    first = _first_of_day_mask(panel)
    prev_close = own_prev_close(panel.close)
    ov = np.full((n, m), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ov[first] = panel.open[first] / prev_close[first] - 1.0
    set_col("overnight_gap_z", _overnight_gap_z(panel, ov))

    # ---- new 1m microstructure (one extra pass over the 1m lake) -----------
    root = Path(candles_root)
    slot_of = _slot_map(panel)
    val_dord = _dord(pd.Timestamp(val_end))
    bvc = np.full((n, m), np.nan)
    vpin = np.full((n, m), np.nan)
    ao_vs = np.full((n, m), np.nan)
    ao_ret = np.full((n, m), np.nan)
    ac_vs = np.full((n, m), np.nan)
    ac_ret = np.full((n, m), np.nan)
    for j, sid in enumerate(panel.secids):
        p = root / sid / "1m.parquet"
        if not p.is_file():
            continue
        c = pd.read_parquet(p, columns=["begin", "open", "close", "volume"])
        bf = _name_1m_h1(c, val_dord)
        if bf.empty:
            continue
        bd = bf.index.get_level_values("day_ord").to_numpy(dtype=np.int64)
        bh = bf.index.get_level_values("hour").to_numpy(dtype=np.int64)
        brows = np.array([slot_of.get(int(d) * _SLOT_KEY_MUL + int(hh), -1)
                          for d, hh in zip(bd, bh)], dtype=np.int64)
        msk = brows >= 0
        rows = brows[msk]
        if len(rows) == 0:
            continue
        bvc[rows, j] = bf["bvc_signed_vol"].to_numpy(float)[msk]
        vpin[rows, j] = bf["vpin_proxy"].to_numpy(float)[msk]
        if "auc_open_vol_share" in bf:
            ao_vs[rows, j] = bf["auc_open_vol_share"].to_numpy(float)[msk]
        if "auc_open_ret" in bf:
            ao_ret[rows, j] = bf["auc_open_ret"].to_numpy(float)[msk]
        if "auc_close_vol_share" in bf:
            ac_vs[rows, j] = bf["auc_close_vol_share"].to_numpy(float)[msk]
        if "auc_close_ret" in bf:
            ac_ret[rows, j] = bf["auc_close_ret"].to_numpy(float)[msk]
    set_col("bvc_signed_vol", bvc)
    set_col("vpin_proxy", vpin)
    set_col("auc_open_vol_share", ao_vs)
    set_col("auc_open_ret", ao_ret)
    set_col("auc_close_vol_share", ac_vs)
    set_col("auc_close_ret", ac_ret)

    # amihud (from the hourly cache — no 1m) and time-of-day z
    with np.errstate(divide="ignore", invalid="ignore"):
        amh = np.abs(ret1h) / np.maximum(val, VOL_VALUE_EPS)
    set_col("amihud", amh)
    set_col("ret_tod_z", _ret_tod_z(ret1h, np.asarray(panel.slot_hour)))

    # ---- lag group (backward own-bar lags) ---------------------------------
    lag_src = {
        "ret_1h": ret1h,
        "rv_1m": _panel_col(base, "rv_1m", h, panel, ri, ci, order),
        "vwap_dev": _panel_col(base, "vwap_dev", h, panel, ri, ci, order),
        "vol_z": _panel_col(base, "vol_z", h, panel, ri, ci, order),
    }
    for f in _LAG_FEATURES:
        arr = lag_src[f]
        for k in _LAG_ORDER:
            set_col(f"{f}_l{k}", _own_lag(arr, int(k)))

    # ---- PIT dividends -----------------------------------------------------
    tord, _tdates = _trading_day_ord(panel)
    dayclose = _day_last_close(panel)
    ds, dy, dz = _div_pit_day(panel, div_path, tord, dayclose)
    slot_di = np.asarray(panel.day_idx, dtype=np.int64)
    set_col("div_days_since_decl", ds[slot_di])
    set_col("div_decl_yield", dy[slot_di])
    set_col("div_decl_yield_z", dz[slot_di])

    # ---- assemble the output frame -----------------------------------------
    data = np.empty((len(FEATURE_NAMES), len(h)), dtype=np.float64)
    for k, name in enumerate(FEATURE_NAMES):
        data[k] = src_rows[name]
    return pd.DataFrame(data.T, index=base_idx, columns=list(FEATURE_NAMES),
                        dtype=float)


def _panel_col(base: pd.DataFrame, name: str, h: pd.DataFrame,
               panel: HourlyPanel, ri: np.ndarray, ci: np.ndarray,
               order: np.ndarray) -> np.ndarray:
    """(n, m) panel array reconstructed from a base-frame column."""
    arr = np.full((int(panel.n), int(panel.m)), np.nan)
    row_vals = base[name].to_numpy()
    arr[ri[order], ci[order]] = row_vals
    return arr


def _first_of_day_mask(panel: HourlyPanel) -> np.ndarray:
    from nn_robot.data.hg_d0_stats import first_of_day_mask
    return first_of_day_mask(panel)


# ---------------------------------------------------------------------------
# targets (frozen H2 pre-reg; SL 2% / TP 4% / own-bar horizon, delay-7 fill)
# ---------------------------------------------------------------------------


def _entry_price_map(panel: HourlyPanel, entry_table: pd.DataFrame,
                     delay: int = FILL_DELAY_MIN) -> np.ndarray:
    """(n, m) delay-``delay`` fill entry price; NaN where ``has=False``."""
    tab = entry_table[entry_table["delay_min"] == delay]
    ep: dict[tuple, float] = {}
    for row in tab.itertuples(index=False):
        if bool(row.has):
            ep[(row.secid, pd.Timestamp(row.day), int(row.hour))] = \
                float(row.entry_open)
    C = panel.close
    n, m = C.shape
    out = np.full((n, m), np.nan)
    for j in range(m):
        own = np.flatnonzero(np.isfinite(C[:, j]))
        for s in own:
            key = (panel.secids[j], pd.Timestamp(panel.slot_day[s]),
                   int(panel.slot_hour[s]))
            v = ep.get(key)
            if v is not None:
                out[s, j] = v
    return out


def _barrier_outcomes(panel: HourlyPanel, entry_price: np.ndarray, *,
                      sl: float, tp: float, horizon: int) -> np.ndarray:
    """(n, m) outcome ∈ {0=SL, 1=TP, 2=timeout} over the next ≤``horizon`` bars.

    Long-only walk over the next up-to-``horizon`` **own** hourly bars strictly
    after slot ``s`` (bars ``> s`` — no-lookahead invariant).  SL-first on a
    both-touch bar (ADR-0002/ADR-0045 geometry).  Gap-fill changes the fill
    price, not the first-touched class, so only the class is stored.  NaN where
    the entry price is NaN.
    """
    C, H, L = panel.close, panel.high, panel.low
    n, m = C.shape
    oc = np.full((n, m), np.nan)
    for j in range(m):
        own = np.flatnonzero(np.isfinite(C[:, j]))
        if len(own) == 0:
            continue
        hi_a = H[own, j]
        lo_a = L[own, j]
        ep = entry_price[own, j]
        n_own = len(own)
        for i in np.flatnonzero(np.isfinite(ep)):
            e = float(ep[i])
            s = int(own[i])
            slev = e * (1.0 - sl)
            tlev = e * (1.0 + tp)
            stop = min(n_own, i + 1 + horizon)
            if stop <= i + 1:
                oc[s, j] = 2.0
                continue
            w_lo = lo_a[i + 1:stop]
            w_hi = hi_a[i + 1:stop]
            slh = np.flatnonzero(w_lo <= slev)
            tph = np.flatnonzero(w_hi >= tlev)
            if slh.size and tph.size:
                oc[s, j] = 0.0 if slh[0] <= tph[0] else 1.0
            elif slh.size:
                oc[s, j] = 0.0
            elif tph.size:
                oc[s, j] = 1.0
            else:
                oc[s, j] = 2.0
    return oc


def _own_atr(panel: HourlyPanel) -> np.ndarray:
    """(n, m) own-bar average true range (return units), backward rolling."""
    C, H, L = panel.close, panel.high, panel.low
    prev = own_prev_close(C)
    with np.errstate(divide="ignore", invalid="ignore"):
        tr = np.maximum(H - L,
                        np.maximum(np.abs(H - prev), np.abs(L - prev)))
        tr_ret = tr / prev
    return _own_mapped(tr_ret, lambda x: pd.Series(x).rolling(
        ATR_WINDOW, ATR_MINP).mean().to_numpy())


def _slot_rank_pct(A: np.ndarray) -> np.ndarray:
    """Per-slot cross-sectional percentile rank in [0, 1] (valid only)."""
    return _slot_pct_rank(A)


def build_targets(panel: HourlyPanel, entry_table: pd.DataFrame) \
        -> dict[str, np.ndarray]:
    """All df-h1 targets on the hourly panel (see module docstring).

    Returns a dict with keys exactly ``TARGET_NAMES``; every value is an
    ``(n, m)`` float array aligned with ``panel`` slots/names.  No lookahead:
    every target of slot ``s`` is computed only from bars strictly after ``s``.
    Deterministic.
    """
    C = panel.close
    n, m = C.shape
    out: dict[str, np.ndarray] = {}

    # -- forward net own-H returns ------------------------------------------
    for hh in RET_HORIZONS:
        fwd = forward_own_returns(C, int(hh))
        out[f"ret_net_h{hh}"] = fwd - COST_BP_RT / 1e4

    # -- per-slot percentile ranks of the net returns ------------------------
    for hh in RANK_HORIZONS:
        key = f"rank_pct_h{hh}"
        out[key] = _slot_rank_pct(out[f"ret_net_h{hh}"])

    # -- SL 2% / TP 4% barrier outcomes (delay-7 fill, own-bar horizon) ------
    entry = _entry_price_map(panel, entry_table, delay=FILL_DELAY_MIN)
    for hh in BARRIER_HORIZONS:
        oc = _barrier_outcomes(panel, entry, sl=BARRIER_SL, tp=BARRIER_TP,
                               horizon=int(hh))
        out[f"barrier_outcome_{hh}"] = oc

    # -- tp_before_sl_8 == (outcome_8 == 1) ----------------------------------
    oc8 = out["barrier_outcome_8"]
    flag = np.where(oc8 == 1.0, 1.0, np.where(np.isnan(oc8), np.nan, 0.0))
    out["tp_before_sl_8"] = flag.copy()

    # -- magnitude_8 = (|ret_net_h8| >= 1x own-bar ATR) ----------------------
    x = out["ret_net_h8"]
    atr = _own_atr(panel)
    mag = np.full((n, m), np.nan)
    ok = np.isfinite(x) & np.isfinite(atr)
    mag[ok] = (np.abs(x[ok]) >= atr[ok]).astype(float)
    out["magnitude_8"] = mag

    # -- meta_8 == (outcome_8 == 1) — setup success --------------------------
    out["meta_8"] = flag.copy()

    order = list(TARGET_NAMES)
    if list(out) != order:
        raise AssertionError(f"build_targets keys != TARGET_NAMES: {list(out)}")
    for name in order:
        a = np.asarray(out[name], dtype=float)
        if a.shape != (n, m):
            raise AssertionError(f"target {name} shape {a.shape} != {(n, m)}")
        out[name] = a
    return out


__all__ = [
    "FEATURE_NAMES", "TARGET_NAMES", "RET_HORIZONS", "RANK_HORIZONS",
    "BARRIER_HORIZONS", "BARRIER_SL", "BARRIER_TP", "FILL_DELAY_MIN",
    "COST_BP_RT", "VAL_END", "D0_COST_BP_RT",
    "build_feature_frame", "build_targets",
    "_entry_price_map", "_barrier_outcomes", "_own_atr", "_own_lag",
]
