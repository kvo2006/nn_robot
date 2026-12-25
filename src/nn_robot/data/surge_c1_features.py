"""SURGE-1H P1 ``df-c1`` new PIT feature groups — AMEND-3 (pre-reg T-20261224-83).

Builds the **new** feature blocks of the immutable ``df-c1-20261225`` dataset on
top of the canonical **62** ``df-h1`` features (``nn_robot.data.hg_d2h1_features``).
The df-h1 base 62 columns are unchanged (byte parity is enforced by the
assembler); this module produces exactly the three new groups:

* **G1 ``micro``** (20) — 1m microstructure on a per-name-per-slot grid:
  realized moments of 1m log-returns on **trailing** 5/15/60-minute windows of
  the slot hour (``rv_5/15/60``, ``rskew_5/15/60``, ``rkurt_5/15/60``),
  MAD-price-jump count (``jump_mad_n``), OFI/BVC flow = sum of BVC signed
  volume over the trailing 5/60 min (``ofi_bvc_5/60``), volume-signed VPIN over
  fixed-volume buckets of the hour (``vpin_vbuckets``), previous trading-day
  volume profile (``poc_prev/vah_prev/val_prev/va_share_prev``), signed auction
  imbalance ``auc_imb_open/close`` and the zero-move activity share
  ``act_zero_frac``.
* **G2 ``cross``** (13) — front-roll FORTS futures daily PIT
  (``fx_daily_ret_*`` / ``fx_daily_vol_z_*``, executor choice **EU/AF/SV** —
  the planned BR/MX/Si have no daily lake in this RUN, verified 2026-12-25),
  sector EW return/vol-z/spread-z (``sector_ret_1h/sector_ret_z/
  sector_spread_z``, ``SECTOR_MAP_40`` + catch-all ``OTHER``) and the
  slot-axis backward lead-lag (``ew_mkt_ret_l1/l2``, ``sector_ret_l1``,
  ``breadth_l1``).
* **G3 ``cal``** (8) — PIT calendar: ``exp_week_flag`` / ``exp_next_bucket``
  (monthly 3rd-Thursday expiry, df-d2 convention), ``div_ex_days_ahead``
  (trading days to the ex-date of the most recent **declared** dividend —
  ``declared_date <= slot``), ``post_holiday_flag``, ``short_session_flag``,
  ``eom_flag`` / ``eoq_flag``, ``week_of_month``.

**PIT / no-lookahead.** Every feature is computable at the close of slot ``s``
from data strictly ≤ the slot close:

* G1 uses only 1m bars of the *slot's own hour* (trailing windows) or of the
  *previous* trading day (profile).
* G2 futures are **shift-1**: at a slot on day ``D`` only futures closes of
  trading days ``< D`` are used (the day-``D`` futures daily close happens in
  the evening session, after all equity slots — forcing the shift-1 PIT, the
  same convention as df-d2 ``imx_ret20_pit``).
* G2 sector/lead-lag use the *current* slot's own returns of other names
  (consistent with the base ``ew_mkt_ret_1h``) or backward slot lags.
* G3 uses the panel trading-day calendar and only dividends with
  ``declared_date <= hidx[s]``.

Every group member is returned as an ``(n_slots, n_names)`` float array that
the assembler re-maps onto the hourly obs-grid (the ``ri/ci`` scatter of
``hg_d2h1_features.build_feature_frame``).  Deterministic (stable sort keys,
no RNG); CPU/I-O only.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nn_robot.data import hg_d2h1_features as fh
from nn_robot.data.hg_d0_stats import SECTOR_GROUPS, SECTOR_MAP_40
from nn_robot.data.hg_d2_features import _dord, _ordarr, _third_thursday
from nn_robot.signal.hg_hourly_judge import HourlyPanel

_MSK = fh._MSK_OFFSET_H
_SLOT_KEY_MUL = fh._SLOT_KEY_MUL
_EPS = fh._EPS

# ---------------------------------------------------------------------------
# frozen executor choices / parameters (fixed in EXP-20261225-001; do not tune)
# ---------------------------------------------------------------------------

# -- G1 micro ----------------------------------------------------------------
MOMENT_WINDOWS = (5, 15, 60)          # trailing realized-moment windows (min)
JUMP_MAD_MULT = 4.0                   # |r| > 4 x MAD   -> jump bar
VPIN_N_BUCKETS = 5                    # fixed-volume buckets inside the hour
OPEN_AUC_MINUTE = 600                 # 10:00 MSK opening-auction bar
OPEN_AUC_WIN = 5                      # opening-auction window = first 5 main bars
CLOSE_AUC_LAST_MIN = 1125             # terminal main-session bar (>=18:45)
CLOSE_AUC_WIN = 5                     # closing-auction window = last 5 main bars
POC_BINS = 50                         # volume-profile price bins over the day
VA_TARGET = 0.70                      # value area = central 70% of day volume
MIN_MOMENT_N = 2                      # min returns for any realized moment
MIN_SKEW_N = 3                        # min returns for skewness
MIN_KURT_N = 4                        # min returns for kurtosis

# -- G2 cross ----------------------------------------------------------------
# planned BR/MX/Si have no daily lake in RUN-20261130 (verified 2026-12-25:
# only 1m candles for BR/Si, no MX anywhere) -> executor choice = EU/AF/SV,
# the most liquid families with full (0.992) front-roll coverage.
FUTURES_FAMILIES = ("eu", "af", "sv")
FX_VOLZ_WINDOW = 60                   # futures daily-ret rolling z window (days)
FX_VOLZ_MINP = 30
SECTOR_Z_WINDOW = 200                 # sector EW ret z window (slots, like base)
SECTOR_Z_MINP = 50
SECTOR_OTHER = "OTHER"                # catch-all group for names outside MAP_40

# -- G3 calendar -------------------------------------------------------------
EXP_NEXT_BP = (0, 5, 10, 16)          # exp_next_bucket breakpoints (trading days)
SHORT_SESSION_MAX_HOUR = 17           # day max slot hour <= 17 => short session
WEEK_OF_MONTH_MAX = 5

# ---------------------------------------------------------------------------
# frozen feature names (AMEND-3; order == feature_names.json)
# ---------------------------------------------------------------------------

G1_MICRO_FEATURES: tuple[str, ...] = (
    "rv_5", "rv_15", "rv_60",
    "rskew_5", "rskew_15", "rskew_60",
    "rkurt_5", "rkurt_15", "rkurt_60",
    "jump_mad_n",
    "ofi_bvc_5", "ofi_bvc_60",
    "vpin_vbuckets",
    "poc_prev", "vah_prev", "val_prev", "va_share_prev",
    "auc_imb_open", "auc_imb_close",
    "act_zero_frac",
)

G2_CROSS_FEATURES: tuple[str, ...] = (
    "fx_daily_ret_eu", "fx_daily_ret_af", "fx_daily_ret_sv",
    "fx_daily_vol_z_eu", "fx_daily_vol_z_af", "fx_daily_vol_z_sv",
    "sector_ret_1h", "sector_ret_z", "sector_spread_z",
    "ew_mkt_ret_l1", "ew_mkt_ret_l2", "sector_ret_l1", "breadth_l1",
)

G3_CAL_FEATURES: tuple[str, ...] = (
    "exp_week_flag", "exp_next_bucket", "div_ex_days_ahead",
    "post_holiday_flag", "short_session_flag", "eom_flag",
    "eoq_flag", "week_of_month",
)

NEW_FEATURES: tuple[str, ...] = G1_MICRO_FEATURES + G2_CROSS_FEATURES + \
    G3_CAL_FEATURES

# the public group mapping (assembler writes group.json); the canonical 62
# df-h1 columns belong to the "base" group.
GROUP_BASE = "base"
GROUP_MAP: dict[str, tuple[str, ...]] = {
    GROUP_BASE: tuple(fh.FEATURE_NAMES),
    "micro": G1_MICRO_FEATURES,
    "cross": G2_CROSS_FEATURES,
    "cal": G3_CAL_FEATURES,
}


# ---------------------------------------------------------------------------
# G1 — 1m microstructure (per name; one pass per file)
# ---------------------------------------------------------------------------


def _empty_hour_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=list(G1_MICRO_FEATURES),
        index=pd.MultiIndex.from_arrays([np.array([], dtype=np.int64),
                                         np.array([], dtype=np.int64)],
                                        names=["day_ord", "hour"]),
    )


def _vp_fixed_buckets(vols: np.ndarray, svs: np.ndarray,
                      n_buckets: int) -> float:
    """VPIN over fixed-volume buckets: mean over buckets of |sum sv|/sum vol."""
    total = float(np.sum(vols))
    if total <= 0:
        return np.nan
    bsize = total / float(n_buckets)
    per: list[float] = []
    acc_v = 0.0
    acc_s = 0.0
    for v, s in zip(vols, svs):
        acc_v += float(v)
        acc_s += float(s)
        if acc_v >= bsize:
            per.append(abs(acc_s) / max(acc_v, _EPS))
            acc_v = 0.0
            acc_s = 0.0
    if acc_v > 0:
        per.append(abs(acc_s) / max(acc_v, _EPS))
    return float(np.mean(per)) if per else np.nan


def _madv2(x: np.ndarray) -> float:
    """Count of elements with |x| > JUMP_MAD_MULT * MAD(x) (0 when MAD==0)."""
    if x.size == 0:
        return float("nan")
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    if not np.isfinite(mad) or mad <= 0.0:
        return 0.0
    return float(np.sum(np.abs(x) > JUMP_MAD_MULT * mad))


def _name_day_profile(d: pd.DataFrame) -> dict[int, tuple[float, float, float, float]]:
    """Volume-profile rows -> {day_ord: (poc, vah, val, va_share)}.

    ``d`` carries columns ``day_ord``, ``high``, ``low``, ``close``, ``volume``
    (rows time-sorted, any order within a day).  ``POC_BINS`` equal-width bins
    over the day's [min low, max high]; POC = centre of the max-volume bin;
    value area = the ``VA_TARGET`` central region expanded around the POC;
    ``va_share`` = realised share of day volume inside the value area.  Prices
    are returned in rubles (raw absolute scale, per-name).
    """
    out: dict[int, tuple[float, float, float, float]] = {}
    for dord, sub in d.groupby("day_ord"):
        hi = float(sub["high"].max())
        lo = float(sub["low"].min())
        v = sub["volume"].to_numpy(float)
        c = sub["close"].to_numpy(float)
        if not np.isfinite(hi + lo) or not np.isfinite(v).all() \
                or float(np.sum(v)) <= 0:
            continue
        total = float(np.sum(v))
        span = hi - lo
        if span <= 0:
            out[int(dord)] = (float(c[0]), float(c[0]), float(c[0]), 1.0)
            continue
        edges = lo + span * np.arange(POC_BINS + 1) / POC_BINS
        bin_i = np.clip(np.searchsorted(edges, c, side="right") - 1,
                        0, POC_BINS - 1)
        vol_by = np.bincount(bin_i, weights=v, minlength=POC_BINS)
        poc_i = int(np.argmax(vol_by))
        if vol_by[poc_i] <= 0:
            out[int(dord)] = (np.nan, np.nan, np.nan, np.nan)
            continue
        lo_i = hi_i = poc_i
        cum = float(vol_by[poc_i])
        target = VA_TARGET * total
        while cum < target and (lo_i > 0 or hi_i < POC_BINS - 1):
            if lo_i > 0 and (hi_i == POC_BINS - 1 or
                             vol_by[lo_i - 1] >= vol_by[hi_i + 1]):
                lo_i -= 1
            elif hi_i < POC_BINS - 1:
                hi_i += 1
            else:
                lo_i -= 1
            cum = float(np.sum(vol_by[lo_i:hi_i + 1]))
        poc = float((edges[poc_i] + edges[poc_i + 1]) / 2.0)
        vah = float((edges[hi_i] + edges[hi_i + 1]) / 2.0)
        val = float((edges[lo_i] + edges[lo_i + 1]) / 2.0)
        out[int(dord)] = (poc, vah, val, cum / total)
    return out


def _name_c1_1m(c: pd.DataFrame, val_dord: int) -> pd.DataFrame:
    """G1 1m-micro features for ONE secid (buckets ≤ ``val_dord``).

    Returns a frame indexed ``(day_ord, hour)`` with columns exactly
    ``G1_MICRO_FEATURES``.  Hourly bucket = MSK wall-clock hour of the 1m
    ``begin`` (bar at ``h:00`` belongs to hour ``h``); trailing windows are the
    last ``W`` minutes of the hour (minutes ``>= 60*(h+1)-W``).
    """
    if c is None or len(c) == 0:
        return _empty_hour_frame()
    dex = pd.to_datetime(c["begin"], utc=True) + pd.Timedelta(hours=_MSK)
    msk_min = (dex.dt.hour * 60 + dex.dt.minute).to_numpy(dtype=np.int64)
    msk_hour = dex.dt.hour.to_numpy(dtype=np.int64)
    day_na = dex.dt.normalize().dt.tz_localize(None)
    day_ord = _ordarr(day_na.to_numpy(dtype="datetime64[us]"))
    o = c["open"].to_numpy(float)
    h = c["high"].to_numpy(float)
    lo = c["low"].to_numpy(float)
    cl = c["close"].to_numpy(float)
    v = c["volume"].to_numpy(float)
    keep = ((day_ord <= val_dord) & np.isfinite(o) & np.isfinite(cl)
            & np.isfinite(h) & np.isfinite(lo) & np.isfinite(v) & (v > 0))
    if not bool(np.any(keep)):
        return _empty_hour_frame()
    day_ord, msk_min, msk_hour = day_ord[keep], msk_min[keep], msk_hour[keep]
    o, h, lo, cl, v = o[keep], h[keep], lo[keep], cl[keep], v[keep]

    tkey = day_ord * 1440 + msk_min
    order = np.argsort(tkey, kind="stable")
    day_ord, msk_min, msk_hour = day_ord[order], msk_min[order], msk_hour[order]
    o, h, lo, cl, v = o[order], h[order], lo[order], cl[order], v[order]

    bucket = day_ord * _SLOT_KEY_MUL + msk_hour
    sign = fh._bvc_sign(o, cl, v)
    sv = sign * v

    # within-bucket 1m log-returns (consecutive bars of the same hour)
    lr = np.full(len(cl), np.nan, dtype=float)
    same = np.zeros(len(cl), dtype=bool)
    same[1:] = bucket[1:] == bucket[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        lr[same] = np.log(cl[same]) - np.log(np.roll(cl, 1)[same])

    d = pd.DataFrame({"bucket": bucket, "dord": day_ord, "hour": msk_hour,
                      "min": msk_min, "cl": cl, "v": v, "sv": sv, "lr": lr})
    d = d.sort_values("bucket", kind="stable").reset_index(drop=True)
    g = d.groupby("bucket", sort=True)
    out = pd.DataFrame(index=g.size().index)

    # --- activity / zero-move share -----------------------------------------
    zc = d.assign(z=(d["lr"] == 0.0)).groupby("bucket")["z"].sum()
    rn = d.assign(n=(np.isfinite(d["lr"]))).groupby("bucket")["n"].sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        out["act_zero_frac"] = np.where(
            rn >= MIN_MOMENT_N, zc / np.maximum(rn, 1), np.nan)

    # --- realized moments + OFI on trailing W-minute windows ----------------
    for W in MOMENT_WINDOWS:
        tail = d["min"] >= (d["hour"] + 1) * 60 - W
        dd = d.loc[tail]
        dd = dd[np.isfinite(dd["lr"])]
        if len(dd):
            gt = dd.groupby("bucket", sort=True)
            cnt = gt["lr"].count().astype(float)
            r1 = gt["lr"].sum()
            r2 = (dd["lr"] ** 2).groupby(dd["bucket"]).sum()
            r3 = (dd["lr"] ** 3).groupby(dd["bucket"]).sum()
            r4 = (dd["lr"] ** 4).groupby(dd["bucket"]).sum()
            ok = cnt >= MIN_MOMENT_N
            with np.errstate(divide="ignore", invalid="ignore"):
                m1 = r1 / cnt
                m2 = np.maximum(r2 / cnt - m1 * m1, 0.0)
                m3 = (r3 / cnt - 3.0 * m1 * r2 / cnt + 2.0 * m1 ** 3)
                m4 = (r4 / cnt - 4.0 * m1 * r3 / cnt
                      + 6.0 * m1 * m1 * r2 / cnt - 3.0 * m1 ** 4)
                rv = np.sqrt(m2 * (cnt / np.maximum(cnt - 1.0, 1.0)))
                sk = m3 / np.maximum(m2 ** 1.5, _EPS)
                ku = m4 / np.maximum(m2 ** 2, _EPS)
            out.loc[cnt.index, f"rv_{W}"] = np.where(ok, rv, np.nan)
            out.loc[cnt.index, f"rskew_{W}"] = np.where(
                cnt >= MIN_SKEW_N, sk, np.nan)
            out.loc[cnt.index, f"rkurt_{W}"] = np.where(
                cnt >= MIN_KURT_N, ku, np.nan)
            if W in (5, 60):                       # OFI only on 5/60 windows
                s5 = dd["sv"].groupby(dd["bucket"]).sum()
                out.loc[s5.index, f"ofi_bvc_{W}"] = s5
        else:
            out[f"rv_{W}"] = np.nan
            out[f"rskew_{W}"] = np.nan
            out[f"rkurt_{W}"] = np.nan
            if W in (5, 60):
                out[f"ofi_bvc_{W}"] = np.nan

    # --- MAD jump count over the full hour ----------------------------------
    jmp = d[np.isfinite(d["lr"])]
    if len(jmp):
        cnts = jmp.groupby("bucket")["lr"].apply(
            lambda x: _madv2(x.to_numpy(dtype=float))).astype(float)
        out["jump_mad_n"] = cnts
    else:
        out["jump_mad_n"] = np.nan

    # --- VPIN over fixed-volume buckets of the hour -------------------------
    vp = [(key, _vp_fixed_buckets(d.loc[np.asarray(idx), "v"].to_numpy(float),
                                  d.loc[np.asarray(idx), "sv"].to_numpy(float),
                                  VPIN_N_BUCKETS))
          for key, idx in g.indices.items()]
    out["vpin_vbuckets"] = pd.Series(dict(vp), dtype=float)

    # --- auctions ------------------------------------------------------------
    out["auc_imb_open"] = np.nan
    oa = d[(d["min"] >= OPEN_AUC_MINUTE)
           & (d["min"] < OPEN_AUC_MINUTE + OPEN_AUC_WIN)]
    if len(oa):
        ov = oa.groupby("bucket")["v"].sum()
        osv = oa.groupby("bucket")["sv"].sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            vals = np.where(ov > 0, osv / np.maximum(ov, _EPS), np.nan)
        out.loc[ov.index, "auc_imb_open"] = vals
    out["auc_imb_close"] = np.nan
    main = d[(d["min"] >= 600) & (d["min"] <= 1139)]
    close_rows: dict[int, tuple[float, float]] = {}
    if len(main):
        for dord, sub2 in main.groupby("dord"):
            m_last = int(sub2["min"].max())
            if m_last < CLOSE_AUC_LAST_MIN:
                continue
            win = sub2[(sub2["min"] >= m_last - (CLOSE_AUC_WIN - 1))
                       & (sub2["min"] <= m_last)]
            if len(win) == 0:
                continue
            close_rows[int(dord)] = (float(win["v"].sum()),
                                     float(win["sv"].sum()))
    if close_rows:
        keys = [int(dd2) * _SLOT_KEY_MUL + 18 for dd2 in close_rows]
        vol_c = np.array([x[0] for x in close_rows.values()], dtype=float)
        sv_c = np.array([x[1] for x in close_rows.values()], dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            vals = np.where(vol_c > 0, sv_c / np.maximum(vol_c, _EPS), np.nan)
        out.loc[pd.Index(keys, dtype=np.int64), "auc_imb_close"] = vals

    # --- previous-day volume profile (broadcast to the day's rows) ----------
    prof = _name_day_profile(pd.DataFrame({"day_ord": day_ord, "high": h,
                                           "low": lo, "close": cl, "volume": v}))
    srt = np.unique(day_ord)
    prev: dict[int, tuple[float, float, float, float]] = {int(srt[i]):
        prof.get(int(srt[i - 1]), (np.nan, np.nan, np.nan, np.nan))
        for i in range(1, len(srt))}
    d_vals = out.index.to_numpy(dtype=np.int64) // _SLOT_KEY_MUL
    for cols, name in (("poc", "poc_prev"), ("vah", "vah_prev"),
                       ("val", "val_prev"), ("share", "va_share_prev")):
        pos = ("poc", "vah", "val", "share").index(cols)
        out[name] = np.array([prev.get(int(dd), (np.nan,) * 4)[pos]
                              for dd in d_vals], dtype=float)

    bk = out.index.to_numpy(dtype=np.int64)
    out.index = pd.MultiIndex.from_arrays(
        [bk // _SLOT_KEY_MUL, bk % _SLOT_KEY_MUL], names=["day_ord", "hour"])
    return out[list(G1_MICRO_FEATURES)].astype(float)


def _g1_arrays(root: Path, panel: HourlyPanel, val_dord: int) -> dict[str, np.ndarray]:
    """G1 arrays as (n, m); one pass over the 1m lake."""
    n, m = int(panel.n), int(panel.m)
    out: dict[str, np.ndarray] = {name: np.full((n, m), np.nan)
                                  for name in G1_MICRO_FEATURES}
    slot_of = fh._slot_map(panel)
    for j, sid in enumerate(panel.secids):
        p = root / sid / "1m.parquet"
        if not p.is_file():
            continue
        c = pd.read_parquet(p, columns=["begin", "open", "high", "low",
                                        "close", "volume"])
        bf = _name_c1_1m(c, val_dord)
        if bf.empty:
            continue
        bd = bf.index.get_level_values("day_ord").to_numpy(dtype=np.int64)
        bh = bf.index.get_level_values("hour").to_numpy(dtype=np.int64)
        brows = np.array([slot_of.get(int(dd) * _SLOT_KEY_MUL + int(hh), -1)
                          for dd, hh in zip(bd, bh)], dtype=np.int64)
        msk = brows >= 0
        rows = brows[msk]
        if len(rows) == 0:
            continue
        for name in G1_MICRO_FEATURES:
            out[name][rows, j] = bf[name].to_numpy(float)[msk]
    return out


# ---------------------------------------------------------------------------
# G2 — futures front-roll daily PIT
# ---------------------------------------------------------------------------


def _front_close_series(family: str, daily_root: Path) -> pd.DataFrame:
    """Front-contract daily close series for one family (index = MOEX dates).

    Rule (PIT-safe, deterministic): every date ``D`` picks the contract with
    the smallest expiry ``> D`` (expiry = the contract's last valid TRADEDATE
    with a finite CLOSE — a public contract property) that has a finite CLOSE
    on ``D``; sources are the combined ``daily/<CODE>.parquet`` files.
    """
    frames: list[tuple[str, pd.Series, pd.Timestamp]] = []
    for p in sorted(daily_root.glob(f"{family.upper()}*.parquet")):
        code = p.name[:-8]
        if "_" in code:
            continue
        try:
            df = pd.read_parquet(p)
        except Exception:
            continue
        df = df[pd.notna(df["TRADEDATE"]) & pd.notna(df["CLOSE"])]
        if len(df) == 0:
            continue
        df["day"] = pd.to_datetime(df["TRADEDATE"]).dt.normalize()
        df = df.drop_duplicates("day").sort_values("day")
        s = df.set_index("day")["CLOSE"].astype(float)
        frames.append((code, s, pd.Timestamp(df["day"].iloc[-1])))
    if not frames:
        return pd.DataFrame(columns=["close"])
    all_dates = sorted(set().union(*[set(s.index) for _, s, _ in frames]))
    closes: dict[pd.Timestamp, float] = {}
    for D in all_dates:
        cand = [e for _, _, e in frames if e > pd.Timestamp(D)]
        if not cand:
            continue
        min_e = min(cand)
        val = np.nan
        for code, s, e in frames:
            if e == min_e and D in s.index and np.isfinite(s[D]):
                val = float(s[D])
                break
        if np.isfinite(val):
            closes[D] = val
    if not closes:
        return pd.DataFrame(columns=["close"])
    return pd.DataFrame({"close": closes}).sort_index()


def _g2_futures_arrays(panel: HourlyPanel, daily_root: Path
                       ) -> tuple[dict[str, np.ndarray], dict]:
    """Front-futures daily ret / vol-z per slot (shift-1 PIT, broadcast)."""
    tord, _ = fh._trading_day_ord(panel)
    n, m = int(panel.n), int(panel.m)
    arrays: dict[str, np.ndarray] = {}
    details: dict[str, dict] = {}
    slot_di = np.asarray(panel.day_idx, dtype=np.int64)
    for fam in FUTURES_FAMILIES:
        fc = _front_close_series(fam, daily_root)
        details[fam] = {"family": fam, "rows": int(len(fc)),
                        "first": str(fc.index[0].date()) if len(fc) else None,
                        "last": str(fc.index[-1].date()) if len(fc) else None}
        if len(fc) < 2:
            arrays[f"fx_daily_ret_{fam}"] = np.full((n, m), np.nan)
            arrays[f"fx_daily_vol_z_{fam}"] = np.full((n, m), np.nan)
            continue
        close = fc["close"].to_numpy(float)
        ret = np.full(len(fc), np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            ret[1:] = close[1:] / close[:-1] - 1.0
        sret = pd.Series(ret)
        mu = sret.rolling(FX_VOLZ_WINDOW, FX_VOLZ_MINP).mean().to_numpy()
        sd = sret.rolling(FX_VOLZ_WINDOW, FX_VOLZ_MINP).std().to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            vz = (ret - mu) / (sd + _EPS)
        fdord = _ordarr(fc.index.to_numpy(dtype="datetime64[us]"))
        day_ret = np.full(len(tord), np.nan)
        day_vz = np.full(len(tord), np.nan)
        for i, ddord in enumerate(tord):
            k = int(np.searchsorted(fdord, int(ddord), side="left")) - 1
            if k >= 0:
                day_ret[i] = ret[k]
                day_vz[i] = vz[k]
        arrays[f"fx_daily_ret_{fam}"] = np.broadcast_to(
            day_ret[slot_di][:, None], (n, m)).copy()
        arrays[f"fx_daily_vol_z_{fam}"] = np.broadcast_to(
            day_vz[slot_di][:, None], (n, m)).copy()
    return arrays, details


# ---------------------------------------------------------------------------
# G2 — sector EW return / vol-z / spread-z + lead-lag
# ---------------------------------------------------------------------------


def _slot_axis_rolling_z(x: np.ndarray, window: int, minp: int) -> np.ndarray:
    s = pd.Series(np.asarray(x, dtype=float))
    mu = s.rolling(window, minp).mean().to_numpy()
    sd = s.rolling(window, minp).std().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return (np.asarray(x, dtype=float) - mu) / (sd + _EPS)


def _g2_sector_arrays(panel: HourlyPanel, ret1h: np.ndarray
                      ) -> dict[str, np.ndarray]:
    n, m = int(panel.n), int(panel.m)
    groups = tuple(SECTOR_GROUPS) + (SECTOR_OTHER,)
    sector_of = {s: SECTOR_MAP_40.get(s, SECTOR_OTHER) for s in panel.secids}
    gidx = {g: np.array([j for j, s in enumerate(panel.secids)
                         if sector_of[s] == g], dtype=np.int64)
            for g in groups}

    sret = np.full((n, m), np.nan)
    sspread = np.full((n, m), np.nan)
    for s in range(n):
        row = ret1h[s]
        for g, js in gidx.items():
            vals = row[js]
            fin = np.isfinite(vals)
            k = int(fin.sum())
            if k == 0:
                continue
            sret[s, js[fin]] = float(np.mean(vals[fin]))
            if k >= 2:
                sspread[s, js[fin]] = float(np.std(vals[fin], ddof=1))

    sret_z = np.full((n, m), np.nan)
    sspread_z = np.full((n, m), np.nan)
    for g, js in gidx.items():
        z = _slot_axis_rolling_z(sret[:, js[0]], SECTOR_Z_WINDOW, SECTOR_Z_MINP)
        sret_z[:, js] = z[:, None]
        z2 = _slot_axis_rolling_z(sspread[:, js[0]], SECTOR_Z_WINDOW,
                                  SECTOR_Z_MINP)
        sspread_z[:, js] = z2[:, None]

    # slot-axis market / breadth series for the lead-lag group
    ew = np.full(n, np.nan)
    br = np.full(n, np.nan)
    for s in range(n):
        row = ret1h[s]
        fin = np.isfinite(row)
        if int(fin.sum()) == 0:
            continue
        ew[s] = float(np.mean(row[fin]))
        br[s] = float(np.mean(row[fin] > 0.0))

    def lag(arr: np.ndarray, k: int) -> np.ndarray:
        o = np.full(n, np.nan)
        if n > k:
            o[k:] = arr[:n - k]
        return o

    srl1 = np.full((n, m), np.nan)
    if n > 1:
        srl1[1:, :] = sret[:n - 1, :]
    return {
        "sector_ret_1h": sret,
        "sector_ret_z": sret_z,
        "sector_spread_z": sspread_z,
        "ew_mkt_ret_l1": np.broadcast_to(lag(ew, 1)[:, None], (n, m)).copy(),
        "ew_mkt_ret_l2": np.broadcast_to(lag(ew, 2)[:, None], (n, m)).copy(),
        "breadth_l1": np.broadcast_to(lag(br, 1)[:, None], (n, m)).copy(),
        "sector_ret_l1": srl1,
    }


# ---------------------------------------------------------------------------
# G3 — PIT calendar
# ---------------------------------------------------------------------------


def _post_holiday_flags(dates: list) -> np.ndarray:
    """1 iff the day re-opens after a non-weekend holiday.

    True iff some calendar day strictly between the previous panel trading day
    and this day is a weekday (Mon-Fri) — i.e. a weekday was not a trading day.
    A pure Fri->Mon weekend break has no intervening weekday -> flag 0.
    """
    nd = len(dates)
    out = np.zeros(nd, dtype=float)
    for i in range(1, nd):
        d0 = pd.Timestamp(dates[i - 1])
        d1 = pd.Timestamp(dates[i])
        if (d1 - d0).days <= 1:
            continue
        t = d0 + pd.Timedelta(days=1)
        hit = False
        while t < d1:
            if t.weekday() < 5:
                hit = True
                break
            t += pd.Timedelta(days=1)
        out[i] = 1.0 if hit else 0.0
    return out


def _g3_day_arrays(panel: HourlyPanel, div_src: Any,
                   tdates: list) -> dict[str, np.ndarray]:
    n_days = len(tdates)
    n, m = int(panel.n), int(panel.m)
    tord = np.array([_dord(t) for t in tdates], dtype=np.int64)

    # --- expiry calendar (monthly 3rd Thursday, df-d2 convention) -----------
    exp_dates: list[pd.Timestamp] = []
    for ts in (pd.Timestamp(d) for d in tdates):
        exp3 = _third_thursday(ts.year, ts.month)
        if exp3 <= ts:
            ny, nm = (ts.year + 1, 1) if ts.month == 12 else \
                (ts.year, ts.month + 1)
            exp3 = _third_thursday(ny, nm)
        exp_dates.append(exp3)
    exp_ord = np.array([_dord(e) for e in exp_dates], dtype=np.int64)
    exp_iso = np.array([(e.isocalendar().year, e.isocalendar().week)
                        for e in exp_dates])

    exp_week_flag = np.zeros(n_days, dtype=float)
    exp_next_bucket = np.full(n_days, np.nan)
    for i, ts in enumerate((pd.Timestamp(d) for d in tdates)):
        wk = (ts.isocalendar().year, ts.isocalendar().week)
        exp_week_flag[i] = 1.0 if wk == tuple(int(v) for v in exp_iso[i]) else 0.0
        r = int(np.searchsorted(tord, exp_ord[i], side="left"))
        dist = float(r - i) if r < n_days else float(n_days - i)
        exp_next_bucket[i] = float(max(int(np.digitize(dist, EXP_NEXT_BP)) - 1, 0))

    # --- holidays / short sessions / month / quarter ends -------------------
    post_hol = _post_holiday_flags(tdates)
    day_max_hour = np.full(n_days, -1, dtype=np.int64)
    for s in range(panel.n):
        di = int(panel.day_idx[s])
        if int(panel.slot_hour[s]) > day_max_hour[di]:
            day_max_hour[di] = int(panel.slot_hour[s])
    short = np.where(day_max_hour <= SHORT_SESSION_MAX_HOUR, 1.0, 0.0)
    eom = np.zeros(n_days, dtype=float)
    eoq = np.zeros(n_days, dtype=float)
    wom = np.zeros(n_days, dtype=float)
    for i, d in enumerate(tdates):
        ts = pd.Timestamp(d)
        if i == n_days - 1 or pd.Timestamp(tdates[i + 1]).month != ts.month:
            eom[i] = 1.0
        if i == n_days - 1 or pd.Timestamp(tdates[i + 1]).to_period("Q") \
                != ts.to_period("Q"):
            eoq[i] = 1.0
        wom[i] = float(min((ts.day - 1) // 7 + 1, WEEK_OF_MONTH_MAX))

    # --- div_ex_days_ahead (declared_date <= slot; ex = last_buy_date+1) ----
    dexa = np.full((n_days, m), np.nan)
    if div_src is not None:
        dv = div_src
        if isinstance(dv, (str, Path)):
            dv = pd.read_parquet(Path(dv))
        if dv is not None and len(dv) and "declared_date" in dv.columns \
                and "last_buy_date" in dv.columns:
            dv = dv.copy()
            dv["secid"] = dv["secid"].astype(str)
            dl = pd.to_datetime(dv["declared_date"], errors="coerce")
            lb = pd.to_datetime(dv["last_buy_date"], errors="coerce")
            ex = lb + pd.Timedelta(days=1)
            sid = dv["secid"].to_numpy()
            sid_idx = {s: j for j, s in enumerate(panel.secids)}
            decl_ord = np.array([_dord(x) if pd.notna(x) else -1
                                 for x in dl.to_list()], dtype=np.int64)
            ex_ord = np.array([_dord(x) if pd.notna(x) else -1
                               for x in ex.to_list()], dtype=np.int64)
            events: dict[int, list[tuple[int, int]]] = {j: [] for j in range(m)}
            for k in range(len(dv)):
                j = sid_idx.get(sid[k])
                if j is None or decl_ord[k] < 0 or ex_ord[k] < 0:
                    continue
                dr = int(np.searchsorted(tord, decl_ord[k], side="left"))
                if dr >= n_days:
                    continue
                erdi = int(np.searchsorted(tord, ex_ord[k], side="left"))
                events[j].append((dr, erdi))
            for j in range(m):
                evs = sorted(events[j])
                if not evs:
                    continue
                e = 0
                cur_ex = -1
                for i in range(n_days):
                    while e < len(evs) and evs[e][0] <= i:
                        cur_ex = evs[e][1]
                        e += 1
                    if cur_ex >= 0:
                        dexa[i, j] = float(cur_ex - i)
    slot_di = np.asarray(panel.day_idx, dtype=np.int64)
    return {
        "exp_week_flag": np.broadcast_to(exp_week_flag[slot_di][:, None],
                                         (n, m)).copy(),
        "exp_next_bucket": np.broadcast_to(exp_next_bucket[slot_di][:, None],
                                           (n, m)).copy(),
        "div_ex_days_ahead": dexa[slot_di],
        "post_holiday_flag": np.broadcast_to(post_hol[slot_di][:, None],
                                             (n, m)).copy(),
        "short_session_flag": np.broadcast_to(short[slot_di][:, None],
                                              (n, m)).copy(),
        "eom_flag": np.broadcast_to(eom[slot_di][:, None], (n, m)).copy(),
        "eoq_flag": np.broadcast_to(eoq[slot_di][:, None], (n, m)).copy(),
        "week_of_month": np.broadcast_to(wom[slot_di][:, None], (n, m)).copy(),
    }


# ---------------------------------------------------------------------------
# the frozen entry point
# ---------------------------------------------------------------------------


def build_c1_features(hourly: pd.DataFrame, panel: HourlyPanel,
                      candles_root: str | Path,
                      futures_daily_root: str | Path | None,
                      div_path: str | Path | pd.DataFrame | None, *,
                      val_end=None) -> tuple[dict[str, np.ndarray], dict]:
    """All ``df-c1`` NEW features as ``(n, m)`` panel arrays.

    Args:
        hourly: hourly cache (validates the val_end cutoff and the secid
            universe; the new features derive everything from the panel + 1m
            lake + futures/dividend sources).
        panel: canonical :class:`HourlyPanel`.
        candles_root: ``.../candles`` with ``<SECID>/1m.parquet`` per name.
        futures_daily_root: ``.../daily`` of the futures lake; ``None`` -> NaN
            futures features.
        div_path: dividends parquet (``declared_date``, ``last_buy_date``).

    Returns:
        ``(arrays, details)`` — ``arrays`` maps every ``NEW_FEATURES`` name to
        an ``(n, m)`` float array; ``details`` carries per-family futures
        front-series info (manifest / QA / determinism logging).
    """
    if val_end is None:
        from nn_robot.signal.hg_portfolio_metrics import VAL_END as VE
        val_end = VE
    h = hourly.copy()
    h["day"] = pd.to_datetime(h["day"])
    if h["day"].max() > pd.Timestamp(val_end):
        raise AssertionError(
            f"hourly cache contains days > val_end ({val_end}): {h['day'].max()}")
    if set(h["secid"].astype(str).unique()) != set(panel.secids):
        raise ValueError("hourly secids do not match panel.secids")
    n, m = int(panel.n), int(panel.m)
    val_dord = _dord(pd.Timestamp(val_end))
    ret1h = fh.own_hourly_returns(panel.close)

    arrays: dict[str, np.ndarray] = {}

    # G1 — 1m microstructure (one pass over the 1m lake)
    arrays.update(_g1_arrays(Path(candles_root), panel, val_dord))

    # G2 — futures front-roll daily PIT
    fdet: dict = {}
    if futures_daily_root is not None:
        daily_root = Path(futures_daily_root)
        if daily_root.is_dir():
            a, fdet = _g2_futures_arrays(panel, daily_root)
            arrays.update(a)
    for fam in FUTURES_FAMILIES:
        arrays.setdefault(f"fx_daily_ret_{fam}", np.full((n, m), np.nan))
        arrays.setdefault(f"fx_daily_vol_z_{fam}", np.full((n, m), np.nan))

    # G2 — sector + lead-lag
    arrays.update(_g2_sector_arrays(panel, ret1h))

    # G3 — calendar
    _, tdates = fh._trading_day_ord(panel)
    arrays.update(_g3_day_arrays(panel, div_path, tdates))

    missing = set(NEW_FEATURES) - set(arrays)
    if missing:
        raise AssertionError(f"missing new features: {sorted(missing)}")
    extras = set(arrays) - set(NEW_FEATURES)
    if extras:
        raise AssertionError(f"unexpected new-feature keys: {sorted(extras)}")
    for name in NEW_FEATURES:
        a = np.asarray(arrays[name], dtype=float)
        if a.shape != (n, m):
            raise AssertionError(f"{name} shape {a.shape} != {(n, m)}")
        arrays[name] = a
    return arrays, {"futures_front": fdet, "groups": {
        "micro": list(G1_MICRO_FEATURES), "cross": list(G2_CROSS_FEATURES),
        "cal": list(G3_CAL_FEATURES)}}


__all__ = [
    "G1_MICRO_FEATURES", "G2_CROSS_FEATURES", "G3_CAL_FEATURES",
    "NEW_FEATURES", "GROUP_MAP", "GROUP_BASE",
    "FUTURES_FAMILIES", "MOMENT_WINDOWS", "JUMP_MAD_MULT", "VPIN_N_BUCKETS",
    "build_c1_features",
]
