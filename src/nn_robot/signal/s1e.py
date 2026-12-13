"""S1e weekly-position book engine (signal-forge wave S1e).

Pure helpers (no data I/O) implementing the pre-registered mechanics of
T-20261214-36: managed exit on 1m first-touch, monthly top-10-by-value book at
0.4 % risk, delta-vs-blind month-block bootstrap, within-month placebo, FDR,
and a report-only cap-3 greedy fill. All numbers in R units with a single
leg cost `COST_R = COST_FRAC/SL = 0.075` (stocks, SL 5 %).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SL = 0.05          # stop-loss (5 %), 1R
TP1 = 0.05         # first target +5 % = +1R (half exits)
TP2 = 0.15         # second target +15 % = +3R (rest)
H = 10             # holding window, trading days
RISK = 0.004       # 0.4 % of equity risked per trade
TOP = 10           # book: top-10 by value per month
COST_FRAC = 0.00375
COST_R = COST_FRAC / SL   # 0.075 -> leg cost in R units


def _touch_idx(mask: np.ndarray) -> int:
    """First True index in a boolean mask, -1 if none."""
    return int(np.argmax(mask)) if mask.any() else -1


def managed_r(entry_px: float, day_hi: list[np.ndarray], day_lo: list[np.ndarray],
              final_close: float, sl: float = SL, tp1: float = TP1, tp2: float = TP2,
              ) -> tuple[float, int]:
    """Managed weekly exit. Returns (R, exit_day_offset).

    day_hi/day_lo: per-window-day arrays of 1m high/low (continuous bars,
    the 09:59 auction print is excluded). Half exits at TP1 (the very bar
    where TP1 is hit), the rest gets a BE stop at the entry price and runs to
    TP2; on timeout the rest marks to the close of the last window day.
    SL-first wins within a single bar. exit_day_offset in 0..H-1 window days.
    Non-finite / non-positive entry => (nan, -1).
    """
    if not (np.isfinite(entry_px) and entry_px > 0):
        return np.nan, -1.0
    sl_px = entry_px * (1 - sl)
    tp1_px = entry_px * (1 + tp1)
    tp2_px = entry_px * (1 + tp2)
    half = 0.0
    scanning_rest = False
    for di, (hday, lday) in enumerate(zip(day_hi, day_lo)):  # type: ignore[arg-type]
        hi = np.asarray(hday, dtype=float)
        lo = np.asarray(lday, dtype=float)
        ok = np.isfinite(hi) & np.isfinite(lo) & (lo > 0) & (hi > 0)
        hi = np.where(ok, hi, np.nan)
        lo = np.where(ok, lo, np.nan)
        if len(hi) == 0:
            continue
        if not scanning_rest:
            i_sl = _touch_idx(lo <= sl_px)
            i_tp1 = _touch_idx(hi >= tp1_px)
            if i_sl >= 0 and (i_tp1 < 0 or i_sl <= i_tp1):
                return -1.0, di
            if i_tp1 >= 0:
                half = 0.5 * (tp1 / sl)
                lo = lo[i_tp1 + 1:]
                hi = hi[i_tp1 + 1:]
                scanning_rest = True
            else:
                continue
        if scanning_rest:
            i_be = _touch_idx(lo <= entry_px)
            i_tp2 = _touch_idx(hi >= tp2_px)
            if i_be >= 0 and (i_tp2 < 0 or i_be <= i_tp2):
                return half, di
            if i_tp2 >= 0:
                return half + 0.5 * (tp2 / sl), di
    # timeout: mark to close of the last window day
    if np.isfinite(final_close) and final_close > 0:
        mark_R = (final_close / entry_px - 1.0) / sl
        return (half + 0.5 * mark_R) if half > 0 else mark_R, H - 1
    return np.nan, -1.0


def shortday_r(entry_px: float, exit_px: float, sl: float = SL) -> float:
    """Single-day short (F2 M1a): R = (entry - exit)/entry / SL."""
    if not (np.isfinite(entry_px) and np.isfinite(exit_px)) or entry_px <= 0:
        return np.nan
    return (entry_px - exit_px) / entry_px / sl


def month_grid(start: str = "2019-01", end: str = "2025-04") -> list[str]:
    return list(pd.period_range(start, end, freq="M").astype(str))


def book_series(trades: pd.DataFrame, months: list[str], cost_r: float = COST_R,
                top: int = TOP, risk: float = RISK) -> pd.Series:
    """Full-length monthly book series (0-fill). trades must have month/value/R.

    Each non-zero month = RISK * sum(top-10-by-value (R - cost_r)) * 100 (%).
    """
    if trades is None or len(trades) == 0:
        return pd.Series(0.0, index=months, name="book", dtype=float)
    x = trades.copy()
    x["net"] = x["R"] - cost_r
    msum = {}
    for m, gg in x.groupby("month"):
        top10 = gg.sort_values("value", ascending=False).head(top)
        msum[m] = float(np.sum(top10["net"].to_numpy())) * risk * 100.0
    return pd.Series([msum.get(m, 0.0) for m in months], index=months, name="book", dtype=float)


def book_stats(bf: pd.Series, months: list[str]) -> dict:
    """Mean/p5/worst over the full 0-fill grid + non-empty-month mean."""
    vals = bf.reindex(months).to_numpy(dtype=float)
    ne = bf[bf != 0.0]
    return {
        "book_pct_month": round(float(vals.mean()), 4),
        "book_p5_pct": round(float(np.percentile(vals, 5.0)), 4),
        "book_worst_pct": round(float(vals.min()), 4),
        "months_nonempty": int(len(ne)),
    }


def delta_bootstrap(bf: pd.Series, b0: pd.Series, months: list[str],
                    nboot: int = 2000, seed: int = 20261214) -> dict:
    """Δ = mean(book_f - book_blind) + month-block bootstrap CI (5/95 %)."""
    d = (bf.reindex(months) - b0.reindex(months)).to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(d))
    bs = np.empty(nboot)
    for i in range(nboot):
        m = rng.choice(idx, size=len(d), replace=True)
        bs[i] = d[m].mean()
    return {
        "delta_pct_month": round(float(d.mean()), 4),
        "ci_lb": round(float(np.percentile(bs, 5.0)), 4),
        "ci_ub": round(float(np.percentile(bs, 95.0)), 4),
        "ci_lb_gt_0": bool(np.percentile(bs, 5.0) > 0.0),
        "p_positive": round(float((bs > 0.0).mean()), 4),
    }


def _subset_book_mean(x: pd.DataFrame, top: int = TOP, risk: float = RISK) -> float:
    vals = []
    for _m, gg in x.groupby("month"):
        vals.append(float(np.sum(gg.sort_values("value", ascending=False).head(top)["net"].to_numpy())))
    if not vals:
        return 0.0
    return float(np.mean(vals)) * risk * 100.0


def placebo_p(trades: pd.DataFrame, cost_r: float = COST_R, b: int = 200,
              seed: int = 20261214, top: int = TOP, risk: float = RISK) -> float:
    """Within-month permutation of R_net. p = P(placebo mean book >= actual)."""
    if trades is None or len(trades) == 0:
        return 1.0
    x = trades.copy()
    x["net"] = x["R"] - cost_r
    actual = _subset_book_mean(x)
    rng = np.random.default_rng(seed)
    groups = list(x.groupby("month"))
    cnt = 0
    for _ in range(b):
        nets = [rng.permutation(g["net"].to_numpy()) for _m, g in groups]
        y = x.copy()
        y["net"] = np.concatenate(nets)
        if _subset_book_mean(y) >= actual:
            cnt += 1
    return round(cnt / b, 4)


def fdr_bh(pvals: dict[str, float]) -> dict[str, float]:
    """Benjamini-Hochberg corrected q-values over a named dict of p-values."""
    keys = list(pvals.keys())
    ps = np.array([pvals[k] for k in keys])
    order = np.argsort(ps)
    m = len(ps)
    q = np.full(m, np.nan)
    cum = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        cum = min(cum, ps[i] * m / (rank + 1))
        q[i] = cum
    return {k: round(float(q[i]), 4) for i, k in enumerate(keys)}


def cap3_greedy(trades: pd.DataFrame, months: list[str], cost_r: float = COST_R,
                max_pos: int = 3, top: int = TOP) -> pd.Series:
    """Report-only: date-ordered greedy with <=max_pos concurrent open slots.

    trades must have entry_day/exit_day (datetimes), value, R. Entries sorted
    by (entry_day, -value). Returns full-length 0-fill monthly series.
    """
    months_dt = [pd.Period(m, freq="M").start_time for m in months]
    months_dt_map = {pd.Period(m, freq="M"): i for i, m in enumerate(months)}
    if trades is None or len(trades) == 0:
        return pd.Series(0.0, index=months, name="book", dtype=float)
    t = trades.copy()
    t["net"] = t["R"] - cost_r
    t = t.sort_values(["entry_day", "value"], ascending=[True, False])
    open_pos: list[pd.Timestamp] = []
    monthly = np.zeros(len(months))
    for _, r in t.iterrows():
        open_pos = [e for e in open_pos if e > r["entry_day"]]
        if len(open_pos) >= max_pos:
            continue
        open_pos.append(r["exit_day"])
        key = pd.Timestamp(r["entry_day"]).to_period("M")
        if key in months_dt_map:
            monthly[months_dt_map[key]] += float(r["net"])
    return pd.Series(monthly * RISK * 100.0, index=months, name="book", dtype=float)


def screen_cond(c: pd.Series, h: pd.Series) -> pd.Series:
    """F3 price screen flags (signal day D, entry day D+1). All PIT <= D-1.

    reversal_5 <= -0.02, momentum_20 <= -0.02, dist52 >= -0.12, vol_z <= 0.5.
    """
    close_p1 = c.shift(1)
    reversal_5 = close_p1 / c.shift(6) - 1.0
    momentum_20 = close_p1 / c.shift(21) - 1.0
    hi252 = h.shift(1).rolling(252).max()
    dist52 = close_p1 / hi252 - 1.0
    r = c.pct_change()
    v21 = r.rolling(21).std()
    v21m = v21.rolling(252).mean()
    v21s = v21.rolling(252).std()
    vol_z = (v21 - v21m) / v21s
    return (reversal_5 <= -0.02) & (momentum_20 <= -0.02) & (dist52 >= -0.12) & (vol_z <= 0.5)
