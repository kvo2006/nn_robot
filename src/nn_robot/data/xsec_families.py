"""S2b family-wide cross-sectional signals (PLAN-20261208e S2b, pre-reg T-20261208-13).

The six registered, testable signals (F1b BLOCKED-for-data, F2/F3/F5b
infeasible-by-coverage, see ``docs/experiments/TRIALS.md`` T-20261208-13):

    F1a ``size``     = ln(ISSUESIZE)            (cross-sectional tilt, constant per name)
    F4a ``flow``     = z20(signed_value / sum(value)), from the 1m lake (2019+)
    F4b ``oc``       = z20((close-open)/(high-low)), guard high<=low -> NaN
    F4c ``vwapdev``  = z20(close/waprice - 1), waprice>0 else NaN
    F5a ``rateb``    = z126( beta to dRGBITR, 126d rolling regression, PIT <= D-1 ), 2019+
    F6a ``monthend`` = we_d * z20(ret5), we_d=1 on the last 3 trading days of a month

Every signal is a wide ``[day x secid]`` frame aligned to the judge panel
index/columns; ``NaN`` cells are simply skipped by the judge (per-day rank
over the non-NaN subset).  ``z``-score helpers roll per-secid over *time*
(trading days of the full panel calendar), matching the canonical ``lowturn``
convention (std==0 -> NaN).

Pure + deterministic: no RNG, no network, no writes.  Reading the read-only
1m lake (F4a) and the panel is plain I/O.  The CLI owns the F1a ISSUESIZE
fetch + cache and the report.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

# --- registered construction knobs (pre-reg T-20261208-13) --------------------
Z_WINDOW, Z_MIN_PERIODS = 20, 12        # default z-window (as canonical lowturn)
RATEB_WINDOW, RATEB_MIN_PERIODS = 126, 63   # F5a regression window / min pairs
RATEB_Z_WINDOW, RATEB_Z_MIN = 126, 63       # F5a final standardization
MONTH_END_DAYS = 3                      # F6a: last 3 trading days of the month
MIN_IC_DAYS = 30                        # year-sign gate: years with >= 30 IC days


# ---------------------------------------------------------------------------
# rolling z-score helpers
# ---------------------------------------------------------------------------
def zscore(x: pd.DataFrame, window: int = Z_WINDOW,
           min_periods: int = Z_MIN_PERIODS) -> pd.DataFrame:
    """Per-secid rolling z-score ``(x - mu)/sd`` over trading days.

    ``sd == 0`` (a degenerate, constant window) maps to ``NaN`` -- a constant
    signal would otherwise yield ``+/-inf``-sized extremes that silently
    dominate the per-day rank; the judge skips NaN cells instead.
    """
    mu = x.rolling(window, min_periods=min_periods).mean()
    sd = x.rolling(window, min_periods=min_periods).std(ddof=0)
    return (x - mu) / sd.replace(0.0, np.nan)


# ---------------------------------------------------------------------------
# F1a size (cross-sectional tilt)
# ---------------------------------------------------------------------------
def size_signal(issuesize: dict[str, float] | pd.Series,
                close: pd.DataFrame) -> pd.DataFrame:
    """F1a: ``ln(ISSUESIZE)`` broadcast over every day (constant per name).

    ISSUESIZE is a *current snapshot* (constant in time), so a by-time z20 is
    degenerate (std=0 -> NaN, pre-reg F1a correction).  The judge ranks per
    day over the non-NaN subset, which is exactly the intended per-day
    cross-sectional size tilt.  Names with missing/zero ISSUESIZE are NaN.
    """
    if isinstance(issuesize, pd.Series):
        mapping: dict[str, float] = {
            str(k): float(v) for k, v in issuesize.items()
            if v == v and v is not None and float(v) > 0
        }
    else:
        mapping = {
            str(k): float(v) for k, v in issuesize.items()
            if v is not None and float(v) > 0
        }
    idx, cols = close.index, close.columns
    ln = pd.Series(np.nan, index=cols, dtype=float)
    for secid, v in mapping.items():
        if secid in cols:
            ln[secid] = math.log(v)
    arr = np.repeat(ln.to_numpy(dtype=float)[None, :], len(idx), axis=0)
    return pd.DataFrame(arr, index=idx, columns=cols, dtype=float)


# ---------------------------------------------------------------------------
# F4a flow (signed value share from the 1m lake)
# ---------------------------------------------------------------------------
def signed_value_share_1m(frame: pd.DataFrame) -> pd.Series:
    """Per-day signed value share for one secid: ``sum(signed)/sum(value)``.

    Bar sign = ``sign(close - prev_close)`` with ``prev_close`` the previous
    bar of the *same day*; the first bar of each day has no in-day predecessor
    and is excluded from the day's share *entirely* (both the signed numerator
    and the total-value denominator), so a single-bar day yields NaN via the
    zero-sum guard (pre-reg T-20261208-13 F4a).  Output indexed by naive UTC
    date (matching the panel day).
    """
    b = pd.to_datetime(frame["begin"])
    if getattr(b.dt, "tz", None) is not None:
        b = b.dt.tz_localize(None)
    day = b.dt.normalize()
    first = day != day.shift(1)
    prev_close = pd.Series(frame["close"].astype(float)).shift(1).to_numpy()
    prev_close = np.where(np.asarray(first).astype(bool), np.nan, prev_close)
    sgn = np.sign(frame["close"].astype(float).to_numpy() - prev_close)
    signed = sgn * frame["value"].astype(float).to_numpy()
    keep = ~np.asarray(first).astype(bool)
    tmp = pd.DataFrame({"day": day.to_numpy(),
                        "signed": np.where(keep, signed, 0.0),
                        "value": np.where(keep, frame["value"].astype(float).to_numpy(),
                                          0.0)})
    g = tmp.groupby("day", sort=True)[["signed", "value"]].sum()
    flow = g["signed"] / g["value"].where(g["value"] != 0.0)
    flow.index = pd.DatetimeIndex(flow.index)
    return flow.sort_index()


def flow_signal(one_min_root: Path | str, close: pd.DataFrame,
                window: int = Z_WINDOW,
                min_periods: int = Z_MIN_PERIODS) -> pd.DataFrame:
    """F4a: per-secid daily signed-value share -> wide z20 frame (2019+).

    Reads only ``begin/close/value`` of each ``<one_min_root>/<SECID>/1m.parquet``;
    names without a 1m file keep an all-NaN column.  Wide frame is assembled
    column-by-column (never the whole lake in memory).
    """
    root = Path(one_min_root)
    idx, cols = close.index, close.columns
    out = pd.DataFrame(index=idx, columns=cols, dtype=float)
    for secid in cols:
        p = root / secid / "1m.parquet"
        if not p.exists():
            continue
        frame = pd.read_parquet(p, columns=["begin", "close", "value"])
        flow = signed_value_share_1m(frame)
        out[secid] = flow.reindex(idx).to_numpy()
    return zscore(out, window, min_periods)


# ---------------------------------------------------------------------------
# F4b / F4c — intraday-bar shapes from the panel
# ---------------------------------------------------------------------------
def oc_signal(close: pd.DataFrame, open_: pd.DataFrame, high: pd.DataFrame,
              low: pd.DataFrame, window: int = Z_WINDOW,
              min_periods: int = Z_MIN_PERIODS) -> pd.DataFrame:
    """F4b: ``z20((close-open)/(high-low))``; ``high<=low`` -> NaN."""
    rng = high - low
    oc = (close - open_) / rng.where(rng > 0)
    return zscore(oc, window, min_periods)


def vwapdev_signal(close: pd.DataFrame, waprice: pd.DataFrame,
                   window: int = Z_WINDOW,
                   min_periods: int = Z_MIN_PERIODS) -> pd.DataFrame:
    """F4c: ``z20(close/waprice - 1)``; ``waprice<=0`` -> NaN."""
    dev = close / waprice.where(waprice > 0) - 1.0
    return zscore(dev, window, min_periods)


# ---------------------------------------------------------------------------
# F5a rate sensitivity (beta to RGBITR)
# ---------------------------------------------------------------------------
def _rate_beta_series(asset_ret: pd.Series, rgb_ret: pd.Series,
                      window: int = RATEB_WINDOW,
                      min_periods: int = RATEB_MIN_PERIODS) -> pd.Series:
    """Rolling beta of ``asset_ret`` vs ``rgb_ret``, shifted 1 day (PIT).

    ``beta_t = cov_{126}(a, r)/var_{126}(r)`` estimated at close of day ``t``
    from data ``<= t``, then ``.shift(1)`` so the signal used *on* day ``t``
    only sees information up to ``t-1``.  NaN where the window is short or
    ``var == 0``.
    """
    d = pd.DataFrame({"a": asset_ret, "r": rgb_ret})
    cov = d["a"].rolling(window, min_periods=min_periods).cov(d["r"])
    var = d["r"].rolling(window, min_periods=min_periods).var()
    beta = cov / var.replace(0.0, np.nan)
    return beta.shift(1)


def rate_beta_signal(close: pd.DataFrame, rgb_close: pd.Series,
                     window: int = RATEB_WINDOW,
                     min_periods: int = RATEB_MIN_PERIODS,
                     z_window: int = RATEB_Z_WINDOW,
                     z_min: int = RATEB_Z_MIN) -> pd.DataFrame:
    """F5a: ``z126(beta to dRGBITR)`` per secid, PIT <= D-1, valid 2019+.

    ``rgb_close`` is the RGBITR ``CLOSE`` series (``TRADEDATE`` index) read
    from the v1-basis lake; days before 2019 stay NaN (no RGBITR history).
    """
    drgb = rgb_close.astype(float).pct_change(fill_method=None)
    drgb_al = drgb.reindex(close.index)
    a_ret = close.pct_change(fill_method=None)
    idx, cols = close.index, close.columns
    out = pd.DataFrame(index=idx, columns=cols, dtype=float)
    for secid in cols:
        beta = _rate_beta_series(a_ret[secid], drgb_al, window, min_periods)
        out[secid] = beta.to_numpy()
    return zscore(out, z_window, z_min)


# ---------------------------------------------------------------------------
# F6a month-end calendar interaction
# ---------------------------------------------------------------------------
def month_end_flags(index: pd.Index, n_days: int = MONTH_END_DAYS) -> pd.Series:
    """1 on the last ``n_days`` trading days of each calendar month.

    Worked out on the *panel day index* order (a month with <= n_days rows is
    fully flagged).  Returns an int Series aligned to ``index``.
    """
    idx = pd.DatetimeIndex(index)
    months = idx.to_period("M")
    flags = pd.Series(0, index=idx, dtype=int)
    for m in pd.unique(months):
        pos = np.flatnonzero(months == m)
        if len(pos) <= n_days:
            flags.iloc[pos] = 1
        else:
            flags.iloc[pos[-n_days:]] = 1
    return flags


def month_end_signal(close: pd.DataFrame, window: int = Z_WINDOW,
                     min_periods: int = Z_MIN_PERIODS,
                     n_days: int = MONTH_END_DAYS) -> pd.DataFrame:
    """F6a: ``we_d * z20(ret5)`` — signal only on month-end days, else NaN.

    ``ret5 = close.pct_change(5)`` (trailing 5-day return at close D, PIT).
    Off-event days are NaN so the per-day cross-rank is not degenerate
    (an all-zero cross-section would rank randomly).
    """
    ret5 = close.pct_change(5, fill_method=None)
    z = zscore(ret5, window, min_periods)
    we = np.repeat((month_end_flags(close.index, n_days) == 1).to_numpy()[:, None],
                   close.shape[1], axis=1)
    return z.where(pd.DataFrame(we, index=z.index, columns=z.columns))


# ---------------------------------------------------------------------------
# done_when helpers (pre-reg T-20261208-13 §(а/b/в) + year-sign rule)
# ---------------------------------------------------------------------------
def no_flip(pnl_bps_up: float, pnl_bps_down: float) -> bool:
    """(а) no-flip bit: ``NOT( up <= 0 AND |up| > down )``.

    Catches a "bet on falling market" (lowrange train +14.28/-27.9 -> flip);
    the canonical lowturn +8.13/-1.37 is no-flip because |up|=1.37 < down.
    """
    return not (pnl_bps_up <= 0 and abs(pnl_bps_up) > pnl_bps_down)


def year_sign_ok(st: dict[str, Any]) -> tuple[bool, list[int]]:
    """Year-sign bit: every calendar year with >= 30 IC days has IC > 0.

    Years with < 30 IC days are coverage-holes (2016-2018 for F4/F5), not
    violations; they are returned for documentation.
    """
    bad: list[int] = []
    by_year: dict = st.get("rank_ic_by_year", {})
    for yr in sorted(by_year):
        d = by_year[yr]
        if d.get("days", 0) >= MIN_IC_DAYS and d.get("ic", 0.0) <= 0:
            bad.append(int(yr))
    return len(bad) == 0, bad


_BITS = ("rank_ic_ge_0.02", "monotonicity_ge_0.3", "gross_bps_day_ge_2.0",
         "net_sharpe_mo_ge_0.25", "no_flip", "year_sign_ok")


def signal_pass_bits(res: dict[str, dict[str, Any]]) -> tuple[bool, dict]:
    """Per-segment done_when bits + the per-signal PASS (both segments).

    Returns ``(pass, {"train": {...}, "val": {...}})``; ``pass`` requires all
    six bits in *both* ``train`` and ``val`` (rank-IC >= 0.02, monotonicity
    >= +0.3, gross >= +2 bps/day, net-Sharpe >= 0.25, no-flip, year-sign).
    """
    bits: dict[str, dict[str, Any]] = {}
    ok = True
    for seg in ("train", "val"):
        st = res[seg]
        ysign, ybad = year_sign_ok(st)
        b: dict[str, Any] = {
            "rank_ic_ge_0.02": st["rank_ic"] >= 0.02,
            "monotonicity_ge_0.3": st["monotonicity"] >= 0.3,
            "gross_bps_day_ge_2.0": st["gross_bps_day"] >= 2.0,
            "net_sharpe_mo_ge_0.25": (st.get("net_sharpe_mo") is not None
                                      and st["net_sharpe_mo"] >= 0.25),
            "no_flip": no_flip(st["pnl_bps_up"], st["pnl_bps_down"]),
            "year_sign_ok": bool(ysign),
            "year_sign_fail_years": ybad,
            "n_ic_days_lt_30_years": [
                int(yr) for yr in sorted(st["rank_ic_by_year"])
                if st["rank_ic_by_year"][yr].get("days", 0) < MIN_IC_DAYS],
        }
        bits[seg] = b
        ok = ok and all(b[k] for k in _BITS)
    return bool(ok), bits


def sum_ir2(component_netsh: dict[str, float | None],
            threshold: float = 0.25) -> tuple[float, list[str]]:
    """(в) Σ(net_sharpe_mo_val)² over components with val net-Sharpe ≥ 0.25.

    This is the portfolio aggregate: even with 6 individually-PASS components
    the gate still fails if the sum is < 0.676 (= 0.822²).
    """
    total = 0.0
    used: list[str] = []
    for name in sorted(component_netsh):
        v = component_netsh[name]
        if v is not None and float(v) >= threshold:
            total += float(v) * float(v)
            used.append(name)
    return round(float(total), 6), used


def daily_gross(book: pd.DataFrame, r_next: pd.DataFrame) -> pd.Series:
    """Per-day gross P&L ``sum(book * r_next)`` (the cross-corr input)."""
    return (book * r_next).sum(axis=1)
