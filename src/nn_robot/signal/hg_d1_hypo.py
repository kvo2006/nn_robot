"""D1 «Гипотезы с механизмом» — PLAN-20261219s (pre-reg T-20261219-62).

Six event-conditional hypotheses with an explicit economic mechanism, each
expressed on the canonical hourly 40u object as a ``(score, sides)`` event track
consumed by :func:`nn_robot.signal.hg_hourly_judge.judge_rollout_hourly`
(G0 plan+guards: k=5, trail 8 %, TP 20 %, T+7′, plan sizing, allow=both).
Every event cell carries a **finite score** and a **signed direction**
(``sides`` ∈ {+1, −1}); outside the event ``score=NaN`` and ``sides=0``, so the
judge can only ever enter names on event cells.

Hypotheses (frozen, pre-registered — do not tune):
1. **H-div-pre** — dividend pre-ex window ``[ex−5, ex−1]`` *trading* days
   (ex = ``last_buy_date+1``, PIT announcement); entry at the name's *own first
   bar* of the first trading day of the window; SHORT (``sides=−1``).  Mechanism:
   dividend-capture risk pulls the price down into the ex-date (D0: `DV_-5..-1`
   H8 net −60.6 bp, n 15890, stable 7/7).
2. **H-div-ex** — ex-dividend day (``DV_0``); entry at the name's own first bar;
   SHORT.  Mechanism: ex-gap / mechanical negative drift on the ex day
   (D0: `DV_0` H8 −30.67 bp, n 3160, 6/6).
3. **H-shock** — slot where |own 1h ret| is in the slot's cross-sectional top
   decile (≥ p90) **and** volume-z ≥ +1 (200 own bars); entry that slot;
   two-sided reversal ``sides = −sign(ret)``.  Mechanism: short-term overreaction
   on volume-confirmed shocks (plan §3 D1 «удар+объём»).
4. **H-vol** — slot with volume-z ≥ +2 (no |ret| condition); entry that slot;
   two-sided reversal ``−sign(ret)``.  Mechanism: transient volume imbalance
   mean-reverts.
5. **H-gap** — first own bar of a day with |overnight gap| (open vs prev-day
   close) in the day's top cross-sectional decile; two-sided fade
   ``sides = −sign(gap)``.  Mechanism: overreaction to the overnight move / thin
   overnight liquidity (D0: overnight ≈ 8.23 % of variance).
6. **H-exp** — first own bar of each trading day inside the expiration window
   (3rd Thursday of the month ±3 *calendar* days); two-sided reversal
   ``−sign(ret)``.  Mechanism: pinning / vol compression around derivatives
   expiry (weak, honest diagnostic).

PIT hygiene: every trigger only uses data **known at the close of the trigger
bar** (the just-closed own 1h return / volume-z / overnight gap / calendar), the
judge fills ≥ T+7′ from the entry table, and the panel is bounded at
VAL_END (2025-04-23).  ``test`` (≥ 2025-04-24) is never read (asserted in the
panel builder; audited ``n_test_in_aggregates=0``).  The dividend source may
contain ex-dates ≥ VAL_END — those are inert (entry days > VAL_END dropped).

Selection is rule-based and pre-registered (``select_hypos``): candidate
⇔ ``net_ev_trade > 0 ∧ trades_total ≥ 100 ∧ stable_years ≥ 5 ∧ active_years ≥ 5``;
pick ≤ 3 with the largest point net EV/trade; at 0 candidates the **fallback**
is the 2 with the largest point EV (no significance selection, reported
honestly).  Determinism: no RNG in any builder (``kind='stable'`` sorts);
seeded RNG only in the paired bootstrap and the direction-placebo.  CPU-only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nn_robot.signal.hg_portfolio_metrics import VAL_END
from nn_robot.signal.hg_hourly_judge import HourlyPanel
from nn_robot.data.hg_d0_stats import (
    own_prev_close, own_hourly_returns, first_of_day_mask,
    VOLZ_WINDOW, VOLZ_MINP,
)

# ---------------------------------------------------------------------------
# frozen D1 parameters (pre-reg T-20261219-62; do not tune)
# ---------------------------------------------------------------------------

HYPONAMES = ("H-div-pre", "H-div-ex", "H-shock", "H-vol", "H-gap", "H-exp")

DIV_PRE_DAYS = 5            # pre-ex window = [ex-5, ex-1] trading days
DIV_PRE_SIGN = -1           # SHORT the pre-ex window
DIV_EX_SIGN = -1            # SHORT the ex day
VOLZ_SHOCK = 1.0            # H-shock: volume-z >= +1
VOLZ_LOUD = 2.0             # H-vol:   volume-z >= +2
P90 = 0.9                   # top cross-sectional decile (>= p90)
EXP_CAL_DAYS = 3            # expiration window: 3rd Thu of month +/- 3 calendar days

BOOT_SEED = 20261219        # paired month-block bootstrap (selection CI)
BOOT_B = 2000
PLACEBO_SEED = 20261219     # direction-placebo (sanity on the lead, diagnostic)
MIN_TRADES_TOTAL = 100      # selection criterion 2
NEED_STABLE_YEARS = 5       # selection criterion 3: >= 5 calendar years (of 7)
NEED_ACTIVE_YEARS = 5       # of which >= 5 years carry >= 1 monthly observation
MAX_SELECT = 3              # selected at most 3
FALLBACK_SELECT = 2         # no candidate -> fallback top-2 by point EV


# ---------------------------------------------------------------------------
# small deterministic helpers
# ---------------------------------------------------------------------------


def _own_mapped(C: np.ndarray, fn) -> np.ndarray:
    """Apply ``fn`` to each name's own-bar subsequence, scatter back to (n, m)."""
    C = np.asarray(C, dtype=float)
    n, m = C.shape
    out = np.full((n, m), np.nan)
    for j in range(m):
        col = C[:, j]
        own = np.flatnonzero(np.isfinite(col))
        if len(own) == 0:
            continue
        out[own, j] = fn(col[own])
    return out


def expiry_window(year: int, month: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Calendar window of the 3rd Thursday of ``(year, month)`` per pre-reg.

    Returns ``(lo, hi)`` inclusive, ``lo = 3rdThu − 3`` and ``hi = 3rdThu + 3``
    calendar days.  The 3rd Thursday is the Thursday whose day-of-month is in
    15..21 (the plan's ``EXP_CAL_DAYS`` convention; matches the D0 expwin).
    """
    start = pd.Timestamp(year, month, 1)
    thursdays = [
        start + pd.Timedelta(days=dd)
        for dd in range(0, 31)
        if (start + pd.Timedelta(days=dd)).month == month
        and (start + pd.Timedelta(days=dd)).day in range(15, 22)
        and (start + pd.Timedelta(days=dd)).weekday() == 3
    ]
    if not thursdays:
        raise AssertionError(f"no 3rd Thursday in {year}-{month}")
    third = thursdays[0]
    return third - pd.Timedelta(days=EXP_CAL_DAYS), third + pd.Timedelta(days=EXP_CAL_DAYS)


def in_expiry_window(day: pd.Timestamp) -> bool:
    lo, hi = expiry_window(int(day.year), int(day.month))
    return bool(lo <= day <= hi)


def load_div_ex_dates(path: Path | str, secids: list[str]) -> dict[str, list[pd.Timestamp]]:
    """ex-dates per secid from the frozen dividends file (D0 convention).

    ``ex = last_buy_date + 1 calendar day`` (public announcement precedes the
    pre-ex window, so the ex-date is PIT at the time the window opens).
    """
    d = pd.read_parquet(path)
    d = d[d["secid"].isin(secids)]
    out: dict[str, list[pd.Timestamp]] = {}
    for row in d.itertuples(index=False):
        ex = pd.Timestamp(row.last_buy_date) + pd.Timedelta(days=1)
        out.setdefault(str(row.secid), []).append(ex)
    for sid in out:
        out[sid] = sorted({pd.Timestamp(e) for e in out[sid]})
    return out


# ---------------------------------------------------------------------------
# dividend entry days on the hourly panel calendar
# ---------------------------------------------------------------------------


def build_div_entries(panel: HourlyPanel, div_ex: dict[str, list[pd.Timestamp]],
                      val_end=VAL_END) -> dict[str, dict[str, list[pd.Timestamp]]]:
    """Map dividend ex-dates to (pre-window / ex) entry days per secid.

    ``days`` = sorted union trading days of the panel.  For each ex-date:
    - ``rank = searchsorted(days, ex)``; the **ex day** = ``days[rank]``
      (first trading day >= ex; D0 ``DV_0`` convention);
    - the **pre-window** first trading day = ``days[rank - DIV_PRE_DAYS]``
      (the earliest trading day of ``[ex-5, ex-1]``; skipped when ``rank < 5``).

    Entry days > ``val_end`` are dropped (the panel and its forward returns are
    bounded at VAL_END, so an ex >= test would be inert anyway — dropped for
    cleanliness).  Return ``{"pre": {secid: [days]}, "ex": {secid: [days]}}``
    with per-secid days sorted and de-duplicated (overlapping windows keep the
    earliest occurrence, deterministic).  Also returns usage counters.
    """
    days = sorted({pd.Timestamp(d) for d in set(panel.slot_day)})
    if not days:
        raise AssertionError("empty hourly panel calendar")
    day_vals = np.array([d.value for d in days], dtype=np.int64)
    v_end = pd.Timestamp(val_end)
    col_of = {s: i for i, s in enumerate(panel.secids)}

    pre: dict[str, list[pd.Timestamp]] = {}
    exl: dict[str, list[pd.Timestamp]] = {}
    audit = {"n_ex_dates": 0, "n_pre_entry": 0, "n_ex_entry": 0,
             "n_dropped_no_rank": 0, "n_dropped_after_val_end": 0,
             "n_secids_40u": 0}
    for sid, ex_dates in div_ex.items():
        if sid not in col_of:
            continue
        audit["n_secids_40u"] += 1
        for ex in ex_dates:
            audit["n_ex_dates"] += 1
            rank = int(np.searchsorted(day_vals, ex.value, side="left"))
            if rank < DIV_PRE_DAYS:
                audit["n_dropped_no_rank"] += 1
                continue
            # pre-window first trading day
            pday = days[rank - DIV_PRE_DAYS]
            if pday > v_end:
                audit["n_dropped_after_val_end"] += 1
                continue
            pre.setdefault(sid, []).append(pday)
            audit["n_pre_entry"] += 1
            # ex day (only when it lands inside the panel window)
            if rank < len(days):
                eday = days[rank]
                if eday <= v_end:
                    exl.setdefault(sid, []).append(eday)
                    audit["n_ex_entry"] += 1
    for sid in pre:
        pre[sid] = sorted({pd.Timestamp(d) for d in pre[sid]})
    for sid in exl:
        exl[sid] = sorted({pd.Timestamp(d) for d in exl[sid]})
    return {"pre": pre, "ex": exl}, audit


# ---------------------------------------------------------------------------
# metric pack (one precomputation shared by all slot-triggered hypotheses)
# ---------------------------------------------------------------------------


def volume_z(panel: HourlyPanel) -> np.ndarray:
    """z-score of log(hourly value) over ``VOLZ_WINDOW`` own bars (D0 semantics)."""
    logv = np.log(np.maximum(panel.value, 1e-9))
    vmean = _own_mapped(logv, lambda x: pd.Series(x).rolling(
        VOLZ_WINDOW, VOLZ_MINP).mean().to_numpy())
    vstd = _own_mapped(logv, lambda x: pd.Series(x).rolling(
        VOLZ_WINDOW, VOLZ_MINP).std().to_numpy())
    return (logv - vmean) / (vstd + 1e-12)


def overnight_gap(panel: HourlyPanel) -> np.ndarray:
    """Overnight gap on first-of-day own bars (open/prev-close − 1), else NaN."""
    C, O = panel.close, panel.open
    first = first_of_day_mask(panel)
    prev = own_prev_close(C)
    gap = np.full((panel.n, panel.m), np.nan)
    gap[first] = O[first] / prev[first] - 1.0
    return gap


def metric_pack(panel: HourlyPanel) -> dict:
    """Deterministic precomputed triggers' inputs (PIT at each slot close)."""
    from nn_robot.signal.hg_hourly_judge import WARMUP_DAYS
    C = panel.close
    ret = own_hourly_returns(C)
    abs_ret = np.abs(ret)
    vz = volume_z(panel)
    gap = overnight_gap(panel)
    first = first_of_day_mask(panel)
    slot_day = np.array([pd.Timestamp(d) for d in panel.slot_day])

    # per-slot 90th percentile of |1h ret| (cross-sectional)
    q90_ret = np.full(panel.n, np.nan)
    for s in range(panel.n):
        row = abs_ret[s]
        fin = np.isfinite(row)
        if int(fin.sum()) >= 5:
            q90_ret[s] = float(np.nanquantile(row[fin], P90))

    # per-day 90th percentile of |overnight gap| (cross-sectional, first-of-day)
    q90_gap = {}
    by_day: dict[pd.Timestamp, list[float]] = {}
    for s in range(panel.n):
        for j in range(panel.m):
            if first[s, j] and np.isfinite(gap[s, j]):
                by_day.setdefault(slot_day[s], []).append(abs(gap[s, j]))
    for d, vals in by_day.items():
        if len(vals) >= 3:
            q90_gap[d] = float(np.quantile(sorted(vals), P90))

    warm_start = int(np.searchsorted(panel.day_idx, WARMUP_DAYS, side="left"))
    return {
        "ret": ret, "abs_ret": abs_ret, "vz": vz, "gap": gap, "first": first,
        "slot_day": slot_day, "q90_ret": q90_ret, "q90_gap": q90_gap,
        "warm_start": warm_start,
    }


# ---------------------------------------------------------------------------
# (score, sides, n_trigger) builders — one per hypothesis
# ---------------------------------------------------------------------------


def _frame(panel: HourlyPanel, score: np.ndarray, sides: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(score, index=panel.hidx, columns=panel.secids)


def trigger_from_entry_days(panel: HourlyPanel, entries: dict[str, list[pd.Timestamp]],
                            direction: int, R: dict) -> tuple[pd.DataFrame, np.ndarray, int]:
    """Entry-day track: score finite on the name's *own first bar* of each day.

    ``direction`` applies to every event cell; ``mag`` = 1.0 (uniform — day-level
    events do not rank within a day beyond the stable column tie-break).  Only the
    single own-first-bar cell per (name, entry day) is marked (one entry attempt
    per event, per pre-reg «первый слот»).
    """
    n, m = panel.n, panel.m
    first = R["first"]
    slot_day = R["slot_day"]
    col_of = {s: i for i, s in enumerate(panel.secids)}
    score = np.full((n, m), np.nan)
    sides = np.zeros((n, m), dtype=int)
    for sid, edays in entries.items():
        j = col_of.get(sid)
        if j is None:
            continue
        for d in edays:
            d_ts = pd.Timestamp(d)
            rows = np.flatnonzero((slot_day == d_ts) & first[:, j])
            if len(rows) == 0:
                continue
            s0 = int(rows[0])
            score[s0, j] = 1.0
            sides[s0, j] = direction
    tr = int((sides != 0).sum())
    return _frame(panel, score, sides), sides, tr


def _mask_track(panel: HourlyPanel, trig: np.ndarray, dirs: np.ndarray,
                mag: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, int]:
    """Score/mag + signed direction on arbitrary trigger cells."""
    n, m = panel.n, panel.m
    score = np.full((n, m), np.nan)
    sides = np.zeros((n, m), dtype=int)
    score[trig] = mag[trig]
    sides[trig] = dirs[trig]
    tr = int((trig & (dirs != 0)).sum())
    return _frame(panel, score, sides), sides, tr


def h_shock(panel: HourlyPanel, R: dict) -> tuple[pd.DataFrame, np.ndarray, int]:
    """|1h ret| >= slot p90 AND volume-z >= +1; reversal ``-sign(ret)``."""
    trig = (np.isfinite(R["ret"]) & (R["abs_ret"] >= R["q90_ret"][:, None])
            & np.isfinite(R["vz"]) & (R["vz"] >= VOLZ_SHOCK))
    sgn = np.nan_to_num(np.sign(R["ret"]), nan=0.0).astype(int)
    dirs = np.where(trig, -sgn, 0)
    return _mask_track(panel, trig & (dirs != 0), dirs, np.abs(R["ret"]))


def h_vol(panel: HourlyPanel, R: dict) -> tuple[pd.DataFrame, np.ndarray, int]:
    """volume-z >= +2; reversal ``-sign(ret)``."""
    trig = (np.isfinite(R["ret"]) & (R["ret"] != 0)
            & np.isfinite(R["vz"]) & (R["vz"] >= VOLZ_LOUD))
    sgn = np.nan_to_num(np.sign(R["ret"]), nan=0.0).astype(int)
    dirs = np.where(trig, -sgn, 0)
    return _mask_track(panel, trig & (dirs != 0), dirs, np.where(trig, R["vz"], np.nan))


def h_gap(panel: HourlyPanel, R: dict) -> tuple[pd.DataFrame, np.ndarray, int]:
    """First-of-day cells |gap| >= day p90; fade ``-sign(gap)``."""
    trig = np.zeros((panel.n, panel.m), dtype=bool)
    for s in range(panel.n):
        d = R["slot_day"][s]
        q = R["q90_gap"].get(d)
        if q is None:
            continue
        col = np.flatnonzero(R["first"][s] & np.isfinite(R["gap"][s])
                             & (np.abs(R["gap"][s]) >= q))
        if len(col):
            trig[s, col] = True
    sgn = np.nan_to_num(np.sign(R["gap"]), nan=0.0).astype(int)
    dirs = np.where(trig, -sgn, 0)
    return _mask_track(panel, trig & (dirs != 0), dirs, np.where(trig, np.abs(R["gap"]), np.nan))


def h_exp(panel: HourlyPanel, R: dict) -> tuple[pd.DataFrame, np.ndarray, int]:
    """First-of-day cells of trading days inside the expiry window; reversal."""
    trig = np.zeros((panel.n, panel.m), dtype=bool)
    for s in range(panel.n):
        if not in_expiry_window(R["slot_day"][s]):
            continue
        col = np.flatnonzero(R["first"][s] & np.isfinite(R["ret"][s]) & (R["ret"][s] != 0))
        if len(col):
            trig[s, col] = True
    sgn = np.nan_to_num(np.sign(R["ret"]), nan=0.0).astype(int)
    dirs = np.where(trig, -sgn, 0)
    return _mask_track(panel, trig & (dirs != 0), dirs, np.where(trig, np.abs(R["ret"]), np.nan))


# ---------------------------------------------------------------------------
# per-hypothesis metric block (decision space)
# ---------------------------------------------------------------------------


def year_stability(mret: pd.Series) -> dict:
    """Calendar-year mean of the book's monthly returns, positive-reference sign.

    ``mret`` — fractional monthly returns (index = DatetimeIndex).  Per pre-reg
    «знак = книга > 0» the reference sign is +1: a year (with >= 1 monthly
    observation, ``active_years``) counts toward stability when its mean monthly
    return is positive (``stable_years``).  Diagnostics, not a gate.
    """
    per_year = {}
    for y, g in mret.groupby(mret.index.year):
        val = float(g.mean())
        if np.isfinite(val):
            per_year[int(y)] = val
    active_years = len(per_year)
    stable_years = sum(1 for v in per_year.values() if v > 0)
    return {
        "per_year_mean_pct": {str(y): round(v * 100, 3)
                              for y, v in sorted(per_year.items())},
        "active_years": int(active_years),
        "stable_years": int(stable_years),
        "needed": {"stable_ge": NEED_STABLE_YEARS, "active_ge": NEED_ACTIVE_YEARS,
                   "of_years": 7},
    }


def select_hypos(recs: list[dict]) -> dict:
    """Pre-registered selection (no fitting): candidate rule + fallback.

    ``recs`` — per-hypothesis records carrying at least ``name``, ``net_ev_pct``
    (net EV/trade in % NAV), ``trades_total``, ``stable_years``, ``active_years``.
    Returns ``{"mode", "selected", "candidates", "fallback_reason"}``.
    """
    candidates = [
        r["name"] for r in recs
        if (r.get("net_ev_pct") is not None and r["net_ev_pct"] > 0
            and r.get("trades_total", 0) >= MIN_TRADES_TOTAL
            and r.get("stable_years", 0) >= NEED_STABLE_YEARS
            and r.get("active_years", 0) >= NEED_ACTIVE_YEARS)
    ]
    if candidates:
        pool = [r for r in recs if r["name"] in candidates]
        pool.sort(key=lambda r: r["net_ev_pct"], reverse=True)
        selected = [r["name"] for r in pool[:MAX_SELECT]]
        return {"mode": "candidate", "selected": selected,
                "candidates": candidates, "fallback_reason": None}
    # fallback: top-2 by point EV (honest, no significance selection)
    pool = [r for r in recs if r.get("net_ev_pct") is not None]
    pool.sort(key=lambda r: r["net_ev_pct"], reverse=True)
    selected = [r["name"] for r in pool[:FALLBACK_SELECT]]
    return {"mode": "fallback", "selected": selected, "candidates": [],
            "fallback_reason":
                "no hypothesis met net_ev>0 ∧ trades_total>=100 ∧ "
                f"stable>={NEED_STABLE_YEARS} ∧ active>={NEED_ACTIVE_YEARS}"}


def direction_placebo(sides: np.ndarray, slot_day, seed: int = PLACEBO_SEED) -> np.ndarray:
    """Null ``sides``: same event cells/dates/rate, direction permuted per month.

    For each calendar month with >= 2 event cells the *values* of ``sides`` are
    shuffled among that month's cells (seeded), destroying the (cell, direction)
    economic content while keeping the exact event calendar and the score frame
    unchanged.  Deterministic for a fixed ``seed``.  Diagnostic only.
    """
    rng = np.random.default_rng(seed)
    out = sides.copy()
    month_of = np.array([pd.Timestamp(d).to_period("M").ordinal for d in slot_day])
    for mo in np.unique(month_of):
        rows, cols = np.nonzero(sides)
        sel = month_of[rows] == mo
        if int(sel.sum()) < 2:
            continue
        idxs = np.flatnonzero(sel)
        vals = sides[rows[idxs], cols[idxs]].copy()
        rng.shuffle(vals)
        out[rows[idxs], cols[idxs]] = vals
    return out


def hypothesis_meta() -> dict[str, dict]:
    """Frozen metadata for the 6 hypotheses (reporting)."""
    return {
        "H-div-pre": {
            "event": "trading day in [ex-5, ex-1] (div. pre-ex window)",
            "direction": "SHORT", "mechanism": "div-capture risk pulls price into ex",
            "expected": "book > 0 (D0 DV_-5..-1 H8 -60.6bp, n15890, 7/7)"},
        "H-div-ex": {
            "event": "ex-dividend day (DV_0)", "direction": "SHORT",
            "mechanism": "ex-gap / mechanical negative drift on ex day",
            "expected": "book > 0 (D0 DV_0 H8 -30.67bp, n3160, 6/6)"},
        "H-shock": {
            "event": "|1h ret| >= slot p90 AND volume-z >= +1",
            "direction": "two-sided reversal (-sign ret)",
            "mechanism": "overreaction on volume-confirmed shocks",
            "expected": "book > 0"},
        "H-vol": {
            "event": "volume-z >= +2", "direction": "two-sided reversal (-sign ret)",
            "mechanism": "transient volume imbalance mean-reverts",
            "expected": "book > 0"},
        "H-gap": {
            "event": "first own bar, |overnight gap| >= day p90",
            "direction": "two-sided fade (-sign gap)",
            "mechanism": "overnight overreaction / thin overnight liquidity",
            "expected": "book > 0"},
        "H-exp": {
            "event": "first own bar of trading days in expiry window (3rd Thu +/- 3d)",
            "direction": "two-sided reversal (-sign ret)",
            "mechanism": "pinning / vol compression at derivatives expiry",
            "expected": "weak (honest possible zero)"},
    }


__all__ = [
    "HYPONAMES", "DIV_PRE_DAYS", "DIV_PRE_SIGN", "DIV_EX_SIGN",
    "VOLZ_SHOCK", "VOLZ_LOUD", "P90", "EXP_CAL_DAYS",
    "BOOT_SEED", "BOOT_B", "PLACEBO_SEED",
    "MIN_TRADES_TOTAL", "NEED_STABLE_YEARS", "NEED_ACTIVE_YEARS",
    "MAX_SELECT", "FALLBACK_SELECT",
    "expiry_window", "in_expiry_window", "load_div_ex_dates",
    "build_div_entries", "volume_z", "overnight_gap", "metric_pack",
    "trigger_from_entry_days", "h_shock", "h_vol", "h_gap", "h_exp",
    "year_stability", "select_hypos", "direction_placebo", "hypothesis_meta",
]
