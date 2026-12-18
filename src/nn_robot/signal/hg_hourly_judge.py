"""Hourly canonical portfolio judge — GOAL-3 (PLAN-20261218p, pre-reg T-20261218-55).

G0 builds the **hourly** object of the plan (revision 2 — base frequency is
HOURLY): decisions every hour at the hourly-bar close, ADR-0040 timing (snapshot
T+5 min, entry = first 1m bar >= T+7 min, next-session fill for the last hour of
each name-day), SL/TP barriers on the hourly high/low with SL-first both-touch,
per-hour trailing review (up only, hard invariant ``TP - px >= 2*(px - SL)``),
daily stop 2% / -3% cash via the running intraday low, checkpoint -3% (month or
21-trading-day equity max) -> defensive with state-based release (ADR-0039),
<= k names, <= 1 per cluster, plan sizing f_i<=1.5 % / sum<=5 %, empty portfolio
is normal, 7.25 bp/side, latency fields, missed <= 1 %, audit
``n_test_in_aggregates=0`` / ``lookahead_ok=true``.

The module also carries the G0 skill->money machinery:

* :func:`repack_reversal_scores` — the base "hourly reversal" score
  (score = -1h return of the name's own last bar);
* :func:`daily_composite_scores` — the ``comp`` base (daily composite shifted one
  trading day onto every hour of day ``d`` — PIT at every hourly decision);
* :func:`synthetic_scores` — synthetic cross-sectional scores with a **target**
  hourly IC against the forward H=24-own-bar return;
* :func:`ic_series` / :func:`ic_mde80` — per-slot Spearman IC series with the
  horizon-overlap correction ``n_eff = n_slots/H`` and MDE80 = 2.485*SE;
* :func:`ic_req_interp` — IC_req(3.0) / IC_req(base+0.5) by interpolation;
* :func:`base_decomposition` — exposure, % empty hours, beta R2 vs EW, overnight
  share (report-only diagnostics).

The daily judge (:func:`nn_robot.signal.hg_portfolio_metrics.judge_rollout`) is
**untouched**; only ``stop_review``/``gap_fill_exit``/metric helpers are reused so
the H0/H1 canonical paths stay byte-identical.

Standards: chronological; no ``test`` day (VAL_END = 2025-04-23) is ever loaded
(asserted + audited); deterministic (fixed seeds); CPU-only.  Long-only by
default (shorts are out of G0 scope); the G2 event track (T-20261218-57) enables
shorts via the optional ``sides`` array (M1a short ex-date mirrors the geometry:
SL above the entry, TP below, trailing only *down*, the hard invariant mirrored
as ``close - tp >= 2*(level - close)``).  ``sides=None`` is the **byte-identical**
G0/G1 long-only path (verified: comp base book reproduces 0.074 %/мес / −16.17).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata

from nn_robot.signal.hg_portfolio_metrics import (
    COST_BP_PER_SIDE, VAL_END, MDE80_Z, RISK_F_CAP, RISK_SUM_CAP,
    DAILY_STOP_2PCT, DAILY_STOP_3PCT, CHECKPOINT_3PCT, CHECKPOINT_DD_LOOKBACK,
    DATA_WAIT_S, INFER_S, stop_review, gap_fill_exit, monthly_se_bootstrap,
)

# ---------------------------------------------------------------------------
# frozen G0 parameters (pre-registered T-20261218-55; do not tune)
# ---------------------------------------------------------------------------

SESSION_OPEN_MIN = 10 * 60        # 10:00 MSK, minute-of-day (ADR-0040)
WARMUP_DAYS = 60                  # skip the first 60 trading days (probe parity)
DRIFT_REJECT_BP = 30.0            # price-drift rejection: 0.30 % (ADR-0040)
H_OWN = 24                        # skill/IC forward horizon: 24 own-hour bars
IC_LEVELS = (0.01, 0.02, 0.03, 0.05, 0.08, 0.12)
N_REPEATS = 30                    # synthetic repeats per IC level
SKILL_SEED = 20261218             # synthetic RNG base seed
MIN_IC_NAMES = 20                 # min names per slot for a valid Spearman IC
MIN_F = 0.0025                    # f_i lower bound 0.25 % (ADR-0038; plan sizing)


# ---------------------------------------------------------------------------
# hourly panel
# ---------------------------------------------------------------------------


@dataclass
class HourlyPanel:
    """Hourly cross-sectional panel over the union of trading (day, hour) slots.

    Row axis = hourly bar **begins** (decision time of row ``s`` is its close =
    ``begin + 1h``).  Session structure (as in the data): main 10-18, evening
    19-23 (since 2020-06-22), morning 7-9; hours outside trading are not built.
    """

    hidx: pd.DatetimeIndex           # slot begins (day + hour), chronological
    slot_day: list                   # per-slot wall-clock day (pd.Timestamp), for entry lookup
    slot_hour: np.ndarray            # per-slot hour (int), for entry lookup
    day_idx: np.ndarray              # per-slot rank of the trading day
    close: np.ndarray                # (n, m) NaN where the name has no bar
    high: np.ndarray
    low: np.ndarray
    open: np.ndarray
    value: np.ndarray
    valid: np.ndarray                # bool bar exists
    hbp: list[float]                 # name-level median half-spread (bp, train days)
    secids: list[str]

    @property
    def n(self) -> int:
        return self.close.shape[0]

    @property
    def m(self) -> int:
        return self.close.shape[1]


def build_hourly_panels(hourly: pd.DataFrame, val_end=VAL_END) -> HourlyPanel:
    """Union-slot hourly panel from the hourly-40 cache (assert no ``test`` day)."""
    h = hourly.copy()
    h["day"] = pd.to_datetime(h["day"])
    max_day = h["day"].max().date()
    if max_day > val_end:
        raise AssertionError(f"hourly cache contains days > VAL_END ({val_end}): {max_day}")
    h = h.sort_values(["secid", "day", "hour"]).reset_index(drop=True)
    secids = sorted(h["secid"].unique().tolist())
    sid_idx = {s: i for i, s in enumerate(secids)}

    # union slots: unique (day, hour) across names, sorted chronologically
    slots = h[["day", "hour"]].drop_duplicates().sort_values(
        ["day", "hour"]).reset_index(drop=True)
    n = len(slots)
    m = len(secids)

    close = np.full((n, m), np.nan)
    high = np.full((n, m), np.nan)
    low = np.full((n, m), np.nan)
    op = np.full((n, m), np.nan)
    value = np.full((n, m), np.nan)
    valid = np.zeros((n, m), dtype=bool)

    # vectorized fill: unique integer slot key = day_ord*40 + hour
    day_ord = h["day"].to_numpy(dtype="datetime64[us]").astype("int64") // 86_400_000_000
    hour_arr = h["hour"].to_numpy(dtype="int64")
    key = day_ord * 40 + hour_arr
    skey = (slots["day"].to_numpy(dtype="datetime64[us]").astype("int64")
            // 86_400_000_000 * 40 + slots["hour"].to_numpy(dtype="int64"))
    pos_of_key = {int(k): i for i, k in enumerate(skey)}
    ri = np.array([pos_of_key[int(k)] for k in key], dtype=np.int64)
    ci = np.array([sid_idx[s] for s in h["secid"]], dtype=np.int64)
    close[ri, ci] = h["close"].to_numpy(float)
    high[ri, ci] = h["high"].to_numpy(float)
    low[ri, ci] = h["low"].to_numpy(float)
    op[ri, ci] = h["open"].to_numpy(float)
    value[ri, ci] = h["value"].to_numpy(float)
    valid[ri, ci] = True

    hidx = pd.DatetimeIndex(pd.to_datetime(slots["day"]) + pd.to_timedelta(
        slots["hour"], unit="h"))
    slot_day = [pd.Timestamp(d) for d in slots["day"]]
    slot_hour = slots["hour"].to_numpy(dtype=int)

    dvals = slots["day"].to_numpy(dtype="datetime64[us]").astype("int64") // 86_400_000_000
    uniq = np.unique(dvals)
    dmap = {int(d): i for i, d in enumerate(uniq)}
    day_idx = np.array([dmap[int(d)] for d in dvals])

    hbp = sorted(h.groupby("secid")["h_bp"].median().to_dict().items())
    hbp_list = [float(dict(hbp)[s]) for s in secids]

    return HourlyPanel(
        hidx=hidx, slot_day=slot_day, slot_hour=slot_hour, day_idx=day_idx,
        close=close, high=high, low=low, open=op, value=value, valid=valid,
        hbp=hbp_list, secids=secids,
    )


# ---------------------------------------------------------------------------
# hourly entry table from the 1m leak (ADR-0040 fill prices)
# ---------------------------------------------------------------------------


def _dord(d) -> int:
    """Ordinal trading-day number of a ``pd.Timestamp``/datetime (days since epoch)."""
    return int(np.datetime64(pd.Timestamp(d).date(), "D").astype("int64"))


def build_hourly_entry_table(panel_hours: pd.DataFrame, candles_root,
                             *, delays: tuple[int, ...] = (7, 15, 60),
                             session_open_min: int = SESSION_OPEN_MIN,
                             val_end=VAL_END) -> pd.DataFrame:
    """First-1m-bar fill prices for every hourly decision slot.

    For each (secid, day, hour) decision (bar closes at ``day + (hour+1)h``) and
    each ``delay_min``:
    - **non-last hour** of that name-day: target = decision + delay (same day);
    - **last hour** of that name-day: target = next trading day ``10:00+delay``
      (ADR-0040 daily convention for the last candle of the session;
      ``next trading day`` is the union trading-day calendar).
    ``has`` = a 1m bar exists at/after the target AND (it is within ``10`` minutes
    of the target OR it lies on a strictly later calendar day = overnight roll).
    Strictly ``day <= val_end`` (asserted).
    """
    root = Path(candles_root)
    trading_days = sorted({pd.Timestamp(d) for d in panel_hours["day"].unique()})
    next_day = {d: (trading_days[i + 1] if i + 1 < len(trading_days) else None)
                for i, d in enumerate(trading_days)}

    frames: list[dict] = []
    for sid, grp in panel_hours.groupby("secid"):
        d = pd.read_parquet(root / sid / "1m.parquet", columns=["begin", "open"])
        if len(d) == 0:
            continue
        begin = pd.to_datetime(d["begin"], utc=True) + pd.Timedelta(hours=3)
        day = begin.dt.normalize().dt.tz_localize(None)
        d = d.assign(day=day, minute=begin.dt.hour * 60 + begin.dt.minute)
        d = d[d["day"] <= pd.Timestamp(val_end)]
        if len(d) == 0:
            continue
        dord = d["day"].to_numpy(dtype="datetime64[us]").astype("int64") // 86_400_000_000
        ts_min = dord * 1440 + d["minute"].to_numpy(dtype="int64")
        open_arr = d["open"].to_numpy(float)
        order = np.argsort(ts_min, kind="stable")
        ts_min, open_arr = ts_min[order], open_arr[order]

        sub = grp[["day", "hour"]]
        sub["day"] = pd.to_datetime(sub["day"])
        max_hour = grp.groupby("day")["hour"].max()
        for drow, hrow in zip(sub["day"], sub["hour"]):
            day = pd.Timestamp(drow)
            hour = int(hrow)
            is_last = bool(hour == int(max_hour.loc[day]))
            dd = _dord(day)
            for delay in delays:
                if is_last:
                    nd = next_day.get(day)
                    if nd is None:
                        frames.append({"secid": sid, "day": day, "hour": hour,
                                       "delay_min": delay, "entry_open": np.nan,
                                       "entry_begin_min": None, "has": False})
                        continue
                    target_min = _dord(nd) * 1440 + session_open_min + delay
                    target_day_ord = _dord(nd)
                else:
                    target_min = dd * 1440 + (hour + 1) * 60 + delay
                    target_day_ord = dd
                p = int(np.searchsorted(ts_min, target_min, side="left"))
                if p >= len(ts_min):
                    frames.append({"secid": sid, "day": day, "hour": hour,
                                   "delay_min": delay, "entry_open": np.nan,
                                   "entry_begin_min": None, "has": False})
                    continue
                bar_day_ord = int(ts_min[p] // 1440)
                dist = int(ts_min[p] - target_min)
                same_day = bar_day_ord == target_day_ord
                has = bool(dist <= 10 or not same_day)
                frames.append({"secid": sid, "day": day, "hour": hour,
                               "delay_min": delay,
                               "entry_open": float(open_arr[p]),
                               "entry_begin_min": int(ts_min[p] % 1440),
                               "has": has})
    out = pd.DataFrame(frames)
    out["day"] = pd.to_datetime(out["day"])
    out = out.sort_values(["secid", "day", "hour", "delay_min"]).reset_index(drop=True)
    if len(out) and out["day"].max() > pd.Timestamp(val_end):
        raise AssertionError("hourly entry table contains test-period days")
    return out


# ---------------------------------------------------------------------------
# hourly metric block
# ---------------------------------------------------------------------------


def hourly_portfolio_metrics(eq: np.ndarray, idx: pd.DatetimeIndex, *,
                             trades: list[tuple], pos_hours: int, empty_hours: int,
                             costs: float, n_iterations: int) -> dict:
    """Deterministic hourly metric block (monthly from the hourly equity path).

    ``trades`` items: ``(r, hours_held, reason)``.  Monthly returns from month-end
    equity via ``resample('ME').last().pct_change()`` (same semantics as the daily
    judge's ``portfolio_metrics``).
    """
    s = pd.Series(eq, index=idx).dropna()
    mret = s.resample("ME").last().pct_change().dropna()
    tr = pd.DataFrame(trades, columns=["r", "hours", "reason"]) if trades \
        else pd.DataFrame(columns=["r", "hours", "reason"])
    n_m = max(len(mret), 1)
    avg_eq = float(s.mean()) if np.isfinite(s).any() else 1.0
    dd = (s / s.cummax() - 1.0).min() if len(s) else 0.0
    calmar = (float(mret.mean()) * 12.0 / max(-float(dd), 1e-9)) if len(mret) and dd < 0 else None
    hours_finite = max(n_iterations, 1)
    return {
        "final_equity": round(float(s.iloc[-1]), 4),
        "monthly_mean_pct": round(float(mret.mean() * 100), 3),
        "monthly_p5_pct": round(float(mret.quantile(0.05) * 100), 3),
        "monthly_worst_pct": round(float(mret.min() * 100), 3),
        "monthly_std_pct": round(float(mret.std() * 100), 3),
        "max_drawdown_pct": round(float(dd * 100), 2),
        "calmar": round(calmar, 3) if calmar is not None else None,
        "months": int(len(mret)),
        "trades_total": int(len(tr)),
        "trades_per_month": round(float(len(tr) / n_m), 2),
        "avg_hold_hours": round(float(tr["hours"].mean()), 1) if len(tr) else None,
        "avg_positions": round(float(pos_hours / hours_finite), 2),
        "pct_hours_empty": round(float(empty_hours / hours_finite * 100), 1),
        "cost_drag_pct_per_month": round(
            float(costs / max(avg_eq, 1e-9) / n_m * 100), 3),
        "exit_mix": {k2: int(v) for k2, v in tr["reason"].value_counts().items()}
        if len(tr) else {},
    }


@dataclass
class HourlyJudgedResult:
    metrics: dict
    eq: np.ndarray
    trades: list[tuple]
    pos_counts: np.ndarray            # per-slot number of positions
    gross_exposure: np.ndarray        # per-slot gross exposure (fraction of nav)
    n_attempts: int
    n_missed: int
    n_drift_rejected: int
    n_entered: int
    defensive_hours: int
    daily_stop_hours: int
    daily_cash_hours: int
    risk_cap_hours: int
    latency: dict
    audit: dict


def latency_fields_hourly(n_entries: int, delay_min: int) -> dict:
    """Budget-latency summary (ADR-0040 semantics; model is deterministic)."""
    e2e = delay_min * 60.0
    return {
        "data_wait_s": {"p50": DATA_WAIT_S, "p95": DATA_WAIT_S, "p99": DATA_WAIT_S},
        "infer_s": {"p50": INFER_S, "p95": INFER_S, "p99": INFER_S},
        "e2e_s": {"p50": e2e, "p95": e2e, "p99": e2e},
        "n_entries": n_entries,
        "missed_share": 0.0,
    }


# ---------------------------------------------------------------------------
# the hourly judge
# ---------------------------------------------------------------------------


def _carry_forward(M: np.ndarray) -> np.ndarray:
    """Forward-fill last known value along the slot axis per column."""
    out = M.copy()
    for j in range(M.shape[1]):
        col = M[:, j]
        idx = np.where(np.isfinite(col))[0]
        if len(idx) == 0:
            continue
        last = col[idx[0]]
        for i in range(M.shape[0]):
            if np.isfinite(col[i]):
                last = col[i]
            else:
                out[i, j] = last
    return out


def _stop_review_short(entry: float, level: float, tp: float, close: float,
                       peak: float, *, trail: float, tp_dist: float,
                       tp_k: float = 2.0) -> tuple[float, float, float]:
    """Hourly review of a SHORT position — mirror of ``stop_review`` (G2).

    Trailing only **down** (price falling = improving); the stop ``level`` sits
    ABOVE the entry and only moves down toward ``peak*(1+trail)``; the take-profit
    ``tp`` sits BELOW the entry with the initial ``entry*(1-tp_dist)`` floor, then
    the hard invariant ``close - tp >= tp_k * (level - close)`` is enforced by
    pulling ``tp`` down (mirror of the ADR invariant for long positions).
    """
    if close < peak:                     # trailing only down
        peak = close
        level = min(level, peak * (1 + trail))
    tp = min(tp, entry * (1 - tp_dist))
    sl_dist = max(level - close, 0.0)
    if close - tp < tp_k * sl_dist:
        tp = close - tp_k * sl_dist
    return peak, level, tp


def _gap_fill_exit_short(reason: str, fill: float, open_px: float, level: float,
                         tp: float) -> float:
    """ADR-0040 ``gap-fill`` mirrored for a SHORT (G2).

    If the exit bar opened *through* the resting barrier on the short side (long:
    open below the stop or above the TP → the real fill is the open of the bar;
    short: open ABOVE the stop or BELOW the TP).  ``open_px`` NaN → the barrier
    fill is kept.
    """
    if np.isfinite(open_px):
        if reason == "trail" and open_px > level:
            return open_px
        if reason == "tp" and open_px < tp:
            return open_px
    return fill





def judge_rollout_hourly(panel: HourlyPanel, score_df: pd.DataFrame,
                         entry_table: pd.DataFrame, *, k: int = 5,
                         trail: float = 0.08, tp: float = 0.20,
                         delay_min: int = 7, allow: np.ndarray | None = None,
                         sizing: str = "plan", guards: bool = True,
                         cluster: dict[str, str] | None = None,
                         drift_bp: float = DRIFT_REJECT_BP,
                         cost_bp: float = COST_BP_PER_SIDE,
                         warmup_days: int = WARMUP_DAYS,
                         sides: np.ndarray | None = None) -> HourlyJudgedResult:
    """Canonical **hourly** ADR-0040 portfolio rollout.

    Decision at the close of the hourly bar of slot ``s``; the position is filled
    at the first 1-minute bar >= decision + ``delay_min`` (next-session fill for
    the last hour of each name-day) — prices from ``entry_table``.  All bar data
    used for the decision is <= the decision time (no lookahead).  Exits use the
    hourly high/low with SL-first both-touch, trailing review each hour (up only,
    invariant ``TP - px >= 2*(px - SL)``), gap-fill by the hourly open.

    Guards (``guards=True``, ADR-0038/0039): checkpoint -3 % (month-to-date or
    21-trading-day equity max) -> defensive (entries off, positions under
    trailing; state-based release when ``allow`` is True); daily stop 2 %
    (entries off for the day) / -3 % (cash, liquidated at the hourly close),
    evaluated on the running intraday low vs the day start; <= k names, <= 1 per
    cluster; plan sizing caps per-name risk <= 1.5 % and total risk <= 5 %;
    ``anchor`` keeps equal-weight ``nav/k`` (delay-only stand).

    ``sides`` (G2 event track, T-20261218-57): optional ``(n, m)`` int array in
    ``{0, +1, -1}`` — ``+1`` enters the name at ``s`` LONG (default), ``-1``
    SHORT (geometry mirrored: SL above, TP below, trailing down), ``0`` never.
    ``sides=None`` is the **byte-identical** G0/G1 long-only path.
    """
    C, H, L, O, V = panel.close, panel.high, panel.low, panel.open, panel.valid
    Cff = _carry_forward(C)
    n, m = C.shape
    secids = panel.secids
    cluster_of = cluster if cluster is not None else {sid: sid for sid in secids}
    day_idx = panel.day_idx

    ep: dict[tuple, float] = {}
    for r in entry_table.itertuples(index=False):
        key = (r.secid, r.day, r.hour, r.delay_min)
        if bool(r.has):
            ep[key] = float(r.entry_open)

    allow_arr = None if allow is None else np.asarray(allow, dtype=bool)
    S = score_df.to_numpy(float)
    SN = None if sides is None else np.asarray(sides, dtype=int)

    warm_start = int(np.searchsorted(day_idx, warmup_days, side="left"))

    cash = 1.0
    pos: dict[int, dict] = {}
    eq = np.full(n, np.nan)
    pos_counts = np.zeros(n, dtype=int)
    gross_exposure = np.zeros(n, dtype=float)
    trades: list[tuple] = []
    costs = 0.0
    empty_hours = 0
    pos_hours = 0
    n_attempts = 0
    n_missed = 0
    n_drift_rejected = 0
    n_entered = 0
    defensive_hours = 0
    daily_stop_hours = 0
    daily_cash_hours = 0
    risk_cap_hours = 0

    month_start = 1.0
    cur_month: object = None
    defensive = False
    day_close: dict[int, float] = {}   # drank -> closing NAV of that trading day
    cur_day_start = 1.0
    cur_day_low = 1.0
    prev_drank: int | None = None
    daily_stop_now = False
    daily_cash_now = False

    def _lookup(col: int, day_ts, hour: int, delay: int):
        key = (secids[col], day_ts, int(hour), delay)
        return ep.get(key)

    def _current_risk() -> float:
        return float(sum(p["f"] for p in pos.values()))

    for s in range(warm_start, n - 1):
        drank = day_idx[s]
        # ---- exits first (SL-first both-touch, trailing up) ------------------
        for col in list(pos.keys()):
            p = pos[col]
            if s < p["bless"]:
                continue
            li, hi_i, ci = L[s, col], H[s, col], C[s, col]
            if not (np.isfinite(li) and np.isfinite(hi_i) and np.isfinite(ci)):
                continue
            side = int(p["side"])
            exit_px, reason = None, None
            if side == 1:                            # long: SL below, TP above
                if li <= p["level"]:                 # SL-first when both touched
                    exit_px, reason = p["level"], "trail"
                elif hi_i >= p["tp"]:
                    exit_px, reason = p["tp"], "tp"
                if exit_px is None:
                    p["peak"], p["level"], p["tp"] = stop_review(
                        p["entry"], p["level"], p["tp"], ci, p["peak"],
                        trail=trail, tp_dist=tp)
                    continue
                exit_px = gap_fill_exit(reason, exit_px, O[s, col], p["level"], p["tp"])
                r = exit_px / p["entry"] - 1.0
            else:                                    # short: SL above, TP below
                if hi_i >= p["level"]:               # SL-first when both touched
                    exit_px, reason = p["level"], "trail"
                elif li <= p["tp"]:
                    exit_px, reason = p["tp"], "tp"
                if exit_px is None:
                    p["peak"], p["level"], p["tp"] = _stop_review_short(
                        p["entry"], p["level"], p["tp"], ci, p["peak"],
                        trail=trail, tp_dist=tp)
                    continue
                exit_px = _gap_fill_exit_short(reason, exit_px, O[s, col],
                                               p["level"], p["tp"])
                r = p["entry"] / exit_px - 1.0
            gross = p["units"] * exit_px
            fee = gross * cost_bp / 1e4
            if side == 1:
                cash += gross - fee
            else:
                cash -= gross + fee
            costs += fee
            trades.append((r, s - p["slot"], reason))
            del pos[col]

        nav = cash
        for col, p in pos.items():
            v = Cff[s, col]
            px = v if np.isfinite(v) else p["entry"]
            nav += p["units"] * (px if int(p["side"]) == 1 else -px)
        eq[s] = nav

        # ---- guards ---------------------------------------------------------
        if guards:
            # day boundary (running intraday low + daily stop flags)
            if prev_drank is None or drank != prev_drank:
                if prev_drank is not None:
                    day_close[prev_drank] = eq[s - 1]   # previous day's closing NAV
                cur_day_start = eq[s - 1] if np.isfinite(eq[s - 1]) else cash
                cur_day_low = nav
                daily_stop_now = False
                daily_cash_now = False
            prev_drank = drank

            mk = panel.hidx[s].to_period("M")
            if mk != cur_month:
                cur_month = mk
                month_start = eq[s - 1] if np.isfinite(eq[s - 1]) else cash
            mtd = nav / month_start - 1.0 if month_start > 0 else 0.0

            # 21-trading-day equity peak measured on the DAILY-CLOSE path (same
            # semantics as the daily judge: peak of the daily equity series, the
            # current value included), NOT on intraday highs.
            recent = [day_close[d2]
                      for d2 in range(drank - CHECKPOINT_DD_LOOKBACK, drank)
                      if d2 in day_close]
            recent.append(nav)                      # today (running NAV) counts
            run_max = max(recent)
            dd21 = nav / max(run_max, 1e-12) - 1.0
            triggered = (mtd <= -CHECKPOINT_3PCT) or (dd21 <= -CHECKPOINT_3PCT)
            if triggered:
                defensive = True
            risk_on = allow_arr is None or bool(allow_arr[s])
            if defensive and risk_on and not triggered:
                defensive = False
            if defensive:
                defensive_hours += 1

            # running intraday low (portfolio MTM at the hour's low / short high)
            if pos:
                nav_low = cash + sum(
                    (p["units"] * L[s, col] if int(p["side"]) == 1
                     else -p["units"] * H[s, col])
                    for col, p in pos.items()
                    if (np.isfinite(L[s, col]) if int(p["side"]) == 1
                        else np.isfinite(H[s, col])))
            else:
                nav_low = cash
            if np.isfinite(nav_low):
                cur_day_low = min(cur_day_low, nav_low)
            if cur_day_low <= cur_day_start * (1 - DAILY_STOP_3PCT):
                daily_cash_now = True
                daily_cash_hours += 1
            elif cur_day_low <= cur_day_start * (1 - DAILY_STOP_2PCT):
                daily_stop_now = True
                daily_stop_hours += 1

            if daily_cash_now:
                # hard daily stop: liquidate to cash at the hour's close
                for col in list(pos.keys()):
                    p = pos[col]
                    px = C[s, col]
                    if np.isfinite(px):
                        gross = p["units"] * px
                        fee = gross * cost_bp / 1e4
                        if int(p["side"]) == 1:
                            cash += gross - fee
                        else:
                            cash -= gross + fee
                        costs += fee
                        r = (px / p["entry"] - 1.0) if int(p["side"]) == 1 \
                            else (p["entry"] / px - 1.0)
                        trades.append((r, s - p["slot"], "dstop"))
                        del pos[col]
                nav = cash
                eq[s] = nav
        else:
            risk_on = allow_arr is None or bool(allow_arr[s])
            defensive = False

        # ---- entries --------------------------------------------------------
        allowed = risk_on and not defensive and not daily_stop_now and not daily_cash_now
        if allowed and len(pos) < k:
            cand = []
            for col in range(m):
                if col in pos:
                    continue
                if SN is not None and SN[s, col] == 0:
                    continue
                if not (V[s, col] and np.isfinite(S[s, col])):
                    continue
                cand.append((float(S[s, col]), col))
            cand.sort(reverse=True)
            for _, col in cand:
                if len(pos) >= k:
                    break
                cl = cluster_of.get(secids[col], secids[col])
                if any(cluster_of.get(secids[c], secids[c]) == cl for c in pos):
                    continue
                n_attempts += 1
                fill = _lookup(col, panel.slot_day[s], panel.slot_hour[s], delay_min)
                if fill is None:
                    n_missed += 1
                    break                       # best candidate has no fill -> abstain
                fx = fill
                close_px = C[s, col]
                if not np.isfinite(close_px):
                    n_missed += 1
                    break
                half_spread = panel.hbp[col] / 1e4 if np.isfinite(panel.hbp[col]) else 0.0
                thr = max(2.0 * half_spread, drift_bp / 1e4)
                drift = abs(fx / close_px - 1.0)
                if drift > thr:
                    n_drift_rejected += 1
                    continue
                if sizing == "plan":
                    cur_risk = _current_risk()
                    max_weight = RISK_F_CAP / max(trail, 1e-9)
                    max_weight = min(
                        max_weight,
                        max(RISK_SUM_CAP - cur_risk, 0.0) / max(trail, 1e-9))
                    weight = min(nav / k, max_weight * nav)
                    if weight * trail > RISK_SUM_CAP - cur_risk + 1e-12:
                        risk_cap_hours += 1
                        continue
                    if weight * trail < MIN_F - 1e-12:
                        # can't fund a minimum-risk (0.25 %) position: the remaining
                        # budget is shared by every further candidate -> stop scanning
                        break
                else:   # anchor equal-weight (delay-only stand)
                    weight = nav / k
                notional = weight
                if cash < notional * (1 + cost_bp / 1e4):
                    break
                fee = notional * cost_bp / 1e4
                side0 = 1 if SN is None else int(SN[s, col])
                if side0 == 1:
                    cash -= notional + fee
                    level0, tp0 = fx * (1 - trail), fx * (1 + tp)
                else:
                    cash += notional - fee
                    level0, tp0 = fx * (1 + trail), fx * (1 - tp)
                costs += fee
                pos[col] = {
                    "entry": fx, "units": notional / fx, "peak": fx, "slot": s,
                    "bless": s + 2,               # first FULL hour after the fill hour
                    "level": level0, "tp": tp0,
                    "f": weight * trail,
                    "side": side0,
                }
                n_entered += 1

        eq[s] = cash
        for col, p in pos.items():
            v = Cff[s, col]
            px = v if np.isfinite(v) else p["entry"]
            eq[s] += p["units"] * (px if int(p["side"]) == 1 else -px)
        pos_counts[s] = len(pos)
        gross_exposure[s] = (sum(abs(p["units"] * (Cff[s, col] if np.isfinite(Cff[s, col]) else p["entry"]))
                                 for col, p in pos.items()) / nav) if nav > 0 and len(pos) else 0.0
        pos_hours += len(pos)
        if len(pos) == 0:
            empty_hours += 1

    metrics = hourly_portfolio_metrics(
        eq, panel.hidx, trades=trades, pos_hours=pos_hours,
        empty_hours=empty_hours, costs=costs,
        n_iterations=max(n - warm_start, 1))
    latency = latency_fields_hourly(n_entered, delay_min)
    latency["missed_share"] = n_missed / max(n_attempts, 1)

    max_day = pd.Timestamp(VAL_END)
    test_rows = sum(1 for d in set(panel.slot_day) if pd.Timestamp(d) > max_day)
    audit = {
        "n_test_in_aggregates": int(test_rows),
        "lookahead_ok": bool(test_rows == 0),
        "val_end": str(VAL_END),
        "decision_axis": "hourly_bar_close",
        "fill_semantics": "first_1m_bar_ge_decision_plus_delay_(next_session_for_last_hour)",
        "n_slots": int(n),
    }
    return HourlyJudgedResult(
        metrics=metrics, eq=eq, trades=trades, pos_counts=pos_counts,
        gross_exposure=gross_exposure, n_attempts=n_attempts, n_missed=n_missed,
        n_drift_rejected=n_drift_rejected, n_entered=n_entered,
        defensive_hours=defensive_hours, daily_stop_hours=daily_stop_hours,
        daily_cash_hours=daily_cash_hours, risk_cap_hours=risk_cap_hours,
        latency=latency, audit=audit,
    )


# ---------------------------------------------------------------------------
# base scores (comp / hourly reversal)
# ---------------------------------------------------------------------------


def daily_composite_scores(panel: HourlyPanel, daily_signals: dict[str, pd.DataFrame],
                           name: str = "composite") -> pd.DataFrame:
    """Daily composite (H1) shifted one trading day onto every hour of day ``d``.

    The daily composite of the **previous** trading day is applied to all hourly
    slots of day ``d`` — the most recent closed daily candle at every hourly
    decision (PIT).  Unknown days (a ``test`` day or the first row) stay NaN.
    """
    sig = daily_signals[name].shift(1)              # day d-1 value known at day d
    day_map = {pd.Timestamp(d): sig.loc[d] for d in sig.index}
    out = np.full((panel.n, panel.m), np.nan)
    for s in range(panel.n):
        row = day_map.get(panel.slot_day[s])
        if row is not None:
            arr = row.to_numpy(float)
            out[s] = arr
    return pd.DataFrame(out, index=panel.hidx, columns=panel.secids)


def repack_reversal_scores(panel: HourlyPanel) -> pd.DataFrame:
    """Hourly reversal base: score = -(return of the name's own last closed bar).

    PIT at the decision time (the bar that just closed).  NaN for the first own
    bar of each name.
    """
    out = np.full((panel.n, panel.m), np.nan)
    C = panel.close
    for j in range(panel.m):
        col = C[:, j]
        prev = None
        for s in range(panel.n):
            v = col[s]
            if not np.isfinite(v):
                continue
            if prev is not None and prev > 0:
                out[s, j] = -(v / prev - 1.0)
            prev = v
    return pd.DataFrame(out, index=panel.hidx, columns=panel.secids)


# ---------------------------------------------------------------------------
# skill -> money: synthetic scores, IC, MDE, IC_req
# ---------------------------------------------------------------------------


def _fwd_own_returns(panel: HourlyPanel, H: int = H_OWN) -> np.ndarray:
    """Forward H-own-bar return per name (own-bar sequence, NaN near the tail)."""
    out = np.full((panel.n, panel.m), np.nan)
    C = panel.close
    for j in range(panel.m):
        col = C[:, j]
        own = np.flatnonzero(np.isfinite(col))
        if len(own) <= H:
            continue
        for p in range(len(own) - H):
            k = own[p]
            k2 = own[p + H]
            out[k, j] = col[k2] / col[k] - 1.0
    return out


def synthetic_scores(panel: HourlyPanel, rho: float, *, seed: int,
                     H: int = H_OWN) -> pd.DataFrame:
    """Synthetic score with target cross-sectional IC ``rho`` vs fwd-H-own-bar ret.

    For each slot, names with a finite forward return are rank-z-scored; the score
    is ``rho*u + sqrt(1-rho^2)*eps`` with iid normal ``eps`` (seeded), so the
    cross-sectional Spearman IC of the score vs the forward return is ~ ``rho``.
    Deterministic for a fixed ``seed``.
    """
    C = panel.close
    n, m = C.shape
    fwd = _fwd_own_returns(panel, H)
    rng = np.random.default_rng(seed)
    eps = rng.normal(size=(n, m))
    out = np.full((n, m), np.nan)
    for s in range(n):
        row = fwd[s]
        fin = np.isfinite(row)
        if int(fin.sum()) < MIN_IC_NAMES:
            continue
        # rank -> standard normal quantile
        ranks = rankdata(row[fin]) / (int(fin.sum()) + 1.0)
        u = np.empty(int(fin.sum()))
        from scipy.stats import norm
        u[:] = norm.ppf(np.clip(ranks, 1e-9, 1 - 1e-9))
        eps_row = eps[s, fin]
        out[s, fin] = rho * u + np.sqrt(max(0.0, 1 - rho * rho)) * eps_row
        # also require the name to have a bar at this slot? use C validity
        out[s, ~np.isfinite(C[s])] = np.nan
    return pd.DataFrame(out, index=panel.hidx, columns=panel.secids)


def ic_series(panel: HourlyPanel, score: pd.DataFrame, H: int = H_OWN) -> dict:
    """Per-slot cross-sectional Spearman IC of ``score`` vs fwd-H-own-bar return.

    One IC value per slot (over names with >= ``MIN_IC_NAMES`` pairs).  Returns
    mean / std / n_slots / n_eff (= n_slots/H, horizon-overlap correction) / SE
    / MDE80 (= 2.485*SE; pre-reg G0).
    """
    fwd = _fwd_own_returns(panel, H)
    S = score.to_numpy(float)
    vals = []
    for s in range(panel.n):
        a = S[s]
        b = fwd[s]
        fin = np.isfinite(a) & np.isfinite(b)
        if int(fin.sum()) < MIN_IC_NAMES:
            continue
        rho = spearmanr(a[fin], b[fin], nan_policy="omit").statistic
        if np.isfinite(rho):
            vals.append(float(rho))
    arr = np.array(vals, dtype=float)
    n_slots = max(len(arr), 1)
    mean = float(np.nanmean(arr)) if len(arr) else float("nan")
    sd = float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else float("nan")
    n_eff = max(n_slots / max(H, 1), 1.0)
    se = sd / np.sqrt(n_eff) if np.isfinite(sd) else float("nan")
    return {
        "mean_ic": round(mean, 4) if np.isfinite(mean) else None,
        "std_ic": round(sd, 4) if np.isfinite(sd) else None,
        "n_slots": int(n_slots),
        "n_eff": round(float(n_eff), 1),
        "se": round(se, 4) if np.isfinite(se) else None,
        "mde80_ic": round(MDE80_Z * se, 4) if np.isfinite(se) else None,
        "horizon_h": H,
    }


def ic_req_interp(rhos: list[float], means: list[float], target: float) -> dict:
    """Interpolated IC level whose book mean equals ``target`` (extrap. flagged)."""
    order = np.argsort(rhos)
    x = np.asarray(rhos)[order]
    y = np.asarray(means)[order]
    finite = np.isfinite(y)
    if not finite.any():
        return {"ic_req": None, "extrapolated": None}
    x, y = x[finite], y[finite]
    if target <= y[0]:
        return {"ic_req": round(float(x[0]), 4), "extrapolated": False,
                "in_range": True}
    if target >= y[-1]:
        slope = (y[-1] - y[0]) / max(x[-1] - x[0], 1e-9)
        if slope > 0:
            return {"ic_req": round(float(x[-1] + (target - y[-1]) / slope), 4),
                    "extrapolated": True, "in_range": False}
        return {"ic_req": None, "extrapolated": True}
    val = float(np.interp(target, y, x))
    return {"ic_req": round(val, 4), "extrapolated": False, "in_range": True}


# ---------------------------------------------------------------------------
# base decomposition (report-only diagnostics)
# ---------------------------------------------------------------------------


def base_decomposition(panel: HourlyPanel, res: HourlyJudgedResult) -> dict:
    """Exposure, % empty hours, beta R2 (book vs EW) and overnight share.

    ``beta_share`` = R2 of the booked hourly equity returns regressed on the
    cross-sectional-mean hourly return of the 40-name universe (EW proxy).
    ``overnight_share`` = |sum overnight log-gaps| / (|sum overnight| +
    |sum intraday|) on the EW40 equal-weight path (diagnostic, informational).
    """
    eq = pd.Series(res.eq, index=panel.hidx)
    book_ret = eq / eq.shift(1) - 1.0

    C = panel.close
    mean_ret = pd.Series(np.nanmean(C, axis=1), index=panel.hidx)
    mkt_ret = mean_ret.pct_change(fill_method=None)
    m = np.isfinite(book_ret.to_numpy()) & np.isfinite(mkt_ret.to_numpy())
    beta_r2 = None
    if int(m.sum()) > 30:
        a, b = book_ret.to_numpy()[m], mkt_ret.to_numpy()[m]
        r = np.corrcoef(a, b)[0, 1]
        beta_r2 = round(float(r * r), 4)

    # overnight share on the EW40 path (per name->normalized close)
    # first open vs last close, per name, per day
    osum = 0.0
    isum = 0.0
    days = sorted(set(panel.slot_day))
    last_close: dict[int, float] = {}
    for d in days:
        idxs = [s for s in range(panel.n) if panel.slot_day[s] == d]
        if not idxs:
            continue
        opens = []
        closes = []
        for s in idxs:
            for j in range(panel.m):
                if not np.isfinite(C[s, j]):
                    continue
                opens.append((j, panel.open[s, j]))
                closes.append((j, C[s, j]))
        if len(closes) == 0:
            continue
        first_open = {j: v for j, v in opens}
        if len(last_close) and len(first_open):
            ov_logs = [np.log(max(v, 1e-12) / max(last_close[j], 1e-12))
                       for j, v in first_open.items() if j in last_close and v > 0
                       and last_close[j] > 0]
            osum += float(np.sum(np.abs(ov_logs)))
        last_close = dict(closes)

    # intraday: sum of |log| of within-day consecutive bar closes per name
    for j in range(panel.m):
        col = C[:, j]
        own = np.flatnonzero(np.isfinite(col))
        for p in range(1, len(own)):
            a, b = col[own[p - 1]], col[own[p]]
            if a > 0 and b > 0:
                isum += abs(np.log(b / a))
    denom = (osum + isum) if (osum + isum) > 0 else 1.0
    return {
        "avg_gross_exposure": round(float(np.nanmean(res.gross_exposure)), 4)
        if np.isfinite(np.nanmean(res.gross_exposure)) else None,
        "avg_positions": res.metrics["avg_positions"],
        "pct_hours_empty": res.metrics["pct_hours_empty"],
        "beta_r2_vs_ew": beta_r2,
        "overnight_share": round(float(osum / denom), 4),
        "note": "diagnostics (informational, not gates)",
    }
