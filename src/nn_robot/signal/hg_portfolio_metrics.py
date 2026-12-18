"""H0 canonical portfolio judge — HOURGLASS-PORTFOLIO rev3 (pre-reg T-20261217-50).

Canonicalises the ``probe-plan-h0-*.py`` numbers of ``PLAN-20261217n`` (§0/§7) into a
single frozen judge that every later wave (H1–H4) runs scores through, and adds the
**ADR-0040 timing stand** (snapshot T+5 min, entry at next-day session open + delay,
trailing SL/TP, commissions, daily stop / checkpoint / defensive, empty portfolio,
latency fields, stress +15/+60 min).

The module has three layers:

1. :func:`build_daily_panels` — from the hourly-40 cache (``.tmp/probe_hourly40.parquet``,
   built by :mod:`nn_robot.data.hg_hourly`) derive daily OHLCV pivots, the composite /
   mom20 / sharpe20 / lowvol cross-sectional signals and the market filters (20d mkt-vol
   <= p70, mkt > MA100).  All math is a verbatim port of ``probe_plan_h0_portfolio2.py``.

2. **Anchor stand (control of the probes).** :func:`simulate_anchor` is a byte-exact port
   of ``probe_plan_h0_portfolio2.simulate`` (same loop, same trailing/TP/rank-exit/placebo,
   same commission 7.25 bp/side, same metric block).  Reproducing the anchor numbers
   inside the canonical judge proves the stand is unchanged.  :func:`simulate_constraints`
   is the verbatim port of ``probe_plan_h0_constraints.sim`` (calendar vs state-based
   release, replacement rules).  :func:`quality_and_ic` ports ``probe_plan_h0_portfolio``
   (quality-label base rates + fwd-20d cross-sectional IC).

3. **Timing stand (canonical, ADR-0040).** :func:`judge_rollout` is the new canonical
   roller: the same daily signal decides *at day close* (decision T), the position is
   filled at the first 1-minute bar of the **next trading day at/after session-open +
   ``delay_min``** (base 7 min = 5 data + 1 infer + 1 exec; stress +15/+60), gap-fill by
   the minute open, price-drift rejection ``> max(2·half-spread, 0.30 %)``, commissions
   7.25 bp/side, SL-first both-touch, trailing only up, and the portfolio guards
   (checkpoint −3 % -> defensive with state-based release, daily stop 2 %/-3 % cash,
   <=5 names, <=1 per cluster, per-name risk f_i <= 1.5 % and total risk <= 5 %).  The
   judge also reports latency fields (``data_wait_s``/``infer_s``/``e2e_s`` p50/p95/p99)
   and ``missed`` fractions, and can run with guards off to isolate the pure
   data-delay effect (sign-preservation stress test).

Standards: chronological, **no ``test`` period is ever loaded** (hard cutoff
``VAL_END = 2025-04-23``; audited by ``n_test_in_aggregates=0`` and a runtime assert),
deterministic (no RNG except seeded placebo/bootstrap), CPU-only (judge is a short
CPU calculation, RULES §6).  MDE80_Z = 2.485 (one-sided alpha 0.05, power 0.80),
month-block bootstrap B=2000 seed 20261214 (plan §4).

Reference: ``docs/research/PLAN-20261217n-portfolio-hourglass.md`` §3-4, §7;
``docs/experiments/TRIALS.md`` T-20261217-50; ADR-0038/0039/0040.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# frozen parameters (pre-registered; do not tune)
# ---------------------------------------------------------------------------

COST_BP_PER_SIDE = 7.25     # 5 bp commission + 2.26 bp half-spread (public probe anchor)
VAL_END = date(2025, 4, 23)  # hard data cutoff; ``test`` (from 2025-04-24) is NEVER read
MDE80_Z = 2.485             # one-sided alpha .05, power .80 (matches ef_metrics convention)
BOOT_B = 2000               # month-block bootstrap B (plan §4)
BOOT_SEED = 20261214
PLACEBO_SEED = 20261217     # deterministic null scores (probe placebo)
DRIFT_REJECT_BP = 30.0   # price-drift rejection threshold: 0.30 % = 30 bp (ADR-0040)
DATA_WAIT_S = 5 * 60        # snapshot T+5 min -> data_wait_s field (ADR-0040)
INFER_S = 10.0              # inference budget p50 (ADR-0040), seconds
RISK_F_CAP = 0.015          # per-position risk cap f_i <= 1.5 %
RISK_SUM_CAP = 0.05         # total risk <= 5 %
DAILY_STOP_2PCT = 0.02
DAILY_STOP_3PCT = 0.03
CHECKPOINT_3PCT = 0.03
CHECKPOINT_DD_LOOKBACK = 21  # trading days of equity high for the -3% checkpoint

# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


class HgJudgeConfig(BaseModel):
    """Canonical judge knobs (fixed by the pre-registration; Pydantic-validated)."""

    cost_bp_per_side: float = Field(default=COST_BP_PER_SIDE, gt=0.0)
    val_end: date = Field(default=VAL_END)
    k: int = Field(default=5, ge=1, le=10)
    trail: float = Field(default=0.08, gt=0.0, lt=0.5)   # initial trailing-stop distance
    tp: float = Field(default=0.20, gt=0.0, lt=2.0)      # initial take-profit distance
    base_delay_min: int = Field(default=7, ge=1)          # ADR-0040 5+1+1
    stress_delay_min: int = Field(default=15, ge=1)
    stress2_delay_min: int = Field(default=60, ge=1)
    session_open_min: int = Field(default=600)            # 10:00 MSK = minute-of-day 600
    drift_reject_bp: float = Field(default=DRIFT_REJECT_BP, gt=0.0)
    boot_b: int = Field(default=BOOT_B, ge=20)
    boot_seed: int = Field(default=BOOT_SEED)
    placebo_seed: int = Field(default=PLACEBO_SEED)
    min_days: int = Field(default=60, ge=1)               # warm-up days (probe parity)
    warm_open_days: int = Field(default=1, ge=0)          # min days between decision/exit
    smoke_b: int = Field(default=60, ge=5)

    @classmethod
    def from_dict(cls, d: dict | None = None) -> "HgJudgeConfig":
        return cls.model_validate(d or {})


# ---------------------------------------------------------------------------
# data layer: daily panels from the hourly-40 cache
# ---------------------------------------------------------------------------


@dataclass
class Panels:
    """Daily cross-sectional panels + signals + market filters (PIT, <= VAL_END)."""

    idx: pd.DatetimeIndex           # trading-day axis
    close: pd.DataFrame             # day x secid
    hi: pd.DataFrame
    lo: pd.DataFrame
    op: pd.DataFrame
    val: pd.DataFrame
    C: np.ndarray                   # ffill(limit=5) close
    H: np.ndarray
    L: np.ndarray
    V: np.ndarray                   # close-notna mask
    signals: dict[str, pd.DataFrame]
    allow_vol: np.ndarray
    allow_ma: np.ndarray
    allow_both: np.ndarray
    mkt_vol_p70_share: float
    mkt_ma_share: float
    mkt_both_share: float
    hbp_median: dict[str, float]    # name-level median half-spread (bp) over train days
    secids: list[str]

    @property
    def n(self) -> int:
        return len(self.idx)

    @property
    def m(self) -> int:
        return len(self.secids)


def load_hourly(cache_path: str | Path = ".tmp/probe_hourly40.parquet") -> pd.DataFrame:
    """Load + strictly slice the hourly-40 cache (assert no ``test`` day is present)."""
    p = Path(cache_path)
    if not p.exists():
        raise FileNotFoundError(f"hourly cache missing: {p} (run hg_hourly builder first)")
    h = pd.read_parquet(p)
    h["day"] = pd.to_datetime(h["day"])
    max_day = h["day"].max().date()
    if max_day > VAL_END:
        raise AssertionError(
            f"hourly cache contains days > VAL_END ({VAL_END}): {max_day} -> test leak")
    return h.sort_values(["secid", "day", "hour"]).reset_index(drop=True)


def build_daily_panels(hourly: pd.DataFrame) -> Panels:
    """Verbatim port of ``probe_plan_h0_portfolio2.py`` panel/signal/filter math."""
    daily = hourly.groupby(["secid", "day"]).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), value=("value", "sum"), hbp=("h_bp", "first"),
    ).reset_index()
    daily["day"] = pd.to_datetime(daily["day"])
    close = daily.pivot(index="day", columns="secid", values="close").sort_index()
    hi = daily.pivot(index="day", columns="secid", values="high").reindex_like(close)
    lo = daily.pivot(index="day", columns="secid", values="low").reindex_like(close)
    op = daily.pivot(index="day", columns="secid", values="open").reindex_like(close)
    val = daily.pivot(index="day", columns="secid", values="value").reindex_like(close)
    # name-level median half-spread (bp)
    hbp_series = daily.groupby("secid")["hbp"].median()
    hbp_median = {sid: float(v) for sid, v in hbp_series.items()}

    ret1 = close.pct_change(fill_method=None)
    ret20 = close / close.shift(20) - 1.0
    vol20 = ret1.rolling(20, min_periods=10).std()

    def _dd20(matrix: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=matrix.index, columns=matrix.columns, dtype=float)
        cvals = matrix.to_numpy(float)
        for j in range(matrix.shape[1]):
            s = pd.Series(cvals[:, j])
            roll_min = s.rolling(20, min_periods=10).min()
            roll_max = s.rolling(20, min_periods=10).max()
            out.iloc[:, j] = (roll_min / roll_max - 1.0).to_numpy()
        return out

    dd20 = _dd20(close)

    signals = {
        "mom20": ret20,
        "sharpe20": ret20 / (vol20 + 1e-9),
        "lowvol": -vol20,
        "composite": (ret20.rank(axis=1) + (-vol20).rank(axis=1)
                      + (-dd20).rank(axis=1)) / 3.0,
    }

    ew = ret1.mean(axis=1)
    mkt = (1.0 + ew.fillna(0.0)).cumprod()
    mvol = ew.rolling(20, min_periods=10).std()
    vol_p70 = mvol.rolling(252, min_periods=60).quantile(0.7).shift(1)
    ma100 = mkt.rolling(100, min_periods=50).mean()
    allow_vol = ((mvol <= vol_p70) | vol_p70.isna()).to_numpy()
    allow_ma = ((mkt > ma100) | ma100.isna()).to_numpy()

    C = close.ffill(limit=5).to_numpy(float)
    H = hi.to_numpy(float)
    L = lo.to_numpy(float)
    V = close.notna().to_numpy()

    return Panels(
        idx=close.index,
        close=close, hi=hi, lo=lo, op=op, val=val,
        C=C, H=H, L=L, V=V,
        signals=signals,
        allow_vol=allow_vol, allow_ma=allow_ma, allow_both=allow_vol & allow_ma,
        mkt_vol_p70_share=float(allow_vol.mean()),
        mkt_ma_share=float(allow_ma.mean()),
        mkt_both_share=float((allow_vol & allow_ma).mean()),
        hbp_median=hbp_median,
        secids=list(close.columns),
    )


# ---------------------------------------------------------------------------
# metric block (shared by all rollers)
# ---------------------------------------------------------------------------


def portfolio_metrics(eq: np.ndarray, idx: pd.DatetimeIndex, *, trades: list[tuple],
                      pos_days: int, empty_days: int, costs: float,
                      n_iterations: int) -> dict:
    """Deterministic metric block — verbatim port of probe ``simulate`` output.

    ``trades`` items: ``(r, days_held, reason)``.  Monthly returns from month-end
    equity via ``resample('ME').last().pct_change()`` (probe semantics).
    """
    s = pd.Series(eq, index=idx).dropna()
    mret = s.resample("ME").last().pct_change().dropna()
    tr = pd.DataFrame(trades, columns=["r", "days", "reason"]) if trades \
        else pd.DataFrame(columns=["r", "days", "reason"])
    n_m = max(len(mret), 1)
    avg_eq = float(s.mean()) if np.isfinite(s).any() else 1.0
    dd = (s / s.cummax() - 1.0).min() if len(s) else 0.0
    calmar = (float(mret.mean()) * 12.0 / max(-float(dd), 1e-9)) if len(mret) and dd < 0 else None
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
        "avg_hold_days": round(float(tr["days"].mean()), 1) if len(tr) else None,
        "avg_positions": round(float(pos_days / max(n_iterations, 1)), 2),
        "pct_days_empty": round(float(empty_days / max(n_iterations, 1) * 100), 1),
        "cost_drag_pct_per_month": round(
            float(costs / max(avg_eq, 1e-9) / n_m * 100), 3),
        "exit_mix": {k2: int(v) for k2, v in tr["reason"].value_counts().items()}
        if len(tr) else {},
    }


# ---------------------------------------------------------------------------
# anchor stand -- byte-exact probe_plan_h0_portfolio2.simulate
# ---------------------------------------------------------------------------


@dataclass
class AnchorSim:
    metrics: dict
    eq: pd.Series
    trades: list[tuple]


def simulate_anchor(panels: Panels, score_df: pd.DataFrame, *, k: int = 5,
                    trail: float = 0.08, tp: float = 0.20, rank_exit: int | None = None,
                    allow: np.ndarray | None = None, min_z: float | None = None,
                    cost_bp: float = COST_BP_PER_SIDE) -> AnchorSim:
    """Verbatim port of ``probe_plan_h0_portfolio2.simulate`` (command-by-command).

    Loops i in ``range(60, n-1)``, exits first (trail/tp/rank, SL-first both-touch),
    trailing only up, equal-weight ``nav/k`` entries at close[i], commission
    ``cost_bp/1e4`` per side, monthly metrics.
    """
    S0 = score_df.to_numpy(float)
    if min_z is not None:
        mu = np.nanmean(S0, axis=1, keepdims=True)
        sd = np.nanstd(S0, axis=1, keepdims=True) + 1e-12
        Z = (S0 - mu) / sd
    else:
        Z = S0
    C, H, L, V = panels.C, panels.H, panels.L, panels.V
    idx = panels.idx
    n, m = C.shape
    cash = 1.0
    pos: dict[int, dict] = {}
    eq = np.full(n, np.nan)
    trades: list[tuple] = []
    costs = 0.0
    empty_days = 0
    pos_days = 0
    for i in range(60, n - 1):
        for col in list(pos.keys()):
            p = pos[col]
            li, hi_i, ci = L[i, col], H[i, col], C[i, col]
            if not (np.isfinite(li) and np.isfinite(hi_i) and np.isfinite(ci)):
                continue
            exit_px, reason = None, None
            if li <= p["level"]:
                exit_px, reason = p["level"], "trail"
            elif hi_i >= p["tp"]:
                exit_px, reason = p["tp"], "tp"
            if exit_px is None and rank_exit is not None and V[i, col] \
                    and np.isfinite(S0[i, col]):
                if int(np.nansum(S0[i] > S0[i, col])) >= rank_exit:
                    exit_px, reason = ci, "rank"
            if exit_px is None:
                if ci > p["peak"]:
                    p["peak"] = ci
                    p["level"] = max(p["level"], p["peak"] * (1 - trail))
                p["tp"] = max(p["tp"], p["entry"] * (1 + tp))
                continue
            gross = p["units"] * exit_px
            fee = gross * cost_bp / 1e4
            cash += gross - fee
            costs += fee
            trades.append((exit_px / p["entry"] - 1.0, i - p["day"], reason))
            del pos[col]
        nav = cash + sum(p["units"] * C[i, col] for col, p in pos.items())
        allowed = True if allow is None else bool(allow[i])
        while allowed and len(pos) < k:
            cand = []
            for col in range(m):
                if col in pos or not V[i, col]:
                    continue
                val_s = Z[i, col] if min_z is not None else S0[i, col]
                if not np.isfinite(val_s) or (min_z is not None and val_s < min_z):
                    continue
                cand.append((val_s, col))
            if not cand:
                break
            cand.sort(reverse=True)
            _, col = cand[0]
            px = C[i, col]
            notional = nav / k
            if cash < notional * (1 + cost_bp / 1e4):
                break
            fee = notional * cost_bp / 1e4
            cash -= notional + fee
            costs += fee
            pos[col] = {"entry": px, "units": notional / px, "peak": px, "day": i,
                        "level": px * (1 - trail), "tp": px * (1 + tp)}
        eq[i] = cash + sum(p["units"] * C[i, col] for col, p in pos.items())
        pos_days += len(pos)
        if len(pos) == 0:
            empty_days += 1
    s = pd.Series(eq, index=idx).dropna()
    metrics = portfolio_metrics(eq, idx, trades=trades, pos_days=pos_days,
                                empty_days=empty_days, costs=costs,
                                n_iterations=max(n - 61, 1))
    return AnchorSim(metrics=metrics, eq=s, trades=trades)


# ---------------------------------------------------------------------------
# anchor stand -- verbatim port of probe_plan_h0_constraints.sim (guards)
# ---------------------------------------------------------------------------


def simulate_constraints(panels: Panels, score_df: pd.DataFrame, *,
                         stop_mode: str | None = None, block_days: int = 5,
                         repl: str | None = None, margin: float = 0.0, min_hold: int = 0,
                         k: int = 5, trail: float = 0.08, tp: float = 0.20,
                         allow: np.ndarray | None = None,
                         cost_bp: float = COST_BP_PER_SIDE) -> dict:
    """Verbatim port of ``probe_plan_h0_constraints.sim`` (calendar/state release,
    cooldown, clear, replacement score/rank).  Returns the probe's metric dict."""
    S = score_df.to_numpy(float)
    C, H, L, V = panels.C, panels.H, panels.L, panels.V
    idx = panels.idx
    months = idx.to_period("M")
    n, m = C.shape
    cash = 1.0
    pos: dict[int, dict] = {}
    eq = np.full(n, np.nan)
    trades: list[tuple] = []
    costs = 0.0
    swaps = 0
    stop_triggers = 0
    empty_days = 0
    blocked_until = -1
    stopped_closed = False
    cur_month = None
    month_start = 1.0
    triggered = False
    for i in range(60, n - 1):
        mk = months[i]
        if mk != cur_month:
            cur_month = mk
            month_start = eq[i - 1] if np.isfinite(eq[i - 1]) else cash
            triggered = False
            blocked_until = -1
            stopped_closed = False
        for col in list(pos.keys()):
            p = pos[col]
            li, hi_i, ci = L[i, col], H[i, col], C[i, col]
            if not (np.isfinite(li) and np.isfinite(hi_i) and np.isfinite(ci)):
                continue
            exit_px, reason = None, None
            if li <= p["level"]:
                exit_px, reason = p["level"], "trail"
            elif hi_i >= p["tp"]:
                exit_px, reason = p["tp"], "tp"
            if exit_px is None:
                if ci > p["peak"]:
                    p["peak"] = ci
                    p["level"] = max(p["level"], p["peak"] * (1 - trail))
                p["tp"] = max(p["tp"], p["entry"] * (1 + tp))
                continue
            gross = p["units"] * exit_px
            fee = gross * cost_bp / 1e4
            cash += gross - fee
            costs += fee
            trades.append((exit_px / p["entry"] - 1.0, reason))
            del pos[col]
        nav = cash + sum(p["units"] * C[i, col] for col, p in pos.items())
        mtm = nav / month_start - 1.0 if month_start > 0 else 0.0
        if stop_mode and not triggered and mtm <= -0.03:
            triggered = True
            stop_triggers += 1
            if stop_mode in ("cash_month", "clear"):
                for col in list(pos.keys()):
                    p = pos[col]
                    px = C[i, col]
                    if np.isfinite(px):
                        gross = p["units"] * px
                        fee = gross * cost_bp / 1e4
                        cash += gross - fee
                        costs += fee
                        trades.append((px / p["entry"] - 1.0, "stop"))
                        del pos[col]
                stopped_closed = True
            if stop_mode in ("cash_month", "no_new_month"):
                blocked_until = 10**9
            elif stop_mode == "cooldown":
                blocked_until = i + block_days
            elif stop_mode == "clear":
                blocked_until = i + 1
        if stop_mode == "clear" and stopped_closed and triggered \
                and blocked_until != 10**9:
            if allow is not None and bool(allow[i]):
                blocked_until = -1
                stopped_closed = False
        nav = cash + sum(p["units"] * C[i, col] for col, p in pos.items())
        entries_ok = (i >= blocked_until) and (allow is None or bool(allow[i]))
        if repl is not None and entries_ok and pos and i >= 61:
            cands = [(S[i, c], c) for c in range(m)
                     if c not in pos and V[i, c] and np.isfinite(S[i, c])]
            if cands:
                best_s, best_c = max(cands)
                held = [(S[i, c], c) for c in pos
                        if np.isfinite(S[i, c]) and (i - pos[c]["day"]) >= min_hold]
                if held:
                    worst_s, worst_c = min(held)
                    do_swap = False
                    if repl == "score" and (best_s - worst_s) > margin:
                        do_swap = True
                    if repl == "rank":
                        if int(np.nansum(S[i] > S[i, worst_c])) >= int(margin):
                            do_swap = True
                    if do_swap:
                        p = pos[worst_c]
                        px = C[i, worst_c]
                        if np.isfinite(px):
                            gross = p["units"] * px
                            fee = gross * cost_bp / 1e4
                            cash += gross - fee
                            costs += fee
                            trades.append((px / p["entry"] - 1.0, "swap"))
                            del pos[worst_c]
                            swaps += 1
        while entries_ok and len(pos) < k:
            cands = [(S[i, c], c) for c in range(m)
                     if c not in pos and V[i, c] and np.isfinite(S[i, c])]
            if not cands:
                break
            cands.sort(reverse=True)
            _, col = cands[0]
            px = C[i, col]
            notional = nav / k
            if cash < notional * (1 + cost_bp / 1e4):
                break
            fee = notional * cost_bp / 1e4
            cash -= notional + fee
            costs += fee
            pos[col] = {"entry": px, "units": notional / px, "peak": px, "day": i,
                        "level": px * (1 - trail), "tp": px * (1 + tp)}
        eq[i] = cash + sum(p["units"] * C[i, col] for col, p in pos.items())
        if len(pos) == 0:
            empty_days += 1
    s = pd.Series(eq, index=idx).dropna()
    mret = s.resample("ME").last().pct_change().dropna()
    n_m = max(len(mret), 1)
    avg_eq = float(s.mean())
    return {
        "mean_pct": round(float(mret.mean() * 100), 3),
        "p5_pct": round(float(mret.quantile(0.05) * 100), 3),
        "worst_pct": round(float(mret.min() * 100), 3),
        "maxdd_pct": round(float((s / s.cummax() - 1.0).min() * 100), 2),
        "trades_per_month": round(float(len(trades) / n_m), 2),
        "swaps_total": int(swaps),
        "cost_drag_pct_mo": round(float(costs / max(avg_eq, 1e-9) / n_m * 100), 3),
        "empty_pct": round(float(empty_days / max(n - 61, 1) * 100), 1),
        "stop_triggers": int(stop_triggers),
        "months": int(len(mret)),
    }


# ---------------------------------------------------------------------------
# timing stand -- canonical ADR-0040 judge
# ---------------------------------------------------------------------------


@dataclass
class JudgedResult:
    metrics: dict
    eq: pd.Series
    trades: list[tuple]
    n_attempts: int
    n_missed: int
    n_drift_rejected: int
    n_entered: int
    defensive_days: int
    daily_stop_days: int
    daily_cash_days: int
    risk_cap_days: int
    latency: dict
    audit: dict


def stop_review(entry: float, level: float, tp: float, close: float, peak: float,
                *, trail: float, tp_dist: float, tp_k: float = 2.0) -> tuple[float, float, float]:
    """Daily review of (peak, level, tp) — trailing up only + the ADR hard invariant.

    Verbatim of the judge's review block: trail the stop up to ``peak*(1-trail)``
    (never down), keep the initial ``entry*(1+tp_dist)`` take-profit floor, then
    enforce ``tp - close >= tp_k * (close - level)`` at every review by raising
    ``tp`` (mirrored for shorts).  Returns ``(peak, level, tp)``.
    """
    if close > peak:                       # trailing only up
        peak = close
        level = max(level, peak * (1 - trail))
    tp = max(tp, entry * (1 + tp_dist))
    sl_dist = max(close - level, 0.0)
    if tp - close < tp_k * sl_dist:
        tp = close + tp_k * sl_dist
    return peak, level, tp


def gap_fill_exit(reason: str, fill: float, open_px: float, level: float, tp: float) -> float:
    """ADR-0040 ``gap-fill`` for a barrier exit on the daily panel.

    If the exit day opened through the resting barrier (long: open below the stop
    level or above the take-profit), the real fill is the **open of the day** (the
    first minute's open), not the barrier level.  Returns ``open_px`` in that case,
    otherwise the barrier ``fill``.  ``open_px`` may be NaN for a halted name — the
    barrier fill is then kept (comparisons with NaN are False).
    """
    if np.isfinite(open_px):
        if reason == "trail" and open_px < level:
            return open_px
        if reason == "tp" and open_px > tp:
            return open_px
    return fill


def judge_rollout(panels: Panels, score_df: pd.DataFrame, entry_prices: pd.DataFrame, *,
                  k: int = 5, trail: float = 0.08, tp: float = 0.20,
                  delay_min: int = 7, allow: np.ndarray | None = None,
                  sizing: str = "anchor", guards: bool = True,
                  cluster: dict[str, str] | None = None,
                  exit_mode: str = "stop", hold_horizon_days: int = 20,
                  cost_bp: float = COST_BP_PER_SIDE,
                  drift_bp: float = DRIFT_REJECT_BP) -> JudgedResult:
    """Canonical ADR-0040 portfolio rollout (daily decisions, timed fill).

    Decision at day close ``T = idx[i]`` using signal known at ``T``; the position is
    filled at the first 1-minute bar of the **next trading day** at/after session open
    + ``delay_min`` (base 7 min = 5 data + 1 infer + 1 exec; stress +15/+60).  All
    prices/bars are <= the decision time (no lookahead); ``entry_prices`` holds the
    PIT minute-open fill prices (built by :mod:`nn_robot.data.hg_hourly`).

    Guards (``guards=True``): checkpoint -3 % (month-to-date or 21-day equity drawdown)
    -> **defensive** (entries off, positions stay under trailing; state-based release
    when ``allow`` is True); daily stop 2 % (entries off) / -3 % (cash for the day);
    <= k names, <= 1 per cluster; sizing ``'plan'`` caps per-name risk <= 1.5 % and
    total risk <= 5 %; ``'anchor'`` keeps equal-weight ``nav/k`` (delay-only stand).

    ``exit_mode`` (H1 exit-geometry ablation, T-20261217-51; default ``'stop'`` is the
    **byte-identical** canonical path): ``'stop'`` = SL-first + trailing-up + TP with
    ``TP >= 2*SL`` invariant (canon); ``'hold'`` = no SL/TP/trailing — the position is
    sold at the close exactly ``hold_horizon_days`` trading days after its fill day
    (hold-like exit; guards still apply, so it is comparable to the base stand).
    The default path does not read ``hold_horizon_days``.
    """
    C, H, L, V = panels.C, panels.H, panels.L, panels.V
    O = panels.op.to_numpy(float)          # raw daily open (PIT) for ADR-0040 gap-fill
    idx = panels.idx
    n, m = C.shape
    secids = panels.secids
    cluster_of = cluster if cluster is not None else {sid: sid for sid in secids}
    # entry-price index: (secid, day, delay_min)
    ep = entry_prices
    ep["day"] = pd.to_datetime(ep["day"])
    ep_index = ep.set_index(["secid", "day", "delay_min"]).sort_index()
    entry_days = set(ep_index.index.get_level_values(1))

    cash = 1.0
    pos: dict[int, dict] = {}
    eq = np.full(n, np.nan)
    trades: list[tuple] = []
    costs = 0.0
    empty_days = 0
    pos_days = 0
    n_attempts = 0
    n_missed = 0
    n_drift_rejected = 0
    n_entered = 0
    defensive_days = 0
    daily_stop_days = 0
    daily_cash_days = 0
    risk_cap_days = 0

    # equity state for guards
    month_start = 1.0
    cur_month: object = None
    defensive = False
    S0 = score_df.to_numpy(float)

    def _lookup(col: int, d: pd.Timestamp, delay: int) -> tuple[float, float] | None:
        """First-1m-bar fill for (secid, day, delay): (entry_open, entry_begin_min)."""
        key = (secids[col], pd.Timestamp(d), delay)
        try:
            row = ep_index.loc[key]
        except KeyError:
            return None
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        if not bool(row["has"]):
            return None
        return float(row["entry_open"]), float(row["entry_begin_min"])

    def _current_risk() -> float:
        return float(sum(p.get("f", 0.0) for p in pos.values()))

    for i in range(60, n - 1):
        d = idx[i]
        d_next = idx[i + 1]
        # ---- exits first (resting SL/TP; trailing up only; SL-first both-touch) --
        for col in list(pos.keys()):
            p = pos[col]
            # a position filled on the next-day morning is only processed from the
            # first FULL day after its fill day (conservative: no same-day exit)
            if i < p["bless_day"]:
                continue
            if exit_mode == "hold":
                # H1 hold-like exit: no SL/TP/trailing; close exactly at horizon.
                if i < p["exp_day"]:
                    continue
                exit_px, reason = C[i, col], "hold"
                if not np.isfinite(exit_px):
                    continue
            else:
                li, hi_i, ci = L[i, col], H[i, col], C[i, col]
                if not (np.isfinite(li) and np.isfinite(hi_i) and np.isfinite(ci)):
                    continue
                exit_px, reason = None, None
                if li <= p["level"]:                       # SL-first when both touched
                    exit_px, reason = p["level"], "trail"
                elif hi_i >= p["tp"]:
                    exit_px, reason = p["tp"], "tp"
                if exit_px is None:
                    # trailing up only + hard invariant TP >= 2*SL at every review
                    p["peak"], p["level"], p["tp"] = stop_review(
                        p["entry"], p["level"], p["tp"], ci, p["peak"],
                        trail=trail, tp_dist=tp)
                    continue
                # ADR-0040 gap-fill: exit day opened through the barrier -> fill at open
                exit_px = gap_fill_exit(reason, exit_px, O[i, col], p["level"], p["tp"])
            gross = p["units"] * exit_px
            fee = gross * cost_bp / 1e4
            cash += gross - fee
            costs += fee
            trades.append((exit_px / p["entry"] - 1.0, i - p["day"], reason))
            del pos[col]

        nav = cash + sum(p["units"] * C[i, col] for col, p in pos.items())
        eq[i] = nav

        # ---- guards: month checkpoint + 21-day equity drawdown -> defensive ----
        mk = idx.to_period("M")[i]
        if mk != cur_month:
            cur_month = mk
            month_start = eq[i - 1] if np.isfinite(eq[i - 1]) else cash
        mtd = nav / month_start - 1.0 if month_start > 0 else 0.0
        lo21 = max(0, i - CHECKPOINT_DD_LOOKBACK)
        run_max = np.nanmax(eq[lo21:i + 1]) if np.isfinite(eq[lo21:i + 1]).any() \
            else nav
        dd21 = nav / max(run_max, 1e-12) - 1.0
        triggered = (mtd <= -CHECKPOINT_3PCT) or (dd21 <= -CHECKPOINT_3PCT)
        if triggered:
            defensive = True
        risk_off_now = allow is None or bool(allow[i])
        if defensive and risk_off_now and not triggered:
            defensive = False   # state-based release (ADR-0039), no calendar reset
        if defensive:
            defensive_days += 1

        # ---- daily stop: entries off at -2 %, cash at -3 % (conservative) ----
        day_start = eq[i - 1] if np.isfinite(eq[i - 1]) else cash
        nav_low = cash + sum(p["units"] * float(L[i, col]) for col, p in pos.items()) \
            if pos else cash
        daily_stop = False
        daily_cash = False
        if nav_low <= day_start * (1 - DAILY_STOP_3PCT):
            daily_cash = True
            daily_cash_days += 1
        elif nav_low <= day_start * (1 - DAILY_STOP_2PCT):
            daily_stop = True
            daily_stop_days += 1
        if daily_cash:
            # hard daily stop: liquidate to cash at close (probe cash_month semantics)
            for col in list(pos.keys()):
                p = pos[col]
                px = C[i, col]
                if np.isfinite(px):
                    gross = p["units"] * px
                    fee = gross * cost_bp / 1e4
                    cash += gross - fee
                    costs += fee
                    trades.append((px / p["entry"] - 1.0, i - p["day"], "dstop"))
                    del pos[col]
            nav = cash
            eq[i] = nav

        # ---- entries (allowed?) ----
        allowed = risk_off_now and not defensive and not daily_stop and not daily_cash
        # One pass over a fixed per-day sorted candidate list: the pass is finite, so
        # every skip (cluster / drift / risk-cap) advances to the next candidate and
        # cannot re-pick the same name forever (earlier -- hang on cluster/drift).
        if allowed and len(pos) < k:
            cand = []
            for col in range(m):
                if col in pos:
                    continue
                if not (V[i, col] and np.isfinite(S0[i, col])):
                    continue
                cand.append((float(S0[i, col]), col))
            cand.sort(reverse=True)
            for _, col in cand:
                if len(pos) >= k:
                    break
                # cluster limit: <= 1 per cluster
                cl = cluster_of.get(secids[col], secids[col])
                if any(cluster_of.get(secids[c], secids[c]) == cl for c in pos):
                    continue
                n_attempts += 1
                fill = _lookup(col, d_next, delay_min)
                if fill is None:
                    n_missed += 1
                    break   # best candidate has no minute fill -> abstain for this day
                fx, fmin = fill
                close_px = C[i, col]
                if not np.isfinite(close_px):
                    n_missed += 1
                    break
                half_spread = panels.hbp_median.get(secids[col], 0.0) / 1e4
                thr = max(2.0 * half_spread, drift_bp / 1e4)
                drift = abs(fx / close_px - 1.0)
                if drift > thr:
                    n_drift_rejected += 1
                    continue    # don't chase: try the next candidate
                # sizing
                if sizing == "plan":
                    # w_i such that f_i = w_i*SL <= f_cap and total risk <= risk-cap
                    cur_risk = _current_risk()
                    max_weight = RISK_F_CAP / max(trail, 1e-9)
                    max_weight = min(
                        max_weight,
                        max(RISK_SUM_CAP - cur_risk, 0.0) / max(trail, 1e-9))
                    weight = min(nav / k, max_weight * nav)
                    if weight * trail > RISK_SUM_CAP - cur_risk + 1e-12:
                        risk_cap_days += 1
                        continue
                else:   # anchor equal-weight (delay-only stand)
                    weight = nav / k
                notional = weight
                if cash < notional * (1 + cost_bp / 1e4):
                    break   # notional is non-increasing over the day's scans -> give up
                fee = notional * cost_bp / 1e4
                cash -= notional + fee
                costs += fee
                pos[col] = {
                    "entry": fx, "units": notional / fx, "peak": fx, "day": i + 1,
                    "bless_day": i + 2,                   # first FULL day after fill
                    "level": fx * (1 - trail), "tp": fx * (1 + tp),
                    "fmin": fmin, "f": weight * trail,
                    "exp_day": i + 1 + hold_horizon_days,  # only used by exit_mode='hold'
                }
                n_entered += 1
                # continue filling remaining slots in the same morning window (multiple
                # names per day, like the anchor fills all slots at close)

        eq[i] = cash + sum(p["units"] * C[i, col] for col, p in pos.items())
        pos_days += len(pos)
        if len(pos) == 0:
            empty_days += 1

    s = pd.Series(eq, index=idx).dropna()
    metrics = portfolio_metrics(eq, idx, trades=trades, pos_days=pos_days,
                                empty_days=empty_days, costs=costs,
                                n_iterations=max(n - 61, 1))
    latency = latency_fields(n_entered, delay_min)
    latency["missed_share"] = n_missed / max(n_attempts, 1)   # ADR-0040 missed<=1 %
    audit = audit_bits(entry_days, idx)
    return JudgedResult(
        metrics=metrics, eq=s, trades=trades,
        n_attempts=n_attempts, n_missed=n_missed,
        n_drift_rejected=n_drift_rejected, n_entered=n_entered,
        defensive_days=defensive_days, daily_stop_days=daily_stop_days,
        daily_cash_days=daily_cash_days, risk_cap_days=risk_cap_days,
        latency=latency, audit=audit,
    )


# ---------------------------------------------------------------------------
# latency + audit
# ---------------------------------------------------------------------------


def latency_fields(n_entries: int, delay_min: int) -> dict:
    """Deterministic latency summary (budget semantics, ADR-0040).

    The judge models the *budget* latencies (data_wait = T+5 snapshot, infer = 10 s,
    e2e = decision->fill).  p50 == p95 == p99 here because the model is deterministic;
    the live measured transport (ISS 59.1/88.6 ms) is reported separately by
    ``hg_hourly``.  ``missed<=1 %`` and ``p95<=30 s`` are H0 report fields.
    """
    e2e = delay_min * 60.0
    return {
        "data_wait_s": {"p50": DATA_WAIT_S, "p95": DATA_WAIT_S, "p99": DATA_WAIT_S},
        "infer_s": {"p50": INFER_S, "p95": INFER_S, "p99": INFER_S},
        "e2e_s": {"p50": e2e, "p95": e2e, "p99": e2e},
        "n_entries": n_entries,
        "missed_share": 0.0,  # placeholder; judge_rollout overwrites with n_missed/max(n_attempts,1)
    }


def audit_bits(entry_days: set, idx: pd.DatetimeIndex) -> dict:
    """Point-in-time audit: no ``test`` day in the fill table, only closed-candle
    decisions (daily axis), all fill prices are minutes of the *next* trading day."""
    max_day = pd.Timestamp(VAL_END)
    test_rows = sum(1 for d in entry_days if pd.Timestamp(d) > max_day)
    return {
        "n_test_in_aggregates": int(test_rows),
        "lookahead_ok": bool(test_rows == 0),
        "val_end": str(VAL_END),
        "n_fill_days": int(len(entry_days)),
        "decision_axis": "daily_close",
        "fill_semantics": "next_trading_day_session_open_minus_delay",
    }


# ---------------------------------------------------------------------------
# quality label + signals IC (probe_plan_h0_portfolio port)
# ---------------------------------------------------------------------------


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < 30:
        return float("nan")
    ra = pd.Series(a[m]).rank().to_numpy()
    rb = pd.Series(b[m]).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def quality_and_ic(panels: Panels) -> dict:
    """Port of ``probe_plan_h0_portfolio``: quality-label base rates + fwd-20d IC."""
    close, lo = panels.close, panels.lo
    n, kk = close.shape
    fwd_ret = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    fwd_dd = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    c = close.to_numpy(float)
    l = lo.to_numpy(float)
    for i in range(n - 21):
        entry = c[i]
        fc = c[i + 20] / entry - 1.0
        fwd_ret.iloc[i] = fc
        fwd_dd.iloc[i] = l[i + 1:i + 21].min(axis=0) / entry - 1.0
    q_good = (fwd_ret >= 0.05) & (fwd_dd >= -0.08)
    out = {
        "quality_label": {
            "base_ret_ge_5pct": round(float((fwd_ret >= 0.05).stack().mean()), 4),
            "base_dd_ge_8pct": round(float((fwd_dd <= -0.08).stack().mean()), 4),
            "base_quality_ret5_dd8": round(float(q_good.stack().mean()), 4),
            "base_quality_ret10_dd10": round(
                float(((fwd_ret >= 0.10) & (fwd_dd >= -0.10)).stack().mean()), 4),
        },
        "signal_ic": {},
    }
    signals = panels.signals
    signals["rev5"] = -(panels.close.pct_change(5, fill_method=None))
    for nm, sig in signals.items():
        v_ret, v_q = [], []
        for i in range(60, n - 21):
            s = sig.iloc[i].to_numpy(float)
            ic_r = spearman(s, fwd_ret.iloc[i].to_numpy(float))
            qv = q_good.iloc[i].to_numpy(float).astype(float)
            if np.isfinite(ic_r):
                v_ret.append(ic_r)
            if qv.std() > 0:
                v_q.append(spearman(s, qv))
        out["signal_ic"][nm] = {
            "ic_fwd_ret20": round(float(np.mean(v_ret)), 4),
            "t": round(float(np.mean(v_ret) / (np.std(v_ret) / np.sqrt(len(v_ret)))), 1)
            if len(v_ret) > 1 else None,
            "ic_quality": round(float(np.nanmean(v_q)), 4) if v_q else None,
        }
    return out


def fwd_quality_ranks(panels: Panels, *, ret_min: float = 0.05,
                      dd_min: float = -0.08) -> pd.DataFrame:
    """Realized quality labels (forward 20d) as ranks — for the **oracle ceiling** only.

    Explicity forward-looking: this is the upper bound a perfect quality model could
    select, NOT a strategy (never used by ``judge_rollout``).  Row i ranks names by
    ``1[fwd_ret>=ret_min and fwd_dd>=dd_min]`` at day i (tie by fwd_ret).
    """
    c = panels.close.to_numpy(float)
    l = panels.lo.to_numpy(float)
    n, m = c.shape
    R = np.full((n, m), np.nan)
    for i in range(n - 21):
        entry = c[i]
        fc = c[i + 20] / entry - 1.0
        fd = l[i + 1:i + 21].min(axis=0) / entry - 1.0
        q = (fc >= ret_min) & (fd >= dd_min)
        R[i] = q.astype(float)
    rank = np.full_like(R, np.nan)
    for i in range(n - 21):
        row = R[i]
        ordr = np.argsort(-row, kind="stable")
        rr = np.empty(m)
        rr[ordr] = np.arange(m)
        rank[i] = rr
    return pd.DataFrame(rank, index=panels.idx, columns=panels.close.columns)


def oracle_ceiling(panels: Panels, *, k: int = 5, trail: float = 0.08,
                   tp: float = 0.20, cost_bp: float = COST_BP_PER_SIDE,
                   allow: np.ndarray | None = None) -> dict:
    """Best-achievable portfolio with a *perfect* quality signal (forward-looking).

    Upper bound (oracle) on the quality-selection family with the same geometry and
    costs.  If even this ceiling < ~3 %/мес at realistic k, the plan is NOT viable
    (pre-reg kill-развилка).
    """
    score = fwd_quality_ranks(panels)
    sim = simulate_anchor(panels, score, k=k, trail=trail, tp=tp, allow=None,
                          cost_bp=cost_bp)
    md = sim.metrics
    return {
        "k": k, "trail": trail, "tp": tp,
        "oracle_monthly_mean_pct": md["monthly_mean_pct"],
        "oracle_maxdd_pct": md["max_drawdown_pct"],
        "oracle_p5_pct": md["monthly_p5_pct"],
        "oracle_trades_per_month": md["trades_per_month"],
        "ceiling_ge_goal_3pct": bool(md["monthly_mean_pct"] >= 3.0),
        "goal_pct_month": 3.0,
        "note": "forward-looking oracle (not a strategy)",
    }


# ---------------------------------------------------------------------------
# MDE80: month-block bootstrap SE -> minimum detectable effect
# ---------------------------------------------------------------------------


def oracle_ceiling_hold(panels: Panels, *, k: int = 5, horizon: int = 20,
                        cost_bp: float = COST_BP_PER_SIDE,
                        allow: np.ndarray | None = None) -> dict:
    """Pure-selection ceiling: perfect-quality top-k held exactly ``horizon`` days.

    Removes the trailing/TP geometry (whose trail-from-peak is wider than the label's
    dd-from-entry) to isolate what the *information* alone supports: enter a free slot
    at the day close on the day's best forward-quality name, exit unconditionally at
    the close ``horizon`` days later, pay ``2*cost_bp`` per round trip.  Forward-looking
    (oracle, not a strategy); strictly an upper bound on the quality-selection family.
    """
    score = fwd_quality_ranks(panels)
    S = score.to_numpy(float)
    C, V = panels.C, panels.V
    n, m = C.shape
    idx = panels.idx
    cash = 1.0
    pos: dict[int, tuple[float, float, int]] = {}   # col -> (units, entry_px, exp_idx)
    eq = np.full(n, np.nan)
    trades: list[tuple] = []
    costs = 0.0
    empty_days = 0
    pos_days = 0
    for i in range(60, n - 1):
        for col in list(pos):
            units, _, exp = pos[col]
            if exp != i:
                continue
            px = C[i, col]
            if np.isfinite(px):
                gross = units * px
                fee = gross * cost_bp / 1e4
                cash += gross - fee
                costs += fee
                entry_px = pos[col][1]
                trades.append((px / entry_px - 1.0, horizon, "hold"))
            del pos[col]
        nav = cash + sum(u * C[i, c] for c, (u, _, _) in pos.items()
                         if np.isfinite(C[i, c]))
        allowed = True if allow is None else bool(allow[i])
        if allowed and len(pos) < k:
            best_px, best_col = None, None
            for col in range(m):
                if col in pos or not V[i, col] or not np.isfinite(S[i, col]):
                    continue
                if best_col is None or S[i, col] < best_px:
                    best_px, best_col = float(S[i, col]), col
            if best_col is not None and i + horizon < n:
                px = C[i, best_col]
                if np.isfinite(px) and cash >= (nav / k) * (1 + cost_bp / 1e4):
                    notional = nav / k
                    fee = notional * cost_bp / 1e4
                    cash -= notional + fee
                    costs += fee
                    pos[best_col] = (notional / px, px, i + horizon)
        eq[i] = cash + sum(u * C[i, c] for c, (u, _, _) in pos.items()
                           if np.isfinite(C[i, c]))
        pos_days += len(pos)
        if len(pos) == 0:
            empty_days += 1
    md = portfolio_metrics(eq, idx, trades=trades, pos_days=pos_days,
                           empty_days=empty_days, costs=costs,
                           n_iterations=max(n - 61, 1))
    return {
        "k": k, "horizon_days": horizon,
        "oracle_monthly_mean_pct": md["monthly_mean_pct"],
        "oracle_maxdd_pct": md["max_drawdown_pct"],
        "oracle_p5_pct": md["monthly_p5_pct"],
        "oracle_trades_per_month": md["trades_per_month"],
        "ceiling_ge_goal_3pct": bool(md["monthly_mean_pct"] >= 3.0),
        "goal_pct_month": 3.0,
        "note": "forward-looking oracle, hold-to-horizon (no stop geometry); "
                "isolates selection information",
    }


def mde80(monthly_mean: float, monthly_sd: float, n_months: int, *,
          boot_b: int = BOOT_B, seed: int = BOOT_SEED) -> dict:
    """Min detectable effect at power 80% (alpha .05 one-sided, z = 2.485).

    ``monthly_sd`` is the month-block-bootstrap SE of the monthly-mean statistic.
    """
    if n_months < 3 or not np.isfinite(monthly_sd) or monthly_sd <= 0:
        return {"se": None, "mde80_pct_month": None, "z": MDE80_Z}
    mde = MDE80_Z * monthly_sd
    return {"se": round(float(monthly_sd), 4), "mde80_pct_month": round(float(mde), 3),
            "z": MDE80_Z, "n_months": n_months, "null_mean": round(float(monthly_mean), 4)}


def monthly_se_bootstrap(monthly: pd.Series, *, b: int = 400, seed: int = 20261214,
                         block: int = 1) -> tuple[float, float]:
    """Month- (or block-) bootstrap SE of the series mean and of its max drawdown.

    Moving-block bootstrap **with replacement** (standard): resample ``ceil(n/block)``
    block starts iid from the observed months, take ``block`` consecutive (circular)
    months per start, truncate to ``n``; recompute the mean and max drawdown of the
    resampled path; SE = std over ``b`` resamples.  ``block=1`` reduces to an iid
    month resample (the mean SE is then the classical bootstrap SE — the earlier
    circular-shift-only variant made the mean SE identically zero, which is wrong).
    """
    arr = monthly.to_numpy(float)
    n = len(arr)
    if n < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / max(block, 1)))
    means = np.empty(b)
    dds = np.empty(b)
    for j in range(b):
        starts = rng.integers(0, n, size=nb)
        idxs = [(s + q) % n for s in starts for q in range(max(block, 1))][:n]
        s = arr[idxs]
        cum = np.cumprod(1.0 + s)
        means[j] = float(np.mean(s))
        dds[j] = float((cum / np.maximum.accumulate(cum) - 1.0).min())
    se_mean = float(np.std(means, ddof=1))
    se_dd = float(np.std(dds, ddof=1))
    return se_mean, se_dd


# ---------------------------------------------------------------------------
# placebo helper (deterministic)
# ---------------------------------------------------------------------------


def placebo_score(panels: Panels, seed: int = PLACEBO_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.random((panels.n, panels.m)),
                        index=panels.idx, columns=panels.close.columns)


def __all__() -> list[str]:
    return ["HgJudgeConfig", "Panels", "load_hourly", "build_daily_panels",
            "portfolio_metrics", "simulate_anchor", "simulate_constraints",
            "judge_rollout", "latency_fields", "audit_bits", "quality_and_ic",
            "fwd_quality_ranks", "oracle_ceiling", "mde80", "monthly_se_bootstrap",
            "placebo_score", "COST_BP_PER_SIDE", "VAL_END", "MDE80_Z"]
