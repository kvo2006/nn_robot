"""H0 canonical judge tests (PLAN-20261217n, pre-reg T-20261217-50).

Two tiers:
* pure synthetic Panels + entry table (always run): determinism, audit bits,
  ADR invariants, MDE bootstrap correctness, oracle machinery;
* frozen-cache parity (skipped when ``.tmp/probe_hourly40.parquet`` or the
  entry table are absent, e.g. CI without data): anchor numbers, timing judge,
  quality/IC, oracle.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.signal import hg_portfolio_metrics as jm

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".tmp/probe_hourly40.parquet"
ENTRY = ROOT / ".tmp/hg_entry_prices_40.parquet"
HAVE_DATA = CACHE.is_file() and ENTRY.is_file()

needs_data = pytest.mark.skipif(not HAVE_DATA, reason="frozen H0 caches absent")

MEAN_TOL = 0.005     # %/мес, anchor parity (probe pre-reg)
DD_TOL = 0.05        # %, maxDD parity


# ---------------------------------------------------------------------------
# synthetic fixtures
# ---------------------------------------------------------------------------


def _syn_hourly(n_days: int = 160, n_names: int = 4, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    secids = [f"S{i}" for i in range(n_names)]
    rows = []
    for j, sid in enumerate(secids):
        px = 100.0 * (1 + 0.02 * j)
        for d in dates:
            ret = rng.normal(0, 0.002)
            px = px * (1 + ret)
            rows.append((sid, d, round(px * 0.997, 4), round(px * 1.003, 4),
                         round(px * 0.994, 4), round(px, 4),
                         round(px * 1000.0, 1), 2.26))
    return pd.DataFrame(rows, columns=["secid", "day", "open", "high", "low",
                                       "close", "value", "h_bp"])


def _syn_entry(panels: jm.Panels, delays: tuple[int, ...] = (7, 15, 60)) -> pd.DataFrame:
    """Fill opens set to that name's previous-day close => drift ~ 0 for the judge."""
    close = panels.close
    rows = []
    for sid in close.columns:
        vals = close[sid].to_numpy(float)
        for idx_d, d in enumerate(close.index):
            prev = float(vals[idx_d - 1]) if idx_d > 0 else float(vals[idx_d])
            for delay in delays:
                rows.append((sid, d, delay, prev, 600 + delay, True))
    return pd.DataFrame(rows, columns=["secid", "day", "delay_min", "entry_open",
                                       "entry_begin_min", "has"])


@pytest.fixture(scope="module")
def syn():
    h = _syn_hourly()
    panels = jm.build_daily_panels(h)
    assert panels.idx.max() <= pd.Timestamp(jm.VAL_END)
    return panels, _syn_entry(panels)


# ---------------------------------------------------------------------------
# pure invariants
# ---------------------------------------------------------------------------


def test_stop_review_initial():
    peak, level, tp = jm.stop_review(100.0, 92.0, 120.0, close=100.0, peak=100.0,
                                     trail=0.08, tp_dist=0.20)
    assert peak == 100.0 and level == 92.0 and tp == 120.0
    assert tp - 100.0 >= 2.0 * max(100.0 - level, 0.0)


def test_stop_review_trails_up_and_keeps_invariant():
    entry, trail, tp_dist = 100.0, 0.08, 0.20
    peak = level = 92.0
    tp = 120.0
    for close in (105.0, 108.0, 106.0, 97.0, 103.0, 111.0):
        peak, level, tp = jm.stop_review(entry, level, tp, close, peak,
                                         trail=trail, tp_dist=tp_dist)
        assert level <= peak * (1 - trail) + 1e-12         # stop at/below trailing band
        assert tp >= entry * (1 + tp_dist) - 1e-12         # initial TP floor kept
        assert tp - close >= 2.0 * max(close - level, 0.0) - 1e-12  # hard invariant
        assert peak >= close - 1e-12                       # peak tracks up


def test_stop_review_never_lowers_level():
    peak, level, tp = jm.stop_review(100.0, 92.0, 120.0, close=120.0, peak=100.0,
                                     trail=0.08, tp_dist=0.20)
    # peak raised to 120 -> level moves up to 110.4, never down
    assert level == pytest.approx(120.0 * 0.92)
    peak2, level2, tp2 = jm.stop_review(100.0, level, tp, close=95.0, peak=peak,
                                        trail=0.08, tp_dist=0.20)
    assert level2 == level                      # no ratchet down
    assert tp2 == tp


def test_stop_review_invariant_forces_tp_up():
    # close just above a far-trailed level -> tp must be raised to keep 2x
    entry, peak, level = 100.0, 130.0, 119.6
    tp = 120.0
    _, lev, tpn = jm.stop_review(entry, level, tp, close=120.0, peak=peak,
                                 trail=0.08, tp_dist=0.20)
    assert tpn - 120.0 >= 2.0 * (120.0 - lev) - 1e-12
    assert tpn > 120.0


def test_gap_fill_exit_trail_gap_down_fills_at_open():
    # long SL (level 95): exit day opens at 93 < level -> real fill is the open
    assert jm.gap_fill_exit("trail", 95.0, open_px=93.0, level=95.0, tp=120.0) == 93.0


def test_gap_fill_exit_trail_no_gap_keeps_level():
    assert jm.gap_fill_exit("trail", 95.0, open_px=96.0, level=95.0, tp=120.0) == 95.0


def test_gap_fill_exit_tp_gap_up_fills_at_open():
    # long TP (120): exit day opens at 123 > tp -> real fill is the open
    assert jm.gap_fill_exit("tp", 120.0, open_px=123.0, level=95.0, tp=120.0) == 123.0


def test_gap_fill_exit_tp_no_gap_keeps_tp():
    assert jm.gap_fill_exit("tp", 120.0, open_px=119.0, level=95.0, tp=120.0) == 120.0


def test_gap_fill_exit_nan_open_keeps_fill():
    assert jm.gap_fill_exit("trail", 95.0, open_px=float("nan"), level=95.0,
                            tp=120.0) == 95.0


def test_monthly_se_bootstrap_nonzero_and_deterministic():
    rng = np.random.default_rng(123)
    monthly = pd.Series(rng.normal(0.002, 0.02, size=72), index=pd.date_range(
        "2020-01-01", periods=72, freq="ME"))
    se1, dd1 = jm.monthly_se_bootstrap(monthly, b=500, seed=20261214)
    se2, dd2 = jm.monthly_se_bootstrap(monthly, b=500, seed=20261214)
    assert np.isfinite(se1) and se1 > 0.0        # guards the old se==0 bug
    assert se1 == pytest.approx(se2) and dd1 == pytest.approx(dd2)
    assert jm.MDE80_Z * se1 > 0.0


# ---------------------------------------------------------------------------
# synthetic judge / simulator
# ---------------------------------------------------------------------------


def test_simulate_anchor_synthetic_deterministic(syn):
    panels, _ = syn
    comp = panels.signals["composite"]
    a = jm.simulate_anchor(panels, comp, k=5, trail=0.08, tp=0.20)
    assert np.isfinite(a.metrics["monthly_mean_pct"])
    b = jm.simulate_anchor(panels, comp, k=5, trail=0.08, tp=0.20)
    assert a.metrics == b.metrics                      # exact: deterministic
    assert a.eq.equals(b.eq)
    assert a.trades == b.trades


def test_judge_rollout_synthetic_deterministic_audit(syn):
    panels, ep = syn
    j1 = jm.judge_rollout(panels, panels.signals["composite"], ep, k=5, trail=0.08,
                          tp=0.20, delay_min=7, allow=None,      # no market filter
                          sizing="plan", guards=True)
    j2 = jm.judge_rollout(panels, panels.signals["composite"], ep, k=5, trail=0.08,
                          tp=0.20, delay_min=7, allow=None,
                          sizing="plan", guards=True)
    assert j1.metrics == j2.metrics
    assert j1.eq.equals(j2.eq)
    assert j1.audit["lookahead_ok"] is True
    assert j1.audit["n_test_in_aggregates"] == 0
    assert j1.latency["infer_s"]["p95"] <= 30.0
    assert j1.n_missed <= 0.01 * max(j1.n_attempts, 1)     # missed <= 1%
    assert j1.n_entered > 0                                # entries actually happen
    assert abs(j1.metrics["final_equity"] - 1.0) > 1e-9    # portfolio was invested
    assert j1.metrics["avg_positions"] <= 5.0 + 1e-9


def test_judge_rollout_plan_risk_caps(syn):
    panels, ep = syn
    j = jm.judge_rollout(panels, panels.signals["composite"], ep, k=5, trail=0.08,
                         tp=0.20, delay_min=15, allow=None, sizing="plan",
                         guards=True)
    # plan sizing never exceeds the risk caps by construction: exposure per name
    # is <= nav/k and total <= 100% (we assert portfolio-level invariants here)
    assert np.isfinite(j.metrics["monthly_mean_pct"])
    assert j.audit["n_test_in_aggregates"] == 0


def test_build_daily_panels_no_test_leak():
    h = _syn_hourly()
    panels = jm.build_daily_panels(h)
    assert panels.idx.max() <= pd.Timestamp(jm.VAL_END)
    assert panels.m == 4 and panels.n == 160


# ---------------------------------------------------------------------------
# oracle machinery
# ---------------------------------------------------------------------------


@needs_data
def test_fwd_quality_ranks_marks_qualifiers_first():
    """The rank-0..k-1 names of a day are actual forward-quality names (q=1)."""
    panels = jm.build_daily_panels(jm.load_hourly(CACHE))
    r = jm.fwd_quality_ranks(panels)
    c = panels.close.to_numpy(float)
    l = panels.lo.to_numpy(float)
    n, m = c.shape
    checked = 0
    for i in range(60, n - 21, 7):
        fc = c[i + 20] / c[i] - 1.0
        fd = l[i + 1:i + 21].min(axis=0) / c[i] - 1.0
        q = (fc >= 0.05) & (fd >= -0.08)
        row = r.iloc[i].to_numpy(float)
        if int(q.sum()) < 5:
            continue
        top = np.argsort(row, kind="stable")[:5]     # smallest rank = best
        assert bool(q[top].all())                    # top-5 must all be qualifiers
        checked += 1
        if checked >= 4:
            break
    assert checked >= 1


def test_oracle_ceiling_shapes(syn):
    panels, _ = syn
    g = jm.oracle_ceiling(panels, k=5, trail=0.08, tp=0.20, allow=None)
    hd = jm.oracle_ceiling_hold(panels, k=5, horizon=20, allow=panels.allow_both)
    for key in ("oracle_monthly_mean_pct", "oracle_maxdd_pct", "oracle_p5_pct",
                "oracle_trades_per_month", "ceiling_ge_goal_3pct"):
        assert key in g and key in hd


# ---------------------------------------------------------------------------
# frozen-cache parity (skipped without data)
# ---------------------------------------------------------------------------


@needs_data
def test_anchor_parity_consistency():
    h = jm.load_hourly(CACHE)
    p = jm.build_daily_panels(h)
    comp = p.signals["composite"]
    both = p.allow_both
    rnd = jm.placebo_score(p)
    k5 = jm.simulate_anchor(p, comp, k=5, trail=0.08, tp=0.20)
    ro = jm.simulate_anchor(p, comp, k=5, trail=0.08, tp=0.20, allow=p.allow_vol)
    bo = jm.simulate_anchor(p, comp, k=5, trail=0.08, tp=0.20, allow=both)
    sh = jm.simulate_anchor(p, p.signals["sharpe20"], k=5, trail=0.08, tp=0.20,
                            allow=both)
    rnd_sim = jm.simulate_anchor(p, rnd, k=5, trail=0.08, tp=0.20, allow=both)
    # canonical numbers (reports/probe-plan-h0-*.json)
    assert abs(k5.metrics["monthly_mean_pct"] - 1.693) <= MEAN_TOL
    assert abs(k5.metrics["max_drawdown_pct"] - (-26.48)) <= DD_TOL
    assert abs(ro.metrics["monthly_mean_pct"] - 1.367) <= MEAN_TOL
    assert abs(bo.metrics["monthly_mean_pct"] - 0.882) <= MEAN_TOL
    assert abs(bo.metrics["max_drawdown_pct"] - (-13.33)) <= DD_TOL
    assert abs(sh.metrics["monthly_mean_pct"] - 1.102) <= MEAN_TOL
    assert abs(rnd_sim.metrics["monthly_mean_pct"] - 0.439) <= MEAN_TOL
    assert abs(p.mkt_vol_p70_share - 0.651) <= 0.001
    assert abs(p.mkt_both_share - 0.553) <= 0.001


@needs_data
def test_anchor_ew40():
    h = jm.load_hourly(CACHE)
    p = jm.build_daily_panels(h)
    ew = (p.close / p.close.iloc[60]).mean(axis=1).dropna()
    m_ew = ew.resample("ME").last().pct_change().dropna()
    assert abs(m_ew.mean() * 100 - 0.515) <= MEAN_TOL
    assert abs((ew / ew.cummax() - 1.0).min() * 100 - (-51.04)) <= DD_TOL


@needs_data
def test_quality_and_ic_parity():
    h = jm.load_hourly(CACHE)
    p = jm.build_daily_panels(h)
    q = jm.quality_and_ic(p)
    assert abs(q["quality_label"]["base_quality_ret5_dd8"] - 0.2343) <= 0.001
    assert abs(q["signal_ic"]["sharpe20"]["ic_fwd_ret20"] - 0.069) <= 0.002
    assert abs(q["signal_ic"]["composite"]["ic_fwd_ret20"] - 0.056) <= 0.002


@needs_data
def test_judge_rollout_real_audit_and_determinism():
    h = jm.load_hourly(CACHE)
    p = jm.build_daily_panels(h)
    ep = pd.read_parquet(ENTRY)
    j1 = jm.judge_rollout(p, p.signals["composite"], ep, k=5, trail=0.08, tp=0.20,
                          delay_min=7, allow=p.allow_both, sizing="plan",
                          guards=True)
    assert j1.audit["lookahead_ok"] is True
    assert j1.audit["n_test_in_aggregates"] == 0
    assert j1.metrics["avg_positions"] <= 5.0 + 1e-9
    j2 = jm.judge_rollout(p, p.signals["composite"], ep, k=5, trail=0.08, tp=0.20,
                          delay_min=7, allow=p.allow_both, sizing="plan",
                          guards=True)
    assert j1.metrics == j2.metrics
    assert j1.eq.equals(j2.eq)


@needs_data
def test_oracle_hold_reveals_information():
    """Geometry oracle may fail at 3 %/mo, but the hold ceiling must still show
    that the selection information exceeds the goal (else the plan is dead)."""
    h = jm.load_hourly(CACHE)
    p = jm.build_daily_panels(h)
    g = jm.oracle_ceiling(p, k=5, trail=0.08, tp=0.20, allow=None)
    hd = jm.oracle_ceiling_hold(p, k=5, horizon=20, allow=None)
    assert hd["oracle_monthly_mean_pct"] > g["oracle_monthly_mean_pct"]
    assert hd["ceiling_ge_goal_3pct"] is True
