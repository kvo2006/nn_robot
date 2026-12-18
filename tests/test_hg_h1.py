"""H1 quality-screen tests (PLAN-20261217n, pre-reg T-20261217-51).

Tiers:
* synthetic Panels + entry table (always run): quality-label math, feature PIT
  (no lookahead), expanding-window OOF (starts only after warm-up; recovers a
  genuine causal signal; deterministic), paired month-block bootstrap, BH-FDR,
  per-day score shuffle, judge ``exit_mode='hold'``.
* frozen-cache parity (skipped when ``.tmp/`` caches absent): quality_labels vs
  the canonical ``quality_and_ic`` base rate; H1 base book == H0 plan+guards 7'.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.signal import hg_portfolio_metrics as jm
from nn_robot.signal import hg_screen as hs

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".tmp/probe_hourly40.parquet"
ENTRY = ROOT / ".tmp/hg_entry_prices_40.parquet"
HAVE_DATA = CACHE.is_file() and ENTRY.is_file()

needs_data = pytest.mark.skipif(not HAVE_DATA, reason="frozen H1/H0 caches absent")

MEAN_TOL = 0.005     # %/мес
DD_TOL = 0.05        # %


# ---------------------------------------------------------------------------
# synthetic fixtures
# ---------------------------------------------------------------------------


def _syn_hourly_trend(n_days: int = 500, n_names: int = 8, seed: int = 3,
                      mu: float = 1.5) -> pd.DataFrame:
    """4 persistent "winners" (rising, low-vol) + 4 "losers" (falling).

    ``mu`` is the total 20-day drift target direction over the full window — with
    ``mu=1.5`` a winner gains ~6 %/20 trading days (above the q5_8 >= 5 % label
    threshold) while a loser loses ~6 %/20d, so the realized quality label is
    strongly separable and OOF screens can recover a genuine causal signal.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    secids = [f"S{i}" for i in range(n_names)]
    rows = []
    for j, sid in enumerate(secids):
        win = j < n_names // 2
        drift = mu / n_days if win else -mu / n_days
        px = 100.0
        for d in dates:
            px = px * (1 + drift + rng.normal(0, 0.0008 if win else 0.0025))
            rows.append((sid, d, round(px * 0.997, 4), round(px * 1.003, 4),
                         round(px * 0.994, 4), round(px, 4),
                         round(px * 1000.0, 1), 2.26))
    return pd.DataFrame(rows, columns=["secid", "day", "open", "high", "low",
                                       "close", "value", "h_bp"])


def _syn_entry(panels: jm.Panels, delays: tuple[int, ...] = (7, 15, 60)) -> pd.DataFrame:
    close = panels.close
    rows = []
    for sid in close.columns:
        vals = close[sid].to_numpy(float)
        for i, d in enumerate(close.index):
            prev = float(vals[i - 1]) if i > 0 else float(vals[i])
            for delay in delays:
                rows.append((sid, d, delay, prev, 600 + delay, True))
    return pd.DataFrame(rows, columns=["secid", "day", "delay_min", "entry_open",
                                       "entry_begin_min", "has"])


@pytest.fixture(scope="module")
def trend():
    h = _syn_hourly_trend()
    panels = jm.build_daily_panels(h)
    return panels, _syn_entry(panels)


# ---------------------------------------------------------------------------
# quality labels
# ---------------------------------------------------------------------------


def test_quality_labels_shape_and_range(trend):
    panels, _ = trend
    Q = hs.quality_labels(panels)
    assert list(Q.index) == list(panels.idx)
    assert list(Q.columns) == list(panels.close.columns)
    vals = Q.to_numpy(float)
    assert set(np.unique(vals[np.isfinite(vals)])) <= {0.0, 1.0}
    # warm-up / last-horizon NaN
    assert np.isnan(vals[-1]).all()
    # winners realize positive quality far more often than losers
    win = np.nanmean(vals[:, :4])
    lose = np.nanmean(vals[:, 4:])
    assert win > lose + 0.3


def test_quality_labels_matches_quality_and_ic(panels_real):
    qic = jm.quality_and_ic(panels_real)
    q5 = (panels_real.close.to_numpy(float),
          panels_real.lo.to_numpy(float))
    Q = hs.quality_labels(panels_real)
    # own-universe (finite cells in the report window) vs canonical all-cell rate
    Qv = Q.to_numpy(float)
    base_own = float(np.nanmean(Qv[60:-20]))
    assert abs(base_own - qic["quality_label"]["base_quality_ret5_dd8"]) < 0.05
    assert 0.20 < base_own < 0.32
    # strong label similarly in range
    Qs = hs.quality_labels(panels_real, ret_min=0.10, dd_min=-0.10)
    strong = float(np.nanmean(Qs.to_numpy(float)[60:-20]))
    assert 0.08 < strong < 0.18


# ---------------------------------------------------------------------------
# features: PIT / no lookahead
# ---------------------------------------------------------------------------


def test_features_no_forward_close_leak(trend):
    panels, _ = trend
    X1 = hs.feature_long(hs.build_feature_dict(panels, use_ranks=False))
    # perturb only the LAST day's close — no earlier feature row may change
    mod = panels.close.copy()
    mod.iloc[-1] = mod.iloc[-1] * 1.5
    p2 = jm.build_daily_panels(jm.load_hourly_from_frame(mod, panels)) \
        if hasattr(jm, "load_hourly_from_frame") else None
    if p2 is None:
        # rebuild panels from a perturbed hourly frame
        h = _syn_hourly_trend()
        h = h.copy()
        last_day = h["day"].max()
        h.loc[h["day"] == last_day, "close"] = h.loc[h["day"] == last_day, "close"] * 1.5
        p2 = jm.build_daily_panels(h)
    X2 = hs.feature_long(hs.build_feature_dict(p2, use_ranks=False))
    before = X1.index.get_level_values(0) < p2.idx[-1]
    before2 = X2.index.get_level_values(0) < p2.idx[-1]
    np.testing.assert_allclose(
        X1.to_numpy(float)[before], X2.to_numpy(float)[before2], equal_nan=True)


# ---------------------------------------------------------------------------
# OOF screens
# ---------------------------------------------------------------------------


def test_oos_starts_after_warmup_and_deterministic(trend):
    panels, _ = trend
    Q = hs.quality_labels(panels)
    Xr = hs.feature_long(hs.build_feature_dict(panels, use_ranks=False))
    r1 = hs.oos_scores(panels, Xr, Q, model="ridge_raw", n_blocks=4)
    r2 = hs.oos_scores(panels, Xr, Q, model="ridge_raw", n_blocks=4)
    S1, S2 = r1.score.to_numpy(float), r2.score.to_numpy(float)
    np.testing.assert_array_equal(np.isnan(S1), np.isnan(S2))
    np.testing.assert_allclose(S1, S2, rtol=0, atol=0)
    first = np.flatnonzero(np.isfinite(S1).any(axis=1))
    assert first.min() >= hs.WARMUP_DAYS


def test_oos_recovers_causal_quality_signal(trend):
    panels, _ = trend
    Q = hs.quality_labels(panels)
    Xr = hs.feature_long(hs.build_feature_dict(panels, use_ranks=False))
    r = hs.oos_scores(panels, Xr, Q, model="ridge_rank", n_blocks=4)
    rep = hs.screen_quality_report(panels, r, qlabel=Q, k=5)
    assert rep["base_rate"] < 0.6
    assert rep["precision_at_k"] > rep["base_rate"] + 0.15


# ---------------------------------------------------------------------------
# paired bootstrap + FDR + placebo
# ---------------------------------------------------------------------------


def test_paired_bootstrap_identical_series():
    idx = pd.bdate_range("2023-01-02", periods=90)
    eq = 1.0 + np.sin(np.linspace(0, 6, len(idx))) * 0.001
    r = hs.paired_bootstrap(eq, eq, idx, b=500, seed=11)
    assert abs(r["d_mean_pct_month"]) < 0.02
    assert r["p_mean"] > 0.05


def test_paired_bootstrap_detects_mean_lift():
    idx = pd.bdate_range("2023-01-02", periods=90)
    lhs = 1.0 + np.linspace(0, 0.05, len(idx))
    rhs = np.ones(len(idx))
    r = hs.paired_bootstrap(lhs, rhs, idx, b=500, seed=11)
    assert r["d_mean_pct_month"] > 0.5
    assert r["d_mean_ci_lb"] > 0.0
    assert r["p_mean"] < 0.05   # one-sided p (fraction of resamples with d_mean<=0)


def test_paired_bootstrap_maxdd_tail_direction():
    """p_maxdd = P(ΔmaxDD<=0) — the tail AGAINST the improvement hypothesis (d>0,
    i.e. a *shallower* drawdown). A deep-dip lhs over a steady rhs gives a
    negative d_maxdd and p_maxdd near 1 (not near 0)."""
    idx = pd.bdate_range("2023-01-02", periods=120)
    lhs = np.concatenate([np.full(35, 1.0), np.linspace(1.0, 0.85, 30),
                          np.linspace(0.85, 1.0, 55)])
    rhs = np.linspace(1.0, 1.06, 120)
    r = hs.paired_bootstrap(lhs, rhs, idx, b=500, seed=5)
    assert r["d_maxdd_pp"] < 0.0
    assert r["p_maxdd"] > 0.9
    r = hs.paired_bootstrap(lhs, lhs, idx, b=500, seed=5)
    # identical paths -> every resampled difference is exactly 0.0 -> P(Δ<=0)=1.0
    # (zero delta is not an improvement, so it counts against the d>0 hypothesis)
    assert r["p_maxdd"] == 1.0


def test_bh_fdr_known_case():
    res = hs.bh_fdr({"a": 0.001, "b": 0.02, "c": 0.05, "d": 0.30}, q=0.10)
    assert res["n_tests"] == 4
    assert res["tests"]["a"]["significant"]
    assert res["tests"]["b"]["significant"]
    assert res["tests"]["c"]["significant"]
    assert not res["tests"]["d"]["significant"]


def test_shuffle_placebo_preserves_nan_and_changes_order(trend):
    panels, _ = trend
    Q = hs.quality_labels(panels)
    Xk = hs.feature_long(hs.build_feature_dict(panels, use_ranks=True))
    r = hs.oos_scores(panels, Xk, Q, model="gbdt_rank", n_blocks=4)
    P = hs.shuffle_placebo(r.score)
    assert np.array_equal(np.isnan(P.to_numpy(float)), np.isnan(r.score.to_numpy(float)))
    rows = r.score.index[:3]
    for d in rows:
        a = r.score.loc[d].dropna().to_numpy(float)
        bb = P.loc[d].dropna().to_numpy(float)
        # same multiset, different order generally
        np.testing.assert_allclose(np.sort(a), np.sort(bb))
    S = r.score.to_numpy(float)
    Pn = P.to_numpy(float)
    assert not np.array_equal(S, Pn)


# ---------------------------------------------------------------------------
# judge exit_mode='hold' (H1 exit-geometry ablation path)
# ---------------------------------------------------------------------------


def test_judge_hold_mode_runs_and_exits_at_horizon(trend):
    panels, ep = trend
    comp = panels.signals["composite"]
    r_stop = jm.judge_rollout(panels, comp, ep, k=2, trail=0.08, tp=0.20,
                              delay_min=7, allow=panels.allow_both,
                              sizing="plan", guards=True, exit_mode="stop")
    r_hold = jm.judge_rollout(panels, comp, ep, k=2, trail=0.08, tp=0.20,
                              delay_min=7, allow=panels.allow_both,
                              sizing="plan", guards=True,
                              exit_mode="hold", hold_horizon_days=20)
    # hold exits are labeled 'hold' and held >= horizon days (minus daily-cash guard
    # liquidations which use 'dstop'); trades tuple = (r, days, reason)
    holds = [(d, rs) for (_, d, rs) in r_hold.trades if rs == "hold"]
    assert len(holds) > 0
    assert all(d >= 19 for (d, _) in holds)
    # default path: 'stop' kwarg == without kwarg (byte-identical behavior)
    r_default = jm.judge_rollout(panels, comp, ep, k=2, trail=0.08, tp=0.20,
                                 delay_min=7, allow=panels.allow_both,
                                 sizing="plan", guards=True)
    assert r_default.metrics == r_stop.metrics


# ---------------------------------------------------------------------------
# frozen-cache parity
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def panels_real():
    return jm.build_daily_panels(jm.load_hourly(CACHE))


@needs_data
def test_h1_base_book_reproduces_h0(panels_real):
    ep = pd.read_parquet(ENTRY)
    comp = panels_real.signals["composite"]
    r = jm.judge_rollout(panels_real, comp, ep, k=5, trail=0.08, tp=0.20,
                         delay_min=7, allow=panels_real.allow_both,
                         sizing="plan", guards=True)
    assert abs(r.metrics["monthly_mean_pct"] - 0.584) <= MEAN_TOL
    assert abs(r.metrics["max_drawdown_pct"] - (-6.36)) <= DD_TOL
    assert r.audit["n_test_in_aggregates"] == 0
    assert r.audit["lookahead_ok"] is True
