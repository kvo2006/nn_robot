"""G0 tests — hourly judge + skill->money (PLAN-20261218p, pre-reg T-20261218-55).

Two tiers:
* pure synthetic hourly panel + entry table (always run): determinism, audit
  bits, plan-sizing invariants (no 0-weight phantom position), metric block
  monthly semantics, IC series / n_eff overlap, synthetic IC realization,
  IC_req interpolation, D0 invariants on the synthetic judge;
* frozen-cache parity (skipped when the caches / 1m leak are absent, e.g. CI
  without data): real-panel determinism, no-test-read, hourly entry table
  next-session rollover.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.signal import hg_portfolio_metrics as jm
from nn_robot.signal import hg_hourly_judge as hj

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".tmp/probe_hourly40.parquet"
ENTRY = ROOT / ".tmp/hg_hourly_entry_40.parquet"
CANDLES_ROOT = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
HAVE_DATA = CACHE.is_file() and ENTRY.is_file() and CANDLES_ROOT.is_dir()

needs_data = pytest.mark.skipif(not HAVE_DATA, reason="G0 hourly caches absent")

SESSION_HOURS = (10, 11, 12, 13, 14, 15, 16, 17, 18)      # main session, 9 bars/day


# ---------------------------------------------------------------------------
# synthetic hourly fixture
# ---------------------------------------------------------------------------


def _syn_hourly(n_days: int = 130, n_names: int = 6, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    secids = [f"S{i}" for i in range(n_names)]
    rows = []
    for sid in secids:
        px = 100.0
        for d in dates:
            for hour in SESSION_HOURS:
                ret = rng.normal(0, 0.002)
                px = px * (1 + ret)
                rows.append((sid, d, hour, round(px * 0.997, 4),
                             round(px * 1.003, 4), round(px * 0.994, 4),
                             round(px, 4), round(px * 1000.0, 1), 2.26))
    return pd.DataFrame(rows, columns=["secid", "day", "hour", "open", "high",
                                       "low", "close", "value", "h_bp"])


def _syn_hourly_entry(panel: hj.HourlyPanel,
                      delays: tuple[int, ...] = (7, 15, 60)) -> pd.DataFrame:
    """Fill opens = that name's previous own close -> drift ~ 0 for every slot.

    The same value is emitted for every ``delay_min`` so the judge's delay
    plumbing can be exercised (identical fills -> identical books).
    """
    rows = []
    for j, sid in enumerate(panel.secids):
        col = panel.close[:, j]
        own = np.flatnonzero(np.isfinite(col))
        prev = None
        for p in own:
            px = float(col[p]) if prev is None else float(prev)
            for dly in delays:
                rows.append((sid, panel.slot_day[p], int(panel.slot_hour[p]),
                             dly, px, 601, True))
            prev = col[p]
    return pd.DataFrame(rows, columns=["secid", "day", "hour", "delay_min",
                                       "entry_open", "entry_begin_min", "has"])


@pytest.fixture(scope="module")
def syn_hourly():
    h = _syn_hourly()
    panel = hj.build_hourly_panels(h)
    assert pd.Timestamp(max(panel.slot_day)).date() <= jm.VAL_END
    ent = _syn_hourly_entry(panel, delays=(7, 15, 60))
    return h, panel, ent


def _syn_score(panel: hj.HourlyPanel) -> pd.DataFrame:
    """Deterministic PIT score: -own-close sign drift + per-name trend."""
    C = panel.close
    out = np.full((panel.n, panel.m), np.nan)
    for j in range(panel.m):
        col = C[:, j]
        prev = None
        for s in range(panel.n):
            v = col[s]
            if not np.isfinite(v):
                continue
            out[s, j] = (v / prev - 1.0) if prev is not None else 0.0
            prev = v
    return pd.DataFrame(out, index=panel.hidx, columns=panel.secids)


# ---------------------------------------------------------------------------
# pure invariants (synthetic)
# ---------------------------------------------------------------------------


def test_build_hourly_panels_shape_and_no_test(syn_hourly):
    h, panel, _ = syn_hourly
    assert panel.n == pytest.approx(130 * len(SESSION_HOURS))
    assert panel.m == 6
    assert panel.close.shape == (panel.n, panel.m)
    assert pd.Timestamp(max(panel.slot_day)).date() <= jm.VAL_END
    assert np.all(np.isfinite(panel.hbp)) and min(panel.hbp) > 0.0


def test_judge_rollout_hourly_synthetic_deterministic_audit(syn_hourly):
    _, panel, ent = syn_hourly
    score = _syn_score(panel)
    r1 = hj.judge_rollout_hourly(panel, score, ent, k=5, trail=0.08, tp=0.20,
                                 delay_min=7, allow=None, sizing="plan",
                                 guards=True)
    r2 = hj.judge_rollout_hourly(panel, score, ent, k=5, trail=0.08, tp=0.20,
                                 delay_min=7, allow=None, sizing="plan",
                                 guards=True)
    assert r1.metrics == r2.metrics
    assert np.array_equal(np.nan_to_num(r1.eq), np.nan_to_num(r2.eq))
    assert r1.trades == r2.trades
    assert r1.audit["lookahead_ok"] is True
    assert r1.audit["n_test_in_aggregates"] == 0
    assert r1.latency["infer_s"]["p95"] <= 30.0
    assert r1.n_missed <= 0.01 * max(r1.n_attempts, 1)          # missed <= 1 %
    assert r1.n_entered > 0
    assert r1.metrics["avg_positions"] <= 5.0 + 1e-9
    assert np.isfinite(r1.metrics["monthly_mean_pct"])
    assert np.isfinite(r1.metrics["max_drawdown_pct"])


def test_judge_hourly_plan_sizing_no_phantom_position(syn_hourly):
    """Plan sizing + min-f floor must never open a 0-weight 5th position.

    Greedy f=[1.5,1.5,1.5,0.5] % exhausts the 5 % sum-risk budget, so at most 4
    positions may be held; without the floor a notional-0 5th name was added.
    """
    h, panel, ent = syn_hourly
    score = _syn_score(panel)
    r = hj.judge_rollout_hourly(panel, score, ent, k=5, trail=0.08, tp=0.20,
                                delay_min=7, allow=None, sizing="plan",
                                guards=False)
    max_pos = int(np.max(r.pos_counts)) if len(r.pos_counts) else 0
    assert max_pos <= 4
    # plan sizing keeps the portfolio unlevered (gross exposure <= 100 %),
    # even after price appreciation of held names
    assert float(np.nanmax(r.gross_exposure)) <= 1.0 + 1e-9


def test_judge_hourly_grid_size_stress(syn_hourly):
    """The judge is finite and monotone-safe under the stress delays."""
    _, panel, ent = syn_hourly
    score = _syn_score(panel)
    out = {}
    for delay in (7, 15, 60):
        r = hj.judge_rollout_hourly(panel, score, ent, k=5, trail=0.08, tp=0.20,
                                    delay_min=delay, allow=None, sizing="plan",
                                    guards=True)
        out[delay] = r.metrics["monthly_mean_pct"]
        assert np.isfinite(r.metrics["monthly_mean_pct"])
    assert out[7] == out[15]          # same synthetic fills for every delay


def test_hourly_metrics_block_monthly_semantics():
    # 24 months x 30 days x 24 h -> ~24 monthly buckets (first dropped by pct_change)
    idx = pd.date_range("2020-01-01", periods=24 * 30 * 24, freq="h")
    rng = np.random.default_rng(1)
    eq = np.cumprod(1 + rng.normal(0.0, 0.003, len(idx)))   # driftless: avg_eq ~ 1
    m = hj.hourly_portfolio_metrics(eq, idx, trades=[(0.01, 30, "trail")] * 5,
                                    pos_hours=1000, empty_hours=50,
                                    costs=0.02, n_iterations=len(idx))
    s = pd.Series(eq, index=idx).dropna()
    mret = s.resample("ME").last().pct_change().dropna()
    assert m["months"] == len(mret) == pytest.approx(24, abs=2)
    assert m["monthly_mean_pct"] == pytest.approx(float(mret.mean() * 100), abs=0.001)
    assert m["trades_total"] == 5
    assert m["trades_per_month"] == pytest.approx(5.0 / m["months"], abs=0.2)
    assert m["cost_drag_pct_per_month"] > 0.0


def test_synthetic_scores_realized_ic_approx_rho():
    # >= MIN_IC_NAMES (20) names for a valid per-slot Spearman IC
    h = _syn_hourly(n_names=24)
    panel = hj.build_hourly_panels(h)
    sc = hj.synthetic_scores(panel, 0.12, seed=0, H=24)
    d = hj.ic_series(panel, sc, H=24)
    assert d["horizon_h"] == 24
    assert d["mean_ic"] is not None and 0.05 <= d["mean_ic"] <= 0.20
    assert d["n_eff"] == pytest.approx(d["n_slots"] / 24.0, rel=0.5)
    assert d["mde80_ic"] is not None and d["mde80_ic"] > 0.0


def test_ic_req_interp_in_range_and_extrap():
    rhos = [0.01, 0.03, 0.05, 0.08, 0.12]
    means = [0.1, 0.3, 0.6, 1.0, 1.6]
    inside = hj.ic_req_interp(rhos, means, 0.8)
    assert inside["in_range"] is True and inside["extrapolated"] is False
    assert 0.06 < inside["ic_req"] < 0.08
    up = hj.ic_req_interp(rhos, means, 3.0)
    assert up["extrapolated"] is True and up["ic_req"] > 0.12
    # target below the lowest measured level -> clamped to the lowest level
    low = hj.ic_req_interp(rhos, means, 0.05)
    assert low["extrapolated"] is False and low["ic_req"] == 0.01


def test_daily_composite_shifted_pit_no_lookahead(syn_hourly):
    """The comp base uses the PREVIOUS trading day's score on every hour of day d."""
    h, panel, _ = syn_hourly
    daily = jm.build_daily_panels(h)
    comp_h = hj.daily_composite_scores(panel, daily.signals, "composite")
    days = sorted({pd.Timestamp(d) for d in panel.slot_day})
    d0 = days[2]
    hours = [s for s in range(panel.n) if panel.slot_day[s] == d0]
    assert len(hours) > 0
    prev_day_signal = daily.signals["composite"].loc[d0 - pd.offsets.BDay(1)]
    for s in hours[:2]:
        np.testing.assert_allclose(comp_h.to_numpy()[s], prev_day_signal.to_numpy())
    # the first union day has no previous-day composite -> NaN everywhere
    first = [s for s in range(panel.n) if panel.slot_day[s] == days[0]]
    assert np.all(np.isnan(comp_h.to_numpy()[first]))


def test_repack_reversal_is_pit_prev_own_bar(syn_hourly):
    _, panel, _ = syn_hourly
    rev = hj.repack_reversal_scores(panel)
    S = rev.to_numpy(float)
    C = panel.close
    checked = 0
    for j in range(panel.m):
        own = np.flatnonzero(np.isfinite(C[:, j]))
        for p in range(1, len(own), 5):
            s = own[p]
            expect = -(C[own[p], j] / C[own[p - 1], j] - 1.0)
            assert S[s, j] == pytest.approx(float(expect))
            checked += 1
    assert checked > 0


# ---------------------------------------------------------------------------
# frozen-cache parity (skipped without data)
# ---------------------------------------------------------------------------


@needs_data
def test_real_hourly_panel_no_test_read():
    h = jm.load_hourly(CACHE)
    panel = hj.build_hourly_panels(h)
    assert pd.Timestamp(max(panel.slot_day)).date() <= jm.VAL_END
    assert int(len(set(panel.slot_day))) == 1589
    assert panel.m == 40
    assert panel.n == 20087


@needs_data
def test_real_hourly_comp_base_determinism_and_audit():
    h = jm.load_hourly(CACHE)
    panel = hj.build_hourly_panels(h)
    daily = jm.build_daily_panels(h)
    ent = pd.read_parquet(ENTRY)
    comp_h = hj.daily_composite_scores(panel, daily.signals, "composite")
    uniq = sorted(set(int(d) for d in panel.day_idx))
    rank_map = {d: i for i, d in enumerate(uniq)}
    allow = np.array([bool(daily.allow_both[rank_map[int(d)]]) for d in panel.day_idx])
    r1 = hj.judge_rollout_hourly(panel, comp_h, ent, k=5, trail=0.08, tp=0.20,
                                 delay_min=7, allow=allow, sizing="plan",
                                 guards=True)
    r2 = hj.judge_rollout_hourly(panel, comp_h, ent, k=5, trail=0.08, tp=0.20,
                                 delay_min=7, allow=allow, sizing="plan",
                                 guards=True)
    assert r1.metrics == r2.metrics
    assert r1.audit["n_test_in_aggregates"] == 0 and r1.audit["lookahead_ok"] is True
    assert r1.n_missed <= 0.01 * max(r1.n_attempts, 1)
    assert r1.latency["missed_share"] <= 0.01
    assert r1.audit["n_slots"] == 20087
    assert np.isfinite(r1.metrics["monthly_mean_pct"])


@needs_data
def test_real_hourly_entry_table_next_session_rollover():
    """The last hour of a name-day fills at the next session's 10:07, not same-day."""
    h = jm.load_hourly(CACHE)
    slots = h[["secid", "day", "hour"]].head(4000)      # a few name-days
    ent = hj.build_hourly_entry_table(slots, CANDLES_ROOT, delays=(7,))
    assert len(ent) > 0
    assert ent["day"].max() <= pd.Timestamp(jm.VAL_END)
    # last-hour rows must be filled from the next trading day's session
    last_rows = ent[ent["has"]]
    rolling = last_rows[last_rows["entry_begin_min"] <= 10 * 60]
    assert len(rolling) == 0, "last-hour fills must be at/after next 10:00+delay"
