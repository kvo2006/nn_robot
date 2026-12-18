"""G1 tests — hourly quality screens (PLAN-20261218p, pre-reg T-20261218-56).

Two tiers:
* pure synthetic hourly panel (always run): quality-label PIT/binary/tail-NA,
  forward-H return tail, OOF *determinism*, the label-horizon **embargo** (a
  leaky fit would use labels in the embargo buffer / predicted block -> scores
  would change when those labels are masked; they must not), OOF IC plumbing,
  per-slot rank transform (market scalars pass through), screen feature sets;
* frozen-cache parity (skipped when the G0 hourly caches are absent, e.g. CI
  without data): real-panel label prevalence at the pre-registered thresholds,
  OOF determinism on the real panel, one full judge book with the OOF score
  (finite metrics, audit bits, n_test == 0).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.signal import hg_portfolio_metrics as jm
from nn_robot.signal import hg_hourly_judge as hj
from nn_robot.signal import hg_hourly_screen as hsc

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".tmp/probe_hourly40.parquet"
ENTRY = ROOT / ".tmp/hg_hourly_entry_40.parquet"
HAVE_DATA = CACHE.is_file() and ENTRY.is_file()

needs_data = pytest.mark.skipif(not HAVE_DATA, reason="G1 hourly caches absent")

SESSION_HOURS = (10, 11, 12, 13, 14, 15, 16, 17, 18)      # main session, 9 bars/day


# ---------------------------------------------------------------------------
# synthetic data + deterministic pseudo-label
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


@pytest.fixture(scope="module")
def syn_panel():
    h = _syn_hourly()
    panel = hj.build_hourly_panels(h)
    assert pd.Timestamp(max(panel.slot_day)).date() <= jm.VAL_END
    daily_panels = jm.build_daily_panels(h)
    daily_feats = hsc.hourly_daily_features(daily_panels)
    feats = hsc.hourly_feature_dict(panel, daily_feats=daily_feats, market=True)
    cols = hsc.screen_feature_names("S_H0", feats)
    X = hsc.rank_features_long(hsc.feature_long(feats, cols, panel), panel)
    return panel, feats, cols, X


def _pseudo_label(panel: hj.HourlyPanel, H: int) -> np.ndarray:
    """Deterministic ~1/3-positive label with a NaN tail (no real signal needed)."""
    n, m = panel.n, panel.m
    q = np.zeros((n, m))
    for s in range(n):
        for j in range(m):
            q[s, j] = 1.0 if (s // 7 + j) % 3 else 0.0
    tail_rows = np.arange(n) >= n - H
    q[tail_rows, :] = np.nan
    return q


# ---------------------------------------------------------------------------
# synthetic invariants
# ---------------------------------------------------------------------------


def test_quality_labels_binary_pit_tail_na(syn_panel):
    panel, *_ = syn_panel
    for H in (8, 24):
        Q = hsc.hourly_quality_labels(panel, H)
        assert Q.shape == (panel.n, panel.m)
        assert np.isfinite(Q).sum() > 0.3 * Q.size
        assert set(np.unique(Q[np.isfinite(Q)])).issubset({0.0, 1.0})
        # last H own bars of every name have no realized label (NaN tail)
        for j in range(panel.m):
            own = np.flatnonzero(np.isfinite(panel.close[:, j]))
            if len(own) > H:
                assert np.all(np.isnan(Q[own[-H:], j]))
        base = float(np.nanmean(Q))
        assert 0.0 < base < 1.0


def test_quality_labels_threshold_fractional_freezable():
    # pre-reg thresholds are the frozen tuples (data-calibrated design, base ~18 %)
    assert hsc.QUALITY_TH[8] == (0.01, -0.015)
    assert hsc.QUALITY_TH[24] == (0.02, -0.030)


def test_fwd_hourly_returns_tail(syn_panel):
    panel, *_ = syn_panel
    H = 8
    F = hsc.fwd_hourly_returns(panel, H)
    j = 0
    own = np.flatnonzero(np.isfinite(panel.close[:, j]))
    k, k2 = own[0], own[H]
    assert F[k, j] == pytest.approx(panel.close[k2, j] / panel.close[k, j] - 1.0)
    assert np.isnan(F[own[-H + 1:], j]).all()


def test_oos_scores_deterministic(syn_panel):
    panel, _, _, X = syn_panel
    Q = _pseudo_label(panel, H=8)
    r1 = hsc.oos_scores_hourly(panel, X, Q, screen="S_H0", model="gbdt_rank",
                               H=8, n_blocks=2, warmup_days=20, seed=7)
    r2 = hsc.oos_scores_hourly(panel, X, Q, screen="S_H0", model="gbdt_rank",
                               H=8, n_blocks=2, warmup_days=20, seed=7)
    assert r1.n_fits == r2.n_fits == 2
    assert np.array_equal(np.nan_to_num(r1.score.to_numpy()),
                          np.nan_to_num(r2.score.to_numpy()))
    assert r1.feature_importance == r2.feature_importance


def test_oos_embargo_no_lookahead(syn_panel):
    """Masking the embargo buffer + predicted block must not change any score.

    Expanding OOF predicts block ``b`` from rows whose label horizon ends before
    ``b0`` (``s + H < b0``).  Labels in ``[mid - H, n)`` (embargo buffer of the
    second block + its whole predicted window) are therefore invisible to the
    fits; a leaky fit would shift the scores when we mask them.
    """
    panel, _, _, X = syn_panel
    H = 8
    Q = _pseudo_label(panel, H=H)
    r1 = hsc.oos_scores_hourly(panel, X, Q, screen="S_H0", model="ridge_rank",
                               H=H, n_blocks=2, warmup_days=20, seed=11)
    warm_pos = int(np.searchsorted(panel.day_idx, 20, side="left"))
    mid = int(np.linspace(warm_pos, panel.n, 3)[1])
    Q2 = Q.copy()
    Q2[max(0, mid - H):] = np.nan          # embargo buffer + entire predicted tail
    r2 = hsc.oos_scores_hourly(panel, X, Q2, screen="S_H0", model="ridge_rank",
                               H=H, n_blocks=2, warmup_days=20, seed=11)
    a1, a2 = r1.score.to_numpy(float), r2.score.to_numpy(float)
    both = np.isfinite(a1) & np.isfinite(a2)
    assert both.sum() > 0
    assert np.nanmax(np.abs(a1[both] - a2[both])) == 0.0
    assert np.array_equal(np.isnan(a1), np.isnan(a2))


def test_oof_ic_plumbing(syn_panel):
    h = _syn_hourly(n_names=24)
    panel = hj.build_hourly_panels(h)
    feats = hsc.hourly_feature_dict(panel, daily_feats=None, market=True)
    cols = hsc.screen_feature_names("S_H0", feats)
    X = hsc.rank_features_long(hsc.feature_long(feats, cols, panel), panel)
    Q = _pseudo_label(panel, H=8)
    r = hsc.oos_scores_hourly(panel, X, Q, screen="S_H0", model="ridge_rank",
                              H=8, n_blocks=2, warmup_days=20, seed=5)
    ic = hsc.oof_ic(panel, r.score, H=8, min_names=10)
    assert ic["horizon_h"] == 8
    assert ic["n_slots"] > 0
    assert ic["n_eff"] == pytest.approx(ic["n_slots"] / 8.0, rel=0.5)
    assert ic["ic_bar"] == hsc.IC_BAR
    assert ic["mean_ic"] is not None


def test_rank_features_long_passthrough(syn_panel):
    panel, feats, _, _ = syn_panel
    cols_all = hsc.screen_feature_names("S_ALL", feats)
    Xall = hsc.rank_features_long(hsc.feature_long(feats, cols_all, panel), panel)
    # market scalars are constant per slot -> pass through unchanged
    for nm in ("mkt_ret1", "mkt_breadth"):
        raw = feats[nm].ravel().copy()
        raw[np.isnan(raw)] = -9.0
        ranked = Xall[nm].to_numpy(float).copy()
        ranked[np.isnan(ranked)] = -9.0
        assert np.allclose(raw, ranked, atol=1e-12)
    # per-name features are cross-sectionally ranked in [0, 1] within each slot
    arr = Xall["ret1"].to_numpy(float).reshape(panel.n, panel.m)
    for s in range(0, panel.n, 37):
        row = arr[s]
        fin = row[np.isfinite(row)]
        if len(fin) > 1:
            assert fin.min() >= 0.0 and fin.max() <= 1.0


def test_screen_feature_sets(syn_panel):
    feats = syn_panel[1]
    s0 = set(hsc.screen_feature_names("S_H0", feats))
    s1 = set(hsc.screen_feature_names("S_H1", feats))
    s2 = set(hsc.screen_feature_names("S_H2", feats))
    sm = set(hsc.screen_feature_names("S_M", feats))
    sa = set(hsc.screen_feature_names("S_ALL", feats))
    assert s0 <= sa
    assert s2 <= sa and sm <= sa
    assert s1 - s0 and all(nm.startswith("d_") for nm in (s1 - s0))
    assert sm - s0 and all(nm.startswith("mkt_") for nm in (sm - s0))
    assert "overnight" in s2 and "asym8" in s2


def test_feature_dict_covers_all_screens(syn_panel):
    panel, feats, _, _ = syn_panel
    for scn in hsc.SCREENS:
        cols = hsc.screen_feature_names(scn, feats)
        assert cols, f"screen {scn} selected no features"
        X = hsc.feature_long(feats, cols, panel)
        assert X.shape[0] == panel.n * panel.m


def test_hourly_daily_features_keys():
    h = _syn_hourly(n_days=130, n_names=6)
    daily = jm.build_daily_panels(h)
    d = hsc.hourly_daily_features(daily)
    for nm in ("mom20", "sharpe20", "lowvol", "composite", "dd20",
               "ma_ratio20", "ma_ratio50", "ma_ratio100"):
        assert nm in d


# ---------------------------------------------------------------------------
# real-panel parity (skipped without the cached 40-name hourly data)
# ---------------------------------------------------------------------------


@needs_data
def test_real_quality_label_prevalence_sane():
    h = jm.load_hourly(CACHE)
    panel = hj.build_hourly_panels(h)
    for H, (rm, dm) in hsc.QUALITY_TH.items():
        Q = hsc.hourly_quality_labels(panel, H)
        fin = np.isfinite(Q)
        assert fin.sum() > 0.5 * Q.size
        base = float(np.nanmean(Q))
        assert 0.05 <= base <= 0.40, f"H{H} base rate {base} outside design band"
        # base rate should be close to the pre-registered data probe (~18 %)
        assert base == pytest.approx(0.18, abs=0.08)


@needs_data
def test_real_oos_deterministic_and_book_audit():
    h = jm.load_hourly(CACHE)
    ent = pd.read_parquet(ENTRY)
    panel = hj.build_hourly_panels(h)
    feats = hsc.hourly_feature_dict(panel, daily_feats=None, market=True)
    cols = hsc.screen_feature_names("S_H0", feats)
    X = hsc.rank_features_long(hsc.feature_long(feats, cols, panel), panel)
    Q = hsc.hourly_quality_labels(panel, 8)
    r1 = hsc.oos_scores_hourly(panel, X, Q, screen="S_H0", model="ridge_rank",
                               H=8, n_blocks=2, warmup_days=250, seed=42)
    r2 = hsc.oos_scores_hourly(panel, X, Q, screen="S_H0", model="ridge_rank",
                               H=8, n_blocks=2, warmup_days=250, seed=42)
    assert r1.n_fits == r2.n_fits >= 1
    assert np.array_equal(np.nan_to_num(r1.score.to_numpy()),
                          np.nan_to_num(r2.score.to_numpy()))
    book = hj.judge_rollout_hourly(panel, r1.score, ent, k=5, trail=0.08, tp=0.20,
                                   delay_min=7, allow=None, sizing="plan",
                                   guards=True)
    assert np.isfinite(book.metrics["monthly_mean_pct"])
    assert np.isfinite(book.metrics["max_drawdown_pct"])
    assert book.audit["lookahead_ok"] is True
    assert book.audit["n_test_in_aggregates"] == 0
    assert book.n_entered >= 0
    assert book.latency["missed_share"] <= 0.01
