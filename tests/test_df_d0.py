"""D0 tests — data/pose diagnostics (PLAN-20261219s, pre-reg T-20261219-61).

Tier 1 (pure synthetic, always run): sector-map integrity, own-bar return
helpers, variance-decomposition structure + overnight-share bounds, the B1 power
math, the hold-oracle on a tiny panel, the candidate-zone rule, and sensitivity/
mean-IC sanity on a synthetic panel.

Tier 2 (frozen-cache parity, skipped without the G0 hourly caches, e.g. CI
without data): the D1/D2 pedagogical contrast on the real 40u panel,
variance decomposition 40u, hold-oracle + event-study structure/PIT, and D0
determinism (the canon == RERUN basis).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.data import hg_d0_stats as d0
from nn_robot.signal import hg_portfolio_metrics as jm
from nn_robot.signal import hg_hourly_judge as hj

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".tmp/probe_hourly40.parquet"
ENTRY = ROOT / ".tmp/hg_hourly_entry_40.parquet"
HAVE_DATA = all(p.is_file() for p in (CACHE, ENTRY))
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="D0 hourly caches absent")

SESSION_HOURS = (10, 11, 12, 13, 14, 15, 16, 17, 18)


def _syn_hourly(n_days: int = 20, n_names: int = 4, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    # default names all map to the SAME sector group (Финансы) so the synthetic
    # variance decomposition leaves a positive name/time/idio residual
    base_secids = ["SBER", "VTBR", "MOEX", "CBOM", "GAZP", "LKOH", "GMKN", "MTSS",
                   "FEES", "MTSS", "RTKM", "SMLT", "VKCO", "AFLT", "OZON", "FLOT",
                   "SGZH", "MGNT", "AFKS", "ALRS", "CHMF", "NLMK", "PLZL", "PHOR",
                   "RASP"]
    secids = base_secids[:n_names]
    rows = []
    for sid in secids:
        px = 100.0
        for d in dates:
            for hour in SESSION_HOURS:
                px = px * (1 + rng.normal(0, 0.002))
                rows.append((sid, d, hour, round(px * 0.997, 4),
                             round(px * 1.003, 4), round(px * 0.994, 4),
                             round(px, 4), round(px * 1000.0, 1), 2.26))
    return pd.DataFrame(rows, columns=["secid", "day", "hour", "open", "high",
                                       "low", "close", "value", "h_bp"])


def _syn_panel(n_names: int = 4):
    h = _syn_hourly(n_names=n_names)
    return hj.build_hourly_panels(h)


def _topk_hit(panel, score: pd.DataFrame, H: int, k: int = 5) -> float:
    """Per-slot overlap of the score top-k with the true forward-H top-k."""
    S = score.to_numpy(float)
    fwd = d0.forward_own_returns(panel.close, H)
    hits, tot = 0, 0
    for s in range(panel.n):
        row = S[s]
        fin = np.flatnonzero(np.isfinite(row) & np.isfinite(fwd[s]))
        if len(fin) < k:
            continue
        top = set(fin[np.argsort(-row[fin], kind="stable")[:k]].tolist())
        truth = set(fin[np.argsort(-fwd[s][fin], kind="stable")[:k]].tolist())
        tot += k
        hits += len(top & truth)
    return hits / max(tot, 1)


# ---------------------------------------------------------------------------
# Tier 1 — pure synthetic
# ---------------------------------------------------------------------------


def test_sector_map_integrity():
    assert len(d0.SECTOR_MAP_40) == 40, "exactly the 40u"
    assert len(set(d0.SECTOR_MAP_40.values())) == len(d0.SECTOR_GROUPS)
    assert set(d0.SECTOR_MAP_40.values()) == set(d0.SECTOR_GROUPS)
    counts = {g: 0 for g in d0.SECTOR_GROUPS}
    for sid, g in d0.SECTOR_MAP_40.items():
        assert sid == sid.upper() and len(sid) <= 6
        counts[g] += 1
    assert sum(counts.values()) == 40
    assert all(c >= 3 for c in counts.values()), "no degenerate 1-name group"


def test_own_return_helpers():
    panel = _syn_panel()
    C = panel.close
    prev = d0.own_prev_close(C)
    # prev at each own bar = the previous own-bar close (index-out invariant)
    for j in range(panel.m):
        col = C[:, j]
        own = np.flatnonzero(np.isfinite(col))
        if len(own) < 2:
            continue
        assert np.allclose(prev[own[1:], j], col[own[:-1]])
        assert np.isnan(prev[own[0], j])
    # own return at bar p = C[p]/C[p-1] - 1; forward-1 at bar p = C[p+1]/C[p] - 1
    r = d0.own_hourly_returns(C)
    f1 = d0.forward_own_returns(C, 1)
    for j in range(panel.m):
        col = C[:, j]
        own = np.flatnonzero(np.isfinite(col))
        for p in range(1, len(own)):
            assert np.isclose(r[own[p], j], col[own[p]] / col[own[p - 1]] - 1)
        for p in range(len(own) - 1):
            assert np.isclose(f1[own[p], j], col[own[p + 1]] / col[own[p]] - 1)
    fm = d0.first_of_day_mask(panel)
    assert fm.shape == C.shape and fm.dtype == bool
    assert bool(fm[np.isfinite(C)].any())


def test_variance_decomposition_synthetic():
    panel = _syn_panel()
    v = d0.variance_decomposition(panel)
    keys = ["r2_market_pct", "r2_sector_after_market_pct", "r2_name_after_sector_pct",
            "r2_timeofday_after_name_pct", "r2_idiosyn_pct"]
    total = v["r2_market_pct"] + v["r2_sector_after_market_pct"] + \
        v["r2_name_after_sector_pct"] + v["r2_timeofday_after_name_pct"] + \
        v["r2_idiosyn_pct"]
    assert abs(total - 100.0) < 1.0, f"additive partition broken: {total}"
    for k in keys:
        assert -1.0 < v[k] < 101.0
    assert v["r2_idiosyn_pct"] > 0.0  # same-group names leave an idio residual
    ov = d0.overnight_share(panel)
    assert 0.0 <= ov["overnight_share"] <= 1.0
    assert ov["n_names"] == panel.m


def test_power_requirement_math():
    # goal/(fbar*nu) with fbar = gross*trail
    pw = d0.power_requirement(0.074, 9.86, 0.237, trail=0.08, goal_pct=3.0)
    fbar = round(0.237 * 0.08, 4)               # module reports fbar rounded to 4 dp
    assert abs(pw["fbar_engaged_risk"] - fbar) < 1e-6
    assert abs(pw["req_ev_R_per_trade"] - 0.03 / (fbar * 9.86)) < 2e-3
    assert abs(pw["req_ev_pct_nav_per_trade"] - 3.0 / 9.86) < 5e-3
    assert abs(pw["multiplier_over_base_ev"] -
               (0.03 / (fbar * 9.86)) / (0.00074 / (fbar * 9.86))) < 0.05
    pw0 = d0.power_requirement(0.0, 0.0, 0.237)
    assert pw0["req_ev_R_per_trade"] is None and pw0["req_ev_pct_nav_per_trade"] is None


def test_hourly_hold_oracle_synthetic():
    panel = _syn_panel()
    r1 = d0.hourly_hold_oracle(panel, 1, k=2, warmup_days=2)
    r8 = d0.hourly_hold_oracle(panel, 8, k=2, warmup_days=2)
    assert r1["n"] > 0 and r1["ev_bp_per_trade"] is not None
    assert r8["n"] > 0
    assert set(r1.keys()) >= {"H", "k", "cost_bp_rt", "n", "ev_bp_per_trade",
                              "hit_rate", "se_year_mean_bp", "sign_stable_share",
                              "per_year_ev_bp"}
    # determinism
    assert d0.hourly_hold_oracle(panel, 1, k=2, warmup_days=2) == r1
    # sign stability is a share in [0, 1]
    if r1["sign_stable_share"] is not None:
        assert 0.0 <= r1["sign_stable_share"] <= 1.0


def test_candidate_rule_unit():
    # fabricate bucket rows in the _aggregate schema
    def row(mean, n, stable, active=7):
        return {"bucket": "B", "n": n, "mean_bp": mean, "se_year_bp": 5.0,
                "share_pos": 0.5, "stable_years": stable, "active_years": active,
                "per_year_mean_bp": {}}
    # H1 rows: nothing passes;  H8 rows: one strong negative bucket passes
    h1 = {"buckets": [row(25.0, 600, 6),   # |mean| too small
                      row(35.0, 100, 6),   # n too small
                      row(35.0, 600, 3)]}  # stability too weak
    h8 = {"buckets": [row(-60.6, 15890, 7)]}
    assert d0._candidate(h1, "f", 1, 7) == []
    out8 = d0._candidate(h8, "f", 8, 7)
    assert len(out8) == 1 and out8[0]["H"] == 8 and out8[0]["mean_bp"] == -60.6
    # positive pass symmetric
    outp = d0._candidate({"buckets": [row(35.0, 600, 6)]}, "f", 8, 7)
    assert len(outp) == 1 and outp[0]["mean_bp"] == 35.0


def test_mean_ic_and_sensitivity_synthetic():
    panel = _syn_panel(n_names=25)   # mean_ic_score needs >= 20 finite pairs/slot
    H = 8
    fwd = d0.forward_own_returns(panel.close, H)
    # perfect-rank score (u) -> IC > 0.9
    rng = np.random.default_rng(7)
    out = np.full((panel.n, panel.m), np.nan)
    for s in range(panel.n):
        fin = np.flatnonzero(np.isfinite(fwd[s]))
        if len(fin) < 5:
            continue
        pos = np.argsort(np.argsort(fwd[s][fin]))
        out[s, fin] = pos / max(len(fin) - 1, 1)
    perfect = pd.DataFrame(out, index=panel.hidx, columns=panel.secids)
    assert d0.mean_ic_score(panel, perfect, H)["mean_ic"] > 0.9
    # noise -> |IC| small
    noise = pd.DataFrame(rng.normal(size=(panel.n, panel.m)),
                         index=panel.hidx, columns=panel.secids)
    assert abs(d0.mean_ic_score(panel, noise, H)["mean_ic"]) < 0.1
    sens = d0.sensitivity_scores(panel, seed=20261219, H=H)
    assert set(sens) == {"d1", "d2"}
    for k in ("d1", "d2"):
        assert sens[k].shape == (panel.n, panel.m)


@pytest.mark.skipif(not HAVE_DATA, reason="D0 hourly caches absent")
def test_sector_map_covers_40u():
    from nn_robot.data.hg_hourly import secids_40
    assert set(secids_40()) == set(d0.SECTOR_MAP_40)


# ---------------------------------------------------------------------------
# Tier 2 — 40u (canonical object), frozen-cache parity
# ---------------------------------------------------------------------------


@needs_data
def test_d1_d2_contrast_40u():
    h = jm.load_hourly(CACHE)
    panel = hj.build_hourly_panels(h)
    sens = d0.sensitivity_scores(panel, seed=20261219, H=8)
    ic1 = d0.mean_ic_score(panel, sens["d1"], H=8)["mean_ic"]
    ic2 = d0.mean_ic_score(panel, sens["d2"], H=8)["mean_ic"]
    p1 = _topk_hit(panel, sens["d1"], 8)
    p2 = _topk_hit(panel, sens["d2"], 8)
    # D1: mean IC ~ 0 (близко к нулю) but oracle top-k;  D2: IC > 0 but random top-k
    assert abs(ic1) <= 0.10
    assert ic2 > 0.10
    assert ic2 > ic1
    assert p1 >= 0.80
    assert p2 <= 0.10


@needs_data
def test_variance_decomposition_40u():
    h = jm.load_hourly(CACHE)
    panel = hj.build_hourly_panels(h)
    v = d0.variance_decomposition(panel)
    assert 5.0 < v["r2_market_pct"] < 90.0
    assert v["r2_idiosyn_pct"] > 10.0
    total = (v["r2_market_pct"] + v["r2_sector_after_market_pct"] +
             v["r2_name_after_sector_pct"] + v["r2_timeofday_after_name_pct"] +
             v["r2_idiosyn_pct"])
    assert abs(total - 100.0) < 1.0
    assert abs(v["corr_resid_market"]) < 0.5
    assert 0.0 < d0.overnight_share(panel)["overnight_share"] < 1.0


@needs_data
def test_hold_oracle_and_event_study_40u():
    h = jm.load_hourly(CACHE)
    panel = hj.build_hourly_panels(h)
    ho = d0.hourly_hold_oracle(panel, 8, k=5)
    assert ho["n"] > 0 and np.isfinite(ho["ev_bp_per_trade"])
    ev = d0.event_study(panel, imoex_daily=None, div_ex_dates={},
                        allow_both_slots=np.ones(panel.n, dtype=bool),
                        Hset=(1, 4, 8, 24))
    assert ev["n_hours"] == 4
    assert set(ev["features"]) >= {
        "abs_ret1h_decile", "volume_z", "hour_of_day", "overnight_gap",
        "vol20_decile", "liquidity_tercile", "day_of_week", "dividend_window",
        "expiration_window", "regime_allow", "regime_imoex20d_q"}
    for fname, per_h in ev["features"].items():
        assert set(map(int, per_h)) == {1, 4, 8, 24}
        for hrows in per_h.values():
            for row in hrows:
                assert row["n"] > 0
                assert row["stable_years"] <= row["active_years"]
    # PIT: no sample after the val cutoff (slots on VAL_END itself are allowed)
    assert panel.hidx.max().date() <= pd.Timestamp(jm.VAL_END).date()
    assert ev["cost_bp_rt"] == d0.D0_COST_BP_RT


@needs_data
def test_d0_determinism_40u():
    h = jm.load_hourly(CACHE)
    panel = hj.build_hourly_panels(h)
    s1 = d0.sensitivity_scores(panel, seed=20261219, H=8)
    s2 = d0.sensitivity_scores(panel, seed=20261219, H=8)
    for k in ("d1", "d2"):
        assert s1[k].equals(s2[k])
    assert d0.variance_decomposition(panel) == d0.variance_decomposition(panel)
    assert d0.hourly_hold_oracle(panel, 8, k=5) == d0.hourly_hold_oracle(panel, 8, k=5)
