"""D1 tests — event-conditional hypotheses (PLAN-20261219s, pre-reg T-20261219-62).

Tier 1 (pure synthetic, always run): expiry-window calendar, dividend entry-day
mapping, trigger/PIT invariants of every (score, sides) builder, the net-EV /
year-stability math, the pre-registered selection rule (candidate + fallback),
the direction-placebo, and builder determinism.

Tier 2 (frozen-cache parity, skipped without the G0 hourly caches): on the real
40u panel — non-empty div pre/ex tracks and dense slot-triggers, entry days
bounded at VAL_END, and a judge audit (n_test=0 / lookahead / determinism).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.signal import hg_d1_hypo as d1
from nn_robot.signal import hg_portfolio_metrics as jm
from nn_robot.signal import hg_hourly_judge as hj

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".tmp/probe_hourly40.parquet"
ENTRY = ROOT / ".tmp/hg_hourly_entry_40.parquet"
DIV = ROOT / "data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet"
HAVE_DATA = all(p.is_file() for p in (CACHE, ENTRY, DIV))
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="D1 caches/div data absent")

SESSION_HOURS = (10, 11, 12, 13, 14, 15, 16, 17, 18)


def _net_ev_pct(mean_pct: float, trades_pm: float) -> float:
    """net EV/trade in % NAV = monthly mean % / trades per month (D0 semantics)."""
    return mean_pct / trades_pm


def _syn_hourly(n_days: int = 12, n_names: int = 8, seed: int = 11,
                start: str = "2023-01-02") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    all_secids = ["SBER", "VTBR", "MOEX", "CBOM", "GAZP", "LKOH", "GMKN", "MTSS"]
    secids = all_secids[:n_names]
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


def _syn_panel(**kw):
    h = _syn_hourly(**kw)
    return hj.build_hourly_panels(h)


def _build_all(panel, div_ex):
    R = d1.metric_pack(panel)
    entr, _ = d1.build_div_entries(panel, div_ex)
    out = {}
    for name in d1.HYPONAMES:
        if name == "H-div-pre":
            out[name] = d1.trigger_from_entry_days(panel, entr["pre"],
                                                   d1.DIV_PRE_SIGN, R)
        elif name == "H-div-ex":
            out[name] = d1.trigger_from_entry_days(panel, entr["ex"],
                                                   d1.DIV_EX_SIGN, R)
        elif name == "H-shock":
            out[name] = d1.h_shock(panel, R)
        elif name == "H-vol":
            out[name] = d1.h_vol(panel, R)
        elif name == "H-gap":
            out[name] = d1.h_gap(panel, R)
        else:
            out[name] = d1.h_exp(panel, R)
    return out, R


# ---------------------------------------------------------------------------
# Tier 1 — pure synthetic
# ---------------------------------------------------------------------------


def test_expiry_window_calendar():
    # 2023-04: 3rd Thursday = 2023-04-20;  window = 2023-04-17..04-23
    lo, hi = d1.expiry_window(2023, 4)
    assert lo == pd.Timestamp("2023-04-17") and hi == pd.Timestamp("2023-04-23")
    # 2023-01: 3rd Thursday = 2023-01-19;  window = 16..22
    lo, hi = d1.expiry_window(2023, 1)
    assert lo == pd.Timestamp("2023-01-16") and hi == pd.Timestamp("2023-01-22")
    assert d1.in_expiry_window(pd.Timestamp("2023-04-17"))
    assert d1.in_expiry_window(pd.Timestamp("2023-04-20"))
    assert not d1.in_expiry_window(pd.Timestamp("2023-04-16"))
    assert not d1.in_expiry_window(pd.Timestamp("2023-04-24"))


def test_div_entry_mapping_synthetic():
    panel = _syn_panel(n_names=4)
    days = sorted({pd.Timestamp(d) for d in set(panel.slot_day)})
    mid = days[len(days) // 2]
    # ex is mid+1d (likely non-trading -> maps to next trading day)
    ex = mid + pd.Timedelta(days=1)
    div_ex = {sid: [ex] for sid in panel.secids}
    entr, aud = d1.build_div_entries(panel, div_ex)
    assert aud["n_pre_entry"] == panel.m          # one pre window per name
    assert aud["n_ex_entry"] == panel.m           # one ex entry per name
    rk = int(np.searchsorted([d.value for d in days], ex.value, side="left"))
    p_expected = days[rk - d1.DIV_PRE_DAYS]
    e_expected = days[rk]
    for sid in panel.secids:
        assert entr["pre"][sid] == [p_expected]
        assert entr["ex"][sid] == [e_expected]
        assert p_expected < e_expected


def test_div_track_cells_and_pit():
    """Score finite exactly on the name's own-first-bar of the entry day."""
    panel = _syn_panel(n_names=4)
    R = d1.metric_pack(panel)
    days = sorted({pd.Timestamp(d) for d in set(panel.slot_day)})
    ex = days[len(days) // 2] + pd.Timedelta(days=1)
    div_ex = {sid: [ex] for sid in panel.secids}
    entr, _ = d1.build_div_entries(panel, div_ex)
    sdf, sides, tr = d1.trigger_from_entry_days(panel, entr["pre"],
                                                d1.DIV_PRE_SIGN, R)
    assert tr == panel.m
    assert set(np.unique(sides)) <= {-1, 0}
    for j, sid in enumerate(panel.secids):
        rows = np.flatnonzero((sides[:, j] != 0))
        assert len(rows) == 1
        s0 = rows[0]
        # own first bar of the entry day, and the entry day is the mapped one
        assert R["slot_day"][s0] == entr["pre"][sid][0]
        assert bool(R["first"][s0, j])
        assert np.isfinite(sdf.to_numpy()[s0, j])
        # every other cell of that column is off
        mask = np.ones(panel.n, dtype=bool)
        mask[s0] = False
        assert not np.isfinite(sdf.to_numpy()[mask, j]).any()
        assert np.count_nonzero(sides[mask, j]) == 0


def test_shock_trigger_condition_synthetic():
    panel = _syn_panel(n_days=15, n_names=8)
    out, R = _build_all(panel, {})          # no dividends needed
    sdf, sides, _ = out["H-shock"]
    S = sdf.to_numpy(float)
    rows, cols = np.nonzero(sides != 0)
    for s, j in zip(rows, cols):
        assert R["abs_ret"][s, j] >= R["q90_ret"][s]      # top decile
        assert R["vz"][s, j] >= d1.VOLZ_SHOCK             # volume confirmed
        assert np.isfinite(S[s, j])                        # score = |ret|
        assert sides[s, j] == -int(np.sign(R["ret"][s, j]))  # reversal
    # only event cells carry a score; outside -> NaN / 0
    off = np.isnan(S) & (sides == 0)
    assert bool(off.sum()) > 0


def test_vol_trigger_direction_synthetic():
    panel = _syn_panel(n_days=15, n_names=8)
    out, R = _build_all(panel, {})
    _sdf, sides, tr = out["H-vol"]
    assert tr > 0, "H-vol should fire on the synthetic panel"
    rows, cols = np.nonzero(sides != 0)
    for s, j in zip(rows, cols):
        assert R["vz"][s, j] >= d1.VOLZ_LOUD
        assert np.isfinite(R["ret"][s, j]) and R["ret"][s, j] != 0
        assert sides[s, j] == -int(np.sign(R["ret"][s, j]))


def test_gap_trigger_first_of_day_synthetic():
    panel = _syn_panel(n_days=15, n_names=8)
    out, R = _build_all(panel, {})
    _sdf, sides, tr = out["H-gap"]
    assert tr > 0, "H-gap should fire on the synthetic panel"
    rows, cols = np.nonzero(sides != 0)
    for s, j in zip(rows, cols):
        assert bool(R["first"][s, j])                       # first own bar of day
        assert np.isfinite(R["gap"][s, j])
        assert abs(R["gap"][s, j]) >= R["q90_gap"][R["slot_day"][s]]
        assert sides[s, j] == -int(np.sign(R["gap"][s, j]))


def test_exp_trigger_calendar_synthetic():
    panel = _syn_panel(n_days=15, n_names=4)
    out, R = _build_all(panel, {})
    _sdf, sides, tr = out["H-exp"]
    assert tr > 0, "H-exp should fire on the 2023-01 expiry window days"
    rows, cols = np.nonzero(sides != 0)
    for s, j in zip(rows, cols):
        assert bool(R["first"][s, j])
        assert d1.in_expiry_window(R["slot_day"][s])
        assert R["ret"][s, j] != 0
        assert sides[s, j] == -int(np.sign(R["ret"][s, j]))


def test_net_ev_and_year_stability_math():
    # net EV/trade in %NAV = monthly_mean_pct / trades_per_month (D0 semantics)
    # registered canon cross-check: H-div-pre +0.124 / 0.76 = +0.1632
    assert abs(0.124 / 0.76 - 0.1631579) < 1e-3
    # formula identity on a generic case (pct units)
    assert abs(_net_ev_pct(mean_pct=2.5, trades_pm=5.0) - 0.5) < 1e-12
    # year_stability: positive reference sign ("книга > 0")
    mret = pd.Series(
        [0.01, -0.005, 0.02, 0.03],
        index=pd.to_datetime(["2023-01-31", "2023-02-28", "2024-01-31",
                              "2024-02-29"]))
    ys = d1.year_stability(mret)
    assert ys["active_years"] == 2
    assert ys["stable_years"] == 2               # 2023 mean +0.25%, 2024 +2.5% > 0
    assert ys["per_year_mean_pct"] == {"2023": 0.25, "2024": 2.5}
    neg = d1.year_stability(pd.Series(
        [-0.02, -0.01], index=pd.to_datetime(["2023-01-31", "2023-02-28"])))
    assert neg["stable_years"] == 0              # reference sign is +1


def test_selection_rule_candidate_and_fallback():
    recs = [
        {"name": "A", "net_ev_pct": 0.05, "trades_total": 150,
         "stable_years": 6, "active_years": 7},
        {"name": "B", "net_ev_pct": 0.09, "trades_total": 200,
         "stable_years": 5, "active_years": 6},
        {"name": "C", "net_ev_pct": 0.02, "trades_total": 300,
         "stable_years": 4, "active_years": 7},      # stability too weak
        {"name": "D", "net_ev_pct": 0.03, "trades_total": 90,
         "stable_years": 6, "active_years": 7},      # too few trades
        {"name": "E", "net_ev_pct": 0.04, "trades_total": 600,
         "stable_years": 5, "active_years": 6},
        {"name": "F", "net_ev_pct": -0.02, "trades_total": 900,
         "stable_years": 6, "active_years": 7},      # negative EV
    ]
    sel = d1.select_hypos(recs)
    assert sel["mode"] == "candidate"
    assert sel["selected"] == ["B", "A", "E"]        # ≤3 by point EV
    assert set(sel["candidates"]) == {"A", "B", "E"}
    # fallback: nobody qualifies -> top-2 by point EV
    fb = d1.select_hypos([dict(r, net_ev_pct=-0.01) for r in recs])
    assert fb["mode"] == "fallback"
    assert len(fb["selected"]) == d1.FALLBACK_SELECT
    assert fb["candidates"] == []
    assert fb["fallback_reason"]


def test_direction_placebo():
    panel = _syn_panel(n_days=20, n_names=4)
    R = d1.metric_pack(panel)
    sdf, sides, _ = d1.h_vol(panel, R)
    p1 = d1.direction_placebo(sides, R["slot_day"], seed=d1.PLACEBO_SEED)
    p2 = d1.direction_placebo(sides, R["slot_day"], seed=d1.PLACEBO_SEED)
    assert np.array_equal(p1, p2)                       # deterministic
    assert np.array_equal((p1 != 0), (sides != 0))      # same event cells
    assert int(p1.sum()) == int(sides.sum())            # same |direction| mass
    assert set(np.unique(p1)) <= {-1, 0, 1}


def test_builder_determinism_synthetic():
    panel = _syn_panel(n_days=15, n_names=8)
    out1, _ = _build_all(panel, {})
    out2, _ = _build_all(panel, {})
    for name in d1.HYPONAMES:
        assert out1[name][0].equals(out2[name][0])
        assert np.array_equal(out1[name][1], out2[name][1])
        assert out1[name][2] == out2[name][2]


# ---------------------------------------------------------------------------
# Tier 2 — 40u (canonical object), frozen-cache parity
# ---------------------------------------------------------------------------


@needs_data
def test_d1_40u_triggers_audit_and_determinism():
    h = jm.load_hourly(CACHE)
    panel = hj.build_hourly_panels(h)
    div_ex = d1.load_div_ex_dates(DIV, panel.secids)
    entr, aud = d1.build_div_entries(panel, div_ex)
    assert aud["n_pre_entry"] > 0 and aud["n_ex_entry"] > 0
    # entry days bounded at VAL_END (no test-period leakage)
    for kinds in entr.values():
        for days in kinds.values():
            for d in days:
                assert d <= pd.Timestamp(jm.VAL_END)
    out, R = _build_all(panel, div_ex)
    for name in d1.HYPONAMES:
        sdf, sides, tr = out[name]
        assert sdf.shape == (panel.n, panel.m)
        assert tr > 0, f"{name}: no triggers on 40u"
        # score finite exactly where sides != 0
        assert np.array_equal(np.isfinite(sdf.to_numpy(float)), sides != 0)
        assert set(np.unique(sides)) <= {-1, 0, 1}
    # one representative judge run -> audit invariants + determinism
    ent = pd.read_parquet(ENTRY)
    daily = jm.build_daily_panels(h)
    rank_map = {}
    for i, d in enumerate(sorted(set(int(x) for x in panel.day_idx))):
        rank_map[d] = i
    allow = np.array([bool(daily.allow_both[rank_map[int(panel.day_idx[s])]])
                      for s in range(panel.n)])
    sdf, sides, _ = out["H-div-pre"]
    res1 = hj.judge_rollout_hourly(panel, sdf, ent, k=5, trail=0.08, tp=0.20,
                                   delay_min=7, allow=allow, sizing="plan",
                                   guards=True, sides=sides)
    res2 = hj.judge_rollout_hourly(panel, sdf, ent, k=5, trail=0.08, tp=0.20,
                                   delay_min=7, allow=allow, sizing="plan",
                                   guards=True, sides=sides)
    assert res1.audit["n_test_in_aggregates"] == 0
    assert res1.audit["lookahead_ok"]
    assert res1.metrics == res2.metrics
    assert res1.trades == res2.trades
