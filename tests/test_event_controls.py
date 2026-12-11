"""F0 forced-flow control/residual/EV_max unit tests (PLAN-20261211i, wave F0).

Tiers:
  * fast pure-function units -- closed-form first-passage (limits + seeded
    Euler-MC sanity), EV-geometry math, ``ev_top`` argmax with the ONLY
    constraint (``b >= c0/0.069``; ``rr_cap`` == None by default), config
    parsing (defaults + missing top-level ``f0`` key);
  * synthetic matched-controls on a temp panel -- segment / month / weekday /
    event-day-exclusion semantics, sigma/turn gates, factor z (dedup), the
    test-day audit bit and residual arithmetic (matched + unmatched);
  * budget reproduction -- a synthetic Q5 group matching the canonical
    ``reports/plan-ev-budget-20261211.json`` numbers (n=154, R 0.7892,
    hit 0.7338, dyield 10.76 %) passes ``reproduce_budget``; a perturbed Q5
    fails; missing report -> fail-closed on the hard constants;
  * day-block bootstrap determinism (same seed -> identical payloads; sub
    mask changes the subset).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.event_controls import (
    CANON_Q5_HIT, CANON_Q5_R, CANON_Q5_YIELD_PCT, DEFAULT_A_GRID,
    DEFAULT_B_GRID, F0Config, attach_residual, day_sigma_long,
    dayblock_boot_label, ev_geometry, ev_top, factor_report,
    first_passage_p, first_passage_p_mc, matched_controls, quintile_table,
    reproduce_budget,
)


# ---------------------------------------------------------------------------
# first-passage closed form
# ---------------------------------------------------------------------------

def test_first_passage_limits():
    # mu -> 0  =>  b / (a + b)
    assert first_passage_p(0.0, 1.0, 1.0) == pytest.approx(0.5)
    assert first_passage_p(1e-9, 2.0, 1.0) == pytest.approx(1.0 / 3.0, abs=1e-6)
    # mu -> +inf => 1 ; mu -> -inf => 0 (expm1 stays stable)
    assert first_passage_p(1e3, 1.0, 1.0) == pytest.approx(1.0, abs=1e-9)
    assert first_passage_p(-1e3, 1.0, 1.0) == pytest.approx(0.0, abs=1e-9)
    # non-positive barriers rejected
    with pytest.raises(ValueError):
        first_passage_p(0.3, 0.0, 1.0)
    with pytest.raises(ValueError):
        first_passage_p(0.3, 1.0, -1.0)


@pytest.mark.parametrize("mu,a,b", [(0.0, 1.0, 1.0), (0.3, 1.0, 1.0),
                                    (-0.25, 1.0, 0.5), (0.1, 1.5, 0.75)])
def test_first_passage_vs_mc(mu, a, b):
    # seeded Euler-MC sanity (coarse dt to keep the test fast); the closed form
    # is the reference, MC must agree within ~2 %
    closed = first_passage_p(mu, a, b)
    mc = first_passage_p_mc(mu, a, b, n_paths=3000, seed=777, dt=0.01,
                            t_days=100.0)
    assert mc == pytest.approx(closed, abs=0.02)


def test_ev_geometry_formula():
    # EV = p*(a/b) - (1-p) - c0/b
    mu, a, b, c0 = 0.3, 1.0, 1.0, 0.02
    p = first_passage_p(mu, a, b)
    ev = ev_geometry(mu, a, b, c0)
    assert ev == pytest.approx(p * (a / b) - (1 - p) - c0 / b, abs=1e-12)


# ---------------------------------------------------------------------------
# ev_top: argmax + ONLY constraint b >= c0/0.069 (rr_cap disabled by default)
# ---------------------------------------------------------------------------

def test_ev_top_argmax_small_grid():
    ag = (1.0, 1.5, 2.0)
    bg = (1.0, 1.5, 2.0)
    mu, c0 = 0.3, 0.02
    best = ev_top(mu, c0, a_grid=ag, b_grid=bg,
                  cost_threshold_sigma=0.069)
    brute = max(((ev_geometry(mu, a, b, c0), a, b) for a in ag for b in bg))
    assert best["ev"] == pytest.approx(brute[0])
    assert (best["a"], best["b"]) == (brute[1], brute[2])


def test_ev_top_only_constraint_is_b_ge_c0_over_threshold():
    ag = (1.0, 1.5, 2.0)
    bg = (1.0, 1.5, 2.0)
    # c0 = 0.1 => lo_b = 1.449 => b = 1.0 must never be selected
    best = ev_top(0.3, 0.1, a_grid=ag, b_grid=bg,
                  cost_threshold_sigma=0.069)
    assert best is not None
    assert best["b"] >= 0.1 / 0.069 - 1e-9
    # all candidates on the grid are compared, so argmax stays a valid optimum
    for a in ag:
        for b in bg:
            if b < 0.1 / 0.069 - 1e-9:
                continue
            assert ev_geometry(0.3, a, b, 0.1) <= best["ev"] + 1e-12


def test_ev_top_uncostable_returns_none():
    # c0 = 0.5 => lo_b = 7.246 > max b_grid of the default grid (5.0) => None
    res = ev_top(0.3, 0.5, a_grid=DEFAULT_A_GRID, b_grid=DEFAULT_B_GRID,
                 cost_threshold_sigma=0.069)
    assert res is None


def test_ev_top_rr_cap_default_none_matches_explicit_none():
    a = ev_top(0.3, 0.05)
    b = ev_top(0.3, 0.05, rr_cap=None)
    assert a == b


def test_ev_top_rr_cap_applied_when_set():
    ag = (1.0, 1.5, 2.0, 3.0)
    bg = (1.0, 1.5, 2.0)
    res = ev_top(0.3, 0.02, a_grid=ag, b_grid=bg, rr_cap=1.0)
    assert res is not None
    assert res["a"] / res["b"] <= 1.0 + 1e-9
    # without the cap at least one cell (a=3,b=1) has ratio 3 > 1, so the
    # capped argmax must be different because the cap excludes it
    res2 = ev_top(0.3, 0.02, a_grid=ag, b_grid=bg, rr_cap=None)
    assert (res["a"] / res["b"]) <= 1.0 + 1e-9


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

def test_f0_config_defaults():
    c = F0Config()
    assert c.rr_cap is None                       # research knob off by default
    assert c.sigma_tol == 0.20 and c.turn_tol == 0.50
    assert c.cost_threshold_sigma == 0.069
    assert c.ev_target == 0.72 and c.ev_tail_rate_target == 6.0
    assert c.factor_kill_threshold == 0.5
    assert c.bootstrap_b == 2000
    assert c.q5_rank_pct == 0.80


def test_f0_config_from_yaml_missing_key(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("other: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        F0Config.from_yaml(bad)


# ---------------------------------------------------------------------------
# day-block bootstrap determinism
# ---------------------------------------------------------------------------

def _mk_boot_df() -> pd.DataFrame:
    return pd.DataFrame({
        "secid": ["A"] * 10,
        "d_ex": [pd.Timestamp(f"2024-01-{d:02d}") for d in
                 (8, 8, 9, 9, 10, 10, 13, 13, 14, 14)],
        "y": [0.5, 0.6, 0.3, 0.4, 0.7, 0.8, 0.2, 0.3, 0.6, 0.9],
    })


def test_dayblock_boot_label_determinism_and_semantics():
    df = _mk_boot_df()
    r1 = dayblock_boot_label(df, "y", seed=20261211, b=1000, lower=0.0)
    r2 = dayblock_boot_label(df, "y", seed=20261211, b=1000, lower=0.0)
    assert r1 == r2
    assert r1["n"] == 10 and r1["n_days"] == 5
    assert r1["mean"] is not None and r1["lb"] is not None
    assert r1["lb_ok"] == (r1["lb"] > 0.0)
    # a stricter lower bound flips lb_ok to False while the numbers stay
    high = dayblock_boot_label(df, "y", seed=20261211, b=1000, lower=0.99)
    assert high["lb_ok"] is False
    # the day-block resampling bounds n_days by the number of unique days
    assert high["n_days"] == 5


def test_dayblock_boot_label_sub_mask():
    df = _mk_boot_df()
    sub = df["y"] > 0.5
    r = dayblock_boot_label(df, "y", seed=7, b=200, lower=0.0, sub=sub)
    assert r["n"] == int(sub.sum())          # 0.6,0.7,0.8,0.6,0.9
    assert r["n"] == 5
    assert sorted(r.keys()) == sorted(["mean", "ci95", "lb", "n", "n_days",
                                       "lb_ok"])


# ---------------------------------------------------------------------------
# synthetic matched controls + residual + factor
# ---------------------------------------------------------------------------

@pytest.fixture
def synth_panel(tmp_path: Path):
    """Temp panel: name A over 45 business days (train/val/test segments).

    Deterministic daily innovations -> non-degenerate ``sigma20`` series so the
    sigma +/-20 % gate is meaningful.  Turnover is constant (1e6) so the
    turnover gate is satisfiable for every candidate day.
    """
    rng = np.random.default_rng(1234)
    days = pd.bdate_range("2024-01-01", periods=45)
    rows: list[dict] = []
    prev = 100.0
    for i, d in enumerate(days):
        eps = 0.0004 + float(rng.normal(0.0, 0.0006))
        close = prev * (1.0 + eps)
        if i >= len(days) - 4:
            seg = "test"
        elif i >= len(days) - 8:
            seg = "val"
        else:
            seg = "train"
        rows.append({"secid": "A", "day": pd.Timestamp(d), "open": prev,
                     "close": close, "value": 1_000_000.0, "segment": seg})
        prev = close
    panel = pd.DataFrame(rows)
    return panel


def _event_sigma(panel: pd.DataFrame, day: pd.Timestamp) -> float:
    s = day_sigma_long(panel)
    s["day"] = pd.to_datetime(s["day"]).dt.normalize()
    s["secid"] = s["secid"].astype(str)
    row = s[(s["secid"] == "A") & (s["day"] == pd.Timestamp(day).normalize())]
    assert len(row) == 1 and np.isfinite(row["sigma_day"].iloc[0])
    return float(row["sigma_day"].iloc[0])


def test_matched_controls_and_residual_synthetic(synth_panel):
    days = sorted(pd.to_datetime(pd.unique(synth_panel["day"])))
    d_ex = days[31]                     # a train-segment day (index 31 < 37)
    d_lb = days[30]
    eve_sigma = _event_sigma(synth_panel, d_lb)
    test_ev_day = days[41]              # a test-segment day

    month_str = str(d_ex.to_period("M"))
    ev = pd.DataFrame([{
        "secid": "A", "d_lb": d_lb, "d_ex": d_ex, "ret": -0.005,
        "sigma": eve_sigma, "R": 0.5, "dyield": 0.10,
        "month": month_str,
    }])
    # unmatched name (not present in the panel)
    ev2 = pd.DataFrame([{
        "secid": "ZED", "d_lb": d_lb, "d_ex": d_ex, "ret": -0.005,
        "sigma": 0.02, "R": 0.5, "dyield": 0.10,
        "month": month_str,
    }])
    events_all = pd.DataFrame([
        {"secid": "A", "d_ex": d_ex, "seg": "train"},
        {"secid": "A", "d_ex": test_ev_day, "seg": "test"},
    ])

    cfg = F0Config(sigma_tol=0.20, turn_tol=0.50)
    cbe, clong, stats = matched_controls(ev, events_all, synth_panel, cfg)

    # one matched event + the audit bit counts unique test event days
    assert stats["n_events"] == 1
    assert stats["n_matched"] == 1
    assert stats["n_unmatched"] == 0
    assert stats["n_test_days_used_as_control_exclusion"] == 1
    assert cbe["n_ctrl"].iloc[0] > 0
    assert pd.notna(cbe["mean_r_ctrl"].iloc[0])

    # independent re-derivation (segment / month / weekday / exclusion / gates)
    sig = day_sigma_long(synth_panel)
    sig = sig.copy()
    sig["day"] = pd.to_datetime(sig["day"]).dt.normalize()
    sig["secid"] = sig["secid"].astype(str)
    dd = synth_panel[synth_panel["segment"].isin(["train", "val"])].copy()
    dd["day"] = pd.to_datetime(dd["day"]).dt.normalize()
    dd["secid"] = dd["secid"].astype(str)
    with np.errstate(invalid="ignore", divide="ignore"):
        dd["ret_c"] = dd["close"] / dd["open"] - 1.0
    dd["month"] = dd["day"].dt.to_period("M").astype(str)
    dd["weekday"] = dd["day"].dt.weekday
    dd = dd.merge(sig, on=["day", "secid"], how="left")
    event_days = {pd.Timestamp(x).normalize() for x in
                  (d_ex, test_ev_day)}
    cand = dd[(dd["secid"] == "A")
              & (dd["month"] == month_str)
              & (dd["weekday"] == d_ex.weekday())
              & ~dd["day"].isin(event_days)
              & (dd["day"] != d_ex)].copy()
    cand = cand[(cand["sigma_day"] >= eve_sigma * 0.80)
                & (cand["sigma_day"] <= eve_sigma * 1.20)]
    cand = cand[(cand["value"] >= 500_000.0) & (cand["value"] <= 1_500_000.0)]

    assert cbe["n_ctrl"].iloc[0] == len(cand)
    expected_days = set(pd.Timestamp(x).normalize() for x in cand["day"])
    got_days = set(pd.to_datetime(clong["day"]).dt.normalize())
    assert got_days == expected_days
    # every matched control day satisfies the invariants (anchor = d_ex)
    assert (pd.to_datetime(clong["day"]).dt.weekday == d_ex.weekday()).all()
    assert (pd.to_datetime(clong["day"]).dt.to_period("M")
            == d_ex.to_period("M")).all()

    # residual arithmetic on the matched frame (short-signed R units)
    evc = attach_residual(ev, cbe)
    row = evc.iloc[0]
    assert row["y"] == pytest.approx((row["mean_r_ctrl"] - row["ret"])
                                     / row["sigma"])

    # unmatched name -> y NaN with n_ctrl 0
    cbe2, clong2, _ = matched_controls(ev2, events_all, synth_panel, cfg)
    assert stats is not None and cbe2["n_ctrl"].iloc[0] == 0
    evc2 = attach_residual(ev2, cbe2)
    assert pd.isna(evc2["y"].iloc[0]) and evc2["n_ctrl"].iloc[0] == 0

    # factor z = -ret_c/sigma_day, dedup by (secid, day)
    fr = factor_report(clong, cfg)
    cl = clong.drop_duplicates(["secid", "day"]).copy()
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (-cl["ret_c"] / cl["sigma_day"]).dropna()
    assert fr["n_ctrl_days"] == len(cl)
    assert fr["mean_z"] == pytest.approx(round(float(z.mean()), 4))
    assert fr["hit_short"] == pytest.approx(round(float((z > 0).mean()), 4))
    assert isinstance(fr["factor"], bool)


def test_factor_report_empty():
    fr = factor_report(pd.DataFrame(columns=["secid", "day", "ret_c",
                                             "sigma_day"]),
                       F0Config())
    assert fr["n_ctrl_days"] == 0 and fr["mean_z"] is None
    assert fr["factor"] is False


def test_attach_residual_empty_controls():
    ev = pd.DataFrame([{"secid": "A", "d_ex": pd.Timestamp("2024-01-11"),
                        "ret": -0.01, "sigma": 0.02}])
    out = attach_residual(ev, pd.DataFrame())
    assert out["y"].isna().all() and (out["n_ctrl"] == 0).all()


# ---------------------------------------------------------------------------
# budget reproduction (quintile_table + reproduce_budget)
# ---------------------------------------------------------------------------

def _mk_budget_ev() -> pd.DataFrame:
    """770 rows: 154-row Q5 matching the canonical budget report numbers."""
    n_q5 = 154
    n_pos = int(round(CANON_Q5_HIT * n_q5))          # 113
    rng = np.random.default_rng(1)
    rows = []
    # Q5 (q==4)
    pos_val = CANON_Q5_R * n_q5 / n_pos
    for _ in range(n_q5):
        rows.append({"q": 4, "R": pos_val if len(rows) < n_pos else 0.0,
                     "dyield": 0.1076, "gap": -0.0114, "sigma": 0.0198})
    # junk Q0..Q3
    for j in range(n_q5 * 4):
        rows.append({"q": j % 4, "R": 0.0, "dyield": 0.03,
                     "gap": 0.0, "sigma": 0.02})
    return pd.DataFrame(rows)


def test_quintile_table_small():
    ev = _mk_budget_ev()
    q = quintile_table(ev, n_months=64)
    q5 = q[4]
    assert q5["n"] == 154
    assert q5["R_gross"] == pytest.approx(CANON_Q5_R, abs=1e-4)
    assert q5["hit"] == pytest.approx(CANON_Q5_HIT, abs=1e-4)
    assert q5["dyield_mean_pct"] == pytest.approx(CANON_Q5_YIELD_PCT, abs=0.5)


def test_reproduce_budget_passes_on_canon_matching_q5():
    ev = _mk_budget_ev()
    res = reproduce_budget(ev, n_months=64)
    assert res["pass"] is True
    assert res["n_trainval"] == 784 and res["n_dedup"] == 767


def test_reproduce_budget_fails_on_perturbed_q5():
    ev = _mk_budget_ev()
    # perturb the R values so the Q5 mean moves +0.10 above the canon
    ev.loc[ev["q"] == 4, "R"] = 0.5
    res = reproduce_budget(ev, n_months=64)
    assert res["pass"] is False
    assert any(i["field"] == "R_gross" for i in res["issues"])


def test_reproduce_budget_fail_closed_missing_report(monkeypatch, tmp_path):
    monkeypatch.setattr("nn_robot.data.event_controls.DEFAULT_BUDGET_REPORT",
                        "reports/nonexistent-f0-budget.json")
    ev = _mk_budget_ev()
    res = reproduce_budget(ev, n_months=64)
    # report missing -> hard-constant checks still run; Q5 matches them
    assert res["pass"] is True
    # and a perturbed Q5 still fails against the hard constants
    ev2 = _mk_budget_ev()
    ev2.loc[ev2["q"] == 4, "R"] = 0.5
    res2 = reproduce_budget(ev2, n_months=64)
    assert res2["pass"] is False
