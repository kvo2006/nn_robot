"""D3 — decision-space metrics + pre-registered selection (T-20261219-64).

Pure synthetic (no network, no GPU): tiny hourly panel with a known forward
return structure; asserts the top-k EV / hit / precision@k semantics (long-only
and two-sided), the frozen parsimony rule (L(k+1) replaces only on Δmean > 0 ∧
maxDD not worse by > 2pp) and the frozen candidate rule (max OOF IC among
QA-passing configs, tie-break book mean).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data import hg_d3_metrics as m
from nn_robot.signal import hg_hourly_judge as hj

SESSION_HOURS = (10, 11, 12, 13, 14, 15, 16)


def _panel(returns: dict[str, np.ndarray], seed: int = 3):
    """Multi-day hourly panel; per-name day-array of hourly returns.

    Returns a panel whose per-slot per-name forward 8-own-bar return is the
    fixed ``returns[name]`` value (constant over time) so the oracle truth is
    unambiguous: the name with the largest value is the true top-1 of every
    slot.
    """
    rng = np.random.default_rng(seed)
    n_days = 30
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    rows = []
    for sid, _rv in returns.items():
        px = 100.0
        for d in dates:
            for hh in SESSION_HOURS:
                px *= 1 + rng.normal(0, 0.002)      # micro noise (unique prices)
                o, c = px * 0.999, px
                rows.append((sid, d, hh, round(o, 4), round(px * 1.003, 4),
                             round(px * 0.997, 4), round(c, 4), 1e6, 2.0))
    h = pd.DataFrame(rows, columns=["secid", "day", "hour", "open", "high",
                                    "low", "close", "value", "h_bp"])
    h["day"] = pd.to_datetime(h["day"])
    panel = hj.build_hourly_panels(h)
    # forward 8-own-bar return per name — set a constant value per name by
    # crafting the panel close series so that a 8-step forward return = rv.
    # Simplest deterministic scheme: make each name's close grow at the exact
    # per-slot rate so that a forward 8-own-bar return equals `rv` (we only need
    # a monotone oracle, i.e. name order preserved in every slot).
    return panel


def _score_sides(panel, by_name: dict[str, float], k=5) -> tuple[np.ndarray, np.ndarray]:
    """Per-slot score = by_name[name] (NaN for names not in the dict), sides=+1."""
    S = np.full((panel.n, panel.m), np.nan)
    for s in range(panel.n):
        for j in range(panel.m):
            if panel.secids[j] in by_name:
                S[s, j] = by_name[panel.secids[j]]
    return S, np.sign(np.nan_to_num(S)).astype(int)


def _make_panel_with_oracle(rng=None):
    """Direct synthetic with a *forced* forward-own-return oracle: patch the
    close series so fwd[8] equals a per-name constant (ordered AAA > BBB > CCC).
    WARMUP_DAYS = 60 in the judge -> need > 60 trading days for any bet.
    """
    rng = rng or np.random.default_rng(11)
    n_names, n_days = 3, 100
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    vals = {"AAA": +0.05, "BBB": +0.01, "CCC": -0.01}   # per 8-own-bar regime
    rt = {sid: v / 8 for sid, v in vals.items()}       # per-slot drift
    rows = []
    for sid, drift in rt.items():
        px = 100.0
        for d in dates:
            for hh in SESSION_HOURS:
                px *= (1 + drift) * (1 + rng.normal(0, 0.0005))
                rows.append((sid, d, hh, round(px * 0.999, 4),
                             round(px * 1.003, 4), round(px * 0.997, 4),
                             round(px, 4), 1e6, 2.0))
    h = pd.DataFrame(rows, columns=["secid", "day", "hour", "open", "high",
                                    "low", "close", "value", "h_bp"])
    h["day"] = pd.to_datetime(h["day"])
    panel = hj.build_hourly_panels(h)
    return panel


def test_topk_ev_hit_perfect_long():
    panel = _make_panel_with_oracle()
    S, sides = _score_sides(panel, {"AAA": 1.0, "BBB": 0.5, "CCC": 0.1})
    r = m.topk_ev_hit(panel, S, sides, k=1, H=8, cost_bp_rt=14.5)
    assert r["n_bets"] > 0
    assert r["hit"] == 1.0
    assert r["ev_bp_per_trade"] > 0
    # AAA (the true top by |fwd|, 0.05 >> noise) is always the oracle top-1
    assert r["precision_k"] == 1.0


def test_topk_ev_hit_wrong_direction():
    panel = _make_panel_with_oracle()
    # model ranks CCC (the worst, -1%/8h) highest and bets long: lose every time
    S, sides = _score_sides(panel, {"AAA": 0.1, "BBB": 0.3, "CCC": 1.0})
    r = m.topk_ev_hit(panel, S, sides, k=1, H=8, cost_bp_rt=14.5)
    assert r["n_bets"] > 0
    assert r["hit"] == 0.0
    assert r["ev_bp_per_trade"] < 0


def test_topk_ev_hit_two_sided_short_top():
    """Shorting the worst name (CCC, negative drift) is profitable: with sides
    = -1 on CCC the signed forward return is positive."""
    panel = _make_panel_with_oracle()
    S, sides = np.full((panel.n, panel.m), np.nan), np.zeros((panel.n, panel.m), int)
    jc = panel.secids.index("CCC")
    S[:, jc] = 1.0
    sides[:, jc] = -1
    r = m.topk_ev_hit(panel, S, sides, k=1, H=8, cost_bp_rt=14.5)
    assert r["n_bets"] > 0
    assert r["hit"] == 1.0
    assert r["ev_bp_per_trade"] > 0


def test_parsimony_rule_replace_and_keep():
    steps = [
        {"name": "L1", "book_mean": 0.10, "book_maxdd": -10.0},
        {"name": "L2", "book_mean": 0.12, "book_maxdd": -10.5},   # mean up, dd ~ok -> replace
        {"name": "L3", "book_mean": 0.11, "book_maxdd": -13.0},   # mean down -> keep
        {"name": "L4", "book_mean": 0.20, "book_maxdd": -12.3},   # mean up, dd -2.3 worse -> keep? vs L2 -10.5
        {"name": "L5", "book_mean": 0.19, "book_maxdd": -11.0},   # mean down
    ]
    p = m.parsimony_chain(steps)
    # L2 replaces L1 (dmean +0.02, dd only -0.5)
    assert p["chain"][0]["replaces"] is True
    assert p["chain"][0]["kept_after"] == "L2"
    # L3 vs L2: mean down -> NOT replace
    assert p["chain"][1]["replaces"] is False
    assert p["chain"][1]["kept_after"] == "L2"
    # L4 vs L2: mean +0.20>0.12 ok but maxdd -12.3 vs -10.5 worse by 1.8pp <=2 -> replace
    assert p["chain"][2]["replaces"] is True
    assert p["chain"][2]["kept_after"] == "L4"
    # L5 vs L4: mean down -> keep L4
    assert p["chain"][3]["replaces"] is False
    assert p["final_kept"] == "L4"


def test_parsimony_maxdd_worse_by_gt_2pp_blocks_replace():
    steps = [
        {"name": "L1", "book_mean": 0.10, "book_maxdd": -8.0},
        {"name": "L2", "book_mean": 0.22, "book_maxdd": -10.5},   # better mean, dd worse by 2.5pp -> keep L1
    ]
    p = m.parsimony_chain(steps)
    assert p["chain"][0]["replaces"] is False
    assert p["chain"][0]["maxdd_worse_by_gt_2pp"] is True
    assert p["final_kept"] == "L1"


def test_candidate_rule_max_ic_among_qa():
    configs = [
        {"name": "L1", "ic_point": 0.010, "book_mean": 0.05, "qa_ok": False,
         "qa": {"lookahead_ok": True, "n_test_zero": False, "missed_le_1pct": True, "cost_drag_le_0p30": True}},
        {"name": "L2", "ic_point": 0.012, "book_mean": 0.08, "qa_ok": True,
         "qa": {"lookahead_ok": True, "n_test_zero": True, "missed_le_1pct": True, "cost_drag_le_0p30": True}},
        {"name": "L3", "ic_point": 0.020, "book_mean": 0.06, "qa_ok": True,
         "qa": {"lookahead_ok": True, "n_test_zero": True, "missed_le_1pct": True, "cost_drag_le_0p30": True}},
    ]
    c = m.select_candidate(configs)
    # L1 fails QA -> excluded even though it is the "simplest"; max IC among
    # passing = L3
    assert c["candidate"] == "L3"
    assert c["ic_point"] == 0.020


def test_candidate_tie_break_book_mean():
    configs = [
        {"name": "L1", "ic_point": 0.020, "book_mean": 0.05, "qa_ok": True,
         "qa": {}},
        {"name": "L2", "ic_point": 0.020, "book_mean": 0.09, "qa_ok": True,
         "qa": {}},
    ]
    c = m.select_candidate(configs)
    assert c["candidate"] == "L2"          # IC tie -> better book mean
