"""Tests for scripts/goal_distance.py (PLAN-20261205-target-recovery W0.1).

Pure-math only. Fixture numbers are copied from the real economy map
``reports/touch-grid-RUN-20261205-touchgrid1-econ.json`` (control cell + the
three gate_ok extremes extracted on 2026-12-05) so the regression is against
the documented acceptance values, not a re-derivation.
"""
from __future__ import annotations

import pytest

from scripts.goal_distance import (
    ACCEPT_N_GATE_OK,
    build_dossier,
    cell_distance,
    dd_sigma_pct,
    ev_measured_p,
    quarterly_return_pct,
    required_lift,
    required_precision,
)

# --- fixtures (copied from reports/touch-grid-RUN-20261205-touchgrid1-econ.json)
CONTROL = {
    "k_sl": 1.0, "k_tp": 1.65, "h": 30, "ratio": 1.65,
    "n_cost_ok": 14652, "base_cost_ok": 0.3679361179361179,
    "hold": 5.797024297024297, "throughput": 10.86764463491017,
    "b_net": 1.569043325007432, "ev_at_measured_p": -0.05475617218706896,
    "ev_at_p070": 0.7983303275052023, "required_lift": 1.9025041736227044,
    "returns_quarter_pct": -0.714084745076421, "gate_ok": True,
}
MIN_CAP10 = {
    "k_sl": 1.25, "k_tp": 1.5, "h": 60, "ratio": 1.2,
    "n_cost_ok": 1608, "base_cost_ok": 0.4595771144278607,
    "b_net": 1.1366500758073517, "throughput": 10.874194933447832,
    "returns_quarter_pct": -0.2354636007690602, "gate_ok": True,
}
MIN_NOCAP = {
    "k_sl": 1.0, "k_tp": 0.5, "h": 45, "ratio": 0.5,
    "n_cost_ok": 7872, "base_cost_ok": 0.6402439024390244,
    "b_net": 0.41844540526922425, "throughput": 28.826784468728203,
    "returns_quarter_pct": -3.1772528425191284, "gate_ok": True,
}
MAX_Q = {
    "k_sl": 1.25, "k_tp": 2.0, "h": 60, "ratio": 1.6,
    "n_cost_ok": 1608, "base_cost_ok": 0.38930348258706465,
    "b_net": 1.5366500758073518, "throughput": 8.390955023606395,
    "returns_quarter_pct": -0.125595392393903, "gate_ok": True,
}
NOISY = {  # a high-lift cell that must NOT be the min (control is)
    "k_sl": 2.0, "k_tp": 3.0, "h": 60, "ratio": 1.5,
    "n_cost_ok": 500, "base_cost_ok": 0.30, "b_net": 2.0,
    "throughput": 12.0, "returns_quarter_pct": -0.9, "gate_ok": True,
}


def test_required_precision_literal():
    # p* = (1 + 7.5/N)/(1 + b_net); frozen control at N=10:
    p = required_precision(CONTROL["base_cost_ok"], CONTROL["b_net"], 10.0)
    assert p == pytest.approx(1.75 / (1.0 + CONTROL["b_net"]), rel=1e-12)
    # base independence (documented signature)
    assert required_precision(0.1, CONTROL["b_net"], 10.0) == p


def test_required_precision_guard():
    with pytest.raises(ValueError):
        required_precision(0.4, 1.5, 0.5)


@pytest.mark.parametrize("N", [1.0, 10.0, 28.8])
def test_required_precision_positive_for_allowed_N(N):
    assert required_precision(0.4, 1.5, N) > 0.0


def test_required_lift_none_for_zero_base():
    assert required_lift(0.7, 0.0) is None
    assert required_lift(0.7, -1.0) is None


def test_frozen_control_lift():
    """W0.1 acceptance: frozen cell 1.0/1.65/H30 -> required lift 1.851."""
    d = cell_distance(CONTROL, trades_cap=10.0)
    assert d["required_lift_cap"] == pytest.approx(1.851, abs=1e-3)
    assert d["k_sl"] == 1.0 and d["k_tp"] == 1.65 and d["h"] == 30


def test_min_over_gate_ok():
    """W0.1 acceptance: min gate_ok -> 1.782 (cap 10) / 1.388 (no cap)."""
    d = build_dossier([CONTROL, MIN_CAP10, MIN_NOCAP, MAX_Q, NOISY],
                      CONTROL, trades_cap=10.0)
    assert d["n_gate_ok"] == 5
    assert d["min_over_gate_ok"]["cap"] == pytest.approx(1.782, abs=1e-3)
    assert d["min_over_gate_ok"]["no_cap"] == pytest.approx(1.388, abs=1e-3)
    assert (d["min_over_gate_ok"]["cap_cell"] ==
            {"k_sl": 1.25, "k_tp": 1.5, "h": 60})
    assert (d["min_over_gate_ok"]["no_cap_cell"] ==
            {"k_sl": 1.0, "k_tp": 0.5, "h": 45})


def test_zero_positive_quarters():
    """W0.1 acceptance: 0 gate_ok cells have a positive observed quarter."""
    d = build_dossier([CONTROL, MIN_CAP10, MIN_NOCAP, MAX_Q, NOISY],
                      CONTROL, trades_cap=10.0)
    assert d["max_observed_quarter_pct"] == pytest.approx(
        MAX_Q["returns_quarter_pct"], rel=1e-12)
    assert d["max_observed_quarter_pct"] < 0.0


def test_gate_ok_count_is_hard_coded_acceptance():
    # the real map has exactly 278 gate_ok cells (PLAN 0.1 / PROMPT)
    assert ACCEPT_N_GATE_OK == 278


def test_economy_formulas():
    # EV = p(1 + b_net) - 1 at observed base (control):
    ev = ev_measured_p(CONTROL["base_cost_ok"], CONTROL["b_net"])
    assert ev == pytest.approx(CONTROL["ev_at_measured_p"], rel=1e-12)
    # quarter % = 100 * 0.4% * 3N * EV:
    assert quarterly_return_pct(CONTROL["throughput"], ev) == pytest.approx(
        CONTROL["returns_quarter_pct"], rel=1e-12)
    # monthly (3 months/quarter) sanity -- use real throughput (10.87/mo):
    assert quarterly_return_pct(CONTROL["throughput"], ev) / 3.0 == pytest.approx(
        -0.238, abs=0.001)


def test_dd_sigma():
    # sd = 1.03 * 0.4% * sqrt(N): N=30 -> 2.26%
    assert dd_sigma_pct(30.0) == pytest.approx(1.03 * 0.004 * (30 ** 0.5))
    assert dd_sigma_pct(30.0) == pytest.approx(0.0226, abs=2e-4)
    assert dd_sigma_pct(10.0) == pytest.approx(1.03 * 0.004 * (10 ** 0.5))


def test_raw_070_lift_control():
    # raw 0.70/base (the map's stored required_lift definition) for control:
    d = cell_distance(CONTROL, trades_cap=10.0)
    assert d["required_lift_to_070_raw"] == pytest.approx(
        0.70 / CONTROL["base_cost_ok"], rel=1e-12)
    # sanity: that equals the map's stored field
    assert d["required_lift_to_070_raw"] == pytest.approx(
        CONTROL["required_lift"], rel=1e-6)
