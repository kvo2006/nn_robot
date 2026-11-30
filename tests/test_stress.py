"""Tests for ``nn_robot.backtest.stress`` (backtest-engine.md §7).

Golden A/B/C fixture is backtest-engine.md section 9 (Si): three trades with
r_multiple {+1.70, -1.00, 0.00}, sl_distance_rub 825.25, contracts 1,
total_cash_round_rub 73.64. The stress multiplies the *cash* by ``m`` without
touching the outcome, so hit rate is by construction unchanged and PF_net
decreases strictly as ``m`` grows.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import pytest

from nn_robot.backtest import stress as st
from nn_robot.backtest.metrics import compute_metrics

START = datetime(2026, 1, 5, tzinfo=timezone.utc)
SL_DIST = 825.25
CASH = 73.64
CONTRACTS = 1


@dataclass
class Tr:
    """TradeRecord stand-in (fields used by the stress layer only)."""

    t0: datetime = START
    t1: datetime = START
    y: int = 0
    r_multiple: float = 0.0
    sl_distance_rub: float = SL_DIST
    contracts: int = CONTRACTS
    total_cash_round_rub: float = CASH
    net_R: float = 0.0
    net_rub: float = 0.0


def golden_trades() -> list[Tr]:
    """backtest-engine.md §9 trades A/B/C."""
    r = [1.70, -1.00, 0.00]
    y = [1, 0, 0]
    return [
        Tr(
            y=y[i],
            r_multiple=r[i],
            net_R=r[i] - CASH / (SL_DIST * CONTRACTS),
            net_rub=(r[i] - CASH / (SL_DIST * CONTRACTS)) * SL_DIST * CONTRACTS,
        )
        for i in range(3)
    ]


def expected_pf(m: float) -> float:
    """Independent hand-calc PF at multiplier ``m`` (not from the module)."""
    nets = [r * SL_DIST * CONTRACTS - CASH * m for r in (1.70, -1.00, 0.00)]
    profit = sum(x for x in nets if x > 0)
    loss = -sum(x for x in nets if x < 0)
    return profit / loss


def test_golden_pf_base_and_double() -> None:
    """PF(1.0) ~= 1.3668; PF(2.0) matches the hand calc (abs 1e-4)."""
    trades = golden_trades()
    res = st.cost_sensitivity(trades)
    assert 1.0 in res
    assert res[1.0]["pf_net"] == pytest.approx(1.3668, abs=1e-4)
    assert res[2.0]["pf_net"] == pytest.approx(expected_pf(2.0), abs=1e-4)
    # m == 1.0 must agree with compute_metrics' net profit factor.
    assert res[1.0]["pf_net"] == pytest.approx(
        compute_metrics(trades)["profit_factor_net"], rel=1e-12
    )


def test_pf_monotonically_decreases_with_m() -> None:
    """Higher cost multiplier -> strictly lower PF_net (cash stress)."""
    trades = golden_trades()
    res = st.cost_sensitivity(trades, cost_multipliers=[1.0, 1.5, 2.0])
    pfs = [res[m]["pf_net"] for m in (1.0, 1.5, 2.0)]
    assert pfs[0] > pfs[1] > pfs[2]
    assert res[1.0]["pf_net"] == pytest.approx(expected_pf(1.0), abs=1e-9)
    assert res[1.5]["pf_net"] == pytest.approx(expected_pf(1.5), abs=1e-9)


def test_hit_rate_unchanged_and_trades_untouched() -> None:
    """Outcome is a label property: stress must never change y or r_multiple."""
    trades = golden_trades()
    y_before = [t.y for t in trades]
    r_before = [t.r_multiple for t in trades]
    st.cost_sensitivity(trades, cost_multipliers=[1.0, 2.0])
    assert [t.y for t in trades] == y_before
    assert [t.r_multiple for t in trades] == r_before
    # n_negative counts trades turning losing as cash rises (monotone).
    golden = golden_trades()
    res = st.cost_sensitivity(golden, cost_multipliers=[1.0, 2.0])
    assert res[1.0]["n_negative"] <= res[2.0]["n_negative"]


def test_negative_count_grows_when_marginal_trade_flips() -> None:
    """A barely-profitable trade flips to a loss exactly when cash > margin."""
    marginal = [
        Tr(y=1, r_multiple=0.10, net_R=0.10 - CASH / SL_DIST,
           net_rub=(0.10 * SL_DIST - CASH)),
        Tr(y=0, r_multiple=-1.00, net_R=-1.00 - CASH / SL_DIST,
           net_rub=(-1.00 * SL_DIST - CASH)),
    ]
    res = st.cost_sensitivity(marginal, cost_multipliers=[1.0, 2.0])
    # At m=1.0: 0.10*825.25 - 73.64 = 8.885 > 0 -> 1 loser.
    # At m=2.0: 82.525 - 147.28 < 0 -> the marginal trade also loses (2 losers).
    assert res[1.0]["n_negative"] == 1
    assert res[2.0]["n_negative"] == 2
    assert res[1.0]["pf_net"] > res[2.0]["pf_net"]


def test_deterministic_repeat() -> None:
    """Same input -> byte-identical dict (pure functions)."""
    trades = golden_trades()
    a = st.cost_sensitivity(trades)
    b = st.cost_sensitivity(trades)
    assert a == b
    # Input order preserved and multipliers deduplicated.
    dup = st.cost_sensitivity(trades, cost_multipliers=[1.0, 1.5, 1.5, 2.0])
    assert list(dup) == [1.0, 1.5, 2.0]


def test_empty_trades() -> None:
    """No trades -> zero aggregates, no division by zero."""
    res = st.cost_sensitivity([])
    assert list(res) == [1.0, 1.5, 2.0]
    for m, v in res.items():
        assert v["pf_net"] == float("inf")
        assert v["gross_profit"] == 0.0
        assert v["gross_loss"] == 0.0
        assert v["n_negative"] == 0


def test_invalid_inputs() -> None:
    trades = golden_trades()
    with pytest.raises(ValueError):
        st.cost_sensitivity(trades, cost_multipliers=[0.0])
    with pytest.raises(ValueError):
        st.cost_sensitivity(trades, cost_multipliers=[-1.0])
    with pytest.raises(ValueError):
        st.cost_sensitivity(trades, cost_multipliers=[float("nan")])
    with pytest.raises(ValueError):
        st.cost_sensitivity(trades, cost_multipliers=[])
    with pytest.raises(TypeError):
        st.cost_sensitivity(trades, cost_multipliers=["2x"])  # type: ignore[list-item]


def test_malformed_trade_raises() -> None:
    bad = [Tr(r_multiple=float("nan"))]
    with pytest.raises(ValueError):
        st.cost_sensitivity(bad)
    bad0 = [Tr(contracts=0)]
    with pytest.raises(ValueError):
        st.cost_sensitivity(bad0)
