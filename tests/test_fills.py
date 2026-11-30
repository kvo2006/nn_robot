"""Tests for ``nn_robot.backtest.fills`` (backtest-engine.md sections 3/9).

Pure numeric fixtures only; the golden numbers reuse the Si economics from
backtest-engine.md section 9 (price 82 525, money_per_point = 1, tier 0.040%,
BUYSELLFEE 3.81): cash_round = 73.64, c_R_cash(1%) = 73.64 / 825.25 =
0.089233565586..., so net_rub(A: r=+1.70) = 1329.285, net_rub(B: -1.00) =
-898.890, net_rub(C: 0.00) = -73.64.
"""
from __future__ import annotations

import math

import pytest

from nn_robot.backtest import fills

SI_PRICE = 82_525.0
SI_SL_DIST = 825.25
C_R_CASH_GOLD = 73.64 / SI_SL_DIST  # 0.089233565586...


# ---------------------------------------------------------------------------
# money_to_rub: points -> rubles (spec section 3 / 2.2)
# ---------------------------------------------------------------------------

def test_money_to_rub_si() -> None:
    """Si: money_per_point=1 -> notional == entry, sl distance == |entry-sl|."""
    notional, sl_dist = fills.money_to_rub(82_525.0, 81_699.75, 1.0)
    assert notional == pytest.approx(82_525.0, rel=1e-12)
    assert sl_dist == pytest.approx(825.25, rel=1e-12)


def test_money_to_rub_long_vs_short_symmetric() -> None:
    """Distance is |entry-sl| so long and short entries agree on 1R in rub."""
    _, long_dist = fills.money_to_rub(82_525.0, 81_699.75, 1.0)
    _, short_dist = fills.money_to_rub(82_525.0, 83_350.25, 1.0)  # same ~1%
    assert long_dist == pytest.approx(short_dist, rel=1e-12)


def test_money_to_rub_multi_contract_sizes() -> None:
    """CNYRUBF/USDRUBF: money_per_point=1000 -> rubles = points * 1000."""
    notional, sl_dist = fills.money_to_rub(21.5, 20.5, 1000.0)
    assert notional == pytest.approx(21_500.0, rel=1e-12)
    assert sl_dist == pytest.approx(1_000.0, rel=1e-12)
    # IMOEXF: money_per_point=10.
    notional2, _ = fills.money_to_rub(3_100.0, 3_050.0, 10.0)
    assert notional2 == pytest.approx(31_000.0, rel=1e-12)


# ---------------------------------------------------------------------------
# net_r_from_raw: gross R minus cash in R-share terms (spec 3/9, ADR-0010)
# ---------------------------------------------------------------------------

def test_net_r_from_raw_golden() -> None:
    """net_R = r_multiple - c_R_cash for the three golden trades."""
    assert fills.net_r_from_raw(1.70, C_R_CASH_GOLD) == pytest.approx(
        1.70 - C_R_CASH_GOLD, rel=1e-12
    )
    assert fills.net_r_from_raw(-1.00, C_R_CASH_GOLD) == pytest.approx(
        -1.00 - C_R_CASH_GOLD, rel=1e-12
    )
    assert fills.net_r_from_raw(0.00, C_R_CASH_GOLD) == pytest.approx(
        -C_R_CASH_GOLD, rel=1e-12
    )


def test_net_r_from_raw_zero_cash() -> None:
    """Zero cash cost (fee-free fixture) leaves net_R == r_multiple."""
    assert fills.net_r_from_raw(1.70, 0.0) == pytest.approx(1.70, rel=1e-12)


# ---------------------------------------------------------------------------
# trade_pnl: net R -> net rubles (spec sections 3/9)
# ---------------------------------------------------------------------------

def test_trade_pnl_golden_si() -> None:
    """A(+1.70): ~1329.28; B(-1.00): ~-898.89; C(0.00): exactly -73.64."""
    assert fills.trade_pnl(1.70 - C_R_CASH_GOLD, SI_SL_DIST, 1) == pytest.approx(
        1329.28, abs=0.01
    )
    assert fills.trade_pnl(-1.00 - C_R_CASH_GOLD, SI_SL_DIST, 1) == pytest.approx(
        -898.89, abs=0.01
    )
    assert fills.trade_pnl(0.00 - C_R_CASH_GOLD, SI_SL_DIST, 1) == pytest.approx(
        -73.64, rel=1e-9
    )


def test_trade_pnl_equals_gross_minus_cash() -> None:
    """net_rub = net_R * sl_dist = r*sl_dist - cash (no double count)."""
    r = 1.70
    net_rub = fills.trade_pnl(r - C_R_CASH_GOLD, SI_SL_DIST, 1)
    assert net_rub == pytest.approx(r * SI_SL_DIST - 73.64, rel=1e-9)


def test_trade_pnl_scales_with_contracts() -> None:
    """2 and 3 contracts multiply the single-contract ruble P&L."""
    base = fills.trade_pnl(1.70 - C_R_CASH_GOLD, SI_SL_DIST, 1)
    for n in (2, 3, 5):
        assert fills.trade_pnl(1.70 - C_R_CASH_GOLD, SI_SL_DIST, n) == pytest.approx(
            n * base, rel=1e-12
        )


# ---------------------------------------------------------------------------
# Guards (fail-fast, costs.py/_require_* style)
# ---------------------------------------------------------------------------

def test_money_to_rub_input_guards() -> None:
    with pytest.raises(ValueError):
        fills.money_to_rub(-82_525.0, 81_699.75, 1.0)
    with pytest.raises(ValueError):
        fills.money_to_rub(0.0, 81_699.75, 1.0)
    with pytest.raises(ValueError):
        fills.money_to_rub(82_525.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        fills.money_to_rub(82_525.0, 81_699.75, 0.0)
    with pytest.raises(TypeError):
        fills.money_to_rub("82_525", 81_699.75, 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        fills.money_to_rub(float("nan"), 81_699.75, 1.0)


def test_trade_pnl_input_guards() -> None:
    with pytest.raises(ValueError):
        fills.trade_pnl(1.0, 0.0, 1)
    with pytest.raises(ValueError):
        fills.trade_pnl(1.0, -5.0, 1)
    with pytest.raises(ValueError):
        fills.trade_pnl(1.0, 825.25, 0)
    with pytest.raises(TypeError):
        fills.trade_pnl(1.0, 825.25, 2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        fills.trade_pnl(float("inf"), 825.25, 1)
    # negative net_R is legal (a loss), must not raise.
    assert fills.trade_pnl(-2.0, 100.0, 1) == pytest.approx(-200.0, rel=1e-12)


def test_net_r_from_raw_guards() -> None:
    with pytest.raises(ValueError):
        fills.net_r_from_raw(1.0, -0.01)  # negative cash share is garbage
    with pytest.raises(TypeError):
        fills.net_r_from_raw("x", 0.1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        fills.net_r_from_raw(float("nan"), 0.1)
    # zero and positive cash share are fine.
    fills.net_r_from_raw(1.0, 0.0)
    fills.net_r_from_raw(1.0, 0.09)
