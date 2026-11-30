"""Tests for ``nn_robot.backtest.costs`` (cost-model.md section 7, ADR-0010).

Pure numeric fixtures only -- no network, no tokens, no data lake. The module
defaults are pinned to configs/costs.yaml + configs/risk.yaml (only read-only
YAML reads here, never in the model itself).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from nn_robot.backtest.costs import CostModel, CostsConfig

ROOT = Path(__file__).resolve().parents[1]
COSTS_YAML = ROOT / "configs" / "costs.yaml"
RISK_YAML = ROOT / "configs" / "risk.yaml"

# Golden Si fixture (cost-model.md section 5; plan section 2.3, 2026-11-28).
SI_PRICE = 82_525.0
SI_FEE = 3.81
# sl_pct -> sl_distance_rub for Si (price * sl_pct/100).
_SL_DIST = {0.5: 412.625, 1.0: 825.25, 1.5: 1237.875, 2.0: 1650.5, 3.0: 2475.75}
# c_R_cash from the plan (section 2.3), tolerance abs 1e-3.
_PLAN_C_R_CASH = {0.5: 0.178, 1.0: 0.089, 1.5: 0.059, 2.0: 0.044, 3.0: 0.030}
# Full c_R (cash + slippage), plan-original "~" values.
_PLAN_C_R_FULL = {0.5: 0.418, 1.0: 0.209, 1.5: 0.140, 2.0: 0.105, 3.0: 0.070}
_ABS_TOL = 1e-3
_RTOL = 1e-9


def golden_si_cases() -> list[tuple[float, float, float, float]]:
    """Golden Si table: (sl_pct, sl_distance_rub, plan c_R_cash, plan c_R_full)."""
    return [
        (sl, _SL_DIST[sl], _PLAN_C_R_CASH[sl], _PLAN_C_R_FULL[sl])
        for sl in (0.5, 1.0, 1.5, 2.0, 3.0)
    ]


# ---------------------------------------------------------------------------
# 1. Broker commission tiers + additional list (section 2, 3)
# ---------------------------------------------------------------------------


def test_defaults_match_costs_yaml() -> None:
    """Model defaults == configs/costs.yaml (must not drift apart)."""
    import yaml

    y = yaml.safe_load(COSTS_YAML.read_text(encoding="utf-8"))
    fut = y["broker"]["futures_commission"]
    tiers = fut["tiers_daily_turnover_rub"]
    slip = y["slippage"]
    risk = yaml.safe_load(RISK_YAML.read_text(encoding="utf-8"))["risk"]

    cfg = CostsConfig()
    assert cfg.charge_per_side is True
    assert cfg.monthly_fee_rub == y["broker"]["monthly_fee_rub"] == 390.0
    assert (cfg.tier_1_up_to_rub, cfg.tier_1_pct) == (tiers[0]["up_to"], tiers[0]["pct"])
    assert (cfg.tier_2_up_to_rub, cfg.tier_2_pct) == (tiers[1]["up_to"], tiers[1]["pct"])
    assert cfg.tier_3_pct == tiers[2]["pct"]
    assert cfg.additional_list_pct == fut["additional_list_pct"] == 0.080
    assert cfg.exchange_fee_source == y["exchange"]["fee_source"] == "moex_iss"
    assert cfg.exchange_fee_column == y["exchange"]["column"] == "BUYSELLFEE"
    assert (cfg.entry_bps, cfg.stop_market_bps, cfg.tp_limit_bps) == (
        slip["entry_bps"],
        slip["stop_market_bps"],
        slip["tp_limit_bps"],
    )
    assert cfg.stress_multiplier == slip["stress_multiplier"] == 2.0
    assert cfg.max_cost_r == risk["max_cost_r"] == 0.10


def test_tier_pct_boundaries() -> None:
    """0.040% <= 5M, 0.030% in (5M, 10M], 0.025% > 10M."""
    m = CostModel()
    assert m.tier_pct(0.0) == 0.040
    assert m.tier_pct(5_000_000.0) == 0.040          # boundary: <= 5M
    assert m.tier_pct(5_000_000.01) == 0.030
    assert m.tier_pct(10_000_000.0) == 0.030         # boundary: exactly 10M
    assert m.tier_pct(10_000_000.01) == 0.025
    assert m.tier_pct(1e12) == 0.025


def test_commission_side_rub_tiers() -> None:
    """% -> RUB conversion per tier and additional list."""
    m = CostModel()
    assert m.commission_side_rub(100_000.0, 5_000_000.0) == pytest.approx(40.0)
    assert m.commission_side_rub(100_000.0, 10_000_000.0) == pytest.approx(30.0)
    assert m.commission_side_rub(100_000.0, 10_000_000.01) == pytest.approx(25.0)
    # Additional list -> 0.080% regardless of turnover.
    assert m.commission_side_rub(
        100_000.0, 1_000.0, additional_list=True
    ) == pytest.approx(80.0)
    assert m.commission_side_rub(
        100_000.0, 1e12, additional_list=True
    ) == pytest.approx(80.0)


def test_tier_validation() -> None:
    """Non-increasing pct / ordered boundaries are enforced."""
    with pytest.raises(ValueError):
        CostsConfig(tier_1_pct=0.020, tier_2_pct=0.030)
    with pytest.raises(ValueError):
        CostsConfig(tier_1_up_to_rub=10_000_000, tier_2_up_to_rub=5_000_000)
    with pytest.raises(ValueError):
        CostsConfig(monthly_fee_rub=-1.0)
    with pytest.raises(ValueError):
        CostsConfig(entry_bps=-1.0)


# ---------------------------------------------------------------------------
# 2. Exchange fee (BUYSELLFEE): per side, x contracts
# ---------------------------------------------------------------------------


def test_exchange_side_round_rub() -> None:
    m = CostModel()
    fee = 3.81
    # Per side for 1 contract.
    assert m.exchange_side_rub(fee, 1) == pytest.approx(3.81)
    # Round-trip cash component for 1 contract: 2 * fee.
    bd = m.breakdown(
        notional=82_525.0,
        daily_turnover=5_000_000.0,
        buy_sell_fee=fee,
        sl_distance_rub=825.25,
        contracts=1,
    )
    assert bd.exchange_round_rub == pytest.approx(2 * 3.81)


def test_exchange_fee_scales_with_contracts() -> None:
    m = CostModel()
    for n in (2, 3, 5):
        bd = m.breakdown(
            notional=82_525.0,
            daily_turnover=5_000_000.0,
            buy_sell_fee=3.81,
            sl_distance_rub=825.25,
            contracts=n,
        )
        assert bd.exchange_round_rub == pytest.approx(2 * 3.81 * n, abs=1e-9)
        assert bd.commission_round_rub == pytest.approx(2 * 33.01 * n, abs=1e-9)


# ---------------------------------------------------------------------------
# 3. Slippage: entry/stop/tp, round-trip, stress x2 only to slippage
# ---------------------------------------------------------------------------


def test_slippage_round_and_components() -> None:
    m = CostModel()
    # entry 2 bps + stop 10 bps on notional; tp limit = 0 bps.
    assert m.slippage_round_rub(82_525.0, 1) == pytest.approx(99.03)
    assert m.slippage_round_rub(82_525.0, 3) == pytest.approx(99.03 * 3)
    cfg = CostsConfig()
    assert cfg.entry_bps == 2.0 and cfg.stop_market_bps == 10.0 and cfg.tp_limit_bps == 0.0
    # Round-trip (cash) = commission + exchange; full adds slippage round-trip.
    bd = m.breakdown(
        notional=82_525.0,
        daily_turnover=5_000_000.0,
        buy_sell_fee=3.81,
        sl_distance_rub=825.25,
    )
    assert bd.slippage_round_rub == pytest.approx(99.03)
    assert bd.total_cash_round_rub == pytest.approx(73.64)
    assert bd.total_full_round_rub == pytest.approx(73.64 + 99.03)


def test_stress_applies_x2_only_to_slippage() -> None:
    m = CostModel()
    bd = m.breakdown(
        notional=82_525.0,
        daily_turnover=5_000_000.0,
        buy_sell_fee=3.81,
        sl_distance_rub=825.25,
    )
    stress_numer = bd.total_cash_round_rub + 2.0 * bd.slippage_round_rub
    assert bd.stress_c_R == pytest.approx(stress_numer / 825.25, rel=_RTOL)
    # cash component unchanged, only slippage doubled.
    assert bd.stress_c_R != pytest.approx(bd.c_R, abs=1e-12)


# ---------------------------------------------------------------------------
# 4. Golden Si table (cost-model.md section 5, plan section 2.3)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "sl_pct,sl_dist,c_r_cash_plan,c_r_full_plan", golden_si_cases()
)
def test_golden_si_c_r_cash(
    sl_pct: float, sl_dist: float, c_r_cash_plan: float, c_r_full_plan: float
) -> None:
    """c_R_cash matches plan within abs 1e-3; formula 2*(33.01+3.81)/sl_dist rtol 1e-9."""
    m = CostModel()
    bd = m.breakdown(
        notional=SI_PRICE,
        daily_turnover=5_000_000.0,   # <= 5M -> 0.040% tier
        buy_sell_fee=SI_FEE,
        sl_distance_rub=sl_dist,
    )
    # (a) plan numbers, abs 1e-3.
    assert bd.c_R_cash == pytest.approx(c_r_cash_plan, abs=_ABS_TOL)
    # (b) exact formula 2*(33.01 + 3.81)/sl_dist, rtol 1e-9.
    expected = 2.0 * (33.01 + 3.81) / sl_dist
    assert bd.c_R_cash == pytest.approx(expected, rel=_RTOL)


@pytest.mark.parametrize(
    "sl_pct,sl_dist,c_r_cash_plan,c_r_full_plan", golden_si_cases()
)
def test_golden_si_full_and_stress(
    sl_pct: float, sl_dist: float, c_r_cash_plan: float, c_r_full_plan: float
) -> None:
    """Full c_R (cash + slippage) and stress_c_R = cash + 2*slippage."""
    m = CostModel()
    bd = m.breakdown(
        notional=SI_PRICE,
        daily_turnover=5_000_000.0,
        buy_sell_fee=SI_FEE,
        sl_distance_rub=sl_dist,
    )
    assert bd.c_R == pytest.approx(c_r_full_plan, abs=_ABS_TOL)
    cash = bd.total_cash_round_rub
    slip = bd.slippage_round_rub
    assert bd.stress_c_R == pytest.approx((cash + 2.0 * slip) / sl_dist, rel=_RTOL)
    # money-level sanity from the plan.
    assert bd.total_cash_round_rub == pytest.approx(73.64, rel=_RTOL)
    assert bd.slippage_round_rub == pytest.approx(99.03, rel=_RTOL)
    assert bd.total_full_round_rub == pytest.approx(172.67, rel=_RTOL)


# ---------------------------------------------------------------------------
# 5. rule_ok: c_R <= max_cost_r (0.10)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("sl_pct,sl_dist,c_r_cash_plan,c_r_full_plan", golden_si_cases())
def test_rule_ok_threshold(
    sl_pct: float, sl_dist: float, c_r_cash_plan: float, c_r_full_plan: float
) -> None:
    m = CostModel()
    bd = m.breakdown(
        notional=SI_PRICE,
        daily_turnover=5_000_000.0,
        buy_sell_fee=SI_FEE,
        sl_distance_rub=sl_dist,
    )
    if sl_pct <= 2.0:
        assert bd.rule_ok is False
    else:
        assert bd.rule_ok is True


def test_rule_ok_exact_boundary() -> None:
    """c_R exactly at max_cost_r -> allowed (<=)."""
    # No slippage so full c_R == cash c_R; cash round = 2 * 100k * 0.04/100 = 80.
    m = CostModel(CostsConfig(entry_bps=0.0, stop_market_bps=0.0))
    bd = m.breakdown(
        notional=100_000.0,
        daily_turnover=5_000_000.0,
        buy_sell_fee=0.0,
        sl_distance_rub=800.0,
    )
    assert bd.c_R == pytest.approx(0.10, rel=_RTOL)
    assert bd.rule_ok is True
    # One ruble tighter -> c_R > 0.10 -> forbidden.
    bd_loose = m.breakdown(
        notional=100_000.0,
        daily_turnover=5_000_000.0,
        buy_sell_fee=0.0,
        sl_distance_rub=799.0,
    )
    assert bd_loose.c_R > 0.10 and bd_loose.rule_ok is False


# ---------------------------------------------------------------------------
# 6. c_R invariance w.r.t. contracts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("contracts", [1, 2, 3, 5])
def test_c_r_invariant_to_contracts(contracts: int) -> None:
    m = CostModel()
    base = m.breakdown(
        notional=60_000.0,
        daily_turnover=3_000_000.0,
        buy_sell_fee=2.5,
        sl_distance_rub=1500.0,
        contracts=1,
    )
    multi = m.breakdown(
        notional=60_000.0,
        daily_turnover=3_000_000.0,
        buy_sell_fee=2.5,
        sl_distance_rub=1500.0,
        contracts=contracts,
    )
    assert multi.c_R_cash == pytest.approx(base.c_R_cash, rel=_RTOL)
    assert multi.c_R == pytest.approx(base.c_R, rel=_RTOL)
    assert multi.stress_c_R == pytest.approx(base.stress_c_R, rel=_RTOL)
    assert multi.total_full_round_rub == pytest.approx(contracts * base.total_full_round_rub, rel=_RTOL)


# ---------------------------------------------------------------------------
# 7. Determinism: identical repeated calls, no I/O in the model
# ---------------------------------------------------------------------------


def test_determinism() -> None:
    m = CostModel()
    kwargs = dict(
        notional=82_525.0,
        daily_turnover=6_000_000.0,
        buy_sell_fee=3.81,
        sl_distance_rub=1237.875,
        contracts=2,
    )
    b1 = m.breakdown(**kwargs)
    b2 = m.breakdown(**kwargs)
    assert b1.model_dump() == b2.model_dump()
    # Pure functions: no stateful mutation between calls.
    assert m.tier_pct(1_000_000.0) == 0.040
    assert m.tier_pct(6_000_000.0) == 0.030


# ---------------------------------------------------------------------------
# 8. MED fixes (VER-20261130-005): max_cost_r from risk.yaml, tier_pct guard
# ---------------------------------------------------------------------------


def test_from_yaml_loads_max_cost_r_from_risk_yaml() -> None:
    """Loader must mirror risk.yaml -- the filter threshold cannot drift (MED).

    Regression for A2: from_yaml previously kept the hard-coded default,
    so a later change of ``risk.yaml max_cost_r`` would not reach the
    tradability filter.
    """
    import yaml

    risk = yaml.safe_load(RISK_YAML.read_text(encoding="utf-8"))["risk"]
    cfg = CostsConfig.from_yaml()
    assert cfg.max_cost_r == risk["max_cost_r"] == 0.10
    # Explicit constructor default stays in sync, too.
    assert CostsConfig().max_cost_r == risk["max_cost_r"]


def test_tier_pct_rejects_non_finite() -> None:
    """NaN/lnf turnover must fail loudly, never fall to the cheapest tier (MED)."""
    m = CostModel()
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            m.tier_pct(bad)


def test_tier_pct_rejects_negative_and_non_numeric() -> None:
    m = CostModel()
    with pytest.raises(ValueError):
        m.tier_pct(-100.0)
    with pytest.raises(TypeError):
        m.tier_pct("5M")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 9. MED (A4): input guards -- garbage must never pass the tradability filter
# ---------------------------------------------------------------------------


def test_breakdown_rejects_nonpositive_inputs() -> None:
    """Negative/zero money inputs must fail loudly, never yield rule_ok=True.

    Regression for A4: notional=-82525 previously produced c_R<0 with
    rule_ok=True (non-conservative) -- a garbage trade would pass the filter.
    """
    m = CostModel()
    with pytest.raises(ValueError):
        m.breakdown(notional=-82_525.0, daily_turnover=5e6, buy_sell_fee=3.81, sl_distance_rub=825.25)
    with pytest.raises(ValueError):
        m.breakdown(notional=0.0, daily_turnover=5e6, buy_sell_fee=3.81, sl_distance_rub=825.25)
    with pytest.raises(ValueError):
        m.breakdown(notional=82_525.0, daily_turnover=5e6, buy_sell_fee=3.81, sl_distance_rub=0.0)
    with pytest.raises(ValueError):
        m.breakdown(notional=82_525.0, daily_turnover=5e6, buy_sell_fee=-1.0, sl_distance_rub=825.25)
    with pytest.raises(ValueError):
        m.breakdown(notional=82_525.0, daily_turnover=5e6, buy_sell_fee=3.81, sl_distance_rub=825.25, contracts=0)
    with pytest.raises(TypeError):
        m.breakdown(notional=82_525.0, daily_turnover=5e6, buy_sell_fee=3.81, sl_distance_rub=825.25, contracts=2.5)
    # NaN notional / sl distance must not silently pass.
    with pytest.raises(ValueError):
        m.breakdown(notional=float("nan"), daily_turnover=5e6, buy_sell_fee=3.81, sl_distance_rub=825.25)
    with pytest.raises(ValueError):
        m.breakdown(notional=82_525.0, daily_turnover=5e6, buy_sell_fee=3.81, sl_distance_rub=float("inf"))


def test_component_input_guards() -> None:
    m = CostModel()
    with pytest.raises(ValueError):
        m.commission_side_rub(-100_000.0, 5e6)
    with pytest.raises(ValueError):
        m.slippage_round_rub(0.0, 1)
    with pytest.raises(ValueError):
        m.exchange_side_rub(-3.81, 1)
    with pytest.raises(ValueError):
        m.exchange_side_rub(3.81, 0)
    with pytest.raises(TypeError):
        m.exchange_side_rub(3.81, 2.5)
    # Valid edge cases still work: zero fee (no exchange fee), 1 contract.
    assert m.exchange_side_rub(0.0, 1) == 0.0
