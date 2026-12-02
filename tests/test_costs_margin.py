"""ADR-0018: комиссия от ГО (margin) — юнит-тесты базы издержек."""
from __future__ import annotations

from pathlib import Path

import pytest

from nn_robot.backtest.costs import CostModel, CostsConfig

ROOT = Path(__file__).resolve().parents[1]
COSTS_YAML = ROOT / "configs" / "costs.yaml"


def test_from_yaml_uses_margin_basis() -> None:
    """costs.yaml включает маржинальную базу (факт по истории операций)."""
    cfg = CostsConfig.from_yaml(COSTS_YAML)
    assert cfg.commission_basis == "margin"


def test_commission_from_margin() -> None:
    """0.040% от ГО: Si ГО 12 631,31 -> 5.05 ₽ за сторону (не 33 ₽ от нотионала)."""
    m = CostModel(CostsConfig(commission_basis="margin"))
    comm = m.commission_side_rub(
        notional_per_contract=82_525.0, daily_turnover_rub=5e6,
        margin_per_contract=12_631.31)
    assert comm == pytest.approx(12_631.31 * 0.040 / 100.0)
    assert comm == pytest.approx(5.05, abs=0.01)


def test_margin_basis_requires_margin() -> None:
    m = CostModel(CostsConfig(commission_basis="margin"))
    with pytest.raises(ValueError, match="margin_per_contract"):
        m.commission_side_rub(82_525.0, 5e6)
    with pytest.raises(ValueError, match="margin_per_contract"):
        m.breakdown(notional=82_525.0, daily_turnover=5e6, buy_sell_fee=3.81,
                    sl_distance_rub=825.25)


def test_margin_basis_lowers_c_r() -> None:
    """c_R с базой ГО ниже, чем с базой нотионала (ГО/нотионал < 1)."""
    kwargs = dict(notional=82_525.0, daily_turnover=5e6, buy_sell_fee=3.81,
                  sl_distance_rub=825.25)
    legacy = CostModel(CostsConfig(commission_basis="notional")).breakdown(**kwargs)
    margin = CostModel(CostsConfig(commission_basis="margin")).breakdown(
        **kwargs, margin_per_contract=12_631.31)
    assert margin.total_cash_round_rub < legacy.total_cash_round_rub
    assert margin.c_R < legacy.c_R
    # ГО/нотионал ~0.153 -> комиссионная часть падает, slippage не меняется
    assert margin.slippage_round_rub == legacy.slippage_round_rub


def test_margin_basis_deterministic() -> None:
    m = CostModel(CostsConfig(commission_basis="margin"))
    a = m.breakdown(notional=82_525.0, daily_turnover=5e6, buy_sell_fee=3.81,
                    sl_distance_rub=825.25, margin_per_contract=12_631.31)
    b = m.breakdown(notional=82_525.0, daily_turnover=5e6, buy_sell_fee=3.81,
                    sl_distance_rub=825.25, margin_per_contract=12_631.31)
    assert a == b


def test_families_yaml_has_go_ratio() -> None:
    """go_ratio присутствует у всех семейств (нужен для margin-базы)."""
    import yaml

    fam = yaml.safe_load((ROOT / "configs" / "contract_families.yaml").read_text(
        encoding="utf-8"))["families"]
    assert fam, "families must not be empty"
    for name, params in fam.items():
        assert "go_ratio" in params, name
        assert 0.0 < float(params["go_ratio"]) < 1.0, name
