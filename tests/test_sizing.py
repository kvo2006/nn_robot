"""Tests for ``nn_robot.backtest.sizing`` (cost-model.md §6/§7, risk.yaml).

Pure-function tests: no network, no tokens, no I/O at call time. ``risk.yaml``
is read read-only once to pin the module defaults to the config (spec §7.1:
"assert сходимость с configs/risk.yaml"), the same pattern as
``tests/test_split.py``.

Golden values are taken from cost-model.md §6 (Si, 2026-11-28): GO SiZ6 =
12631.31, price 82525 -> sl_distance 1% = 825.25, risk 0.4% of 250k = 1000.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from nn_robot.backtest import sizing as sz

ROOT = Path(__file__).resolve().parents[1]
RISK_YAML = ROOT / "configs" / "risk.yaml"

# Golden Si fixture (cost-model.md §5/§6).
GO = 12631.31        # SiZ6 initial margin (ISS securities)
EQUITY = 250_000.0   # planned account equity
SL_1PCT = 825.25     # 1% SL distance on a 82525 Si contract


def _risk_yaml() -> dict:
    with RISK_YAML.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)["risk"]


# ---------------------------------------------------------------------------
# defaults pinned to configs/risk.yaml
# ---------------------------------------------------------------------------


def test_config_defaults_match_risk_yaml() -> None:
    """SizingConfig defaults must equal the ``risk:`` block of risk.yaml."""
    cfg = sz.SizingConfig()
    risk = _risk_yaml()
    assert cfg.risk_per_trade_pct == pytest.approx(
        float(risk["risk_per_trade_pct"])
    )
    assert cfg.margin_utilization_max_pct == pytest.approx(
        float(risk["margin_utilization_max_pct"])
    )
    assert cfg.min_go_buffer_x == pytest.approx(
        float(risk["min_go_buffer_x"])
    )
    # module-level defaults mirror the pydantic config
    assert sz.DEFAULT_RISK_PER_TRADE_PCT == pytest.approx(cfg.risk_per_trade_pct)
    assert sz.DEFAULT_MARGIN_UTILIZATION_MAX_PCT == pytest.approx(
        cfg.margin_utilization_max_pct
    )
    assert sz.DEFAULT_MIN_GO_BUFFER_X == pytest.approx(cfg.min_go_buffer_x)


# ---------------------------------------------------------------------------
# §7 test_sizing 1 -- 0.4% risk, floor, boundary
# ---------------------------------------------------------------------------


def test_risk_rub_point_four_percent() -> None:
    """risk_rub(250k, 0.4%) = 1000; linear in equity and in pct."""
    assert sz.risk_rub(EQUITY) == pytest.approx(1000.0)
    assert sz.risk_rub(EQUITY, 0.40) == pytest.approx(1000.0)
    assert sz.risk_rub(125_000.0, 0.40) == pytest.approx(500.0)
    assert sz.risk_rub(EQUITY, 0.80) == pytest.approx(2000.0)


def test_contracts_floor_one() -> None:
    """floor(1000 / 825.25) = 1 contract; no reason on success."""
    c, reason = sz.contracts_for_risk(EQUITY, SL_1PCT)
    assert c == 1
    assert reason is None


def test_contracts_floor_multi() -> None:
    """floor(1000 / 200) = 5 whole contracts."""
    assert sz.contracts_for_risk(EQUITY, 200.0) == (5, None)


def test_contracts_boundary_risk_equals_sl() -> None:
    """Boundary risk_rub == sl_distance_rub -> exactly 1 contract."""
    sl = 1000.0
    assert sz.risk_rub(EQUITY) == pytest.approx(sl)
    c, reason = sz.contracts_for_risk(EQUITY, sl)
    assert c == 1
    assert reason is None


# ---------------------------------------------------------------------------
# §7 test_sizing 2 -- floor: risk budget can't fit one contract
# ---------------------------------------------------------------------------


def test_floor_zero_with_reason() -> None:
    """1000 < 1200 -> (0, reason); reason carries the numbers."""
    c, reason = sz.contracts_for_risk(EQUITY, 1200.0)
    assert c == 0
    assert isinstance(reason, str) and len(reason) > 0
    assert reason.startswith("risk_budget_below_one_contract:")
    # non-empty digit content requested by §6 ("не молчаливый 0")
    assert any(ch.isdigit() for ch in reason)
    assert "1000" in reason and "1200" in reason


# ---------------------------------------------------------------------------
# §7 test_sizing 3 -- margin (GO) utilization and free buffer
# ---------------------------------------------------------------------------


def test_go_check_ok() -> None:
    """go_ok at GO=12631.31, equity=250k: util 5.05% <= 35%, buffer ok."""
    ok, reason = sz.go_check(1, GO, EQUITY)
    assert ok is True
    assert reason is None
    # manual numbers from cost-model.md §6
    assert GO <= 0.35 * EQUITY                  # 12 631.31 <= 87 500
    assert EQUITY - GO >= 2.5 * GO              # 237 368.69 >= 31 578.275


def test_go_check_utilization_cap() -> None:
    """n=7 -> 88419.17 > 87500 (35% of 250k): utilization blocks."""
    ok, reason = sz.go_check(7, GO, EQUITY)
    assert ok is False
    assert isinstance(reason, str) and reason.startswith("go_utilization:")
    assert any(ch.isdigit() for ch in reason)
    # sanity: the message quotes the actual figures
    assert str(7 * GO) in reason or f"{7 * GO:.4f}" in reason


def test_go_check_buffer() -> None:
    """n=6 util 30.3% passes but free funds < 2.5 * GO -> buffer blocks."""
    ok, reason = sz.go_check(6, GO, EQUITY)
    assert ok is False
    assert isinstance(reason, str) and reason.startswith("go_buffer:")
    assert any(ch.isdigit() for ch in reason)


def test_contracts_for_risk_go_blocks() -> None:
    """GO passed in: n=7 -> floor(1000/140) blocked by utilization."""
    c, reason = sz.contracts_for_risk(EQUITY, 140.0, go_per_contract=GO)
    assert c == 0
    assert isinstance(reason, str) and reason.startswith("go_utilization:")


def test_contracts_for_risk_go_buffer_blocks() -> None:
    """n=6 -> floor(1000/160) util passes but buffer blocks."""
    c, reason = sz.contracts_for_risk(EQUITY, 160.0, go_per_contract=GO)
    assert c == 0
    assert isinstance(reason, str) and reason.startswith("go_buffer:")


def test_contracts_for_risk_with_go_ok() -> None:
    """With GO given, the golden 1-contract sizing still passes."""
    c, reason = sz.contracts_for_risk(EQUITY, SL_1PCT, go_per_contract=GO)
    assert c == 1
    assert reason is None


# ---------------------------------------------------------------------------
# §7 test_sizing 4 -- golden Si (cost-model.md §6)
# ---------------------------------------------------------------------------


def test_golden_si_equity_min() -> None:
    """equity_min(825.25, 0.4%) == 206312.5 (plan "~206 000 ₽"), ±1e-9."""
    assert sz.equity_min_for_contract(SL_1PCT, 0.40) == pytest.approx(
        206312.5, rel=1e-9, abs=1e-9
    )


def test_golden_si_contracts() -> None:
    """contracts(250k, 825.25) == 1."""
    assert sz.contracts_for_risk(EQUITY, SL_1PCT) == (1, None)


def test_golden_si_go() -> None:
    """go_check(1, 12631.31, 250k) == (True, None)."""
    assert sz.go_check(1, GO, EQUITY) == (True, None)


def test_golden_si_manual_numbers() -> None:
    """Explicit §6 numbers: 12631.31 <= 87500; 237368.69 >= 31578.275."""
    ok, _ = sz.go_check(1, GO, EQUITY)
    assert ok is True
    assert 12631.31 <= 87500.0
    assert pytest.approx(EQUITY - GO) == 237368.69
    assert pytest.approx(2.5 * GO) == 31578.275
    assert EQUITY - GO >= 2.5 * GO


# ---------------------------------------------------------------------------
# SizingResult wrapper + determinism + input validation
# ---------------------------------------------------------------------------


def test_size_position_result() -> None:
    res = sz.size_position(EQUITY, SL_1PCT, go_per_contract=GO)
    assert isinstance(res, sz.SizingResult)
    assert res.contracts == 1
    assert res.ok is True and res.reason is None
    assert res.risk_rub == pytest.approx(1000.0)
    assert res.sl_distance_rub == pytest.approx(SL_1PCT)
    assert res.go_usage_rub == pytest.approx(GO)
    assert res.equity == pytest.approx(EQUITY)


def test_size_position_blocked() -> None:
    res = sz.size_position(EQUITY, 1200.0)
    assert res.contracts == 0
    assert res.ok is False
    assert res.reason is not None
    assert res.go_usage_rub is None  # no GO check -> no usage recorded


def test_determinism_repeated_calls() -> None:
    """Repeated calls return identical values (pure functions, §7 item 7)."""
    calls = [
        lambda: sz.contracts_for_risk(EQUITY, SL_1PCT, go_per_contract=GO),
        lambda: sz.contracts_for_risk(EQUITY, SL_1PCT),
        lambda: sz.contracts_for_risk(EQUITY, 140.0, go_per_contract=GO),
        lambda: sz.equity_min_for_contract(SL_1PCT, 0.40),
        lambda: sz.go_check(1, GO, EQUITY),
        lambda: sz.size_position(EQUITY, SL_1PCT),
    ]
    first = [c() for c in calls]
    for _ in range(3):
        assert [c() for c in calls] == first
    # frozen dataclass -> SizingResult instances compare by value
    assert sz.size_position(EQUITY, SL_1PCT) == sz.size_position(EQUITY, SL_1PCT)


def test_invalid_inputs_raise() -> None:
    """Non-positive / non-finite inputs fail loudly (not silent)."""
    for bad in (-1.0, 0.0, float("nan"), float("inf")):
        with pytest.raises((ValueError, TypeError)):
            sz.risk_rub(bad, 0.40)
    with pytest.raises(ValueError):
        sz.contracts_for_risk(EQUITY, 0.0)
    with pytest.raises(ValueError):
        sz.equity_min_for_contract(-SL_1PCT, 0.40)
    with pytest.raises(ValueError):
        sz.go_check(1, 0.0, EQUITY)
    with pytest.raises(ValueError):
        sz.go_check(-1, GO, EQUITY)
