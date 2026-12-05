"""Тесты read-only статистики цели (PLAN-20261206 §0): чистые формулы + регрессия на карте."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nn_robot.backtest.target_stats import (
    ev_at_lift,
    expectancy_required,
    fairness,
    lift_required,
    required_lift_for_money,
    side_accuracy_required,
    side_base_from_accuracy,
    side_year_table,
    summarize_cells,
)

ROOT = Path(__file__).resolve().parents[1]
ECON = ROOT / "reports" / "touch-grid-RUN-20261205-touchgrid1-econ.json"


def test_fairness_identity_makes_ev_equal_lift_minus_one() -> None:
    # F ≈ 0.98 в рабочей области ⇒ EV ≈ L − 1 (±0.02 на единицу лифта)
    assert fairness(0.3893, 1.5367) == pytest.approx(0.9876, abs=1e-4)
    assert ev_at_lift(0.3893, 1.5367, 1.20) == pytest.approx(0.1851, abs=1e-3)
    assert ev_at_lift(0.3893, 1.5367, 1.75) == pytest.approx(0.7283, abs=1e-3)


def test_expectancy_ladder_matches_plan_table() -> None:
    assert expectancy_required(10) == pytest.approx(0.75, abs=1e-9)
    assert expectancy_required(20) == pytest.approx(0.375, abs=1e-9)
    assert expectancy_required(30) == pytest.approx(0.25, abs=1e-9)
    # F = 1 — нижняя граница; F = 0.94 — среднее рабочей области (см. econ-regression)
    assert lift_required(10) == pytest.approx(1.75, abs=1e-9)
    assert lift_required(10, 0.94) == pytest.approx(1.8617, abs=1e-3)
    assert lift_required(20, 0.94) == pytest.approx(1.4628, abs=1e-3)
    assert lift_required(30, 0.94) == pytest.approx(1.3298, abs=1e-3)
    with pytest.raises(ValueError):
        lift_required(10, 1.2)


def test_required_lift_for_money_uses_cap() -> None:
    base, b_net, throughput = 0.643, 0.42, 28.8
    uncapped = required_lift_for_money(base, b_net, throughput)
    capped = required_lift_for_money(base, b_net, throughput, cap=10.0)
    assert uncapped == pytest.approx(1.380, abs=2e-3)
    assert capped > uncapped


def test_side_year_table_flags_preferred_side() -> None:
    row = side_year_table(0.460, 1366, 0.278, 1366)
    assert row["preferred"] == "long"
    assert row["advantage"] == pytest.approx(1.6547, abs=1e-3)
    row = side_year_table(0.335, 1674, 0.381, 1674)
    assert row["preferred"] == "short"
    with pytest.raises(ValueError):
        side_year_table(0.4, 0, 0.4, 10)


def test_side_accuracy_math_matches_measured_ceiling() -> None:
    """Потолок стороны: either 0.7398 при pooled 0.3699 ⇒ L = 2.00× при accuracy 1.0."""
    either, pooled = 0.7398, 0.3699
    assert side_base_from_accuracy(either, 1.0) == pytest.approx(either)
    assert side_base_from_accuracy(either, 0.6) / pooled == pytest.approx(1.200, abs=2e-3)
    assert side_accuracy_required(1.20, pooled, either) == pytest.approx(0.600, abs=2e-3)
    assert side_accuracy_required(1.45, pooled, either) == pytest.approx(0.725, abs=2e-3)
    with pytest.raises(ValueError):
        side_base_from_accuracy(0.0, 0.5)
    with pytest.raises(ValueError):
        side_base_from_accuracy(0.5, 1.5)


def test_summarize_cells_rejects_empty() -> None:
    with pytest.raises(ValueError):
        summarize_cells([])
    with pytest.raises(ValueError):
        summarize_cells([{"gate_ok": False, "k_sl": 1.0, "timeout_share": 0.0,
                          "base_cost_ok": 0.3, "b_net": 1.0, "throughput": 10.0,
                          "ev_at_measured_p": 0.0, "returns_quarter_pct": 0.0}])


@pytest.mark.skipif(not ECON.is_file(), reason="артефакт карты клеток отсутствует")
def test_econ_map_regression_anchors() -> None:
    """Регрессия на измеренной оболочке: max EV +0.0370R, min money-lift 1.388."""
    cells = json.loads(ECON.read_text(encoding="utf-8"))["cells"]
    summary = summarize_cells(cells)
    assert summary["n_cells"] == 576
    assert summary["n_gate_ok"] == 278
    assert summary["max_ev_all"] == pytest.approx(0.0370, abs=5e-4)
    assert summary["max_quarter_pct_all"] == pytest.approx(0.3670, abs=5e-3)
    assert summary["min_money_lift"] == pytest.approx(1.388, abs=2e-3)
    # в рабочей области рынок «честный»: F = 0.935 (среднее 151 клетки) … 0.988 (H=60)
    assert 0.92 <= summary["fairness_mean"] <= 1.00
    assert summary["fairness_mean"] == pytest.approx(0.9350, abs=2e-3)
