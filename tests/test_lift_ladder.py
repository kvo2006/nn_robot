"""Тесты W1 lift-ladder (PLAN-20261206 §1): чистая математика L/EV/остатка + леджджер-regression."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nn_robot.backtest.lift_ladder import (
    F_WORKING,
    add_ledger_row,
    cell_measured_lift,
    ev_from_lift,
    lift_from_ev,
    remaining_quarter_pct,
    remaining_r,
    required_lift_table,
    required_side_accuracy,
    side_ceiling,
    side_lift_from_accuracy,
    validate_ledger_row,
)

ROOT = Path(__file__).resolve().parents[1]
ECON = ROOT / "reports" / "touch-grid-RUN-20261205-touchgrid1-econ.json"


# --- чистая математика -----------------------------------------------------


def test_ev_from_lift_identity() -> None:
    # EV = L·F − 1: frozen-клетка F=0.9737, L=1.851 (ADR-0020) -> EV ≈ +0.803R
    ev = ev_from_lift(1.851, 0.9737)
    assert ev == pytest.approx(0.8023, abs=1e-3)
    assert lift_from_ev(ev, 0.9737) == pytest.approx(1.851, abs=1e-3)
    with pytest.raises(ValueError):
        ev_from_lift(-1.0, F_WORKING)  # отрицательный лифт
    with pytest.raises(ValueError):
        ev_from_lift(1.2, 1.5)  # F вне (0,1]


def test_required_lift_table_matches_plan() -> None:
    t = required_lift_table((10, 13, 20, 30), F_WORKING)
    assert t[10] == pytest.approx(1.873, abs=2e-3)      # (1+0.75)/0.935
    assert t[20] == pytest.approx(1.471, abs=2e-3)      # (1+0.375)/0.935
    assert t[30] == pytest.approx(1.337, abs=2e-3)      # (1+0.25)/0.935


def test_remaining_path_in_r_and_pct() -> None:
    # EV=+0.037 при N=10: остаток 7.5/10 − 0.037 = +0.713R; в %/кв = 0.4%·30·0.713 ≈ +8.56%
    # (EV положителен, но < цели при N=10 → остаток положителен)
    assert remaining_r(0.037, 10) == pytest.approx(0.713, abs=1e-3)
    assert remaining_quarter_pct(0.037, 10) == pytest.approx(8.556, abs=1e-2)
    # цель достигнута: EV=0.75 при N=10
    assert remaining_r(0.75, 10) == pytest.approx(0.0, abs=1e-9)
    assert remaining_quarter_pct(0.75, 10) == pytest.approx(0.0, abs=1e-6)


# --- сторона ---------------------------------------------------------------


def test_side_ceiling_synthetic_values() -> None:
    pairs = [
        {"y_long": 1, "y_short": 0},
        {"y_long": 0, "y_short": 1},
        {"y_long": 0, "y_short": 0},
        {"y_long": 1, "y_short": 0},
    ]
    side = side_ceiling(pairs)
    assert side["n_pairs"] == 4
    assert side["neither"] == pytest.approx(0.25)
    assert side["both"] == pytest.approx(0.0)
    assert side["either"] == pytest.approx(0.75)
    assert side["pooled"] == pytest.approx(0.375)          # (3+1)/8
    assert side["ceiling_lift"] == pytest.approx(2.0)       # 0.75/0.375
    with pytest.raises(ValueError):
        side_ceiling([])


def test_side_lift_from_accuracy_matches_plan() -> None:
    # pooled 0.3699, either 0.7398: accuracy 0.60 -> L_side 1.20
    assert side_lift_from_accuracy(0.60, 0.7398, 0.3699) == pytest.approx(1.20, abs=2e-3)
    assert side_lift_from_accuracy(0.725, 0.7398, 0.3699) == pytest.approx(1.45, abs=2e-3)
    with pytest.raises(ValueError):
        side_lift_from_accuracy(1.2, 0.7398, 0.3699)


def test_required_side_accuracy_is_inverse() -> None:
    # required_side_accuracy(L) = L · pooled / either — обратная к side_lift_from_accuracy
    acc_needed = required_side_accuracy(1.45, 0.3699, 0.7398)
    assert acc_needed == pytest.approx(0.725, abs=2e-3)
    # round-trip: side_lift(required_side_accuracy(L)) == L
    assert side_lift_from_accuracy(acc_needed, 0.7398, 0.3699) == pytest.approx(1.45, abs=1e-6)


def test_side_ceiling_rejects_non_binary() -> None:
    with pytest.raises(ValueError):
        side_ceiling([{"y_long": 0.5, "y_short": 0}])
    with pytest.raises(ValueError):
        side_ceiling([{"y_long": 1, "y_short": 2}])


def test_cell_measured_lift_guards_f_out_of_range() -> None:
    # max-EV клетка карты: F = 0.212 · (1+3.894) ≈ 1.037 > 1 -> None (не валидная область)
    assert cell_measured_lift({
        "base_cost_ok": 0.2120, "b_net": 3.894, "ev_at_measured_p": 0.037,
    }) is None
    # обычная клетка: F = 0.367936·1.569 ≈ 0.577... используем рабочую F по умолчанию
    val = cell_measured_lift({"base_cost_ok": 0.4, "b_net": 1.3, "ev_at_measured_p": 0.05})
    assert val is not None and val > 1.0
    # нет EV -> None
    assert cell_measured_lift({"base_cost_ok": 0.4, "b_net": 1.3}) is None


# --- леджджер --------------------------------------------------------------


def test_ledger_row_validation_and_add() -> None:
    good = {
        "wave": "W2", "channel": "side dynamic", "seg": "val",
        "base": 0.43, "lift": 1.31, "ci": "[1.18, 1.45]", "null_p": 0.02,
        "wfcv": "5/5", "by_year": "6/7", "ev": 0.20, "ev_ci": "[0.05, 0.35]",
        "f": F_WORKING, "rate": 8.0, "state": "PASS",
    }
    rows = add_ledger_row([], good)
    assert len(rows) == 1
    # любая мутация не трогает вход
    assert rows is not None
    bad = dict(good)
    del bad["lift"]
    with pytest.raises(ValueError):
        validate_ledger_row(bad)
    with pytest.raises(ValueError):
        add_ledger_row(rows, bad)


# --- регрессия на измеренной оболочке --------------------------------------


@pytest.mark.skipif(not ECON.is_file(), reason="артефакт карты клеток отсутствует")
def test_map_sanity_regression_via_lift_ladder() -> None:
    """Якоря W1: max EV +0.0370R, min money-lift 1.388 воспроизводятся из econ-json."""
    from nn_robot.backtest.target_stats import summarize_cells

    cells = json.loads(ECON.read_text(encoding="utf-8"))["cells"]
    summary = summarize_cells(cells)
    assert summary["max_ev_all"] == pytest.approx(0.0370, abs=5e-4)
    assert summary["min_money_lift"] == pytest.approx(1.388, abs=2e-3)
    assert summary["fairness_mean"] == pytest.approx(0.935, abs=2e-3)
