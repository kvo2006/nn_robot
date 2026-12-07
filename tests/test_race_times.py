"""Tests for src/nn_robot/data/race_times.py (PLAN-20261206b W2, T-20261206-09).

Pure-math/synthetic only (no parquet IO in ``*.py`` tests): the real-pool
definitional facts (P(sign(dt) == winner | d_y != 0) = 1.0, t_up/t_down/dt
handling of the HMAX=60 sentinel) are asserted by the canonical CLI run and the
A1/A2 wave verification.  These unit tests lock the race-attribute arithmetic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.race_times import (
    H_CONTROL,
    NOT_TOUCHED_HMAX,
    RACE_SL_K,
    RACE_TP_K,
    race_attributes,
    race_summary,
    to_day_indices,
)


def test_race_constants() -> None:
    assert RACE_TP_K == 1.0
    assert RACE_SL_K == 1.0
    assert H_CONTROL == 30
    assert NOT_TOUCHED_HMAX == 61  # pool "not touched within HMAX=60" sentinel


def test_to_day_indices_nan_is_censored() -> None:
    a = to_day_indices(pd.Series([0.0, 3.5, np.nan, -1.0, 60.0]))
    assert a.tolist() == [0, 3, -1, -1, 60]
    b = to_day_indices(pd.Series(["2", None, "7"]))
    assert b.tolist() == [2, -1, 7]


def _frame(*, up, down, h: int = 30) -> pd.DataFrame:
    n = len(up)
    return pd.DataFrame({
        "tp_1.00_L": pd.Series(up, dtype=float),
        "sl_1.00_L": pd.Series(down, dtype=float),
        "contract_id": [f"X{i}" for i in range(n)],
        "day": pd.date_range("2024-01-01", periods=n, freq="D"),
    })


def test_race_attributes_long_win_within_h() -> None:
    # 1.0 barrier up touched at day 3, down at day 7 (both within h=30)
    ra = race_attributes(_frame(up=[3.0], down=[7.0]), h=30)
    row = ra.iloc[0]
    assert row["t_up"] == 3
    assert row["t_down"] == 7
    assert row["dt"] == 4          # t_down - t_up
    assert bool(row["up_first"]) is True
    assert bool(row["resolved"]) is True
    assert bool(row["censored"]) is False
    assert bool(row["observed"]) is True
    assert row["t_exit"] == 3


def test_race_attributes_short_win_negative_dt() -> None:
    ra = race_attributes(_frame(up=[9.0], down=[2.0]), h=30)
    row = ra.iloc[0]
    assert row["dt"] == -7
    assert bool(row["up_first"]) is False
    assert row["t_exit"] == 2


def test_race_attributes_both_beyond_h_censored() -> None:
    ra = race_attributes(_frame(up=[35.0], down=[None]), h=30)
    row = ra.iloc[0]
    assert bool(row["resolved"]) is False
    assert bool(row["censored"]) is True
    assert bool(row["observed"]) is False
    assert np.isnan(row["up_first"])
    assert row["t_exit"] == 30        # h on timeout
    assert np.isnan(row["dt"])


def test_race_attributes_hmax_sentinel_dt_finite() -> None:
    # both touches known within obs_limit=60 (sentinel is 61 = never)
    ra = race_attributes(_frame(up=[60.0], down=[12.0]), h=30)
    row = ra.iloc[0]
    assert bool(row["observed"]) is True
    assert row["dt"] == -48
    # one barrier at the 61 sentinel -> right-censored (dt missing)
    ra2 = race_attributes(_frame(up=[61.0], down=[12.0]), h=30)
    assert bool(ra2.iloc[0]["observed"]) is False
    assert np.isnan(ra2.iloc[0]["dt"])


def test_race_attributes_obs_limit_guard() -> None:
    with pytest.raises(ValueError):
        race_attributes(_frame(up=[1.0], down=[2.0]), h=60, obs_limit=30)


def test_race_summary_sign_is_definitional_on_dy() -> None:
    # On adm rows with a strict winner the race sign must equal the label winner
    up = np.array([2.0, 8.0, 5.0, 45.0])
    down = np.array([6.0, 3.0, 55.0, None])
    pair = _frame(up=up, down=down)
    m = {
        "adm": np.array([True, True, True, False]),
        "y_long": np.array([True, False, True, False]),
        "y_short": np.array([False, True, False, True]),
    }
    race = race_attributes(pair, h=30)
    s = race_summary(pair, m, race, h=30)
    assert s["p_race_sign_equals_label_winner_on_dy"] == 1.0
    assert s["n_dy"] == 3
    assert s["n_adm"] == 3
    assert s["up_first_base"] == pytest.approx(2.0 / 3.0)


def test_race_summary_counts() -> None:
    pair = _frame(up=[2.0, 40.0, 5.0], down=[6.0, None, 3.0])
    m = {
        "adm": np.array([True, True, True]),
        "y_long": np.array([True, False, False]),
        "y_short": np.array([False, True, True]),
    }
    race = race_attributes(pair, h=30)
    s = race_summary(pair, m, race, h=30)
    assert s["n_resolved"] == 2
    assert s["n_censored"] == 1
    assert s["n_observed_full"] == 2
    assert s["n_right_censored"] == 1
