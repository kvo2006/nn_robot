"""Tests for ``scripts/edge_screen.py`` (research edge-gate, NOTE-20261202).

Проверяются только чистые функции (без GPU/данных): контракт фич, within-day IC,
EV-фронт и экономика на синтетических метках. Сам экран — research-инструмент;
при принятии ADR-0017 (D1) он получает полный 3×2 verification.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location(
        "edge_screen_cli", ROOT / "scripts" / "edge_screen.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def _features_frame() -> pd.DataFrame:
    from nn_robot.data.features_v2 import FEATURE_V2B_NAMES

    n = 6
    df = pd.DataFrame({name: np.arange(n, dtype=float) for name in FEATURE_V2B_NAMES})
    for flag in ("volume_z_na", "oi_z_na", "vol_atr_na", "cross_na", "intraday_na"):
        df[flag] = False
    df["cluster"] = pd.Categorical(["index"] * n)
    # метаданные/метки — не должны попасть в фичи
    df["contract_id"] = "SiZ6"
    df["day"] = pd.date_range("2026-01-05", periods=n, freq="D")
    df["y"] = [1, 0, 1, 0, 1, 0]
    df["r_multiple"] = [2.0, -1.0, 1.5, 0.0, 2.0, -0.5]
    return df


def test_select_features_excludes_metadata(script) -> None:
    from nn_robot.data.features_v2 import FEATURE_V2B_NAMES

    feats = script.select_features(_features_frame())
    assert set(feats) != set()
    for excluded in ("contract_id", "day", "y", "r_multiple", "side", "segment"):
        assert excluded not in feats
    assert "cluster" in feats
    # все числовые имена + 5 флагов, ничего лишнего
    expected = set(FEATURE_V2B_NAMES) | {"volume_z_na", "oi_z_na", "vol_atr_na",
                                         "cross_na", "intraday_na", "cluster"}
    assert set(feats) == expected


def test_within_day_ic_perfect_and_inverse(script) -> None:
    days = np.array(["2026-01-05"] * 6 + ["2026-01-06"] * 6)
    target = np.arange(12, dtype=float)
    assert script.within_day_ic(days, target, target) == pytest.approx(1.0)
    assert script.within_day_ic(days, -target, target) == pytest.approx(-1.0)
    # дни с < min_n наблюдений игнорируются
    thin = np.array(["2026-01-05"] * 2 + ["2026-01-06"] * 10)
    assert np.isfinite(script.within_day_ic(thin, target, target))


def test_frontier_ev_is_gross_minus_cost(script) -> None:
    days = np.array(["2026-01-05"] * 100)
    r = np.linspace(-1.0, 2.0, 100)
    y = (r > 1.0).astype(int)
    score = r.copy()  # идеальный ранжировщик
    rows = script.frontier(days, score, y, r, 0.0624, "model")
    assert [row["selectivity"] for row in rows] == sorted(
        [0.005, 0.01, 0.015, 0.02, 0.025, 0.05, 0.10, 0.25])
    for row in rows:
        assert row["ev_net"] == pytest.approx(row["mean_r_gross"] - 0.0624, abs=1e-4)
    # при идеальном скоре EV на верхнем хвосте выше, чем на широкой выборке
    assert rows[0]["ev_net"] > rows[-1]["ev_net"]
    assert rows[0]["precision_y"] == pytest.approx(1.0)


def test_economics_matches_closed_form(script, tmp_path, capsys) -> None:
    labels = tmp_path / "long"
    labels.mkdir()
    pd.DataFrame({
        "y": np.array([1, 1, 0, 0], dtype="int8"),
        "r_multiple": np.array([2.0, 2.0, -1.0, 0.0]),
        "is_timeout": np.array([False, False, False, True]),
    }).to_parquet(labels / "X.parquet")
    script.economics(str(labels), 0.0624)
    out = capsys.readouterr().out
    # E1=2.0, E0=-0.5 -> break-even = (0.5 + 0.0624) / 2.5
    assert "break-even p = 0.2250" in out
    assert "y_rate 0.50000" in out
