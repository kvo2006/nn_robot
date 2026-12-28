"""G1 tradable-universe pure-function tests (PLAN-20261229-goal3, step G1).

Покрывают пересечение панели с торгуемым списком T-Invest и ликвидностью ISS
(`build_universe`), логику non-qual доступности и маскирование не-вселенных
колонок скоров (`restrict_columns`). Без сети и без реальных данных.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "diag" / "surge_g1_tradable_20261229.py"


@pytest.fixture(scope="module")
def g1():
    spec = importlib.util.spec_from_file_location("surge_g1", str(SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["surge_g1"] = mod
    spec.loader.exec_module(mod)
    return mod


def _shares_df():
    return pd.DataFrame({
        "ticker": ["A", "B", "C", "D", "E", "Z"],
        "shortEnabledFlag": [True, True, False, True, False, True],
        "apiTradeAvailableFlag": [True, True, True, False, True, True],
        "forQualInvestorFlag": [False, False, False, False, True, False],
        "requiredTests_n": [0, 0, 0, 0, 0, 1],
    })


def test_nonqual_available_excludes_qual_blocks_and_tests(g1):
    sh = _shares_df()
    a = g1.nonqual_available(sh)
    # Z: api=True, non-qual, но requiredTests_n=1 -> исключён
    # E: forQual=True -> исключён; D: api=False -> исключён
    assert list(a) == [True, True, True, False, False, False]


def test_build_universe_intersection_and_long_only(g1):
    panel = ["A", "B", "C", "D", "E", "F", "G"]       # панель 7
    shares = _shares_df()
    liquid = {"A", "B", "C", "D", "F"}                 # ликвидные ISS 5
    uni = g1.build_universe(panel, shares, liquid)
    # tradable: A(short+liq), B(short+liq), C(long+liq) = 3; D — аук api=False
    assert uni["n_tradable"] == 3
    assert uni["tradable"] == ["A", "B", "C"]
    assert uni["n_shortable"] == 2
    assert uni["shortable"] == ["A", "B"]
    assert uni["long_only"] == ["C"]
    # G (в панели, ликвидна) — нет в T-Invest списке => не торгуем
    assert "G" not in uni["tradable"]


def test_restrict_columns_masks_non_universe(g1):
    G = np.ones((5, 4), dtype=np.float64)
    G[:, 2] = np.nan                      # имя C уже не кандидат
    out = g1.restrict_columns(G, ["A", "B", "C", "D"], ["A", "D"])
    # B, C -> NaN всю колонку; A, D сохранены (в т.ч. NaN в C остаётся NaN)
    assert np.isfinite(out[:, 0]).all()
    assert np.isfinite(out[:, 3]).all()
    assert not np.isfinite(out[:, 1]).any()
    assert not np.isfinite(out[:, 2]).any()
    # исходная матрица не мутирована
    assert np.isfinite(G[:, 1]).all()


def test_restrict_columns_keeps_dtype_and_no_extra(g1):
    G = np.arange(12, dtype=np.float64).reshape(3, 4)
    out = g1.restrict_columns(G, ["A", "B", "C", "D"], ["B"])
    assert out.dtype == np.float64 and out.shape == G.shape
    assert np.isfinite(out[:, 1]).all()
    assert not np.isfinite(out[:, 0]).any()
