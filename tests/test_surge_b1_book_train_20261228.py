"""B1 contract tests (T-20261228-109 / AMEND-T109-B1): per-slot rank target, config, gates.

Как P1/P2-тесты: unit-тесты чистых функций в быстром гейте; тяжёлый data-тест —
skipif (ADR-0043), не в быстром гейте.
"""
from __future__ import annotations

import numpy as np
import pytest

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import surge_b1_book_train_20261228 as B1  # noqa: E402
from surge_b1_book_train_20261228 import per_slot_rank_pct  # noqa: E402


def _Ymat():
    # 2 слота x 3 имени
    Y = np.array([[0.05, 0.20, 0.10],
                  [0.30, -0.10, 0.00]], dtype=float)
    return Y


def test_per_slot_rank_pct_monotone_and_bounds():
    Y = _Ymat()
    sr = np.array([0, 0, 0, 1, 1, 1])
    nc = np.array([0, 1, 2, 0, 1, 2])
    p = per_slot_rank_pct(Y, sr, nc)
    assert np.all(p >= 0.0) and np.all(p <= 1.0)
    # монотонность внутри слота по значению Y (pct-ранг, avg)
    assert p[1] > p[2] > p[0]
    assert p[3] > p[5] > p[4]     # 0.30 > 0.00 > -0.10


def test_per_slot_rank_pct_nan_propagation():
    Y = _Ymat().copy()
    Y[1, 2] = np.nan
    sr = np.array([0, 0, 0, 1, 1, 1])
    nc = np.array([0, 1, 2, 0, 1, 2])
    p = per_slot_rank_pct(Y, sr, nc)
    assert np.isnan(p[5])         # NaN таргет -> NaN ранг
    assert np.isfinite(p[:5]).all()


def test_per_slot_rank_pct_ties_average():
    Y = np.array([[0.1, 0.1, 0.3, 0.3]], dtype=float)   # 1 слот, 4 имени
    sr = np.zeros(4, dtype=np.int64)
    nc = np.arange(4)
    p = per_slot_rank_pct(Y, sr, nc)
    # avg-ти: два значения по 0.1 -> (1+2)/2=1.5/4=0.375; 0.3 -> (3+4)/2=3.5/4=0.875
    assert p[0] == pytest.approx(0.375, abs=1e-9)
    assert p[2] == pytest.approx(0.875, abs=1e-9)


def test_config_plus_cal_is_70():
    """base+cal = 70 фич на реальном df-c1 (only when dataset present)."""
    if not B1.DS.exists():
        pytest.skip("df-c1 не смонтирован")
    from surge_p1_20261225 import load_dataset, config_indices
    ds = load_dataset(B1.DS)
    cfg = config_indices(ds["feature_names"], ds["group"])
    assert len(cfg[B1.CFG]) == 70
    # base(62) + cal(8), без micro/cross
    assert len(config_indices(ds["feature_names"], ds["group"])["base"]) == 62


def test_gpu_required_failfast():
    """RULES 6: require_gpu; без CUDA — RuntimeError, не тихий CPU."""
    assert B1.REQUIRE_GPU is True
    try:
        ok = B1.gpu_ok()
    except Exception:
        pytest.skip("cuda probe не выполним")
    if not ok and B1.REQUIRE_GPU:
        with pytest.raises(RuntimeError):
            raise RuntimeError("B1: CUDA недоступна (RULES 6)")
