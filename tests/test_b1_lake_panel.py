"""B1 (PLAN-20270101 «FULL-STACK») — fast-gate тесты панели на всём озере.

Пре-рег: T-20270101-B1 (docs/experiments/TRIALS.md). Tier 1 (pure, всегда) —
константы (n_test=0, QA-каскад, B1_SOFT/CANON_QA), JSON-safe снипета. Tier 2
(data, skipped без артефакта) — гейты отчёта `b1-lake-panel-20270101` (parity
на общих ячейках с g5-20261230, n_test=0, рост широты) и инварианты B1-кэша
(день ≤ 2025-12-02, имена ⊇ канон-153). Тяжёлые полные чтения — драйвером, не
тестом (ADR-0043). Corresponding driver:
`scripts/diag/b1_lake_panel_20270101.py`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts" / "diag") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "diag"))

import b1_lake_panel_20270101 as b1  # noqa: E402

REPORT = ROOT / "reports/b1-lake-panel-20270101.json"
CACHE = ROOT / ".tmp" / "b1_lake_hourly_20270101.parquet"
G5_CACHE = ROOT / ".tmp" / "hg_hourly_300.parquet"


# ---- Tier 1: pure ------------------------------------------------------------


class TestPreregConstants:
    def test_val_end_is_last_label_day(self):
        # A2/ADR-0090: последний лабельный день; test не читается (n_test=0)
        assert b1.VAL_END_B1 == pd.Timestamp("2025-12-02")
        assert b1.CANON_VAL_END == pd.Timestamp("2025-04-23")  # канон-граница g5-20261230

    def test_qa_cascade_monotonic(self):
        # (min_rows, min_bars) монотонно ослабевают по каскаду; метки уникальны
        labels = [lbl for _, _, lbl in b1.QA_GRID]
        assert len(set(labels)) == len(labels)
        for (r1, b1_, _), (r2, b2_, _) in zip(b1.QA_GRID, b1.QA_GRID[1:]):
            assert r1 >= r2 and b1_ >= b2_

    def test_soft_less_strict_than_canon(self):
        assert b1.CANON_QA == (40, 500)              # канон-153 (как hg_g1_build_su_300)
        assert b1.B1_SOFT[:2] == (20, 60)            # документированный мягкий порог
        assert b1.B1_SOFT[0] < b1.CANON_QA[0] and b1.B1_SOFT[1] < b1.CANON_QA[1]

    def test_min_names_panel_floor(self):
        assert b1.MIN_NAMES == 10                    # hh_harvest_judge.MIN_NAMES_PER_SLOT


class TestPyJSONSafe:
    def test_nested_scalars(self):
        o = b1._py({"a": np.float64(1.5), "b": np.array([1, 2]),
                    "c": np.bool_(True), "d": pd.Timestamp("2025-12-02"),
                    "e": (1, 2.5)})
        # pd.Timestamp -> str() (полный вид, payload-репро зафиксирован)
        assert json.loads(json.dumps(o)) == {"a": 1.5, "b": [1, 2],
                                             "c": True, "d": "2025-12-02 00:00:00", "e": [1, 2.5]}


# ---- Tier 2: артефакт (skipif без данных; ADR-0043: без тяжёлых чтений) ------


@pytest.mark.skipif(not REPORT.is_file(), reason="отчёт B1 (b1-lake-panel-20270101.json) не собран")
class TestReportGates:
    @staticmethod
    def _rep():
        return json.loads(REPORT.read_text(encoding="utf-8"))

    def test_verdict_pass_n_test_zero(self):
        rep = self._rep()
        assert rep["verdict"]["pass"] is True
        assert rep["verdict"]["gate"]["n_test_zero"] is True
        assert rep["n_test"] == 0

    def test_panel_grows_over_canon_and_unique(self):
        rep = self._rep()
        assert rep["gate"]["names_grow_over_canon"] is True
        assert rep["panel"]["n_names"] >= 153       # широта не упала
        assert rep["gate"]["names_unique"] is True

    def test_parity_raw_prices_bitwise(self):
        rep = self._rep()
        assert rep["gate"]["parity_raw_prices_bitwise"] is True
        for col in ("close", "open", "high", "low"):
            v = rep["parity"]["prices_raw"][col]
            assert v["identical"] is True and v["n_common"] > 0

    def test_adjust_basis_attributed(self):
        # A2/ADR-0090: freed-window-дивиденды — единственная причина расхождения adjust-базиса
        rep = self._rep()
        assert rep["gate"]["adjust_basis_attributed"] is True
        assert rep["parity"]["attribution"]["attributed_to_freed_window_dividends"] is True
        assert rep["parity"]["basis"]["n_same_basis"] > 0
        assert rep["parity"]["basis"]["n_diff_basis"] > 0   # есть freed-window-имена (72)

    def test_parity_features_gates(self):
        rep = self._rep()
        assert rep["gate"]["parity_features_share_ge_99.9%"] is True
        assert rep["gate"]["parity_features_max_abs_le_1e-3"] is True
        assert rep["parity"]["features_agg"]["n_with_common"] == 51


@pytest.mark.skipif(not CACHE.is_file(), reason="B1-кэш не собран")
class TestCacheInvariants:
    def test_no_test_leak(self):
        h = pd.read_parquet(CACHE, columns=["day"])
        assert pd.to_datetime(h["day"]).max() <= pd.Timestamp("2025-12-02")  # n_test=0

    def test_superset_of_canon_153(self):
        h = pd.read_parquet(CACHE, columns=["secid"])
        b1_secids = set(h["secid"].astype(str))
        assert len(b1_secids) >= 153
        if G5_CACHE.is_file():
            canon = set(pd.read_parquet(G5_CACHE, columns=["secid"])["secid"].astype(str))
            assert len(canon) == 153
            assert canon <= b1_secids              # B1 ⊇ канон-153 (parity-основа)
