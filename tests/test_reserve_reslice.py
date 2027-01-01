"""A2 (PLAN-20270101) — нарезка test-сегмента: unit + инвариант «test ≤ 15 %».

Чистая логика — ``nn_robot.data.reserve_split`` (compute_split / freed_window /
embargo_info). Юниты на синтетике + один data-гейт на реальном календаре озера
(7 длинных имён → 2133 дня, ADR-0088). Тяжёлый полный календарь (300 имён) читается
только драйвером ``scripts/diag/a2_reserve_reslice_20270101.py``, не тестом.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.event_baseline import bar_days_msk
from nn_robot.data.reserve_split import (
    EMBARGO_TRADING_DAYS,
    compute_split,
    embargo_info,
    freed_window,
)

ROOT = Path(__file__).resolve().parents[1]
LAKE = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"


class TestComputeSplit:
    def test_floor_never_exceeds_15pct(self):
        # для любого n floor(0.15n)/n ≤ 0.15 — лимит RULES §3 строг
        for n in range(1, 3000):
            ords = np.arange(n, dtype=np.int64)
            s = compute_split(ords, weekdays_only=False)
            assert s["test_n_days"] == int(np.floor(0.15 * n))
            assert s["test_share"] <= 0.15 + 1e-12

    def test_synthetic_2133_all_days(self):
        # 2133 последовательных дней (включ. выходные) — ровно календарь озера
        ords = np.arange(18000, 18000 + 2133, dtype=np.int64)
        s = compute_split(ords, weekdays_only=False)
        assert s["n_days"] == 2133
        assert s["test_n_days"] == 319
        assert s["test_share"] == round(319 / 2133, 6)
        # 1-й день test — 1814-й от начала (index n-test_n)
        assert s["first"] == ords[2133 - 319]
        assert s["last"] == ords[-1]

    def test_synthetic_weekdays_smaller(self):
        # будни-конвенция даёт меньше дней в test
        wd = pd.bdate_range("2019-01-03", periods=2133)
        ords = np.array([int(np.datetime64(d, "D").astype("int64")) for d in wd])
        s = compute_split(ords, weekdays_only=True)
        assert s["test_share"] <= 0.15 + 1e-12
        assert s["test_n_days"] == int(np.floor(0.15 * len(wd)))


class TestFreedEmbargo:
    def test_known_ords_boundary(self):
        # синтетический календарь будних дней на весь период — аналог озера
        bd = pd.bdate_range("2019-01-03", "2026-12-07")
        ords = np.array([int(np.datetime64(d, "D").astype("int64")) for d in bd],
                        dtype=np.int64)
        test_first = int(np.datetime64("2025-12-26", "D").astype("int64"))
        buflo = int(np.datetime64("2025-04-24", "D").astype("int64"))
        reslo = int(np.datetime64("2025-10-01", "D").astype("int64"))
        fw = freed_window(ords, test_first)
        # freed = [2025-04-24 .. 2025-12-25); decomposition и непротиворечивость
        assert fw["from_"] == "2025-04-24"                      # ровно VAL_END + 1
        assert fw["to"] == "2025-12-25"                         # ровно test_start − 1
        assert fw["freed_days"] == fw["freed_old_buffer"] + fw["freed_old_reserve"]
        assert fw["freed_old_buffer"] == int(((ords >= buflo) & (ords < reslo)).sum())
        assert fw["freed_old_reserve"] == int(((ords >= reslo) & (ords < test_first)).sum())

    def test_embargo_monotonic(self):
        # сдвиг test_start вперёд двигает и последний лабельный день вперёд (строго)
        ords = np.arange(19500, 19500 + 2300, dtype=np.int64)
        e1 = embargo_info(ords, int(ords[len(ords) // 2]))
        e2 = embargo_info(ords, int(ords[-1]))
        assert e1["embargo_trading_days"] == EMBARGO_TRADING_DAYS == 21
        assert e2["test_start"] > e1["test_start"]
        assert e2["last_label_day"] > e1["last_label_day"]


@pytest.fixture(scope="module")
def lake_ords():
    """Union MSK-дней 7 канонических длинных имён (покрывают весь календарь озера)."""
    days: set[int] = set()
    for sec in ["SBER", "GAZP", "LKOH", "VTBR", "MGNT", "ROSN", "NLMK"]:
        p = LAKE / sec / "1m.parquet"
        b = bar_days_msk(pd.to_datetime(pd.read_parquet(p, columns=["begin"])["begin"],
                                        utc=True))
        days.update(int(x) for x in b)
    return np.array(sorted(days), dtype=np.int64)


@pytest.mark.skipif(not LAKE.exists(), reason="озеро недоступно (ADR-0068)")
class TestLakeCalendar:
    def test_canon_2133_days(self, lake_ords):
        assert len(lake_ords) == 2133  # ADR-0088 (300 имён; 7 длинных покрывают все дни)

    def test_chosen_convention_compliant(self, lake_ords):
        s = compute_split(lake_ords, weekdays_only=False)
        assert s["n_days"] == 2133 and s["test_n_days"] == 319
        assert s["test_share"] <= 0.15 + 1e-12
        assert s["span"] == "2025-12-26 .. 2026-12-07"  # выбранная конвенция (а)

    def test_weekday_variant_compliant(self, lake_ords):
        s = compute_split(lake_ords, weekdays_only=True)
        assert s["n_days"] == 1990
        assert s["test_n_days"] == 298
        assert s["test_share"] <= 0.15 + 1e-12
        assert s["span"] == "2025-10-09 .. 2026-12-07"

    def test_freed_window_on_lake(self, lake_ords):
        s = compute_split(lake_ords, weekdays_only=False)
        fw = freed_window(lake_ords, s["first"])
        assert fw["freed_days"] == 225            # 147 буфер + 78 старый заповедник
        assert fw["freed_old_buffer"] == 147
        assert fw["freed_old_reserve"] == 78
        assert fw["to"] == "2025-12-25"           # ровно test_start − 1
