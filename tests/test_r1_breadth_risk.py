"""R1 (PLAN-20270101) — широта и форма риска: юниты закона + инварианты отчёта.

Драйвер ``scripts/diag/r1_breadth_risk_20270101.py`` тяжёлый (книги канон-харнесса);
тест его не перезапускает (ADR-0043). Здесь: (1) чистая арифметика закона
Шарп ≈ √n·1.755·IC·1.4 (ADR-0088) и maxDD/σ канона; (2) артефакт-гейт —
инварианты уже сгенерированного ``reports/r1-breadth-risk-20270101.json``
(skipif при отсутствии отчёта; чтение маленького JSON — в быстром гейте).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "r1-breadth-risk-20270101.json"

# Закон ADR-0088: месячный Шарп ≈ √n · 1.755 · IC · 1.4 (проверено: 0.200 vs 0.199)
LAW_A, LAW_G = 1.755, 1.4


def sharpe_law(n: float, ic: float) -> float:
    return float(np.sqrt(n) * LAW_A * ic * LAW_G)


class TestSharpeLaw:
    def test_law_parity_with_observed(self):
        # ADR-0088: √18.75·1.755·0.01886·1.4 = 0.200 против наблюдённого 0.199
        pred = sharpe_law(18.75, 0.01886)
        assert pred == pytest.approx(0.200, abs=0.01)

    def test_ic_needed_for_target_at_75(self):
        # при n=75 для Шарпа 1.34 нужен IC ≈ 0.063 (ADR-0088 §Факты)
        ic = 1.34 / sharpe_law(75.0, 1.0)
        assert ic == pytest.approx(0.063, abs=0.001)

    def test_breadth_alone_raises_sharpe_only_x2(self):
        # n 18.75 → 75 (×4) при том же IC≈0.019: Шарп 0.20 → ≈0.40 (×2, не ×4)
        s0 = sharpe_law(18.75, 0.019)
        s1 = sharpe_law(75.0, 0.019)
        assert s0 == pytest.approx(0.20, abs=0.02)
        assert s1 == pytest.approx(0.40, abs=0.03)
        assert s1 / s0 == pytest.approx(2.0, abs=0.05)

    def test_maxdd_over_sigma_canon(self):
        # канон N5: maxDD −20.76 / σ 4.668 = 4.45 (ADR-0088)
        assert abs(-20.76) / 4.668 == pytest.approx(4.45, abs=0.01)


@pytest.fixture(scope="module")
def r1() -> dict:
    assert REPORT.exists(), f"отчёт R1 не найден: {REPORT}"
    return json.loads(REPORT.read_text("utf-8"))


@pytest.mark.skipif(not REPORT.exists(), reason="отчёт R1 не сгенерирован")
class TestR1ReportInvariants:
    def test_n_test_zero(self, r1):
        assert r1["n_test"] == 0            # RULES §3 / ADR-0044
        assert r1["n1_parity"]["pass_"] is True
        got = r1["n1_parity"]["got"]
        assert got["mean"] == pytest.approx(0.927, abs=1e-3)
        assert got["r_w"] == pytest.approx(36.41, abs=1e-2)
        assert got["n"] == 1350
        assert got["T"] == pytest.approx(4.276, abs=1e-3)

    def test_risk_shape_k4_matches_canon(self, r1):
        rs = r1["risk_shape_k4"]["stats"]
        assert rs["mean_pct"] == pytest.approx(0.927, abs=1e-3)
        assert rs["r_w_bp"] == pytest.approx(36.41, abs=1e-2)
        assert rs["n"] == 1350
        assert rs["T"] == pytest.approx(4.276, abs=1e-3)
        assert rs["occupancy"] == pytest.approx(1.53, abs=0.01)
        assert r1["risk_shape_k4"]["monthly_sharpe"] == pytest.approx(0.199, abs=0.01)
        assert r1["risk_shape_k4"]["maxdd_over_sigma"] == pytest.approx(4.45, abs=0.01)

    def test_k_frontier_dilution_not_breadth(self, r1):
        # широта НЕ через k: k=1 — тонкий top-1 (высокий r_w 73.18, но n 258); среди
        # k≥2 канон k=4 — лучшая книга; рост k→5,6 разбавляет ранг (mean/sharpe падают).
        fr = r1["k_frontier"]
        for k in ("1", "2", "3", "4", "5", "6"):
            assert fr[k]["occupancy"] >= 0.3
        assert fr["6"]["occupancy"] > fr["1"]["occupancy"]      # > positions filled
        # k=1 = top-1-потолок тонкой книги (не рычаг широты), n ≪ книги k≥2
        assert fr["1"]["n"] < fr["4"]["n"]
        assert fr["1"]["r_w_bp"] > fr["4"]["r_w_bp"]            # эдж на 1 позицию, не масштаб
        # среди k≥2 канон k=4 — лучшая книга по mean/Шарп/r_w
        assert fr["4"]["mean_pct"] == pytest.approx(0.927, abs=1e-3)
        assert fr["4"]["r_w_bp"] == pytest.approx(36.41, abs=1e-2)
        assert fr["4"]["mean_pct"] > fr["5"]["mean_pct"]        # рост k разбавляет ранг
        assert fr["4"]["mean_pct"] > fr["6"]["mean_pct"]
        assert fr["4"]["monthly_sharpe"] > fr["5"]["monthly_sharpe"]
        assert fr["4"]["monthly_sharpe"] > fr["6"]["monthly_sharpe"]

    def test_two_sided_balanced(self, r1):
        tw = r1["two_sided_k4"]
        assert tw["share_long"] is not None and 0.35 <= tw["share_long"] <= 0.65
        assert tw["n_long"] + tw["n_short"] == 1350
        assert 1 <= tw["unique_secids"] <= 73                  # вселенная shortable

    def test_breadth_pool_not_binding(self, r1):
        # диагноз: пул плотный (38.8 ≫ MIN_NAMES 10), слоты способны, но вход редкий;
        # H2-контракт: доля пула вне liq-маски + дневная статистика + by_year покрыты
        bd = r1["breadth_diagnosis_k4"]
        assert bd["density_per_slot"] >= 10
        assert bd["share_capable_slots"] >= 0.8
        assert bd["gate_utilization"] <= 0.1                   # ≪1: лимит — политика, не пул
        assert bd["share_pool_outside_liq_mask"] is not None   # пул сырой→валидный (liq-гейт)
        assert 0.0 <= bd["share_pool_outside_liq_mask"] <= 0.5
        assert bd["n_pool_raw_entries"] >= bd["n_pool_entries"]
        assert bd["day_stats"]["n_days_in_sample"] > 0
        assert bd["day_stats"]["share_days_with_entry"] > 0
        assert bd["day_stats"]["median_entries_per_day"] >= 1.0
        assert set(bd["by_year_pool"])  # by_year непуст
        assert bd["occupancy_slot"] is not None               # домен (d) помечен
        assert bd["note"]  # ограничение экспозиции судьи задокументировано
        tw = r1["two_sided_k4"]
        assert tw["metric"]  # r_net помечен как НЕ r_w книги

    def test_projection_ic_gap_remains(self, r1):
        pr = r1["projection"]
        assert pr["ic_gap_remains"] is True
        assert pr["sr75_ic019"] < pr["sharpe_target"]           # 0.40 < 1.34
        assert pr["law"]["ic_target_needed_at_75"] == pytest.approx(0.063, abs=0.002)
        assert pr["scenarios"]["30m"]["n_per_month"] == pytest.approx(73.5, abs=0.5)
        assert r1["verdict"]["next_step"] == "B1"
