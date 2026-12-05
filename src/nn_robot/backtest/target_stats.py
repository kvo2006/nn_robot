"""Read-only статистика цели: «честность» карты геометрий, лестница лифта, сторона.

Все функции чистые (кроме загрузчиков в `scripts/diag_target_stats.py`). Модуль не меняет
данные и не читает test-сегмент: он объясняет арифметику PLAN-20261206 §0.

Ключевое тождество (PLAN-20261206 §0.1): в рабочей области карты
`F = base·(1 + b_net) ≈ 1` ⇒ `EV_R = L·F − 1 ≈ L − 1`, где `L` — мультипликативный лифт
вероятности успеха. Отсюда требуемый лифт `L* ≈ 1 + E_req + c_R`, `E_req = 7.5 / N`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

RISK_PER_TRADE = 0.004
QUARTER_TARGET = 0.09
TRADES_PER_QUARTER_FACTOR = 3  # N сделок/мес → 3N сделок/квартал
# 7.5 = QUARTER_TARGET / (TRADES_PER_QUARTER_FACTOR * RISK_PER_TRADE) — expectancy в R при N=1/мес
LADDER_NUMERATOR = QUARTER_TARGET / (TRADES_PER_QUARTER_FACTOR * RISK_PER_TRADE)


def fairness(base: float, b_net: float) -> float:
    """`F = base·(1 + b_net)`: цена барьеров в единицах expectancy. F ≈ 1 — рынок «честный»."""
    return base * (1.0 + b_net)


def ev_at_lift(base: float, b_net: float, lift: float) -> float:
    """Expectancy в R при мультипликативном лифте вероятности успеха `lift`."""
    return lift * fairness(base, b_net) - 1.0


def expectancy_required(trades_per_month: float) -> float:
    """Требуемая expectancy на сделку (в R) для цели 9 %/квартал при риске 0.4 %."""
    if trades_per_month <= 0:
        raise ValueError("trades_per_month must be > 0")
    return LADDER_NUMERATOR / trades_per_month


def lift_required(trades_per_month: float, f: float = 1.0) -> float:
    """Требуемый лифт `L* = (1 + E_req) / F`.

    `F = base·(1+b_net)` уже включает издержки (`b_net` net of `c_R`). `f = 1.0` — оптимистичная
    нижняя граница (рынок «честный»); рабочая область карты даёт `f = 0.935…0.988`.
    """
    if not 0.0 < f <= 1.0:
        raise ValueError("f must be in (0, 1]")
    return (1.0 + expectancy_required(trades_per_month)) / f


def required_lift_for_money(
    base: float,
    b_net: float,
    throughput: float,
    *,
    cap: float | None = None,
) -> float:
    """Лифт, при котором клетка даёт цель 9 %/квартал при наблюдаемой базе.

    `p* = (1 + E_req) / (1 + b_net)`, `E_req = 7.5 / N`, `N = min(cap, throughput)`.
    """
    if base <= 0:
        raise ValueError("base must be > 0")
    n = throughput if cap is None else min(cap, throughput)
    if n <= 0:
        raise ValueError("throughput must be > 0")
    p_star = (1.0 + expectancy_required(n)) / (1.0 + b_net)
    return p_star / base


def summarize_cells(
    cells: Sequence[Mapping[str, Any]],
    *,
    k_sl_min: float = 1.0,
    timeout_max: float = 0.10,
    cap: float | None = None,
) -> dict[str, float]:
    """Сводка по карте клеток `touch-grid-*-econ.json` (PLAN-20261206 §0.1–0.2)."""
    if not cells:
        raise ValueError("cells is empty")
    gate = [c for c in cells if c.get("gate_ok")]
    if not gate:
        raise ValueError("no gate_ok cells")
    working = [
        c
        for c in gate
        if float(c["k_sl"]) >= k_sl_min and float(c["timeout_share"]) <= timeout_max
    ]
    if not working:
        raise ValueError("no cells in the working region (k_sl/timeout filter)")
    return {
        "n_cells": float(len(cells)),
        "n_gate_ok": float(len(gate)),
        "n_working": float(len(working)),
        "fairness_mean": sum(fairness(c["base_cost_ok"], c["b_net"]) for c in working) / len(working),
        "max_ev_all": max(float(c["ev_at_measured_p"]) for c in cells),
        "max_quarter_pct_all": max(float(c["returns_quarter_pct"]) for c in cells),
        "min_money_lift": min(
            required_lift_for_money(c["base_cost_ok"], c["b_net"], c["throughput"], cap=cap)
            for c in gate
        ),
    }


def side_base_from_accuracy(either_share: float, accuracy: float) -> float:
    """База выбранной стороны: `either_share · accuracy`.

    `either_share` = доля asset-day, где хотя бы одна сторона выиграла (`1 − P(both lose)`);
    `accuracy` = доля верных выборов победившей стороны среди этих asset-day.
    """
    if not 0.0 < either_share <= 1.0:
        raise ValueError("either_share must be in (0, 1]")
    if not 0.0 <= accuracy <= 1.0:
        raise ValueError("accuracy must be in [0, 1]")
    return either_share * accuracy


def side_accuracy_required(target_lift: float, pooled_base: float, either_share: float) -> float:
    """Точность стороны, нужная для лифта `target_lift` относительно пула."""
    if pooled_base <= 0:
        raise ValueError("pooled_base must be > 0")
    return target_lift * pooled_base / either_share


def side_year_table(y_long: float, n_long: float, y_short: float, n_short: float) -> dict[str, float]:
    """Асимметрия сторон в одном срезе (год/период)."""
    if n_long <= 0 or n_short <= 0:
        raise ValueError("sample sizes must be > 0")
    adv = y_long / y_short if y_short > 0 else float("inf")
    return {
        "y_long": y_long,
        "y_short": y_short,
        "n_long": n_long,
        "n_short": n_short,
        "advantage": adv,
        "preferred": "long" if y_long >= y_short else "short",
    }
