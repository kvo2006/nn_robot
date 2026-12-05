"""Lift-ladder: единая величина лифта базовой вероятности + леджджер (PLAN-20261206 W1).

Парадигма (PLAN §0.1, source of truth):
    F  = base_cost_ok · (1 + b_net)      цена барьеров в единицах expectancy (net of c_R)
    EV = L · F − 1                        expectancy в R при мультипликативном лифте L
    L* = (1 + 7.5 / N) / F                требуемый лифт для цели 9 %/квартал при N сделок/мес
    quarter_pct = 0.4% · 3N · EV          проекция денежной цели

Модуль — read-only: ничего не пишет в data, не читает test (day > VAL_END). Все функции чистые;
I/O живёт в `scripts/lift_ladder.py`. Леджджер `reports/lift-ledger.*` — реестр измеренных L/EV
по каналам; каждая волна добавляет строку даже если вклад 0 (PLAN §1.2).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from nn_robot.backtest.target_stats import (
    fairness,
    lift_required,
    side_accuracy_required,
    side_base_from_accuracy,
)

RISK_PER_TRADE = 0.004          # 0.4% риска на сделку (RULES 8.2)
QUARTER_TARGET_PCT = 9.0        # цель 9 %/квартал (не меняется)
E_REQ_NUM = QUARTER_TARGET_PCT / (3.0 * RISK_PER_TRADE * 100.0)  # 7.5 R при N=1/мес

# F в рабочей области карты (measured, PLAN §0.1): среднее 151 клетки k_sl>=1 / timeout<=10%
F_WORKING = 0.935
# F для якорей (PLAN §0.1): frozen 1.0/1.65/H30
F_FROZEN = 0.9737

# константы приёмки леджера (ядро не должно молча выдавать некорректные строки)
LEDGER_REQUIRED_FIELDS = (
    "wave", "channel", "seg", "base", "lift", "ci", "null_p", "wfcv",
    "by_year", "ev", "ev_ci", "f", "rate", "state",
)


# ---------------------------------------------------------------------------
# Чистая математика (без IO)
# ---------------------------------------------------------------------------


def ev_from_lift(lift: float, f: float) -> float:
    """Expectancy в R при лифте `lift`: `EV = lift · F − 1`."""
    if not math.isfinite(lift) or lift < 0:
        raise ValueError(f"lift must be finite and >= 0, got {lift!r}")
    if not 0.0 < f <= 1.0:
        raise ValueError(f"f must be in (0, 1], got {f!r}")
    return lift * f - 1.0


def lift_from_ev(ev: float, f: float) -> float:
    """Измеренный лифт, обратный `ev_from_lift`: `L = (1 + EV) / F`."""
    if not 0.0 < f <= 1.0:
        raise ValueError(f"f must be in (0, 1], got {f!r}")
    return (1.0 + ev) / f


def required_lift_table(ns: Sequence[int], f: float = F_WORKING) -> dict[int, float]:
    """L*(N) для списка частот при фиксированном F."""
    return {int(n): float(lift_required(n, f)) for n in ns}


def remaining_r(ev: float, trades_per_month: float) -> float:
    """Остаток пути в R до цели 9 %/квартал: `7.5/N − EV` (отрицателен -> цель достигнута)."""
    if trades_per_month <= 0:
        raise ValueError("trades_per_month must be > 0")
    return E_REQ_NUM / float(trades_per_month) - float(ev)


def remaining_quarter_pct(ev: float, trades_per_month: float) -> float:
    """Остаток пути в %/квартал: `0.4% · 3N · (7.5/N − EV)`."""
    return 100.0 * RISK_PER_TRADE * 3.0 * float(trades_per_month) * remaining_r(ev, trades_per_month)


def cell_measured_lift(cell: Mapping[str, Any]) -> float | None:
    """Измеренный лифт клетки карты: `(1 + ev_at_measured_p) / F` где F считается по её b_net/base.

    Для клеток с `gate_ok=False` и нечисловым EV возвращает None; для клеток с
    `F > 1` (например max-EV клетка 0.212 · (1+3.894) ≈ 1.037 — вне валидной области
    модели лифта) также None: F>1 означает, что базовая клетка и так EV>0.
    """
    ev = cell.get("ev_at_measured_p") if "ev_at_measured_p" in cell else None
    base = cell.get("base_cost_ok")
    b_net = cell.get("b_net")
    f = fairness(float(base), float(b_net)) if base and b_net else F_WORKING
    if ev is None or not math.isfinite(float(ev)) or not 0.0 < f <= 1.0:
        return None
    return lift_from_ev(float(ev), float(f))


# ---------------------------------------------------------------------------
# Сторона: потолок, требуемая точность, L_side (PLAN §0.4)
# ---------------------------------------------------------------------------


def side_ceiling(pairs: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Статистика пар long/short: pooled base, either-доля (потолок), both/neither.

    ``pairs`` — строки с ``y_long``/``y_short`` ∈ {0,1}. Пустой вход -> ValueError.
    """
    if not pairs:
        raise ValueError("pairs is empty")
    yl = [float(p["y_long"]) for p in pairs]
    ys = [float(p["y_short"]) for p in pairs]
    bad = [i for i, (a, b) in enumerate(zip(yl, ys)) if a not in (0.0, 1.0) or b not in (0.0, 1.0)]
    if bad:
        raise ValueError(f"y_long/y_short must be in {{0,1}}, got rows {bad[:5]!r}")
    n = float(len(pairs))
    pooled = (sum(yl) + sum(ys)) / (2.0 * n)
    neither = sum(1.0 for a, b in zip(yl, ys) if a == 0.0 and b == 0.0) / n
    both = sum(1.0 for a, b in zip(yl, ys) if a == 1.0 and b == 1.0) / n
    if pooled <= 0:
        raise ValueError("pooled base must be > 0")
    return {
        "n_pairs": n,
        "y_long": sum(yl) / n,
        "y_short": sum(ys) / n,
        "pooled": pooled,
        "neither": neither,
        "both": both,
        "either": 1.0 - neither,
        "ceiling_lift": (1.0 - neither) / pooled,
    }


def side_lift_from_accuracy(accuracy: float, either: float, pooled_base: float) -> float:
    """Лифт выбранной стороны при точности `accuracy` выбора победившей стороны.

    `base_selected = either · accuracy` (PLAN §0.4); `L_side = base_selected / pooled`.
    """
    if not 0.0 <= accuracy <= 1.0:
        raise ValueError(f"accuracy must be in [0, 1], got {accuracy!r}")
    if pooled_base <= 0:
        raise ValueError("pooled_base must be > 0")
    return side_base_from_accuracy(either, accuracy) / pooled_base


def required_side_accuracy(target_lift: float, pooled_base: float, either: float) -> float:
    """Точность стороны, нужная для `target_lift`: `target_lift · pooled / either`."""
    return side_accuracy_required(target_lift, pooled_base, either)


# ---------------------------------------------------------------------------
# Леджджер: валидация и добавление строк (каждая волна добавляет строку)
# ---------------------------------------------------------------------------


def validate_ledger_row(row: Mapping[str, Any]) -> None:
    """Проверка обязательных полей строки леджера; ValueError при пропуске."""
    missing = [c for c in LEDGER_REQUIRED_FIELDS if c not in row]
    if missing:
        raise ValueError(f"ledger row missing fields: {missing}")


def add_ledger_row(rows: list[dict[str, Any]], row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Добавляет строку в конец леджера после валидации. Мутирует НЕ вход, возвращает копию."""
    validate_ledger_row(row)
    out = [dict(r) for r in rows]
    out.append(dict(row))
    return out


def ledger_header() -> str:
    return "channel | seg | base | L | CI | null_p | WFCV | by-year | EV_net | EV_CI | F | rate | state"


def format_ledger_row(row: Mapping[str, Any]) -> str:
    """Markdown-строка леджера (одна волна = одна строка)."""
    def fmt(v: Any) -> str:
        if v is None:
            return "—"
        if isinstance(v, float):
            return f"{v:+.3f}" if v != 0 and abs(v) < 10 else f"{v:.3f}"
        return str(v)
    cells = []
    for c in LEDGER_REQUIRED_FIELDS:
        if c == "wave":
            continue
        cells.append(fmt(row[c]))
    return " | ".join(cells)
