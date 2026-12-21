"""H1 — факторы ``nw`` и ``cost``: политика и измерители (PLAN-20261220t, T-20261220-68).

Волна H1 (CPU): OOF-скор B0 по train+val, рабочая точка H8/cap16/SL2, факт тарифа
(10 бп RT), сетка политики и атрибуция хвоста.  Здесь — чистые helper-функции
без RNG и без I/O (тестируются в ``tests/test_hh_h1_policy.py``); серверная часть
— ``scripts/diag/hh_h1_20261220.py``.

Контракт (тождество §0.2): ``R_мес ≈ nw × (EV_gross − cost)``, где ``nw = Σw/мес`` —
развёрнутый вес нотионала в месяц, ``EV`` — бп на сделку.  ``test`` ≥ 2025-04-24
не читается; панель ≤ VAL_END (guard в judge, ADR-0044).
"""
from __future__ import annotations

import numpy as np

MIN_NAMES_PER_SLOT = 10          # минимум кандидатов в слоте (parity с judge)
GATE_Q_DEFAULT = 0.5             # верхняя половина маржи |score−μ| (по умолчанию)
GATE_Q_LOW = 0.33                # «жёсткий» δ-гейт (чувствительность)
SL_DEFAULT = 0.02
TP_MULT = 2.0


def delta_gate_scores(S: np.ndarray, q: float = GATE_Q_DEFAULT,
                      min_names: int = MIN_NAMES_PER_SLOT) -> np.ndarray:
    """δ-гейт: в слоте оставить только имена с маржей ``|score − μ|`` ≥ q-перцентиля.

    ``S`` — ``(n_slots, m)``, NaN = нет кандидата.  Для каждого слота с числом
    финитных скоров ≥ ``min_names``: ``μ = mean(финитные)``, ``margin = |score−μ|``,
    порог = ``np.quantile(margin_финитных, q)``; скоры с маржой < порога — в NaN.
    Слоты с < ``min_names`` финитных скоров НЕ трогаем (в них и так мало кандидатов).

    ``q=0`` — no-op (возвращает копию).  Детерминированно, без RNG.
    """
    Sg = np.array(S, dtype=float, copy=True)
    if not (0.0 <= q < 1.0):
        raise ValueError(f"q должен быть в [0, 1), получено {q}")
    if q == 0.0:
        return Sg
    for s in range(Sg.shape[0]):
        row = Sg[s]
        fin = np.isfinite(row)
        if fin.sum() < min_names:
            continue
        mu = float(row[fin].mean())
        margin = np.abs(row[fin] - mu)
        thr = float(np.quantile(margin, q))
        drop = fin & (np.abs(row - mu) < thr)
        Sg[s, drop] = np.nan
    return Sg


def monthly_nw(weights_by_month: list[list[float]]) -> list[float]:
    """``nw`` по месяцам = Σ весов сделок за месяц (тождество §0.2).

    ``weights_by_month`` — список списков весов ``w`` (доля NAV на входе) по
    месяцам.  Возвращает список ``Σw`` на месяц (0 для пустого месяца = 0 сделок).
    """
    return [float(np.sum(np.asarray(w, dtype=float))) if w else 0.0
            for w in weights_by_month]


def nw_mean(weights_by_month: list[list[float]]) -> float:
    """Средний ``nw`` вес.-сделок/мес по АКТИВНЫМ месяцам книги.

    Активный месяц — с ≥1 сделкой (Σw > 0).  Пустые календарные месяцы до первого
    входа (warmup / начало OOF-покрытия) в знаменатель не входят — иначе nw
    дефлируется числом неактивных месяцев (семантика H0: nw 10.33 по val-окну).
    """
    nw = monthly_nw(weights_by_month)
    active = [float(x) for x in nw if x > 0]
    return float(np.mean(active)) if active else 0.0


def se_ev_bp(r: np.ndarray) -> float:
    """Стандартная ошибка EV (бп) по сделкам с доходностями ``r``."""
    r = np.asarray(r, dtype=float)
    if len(r) < 2:
        return float("nan")
    return float(r.std(ddof=1) / np.sqrt(len(r)) * 1e4)


def ev_bp(r: np.ndarray) -> float:
    """EV (бп) = mean(r) × 1e4."""
    r = np.asarray(r, dtype=float)
    return float(r.mean() * 1e4) if len(r) else float("nan")


def tariff_ev_net(ev_gross_bp: float, cost_bp_rt: float) -> float:
    """EV_net (бп) из EV_gross при round-trip издержках ``cost_bp_rt``."""
    return ev_gross_bp - cost_bp_rt


def gap_through_stop_count(trade_geo: list[dict]) -> dict:
    """Число сделок, где бар открылся ЗА уровнем (gap-fill): выход по open у
    стопа/тейка «прыгнул» через уровень.  ``trade_geo`` — записи судьи (r, sd,
    entry, level, tp, exit, why).  Долг: SL-gap если why=='sl' и exit прошёл level
    (long: exit < level; short: exit > level).  TP-gap аналогично по tp.
    """
    out = {"sl_gap": 0, "tp_gap": 0, "total": 0}
    for g in trade_geo:
        sd = int(g["sd"])
        why = str(g.get("why", ""))
        exit_ = float(g["exit"])
        if why == "sl":
            level = float(g["level"])
            if (sd == 1 and exit_ < level) or (sd == -1 and exit_ > level):
                out["sl_gap"] += 1
                out["total"] += 1
        elif why == "tp":
            tp = float(g["tp"])
            if (sd == 1 and exit_ > tp) or (sd == -1 and exit_ < tp):
                out["tp_gap"] += 1
                out["total"] += 1
    return out


def worst_months_rows(trade_geo: list[dict], slot_month_of: np.ndarray,
                      n_months: int) -> list[dict]:
    """По-месячная атрибуция PnL (Σ w·r) и числа сделок.

    ``slot_month_of`` — ``(n_slots,)`` номер месяца для каждого слота входа
    (0-based календарный ранг); ``n_months`` — длина книги.  Возвращает список
    dict'ов (месяц 0..n_months-1), отсортированный по убыванию потерь
    (худшие месяцы первыми).
    """
    acc: dict[int, dict] = {}
    for g in trade_geo:
        mo = int(slot_month_of[int(g["s0"])])
        e = acc.setdefault(mo, {"month": mo, "sum_wr_pct": 0.0, "n": 0})
        e["sum_wr_pct"] += float(g["w"]) * float(g["r"]) * 100.0
        e["n"] += 1
    rows = [acc[mo] for mo in range(n_months) if mo in acc]
    return sorted(rows, key=lambda d: d["sum_wr_pct"])


def name_cluster_pnl(trade_geo: list[dict]) -> dict:
    """PnL и число сделок по именам (для атрибуции «кластеры имён» хвоста)."""
    acc: dict[str, dict] = {}
    for g in trade_geo:
        secid = str(g.get("secid", "?"))
        e = acc.setdefault(secid, {"sum_wr_pct": 0.0, "n": 0})
        e["sum_wr_pct"] += float(g["w"]) * float(g["r"]) * 100.0
        e["n"] += 1
    by_pnl = sorted(acc.items(), key=lambda kv: kv[1]["sum_wr_pct"])
    return {
        "worst": [{"secid": k, **v} for k, v in by_pnl[:10]],
        "best": [{"secid": k, **v} for k, v in by_pnl[-5:]][::-1],
    }


def gear_plan(S_margin: np.ndarray, k: int = 5) -> np.ndarray:
    """Рабочая «геометрия»: для каждого слота — ранк маржи (для отчёта).

    Возвращает ``(n_slots, k)`` индексов имён по убыванию маржи.  Не используется
    судьёй (в нём отбор свой); это диагностический помощник H1/H2.
    """
    out: list[np.ndarray] = []
    for s in range(S_margin.shape[0]):
        row = S_margin[s]
        fin = np.isfinite(row)
        ii = np.flatnonzero(fin)
        if len(ii) < 2:
            out.append(np.full(k, -1, dtype=np.int64))
            continue
        mu = float(row[ii].mean())
        marg = np.abs(row[ii] - mu)
        top = ii[np.argsort(-marg, kind="stable")[:k]]
        pad = np.full(k, -1, dtype=np.int64)
        pad[: len(top)] = top
        out.append(pad)
    return np.vstack(out)


def cooldown_mask(trade_geo: list[dict], cool_slots: int, n_slots: int,
                  m_names: int, name_col_of: dict[str, int] | None = None) -> np.ndarray:
    """Приближённая маска cooldown (диагностика H1, статeless): запрет входа имени
    в течение ``cool_slots`` слотов ПОСЛЕ его выхода (по записям baseline-книги).

    ``name_col_of`` — ``{secid: name_col}``; если None — берётся из ``secid`` полей
    (строки ``(slot, name_col)``).  Возвращает булеву матрицу ``(n_slots, m_names)``:
    ``True`` = вход разрешён.  Точная stateful-реализация — машина H3 (расширение
    судьи); здесь — чувствительность к частоте повторного входа, чтобы H1 показал,
    что cooldown режет ``nw`` и не улучшает ``nw×EV``.
    """
    S = np.ones((n_slots, m_names), dtype=bool)
    for g in trade_geo:
        if name_col_of is not None:
            col = name_col_of.get(str(g.get("secid", "?")))
            if col is None:
                continue
        else:
            col = int(g.get("name_col", -1))
        if col < 0 or col >= m_names:
            continue
        s0 = int(g["s0"])
        if cool_slots <= 0:
            continue
        lo = max(s0 + 1, 0)                     # после выхода (s0 = вход; held известен)
        hi = min(s0 + 1 + cool_slots, n_slots)
        S[lo:hi, col] = False
    return S


__all__ = [
    "delta_gate_scores", "monthly_nw", "nw_mean", "se_ev_bp", "ev_bp",
    "tariff_ev_net", "gap_through_stop_count", "worst_months_rows",
    "name_cluster_pnl", "gear_plan", "cooldown_mask",
    "MIN_NAMES_PER_SLOT", "GATE_Q_DEFAULT", "GATE_Q_LOW", "SL_DEFAULT", "TP_MULT",
]
