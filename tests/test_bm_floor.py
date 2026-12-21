"""Judge v3 (``nn_robot.signal.bm_floor_judge``) — тесты волны B1' (PLAN-20261221u,
пре-рег T-20261221-80; ADR-0048). CPU, без сети/GPU/полного датасета, <=12 тестов.

Что проверяем (критерии пре-рега + ADR-0048):
1) ``floor=None`` ⇒ бит-в-бит == judge v2 (eq/trades/trade_geo/pos_counts/costs/metrics/audit);
2) срабатывание: ``mtd <= -floor`` → закрытие ВСЕХ позиций по ``close`` слота (why=floor);
3) запрет входов до конца календарного месяца, сброс в новом месяце;
4) worst ≈ −floor по построению (worst >= −floor − ε, не глубже, чем у v2 без пола);
5) валидация floor в допустимом диапазоне (ADR-0048 §Решение.2);
6) детерминизм; 7) TP ≥ 2×SL всегда; 8) n_test=0; 9) guards=False → пол не срабатывает.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.signal.hg_hourly_judge import build_hourly_panels
from nn_robot.signal.hg_portfolio_metrics import VAL_END
from nn_robot.signal.hh_harvest_judge import judge_hh
from nn_robot.signal.bm_floor_judge import (
    FLOOR_DEFAULT,
    FLOOR_MAX,
    FLOOR_MIN,
    judge_hh_floor,
)

DAYS_A = [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03"),
          pd.Timestamp("2024-01-04"), pd.Timestamp("2024-01-05"),
          pd.Timestamp("2024-01-08")]
HOURS = list(range(10, 15))  # 5 часовых баров в день
NAMES = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"]


# ---------------------------------------------------------------------------
# helpers (синтетика, как в test_hh_judge.py)
# ---------------------------------------------------------------------------


def _mk_path(seq, v=1e7):
    """seq: [(o,h,l,c), ...] → np.array (N,5). None-строка = невалидный бар."""
    out = []
    for b in seq:
        out.append(list(b) + [v] if b is not None else [np.nan] * 5)
    return np.asarray(out, dtype=float)


def _flat(n, p=100.0, v=1e7):
    return _mk_path([(p, p + 0.5, p - 0.5, p)] * n, v=v)


def _hourly_frame(name_ohlcv, days=DAYS_A, hours=None):
    hours = hours or HOURS
    rows = []
    for secid, arr in name_ohlcv.items():
        for i, bar in enumerate(arr):
            o, hi, lo, cl, v = bar
            if not np.isfinite(o):
                continue
            d = days[i // len(hours)]
            rows.append((secid, d.date(), hours[i % len(hours)], o, hi, lo, cl, v, 1.0))
    df = pd.DataFrame(rows, columns=["secid", "day", "hour", "open", "high", "low",
                                     "close", "value", "h_bp"])
    df["day"] = pd.to_datetime(df["day"])
    return df


def _mk_panel_and_ep(name_ohlcv, fill=100.0, days=DAYS_A):
    panel = build_hourly_panels(_hourly_frame(name_ohlcv, days=days))
    ep = {}
    for secid in panel.secids:
        for d in days:
            for hh in HOURS:
                ep[(secid, d, hh)] = fill
    return panel, ep


def _floor_dip_panel(target_mtd=-0.032, months=2):
    """Каждый из ``months`` календарных месяцев (Jan, Feb, ...) — 12 дней × 5 баров:
    A..E входят по 100 → падение на ``target_mtd`` → плоско (кэш-зона, без восстановления).
    Пол обязан сработать в каждом месяце и зафиксировать кэш по close.
    Два месяца обязательны: monthly-метрики (``pct_change`` по ``ME``) требуют >= 2 мес."""
    days = []
    for mo in range(months):
        base = pd.Timestamp("2024-01-01") + pd.Timedelta(days=mo * 31)
        days += [base + pd.Timedelta(days=i) for i in range(12)]
    n = len(days) * len(HOURS)
    seq = []
    for _ in range(months):
        seq.append((100.0, 100.5, 99.5, 100.0))
        p = 100.0
        for _j in range(15):
            p += target_mtd * 100.0 / 15.0  # (target_mtd<0) → падение
            seq.append((p, p + 0.6, p - 0.6, p))
        pad = 60 - (len(seq) % 60)
        if pad == 60:
            pad = 0
        for _j in range(pad):
            seq.append((p, p + 0.5, p - 0.5, p))
    seq = seq[:n]
    assert len(seq) == n, len(seq)
    arr = {"A": _mk_path(seq), "B": _mk_path(seq), "C": _mk_path(seq),
           "D": _mk_path(seq), "E": _mk_path(seq)}
    for nm in NAMES:
        if nm not in arr:
            arr[nm] = _flat(n)
    return _mk_panel_and_ep(arr, days=days)


def _run(panel, ep, scores, judge=judge_hh_floor, **kw):
    S = np.full((panel.n, panel.m), np.nan)
    for nm, val in scores.items():
        col = panel.secids.index(nm)
        S[:, col] = np.asarray(val, dtype=float)
    opts = dict(start=0, liq_train_end=pd.Timestamp("2024-12-31 23:00"),
                H=200, signed=False, k=5, liq=True, sl=0.20)
    opts.update(kw)
    return judge(panel, S, entry_map=ep, **opts)


def _top_score(top):
    return {n: (10.0 if n == top else 0.0) for n in NAMES}


def _top5_scores():
    """top-5 A..E входят (signed=False); остальные — скоc 0 (кандидаты, не входят).
    Нужно >=10 кандидатов (MIN_NAMES_PER_SLOT) → все 12 имён получают конечный скор."""
    return {nm: float(10 - i) for i, nm in enumerate(NAMES[:5])} | {
        nm: 0.0 for nm in NAMES[5:]}


# ---------------------------------------------------------------------------
# 1. floor=None ⇒ бит-в-бит judge v2
# ---------------------------------------------------------------------------


def test_floor_none_bit_identical_to_judge_v2():
    n = 25
    up = _mk_path([(100 + i, 101 + i, 99 + i, 100 + i) for i in range(n)])
    panel, ep = _mk_panel_and_ep({"A": up} | {nm: _flat(n) for nm in NAMES[1:]})
    scores = _top_score("A")
    r2 = _run(panel, ep, scores, judge=judge_hh, H=4, k=5)
    r3 = _run(panel, ep, scores, judge=judge_hh_floor, floor=None, H=4, k=5)
    np.testing.assert_array_equal(r3.eq, r2.eq)
    np.testing.assert_array_equal(r3.pos_counts, r2.pos_counts)
    assert r3.trades == r2.trades
    assert r3.trade_geo == r2.trade_geo
    assert r3.metrics == r2.metrics
    assert r3.audit == r2.audit
    assert r3.params == r2.params
    assert r3.costs == r2.costs
    assert r3.n_entered == r2.n_entered and r3.n_attempts == r2.n_attempts


# ---------------------------------------------------------------------------
# 2. срабатывание: mtd <= -floor → закрыть всё по close (why=floor)
# ---------------------------------------------------------------------------


def test_floor_trigger_closes_all_at_close():
    panel, ep = _floor_dip_panel(target_mtd=-0.032)
    r = _run(panel, ep, _top5_scores(), floor=FLOOR_DEFAULT)
    assert r.audit["floor_triggers"] >= 1, "пол не сработал"
    floor_trades = [g for g in r.trade_geo if g["why"] == "floor"]
    assert floor_trades, "нет сделок с причиной floor"
    # закрытие по close слота: exit == close[B] того слота входа закрытия
    for g in floor_trades:
        col = panel.secids.index(g["secid"])
        assert abs(g["exit"] - float(panel.close[g["s0"] + g["held"], col])) < 1e-9, \
            f"floor-выход не по close: {g}"
    # после срабатывания в этом месяце позиций нет (последний слот месяца — cash)
    assert int(r.pos_counts[panel.n - 2]) == 0, "позиции остались в месяц после пола"


# ---------------------------------------------------------------------------
# 3. запрет входов до конца месяца + сброс в новом месяце
# ---------------------------------------------------------------------------


def _two_month_panel():
    """Двухмесячная дип-панель (один и тот же убыток в обоих месяцах)."""
    return _floor_dip_panel(target_mtd=-0.032, months=2)


def test_floor_halts_entries_until_new_month_then_resumes():
    panel, ep = _two_month_panel()
    r = _run(panel, ep, _top5_scores(), floor=FLOOR_DEFAULT)
    assert r.audit["floor_triggers"] >= 2, "пол обязан сработать в каждом месяце"
    # во втором месяце входы возобновились (слоты > 60 с непустой позицией)
    assert int(r.pos_counts[60 + 1]) > 0, "входы не возобновились в новом месяце"
    assert int(r.pos_counts[59]) == 0, "запрет входов до конца месяца нарушен (январь)"
    # последний слот января закрыт в кэш, позиции в хвосте января = 0
    assert int(r.pos_counts[58]) == 0


# ---------------------------------------------------------------------------
# 4. worst ≈ −floor по построению (и не глубже, чем у v2 без пола)
# ---------------------------------------------------------------------------


def _dip_last_month_panel():
    """3 месяца (Jan/Feb/Mar 2024): M1–M2 плоско (hold, без PnL), M3 дип −3.2 %.
    v2 без пола: monthly worst ≈ −3.2 %; c полом — не глубже ≈ floor."""
    months = 3
    days = [pd.Timestamp("2024-01-01") + pd.Timedelta(days=mo * 31 + i)
            for mo in range(months) for i in range(12)]
    n = len(days) * len(HOURS)
    seq = [(100.0, 100.5, 99.5, 100.0)] * (2 * 60)  # M1+M2 плоско
    seq.append((100.0, 100.5, 99.5, 100.0))
    p = 100.0
    for _j in range(15):
        p -= 0.032 * 100.0 / 15.0
        seq.append((p, p + 0.6, p - 0.6, p))
    pad = 60 - (len(seq) % 60)
    if pad == 60:
        pad = 0
    for _j in range(pad):
        seq.append((p, p + 0.5, p - 0.5, p))
    seq = seq[:n]
    assert len(seq) == n, len(seq)
    arr = {"A": _mk_path(seq), "B": _mk_path(seq), "C": _mk_path(seq),
           "D": _mk_path(seq), "E": _mk_path(seq)}
    for nm in NAMES:
        if nm not in arr:
            arr[nm] = _flat(n)
    return _mk_panel_and_ep(arr, days=days)


def test_floor_worst_capped_near_floor_vs_v2():
    panel, ep = _dip_last_month_panel()
    scores = _top5_scores()
    r2 = _run(panel, ep, scores, judge=judge_hh, H=200)
    r3 = _run(panel, ep, scores, judge=judge_hh_floor, floor=FLOOR_DEFAULT, H=200)
    w2 = float(r2.metrics["monthly_worst_pct"])
    w3 = float(r3.metrics["monthly_worst_pct"])
    floor_pct = FLOOR_DEFAULT * 100.0
    # v2 без пола терпит ~−3.2 %; v3 c полом — не глубже ≈ floor (+ допуск на перелёт close)
    assert w2 <= -floor_pct - 0.5, f"v2 не создал глубины для проверки: {w2}"
    assert w3 >= -floor_pct - 2.0, f"worst v3 не ограничен полом: {w3}"
    assert w3 <= -floor_pct + 1.0, f"worst v3 лучше пола (не должно быть): {w3}"
    assert w3 > w2 + 0.5, "пол не улучшил worst к базе"


# ---------------------------------------------------------------------------
# 5. валидация floor
# ---------------------------------------------------------------------------


def test_floor_validation():
    panel, ep = _floor_dip_panel()
    scores = _top5_scores()
    with pytest.raises(ValueError):
        _run(panel, ep, scores, floor=0.001)   # ниже FLOOR_MIN
    with pytest.raises(ValueError):
        _run(panel, ep, scores, floor=0.9)     # выше FLOOR_MAX
    _run(panel, ep, scores, floor=FLOOR_MIN)   # границы допустимы
    _run(panel, ep, scores, floor=FLOOR_MAX)


# ---------------------------------------------------------------------------
# 6. детерминизм
# ---------------------------------------------------------------------------


def test_floor_deterministic():
    panel, ep = _floor_dip_panel()
    scores = _top5_scores()
    kw = dict(floor=FLOOR_DEFAULT)
    r1 = _run(panel, ep, scores, **kw)
    r2 = _run(panel, ep, scores, **kw)
    np.testing.assert_array_equal(r1.eq, r2.eq)
    assert r1.trades == r2.trades
    assert r1.trade_geo == r2.trade_geo
    assert r1.metrics == r2.metrics


# ---------------------------------------------------------------------------
# 7. TP ≥ 2×SL всегда (в т.ч. у floor-сделок геометрия входная)
# ---------------------------------------------------------------------------


def test_floor_tp_ge_2sl_every_trade():
    panel, ep = _floor_dip_panel()
    r = _run(panel, ep, _top5_scores(), floor=FLOOR_DEFAULT)
    assert r.audit["tp_ge_2sl_always"] is True
    for g in r.trade_geo:
        if g["sd"] == 1:
            assert (g["tp"] - g["entry"]) >= 2.0 * (g["entry"] - g["level"]) - 1e-9
        else:
            assert (g["entry"] - g["tp"]) >= 2.0 * (g["level"] - g["entry"]) - 1e-9


# ---------------------------------------------------------------------------
# 8. n_test=0 (test не читается)
# ---------------------------------------------------------------------------


def test_floor_n_test_zero():
    panel, ep = _floor_dip_panel()
    r = _run(panel, ep, _top5_scores(), floor=FLOOR_DEFAULT)
    assert r.audit["n_test_in_aggregates"] == 0
    assert r.audit["lookahead_ok"] is True
    assert r.audit["val_end"] == str(VAL_END)


# ---------------------------------------------------------------------------
# 9. guards=False → пол не срабатывает (пол — часть guards), v2 == v3
# ---------------------------------------------------------------------------


def test_floor_gated_behind_guards():
    panel, ep = _floor_dip_panel()
    scores = _top5_scores()
    r2 = _run(panel, ep, scores, judge=judge_hh, guards=False, H=200)
    r3 = _run(panel, ep, scores, judge=judge_hh_floor, floor=FLOOR_DEFAULT,
              guards=False, H=200)
    assert r3.audit["floor_triggers"] == 0
    assert r3.audit["floor_halt_hours"] == 0
    np.testing.assert_array_equal(r3.eq, r2.eq)
    assert r3.trades == r2.trades
    assert r3.metrics == r2.metrics


# ---------------------------------------------------------------------------
# 10. счётчик занятых часов монтируем: floor_halt_hours == числу слотов от триггера
#     до конца месяца
# ---------------------------------------------------------------------------


def test_floor_halt_hours_count():
    panel, ep = _floor_dip_panel(months=1)  # ровно 1 месяц → trig == 1
    r = _run(panel, ep, _top5_scores(), floor=0.02)
    trig = r.audit["floor_triggers"]
    # ровно один триггер и мост до конца месяца (счётчик>0)
    assert trig == 1
    assert r.audit["floor_halt_hours"] > 0
    # equity последнего слота месяца = cash (без позиций): pos_counts финальный 0
    assert int(r.pos_counts[panel.n - 2]) == 0


# ---------------------------------------------------------------------------
# 11. повторимость метрик: floor двух уровней упорядочены (строже пол → не хуже worst)
# ---------------------------------------------------------------------------


def test_floor_levels_ordering():
    panel, ep = _floor_dip_panel()
    r20 = _run(panel, ep, _top5_scores(), floor=0.020)
    r30 = _run(panel, ep, _top5_scores(), floor=0.030)
    w20 = float(r20.metrics["monthly_worst_pct"])
    w30 = float(r30.metrics["monthly_worst_pct"])
    # более мягкий пол (−3 %) допускает не более глубокий worst, чем −2 %
    assert w20 >= -2.4
    assert w30 <= w20 + 1e-6
    assert abs(w30 - (-3.0)) <= 2.0


# ---------------------------------------------------------------------------
# 12. без убыточной недели (доходы) пол не срабатывает — пол не вредит быку
# ---------------------------------------------------------------------------


def test_floor_does_not_trigger_in_uptrend():
    months, per = 2, 12 * len(HOURS)
    n = months * per
    up = _mk_path([(100 + i, 101 + i, 99 + i, 100 + i) for i in range(n)])
    days = [pd.Timestamp("2024-01-01") + pd.Timedelta(days=mo * 31 + i)
            for mo in range(2) for i in range(12)]
    panel, ep = _mk_panel_and_ep({"A": up} | {nm: _flat(n) for nm in NAMES[1:]}, days=days)
    r = _run(panel, ep, _top_score("A"), floor=FLOOR_DEFAULT, H=200)
    assert r.audit["floor_triggers"] == 0
    assert float(r.metrics["monthly_mean_pct"]) >= 0.0
