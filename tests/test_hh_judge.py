"""Judge v2 (``nn_robot.signal.hh_harvest_judge``) — тесты волны H0 (PLAN-20261220t,
пре-рег T-20261220-67; ADR-0045). CPU, без сети/GPU/полного датасета, <=12 тестов.

Что проверяем (список плана §H0 п.2):
TP≥2×SL в каждой сделке; SL-first при одновременном таче; шорт-зеркало и корректная
доходность шорта ``r = side×(exit/entry−1)`` (не ``entry/exit−1``); gap-fill (SL хуже /
TP лучше по open); time-exit по собственным барам + потолок ``wall_cap``; guards
(чекпоинт −3 % по close NAV со state-based release); детерминизм; n_test=0; no-lookahead
(шок после t не влияет на более ранние решения — каузальность); вход T+7 мин (entry_map)
и пропуск кандидата без фила (без ``break``); PIT-ликвидность (порог только по train);
сайзинг (k-кап, вес, издержки, cost drag).

Мост-инвариант на оракуле/random (верификация V) — тяжёлый, в канон-пробе
``scripts/diag/hh_h0_20261220.py``, сюда не входит.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nn_robot.signal.hg_hourly_judge import build_hourly_panels
from nn_robot.signal.hg_portfolio_metrics import VAL_END
from nn_robot.signal.hh_harvest_judge import (
    COST_BP_PER_SIDE,
    build_entry_map,
    judge_hh,
    train_liquidity_mask,
)

DAYS_A = [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03"),
          pd.Timestamp("2024-01-04"), pd.Timestamp("2024-01-05"),
          pd.Timestamp("2024-01-08")]
HOURS = list(range(10, 15))  # 5 часовых баров в день
NAMES = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"]


# ---------------------------------------------------------------------------
# helpers (синтетика)
# ---------------------------------------------------------------------------


def _days(n, start="2024-02-01"):
    """n различных торговых дат (календарь не важен — синтетика)."""
    base = pd.Timestamp(start)
    return [base + pd.Timedelta(days=i) for i in range(n)]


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


def _run(panel, ep, scores, **kw):
    S = np.full((panel.n, panel.m), np.nan)
    for nm, val in scores.items():
        col = panel.secids.index(nm)
        if np.isscalar(val):
            S[:, col] = float(val)
        else:
            S[:, col] = np.asarray(val, dtype=float)
    opts = dict(start=0, liq_train_end=pd.Timestamp("2024-12-31 23:00"),
                H=8, signed=True, k=5, liq=True)
    opts.update(kw)
    return judge_hh(panel, S, entry_map=ep, **opts)


def _top_score(top):
    return {n: (10.0 if n == top else 0.0) for n in NAMES}


def _top_panel(top, seq, n, fill=100.0, days=DAYS_A):
    """Панель: top — заданный путь (список (o,h,l,c)/None), остальные имена — плоские."""
    arr = {top: _mk_path(seq)}
    arr.update({nm: _flat(n) for nm in NAMES if nm != top})
    return _mk_panel_and_ep(arr, fill=fill, days=days)


# ---------------------------------------------------------------------------
# 1. детерминизм
# ---------------------------------------------------------------------------


def test_judge_is_deterministic():
    n = 25
    up = _mk_path([(100 + i, 101 + i, 99 + i, 100 + i) for i in range(n)])
    panel, ep = _mk_panel_and_ep({"A": up} | {nm: _flat(n) for nm in NAMES[1:]})
    kwargs = dict(signed=False, H=2)
    r1 = _run(panel, ep, _top_score("A"), **kwargs)
    r2 = _run(panel, ep, _top_score("A"), **kwargs)
    np.testing.assert_array_equal(r1.eq, r2.eq)
    assert r1.metrics == r2.metrics
    assert r1.trades == r2.trades
    assert r1.trade_geo == r2.trade_geo


# ---------------------------------------------------------------------------
# 2. TP >= 2×SL в каждой сделке (геометрия уровней)
# ---------------------------------------------------------------------------


def test_tp_ge_2sl_in_every_trade():
    n = 25
    up = _mk_path([(100 + i, 101 + i, 99 + i, 100 + i) for i in range(n)])
    panel, ep = _mk_panel_and_ep({"A": up} | {nm: _flat(n) for nm in NAMES[1:]})
    r = _run(panel, ep, _top_score("A"), signed=False, H=2)
    assert len(r.trade_geo) > 0
    assert r.audit["tp_ge_2sl_always"] is True
    for g in r.trade_geo:
        if g["sd"] == 1:
            assert (g["tp"] - g["entry"]) >= 2.0 * (g["entry"] - g["level"]) - 1e-9
        else:
            assert (g["entry"] - g["tp"]) >= 2.0 * (g["level"] - g["entry"]) - 1e-9


# ---------------------------------------------------------------------------
# 3. SL-first при одновременном таче обоих уровней в одном баре
# ---------------------------------------------------------------------------


def test_sl_first_both_touch_same_bar():
    n = 25
    # A long: entry 100, SL 98, TP 104; бар idx1 (100,105,97,102) — оба уровня в баре
    seq = [(100.0, 100.5, 99.5, 100.0)]          # входной бар (s0)
    seq += [(100.0, 105.0, 97.0, 102.0)]         # событие (s1): оба уровня
    seq += [(102.0, 102.5, 101.5, 102.0)] * (n - 2)
    panel, ep = _top_panel("A", seq, n)
    r = _run(panel, ep, _top_score("A"), signed=False)
    a = [g for g in r.trade_geo if g["secid"] == "A"]
    assert a, "A должен был войти и выйти"
    # самая ранняя сделка A — выход по SL (SL-first при одновременном таче обоих уровней)
    g0 = min(a, key=lambda g: g["s0"])
    assert g0["why"] == "sl", f"SL-first нарушен: {g0}"
    assert abs(g0["exit"] - 98.0) < 1e-9
    assert abs(g0["r"] - (-0.02)) < 1e-9
    # геометрия: TP ≥ 2×SL на входе
    assert abs(g0["tp"] - 104.0) < 1e-9


# ---------------------------------------------------------------------------
# 4. шорт-зеркало и корректная доходность шорта r = side×(exit/entry−1)
# ---------------------------------------------------------------------------


def test_short_return_mirror_formula():
    n = 25

    # Run L — лонг теряет: entry 100, SL 98; событие s1 (100,100,96,98) → exit 98, r=-0.02
    panel, ep = _top_panel("A", [(100.0, 100.5, 99.5, 100.0)]
                           + [(100.0, 100.0, 96.0, 98.0)]
                           + [(98.0, 98.5, 97.5, 98.0)] * (n - 2), n)
    rl = _run(panel, ep, _top_score("A"), signed=False)
    gl = next(g for g in rl.trade_geo if g["secid"] == "A")
    assert gl["why"] == "sl"
    assert abs(gl["r"] - (-0.02)) < 1e-9

    # Run S — шорт теряет зеркально: entry 100, SL 102; событие s1 (100,102,98,101)
    panel, ep = _top_panel("B", [(100.0, 100.5, 99.5, 100.0)]
                           + [(100.0, 102.0, 98.0, 101.0)]
                           + [(101.0, 101.5, 100.5, 101.0)] * (n - 2), n)
    rs = _run(panel, ep, {nm: (-10.0 if nm == "B" else 0.0) for nm in NAMES})
    gs = next(g for g in rs.trade_geo if g["secid"] == "B")
    assert gs["sd"] == -1
    assert abs(gs["r"] - (-0.02)) < 1e-9, f"зеркало лонга нарушено: {gs['r']}"

    # Run P — шорт зарабатывает на падении: entry 100, TP 96; событие s1 (100,99,95,96)
    panel, ep = _top_panel("B", [(100.0, 100.5, 99.5, 100.0)]
                           + [(100.0, 99.0, 95.0, 96.0)]
                           + [(96.0, 96.5, 95.5, 96.0)] * (n - 2), n)
    rp = _run(panel, ep, {nm: (-10.0 if nm == "B" else 0.0) for nm in NAMES})
    gp = next(g for g in rp.trade_geo if g["secid"] == "B")
    assert gp["why"] == "tp"
    # формула: r = -(96/100 - 1) = +0.04 (НЕ -(100/96 - 1) = +0.0417)
    assert abs(gp["r"] - 0.04) < 1e-9, f"r = side×(exit/entry−1) нарушено: {gp['r']}"


# ---------------------------------------------------------------------------
# 5. gap-fill — бар открылся за уровнем → исполнение по open
# ---------------------------------------------------------------------------


def test_gap_fill_executes_at_open():
    n = 25

    # лонг SL: гэп вниз через SL → exit по open 97 (хуже SL) → r = -0.03
    seq_a = [(100.0, 100.5, 99.5, 100.0)] + [(97.0, 97.5, 96.0, 97.0)] \
        + [(97.0, 97.5, 96.5, 97.0)] * (n - 2)
    panel, ep = _top_panel("A", seq_a, n)
    r = _run(panel, ep, _top_score("A"), signed=False)
    ga = next(g for g in r.trade_geo if g["secid"] == "A")
    assert ga["why"] == "sl" and abs(ga["exit"] - 97.0) < 1e-9 and abs(ga["r"] - (-0.03)) < 1e-9

    # шорт SL: гэп вверх через SL → exit по open 103 → r = -0.03
    seq_b = [(100.0, 100.5, 99.5, 100.0)] + [(103.0, 104.0, 102.5, 103.0)] \
        + [(103.0, 103.5, 102.5, 103.0)] * (n - 2)
    panel, ep = _top_panel("B", seq_b, n)
    r = _run(panel, ep, {nm: (-10.0 if nm == "B" else 0.0) for nm in NAMES})
    gb = next(g for g in r.trade_geo if g["secid"] == "B")
    assert gb["why"] == "sl" and abs(gb["exit"] - 103.0) < 1e-9 and abs(gb["r"] - (-0.03)) < 1e-9

    # лонг TP: гэп вверх через TP → exit по open 106 (лучше TP) → r = +0.06
    seq_c = [(100.0, 100.5, 99.5, 100.0)] + [(106.0, 107.0, 105.0, 106.0)] \
        + [(106.0, 107.0, 105.5, 106.0)] * (n - 2)
    panel, ep = _top_panel("C", seq_c, n)
    r = _run(panel, ep, _top_score("C"), signed=False)
    gc = next(g for g in r.trade_geo if g["secid"] == "C")
    assert gc["why"] == "tp" and abs(gc["exit"] - 106.0) < 1e-9 and abs(gc["r"] - 0.06) < 1e-9


# ---------------------------------------------------------------------------
# 6. time-exit по собственным барам + потолок wall_cap
# ---------------------------------------------------------------------------


def test_time_exit_own_bars_and_wall_cap():
    n = 25
    names = NAMES[1:]

    # A непрерывная: H=2 → hold 2 по own-барам
    panel, ep = _top_panel("A", [(100.0, 101.0, 99.0, 100.0)] * n, n)
    r = _run(panel, ep, _top_score("A"), signed=False, H=2)
    ga = next(g for g in r.trade_geo if g["secid"] == "A")
    assert ga["why"] == "time" and ga["held"] == 2

    # A с гэпами (валидна в чётных слотах): H=2 → hold 4 (own-бары идут медленнее)
    seq = [None if i % 2 else (100.0, 101.0, 99.0, 100.0) for i in range(n)]
    panel, ep = _top_panel("A", seq, n)
    r = _run(panel, ep, _top_score("A"), signed=False, H=2)
    ga = next(g for g in r.trade_geo if g["secid"] == "A")
    assert ga["why"] == "time" and ga["held"] == 4

    # тот же A + wall_cap=2 → потолок на 2-м слоте (hold 2 <= wall_cap)
    r = _run(panel, ep, _top_score("A"), signed=False, H=2, wall_cap=2)
    ga = next(g for g in r.trade_geo if g["secid"] == "A")
    assert ga["why"] == "time" and ga["held"] == 2
    assert ga["held"] <= 2


# ---------------------------------------------------------------------------
# 7. guards: чекпоинт −3 % по close NAV со state-based release
# ---------------------------------------------------------------------------


def _guard_panel(recover_to):
    """B: entry 100 → dip −17 % (15 бар) → recover до recover_to (18 бар) → flat.
    Единственный месяц (12 дней×5 бар), чтобы mtd-триггер был чистым."""
    n = 60
    seq = [(100.0, 100.5, 99.5, 100.0)]
    p = 100.0
    for _ in range(15):
        p -= 17.0 / 15.0
        seq.append((p, p + 0.6, p - 0.6, p))
    for i in range(18):
        q = 83.0 + (recover_to - 83.0) * (i + 1) / 18.0
        seq.append((q, q + 0.6, q - 0.6, q))
    tail = [(recover_to, recover_to + 0.5, recover_to - 0.5, recover_to)] * (n - len(seq))
    seq += tail
    assert len(seq) == n, len(seq)
    days = [pd.Timestamp("2024-02-01") + pd.Timedelta(days=i) for i in range(12)]
    arr = {"B": _mk_path(seq)}
    for nm in NAMES:
        if nm != "B":
            arr[nm] = _flat(n)
    return _mk_panel_and_ep(arr, days=days)


def test_guards_checkpoint_defensive_state_based_release():
    # --- сценарий A: просадка БЕЗ восстановления (defensive держится, входы блокированы) ---
    panel, ep = _guard_panel(83.0)
    scores = _top_score("A")
    rg = _run(panel, ep, scores, signed=False, k=5, sl=0.20, H=8)
    ro = _run(panel, ep, scores, signed=False, k=5, sl=0.20, H=8, guards=False)

    # guards off → счётчики guards не растут
    assert ro.defensive_hours == 0 and ro.daily_stop_hours == 0 and ro.daily_cash_hours == 0
    # чекпоинт −3 % по close NAV сработал (defensive engaged)
    assert rg.defensive_hours > 0, "чекпоинт −3 % не сработал"
    # NAV реально падал ниже −3 %
    assert float(rg.eq[np.isfinite(rg.eq)].min()) <= 0.97
    # defensive заблокировал повторные входы в просадке: входов существенно меньше
    assert rg.n_entered < ro.n_entered, "defensive не подавил входы"
    # при включённых guards нет входов после достижения чекпоинта (нет удержания в просадке)
    lo = np.flatnonzero(np.isfinite(rg.eq) & (rg.eq <= 0.97))
    assert len(lo) > 0
    for g in rg.trade_geo:
        # входы разрешены только до первого пробития чекпоинта либо после его восстановления
        if g["s0"] > lo[0] + 1:
            assert g["s0"] > lo[-1], f"вход во время defensive: {g}"

    # --- сценарий B: просадка с восстановлением → state-based release ---
    panel, ep = _guard_panel(108.0)
    rg = _run(panel, ep, scores, signed=False, k=5, sl=0.20, H=40)
    # defensive сработал, но НЕ заблокирован навечно
    assert rg.defensive_hours > 0
    # NAV восстановился выше чекпоинта → defensive released
    lo = np.flatnonzero(np.isfinite(rg.eq) & (rg.eq <= 0.97))
    assert len(lo) > 0 and lo[-1] < panel.n - 1
    assert float(rg.eq[np.isfinite(rg.eq)].max()) > 0.97 + 1e-9
    # после релиза входы возобновились (позиции держатся в хвосте)
    assert int(rg.pos_counts[panel.n - 2]) > 0, "state-based release не наступил"


# ---------------------------------------------------------------------------
# 8. n_test=0 (test не читается) и аудит
# ---------------------------------------------------------------------------


def test_n_test_zero_and_val_end():
    n = 25
    panel, ep = _mk_panel_and_ep(
        {"A": _mk_path([(100.0, 101.0, 99.0, 100.0)] * n)} | {nm: _flat(n) for nm in NAMES[1:]})
    r = _run(panel, ep, _top_score("A"), signed=False)
    assert r.audit["n_test_in_aggregates"] == 0
    assert r.audit["lookahead_ok"] is True
    assert r.audit["val_end"] == str(VAL_END)

    # панель с днём >= VAL_END+1 → AssertionError (защита от чтения test)
    bad = _hourly_frame({"A": _mk_path([(100.0, 101.0, 99.0, 100.0)] * 5)},
                        days=_days(5, start="2025-04-24"))
    try:
        build_hourly_panels(bad)
    except AssertionError:
        pass
    else:
        raise AssertionError("панель с test-днём (>=2025-04-24) не была отклонена")


# ---------------------------------------------------------------------------
# 9. no-lookahead: шок ПОСЛЕ t не влияет на решения до t
# ---------------------------------------------------------------------------


def test_no_lookahead_future_shock_is_causal():
    n = 25
    names = NAMES[1:]
    K = 10

    base = _flat(n)
    shock = _mk_path([(100.0, 100.5, 99.5, 100.0)] * K
                     + [(200.0, 201.0, 199.0, 200.0)] * (n - K))
    p1, e1 = _mk_panel_and_ep({"A": base} | {nm: _flat(n) for nm in names})
    p2, e2 = _mk_panel_and_ep({"A": shock} | {nm: _flat(n) for nm in names})
    rb = _run(p1, e1, _top_score("A"), signed=False)
    rs = _run(p2, e2, _top_score("A"), signed=False)

    np.testing.assert_array_equal(rb.eq[:K], rs.eq[:K])
    # сделки, полностью завершившиеся ДО бара K (используют только бары < K) — идентичны
    pre_b = sorted((g["r"], g["s0"], g["why"], g["w"]) for g in rb.trade_geo
                   if g["s0"] + g["held"] < K)
    pre_s = sorted((g["r"], g["s0"], g["why"], g["w"]) for g in rs.trade_geo
                   if g["s0"] + g["held"] < K)
    assert pre_b == pre_s


# ---------------------------------------------------------------------------
# 10. вход T+7 мин (entry_map) и пропуск кандидата без фила (без break)
# ---------------------------------------------------------------------------


def test_entry_fill_tplus7_and_missed_skip_without_abort():
    n = 25
    names = NAMES[1:]
    panel, ep = _mk_panel_and_ep(
        {"A": _mk_path([(100.0, 101.0, 99.0, 100.0)] * n)} | {nm: _flat(n) for nm in names},
        fill=100.25)

    # fill подставляется из entry-таблицы (T+7), не из close решения
    et = [(secid, d, hh, 7, 100.25, True)
          for secid in panel.secids for d in DAYS_A for hh in HOURS]
    tbl = pd.DataFrame(et, columns=["secid", "day", "hour", "delay_min", "entry_open", "has"])
    ep2 = build_entry_map(tbl, delay_min=7)
    r = _run(panel, ep2, _top_score("A"), signed=False)
    ga = [g for g in r.trade_geo if g["secid"] == "A"]
    assert ga and all(abs(g["entry"] - 100.25) < 1e-12 for g in ga)
    assert r.n_entered >= 1

    # пустая карта филов: кандидаты пропускаются (без break), слоты обработаны
    r0 = _run(panel, {}, _top_score("A"), signed=False)
    assert r0.n_entered == 0
    assert r0.n_missed_fill == r0.n_attempts and r0.n_attempts >= 1
    assert abs(float(r0.eq[panel.n - 2]) - 1.0) < 1e-9  # последний обработанный слот

    # частичная карта (чётные слоты-дни) → и missed, и entered > 0 (skip не ломает поток)
    slot_days = [v for v in dict.fromkeys(panel.slot_day)]
    even_days = {v for i, v in enumerate(slot_days) if i % 2 == 0}
    part = {(secid, d, hh): 100.25
            for secid in panel.secids for d in even_days for hh in HOURS}
    rh = _run(panel, part, _top_score("A"), signed=False, H=2)
    assert rh.n_missed_fill >= 1 and rh.n_entered >= 1


# ---------------------------------------------------------------------------
# 11. PIT-ликвидность: порог только по train
# ---------------------------------------------------------------------------


def test_pit_liquidity_filter_uses_train_only():
    n = 25
    names = NAMES[1:]
    train_end = pd.Timestamp("2024-01-03 23:00")  # после первого дня
    liquid = [nm for nm in names if nm != "E"]  # B..L без E — ликвидны (10 имён)
    arr = {nm: _flat(n) for nm in liquid}
    # E: оборот только в val-днях (после train_end), в train — отсутствует
    arr["E"] = _mk_path([None] * (len(HOURS) * 2)
                        + [(100.0, 100.5, 99.5, 100.0)] * (n - len(HOURS) * 2))
    panel, ep = _mk_panel_and_ep(arr, fill=100.0)

    mask = train_liquidity_mask(panel, train_end=train_end, min_value=3_000_000.0)
    assert not mask[panel.secids.index("E")]
    for nm in liquid:
        assert mask[panel.secids.index(nm)]

    # даже при доминирующем скоре E не входит (исключена по train-ликвидности)
    scores = {nm: (10.0 if nm == "E" else 0.5) for nm in panel.secids}
    r = _run(panel, ep, scores, signed=False, liq_train_end=train_end)
    assert not any(g["secid"] == "E" for g in r.trade_geo)
    assert any(g["secid"] != "E" for g in r.trade_geo)


# ---------------------------------------------------------------------------
# 12. сайзинг: k-кап, вес, издержки, cost drag
# ---------------------------------------------------------------------------


def test_sizing_k_cap_weight_and_cost():
    n = 40
    days = _days(n)
    # мягкий тренд вверх: NAV не раздувается, open-позиции на конце малы
    arr = {nm: _mk_path([(100 + 0.2 * i + j, 100.5 + 0.2 * i + j, 99.5 + 0.2 * i + j,
                          100 + 0.2 * i + j) for i in range(n)]) for j, nm in enumerate(NAMES[:6])}
    arr.update({nm: _flat(n) for nm in NAMES[6:]})
    panel, ep = _mk_panel_and_ep(arr, fill=100.0, days=days)
    scores = {nm: float(10 - i) for i, nm in enumerate(NAMES)}
    r = _run(panel, ep, scores, signed=False, H=8, k=5)

    assert int(r.pos_counts.max()) <= 5
    cost = COST_BP_PER_SIDE / 1e4
    exp_fee = 0.0
    for g in r.trade_geo:
        # w = nav/k > 0 (сайзинг; на ранних слотах w ≈ 1/5)
        assert g["w"] > 0.0
        # издержки закрытой сделки: вход (w×cost) + выход (gross = w×exit/entry)
        exp_fee += g["w"] * cost + g["w"] * g["exit"] / g["entry"] * cost
    assert len(r.trade_geo) >= 2
    # r.costs включает входные комиссии незакрытых к концу позиций (≤ k × w_end × cost ≤ na × cost)
    na = float(r.eq[np.isfinite(r.eq)][-1])
    open_fee_ub = na * COST_BP_PER_SIDE / 1e4
    assert r.costs >= exp_fee - 1e-6
    assert r.costs - exp_fee <= open_fee_ub * (1 + 1e-6), (r.costs, exp_fee, open_fee_ub)

    eq = r.eq[np.isfinite(r.eq)]
    months = len({(ts.year, ts.month) for ts in panel.hidx})
    drag = r.costs / float(eq.mean()) / max(months, 1) * 100.0
    # drag — отчётная метрика (guardrail ≤0.30 %/мес для реальных книг ≤30 сделок/мес, H1).
    # Здесь синтетика делает ~130 round-trip за месяц, поэтому drag > 0.30 ожидаемо;
    # корректность издержек уже проверена выше (r.costs == Σ per-trade fees).
    assert np.isfinite(drag) and drag > 0.0
