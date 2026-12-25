"""Judge v4 (``nn_robot.signal.surge_judge_v4``) — тесты волны P0 (PLAN-20261224v,
пре-рег T-20261224-82; ADR-0049/0050/0051). CPU, без сети/GPU/полного датасета, <=12 тестов.

Что проверяем (список плана §P0 + AMEND-1/ADR-0052):
1. parity — ``judge_hh_v4(atr=None, k_sl=0, tp_rule='4sl')`` == ``judge_hh`` (v2) бит-в-бит
   (metrics/eq/trades/trade_geo/pos_counts/costs/audit); кап/пол/вес на parity-дефолтах
   (SL=2 %, k=5/8) не срабатывают;
2. детерминизм; ``n_test = 0`` (audit);
3. ``TP_i >= 2·SL_i`` в каждой сделке; для ``8pct`` (TP фикс. 8 %) SL_i > 4 % капится до 4 %
   (``enforce_tp2sl`` — страховка; ``4sl``/``2sl`` — no-op по построению);
4. per-trade уровни ``SL_i = max(sl_floor, k_sl·ATR20_i)`` применены к уровням сделки;
5. ``k_sl <= 0`` / ``atr=None`` → v2-семантика (``SL_i = sl``, ``TP = tp_mult·SL``);
6. SL-first при одновременном таче обоих уровней в одном баре;
7. gap-fill — исполнение по open;
8. шорт-зеркало и ``r = side×(exit/entry − 1)``;
9. Σrisk-гейт — NAV-относительный (книга ограничена 5 %·NAV по ``f_i = w_i·SL_i``
   с вес-капом ``w_i = min(nav/k, 1.5 %/SL_i)`` → f_i ≤ 1.5 %·nav);
10. вес-кап ``f_i ≤ 1.5 %·nav`` (большой ATR, k=8) и пол ``f_i ≥ 0.10 %·nav`` (k=20);
11. vol-targeting ``w_scale``: ``s_t ∈ [0,1]`` (монотонность) и масштаб весов сделок;
12. валидация параметров (tp_rule/w_scale/atr shape/k_sl NaN-inf) — raise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.signal.hg_hourly_judge import build_hourly_panels
from nn_robot.signal.hh_harvest_judge import judge_hh
from nn_robot.signal.surge_judge_v4 import judge_hh_v4

DAY_A = pd.Timestamp("2024-01-02")
DAYS_A = [DAY_A + pd.Timedelta(days=i) for i in range(5)]
HOURS = list(range(10, 15))
NAMES = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"]


# ---------------------------------------------------------------------------
# helpers (синтетика, совместимо с test_hh_judge)
# ---------------------------------------------------------------------------


def _mk_path(seq, v=1e7):
    out = []
    for b in seq:
        out.append(list(b) + [v] if b is not None else [np.nan] * 5)
    return np.asarray(out, dtype=float)


def _flat(n, p=100.0, v=1e7):
    return _mk_path([(p, p + 0.5, p - 0.5, p)] * n, v=v)


def _days_for(name_ohlcv, hours=None):
    """Минимум торговых дней, покрывающий максимальную длину массивов имён."""
    hours = hours or HOURS
    max_len = max(len(a) for a in name_ohlcv.values())
    n_days = int(np.ceil(max_len / len(hours)))
    return [DAY_A + pd.Timedelta(days=i) for i in range(n_days)]


def _hourly_frame(name_ohlcv, days=None, hours=None):
    hours = hours or HOURS
    if days is None:
        days = _days_for(name_ohlcv, hours)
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


def _mk_panel_and_ep(name_ohlcv, fill=100.0, days=None):
    if days is None:
        days = _days_for(name_ohlcv)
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
    return judge_hh_v4(panel, S, entry_map=ep, **opts)


def _top_score(top):
    return {n: (10.0 if n == top else 0.0) for n in NAMES}


def _top_panel(top, seq, n, fill=100.0, days=None):
    arr = {top: _mk_path(seq)}
    arr.update({nm: _flat(n) for nm in NAMES if nm != top})
    return _mk_panel_and_ep(arr, fill=fill, days=days)


def _atr_all(n_panel, sl_i):
    """ATR-массив (n,m), дающий каждый entry compact SL_i = max(sl_floor, k_sl·atr) = sl_i."""
    p = np.full((n_panel, len(NAMES)), sl_i / 2.0)  # k_sl·atr = 2·(sl_i/2) = sl_i
    return p.astype(np.float32)


# ---------------------------------------------------------------------------
# 1. parity ≡ judge v2 (бит-в-бит)
# ---------------------------------------------------------------------------


def test_parity_with_judge_v2_bit_for_bit():
    n = 25
    up = _mk_path([(100 + i, 101 + i, 99 + i, 100 + i) for i in range(n)])
    panel, ep = _mk_panel_and_ep({"A": up} | {nm: _flat(n) for nm in NAMES[1:]})
    S = np.full((panel.n, panel.m), np.nan)
    S[:, panel.secids.index("A")] = 10.0
    S[:, [panel.secids.index(x) for x in NAMES[1:]]] = 0.0
    kw = dict(entry_map=ep, k=5, liq=True, liq_train_end=pd.Timestamp("2024-12-31 23:00"),
              guards=True, warmup_days=0, sl=0.02, tp_mult=4.0, H=8, signed=False, start=0)
    # v4-дефолты v4-параметров: atr=None, k_sl=0.0, tp_rule='4sl', risk_sum_cap=0.05
    rv2 = judge_hh(panel, S, **kw)
    rv4 = judge_hh_v4(panel, S, **kw)
    assert rv2.metrics == rv4.metrics
    np.testing.assert_array_equal(rv2.eq, rv4.eq)
    assert rv2.trades == rv4.trades
    assert rv2.trade_geo == rv4.trade_geo
    np.testing.assert_array_equal(rv2.pos_counts, rv4.pos_counts)
    assert rv2.costs == rv4.costs
    assert rv2.audit == rv4.audit
    assert rv2.n_entered == rv4.n_entered


# ---------------------------------------------------------------------------
# 2. детерминизм
# ---------------------------------------------------------------------------


def test_deterministic():
    n = 25
    up = _mk_path([(100 + i, 101 + i, 99 + i, 100 + i) for i in range(n)])
    panel, ep = _mk_panel_and_ep({"A": up} | {nm: _flat(n) for nm in NAMES[1:]})
    kw = dict(signed=False, H=2, start=0)
    r1 = _run(panel, ep, _top_score("A"), **kw)
    r2 = _run(panel, ep, _top_score("A"), **kw)
    np.testing.assert_array_equal(r1.eq, r2.eq)
    assert r1.metrics == r2.metrics
    assert r1.trades == r2.trades
    assert r1.trade_geo == r2.trade_geo
    # n_test = 0 (audit): панель целиком ≤ VAL_END
    assert r1.audit["n_test_in_aggregates"] == 0
    assert r1.audit["lookahead_ok"] is True


# ---------------------------------------------------------------------------
# 3. TP ≥ 2×SL_i в каждой сделке (per-trade правила)
# ---------------------------------------------------------------------------


def test_tp_ge_2sl_every_trade():
    n = 30
    seq = [(100.0 + 0.5 * i, 100.5 + 0.5 * i, 99.5 + 0.5 * i, 100.0 + 0.5 * i)
           for i in range(n)]
    panel, ep = _top_panel("A", seq, n)
    atr = _atr_all(panel.n, 0.05)          # SL_i = max(0.02, 2·0.025) = 0.05
    for tp_rule in ("2sl", "max8_2sl", "4sl"):
        r = _run(panel, ep, _top_score("A"), signed=False, atr=atr, k_sl=2.0,
                 sl_floor=0.02, tp_rule=tp_rule, H=2, k=3)
        assert len(r.trade_geo) > 0
        for g in r.trade_geo:
            if g["sd"] == 1:
                assert (g["tp"] - g["entry"]) >= 2.0 * (g["entry"] - g["level"]) - 1e-9
            else:
                assert (g["entry"] - g["tp"]) >= 2.0 * (g["level"] - g["entry"]) - 1e-9
    # '8pct' — TP фикс. 8 %; SL_i=12 % > 4 % → enforce_tp2sl капит SL_i до 4 %
    # (инвариант «нет сделки с TP_i < 2·SL_i»; SL_i = min(SL_i, TP_i/2) = 0.04).
    r8 = _run(panel, ep, _top_score("A"), signed=False, atr=_atr_all(panel.n, 0.12),
              k_sl=2.0, sl_floor=0.02, tp_rule="8pct", H=2, k=3)
    for g in r8.trade_geo:
        assert abs(g["tp"] / g["entry"] - 1.0 - 0.08) < 1e-9
        if g["sd"] == 1:
            eff_sl = (g["entry"] - g["level"]) / g["entry"]
            assert (g["tp"] - g["entry"]) >= 2.0 * (g["entry"] - g["level"]) - 1e-9
        else:
            eff_sl = (g["level"] - g["entry"]) / g["entry"]
            assert (g["entry"] - g["tp"]) >= 2.0 * (g["level"] - g["entry"]) - 1e-9
        assert eff_sl <= 0.04 + 1e-9, "8pct: effective SL > 4%"
    # кап реально сработал: SL_i был 12 %, effective SL = 4 %
    ga8 = [g for g in r8.trade_geo if g["secid"] == "A"]
    assert ga8
    assert abs((ga8[0]["entry"] - ga8[0]["level"]) / ga8[0]["entry"] - 0.04) < 1e-6


# ---------------------------------------------------------------------------
# 4. per-trade уровни: SL_i = max(sl_floor, k_sl·ATR20_i)
# ---------------------------------------------------------------------------


def test_atr_per_trade_levels_applied():
    n = 30
    seq = [(100.0 + 0.5 * i, 100.5 + 0.5 * i, 99.5 + 0.5 * i, 100.0 + 0.5 * i)
           for i in range(n)]
    panel, ep = _top_panel("A", seq, n)
    # ATR для имени A = 0.03 → SL_i = max(0.02, 2·0.03) = 0.06; для остальных — низкий
    atr = np.full((panel.n, panel.m), 0.005, dtype=np.float32)
    atr[:, panel.secids.index("A")] = 0.03
    r = _run(panel, ep, _top_score("A"), signed=False, atr=atr, k_sl=2.0,
             sl_floor=0.02, tp_rule="2sl", H=2, k=3)
    ga = [g for g in r.trade_geo if g["secid"] == "A"]
    assert ga
    g = ga[0]
    assert abs(g["entry"] * (1 - 0.06) - g["level"]) < 1e-6
    assert abs(g["entry"] * (1 + 0.12) - g["tp"]) < 1e-6   # TP_i = 2·SL_i = 12 %


# ---------------------------------------------------------------------------
# 5. k_sl <= 0 / atr=None → v2-семантика
# ---------------------------------------------------------------------------


def test_k_sl_zero_keeps_v2_semantics():
    n = 25
    up = _mk_path([(100 + i, 101 + i, 99 + i, 100 + i) for i in range(n)])
    panel, ep = _mk_panel_and_ep({"A": up} | {nm: _flat(n) for nm in NAMES[1:]})
    S = np.full((panel.n, panel.m), 0.0)
    S[:, panel.secids.index("A")] = 10.0
    # k=5: nav/k ≤ (макс. эквити ~2.4)/5 ≈ 0.48 < RISK_F_CAP/SL = 0.75 ⇒ вес-кап/пол/Σrisk
    # на этой синтетике не срабатывают (сделки SL=2 %, вес в не-капируемом режиме) —
    # проверяется именно семантика уровней k_sl=0/atr=None ≡ v2.
    kw = dict(entry_map=ep, k=5, liq=True, liq_train_end=pd.Timestamp("2024-12-31 23:00"),
              guards=True, warmup_days=0, sl=0.02, tp_mult=4.0, H=8, signed=False, start=0)
    atr = np.full((panel.n, panel.m), 0.10, dtype=np.float32)  # огромный ATR
    r_k0 = judge_hh_v4(panel, S, atr=atr, k_sl=0.0, tp_rule="4sl", **kw)
    r_na = judge_hh_v4(panel, S, atr=None, **kw)
    r_v2 = judge_hh(panel, S, **kw)
    # k_sl=0 → sl_i = sl (ATR игнорируется); tp_i = tp_mult·sl → бит-в-бит v2
    assert r_k0.metrics == r_v2.metrics
    np.testing.assert_array_equal(r_k0.eq, r_v2.eq)
    assert r_k0.trade_geo == r_v2.trade_geo
    assert r_na.metrics == r_v2.metrics


# ---------------------------------------------------------------------------
# 6. SL-first при одновременном таче
# ---------------------------------------------------------------------------


def test_sl_first_both_touch_same_bar():
    n = 25
    seq = [(100.0, 100.5, 99.5, 100.0)] + [(100.0, 105.0, 97.0, 102.0)] \
        + [(102.0, 102.5, 101.5, 102.0)] * (n - 2)
    panel, ep = _top_panel("A", seq, n)
    r = _run(panel, ep, _top_score("A"), signed=False)
    a = [g for g in r.trade_geo if g["secid"] == "A"]
    assert a
    g0 = min(a, key=lambda g: g["s0"])
    assert g0["why"] == "sl"
    assert abs(g0["exit"] - 98.0) < 1e-9
    assert abs(g0["r"] - (-0.02)) < 1e-9


# ---------------------------------------------------------------------------
# 7. gap-fill — исполнение по open
# ---------------------------------------------------------------------------


def test_gap_fill_executes_at_open():
    n = 25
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


# ---------------------------------------------------------------------------
# 8. шорт-зеркало: r = side×(exit/entry − 1)
# ---------------------------------------------------------------------------


def test_short_mirror_return_formula():
    n = 25
    panel, ep = _top_panel("B", [(100.0, 100.5, 99.5, 100.0)]
                           + [(100.0, 102.0, 98.0, 101.0)]
                           + [(101.0, 101.5, 100.5, 101.0)] * (n - 2), n)
    rs = _run(panel, ep, {nm: (-10.0 if nm == "B" else 0.0) for nm in NAMES})
    gs = next(g for g in rs.trade_geo if g["secid"] == "B")
    assert gs["sd"] == -1
    # дефолт v4: atr=None, k_sl=0, tp_rule='4sl', tp_mult=TP_MULT_MIN=2.0 → v2-семантика:
    # SL_i=sl=0.02, TP_i=tp_mult·SL_i=0.04 → зеркальные уровни шорта: level=102, tp=96
    assert abs(gs["level"] - 102.0) < 1e-9 and abs(gs["tp"] - 96.0) < 1e-9  # зеркальные TP/SL
    assert abs(gs["r"] - (-0.02)) < 1e-9


# ---------------------------------------------------------------------------
# 9. Σrisk-гейт — NAV-относительный (5%·NAV), не абсолютный
# ---------------------------------------------------------------------------


def test_sigma_risk_gate_nav_relative():
    n = 30
    seq = [(100.0 + 0.2 * i, 100.5 + 0.2 * i, 99.5 + 0.2 * i, 100.0 + 0.2 * i)
           for i in range(n)]
    panel, ep = _top_panel("A", seq, n)
    # SL_i = max(0.12, 2·0.06) = 0.12 → вес-кап w = min(nav/4, 1.5 %/0.12) = 0.125
    # ⇒ f_i = 0.015 (1.5 %·nav); 4 позиции по 1.5 % = 6 % > Σrisk 5 %·nav ⇒
    # Σrisk-гейт блокирует 4-ю (макс. 3 одновременно). Без гейта k=4 пустил бы 4.
    atr_hi = np.full((panel.n, panel.m), 0.06, dtype=np.float32)  # SL_i = 2·0.06 = 0.12
    atr_lo = np.full((panel.n, panel.m), 0.002, dtype=np.float32)  # SL_i = 2·0.002 = 0.004
    # все 12 имён получают тот же скор → много кандидатов в слоте
    S = np.full((panel.n, panel.m), 5.0)
    kw = dict(entry_map=ep, signed=False, k_sl=2.0, tp_rule="2sl", risk_sum_cap=0.05,
              H=2, k=4, start=0, liq_train_end=pd.Timestamp("2024-12-31 23:00"))
    rg = judge_hh_v4(panel, S, atr=atr_hi, sl_floor=0.12, **kw)
    assert int(rg.pos_counts.max()) == 3, "Σrisk-гейт не ограничил позиции до 3 (4×1.5 % > 5 %)"
    rl = judge_hh_v4(panel, S, atr=atr_lo, sl_floor=0.02, **kw)  # f_i = 0.005 ×4 = 2%≪5%
    assert int(rl.pos_counts.max()) == 4, "контроль: без гейта 4 позиции"
    # NAV-относительность: ограничение по Σf/NAV, а не абсолютный потолок стартового капитала
    assert rg.n_entered > 0


def test_weight_cap_and_risk_floor():
    n = 30
    seq = [(100.0 + 0.2 * i, 100.5 + 0.2 * i, 99.5 + 0.2 * i, 100.0 + 0.2 * i)
           for i in range(n)]
    panel, ep = _top_panel("A", seq, n)
    S = np.full((panel.n, panel.m), 5.0)   # все 12 имён — кандидаты в каждом слоте
    kw = dict(entry_map=ep, signed=False, k_sl=2.0, tp_rule="2sl", H=2, start=0,
              liq_train_end=pd.Timestamp("2024-12-31 23:00"))
    # вес-кап: k=8, SL_i = max(0.02, 2·0.11) = 0.22 → w_naive = nav/8 = 0.125 ⇒
    # f_naive = 2.75 %·nav > 1.5 % ⇒ w_i = min(0.125, 0.015/0.22) = 0.0682, f_i = 1.5 %
    ar_hi = np.full((panel.n, panel.m), 0.11, dtype=np.float32)
    rh = judge_hh_v4(panel, S, atr=ar_hi, k=8, sl_floor=0.02, **kw)
    assert rh.n_entered > 0
    for g in rh.trade_geo:
        sl_i = (g["entry"] - g["level"]) / g["entry"] if g["sd"] == 1 \
            else (g["level"] - g["entry"]) / g["entry"]
        assert g["w"] * sl_i <= 0.015 + 1e-9, "f_i = w·SL_i > 1.5 %·nav (вес-кап не сработал)"
    # пол f_i ≥ 0.10 % при k=20: w = nav/20 = 0.05, SL_i = 0.02 ⇒ f = 0.001 = пол (граница → входит);
    # с vt-редукцией w_scale=0.5: w = 0.025 ⇒ f = 0.0005 < пол → сделки не открываются
    ar_lo = np.full((panel.n, panel.m), 0.001, dtype=np.float32)  # SL_i = max(0.02, 0.002) = 0.02
    rk20 = judge_hh_v4(panel, S, atr=ar_lo, k=20, sl_floor=0.02, **kw)
    assert rk20.n_entered > 0, "k=20: f = 1.5 %·(1/30)≤пол граница? контроль сломан"
    rk20f = judge_hh_v4(panel, S, atr=ar_lo, k=20, sl_floor=0.02,
                        w_scale=np.full(panel.n, 0.5), **kw)
    assert rk20f.n_entered == 0, "пол f_i ≥ 0.10 % не отсекает сделки ниже пола (k=20, w_scale=0.5)"


# ---------------------------------------------------------------------------
# 10. vol-targeting w_scale: s_t ∈ [0,1] и масштаб весов сделок
# ---------------------------------------------------------------------------


def test_vt_scale_monotone_and_weight_scaling():
    n = 25
    # плоскость по всем именам + cost_bp=0 → NAV константен, вес сделки = (nav/k)·w_scale
    flat = _flat(n)
    panel, ep = _mk_panel_and_ep({"A": flat} | {nm: _flat(n) for nm in NAMES[1:]})
    ws = np.full(panel.n, 0.5)
    kw = dict(signed=False, H=2, cost_bp=0.0)
    r_scale = _run(panel, ep, _top_score("A"), w_scale=ws, **kw)
    r_none = _run(panel, ep, _top_score("A"), **kw)
    assert len(r_scale.trade_geo) > 0
    # вес сделки w при совпадающих (s0, entry, secid) ровно в 0.5 раза меньше
    by_none = {(g["s0"], g["entry"], g["secid"]): g for g in r_none.trade_geo}
    for g in r_scale.trade_geo:
        key = (g["s0"], g["entry"], g["secid"])
        assert key in by_none, f"нет парной сделки {key} в прогоне без w_scale"
        assert abs(g["w"] - 0.5 * by_none[key]["w"]) < 1e-9, "w_scale не применился к весу"
    # все w_scale акцептируются (0 <= s_t <= 1); вне диапазона / неверная длина — raise
    with pytest.raises(ValueError):
        judge_hh_v4(panel, np.full((panel.n, panel.m), 5.0), entry_map=ep,
                    w_scale=np.full(panel.n, 1.1))
    with pytest.raises(ValueError):
        judge_hh_v4(panel, np.full((panel.n, panel.m), 5.0), entry_map=ep,
                    w_scale=np.full(panel.n - 1, 0.5))
    with pytest.raises(ValueError):
        judge_hh_v4(panel, np.full((panel.n, panel.m), 5.0), entry_map=ep,
                    w_scale=np.full(panel.n, -0.1))


# ---------------------------------------------------------------------------
# 11. валидация параметров (в т.ч. NaN/inf)
# ---------------------------------------------------------------------------


def test_param_validation_raises():
    n = 25
    up = _mk_path([(100 + i, 101 + i, 99 + i, 100 + i) for i in range(n)])
    panel, ep = _mk_panel_and_ep({"A": up} | {nm: _flat(n) for nm in NAMES[1:]})
    S = np.full((panel.n, panel.m), 5.0)
    with pytest.raises(ValueError):
        judge_hh_v4(panel, S, entry_map=ep, tp_rule="bogus")
    with pytest.raises(ValueError):
        judge_hh_v4(panel, S, entry_map=ep, atr=np.zeros((panel.n, panel.m + 1)))
    with pytest.raises(ValueError):
        judge_hh_v4(panel, S, entry_map=ep, atr=np.zeros((panel.n, panel.m)),
                    k_sl=-1.0)
    with pytest.raises(ValueError):
        judge_hh_v4(panel, S, entry_map=ep, tp_mult=1.5)  # инвариант TP ≥ 2×SL
    # NaN/inf в k_sl и w_scale — fail-fast (ADR-0052: без тихого NaN-пропуска)
    for bad_k_sl in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            judge_hh_v4(panel, S, entry_map=ep, k_sl=bad_k_sl)
    for bad_ws in (np.full(panel.n, np.nan), np.full(panel.n, np.inf),
                   np.r_[np.full(panel.n - 1, 1.0), np.nan]):
        with pytest.raises(ValueError):
            judge_hh_v4(panel, S, entry_map=ep, w_scale=bad_ws)
    # корректный прогон проходит (обвязка _run: start=0, было warmup, H=2, signed=False)
    r = _run(panel, ep, _top_score("A"), signed=False, H=2,
             atr=np.zeros((panel.n, panel.m)), k_sl=2.0, tp_rule="8pct")
    assert r.metrics["trades_total"] > 0
