"""Judge v5 (``nn_robot.signal.surge_judge_v5``) — тесты волны R0 (PLAN-20261226w,
пре-рег T-20261226-95; ADR-0055). CPU, без сети/GPU/полного датасета, <=12 тестов.

Что проверяем:
1. parity — ``judge_hh_v5(sizing_dec=None, floor_mtd=None)`` == ``judge_hh_v4``
   бит-в-бит (metrics/eq/trades/trade_geo/pos_counts/costs/audit);
2. ``W_RANK = normalize(dec^j)`` — ``ΣW_RANK = 1``;
3. сайзинг — 1-й пик (ранг |s−μ|) весит больше 2-го (dec=0.65);
4. gross ≤ 100 %: Σ w по входам слота ≤ NAV слота;
5. инварианты v4 не сломаны: ``f_i = w·SL_i ≤ 1.5 %·nav``, ``f_i ≥ 0.10 %·nav``,
   ``Σrisk ≤ 5 %·nav`` (книга ограничивает число позиций), ``TP ≥ 2·SL``;
6. месячный пол (ADR-0048/0055): при ``mtd ≤ floor`` — закрытие по close
   (``why='dstop'``) и блокировка входов до конца месяца; сброс при смене месяца;
   ``floor=None`` — без половых закрытий;
7. детерминизм; ``n_test = 0`` (audit);
8. валидация параметров v5 (``sizing_dec``/``floor_mtd`` вне диапазона/NaN-inf — raise).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.signal.hg_hourly_judge import build_hourly_panels
from nn_robot.signal.surge_judge_v4 import judge_hh_v4
from nn_robot.signal.surge_judge_v5 import judge_hh_v5

DAY_A = pd.Timestamp("2024-01-02")
HOURS = list(range(10, 15))
NAMES = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"]


# ---------------------------------------------------------------------------
# helpers (зеркально test_surge_judge.py)
# ---------------------------------------------------------------------------


def _mk_path(seq, v=1e7):
    out = []
    for b in seq:
        out.append(list(b) + [v] if b is not None else [np.nan] * 5)
    return np.asarray(out, dtype=float)


def _flat(n, p=100.0, v=1e7):
    return _mk_path([(p, p + 0.5, p - 0.5, p)] * n, v=v)


def _days_for(name_ohlcv, hours=None):
    hours = hours or HOURS
    max_len = max(len(a) for a in name_ohlcv.values())
    n_days = int(np.ceil(max_len / len(hours)))
    return [DAY_A + pd.Timedelta(days=i) for i in range(n_days)]


def _hourly_frame(name_ohlcv, days, hours=None):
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


def _top_panel(top, seq, n, fill=100.0, days=None):
    arr = {top: _mk_path(seq)}
    arr.update({nm: _flat(n) for nm in NAMES if nm != top})
    return _mk_panel_and_ep(arr, fill=fill, days=days)


def _atr_all(n_panel, sl_i):
    """ATR-массив (n,m), дающий каждый entry SL_i = max(sl_floor, k_sl·atr) = sl_i."""
    p = np.full((n_panel, len(NAMES)), sl_i / 2.0)
    return p.astype(np.float32)


def _w_rank(dec, k):
    w = np.array([dec ** j for j in range(k)])
    return w / w.sum()


# ---------------------------------------------------------------------------
# 1. parity — v5(None, None) ≡ v4 бит-в-бит
# ---------------------------------------------------------------------------


def test_v5_parity_v4_bit_for_bit():
    n = 25
    up = _mk_path([(100 + i, 101 + i, 99 + i, 100 + i) for i in range(n)])
    panel, ep = _mk_panel_and_ep({"A": up} | {nm: _flat(n) for nm in NAMES[1:]})
    S = np.full((panel.n, panel.m), np.nan)
    S[:, panel.secids.index("A")] = 10.0
    S[:, [panel.secids.index(x) for x in NAMES[1:]]] = 0.0
    kw = dict(entry_map=ep, k=5, liq=True, liq_train_end=pd.Timestamp("2024-12-31 23:00"),
              guards=True, warmup_days=0, sl=0.02, tp_mult=4.0, H=8, signed=False, start=0)
    rv4 = judge_hh_v4(panel, S, **kw)
    rv5 = judge_hh_v5(panel, S, **kw, sizing_dec=None, floor_mtd=None)
    assert rv4.metrics == rv5.metrics
    np.testing.assert_array_equal(rv4.eq, rv5.eq)
    assert rv4.trades == rv5.trades
    assert rv4.trade_geo == rv5.trade_geo
    np.testing.assert_array_equal(rv4.pos_counts, rv5.pos_counts)
    assert rv4.costs == rv5.costs
    assert rv4.audit == rv5.audit
    assert rv4.n_entered == rv5.n_entered


# ---------------------------------------------------------------------------
# 2. Σ W_RANK = 1 (normalize(dec^j))
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 5, 8, 20])
def test_w_rank_sums_to_one(k):
    for dec in (0.55, 0.65, 0.70):
        wr = _w_rank(dec, k)
        assert abs(float(wr.sum()) - 1.0) < 1e-12
        assert wr[0] > wr[-1] if k > 1 else True


# ---------------------------------------------------------------------------
# 3. сайзинг — 1-й пик весит больше 2-го (dec=0.65)
# ---------------------------------------------------------------------------


def test_first_pick_weighs_more_than_second():
    n = 25
    up = _mk_path([(100 + i, 101 + i, 99 + i, 100 + i) for i in range(n)])
    arr = {"A": up, "B": up}
    arr.update({nm: _flat(n) for nm in NAMES[2:]})
    panel, ep = _mk_panel_and_ep(arr, fill=100.0, days=None)
    Sfull = np.full((panel.n, panel.m), np.nan)
    Sfull[:, panel.secids.index("A")] = 10.0
    Sfull[:, panel.secids.index("B")] = 9.0
    Sfull[:, [panel.secids.index(x) for x in NAMES[2:]]] = 0.0
    r = judge_hh_v5(panel, Sfull, entry_map=ep, signed=False, k=5, H=2, cost_bp=0.0,
                    start=0, liq_train_end=pd.Timestamp("2024-12-31 23:00"),
                    sl=0.02, tp_mult=4.0, sizing_dec=0.65, floor_mtd=None)
    # найти первый слот с одновременными входами A и B
    best = None
    for s0 in sorted({g["s0"] for g in r.trade_geo if g["secid"] in ("A", "B")}):
        ga = [g for g in r.trade_geo if g["s0"] == s0 and g["secid"] == "A"]
        gb = [g for g in r.trade_geo if g["s0"] == s0 and g["secid"] == "B"]
        if ga and gb:
            best = (ga[0], gb[0])
            break
    assert best, "нет слота с одновременными сделками A и B"
    ga, gb = best
    assert ga["w"] > gb["w"], "1-й пик должен весить больше 2-го (dec=0.65)"
    # отношение весов = dec^0/dec^1 = 1/dec
    assert abs(ga["w"] / gb["w"] - (1.0 / 0.65)) < 1e-9


# ---------------------------------------------------------------------------
# 4. gross ≤ 100 % — Σ w по слотам входа ≤ NAV слота
# ---------------------------------------------------------------------------


def test_gross_le_100pct():
    n = 25
    up = _mk_path([(100 + i, 101 + i, 99 + i, 100 + i) for i in range(n)])
    arr = {"A": up, "B": up}
    arr.update({nm: _flat(n) for nm in NAMES[2:]})
    panel, ep = _mk_panel_and_ep(arr, fill=100.0, days=None)
    Sfull = np.full((panel.n, panel.m), np.nan)
    Sfull[:, panel.secids.index("A")] = 10.0
    Sfull[:, panel.secids.index("B")] = 9.0
    Sfull[:, [panel.secids.index(x) for x in NAMES[2:]]] = 0.0
    r = judge_hh_v5(panel, Sfull, entry_map=ep, signed=False, k=5, H=2, cost_bp=0.0,
                    start=0, liq_train_end=pd.Timestamp("2024-12-31 23:00"),
                    sl=0.02, tp_mult=4.0, sizing_dec=0.65, floor_mtd=None)
    assert len(r.trade_geo) > 0
    for s0 in {g["s0"] for g in r.trade_geo}:
        sw = sum(g["w"] for g in r.trade_geo if g["s0"] == s0)
        assert sw <= float(r.eq[s0]) + 1e-9, f"Σw {sw} > NAV {r.eq[s0]} на слоте {s0}"


# ---------------------------------------------------------------------------
# 5. капы: f_i ≤ 1.5 %·nav и пол f_i ≥ 0.10 %·nav
# ---------------------------------------------------------------------------


def test_weight_cap_f_le_1p5pct():
    n = 30
    seq = [(100.0 + 0.2 * i, 100.5 + 0.2 * i, 99.5 + 0.2 * i, 100.0 + 0.2 * i) for i in range(n)]
    panel, ep = _top_panel("A", seq, n)
    S = np.full((panel.n, panel.m), 5.0)
    ar_hi = np.full((panel.n, panel.m), 0.11, dtype=np.float32)   # SL_i = 2·0.11 = 0.22
    r = judge_hh_v5(panel, S, atr=ar_hi, k=8, sl_floor=0.02, k_sl=2.0, tp_rule="2sl",
                    entry_map=ep, signed=False, H=2, start=0, cost_bp=0.0,
                    liq_train_end=pd.Timestamp("2024-12-31 23:00"),
                    sizing_dec=0.65, floor_mtd=None)
    assert r.n_entered > 0
    for g in r.trade_geo:
        sl_i = (g["entry"] - g["level"]) / g["entry"] if g["sd"] == 1 \
            else (g["level"] - g["entry"]) / g["entry"]
        assert g["w"] * sl_i <= 0.015 + 1e-9, "f_i = w·SL_i > 1.5 % (вес-кап не сработал)"


def test_risk_floor_f_ge_0p1pct():
    n = 30
    seq = [(100.0 + 0.2 * i, 100.5 + 0.2 * i, 99.5 + 0.2 * i, 100.0 + 0.2 * i) for i in range(n)]
    panel, ep = _top_panel("A", seq, n)
    S = np.full((panel.n, panel.m), 5.0)
    ar_lo = np.full((panel.n, panel.m), 0.001, dtype=np.float32)   # SL_i = 0.02
    r = judge_hh_v5(panel, S, atr=ar_lo, k=20, sl_floor=0.02, k_sl=2.0, tp_rule="2sl",
                    entry_map=ep, signed=False, H=2, start=0, cost_bp=0.0,
                    liq_train_end=pd.Timestamp("2024-12-31 23:00"),
                    sizing_dec=None, floor_mtd=None)
    assert r.n_entered > 0, "k=20: f = 1/20·2 % = 0.10 % = пол (на границе входит)"
    for g in r.trade_geo:
        sl_i = (g["entry"] - g["level"]) / g["entry"] if g["sd"] == 1 \
            else (g["level"] - g["entry"]) / g["entry"]
        assert g["w"] * sl_i >= 0.001 - 1e-9, "f_i < 0.10 %·nav (пол риска нарушен)"


# ---------------------------------------------------------------------------
# 6. Σrisk-гейт — NAV-относительный (5 %·nav), не абсолютный
# ---------------------------------------------------------------------------


def test_sigma_risk_gate_limits_positions():
    n = 30
    seq = [(100.0 + 0.2 * i, 100.5 + 0.2 * i, 99.5 + 0.2 * i, 100.0 + 0.2 * i) for i in range(n)]
    panel, ep = _top_panel("A", seq, n)
    S = np.full((panel.n, panel.m), 5.0)
    kw = dict(entry_map=ep, signed=False, k_sl=2.0, tp_rule="2sl", risk_sum_cap=0.05,
              H=2, k=4, start=0, liq_train_end=pd.Timestamp("2024-12-31 23:00"),
              sizing_dec=0.65, floor_mtd=None)
    atr_hi = np.full((panel.n, panel.m), 0.06, dtype=np.float32)   # SL_i = 2·0.06 = 0.12
    rg = judge_hh_v5(panel, S, atr=atr_hi, sl_floor=0.12, **kw)
    assert int(rg.pos_counts.max()) == 3, "Σrisk-гейт не ограничил позиции до 3 (4×1.5 % > 5 %)"
    atr_lo = np.full((panel.n, panel.m), 0.002, dtype=np.float32)  # SL_i = 2·0.002 = 0.004
    rl = judge_hh_v5(panel, S, atr=atr_lo, sl_floor=0.02, **kw)
    assert int(rl.pos_counts.max()) == 4, "контроль: без гейта 4 позиции"
    assert rg.n_entered > 0


# ---------------------------------------------------------------------------
# 7. TP ≥ 2×SL в каждой сделке (v5 с сайзингом не ломает инвариант)
# ---------------------------------------------------------------------------


def test_tp_ge_2sl_every_trade():
    n = 30
    seq = [(100.0 + 0.5 * i, 100.5 + 0.5 * i, 99.5 + 0.5 * i, 100.0 + 0.5 * i) for i in range(n)]
    panel, ep = _top_panel("A", seq, n)
    atr = _atr_all(panel.n, 0.05)          # SL_i = max(0.02, 2·0.025) = 0.05
    S = np.full((panel.n, panel.m), 0.0)
    S[:, panel.secids.index("A")] = 10.0
    for tp_rule in ("2sl", "max8_2sl", "4sl"):
        r = judge_hh_v5(panel, S, entry_map=ep, signed=False,
                        atr=atr, k_sl=2.0, sl_floor=0.02, tp_rule=tp_rule, H=2, k=3,
                        start=0, liq_train_end=pd.Timestamp("2024-12-31 23:00"),
                        sizing_dec=0.65, floor_mtd=None)
        assert len(r.trade_geo) > 0
        for g in r.trade_geo:
            if g["sd"] == 1:
                assert (g["tp"] - g["entry"]) >= 2.0 * (g["entry"] - g["level"]) - 1e-9
            else:
                assert (g["entry"] - g["tp"]) >= 2.0 * (g["level"] - g["entry"]) - 1e-9


# ---------------------------------------------------------------------------
# 8. детерминизм (+ n_test = 0 в audit)
# ---------------------------------------------------------------------------


def test_v5_deterministic():
    n = 25
    up = _mk_path([(100 + i, 101 + i, 99 + i, 100 + i) for i in range(n)])
    panel, ep = _mk_panel_and_ep({"A": up} | {nm: _flat(n) for nm in NAMES[1:]})
    S = np.full((panel.n, panel.m), np.nan)
    S[:, panel.secids.index("A")] = 10.0
    S[:, [panel.secids.index(x) for x in NAMES[1:]]] = 0.0
    kw = dict(entry_map=ep, signed=False, H=2, start=0,
              liq_train_end=pd.Timestamp("2024-12-31 23:00"), sizing_dec=0.65, floor_mtd=-0.02)
    r1 = judge_hh_v5(panel, S, **kw)
    r2 = judge_hh_v5(panel, S, **kw)
    assert r1.n_entered > 0
    np.testing.assert_array_equal(r1.eq, r2.eq)
    assert r1.metrics == r2.metrics
    assert r1.trades == r2.trades
    assert r1.trade_geo == r2.trade_geo
    np.testing.assert_array_equal(r1.pos_counts, r2.pos_counts)
    assert r1.audit["n_test_in_aggregates"] == 0
    assert r1.audit["lookahead_ok"] is True


# ---------------------------------------------------------------------------
# 9-11. месячный пол (ADR-0048/0055): падающий месяц + двухмесячная панель
# ---------------------------------------------------------------------------


def _floor_panel():
    """Ноябрь + февраль: A падает ~ -2 %/день в январе (до -2 % mtd), в феврале — плоско."""
    jan = [DAY_A + pd.Timedelta(days=i) for i in range(19)]
    feb = [pd.Timestamp("2024-02-01") + pd.Timedelta(days=i) for i in range(9)]
    days = jan + feb
    nbars = len(days) * len(HOURS)          # 28×5 = 140
    seq = []
    for i in range(95):                     # январь: падение
        p = 100.0 * (0.998 ** i)
        seq.append((p, p + 0.5, p - 0.5, p))
    pfinal = seq[-1][0]
    for i in range(95, nbars):              # февраль: плоско
        seq.append((pfinal, pfinal + 0.5, pfinal - 0.5, pfinal))
    panel, ep = _top_panel("A", seq, nbars, fill=100.0, days=days)
    S = np.full((panel.n, panel.m), 0.0)
    S[:, panel.secids.index("A")] = 10.0
    return panel, ep, S


def _run_floor(panel, ep, S, floor_mtd):
    return judge_hh_v5(panel, S, entry_map=ep, signed=False, k=3, liq=True, start=0, H=100,
                       guards=True, liq_train_end=pd.Timestamp("2024-12-31 23:00"), sl=0.15,
                       tp_mult=4.0, atr=None, k_sl=0.0, sizing_dec=None, floor_mtd=floor_mtd)


def test_month_floor_closes_and_blocks_entries():
    panel, ep, S = _floor_panel()
    r = _run_floor(panel, ep, S, -0.02)
    dstops = [g for g in r.trade_geo if g["why"] == "dstop"]
    assert dstops, "месячный пол не закрыл ни одной позиции по close"
    exits = {g["s0"] + g["held"] for g in dstops}
    assert len(exits) == 1, "все половые закрытия должны произойти в одном триггерном слоте"
    trig = min(exits)
    months = np.array([str(pd.Timestamp(d).to_period("M")) for d in panel.slot_day])
    jan_idx = np.flatnonzero(months == "2024-01")
    pc = np.asarray(r.pos_counts)
    # входы заблокированы до конца месяца: слоты января ПОСЛЕ триггера пусты
    tail = jan_idx[jan_idx > trig]
    assert len(tail) > 0
    assert np.all(pc[tail] == 0), "входы продолжились после месячного пола"
    # до триггера позиции были открыты (закрытие не было холостым)
    assert int(pc[trig - 1]) >= 1


def test_month_floor_resets_next_month():
    panel, ep, S = _floor_panel()
    r = _run_floor(panel, ep, S, -0.02)
    months = np.array([str(pd.Timestamp(d).to_period("M")) for d in panel.slot_day])
    pc = np.asarray(r.pos_counts)
    dstop_exits = {g["s0"] + g["held"] for g in r.trade_geo if g["why"] == "dstop"}
    assert dstop_exits, "без половых закрытий нет чего по сброшенному флагу"
    trig = min(dstop_exits)
    # январь ПОСЛЕ триггера пуст (входы заблокированы до конца месяца)
    jan_idx = np.flatnonzero(months == "2024-01")
    tail = jan_idx[jan_idx > trig]
    assert len(tail) > 0 and np.all(pc[tail] == 0)
    # на новом месяце флаг сброшен: входы возобновлены
    assert int(pc[months == "2024-02"].max()) >= 1, "флаг пола не сброшен на новом месяце"


def test_month_floor_none_no_dstop():
    panel, ep, S = _floor_panel()
    r = _run_floor(panel, ep, S, None)
    assert all(g["why"] != "dstop" for g in r.trade_geo), "floor=None не должен принудительно закрывать"
    assert len(r.trade_geo) > 0


# ---------------------------------------------------------------------------
# 12. валидация параметров v5
# ---------------------------------------------------------------------------


def test_param_validation_raises():
    n = 25
    up = _mk_path([(100 + i, 101 + i, 99 + i, 100 + i) for i in range(n)])
    panel, ep = _mk_panel_and_ep({"A": up} | {nm: _flat(n) for nm in NAMES[1:]})
    S = np.full((panel.n, panel.m), 5.0)
    base = dict(entry_map=ep, signed=False, H=2, start=0,
                liq_train_end=pd.Timestamp("2024-12-31 23:00"))
    for bad_dec in (0.0, -0.1, 2.0, -np.inf, np.inf, np.nan):
        with pytest.raises(ValueError):
            judge_hh_v5(panel, S, sizing_dec=bad_dec, **base)
    for bad_fl in (0.0, 0.01, -1.0, -2.0, -np.inf, np.inf, np.nan):
        with pytest.raises(ValueError):
            judge_hh_v5(panel, S, floor_mtd=bad_fl, **base)
    # граничные валидные значения
    rv = judge_hh_v5(panel, S, sizing_dec=1.0, floor_mtd=-0.5, **base)
    assert rv.metrics["trades_total"] > 0
