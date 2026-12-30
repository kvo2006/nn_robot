"""Judge v6 — per-slot rank gate (N0, PLAN-20261230 «SIGNAL-RESET» rev.3, 2026-12-30).

``judge_hh_v6`` — точный форк ``judge_hh_v5`` с одним новым флагом ``rank_gate``:
при ``rank_gate=True`` абсолютного порога ``|G| >= const`` НЕТ, ``MIN_NAMES_PER_SLOT``
проверяется ДО гейта, по валидным именам слота (входы — по рангу ``|s − μ|`` уже
внутри слота); при ``rank_gate=False`` поведение бит-в-бит == ``judge_hh_v5``.

Тесты (CPU, синтетика):
1. ``rank_gate=False`` на v5-дефолтах — бит-в-бит равенство ``judge_hh_v5`` (metrics,
   eq, trades, trade_geo, params) и ``judge_hh_v4`` на дефолтах v4;
2. ``rank_gate=True`` торгует там, где абсолютный гейт ``|G| >= const`` (маскирование
   в скор перед судьёй) заблокировал бы слот: v5 на ПРЕ-маскированном скоре не торгует,
   v6(rank_gate=True) на не-маскированном — торгует;
3. инварианты при ``rank_gate=True``: детерминизм (2 прогона байт-идентичны),
   gross ≤ 100 % NAV по слотам, n_test = 0;
4. payload ``params``: ключ ``rank_gate`` есть ТОЛЬКО при ``True``;
5. placebo: случайный скор (фикс. seed) не даёт стабильно положительного mean
   (на плоской цене и нулевых издержках mean ≈ 0).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nn_robot.signal.hg_hourly_judge import build_hourly_panels
from nn_robot.signal.surge_judge_v4 import judge_hh_v4
from nn_robot.signal.surge_judge_v5 import judge_hh_v5
from nn_robot.signal.surge_judge_v6 import judge_hh_v6

DAY_A = pd.Timestamp("2024-01-02")
HOURS = list(range(10, 15))
NAMES = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"]

NAME_IDX = {nm: i for i, nm in enumerate(NAMES)}


def _frame(name_ohlc, days):
    rows = []
    for secid, arr in name_ohlc.items():
        for i, (o, hi, lo, cl) in enumerate(arr):
            rows.append((secid, days[i // len(HOURS)].date(), HOURS[i % len(HOURS)],
                         o, hi, lo, cl, 1e7, 1.0))
    df = pd.DataFrame(rows, columns=["secid", "day", "hour", "open", "high", "low",
                                     "close", "value", "h_bp"])
    df["day"] = pd.to_datetime(df["day"])
    return df


def _panel(name_ohlc, fill=100.0):
    n = max(len(a) for a in name_ohlc.values())
    n_days = int(np.ceil(n / len(HOURS)))
    days = [DAY_A + pd.Timedelta(days=i) for i in range(n_days)]
    panel = build_hourly_panels(_frame(name_ohlc, days))
    ep = {(s, d, hh): fill for s in panel.secids for d in days for hh in HOURS}
    return panel, ep


def _rising(n=200, step=0.015, p0=100.0):
    """A растёт на step за бар (TP=+8 % достигается за ~6 баров), остальные — плоские."""
    out = []
    p = p0
    for _ in range(n):
        out.append((p, p * 1.002, p * 0.998, p))
        p *= 1.0 + step
    return out


def _flat(n=200, p=100.0):
    return [(p, p + 0.5, p - 0.5, p)] * n


def _setup(n=200):
    name_ohlc = {"A": _rising(n)} | {nm: _flat(n) for nm in NAMES[1:]}
    panel, ep = _panel(name_ohlc)
    S = np.full((panel.n, panel.m), np.nan)
    S[:, NAME_IDX["A"]] = 10.0
    S[:, [NAME_IDX[x] for x in NAMES[1:]]] = 0.0
    return panel, ep, S


def _flat_panel(n=200):
    name_ohlc = {nm: _flat(n) for nm in NAMES}
    return _panel(name_ohlc)


def _run_v5(panel, ep, S, **kw):
    base = dict(entry_map=ep, k=1, liq=False, guards=True, warmup_days=0, sl=0.02,
                tp_mult=4.0, H=8, signed=False, start=0)
    base.update(kw)
    return judge_hh_v5(panel, S, **base)


def _run_v6(panel, ep, S, **kw):
    base = dict(entry_map=ep, k=1, liq=False, guards=True, warmup_days=0, sl=0.02,
                tp_mult=4.0, H=8, signed=False, start=0)
    base.update(kw)
    return judge_hh_v6(panel, S, **base)


# 1. дефолт не изменился: rank_gate=False ≡ отсутствие флага ≡ judge_hh_v5 (и v4 на дефолтах)

def test_v6_default_bit_for_bit_v5():
    panel, ep, S = _setup()
    a = _run_v6(panel, ep, S, sizing_dec=None, floor_mtd=None, rank_gate=False)
    b = _run_v5(panel, ep, S, sizing_dec=None, floor_mtd=None)
    assert a.metrics == b.metrics
    np.testing.assert_array_equal(a.eq, b.eq)
    assert a.trades == b.trades and a.trade_geo == b.trade_geo
    assert a.params == b.params, "params payload не байт-в-байт совпадает с v5"
    assert a.costs == b.costs and a.n_entered == b.n_entered
    assert "rank_gate" not in a.params
    # v4 на дефолтах v4 (как в рискнав-тесте): v6-дефолт == v4
    kw = dict(entry_map=ep, k=1, liq=False, guards=True, warmup_days=0, sl=0.02,
              tp_mult=4.0, H=8, signed=False, start=0)
    c = judge_hh_v4(panel, S, **kw)
    assert c.metrics == a.metrics
    assert a.audit["n_test_in_aggregates"] == 0


# 2. per-slot rank гейт: абсолютный порог |G| >= const маскировал бы слот, ранк — нет

def test_rank_gate_trades_when_abs_gate_would_block():
    panel, ep, _ = _setup()
    # 12 валидных имён; только 3 имеют |G| >= 0.9 (A=1.0, B=0.95, C=0.92), 9 — 0.1
    S = np.full((panel.n, panel.m), 0.1)
    S[:, NAME_IDX["A"]] = 1.0
    S[:, NAME_IDX["B"]] = 0.95
    S[:, NAME_IDX["C"]] = 0.92
    # ПРЕ-маскированный скор = «абсолютный гейт |G| >= 0.9» (применён вызывающим к v5):
    masked = S.copy()
    masked[np.abs(masked) < 0.9] = np.nan  # остаются 3 из 12 валидных < MIN_NAMES_PER_SLOT=10
    v5_masked = _run_v5(panel, ep, masked, sizing_dec=None, floor_mtd=None)
    v6_masked = _run_v6(panel, ep, masked, sizing_dec=None, floor_mtd=None, rank_gate=False)
    # v6 на том же НЕ-маскированном скоре: ранк внутри слота, гейта по |G| нет
    v6_rank = _run_v6(panel, ep, S, sizing_dec=None, floor_mtd=None, rank_gate=True)
    assert len(v5_masked.trades) == 0, "v5 на маскированном скоре не должен торговать"
    assert v5_masked.n_entered == 0
    # parity на маскированном скope сохраняется (rank_gate=False ≡ v5)
    assert v6_masked.metrics == v5_masked.metrics
    assert len(v6_rank.trades) > 0, "rank_gate должен торговать на не-маскированном скоре"
    # обязательный assert на РАЗНИЦУ числа сделок
    assert len(v6_rank.trades) > len(v5_masked.trades)


# 3. инварианты rank_gate=True: детерминизм, gross <= 100 % NAV, n_test = 0

def test_v6_rank_determinism_and_gross():
    panel, ep, S = _setup()
    a = _run_v6(panel, ep, S, sizing_dec=None, floor_mtd=None, rank_gate=True)
    b = _run_v6(panel, ep, S, sizing_dec=None, floor_mtd=None, rank_gate=True)
    assert a.metrics == b.metrics
    np.testing.assert_array_equal(a.eq, b.eq)
    assert a.trades == b.trades and a.trade_geo == b.trade_geo
    assert a.trade_geo, "книга пуста — фикстура не сработала"
    eq = np.asarray(a.eq, dtype=float)
    by_slot: dict[int, float] = {}
    for t in a.trade_geo:
        by_slot[t["s0"]] = by_slot.get(t["s0"], 0.0) + t["w"] / eq[t["s0"]]
    assert all(v <= 1.0 + 1e-9 for v in by_slot.values()), "gross > 100 % NAV"
    assert a.audit["n_test_in_aggregates"] == 0


# 4. payload params: ключ rank_gate есть ТОЛЬКО при True

def test_v6_rank_params_payload():
    panel, ep, S = _setup()
    on = _run_v6(panel, ep, S, sizing_dec=None, floor_mtd=None, rank_gate=True)
    off = _run_v6(panel, ep, S, sizing_dec=None, floor_mtd=None, rank_gate=False)
    assert on.params.get("rank_gate") is True
    assert "rank_gate" not in off.params
    # v6(False) и v5 дают идентичный payload при тех же параметрах
    v5 = _run_v5(panel, ep, S, sizing_dec=None, floor_mtd=None)
    assert off.params == v5.params


# 5. placebo: случайный скор не даёт стабильно положительного mean (плоская цена, cost=0)

def test_placebo_rank_gate_no_directional_edge():
    panel, ep = _flat_panel()
    for seed in (20261230, 7):
        rng = np.random.default_rng(seed)
        S = rng.uniform(-1.0, 1.0, size=(panel.n, panel.m))
        r = _run_v6(panel, ep, S, sizing_dec=None, floor_mtd=None, rank_gate=True,
                    cost_bp=0.0)
        assert r.metrics["trades_total"] > 0, "rank_gate не торговал на случайном скоре"
        mean = r.metrics["monthly_mean_pct"]
        assert mean is not None
        # цель: random-side книга не даёт стабильно положительного mean
        assert abs(mean) < 0.5, f"placebo mean={mean} — похоже на направленный эдж"
