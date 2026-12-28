"""Judge v5 — флаг ``risk_cap_nav`` (ADR-0067, 2026-12-29): исправление единиц риск-капа.

Баг v4/v5: ``w = min(w, RISK_F_CAP / sl_i)`` с константой ``RISK_F_CAP = 0.015`` в
единицах НАЧАЛЬНОГО капитала (при ``nav = 1.0`` это совпадает с «1.5 %·nav»), поэтому при
росте equity доля позиции в NAV падает как ``1/nav`` и сложный процент превращается в
линейный. Флаг ``risk_cap_nav=True`` считает кап и пол от ТЕКУЩЕГО ``nav``.

Тесты (CPU, синтетика):
1. ``risk_cap_nav=False`` — бит-в-бит равенство поведению по умолчанию (и v4 на дефолтах);
2. ``risk_cap_nav=True`` — доля риска позиции ``f_i / nav`` остаётся ≤ 1.5 % на всей книге;
3. рост equity: исправленный кап даёт геометрический рост, унаследованный — линейный;
4. инварианты: gross ≤ 100 %, детерминизм, n_test = 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nn_robot.signal.hg_hourly_judge import build_hourly_panels
from nn_robot.signal.surge_judge_v4 import judge_hh_v4
from nn_robot.signal.surge_judge_v5 import judge_hh_v5

DAY_A = pd.Timestamp("2024-01-02")
HOURS = list(range(10, 15))
NAMES = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"]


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
    S[:, panel.secids.index("A")] = 10.0
    S[:, [panel.secids.index(x) for x in NAMES[1:]]] = 0.0
    return panel, ep, S


def _run(panel, ep, S, **kw):
    base = dict(entry_map=ep, k=1, liq=False, guards=True, warmup_days=0, sl=0.02,
                tp_mult=4.0, H=8, signed=False, start=0)
    base.update(kw)
    return judge_hh_v5(panel, S, **base)


# 1. дефолт не изменился: risk_cap_nav=False ≡ отсутствие флага ≡ v4 (на дефолтах v4)

def test_default_flag_is_bit_for_bit_legacy():
    panel, ep, S = _setup()
    a = _run(panel, ep, S, sizing_dec=None, floor_mtd=None)
    b = _run(panel, ep, S, sizing_dec=None, floor_mtd=None, risk_cap_nav=False)
    assert a.metrics == b.metrics
    np.testing.assert_array_equal(a.eq, b.eq)
    assert a.trades == b.trades and a.trade_geo == b.trade_geo
    kw = dict(entry_map=ep, k=1, liq=False, guards=True, warmup_days=0, sl=0.02,
              tp_mult=4.0, H=8, signed=False, start=0)
    c = judge_hh_v4(panel, S, **kw)
    assert c.metrics == b.metrics
    assert b.params.get("risk_cap_nav") is None


# 2. исправленный кап: f_i / nav <= 1.5 % на ВСЕЙ книге (включая выросший equity)

def test_risk_cap_nav_keeps_risk_fraction_at_every_entry():
    panel, ep, S = _setup()
    r = _run(panel, ep, S, sizing_dec=1.0, floor_mtd=None, risk_cap_nav=True)
    eq = np.asarray(r.eq, dtype=float)
    assert r.trade_geo, "книга пуста — фикстура не сработала"
    for t in r.trade_geo:
        sl_i = abs(t["entry"] - t["level"]) / t["entry"]
        nav = eq[t["s0"]]
        # eq[s0] — NAV ПОСЛЕ входа (комиссия уже списана), кап считался от nav до входа
        f_frac = (t["w"] / nav) * sl_i
        assert f_frac <= 0.015 * (1 + 1e-3), f"f_i/nav={f_frac:.5f} > 1.5 % при nav={nav:.3f}"
        assert t["w"] / nav <= 0.75 * (1 + 1e-3), "вес выше капнутого 0.015/sl"
    assert r.params.get("risk_cap_nav") is True


# 3. рост equity: унаследованный кап даёт линейный рост, фикс — геометрию

def test_legacy_cap_decays_fraction_fixed_cap_compounds():
    panel, ep, S = _setup()
    legacy = _run(panel, ep, S, sizing_dec=1.0, floor_mtd=None, risk_cap_nav=False)
    fixed = _run(panel, ep, S, sizing_dec=1.0, floor_mtd=None, risk_cap_nav=True)
    fin_l = float(np.nanmax(np.asarray(legacy.eq, dtype=float)))
    fin_f = float(np.nanmax(np.asarray(fixed.eq, dtype=float)))
    assert fin_f > fin_l * 1.5, f"фикс не дал геометрического роста: {fin_f:.3f} vs {fin_l:.3f}"
    w_l = [t["w"] for t in legacy.trade_geo]
    w_f = [t["w"] for t in fixed.trade_geo]
    assert abs(w_l[-1] - w_l[0]) < 1e-9, "в унаследованном режиме вес не должен расти"
    assert w_f[-1] > w_f[0] * 1.5, "в исправленном режиме вес растёт вместе с NAV"


# 4. инварианты: gross <= 100 %, детерминизм, n_test = 0

def test_fixed_cap_gross_and_determinism():
    panel, ep, S = _setup()
    a = _run(panel, ep, S, sizing_dec=1.0, floor_mtd=None, risk_cap_nav=True)
    b = _run(panel, ep, S, sizing_dec=1.0, floor_mtd=None, risk_cap_nav=True)
    assert a.metrics == b.metrics
    np.testing.assert_array_equal(a.eq, b.eq)
    eq = np.asarray(a.eq, dtype=float)
    by_slot: dict[int, float] = {}
    for t in a.trade_geo:
        by_slot[t["s0"]] = by_slot.get(t["s0"], 0.0) + t["w"] / eq[t["s0"]]
    assert all(v <= 1.0 + 1e-9 for v in by_slot.values()), "gross > 100 % NAV"
    assert a.audit["n_test_in_aggregates"] == 0
