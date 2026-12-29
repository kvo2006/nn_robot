"""G4-1 (AMEND) — dividend-adjusted M1 screen: light pure-function tests.

Лёгкий набор (быстрый гейт, без тяжёлых данных): определение ex-дня по day_idx
панели (первый панельный торг. день СТРОГО ПОСЛЕ last_buy_date), отбор событий
add-back (dividend_net>0, secid в панели, ex в панели), матрица add-back A с
PIT-гейтом `declared_date <= слот-день`, постройка adjusted-панели (маска G3 —
NaN сохраняется, OHLC/valid не меняются), константы заповедника/whitelist,
фиксированные варианты M1 (знак/окно). Сеть/GPU/raw-данные не используются
(main() не вызывается, build_m1/build_mask требуют raw-данные).
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.signal.hg_hourly_judge import build_hourly_panels

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "diag" / "surge_g4_m1_adjusted_20261229.py"

VAL_END = pd.Timestamp("2024-12-31").date()


@pytest.fixture(scope="module")
def scr():
    spec = importlib.util.spec_from_file_location("surge_g4_m1_adjusted", str(SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["surge_g4_m1_adjusted"] = mod
    spec.loader.exec_module(mod)
    return mod


def _tiny_hourly(days=6, names=("A", "B"), hours=(10, 11)):
    """day-ранги 0..days-1: 2023-01-02..; 2 слота/день (часы 10,11)."""
    rows = []
    for d in range(days):
        day = pd.Timestamp("2023-01-02") + pd.Timedelta(days=d)
        for hh in hours:
            for j, name in enumerate(names):
                px = 100.0 + d * 10 + j + hh / 10.0
                rows.append({"secid": name, "day": day, "hour": hh,
                             "open": px, "high": px + 0.1, "low": px - 0.1,
                             "close": px + (j / 20.0), "value": 1000.0,
                             "h_bp": 3.0})
    return rows


def _tiny_panel(days=6, names=("A", "B"), hours=(10, 11)):
    return build_hourly_panels(pd.DataFrame(_tiny_hourly(days, names, hours)),
                               val_end=VAL_END)


def _div(secid, dnet, declared, lb):
    return pd.DataFrame({
        "secid": [secid], "figi": ["x"], "dividend_net": [float(dnet)],
        "dividend_gross": [float("nan")], "currency": ["rub"],
        "declared_date": pd.to_datetime([declared]),
        "last_buy_date": pd.to_datetime([lb]),
        "record_date": [pd.NaT], "payment_date": [pd.NaT], "regularity": ["_"],
        "dividend_type": ["_"], "created_at": [pd.Timestamp("2023-06-01")],
    })


def _slot_days(panel):
    return np.asarray([np.datetime64(pd.Timestamp(d), "D") for d in panel.slot_day],
                      dtype="datetime64[D]")


def _day_idx(panel):
    return np.asarray(panel.day_idx, dtype=np.int64)


# 1. ex-день: первый панельный торг. день СТРОГО ПОСЛЕ last_buy_date (day_idx)

def test_ex_day_is_first_panel_day_strictly_after_lb(scr):
    panel = _tiny_panel()
    secids = list(panel.secids)
    # last_buy = 2023-01-04 (rank 2) -> ex = 2023-01-05 (rank 3)
    events = scr.dividend_adjust_events(_div("A", 5.0, "2023-01-01", "2023-01-04"),
                                        secids, panel)
    assert len(events) == 1
    ev = events[0]
    assert ev["col"] == secids.index("A")
    assert ev["dnet"] == 5.0 and ev["ex_rank"] == 3
    d0 = int(np.flatnonzero(_slot_days(panel) == np.datetime64("2023-01-05", "D"))[0])
    assert ev["ex_rank"] == int(_day_idx(panel)[d0])
    # last_buy на панельном торг. дне: ex = СЛЕДУЮЩИЙ день (не сам last_buy)
    ev2 = scr.dividend_adjust_events(_div("A", 5.0, "2023-01-01", "2023-01-03"),
                                     secids, panel)[0]
    assert ev2["ex_rank"] == 2            # 2023-01-04, а не 2023-01-03 (rank 1)


# 2. отбор событий: dividend_net>0, secid в панели, ex в панели

def test_event_filtering(scr):
    panel = _tiny_panel()
    secids = list(panel.secids)
    assert scr.dividend_adjust_events(_div("A", 0.0, "2023-01-01", "2023-01-04"),
                                      secids, panel) == []
    assert scr.dividend_adjust_events(_div("A", np.nan, "2023-01-01", "2023-01-04"),
                                      secids, panel) == []
    assert scr.dividend_adjust_events(_div("ZZZ", 5.0, "2023-01-01", "2023-01-04"),
                                      secids, panel) == []
    # ex за гранью панели (last_buy = последний день панели)
    last = pd.Timestamp(np.datetime64(_slot_days(panel)[-1], "D"))
    assert scr.dividend_adjust_events(_div("A", 5.0, "2023-01-01", last),
                                      secids, panel) == []
    # несколько событий имени — все, по возрастанию ex_rank
    df = pd.concat([_div("A", 1.0, "2023-01-01", "2023-01-03"),
                    _div("A", 2.0, "2023-01-01", "2023-01-05")])
    evs = scr.dividend_adjust_events(df, secids, panel)
    assert [e["dnet"] for e in evs] == [1.0, 2.0]
    assert [e["ex_rank"] for e in evs] == [2, 4]


# 3. compute_addback: +dnet на слоты с ex_rank<=day_idx и declared<=слот-день

def test_addback_matrix(scr):
    panel = _tiny_panel()
    secids = list(panel.secids)
    events = scr.dividend_adjust_events(_div("A", 5.0, "2023-01-01", "2023-01-04"),
                                        secids, panel)      # ex rank 3
    A = scr.compute_addback(events, panel, panel.n, panel.m)
    col = secids.index("A")
    day = _day_idx(panel)
    assert A.dtype == np.float64
    for s in range(panel.n):
        for c in range(panel.m):
            assert A[s, c] == (5.0 if (c == col and day[s] >= 3) else 0.0)


def test_addback_pit_gate_declared_after_ex(scr):
    """declared_date ПОСЛЕ ex-дня: add-back начинается только с дня declared."""
    panel = _tiny_panel()
    secids = list(panel.secids)
    # lb=01-02 -> ex = 01-03 (rank 1); declared=01-04 (rank 2) -> бары rank 1 (01-03)
    # ещё БЕЗ add-back (PIT: только где declared <= слот-день), с rank 2 уже есть
    df = _div("A", 5.0, "2023-01-04", "2023-01-02")
    events = scr.dividend_adjust_events(df, secids, panel)
    assert len(events) == 1 and events[0]["ex_rank"] == 1
    A = scr.compute_addback(events, panel, panel.n, panel.m)
    col = secids.index("A")
    day = _day_idx(panel)
    for s in range(panel.n):
        assert A[s, col] == (5.0 if day[s] >= 2 else 0.0)
    # declared после всей панели -> add-back отсутствует вовсе
    df2 = _div("A", 5.0, "2023-12-31", "2023-01-02")
    ev2 = scr.dividend_adjust_events(df2, secids, panel)
    A2 = scr.compute_addback(ev2, panel, panel.n, panel.m)
    assert np.all(A2 == 0.0)


# 4. build_adjusted_panel: маска G3 (NaN) сохраняется, OHLC/valid не меняются

def test_build_adjusted_panel_preserves_mask(scr):
    rows = _tiny_hourly()
    panel = build_hourly_panels(pd.DataFrame(rows), val_end=VAL_END)
    secids = list(panel.secids)
    col = secids.index("A")
    # «замаскированная» копия: бар дня rank 2 (2023-01-04, час 10), name A -> NaN
    masked = [dict(r) for r in rows]
    for r in masked:
        if (r["secid"] == "A" and pd.Timestamp(r["day"]) == pd.Timestamp("2023-01-04")
                and r["hour"] == 10):
            r["close"] = np.nan
    pm = build_hourly_panels(pd.DataFrame(masked), val_end=VAL_END)
    events = scr.dividend_adjust_events(_div("A", 5.0, "2023-01-01", "2023-01-03"),
                                        secids, panel)      # ex rank 2
    pa, audit = scr.build_adjusted_panel(pm, secids, panel,
                                         _div("A", 5.0, "2023-01-01", "2023-01-03"))
    assert audit["n_events_adjust"] == 1
    assert audit["mask_nan_preserved"] is True
    # NaN маски сохранён на том же слоте
    sl = int(np.flatnonzero(_slot_days(panel) == np.datetime64("2023-01-04", "D"))[0])
    assert np.isnan(pa.close[sl, col])
    # valid/OHLC/value идентичны pm
    np.testing.assert_array_equal(pa.valid, pm.valid)
    np.testing.assert_array_equal(pa.open, pm.open)
    np.testing.assert_array_equal(pa.high, pm.high)
    np.testing.assert_array_equal(pa.low, pm.low)
    np.testing.assert_array_equal(np.asarray(pa.value, float), np.asarray(pm.value, float))
    assert list(pa.secids) == list(pm.secids) and list(pa.hbp) == list(pm.hbp)
    # у конечных баров A (rank>=2) close = masked_close + 5.0 (NaN слот сохраняется)
    day = _day_idx(panel)
    for s in range(pa.n):
        c0 = pa.close[s, col]
        if np.isnan(pm.close[s, col]):
            assert np.isnan(c0)
        else:
            assert abs(c0 - (pm.close[s, col] + (5.0 if day[s] >= 2 else 0.0))) < 1e-12


# 5. первый бар ex-дня уже аджaстится (мех. гэп убирается)

def test_ex_day_first_bar_adjusted(scr):
    rows = _tiny_hourly()
    panel = build_hourly_panels(pd.DataFrame(rows), val_end=VAL_END)
    pm = build_hourly_panels(pd.DataFrame(rows), val_end=VAL_END)
    secids = list(panel.secids)
    col = secids.index("A")
    pa, audit = scr.build_adjusted_panel(pm, secids, panel,
                                         _div("A", 5.0, "2023-01-01", "2023-01-04"))
    # ex = 2023-01-05 (rank 3): бар ex-дня (включая первый) уже содержит +5
    ex_slot = int(np.flatnonzero(_slot_days(panel) == np.datetime64("2023-01-05", "D"))[0])
    assert abs((pa.close[ex_slot, col] - pm.close[ex_slot, col]) - 5.0) < 1e-9
    assert abs((pa.close[ex_slot + 1, col] - pm.close[ex_slot + 1, col]) - 5.0) < 1e-9
    # до ex-дня add-back нет
    assert abs(pa.close[0, col] - pm.close[0, col]) < 1e-12


# 6. константы: whitelist sha, заповедник, варианты M1 (знак/окно)

def test_whitelist_sha256_constant(scr):
    p = ROOT / "data" / "reference" / "corp_actions" / "RUN-g2" / "table.json"
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    assert scr.WHITELIST_SHA256 == actual
    assert actual == "1557d99cc63ce5e132d7fe24a8eb54002e1bd348308ec69a4ea1eff0a7ff53fa"


def test_reservoir_constants(scr):
    assert scr.MAX_PANEL_DAY == pd.Timestamp("2025-04-23")
    assert scr.TRAIN_END == pd.Timestamp("2023-09-12")
    src = SCRIPT.read_text(encoding="utf-8")
    assert "n_test" in src and "заповедник" in src and "2025-04-23" in src
    assert "audit_panel" in src


def test_m1_variants_fixed(scr):
    ids = [v for v, _ in scr.VARIANTS]
    assert ids == ["M1a_s", "M1a_l", "M1b_l", "M1b_s"]
    assert len(scr.VARIANTS) == 4
    assert scr.K_TOP == 5 and scr.H_HORIZON == 8 and scr.COST_BP_RT == 14.5
    assert scr.YEARS_MIN == 5 and scr.FDR_ALPHA == 0.10 and scr.N_PERM >= 100


# 7. планка (переиспользуемая из G4) — поведение на границе

def test_plank_verdict_reused(scr):
    spec = importlib.util.spec_from_file_location(
        "surge_g4_screen_reuse",
        str(ROOT / "scripts/diag/surge_g4_screen_20261229.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["surge_g4_screen_reuse"] = m
    spec.loader.exec_module(m)
    base = 9.0
    assert m.plank_verdict(60.0, base, 5, True) == "PASS"
    assert m.plank_verdict(30.0, base, 5, True) == "PASS"    # >= max(9*1.15, 30)
    assert m.plank_verdict(29.0, base, 5, True) == "FAIL"    # < 30 и < 60
    assert m.plank_verdict(60.0, base, 4, True) == "FAIL"    # годы < 5
    assert m.plank_verdict(60.0, base, 5, False) == "FAIL"   # FDR нет
