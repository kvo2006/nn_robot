"""SURGE-3 Stage B — B0 (T-20261228-109/AMEND-B0) — лёгкие контракт-тесты.

`surge_b0_book_target_20261228.py`: (1) per-slot судья-мера D_book (де-центрированный
top-|G|·sign; регрессия — ось-баг «имена-вместо-слотов», исправлен 2026-12-28);
(2) build_y_book — изолированный длинный исход судьи v5 (delay-7, SL-first, gap-fill,
r_net net-of-cost) на синтетической панели build_hourly_panels.

Data-часть (df-c1 панель/оракул-батарея) — тяжёлый canon==RERUN, покрыт EXP-20261228-008;
здесь не дублируется (ADR-0043 — тяжёлые вне fast / DIAG non-material).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import surge_b0_book_target_20261228 as B0      # noqa: E402
from nn_robot.signal.hh_harvest_judge import build_entry_map  # noqa: E402
from nn_robot.signal.hg_hourly_judge import build_hourly_panels  # noqa: E402

_HOURS = (10, 11, 12, 13, 14, 15, 16, 17, 18, 19)


def _frame(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["secid", "day", "hour", "open", "high",
                                       "low", "close", "value", "h_bp"])


def _entry(specs) -> pd.DataFrame:
    out = []
    for sid, day, hour, px, has in specs:
        for dly in (7, 15, 60):
            out.append({"secid": sid, "day": pd.Timestamp(day), "hour": hour,
                        "delay_min": dly, "entry_open": None if not has else px,
                        "entry_begin_min": None if not has else 10 * 60 + dly,
                        "has": has})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# per_slot_d / d_book — per-slot семантика (регрессия: ось-баг)
# ---------------------------------------------------------------------------


def _synth_GY():
    """n=2 слота × m=4 имени; значения без sign=0 и без tie в top-|G−μ|.

    Слот 0: G=[0.6,−0.5,0.25,0.15] → μ=0.125, sd=[+1,−1,+1,+1]
        |G−μ|=[0.475,0.625,0.125,0.025]; top-2=[idx1,idx0] → mean(sd·Y)=mean([0.01,0.02])=0.015
        all mean(sd·Y)=mean([0.02,0.01,0.03,−0.04])=0.005; d0=0.010
    Слот 1: G=[0.1,0.1,0.0,−0.3] → μ=−0.025, sd=[+1,+1,+1,−1]
        |G−μ|=[0.125,0.125,0.025,0.275]; top-2=[idx3,idx0] → mean(sd·Y)=mean([0.04,0.01])=0.025
        all mean(sd·Y)=mean([0.01,0.02,−0.03,0.04])=0.010; d1=0.015
    D_book@2 = mean([0.010,0.015]) = 0.0125 → 125 бп; CI(min/max) = [100,150].
    """
    G = np.array([[0.6, -0.5, 0.25, 0.15],
                  [0.1, 0.1, 0.0, -0.3]], dtype=float)
    Y = np.array([[0.02, -0.01, 0.03, -0.04],
                  [0.01, 0.02, -0.03, -0.04]], dtype=float)
    return G, Y


def test_d_book_per_slot_semantics():
    G, Y = _synth_GY()
    ms = np.ones(G.shape[0], dtype=bool)
    out = B0.d_book(G, Y, ms, k=2)
    assert out["n_slots"] == 2
    assert out["d_book_bp"] == pytest.approx(125.0, abs=0.01)
    # bootstrap B=2000 по d=(0.010, 0.015): 2.5%/97.5% ≈ min/max агрегата
    assert out["ci_lo"] == pytest.approx(100.0, abs=0.5)
    assert out["ci_hi"] == pytest.approx(150.0, abs=0.5)


def test_d_book_respects_slot_mask():
    G, Y = _synth_GY()
    # только слот 1 → один d=0.015 → 150 бп
    ms = np.array([False, True])
    out = B0.d_book(G, Y, ms, k=2)
    assert out["n_slots"] == 1
    assert out["d_book_bp"] == pytest.approx(150.0, abs=0.01)


def test_d_book_rejects_slot_with_too_few_names():
    G, Y = _synth_GY()
    Y[1, 1] = np.nan
    Y[1, 3] = np.nan          # слот 1: 2 finite → < k=3 → отброшен
    ms = np.ones(G.shape[0], dtype=bool)
    out = B0.d_book(G, Y, ms, k=3)
    assert out["n_slots"] == 1             # только слот 0
    assert out["d_book_bp"] == pytest.approx(150.0, abs=0.01)  # d0=0.015 (top-3≠all)


# ---------------------------------------------------------------------------
# build_y_book — барьерная механика (SL-first / TP-first, gap-fill, r_net)
# ---------------------------------------------------------------------------


def _long_name_panel(bar1):
    """Один name, 2 дня × 10 часов; entry только 2023-01-03 10:00 (e=100.0).

    atr=0.02 → sl=max(0.02, 0.04)=0.04 → slev=96.0, tp=0.16 → tlev=116.0.
    bar1 — (open, high, low, close) следующего часа (решает исход).
    """
    rows = []
    e_true = True
    for day in ("2023-01-03", "2023-01-04"):
        for i, h in enumerate(_HOURS):
            if day == "2023-01-03" and i == 0:
                o, hi, lo, cl = 100.0, 101.0, 99.0, 100.5
            elif day == "2023-01-03" and i == 1:
                o, hi, lo, cl = bar1
            else:
                o = hi = lo = cl = 100.5
            rows.append(("TST", pd.Timestamp(day), h, o, hi, lo, cl, 1e6, 2.26))
    panel = build_hourly_panels(_frame(rows))
    n = panel.n
    atr = np.full((n, panel.m), 0.02)
    ent = _entry([("TST", "2023-01-03", 10, 100.0, True)])
    ep = build_entry_map(ent, delay_min=7)
    sh = {"panel": panel, "atr": atr, "ep": ep}
    return B0.build_y_book(sh), panel


def test_y_book_sl_first_at_level():
    # SL-first: lo(95.5)≤96, hi(101)<116, open(100.5)≥96 → exit=slev=96
    y, _ = _long_name_panel((100.5, 101.0, 95.5, 96.0))
    entry_col = y[0, :]
    got = entry_col[np.isfinite(entry_col)][0]
    c = B0.COST_BP / 1e4
    expect = (96.0 / 100.0 * (1 - c)) / (1 + c) - 1.0
    assert got == pytest.approx(expect, abs=1e-9)
    assert got == pytest.approx(-0.04139, abs=2e-4)


def test_y_book_tp_first_at_level():
    # TP-first: hi(117)≥116, lo(100)>96, open(100.5)≤116 → exit=tlev=116
    y, _ = _long_name_panel((100.5, 117.0, 100.0, 116.0))
    entry_col = y[0, :]
    got = entry_col[np.isfinite(entry_col)][0]
    c = B0.COST_BP / 1e4
    expect = (116.0 / 100.0 * (1 - c)) / (1 + c) - 1.0
    assert got == pytest.approx(expect, abs=1e-9)
    assert got > 0.0


def test_y_book_gap_fill_uses_open():
    # разрыв мимо SL (open<96) → exit=open, не уровень
    y, panel = _long_name_panel((95.0, 95.5, 94.0, 95.0))
    entry_col = y[0, :]
    got = entry_col[np.isfinite(entry_col)][0]
    c = B0.COST_BP / 1e4
    expect = (95.0 / 100.0 * (1 - c)) / (1 + c) - 1.0
    assert got == pytest.approx(expect, abs=1e-9)
    assert got < (96.0 / 100.0 * (1 - c)) / (1 + c) - 1.0


def test_y_book_no_entry_nan():
    # слот без fill (частный вход только в 10:00) → NaN
    y, _ = _long_name_panel((100.5, 117.0, 100.0, 116.0))
    assert not np.isfinite(y[1, :]).any()      # слот 11:00 — нет входа
    assert np.isfinite(y[0, :]).sum() == 1     # ровно один вход на name
