"""A1 (PLAN-20270101 «FULL-STACK») — PIT-издержки из 1m: unit + PIT-инварианты.

Покрывает ``nn_robot.data.pit_costs`` (пре-рег T-20270101-A1):
* Corwin–Schultz полу-спред (клип, неотрицательность, крайние случаи);
* parity PIT-half-spread с эталонным загрузчиком ``event_baseline.read_pit_h_by_day``;
* **PIT no-lookahead**: ``h_bp/adv/sigma`` для дня D зависят ТОЛЬКО от данных <= D-1
  (сдвинутые окна, знаменатель close_{D-1});
* неотрицательность/конечность полей;
* ``panel_pit_matrices``: отображение на сетку панели, fallback на ячейках без данных.

Инъекция в судью v6 (``cost_mat``/``adv_mat``/``sigma_mat``) проверяется числом в
драйвере ``scripts/diag/a1_pit_costs_20270101.py`` (cost_mat=7.25xones ≡ flat) и в
reduced-2/2-верификации; здесь — только чистая логика издержек (быстро, без панели).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.event_baseline import bar_days_msk, read_pit_h_by_day
from nn_robot.data.passive_fill import day_roll_half_spread
from nn_robot.data.pit_costs import (
    COMMISSION_BP_SIDE,
    corwin_schultz_half_spread_pair,
    panel_pit_matrices,
    pit_cost_frame,
    pit_h_by_day,
)

ROOT = Path(__file__).resolve().parents[1]
LAKE = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
WINDOW = 20
MIN_VALID = 5


# ---------------------------------------------------------------------------
# Corwin–Schultz
# ---------------------------------------------------------------------------
def test_cs_identical_days_zero():
    # два «нулевых» дня (внутридневной диапазон = 0) -> beta=gamma=0 -> h=0
    h = corwin_schultz_half_spread_pair(100.0, 100.0, 100.0, 100.0)
    assert h == 0.0


def test_cs_nonnegative_and_sane():
    rng = np.random.default_rng(7)
    vals = []
    for _ in range(2000):
        mid = rng.uniform(50.0, 1000.0)
        h1, h2 = rng.uniform(0.2, 4.0, size=2)
        l1, l2 = rng.uniform(0.2, 4.0, size=2)
        hl, ll = mid + h1, mid - l1
        hln, lln = mid + 1.0 + h2, mid + 1.0 - l2
        if hl <= ll or hln <= lln:
            continue
        v = corwin_schultz_half_spread_pair(hl, ll, hln, lln)
        assert v >= 0.0 and np.isfinite(v)
        vals.append(v)
    assert np.median(vals) >= 0.0


def test_cs_wide_range_positive():
    # широкий внутридневной диапазон без общего тренда -> спред > 0
    hl, ll = 102.0, 98.0
    hln, lln = 101.0, 99.0
    h = corwin_schultz_half_spread_pair(hl, ll, hln, lln)
    assert h > 0.0


def test_cs_degenerate_ohlc_total_zero():
    # данные-глюки не должны ронять диагностику: low=0 / инверсия OHLC / NaN
    assert corwin_schultz_half_spread_pair(1.0, 0.0, 2.0, 1.0) == 0.0
    assert corwin_schultz_half_spread_pair(1.0, 1.0, 2.0, 0.0) == 0.0
    assert corwin_schultz_half_spread_pair(0.5, 2.0, 1.0, 1.0) == 0.0   # high < low
    assert corwin_schultz_half_spread_pair(np.nan, 1.0, 2.0, 1.0) == 0.0
    assert corwin_schultz_half_spread_pair(1.0, -1.0, 2.0, 1.0) == 0.0  # low < 0


# ---------------------------------------------------------------------------
# PIT half-spread parity + no-lookahead
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _sber_frame() -> pd.DataFrame:
    fr = pit_cost_frame(LAKE, "SBER", window_days=WINDOW, min_valid=MIN_VALID)
    assert fr is not None and len(fr) > 1000
    return fr


def test_pit_h_by_day_matches_verified_loader():
    """pit_cost_frame.h_price сходится с эталонным read_pit_h_by_day (SBER)."""
    fr = _sber_frame()
    ref = read_pit_h_by_day(LAKE, "SBER", window_days=WINDOW, min_valid=MIN_VALID)
    assert ref is not None
    days = fr.index.to_numpy(dtype=np.int64)
    got = np.array([fr.loc[o, "h_price"] for o in days
                    if int(o) in ref and np.isfinite(fr.loc[o, "h_price"])],
                   dtype=float)
    exp = np.array([ref[int(o)] for o in days if int(o) in ref], dtype=float)
    assert got.shape == exp.shape and len(got) > 500
    assert np.allclose(got, exp, rtol=1e-9, atol=0.0)


def test_pit_no_lookahead_window():
    """adv/sigma/h для дня D считаются строго по дням < D (PIT)."""
    fr = _sber_frame()
    D = int(fr.index[300])                      # середина истории (после окна)
    d = pd.read_parquet(LAKE / "SBER" / "1m.parquet",
                        columns=["begin", "close", "high", "low", "value"])
    begin = pd.to_datetime(d["begin"], utc=True)
    days = bar_days_msk(begin)
    sub_days = days < D
    close = d["close"].to_numpy(dtype=float)
    value = d["value"].to_numpy(dtype=float)

    g = pd.DataFrame({"day": days[sub_days], "close": close[sub_days],
                      "value": value[sub_days]}).groupby("day")
    gclose = g["close"].last().sort_index()
    gvalue = g["value"].sum().sort_index()

    # знаменатель = close последнего дня < D
    assert fr.loc[D, "close_prev"] == pytest.approx(float(gclose.iloc[-1]))

    # PIT median ADV за последние WINDOW дней < D
    exp_adv = float(gvalue.iloc[-WINDOW:].median())
    assert np.isfinite(fr.loc[D, "adv_rub"]) and np.isfinite(exp_adv)
    assert fr.loc[D, "adv_rub"] == pytest.approx(exp_adv, rel=1e-9)

    # PIT sigma: std лог-доходностей close за последние WINDOW дней < D
    rr = np.diff(np.log(gclose.to_numpy(dtype=float)))
    exp_sig = float(np.std(rr[-WINDOW:], ddof=1)) if len(rr) >= WINDOW else float("nan")
    if np.isfinite(exp_sig):
        assert fr.loc[D, "sigma_day"] == pytest.approx(exp_sig, rel=1e-9)

    # PIT h: медиана per-day Roll по дням < D в окне (совпадает с h(D))
    roll = day_roll_half_spread(close[sub_days], days[sub_days], ddof=1, min_pairs=2)
    uniq = sorted(set(int(x) for x in gclose.index.to_numpy()))
    win = [roll[u] for u in uniq[-WINDOW:] if u in roll]
    exp_h = float(np.median(win)) if len(win) >= MIN_VALID else float("nan")
    if np.isfinite(exp_h):
        assert fr.loc[D, "h_price"] == pytest.approx(exp_h, rel=1e-9)


def test_fields_positive_and_finite():
    fr = _sber_frame()
    hb = fr["h_bp"].to_numpy(dtype=float)
    adv = fr["adv_rub"].to_numpy(dtype=float)
    sg = fr["sigma_day"].to_numpy(dtype=float)
    ok = np.isfinite(hb) & np.isfinite(adv) & np.isfinite(sg)
    assert ok.sum() > 0.6 * len(fr)          # основная масса дней покрыта
    assert np.all(hb[ok] >= 0.0)
    assert np.all(adv[ok] > 0.0)
    assert np.all(sg[ok] >= 0.0)
    assert not np.isinf(fr["cs_half_bp"].dropna()).any()
    assert np.all(fr["cs_half_bp"].dropna() >= 0.0)


# ---------------------------------------------------------------------------
# panel_pit_matrices (duck-typed mini-panel)
# ---------------------------------------------------------------------------
class _MiniPanel:
    def __init__(self, secids, slot_day):
        self.secids = secids
        self.slot_day = slot_day
        self.n = len(slot_day)
        self.m = len(secids)


def _mk_frame(day_ords, h_bp, adv, sig):
    return pd.DataFrame({"h_bp": h_bp, "adv_rub": adv, "sigma_day": sig},
                        index=pd.Index(np.array(day_ords, dtype=np.int64)))


def test_panel_matrices_mapping_and_fallback(tmp_path):
    # 2 имени, 3 слота; у A данные на все дни, у B — только на 2-й день
    slot_day = [pd.Timestamp("2021-03-01"), pd.Timestamp("2021-03-02"),
                pd.Timestamp("2021-03-03")]
    secids = ["AAA", "BBB"]
    ords = [int(np.datetime64(t, "D").astype("int64")) for t in slot_day]
    frA = _mk_frame(ords, [10.0, 12.0, 11.0], [1e8, 9e7, 1.1e8], [0.01, 0.012, 0.011])
    # BBB: день 1 — PIT-ячейка; день 2 — в индексе, но h_bp=NaN (медиана имени, 5.0);
    # день 0 — вне индекса (плоский fallback 7.25, без комиссии сверху)
    frB = _mk_frame([ords[1], ords[2]], [5.0, np.nan], [3e7, np.nan], [0.02, np.nan])
    pnl = _MiniPanel(secids, slot_day)
    m = panel_pit_matrices(pnl, {"AAA": frA, "BBB": frB},
                           commission_bp_side=COMMISSION_BP_SIDE,
                           fallback_bp_side=7.25)
    cost, adv, sig = m["cost_bp"], m["adv"], m["sigma"]
    assert cost.shape == (3, 2)
    # AAA: спред+комиссия на каждом дне
    assert cost[0, 0] == pytest.approx(10.0 + COMMISSION_BP_SIDE)
    assert cost[1, 0] == pytest.approx(12.0 + COMMISSION_BP_SIDE)
    assert adv[1, 0] == pytest.approx(9e7)
    assert sig[2, 0] == pytest.approx(0.011)
    assert cost[0, 1] == pytest.approx(7.25)
    assert cost[1, 1] == pytest.approx(5.0 + COMMISSION_BP_SIDE)
    assert cost[2, 1] == pytest.approx(5.0 + COMMISSION_BP_SIDE)
    assert not np.isfinite(adv[0, 1])
    assert not np.isfinite(adv[2, 1])
    assert not np.isfinite(sig[2, 1])


def test_panel_matrices_empty_frames(tmp_path):
    pnl = _MiniPanel(["XXX"], [pd.Timestamp("2021-03-01")])
    m = panel_pit_matrices(pnl, {"XXX": None})
    assert m["cost_bp"][0, 0] == pytest.approx(7.25)
    assert not np.isfinite(m["adv"][0, 0])
