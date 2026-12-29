"""G4 M3 futures lead-lag screen — pure-function tests (PLAN-20261229-goal3).

Лёгкий набор (быстрый гейт, без тяжёлых данных): PIT-поиск последнего 1m-бара
до начала слота, доходность ассета с NaN на roll-границе, расширяющаяся
PIT-бета против эталонного цикла (min 120, слот не включает себя), z-норм
только по train-префиксу, конвенция score=|z|/sides=sign(z), маскировка/рестрикт
событий, per-slot EV зеркалит topk_ev_hit (агрегат совпадает), day-block
bootstrap p (детерминизм), BH q-values согласуются с a1.fdr_bh_qs, sanctuary-
фильтр баров. Сеть/GPU/большие данные не используются.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.hg_d3_metrics import topk_ev_hit
from nn_robot.signal.hg_hourly_judge import build_hourly_panels

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "diag" / "surge_g4_m3_futures_20261229.py"


@pytest.fixture(scope="module")
def m3():
    spec = importlib.util.spec_from_file_location("surge_g4_m3", str(SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["surge_g4_m3"] = mod
    spec.loader.exec_module(mod)
    return mod


# 1. sanctuary: бары заповедника (begin >= 2025-04-23 20:00 UTC) отсекаются

def test_filter_bars_sanctuary(m3):
    cut = m3.sanctuary_cut_utc()
    assert str(cut) == "2025-04-23 20:00:00+00:00"
    b = pd.to_datetime(["2025-04-23 19:00:00", "2025-04-23 19:59:59",
                        "2025-04-23 20:00:00", "2025-04-24 00:00:00"], utc=True)
    df = pd.DataFrame({"begin": b, "close": [1.0, 2.0, 3.0, 4.0]})
    out = m3.filter_bars_sanctuary(df, cut)
    assert list(out["close"]) == [1.0, 2.0]
    assert cut == m3.SANCTUARY_CUT_UTC


# 2. last-close PIT: последний бар строго до hidx, никакой бар begin >= hidx

def test_close_prev_for_hidx_pit(m3):
    # бары в naive MSK
    frame = pd.DataFrame({
        "begin_msk": np.array(["2024-01-02 10:00", "2024-01-02 11:00",
                               "2024-01-02 12:00"], dtype="datetime64[us]"),
        "close": [100.0, 101.0, 102.0],
        "secid": ["X", "X", "X"],
    })
    hidx = np.array(["2024-01-02 10:00", "2024-01-02 10:30",
                     "2024-01-02 12:00", "2024-01-02 12:05"],
                    dtype="datetime64[us]")
    cp, cs = m3.close_prev_for_hidx(frame, hidx)
    # hidx 10:00 -> нет бара строго до (except?) bar begin==10:00 excluded -> NaN
    assert np.isnan(cp[0])
    # hidx 10:30 -> бар 10:00 (close 100)
    assert cp[1] == 100.0
    # hidx 12:00 -> бар 12:00 begin == hidx исключён -> бар 11:00 (101)
    assert cp[2] == 101.0
    assert cp[3] == 102.0
    assert list(cs) == ["", "X", "X", "X"]


# 3. asset_ret: roll-граница (смена secid между слотами) -> NaN

def test_asset_ret_roll_nan(m3):
    cp = np.array([100.0, 101.0, 202.0, 204.0])
    cs = np.array(["A", "A", "B", "B"])
    r = m3.asset_ret_series(cp, cs)
    # r[1] = 1%; r[2] roll A->B -> NaN; r[3] = 204/202-1 = 0.9901%
    assert np.isnan(r[0])
    assert abs(r[1] - 0.01) < 1e-12
    assert np.isnan(r[2])
    assert abs(r[3] - (204.0 / 202.0 - 1.0)) < 1e-12
    # nonpositive ДЕНАМИНАТОР -> NaN (числитель 0 даёт -1.0, валидно)
    cp2 = np.array([100.0, 0.0, 5.0])
    cs2 = np.array(["A", "A", "A"])
    r2 = m3.asset_ret_series(cp2, cs2)
    assert r2[1] == -1.0          # 0/100 - 1
    assert np.isnan(r2[2])        # denominator 0 -> NaN


# 4. expanding beta: эталонный цикл vs векторизованная версия; min_obs; PIT

def test_expanding_beta_matches_loop(m3):
    n, m = 300, 5
    rng = np.random.default_rng(7)
    ret = rng.normal(0, 0.01, n)
    stock = 0.8 * ret[:, None] + rng.normal(0, 0.005, (n, m))
    stock[::17, 1] = np.nan          # пары с именами-пропусками
    ret[::23] = np.nan               # пропуски ассета
    b = m3.expanding_beta(stock, ret, min_obs=50)
    # эталон: бета на слоте s по парам индексов < s
    for s in [60, 120, 250]:
        for j in range(m):
            idx = np.flatnonzero(np.isfinite(ret[:s]) & np.isfinite(stock[:s, j]))
            if len(idx) < 50:
                assert np.isnan(b[s, j])
                continue
            x = ret[idx]
            y = stock[idx, j]
            if np.std(x) <= 0:
                assert np.isnan(b[s, j])
                continue
            ref = float(np.sum((y - y.mean()) * (x - x.mean()))
                        / np.sum((x - x.mean()) ** 2))
            assert abs(b[s, j] - ref) < 1e-9
    # слот s не включает себя: заменить текущее наблюдение NaN-ом не должно менять бета на s (пересчёт по <s)
    idx = np.flatnonzero(np.isfinite(ret[:200]) & np.isfinite(stock[:200, 0]))
    x = ret[idx]
    y = stock[idx, 0]
    ref200 = float(np.sum((y - y.mean()) * (x - x.mean()))
                   / np.sum((x - x.mean()) ** 2))
    assert abs(b[200, 0] - ref200) < 1e-9
    # холодный старт: < min_obs -> NaN
    assert np.isnan(b[0, 0])
    assert np.isnan(b[15, 0])  # ~15 конечных пар до слота 15 < min_obs 50


# 5. z-score: параметры только train-префикса

def test_zscore_train_only(m3):
    raw = np.arange(100.0, dtype=float).reshape(10, 10)
    raw[5, 5] = np.nan
    train = np.zeros(10, bool)
    train[:4] = True
    z, mu, sd = m3.zscore_train(raw, train)
    tr = raw[:4].ravel()
    assert abs(mu - tr[~np.isnan(tr)].mean()) < 1e-9
    assert abs(sd - tr[~np.isnan(tr)].std()) < 1e-9
    # z NaN где raw NaN
    assert np.isnan(z[5, 5])


# 6. конвенция score=|z|, sides=sign(z); sides=0 вне маски

def test_signal_score_sides(m3):
    z = np.array([[1.0, -2.0, 0.0, np.nan, 3.0]])
    mask = np.array([[True, True, True, True, False]])
    score, sides = m3.signal_to_score_sides(z, z, mask)
    assert score[0, 0] == 1.0 and score[0, 1] == 2.0 and score[0, 2] == 0.0
    assert np.isnan(score[0, 3]) and np.isnan(score[0, 4])
    assert sides[0, 0] == 1 and sides[0, 1] == -1 and sides[0, 2] == 0
    assert sides[0, 3] == 0 and sides[0, 4] == 0


# 7. per-slot EV зеркалит topk_ev_hit (агрегат совпадает)

def test_slot_ev_matches_topk(m3):
    panel = _tiny_panel()
    rng = np.random.default_rng(11)
    G = rng.normal(size=(panel.n, panel.m))
    score = np.abs(G)
    sides = np.where(np.isfinite(np.asarray(panel.close, float)),
                     np.sign(G), 0).astype(np.int64)
    res = topk_ev_hit(panel, score, sides, k=3, H=2, cost_bp_rt=14.5, warmup_days=3)
    ev, nb = m3.slot_ev_arrays(panel, score, sides, k=3, H=2, cost_bp_rt=14.5,
                               warmup_days=3)
    agg = m3.aggregate_perbet_ev(ev, nb)
    assert res["n_bets"] == int(nb.sum())
    # res округлён до 3 знаков bp -> допуск 0.0011 bp
    assert abs(agg - (res["ev_bp_per_trade"] or np.nan)) < 1.1e-3


# 8. day-block bootstrap p: детерминизм и диапазон

def test_day_block_bootstrap_p_deterministic(m3):
    rng = np.random.default_rng(5)
    n = 800
    slot_ev = rng.normal(0.002, 0.002, n)   # +20 бп со σ 20 бп — заметный сдвиг
    slot_n = rng.integers(3, 6, n)
    slot_day = [pd.Timestamp("2023-01-01") + pd.Timedelta(days=i % 40) for i in range(n)]
    a = m3.day_block_bootstrap_ev_p(slot_ev, slot_n, slot_day, B=300, seed=42)
    b = m3.day_block_bootstrap_ev_p(slot_ev, slot_n, slot_day, B=300, seed=42)
    assert a["p_value"] == b["p_value"]
    assert a["B"] == 300
    assert 0.0 <= a["p_value"] <= 1.0
    # положительно смещённые данные -> маленький p
    assert a["p_value"] < 0.05


# 9. BH q-values согласуются с a1.fdr_bh_qs

def test_bh_qvalues_consistent(m3):
    spec = importlib.util.spec_from_file_location(
        "surge_a1", str(ROOT / "scripts/diag/surge_a1_accept_20261227.py"))
    a1 = importlib.util.module_from_spec(spec)
    sys.modules["surge_a1"] = a1
    spec.loader.exec_module(a1)
    pvals = [0.01, 0.04, 0.5, 0.8]
    qs = m3.bh_qvalues(pvals)
    sig_arr, n_sig, _ = a1.fdr_bh_qs(pvals, alpha=0.10)
    assert list(qs <= 0.10) == list(sig_arr)
    assert n_sig == int((qs <= 0.10).sum())
    # min q == 0.04 (p1=0.01 -> q1=0.04; монотонная коррекция не меняет min)
    assert abs(np.min(qs) - 0.04) < 1e-12


# 10. маска событий + restrict (проверка переиспользуемых G3-функций)

def test_mask_score_restrict(m3):
    from surge_g3_canon_20261229 import mask_score_events, restrict_columns
    G = np.ones((4, 3))
    eslots = [{"slots": [1, 2], "col": 0}]
    Gm = mask_score_events(G, eslots)
    assert np.isnan(Gm[1, 0]) and np.isnan(Gm[2, 0]) and Gm[0, 0] == 1.0
    Gu = restrict_columns(G, ["A", "B", "C"], ["A", "C"])
    assert np.isnan(Gu[:, 1]).all() and Gu[0, 0] == 1.0 and Gu[0, 2] == 1.0


def _tiny_panel():
    """Синтетическая панель 6 дней x 3 часа x 4 имени (все за 2023 — train)."""
    rows = []
    for d in range(6):
        day = pd.Timestamp("2023-01-02") + pd.Timedelta(days=d)
        for hh in (10, 11, 12):
            for j, name in enumerate(["A", "B", "C", "D"]):
                px = 100.0 + d * 10 + j + hh / 10.0
                rows.append({"secid": name, "day": day, "hour": hh,
                             "open": px, "high": px + 0.1, "low": px - 0.1,
                             "close": px + (j / 20.0), "value": 1000.0,
                             "h_bp": 3.0})
    h = pd.DataFrame(rows)
    return build_hourly_panels(h, val_end=pd.Timestamp("2024-12-31").date())
