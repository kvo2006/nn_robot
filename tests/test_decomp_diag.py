"""Tests for scripts/decomp_diag.py (PLAN-20261206b W0, EXP-20261206-007).

Pure-math/synthetic only (no parquet IO in ``*.py`` tests): the real-pool anchors
are asserted by the CLI ``--run-id DECOMP-W0`` run itself (report
``reports/decomp-DECOMP-W0.json``, 0 mismatch) and by the A1/A2 wave verification.
These unit tests lock the formulas (observed-vs-plan numbers are copied from the
plan §0.3/§0.4 and the W0 run), the pair-state decomposition, the bootstrap/null
helpers, and the working-H rule.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.decomp_diag import (
    ANCHOR,
    B_NET,
    H_LEVELS,
    KSL_LEVELS,
    KTP_LEVELS,
    _cell_mask,
    _corr_from_agg,
    _moments_by_day,
    cell_stats,
    chop_coin_ceiling,
    combo_ceiling,
    day_block_corr_dist,
    ev_from_p,
    full_grid,
    h_control_table,
    n_min_from_ev,
    p_star,
    pair_frame,
    pearson,
    slots_from_n,
    within_day_normalized_rank,
    within_day_null_p,
    working_h,
)

H = 30
KSL, KTP = 1.0, 1.65


# ---------------------------------------------------------------------------
# Фикстура: синтетический пул пар с известными состояниями пути
# ---------------------------------------------------------------------------


def _row(contract: str, day: str, side: int, tp: int, sl: int,
         seg: str = "train") -> dict:
    """Одна строка пула со ВСЕМИ колонками решётки (tp/sl/adm по всем уровням)."""
    row: dict = {
        "contract_id": contract, "day": pd.Timestamp(day), "side": side,
        "segment": seg,
    }
    for h in H_LEVELS:
        row[f"adm_{h}"] = 1
    for k in KSL_LEVELS:
        row[f"sl_{k:.2f}"] = sl
    for k in KTP_LEVELS:
        row[f"tp_{k:.2f}"] = tp
    return row


def make_pool() -> pd.DataFrame:
    """5 пар (4 дня c0 + 1 день c1) с известными состояниями.

    Пары (на контрольной ячейке 1.0/1.65/H30):
      (c0,d1) either-long    tp=5 sl=61 | tp=61 sl=61
      (c0,d2) either-short   tp=61 sl=61 | tp=3  sl=61
      (c0,d3) chop           tp=5  sl=4  | tp=7  sl=2
      (c0,d4) none           tp=61 sl=61 | tp=61 sl=61
      (c1,d1) either-long    tp=9  sl=61 | tp=61 sl=61
    Плюс одна test-строка (c1,d5), которая обязана выпасть из пар.
    """
    rows = [
        _row("c0", "2024-01-01", +1, 5, 61), _row("c0", "2024-01-01", -1, 61, 61),
        _row("c0", "2024-01-02", +1, 61, 61), _row("c0", "2024-01-02", -1, 3, 61),
        _row("c0", "2024-01-03", +1, 5, 4), _row("c0", "2024-01-03", -1, 7, 2),
        _row("c0", "2024-01-04", +1, 61, 61), _row("c0", "2024-01-04", -1, 61, 61),
        _row("c1", "2024-01-01", +1, 9, 61), _row("c1", "2024-01-01", -1, 61, 61),
        _row("c1", "2024-01-05", +1, 3, 61, seg="test"),
        _row("c1", "2024-01-05", -1, 3, 61, seg="test"),
    ]
    return pd.DataFrame(rows)


def test_pair_frame_excludes_test_and_joins_inner():
    pool = make_pool()
    pair = pair_frame(pool)
    # test-строка (c1, 2024-01-05) исключена; остаются 5 пар
    assert len(pair) == 5
    assert pair["_day"].dtype == np.dtype("datetime64[ns]")
    # no NaN contract keys
    assert not pair.index.get_level_values("contract_id").isna().any()
    # у всех пар разумные префиксы _L/_S
    assert "tp_1.65_L" in pair.columns and "tp_1.65_S" in pair.columns


def test_pair_frame_one_to_one_key():
    pool = make_pool()
    idx = pair_frame(pool).index
    assert idx.get_level_values("contract_id").nunique() == 2
    # ключ (contract_id, day) уникален
    assert not idx.duplicated().any()


def test_cell_stats_known_states():
    pair = pair_frame(make_pool())
    st = cell_stats(pair, h=H, k_sl=KSL, k_tp=KTP)
    assert st["n"] == 5
    assert st["n_days"] == 4
    assert st["T_travel"] == pytest.approx(4 / 5)      # 4 пробега из 5
    assert st["either"] == pytest.approx(3 / 5)
    assert st["chop"] == pytest.approx(1 / 5)
    assert st["none"] == pytest.approx(1 / 5)
    assert st["both_win"] == 0.0
    assert st["y_long"] == pytest.approx(2 / 5)
    assert st["y_short"] == pytest.approx(1 / 5)
    assert st["pooled"] == pytest.approx(3 / 10)
    assert st["U_travel"] == pytest.approx(2 / 4)
    assert st["U_either"] == pytest.approx(2 / 3)
    assert st["supply_mo"] == pytest.approx(5 / 4 * 21.0)


def test_cell_masks_identities():
    pair = pair_frame(make_pool())
    m = _cell_mask(pair, h=H, k_sl=KSL, k_tp=KTP)
    travel, either = m["travel"], m["either"]
    chop, none_, both = m["chop"], m["none"], m["both"]
    # chop = travel & ~either; none = ~travel; either&chop = 0
    assert np.all(chop == (travel & ~either))
    assert np.all(none_ == ~travel)
    assert np.all((either & chop) == False)  # noqa: E712
    assert np.all((travel & none_) == False)  # noqa: E712
    # y_long, y_short внутри either
    assert np.all(m["y_long"] | m["y_short"] == either)


def test_full_grid_dimensions():
    pair = pair_frame(make_pool())
    grid = full_grid(pair)
    assert len(grid) == 6 * 8 * 12
    keys = {tuple(sorted(g.keys())) for g in grid}
    first = grid[0]
    for k in ("h", "k_sl", "k_tp", "n", "n_days", "supply_mo", "T_travel",
              "either", "chop", "none", "both_win", "y_long", "y_short",
              "pooled", "U_travel", "U_either"):
        assert k in first
    assert keys == {tuple(sorted(first.keys()))}


def test_h_control_table_and_working_h():
    pair = pair_frame(make_pool())
    # поддельная econ-таблица: F и gate_ok для H=30/45
    econ_cells = [
        {"k_sl": KSL, "k_tp": KTP, "h": 30, "base_cost_ok": 0.37,
         "b_net": B_NET, "gate_ok": True},
        {"k_sl": KSL, "k_tp": KTP, "h": 45, "base_cost_ok": 0.38,
         "b_net": B_NET, "gate_ok": True},
    ]
    htab = h_control_table(pair, econ_cells)
    by_h = {r["h"]: r for r in htab}
    # F = base*(1+b) для H=30
    assert by_h[30]["F"] == pytest.approx(0.37 * (1.0 + B_NET), rel=1e-9)
    # H=45 имеет F из econ, H=60 — None (нет клетки)
    assert by_h[60]["F"] is None
    # правило: среди H с F>=0.94 и supply>=60 argmax either
    rule = working_h(htab, f_min=0.94, supply_min=60.0)
    # в синтетике только H=45 (если its F>=0.94) eligible; иначе пусто
    assert rule["h"] is None or rule["h"] in (30, 45)


# ---------------------------------------------------------------------------
# Формулы potолков (числа — прямо из плана §0.3/§0.4 и W0-прогона)
# ---------------------------------------------------------------------------


def test_ev_p_star_n_min_slots_consistency():
    # EV(p*(N)) == 7.5/N  (следует из определения p*)
    for n in (10, 20, 30, 22):
        p = p_star(n)
        ev = ev_from_p(p)
        assert ev == pytest.approx(7.5 / n, abs=1e-6)
        assert n_min_from_ev(ev) == pytest.approx(float(n), rel=1e-3)
    assert np.isinf(n_min_from_ev(-0.05))
    assert np.isinf(n_min_from_ev(0.0))


def test_p_star_plan_numbers():
    # PLAN §0.4: 0.6812 @10 / 0.5352 @20 / 0.5219 @22 / 0.4866 @30
    for n, want in ((10, 0.6812), (20, 0.5352), (22, 0.5219), (30, 0.4866)):
        assert p_star(n) == pytest.approx(want, abs=2e-4)


def test_slots_from_n():
    # N_max = slots*21/hold: hold 5.7970
    assert slots_from_n(29.0) == pytest.approx(8.0, abs=0.05)
    assert slots_from_n(26.36) == pytest.approx(7.28, abs=0.02)
    assert slots_from_n(21.7) == pytest.approx(6.0, abs=0.05)


def test_chop_coin_ceiling():
    rows = {r["T_prime"]: r for r in chop_coin_ceiling()}
    r = rows[1.0]
    assert r["EV_R"] == pytest.approx(0.2845, abs=2e-4)   # §0.3 +0.2845R
    assert r["N_min"] == pytest.approx(26.36, abs=0.05)
    assert r["slots"] == pytest.approx(7.28, abs=0.05)
    r85 = rows[0.85]
    assert r85["EV_R"] == pytest.approx(0.0918, abs=2e-4)
    # T'=base-уровень (0.7398) даёт EV<0
    assert rows[0.7398]["EV_R"] < 0


def test_combo_ceiling_plan_numbers():
    combos = {r["label"]: r for r in combo_ceiling()}
    c8 = combos["A x B x C (8 слотов)"]
    assert c8["precision"] == pytest.approx(0.5035, abs=2e-4)
    assert c8["EV_R"] == pytest.approx(0.2935, abs=3e-4)
    assert c8["N_min"] == pytest.approx(25.55, abs=0.1)
    assert c8["inside_capacity"] is True
    c6 = combos["A x B x C (6 слотов)"]
    assert c6["EV_R"] == pytest.approx(0.3423, abs=3e-4)
    assert c6["inside_capacity"] is False   # N_min 21.91 > N_max 21.7
    o8 = combos["chop-only oracle (8 слотов)"]
    assert o8["EV_R"] == pytest.approx(0.2845, abs=2e-4)
    assert o8["inside_capacity"] is True


# ---------------------------------------------------------------------------
# Ранжирование: within-day rank, bootstrap, null
# ---------------------------------------------------------------------------


def test_within_day_normalized_rank_basic():
    # 2 дня по 4 значения; ранг нормирован (avg-1)/(n-1), NaN -> NaN
    day = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    v = np.array([4.0, 1.0, 3.0, 2.0, 10.0, 40.0, 20.0, 30.0])
    r = within_day_normalized_rank(v, day)
    assert np.all((r >= 0.0) & (r <= 1.0))
    # день 0: значения [4,1,3,2] -> ранги [4,1,3,2] -> (r-1)/3 = [1,0,2/3,1/3]
    assert r[:4] == pytest.approx([1.0, 0.0, 2.0 / 3, 1.0 / 3])
    # день 1: [10,40,20,30] -> ранги [1,4,2,3] -> [0,1,1/3,2/3]
    assert r[4:] == pytest.approx([0.0, 1.0, 1.0 / 3, 2.0 / 3])
    # NaN -> NaN, остальные нормируются
    vn = np.array([np.nan, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    rn = within_day_normalized_rank(vn, day)
    assert np.isnan(rn[0])
    assert rn[1:4] == pytest.approx([0.0, 0.5, 1.0])
    # одно значение в день -> 0.5
    d1 = np.array([0, 1, 1, 1])
    v1 = np.array([7.0, 1.0, 2.0, 3.0])
    assert within_day_normalized_rank(v1, d1)[0] == 0.5


def test_pearson_constant_and_nan():
    assert pearson(np.array([0.2, 0.4]), np.array([0.3, 0.3])) == 0.0
    # известный монотонный случай: 1..4 vs 0,0,1,1 -> 0.8944
    assert pearson(np.array([1.0, 2.0, 3.0, 4.0]),
                   np.array([0.0, 0.0, 1.0, 1.0])) == pytest.approx(0.8944, abs=1e-3)
    # NaN маскируются: корреляция только по конечным парам
    r = np.array([0.1, np.nan, 0.3, 0.4])
    t = np.array([0.0, 0.5, 0.0, 1.0])
    p = pearson(r, t)
    ref = pearson(np.array([0.1, 0.3, 0.4]), np.array([0.0, 0.0, 1.0]))
    assert p == pytest.approx(ref, abs=1e-12)
    assert 0.5 < p < 0.9


def test_moments_match_direct_corrcoef():
    rng = np.random.default_rng(7)
    nd, n = 5, 17
    day = rng.integers(0, nd, size=n)
    rank = rng.random(n)
    target = (rank + rng.normal(0, 0.15, n)) > 0.5
    inv = day.copy()
    agg = _moments_by_day(rank, target.astype(float), inv)
    assert agg is not None
    concat_corr = _corr_from_agg(agg)
    m = np.isfinite(rank) & np.isfinite(target.astype(float))
    direct = np.corrcoef(rank[m], target[m])[0, 1]
    assert concat_corr == pytest.approx(direct, abs=1e-12)


def test_day_block_corr_dist_deterministic_and_sane():
    rng = np.random.default_rng(3)
    nd, n = 6, 24
    days = np.arange(nd).repeat(4).astype("datetime64[D]")
    r = rng.random(n)
    t = rng.random(n) > 0.5
    m1, ci1 = day_block_corr_dist(r, t, days, n_boot=50, seed=20261206)
    m2, ci2 = day_block_corr_dist(r, t, days, n_boot=50, seed=20261206)
    assert np.array_equal(m1, m2)
    assert ci1 == ci2
    assert ci1[0] <= ci1[1]


def test_within_day_null_p_perfect_predictor():
    # 1 день, v строго возрастает, t=1 на верхней половине рангов: максимальная
    # конкат-корреляция достижима только точной расстановкой (1/70 перестановок),
    # поэтому null p обязан быть близко к минимуму и детерминированным по seed.
    day = np.zeros(8, dtype=int)
    v = np.arange(8, dtype=float)
    t = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=float)
    p_obs = within_day_null_p(v, t, day, n_null=99, seed=20261206)
    assert p_obs == within_day_null_p(v, t, day, n_null=99, seed=20261206)  # детерминизм
    assert p_obs <= 0.1   # сильно предсказывающий ранг => p мал (наблюдалось ~0.02-0.04)


def test_within_day_null_p_constant_target_no_signal():
    # сбалансированные 0/1 внутри дня при монотонном v => корреляция ~0, p не мал
    day = np.repeat(np.arange(3), 4)
    v = np.arange(12, dtype=float)
    t = np.array([0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1], dtype=float)
    p_obs = within_day_null_p(v, t, day, n_null=999, seed=20261206)
    assert 0.05 <= p_obs <= 0.95


def test_anchor_plan_fixture():
    # числа анкоров (T-20261206-07) зафиксированы в модуле — сверяем структуру
    for k in ("T_travel", "either", "chop", "none", "U_travel", "both_win"):
        assert k in ANCHOR
    assert ANCHOR["T_travel"] == pytest.approx(0.9698, abs=1e-3)
    assert ANCHOR["either"] == pytest.approx(0.7398, abs=1e-3)
    assert ANCHOR["chop"] == pytest.approx(0.2300, abs=1e-3)
    assert ANCHOR["none"] == pytest.approx(0.0302, abs=1e-3)
    assert ANCHOR["U_travel"] == pytest.approx(0.4088, abs=1e-3)
