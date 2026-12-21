"""H1 — тесты измерителей/политики (PLAN-20261220t, T-20261220-68, волна ≤12).

Покрывают чистые хелперы волны H1 (без RNG/без I/O): δ-гейт, nw/мес, se EV,
тарифная арифметика, gap-через-стоп, атрибуция худших месяцев, кластеры имён,
cooldown-маска, геометрия по марже.  Ядро судьи не трогают (оно покрыто
``tests/test_hh_judge.py``).  ``test`` ≥ 2025-04-24 не читается.
"""
from __future__ import annotations

import numpy as np
import pytest

from nn_robot.signal import hh_h1_policy as P


# --------------------------------------------------------------------------- #
# delta-gate
# --------------------------------------------------------------------------- #
def test_delta_gate_q0_is_noop():
    rng = np.random.default_rng(0)
    S = np.where(rng.random((50, 8)) < 0.9, rng.normal(size=(50, 8)), np.nan)
    Sg = P.delta_gate_scores(S, q=0.0)
    assert np.array_equal(np.isfinite(Sg), np.isfinite(S))


def test_delta_gate_slot_with_few_names_untouched():
    S = np.full((1, 12), np.nan)
    S[0, :9] = np.arange(9, dtype=float)                 # 9 < MIN_NAMES 10 → не трогаем
    Sg = P.delta_gate_scores(S, q=0.5)
    assert np.array_equal(np.isfinite(Sg), np.isfinite(S))


def test_delta_gate_requires_min_names_and_removes_mid():
    # 12 имён с попарно РАЗНЫМИ маржами → порог = медиана |score−μ| режет ровно
    # нижнюю половину по марже (строгие <), хвосты (макс. маржа) остаются.
    row = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024], dtype=float)
    S = np.full((1, 12), np.nan)
    S[0] = row
    mu = float(row.mean())
    margin = np.abs(row - mu)
    assert len(np.unique(np.round(margin, 6))) == 12      # все маржи различны
    thr = float(np.quantile(margin, 0.5))
    Sg = P.delta_gate_scores(S, q=0.5)
    kept = np.isfinite(Sg[0])
    expect_keep = margin >= thr
    assert np.array_equal(kept, expect_keep)
    assert int(kept.sum()) == 6
    assert kept[11]            # 1024 — макс. маржа, остаётся
    assert not kept[8]         # 128 — ниже медианы маржи, выпадает


def test_delta_gate_invalid_q():
    S = np.ones((4, 12))
    with pytest.raises(ValueError):
        P.delta_gate_scores(S, q=1.0)
    with pytest.raises(ValueError):
        P.delta_gate_scores(S, q=-0.1)


# --------------------------------------------------------------------------- #
# nw / se EV / тариф
# --------------------------------------------------------------------------- #
def test_monthly_nw_sums_and_empty():
    assert P.monthly_nw([[0.2, 0.2], [], [0.3]]) == [0.4, 0.0, 0.3]
    assert P.nw_mean([[0.2], [0.3], [0.5]]) == pytest.approx(0.3333, abs=1e-3)
    # nw_mean усредняет только АКТИВНЫЕ месяцы (пустые до начала торгов не в знаменателе)
    assert P.monthly_nw([[0.2], [], [0.3], [], []]) == [0.2, 0.0, 0.3, 0.0, 0.0]
    assert P.nw_mean([[0.2], [], [0.3], [], []]) == pytest.approx(0.25, abs=1e-9)
    assert P.nw_mean([[], [], []]) == 0.0


def test_se_ev_bp_and_ev_bp():
    r = np.array([0.01, 0.02, 0.03])                       # mean = 0.02 → 200 бп
    assert P.ev_bp(r) == pytest.approx(200.0)
    se = P.se_ev_bp(r)
    assert se == pytest.approx(float(r.std(ddof=1) / np.sqrt(3) * 1e4))


def test_tariff_ev_net():
    assert P.tariff_ev_net(60.0, 10.0) == pytest.approx(50.0)


# --------------------------------------------------------------------------- #
# gap-через-стоп
# --------------------------------------------------------------------------- #
def test_gap_through_stop_count_long_short():
    geo = [
        {"r": -0.03, "sd": 1, "entry": 1.0, "level": 0.98, "tp": 1.04, "exit": 0.95, "why": "sl"},
        {"r": -0.04, "sd": -1, "entry": 1.0, "level": 1.02, "tp": 0.98, "exit": 1.05, "why": "sl"},
        {"r": 0.02, "sd": 1, "entry": 1.0, "level": 0.98, "tp": 1.04, "exit": 1.02, "why": "time"},
        {"r": 0.06, "sd": 1, "entry": 1.0, "level": 0.98, "tp": 1.04, "exit": 1.09, "why": "tp"},
    ]
    out = P.gap_through_stop_count(geo)
    assert out["sl_gap"] == 2      # оба SL прошли уровень (long ниже, short выше)
    assert out["tp_gap"] == 1      # tp прошёл уровень вверх
    assert out["total"] == 3


# --------------------------------------------------------------------------- #
# атрибуция месяцев / имён
# --------------------------------------------------------------------------- #
def test_worst_months_rows_sorted_by_loss():
    slot_month = np.array([0, 0, 1, 1, 2])
    geo = [
        {"s0": 0, "w": 0.2, "r": -0.05},   # месяц 0: 0.2×−0.05 = −1.0 %
        {"s0": 1, "w": 0.2, "r": 0.01},    # месяц 0: 0.2×+0.01 = +0.2 % → Σ −0.8 %
        {"s0": 2, "w": 0.2, "r": -0.08},   # месяц 1: 0.2×−0.08 = −1.6 %
        {"s0": 3, "w": 0.2, "r": 0.12},    # месяц 1: 0.2×+0.12 = +2.4 % → Σ +0.8 %
        {"s0": 4, "w": 0.5, "r": -0.02},   # месяц 2: 0.5×−0.02 = −1.0 %
    ]
    rows = P.worst_months_rows(geo, slot_month, 3)
    assert [d["month"] for d in rows] == [2, 0, 1]          # 2 хуже всего, 1 лучший
    assert rows[0]["sum_wr_pct"] == pytest.approx(-1.0, abs=1e-9)
    assert rows[1]["sum_wr_pct"] == pytest.approx(-0.8, abs=1e-9)
    assert rows[2]["sum_wr_pct"] == pytest.approx(0.8, abs=1e-9)
    assert [d["n"] for d in rows] == [1, 2, 2]


def test_name_cluster_pnl_worst_first():
    geo = [
        {"secid": "AAA", "w": 0.2, "r": -0.10},
        {"secid": "AAA", "w": 0.2, "r": -0.05},
        {"secid": "BBB", "w": 0.2, "r": 0.03},
        {"secid": "CCC", "w": 0.2, "r": 0.01},
    ]
    out = P.name_cluster_pnl(geo)
    assert out["worst"][0]["secid"] == "AAA"
    assert out["best"][0]["secid"] == "BBB"


# --------------------------------------------------------------------------- #
# cooldown / геометрия
# --------------------------------------------------------------------------- #
def test_cooldown_mask_blocks_after_exit_only():
    geo = [
        {"s0": 10, "secid": "X"},
        {"s0": 20, "secid": "Y"},
    ]
    mask = P.cooldown_mask(geo, cool_slots=4, n_slots=30, m_names=2,
                           name_col_of={"X": 1, "Y": 0})
    assert mask.shape == (30, 2)
    # X (col 1): запрещён в 11..14, разрешён в 10 и 15
    assert mask[10, 1]
    assert not mask[11, 1] and not mask[14, 1]
    assert mask[15, 1]
    # Y (col 0): запрещён в 21..24
    assert mask[20, 0] and not mask[21, 0] and mask[25, 0]
    # другие имена/слоты не затронуты
    assert mask[0, 1] and mask[0, 0]


def test_gear_plan_ranks_by_margin():
    S = np.full((2, 8), np.nan)
    S[0] = [1.0, 2.0, 3.0, 11.0, 12.0, 13.0, 4, 5]   # mean = 6.375
    gp = P.gear_plan(S, k=3)
    # маржа |x−mean|: 13→6.625, 12→5.625, 1→5.375 — топ-3 → индексы {5,4,0}
    assert set(gp[0].tolist()) == {0, 4, 5}
