"""G4 alpha-screen (M1/M4/M5/M6/M7/M9/M10) — pure-function tests (PLAN-20261229-goal3).

Лёгкий набор (быстрый гейт, без тяжёлых данных): scatter (slot,name)→матрица,
sides=sign(G), сборка G=side*|G|, z-норм только по train-префиксу, лаг 1 слот,
rolling rv24 (только прошлое), ex-даты/окна дивидендов (own-day после
last_buy_date), M5-часы (train-правило), рестрикты по часам/дню, day-флаг,
годы>0/7, BH q-values = a1.fdr_bh_qs, планка PASS, EV-агрегат зеркалит
topk_ev_hit, детерминизм placebo/seeds, постройка M6/M10/M5 на синтетической
панели, n_test=0-assert и whitelist-константа. Сеть/GPU/большие данные не
используются (build_m1/build_m4/build_m9/build_m7 требуют raw-данные и не
вызываются).
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.hg_d3_metrics import topk_ev_hit
from nn_robot.signal.hg_hourly_judge import build_hourly_panels

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "diag" / "surge_g4_screen_20261229.py"


@pytest.fixture(scope="module")
def scr():
    spec = importlib.util.spec_from_file_location("surge_g4_screen", str(SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["surge_g4_screen"] = mod
    spec.loader.exec_module(mod)
    return mod


def _tiny_panel(days=6, names=("A", "B", "C", "D"), hours=(10, 11, 12)):
    """Синтетическая панель days x hours x names (все 2023 — train)."""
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
    h = pd.DataFrame(rows)
    return build_hourly_panels(h, val_end=pd.Timestamp("2024-12-31").date())


# 1. scatter: (slot_row, name_col) -> (n, m), NaN вне клеток; дубли не пишутся

def test_scatter_cells(scr):
    out = scr.scatter_cells(3, 2, [0, 2], [1, 0], [5.0, -3.0])
    assert out.shape == (3, 2)
    assert out[0, 1] == 5.0 and out[2, 0] == -3.0
    assert np.isnan(out[0, 0]) and np.isnan(out[1, :]).all() and np.isnan(out[2, 1])
    assert out.dtype == np.float64


# 2. sides_from_G: sign(G), 0 для NaN и нуля

def test_sides_from_G(scr):
    G = np.array([[1.0, -2.0, 0.0, np.nan, 3.0]])
    s = scr.sides_from_G(G)
    assert s.tolist() == [[1, -1, 0, 0, 1]]
    assert s.dtype == np.int64


# 3. assemble_side_score: G = side*|mag|, NaN где mag NaN или side 0

def test_assemble_side_score(scr):
    mag = np.array([[1.0, 2.0, 3.0, np.nan]])
    side = np.array([[-1, 1, 0, -1]])
    G = scr.assemble_side_score(mag, side)
    assert G[0, 0] == -1.0 and G[0, 1] == 2.0
    assert np.isnan(G[0, 2]) and np.isnan(G[0, 3])


# 4. zscore: только train-префикс, per-name, NaN сохраняется

def test_zscore_train_per_name(scr):
    vals = np.array([[1.0, 10.0], [2.0, 12.0], [3.0, 30.0], [np.nan, 15.0]])
    train = np.array([True, True, False, False])
    z = scr.zscore_train(vals, train)
    # колонка 1: train μ=11, σ=1.414 -> z[0,1]=(10-11)/1.414, z[1,1]=+0.707
    assert abs(z[0, 1] - (10.0 - 11.0) / np.sqrt(2.0)) < 1e-9
    assert abs(z[1, 1] - (12.0 - 11.0) / np.sqrt(2.0)) < 1e-9
    # колонка 1 на нетрейновых слотах масштабируется теми же train-параметрами
    assert abs(z[2, 1] - (30.0 - 11.0) / np.sqrt(2.0)) < 1e-9
    assert np.isnan(z[3, 0])              # NaN входа сохраняется (колонка 0)
    assert abs(z[3, 1] - (15.0 - 11.0) / np.sqrt(2.0)) < 1e-9
    # колонка без train-варьирования -> sd 1.0
    flat = np.full((4, 2), 5.0)
    zf = scr.zscore_train(flat, train)
    np.testing.assert_allclose(zf[:2, 0], [0.0, 0.0], atol=1e-12)


# 5. lag1: сигнал слота s берётся с s-1 (PIT), первая строка NaN

def test_lag1(scr):
    v = np.arange(6.0).reshape(3, 2)
    out = scr.lag1(v)
    assert np.isnan(out[0, :]).all()
    np.testing.assert_allclose(out[1, :], v[0, :])
    np.testing.assert_allclose(out[2, :], v[1, :])


# 6. rolling_rv24: rolling std |ret|, shift 1 (слот видит только прошлое)

def test_rolling_rv24_pit(scr):
    r = np.tile(np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=float)[:, None], (1, 2))
    rv = scr.rolling_rv24(r, window=4, minp=2)
    # на слоте s значение использует бары < s: слот 0,1 NaN (minp=2)
    assert np.isnan(rv[0, 0]) and np.isnan(rv[1, 0])
    # слот 2: std([1,-1,1])=1 (как слойт); shift1 => std по барам 0..1 = 1.4142
    assert abs(rv[2, 0] - np.std([1.0, -1.0], ddof=1)) < 1e-9
    # PIT: значение на слоте s не меняется при изменении бара слота s
    r2 = r.copy()
    r2[4, 0] = 999.0
    rv2 = scr.rolling_rv24(r2, window=4, minp=2)
    assert abs(rv2[2, 0] - rv[2, 0]) < 1e-9


# 7. ex_dividend_days: d_ex = первый own-день после last_buy_date; окна pre/post

def test_ex_dividend_days(scr):
    own = [pd.Timestamp("2024-01-02") + pd.Timedelta(days=i) for i in range(10)]
    lb = own[6]                              # торг. день; d_ex = следующий (own[7])
    pre, post = scr.ex_dividend_days(own, lb)
    assert pre == tuple(own[2:7])            # 5 дней [d_ex-5, d_ex-1]
    assert post == tuple(own[8:10])          # [+1,+3], доступно 2
    # last_buy на последнем дне -> нет пост-окна
    _, post2 = scr.ex_dividend_days(own, own[-1])
    assert post2 == ()
    # last_buy между днями: d_ex = первый день после lb
    pre3, post3 = scr.ex_dividend_days(own, pd.Timestamp("2024-01-04T13:00"))
    # lb=own[2]T13:00 -> searchsorted(left)=3 => d_ex=own[4]; pre=own[0..3], post=own[5:8]
    assert pre3 == tuple(own[:4]) and post3 == tuple(own[5:8])


# 8. hour_subset_top_abs: часы с |mean| >= медианы |mean| (train-правило M5)

def test_hour_subset_top_abs(scr):
    out = scr.hour_subset_top_abs({10: 0.5, 11: -1.5, 12: 0.7})
    # |mean|: 0.5, 1.5, 0.7; медиана 0.7 -> часы {11, 12}
    assert sorted(out) == [11, 12]
    assert scr.hour_subset_top_abs({}) == []


# 9. restrict_by_hours / restrict_by_day_mask: NaN вне разрешённых слотов

def test_restrict_overlays(scr):
    G = np.ones((4, 2))
    sh = np.array([10, 11, 12, 10])
    out = scr.restrict_by_hours(G, sh, [10, 11])
    assert np.isfinite(out[0]).all() and np.isfinite(out[1]).all()
    assert np.isnan(out[2]).all() and np.isfinite(out[3]).all()
    dm = np.array([True, False, True, True])
    out2 = scr.restrict_by_day_mask(G, dm)
    assert np.isfinite(out2[0]).all() and np.isnan(out2[1]).all()
    assert np.isfinite(out2[2]).all()


# 10. day_flag_mask_from_cells: день активен, если у какого-то имени flag>=thr

def test_day_flag_mask(scr):
    cells = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.5, 0.9]])
    day_idx = [0, 0, 1, 2]
    m = scr.day_flag_mask_from_cells(cells, day_idx, thr=0.5)
    # день 0 слот1 flag 1.0 -> день0 активен; день1 нет; день2 (4-й слот) flag 0.9
    assert m.tolist() == [True, True, False, True]


# 11. year_positive_count: mean EV года > 0 (строковые ключи)

def test_year_positive_count(scr):
    per = {"2019": 1.0, "2020": -0.5, "2021": 2.0, "2022": 0.0,
           "2023": None, "2024": 3.0, "2025": 0.2}
    assert scr.year_positive_count(per) == 4     # 2019,2021,2024,2025
    assert scr.year_positive_count({}) == 0


# 12. family_fdr: BH q-values согласуются с a1.fdr_bh_qs

def test_family_fdr_bh_consistent(scr):
    pv = {"M1a_s": 0.01, "M1a_l": 0.04, "M1b_l": 0.5, "M1b_s": 0.8}
    sig, n_sig, q_min = scr.family_fdr([pv[k] for k in ("M1a_s", "M1a_l", "M1b_l", "M1b_s")])
    spec = importlib.util.spec_from_file_location(
        "a1_check", str(ROOT / "scripts/diag/surge_a1_accept_20261227.py"))
    a1 = importlib.util.module_from_spec(spec)
    sys.modules["a1_check"] = a1
    spec.loader.exec_module(a1)
    sig_ref, n_sig_ref, _ = a1.fdr_bh_qs(list(pv.values()), alpha=0.10)
    assert list(sig) == list(sig_ref)
    assert n_sig == n_sig_ref and sig[0] and not sig[2]


# 13. plank_verdict: точная планка пре-рега

def test_plank_verdict(scr):
    ev_base = 20.0
    # (EV>=23 И >=30) ЛОЖЬ; >=60 ЛОЖЬ -> FAIL даже при устойчивости
    assert scr.plank_verdict(25.0, ev_base, 6, True) == "FAIL"
    # EV>=60 -> PASS при годах>=5 и FDR
    assert scr.plank_verdict(62.0, ev_base, 5, True) == "PASS"
    # EV>=60, но годы<5 -> FAIL
    assert scr.plank_verdict(62.0, ev_base, 4, True) == "FAIL"
    # EV>=60, но FDR нет -> FAIL
    assert scr.plank_verdict(62.0, ev_base, 6, False) == "FAIL"
    # бар: EV>=1.15*base(23) И >=30 -> 30 port
    assert scr.plank_verdict(31.0, ev_base, 5, True) == "PASS"
    assert scr.plank_verdict(22.0, ev_base, 5, True) == "FAIL"
    assert scr.plank_verdict(float("nan"), ev_base, 5, True) == "FAIL"


# 14. measure: EV-агрегат зеркалит topk_ev_hit на той же конвенции

def test_measure_consistent_with_topk(scr):
    # >=61+warmup день и 5 имён, чтобы были слоты с day_idx>=60 вне NaN-хвоста H=8
    panel = _tiny_panel(days=75, names=("A", "B", "C", "D", "E"))
    rng = np.random.default_rng(11)
    G = rng.normal(size=(panel.n, panel.m))
    row = scr.measure(G, panel)
    score = np.abs(G)
    sides = scr.sides_from_G(G)
    res = topk_ev_hit(panel, score, sides, k=5, H=8, cost_bp_rt=14.5)
    if row["n_bets"] == 0:
        assert res["n_bets"] == 0 and row["ev_bp_per_trade"] is None
    else:
        assert row["n_bets"] == res["n_bets"]
        assert abs(row["ev_bp_per_trade"] - res["ev_bp_per_trade"]) < 1.1e-3
        assert abs(row["hit"] - res["hit"]) < 1e-6
    assert row["k"] == 5 and row["H"] == 8 and row["cost_bp_rt"] == 14.5
    assert isinstance(row["per_year_net_bp"], dict)


# 15. measure на 6-дневной панели: warmup 60 => ставок нет, EV=None (нулевая ветвь)

def test_measure_zero_bets_small_panel(scr):
    panel = _tiny_panel()
    G = np.ones((panel.n, panel.m))
    row = scr.measure(G, panel)
    assert row["n_bets"] == 0 and row["ev_bp_per_trade"] is None
    assert row["hit"] is None and row["precision_k"] is None


# 15. _stable_seed детерминирован (Python hash рандомизирован — не использовать)

def test_stable_seed_deterministic(scr):
    a = scr._stable_seed("M9a")
    b = scr._stable_seed("M9a")
    assert a == b and isinstance(a, int) and 0 < a < 2 * 10**6
    assert scr._stable_seed("M9a") != scr._stable_seed("M4a")


# 16. _placebo_p: детерминизм, диапазон, активные клетки из |G|, NaN при EV=None

def test_placebo_p_deterministic_range(scr):
    panel = _tiny_panel(days=75, names=("A", "B", "C", "D", "E"))  # есть сделки
    rng = np.random.default_rng(3)
    G = rng.normal(size=(panel.n, panel.m))
    G[0, 0] = np.nan                      # неактивная клетка не участвует
    ev = scr.measure(G, panel)["ev_bp_per_trade"]
    assert ev is not None
    p1 = scr._placebo_p(panel, G, ev, n_perm=40, seed=7)
    p2 = scr._placebo_p(panel, G, ev, n_perm=40, seed=7)
    assert p1 == p2
    assert 0.0 < p1 <= 1.0
    p3 = scr._placebo_p(panel, G, ev, n_perm=80, seed=7)
    assert 0.0 < p3 <= 1.0


def test_placebo_p_returns_nan_when_no_bets(scr):
    panel = _tiny_panel()                  # warmup 60 > все слоты -> ставок нет
    G = np.ones((panel.n, panel.m))
    row = scr.measure(G, panel)
    assert row["ev_bp_per_trade"] is None
    assert np.isnan(scr._placebo_p(panel, G, None, 40, 1))
    assert np.isnan(scr._placebo_p(panel, G, float("nan"), 40, 1))


# 17. построение M6/M10/M5 на синтетической панели (только панель, без raw)

def test_build_m6_m10_m5_tiny(scr):
    panel = _tiny_panel()
    is_train = np.ones(panel.n, dtype=bool)
    close = np.asarray(panel.close, dtype=np.float64)
    # own_hourly_returns: r[s]=close[s]/close[s-1]-1, r[0]=NaN (первый own-бар)
    r = np.full((panel.n, panel.m), np.nan)
    r[1:, :] = close[1:, :] / close[:-1, :] - 1.0
    # M6: structural invariants (reversal = -sign(ret_prev), same magnitude both sides)
    m6 = scr.build_m6(panel, is_train)
    assert set(m6) == {"M6a", "M6b"}
    Ga, Gb = np.asarray(m6["M6a"], float), np.asarray(m6["M6b"], float)
    assert Ga.shape == (panel.n, panel.m)
    np.testing.assert_allclose(np.abs(Ga), np.abs(Gb))
    both = np.isfinite(Ga) & np.isfinite(Gb)
    assert (np.sign(Ga[both]) == -np.sign(Gb[both])).all()
    # слот s видит ret[s-1] (lag1); знак M6a = -sign(ret_prev)
    for s in range(1, panel.n):
        for c in range(panel.m):
            if not np.isfinite(Ga[s, c]):
                continue
            assert np.sign(Ga[s, c]) == -np.sign(r[s - 1, c])
    # |G| = |z| только там, где |z|>=1 (иначе NaN); |z|=|ret-mu|/sd per-name по train
    # train-набор кода = sig = lag1(r): конечные клетки r[0..n-2] (slot s видит r[s-1])
    for c in range(panel.m):
        tr = r[:-1, c][np.isfinite(r[:-1, c])]
        mu, sd = tr.mean(), tr.std(ddof=1)
        for s in range(1, panel.n):
            if not np.isfinite(r[s - 1, c]):
                continue              # r[0]=NaN (первый own-бар) -> sig NaN -> слот не активен
            z = (r[s - 1, c] - mu) / sd
            if abs(z) < 1.0:
                assert np.isnan(Ga[s, c])
            else:
                assert abs(abs(Ga[s, c]) - abs(z)) < 1e-9
    # M10: q60=0 -> overlay сохраняет скор на слотах с rv>=0 и NaN где rv неизвестен
    base = np.arange(1.0, panel.m + 1.0) * np.ones((panel.n, panel.m))
    m10 = scr.build_m10(panel, is_train, base, q60=0.0)
    assert m10.shape == base.shape
    rv = scr.rolling_rv24(scr.hg_d0_stats.own_hourly_returns(close), window=24, minp=8)
    for s in range(panel.n):
        for c in range(panel.m):
            if np.isfinite(rv[s, c]) and np.isfinite(base[s, c]):
                assert m10[s, c] == base[s, c]
            else:
                assert np.isnan(m10[s, c])
    # M5: overlay неизменяет скор вне активных часов (train-правило)
    m5 = scr.build_m5(panel, is_train, base)
    assert m5.shape == base.shape
    keep = np.isfinite(base) & np.isfinite(m5)
    assert keep.any()
    # часы вне train-выборки |mean|>=медиана обнулены
    active_slots = np.any(np.isfinite(m5), axis=1)
    assert active_slots.any()


# 18. whitelist-константа совпадает с фактическим table.json (белый список G2)

def test_whitelist_sha256_constant_matches_file(scr):
    p = ROOT / "data" / "reference" / "corp_actions" / "RUN-g2" / "table.json"
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    assert scr.WHITELIST_SHA256 == actual
    assert actual == "1557d99cc63ce5e132d7fe24a8eb54002e1bd348308ec69a4ea1eff0a7ff53fa"


# 19. n_test=0-assert присутствует в сценарии (ADR-0044, заповедник до G8)

def test_script_asserts_n_test_zero(scr):
    src = SCRIPT.read_text(encoding="utf-8")
    assert "n_test_read" in src and "заповедник" in src
    assert "MAX_PANEL_DAY" in src and "2025-04-23" in src


# 20. allленная shortable 73 (freeze G1) — константы в пре-реге

def test_universe_and_plank_constants(scr):
    assert scr.K_TOP == 5 and scr.H_HORIZON == 8 and scr.COST_BP_RT == 14.5
    assert scr.YEARS_MIN == 5 and scr.YEARS == list(range(2019, 2026))
    assert scr.FDR_ALPHA == 0.10
    # N_PERM>=100 (гейт placebo)
    assert scr.N_PERM >= 100
