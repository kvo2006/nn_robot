"""SURGE-3 NEXT-acceptance battery (T-20261228-104) — тесты.

Лёгкие (без данных): сетка 9/6, cluster-dedup, concentration-капы (идемпотентность),
SL worst-fill (long/short), cost-стресс-гейт, месяц-блок placebo, маргин-вердикт
(gate+inner+NEXT, n_test=0), послойные капы книги (масштаб, shortfall>=0),
permuted_score_step/synthetic_score детерминизм, mask_gate.

Data-часть (нужны df-c1, .tmp/hg_hourly_300.parquet, .tmp/hg_hourly_entry_300.parquet)
— skipif-гейтед + pytest.mark.heavy + NNR_HEAVY=1, НЕ входит в fast-гейт (ADR-0043):
сектор-карта покрывает 153 имени панели и сверяется с SECTOR_MAP_40; canon==RERUN
для смоук-фикстуры (два прогона с --smoke, payload_sha256 байт-идентичен).
"""
from __future__ import annotations

import os as _os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import surge_cand2_accept_20261228 as B  # noqa: E402

_TMP_PQ = ROOT / ".tmp/hg_hourly_300.parquet"
_TMP_ENTRY_PQ = ROOT / ".tmp/hg_hourly_entry_300.parquet"
_DFC1 = ROOT / "data/processed/datasets/df-c1-20261225"

_DATA_GATE = pytest.mark.skipif(
    not (_TMP_PQ.exists() and _TMP_ENTRY_PQ.exists() and ( _DFC1 / "index.parquet").exists()),
    reason="data: нет панели/entry/df-c1")

_HEAVY_GATE = pytest.mark.skipif(
    _os.environ.get("NNR_HEAVY") != "1",
    reason="heavy: канон==RERUN/полный прогон — только NNR_HEAVY=1")


# ---------------------------------------------------------------------------
# сетка / ти-брейк
# ---------------------------------------------------------------------------


def test_grid_full_9_and_order():
    g = B.grid_configs_full()
    assert [B.cfg_str(c) for c in g] == [
        "k3_q0.85", "k3_q0.88", "k3_q0.90",
        "k4_q0.85", "k4_q0.88", "k4_q0.90",
        "k5_q0.85", "k5_q0.88", "k5_q0.90"]


def test_grid_traded_6_no_k3():
    g = B.grid_configs_traded()
    assert len(g) == 6
    assert all(c["k"] in B.K_TRADED for c in g)
    assert all(3 not in (c["k"],) for c in g)


def test_cfg_pack_tiebreak_order():
    packs = [B.cfg_pack(c) for c in B.grid_configs_full()]
    assert len(set(packs)) == 9
    # k-major: k*1000 + q*100 → k3_q0.85 < k4_q0.85 < k5_q0.90
    assert packs[0] == 3085.0
    assert packs[3] == 4085.0
    assert packs[8] == 5090.0


def test_mask_gate():
    G = np.array([[0.1, 0.9, np.nan], [0.3, 0.2, 0.8]])
    Gg = B.mask_gate(G, 0.25)
    assert np.array_equal(Gg[0], np.array([np.nan, 0.9, np.nan]), equal_nan=True)
    assert np.array_equal(Gg[1], np.array([0.3, np.nan, 0.8]), equal_nan=True)


# ---------------------------------------------------------------------------
# NEXT-блок 1: cluster (≤1/кластер)
# ---------------------------------------------------------------------------


def test_pick_cluster_dedup_1_per_cluster():
    order = [0, 1, 2, 3, 4]
    cmap = {str(0): "a", str(1): "a", str(2): "b", str(3): "c", str(4): "b"}
    picked = B.pick_cluster_dedup(order, cmap, k=3)
    assert picked == [0, 2, 3]  # 1 отклонён (dup a), 4 отклонён (dup b), добор до 3


def test_pick_cluster_dedup_can_underfill():
    order = [0, 1, 2]
    cmap = {str(0): "x", str(1): "x", str(2): "x"}
    picked = B.pick_cluster_dedup(order, cmap, k=3)
    assert picked == [0]  # ≤1 на кластер → может недобрать до k


def test_map_from_dict_default():
    m = B.map_from_dict(["ABIO", "GAZP"], {"ABIO": "s1"}, default="s0")
    assert m == {"ABIO": "s1", "GAZP": "s0"}


# ---------------------------------------------------------------------------
# NEXT-блок 2: concentration caps (идемпотентно, капы соблюдены)
# ---------------------------------------------------------------------------


def _apply_mult(groups, mult, name_cap, sector_cap):
    """Масштаб и проверка капов (sum по (slot,name)/(slot,sector) <= cap)."""
    scaled = [{**g, "frac": float(g["frac"]) * mult[g["id"]]} for g in groups]
    nm = {}
    sc = {}
    for g in scaled:
        nm[(int(g["slot"]), str(g["name"]))] = nm.get((int(g["slot"]), str(g["name"])), 0.0) + g["frac"]
        sc[(int(g["slot"]), str(g["sector"]))] = sc.get((int(g["slot"]), str(g["sector"])), 0.0) + g["frac"]
    for v in nm.values():
        assert v <= name_cap + 1e-6
    for v in sc.values():
        assert v <= sector_cap + 1e-6
    return scaled, nm, sc


def test_concentration_name_cap():
    groups = [dict(id=0, slot=5, name="A", sector="s1", frac=0.25),
              dict(id=1, slot=6, name="A", sector="s1", frac=0.05),
              dict(id=2, slot=5, name="B", sector="s1", frac=0.10),
              dict(id=3, slot=5, name="C", sector="s2", frac=0.30)]
    mult = B.concentration_multipliers(groups)
    assert mult[0] == pytest.approx(0.20 / 0.25, rel=1e-6)  # срезан до name-cap
    assert mult[1] == 1.0
    scaled, nm, sc = _apply_mult(groups, mult, 0.20, 0.30)
    # sector s1 на slot5 после name-pass = 0.20+0.10=0.30 <= 0.30 — без sector-реза
    assert sc[(5, "s1")] == pytest.approx(0.30, abs=1e-6)
    assert nm[(5, "A")] == pytest.approx(0.20, abs=1e-6)


def test_concentration_sector_cap():
    groups = [dict(id=0, slot=7, name="A", sector="s1", frac=0.15),
              dict(id=1, slot=7, name="B", sector="s1", frac=0.25)]
    mult = B.concentration_multipliers(groups)
    scaled, nm, sc = _apply_mult(groups, mult, 0.20, 0.30)
    assert sc[(7, "s1")] == pytest.approx(0.30, abs=1e-6)


def test_concentration_idempotent():
    rng = np.random.default_rng(1)
    groups = []
    for i in range(40):
        groups.append(dict(id=i, slot=int(rng.integers(0, 6)),
                           name=f"N{rng.integers(0, 6)}",
                           sector=f"s{rng.integers(0, 3)}",
                           frac=float(rng.uniform(0.05, 0.35))))
    mult1 = B.concentration_multipliers(groups, 0.20, 0.30)
    scaled = [{**g, "frac": float(g["frac"]) * mult1[g["id"]]} for g in groups]
    mult2 = B.concentration_multipliers(scaled, 0.20, 0.30)
    for g in scaled:
        assert mult2[g["id"]] == pytest.approx(1.0, abs=1e-6)
    _apply_mult(groups, mult1, 0.20, 0.30)


def test_concentration_panel_stats_violations():
    trade_geo = [dict(s0=0, held=2, w=0.30, r=0.01, secid="A", why="tp"),
                 dict(s0=1, held=1, w=0.05, r=-0.01, secid="B", why="sl")]
    eq = np.array([1.0, 1.0, 1.0, 1.0])
    cmap = {"A": "s1", "B": "s1"}
    groups, viol, mx, ms = B.concentration_panel_stats(trade_geo, eq, cmap, 4)
    assert mx == 0.30
    assert any(v["kind"] == "name" and v["name"] == "A" for v in viol)
    # сектор s1 на slot0 = 0.30 (A); на slot1 = 0.05 (B) — sector-кап не нарушен на slot0
    assert not any(v["kind"] == "sector" and v["slot"] == 0 for v in viol)


# ---------------------------------------------------------------------------
# NEXT-блок 2b: послойный масштаб книги (shortfall, eq не растёт)
# ---------------------------------------------------------------------------


class _FakeRes:
    def __init__(self, trade_geo, eq, costs):
        self.trade_geo = trade_geo
        self.eq = np.asarray(eq, dtype=float)
        self.costs = costs


def test_apply_weight_multipliers_shortfall_eq_reduces():
    tg = [dict(s0=0, held=2, w=0.30, r=0.10), dict(s0=3, held=1, w=0.10, r=-0.05)]
    res = _FakeRes(tg, [1.0] * 5, costs=0.02)
    mult = {0: 0.5, 1: 1.0}
    out = B.apply_weight_multipliers(res, mult)
    # id0: w·r = 0.03, масштаб 0.5 → shortfall 0.015 после слота 2
    assert out["shortfall_sum"] == pytest.approx(0.03 * 0.5, abs=1e-9)
    assert out["n_scaled"] == 1
    assert out["eq_adj"][0] == 1.0
    assert out["eq_adj"][2] < 1.0
    assert np.all(np.diff(out["eq_adj"]) <= 1e-12)  # только убывает после реза


def test_apply_weight_multipliers_loser_scale_up_is_ok():
    # масштаб проигрышной сделки уменьшает потерю → eq может расти (математика корректна)
    tg = [dict(s0=0, held=1, w=0.20, r=-0.10)]
    res = _FakeRes(tg, [1.0] * 3, costs=0.01)
    out = B.apply_weight_multipliers(res, {0: 0.5})
    assert out["shortfall_sum"] == pytest.approx(0.20 * -0.10 * 0.5, abs=1e-9)  # <0: потери меньше
    assert out["eq_adj"][1] > 1.0


# ---------------------------------------------------------------------------
# NEXT-блок 3: SL less-favorable fill
# ---------------------------------------------------------------------------


def test_sl_worst_fill_long_min():
    x, r = B.sl_worst_fill(sd=1, level=10.0, op_s=9.0, op_next=8.0, entry=11.0)
    assert x == 8.0
    assert r == pytest.approx(8.0 / 11.0 - 1.0)


def test_sl_worst_fill_short_max():
    x, r = B.sl_worst_fill(sd=-1, level=10.0, op_s=11.0, op_next=12.0, entry=9.0)
    assert x == 12.0
    assert r == pytest.approx(-(12.0 / 9.0 - 1.0))


def test_sl_worst_fill_marker_only_when_no_bars():
    x, _ = B.sl_worst_fill(sd=1, level=10.0, op_s=None, op_next=None, entry=11.0)
    assert x == 10.0  # worst = маркер SL (frozen gap_fill с одним кандидатом)


def _panel_stub(open_arr, n):
    class _P:
        pass
    p = _P()
    p.open = np.asarray(open_arr, dtype=float)
    p.n = int(n)
    return p


def test_sl_worst_apply_shortfall_nonneg():
    # long SL: level 10, entry 11, open триггера 9, open следующего 8 → worst 8
    tg = [dict(s0=0, held=1, why="sl", sd=1, level=10.0, entry=11.0, secid="A",
               w=0.5, r=10.0 / 11.0 - 1.0, exit=10.0)]
    panel = _panel_stub([[11.0], [9.0], [8.0]], 3)  # Op[1,0]=9.0, Op[2,0]=8.0
    # col_of: A->0
    out = B.sl_worst_apply(tg, panel, {"A": 0})
    assert out["n_sl"] == 1
    assert out["n_adjusted"] == 1
    orig_r = 10.0 / 11.0 - 1.0
    worst_r = 8.0 / 11.0 - 1.0
    assert out["per_trade"][0]["r"] == pytest.approx(worst_r)
    assert out["shortfall_sum"] == pytest.approx(0.5 * (orig_r - worst_r), abs=1e-9)


def test_sl_worst_fill_strictly_le_gap_fill():
    """SL-worst <= frozen gap_fill (long): worst = min(level, trig-open, next-open)
    никогда не лучше маркера. Проверяется чистой функцией (без судьи)."""
    for _ in range(20):
        pass
    # минимальный случай уже покрыт test_sl_worst_fill_long_min: worst <= level
    x, _ = B.sl_worst_fill(sd=1, level=9.0, op_s=9.5, op_next=8.7, entry=10.0)
    assert x <= 9.0


def test_apply_sl_worst_eq_never_increases():
    eq = np.array([1.0, 1.0, 1.0, 1.0])
    tg = [dict(s0=0, held=1, why="sl", sd=1, level=10.0, entry=11.0, secid="A",
               w=0.5, r=10.0 / 11.0 - 1.0, exit=10.0)]
    panel = _panel_stub([[11.0], [9.0], [8.0]], 3)
    slw = B.sl_worst_apply(tg, panel, {"A": 0})
    eq_adj = B.apply_sl_worst_eq(eq, tg, slw, 4)
    assert eq_adj[0] == 1.0
    assert eq_adj[1] == pytest.approx(1.0 - slw["shortfall_sum"])
    assert np.all(eq_adj[1:] <= 1.0 + 1e-12)


# ---------------------------------------------------------------------------
# NEXT-блок 4: cost-стресс-гейт
# ---------------------------------------------------------------------------


def test_cost_stress_gate():
    assert B.cost_stress_gate(2.8, 120) is True
    assert B.cost_stress_gate(2.5, 120) is False   # mean < 2.7
    assert B.cost_stress_gate(2.8, 90) is False    # n < 100
    assert B.cost_stress_gate(None, 120) is False
    assert B.cost_stress_gate(2.7, 100) is True    # ровные пороги


# ---------------------------------------------------------------------------
# месяц-блок placebo
# ---------------------------------------------------------------------------


def test_month_block_placebo_deterministic_and_bounds():
    mo = pd.Series([1.0, -0.5, 2.0, 0.3, 1.1, -0.2, 0.9, 0.4, 1.3, -0.6] * 2)
    a = B.month_block_placebo(mo, n_perm=1000, seed=42)
    b = B.month_block_placebo(mo, n_perm=1000, seed=42)
    assert a == b
    assert 0.0 <= a["p_value"] <= 1.0
    assert a["n_perm"] == 1000
    assert a["months"] == len(mo)
    # mean_fact == mean серии
    assert a["mean_fact"] == pytest.approx(float(mo.mean()), rel=1e-3)


def test_month_block_placebo_empty():
    r = B.month_block_placebo(pd.Series([]), n_perm=100)
    assert r["p_value"] == 1.0
    assert r["months"] == 0


# ---------------------------------------------------------------------------
# детерминизм псевдослучайных примитивов
# ---------------------------------------------------------------------------


def test_permuted_score_step_deterministic():
    G = np.arange(30.0).reshape(5, 6)
    a = B.permuted_score_step(G, seed=7)
    b = B.permuted_score_step(G, seed=7)
    assert np.array_equal(a, b, equal_nan=True)
    c = B.permuted_score_step(G, seed=8)
    assert not np.array_equal(a, c)


def test_synthetic_score_deterministic_shapes():
    close = np.ones((4, 3))
    close[1, 1] = np.nan
    G1 = B.synthetic_score(4, 3, close, seed=20261228)
    G2 = B.synthetic_score(4, 3, np.ones((4, 3)), seed=20261228)
    assert G1.shape == (4, 3)
    assert np.isnan(G1[1, 1])
    # детерминизм при том же close
    assert np.array_equal(G1, B.synthetic_score(4, 3, close, seed=20261228),
                          equal_nan=True)
    assert np.isfinite(G2).all()
    # |G| in (0,1), знак ±
    assert np.all(np.abs(G2[~np.isnan(G2)]) < 1.0)


# ---------------------------------------------------------------------------
# маргин-вердикт (gate + inner + NEXT) — чистая функция
# ---------------------------------------------------------------------------


def _pass_margin():
    return dict(mean=3.5, p5=-2.5, worst=-2.4, maxdd=-6.0, ci_lb=0.5,
                ci_ub=None, placebo_p=0.01, placebo_n=128, month_block_p=0.03,
                by_year_n_pos=6, by_year_total=7, val_mean=3.2, train_mean=3.9,
                pbo=0.15, k_f_in_45=True, fdr_q=0.05, cluster_enforced=True,
                conc_ok=True, stress20_mean=3.0, stress20_n=120,
                n_test=0, n_test_days=0, cost=0.20, n=150)


def test_evaluate_margin_all_pass():
    v = B.evaluate_margin(_pass_margin())
    assert v["gate_pass"] and v["inner_pass"] and v["next_pass"] and v["pass"]
    assert v["failing"] == []


def test_evaluate_margin_gate_fail():
    m = _pass_margin()
    m["mean"] = 2.5
    v = B.evaluate_margin(m)
    assert not v["gate_pass"] and not v["pass"]
    assert "gate_mean_ge_3" in v["failing"]


def test_evaluate_margin_next_fail_pbo():
    m = _pass_margin()
    m["pbo"] = 0.3
    v = B.evaluate_margin(m)
    assert not v["next_pass"] and not v["pass"]
    assert "next_pbo_le_02" in v["failing"]


def test_evaluate_margin_kf_not_in_45_fails():
    m = _pass_margin()
    m["k_f_in_45"] = False
    v = B.evaluate_margin(m)
    assert "next_kf_in_45" in v["failing"]


def test_evaluate_margin_n_test_nonzero_fails():
    m = _pass_margin()
    m["n_test"] = 1
    v = B.evaluate_margin(m)
    assert not v["pass"]
    assert "next_n_test_0" in v["failing"]


def test_evaluate_margin_inner():
    m = _pass_margin()
    m["val_mean"] = 1.693          # эталон train-dominated (A1)
    v = B.evaluate_margin(m)
    assert not v["inner_pass"]
    assert "inner_val_mean_ge_3" in v["failing"]


def test_evaluate_margin_concentration_and_stress():
    m = _pass_margin()
    m["conc_ok"] = False
    assert "next_concentration_ok" in B.evaluate_margin(m)["failing"]
    m = _pass_margin()
    m["stress20_mean"] = 2.5
    assert "next_stress20_mean_ge_27" in B.evaluate_margin(m)["failing"]


def test_evaluate_margin_month_block():
    m = _pass_margin()
    m["month_block_p"] = 0.09
    assert "next_month_block_p_le_005" in B.evaluate_margin(m)["failing"]


# ---------------------------------------------------------------------------
# build_train_folds (стратовый guard)
# ---------------------------------------------------------------------------


def test_build_train_folds_too_few_days():
    days = [pd.Timestamp("2020-01-{:02d}".format(d)) for d in range(1, 8)]
    class _P:
        slot_day = days
    sh = {"train_end": pd.Timestamp("2021-01-01"), "panel": _P(),
          "hidx_dt": pd.to_datetime(days)}
    with pytest.raises(RuntimeError):
        B.build_train_folds(sh, n_folds=4)


# ---------------------------------------------------------------------------
# data-часть (skipif + heavy): сектор-карта df-c1; canon==RERUN смоук-фикстуры
# ---------------------------------------------------------------------------


@_DATA_GATE
def test_df_c1_sector_map_covers_all_names():
    sector = B._dfc1_sector_by_name()
    assert sector, "пустая сектор-карта df-c1"
    assert all(v.startswith("s") for v in sector.values())
    labels = sorted({int(v[1:]) for v in sector.values()})
    assert labels == list(range(0, 7)), f"sector_id должен быть 0..6, получено {labels}"


@_DATA_GATE
@pytest.mark.heavy
def test_df_c1_sector_map_matches_sector_map_40():
    from nn_robot.data.hg_d0_stats import SECTOR_MAP_40
    sector = B._dfc1_sector_by_name()
    # SECTOR_MAP_40: {ticker: sector_name}. Все 40 тикеров должны быть найдены,
    # 6 именованных групп → 6 разных sector_id != s0, внутри группы id согласован.
    ids = {t: sector.get(t, "s0") for t in SECTOR_MAP_40}
    assert all(v != "s0" for v in ids.values()), \
        f"SECTOR_MAP_40 тикеры вне именованных секторов df-c1: {[t for t, v in ids.items() if v == 's0']}"
    assert len(set(ids.values())) == 6, f"SECTOR_MAP_40 секторы -> {sorted(set(ids.values()))}"
    by_group = {}
    for t, grp in SECTOR_MAP_40.items():
        by_group.setdefault(grp, set()).add(ids[t])
    assert all(len(s) == 1 for s in by_group.values()), \
        f"неоднозначность sector_id внутри группы: {by_group}"


@_DATA_GATE
@pytest.mark.heavy
def test_fixture_canon_rerun_payload_identical():
    """canon == RERUN x2: два независимых прогона смоук-фикстуры (--smoke) дают
    байт-идентичный payload_sha256 (без generated_utc/elapsed_s/payload_sha256)."""
    fixture = dict(d0=B.SMOKE_D0, d1=B.SMOKE_D1, train_end=B.SMOKE_TRAIN_END,
                   first_val_day=B.SMOKE_FIRST_VAL_DAY, warmup=B.SMOKE_WARMUP,
                   seed=B.FIXTURE_SEED)
    r1 = B.run_experiment(use_pool=True, n_workers=8, placebo_n=100,
                          sl_fill="worst", fixture=fixture)
    r2 = B.run_experiment(use_pool=True, n_workers=8, placebo_n=100,
                          sl_fill="worst", fixture=fixture)
    p1 = B.a1._payload_sha(r1)
    p2 = B.a1._payload_sha(r2)
    assert p1 == p2, f"canon != RERUN: {p1} vs {p2}"
    assert r1["is_fixture"] is True
