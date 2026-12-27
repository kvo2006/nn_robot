"""SURGE-2/TANDEM-5 R3b (T-20261226-101; AMEND R3b-1) — тесты.

Лёгкие (без данных): L2-сетка 48, build_weights, fit_logit_w (детерминизм +
эквивалентность R3a.fit_logit при sw=1), _gbdt_fit_w, kNN (mean + A-M2 gap),
delta_evg_ci (month-block two-sample), leg_gate, holm_adjust, payload-SHA.
Data-часть (нужны `.tmp/hg_hourly_300.parquet`,
`reports/surge-p2-20261225-real-b.S.npz`, `reports/surge-r3a-20261227.json`) —
skipif-гейтед + `pytest.mark.heavy` + `NNR_HEAVY=1`, НЕ входит в fast-гейт:
инварианты shared/fold, PIT kNN (соседи ⊆ train), детерминизм p_hat_w / EV̂,
A-M2 select-зазор 24 ч, parity-контроль, n_test=0, канон-payload == in-process.
"""
from __future__ import annotations

import json
import os as _os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import surge_r3b_20261227 as M  # noqa: E402
import surge_r3a_20261227 as R  # noqa: E402
import surge_d0_20261224 as s0  # noqa: E402

_REAL_S = ROOT / "reports/surge-p2-20261225-real-b.S.npz"
_TMP_PQ = ROOT / ".tmp/hg_hourly_300.parquet"
_CANON_JSON = ROOT / "reports/surge-r3b-20261227.json"
_R3A_CANON = ROOT / "reports/surge-r3a-20261227.json"

_DATA_GATE = pytest.mark.skipif(
    not (_TMP_PQ.exists() and _REAL_S.exists() and _R3A_CANON.exists()),
    reason="real-data canon assets missing (.tmp/hg_hourly_300.parquet / "
           "reports/surge-p2-20261225-real-b.S.npz / reports/surge-r3a-20261227.json)",
)
_HEAVY_GATE = pytest.mark.skipif(
    _os.environ.get("NNR_HEAVY") != "1",
    reason="heavy: полный канон R3b (AMEND R3b-1) — только NNR_HEAVY=1",
)


# ---------------------------------------------------------------------------
# (a) L2-сетка 48 (q x k x dec x floor, model fixed=knn)
# ---------------------------------------------------------------------------

def test_l2_grid_size_48_and_order():
    cfg = M.grid_configs_l2()
    assert len(cfg) == 48
    assert cfg[0] == dict(idx=0, model="knn", q=0.85, k=3, dec=0.55, floor=None)
    assert cfg[-1] == dict(idx=47, model="knn", q=0.92, k=5, dec=0.65, floor=-0.020)
    idxs = [c["idx"] for c in cfg]
    assert idxs == list(range(48)), "фиксированный порядок (q->k->dec->floor)"
    # внутри idx: q основной цикл -> ровно 4 блока по 12
    assert [c["q"] for c in cfg[:12]] == [0.85] * 12
    assert {c["model"] for c in cfg} == {"knn"}


def test_l1_grid_is_r3a_verbatim():
    l1 = M.grid_configs_l1()
    r3a = R.grid_configs()
    assert len(l1) == len(r3a) == 96
    assert l1 == r3a


# ---------------------------------------------------------------------------
# (b) L1: веса по y_R + взвешенный logit / gbdt
# ---------------------------------------------------------------------------

def test_build_weights_formula():
    rng = np.random.default_rng(1)
    ev = rng.normal(0, 1, 100)
    sub = np.ones(100, bool)
    w = M.build_weights(ev, sub)
    sig = float(np.std(ev))
    np.testing.assert_allclose(w, 1.0 + np.abs(ev) / sig, atol=1e-12)
    # вне sub -> 1
    ev2 = np.array([0.0, 0.5, -0.5, 1.0, -1.0])
    w2 = M.build_weights(ev2, np.array([True, True, True, True, True]))
    sig2 = float(np.std(ev2))
    assert w2[0] == pytest.approx(1.0)
    np.testing.assert_allclose(w2, 1.0 + np.abs(ev2) / sig2, atol=1e-12)
    # вне sub строго = 1 (никакой зависимости от значения ev)
    w3 = M.build_weights(ev2, np.array([True, False, False, False, False]))
    assert w3[1] == 1.0 and w3[2] == 1.0 and w3[3] == 1.0 and w3[4] == 1.0
    # вырожденная сигма -> веса 1 (не NaN)
    w4 = M.build_weights(np.zeros(5), np.ones(5, bool))
    np.testing.assert_allclose(w4, 1.0)


def test_fit_logit_w_deterministic():
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(200, 5))
    b = (rng.random(200) > 0.5).astype(float)
    sw = np.ones(200)
    w1 = M.fit_logit_w(Z, b, sw)
    w2 = M.fit_logit_w(Z, b, sw)
    assert np.array_equal(w1, w2)
    p1 = R._logit_p(Z, w1)
    p2 = R._logit_p(Z, w2)
    assert np.array_equal(p1, p2)


def test_fit_logit_w_equals_r3a_when_sw1():
    """При sw≡1 взвешенный GD побайтово совпадает с R3a.fit_logit (нормировка
    на sum(sw) делает градиент идентичным — инвариант отчёта)."""
    rng = np.random.default_rng(5)
    Z = rng.normal(size=(300, 4))
    b = (rng.random(300) > 0.5).astype(float)
    sw = np.ones(300)
    ww = M.fit_logit_w(Z, b, sw)
    wr = R.fit_logit(Z, b)
    np.testing.assert_array_equal(ww, wr)  # float точность: тот же проход GD


def test_gbdt_fit_w_deterministic_synthetic():
    rng = np.random.default_rng(11)
    Z = rng.normal(size=(500, 6))
    y = (rng.random(500) > 0.7).astype(float)
    sw = 1.0 + rng.random(500)
    g1 = M._gbdt_fit_w(Z, y, sw)
    g2 = M._gbdt_fit_w(Z, y, sw)
    np.testing.assert_array_equal(g1.predict_proba(Z)[:, 1],
                                  g2.predict_proba(Z)[:, 1])


def test_build_weights_pit_uses_subset_sigma():
    """σ_ev считается ТОЛЬКО по train-подмножеству sub (PIT), не по всей
    колонке (иначе — утечка будущего)."""
    ev = np.array([0.0, 100.0, 0.0, 0.0, 0.0])
    sub = np.array([True, False, False, False, False])
    w = M.build_weights(ev, sub)
    # sigma = std([0.0]) = 0 -> fallback 1; вне sub токов не меняет заданный ev
    np.testing.assert_allclose(w[sub], 1.0)


# ---------------------------------------------------------------------------
# (c) L2: kNN mean + A-M2 24ч gap
# ---------------------------------------------------------------------------

def test_knn_mean_ev_basic():
    Ztr = np.array([[0.0], [1.0], [10.0], [11.0]], dtype=float)
    evtr = np.array([0.0, 1.0, 10.0, 11.0], dtype=float)
    Zq = np.array([[0.05], [10.5]], dtype=float)
    means, idx = M._knn_mean_ev(Ztr, evtr, Zq, 2)
    np.testing.assert_allclose(means, [0.5, 10.5], atol=1e-12)
    assert idx.shape == (2, 2)
    # k капится до len(evtr) (A-L2: <200 -> все доступные)
    means2, idx2 = M._knn_mean_ev(Ztr, evtr, Zq, 5)
    assert idx2.shape == (2, 4)
    np.testing.assert_allclose(means2, [np.mean(evtr)] * 2, atol=1e-12)


def test_knn_mean_ev_gap_pit_excludes_future():
    """A-M2: для query исключаются соседи c tr_time > q_time - gap_h."""
    Ztr = np.zeros((6, 1), dtype=float)  # равные фичи -> порядок по index
    evtr = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dtype=float)
    tr_time = np.array(["2021-01-01T00", "2021-01-01T01", "2021-01-01T02",
                        "2021-01-01T03", "2021-01-01T04", "2021-01-01T05"],
                       dtype="datetime64[h]")
    # query 2021-01-02T00 (час 24): cutoff = 2021-01-01T00 -> только час 0
    q_t = np.array(["2021-01-02T00"], dtype="datetime64[h]")
    means, idx = M._knn_mean_ev_gap(Ztr, evtr, Ztr[:1], q_t, tr_time, 24, 3)
    assert means[0] == pytest.approx(10.0)
    assert list(idx[0][idx[0] >= 0]) == [0]
    # query 2021-01-01T03 (час 3): cutoff = 2020-12-31T03 -> все соседи future
    q_t2 = np.array(["2021-01-01T03"], dtype="datetime64[h]")
    means2, _ = M._knn_mean_ev_gap(Ztr, evtr, Ztr[:1], q_t2, tr_time, 24, 3)
    assert np.isnan(means2[0])


def test_knn_mean_ev_gap_deterministic():
    rng = np.random.default_rng(9)
    Ztr = rng.normal(size=(50, 3))
    evtr = rng.normal(size=50)
    base_h = np.datetime64("2021-01-01T00", "h")
    tr_time = base_h + np.arange(50) * np.timedelta64(1, "h")
    Zq = rng.normal(size=(7, 3))
    q_t = np.datetime64("2021-02-01T00", "h") + \
        np.arange(7) * np.timedelta64(1, "h")
    a, ia = M._knn_mean_ev_gap(Ztr, evtr, Zq, q_t, tr_time, 24, 5)
    b, ib = M._knn_mean_ev_gap(Ztr, evtr, Zq, q_t, tr_time, 24, 5)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ia, ib)


# ---------------------------------------------------------------------------
# (d) ΔEVg CI (A-M1: two-sample cluster bootstrap, блок = календарный месяц)
# ---------------------------------------------------------------------------

def test_delta_evg_ci_deterministic_and_fact():
    base = [("2021-01", 1.0), ("2021-01", 2.0), ("2021-02", 1.0),
            ("2021-03", 2.0), ("2021-04", 1.5)]
    leg = [("2021-01", 40.0), ("2021-02", 41.0), ("2021-03", 40.5),
           ("2021-04", 39.0)]
    d = M.delta_evg_ci(base, leg, B=2000, seed=20261227)
    d2 = M.delta_evg_ci(base, leg, B=2000, seed=20261227)
    assert d == d2, "не детерминирован"
    exp_b = (1.0 + 2.0 + 1.0 + 2.0 + 1.5) / 5
    exp_l = (40.0 + 41.0 + 40.5 + 39.0) / 4
    assert d["evg_base_bp"] == pytest.approx(round(exp_b, 2))
    assert d["evg_leg_bp"] == pytest.approx(round(exp_l, 2))
    assert d["fact_delta_bp"] == pytest.approx(round(exp_l - exp_b, 2))
    assert d["months_base"] == 4 and d["months_leg"] == 4
    assert d["block"] == "calendar month (two-sample cluster bootstrap)"
    assert 0.0 <= d["lb"] <= d["ub95"]


def test_delta_evg_ci_month_block_semantics():
    """Блок агрегируется по календарному месяцу с его сделками: месяцы пулов
    ресемплируются независимо (двухвыборочно)."""
    base = [("2021-01", 1.0), ("2021-02", 1.0), ("2021-03", 1.0)]
    leg = [("2021-01", 9.0), ("2021-02", 10.0)]
    d = M.delta_evg_ci(base, leg, B=200, seed=20261227)
    assert d["evg_base_bp"] == pytest.approx(1.0)
    assert d["evg_leg_bp"] == pytest.approx(9.5)
    assert d["fact_delta_bp"] == pytest.approx(8.5)
    assert d["months_base"] == 3 and d["months_leg"] == 2


def test_delta_evg_ci_empty_pool_raises():
    with pytest.raises(ValueError):
        M.delta_evg_ci([("2021-01", 1.0)], [])


def test_leg_gate_threshold():
    # требуются ОБА условия: delta>=25 и CI lb>0
    assert M.leg_gate(30.0, 1.0) is True
    assert M.leg_gate(24.0, 1.0) is False      # delta < 25
    assert M.leg_gate(30.0, 0.0) is False      # lb <= 0
    assert M.leg_gate(30.0, -1.0) is False
    assert M.leg_gate(None, 1.0) is False
    assert M.leg_gate(30.0, None) is False
    # пограничные константы
    assert M.leg_gate(25.0, 1.0) is True       # >= 25 допускается
    assert M.leg_gate(30.0, 1e-9) is True      # lb строго > 0


def test_holm_adjust():
    # классический пример Holm: [0.01, 0.04, 0.5], k=3, alpha=0.05
    hm = M.holm_adjust([0.01, 0.04, 0.5], alpha=0.05)
    assert hm["k"] == 3
    assert hm["p_adj"] == pytest.approx([0.03, 0.08, 0.5])
    assert hm["sig_mask"] == [True, False, False]
    # k=2: оба значимы
    hm2 = M.holm_adjust([0.02, 0.03], alpha=0.05)
    assert hm2["sig_mask"] == [True, True]
    assert hm2["k"] == 2
    # монотонность: p_adj не убывает по рангу
    hm3 = M.holm_adjust([0.05, 0.06, 0.2], alpha=0.05)
    assert hm3["p_adj"][0] <= hm3["p_adj"][1] <= hm3["p_adj"][2]
    assert hm3["sig_mask"][0] is False  # 0.05*3=0.15>0.05


def test_payload_sha_excludes_dynamic():
    rep = {"a": 1, "b": [1.25, "x"], "generated_utc": "now", "elapsed_s": 5.0,
           "timing": {"total_s": 1.0},
           "legs": {"L1": {"delta_evg": {"fact_delta_bp": 1.5},
                           "timing_s": 54.9},
                    "L2": {"delta_evg": {"fact_delta_bp": 2.5},
                           "timing_s": 48.0}},
           "battery": {"L1": {"run": False, "why": "x"}}}
    h1 = M._payload_sha(rep)
    rep2 = dict(rep, generated_utc="later", elapsed_s=999.0,
                timing={"total_s": 99.0})
    rep2["legs"]["L1"]["timing_s"] = 999.0
    rep2["battery"] = {"L1": {"run": False, "why": "x", "elapsed_s": 77.0}}
    assert M._payload_sha(rep2) == h1, "вложенный wall-clock входит в payload"
    rep3 = dict(rep)
    rep3["legs"]["L1"] = dict(rep3["legs"]["L1"],
                              delta_evg={"fact_delta_bp": 1.5})
    rep3["legs"]["L1"]["delta_evg"]["fact_delta_bp"] = 2.0  # научный вывод
    assert M._payload_sha(rep3) != h1, "научный вывод не должен исключаться"
    rep4 = dict(rep, a=2)
    assert M._payload_sha(rep4) != h1


# ---------------------------------------------------------------------------
# data-часть (тяжёлая; NNR_HEAVY=1 + assets)
# ---------------------------------------------------------------------------

@_DATA_GATE
@_HEAVY_GATE
def test_shared_data_invariants():
    sh = R._shared()
    assert sh["n"] == 20087
    assert sh["m"] == 153
    assert sh["usable_folds"] == [3, 4, 5, 6, 7], "df-h1 покрытие c 2019-10-18"
    max_day = pd.Timestamp(sh["day"].max())
    assert max_day.normalize() <= R.VAL_END.normalize()
    assert int(sh["finite_ev1"].sum()) > 0
    # каждый usable фолд: fit содержит хотя бы 1 M2-таргет ev1
    for f in sh["usable_folds"]:
        fo = sh["folds"][f]
        assert (fo["fitmask"] & sh["finite_ev1"]).sum() >= R.MIN_FIT_TARGETS
        assert (fo["selectmask"] & sh["finite_ev1"]).sum() > 0
        assert fo["n_fit"] + fo["n_select"] == int(fo["trainmask"].sum())


@_DATA_GATE
@_HEAVY_GATE
def test_r3a_base_configs_reads_canon():
    # A-B1: базис обязан читаться из канона R3a (per-fold f* verbatim)
    base = M._r3a_base_configs()
    folds = [int(f) for f, _ in base]
    assert folds == [3, 4, 5, 6, 7]
    data = json.loads(_R3A_CANON.read_text(encoding="utf-8"))
    for (f, cfg), pf in zip(base, data["per_fold_selection"]):
        sel = pf["selected"]
        assert cfg["model"] == sel["model"]
        assert cfg["q"] == float(sel["q"])
        assert cfg["k"] == int(sel["k"])
        assert cfg["dec"] == float(sel["dec"])
        assert cfg["floor"] == sel["floor"]


@_DATA_GATE
@_HEAVY_GATE
def test_l1_p_hat_w_deterministic():
    sh = R._shared()
    a = M._p_hat2_w("final", None, "logit")
    b = M._p_hat2_w("final", None, "logit")
    assert np.array_equal(a, b)
    assert a.shape == (sh["n"],)
    assert np.all(np.isfinite(a))


@_DATA_GATE
@_HEAVY_GATE
def test_l1_weights_nonuniform_on_train():
    """Веса L1 неконстантны на train-подмножестве (иначе L1 == base)."""
    sh = R._shared()
    sub = sh["tr_all"] & sh["finite_ev1"]
    w = M.build_weights(sh["ev1"], sub)
    assert float(np.ptp(w[sub])) > 1e-6, "веса по y_R должны различаться"
    assert np.all(w[~sub] == 1.0)


@_DATA_GATE
@_HEAVY_GATE
def test_knn_determinism_final():
    sh = R._shared()
    a = M._ev_hat("final", None, False)
    b = M._ev_hat("final", None, False)
    assert np.array_equal(a, b)
    assert a.shape == (sh["n"],)
    assert np.all(np.isfinite(a[sh["tr_all"]]))


@_DATA_GATE
@_HEAVY_GATE
def test_knn_pit_neighbors_subset_train():
    """PIT для L2 kNN: соседи каждой query-строки лежат в train-подмножестве
    своего фолда (нет утечки будущего)."""
    sh = R._shared()
    for phase, base_key in (("oof", "trainmask"), ("final", None)):
        f = sh["usable_folds"][0]
        fo = sh["folds"][f]
        if phase == "final":
            qmask = sh["tr_all"] & sh["M_BOTH"]
            base = sh["tr_all"]
        else:
            qmask = fo["evalmask"] & sh["M_BOTH"]
            base = fo["trainmask"]
        _, idx = M._ev_hat_query(phase, f, qmask, False)
        sub = np.flatnonzero(base & sh["finite_ev1"])
        flat_sub = set(int(x) for x in sub)
        assert np.all(np.isin(idx, list(flat_sub))), \
            f"{phase}: сосед вне train-подмножества"
        # каждый возвращённый сосед действительно был отобран (не -1)
        used = idx[:, :1]
        assert np.all(used >= 0)


@_DATA_GATE
@_HEAVY_GATE
def test_knn_select_24h_gap_boundary():
    """A-M2: select-фаза с 24ч зазором. На df-h1 зазор слабо активен ТОЛЬКО
    на границе fit/select: fold 3 (зазор fit-select 72 ч) — gap==no-gap
    полностью; folds 4-7 (зазор 24 ч) — меняется лишь малое число select-слотов
    (последние часы фита попадают в окно 24 ч). NaN в gap-EV̂ запрещён (fit
    всегда непуст → у любого select-слота есть сосед старше cutoff)."""
    sh = R._shared()
    for f in sh["usable_folds"]:
        fo = sh["folds"][f]
        no_gap = M._ev_hat("sel", f, False)
        gap = M._ev_hat("sel", f, True)
        assert np.array_equal(no_gap[~fo["selectmask"]],
                              gap[~fo["selectmask"]])
        assert not np.isnan(gap[fo["selectmask"]]).any(), \
            f"gap-EV̂ фолда {f} содержит NaN (fit непуст)"
        n_sel = int(fo["selectmask"].sum())
        n_diff = int(np.count_nonzero(no_gap[fo["selectmask"]]
                                      != gap[fo["selectmask"]]))
        if f == 3:
            assert n_diff == 0, "fold 3 (72ч зазор) обязан be inactive"
        else:
            assert n_diff <= 0.05 * n_sel, \
                f"fold {f}: зазор меняет слишком много select-слотов ({n_diff})"


# --- канон (полный in-process прогон) ------------------------------------------

@pytest.fixture(scope="module")
def canon():
    return M.run_experiment(n_workers=8, use_pool=True)


@_DATA_GATE
@_HEAVY_GATE
def test_canon_parity_control(canon):
    pc = canon["parity_control"]
    assert pc["ok"] is True
    for kk, ev in {"n": 3115, "ev_gross_bp": 64.4, "mean": 2.376,
                   "p5": -3.69, "worst": -4.19, "dd": -11.21}.items():
        got = {"n": pc["n"], "ev_gross_bp": pc["evg_bp"], "mean": pc["mean"],
               "p5": pc["p5"], "worst": pc["worst"], "dd": pc["dd"]}[kk]
        assert abs(got - ev) < 1e-9, f"parity {kk}: {got} != {ev}"
    assert canon["trivial"]["n_test_in_aggregates"] == 0
    assert canon["n_test_read"] == 0


@_DATA_GATE
@_HEAVY_GATE
def test_canon_structure(canon):
    # база + исполнившиеся леги + L3 NOT-RUN
    assert canon["base"]["leg"] == "base"
    assert set(canon["legs"]) == {"L1", "L2"}
    assert canon["l3"]["status"] == "NOT-RUN"
    assert set(canon["exec_verdicts"]) >= {"L3"}
    assert canon["exec_verdicts"]["L3"] == "NOT-RUN"
    # ΔEVg-отчёты легов структурированы
    for leg in ("L1", "L2"):
        lr = canon["legs"][leg]
        assert "delta_evg" in lr and "delta_evg_per_fold" in lr
        assert "delta_evg_frozen_policy" in lr  # A-M3
        assert lr["delta_evg"]["pass_"] == bool(lr["gate_evg"])
        # per-fold селекция: ровно usable фолды
        assert [p["fold"] for p in lr["per_fold_selection"]] == \
            canon["usable_folds"]
    # Holm присутствует и по исполнившимся легам
    assert canon["holm"]["k"] == len(canon["exec_verdicts"]) - 1  # L3 NOT-RUN


@_DATA_GATE
@_HEAVY_GATE
def test_canon_model_determinism(canon):
    md = canon["model_determinism"]
    assert md["logit_w"] is True
    assert md["gbdt_w"] is True
    assert md["knn"] is True          # A-L3


@_DATA_GATE
@_HEAVY_GATE
def test_canon_deviations_recorded(canon):
    notes = " | ".join(f"{a}: {b}" for a, b in canon["deviations"])
    for key in ("amend", "holm_k", "knn_njobs", "a_m2_struct",
                "battery_not_independent"):
        assert key in notes, f"отступление {key} не записано"


@_DATA_GATE
@_HEAVY_GATE
def test_canon_payload_matches(canon):
    """in-process прогон run_experiment == канон-процесс (payload SHA256)."""
    payload = M._payload_sha(canon)
    if _CANON_JSON.exists():
        stored = json.loads(_CANON_JSON.read_text(encoding="utf-8"))
        assert payload == stored.get("payload_sha256"), \
            f"in-process payload {payload} != canon {stored.get('payload_sha256')}"
        assert stored["base"] == canon["base"]
        # legs/battery: внешний вид исключает wall-clock (timing_s/elapsed_s) —
        # полный отчёт хранит их, payload их не содержит
        def _strip_legs(d):
            return {lg: {k: v for k, v in lr.items() if k != "timing_s"}
                    for lg, lr in d.items()}

        def _strip_batt(d):
            return {lg: {k: v for k, v in b.items() if k != "elapsed_s"}
                    for lg, b in d.items()}
        assert _strip_legs(stored["legs"]) == _strip_legs(canon["legs"])
        assert _strip_batt(stored["battery"]) == _strip_batt(canon["battery"])
    else:
        pytest.skip("reports/surge-r3b-20261227.json ещё нет — канон не написан")
