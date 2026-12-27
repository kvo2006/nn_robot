"""SURGE-2 R3a (T-20261226-100; AMEND R3a-1) — тесты.

Лёгкие (без данных): сетка 96 / PBO-64, правило выбора, CSCV/PBO, пул-метрики,
screen EVg, детерминизм logit, causal rolling-фичи, payload-SHA.
Data-часть (нужны `.tmp/hg_hourly_300.parquet`, `reports/surge-p2-...-real-b.S.npz`,
`reports/surge-r3a-20261227.json`) — skipif-гейтед + `pytest.mark.heavy` +
`NNR_HEAVY=1`, НЕ входит в fast-гейт (`scripts/test_fast.ps1` — явный список):
инварианты фолдов/split fit-select, порог q, детерминизм p_hat,
канон-payload == in-process прогон.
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

import surge_r3a_20261227 as R  # noqa: E402
import surge_d0_20261224 as s0  # noqa: E402

_REAL_S = ROOT / "reports/surge-p2-20261225-real-b.S.npz"
_TMP_PQ = ROOT / ".tmp/hg_hourly_300.parquet"
_CANON_JSON = ROOT / "reports/surge-r3a-20261227.json"

_DATA_GATE = pytest.mark.skipif(
    not (_TMP_PQ.exists() and _REAL_S.exists()),
    reason="real-data canon assets missing "
           "(.tmp/hg_hourly_300.parquet / reports/surge-p2-20261225-real-b.S.npz)",
)
_HEAVY_GATE = pytest.mark.skipif(
    _os.environ.get("NNR_HEAVY") != "1",
    reason="heavy: полный канон R3a (AMEND R3a-1) — только NNR_HEAVY=1",
)


# ---------------------------------------------------------------------------
# (a) сетка 96 + PBO-64 + cfg_str
# ---------------------------------------------------------------------------

def test_grid_size_96_and_order():
    cfg = R.grid_configs()
    assert len(cfg) == 96
    assert cfg[0] == dict(idx=0, model="logit", q=0.85, k=3, dec=0.55, floor=None)
    assert cfg[-1] == dict(idx=95, model="gbdt", q=0.92, k=5, dec=0.65, floor=-0.020)
    idxs = [c["idx"] for c in cfg]
    assert idxs == list(range(96)), "фиксированный порядок перечисления"


def test_pbo_grid_64_composition():
    p64 = R.pbo64_configs()
    assert len(p64) == 64
    f02 = [c for c in p64 if c["floor"] == -0.020]
    rest = [c for c in p64 if c["floor"] is None]
    assert len(f02) == 48
    assert len(rest) == 16
    assert all(c["dec"] == 0.65 and c["k"] in (3, 4) for c in rest)
    assert [c["idx"] for c in f02] == sorted(c["idx"] for c in f02)
    assert [c["idx"] for c in rest] == sorted(c["idx"] for c in rest)


def test_cfg_str_roundtrip():
    for c in R.grid_configs()[:8]:
        s = R.cfg_str(c)
        assert "None" in s or "floor-0.02" in s


# ---------------------------------------------------------------------------
# (b) правило выбора (select-окно: max mean, worst>=-2.5, cost<=0.27)
# ---------------------------------------------------------------------------

def test_select_rule_max_mean_in_threshold():
    scored = [
        dict(idx=5, select_mean=1.5, select_worst=-3.0, select_cost=0.30),
        dict(idx=2, select_mean=1.8, select_worst=-2.4, select_cost=0.26),
        dict(idx=7, select_mean=1.9, select_worst=-2.0, select_cost=0.25),
    ]
    best, fail = R.select_by_rule(scored)
    assert fail is False
    assert best["idx"] == 7


def test_select_rule_worst_and_cost_gates():
    # верхний mean нарушает worst -> не выбран
    scored = [
        dict(idx=0, select_mean=3.0, select_worst=-3.0, select_cost=0.20),
        dict(idx=1, select_mean=1.0, select_worst=-1.0, select_cost=0.10),
    ]
    best, _ = R.select_by_rule(scored)
    assert best["idx"] == 1
    # верхний mean нарушает cost -> не выбран
    scored = [
        dict(idx=0, select_mean=3.0, select_worst=-1.0, select_cost=0.40),
        dict(idx=1, select_mean=1.0, select_worst=-1.0, select_cost=0.10),
    ]
    best, _ = R.select_by_rule(scored)
    assert best["idx"] == 1


def test_select_rule_fold_fail_fallback():
    # пустое допустимое -> fold_fail + max-mean из доступных
    scored = [dict(idx=1, select_mean=None, select_worst=None, select_cost=None),
              dict(idx=0, select_mean=0.7, select_worst=-5.0, select_cost=0.4)]
    best, fail = R.select_by_rule(scored)
    assert fail is True
    assert best["idx"] == 0


def test_select_rule_tiebreak_first_idx():
    scored = [dict(idx=9, select_mean=1.0, select_worst=-1.0, select_cost=0.1),
              dict(idx=3, select_mean=1.0, select_worst=-1.0, select_cost=0.1)]
    best, _ = R.select_by_rule(scored)
    assert best["idx"] == 3  # ти-брейк: фиксированный порядок (меньший idx)


# ---------------------------------------------------------------------------
# (c) CSCV/PBO на книге выбора
# ---------------------------------------------------------------------------

def test_cscv_book_pbo_splits_count():
    rng = np.random.default_rng(7)
    M = rng.normal(0, 1, (64, 5))
    W = np.full((64, 5), -1.0)
    C = np.full((64, 5), 0.1)
    out = R.cscv_book_pbo(M, W, C, 64)
    assert out["n_splits"] == 10  # C(5,3) для T=5 usable фолдов
    assert 0.0 <= out["pbo"] <= 1.0


def test_cscv_book_pbo_deterministic():
    rng = np.random.default_rng(7)
    M = rng.normal(0, 1, (64, 5))
    W = np.full((64, 5), -1.0)
    C = np.full((64, 5), 0.1)
    a = R.cscv_book_pbo(M, W, C, 64)
    b = R.cscv_book_pbo(M, W, C, 64)
    assert a == b


def test_cscv_book_pbo_rule_zero_worst():
    # все worst=-5 (нарушение) -> fold_fail-максимум; pbo детерминирован
    M = np.tile(np.arange(5, dtype=float), (64, 1))  # fold 4 всегда лучший
    W = np.full((64, 5), -5.0)
    C = np.full((64, 5), 0.1)
    out = R.cscv_book_pbo(M, W, C, 64)
    assert out["n_splits"] == 10


# ---------------------------------------------------------------------------
# (d) пул-метрики / pooled cost / screen EVg
# ---------------------------------------------------------------------------

def test_pool_metric_basic():
    idx = pd.to_datetime(["2021-01-31", "2021-02-28", "2021-03-31"])
    frags = [pd.Series([0.01, 0.02], index=idx[:2]),
             pd.Series([-0.01], index=idx[2:])]
    pm = R.pool_metric(frags)
    assert pm["months"] == 3
    assert pm["mean"] == round((0.01 + 0.02 - 0.01) / 3 * 100, 3)
    assert pm["worst"] == -1.0


def test_pooled_cost():
    oof_rows = [dict(costs_f=0.05, avg_eq_f=1.1, months_f=6),
                dict(costs_f=0.02, avg_eq_f=1.0, months_f=4)]
    assert R.pooled_cost(oof_rows) == pytest.approx(
        100.0 * 0.07 / (1.1 * 6 + 1.0 * 4), rel=1e-9)


def test_screen_evg_bp():
    ev1 = np.array([0.01, 0.02, -0.01, np.nan])
    allow = np.array([True, True, False, True])
    got = R.screen_evg_bp(ev1, allow)
    assert got == pytest.approx((0.01 + 0.02) / 2 * 1e4, rel=1e-9)
    assert np.isnan(R.screen_evg_bp(ev1, np.zeros(4, bool)))


# ---------------------------------------------------------------------------
# (e) детерминизм logit / causal rolling / payload-SHA
# ---------------------------------------------------------------------------

def test_fit_logit_deterministic():
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(200, 5))
    b = (rng.random(200) > 0.5).astype(float)
    w1 = R.fit_logit(Z, b)
    w2 = R.fit_logit(Z, b)
    assert np.array_equal(w1, w2)
    p1 = R._model_p("logit", w1, Z)
    p2 = R._model_p("logit", w2, Z)
    assert np.array_equal(p1, p2)


def test_rolling_features_causal():
    mk = np.arange(150, dtype=float)
    v = np.arange(150, dtype=float) + 100
    rol = R._rolling_features(mk, v)
    assert rol.shape == (150, 4)
    # mk_ma3 на i = среднее предшествующих (включая i), окно 3
    i = 50
    assert rol[i, 0] == pytest.approx((mk[i - 2] + mk[i - 1] + mk[i]) / 3, rel=1e-9)
    # каузальность: изменение БУДУЩИХ значений не меняет прошлые
    mk_fut = mk.copy()
    mk_fut[60:] += 1000
    rol2 = R._rolling_features(mk_fut, v)
    np.testing.assert_array_equal(rol[:50, :], rol2[:50, :])  # NaN == NaN


def test_payload_sha_excludes_dynamic():
    rep = {"a": 1, "b": [1.25, "x"], "generated_utc": "now", "elapsed_s": 5.0}
    h1 = R._payload_sha(rep)
    rep2 = dict(rep, generated_utc="later", elapsed_s=999.0)
    assert R._payload_sha(rep2) == h1


# ---------------------------------------------------------------------------
# data-часть (тяжёлая; NNR_HEAVY=1 + assets)
# ---------------------------------------------------------------------------

@_DATA_GATE
@_HEAVY_GATE
def test_shared_data_invariants():
    sh = R._shared()
    assert sh["n"] == 20087
    assert sh["m"] == 153
    assert int(sh["finite_ev1"].sum()) > 0
    max_day = pd.Timestamp(sh["day"].max())
    assert max_day.normalize() <= R.VAL_END.normalize()
    assert sh["usable_folds"], "нет usable фолдов"
    # excluded = 1..7 без usable; для df-h1 это минимум {1, 2}
    assert set(range(1, R.N_FOLDS)) >= set(sh["usable_folds"])
    # каждый usable фолд имеет непустые fit/select targets
    for f in sh["usable_folds"]:
        fo = sh["folds"][f]
        assert (fo["fitmask"] & sh["finite_ev1"]).sum() >= R.MIN_FIT_TARGETS
        assert (fo["selectmask"] & sh["finite_ev1"]).sum() > 0
        assert fo["n_fit"] + fo["n_select"] == int(fo["trainmask"].sum())


@_DATA_GATE
@_HEAVY_GATE
def test_folds_purge_embargo_invariants():
    sh = R._shared()
    folds = sh["folds"]
    day = sh["day"]
    for f in folds[1:]:
        assert f["n_train_raw"] - f["n_train_purged"] == 8
        assert f["n_eval_raw"] - f["n_eval_embargoed"] == 24
        assert not bool((f["trainmask"] & f["evalmask"]).any())
    evm = np.zeros(sh["n"], bool)
    for f in folds[1:]:
        evm |= f["evalmask"]
    assert not bool((folds[1]["trainmask"] & evm).any())
    assert pd.Timestamp(day[evm].max()).normalize() <= \
        pd.Timestamp(s0.TRAIN_END).normalize()


@_DATA_GATE
@_HEAVY_GATE
def test_fit_select_split_chronological():
    sh = R._shared()
    for f in sh["usable_folds"]:
        fo = sh["folds"][f]
        if fo["fit_lo"] is None:
            continue
        assert fo["fit_hi"] < fo["sel_lo"]
        # сплит по ~60/40 % ДНЕЙ; слоты группируются по дням, поэтому доля по
        # слотам дрейфует в обе стороны от 60 % (граница — день с высокой
        # плотностью слотов)
        frac = fo["n_fit"] / (fo["n_fit"] + fo["n_select"])
        assert 0.40 <= frac <= 0.75  # ~60/40 дней


@_DATA_GATE
@_HEAVY_GATE
def test_threshold_q_allow_share():
    sh = R._shared()
    f = sh["usable_folds"][0]
    fo = sh["folds"][f]
    p_hat = R._p_hat2("sel", f, "logit")
    for q in R.Q_GRID:
        thr = float(np.quantile(p_hat[fo["fitmask"]], q))
        share = float((p_hat[fo["fitmask"]] >= thr).mean())
        assert share == pytest.approx(1 - q, abs=0.02)


@_DATA_GATE
@_HEAVY_GATE
def test_p_hat_deterministic_final():
    sh = R._shared()
    for model in R.MODELS:
        a = R._p_hat2("final", None, model)
        b = R._p_hat2("final", None, model)
        assert np.array_equal(a, b)
        assert a.shape == (sh["n"],)


@pytest.fixture(scope="module")
def canon():
    """Полный in-process прогон R3a (тяжёлый; вызывается только тестами,
    которые уже прошли _DATA_GATE/_HEAVY_GATE, поэтому тут марки не нужны)."""
    return R.run_experiment(n_workers=8, use_pool=True)


@_DATA_GATE
@_HEAVY_GATE
def test_parity_control(canon):
    pc = canon["parity_control"]
    assert pc["ok"] is True
    for kk, ev in {"n": 3115, "ev_gross_bp": 64.4, "mean_pct": 2.376,
                   "p5_pct": -3.69, "worst_pct": -4.19,
                   "maxdd_pct": -11.21}.items():
        got = {"n": pc["n"], "ev_gross_bp": pc["evg_bp"], "mean_pct": pc["mean"],
               "p5_pct": pc["p5"], "worst_pct": pc["worst"],
               "maxdd_pct": pc["dd"]}[kk]
        assert abs(got - ev) < 1e-9, f"parity {kk}: {got} != {ev}"


@_DATA_GATE
@_HEAVY_GATE
def test_audit_n_test_zero(canon):
    assert canon["n_test_read"] == 0
    assert canon["trivial"]["n_test_in_aggregates"] == 0
    for pf in canon["per_fold_selection"]:
        assert pf["fold"] in canon["usable_folds"]


@_DATA_GATE
@_HEAVY_GATE
def test_canon_payload_matches(canon):
    """in-process прогон run_experiment == канон-процесс (payload SHA256)."""
    payload = R._payload_sha(canon)
    if _CANON_JSON.exists():
        stored = json.loads(_CANON_JSON.read_text(encoding="utf-8"))
        assert payload == stored.get("payload_sha256"), \
            f"in-process payload {payload} != canon {stored.get('payload_sha256')}"
        assert stored["oof_pool"] == canon["oof_pool"]
        assert stored["per_fold_selection"] == canon["per_fold_selection"]
        assert stored["gates"] == canon["gates"]
    else:
        pytest.skip("reports/surge-r3a-20261227.json ещё нет — канон не написан")
