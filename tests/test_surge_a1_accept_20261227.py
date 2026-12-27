"""SURGE-3 A1 (T-20261227-102) — тесты батареи приёмки кандидата k=3/q0.85.

Лёгкие (без данных): сетка 9, ci_bootstrap, placebo_pvalue, CSCV/PBO,
BH/FDR, cfg_pack, payload-SHA, экран D@k, train-фолды (4).
Data-часть (нужны `.tmp/hg_hourly_300.parquet`,
`reports/surge-p2-20261225-real-b.S.npz`) — skipif-гейтед +
`pytest.mark.heavy` + `NNR_HEAVY=1`, НЕ входит в fast-гейт (ADR-0043):
канон-книга == эталон ADR-0059, аудит n_test==0, payload == канон-отчёт.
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

import surge_a1_accept_20261227 as A  # noqa: E402

_REAL_S = ROOT / "reports/surge-p2-20261225-real-b.S.npz"
_TMP_PQ = ROOT / ".tmp/hg_hourly_300.parquet"
_CANON_JSON = ROOT / "reports/surge-a1-20261227-a.json"

_DATA_GATE = pytest.mark.skipif(
    not (_TMP_PQ.exists() and _REAL_S.exists()),
    reason="real-data canon assets missing "
           "(.tmp/hg_hourly_300.parquet / reports/surge-p2-20261225-real-b.S.npz)",
)
_HEAVY_GATE = pytest.mark.skipif(
    _os.environ.get("NNR_HEAVY") != "1",
    reason="heavy: полный канон A1 — только NNR_HEAVY=1",
)


# ---------------------------------------------------------------------------
# (a) сетка 9 / cfg_str / cfg_pack
# ---------------------------------------------------------------------------

def test_grid_9_fixed_order():
    cfg = A.grid_configs()
    assert len(cfg) == 9
    assert cfg[0] == dict(k=3, q=0.85, dec=0.65, floor=-0.020, mask="both", k_sl=2.0)
    assert cfg[-1] == dict(k=5, q=0.90, dec=0.65, floor=-0.020, mask="both", k_sl=2.0)
    assert [A.cfg_str(c) for c in cfg] == [
        "k3_q0.85", "k3_q0.88", "k3_q0.90",
        "k4_q0.85", "k4_q0.88", "k4_q0.90",
        "k5_q0.85", "k5_q0.88", "k5_q0.90"]


def test_cfg_pack_ordering():
    packs = [A.cfg_pack(c) for c in A.grid_configs()]
    assert packs == sorted(packs)
    assert packs[0] == 3085.0 and packs[-1] == 5090.0
    assert len(set(packs)) == 9


# ---------------------------------------------------------------------------
# (b) CI month-block bootstrap
# ---------------------------------------------------------------------------

def test_ci_bootstrap_deterministic():
    rng = np.random.default_rng(11)
    mo = pd.Series(rng.normal(0.02, 0.05, 60))
    a = A.ci_bootstrap(mo, B=200, seed=20261227, q=0.05)
    b = A.ci_bootstrap(mo, B=200, seed=20261227, q=0.05)
    assert a == b


def test_ci_bootstrap_bounds_and_quantile():
    rng = np.random.default_rng(11)
    v = rng.normal(3.0, 1.0, 60)
    mo = pd.Series(v)
    out = A.ci_bootstrap(mo, B=500, seed=20261227, q=0.05)
    assert out["months"] == 60
    assert out["mean"] == pytest.approx(float(v.mean()), abs=1e-3)  # округлён до 3 зн.
    assert out["lb"] <= out["mean"] + 1e-9
    assert out["lb"] > out["mean"] - 4 * float(np.std(v)) / np.sqrt(60)


def test_ci_bootstrap_empty():
    out = A.ci_bootstrap(pd.Series([], dtype=float), B=10, seed=1)
    assert out["lb"] is None


# ---------------------------------------------------------------------------
# (c) placebo_pvalue
# ---------------------------------------------------------------------------

def test_placebo_pvalue_all_below_fact():
    assert A.placebo_pvalue(3.0, [1.0, 2.0, 0.5]) == 0.0


def test_placebo_pvalue_counts_ge():
    # p = P(mean_placebo >= fact)
    pl = np.array([1.0, 3.0, 4.0, 2.5])
    assert A.placebo_pvalue(3.0, pl) == pytest.approx(2 / 4)  # 3.0, 4.0
    assert A.placebo_pvalue(5.0, pl) == 0.0                   # выше всех
    assert A.placebo_pvalue(0.0, pl) == pytest.approx(1.0)    # все >= 0
    assert A.placebo_pvalue(2.4, pl) == pytest.approx(3 / 4)  # 3.0,4.0,2.5
    assert A.placebo_pvalue(2.6, pl) == pytest.approx(2 / 4)  # 3.0,4.0


def test_placebo_pvalue_empty():
    assert A.placebo_pvalue(1.0, []) == 1.0


# ---------------------------------------------------------------------------
# (d) CSCV/PBO (Bailey, S=8) + правило отбора
# ---------------------------------------------------------------------------

def _synth_m(n_cfg=9, t=68, seed=5):
    rng = np.random.default_rng(seed)
    return rng.normal(0.02, 0.04, (n_cfg, t))


def test_pbo_pair_count_and_determinism():
    M = _synth_m()
    a = A._pbo_cscv(M, s_groups=8, valid_worst=-2.5,
                    cfg_packs=np.asarray([A.cfg_pack(c) for c in A.grid_configs()]))
    b = A._pbo_cscv(M, s_groups=8, valid_worst=-2.5,
                    cfg_packs=np.asarray([A.cfg_pack(c) for c in A.grid_configs()]))
    assert a["n_pairs"] == 70  # C(8,4)
    assert a["group_sizes"] == [9, 9, 9, 9, 8, 8, 8, 8]
    assert 0.0 <= a["pbo"] <= 1.0
    assert a == b


def test_pbo_fallback_max_mean_when_worst_violated():
    # все конфиги имеют IS worst < -2.5 -> fallback max-mean
    rng = np.random.default_rng(3)
    M = rng.normal(0.0, 1.0, (9, 24))
    M[:, 0] = -5.0  # гарантированно обеспечивает worst < -2.5 у всех (IS half)
    M[:, 2] = -4.0
    out = A._pbo_cscv(M, s_groups=6, valid_worst=-2.5,
                      cfg_packs=np.asarray([A.cfg_pack(c) for c in A.grid_configs()]))
    assert out["n_pairs"] == 20  # C(6,3)
    assert 0.0 <= out["pbo"] <= 1.0


def test_pbo_requires_matrix_rank():
    with pytest.raises(ValueError):
        A._pbo_cscv(np.ones((2, 4)), s_groups=8)


# ---------------------------------------------------------------------------
# (e) BH / FDR
# ---------------------------------------------------------------------------

def test_fdr_small_p_value_significant():
    sig, n_sig, q_bh_min = A.fdr_bh_qs([0.5, 0.6, 0.001], alpha=0.10)
    assert n_sig >= 1
    assert bool(sig[2]) is True                    # numpy bool -> bool()
    assert q_bh_min <= 0.10


def test_fdr_all_large_not_significant():
    sig, n_sig, q_bh_min = A.fdr_bh_qs([0.3, 0.4, 0.5, 0.2], alpha=0.10)
    assert n_sig == 0
    assert not sig.any()


def test_fdr_nine_configs_seed():
    p = [0.01, 0.02, 0.05, 0.2, 0.3, 0.4, 0.5, 0.6, 0.9]
    sig, n_sig, q_bh_min = A.fdr_bh_qs(p, alpha=0.10)
    # (0.01,0.02,0.05): j=1,2,3; thr=0.011,0.022,0.033; 0.02<=0.022, 0.05>0.033 => k=2
    assert sig[:2].all() and not sig[2:].any()
    assert n_sig == 2
    assert q_bh_min <= 0.10


# ---------------------------------------------------------------------------
# (f) payload-SHA / экран D@k / train-фолды
# ---------------------------------------------------------------------------

def test_payload_sha_excludes_dynamic():
    rep = {"a": 1, "b": [1.25, "x"], "generated_utc": "now", "elapsed_s": 5.0}
    h1 = A._payload_sha(rep)
    rep2 = dict(rep, generated_utc="later", elapsed_s=999.0)
    assert A._payload_sha(rep2) == h1


def test_d_at_k_screen_positive_signal():
    # 30 имён; одно (idx 0) резко выше среднего и его ret24 положительный
    rng = np.random.default_rng(1)
    S = rng.normal(0, 1, (3, 30))
    S[:, 0] += 5.0
    Y = rng.normal(0.0, 0.01, (3, 30))
    Y[:, 0] = 0.03
    bp, n = A.d_at_k(S, Y, k=3)
    assert n == 3
    assert bp > 0


def test_d_at_k_screen_undersized_empty():
    S = np.ones((2, 5)) * np.nan
    Y = np.ones((2, 5)) * np.nan
    bp, n = A.d_at_k(S, Y, k=3, min_names=20)
    assert n == 0 and np.isnan(bp)


def test_build_train_folds_four_chronological():
    days = pd.date_range("2020-01-01", "2022-12-31", freq="D")
    n = len(days)
    # имитация _shared: panel.slot_day и hidx_dt (все дни <= TRAIN_END 2023-09-12)
    class Panel:
        slot_day = [d.strftime("%Y-%m-%d") + " 12:00:00" for d in days]
    hidx_dt = pd.to_datetime(np.asarray([d.strftime("%Y-%m-%d") + " 12:00:00"
                                         for d in days]))
    sh = {"panel": Panel(), "hidx_dt": hidx_dt}
    folds = A.build_train_folds(sh, n_folds=4)
    assert len(folds) == 4
    starts = [f["d0"] for f in folds]
    assert starts == sorted(starts)
    assert all(f["d1"] >= f["d0"] for f in folds)
    # хронологическая непересекаемость
    for i in range(1, 4):
        assert folds[i]["d0"] > folds[i - 1]["d1"]
    assert folds[0]["d0"] == pd.Timestamp("2020-01-01")
    assert folds[-1]["d1"] == pd.Timestamp("2022-12-31")


# ---------------------------------------------------------------------------
# data-часть (тяжёлая; NNR_HEAVY=1 + assets)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def canon():
    """Полный in-process прогон A1 (тяжёлый; вызывается только после гейтов)."""
    return A.run_experiment(n_workers=8, use_pool=True, placebo_n=A.PLACEBO_N)


@_DATA_GATE
@_HEAVY_GATE
def test_candidate_book_matches_anchor(canon):
    b = canon["canon"]["book"]
    for kk, ev in A.ANCHOR["book"].items():
        got = b[kk]
        if kk == "n":
            assert got == ev, f"n: {got} != {ev}"
        elif kk == "trades_per_month":
            assert abs(float(got) - float(ev)) <= 0.1, \
                f"book.{kk}: {got} != {ev} (показ-округление)"
        else:
            assert abs(float(got) - float(ev)) <= A.TOL_PCT, \
                f"book.{kk}: {got} != {ev}"
    tr = canon["canon"]["segments"]["train"]
    va = canon["canon"]["segments"]["val"]
    for kk in ("mean_pct", "worst_pct"):
        assert abs(tr[kk] - A.ANCHOR["train"][kk]) <= A.TOL_PCT
        assert abs(va[kk] - A.ANCHOR["val"][kk]) <= A.TOL_PCT
    assert tr["months"] == A.ANCHOR["train"]["months"]
    assert va["months"] == A.ANCHOR["val"]["months"]
    assert abs(canon["canon"]["ci_probe_parity"]["lb"] - A.ANCHOR["ci_lb_probe"]) <= A.TOL_BY
    assert canon["canon"]["months_lt_3pct"] == pytest.approx(0.0, abs=1e-9)
    assert canon["verify_vs_anchor"]["anchors_all_pass"] is True


@_DATA_GATE
@_HEAVY_GATE
def test_audit_and_placebo_gate(canon):
    assert canon["n_test_read"] == 0
    assert canon["audit"]["n_test_in_aggregates_all_runs"] == 0
    assert canon["audit"]["policy_not_reselected"] is True
    assert canon["placebo"]["n"] >= 100
    assert canon["placebo"]["p_value"] <= 0.05


@_DATA_GATE
@_HEAVY_GATE
def test_fdr_pbo_nested_structure(canon):
    assert canon["fdr"]["n_p_values"] == 9
    assert canon["fdr"]["common_permutations"] >= 100
    assert 0.0 <= canon["pbo"]["pbo"] <= 1.0
    assert canon["pbo"]["n_pairs"] == 70
    assert len(canon["nested_k"]["k_f_list"]) == 4
    usable = [k for k in canon["nested_k"]["k_f_list"] if k is not None]
    assert all(k in (3, 4, 5) for k in usable)          # None = skipped fold 0
    assert canon["nested_k"]["n_usable"] == len(usable)
    s10 = canon["stress10"]
    assert s10["n_ge_100"] is True
    assert s10["missed_le_1pct"] is True


@_DATA_GATE
@_HEAVY_GATE
def test_canon_payload_matches_stored(canon):
    """in-process прогон == канон-процесс (payload SHA256)."""
    payload = A._payload_sha(canon)
    if _CANON_JSON.exists():
        stored = json.loads(_CANON_JSON.read_text(encoding="utf-8"))
        assert payload == stored.get("payload_sha256"), \
            f"in-process payload {payload} != canon {stored.get('payload_sha256')}"
        assert stored["canon"]["book"] == canon["canon"]["book"]
        assert stored["pbo"] == canon["pbo"]
    else:
        pytest.skip("reports/surge-a1-20261227.json ещё нет — канон не написан")
