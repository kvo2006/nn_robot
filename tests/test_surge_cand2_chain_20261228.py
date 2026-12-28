"""SURGE-3 кандидат-2 (T-20261228-104) — цепочка подзадач -> G, тесты артефакта.

Скоpoстроение: `G = sign(gbdt70_cs) · c`, c = CS-rank[0,1] по conviction =
rank(p_tp)·w_inplay·w_mag (p_tp = S4, p_inplay = S2, p_mag = S6; направление —
из frozen gbdt70, S7 FAIL; q-гейт p_tp >= train-q85, PIT).

Лёгкие (fast-гейт): инварианты чистых функций (зависит от surce_cand2_chain),
аудит артефакта -a (npz keys chain/G/aux, диапазоны, n_test=0, gap-ячейки,
якоря кирпичей == лестничные отчёты, байт-эквивалент chain == G).

Data-часть (нужен df-c1) и canon==RERUN (-b) — skipif-гейтед +
`pytest.mark.heavy` + `NNR_HEAVY=1`, НЕ входит в fast-гейт (ADR-0043).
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

import surge_cand2_chain_20261228 as cc  # noqa: E402
import surge_d0_20261224 as d0  # noqa: E402

_DFC1 = ROOT / "data/processed/datasets/df-c1-20261225"
_NPZ_A = ROOT / "reports/surge-cand2-chain-20261228-a.S.npz"
_NPZ_B = ROOT / "reports/surge-cand2-chain-20261228-b.S.npz"
_NPZ_CANON = ROOT / "reports/surge-cand2-chain-20261228.S.npz"
_JSON_A = ROOT / "reports/surge-cand2-chain-20261228-a.json"

_DATA_GATE = pytest.mark.skipif(
    not (_DFC1 / "index.parquet").exists(),
    reason="chain: нужен df-c1",
)
_ART_GATE = pytest.mark.skipif(
    not (_NPZ_A.exists() and _JSON_A.exists()),
    reason="chain: нужны reports/surge-cand2-chain-20261228-a.{S.npz,json}",
)
_NNR_HEAVY = pytest.mark.skipif(
    _os.environ.get("NNR_HEAVY") != "1",
    reason="heavy: канон==RERUN/формула на полной панели — только NNR_HEAVY=1",
)


# ---------------------------------------------------------------------------
# лёгкие: инварианты чистых функций (без данных)
# ---------------------------------------------------------------------------


def test_slot_percentile_range_and_ties():
    P = np.array([[1.0, 2.0, 3.0, np.nan],   # [0, 0.5, 1]
                  [5.0, np.nan, np.nan, np.nan],  # n=1 -> 1.0
                  [1.0, 1.0, 1.0, 1.0],      # ties -> mid-rank 0.5
                  [np.nan] * 4], dtype=np.float64)
    R = cc._slot_percentile(P)
    np.testing.assert_allclose(R[0, :3], [0.0, 0.5, 1.0], atol=1e-12)
    assert np.isnan(R[0, 3]) and np.isnan(R[3]).all()
    assert R[1, 0] == 1.0
    np.testing.assert_allclose(R[2], [0.5] * 4, atol=1e-12)


def test_build_sign_skeleton():
    G = np.array([[1.0, -1.0, np.nan],
                  [5.0, 3.0, np.nan],
                  [2.0, 2.0, np.nan]], dtype=np.float64)
    S = cc.build_sign_skeleton(G)
    assert tuple(S[0, :2] == np.array([1.0, -1.0])) == (True, True)
    assert tuple(S[1, :2] == np.array([1.0, -1.0])) == (True, True)
    assert S[2, 0] == 0.0 and S[2, 1] == 0.0 and np.isnan(S[0, 2])


def test_build_composite_pure_small():
    p_tp = np.array([[0.9, 0.1, 0.5, np.nan]])
    p_ip = np.array([[0.9, 0.1, 0.5, np.nan]])
    p_mg = np.full((1, 4), 0.5)
    p_mg[0, 3] = np.nan
    sign = np.array([[1.0, -1.0, 1.0, np.nan]], dtype=np.float64)
    G, c_full, conv, *_ = cc.build_composite(
        p_tp, p_ip, p_mg, sign, 0.5, None, None, None, None)
    # cov {0,1,2}; rank p_tp = (1,0,0.5); ties mag -> rank 0.5 -> w_mag 0.75
    # conviction = (0.75, 0, 0.375); c_full = (1, 0, 0.5); w_inplay = (1,0,1)
    assert abs(G[0, 0] - 1.0) < 1e-12          # sign +1 * c=1
    assert abs(G[0, 2] - 0.5) < 1e-12          # sign +1 * c=0.5
    # фикс-20261228: не-кандидаты в покрытии = конечный 0 (не NaN), как в пре-реге
    # «w_inplay … иначе 0»; судья v5 требует >=10 конечных имён в слоте, NaN-спарс
    # обнулял книгу (n=0). Вне покрытия (нет данных) — NaN.
    assert G[0, 1] == 0.0 and np.isnan(G[0, 3])
    assert abs(c_full[0, 0] - 1.0) < 1e-12 and abs(c_full[0, 1] - 0.0) < 1e-12
    assert np.nanmin(c_full) >= 0.0 and np.nanmax(c_full) <= 1.0


def test_payload_sha_fields_consistent():
    """payload_sha256 (json) == npz payload_sha256; payload.json == json без
    generated_utc/elapsed_s."""
    if not (_JSON_A.exists() and _NPZ_A.exists()):
        pytest.skip("chain: нет артефактов -a")
    rep = json.loads(_JSON_A.read_text(encoding="utf-8"))
    z = np.load(_NPZ_A)
    assert str(z["payload_sha256"][0]) == rep["payload_sha256"]
    npz_sha = str(z["payload_sha256"][0])
    assert len(npz_sha) == 64
    pj = _JSON_A.with_name(_JSON_A.name.replace(".json", ".payload.json"))
    if pj.exists():
        import hashlib
        payload = json.loads(pj.read_text(encoding="utf-8"))
        # payload.json == report без generated_utc/elapsed_s; sha воспроизводим
        recomputed = hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        assert recomputed == rep["payload_sha256"]


# ---------------------------------------------------------------------------
# артефакт -a: структура/диапазоны (лёгкое; skip по отсутствию)
# ---------------------------------------------------------------------------


@_ART_GATE
def test_npz_has_G_alias_equal_chain():
    z = np.load(_NPZ_A)
    assert "G" in z.keys(), "батарея load_score читает key 'G'"
    assert "chain" in z.keys()
    assert z["G"].shape == (20087, 153)
    assert z["G"].dtype == np.float64
    assert np.array_equal(z["G"], z["chain"], equal_nan=True)


@_ART_GATE
def test_npz_key_shapes_and_ranges():
    z = np.load(_NPZ_A)
    for k in ("c_full", "p_tp", "p_inplay", "p_mag", "qv_pred", "rv_next",
              "sign_skeleton", "gbdt70", "rank_p_tp", "rank_p_inplay",
              "rank_p_mag", "w_inplay", "w_mag", "conviction"):
        assert z[k].shape == (20087, 153), k
    cr = z["coverage_region"]
    assert cr.shape == (20087, 153)
    assert set(np.unique(cr)) <= {0, 1, 2}
    c = z["c_full"]
    assert np.nanmin(c) >= 0.0 and np.nanmax(c) <= 1.0
    G = z["G"]
    assert np.nanmin(G) >= -1.0 and np.nanmax(G) <= 1.0
    w = z["w_inplay"]
    assert np.all((w == 0.0) | (w == 1.0) | np.isnan(w))
    q85 = float(z["q85_thr"][0])
    assert 0.0 < q85 < 1.0
    q90 = float(z["q90_train_pct"][0])
    assert 3.0 < q90 < 4.0          # S0 q90_train 3.543 (%)
    assert np.datetime64(z["day_ps"].max()) <= np.datetime64("2025-04-23")


@_ART_GATE
def test_npz_pushes_over_val_end_zero():
    z = np.load(_NPZ_A)
    assert np.datetime64(z["day_ps"].max()) <= np.datetime64(pd.Timestamp(d0.VAL_END))


@_ART_GATE
def test_anchors_match_ladder_reports_exact():
    """Ретрейн кирпичей обязан воспроизвести лестничные метрики (канон-детерминизм)."""
    rep = json.loads(_JSON_A.read_text(encoding="utf-8"))
    a = rep["anchors"]
    exp = {
        "s1": dict(oof_r2=0.6544, oof_rankic=0.8194, val_r2=0.5272, val_rankic=0.7639),
        "s2": dict(q90_train_pct=3.543, oof_p5=0.3348, oof_auc=0.843,
                   val_p5=0.3341, val_auc=0.7577),
        "s4": dict(spw=12.8005, oof_auc=0.7683, val_auc=0.7532),
        "s6": dict(spw=1.0, oof_auc=0.557, val_auc=0.5391),
        "s8": dict(oof_rankic=0.4095, oof_r2=0.0909, val_rankic=0.4419),
    }
    for k, want in exp.items():
        got = a[k]["measured"]
        for mkey, val in want.items():
            assert mkey in got, (k, mkey)
            assert float(got[mkey]) == pytest.approx(float(val), abs=1e-4), (k, mkey)


@_ART_GATE
def test_report_q85_and_gap_documented():
    rep = json.loads(_JSON_A.read_text(encoding="utf-8"))
    assert rep["q85_thr"] == pytest.approx(float(np.load(_NPZ_A)["q85_thr"][0]), abs=2e-6)
    assert rep["audit"]["gap_rows"] == 207601
    assert rep["audit"]["n_test"] == 0


# ---------------------------------------------------------------------------
# data-часть (тяжёлая; NNR_HEAVY=1 + df-c1)
# ---------------------------------------------------------------------------


@_DATA_GATE
@pytest.mark.heavy
@_NNR_HEAVY
def test_n_test_audit_zero_and_split():
    idx = pd.read_parquet(_DFC1 / "index.parquet")
    assert idx["split"].isin(["train", "val"]).all(), "n_test должен быть 0"
    assert idx["day"].max() <= np.datetime64(pd.Timestamp("2025-04-23"))
    gap_rows = (idx["split"] == "train") & (idx["day"] > np.datetime64("2023-09-12 23:00"))
    assert int(gap_rows.sum()) == 207601
    assert int(idx["name_col"].max()) == 152
    assert int(idx["name_col"].nunique()) == 153


@_DATA_GATE
@pytest.mark.heavy
@_NNR_HEAVY
def test_chain_reproducible_from_aux():
    """G воспроизводим из aux-панелей + frozen gbdt70 + q85 (формульная фидельность)."""
    z = np.load(_NPZ_A)
    gbdt70 = np.asarray(z["gbdt70"], dtype=np.float64)
    sign = cc.build_sign_skeleton(gbdt70)
    G2, c2, *_ = cc.build_composite(
        np.asarray(z["p_tp"], dtype=np.float64),
        np.asarray(z["p_inplay"], dtype=np.float64),
        np.asarray(z["p_mag"], dtype=np.float64),
        sign, float(z["q85_thr"][0]), None, None, None, None)
    assert np.array_equal(np.asarray(z["G"]), G2, equal_nan=True)
    assert np.array_equal(np.asarray(z["c_full"]), c2, equal_nan=True)
    # c-покрытие: >=5 имён на val-слотах (книга top-k требует >=4/5)
    cov = (np.isfinite(z["p_tp"]) & np.isfinite(z["p_inplay"])
           & np.isfinite(z["p_mag"]) & np.isfinite(sign))
    dval = np.asarray(z["day_ps"], dtype="datetime64[ns]")
    val_mask = (dval >= np.datetime64("2024-06-04")) & (dval <= np.datetime64("2025-04-23"))
    cov_ge5 = int(np.sum(np.asarray([np.sum(cov[i]) >= 5 for i in range(20087)])[val_mask]))
    assert cov_ge5 >= 3000, cov_ge5  # 3427 измерено; запас на детерминизм


# ---------------------------------------------------------------------------
# canon == RERUN (тяжёлое; NNR_HEAVY=1 + -b)
# ---------------------------------------------------------------------------


@_ART_GATE
@pytest.mark.heavy
@_NNR_HEAVY
def test_canon_rerun_G_byte_identical():
    """canon==RERUN: -a vs -b — байт-идентичный G и одинаковый payload_sha256."""
    pb = _NPZ_B
    if not pb.exists():
        pytest.skip("chain: нет -b (RERUN не запущен)")
    za = np.load(_NPZ_A)
    zb = np.load(pb)
    assert np.array_equal(za["G"], zb["G"], equal_nan=True)
    assert np.array_equal(za["chain"], zb["chain"], equal_nan=True)
    assert str(za["payload_sha256"][0]) == str(zb["payload_sha256"][0])


@_ART_GATE
def test_canonical_copy_has_G():
    if not _NPZ_CANON.exists():
        pytest.skip("chain: каноническая копия reports/surge-cand2-chain-20261228.S.npz ещё не создана")
    zc = np.load(_NPZ_CANON)
    assert "G" in zc.keys()
    assert np.array_equal(zc["G"], np.load(_NPZ_A)["G"], equal_nan=True)
