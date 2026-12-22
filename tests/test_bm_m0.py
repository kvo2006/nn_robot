"""B3 — M0: тесты модуля ``nn_robot.models.bm_m0_baseline`` (PLAN-20261221u, волна B3,
пре-рег T-20261221-81; EXP-20261221-004). CPU, synthetic-фикстуры, БЕЗ полного датасета
(6.5 ГБ не читается), без сети/GPU, <=12 тестов.

Что проверяем (критерии пре-рега + RULES 7, ADR-0043):
1) раскладка фич: 641 = seq(558) + subhour(52) + cross(31), блоки непересекающиеся,
   логика окон гиперпараметров (SEQ_WINDOWS × mean/std/last);
2) ``build_feature_matrix`` детерминирован, shape (N, 641);
3) ``_window_aggs`` — строго-прошлые окна (window ``last`` == бар на дистанции 1/3/31),
   all-NaN lead-паддинг -> NaN (импутация позже) — структурный no-lookahead-пробинг;
4) sub-hour агрегаты mean/std/last по 5m/15m корзинам + auc passthrough;
5) ``m0_fold_stats``/``m0_gather_impute`` — медианная импутация, z-score по train-фолду;
6) ``fit_predict_m0a`` (XGBoost, явный CPU) — детерминизм, формы скоры/классификаторов;
7) M0b ``M0MLPMultitask`` — 4 головы, формы;
8) ``m0b_zscore_ev`` — аффинное по train-фолду, ранжирование инвариантно;
9) ``fit_predict_m0b`` (явный CPU, 1 сид/1 эпоха) — детерминизм формы;
10) ``m0b_cuda_guard``/``_xgb_device`` — CUDA fail-fast (RULES 6), ``cpu`` явно разрешён;
11) канон-скрипт: жёсткий n_test=0 / VAL_END guard (структурный пробинг текста);
12) ``payload_sha`` канона — детерминирован и исключает ephemeral-поля.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import nn_robot.models.bm_m0_baseline as m0  # noqa: E402

SCRIPT = (ROOT / "scripts" / "diag" / "bm_b3_20261222.py").read_text(
    encoding="utf-8")

RNG = np.random.default_rng(0)


def _synthetic_tensors(n: int):
    """Tiny synthetic df-b1-shaped tensors for feature-builder tests."""
    seq = RNG.normal(size=(n, m0.SEQ_LEN, m0.N_HOUR_FEAT)).astype(np.float16)
    sub5 = RNG.normal(size=(n, 36, 8)).astype(np.float32)
    sub15 = RNG.normal(size=(n, 12, 8)).astype(np.float32)
    auc = RNG.normal(size=(n, 4)).astype(np.float32)
    cs = RNG.normal(size=(n, m0.N_CROSS)).astype(np.float32)
    return seq, sub5, sub15, auc, cs


# --------------------------------------------------------------------------- #
# 1. раскладка фич + логика окон гиперпараметров
# --------------------------------------------------------------------------- #

def test_feature_layout_and_hparam_windows():
    assert m0.N_FEATURES == 641
    assert m0.N_SEQ_AGG == len(m0.SEQ_WINDOWS) * 3 * m0.N_HOUR_FEAT == 3 * 3 * 62
    assert m0.N_SUBHOUR == 2 * 3 * 8 + 4 == 52
    assert m0.N_CROSS == 31
    assert m0.SEQ_LEN == 32 and m0.SEQ_WINDOWS == (4, 8, 32)
    # непересекающиеся, покрытие полное
    sl = m0.feature_block_slices()
    assert sl == {"seq": (0, 558), "subhour": (558, 610), "cross": (610, 641)}
    all_off = [o for o, _ in sl.values()] + [sl["cross"][1]]
    assert all_off == sorted(all_off) and all_off == [0, 558, 610, 641]
    # абляционные подмножества (оффсеты неизменны)
    sub = m0.feature_block_slices(("seq", "cross"))
    assert sub == {"seq": (0, 558), "cross": (610, 641)}
    sub2 = m0.feature_block_slices(("subhour",))
    assert sub2 == {"subhour": (558, 610)}
    with pytest.raises(ValueError):
        m0.feature_block_slices(("nope",))


# --------------------------------------------------------------------------- #
# 2. детерминизм билдера + shape
# --------------------------------------------------------------------------- #

def test_build_feature_matrix_deterministic(tmp_path):
    n = 8
    seq, sub5, sub15, auc, cs = _synthetic_tensors(n)
    p1 = tmp_path / "f1.npy"
    p2 = tmp_path / "f2.npy"
    m0.build_feature_matrix(seq, sub5, sub15, auc, cs, p1, chunk=3)
    m0.build_feature_matrix(seq, sub5, sub15, auc, cs, p2, chunk=5)
    X1 = np.load(p1, mmap_mode="r")
    X2 = np.load(p2, mmap_mode="r")
    assert X1.shape == (n, 641)
    assert np.array_equal(np.asarray(X1, dtype=np.float32),
                          np.asarray(X2, dtype=np.float32))
    # абляция no_seq: shape = subhour+cross
    p3 = tmp_path / "f3.npy"
    m0.build_feature_matrix(seq, sub5, sub15, auc, cs, p3,
                            blocks=("subhour", "cross"))
    X3 = np.load(p3, mmap_mode="r")
    assert X3.shape == (n, m0.N_SUBHOUR + m0.N_CROSS)


# --------------------------------------------------------------------------- #
# 3. _window_aggs: строго-прошлые окна, last == бар дистанции 1/3/31, NaN
# --------------------------------------------------------------------------- #

def test_window_aggs_strict_prior_and_last(tmp_path):
    n = 5
    seq = RNG.normal(size=(n, 32, 3)).astype(np.float32)
    out = m0._window_aggs(seq, (4, 8, 32))
    assert out.shape == (n, 3 * 9)           # 3 окна × 3 агрегата × 3 фичи = 27
    for w, w_idx in ((4, 0), (8, 1), (32, 2)):
        win = seq[:, 32 - w:, :]
        np.testing.assert_allclose(
            out[:, (w_idx * 3 + 0) * 3:(w_idx * 3 + 0) * 3 + 3],
            np.nanmean(win, axis=1), rtol=1e-6)
        np.testing.assert_allclose(
            out[:, (w_idx * 3 + 1) * 3:(w_idx * 3 + 1) * 3 + 3],
            np.nanstd(win, axis=1), rtol=1e-6)
        np.testing.assert_allclose(
            out[:, (w_idx * 3 + 2) * 3:(w_idx * 3 + 2) * 3 + 3],
            win[:, -1, :], atol=0)
    # last-агрегат любого окна == бар на дистанции 1 (строго прошлый) — no-lookahead
    np.testing.assert_allclose(out[:, 6:9], seq[:, -1, :], atol=0)
    np.testing.assert_allclose(out[:, 15:18], seq[:, -1, :], atol=0)
    np.testing.assert_allclose(out[:, 24:27], seq[:, -1, :], atol=0)
    # all-NaN период -> NaN агрегат (импутация позже); последняя строка конечна
    seq_nan = seq.copy()
    seq_nan[0] = np.nan
    out_n = m0._window_aggs(seq_nan, (4, 8, 32))
    assert np.isnan(out_n[0]).all()
    assert np.isfinite(out_n[-1]).all()


# --------------------------------------------------------------------------- #
# 4. sub-hour агрегаты
# --------------------------------------------------------------------------- #

def test_subhour_aggs(tmp_path):
    n = 6
    sub5 = RNG.normal(size=(n, 36, 8)).astype(np.float32)
    sub15 = RNG.normal(size=(n, 12, 8)).astype(np.float32)
    auc = RNG.normal(size=(n, 4)).astype(np.float32)
    cs = RNG.normal(size=(n, m0.N_CROSS)).astype(np.float32)
    seq = RNG.normal(size=(n, 32, 62)).astype(np.float16)
    p = tmp_path / "f.npy"
    m0.build_feature_matrix(seq, sub5, sub15, auc, cs, p)
    X = np.load(p, mmap_mode="r")
    seq_cols = m0.feature_block_slices()["seq"]
    sh_cols = m0.feature_block_slices()["subhour"]
    cs_cols = m0.feature_block_slices()["cross"]
    # блок subhour: [5m_mean(8), 5m_std(8), 5m_last(8), 15m_mean(8), 15m_std(8),
    #               15m_last(8), auc(4)]
    b = X[:, sh_cols[0]:sh_cols[1]]
    assert b.shape == (n, 52)
    np.testing.assert_allclose(b[:, 0:8], sub5.mean(1), rtol=1e-6)
    np.testing.assert_allclose(b[:, 8:16], sub5.std(1), rtol=1e-6)
    np.testing.assert_allclose(b[:, 16:24], sub5[:, -1, :], atol=0)
    np.testing.assert_allclose(b[:, 24:32], sub15.mean(1), rtol=1e-6)
    np.testing.assert_allclose(b[:, 40:48], sub15[:, -1, :], atol=0)
    np.testing.assert_allclose(b[:, 48:52], auc, atol=0)
    assert seq_cols[0] == 0 and cs_cols == (610, 641)


# --------------------------------------------------------------------------- #
# 5. m0_fold_stats / m0_gather_impute — медианная импутация + z-score по train
# --------------------------------------------------------------------------- #

def test_fold_stats_and_gather_impute():
    X = np.array(
        [[1.0, np.nan, 3.0],
         [2.0, np.nan, 3.0],
         [np.nan, np.nan, np.nan]],  # all-NaN колонка
        dtype=np.float32)
    stats = m0.m0_fold_stats(X, np.arange(3))
    med = stats["median"]
    # колонка 0: finite {1,2} -> med 1.5; колонка 1: {5,8} нет -> всё-NaN выродился...
    # в малой матрице: col0 {1,2,nan} -> 1.5; col2 {3,3,nan} -> 3.0
    np.testing.assert_allclose(med, [1.5, 0.0, 3.0], rtol=1e-6)
    assert float(stats["std"][1]) == 1.0  # all-NaN колонка -> std clamp 1.0

    X2 = np.array(
        [[1.0, 2.0, 3.0],
         [4.0, 5.0, 6.0],
         [np.nan, 8.0, 9.0],
         [10.0, np.nan, 12.0]], dtype=np.float32)
    s2 = m0.m0_fold_stats(X2, np.array([0, 1, 2]))  # train rows <-> stats по ним
    rows = np.array([0, 2, 3])
    Xu = m0.m0_gather_impute(X2, s2, rows, standardize=False)
    assert Xu.shape == (3, 3) and np.isfinite(Xu).all()
    np.testing.assert_allclose(Xu[1, 0], 2.5, rtol=1e-6)   # med col0 {1,4} = 2.5
    np.testing.assert_allclose(Xu[2, 1], 5.0, rtol=1e-6)   # med col1 {2,5,8} = 5.0
    Xz = m0.m0_gather_impute(X2, s2, rows, standardize=True)
    assert np.isfinite(Xz).all()
    imp = np.where(np.isfinite(X2[:3]), X2[:3], s2["median"][None, :])
    mu, sd = imp.mean(0), imp.std(0)
    sd = np.where(sd >= 1e-9, sd, 1.0)
    np.testing.assert_allclose(Xz[0], (imp[0] - mu) / sd, rtol=1e-6)


# --------------------------------------------------------------------------- #
# 6. M0a — XGBoost CPU детерминизм + формы
# --------------------------------------------------------------------------- #

def test_m0a_deterministic_cpu():
    n, f = 4000, 48
    X = RNG.normal(size=(n, f)).astype(np.float32)
    y_ev = np.r_[RNG.normal(size=n - 20), np.full(20, np.nan)].astype(np.float32)
    y_big = RNG.integers(0, 2, size=n).astype(np.float32)
    y_bar = RNG.integers(0, 3, size=n).astype(np.float32)
    tr = np.arange(0, 2800)
    pr = np.arange(2800, 4000)

    def run():
        r = m0.fit_predict_m0a(X, tr=tr, pr=pr, y_score=y_ev, y_big=y_big,
                               y_bar=y_bar, n_est=8, device="cpu")
        return r

    r1, r2 = run(), run()
    assert np.array_equal(r1["score"], r2["score"])
    assert r1["score"].shape == (len(pr),)
    assert r1["big4_prob"].shape == (len(pr),)
    assert r1["barrier_prob"].shape == (len(pr), m0.BARRIER_CLASSES)
    assert r1["meta"]["engine"] == "xgboost" and r1["meta"]["device"] == "cpu"
    assert np.isfinite(r1["score"]).all()
    # не-NaN скор только на eval-строках, ответ зависит от признаков
    assert r1["score"].std() > 0


# --------------------------------------------------------------------------- #
# 7. M0b — архитектура: 4 головы
# --------------------------------------------------------------------------- #

def test_mlp_forward_heads():
    net = m0.M0MLPMultitask(n_feat=32)
    x = torch.zeros(3, 32)
    b, mg, d, ev = net(x)
    assert b.shape == (3, m0.BARRIER_CLASSES)
    assert mg.shape == (3,) and d.shape == (3,) and ev.shape == (3,)
    for t in (b, mg, d, ev):
        assert torch.isfinite(t).all()


# --------------------------------------------------------------------------- #
# 8. m0b_zscore_ev — аффинное по train-фолду
# --------------------------------------------------------------------------- #

def test_m0b_zscore_ev_affine():
    y = np.array([1.0, 2.0, 3.0, np.nan, 100.0, 200.0], dtype=np.float64)
    rows = np.array([0, 1, 2])          # train rows {1,2,3}
    yz, mu, sg = m0.m0b_zscore_ev(y, rows)
    exp_mu, exp_sg = 2.0, np.std([1.0, 2.0, 3.0])
    assert mu == pytest.approx(exp_mu)
    assert sg == pytest.approx(exp_sg)
    np.testing.assert_allclose(yz[:3], (np.array([1.0, 2.0, 3.0]) - exp_mu) / exp_sg,
                               rtol=1e-9)
    # не-train строки не тронуты (аффинное преобразование только по train)
    assert yz[3] != yz[3] and yz[4] == pytest.approx(100.0) and yz[5] == pytest.approx(200.0)
    # ранжирование в train-подмножестве инвариантно (sigma>0)
    assert (yz[2] > yz[1] > yz[0])


# --------------------------------------------------------------------------- #
# 9. M0b — fit детерминизм (CPU, 1 сид/1 эпоха)
# --------------------------------------------------------------------------- #

def test_m0b_fit_deterministic_cpu():
    n, f = 400, 24
    X = RNG.normal(size=(n, f)).astype(np.float32)
    y_ev = np.zeros(n, dtype=np.float64)
    y_ev[:] = RNG.normal(size=n)
    y_bar = RNG.integers(0, 3, size=n).astype(np.float32)
    y_big = RNG.integers(0, 2, size=n).astype(np.float32)
    y_dir = RNG.integers(0, 2, size=n).astype(np.float32)
    y_z, _, _ = m0.m0b_zscore_ev(y_ev, np.arange(0, 320))
    yy = {"barrier": y_bar, "magnitude": y_big, "direction": y_dir, "ev": y_z}
    slot_of = (np.arange(n) // 2).astype(np.int64)
    tr = np.arange(0, 320)
    pr = np.arange(320, n)
    kw = dict(X=X, tr=tr, pr=pr, y=yy, slot_of=slot_of,
              seeds=(1,), n_epochs=1, batch_rows=64, device="cpu")

    def run():
        return m0.fit_predict_m0b(**kw)

    s1, mt1 = run()
    s2, mt2 = run()
    assert s1.shape == (len(pr),)
    assert np.array_equal(np.nan_to_num(s1), np.nan_to_num(s2))
    assert mt1[0]["seed"] == 1 and mt1[0]["epochs"] == 1


# --------------------------------------------------------------------------- #
# 10. CUDA fail-fast (RULES 6): без CUDA — RuntimeError, cpu явно разрешён
# --------------------------------------------------------------------------- #

def test_cuda_failfast_and_cpu_explicit(monkeypatch):
    monkeypatch.setattr(m0, "cuda_available_torch", lambda: False)
    import xgboost as xgb  # noqa: F401  (проверяем, что бибка есть, но CPU-путь общий)
    with pytest.raises(RuntimeError):
        m0.m0b_cuda_guard()
    with pytest.raises(RuntimeError):
        m0.m0b_torch_device("gpu")
    with pytest.raises(RuntimeError):
        m0._xgb_device("gpu")
    assert m0.m0b_torch_device("cpu") == "cpu"
    assert m0._xgb_device("cpu") == "cpu"
    with pytest.raises(ValueError):
        m0._xgb_device("quantum")


# --------------------------------------------------------------------------- #
# 11. канон-скрипт: жёсткий n_test=0 / VAL_END guard (структурный пробинг)
# --------------------------------------------------------------------------- #

def test_canon_script_n_test_guards_structure():
    assert "n_test" in SCRIPT and '"n_test"' in SCRIPT
    assert "VAL_END" in SCRIPT
    assert "lookahead_ok" in SCRIPT
    assert "a3df12aa3860" in SCRIPT          # payload df-b1 immutable
    assert "не читался" in SCRIPT or "не читается" in SCRIPT
    assert "2025-04-24" in SCRIPT            # hard-cut = VAL_END


# --------------------------------------------------------------------------- #
# 12. payload_sha канона: детерминизм + исключение ephemeral-полей
# --------------------------------------------------------------------------- #

def test_canon_payload_sha_deterministic():
    sys.path.insert(0, str(ROOT / "scripts" / "diag"))
    canon = importlib.import_module("bm_b3_20261222")
    rep = {
        "generated_utc": "2026-12-22T00:00:00Z",
        "elapsed_s": 42, "payload_sha256": "x",
        "canon_rerun": {"confirmed": None},
        "verdict": {"pass": False, "primary_delta": {"m0a": -3.0}},
        "s_hashes": {"m0a": "abc"},
        "grid": [1, 2, 3],
    }
    sha1 = canon.payload_sha(rep)
    sha2 = canon.payload_sha(rep)
    assert sha1 == sha2
    assert len(sha1) == 64 and sha1 == hashlib.sha256(
        json.dumps({
            "verdict": rep["verdict"], "s_hashes": rep["s_hashes"],
            "grid": rep["grid"]}, sort_keys=True, ensure_ascii=False,
            default=str).encode("utf-8")).hexdigest()
    # изменение ephemeral-полей не влияет на payload
    rep2 = dict(rep)
    rep2["generated_utc"] = "2099-01-01T00:00:00Z"
    rep2["elapsed_s"] = 999999
    assert canon.payload_sha(rep2) == sha1
    # изменение числа-метрики меняет payload
    rep3 = dict(rep)
    rep3["verdict"] = {"pass": True}
    assert canon.payload_sha(rep3) != sha1
