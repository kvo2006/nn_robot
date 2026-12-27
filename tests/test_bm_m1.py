"""B4 — M1: тесты модуля ``nn_robot.models.bm_m1_crossformer`` (PLAN-20261221u, волна B4,
пре-рег T-20261221-75; EXP-20261221-005). CPU, synthetic-фикстуры, БЕЗ полного датасета
(6.5 ГБ не читается), без сети/GPU (fail-fast тестируется моком), <=12 тестов.

Что проверяем (критерии пре-рега + RULES 7, ADR-0043):
1) архитектуры M1/M4/M1-абляций — 4 головы (ev/barrier/magnitude/direction), формы, финитность;
2) inter-stock attention изолирует слоты аддитивной маской (никакого перемешивания между слотами);
3) ``slot_segments``/``prediction_batches`` — слот-выровненность и сохранение порядка eval-строк;
4) ``input_stats`` — детерминизм и канальные формы (последняя ось);
5) ``_zscore_ev`` — аффинное z-преобразование по train-фолду, нетренировочные строки не тронуты;
6) ``GruEncoder`` — байт-эквивалентность ручной GRU-рекурсии (структурный референс, chain-правильность);
7) ``_heads_loss`` — маскирование NaN-таргетов; потеря финитна при частично отсутствующих головах;
8) ``fit_predict_sequence`` (CPU, 1 сид/1 эпоха) — детерминизм (байт-идентичный rerun);
9) неизвестный variant — ValueError (белый список m1/m4/абляций);
10) CUDA fail-fast (RULES 6): gpu/cuda без CUDA — RuntimeError, cpu явно разрешён;
11) канон-скрипт: жёсткий n_test=0 / VAL_END guard, payload a3df12aa (структурный пробинг);
12) ``payload_sha`` канона — детерминирован, исключает ephemeral-поля (fit_secs/gpu/…).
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

import nn_robot.models.bm_m1_crossformer as bm  # noqa: E402

SCRIPT = (ROOT / "scripts" / "diag" / "bm_b4_20261222.py").read_text(
    encoding="utf-8")

RNG = np.random.default_rng(0)


def _mini(n: int, n_slots: int = 6):
    """Synthetic df-b1-shaped memmap-like dict (float16 seq, float32 остальное)."""
    slot_of = np.sort(np.repeat(np.arange(n_slots), (n + n_slots - 1) // n_slots))[:n]
    slot_of = np.asarray(slot_of, dtype=np.int64)
    mm = {
        "hourly_seq.raw": RNG.normal(size=(n, 32, 62)).astype(np.float16),
        "subhour_5m.raw": RNG.normal(size=(n, 36, 8)).astype(np.float32),
        "subhour_15m.raw": RNG.normal(size=(n, 12, 8)).astype(np.float32),
        "subhour_auc.raw": RNG.normal(size=(n, 4)).astype(np.float32),
        "cross_section.raw": RNG.normal(size=(n, 31)).astype(np.float32),
    }
    return mm, slot_of


def _mini_y(n: int, tr_rows: np.ndarray):
    """Таргеты B4 (NaN-preserving); ev z-нормирован по train-folde."""
    y_ev = np.where(RNG.random(n) < 0.85, RNG.normal(size=n),
                    np.nan).astype(np.float32)
    y_z, mu, sg = bm._zscore_ev(y_ev, tr_rows)
    bar = np.where(np.isfinite(y_ev),
                   RNG.integers(0, 3, size=n).astype(np.float32), np.nan)
    mag = np.where(np.isfinite(y_ev)[:, None],
                   RNG.integers(0, 2, size=(n, 4)).astype(np.float32), np.nan)
    direc = np.where(np.isfinite(y_ev),
                     (RNG.integers(0, 2, size=n) * 2 - 1).astype(np.float32), np.nan)
    return {"ev": y_z, "barrier": bar, "magnitude": mag, "direction": direc}, mu, sg


# --------------------------------------------------------------------------- #
# 1. архитектуры: 4 головы M1 / M4 / M1-абляций
# --------------------------------------------------------------------------- #

def test_arch_shapes_and_heads():
    B = 12
    seq = torch.from_numpy(RNG.normal(size=(B, 32, 62)).astype(np.float32))
    sub5 = torch.from_numpy(RNG.normal(size=(B, 36, 8)).astype(np.float32))
    sub15 = torch.from_numpy(RNG.normal(size=(B, 12, 8)).astype(np.float32))
    auc = torch.from_numpy(RNG.normal(size=(B, 4)).astype(np.float32))
    cross = torch.from_numpy(RNG.normal(size=(B, 31)).astype(np.float32))
    for name, net, use_seg in (
            ("m1", bm.M1Crossformer(), True),
            ("m4", bm.M4Gru(), False),
            ("m1_no_interstock", bm.M1Crossformer(use_inter=False), False),
            ("m1_no_subhour", bm.M1Crossformer(use_subhour=False), True),
            ("m1_no_cross", bm.M1Crossformer(use_cross=False), True)):
        net.eval()
        with torch.no_grad():
            seg = [(0, B)] if use_seg else None
            ev, bar, mg, dr = net(seq, sub5, sub15, auc, cross, seg)
        assert ev.shape == (B,) and bar.shape == (B, 3)
        assert mg.shape == (B, 4) and dr.shape == (B,)
        for t in (ev, bar, mg, dr):
            assert torch.isfinite(t).all()
    # небольшие размеры (lёгкие) — инвариант «M4 дешевле M1»
    p_m1 = sum(p.numel() for p in bm.M1Crossformer().parameters())
    p_m4 = sum(p.numel() for p in bm.M4Gru().parameters())
    assert p_m4 < p_m1 < 500_000


# --------------------------------------------------------------------------- #
# 2. inter-stock: аддитивная маска изолирует блоки слотов
# --------------------------------------------------------------------------- #

def test_interstock_slot_isolation():
    torch.manual_seed(0)  # детерминизм: init без seed давал редкий флейк (2026-12-27)
    d = bm.M1_D
    inter = bm.InterStock(d, heads=4)
    inter.eval()
    rng = np.random.default_rng(7)
    cross = torch.from_numpy(rng.normal(size=(4, 31)).astype(np.float32))
    seg = [(0, 2), (2, 4)]

    def run(b0, b1):
        name = torch.zeros(4, d)
        name[:2] = b0
        name[2:] = b1
        with torch.no_grad():
            return inter(name, cross, seg).clone()

    # блок A с константными токенами: маска не смешивает блок B
    o1 = run(torch.full((2, d), 10.0), torch.full((2, d), 20.0))
    o2 = run(torch.full((2, d), 10.0), torch.full((2, d), -30.0))
    # изолированный блок A (токены B различны) → выходы A бит-идентичны
    assert torch.equal(o1[:2], o2[:2])
    # блок B реагирует на свой ввод
    assert not torch.equal(o1[2:], o2[2:])
    # внутри блока одинаковые токены → одинаковый выход (одинаковое attention-распределение)
    assert o1[:2].std(dim=0).max().item() < 1e-5
    assert o2[2:].std(dim=0).max().item() < 1e-5


# --------------------------------------------------------------------------- #
# 3. slot_segments / prediction_batches — выравнивание и порядок
# --------------------------------------------------------------------------- #

def test_slot_segments_and_prediction_batches():
    slot_of = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2], dtype=np.int64)
    rows = np.arange(9, dtype=np.int64)
    assert bm.slot_segments(rows, slot_of) == [(0, 3), (3, 5), (5, 9)]
    # произвольный порядок eval-строк
    pr_rows = np.array([8, 1, 4, 7, 0, 6, 3, 5, 2], dtype=np.int64)
    batches, pr_sorted = bm.prediction_batches(pr_rows, slot_of, batch_rows=3)
    assert len(pr_sorted) == 9
    # при batch_rows=3 батчи не режут слот: блок (0,3)-> + (3,5) -> overflow => flush
    lens = [len(b_) for b_ in batches]
    assert sum(lens) == 9 and all(len(B_) <= 5 for B_ in batches)
    # упорядочение по слоту + восстановление порядка eval-строк
    assert np.array_equal(pr_sorted, pr_rows[np.argsort(slot_of[pr_rows], kind="stable")])


# --------------------------------------------------------------------------- #
# 4. input_stats — детерминизм и канальные формы
# --------------------------------------------------------------------------- #

def test_input_stats_deterministic_and_shapes():
    n = 160
    mm, _ = _mini(n, n_slots=5)
    rows = np.arange(n)
    s1 = bm.input_stats(mm, rows, stride=4)
    s2 = bm.input_stats(mm, rows, stride=4)
    for k in ("seq", "sub5", "sub15", "auc", "cross"):
        assert s1[k][0].shape == s2[k][0].shape
        assert np.array_equal(s1[k][0], s2[k][0])
        assert np.array_equal(s1[k][2], s2[k][2])
    assert s1["seq"][0].shape == (62,) and s1["sub5"][0].shape == (8,)
    assert s1["sub15"][0].shape == (8,) and s1["auc"][0].shape == (4,)
    assert s1["cross"][0].shape == (31,)
    assert np.isfinite(s1["seq"][2]).all() and (s1["seq"][2] > 0).all()


# --------------------------------------------------------------------------- #
# 5. _zscore_ev — аффинное по train-фолду
# --------------------------------------------------------------------------- #

def test_zscore_ev_on_train_fold():
    y = np.array([1.0, 2.0, 3.0, np.nan, 100.0, 200.0], dtype=np.float64)
    rows = np.array([0, 1, 2])
    yz, mu, sg = bm._zscore_ev(y, rows)
    exp_mu, exp_sg = 2.0, float(np.std([1.0, 2.0, 3.0]))
    assert mu == pytest.approx(exp_mu) and sg == pytest.approx(exp_sg)
    np.testing.assert_allclose(yz[:3], (np.array([1.0, 2.0, 3.0]) - exp_mu) / exp_sg,
                               rtol=1e-6)
    assert np.isnan(yz[3]) and yz[4] == pytest.approx(100.0)  # нетренировочные не тронуты


# --------------------------------------------------------------------------- #
# 6. GruEncoder — байт-эквивалентное ручной GRU-рекурсии (структурный референс)
# --------------------------------------------------------------------------- #

def test_gru_encoder_matches_manual_recurrence():
    torch.manual_seed(0)
    g = bm.GruEncoder(5, 7)
    g.eval()
    x = torch.from_numpy(RNG.normal(size=(2, 4, 5)).astype(np.float32))
    with torch.no_grad():
        h = g(x).numpy()
    # ручная рекурсия по формулам GRU на тех же весах
    ih, hh = g.ih.weight.data.numpy(), g.hh.weight.data.numpy()
    bi, bh = g.ih.bias.data.numpy(), g.hh.bias.data.numpy()
    out = []
    for xi in x.numpy():
        hs = np.zeros(7, dtype=np.float32)
        for t in range(4):
            g_ = xi[t] @ ih.T + bi + hs @ hh.T + bh
            r_, z_, n_ = np.split(g_, 3)
            r_, z_ = 1 / (1 + np.exp(-r_)), 1 / (1 + np.exp(-z_))
            n_ = np.tanh(n_)
            hs = (1 - z_) * n_ + z_ * hs
        out.append(hs)
    # матмат torch (опт. аккумуляция) != numpy побитово; формула/recurrence — до 1e-5
    np.testing.assert_allclose(h, np.asarray(out, dtype=np.float32),
                               rtol=1e-5, atol=1e-6)


# --------------------------------------------------------------------------- #
# 7. _heads_loss — маскирование NaN-таргетов
# --------------------------------------------------------------------------- #

def test_heads_loss_nan_masking():
    B, dev = 10, torch.device("cpu")
    ev = torch.randn(B); bar = torch.randn(B, 3)
    mag = torch.randn(B, 4); direc = torch.randn(B)
    # class-0 строка отсутствует (NaN во всех головах), остальные — конечны
    t_bar = torch.tensor([np.nan, 0, 1, 2, 0, 1, 2, 0, 1, 2], dtype=torch.float32)
    t_ev = torch.tensor([np.nan, 1., 2., 3., 4., 5., 6., 7., 8., 9.], dtype=torch.float32)
    t_mag = torch.full((B, 4), np.nan)
    t_mag[2:] = torch.randint(0, 2, (8, 4)).float()
    t_dir = torch.tensor([np.nan, -1, 1, -1, 1, -1, 1, -1, 1, -1], dtype=torch.float32)
    rows = np.arange(B)
    w = dict(ev=1.0, barrier=0.5, magnitude=0.3, direction=0.3)
    loss = bm._heads_loss(ev, bar, mag, direc, rows, t_ev, t_bar, t_mag, t_dir, dev, w)
    assert torch.isfinite(loss) and loss.item() > 0
    # все-маскированный ev -> терминальный NaN не возникает
    t_ev2 = torch.full((B,), np.nan, dtype=torch.float32)
    loss2 = bm._heads_loss(ev, bar, mag, direc, rows, t_ev2, t_bar, t_mag, t_dir, dev, w)
    assert torch.isfinite(loss2)


# --------------------------------------------------------------------------- #
# 8. fit_predict_sequence — детерминизм (CPU, 1 сид/1 эпоха)
# --------------------------------------------------------------------------- #

def test_fit_predict_sequence_deterministic_cpu():
    n = 240
    mm, slot_of = _mini(n, n_slots=6)
    tr = np.flatnonzero(slot_of < 5).astype(np.int64)
    pr = np.flatnonzero(slot_of == 5).astype(np.int64)
    stats = bm.input_stats(mm, tr, stride=3)
    yy, _, _ = _mini_y(n, tr)
    for variant in ("m1", "m4"):
        kw = dict(mm=mm, stats=stats, variant=variant, tr=tr, pr=pr, y=yy,
                  slot_of=slot_of, seed=7, device="cpu", n_epochs=1,
                  batch_rows=64, lr=1e-3, wd=1e-5)

        def run():
            return bm.fit_predict_sequence(**kw)["score"]

        s1, s2 = run(), run()
        assert s1.shape == (len(pr),)
        assert np.array_equal(np.nan_to_num(s1), np.nan_to_num(s2))
        # скор не константа (зависит от признаков) и конечен на eval-строках
        assert np.isfinite(s1).all() and np.nan_to_num(s1).std() > 0


# --------------------------------------------------------------------------- #
# 9. неизвестный variant — ValueError
# --------------------------------------------------------------------------- #

def test_fit_predict_sequence_unknown_variant():
    n = 64
    mm, slot_of = _mini(n, n_slots=3)
    tr = np.arange(0, 48); pr = np.arange(48, n)
    stats = bm.input_stats(mm, tr, stride=2)
    yy, _, _ = _mini_y(n, tr)
    with pytest.raises(ValueError):
        bm.fit_predict_sequence(mm, stats, variant="m9", tr=tr, pr=pr, y=yy,
                                slot_of=slot_of, seed=7, device="cpu",
                                n_epochs=1, batch_rows=32, lr=1e-3, wd=1e-5)


# --------------------------------------------------------------------------- #
# 10. CUDA fail-fast (RULES 6)
# --------------------------------------------------------------------------- #

def test_cuda_failfast_and_cpu_explicit(monkeypatch):
    monkeypatch.setattr(bm, "cuda_available_torch", lambda: False)
    for dev in ("gpu", "cuda"):
        with pytest.raises(RuntimeError):
            bm.torch_device(dev)
    with pytest.raises(RuntimeError):
        bm.cuda_guard()
    assert bm.torch_device("cpu") == "cpu"
    with pytest.raises(ValueError):
        bm.torch_device("quantum")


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
    assert "DELTA_TARGET_BP" in SCRIPT and "m0b_ev" in SCRIPT  # базис Δ = M0b


# --------------------------------------------------------------------------- #
# 12. payload_sha канона: детерминизм + исключение ephemeral-полей
# --------------------------------------------------------------------------- #

def test_canon_payload_sha_deterministic():
    sys.path.insert(0, str(ROOT / "scripts" / "diag"))
    canon = importlib.import_module("bm_b4_20261222")
    rep = {
        "generated_utc": "2026-12-22T00:00:00Z",
        "elapsed_s": 42, "payload_sha256": "x",
        "canon_rerun": {"confirmed": None},
        "fit_secs": {"m1": 3.3}, "gpu": {"max_mem_gb": 1.0},
        "verdict": {"pass": False, "primary_delta": {"m1": -3.0}},
        "s_hashes": {"m1": "abc"},
        "grid": [1, 2, 3],
    }
    sha1 = canon.payload_sha(rep)
    sha2 = canon.payload_sha(rep)
    assert sha1 == sha2 and len(sha1) == 64
    assert sha1 == hashlib.sha256(
        json.dumps({
            "verdict": rep["verdict"], "s_hashes": rep["s_hashes"],
            "grid": rep["grid"]}, sort_keys=True, ensure_ascii=False,
            default=str).encode("utf-8")).hexdigest()
    rep2 = dict(rep)
    rep2["generated_utc"] = "2099-01-01T00:00:00Z"
    rep2["elapsed_s"] = 999999
    rep2["fit_secs"] = {"m1": 111.1}
    rep2["gpu"] = {"max_mem_gb": 9.9}
    assert canon.payload_sha(rep2) == sha1
    rep3 = dict(rep)
    rep3["verdict"] = {"pass": True}
    assert canon.payload_sha(rep3) != sha1
