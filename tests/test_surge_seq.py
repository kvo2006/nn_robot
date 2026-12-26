"""Тесты SURGE P3 ``surge_seq`` (PLAN-20261224v, P3, пре-рег T-20261224-85 + AMEND-5).

CPU-only, быстрые (без df-c1/test-сегмента).  Покрывают контракт AMEND-5:
детерминизм фитов (fp32, byte-equal), агрегация ``aggregate_sequence``,
impute/standardize внутри (NaN->median, z~0), pairwise-CE, слот-кросс-секция,
агрегатный путь, GPU fail-fast.  Суммарно <= 12 тестов.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from nn_robot.models import hh_n1_multitask as n1m     # noqa: E402
from nn_robot.models import surge_seq as s             # noqa: E402
from nn_robot.models.hh_n1_multitask import _slot_batches, _epoch_blocks  # noqa: E402


# ---------------------------------------------------------------------------
# синтетика
# ---------------------------------------------------------------------------

def _make_seq(n_names: int = 10, n_slots: int = 8, L: int = 24, C: int = 8,
              seed: int = 7, nan_frac: float = 0.05) -> tuple:
    """Seq [N,L,C] float32 + slot_of + y_rank (finite RNG-значения)."""
    N = n_names * n_slots
    rng = np.random.default_rng(int(seed))
    Seq = rng.standard_normal(size=(N, L, C)).astype(np.float32)
    mask = rng.random((N, L, C)) < float(nan_frac)
    Seq[mask] = np.nan
    slot_of = np.repeat(np.arange(n_slots), n_names).astype(np.int64)
    y_rank = rng.standard_normal(size=N)
    return Seq, slot_of, y_rank


def _learnable_seq(n_names: int = 32, n_slots: int = 6, L: int = 24,
                   C: int = 8, seed: int = 42, scale: float = 8.0) -> tuple:
    """Seq с честно выучиваемым перслот-ранговым сигналом в последнем баре ch0."""
    N = n_names * n_slots
    rng = np.random.default_rng(int(seed))
    Seq = rng.standard_normal(size=(N, L, C)).astype(np.float32)
    latent = rng.uniform(0.2, 0.8, size=N).astype(np.float32)
    Seq[:, L - 1, 0] = (latent * 2.0 - 1.0) * float(scale)   # сильный сигнал
    slot_of = np.repeat(np.arange(n_slots), n_names).astype(np.int64)
    return Seq, slot_of, latent


# ---------------------------------------------------------------------------
# агрегация
# ---------------------------------------------------------------------------

def test_aggregate_sequence() -> None:
    """Известные значения mean/std/skew; NaN-канал -> NaN; блок-порядок каналов."""
    Seq = np.array([
        [[1.0, 2.0, 3.0], [3.0, 4.0, 6.0], [5.0, 6.0, 6.0]],
        [[np.nan, 1.0, 2.0], [np.nan, 3.0, 4.0], [np.nan, 5.0, 6.0]],
    ], dtype=np.float32)
    A = s.aggregate_sequence(Seq)
    assert A.dtype == np.float32 and A.shape == (2, 9)
    # row0, channel0 = [1,3,5]: mean 3, std=sqrt(8/3), skew 0
    assert A[0, 0] == pytest.approx(3.0, abs=1e-5)
    assert A[0, 3] == pytest.approx(np.sqrt(8.0 / 3.0), abs=1e-5)
    assert A[0, 6] == pytest.approx(0.0, abs=1e-6)
    # row0, channel2 = [3,6,6]: mean 5, std sqrt(2), skew -0.7071
    assert A[0, 2] == pytest.approx(5.0, abs=1e-5)
    assert A[0, 8] == pytest.approx(-0.70710678, abs=1e-4)
    # row1 channel0 — все NaN -> NaN во всех трёх статистиках
    assert np.isnan(A[1, 0]) and np.isnan(A[1, 3]) and np.isnan(A[1, 6])
    assert A[1, 1] == pytest.approx(3.0, abs=1e-5)
    assert A[1, 4] == pytest.approx(np.sqrt(8.0 / 3.0), abs=1e-5)
    # shape / блок-порядок mean(0..7), std(8..15), skew(16..23), 8 каналов
    S2, _, _ = _make_seq(n_names=6, n_slots=4, L=16, C=8, seed=1)
    B = s.aggregate_sequence(S2)
    assert B.shape == (len(S2), 24) and B.dtype == np.float32
    for i in range(len(S2)):
        for c in range(8):
            if np.isnan(B[i, c]):
                assert np.isnan(B[i, c + 8]) and np.isnan(B[i, c + 16])
    finite = np.isfinite(B[:, 8:16])
    assert np.all(B[:, 8:16][finite] >= 0.0)


# ---------------------------------------------------------------------------
# impute/standardize внутри (хелперы)
# ---------------------------------------------------------------------------

def test_seq_impute_z_no_nan_and_zmean() -> None:
    Seq, slot_of, y = _make_seq(n_names=10, n_slots=8, L=24, C=8, seed=3,
                                nan_frac=0.2)
    tr_fr = np.flatnonzero(np.isfinite(y))[:70]
    stats = s._seq_stats(Seq, tr_fr)
    X = s._apply_impute_z(Seq, stats)
    assert X.dtype == np.float32 and X.shape == Seq.shape
    assert np.all(np.isfinite(X)), "после impute+z не должно быть NaN"
    # z по финитным train-ячейкам: mean ~ 0, std ~ 1 (канал-за-каналом)
    fin_tr = np.isfinite(Seq[tr_fr])
    for c in range(Seq.shape[2]):
        m = fin_tr[:, :, c]
        assert m.any(), "канал без финитных значений в тестовом блоке"
        vals = X[tr_fr][:, :, c][m]
        assert abs(float(vals.mean())) < 1e-3
        assert abs(float(vals.std()) - 1.0) < 1e-2
    # полностью-NaN строка -> после impute конечный (median), не NaN
    Seq2 = Seq.copy()
    Seq2[0, :, :] = np.nan
    X2 = s._apply_impute_z(Seq2, stats)
    assert np.all(np.isfinite(X2[0]))


def test_agg_impute_z2_no_nan() -> None:
    Seq, _, _ = _make_seq(n_names=8, n_slots=6, L=20, C=8, seed=5, nan_frac=0.3)
    Agg = s.aggregate_sequence(Seq)
    tr_fr = np.arange(len(Agg))[:40]
    stats = s._agg_stats(Agg, tr_fr)
    Z = s._apply_impute_z2(Agg, stats)
    assert Z.shape == Agg.shape and Z.dtype == np.float32
    assert np.all(np.isfinite(Z))
    for j in range(Agg.shape[1]):
        assert abs(float(Z[tr_fr, j].mean())) < 1e-3


# ---------------------------------------------------------------------------
# детерминизм и shape sequence-фитов
# ---------------------------------------------------------------------------

def test_fit_predict_xlstm_shape_finite() -> None:
    Seq, slot, y = _make_seq(n_names=10, n_slots=8, L=24, C=8, seed=11)
    n = len(Seq)
    hp = {"d": 8, "lr": 1e-3, "epochs": 2}
    pred, meta = s.fit_predict_xlstm_rank(
        Seq[:70], y[:70], slot[:70], Seq[70:], hp, seeds=(7,),
        device="cpu", slot_of_pr=slot[70:])
    assert pred.shape == (n - 70,)
    assert np.all(np.isfinite(pred))
    assert meta["backbone"] == "xlstm"
    assert meta["seeds"] == (7,)
    assert meta["device"] == "cpu"


def test_xlstm_determinism() -> None:
    # слот-выровненный чистый сплит (целые слоты train/predict), d=16
    Seq, slot, y = _make_seq(n_names=10, n_slots=9, L=24, C=8, seed=13)
    hp = {"d": 16, "lr": 3e-3, "epochs": 2}
    kw = dict(Seq_tr=Seq[:70], y_rank_tr=y[:70], slot_of_tr=slot[:70],
              hp=hp, seeds=(7,), device="cpu", slot_of_pr=slot[70:])
    p1, _ = s.fit_predict_xlstm_rank(Seq_pr=Seq[70:], **kw)
    p2, _ = s.fit_predict_xlstm_rank(Seq_pr=Seq[70:], **kw)
    assert np.all(np.isfinite(p1))
    assert np.array_equal(p1, p2), "xLSTM фит не байт-детерминирован (fp32)"


def test_mamba_fit_and_determinism() -> None:
    Seq, slot, y = _make_seq(n_names=10, n_slots=9, L=24, C=8, seed=17)
    hp = {"d": 16, "lr": 3e-3, "epochs": 2}
    kw = dict(Seq_tr=Seq[:70], y_rank_tr=y[:70], slot_of_tr=slot[:70],
              hp=hp, seeds=(7,), device="cpu", slot_of_pr=slot[70:])
    p1, meta1 = s.fit_predict_mamba_rank(Seq_pr=Seq[70:], **kw)
    p2, _ = s.fit_predict_mamba_rank(Seq_pr=Seq[70:], **kw)
    assert p1.shape == (len(Seq) - 70,)
    assert np.all(np.isfinite(p1))
    assert meta1["backbone"] == "mamba"
    assert np.array_equal(p1, p2), "Mamba фит не байт-детерминирован (fp32)"


# ---------------------------------------------------------------------------
# pairwise loss + обучаемость
# ---------------------------------------------------------------------------

def test_pairwise_loss_wrong_vs_right() -> None:
    from nn_robot.models.surge_model import _rank_pairwise_loss
    rows = torch.tensor([0, 1])
    pairs = torch.tensor([[0, 1]])
    t_rank = torch.tensor([5.0, 2.0])                 # строка 0 имеет ранг выше
    wrong_logits = torch.tensor([-10.0, 10.0])        # модель перевернула ранг
    right_logits = torch.tensor([10.0, -10.0])
    lw = float(_rank_pairwise_loss(wrong_logits, pairs, rows, t_rank))
    lr = float(_rank_pairwise_loss(right_logits, pairs, rows, t_rank))
    assert lr < 1e-6, f"правильный порядок должен давать ~0 loss, got {lr}"
    assert lw > lr, "неправильный порядок должен иметь БОЛЬШУЮ pairwise-CE"


def test_rank_learning_end_to_end() -> None:
    """Модель выучивает перслот-ранговый сигнал: train-IC заметно > 0."""
    Seq, slot, y = _learnable_seq(n_names=32, n_slots=6, L=24, C=8, seed=42)
    hp = {"d": 16, "lr": 3e-3, "epochs": 8}
    pred, _ = s.fit_predict_xlstm_rank(
        Seq, y, slot, Seq, hp, seeds=(7,), device="cpu", slot_of_pr=slot)
    ic = s.slot_rank_ic(pred, y, slot, min_names=20)
    assert ic > 0.5, f"тренируемый ранг не выучен: train per-slot IC = {ic:.3f}"


# ---------------------------------------------------------------------------
# GPU fail-fast
# ---------------------------------------------------------------------------

def test_gpu_fail_fast_seq_and_agg(monkeypatch) -> None:
    monkeypatch.setattr(n1m, "cuda_available_torch", lambda: False)
    Seq, slot, y = _make_seq(n_names=10, n_slots=8, L=12, C=8, seed=19)
    hp = {"d": 16, "lr": 1e-3, "epochs": 1}
    with pytest.raises(RuntimeError, match="CUDA"):
        s.fit_predict_xlstm_rank(Seq[:64], y[:64], slot[:64], Seq[64:], hp,
                                 seeds=(7,), device="gpu")
    with pytest.raises(RuntimeError, match="CUDA"):
        s.fit_predict_mamba_rank(Seq[:64], y[:64], slot[:64], Seq[64:], hp,
                                 seeds=(7,), device="gpu")
    Agg = s.aggregate_sequence(Seq)
    with pytest.raises(RuntimeError, match="CUDA"):
        s.fit_predict_aggregate_rank(Agg[:64], y[:64], slot[:64], Agg[64:],
                                     {"n_epochs": 1, "lr": 1e-3, "dropout": 0.0},
                                     seeds=(7,), device="gpu")


# ---------------------------------------------------------------------------
# агрегатный путь
# ---------------------------------------------------------------------------

def test_aggregate_rank_fit() -> None:
    Seq, slot, y = _make_seq(n_names=10, n_slots=8, L=24, C=8, seed=23,
                             nan_frac=0.3)
    Agg = s.aggregate_sequence(Seq)
    Agg = Agg.astype(np.float32)
    # внесём целиком нефинитный столбец в train (нет финитных значений)
    Agg[:70, 0] = np.nan
    hp = {"n_epochs": 2, "lr": 1e-3, "dropout": 0.0}
    pred, meta = s.fit_predict_aggregate_rank(
        Agg[:70], y[:70], slot[:70], Agg[70:], hp, seeds=(7,), device="cpu")
    assert pred.shape == (len(Seq) - 70,)
    assert np.all(np.isfinite(pred))
    assert meta["input"] == "aggregate-sequence (mean/std/skew, C*3)"
    assert meta["device"] == "cpu"
    # детерминизм агрегатного пути
    p2, _ = s.fit_predict_aggregate_rank(
        Agg[:70], y[:70], slot[:70], Agg[70:], hp, seeds=(7,), device="cpu")
    assert np.array_equal(pred, p2)


# ---------------------------------------------------------------------------
# вложенный выбор hp (протокол AMEND-4 п.3; val не читается)
# ---------------------------------------------------------------------------

def test_select_hyperparams_cpu(monkeypatch) -> None:
    monkeypatch.setattr(s, "MIN_NAMES", 2)          # маленькие слоты в тесте
    n_names, n_slots, L, C = 5, 140, 8, 8
    Seq, slot, y = _make_seq(n_names=n_names, n_slots=n_slots, L=L, C=C,
                             seed=29, nan_frac=0.1)
    tr = np.arange(len(Seq))
    val = np.array([0])                              # валидируется, не читается
    grid = {"d": [16], "lr": [1e-3], "epochs": [1]}  # 1 комбо -> быстрый тест
    for fn, name in ((s.select_xlstm_hyperparams, "xlstm"),
                     (s.select_mamba_hyperparams, "mamba")):
        hp, rep = fn(Seq, y, slot, tr, val, device="cpu", grid=grid,
                     seed=20261225)
        assert set(hp) == {"d", "lr", "epochs"}
        assert rep["method"] == name
        assert rep["n_candidates"] == 1
        assert np.isfinite(rep["best_ic"])
        assert rep["seed"] == 20261225
        # выбранный hp реально применим к predict
        pred, meta = (s.fit_predict_xlstm_rank if name == "xlstm"
                      else s.fit_predict_mamba_rank)(
            Seq[:100], y[:100], slot[:100], Seq[100:108], hp,
            seeds=(7,), device="cpu", slot_of_pr=slot[100:108])
        assert pred.shape == (8,) and np.all(np.isfinite(pred))


# ---------------------------------------------------------------------------
# слот-батчер (пары/блоки — мотивация _slot_batches, интеграция)
# ---------------------------------------------------------------------------

def test_slot_batches_pairwise_blocks() -> None:
    """Перслот-батчи из блоков дают пары соседних строк одного слота."""
    slot_of = np.repeat(np.arange(3), 4).astype(np.int64)
    tr_fr = np.arange(len(slot_of))
    rng = np.random.default_rng(1)
    blocks = _epoch_blocks(tr_fr, slot_of, rng)
    batches = list(_slot_batches(blocks, 8))
    assert batches
    for rows, pairs in batches:
        assert pairs is not None and len(pairs) >= 1
        srt = slot_of[rows]
        assert np.all(np.diff(srt) >= 0), "пары внутри одного слота"
        for (i, j) in pairs:
            assert slot_of[rows[i]] == slot_of[rows[j]]
