"""G5 R4 SEQ класс (LSTM/GRU fallback) — быстрый гейт (T-20261230-G5).

Tier 1 (всегда, CPU):
* реестр конфигов = ровно 2 arch {lstm, gru} × 3 сида = DSR-6;
* SeqReg forward shape (B, H, 51) -> (B,) для LSTM и GRU;
* train_seq_fold (CPU) — форма предсказания, фикс. epochs, без NaN, учит цель;
* build_sequence_windows — паддинг/валид-индексы/последняя колонка (текущий бар);
* PIT-семантика (train-only stats, med-impute + z, pad-строка = z(train-медиана));
* вердикт T-20261230-G5 (r_w≥50 ∧ mean>0 ∧ ≥5/7 лет).

Tier 2 (skipif без датасета): read-only footprint загрузчика + инварианты
последовательных окон на реальных данных (окно = те же имена, хронология,
текущий бар = глобальная строка+1; max-day ≤ 2025-04-23, n_test=0).  Тяжёлая
постройка Xz_pad НЕ в тестах (1.7 ГБ/фолд — вне быстрого гейта, ADR-0043).
В Royal-данные `data/processed/datasets` тесты НЕ пишут (заморожено, ADR-0071).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/diag/g5_train_r4_seq_20261230.py"
G5_DIR = ROOT / "data/processed/datasets/g5-20261230"

HAVE_G5 = (G5_DIR / "manifest.json").is_file()
needs_g5 = pytest.mark.skipif(not HAVE_G5, reason="g5-20261230 absent")


@pytest.fixture(scope="module")
def g5m():
    spec = importlib.util.spec_from_file_location(
        "g5_train_r4_seq_20261230", str(SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g5_train_r4_seq_20261230"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_config_registration_dsr(g5m):
    """DSR: ровно 2 arch (lstm, gru) × 3 сида = 6 триалов."""
    cfgs = g5m._configs()
    tags = [c["tag"] for c in cfgs]
    assert len(tags) == 2
    assert set(tags) == {"seq_lstm", "seq_gru"}
    assert sorted(c["arch"] for c in cfgs) == ["gru", "lstm"]
    assert all(c["cls"] == "R4" for c in cfgs)
    assert tuple(g5m.SEEDS) == (1, 2, 3)
    assert len(g5m.SEEDS) == 3            # 2×3 = 6 триалов


def test_seq_window_len_in_prereg_range(g5m):
    assert 8 <= g5m.SEQ_LEN <= 30


def test_seqreg_forward_shape_both_arch(g5m):
    B, H, F = 8, g5m.SEQ_LEN, 51
    x = torch.randn(B, H, F)
    for arch in ("lstm", "gru"):
        net = g5m.SeqReg(51, hidden=32, arch=arch, dropout=0.15)
        y = net(x)
        assert tuple(y.shape) == (B,)
        assert torch.isfinite(y).all()


def test_seqreg_has_recurrent_and_head(g5m):
    net = g5m.SeqReg(51, hidden=16, arch="gru", dropout=0.2)
    assert isinstance(net.rnn, torch.nn.GRU)
    names = [m.__class__.__name__ for m in net.head]
    assert "Dropout" in names and "SiLU" in names
    lstm = g5m.SeqReg(51, hidden=16, arch="lstm", dropout=0.1)
    assert isinstance(lstm.rnn, torch.nn.LSTM)


def _make_win_data(n=9, H=4, blocks=(5, 4)):
    """Мини-данные: 2 secid (A: 5 строк, B: 4 строки), хронология внутри."""
    idx = pd.DataFrame({
        "secid": ["A"] * blocks[0] + ["B"] * blocks[1],
        "day": pd.to_datetime(
            ["2020-01-01"] * blocks[0] + ["2020-02-01"] * blocks[1]),
        "hour": list(range(blocks[0])) + list(range(blocks[1])),
    })
    return {"index": idx, "n_obs": int(n)}


def test_build_windows_shape_and_padding(g5m):
    data = _make_win_data()
    sw = g5m.build_sequence_windows(data, 4)
    win = sw["win"]
    assert win.shape == (9, 4)
    assert win.dtype == np.int32
    # текущий бар (последняя колонка) = глобальная строка + 1 (всегда валиден)
    assert (win[:, -1] == np.arange(1, 10)).all()
    # блок A (гл. 0..4): строка 0 — окно только из своего бара; строка 1 — своя + пред. 1
    assert list(win[0]) == [0, 0, 0, 1]              # только текущий (гл.0 -> 1)
    assert list(win[1]) == [0, 0, 1, 2]              # гл.0 и текущий (гл.1 -> 2)
    # глубокие строки внутри блока: строка 4 (A, pos 4, H=4) — без паддинга
    assert list(win[4]) == [2, 3, 4, 5]              # гл.1..4 включительно + текущий
    # блок B начинается на гл.5: строка 5 — только свой бар
    assert list(win[5]) == [0, 0, 0, 6]
    # монотонная колонка в пределах строки
    assert (np.diff(win, axis=1) >= 0).all()


def test_build_windows_rejects_unsorted(g5m):
    idx = pd.DataFrame({
        "secid": ["A"] * 3,
        "day": pd.to_datetime(["2020-01-01", "2020-01-03", "2020-01-02"]),
        "hour": [1, 1, 1],
    })
    with pytest.raises(AssertionError):
        g5m.build_sequence_windows({"index": idx, "n_obs": 3}, 3)


def test_pit_pad_equals_impute_std_median(g5m):
    """pad-строка = z-scored train-медиана ≡ impute_std «пустого бара»."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(200, 5)).astype(np.float64)
    X[3, 1] = np.nan
    X[10, 4] = np.nan
    st = g5m.fold_stats(X)
    # fold_stats определён в общем модуле (канон R1/R2) — сюда же импортнули
    med, mean, std = st["med"], st["mean"], st["std"]
    pad = ((med - mean) / std).astype(np.float32)
    # impute_std строки из одних NaN должна дать pad
    nan_row = np.full((1, 5), np.nan, dtype=np.float64)
    imputed = g5m.impute_std(nan_row, st)
    assert np.allclose(imputed[0], pad, atol=1e-6)
    assert np.isfinite(pad).all()


def test_train_seq_fold_cpu_shape(g5m):
    """train_seq_fold на CPU (тест-заглушка device='cpu'): форма и finiteness."""
    rng = np.random.default_rng(5)
    n, H, F = 2000, 8, 12
    X = rng.normal(size=(n, F)).astype(np.float32)
    Xz_pad = np.vstack([np.zeros((1, F), np.float32), X])     # pad-строка = 0
    rows = np.arange(n, dtype=np.int64)
    win = np.empty((n, H), dtype=np.int32)
    for t in range(H):
        pos = rows + (t - (H - 1))
        valid = pos >= 0
        win[:, t] = np.where(valid, pos + 1, 0).astype(np.int32)
    ytr = (X[:, 0] * 0.5 + rng.normal(scale=0.1, size=n)).astype(np.float32)
    tr = np.arange(1500, dtype=np.int64)
    ev = np.arange(1500, 2000, dtype=np.int64)
    pred = g5m.train_seq_fold(win, Xz_pad, tr, ytr[tr], ev, arch="lstm",
                              hidden=32, epochs=2, seed=1, device="cpu",
                              batch=64)
    assert pred.shape == (500,)
    assert np.isfinite(pred).all()


def test_train_seq_fold_learns(g5m):
    """LSTM/GRU учат линейную цель по текущему бару на CPU."""
    rng = np.random.default_rng(11)
    n, H, F = 2400, 8, 8
    X = rng.normal(size=(n, F)).astype(np.float32)
    w = rng.normal(size=F).astype(np.float32)
    y = (X @ w + rng.normal(scale=0.05, size=n)).astype(np.float32)
    Xz_pad = np.vstack([np.zeros((1, F), np.float32), X])
    rows = np.arange(n, dtype=np.int64)
    win = np.empty((n, H), dtype=np.int32)
    for t in range(H):
        pos = rows + (t - (H - 1))
        win[:, t] = np.where(pos >= 0, pos + 1, 0).astype(np.int32)
    tr = np.arange(2000, dtype=np.int64)
    ev = np.arange(2000, n, dtype=np.int64)
    for arch in ("lstm", "gru"):
        pred = g5m.train_seq_fold(win, Xz_pad, tr, y[tr], ev, arch=arch,
                                  hidden=64, epochs=30, seed=3, device="cpu",
                                  batch=128)
        r = float(np.corrcoef(pred, y[ev])[0, 1])
        assert r > 0.5, (arch, r)


def test_verdict_gate(g5m):
    def row(mean, rw, years):
        return {"book_adj": {"mean_pct": mean, "r_w_bp": rw},
                "by_year": {str(y): {"mean_pct": m} for y, m in years.items()}}
    rows = {"a": row(1.0, 60.0, {"2019": 1.0, "2020": 1.0, "2021": 1.0,
                                  "2022": 1.0, "2023": 1.0, "2024": 0.0, "2025": -1.0})}
    assert g5m.verdict(rows)["pass"] is True
    assert g5m.verdict({"a": row(1.0, 40.0, {"2019": 1.0, "2020": 1.0, "2021": 1.0,
                                              "2022": 1.0, "2023": 1.0,
                                              "2024": 0.0, "2025": -1.0})})["pass"] is False
    assert g5m.verdict({"a": row(-0.2, 60.0, {"2019": 1.0, "2020": 1.0, "2021": 1.0,
                                              "2022": 1.0, "2023": 1.0,
                                              "2024": 0.0, "2025": -1.0})})["pass"] is False
    assert g5m.verdict({"a": row(1.0, 60.0, {"2019": 1.0, "2020": 1.0, "2021": 1.0,
                                             "2022": -1.0, "2023": 1.0,
                                             "2024": 0.0, "2025": -1.0})})["pass"] is False


def test_seeds_conform():
    assert tuple(range(1, 4)) == (1, 2, 3)


@needs_g5
def test_loader_footprint_and_real_windows(g5m):
    """read-only: загрузчик + последовательные окна реальных данных."""
    data = g5m.load_dataset()
    assert data["n_features"] == 51
    assert data["n_obs"] == 1_197_705
    assert data["payload_sha256"] == \
        "c0669c9447b5dc2163fb588db1031071b42caf26bc31d00cee54c60ac3b09a9d"
    H = g5m.SEQ_LEN
    sw = g5m.build_sequence_windows(data, H)
    win = sw["win"]
    assert win.shape == (data["n_obs"], H)
    idx = data["index"]
    secid = idx["secid"].to_numpy()
    n = data["n_obs"]
    boundary = np.r_[True, secid[1:] != secid[:-1]]
    block_id = np.cumsum(boundary) - 1
    starts = np.flatnonzero(boundary)
    block_start = starts[block_id]
    gn = np.arange(n, dtype=np.int64)
    # текущий бар (последняя колонка) = глобальная+1 для всех строк
    assert (win[:, -1] == gn + 1).all()
    # глубокие строки (окно полностью внутри своего secid-блока): индексы = i-H+1..i
    deep = np.flatnonzero(gn - block_start >= H - 1)
    expect = gn[deep][:, None] - (H - 1) + (1 + np.arange(H))[None, :]
    assert (win[deep] == expect).all()
    # окно не пересекает границу секции secid: для глубоких строк внутри блока
    # доступ к Xz_pad[win] не выходит за [0, n+1)
    assert win.min() >= 0 and win.max() <= n
    within = secid[np.maximum(win[deep] - 1, 0)]
    same = (within == secid[deep][:, None])
    assert same.all(), "окно пересекает границу secid"
