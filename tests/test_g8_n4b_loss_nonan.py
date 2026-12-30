"""Регресс-тест N4b (PLAN-20261230): ``loss_batch`` не даёт NaN при таргетах с NaN.

Почему тест важен: ``(lq * fm).sum()`` по IEEE считает ``NaN * 0 = NaN`` — одна
NaN-позиция (y = NaN в Y-матрицах) отравляла всю сумму → ``loss = NaN`` →
``eval_stop_loss = NaN`` → ``NaN < inf`` всегда False → **early stopping был мёртв**
(``best_stop_loss = Infinity`` на всех фолдах, всегда бралась финальная эпоха).
Числа N4b первого прогона с таким инструментом аннулированы (RULES §4: инструмент
врал → ремонт + регресс-тест + пересчёт). Здесь — фикс: ``torch.where(fm, lq, 0)``.

CPU-only, без сети/GPU, <1 с.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "scripts/diag/g8_n4b_train_eval_20261230.py"


def _load():
    spec = importlib.util.spec_from_file_location(
        "g8_n4b_train_eval_20261230", str(HARNESS))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_loss_batch_finite_with_nan_y() -> None:
    m = _load()
    torch.manual_seed(0)
    B, M = 4, 16
    y = torch.randn(B, M)
    y[0, 3] = float("nan")             # NaN-таргет (как в Y-матрицах)
    y[2, (5, 9)] = float("nan")
    out = {
        "point": torch.randn(B, M, requires_grad=True),
        "q10": torch.randn(B, M, requires_grad=True),
        "q50": torch.randn(B, M, requires_grad=True),
        "q90": torch.randn(B, M, requires_grad=True),
    }
    hp = {"lam_q": 1.0, "lam_t": 0.5}
    total, comps = m.loss_batch(out, y, hp, None, None, None)
    assert torch.isfinite(total).item(), f"total loss NaN: {total}"
    for k in ("rank", "pinball", "turnover"):
        assert torch.isfinite(torch.tensor(comps[k])).item(), f"{k} NaN: {comps[k]}"
    total.backward()
    for k in out:
        g = out[k].grad
        assert g is not None and torch.isfinite(g).all().item(), f"grad {k} NaN"


def test_loss_batch_finite_with_turnover() -> None:
    """С turnover (prev_points) лосс тоже конечен, в т.ч. при NaN-позициях prev."""
    m = _load()
    torch.manual_seed(1)
    B, M = 2, 8
    y = torch.randn(B, M)
    y[0, 2] = float("nan")
    out = {
        "point": torch.randn(B, M, requires_grad=True),
        "q10": torch.randn(B, M, requires_grad=True),
        "q50": torch.randn(B, M, requires_grad=True),
        "q90": torch.randn(B, M, requires_grad=True),
    }
    prev = torch.randn(B, M)
    cur = out["point"].detach()
    turn_ok = torch.isfinite(cur)
    hp = {"lam_q": 1.0, "lam_t": 0.5}
    total, comps = m.loss_batch(out, y, hp, prev, cur, turn_ok)
    assert torch.isfinite(total).item(), f"total loss NaN: {total}"
    assert torch.isfinite(torch.tensor(comps["turnover"])).item(), "turnover NaN"
