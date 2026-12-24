"""B6 — тесты модуля ``nn_robot.models.bm_b6_loss`` + канон-скрипта
``scripts/diag/bm_b6_20261223.py`` (PLAN-20261221u, волна B6, пре-рег T-20261221-77;
EXP-20261221-007).  CPU, synthetic-фикстуры, БЕЗ полного датасета (только manifest.json),
без сети/GPU (fail-fast тестируется моком), <=12 тестов.

Что проверяем (критерии пре-рега + RULES 7, ADR-0043):
1) CUDA fail-fast (RULES 6) для B6; cpu явно разрешён; неизвестный device — ValueError;
2) белый список вариантов + запрет variant='control' в fit_predict_b6 (контроль — через M0b);
3) slot_softmax_weights: математика (Σ|w|≈1/слот, центрирование, детерминизм byte-identical);
4) b6_ev_loss: slot_ev = Σ(w·r) − cost·Σ|w| на ручном примере;
5) spo_plus_term: конечен, z_star — detach (нет градиента), z_hat дифференцируем;
6) cvar_penalty: среднее худших α-месяцев; fallback на среднее при < минимума месяцев;
7) event_weight_rows: α=0 → ones; α>0 → 1+α|r|/σ (детерминизм);
8) gate_fold_stats/gate_standardize: статистики только train-фолда, детерминизм, z-score;
9) MoEMultitask: формы голов, Σ mix = 1, конечность, размер параметров < 1.2M;
10) fit_predict_b6 (CPU, 'ev', 1 сид/1 эпоха): детерминизм byte-identical + финитность + зависимость;
11) fit_predict_b6: ev_moe без gate / ev_cvar без slot_to_month / control — ValueError;
12) канон-скрипт: guard n_test=0 / VAL_END / payload a3df12aa / Δ-порог 3 бп / cost 14.5 / варианты.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import nn_robot.models.bm_b6_loss as b6  # noqa: E402
from nn_robot.models import bm_m0_baseline as m0  # noqa: E402

SCRIPT = (ROOT / "scripts" / "diag" / "bm_b6_20261223.py").read_text(
    encoding="utf-8")
RNG = np.random.default_rng(0)


def _load_canon():
    sys.path.insert(0, str(ROOT / "scripts" / "diag"))
    return importlib.import_module("bm_b6_20261223")


def _mini(n: int, n_slots: int = 6, n_feat: int = 32):
    """Synthetic (N, F) X + slot ids (детерминированно)."""
    X = RNG.normal(size=(n, n_feat)).astype(np.float32)
    slot_of = np.sort(np.repeat(np.arange(n_slots), (n + n_slots - 1) // n_slots))[:n]
    slot_of = np.asarray(slot_of, dtype=np.int64)
    return X, slot_of


def _mini_y(n: int, slot_of: np.ndarray):
    """Таргеты B6 (NaN-preserving): ev z-скор, ret сырой, aux-головы, event-веса."""
    y_ev = np.where(RNG.random(n) < 0.85, RNG.normal(size=n), np.nan).astype(np.float32)
    ret = np.where(np.isfinite(y_ev), RNG.normal(scale=0.02, size=n), np.nan).astype(np.float32)
    bar = np.where(np.isfinite(y_ev),
                   RNG.integers(0, 3, size=n).astype(np.float32), np.nan)
    mag = np.where(np.isfinite(y_ev),
                   RNG.integers(0, 2, size=n).astype(np.float32), np.nan)
    dir_ = np.where(np.isfinite(y_ev),
                    RNG.integers(0, 2, size=n).astype(np.float32), np.nan)
    ew = b6.event_weight_rows(np.abs(ret), float(np.nanstd(ret)), 1.0)
    return {"ev": y_ev, "ret": ret, "barrier": bar, "magnitude": mag,
            "direction": dir_, "ew": ew}


# --------------------------------------------------------------------------- #
# 1. CUDA fail-fast (RULES 6)
# --------------------------------------------------------------------------- #

def test_cuda_failfast_and_cpu_explicit(monkeypatch):
    monkeypatch.setattr(b6, "b6_cuda_guard",
                        lambda: (_ for _ in ()).throw(RuntimeError("no cuda")))
    for dev in ("gpu", "cuda"):
        with pytest.raises(RuntimeError):
            b6.torch_device(dev)
    assert b6.torch_device("cpu") == "cpu"
    with pytest.raises(ValueError):
        b6.torch_device("quantum")


# --------------------------------------------------------------------------- #
# 2. белый список вариантов + контроль не в fit_predict_b6
# --------------------------------------------------------------------------- #

def test_variant_whitelist_and_control_rejected():
    assert set(b6.VARIANTS) == {"control", "ev", "spo", "ev_cvar", "ev_event", "ev_moe"}
    n = 96
    X, slot_of = _mini(n, n_slots=4)
    y = _mini_y(n, slot_of)
    tr = np.arange(0, 72); pr = np.arange(72, n)
    with pytest.raises(ValueError):
        b6.fit_predict_b6(X, tr=tr, pr=pr, y=y, slot_of=slot_of, gate=None,
                          slot_to_month=None, variant="m9", device="cpu",
                          n_epochs=1, batch_rows=32)
    with pytest.raises(ValueError):
        b6.fit_predict_b6(X, tr=tr, pr=pr, y=y, slot_of=slot_of, gate=None,
                          slot_to_month=None, variant="control", device="cpu",
                          n_epochs=1, batch_rows=32)


# --------------------------------------------------------------------------- #
# 3. slot_softmax_weights: математика + детерминизм
# --------------------------------------------------------------------------- #

def test_slot_softmax_weights_math_determinism():
    torch.manual_seed(0)
    s = torch.tensor([0.5, -0.2, 0.9, 0.1, -1.0, 0.3], dtype=torch.float32)
    r = torch.tensor([0.01, -0.02, 0.03, -0.01, 0.02, -0.03], dtype=torch.float32)
    g = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64)
    w = b6.slot_softmax_weights(s, g, 2, tau=0.5, kappa=4.0, center=True)
    # центрирование: внутри слота mean(s_c) = 0
    means = torch.tensor([0.4, 0.4, 0.4, -0.2, -0.2, -0.2], dtype=torch.float32)
    w2 = b6.slot_softmax_weights(s, g, 2, tau=0.5, kappa=4.0, center=True)
    assert torch.equal(w, w2)                     # детерминизм
    assert w.shape == (6,) and torch.isfinite(w).all()
    # знак совпадает с sign(s − mean_slot) (мягкая аппроксимация)
    assert torch.equal(torch.sign(w), torch.sign(s - means))
    # при больших |s_c|·κ softsign(κ)≈sign → Σ|w|≈1 на слот (здесь κ=4: (0.8, 1.0])
    ws = torch.tensor([w[0].abs() + w[1].abs() + w[2].abs(),
                       w[3].abs() + w[4].abs() + w[5].abs()])
    assert bool((ws > 0.8).all()) and bool((ws <= 1.0 + 1e-6).all())


# --------------------------------------------------------------------------- #
# 4. b6_ev_loss: slot_ev = Σ(w·r) − cost·Σ|w|
# --------------------------------------------------------------------------- #

def test_b6_ev_loss_manual():
    # один слот из 3 строк; детерминированные w (жёсткий tau -> мягкий top-1)
    s = torch.tensor([3.0, -3.0, 0.0], dtype=torch.float32)
    r = torch.tensor([0.01, -0.02, 0.005], dtype=torch.float32)
    g = torch.tensor([0, 0, 0], dtype=torch.int64)
    w = b6.slot_softmax_weights(s, g, 1, tau=0.5, kappa=50.0, center=False).detach()
    slot_ev = b6.b6_ev_loss(s, r, g, 1, tau=0.5, cost_rt=0.00145,
                            kappa=50.0, center=False)
    calc = float((w * r).sum()) - 0.00145 * float(w.abs().sum())
    assert slot_ev.shape == (1,)
    assert float(slot_ev[0]) == pytest.approx(calc, abs=1e-5)
    # event-взвешивание: w_i→w_i·ew_i в numerator и cost|w|
    ew = torch.tensor([2.0, 1.0, 0.5], dtype=torch.float32)
    se_ew = b6.b6_ev_loss(s, r, g, 1, tau=0.5, cost_rt=0.00145,
                          kappa=50.0, center=False, ew=ew)
    calc_ew = float((w * ew * r).sum()) - 0.00145 * float((w * ew).abs().sum())
    assert float(se_ew[0]) == pytest.approx(calc_ew, abs=1e-5)


# --------------------------------------------------------------------------- #
# 5. SPO+: конечен, z_star detach, z_hat дифференцируем
# --------------------------------------------------------------------------- #

def test_spo_plus_term_grad_flow():
    s = torch.tensor([0.5, -0.2, 0.9, 0.1, -1.0, 0.3], dtype=torch.float32,
                     requires_grad=True)
    r = torch.tensor([0.01, -0.02, 0.03, -0.01, 0.02, -0.03], dtype=torch.float32)
    g = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64)
    loss = b6.spo_plus_term(s, r, g, 2, tau=0.5, k=5, ev_w=100.0)
    assert torch.isfinite(loss).item()
    loss.backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()
    assert float(s.grad.abs().sum()) > 0
    # детерминизм
    loss2 = b6.spo_plus_term(s.detach().clone().requires_grad_(True), r, g, 2,
                             tau=0.5, k=5, ev_w=100.0)
    assert float(loss.item()) == pytest.approx(float(loss2.item()), abs=1e-6)


# --------------------------------------------------------------------------- #
# 6. CVaR-пенальти
# --------------------------------------------------------------------------- #

def test_cvar_penalty():
    # реальный CVaR-путь (>= CVAR_MIN_MONTHS месяцев)
    months = torch.tensor([-5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0,
                           3.0, 4.0, 5.0, 6.0], dtype=torch.float32)
    have = torch.ones(12, dtype=torch.bool)
    c5 = b6.cvar_penalty(months, have, alpha=0.05)   # 1 худший -> -5
    assert float(c5) == pytest.approx(-5.0)
    c25 = b6.cvar_penalty(months, have, alpha=0.25)  # 3 худших -> mean(-5,-4,-3) = -4
    assert float(c25) == pytest.approx(-4.0)
    # мало месяцев -> fallback на среднее
    little = torch.tensor([1.0, 2.0], dtype=torch.float32)
    assert float(b6.cvar_penalty(little, torch.ones(2, dtype=torch.bool))) == \
        pytest.approx(1.5)
    # месяцы без данных исключаются: m = months[2..11] = [-3..6] (10 >= min);
    # alpha=0.25 -> 2 худших -> mean(-3, -2) = -2.5
    have3 = torch.tensor([False] * 2 + [True] * 10, dtype=torch.bool)
    assert float(b6.cvar_penalty(months, have3, alpha=0.25)) == pytest.approx(-2.5)
    # --- cvar_rank_weights (lagged-rank мягкий CVaR; detached) -----------------
    w5 = b6.cvar_rank_weights(months, have, alpha=0.05)    # 1 худший
    assert torch.allclose(w5, torch.tensor([1.0] + [0.0] * 11))
    w25 = b6.cvar_rank_weights(months, have, alpha=0.25)   # 3 худших, вес 1/3
    assert torch.allclose(w25[0:3], torch.full((3,), 1.0 / 3.0))
    assert float(w25[3:].sum()) == 0.0 and float(w25.sum()) == pytest.approx(1.0)
    assert not w25.requires_grad                           # detached
    wu = b6.cvar_rank_weights(torch.tensor([1.0, 2.0]), torch.ones(2, dtype=torch.bool))
    assert torch.allclose(wu, torch.full((2,), 0.5))       # мало месяцев -> равномерно
    w_h = b6.cvar_rank_weights(months, have3, alpha=0.25)  # 2 худших из [-3..6]
    assert torch.allclose(w_h, torch.tensor([0.0] * 2 + [0.5, 0.5] + [0.0] * 8))


# --------------------------------------------------------------------------- #
# 7. event-веса
# --------------------------------------------------------------------------- #

def test_event_weight_rows():
    a = np.abs(np.array([0.0, 0.058, 0.29, np.nan]))
    w0 = b6.event_weight_rows(a, 0.058, 0.0)
    w3 = b6.event_weight_rows(a, 0.058, 3.0)
    assert np.allclose(w0, 1.0)
    # 1 + 3·(|r|/0.058): |0.058|/0.058 = 1 -> 4; |0.29|/0.058 = 5 -> 16; NaN -> 1
    assert np.allclose(w3, np.array([1.0, 4.0, 16.0, 1.0]))
    assert np.array_equal(w3, b6.event_weight_rows(a, 0.058, 3.0))  # детерминизм
    assert np.allclose(b6.event_weight_rows(a, np.nan, 3.0), np.ones(4))  # σ fallback


# --------------------------------------------------------------------------- #
# 8. gate-статистики: только train-фолд, детерминизм, z-score
# --------------------------------------------------------------------------- #

def test_gate_fold_stats_standardize():
    gx = np.concatenate([np.full((50, 3), 0.0), np.full((50, 3), 10.0)]).astype(np.float32)
    tr = np.arange(50)
    stats = b6.gate_fold_stats(gx, tr)
    assert np.allclose(stats["mean"], 0.0)
    gz = b6.gate_standardize(gx, stats)
    assert np.allclose(gz[:50], 0.0)          # train среднее -> 0 (std train=0 -> 1)
    assert np.allclose(gz[50:], 10.0)
    tr2 = np.arange(50, 100)
    stats2 = b6.gate_fold_stats(gx, tr2)
    assert np.allclose(stats2["mean"], 10.0)  # только train-фолд
    assert np.array_equal(b6.gate_fold_stats(gx, tr)["mean"],
                          b6.gate_fold_stats(gx, tr)["mean"])  # детерминизм


# --------------------------------------------------------------------------- #
# 9. MoE: формы, Σmix=1, конечность, размер
# --------------------------------------------------------------------------- #

def test_moe_shapes_and_mix():
    B = 12
    net = b6.MoEMultitask(32, n_expert=3, n_gate=3)
    net.eval()
    with torch.no_grad():
        x = torch.from_numpy(RNG.normal(size=(B, 32)).astype(np.float32))
        g = torch.from_numpy(RNG.normal(size=(B, 3)).astype(np.float32))
        bar, mg, d, ev, mix, ent = net(x, g)
    assert bar.shape == (B, 3) and mg.shape == (B,) and d.shape == (B,) and ev.shape == (B,)
    assert mix.shape == (B, 3)
    assert torch.allclose(mix.sum(-1), torch.ones(B), atol=1e-5)
    assert ent.item() > 0.0
    for t in (bar, mg, d, ev, ent):
        assert torch.isfinite(t).all()
    assert sum(p.numel() for p in net.parameters()) < 1_200_000


# --------------------------------------------------------------------------- #
# 10. fit_predict_b6 CPU: детерминизм + финитность (вариант 'ev')
# --------------------------------------------------------------------------- #

def test_fit_predict_b6_deterministic_cpu():
    n = 240
    X, slot_of = _mini(n, n_slots=6, n_feat=32)
    tr = np.flatnonzero(slot_of < 5).astype(np.int64)
    pr = np.flatnonzero(slot_of == 5).astype(np.int64)
    y = _mini_y(n, slot_of)
    stm = np.zeros(int(slot_of.max()) + 1, dtype=np.int64)
    cfg = {"tau": 1.0}

    def run():
        sc, mt = b6.fit_predict_b6(X, tr=tr, pr=pr, y=y, slot_of=slot_of,
                                   gate=None, slot_to_month=stm, variant="ev",
                                   seeds=(7,), device="cpu", n_epochs=1,
                                   batch_rows=64, cfg=cfg)
        return sc

    s1 = run()
    s2 = run()
    assert s1.shape == (len(pr),)
    assert np.array_equal(np.nan_to_num(s1), np.nan_to_num(s2))   # seed lock
    assert np.isfinite(s1).all()
    assert np.nan_to_num(s1).std() > 1e-8                         # зависит от признаков


# --------------------------------------------------------------------------- #
# 11. missing-аргументы / контроль
# --------------------------------------------------------------------------- #

def test_fit_predict_b6_missing_args():
    n = 96
    X, slot_of = _mini(n, n_slots=4)
    y = _mini_y(n, slot_of)
    tr = np.arange(0, 72); pr = np.arange(72, n)
    with pytest.raises(ValueError):
        b6.fit_predict_b6(X, tr=tr, pr=pr, y=y, slot_of=slot_of, gate=None,
                          slot_to_month=None, variant="ev_moe",
                          device="cpu", n_epochs=1, batch_rows=32)
    with pytest.raises(ValueError):
        b6.fit_predict_b6(X, tr=tr, pr=pr, y=y, slot_of=slot_of, gate=None,
                          slot_to_month=None, variant="ev_cvar",
                          device="cpu", n_epochs=1, batch_rows=32)


# --------------------------------------------------------------------------- #
# 12. канон-скрипт: guard (n_test=0 / VAL_END / payload / порог / cost / варианты)
# --------------------------------------------------------------------------- #

def test_manifest_n_test_zero():
    man_path = ROOT / "data/processed/datasets/df-b1-20261221" / "manifest.json"
    if man_path.exists():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        assert int(man["n_test"]) == 0
        assert man["params"]["targets"]["cost_bp_rt"] == 14.5
    assert "n_test" in SCRIPT and "AssertionError" in SCRIPT
    assert "VAL_END" in SCRIPT and "2025-04-24" in SCRIPT
    assert "a3df12aa3860" in SCRIPT          # manifest df-b1 immutable
    assert "DELTA_TARGET_BP" in SCRIPT and "3.0" in SCRIPT   # Δ ≥ +3 бп
    assert "14.5" in SCRIPT and "COST_RT_BP" in SCRIPT       # cost RT
    assert "control" in SCRIPT and "ev_cvar" in SCRIPT and "ev_moe" in SCRIPT
    assert "fit_predict_m0b" in SCRIPT       # контроль — байт-канон M0b
    assert "canon == RERUN" in SCRIPT or "канон" in SCRIPT
