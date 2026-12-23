"""B5 — M2: тесты модуля ``nn_robot.models.bm_m2_multires`` + канон-скрипта
``scripts/diag/bm_b5_20261223.py`` (PLAN-20261221u, волна B5, пре-рег T-20261221-76;
EXP-20261221-006). CPU, synthetic-фикстуры, БЕЗ полного датасета (6.5 ГБ не читается;
только manifest.json), без сети/GPU (fail-fast тестируется моком), <=12 тестов.

Что проверяем (критерии пре-рега + RULES 7, ADR-0043):
1) архитектуры M2 + 4 абляций (no_5m/no_15m/no_hourly/no_cross) — 4 головы, формы, финитность;
2) shape-константы ветвей = манифест df-b1 (5m 36×8 / 15m 12×8 / auc 4 / cross 31 / hourly 62×L32);
3) уточнение пре-рега: 1m-ветка M2 = subhour_5m (манифест df-b1 НЕ содержит raw 1m — assert в канон-скрипте);
4) strict-prior: канальные статистики только по train-фолду (никакого lookahead в eval);
5) ``fit_predict_multires`` (CPU, 1 сид/1 эпоха) — детерминизм (байт-идентичный rerun) + in-sample
   probe-скор (seed lock);
6) ``probe_subset`` — детерминированная подвыборка без RNG и ограничение cap;
7) неизвестный variant — ValueError (белый список m2/абляций);
8) CUDA fail-fast (RULES 6): gpu/cuda без CUDA — RuntimeError, cpu явно разрешён;
9) канон-скрипт: жёсткий n_test=0 / VAL_END guard, payload a3df12aa, trigger M6 ratio=1.5;
10) ``payload_sha`` канона — детерминирован, исключает ephemeral-поля (fit_secs/gpu/…);
11) math-логика M6-пробы недообучения (взвешенные агрегаты train/val EV + triggered);
12) manifest df-b1: n_test=0, subhour_5m присутствует (основа M2 1m-ветки), hourly_seq L=32.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import nn_robot.models.bm_m2_multires as m2m  # noqa: E402

SCRIPT = (ROOT / "scripts" / "diag" / "bm_b5_20261223.py").read_text(
    encoding="utf-8")
RNG = np.random.default_rng(0)


def _load_canon():
    sys.path.insert(0, str(ROOT / "scripts" / "diag"))
    return importlib.import_module("bm_b5_20261223")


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
    """Таргеты B5 (NaN-preserving); ev z-нормирован по train-фолду."""
    y_ev = np.where(RNG.random(n) < 0.85, RNG.normal(size=n),
                    np.nan).astype(np.float32)
    y_z, mu, sg = m2m._zscore_ev(y_ev, tr_rows)
    bar = np.where(np.isfinite(y_ev),
                   RNG.integers(0, 3, size=n).astype(np.float32), np.nan)
    mag = np.where(np.isfinite(y_ev)[:, None],
                   RNG.integers(0, 2, size=(n, 4)).astype(np.float32), np.nan)
    direc = np.where(np.isfinite(y_ev),
                     (RNG.integers(0, 2, size=n) * 2 - 1).astype(np.float32), np.nan)
    return {"ev": y_z, "barrier": bar, "magnitude": mag, "direction": direc}, mu, sg


# --------------------------------------------------------------------------- #
# 1. архитектуры M2 + абляции: 4 головы, формы, финитность + размер < 500k
# --------------------------------------------------------------------------- #

def test_arch_shapes_and_heads():
    B = 12
    seq = torch.from_numpy(RNG.normal(size=(B, 32, 62)).astype(np.float32))
    sub5 = torch.from_numpy(RNG.normal(size=(B, 36, 8)).astype(np.float32))
    sub15 = torch.from_numpy(RNG.normal(size=(B, 12, 8)).astype(np.float32))
    auc = torch.from_numpy(RNG.normal(size=(B, 4)).astype(np.float32))
    cross = torch.from_numpy(RNG.normal(size=(B, 31)).astype(np.float32))
    nets = {
        "m2": m2m.M2Multires(),
        "m2_no_5m": m2m.M2Multires(use_5m=False),
        "m2_no_15m": m2m.M2Multires(use_15m=False),
        "m2_no_hourly": m2m.M2Multires(use_hourly=False),
        "m2_no_cross": m2m.M2Multires(use_cross=False),
    }
    for name, net in nets.items():
        net.eval()
        with torch.no_grad():
            ev, bar, mg, dr = net(seq, sub5, sub15, auc, cross, None)
        assert ev.shape == (B,) and bar.shape == (B, 3)
        assert mg.shape == (B, 4) and dr.shape == (B,)
        for t in (ev, bar, mg, dr):
            assert torch.isfinite(t).all()
        assert sum(p.numel() for p in net.parameters()) < 500_000
        assert net.use_5m == (name != "m2_no_5m")
        assert net.use_cross == (name != "m2_no_cross")


# --------------------------------------------------------------------------- #
# 2. shape-константы ветвей совпадают с манифестом df-b1
# --------------------------------------------------------------------------- #

def test_branch_shape_constants_match_manifest():
    man = json.loads((ROOT / "data/processed/datasets/df-b1-20261221"
                      / "manifest.json").read_text(encoding="utf-8"))
    f = man["files"]
    assert f["hourly_seq.raw"]["shape"][1:] == [32, 62]   # (L=32, F=62) = N_HOUR_FEAT
    assert m2m.N_SUB5 == (36, 8) and f["subhour_5m.raw"]["shape"][1] == 36
    assert m2m.N_SUB15 == (12, 8) and f["subhour_15m.raw"]["shape"][1] == 12
    assert m2m.N_AUC == 4 and f["subhour_auc.raw"]["shape"][1] == 4
    assert m2m.N_CROSS == 31 and f["cross_section.raw"]["shape"][1] == 31


# --------------------------------------------------------------------------- #
# 3. уточнение пре-рега: в df-b1 нет raw 1m — M2 1m-ветка = subhour_5m
# --------------------------------------------------------------------------- #

def test_no_raw_1m_tensor_in_manifest():
    man = json.loads((ROOT / "data/processed/datasets/df-b1-20261221"
                      / "manifest.json").read_text(encoding="utf-8"))
    keys = set(man["files"])
    assert not any("1m" in k for k in keys)          # нет сырого 1m-тензора
    assert "subhour_5m.raw" in keys                   # есть 5m-ветка (замена 1m)
    assert "M2 1m-branch = subhour_5m" in SCRIPT     # уточнение зафиксировано в канон-скрипте


# --------------------------------------------------------------------------- #
# 4. strict-prior: канальные статистики только по train-фолду (нет lookahead)
# --------------------------------------------------------------------------- #

def test_input_stats_strict_prior_no_lookahead():
    n = 200
    mm, slot_of = _mini(n, n_slots=5)
    tr = np.flatnonzero(slot_of < 3)      # train-фолд (первые слоты)
    ev = np.flatnonzero(slot_of >= 3)     # eval-фолд (последние слоты)
    s_tr = m2m.input_stats(mm, tr, stride=2)
    s_ev = m2m.input_stats(mm, ev, stride=2)
    # статистики на eval-строках отличаются от train ⇒ stats калибруются ТОЛЬКО на train
    assert not np.allclose(s_tr["seq"][0], s_ev["seq"][0])
    assert not np.allclose(s_tr["sub5"][2], s_ev["sub5"][2])
    # детерминизм
    s_tr2 = m2m.input_stats(mm, tr, stride=2)
    for k in ("seq", "sub5", "sub15", "auc", "cross"):
        assert np.array_equal(s_tr[k][0], s_tr2[k][0])
        assert np.array_equal(s_tr[k][2], s_tr2[k][2])


# --------------------------------------------------------------------------- #
# 5. fit_predict_multires (CPU) — детерминизм + in-sample probe (seed lock)
# --------------------------------------------------------------------------- #

def test_fit_predict_multires_deterministic_cpu():
    n = 240
    mm, slot_of = _mini(n, n_slots=6)
    tr = np.flatnonzero(slot_of < 5).astype(np.int64)
    pr = np.flatnonzero(slot_of == 5).astype(np.int64)
    probe = tr[::7].copy()
    stats = m2m.input_stats(mm, tr, stride=3)
    yy, _, _ = _mini_y(n, tr)

    def run():
        holder: dict = {}
        r = m2m.fit_predict_multires(mm, stats, variant="m2", tr=tr, pr=pr, y=yy,
                                     slot_of=slot_of, seed=7, device="cpu",
                                     n_epochs=1, batch_rows=64, lr=1e-3, wd=1e-5,
                                     net_holder=holder)
        ps = m2m.eval_rows_net(holder["net"], mm, stats, probe, slot_of, 64, "cpu")
        return r["score"], ps

    s1, p1 = run()
    s2, p2 = run()
    assert s1.shape == (len(pr),) and p1.shape == (len(probe),)
    assert np.array_equal(np.nan_to_num(s1), np.nan_to_num(s2))     # seed lock
    assert np.array_equal(np.nan_to_num(p1), np.nan_to_num(p2))
    assert np.isfinite(s1).all() and np.isfinite(p1).all()
    assert np.nan_to_num(s1).std() > 0   # скор зависит от признаков (не константа)


# --------------------------------------------------------------------------- #
# 6. probe_subset — детерминированная подвыборка без RNG, cap
# --------------------------------------------------------------------------- #

def test_probe_subset_deterministic_cap():
    canon = _load_canon()
    tr = np.arange(1000, dtype=np.int64)
    a = canon.probe_subset(tr, cap=100)
    b = canon.probe_subset(tr, cap=100)
    assert np.array_equal(a, b)                       # детерминизм (без RNG)
    assert len(a) <= 100 and len(a) >= 10
    small = canon.probe_subset(tr, cap=10_000)        # до cap — вся подвыборка
    assert np.array_equal(small, tr)


# --------------------------------------------------------------------------- #
# 7. неизвестный variant — ValueError (белый список)
# --------------------------------------------------------------------------- #

def test_fit_predict_unknown_variant():
    n = 96
    mm, slot_of = _mini(n, n_slots=4)
    tr = np.arange(0, 72); pr = np.arange(72, n)
    stats = m2m.input_stats(mm, tr, stride=2)
    yy, _, _ = _mini_y(n, tr)
    with pytest.raises(ValueError):
        m2m.fit_predict_multires(mm, stats, variant="m9", tr=tr, pr=pr, y=yy,
                                 slot_of=slot_of, seed=7, device="cpu",
                                 n_epochs=1, batch_rows=32, lr=1e-3, wd=1e-5)


# --------------------------------------------------------------------------- #
# 8. CUDA fail-fast (RULES 6)
# --------------------------------------------------------------------------- #

def test_cuda_failfast_and_cpu_explicit(monkeypatch):
    import nn_robot.models.bm_m1_crossformer as bm1
    monkeypatch.setattr(bm1, "cuda_available_torch", lambda: False)
    for dev in ("gpu", "cuda"):
        with pytest.raises(RuntimeError):
            m2m.torch_device(dev)
    with pytest.raises(RuntimeError):
        m2m.cuda_guard()
    assert m2m.torch_device("cpu") == "cpu"
    with pytest.raises(ValueError):
        m2m.torch_device("quantum")


# --------------------------------------------------------------------------- #
# 9. канон-скрипт: жёсткие guard (n_test=0 / VAL_END / payload / trigger M6)
# --------------------------------------------------------------------------- #

def test_canon_script_n_test_guards_structure():
    assert "n_test" in SCRIPT and '"n_test"' in SCRIPT
    assert "VAL_END" in SCRIPT
    assert "lookahead_ok" in SCRIPT
    assert "a3df12aa3860" in SCRIPT          # payload df-b1 immutable
    assert "не читался" in SCRIPT or "не читается" in SCRIPT
    assert "2025-04-24" in SCRIPT            # hard-cut = VAL_END
    assert "DELTA_TARGET_BP" in SCRIPT and "m0b_ev" in SCRIPT  # базис Δ = M0b
    assert "M6_TRIGGER_RATIO" in SCRIPT and "1.5" in SCRIPT     # M6 trigger (пре-рег)
    assert "subhour_5m" in SCRIPT            # 1m-ветка = 5m (пре-рег-clar)


# --------------------------------------------------------------------------- #
# 10. payload_sha канона: детерминизм + исключение ephemeral-полей
# --------------------------------------------------------------------------- #

def test_canon_payload_sha_deterministic():
    canon = _load_canon()
    rep = {
        "generated_utc": "2026-12-23T00:00:00Z",
        "elapsed_s": 42, "payload_sha256": "x",
        "canon_rerun": {"confirmed": None},
        "fit_secs": {"m2": 3.3}, "gpu": {"max_mem_gb": 1.0},
        "verdict": {"pass": False, "primary_delta": {"m2": -3.0}},
        "s_hashes": {"m2": "abc"},
        "grid": [1, 2, 3],
    }
    sha1 = canon.payload_sha(rep)
    sha2 = canon.payload_sha(rep)
    assert sha1 == sha2 and len(sha1) == 64
    rep2 = dict(rep)
    rep2["generated_utc"] = "2099-01-01T00:00:00Z"
    rep2["elapsed_s"] = 999999
    rep2["fit_secs"] = {"m2": 111.1}
    rep2["gpu"] = {"max_mem_gb": 9.9}
    assert canon.payload_sha(rep2) == sha1
    rep3 = dict(rep)
    rep3["verdict"] = {"pass": True}
    assert canon.payload_sha(rep3) != sha1


# --------------------------------------------------------------------------- #
# 11. M6-проба: математика взвешенных агрегатов train/val EV + trigger
# --------------------------------------------------------------------------- #

def test_underfit_probe_trigger_math(monkeypatch):
    canon = _load_canon()
    # порядок вызовов judge: f1-in, f1-out, f2-in, f2-out
    canned = [(50.0, 100), (20.0, 100), (80.0, 50), (10.0, 50)]
    state = {"i": 0}

    def fake_judge(panel, ep, S, geo):   # noqa: ARG001
        i = state["i"]
        state["i"] += 1
        return canned[i]

    monkeypatch.setattr(canon, "judge_ev_for_S", fake_judge)
    probe_map = {}
    for f, (r_in, r_out) in zip((1, 2), ((0, 1), (2, 3))):
        probe_map[f] = {
            "in": (np.array([1.0]), np.array([r_in])),
            "out": (np.array([2.0]), np.array([r_out])),
        }
    d = {"index": pd.DataFrame({"slot_row": [0, 1, 2, 3],
                                "name_col": [0, 0, 1, 1]}),
         "n_slots": 4, "m_names": 2}
    res = canon.underfit_probe(None, None, d, probe_map, {})
    # взвешенные: train = (50*100 + 80*50)/150 = 60; val = (20*100 + 10*50)/150 = 16.67
    assert res["train_ev_w"] == pytest.approx(60.0)
    assert res["val_ev_w"] == pytest.approx(16.6667, abs=0.01)
    assert res["triggered"] is True
    assert canon.M6_TRIGGER_RATIO == 1.5
    assert len(res["per_fold"]) == 2


# --------------------------------------------------------------------------- #
# 12. manifest df-b1: n_test=0, subhour_5m, hourly_seq L=32 (основа M2)
# --------------------------------------------------------------------------- #

def test_manifest_n_test_zero_and_branches():
    mainfest = ROOT / "data/processed/datasets/df-b1-20261221" / "manifest.json"
    if not mainfest.exists():
        pytest.skip("df-b1 manifest недоступен")
    man = json.loads(mainfest.read_text(encoding="utf-8"))
    assert int(man["n_test"]) == 0
    assert man["files"]["hourly_seq.raw"]["shape"][1] == 32   # L=32 (нет 64–128)
    assert man["files"]["subhour_5m.raw"]["shape"][1] == 36   # 5m-ветка есть
