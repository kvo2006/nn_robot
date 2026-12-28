"""SURGE-3 S5 (T-20261227-103) — «meta» (билд: сделка прибыльна после издержек), тесты.

Лёгкие (fast-гейт; memmap df-c1, ~2-3 c): сборка метки y = 1[ret_net_h24 − rt_cost > 0]
(PIT: rt_cost — const, порога по val/test нет), rt_cost = 2×7.25 бп RT,
ret_net_h24 уже net (COST_BP_RT=14.5) → метка экономически = gross 24h > 29 бп,
70 фич = base62+cal8, verbatim-сверка build_folds с r1/S1, детерминизм per-slot
EV-фильтра на синтетике, AUC-якорь, meta_8≡tp_before_sl_8 assert + S5-своя метка
(≠ meta_8), n_test==0.

Heavy (NNR_HEAVY=1, skip по assets): канон==RERUN payload байт-идентичен,
вердикт по пре-рег планке и числа OOF/val из отчёта.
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

import surge_r1_20261226 as r1  # noqa: E402
import surge_s1_volnext_20261227 as s1  # noqa: E402
import surge_s5_meta_20261227 as M  # noqa: E402

_VAL_END = pd.Timestamp("2025-04-23")
_CA_A = ROOT / "reports/surge-s5-20261227-a.payload.json"
_CA_B = ROOT / "reports/surge-s5-20261227-b.payload.json"
_CA_FULL = ROOT / "reports/surge-s5-20261227-a.json"

_DATA_GATE = pytest.mark.skipif(
    not (ROOT / "data/processed/datasets/df-c1-20261225/targets.raw").exists(),
    reason="S5: нужен df-c1",
)
_HEAVY_GATE = pytest.mark.skipif(
    not (_CA_A.exists() and _CA_B.exists() and _CA_FULL.exists()),
    reason="S5 heavy: нужны reports/surge-s5-20261227-{a,b}.payload.json + a.json",
)
_NNR_HEAVY = pytest.mark.skipif(
    _os.environ.get("NNR_HEAVY") != "1",
    reason="heavy: канон==RERUN/вердикт — только NNR_HEAVY=1",
)


# ---------------------------------------------------------------------------
# лёгкие: метка / PIT / фичи / фолды / детерминизм / метрики
# ---------------------------------------------------------------------------

def _load():
    return M._load()


def _label_arrays():
    idx, Y, X, tn, fn, grp, slot, ncol, day, is_train = _load()
    ti = {k: i for i, k in enumerate(tn)}
    r24, fin, y = M.build_meta_label(Y, ti)
    return idx, Y, X, tn, fn, grp, slot, ncol, day, is_train, r24, fin, y


def test_label_const_rt_cost_pit():
    idx, *_ = _load()
    *_rest, r24, fin, y = _label_arrays()
    assert M.RT_COST == pytest.approx(0.00145, abs=1e-12)     # 2×7.25 бп
    assert M.COST_BP_PER_SIDE == 7.25
    # y = 1 только где ret_net_h24 − rt_cost > 0
    assert np.all(np.isfinite(y[fin]))
    assert np.all((y[fin] == 1.0) == (r24[fin] - M.RT_COST > 0.0))
    assert np.all(np.isnan(y[~fin]))
    # PIT: rt_cost константа — порога по val/test нет (аналог S2 q90_by_train, здесь const)
    assert M.RT_COST > 0.0


def test_label_ret_net_h24_already_net_documented():
    # ret_net_h24 уже net 14.5 бп RT (COST_BP_RT = 2×7.25) — фиксируем атрибуты модели
    assert M.RT_COST == pytest.approx(0.00145, abs=1e-12)
    assert M.COST_BP_PER_SIDE == 7.25
    # метка экономически = gross 24h > 29 бп; пре-рег формула не меняется
    assert M.RT_COST * 2 == pytest.approx(0.0029, abs=1e-12)


def test_label_coverage_counts():
    *_rest, r24, fin, y = _label_arrays()
    assert int(fin.sum()) > 900_000
    assert 0.35 < float(np.mean(y[fin])) < 0.75     # базовая ставка meta (net h24 после RT)

def test_meta8_eq_tp8_and_own_label():
    idx, Y, X, tn, *_ = _load()
    ti = {k: i for i, k in enumerate(tn)}
    eq, n_fin, n_eq = M.assert_meta8_eq_tp8(Y, ti)
    assert eq is True and n_fin > 1_000_000 and n_fin == n_eq
    *_rest, r24, fin, y = _label_arrays()
    share_own = float(np.mean(y[fin]))
    assert share_own > 0.2       # meta_8 ≈ 0.074 (TP); своя meta-метка — заметно выше


def test_feature_count_70_base_plus_cal():
    fn, grp = _load()[4], _load()[5]
    cols = M.features_70(fn, grp)
    assert len(cols) == 70
    assert all(grp[c] in ("base", "cal") for c in cols)


def test_build_folds_verbatim_r1():
    idx, *_ = _load()
    slot = idx["slot_row"].to_numpy()
    hour = idx["hour"].to_numpy(dtype="int64")
    day = idx["day"].to_numpy(dtype="datetime64[ns]")
    g = idx.groupby("slot_row").first()
    day_ps = np.asarray([g.loc[s, "day"] for s in range(M.N_SLOTS)], dtype="datetime64[ns]")
    hour_ps = np.asarray([g.loc[s, "hour"] for s in range(M.N_SLOTS)], dtype="int64")
    hidx_ps = day_ps + (hour_ps * np.timedelta64(1, "h"))
    from types import SimpleNamespace
    panel = SimpleNamespace(n=M.N_SLOTS, m=M.N_NAMES,
                            slot_day=[pd.Timestamp(d) for d in day_ps],
                            hidx=[pd.Timestamp(h) for h in hidx_ps])
    folds_ref, td_ref, c_ref = r1.build_folds(panel)
    folds, td, c = s1.build_folds(day_ps, hidx_ps)
    assert c == [int(x) for x in c_ref]
    assert len(folds) == M.N_FOLDS
    for a, b in zip(folds, folds_ref):
        assert a["f"] == b["f"]
        assert np.array_equal(a["trainmask"], b["trainmask"]), a["f"]
        assert np.array_equal(a["evalmask"], b["evalmask"]), a["f"]
    assert int(folds[0]["trainmask"].sum()) == 0   # fold 0 — warm-up


def test_ev_filter_synthetic():
    # 2 слота; EV = r24 − RT_COST, бп
    slot = np.array([0, 0, 0, 0, 1, 1, 1])
    ncol = np.arange(len(slot))
    score = np.array([.9, .8, .7, .6, .1, .2, .9])
    r24 = np.array([0.004, 0.001, 0.003, 0.002, 0.005, 0.001, 0.006])
    ev, n, ns = M.ev_filter_per_slot(slot, ncol, score, r24, k=3)
    # slot0: top3 по score = 0.004,0.003,0.001 → ev = (0.004+0.003+0.001 − 3*0.00145)
    # slot1: top3 = 0.006,0.005,0.001 → ev = (0.006+0.005+0.001 − 3*0.00145)
    expect = ((0.004 + 0.003 + 0.001 + 0.006 + 0.005 + 0.001) - 6 * M.RT_COST) / 6 * 1e4
    assert ev == pytest.approx(expect, abs=0.0006)   # helpers round to 4 decimals
    assert n == 6 and ns == 2
    # идеал: top-3 = самые прибыльные → EV больше одиночной базовой
    assert ev > 0.0


def test_base_ev_synthetic():
    r24 = np.array([0.003, 0.004, np.nan, 0.001])
    mask = np.ones(4, bool)
    ev, n = M.base_ev(r24, mask)
    assert n == 3
    assert ev == pytest.approx(((0.003 + 0.004 + 0.001) - 3 * M.RT_COST) / 3 * 1e4, abs=0.0006)


def test_auc_synthetic():
    assert M.s2.auc_binary(np.array([0, 1, 0, 1]), np.array([.1, .2, .3, .4]))[0] == pytest.approx(0.75)
    assert M.s2.auc_binary(np.array([0, 0, 1, 1, 1]), np.array([.1, .2, .3, .4, .5]))[0] == pytest.approx(1.0)


def test_n_test_zero_audit():
    idx, *_ = _load()
    day = idx["day"].to_numpy(dtype="datetime64[ns]")
    assert int(np.sum(day > np.datetime64(_VAL_END))) == 0   # n_test == 0
    assert day.max() <= np.datetime64(_VAL_END)
    assert idx["split"].isin(["train", "val"]).all()


# ---------------------------------------------------------------------------
# heavy: канон == RERUN и вердикт
# ---------------------------------------------------------------------------

@_DATA_GATE
@_HEAVY_GATE
@_NNR_HEAVY
def test_canon_rerun_payload_byte_identical():
    pa, pb = Path(_CA_A).read_bytes(), Path(_CA_B).read_bytes()
    assert pa == pb, "канон == RERUN: payload-файлы должны быть байт-идентичны"
    ja, jb = json.loads(pa), json.loads(pb)
    assert ja == jb
    assert "generated_utc" not in ja and "elapsed_s" not in ja
    assert ja["step"] == "S5" and ja["trial"] == "T-20261227-103"
    full = json.loads(Path(_CA_FULL).read_text(encoding="utf-8"))
    expected = {k: full[k] for k in full
                if k not in ("generated_utc", "elapsed_s", "payload_sha256")}
    assert ja == expected


@_DATA_GATE
@_HEAVY_GATE
@_NNR_HEAVY
def test_s5_metrics_and_verdict():
    ja = json.loads(Path(_CA_A).read_text(encoding="utf-8"))
    o, v, b = ja["oof"], ja["val"], ja["bar"]
    assert ja["params"]["rt_cost_rel"] == pytest.approx(0.00145, abs=1e-12)
    assert ja["label"]["meta8_eq_tp8"]["equal"] is True
    assert o["n_rows"] > 400_000
    assert b["verdict"] in ("РЕШАЕТСЯ", "НЕ решается")
    assert b["ok"] == (b["auc_oof_ok"] and b["ev_filt_oof_ok"] and b["ev_filt_val_ok"])
    assert b["auc_oof_ok"] == (o["auc"] is not None and o["auc"] >= 0.55)
    assert v["years"] == [2024, 2025]
    # no derived gates: verdict = пре-рег планка только
    assert b["pre_registered"]["auc_oof"] == 0.55
