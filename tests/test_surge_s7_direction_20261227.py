"""SURGE-3 S7 (T-20261227-103) — «знак при top-10 % |r8|» (билд), тесты.

Лёгкие (fast-гейт; memmap df-c1, ~2-3 c): сборка метки y = 1[ret_net_h8 > 0] на
подмножестве |ret_net_h8| >= q90_train (PIT: q90 только по train), 70 фич =
base62+cal8, verbatim-сверка build_folds с r1/S1, детерминизм accuracy/AUC на
синтетике, n_test==0, repro S0-канона (глобальная q90: n≈119657, up≈0.4923).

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
import surge_s7_direction_20261227 as M  # noqa: E402

_VAL_END = pd.Timestamp("2025-04-23")
_CA_A = ROOT / "reports/surge-s7-20261227-a.payload.json"
_CA_B = ROOT / "reports/surge-s7-20261227-b.payload.json"
_CA_FULL = ROOT / "reports/surge-s7-20261227-a.json"

_DATA_GATE = pytest.mark.skipif(
    not (ROOT / "data/processed/datasets/df-c1-20261225/targets.raw").exists(),
    reason="S7: нужен df-c1",
)
_HEAVY_GATE = pytest.mark.skipif(
    not (_CA_A.exists() and _CA_B.exists() and _CA_FULL.exists()),
    reason="S7 heavy: нужны reports/surge-s7-20261227-{a,b}.payload.json + a.json",
)
_NNR_HEAVY = pytest.mark.skipif(
    _os.environ.get("NNR_HEAVY") != "1",
    reason="heavy: канон==RERUN/вердикт — только NNR_HEAVY=1",
)


# ---------------------------------------------------------------------------
# лёгкие: метка / фичи / фолды / детерминизм / метрики
# ---------------------------------------------------------------------------

def _load():
    return M._load()


def _label_arrays():
    idx, Y, X, tn, fn, grp, slot, ncol, day, is_train = _load()
    ti = {k: i for i, k in enumerate(tn)}
    return (*_load(), ti, *M.build_sign_label(Y, ti, is_train))


def test_label_q90_from_train_pit():
    idx, Y, X, tn, fn, grp, slot, ncol, day, is_train, ti, r8, a8, fin, q90_train, subset, y, q90_global, subset_global = _label_arrays()
    # PIT: q90_train — квантиль |r8| ТОЛЬКО по train-строкам (val/test не участвуют)
    q_ref = np.quantile(a8[is_train & fin], 0.90)
    assert q90_train == pytest.approx(q_ref, abs=0.0)
    assert 0.02 < q90_train < 0.06     # |r8|-хвост: ~3-4 % (S2 train-q90 3.543, S0 global 3.575)
    # y конечен ровно на подмножестве |r8| >= q90_train
    assert np.all(np.isfinite(y[subset]))
    assert np.all(np.isnan(y[~subset]))
    assert np.all((y[subset] == 0.0) | (y[subset] == 1.0))
    assert np.all(subset[fin] == (a8[fin] >= q90_train))
    # доля up на подмножестве ~0.49 (план-бар «большинство 0.492»)
    up = float(np.mean(y[subset]))
    assert 0.42 < up < 0.56


def test_label_s0_global_q90_repro():
    *_rest, r8, a8, fin, q90_train, subset, y, q90_global, subset_global = _label_arrays()
    # S0-канон: глобальная q90, n=119657, up=0.4923, q90=3.575 %
    n_g = int(subset_global.sum())
    up_g = float(np.mean(y_g := (r8[subset_global] > 0.0)))
    assert abs(n_g - 119657) <= 2500
    assert abs(up_g - 0.4923) <= 0.002
    assert abs(q90_global * 100 - 3.575) <= 0.05


def test_label_coverage_counts():
    idx, *_ = _load()
    is_train = _load()[9]
    *_rest, r8, a8, fin, q90_train, subset, y, q90_global, subset_global = _label_arrays()
    assert int(fin.sum()) > 1_000_000
    assert int((is_train & subset).sum()) > 50_000      # train-подмножество (тренируемое)
    assert int(((~is_train) & subset & np.isfinite(y)).sum()) > 10_000   # val-подмножество


def test_feature_count_70_base_plus_cal():
    idx, *_ = _load()
    fn, grp = _load()[4], _load()[5]
    cols = M.s1.feature_columns_70(fn, grp)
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


def test_accuracy_synthetic():
    # идеал: 4/4 угадано при argmax(P) (p>=0.5 -> 1)
    assert M.accuracy_binary(np.array([0, 1, 0, 1]), np.array([.1, .9, .2, .8]))[0] == pytest.approx(1.0)
    # порог 0.5: p>=0.5 -> 1
    assert M.accuracy_binary(np.array([0, 1]), np.array([.49, .51]))[0] == pytest.approx(1.0)
    # пусто -> (None, 0)
    assert M.accuracy_binary(np.array([np.nan]), np.array([.5]))[0] is None
    n = M.accuracy_binary(np.array([np.nan]), np.array([.5]))[1]
    assert n == 0


def test_majority_accuracy_synthetic():
    bas, up, n = M.majority_accuracy(np.array([True, True, True, True]),
                                     np.array([1.0, 1.0, 0.0, 0.0]))
    assert bas == pytest.approx(0.5, abs=1e-9) and up == pytest.approx(0.5, abs=1e-9) and n == 4
    bas, up, n = M.majority_accuracy(np.array([True, True, True]),
                                     np.array([1.0, 1.0, 1.0]))
    assert bas == pytest.approx(1.0, abs=1e-9) and up == pytest.approx(1.0, abs=1e-9)


def test_auc_synthetic():
    assert M.auc_binary(np.array([0, 1, 0, 1]), np.array([.1, .2, .3, .4]))[0] == pytest.approx(0.75)
    assert M.auc_binary(np.array([0, 0, 1, 1, 1]), np.array([.1, .2, .3, .4, .5]))[0] == pytest.approx(1.0)
    assert M.auc_binary(np.ones(3), np.zeros(3))[0] is None       # нет негативных


def test_n_test_zero_audit():
    idx, *_ = _load()
    day = idx["day"].to_numpy(dtype="datetime64[ns]")
    assert int(np.sum(day > np.datetime64(_VAL_END))) == 0   # n_test == 0
    assert day.max() <= np.datetime64(_VAL_END)
    assert idx["split"].isin(["train", "val"]).all()


def test_label_build_deterministic():
    a = _label_arrays()
    b = _label_arrays()
    assert len(a) == len(b)
    for x, y in zip(a, b):
        if isinstance(x, np.ndarray):
            assert np.array_equal(x, y, equal_nan=True)
        elif isinstance(x, pd.DataFrame):
            assert x.equals(y)
        else:
            assert x == y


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
    assert ja["step"] == "S7" and ja["trial"] == "T-20261227-103"
    full = json.loads(Path(_CA_FULL).read_text(encoding="utf-8"))
    expected = {k: full[k] for k in full
                if k not in ("generated_utc", "elapsed_s", "payload_sha256")}
    assert ja == expected


@_DATA_GATE
@_HEAVY_GATE
@_NNR_HEAVY
def test_s7_metrics_and_verdict():
    ja = json.loads(Path(_CA_A).read_text(encoding="utf-8"))
    o, v, b = ja["oof"], ja["val"], ja["bar"]
    # гейт-числа в зарегистрированных пределах
    assert o["n_rows"] > 50_000
    assert v["n_rows"] > 5_000
    assert ja["label"]["q90_train_pct"] == pytest.approx(3.5, abs=0.5)
    assert ja["audit"]["n_test"] == 0
    assert b["verdict"] in ("РЕШАЕТСЯ", "НЕ решается")
    assert b["ok"] == b["accuracy_oof_ok"]                     # val_by_year — заметка, не ворота
    assert b["accuracy_oof_ok"] == (o["accuracy"] is not None and o["accuracy"] >= 0.53)
