"""SURGE-3 S3/S4 (T-20261227-103) — «барьеры»: barrier_outcome_8 / tp_before_sl_8, тесты.

Лёгкие (fast-гейт; memmap df-c1, ~2-3 c): классы barrier_outcome_8 ровно {0,1,2} + доли
(против S0 0.248/0.074/0.679), фины обоих таргетов совпадают, 70 фич = base62+cal8,
verbatim-сверка build_folds с r1/S1, one-vs-rest AUC / macro-AUC на синтетике (детерминизм),
n_test==0, SPW по train.

Heavy (NNR_HEAVY=1, skip по assets): канон==RERUN payload байт-идентичен, вердикты S3/S4
по пре-рег планкам и числа OOF/val из отчёта.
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
import surge_s3_s4_barriers_20261227 as M  # noqa: E402

_VAL_END = pd.Timestamp("2025-04-23")
_CA_A = ROOT / "reports/surge-s3_s4-20261227-a.payload.json"
_CA_B = ROOT / "reports/surge-s3_s4-20261227-b.payload.json"
_CA_FULL = ROOT / "reports/surge-s3_s4-20261227-a.json"

_DATA_GATE = pytest.mark.skipif(
    not (ROOT / "data/processed/datasets/df-c1-20261225/targets.raw").exists(),
    reason="S3/S4: нужен df-c1",
)
_HEAVY_GATE = pytest.mark.skipif(
    not (_CA_A.exists() and _CA_B.exists() and _CA_FULL.exists()),
    reason="S3/S4 heavy: нужны reports/surge-s3_s4-20261227-{a,b}.payload.json + a.json",
)
_NNR_HEAVY = pytest.mark.skipif(
    _os.environ.get("NNR_HEAVY") != "1",
    reason="heavy: канон==RERUN/вердикт — только NNR_HEAVY=1",
)


# ---------------------------------------------------------------------------
# лёгкие: классы / фины / фичи / фолды / метрики / n_test
# ---------------------------------------------------------------------------

def _load():
    return M._load()


def _target_arrays():
    idx, Y, X, tn, fn, grp, slot, ncol, day, is_train = _load()
    ti = {k: i for i, k in enumerate(tn)}
    y3 = np.asarray(Y[:, ti["barrier_outcome_8"]], dtype=np.float64)
    y4 = np.asarray(Y[:, ti["tp_before_sl_8"]], dtype=np.float64)
    return idx, y3, y4


@_DATA_GATE
def test_barrier8_classes_and_shares_vs_s0():
    _, y3, y4 = _target_arrays()
    fin = np.isfinite(y3)
    uniq = np.unique(y3[fin])
    assert {float(v) for v in uniq} == {0.0, 1.0, 2.0}     # ровно SL/TP/timeout
    shares = {int(c): float(np.mean(y3[fin] == float(c))) for c in uniq}
    # против S0: 0.2475 / 0.0741 / 0.6785 (допуск 0.01)
    assert shares[0] == pytest.approx(0.2475, abs=0.01)
    assert shares[1] == pytest.approx(0.0741, abs=0.01)
    assert shares[2] == pytest.approx(0.6785, abs=0.01)
    # tp_before_sl_8: доля положительных ≈ 0.074 (база S4)
    fin4 = np.isfinite(y4)
    assert float(np.mean(y4[fin4])) == pytest.approx(0.0741, abs=0.01)
    assert int(fin.sum()) > 1_000_000


@_DATA_GATE
def test_fin_mask_equal_for_both_targets():
    _, y3, y4 = _target_arrays()
    assert np.array_equal(np.isfinite(y3), np.isfinite(y4))


@_DATA_GATE
def test_feature_count_70_base_plus_cal():
    idx, *_ = _load()
    fn, grp = _load()[4], _load()[5]
    cols = s1.feature_columns_70(fn, grp)
    assert len(cols) == 70
    assert all(grp[c] in ("base", "cal") for c in cols)


@_DATA_GATE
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


def test_one_vs_rest_auc_synthetic():
    y = np.array([0, 0, 1, 1, 2, 2], dtype=float)
    # класс 1: pos P=0.9/0.95 vs neg P=0.1/0.2/0.3/0.05 -> AUC=1.0
    P1 = np.array([0.1, 0.2, 0.9, 0.95, 0.3, 0.05])
    auc, n_pos, n_neg = M.one_vs_rest_auc(y, P1, 1)
    assert auc == pytest.approx(1.0, abs=1e-9)
    assert (n_pos, n_neg) == (2, 4)
    # инверсия -> 0.0
    auc0, _, _ = M.one_vs_rest_auc(y, -P1, 1)
    assert auc0 == pytest.approx(0.0, abs=1e-9)
    # отсутствующий класс -> None
    ym = np.array([0.0, 0.0, 0.0])
    aucm, n_posm, n_negl = M.one_vs_rest_auc(ym, np.array([0.1, 0.2, 0.3]), 1)
    assert aucm is None and n_posm == 0 and n_negl == 3


def test_macro_auc_synthetic():
    rng = np.random.default_rng(7)
    n = 6000
    y = rng.integers(0, 3, n)
    P = rng.random((n, 3))
    # случайная модель -> macro-AUC ≈ 0.5 (SE мал при n=6000)
    macro, per = M.macro_auc(y, P)
    assert macro is not None and abs(macro - 0.5) < 0.03
    assert set(per) == {"0", "1", "2"}
    # идеально разделимые классы -> 1.0
    y_id = np.array([0, 0, 1, 1, 2, 2], dtype=float)
    P_id = np.array([[0.98, 0.01, 0.01], [0.9, 0.05, 0.05],
                     [0.01, 0.98, 0.01], [0.05, 0.9, 0.05],
                     [0.01, 0.02, 0.97], [0.02, 0.02, 0.96]], dtype=float)
    assert M.macro_auc(y_id, P_id)[0] == pytest.approx(1.0, abs=1e-9)
    # отсутствующий класс исключается из среднего (2 класса -> макро = их среднее)
    y2 = np.array([0, 0, 1, 1], dtype=float)                 # класс 2 отсутствует
    # класс 0: pos P=0.9,0.8 vs neg P=0.1,0.2 -> 1.0; класс 1: pos 0.1,0.2 vs neg 0.9,0.8 -> 1.0
    P2 = np.array([[0.9, 0.1, 0.5], [0.8, 0.2, 0.5],
                   [0.1, 0.9, 0.5], [0.2, 0.8, 0.5]], dtype=float)
    macro2, per2 = M.macro_auc(y2, P2)
    assert macro2 == pytest.approx(1.0, abs=1e-9)
    assert per2["2"]["auc"] is None and per2["2"]["n_pos"] == 0


def test_spw_from_train_only():
    idx, Y, X, tn, fn, grp, slot, ncol, day, is_train = _load()
    ti = {k: i for i, k in enumerate(tn)}
    y4 = np.asarray(Y[:, ti["tp_before_sl_8"]], dtype=np.float64)
    fin = np.isfinite(y4)
    n_pos = int((y4[fin & is_train] == 1.0).sum())
    n_neg = int((y4[fin & is_train] == 0.0).sum())
    spw = n_neg / n_pos
    # PIT: расчёт только по train-строкам; диапазон для базы ~7.4% (7..15)
    assert 7.0 < spw < 15.0
    assert M._load()[9].sum() > 900_000          # train-строк свыше 0.9 млн


@_DATA_GATE
def test_n_test_zero_audit():
    idx, *_ = _load()
    day = idx["day"].to_numpy(dtype="datetime64[ns]")
    assert int(np.sum(day > np.datetime64(_VAL_END))) == 0   # n_test == 0
    assert day.max() <= np.datetime64(_VAL_END)
    assert idx["split"].isin(["train", "val"]).all()


# ---------------------------------------------------------------------------
# heavy: канон == RERUN и вердикты S3/S4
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
    assert ja["step"] == "S3/S4" and ja["trial"] == "T-20261227-103"
    full = json.loads(Path(_CA_FULL).read_text(encoding="utf-8"))
    expected = {k: full[k] for k in full
                if k not in ("generated_utc", "elapsed_s", "payload_sha256")}
    assert ja == expected


@_DATA_GATE
@_HEAVY_GATE
@_NNR_HEAVY
def test_s3_s4_metrics_and_verdict():
    ja = json.loads(Path(_CA_FULL).read_text(encoding="utf-8"))
    assert ja["audit"]["n_test"] == 0
    assert ja["audit"]["n_rows_day_gt_VAL_END"] == 0
    s3, s4 = ja["s3"], ja["s4"]
    data = ja["data"]
    # данные: классы и доли против S0
    assert set(int(k) for k in data["barrier8"]["shares_overall"]) == {0, 1, 2}
    sh = {int(k): v for k, v in data["barrier8"]["shares_overall"].items()}
    assert sh[1] == pytest.approx(0.074, abs=0.005)
    assert data["tp8"]["base_rate"]["overall"]["share"] == pytest.approx(0.074, abs=0.005)
    spw = data["tp8"]["spw"]
    assert 7.0 < spw < 15.0
    # S3: вердикт консистентен с OOF-планкой (гейт — только macro-AUC_OOF)
    assert s3["bar"]["verdict"] in ("РЕШАЕТСЯ", "НЕ решается")
    assert s3["bar"]["ok"] == s3["bar"]["macro_auc_oof_ok"]
    assert s3["bar"]["ok"] == (s3["oof"]["macro_auc"] is not None
                               and s3["oof"]["macro_auc"] >= 0.58)
    assert s3["oof"]["macro_auc"] is not None and 0.5 < s3["oof"]["macro_auc"] <= 1.0
    assert s3["oof"]["n_rows"] > 400_000
    # S4: вердикт консистентен с OOF-планкой
    assert s4["bar"]["verdict"] in ("РЕШАЕТСЯ", "НЕ решается")
    assert s4["bar"]["ok"] == s4["bar"]["auc_oof_ok"]
    assert s4["bar"]["ok"] == (s4["oof"]["auc"] is not None
                               and s4["oof"]["auc"] >= 0.58)
    assert s4["oof"]["auc"] is not None and 0.5 < s4["oof"]["auc"] <= 1.0
    # val стабильность: 2 календарных года, обе AUC положительны (заметка)
    assert s3["val"]["years"] == [2024, 2025]
    assert s4["val"]["years"] == [2024, 2025]
