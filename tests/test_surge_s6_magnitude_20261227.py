"""SURGE-3 S6 (T-20261227-103) — «magnitude_8» (существующая бинарная метка df-c1), тесты.

Лёгкие (fast-гейт; memmap df-c1, ~2-3 c): magnitude_8 — ровно бинарная {0,1}, доля 1 ≈ 0.546
(против S0 0.5462), 70 фич = base62+cal8, verbatim-сверка build_folds с r1/S1, AUC
(Mann–Whitney, s2.auc_binary) на синтетике (детерминизм), n_test==0, классы ~сбалансированы
-> spw=1.0 (primary) и spw_bal = n_neg/n_pos по train (PIT).

Heavy (NNR_HEAVY=1, skip по assets): канон==RERUN payload байт-идентичен, вердикт S6 по
пре-рег планке и числа OOF/val из отчёта (primary = spw=1.0; spw_bal — robustness, НЕ гейт).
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
import surge_s2_inplay_20261227 as s2  # noqa: E402
import surge_s6_magnitude_20261227 as M  # noqa: E402

_VAL_END = pd.Timestamp("2025-04-23")
_CA_A = ROOT / "reports/surge-s6-20261227-a.payload.json"
_CA_B = ROOT / "reports/surge-s6-20261227-b.payload.json"
_CA_FULL = ROOT / "reports/surge-s6-20261227-a.json"

_DATA_GATE = pytest.mark.skipif(
    not (ROOT / "data/processed/datasets/df-c1-20261225/targets.raw").exists(),
    reason="S6: нужен df-c1",
)
_HEAVY_GATE = pytest.mark.skipif(
    not (_CA_A.exists() and _CA_B.exists() and _CA_FULL.exists()),
    reason="S6 heavy: нужны reports/surge-s6-20261227-{a,b}.payload.json + a.json",
)
_NNR_HEAVY = pytest.mark.skipif(
    _os.environ.get("NNR_HEAVY") != "1",
    reason="heavy: канон==RERUN/вердикт — только NNR_HEAVY=1",
)


def _load():
    return M._load()


@_DATA_GATE
def test_magnitude8_binary_and_share_vs_s0():
    idx, Y, X, tn, *_ = _load()
    ti = {k: i for i, k in enumerate(tn)}
    y = np.asarray(Y[:, ti["magnitude_8"]], dtype=np.float64)
    fin = np.isfinite(y)
    uniq = np.unique(y[fin])
    assert {float(v) for v in uniq} == {0.0, 1.0}      # ровно бинарная {0,1}
    assert float(np.mean(y[fin])) == pytest.approx(0.5462, abs=0.005)   # S0 0.5462
    assert int(fin.sum()) > 1_000_000
    # классы ~сбалансированы -> spw=1.0 (primary) осмыслен
    assert 0.40 < float(np.mean(y[fin])) < 0.60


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
                            slot_day=[pd.Timestamp(dd) for dd in day_ps],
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


def test_auc_binary_synthetic():
    """AUC (Mann–Whitney, s2.auc_binary) — детерминизм, корректность, крайние случаи."""
    # идеальная сепарация
    y = np.array([0, 0, 1, 1], dtype=float)
    p = np.array([0.1, 0.2, 0.9, 0.95])
    auc, n = s2.auc_binary(y, p)
    assert auc == pytest.approx(1.0, abs=1e-12)
    assert n == 4
    # инверсия -> 0.0
    auc0, _ = s2.auc_binary(y, -p)
    assert auc0 == pytest.approx(0.0, abs=1e-12)
    # случайный скор -> ~0.5 (SE мал при большом n)
    rng = np.random.default_rng(7)
    yr = rng.integers(0, 2, 200_000).astype(float)
    pr = rng.random(200_000)
    aurb, _ = s2.auc_binary(yr, pr)
    assert abs(aurb - 0.5) < 0.005
    # только один класс -> None
    y1 = np.zeros(5)
    assert s2.auc_binary(y1, np.arange(5.0))[0] is None


@_DATA_GATE
def test_spw_constant_from_train_only():
    idx, Y, X, tn, *_ = _load()
    is_train = idx["split"].eq("train").to_numpy()
    ti = {k: i for i, k in enumerate(tn)}
    y = np.asarray(Y[:, ti["magnitude_8"]], dtype=np.float64)
    fin = np.isfinite(y)
    n_pos = int((y[fin & is_train] == 1.0).sum())
    n_neg = int((y[fin & is_train] == 0.0).sum())
    share1_train = n_pos / (n_pos + n_neg)
    # PIT: расчёт по train-строкам; классы ~сбалансированы -> share близко к 0.5
    assert 0.50 < share1_train < 0.58
    assert 0.7 < n_neg / n_pos < 1.3          # spw_bal близко к 1.0
    assert M.SPW == 1.0                        # primary зафиксирован


@_DATA_GATE
def test_n_test_zero_audit():
    idx, *_ = _load()
    day = idx["day"].to_numpy(dtype="datetime64[ns]")
    assert int(np.sum(day > np.datetime64(_VAL_END))) == 0   # n_test == 0
    assert day.max() <= np.datetime64(_VAL_END)
    assert idx["split"].isin(["train", "val"]).all()


# ---------------------------------------------------------------------------
# heavy: канон == RERUN и вердикт S6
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
    assert ja["step"] == "S6" and ja["trial"] == "T-20261227-103"
    full = json.loads(Path(_CA_FULL).read_text(encoding="utf-8"))
    expected = {k: full[k] for k in full
                if k not in ("generated_utc", "elapsed_s", "payload_sha256")}
    assert ja == expected


@_DATA_GATE
@_HEAVY_GATE
@_NNR_HEAVY
def test_s6_metrics_and_verdict():
    ja = json.loads(Path(_CA_FULL).read_text(encoding="utf-8"))
    assert ja["audit"]["n_test"] == 0
    assert ja["audit"]["n_rows_day_gt_VAL_END"] == 0
    s6, data = ja["s6"], ja["data"]
    # данные: доля 1 против S0 0.5462
    assert set(float(v) for v in data["magnitude_8"]["binary_only"]) == {0.0, 1.0}
    assert data["magnitude_8"]["shares"]["overall"] == pytest.approx(0.5462, abs=0.005)
    assert data["magnitude_8"]["spw"] == 1.0
    # первичный (гейт) — spw=1.0; spw_bal — robustness
    assert s6["oof"]["spw"]["auc"] is not None and 0.5 < s6["oof"]["spw"]["auc"] <= 1.0
    assert s6["oof"]["spw_bal"]["auc"] is not None and 0.5 < s6["oof"]["spw_bal"]["auc"] <= 1.0
    assert s6["oof"]["n_rows"] > 400_000
    # вердикт консистентен с OOF-планкой (гейт — только AUC_OOF по spw=1.0)
    assert s6["bar"]["verdict"] in ("РЕШАЕТСЯ", "НЕ решается")
    assert s6["bar"]["ok"] == s6["bar"]["auc_oof_ok"]
    assert s6["bar"]["ok"] == (s6["oof"]["spw"]["auc"] is not None
                               and s6["oof"]["spw"]["auc"] >= 0.55)
    # val стабильность: 2 календарных года, обе AUC положительны (заметка, НЕ гейт)
    assert s6["val"]["spw"]["years"] == [2024, 2025]
    assert all(v["auc"] is not None and v["auc"] > 0.5
               for v in s6["val"]["spw"]["by_year"].values())
