"""SURGE-3 S1 (T-20261227-103) — «вола next» (rv next; билд), тесты.

Лёгкие (fast-гейт; memmap df-c1, ~2-3 c): сборка метки rv_next (PIT-сдвиг +1,
последний слот имени выбрасывается), 70 фич = base62+cal8, verbatim-сверка
build_folds с r1.build_folds, детерминизм стандартизации, якорь R²/RankIC на
синтетике, n_test==0.

Heavy (NNR_HEAVY=1, skip по assets): канон==RERUN payload байт-идентичен,
вердикт по пре-рег планке и числа OOF/val из отчёта.
"""
from __future__ import annotations

import json
import os as _os
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import surge_r1_20261226 as r1  # noqa: E402
import surge_s1_volnext_20261227 as M  # noqa: E402

_VAL_END = pd.Timestamp("2025-04-23")
_CA_A = ROOT / "reports/surge-s1-20261227-a.payload.json"
_CA_B = ROOT / "reports/surge-s1-20261227-b.payload.json"
_CA_FULL = ROOT / "reports/surge-s1-20261227-a.json"

_DATA_GATE = pytest.mark.skipif(
    not (ROOT / "data/processed/datasets/df-c1-20261225/targets.raw").exists(),
    reason="S1: нужен df-c1",
)
_HEAVY_GATE = pytest.mark.skipif(
    not (_CA_A.exists() and _CA_B.exists() and _CA_FULL.exists()),
    reason="S1 heavy: нужны reports/surge-s1-20261227-{a,b}.payload.json + a.json",
)
_NNR_HEAVY = pytest.mark.skipif(
    _os.environ.get("NNR_HEAVY") != "1",
    reason="heavy: канон==RERUN/вердикт — только NNR_HEAVY=1",
)


# ---------------------------------------------------------------------------
# лёгкие: метка / фичи / фолды / детерминизм
# ---------------------------------------------------------------------------

def _load():
    return M._load()


def test_feature_count_70_base_plus_cal():
    idx, *_ = _load()
    with open(M.DS / "feature_names.json", encoding="utf-8") as fh:
        fn = json.load(fh)
    with open(M.DS / "group.json", encoding="utf-8") as fh:
        grp = json.load(fh)
    cols = M.feature_columns_70(fn, grp)
    assert len(cols) == 70
    assert all(grp[c] in ("base", "cal") for c in cols)
    # rv_1m (ядро метки) входит как признак текущего слота
    assert "rv_1m" in cols


def test_label_rv_next_pit_shift():
    idx, *_ = _load()
    slot = idx["slot_row"].to_numpy()
    ncol = idx["name_col"].to_numpy()
    X = np.memmap(M.DS / "features.raw", dtype="float32", mode="r",
                  shape=(len(slot), 103))
    fi = {k: i for i, k in enumerate(
        json.load(open(M.DS / "feature_names.json", encoding="utf-8")))}
    p, yp = M.build_rv_next(X, fi, slot, ncol)
    # последний слот (20086) — нет next: все таргеты NaN
    assert np.all(np.isnan(yp[20086]))
    # таргет = rv_1m того же имени на следующем слоте
    s = 5000
    for nm in range(10):
        if np.isfinite(p[s, nm]) and np.isfinite(p[s + 1, nm]):
            assert yp[s, nm] == p[s + 1, nm]
    assert p[slot, ncol].shape == (len(slot),)


def test_label_coverage_counts():
    idx, *_ = _load()
    slot = idx["slot_row"].to_numpy()
    ncol = idx["name_col"].to_numpy()
    is_train = (idx["split"] == "train").to_numpy()
    X = np.memmap(M.DS / "features.raw", dtype="float32", mode="r",
                  shape=(len(slot), 103))
    fn = json.load(open(M.DS / "feature_names.json", encoding="utf-8"))
    fi = {k: i for i, k in enumerate(fn)}
    p, yp = M.build_rv_next(X, fi, slot, ncol)
    feat = p[slot, ncol].copy()
    tgt = yp[slot, ncol].copy()
    fin = np.isfinite(feat) & np.isfinite(tgt)
    assert int(fin.sum()) == pytest.approx(1_084_260, abs=1000)
    assert int((is_train & fin).sum()) == pytest.approx(837_303, abs=1000)


def test_build_folds_verbatim_r1():
    idx, *_ = _load()
    slot = idx["slot_row"].to_numpy()
    hour = idx["hour"].to_numpy(dtype="int64")
    day = idx["day"].to_numpy(dtype="datetime64[ns]")
    g = idx.groupby("slot_row").first()
    day_ps = np.asarray([g.loc[s, "day"] for s in range(M.N_SLOTS)], dtype="datetime64[ns]")
    hour_ps = np.asarray([g.loc[s, "hour"] for s in range(M.N_SLOTS)], dtype="int64")
    hidx_ps = day_ps + (hour_ps * np.timedelta64(1, "h"))
    panel = SimpleNamespace(n=M.N_SLOTS, m=M.N_NAMES,
                            slot_day=[pd.Timestamp(d) for d in day_ps],
                            hidx=[pd.Timestamp(h) for h in hidx_ps])
    folds_ref, td_ref, c_ref = r1.build_folds(panel)
    folds, td, c = M.build_folds(day_ps, hidx_ps)
    assert c == [int(x) for x in c_ref]
    assert len(folds) == M.N_FOLDS
    for a, b in zip(folds, folds_ref):
        assert a["f"] == b["f"]
        assert np.array_equal(a["trainmask"], b["trainmask"]), a["f"]
        assert np.array_equal(a["evalmask"], b["evalmask"]), a["f"]
    # fold 0 — warm-up (нет train-части)
    assert int(folds[0]["trainmask"].sum()) == 0


def test_standardize_deterministic():
    idx, *_ = _load()
    slot = idx["slot_row"].to_numpy()
    ncol = idx["name_col"].to_numpy()
    is_train = (idx["split"] == "train").to_numpy()
    X = np.memmap(M.DS / "features.raw", dtype="float32", mode="r",
                  shape=(len(slot), 103))
    fn = json.load(open(M.DS / "feature_names.json", encoding="utf-8"))
    grp = json.load(open(M.DS / "group.json", encoding="utf-8"))
    fi = {k: i for i, k in enumerate(fn)}
    p, yp = M.build_rv_next(X, fi, slot, ncol)
    feat = p[slot, ncol].copy()
    tgt = yp[slot, ncol].copy()
    fin = np.isfinite(feat) & np.isfinite(tgt)
    cols = M.feature_columns_70(fn, grp)
    # быстрая проверка: подвыборка 200k строк (и train, и val)
    sel = np.flatnonzero(fin)[::6][:200_000]
    Z = np.asarray(X[sel][:, [fn.index(c) for c in cols]], dtype=np.float64)
    mtr = is_train[sel]
    Z1 = M.standardize(Z, mtr)[0]
    Z2 = M.standardize(Z, mtr)[0]
    assert np.array_equal(Z1, Z2)
    # train-only: train mean ~0; std ~1 — кроме колонок с ≈нулевой дисперсией
    # в train (amihud ~1e-9-шкала, auc_close_ret ≈0 в train) — стандартизация
    # таких колонок даёт 0 (для GBDT нейтрально), и её не проверяем.
    tr = mtr
    assert float(np.abs(Z1[tr].mean(axis=0)).max()) == pytest.approx(0.0, abs=1e-6)
    raw_sd = np.nanstd(np.where(np.isfinite(Z[tr]), Z[tr], np.nan), axis=0)
    varying = raw_sd > 1e-6
    assert float(np.abs(Z1[tr][:, varying].std(axis=0) - 1.0).max()) < 1e-3


def test_r2_rankic_synthetic_anchor():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    pr = np.array([1.1, 1.9, 3.2, 3.8, 5.1, 5.9])
    r2v, n = M.r2_score(y, pr)
    assert n == 6
    assert r2v == pytest.approx(0.9931, abs=0.003)   # ss_res=0.12 / ss_tot=17.5
    icv, _ = M.rankic(y, pr)
    assert icv == pytest.approx(1.0, abs=1e-9)     # монотонно -> ранг-корр 1
    assert M.rankic(y, y)[0] == 1.0
    assert M.rankic(y, -y)[0] == pytest.approx(-1.0, abs=1e-9)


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
    assert ja["step"] == "S1" and ja["trial"] == "T-20261227-103"
    full = json.loads(Path(_CA_FULL).read_text(encoding="utf-8"))
    expected = {k: full[k] for k in full
                if k not in ("generated_utc", "elapsed_s", "payload_sha256")}
    assert ja == expected


@_DATA_GATE
@_HEAVY_GATE
@_NNR_HEAVY
def test_s1_metrics_and_verdict():
    ja = json.loads(Path(_CA_A).read_text(encoding="utf-8"))
    o, v, b = ja["oof"], ja["val"], ja["bar"]
    # гейт-числа стабильны в разумных пределах (детерминизм -> точные равенства в payload)
    assert o["n"] > 500_000
    assert o["r2"] >= 0.40                       # вола кластеризуется (S0 оракул ~0.49)
    assert o["rankic"] >= 0.60
    assert len(v["by_year"]) >= 2                # val годы
    assert b["verdict"] in ("РЕШАЕТСЯ", "НЕ решается")
    assert b["ok"] == (b["r2_oof_ok"] and b["rankic_oof_ok"] and b["val_by_year_ok"])
