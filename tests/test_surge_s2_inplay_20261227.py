"""SURGE-3 S2 (T-20261227-103) — «в игре» (|ret_net_h8| ≥ q90; билд), тесты.

Лёгкие (fast-гейт; memmap df-c1, ~2-3 c): сборка метки y = 1[|ret_net_h8| ≥ q90_train]
(PIT: q90 только по train), 70 фич = base62+cal8, verbatim-сверка build_folds с r1/S1,
детерминизм per-slot precision@k на синтетике, AUC-якорь, n_test==0, оракул-sanity.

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
import surge_s2_inplay_20261227 as M  # noqa: E402

_VAL_END = pd.Timestamp("2025-04-23")
_CA_A = ROOT / "reports/surge-s2-20261227-a.payload.json"
_CA_B = ROOT / "reports/surge-s2-20261227-b.payload.json"
_CA_FULL = ROOT / "reports/surge-s2-20261227-a.json"

_DATA_GATE = pytest.mark.skipif(
    not (ROOT / "data/processed/datasets/df-c1-20261225/targets.raw").exists(),
    reason="S2: нужен df-c1",
)
_HEAVY_GATE = pytest.mark.skipif(
    not (_CA_A.exists() and _CA_B.exists() and _CA_FULL.exists()),
    reason="S2 heavy: нужны reports/surge-s2-20261227-{a,b}.payload.json + a.json",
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
    a8, fin, q90_train, y, q90_global = M.build_inplay_label(Y, ti, is_train)
    return idx, Y, X, tn, fn, grp, slot, ncol, day, is_train, a8, fin, q90_train, y, q90_global


def test_label_q90_from_train_pit():
    *_rest, a8, fin, q90_train, y, q90_global = _label_arrays()
    # PIT: q90_train — квантиль |r8| ТОЛЬКО по train-строкам (val/test не участвуют)
    tr_fin = _load()[9] & fin          # is_train
    q_ref = np.quantile(a8[tr_fin], 0.90)
    assert q90_train == pytest.approx(q_ref, abs=0.0)
    assert 0.02 < q90_train < 0.06     # |r8|-хвост: ~3-5 % (S0 global 3.575 %)
    # y конечен ровно там же, где конечен ret_net_h8
    assert np.all(np.isfinite(y[fin]))
    assert np.all(y[~fin] == 0.0)
    # базовая ставка по train ≈ 0.10 (0.90-квантиль)
    share_tr = float(np.mean(y[tr_fin]))
    assert 0.08 < share_tr < 0.12


def test_label_coverage_counts():
    idx, *_ = _load()
    slot = idx["slot_row"].to_numpy()
    *_rest, a8, fin, q90_train, y, q90_global = _label_arrays()
    assert int(fin.sum()) > 1_000_000
    assert int((_load()[9] & fin).sum()) > 700_000      # train конечных
    assert y[fin].sum() > 100_000                       # ~10 % label=1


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


def test_precision_at_k_synthetic():
    slot = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2])
    ncol = np.arange(len(slot))
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1], dtype=float)
    score = np.array([.9, .8, .7, .6, .5, .1, .1, .2, .3, .9, .8, .5, .4, .3])
    pooled, ns, per = M.precision_at_k_per_slot(slot, ncol, score, y, k=5)
    # slot 0: топ-5 по score (0.9,0.8,0.7,0.6,0.5) → y [1,0,1,0,0] → 0.4
    # slot 1: топ-5 по score (0.9,0.8,0.3,0.2,0.1) → y [1,0,0,0,0] → 0.2
    # slot 2: 3 строки <5 → исключается
    assert pooled == pytest.approx(0.3, abs=1e-9)
    assert ns == 2
    assert per == pytest.approx([0.4, 0.2], abs=1e-9)
    # модель-идеал: 5 положительных и один негатив → топ-5 ровно положительные → 1.0
    y0 = np.array([0, 1, 1, 1, 1, 1], dtype=float)
    s0 = np.array([0, 1, 1, 1, 1, 1], dtype=float)
    assert M.precision_at_k_per_slot(np.zeros(6, int), np.arange(6), s0, y0, k=5)[0] == 1.0


def test_auc_synthetic():
    assert M.auc_binary(np.array([0, 1, 0, 1]), np.array([.1, .2, .3, .4]))[0] == pytest.approx(0.75)
    assert M.auc_binary(np.array([0, 0, 1, 1, 1]), np.array([.1, .2, .3, .4, .5]))[0] == pytest.approx(1.0)
    assert M.auc_binary(np.ones(3), np.zeros(3))[0] is None       # нет негативных


@_DATA_GATE
def test_oracle_sanity():
    """Оракул по |r8| (та же метка q90_train) ≈ 0.59 (S0) — потолок ранжирования."""
    *_rest, a8, fin, q90_train, y, q90_global = _label_arrays()
    slot, ncol = _load()[6], _load()[7]
    pooled, ns, _ = M.precision_at_k_per_slot(slot[fin], ncol[fin], a8[fin], y[fin], k=5)
    assert pooled is not None and 0.45 < pooled < 0.75
    assert ns > 15_000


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
    assert ja["step"] == "S2" and ja["trial"] == "T-20261227-103"
    full = json.loads(Path(_CA_FULL).read_text(encoding="utf-8"))
    expected = {k: full[k] for k in full
                if k not in ("generated_utc", "elapsed_s", "payload_sha256")}
    assert ja == expected


@_DATA_GATE
@_HEAVY_GATE
@_NNR_HEAVY
def test_s2_metrics_and_verdict():
    ja = json.loads(Path(_CA_A).read_text(encoding="utf-8"))
    o, v, b = ja["oof"], ja["val"], ja["bar"]
    # гейт-числа в зарегистрированных пределах
    assert o["n_rows"] > 400_000
    assert 0.08 < ja["label"]["base_rate"]["train"]["share"] < 0.12
    assert ja["label"]["q90_train_pct"] == pytest.approx(3.5, abs=0.5)
    assert b["verdict"] in ("РЕШАЕТСЯ", "НЕ решается")
    assert b["ok"] == (b["precision5_oof_ok"] and b["val_by_year_ok"])
    assert b["precision5_oof_ok"] == (o["precision_at_5"] >= 0.25)
