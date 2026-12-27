"""SURGE-3 S0 (T-20261227-103) — базовые числа меток, тесты.

Лёгкие (fast-гейт; index/targets memmap, ~2 с): доли классов
barrier_outcome_8/24, tp_before_sl_8, magnitude_8 (бинарность),
meta_8 ≡ tp_before_sl_8 100 %, движение |r8|/|r24|, up-share при |r8|≥q90,
n_test==0, детерминизм row-уровня.

Heavy (NNR_HEAVY=1, skip-гейт по assets): S1-оракул вола (rv lag-1 / R² OLS),
S2-оракул precision@k, B6-справочный EV фильтра gbdt70, канон==RERUN payload
байт-идентичен, список планок S1–S8.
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

import surge_s0_labels_20261227 as M  # noqa: E402

_VAL_END = pd.Timestamp("2025-04-23")
_CA_A = ROOT / "reports/surge-s0-20261227-a.payload.json"
_CA_B = ROOT / "reports/surge-s0-20261227-b.payload.json"
_CA_FULL = ROOT / "reports/surge-s0-20261227-a.json"

_TARGETS = ["ret_net_h1", "ret_net_h4", "ret_net_h8", "ret_net_h24",
            "rank_pct_h4", "rank_pct_h8", "rank_pct_h24", "barrier_outcome_8",
            "barrier_outcome_24", "tp_before_sl_8", "magnitude_8", "meta_8"]
_TI = {k: i for i, k in enumerate(_TARGETS)}

_DATA_GATE = pytest.mark.skipif(
    not (_CA_A.exists() and _CA_B.exists() and _CA_FULL.exists()
         and M.GB70_NPZ.exists()
         and (ROOT / "data/processed/datasets/df-c1-20261225/targets.raw").exists()),
    reason="S0 heavy: нужны reports/surge-s0-20261227-{a,b}.payload.json, "
           "reports/surge-p2-20261225-real-b.S.npz, df-c1",
)
_HEAVY_GATE = pytest.mark.skipif(
    _os.environ.get("NNR_HEAVY") != "1",
    reason="heavy: панельные блоки S0 — только NNR_HEAVY=1",
)


def _load():
    return M._load()


def _col(nm):
    _, Y, *_ = _load()
    a = np.asarray(Y[:, _TI[nm]], dtype=np.float64)
    return a[np.isfinite(a)]


# ---------------------------------------------------------------------------
# лёгкие: якоря меток
# ---------------------------------------------------------------------------

def test_barrier_outcome_8_shares():
    x = _col("barrier_outcome_8")
    sl = float(np.mean(x == 0.0))
    tp = float(np.mean(x == 1.0))
    to = float(np.mean(x == 2.0))
    assert sl == pytest.approx(0.248, abs=0.005)
    assert tp == pytest.approx(0.074, abs=0.003)
    assert to == pytest.approx(0.679, abs=0.005)
    assert abs((sl + tp + to) - 1.0) < 1e-9


def test_barrier_outcome_24_shares():
    x = _col("barrier_outcome_24")
    assert np.mean(x == 0.0) == pytest.approx(0.436, abs=0.01)
    assert np.mean(x == 1.0) == pytest.approx(0.167, abs=0.01)
    assert np.mean(x == 2.0) == pytest.approx(0.397, abs=0.01)


def test_tp_before_sl_8_rate():
    x = _col("tp_before_sl_8")
    assert np.mean(x == 1.0) == pytest.approx(0.074, abs=0.003)
    assert set(np.unique(x).tolist()) <= {0.0, 1.0}


def test_magnitude_8_rate_and_binary():
    x = _col("magnitude_8")
    assert np.mean(x == 1.0) == pytest.approx(0.546, abs=0.005)
    assert set(np.unique(x).tolist()) == {0.0, 1.0}          # бинарность


def test_meta_equals_tp_before_sl_8_100pct():
    _, Y, *_ = _load()
    a = np.asarray(Y[:, _TI["meta_8"]], dtype=np.float64)
    b = np.asarray(Y[:, _TI["tp_before_sl_8"]], dtype=np.float64)
    both = np.isfinite(a) & np.isfinite(b)
    assert both.sum() > 1_000_000
    assert np.all(a[both] == b[both])                       # 100 % строк
    assert np.all(np.isfinite(a) == np.isfinite(b))         # NaN-маска совпадает


def test_q90_abs_ret_net_h8():
    x = _col("ret_net_h8")
    assert float(np.quantile(np.abs(x), 0.90)) == pytest.approx(0.0358, abs=0.0005)


def test_share_r8_ge_4pct():
    x = _col("ret_net_h8")
    assert np.mean(np.abs(x) >= 0.04) == pytest.approx(0.0825, abs=0.002)


def test_share_r24_ge_4pct():
    x = _col("ret_net_h24")
    assert np.mean(np.abs(x) >= 0.04) == pytest.approx(0.2099, abs=0.002)


def test_up_overall_and_at_global_q90():
    x = _col("ret_net_h8")
    assert float(np.mean(x > 0.0)) == pytest.approx(0.445, abs=0.01)
    q90 = float(np.quantile(np.abs(x), 0.90))
    sel = np.abs(x) >= q90
    assert float(np.mean(sel)) == pytest.approx(0.10, abs=0.005)
    assert int(sel.sum()) == pytest.approx(119657, abs=500)
    assert float(np.mean(x[sel] > 0.0)) == pytest.approx(0.492, abs=0.005)


def test_n_test_zero_audit():
    idx, *_ = _load()
    day = idx["day"].to_numpy(dtype="datetime64[ns]")
    assert int(np.sum(day > np.datetime64(_VAL_END))) == 0   # n_test == 0
    assert idx["day"].max() <= _VAL_END
    assert idx["split"].isin(["train", "val"]).all()         # нет сегмента test


def test_class_share_deterministic():
    a = _col("barrier_outcome_8")
    r1 = float(np.mean(a == 1.0))
    r2 = float(np.mean(_col("barrier_outcome_8") == 1.0))
    assert r1 == r2


# ---------------------------------------------------------------------------
# heavy: панельные блоки + канон == RERUN
# ---------------------------------------------------------------------------

@_DATA_GATE
@_HEAVY_GATE
def test_vol_next_s1_oracle():
    idx, Y, X, tn, fn, ti, fi, slot, ncol, day, is_train = _load()
    res = M.block_b3_vol_next(X, fi, Y, ti, is_train, slot, ncol)
    v1, v15 = res["rv_1m"], res["rv_15"]
    assert v1["lag1_autocorr_pooled"] == pytest.approx(0.70, abs=0.03)
    assert v1["r2_ols_next_on_lag_pooled"] == pytest.approx(0.49, abs=0.03)
    assert v15["lag1_autocorr_pooled"] == pytest.approx(0.54, abs=0.05)
    assert v15["r2_ols_next_on_lag_pooled"] == pytest.approx(0.29, abs=0.05)
    assert res["rv_60"]["lag1_autocorr_pooled"] == v1["lag1_autocorr_pooled"]
    assert res["rv_60"]["n_pairs"] == v1["n_pairs"]


@_DATA_GATE
@_HEAVY_GATE
def test_vol_next_deterministic():
    idx, Y, X, tn, fn, ti, fi, slot, ncol, day, is_train = _load()
    r1 = M.block_b3_vol_next(X, fi, Y, ti, is_train, slot, ncol)["rv_1m"]
    r2 = M.block_b3_vol_next(X, fi, Y, ti, is_train, slot, ncol)["rv_1m"]
    assert r1 == r2


@_DATA_GATE
@_HEAVY_GATE
def test_in_play_oracle_s2():
    idx, Y, *_ = _load()
    is_train = (idx["split"] == "train").to_numpy()
    o = M.block_b4_in_play_oracle(Y, _TI, idx["slot_row"].to_numpy(),
                                  idx["name_col"].to_numpy(), is_train)
    assert o["label_share"] == pytest.approx(0.10, abs=0.002)
    assert o["precision_at_3"]["overall"] == pytest.approx(0.70, abs=0.02)
    assert o["precision_at_5"]["overall"] == pytest.approx(0.59, abs=0.03)
    assert o["precision_at_5"]["val"] > o["precision_at_5"]["overall"]


@_DATA_GATE
@_HEAVY_GATE
def test_reference_ev_filter_s5():
    idx, Y, *_ = _load()
    slot = idx["slot_row"].to_numpy()
    ncol = idx["name_col"].to_numpy()
    is_train = (idx["split"] == "train").to_numpy()
    r24 = np.asarray(Y[:, _TI["ret_net_h24"]], dtype=np.float64)
    r24p = M._scatter(r24, slot, ncol)
    g = np.load(M.GB70_NPZ)["gbdt70"].astype(np.float64)
    b6 = M.block_b6_reference_ev_gbdt70(g, r24p, is_train, slot, ncol)
    assert b6["filter_q85_overall"]["ev24_pct"] == pytest.approx(0.39, abs=0.05)
    assert b6["filter_q85_train"]["ev24_pct"] > 0.0
    assert b6["filter_q85_overall"]["n"] > 100_000


@_DATA_GATE
@_HEAVY_GATE
def test_canon_rerun_payload_byte_identical():
    pa, pb = Path(_CA_A).read_bytes(), Path(_CA_B).read_bytes()
    assert pa == pb, "канон == RERUN: payload-файлы должны быть байт-идентичны"
    ja, jb = json.loads(pa), json.loads(pb)
    assert ja == jb
    assert "generated_utc" not in ja and "elapsed_s" not in ja
    assert ja["trial"] == "T-20261227-103" and ja["step"] == "S0"
    full = json.loads(Path(_CA_FULL).read_text(encoding="utf-8"))
    expected = {k: full[k] for k in full
                if k not in ("generated_utc", "elapsed_s", "payload_sha256")}
    assert ja == expected


def test_plan_bars_registered():
    assert [p["step"] for p in M.PLAN_BARS] == ["S1", "S2", "S5", "S3", "S4",
                                                "S7", "S6", "S8"]
