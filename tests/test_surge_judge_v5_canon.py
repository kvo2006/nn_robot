"""Judge v5 — канон-тест на реальных данных (волна R0, PLAN-20261226w; ADR-0055).

Data-гейтед (`skipif` на отсутствие `.tmp/hg_hourly_300.parquet` ИЛИ
`reports/surge-p2-20261225-real-b.S.npz`); НЕ входит в fast-гейт (REПОЛНЫЙ
артефакт канона — `scripts/diag/probe_plan_policy_20261226.py`, payload
`d8c615b8…`). Панель/энтри/ATR — через ``surge_d0_20261224._load()`` (df-h1,
≤ VAL_END, n_test=0). `test` не читается (только assert в audit).

Проверяем:
(a) parity v5(None,None) ≡ v4 по метрикам книги (допуск 1e-9: n/evg/mean/p5/worst/dd);
(b) PASS-точка k=5 both90 dec=0.65 floor=-0.02 == mean 3.364 / p5 −2.20 / worst −2.66 /
    dd −7.07 (допуск 1e-9, детерминировано), n=2240, PASS=true;
(c) audit ``n_test_in_aggregates == 0``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "diag"))

import surge_d0_20261224 as s0  # noqa: E402
from nn_robot.signal.surge_judge_v4 import judge_hh_v4  # noqa: E402
from nn_robot.signal.surge_judge_v5 import judge_hh_v5  # noqa: E402

_REAL_S = ROOT / "reports/surge-p2-20261225-real-b.S.npz"
_TMP_PQ = ROOT / ".tmp/hg_hourly_300.parquet"

pytestmark = pytest.mark.skipif(
    not (_TMP_PQ.exists() and _REAL_S.exists()),
    reason="real-data canon assets missing "
           "(.tmp/hg_hourly_300.parquet / reports/surge-p2-20261225-real-b.S.npz)",
)


def _load_fixture():
    """Панель/энтри/ATR/маски — ровно как в канон-раннере probe_plan_policy_20261226."""
    panel, ep, _S_n1, *_rest, orc, ret24m, mk, atr = s0._load()
    S = {kk: vv.astype(np.float64) for kk, vv in np.load(_REAL_S).items()}
    hidx_ts = pd.to_datetime(np.asarray(panel.hidx))
    hour = np.asarray(panel.slot_hour)
    v = pd.Series(mk).rolling(60, min_periods=30).std().to_numpy()
    q90 = float(np.nanquantile(v[hidx_ts <= s0.TRAIN_END], 0.90))
    masks = {"none": np.ones(panel.n, bool),
             "h11": np.where(np.isfinite(v), hour >= 11, True),
             "both90": np.where(np.isfinite(v), (hour >= 11) & (v <= q90), True)}
    return panel, ep, S, masks, atr


def _run(panel, ep, Sm, mask, k, sizing_dec, floor_mtd, atr):
    return judge_hh_v5(panel, np.array(Sm, dtype=np.float64, copy=True), entry_map=ep,
                       signed=True, k=k, liq=True, guards=True, warmup_days=60, sl=s0.SL_ATR,
                       tp_mult=4.0, H=s0.H_CANON, wall_cap=s0.WALL_CANON, atr=atr, k_sl=2.0,
                       sl_floor=s0.SL_ATR, tp_rule="4sl", risk_sum_cap=0.05, allow=mask,
                       sizing_dec=sizing_dec, floor_mtd=floor_mtd)


def _book_subset(r, k):
    b = s0._book(r, k)
    return {key: b[key] for key in ("n", "ev_gross_bp", "mean_pct", "p5_pct",
                                    "worst_pct", "maxdd_pct")}


def test_v5_parity_with_v4_metrics_on_real_data():
    panel, ep, S, masks, atr = _load_fixture()
    mask = masks["none"]
    rv4 = judge_hh_v4(panel, np.array(S["gbdt70"], dtype=np.float64, copy=True), entry_map=ep,
                      signed=True, k=8, liq=True, guards=True, warmup_days=60, sl=s0.SL_ATR,
                      tp_mult=4.0, H=s0.H_CANON, wall_cap=s0.WALL_CANON, atr=atr, k_sl=2.0,
                      sl_floor=s0.SL_ATR, tp_rule="4sl", risk_sum_cap=0.05, allow=mask)
    rv5 = judge_hh_v5(panel, np.array(S["gbdt70"], dtype=np.float64, copy=True), entry_map=ep,
                      signed=True, k=8, liq=True, guards=True, warmup_days=60, sl=s0.SL_ATR,
                      tp_mult=4.0, H=s0.H_CANON, wall_cap=s0.WALL_CANON, atr=atr, k_sl=2.0,
                      sl_floor=s0.SL_ATR, tp_rule="4sl", risk_sum_cap=0.05, allow=mask,
                      sizing_dec=None, floor_mtd=None)
    b4 = _book_subset(rv4, 8)
    b5 = _book_subset(rv5, 8)
    keys = ("n", "ev_gross_bp", "mean_pct", "p5_pct", "worst_pct", "maxdd_pct")
    for kk in keys:
        assert abs(b5[kk] - b4[kk]) < 1e-9, f"parity metric {kk}: v5 {b5[kk]} vs v4 {b4[kk]}"


def test_pass_point_k5_both90_dec065_floor_m02():
    panel, ep, S, masks, atr = _load_fixture()
    r = _run(panel, ep, S["gbdt70"], masks["both90"], 5, 0.65, -0.020, atr)
    b = _book_subset(r, 5)
    expected = {"n": 2240, "ev_gross_bp": 69.8, "mean_pct": 3.364, "p5_pct": -2.20,
                "worst_pct": -2.66, "maxdd_pct": -7.07}
    for kk, ev in expected.items():
        assert abs(b[kk] - ev) < 1e-9, f"PASS-точка {kk}: got {b[kk]}, expected {ev}"
    assert b["mean_pct"] >= 3.0 and b["p5_pct"] >= -3.0 and b["worst_pct"] >= -3.0 \
        and b["maxdd_pct"] >= -10.0, "T-20261217-54 не выполнен"
    assert r.audit["n_test_in_aggregates"] == 0, "тест-сегмент прочитан (нарушение ADR-0044)"


def test_audit_n_test_zero_real_data():
    panel, ep, S, masks, atr = _load_fixture()
    r = _run(panel, ep, S["gbdt70"], masks["none"], 8, None, None, atr)
    assert r.audit["n_test_in_aggregates"] == 0
    assert r.audit["lookahead_ok"] is True
