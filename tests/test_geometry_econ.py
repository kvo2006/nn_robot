"""Synthetic tests for ``scripts/geometry_econ.py`` cell economics (P1).

No network / no tokens / no data lake. The cell-row arithmetic (base_all /
base_cost_ok / hold / throughput / c_R_median / b_net / EV / required lift /
returns per quarter / underpowered / day-block CI), the gates and the CLI
refusal when the pool control did not converge are pinned on a tiny synthetic
pool built with ``first_passage.build_pool``.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.backtest.first_passage import (
    build_pool,
    day_block_ci,
)
from nn_robot.data.labels_v2 import LabelsV2Config

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "geometry_econ.py"

_ge = None  # module cache


def ge() -> "module":
    global _ge
    if _ge is None:
        spec = importlib.util.spec_from_file_location("geometry_econ_under_test", SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _ge = mod
    return _ge


def fdays(n: int, start: str = "2023-01-02") -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.bdate_range(start, periods=n))


def make_daily(n: int = 140) -> pd.DataFrame:
    """Rising daily path from ~100k (step 300/day, range ~2.4%): atr_pct
    ~0.027 (cost-ok: c_R ~0.05 < 0.10 on the real fee/margin basis) and TP
    touches for long windows (~30 bars x 0.3% = 9% climb vs TP 4.5%) so
    base_cost_ok > 0 and the cell arithmetic is meaningful."""
    days = fdays(n)
    rows = []
    close = 100_000.0
    for d in days:
        o = close
        c = close + 300.0
        h = max(o, c) * 1.012
        l = min(o, c) * 0.988
        rows.append((pd.Timestamp(d).normalize(), o, h, l, c, 1000, 1))
        close = c
    return pd.DataFrame(rows, columns=["TRADEDATE", "OPEN", "HIGH", "LOW",
                                       "CLOSE", "VOLUME", "OPENPOSITION"])


def make_front(days: pd.DatetimeIndex) -> pd.DataFrame:
    rows = []
    for idx, d in enumerate(days):
        rows.append({
            "asset": "Si", "cluster": "currency", "secid": "SiA9",
            "day": pd.Timestamp(d).normalize(), "days_to_expiry": float(60 - idx),
            "is_roll_window": bool((60 - idx) <= 5), "front_switch": False,
            "oi": 1.0, "volume": 1.0, "n_candidates": 1, "is_gap": False,
        })
    return pd.DataFrame(rows)


def _cfg() -> LabelsV2Config:
    return LabelsV2Config(
        k_sl=1.0, k_tp=1.65, h_trading_days=30, atr_period=14,
        entry_slippage_bps=2.0, gap_slippage_bps=10.0,
        window_utc_min=["15:45", "16:05"], split_fractions=[0.70, 0.15, 0.15],
        purge_horizon="H", embargo_days=5)


@pytest.fixture(scope="module")
def pool() -> pd.DataFrame:
    n = 140
    days = fdays(n)
    front = make_front(days)
    lake = {"SiA9": make_daily(n)}
    return build_pool(front, lake, cfg=_cfg(), ksl=(1.0,), ktp=(1.65,),
                      hlevels=(5, 30), hmax=30)


def test_cell_row_fields_and_gates(pool) -> None:
    r = ge().cell_row(pool, k_sl=1.0, k_tp=1.65, h=30,
                      n_boot=200, seed=5)
    assert r["k_sl"] == 1.0 and r["k_tp"] == 1.65 and r["h"] == 30
    assert r["n_valid_H"] > 0
    assert 0 <= r["n_cost_ok"] <= r["n_valid_H"]
    assert r["underpowered"]  # synthetic n_cost_ok < 300
    assert 0.0 <= r["base_all"] <= 1.0
    assert 0.0 <= r["base_cost_ok"] <= 1.0
    assert r["hold"] > 0 or np.isnan(r["hold"])
    if not np.isnan(r["throughput"]):
        assert r["throughput"] > 0
    # b_net = ratio - c_R_median (cost-additive, plan 2.5)
    assert np.isclose(r["b_net"], r["ratio"] - r["c_R_median"])
    # ev_at_measured_p = p*b - (1-p)
    p = r["base_cost_ok"]
    assert np.isclose(r["ev_at_measured_p"], p * r["b_net"] - (1 - p))
    assert np.isclose(r["ev_at_p070"], 0.70 * r["b_net"] - 0.30)
    assert np.isclose(r["required_lift"], 0.70 / p)
    if r["b_net"] is not None:
        expected_rq = 100.0 * 0.004 * (r["throughput"] * 3) * r["ev_at_measured_p"]
        assert np.isclose(r["returns_quarter_pct"], expected_rq)
    assert r["gate_ok"] in (True, False)


def test_cell_row_cost_ok_ci_deterministic(pool) -> None:
    a = ge().cell_row(pool, k_sl=1.0, k_tp=1.65, h=30, n_boot=200, seed=7)
    b = ge().cell_row(pool, k_sl=1.0, k_tp=1.65, h=30, n_boot=200, seed=7)
    assert a["base_cost_ok_ci_95"] == b["base_cost_ok_ci_95"]
    assert a["ev_ci_95"] == b["ev_ci_95"]
    if a["base_cost_ok_ci_95"] is not None:
        lo, hi = a["base_cost_ok_ci_95"]
        assert 0.0 <= lo <= hi <= 1.0
        assert lo - 1e-9 <= a["base_cost_ok"] <= hi + 1e-9


def test_cell_row_n_cost_ok_zero(pool) -> None:
    # force all cost-ok false for k_sl=1.0 -> empty row, gate_ok False
    p = pool.assign(**{f"cOk_1.00": False})
    r = ge().cell_row(p, k_sl=1.0, k_tp=1.65, h=30)
    assert r["n_cost_ok"] == 0
    assert r["gate_ok"] is False
    for col in ("base_cost_ok", "throughput", "ev_at_measured_p", "b_net"):
        assert np.isnan(r[col]) if col in r else True


def test_cell_row_excludes_test_segment(pool) -> None:
    r = ge().cell_row(pool, k_sl=1.0, k_tp=1.65, h=30)
    seg_mask = pool["segment"].to_numpy() != "test"
    adm = (pool[f"adm_30"].to_numpy(dtype=bool) & seg_mask).sum()
    assert r["n_valid_H"] == int(adm)


def test_different_h_affects_valid_count(pool) -> None:
    r5 = ge().cell_row(pool, k_sl=1.0, k_tp=1.65, h=5)
    r30 = ge().cell_row(pool, k_sl=1.0, k_tp=1.65, h=30)
    assert r5["n_valid_H"] > r30["n_valid_H"]


def test_cli_refuses_unconverged_control(pool, tmp_path) -> None:
    mod = ge()
    root = tmp_path / "processed" / "RUN-20261205-econfail"
    root.mkdir(parents=True)
    pool.reset_index(drop=True).to_parquet(root / "pool.parquet", index=False)
    run = {"run_id": "RUN-20261205-econfail", "grid": {"k_sl": [1.0],
                                                       "k_tp": [1.65],
                                                       "h": [30]},
           "control": {"control_ok": False}}
    (root / "run.json").write_text(json.dumps(run), encoding="utf-8")
    rc = mod.main(["--run-id", "RUN-20261205-econfail",
                   "--processed-dir", str(tmp_path / "processed")])
    assert rc == 3
