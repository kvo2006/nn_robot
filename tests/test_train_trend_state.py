"""CLI-level tests for scripts/train_trend_state.py (PLAN-20261207 P0-a,
T-20261207-01): config <-> module-default parity, report rendering determinism,
the kill_chop day-block bootstrap integration (imported via scripts), and the
saw/always-T control anchors.

The full canonical run against the real pool + daily lake (8769/2114 anchors)
is executed by the CLI and asserted by the A1/A2 wave; it is NOT run inside
pytest (it reads ~522 daily parquet files and is covered by run.ps1).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import nn_robot.models.trend_state as ts  # noqa: E402
from scripts.kill_chop_channel import day_block_levels  # noqa: E402

CONFIG = ROOT / "configs/train_trend_state.yaml"


def _cfg() -> dict:
    with CONFIG.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def test_config_module_default_parity():
    c = _cfg()
    assert c["frac"] == ts.FRAC_MAIN
    assert c["n_boot"] == ts.N_BOOT
    assert c["seed"] == ts.SEED
    assert c["n_null"] == ts.N_NULL
    assert c["wfcv_folds"] == ts.WFCV_FOLDS
    assert c["wfcv_n_pass_min"] == ts.WFCV_N_PASS_MIN
    assert c["wfcv_k_min"] == ts.WFCV_K_MIN
    assert c["wfcv_n_min"] == ts.WFCV_N_MIN
    assert abs(c["wfcv_fold_t_min"] - ts.WFCV_FOLD_T_MIN) < 1e-12
    assert abs(c["gate_t_pass"] - ts.GATE_T_PASS) < 1e-12
    assert abs(c["gate_t_partial_lo"] - ts.GATE_T_PARTIAL_LO) < 1e-12
    assert abs(c["gate_lb_ok"] - ts.GATE_LB_OK) < 1e-12
    assert abs(c["gate_null_alpha"] - ts.GATE_NULL_ALPHA) < 1e-12
    assert c["h"] == 30 and c["k_sl"] == 1.0 and c["k_tp"] == 1.65
    assert c["estimator"]["class"] == "sklearn.linear_model.LogisticRegression"
    assert c["estimator"]["random_state"] == 0 and c["estimator"]["n_jobs"] == 1
    assert c["family_dummies"] is True
    assert c.get("tau_fixed") == ts.TAU_FIXED


def test_config_anchor_block():
    c = _cfg()["anchors"]
    assert c["n_train_adm"] == 8769
    assert c["n_val_adm"] == 2114
    assert abs(c["t_train"] - 0.7406) <= 2e-3
    assert abs(c["t_val"] - 0.7365) <= 2e-3
    assert c["n_val_t"] == 1557


def test_config_controls():
    c = _cfg()
    assert abs(c["saw_control"] - ts.T_SAW) < 1e-12        # static 0.8421 (EXP-20261207-001)
    assert abs(c["always_t_val"] - ts.ALWAYS_T_VAL) < 1e-12
    assert c["val_end"] == "2025-09-26"


def test_report_md_deterministic():
    from scripts.train_trend_state import _fmt_md
    sample = {
        "run_id": "TREND-TEST", "h": 30, "k_sl": 1.0, "k_tp": 1.65, "frac": 0.13,
        "n_boot": 2000, "seed": 20261206, "git_sha": "deadbeef",
        "anchors": {"n_train_adm": 8769, "n_val_adm": 2114, "T_train": 0.7406,
                    "T_val": 0.7365, "n_val_T": 1557, "n_val_days": 500, "ok": True},
        "har": {"n_fit_rows": 8000, "coefs": {"beta0": -9.1, "beta_d": 0.2,
                                              "beta_w": 0.3, "beta_m": 0.4, "n": 8000}},
        "model": {"features": list(ts.FEATURES),
                  "family_dummies": ["fam_AF", "fam_BR"],
                  "n_family_dummies": 2, "tau_fixed": 1.0,
                  "n_params": 8, "beta_log_width": 0.2,
                  "width_sign_ok": True,
                  "params": {f: 0.1 for f in ts.FEATURES}},
        "brier": {"n": 2000, "brier_main": 0.20, "brier_atr": 0.22, "skill": 0.08},
        "selection": {"n_pop": 2100, "k": 273, "coverage": 0.99, "n": 273,
                      "rate_per_month": 11.4, "T_prime": 0.84},
        "gate": {"T_prime_13": 0.84, "lb_13": 0.81, "diff_ci": [-0.02, 0.04],
                 "wfcv": {"n_pass": 4, "folds_n": 5}, "null": {"p": 0.03},
                 "skill": 0.08, "result": "PARTIAL"},
        "controls": {"saw_control_T_prime_13": 0.8421, "always_T_val": 0.7365,
                     "random_select": {"mean": 0.74, "sd": 0.02},
                     "by_year": {"years": [{"year": 2024, "T_prime": 0.85, "n": 120},
                                           {"year": 2025, "T_prime": 0.83, "n": 153}]},
                     "max_cell_null": {"p": 0.3, "best_cell": "jump_share_hi",
                                       "obs_max": 0.75},
                     "n_cross": {"spearman_vs_p_hat": 0.1, "mean_selected": 1.0,
                                 "mean_all": 0.9, "n_val_rows_finite_cross": 2000}},
        "anchors_ok": True,
        "shas": {"pool": "abc", "daily_lake_marker": "def", "null_levels": "0123"},
    }
    a = _fmt_md(sample)
    b = _fmt_md(sample)
    assert a == b
    assert "TREND-TEST" in a
    assert "PARTIAL" in a


def test_day_block_levels_introspection():
    rng = np.random.default_rng(20261206)
    days = np.array([np.datetime64("2024-01-%02d" % (d + 1), "ns") for d in range(30)])
    t = (rng.random(300) < 0.8).astype(float)
    ds = np.repeat(days, 10)
    reps, lb, diff = day_block_levels(t, ds, n_boot=500, seed=20261206)
    assert reps.shape == (500,)
    assert 0.0 <= lb <= 1.0
    assert np.isclose(lb, np.quantile(reps, 0.025), rtol=0.01)
    # deterministic for a fixed seed
    reps2, lb2, _ = day_block_levels(t, ds, n_boot=500, seed=20261206)
    assert np.array_equal(reps, reps2)
    assert lb == lb2
    assert lb <= t.mean() + 1e-9
