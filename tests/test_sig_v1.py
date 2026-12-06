"""Unit tests for ``src/nn_robot/models/sig_v1.py`` (W5 harness core).

Pure functions only, CPU, deterministic (RULES 7.3): SG schema contract, F4
feature contract, gate math (ΔL in same-base ×-units, real-vs-shuffled p, WFCV
used-fold counting), the judge-ready prediction frame (canonical
``PREDICTIONS_SCHEMA_V2`` + ns-day choke point), test-boundary guard and XGB
CPU determinism + CUDA fail-fast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.models.sig_v1 import (
    SG_COLUMN_COUNT,
    SG_FEATURE_COLUMNS,
    SG_NA_FLAG,
    PREDICTIONS_SCHEMA_V2,
    SigTrainConfig,
    build_judge_frame,
    cuda_available_xgb,
    drop_test_rows,
    f4_feature_columns,
    fit_xgb,
    lift_metrics,
    null_p_from_precisions,
    predict_xgb,
    select_judge_kw,
    sg_feature_columns,
    wfcv_gate,
)


# ---------------------------------------------------------------------------
# SG schema (single source: nn_robot.data.features_signature.SIGNATURE_FEATURES)
# ---------------------------------------------------------------------------


def test_sg_schema_count_and_flag():
    assert SG_COLUMN_COUNT == 27
    assert len(SG_FEATURE_COLUMNS) == 27
    assert len(set(SG_FEATURE_COLUMNS)) == 27
    assert SG_NA_FLAG == "sg_na"
    # pinned first/last names (TRIALS W5 ¶3)
    assert SG_FEATURE_COLUMNS[:2] == ("sig_L1_1", "sig_L1_2")
    assert SG_FEATURE_COLUMNS[-1] == "sig_ll_asym"


def test_sg_feature_columns_accepts_canonical():
    got = sg_feature_columns(list(SG_FEATURE_COLUMNS), 27)
    assert got == list(SG_FEATURE_COLUMNS)


def test_sg_feature_columns_missing_raises():
    with pytest.raises(ValueError, match="missing"):
        sg_feature_columns(list(SG_FEATURE_COLUMNS)[:-1], 27)


def test_sg_feature_columns_expect_mismatch_raises():
    with pytest.raises(ValueError, match="expect"):
        sg_feature_columns(list(SG_FEATURE_COLUMNS), 26)


def test_sg_feature_columns_expect_zero_disabled():
    # expect == 0 disables the count assertion (smoke/synthetic fixture)
    got = sg_feature_columns(list(SG_FEATURE_COLUMNS), 0)
    assert got == list(SG_FEATURE_COLUMNS)


# ---------------------------------------------------------------------------
# F4 feature contract (frozen F4/v1 long subset = 160)
# ---------------------------------------------------------------------------

_CORE = ["contract_id", "day", "side", "split", "y", "r_multiple",
         "barrier", "hazard"]


def _f4_cols(n_feat: int) -> list[str]:
    return _CORE + [f"g_{i}" for i in range(n_feat)]


def test_f4_feature_columns_contract():
    feats = f4_feature_columns(_f4_cols(160), 160)
    assert len(feats) == 160


def test_f4_feature_columns_drift_raises():
    with pytest.raises(ValueError, match="expect 160"):
        f4_feature_columns(_f4_cols(159), 160)


def test_f4_feature_columns_zero_disabled():
    assert len(f4_feature_columns(_f4_cols(12), 0)) == 12


# ---------------------------------------------------------------------------
# Gate math
# ---------------------------------------------------------------------------


def test_lift_metrics_formula():
    m = lift_metrics(0.40, 0.50, 0.40)
    assert m["base"] == pytest.approx(0.40)
    assert m["L_A"] == pytest.approx(1.00)
    assert m["L_B"] == pytest.approx(1.25)
    assert m["delta_lift"] == pytest.approx(0.25)


def test_lift_metrics_same_base_no_mix():
    # ΔL = (prec_B − prec_A)/base -- ONE base for both arms (W4-§7 convention);
    # equal precisions are zero regardless of base, and a shared base keeps the
    # delta in ×-units (mixing raw-rate/precisions is banned).
    m = lift_metrics(0.3, 0.3, 0.36)
    assert m["delta_lift"] == pytest.approx(0.0)
    m2 = lift_metrics(0.3, 0.3, 0.66)
    assert m2["delta_lift"] == pytest.approx(0.0)


def test_lift_metrics_bad_base_raises():
    with pytest.raises(ValueError):
        lift_metrics(0.3, 0.4, 0.0)
    with pytest.raises(ValueError):
        lift_metrics(0.3, 0.4, float("nan"))
    with pytest.raises(ValueError):
        lift_metrics(float("nan"), 0.4, 0.3)
    with pytest.raises(ValueError):
        lift_metrics(0.3, float("inf"), 0.3)


def test_null_p_formula():
    # p = (1 + #{k: prec(N_k) >= prec(B)}) / (K+1), K=21 default
    m = null_p_from_precisions(0.50, [0.4, 0.5, 0.6, 0.3])
    assert m["K"] == 4
    assert m["n_ge"] == 2        # >= includes the tie
    assert m["p"] == pytest.approx((1 + 2) / 5.0)


def test_null_p_all_below_is_1_over_k1():
    m = null_p_from_precisions(0.9, [0.1] * 21)
    assert m["K"] == 21
    assert m["n_ge"] == 0
    assert m["p"] == pytest.approx(1.0 / 22.0)


def test_null_p_all_tied_is_1():
    m = null_p_from_precisions(0.5, [0.5] * 21)
    assert m["n_ge"] == 21
    assert m["p"] == pytest.approx(1.0)


def test_null_p_empty_raises():
    with pytest.raises(ValueError):
        null_p_from_precisions(0.5, [])


def test_wfcv_gate_used_pass_counts():
    # 6 used folds, B > A in 5 -> n_pass 5; with the W5 floor (>=4/6) -> ok
    cfg = SigTrainConfig()
    folds_a = [{"fold": i, "used": True, "pr_auc": 0.30,
                "n_eval_rows": 10} for i in range(6)]
    folds_b = [{"fold": i, "used": True,
                "pr_auc": 0.31 if i < 5 else 0.29,
                "n_eval_rows": 10} for i in range(6)]
    g = wfcv_gate(folds_a, folds_b, cfg)
    assert g["n_used"] == 6
    assert g["n_pass"] == 5          # fold 5: 0.29 > 0.30 is False
    assert g["ok"] is True


def test_wfcv_gate_ok_when_4_of_6():
    cfg = SigTrainConfig()
    folds_a = [{"fold": i, "used": True, "pr_auc": 0.30,
                "n_eval_rows": 10} for i in range(6)]
    # B wins folds 0..3, loses 4,5 -> n_pass 4 >= 4 -> ok
    folds_b = [{"fold": i, "used": True,
                "pr_auc": 0.31 if i < 4 else 0.29,
                "n_eval_rows": 10} for i in range(6)]
    g = wfcv_gate(folds_a, folds_b, cfg)
    assert g["n_used"] == 6
    assert g["n_pass"] == 4
    assert g["ok"] is True


def test_wfcv_gate_ignores_unused_and_none():
    cfg = SigTrainConfig()
    folds_a = [
        {"fold": 0, "used": False, "pr_auc": None, "n_eval_rows": 0},
        {"fold": 1, "used": True, "pr_auc": None, "n_eval_rows": 5},
        {"fold": 2, "used": True, "pr_auc": None, "n_eval_rows": 5},
    ]
    folds_b = [
        {"fold": 0, "used": False, "pr_auc": None, "n_eval_rows": 0},
        {"fold": 1, "used": True, "pr_auc": 0.3, "n_eval_rows": 5},
        {"fold": 2, "used": True, "pr_auc": None, "n_eval_rows": 5},
    ]
    # fold 1: A has no PR-AUC -> not counted; fold 2: B has none -> not counted
    g = wfcv_gate(folds_a, folds_b, cfg)
    assert g["n_used"] == 0
    assert g["ok"] is False


# ---------------------------------------------------------------------------
# Judge-ready prediction frame (canonical judge contract)
# ---------------------------------------------------------------------------


def _judge_input_frame(n: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2025-09-01", periods=n)
    return pd.DataFrame({
        "contract_id": [f"Si{i % 3}H0" for i in range(n)],
        "day": days,
        "segment": ["train"] * (n // 2) + ["val"] * (n - n // 2),
        "y": rng.integers(0, 2, n).astype(int),
        "r_multiple": rng.uniform(-1.65, 1.65, n),
        "c_R": np.full(n, 0.06),
        "c_R_cash": np.full(n, 0.03),
        "cluster": [f"Si{i % 3}" for i in range(n)],
        "t1_ts": days + pd.Timedelta(days=20),
    })


def test_build_judge_frame_schema_and_ns():
    frame = _judge_input_frame()
    p = np.linspace(0.1, 0.9, len(frame))
    out = build_judge_frame(frame, p)
    assert list(out.columns) == list(PREDICTIONS_SCHEMA_V2) + ["t1_ts", "c_R_cash"]
    assert str(out["day"].dtype) == "datetime64[ns]"
    assert str(out["t1_ts"].dtype) == "datetime64[ns]"
    assert out["p_calibrated"].equals(out["p_raw"])
    np.testing.assert_allclose(out["p_raw"].to_numpy(), p)


def test_build_judge_frame_missing_col_raises():
    frame = _judge_input_frame()
    frame = frame.drop(columns=["cluster"])
    with pytest.raises(ValueError, match="missing"):
        build_judge_frame(frame, np.zeros(len(frame)))


def test_build_judge_frame_length_mismatch_raises():
    with pytest.raises(ValueError, match="length"):
        build_judge_frame(_judge_input_frame(), np.zeros(3))


def test_build_judge_frame_nonfinite_raises():
    with pytest.raises(ValueError, match="finite"):
        build_judge_frame(_judge_input_frame(),
                          np.array([0.1, np.nan, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]))


# ---------------------------------------------------------------------------
# Test boundary guard (day > val_end hard-dropped + assert)
# ---------------------------------------------------------------------------


def test_drop_test_rows_boundary():
    days = pd.to_datetime(["2025-09-26", "2025-09-26", "2025-09-27",
                           "2026-01-01"])
    frame = pd.DataFrame({"day": days, "segment": ["train", "val", "val", "test"]})
    out = drop_test_rows(frame, "2025-09-26")
    # 2025-09-26 kept (inclusive), 09-27 and 2026 dropped
    assert len(out) == 2
    assert list(out["day"].dt.date) == [pd.Timestamp("2025-09-26").date()] * 2


def test_drop_test_rows_all_before_kept():
    frame = pd.DataFrame({"day": pd.to_datetime(["2025-09-25", "2025-09-26"]),
                          "segment": ["train", "val"]})
    out = drop_test_rows(frame, "2025-09-26")
    assert len(out) == 2


# ---------------------------------------------------------------------------
# Judge kwargs / config
# ---------------------------------------------------------------------------


def test_select_judge_kw_canonical():
    kw = select_judge_kw(SigTrainConfig())
    assert kw["protocol"] == "threshold"
    assert kw["score_col"] == "p_raw"
    assert kw["holding_ts_col"] == "t1_ts"
    assert kw["max_rate"] == 10.0
    assert kw["cost_r_max"] == 0.10
    assert kw["holding"] == 30 or kw["holding"] == 7
    assert kw["max_positions"] == 3


def test_config_null_seeds():
    cfg = SigTrainConfig()
    assert len(cfg.null_seeds) == 21
    assert cfg.null_seeds[0] == 2026120601
    assert cfg.null_seeds[-1] == 2026120621


# ---------------------------------------------------------------------------
# XGB CPU determinism + CUDA fail-fast
# ---------------------------------------------------------------------------


def _xgb_frame(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    x = rng.normal(size=(n, 4))
    y = (x[:, 0] + 0.5 * x[:, 1] > 0.0).astype(int)
    frame = pd.DataFrame({f"g_{i}": x[:, i] for i in range(4)})
    frame["y"] = y
    return frame


def test_xgb_cpu_determinism():
    from nn_robot.models.sig_v1 import SigXgbConfig

    cfg = SigXgbConfig(device="cpu", n_estimators=8, max_depth=3, seed=7)
    frame = _xgb_frame()
    feats = ["g_0", "g_1", "g_2", "g_3"]
    m1 = fit_xgb(frame, cfg, feats)
    p1 = predict_xgb(m1, frame, feats)
    m2 = fit_xgb(frame, cfg, feats)
    p2 = predict_xgb(m2, frame, feats)
    np.testing.assert_array_equal(p1, p2)
    assert float(p1.min()) >= 0.0 and float(p1.max()) <= 1.0


def test_xgb_cuda_fail_fast(monkeypatch):
    from nn_robot.models.sig_v1 import SigXgbConfig

    monkeypatch.setattr("nn_robot.models.sig_v1.cuda_available_xgb",
                        lambda: False)
    cfg = SigXgbConfig(device="cuda", n_estimators=2, max_depth=2, seed=7)
    with pytest.raises(RuntimeError, match="CUDA"):
        fit_xgb(_xgb_frame(), cfg, ["g_0"])
