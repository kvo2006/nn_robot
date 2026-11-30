"""Models package (phase 2, step 8): baseline classifiers + calibration.

Step 8 delivers the honest predictive baselines (logit + XGBoost-GPU) on top of
the frozen labels (features.md section 8, ADR-0012): training on the full train
segment with ``au * cls_w`` weights, purged walk-forward CV inside train, OOF-train
recalibration (isotonic / Platt), and a decision threshold on calibrated
validation probabilities. Test is never touched at this step.
"""
from __future__ import annotations

from nn_robot.models.baselines import (
    BaselinesConfig,
    CalibrationConfig,
    FitResult,
    LogitConfig,
    PlattCalibrator,
    ThresholdConfig,
    ThresholdResult,
    WfCvConfig,
    XgbConfig,
    apply_calibrated,
    apply_preprocess_logit,
    apply_preprocess_xgb,
    brier,
    cuda_available_xgb,
    daily_candidate_rows,
    daily_candidates_per_month,
    ece,
    feature_columns,
    fit_calibration,
    fit_logit,
    fit_preprocess_logit,
    fit_preprocess_xgb,
    fit_xgb,
    metrics_summary,
    precision_at,
    predict_proba,
    pr_auc,
    purged_wf_cv_aucpr,
    recall_at,
    recall_at_k,
    sample_weight,
    segment_mask,
    select_threshold,
    train_baseline,
    wfcv_oof_predictions,
)

__version__ = "0.1.0"

__all__ = [
    # config
    "LogitConfig",
    "XgbConfig",
    "CalibrationConfig",
    "ThresholdConfig",
    "WfCvConfig",
    "BaselinesConfig",
    # metrics
    "ece",
    "brier",
    "pr_auc",
    "precision_at",
    "recall_at",
    "recall_at_k",
    "metrics_summary",
    # preprocessing / fitting / CV
    "feature_columns",
    "sample_weight",
    "segment_mask",
    "fit_preprocess_logit",
    "apply_preprocess_logit",
    "fit_preprocess_xgb",
    "apply_preprocess_xgb",
    "fit_logit",
    "fit_xgb",
    "predict_proba",
    "cuda_available_xgb",
    "wfcv_oof_predictions",
    "purged_wf_cv_aucpr",
    "PlattCalibrator",
    "fit_calibration",
    "apply_calibrated",
    # threshold / top-level
    "daily_candidates_per_month",
    "daily_candidate_rows",
    "ThresholdResult",
    "select_threshold",
    "FitResult",
    "train_baseline",
]
