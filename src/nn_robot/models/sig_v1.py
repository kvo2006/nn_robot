r"""W5 (PLAN-20261206 §5) — path-signature (SG) incremental lift harness over F4.

Pre-registered ``T-20261206-05`` (docs/experiments/TRIALS.md W5 block). Three
GBDT-XGBoost-GPU arms over the frozen long universe (labels_v2
``RUN-20261203-W02lab-1/long``, ADR-0020 1.0/1.65/H30, 12 940 rows):

    A   = GBDT(F4, 160)
    B   = GBDT(F4 + SG, 160 + 27 + sg_na)
    N_k = GBDT(F4 + SG_shuf_k)   k = 1..K (= 21), seeds 2026120601..2026120621

Protocol per arm (identical): purged walk-forward WFCV 7 folds / purge 7 /
embargo 5 (``wf_cv_folds_v2``; fold 0 is the warm-up prefix, >= 6 used folds),
final fit on the full train segment, val ``p_raw`` (no calibration — the judge
ranks by ``p_raw``, ``DEFAULT_SCORE_COL``).

Judge = the canonical ``scripts/eval_harness.py`` on B (+ in-process
``judge_metrics`` for A/N_k/stress with the same kwargs). Gate
(``T-20261206-05``, pre-registered):

    base = judge always_long precision on val (occupancy base)
    L_A = prec_A / base,  L_B = prec_B / base,  ΔL = L_B − L_A   (×-units)
    p    = (1 + #{k : prec(N_k) >= prec_B}) / (K + 1)
    wfcv_ok = B PR-AUC > A PR-AUC in >= 4/6 used WFCV folds
    PASS  ⇔  ΔL >= +0.07  ∧  p <= 0.05  ∧  wfcv_ok

Read-only w.r.t. test: rows with ``day > VAL_END`` (2025-09-26) are hard-dropped
and a fail-fast assert then guarantees none remain; frozen labels / F4 / SG are
**read-only** (never rebuilt here — the SG feature builder is a separate task).
Ledger row (channel ``sig-path``) is appended only by the CLI in non-smoke mode.

All functions in this module are **pure** (I/O and RNG live in
``scripts/train_w5.py``); determinism comes from xgboost
``deterministic_histogram`` + seeded config.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from nn_robot.data.features_signature import SIG_FLAG, SIGNATURE_FEATURES
from nn_robot.models.baselines import pr_auc
from nn_robot.models.gbdt_v2 import (
    PREDICTIONS_SCHEMA_V2,
    WfCvV2Config,
    cuda_available_xgb,
    wf_cv_folds_v2,
)

# ---------------------------------------------------------------------------
# SG signal-path block schema (single source of truth: the SG builder's
# canonical signature — TRIALS W5 ¶3, 27 features + sg_na flag)
# ---------------------------------------------------------------------------

#: the 27 SG feature names (TRIALS W5 ¶3); exact count is a hard contract.
SG_FEATURE_COLUMNS: tuple[str, ...] = tuple(SIGNATURE_FEATURES)
SG_NA_FLAG: str = SIG_FLAG
SG_COLUMN_COUNT = len(SG_FEATURE_COLUMNS)          # 27


# ---------------------------------------------------------------------------
# Config (pydantic, mirrors configs/train_w5.yaml)
# ---------------------------------------------------------------------------


class SigXgbConfig(BaseModel):
    """Deterministic XGBoost-GPU classifier params shared by all three arms."""

    n_estimators: int = 500
    learning_rate: float = 0.05
    max_depth: int = 4
    subsample: float = 0.85
    colsample_bytree: float = 0.85
    min_child_weight: float = 5.0
    reg_lambda: float = 1.0
    max_bin: int = 256
    eval_metric: str = "logloss"
    device: str = "cuda"                 # fail-fast: no CUDA -> RuntimeError
    deterministic_histogram: bool = True
    seed: int = 20261206


class SigWfConfig(BaseModel):
    """Purged walk-forward geometry for the W5 protocol (TRIALS W5 ¶5)."""

    folds: int = 7                       # fold 0 = warm-up -> 6 eval blocks
    purge_trading_days: int = 7          # pre-registered (NOT H=30)
    embargo_trading_days: int = 5        # matches frozen split
    min_train_fraction: float = 0.20     # skip fold 0 only -> used = 6
    require_used_folds: int = 6          # fail-fast floor on used folds


class SigJudgeConfig(BaseModel):
    """kwargs for the canonical judge (scripts/eval_harness.judge_metrics)."""

    selectivity: float = 0.025           # unused by threshold protocol (kept)
    score_col: str = "p_raw"             # DEFAULT_SCORE_COL
    protocol: str = "threshold"          # ADR-0017 amend
    max_rate: float = 10.0               # cap trades/month
    cost_r_max: float = 0.10             # c_R <= 0.10 (ADR-0015/0018)
    holding: int = 7                     # H trading days
    max_positions: int = 3               # portfolio limit
    holding_ts_col: str = "t1_ts"        # per-row holding


class SigGateConfig(BaseModel):
    """W5 pre-registered gate thresholds (T-20261206-05)."""

    delta_lift_min: float = 0.07         # ΔL = L_B − L_A (×-units)
    null_p_max: float = 0.05             # real-vs-shuffled p
    wfcv_n_pass_min: int = 4             # B>A in >= 4/6 used folds
    wfcv_n_used_min: int = 6


class SigTrainConfig(BaseModel):
    """Whole ``train_w5:`` block of configs/train_w5.yaml."""

    model_config = ConfigDict(extra="ignore")   # YAML path keys are CLI-only

    val_end: str = "2025-09-26"          # test never read beyond this
    seed: int = 20261206
    xgb: SigXgbConfig = SigXgbConfig()
    walk_forward: SigWfConfig = SigWfConfig()
    judge: SigJudgeConfig = SigJudgeConfig()
    gate: SigGateConfig = SigGateConfig()
    null_seeds: tuple[int, ...] = tuple(
        int(f"20261206{i:02d}") for i in range(1, 22))   # 2026120601..2026120621
    expect_f4_features: int = 160        # F4 long-subset feature count (contract)
    expect_sg_features: int = SG_COLUMN_COUNT


# ---------------------------------------------------------------------------
# Model helpers (pure; xgboost imported lazily)
# ---------------------------------------------------------------------------
def fit_xgb(
    frame: pd.DataFrame,
    cfg: SigXgbConfig,
    feature_columns: Sequence[str],
):
    """Deterministic XGBoost-GPU binary classifier ``frame[features] -> y``.

    ``y`` must be present on ``frame`` (0/1). CUDA requested -> fail-fast when
    unavailable (RULES 6: no silent CPU fallback).
    """
    if "y" not in frame.columns:
        raise ValueError("fit_xgb needs a 'y' column on frame")
    import xgboost as xgb

    if str(cfg.device).startswith("cuda") and not cuda_available_xgb():
        raise RuntimeError(
            "W5 XGBoost device='cuda' requested but CUDA unavailable; "
            "refusing a silent CPU fallback (RULES 6)")
    X = frame[list(feature_columns)]
    y = pd.to_numeric(frame["y"], errors="coerce").to_numpy(dtype=np.int64)
    params = dict(
        n_estimators=int(cfg.n_estimators),
        learning_rate=float(cfg.learning_rate),
        max_depth=int(cfg.max_depth),
        subsample=float(cfg.subsample),
        colsample_bytree=float(cfg.colsample_bytree),
        min_child_weight=float(cfg.min_child_weight),
        reg_lambda=float(cfg.reg_lambda),
        eval_metric=str(cfg.eval_metric),
        device=str(cfg.device),
        tree_method="hist",
        max_bin=int(cfg.max_bin),
        deterministic_histogram=bool(cfg.deterministic_histogram),
        random_state=int(cfg.seed),
        verbosity=0,
    )
    model = xgb.XGBClassifier(**params)
    model.fit(X, y)
    return model


def predict_xgb(
    model: Any,
    frame: pd.DataFrame,
    feature_columns: Sequence[str],
) -> np.ndarray:
    """``P(y=1)`` via predict_proba[:, 1], float64."""
    X = frame[list(feature_columns)]
    return model.predict_proba(X)[:, 1].astype(np.float64)


# ---------------------------------------------------------------------------
# Purged walk-forward WFCV + gate (pure)
# ---------------------------------------------------------------------------


def wfcv_arm(
    dataset: pd.DataFrame,
    cfg: SigTrainConfig,
    feature_columns: Sequence[str],
) -> dict[str, Any]:
    """Purged walk-forward WFCV of one arm against ``y`` (train segment only).

    Uses the project's expanding purged geometry (:func:`wf_cv_folds_v2`, needs
    ``day``/``segment``/``t1_day``/``y``). Returns ``oof_p`` (NaN for rows
    never evaluated) and per-fold rows carrying ``pr_auc`` on each used eval
    block (NaN when the block has no positives).
    """
    need = {"day", "segment", "t1_day", "y"}
    missing = need - set(dataset.columns)
    if missing:
        raise ValueError(f"wfcv_arm dataset missing columns: {sorted(missing)}")
    wf = WfCvV2Config(
        folds=int(cfg.walk_forward.folds),
        purge_trading_days=int(cfg.walk_forward.purge_trading_days),
        embargo_trading_days=int(cfg.walk_forward.embargo_trading_days),
        min_train_fraction=float(cfg.walk_forward.min_train_fraction),
    )
    folds = wf_cv_folds_v2(dataset, wf)
    oof = np.full(len(dataset), np.nan, dtype=np.float64)
    y = pd.to_numeric(dataset["y"], errors="coerce").to_numpy(dtype=np.int64)
    rows: list[dict[str, Any]] = []
    for tr_mask, ev_mask, info in folds:
        row: dict[str, Any] = dict(info)
        if not info["used"]:
            row.update(pr_auc=None, n_eval_rows=0, n_pos_eval=0, oof_rows=0)
            rows.append(row)
            continue
        tr_idx = np.flatnonzero(tr_mask)
        ev_idx = np.flatnonzero(ev_mask)
        if len(tr_idx) == 0 or len(ev_idx) == 0:
            row.update(used=False, reason="empty_fold",
                       pr_auc=None, n_eval_rows=0, n_pos_eval=0, oof_rows=0)
            rows.append(row)
            continue
        model = fit_xgb(dataset.iloc[tr_idx], cfg.xgb, feature_columns)
        p = predict_xgb(model, dataset.iloc[ev_idx], feature_columns)
        oof[ev_idx] = p
        y_ev = y[ev_idx]
        n_pos = int((y_ev == 1).sum())
        row.update(
            n_eval_rows=int(len(ev_idx)),
            n_pos_eval=n_pos,
            n_eval_days=int(pd.to_datetime(dataset["day"].iloc[ev_idx]).nunique()),
            pr_auc=pr_auc(y_ev, p) if n_pos else None,
            oof_rows=int(len(ev_idx)),
        )
        rows.append(row)
    return {"oof_p": oof, "folds": rows}


def wfcv_gate(
    folds_a: Sequence[Mapping[str, Any]],
    folds_b: Sequence[Mapping[str, Any]],
    cfg: SigTrainConfig,
) -> dict[str, Any]:
    """WFCV gate: count used folds where PR-AUC(B) > PR-AUC(A).

    ``wfcv_ok = n_used >= wfcv_n_used_min AND n_pass >= wfcv_n_pass_min``
    (TRIALS W5 ¶5: B > A in >= 4/6 used folds). Fold geometry is shared by the
    arms (same rows/segments), so ``used`` flags agree by construction.
    """
    by_fold = {int(r["fold"]): r for r in folds_a}
    per_fold: list[dict[str, Any]] = []
    n_used = 0
    n_pass = 0
    for rb in folds_b:
        f = int(rb["fold"])
        ra = by_fold.get(f)
        used = bool(rb.get("used")) and bool(ra.get("used")) if ra is not None else False
        b_gt: bool | None = None
        if used and rb.get("pr_auc") is not None and (ra is None or ra.get("pr_auc") is not None):
            b_gt = float(rb["pr_auc"]) > float(ra["pr_auc"])
            n_used += 1
            n_pass += int(b_gt)
        per_fold.append({
            "fold": f,
            "used": used,
            "pr_auc_a": None if ra is None else ra.get("pr_auc"),
            "pr_auc_b": rb.get("pr_auc"),
            "b_gt_a": b_gt,
            "n_eval_rows_b": rb.get("n_eval_rows"),
        })
    g = cfg.gate
    ok = bool(n_used >= int(g.wfcv_n_used_min) and n_pass >= int(g.wfcv_n_pass_min))
    return {
        "n_used": n_used,
        "n_pass": n_pass,
        "n_used_min": int(g.wfcv_n_used_min),
        "n_pass_min": int(g.wfcv_n_pass_min),
        "ok": ok,
        "folds": per_fold,
    }


# ---------------------------------------------------------------------------
# Gate math (pure)
# ---------------------------------------------------------------------------


def lift_metrics(prec_a: float, prec_b: float, base: float) -> dict[str, float]:
    """L_A / L_B / ΔL in ×-units over the SAME occupancy base.

    ``L_A = prec_A / base``, ``L_B = prec_B / base``, ``ΔL = L_B − L_A``
    (TRIALS W5 ¶7 — one universe = one base = W4-§7 convention; unit-mix with
    raw rate differences is banned). ``base`` = judge always_long precision on
    val (occupancy base) and must be > 0.
    """
    if not math.isfinite(float(base)) or float(base) <= 0.0:
        raise ValueError(f"base must be finite and > 0, got {base!r}")
    for name, v in (("prec_a", prec_a), ("prec_b", prec_b)):
        if not math.isfinite(float(v)):
            raise ValueError(f"{name} must be finite, got {v!r}")
    la = float(prec_a) / float(base)
    lb = float(prec_b) / float(base)
    return {
        "base": float(base),
        "L_A": la,
        "L_B": lb,
        "delta_lift": lb - la,
    }


def null_p_from_precisions(
    prec_b: float, precs_nk: Sequence[float],
) -> dict[str, float | int]:
    """Real-vs-shuffled p: ``(1 + #{k : prec(N_k) >= prec(B)}) / (K+1)``."""
    arr = [float(x) for x in precs_nk]
    if not arr:
        raise ValueError("precs_nk is empty")
    n_ge = int(sum(1.0 for x in arr if x >= float(prec_b)))
    return {"K": len(arr), "n_ge": n_ge, "p": (1.0 + n_ge) / (len(arr) + 1.0)}


# ---------------------------------------------------------------------------
# Predictions / judge frame (pure)
# ---------------------------------------------------------------------------


def select_judge_kw(cfg: SigTrainConfig) -> dict[str, Any]:
    """Kwargs for ``scripts.eval_harness.judge_metrics`` (canonical parameters)."""
    j = cfg.judge
    return dict(
        selectivity=j.selectivity,
        cost_r_max=j.cost_r_max,
        holding=j.holding,
        max_positions=j.max_positions,
        score_col=j.score_col,
        protocol=j.protocol,
        max_rate=j.max_rate,
        holding_ts_col=j.holding_ts_col,
    )


def _dt_ns(series) -> np.ndarray:
    idx = pd.DatetimeIndex(pd.to_datetime(series, errors="coerce"))
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.normalize().to_numpy(dtype="datetime64[ns]")


def build_judge_frame(
    frame: pd.DataFrame,
    p_raw: Sequence[float],
    *,
    holding_ts_col: str = "t1_ts",
) -> pd.DataFrame:
    """Judge-ready predictions frame (canonical ``PREDICTIONS_SCHEMA_V2`` + extras).

    ``frame`` must carry the label/cost/join columns (``contract_id, day,
    segment, y, r_multiple, c_R, c_R_cash, cluster, t1_ts``). ``p_raw`` is used
    as both the ranking score and ``p_calibrated`` (W5 does not calibrate — the
    judge ranks by ``p_raw``). ``day``/``t1_ts`` are normalized to tz-naive
    ``datetime64[ns]`` at the single choke point (the canonical judge contract;
    a string ``day`` would parse to ``datetime64[us]`` in pandas>=3 and break
    ``_union_day_rank``).
    """
    need = {"contract_id", "day", "segment", "y", "r_multiple", "c_R",
            "c_R_cash", "cluster", holding_ts_col}
    missing = need - set(frame.columns)
    if missing:
        raise ValueError(f"build_judge_frame frame missing: {sorted(missing)}")
    p0 = pd.to_numeric(pd.Series(p_raw), errors="coerce").to_numpy(dtype=float)
    if len(p0) != len(frame):
        raise ValueError("p_raw length != frame rows")
    if np.any(~np.isfinite(p0)):
        raise ValueError("p_raw must be finite for every row")
    out = pd.DataFrame({
        "contract_id": frame["contract_id"].astype(str),
        "day": _dt_ns(frame["day"]),
        "segment": frame["segment"].astype(str),
        "p_calibrated": p0.copy(),
        "p_raw": p0.copy(),
        "y": pd.to_numeric(frame["y"], errors="coerce").to_numpy(dtype=np.int64),
        "r_multiple": pd.to_numeric(frame["r_multiple"], errors="coerce").to_numpy(dtype=float),
        "c_R": pd.to_numeric(frame["c_R"], errors="coerce").to_numpy(dtype=float),
        "cluster": frame["cluster"].astype(str),
        holding_ts_col: _dt_ns(frame[holding_ts_col]),
        "c_R_cash": pd.to_numeric(frame["c_R_cash"], errors="coerce").to_numpy(dtype=float),
    })
    cols = list(PREDICTIONS_SCHEMA_V2) + [holding_ts_col, "c_R_cash"]
    return out[cols].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Test guard (pure)
# ---------------------------------------------------------------------------


def drop_test_rows(frame: pd.DataFrame, val_end: str) -> pd.DataFrame:
    """Hard-drop rows with ``day > val_end`` and fail-fast assert none remain.

    This is the W5 test boundary (TRIALS W5 ¶1): test is never read — not for
    fitting, not for the judge, not for the report. Pure; the caller reads the
    data once through this choke point.
    """
    end = pd.Timestamp(val_end).normalize()
    days = pd.DatetimeIndex(pd.to_datetime(frame["day"], errors="coerce"))
    if days.tz is not None:
        days = days.tz_convert("UTC").tz_localize(None)
    days = days.normalize()
    keep = days <= end
    out = frame.loc[keep].copy().reset_index(drop=True)
    if len(out):
        mx = pd.DatetimeIndex(pd.to_datetime(out["day"], errors="coerce")).normalize().max()
        if mx > end:
            raise AssertionError(
                f"test leak: max day {mx.date()} > val_end {end.date()} "
                "after hard-drop (test must never be read)")
    return out


# feature-contract helpers ---------------------------------------------------


def f4_feature_columns(f4_columns: Sequence[str], expect: int) -> list[str]:
    """F4 feature list = F4 columns minus the 8 core (never features).

    ``expect`` is a hard contract: on the frozen F4/v1 long subset there are
    exactly 160 features; a drift is a data-integrity failure, not a tuning
    knob. ``expect == 0`` disables the check (smoke/synthetic fixtures).
    """
    core = {"contract_id", "day", "side", "split", "y", "r_multiple",
            "barrier", "hazard"}
    feats = sorted(c for c in f4_columns if c not in core)
    if expect and len(feats) != int(expect):
        raise ValueError(
            f"F4 feature count {len(feats)} != expect {expect} "
            "(frozen F4/v1 contract; refuse to train on a drifted store)")
    return feats


def sg_feature_columns(sg_columns: Sequence[str], expect: int) -> list[str]:
    """Validate the SG block has the full pre-registered 27-feature schema."""
    cols = set(sg_columns)
    missing = [c for c in SG_FEATURE_COLUMNS if c not in cols]
    if missing:
        raise ValueError(f"SG block missing pre-registered features: {missing}")
    if expect and len(SG_FEATURE_COLUMNS) != int(expect):
        raise ValueError(
            f"SG_FEATURE_COLUMNS count {len(SG_FEATURE_COLUMNS)} != expect {expect}")
    return list(SG_FEATURE_COLUMNS)


__all__ = [
    "SG_FEATURE_COLUMNS", "SG_NA_FLAG", "SG_COLUMN_COUNT",
    "SigXgbConfig", "SigWfConfig", "SigJudgeConfig", "SigGateConfig",
    "SigTrainConfig",
    "cuda_available_xgb", "fit_xgb", "predict_xgb",
    "wfcv_arm", "wfcv_gate",
    "lift_metrics", "null_p_from_precisions",
    "select_judge_kw", "build_judge_frame",
    "drop_test_rows", "f4_feature_columns", "sg_feature_columns",
]
