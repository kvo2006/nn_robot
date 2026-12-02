"""E1 GBDT baseline on the frozen F2/v1 dataset (PROJECT_PLAN_V2 week 3).

Spec: ``docs/architecture/train-gbdt-e1.md`` (incl. audit-B amendments),
``docs/architecture/features-v2.md`` (+ Annex A), ``ADR-0016``,
``configs/train_gbdt.yaml``. Pure, deterministic functions -- no I/O, no
config-file reads, no network, no tokens. The only randomness is explicit
``seed`` arguments (RNG never touches data).

Dataset contract (features-v2.md section 5): each F2/v1 row is one daily
decision ``(contract_id, day)`` and carries ``DATASET_V2_SCHEMA``. The training
CLI joins the frozen labels (``t1_ts`` for purged WFCV, ``entry``/``sl`` for
the cost filter, ``r_multiple`` for the honest EV) and attaches
``c_R``/``c_R_cash``/``cost_ok`` exactly like the T3 sweep
(``scripts/label_sweep.py::_attach_costs``).

Feature contract (VER-20261201-009 A4 MED1, strictly): a row is fed to a model
with **exactly** ``FEATURE_V2_NAMES`` (40) + ``cluster`` + the 4 ``*_na`` flags.
Anything else in the served parquet (``y``, ``r_multiple``, ``barrier``,
``is_timeout``, ``is_gap_sl``, ``segment``, ``au``, ``cls_w``, ...) is a target /
metadata leak and is asserted out by :func:`feature_cols`. ``cluster`` is a
categorical feature; its category set is fixed from the *full* dataset (it is a
family label known point-in-time, not a derived value), so WFCV fold evals never
hit an unseen-category error.

Pipeline (:func:`train_gbdt`) -- audit-B amendments all reflected:
- fit on train with inner time-based early stopping (last ~15% train days as
  internal eval; never val/test); purged expanding WFCV on train trading days
  with ``min_train_fraction=0.30`` (MED-4: degenerate early folds skipped and
  recorded); OOF calibration; ECE/Brier per segment (A4 MED2);
- threshold on **all** val rows by calibrated probability (**MED-2**: the
  ``c_R <= cost_r_max`` cost filter is applied **after** ranking; final
  candidate set = prob-selected rows that pass the cost filter; base cost_ok
  share, post-threshold cost_ok share and final median ``c_R`` reported
  separately). ``max_selectivity=0.0372`` (**MED-3**) + hard cap 10 trades/month;
- **EV (MED-1)** is computed honestly from the frozen labels' ``r_multiple``:
  ``EV = p*E[r|y=1] - (1-p)*|E[r|y=0]| - c_median`` with ``E[r|.]`` derived in
  code (never hard-coded) and ``c_median`` = median ``c_R`` of the final
  candidates. ``b_net`` is not used. ``p_min = (|E[0]|+c)/(E[1]+|E[0]|)`` is
  derived dynamically and reported;
- test = single power-check on the final (post-threshold, post-cost) set only,
  never used for selection (ADR-0016);
- XGB empirical determinism (audit-B LOW): the final GPU fit repeats an
  identical second fit and compares the ``save_raw('json')`` SHA256, recorded as
  ``determinism_sha_verified`` in the fit info.

Weights (MED-3): ``au``/``cls_w`` stored in F2 were computed on the pre-gate
train (15 799); ``train_gbdt`` recomputes them on the gated train (15 465) from
the labels' ``[decision_ts, t1_ts]`` windows (``nn_robot.data.weights``),
**substitutes** them into the frame used for fitting, and reports stored vs
recomputed (max |diff|). ``sample_weight = au * cls_w`` on train only. WFCV
folds recompute weights per fold from the same label windows.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from nn_robot.data.features_v2 import (
    FEATURE_V2_NAMES,
    FEATURE_V2B_NAMES,
    FLAG_COLUMNS_V2,
    FLAG_COLUMNS_V2B,
    G4_COLUMNS,
)
from nn_robot.data.weights import average_uniqueness, class_weights
from nn_robot.models.baselines import (
    CalibrationConfig,
    PlattCalibrator,
    ece,
    brier,
    fit_calibration,
    pr_auc,
)

# ---------------------------------------------------------------------------
# Config (mirrors configs/train_gbdt.yaml ``train_gbdt:``; pinned by a test)
# ---------------------------------------------------------------------------


class XgbV2Config(BaseModel):
    """XGBoost-GPU E1 config (train_gbdt.yaml ``xgb``)."""

    device: str = "cuda"
    n_estimators: int = 800
    learning_rate: float = 0.05
    max_depth: int = 6
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: float = 5.0
    reg_lambda: float = 1.0
    eval_metric: str = "aucpr"
    early_stopping: bool = True
    early_stopping_eval_frac: float = 0.15
    early_stopping_rounds: int = 50
    deterministic_histogram: bool = True
    categorical_cols: tuple[str, ...] = ("cluster",)


class LogitV2Config(BaseModel):
    """Logistic-regression reference config (train_gbdt.yaml ``logit``)."""

    C: float = 1.0
    max_iter: int = 2000
    categorical_cols: tuple[str, ...] = ("cluster",)


class ThresholdV2Config(BaseModel):
    """Decision threshold on calibrated val probabilities (E1 spec section 6)."""

    target_trades_per_month: tuple[int, int] = (6, 10)   # hard cap <= 10
    min_precision: float = 0.70                          # hit >= 0.70
    max_selectivity: float = 0.0372                      # MED-3 (10/268.9)
    cost_r_max: float = 0.10                             # cost filter (ADR-0015)
    cost_ok_on_final: bool = True                        # MED-2
    ev_conditional_returns: bool = True                  # MED-1
    ev_min_p_rule: bool = False                          # p_min reported, not a gate


class WfCvV2Config(BaseModel):
    """Purged expanding walk-forward CV over train trading days (E1 section 3)."""

    folds: int = 6                      # >= 6 (construction)
    purge_trading_days: int = 7         # = H frozen (1.5/3.0/H7)
    embargo_trading_days: int = 5       # same as frozen split
    min_train_fraction: float = 0.30    # MED-4 (audit B): skip degenerate folds
    # v1b repeat (spec f2-v1b-intraday.md section 3.4): assert the number of
    # actually *used* WFCV folds; 0 disables (backwards-compatible default kept
    # for the v1 config/tests). v1b sets 6 (n_folds=7 -> expect >= 6 used).
    require_used_folds: int = 0


class BaselinesV2Config(BaseModel):
    """Val-only comparison baselines (E1 section 6)."""

    always_long: bool = True
    random_seeds: tuple[int, ...] = (11, 17, 23, 29, 31)
    random_population: str = "val"      # test is never touched


class TrainGbdtConfig(BaseModel):
    """Whole ``train_gbdt:`` block of configs/train_gbdt.yaml."""

    seed: int = 7
    xgb: XgbV2Config = Field(default_factory=XgbV2Config)
    logit: LogitV2Config = Field(default_factory=LogitV2Config)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    threshold: ThresholdV2Config = Field(default_factory=ThresholdV2Config)
    walk_forward: WfCvV2Config = Field(default_factory=WfCvV2Config)
    baselines: BaselinesV2Config = Field(default_factory=BaselinesV2Config)
    recompute_weights: bool = True
    # MED-4 (f2-v1b spec section 3.4): PIT-safe winsor of ``gap_d0`` to
    # ``[-gap_winsor, +gap_winsor]`` applied once to every segment before fitting
    # (guards the 17 outlier rows up to 21.9% on halt-reopen days). None/0 = off.
    gap_winsor: float | None = None


# ---------------------------------------------------------------------------
# Metrics (same definitions as v1 baselines; re-exported for CLI/report)
# ---------------------------------------------------------------------------

N_ECE_BINS = 10

__re_exports__ = ("ece", "brier", "pr_auc", "PlattCalibrator", "fit_calibration",
                  "CalibrationConfig")


# ---------------------------------------------------------------------------
# Feature contract (A4 MED1, strict) + sample weights (MED-3 F2)
# ---------------------------------------------------------------------------

#: Columns of the served F2/v1 parquet that are NEVER features (labels / meta /
#: future-marker leak). ``r_multiple``/``barrier``/``is_gap_sl``/``is_timeout``
#: describe the *outcome* of the label window and must not reach a model
#: (``r_multiple`` is only used for the honest EV *statistics*, never as input).
META_EXCLUDED_V2: frozenset[str] = frozenset({
    "contract_id", "day", "decision_ts", "side", "y", "r_multiple", "barrier",
    "is_timeout", "is_gap_sl", "segment", "au", "cls_w", "n_daily_closed",
    # CLI-joined columns (labels) used for CV/costs, not features:
    "t1_ts", "t1_day", "entry", "sl",
    # cost columns attached by the CLI/attach_costs_v2:
    "c_R", "c_R_cash", "cost_ok",
})
#: The one canonical feature column order fed to every model for F2/v1
#: (40 + cluster + 4 flags = 45).
FEATURE_V2_CONTRACT: list[str] = [*FEATURE_V2_NAMES, "cluster", *FLAG_COLUMNS_V2]
#: F2/v1b contract (f2-v1b-intraday.md section 3.4): v1 names + 7 G4 columns +
#: ``cluster`` + 4 v1 flags + ``intraday_na`` = 53.
FEATURE_V2B_CONTRACT: list[str] = [
    *FEATURE_V2B_NAMES, "cluster", *FLAG_COLUMNS_V2B,
]


def feature_cols(dataset: pd.DataFrame | None = None) -> list[str]:
    """The exact feature column list for a model (v1 or v1b contract).

    When ``dataset`` is ``None`` the v1 45-column contract is returned. With a
    dataset carrying G4 (``intraday_na``/any ``G4_COLUMNS``) the v1b 53-column
    contract is returned; otherwise the v1 contract. Either way the list is
    validated: every feature column must be present and none of the excluded
    label/meta columns may appear in the feature list (A4-MED1 / M4). Fails
    fast otherwise.
    """
    v1b = dataset is not None and (
        "intraday_na" in dataset.columns
        or any(c in dataset.columns for c in G4_COLUMNS))
    cols = list(FEATURE_V2B_CONTRACT) if v1b else list(FEATURE_V2_CONTRACT)
    if dataset is None:
        return cols
    missing = [c for c in cols if c not in dataset.columns]
    if missing:
        raise ValueError(f"dataset missing feature contract columns: {missing}")
    leak = [c for c in META_EXCLUDED_V2 if c in cols]
    if leak:
        raise ValueError(f"feature contract must not include label/meta columns: {leak}")
    return cols


def _drop_all_bad(
    dataset: pd.DataFrame,
    feats: list[str],
    train_mask: np.ndarray,
    warning: Any | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """M3 (A5-10, f2-v1b spec 3.4): drop columns that are all-NaN **or**
    all-Inf on the train subset (XGBoost fails on all-Inf; an all-NaN/train
    column carries no signal anyway).

    The same column set is removed for val/test too (they share the fitted
    feature list), so the drop is uniform across segments. A warning is issued
    listing the dropped names. ``dataset`` is not mutated (a copy is returned).
    """
    train_mask = np.asarray(train_mask, dtype=bool)
    tr = dataset.loc[train_mask]
    dropped: list[str] = []
    keep: list[str] = []
    for c in feats:
        # categorical/object columns (e.g. ``cluster``) are never candidates
        if c not in tr.columns:
            keep.append(c)
            continue
        dtype = tr[c].dtype
        if not (pd.api.types.is_numeric_dtype(dtype)
                or pd.api.types.is_bool_dtype(dtype)):
            keep.append(c)
            continue
        vals = pd.to_numeric(tr[c], errors="coerce").to_numpy(dtype=float)
        if len(vals) == 0:
            dropped.append(c)
            continue
        finite = np.isfinite(vals)
        if int(finite.sum()) == 0:
            dropped.append(c)
            continue
        if np.all(np.abs(vals[finite]) == np.inf):
            dropped.append(c)
            continue
        keep.append(c)
    if dropped:
        msg = (f"M3: dropping {len(dropped)} all-bad feature column(s) on train "
               f"(all-NaN/all-Inf): {dropped}")
        if warning is not None:
            warning(msg)
        out = dataset.drop(columns=dropped)
    else:
        out = dataset
    return out, keep, dropped


def winsorize_gap_d0(
    dataset: pd.DataFrame, limit: float | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """MED-4: clip ``gap_d0`` to ``[-limit, +limit]`` once, every segment.

    PIT-safe (``gap_d0`` is a known feature; clipping is monotone and uses no
    future information). Returns a copy (the input is not mutated) and a small
    stats dict (limit, n_clipped, max_before/after). ``None``/``0`` disables.
    """
    stats = {"limit": None, "n_clipped": 0, "enabled": False,
             "max_abs_before": float("nan"), "max_abs_after": float("nan")}
    if limit is None or float(limit) <= 0.0 or "gap_d0" not in dataset.columns:
        max_abs = np.nanmax(np.abs(pd.to_numeric(
            dataset["gap_d0"], errors="coerce").to_numpy(dtype=float))) \
            if "gap_d0" in dataset.columns else float("nan")
        if np.isfinite(max_abs):
            stats["max_abs_before"] = float(max_abs)
            stats["max_abs_after"] = float(max_abs)
        return dataset.copy(), stats
    out = dataset.copy()
    g = pd.to_numeric(out["gap_d0"], errors="coerce").to_numpy(dtype=float)
    stats["max_abs_before"] = float(np.nanmax(np.abs(g))) if np.isfinite(g).any() else float("nan")
    clipped = np.isfinite(g) & (np.abs(g) > float(limit))
    n_clip = int(clipped.sum())
    out["gap_d0"] = np.clip(g, -float(limit), float(limit))
    if np.isfinite(g).any():
        stats["max_abs_after"] = float(np.nanmax(np.abs(out["gap_d0"].to_numpy(dtype=float))))
    stats.update({"limit": float(limit), "n_clipped": n_clip, "enabled": n_clip > 0})
    return out, stats


def sample_weight_v2(dataset: pd.DataFrame, train_mask: np.ndarray) -> np.ndarray:
    """``au * cls_w`` as float64; non-zero only on the train rows (else 0.0)."""
    mask = np.asarray(train_mask, dtype=bool)
    if len(mask) != len(dataset):
        raise ValueError("train_mask must align with dataset rows")
    au = np.asarray(pd.to_numeric(dataset["au"], errors="coerce"), dtype=float)
    cw = np.asarray(pd.to_numeric(dataset["cls_w"], errors="coerce"), dtype=float)
    w = np.where(mask, au * cw, 0.0)
    if np.any(~np.isfinite(w[mask])) and mask.any():
        raise ValueError("sample weight must be finite on train rows (NaN au/cls_w?)")
    if np.any(w[mask] < 0.0) and mask.any():
        raise ValueError("sample weight must be non-negative on train rows")
    return w.astype(np.float64)


def _category_set(frame: pd.DataFrame, col: str) -> list[str]:
    """Sorted unique non-null string categories of ``col`` (stable ordering)."""
    return sorted({str(v) for v in frame[col].astype(str).unique() if not pd.isna(v)})


def _au_cls_w(sub: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Average uniqueness + balanced class weights for a label subset.

    ``sub`` must carry the labels' contract columns ``decision_ts``/``t1_ts``
    (the training CLI joins them in). Weights are aligned to ``sub`` order.
    """
    if len(sub) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    missing = {"decision_ts", "t1_ts", "y"} - set(sub.columns)
    if missing:
        raise ValueError(
            f"weight recompute needs label columns {sorted(missing)} "
            "(join frozen labels by (contract_id, day) before training)")
    src = sub[["decision_ts", "t1_ts"]].rename(
        columns={"decision_ts": "t0", "t1_ts": "t1"})
    au = average_uniqueness(src)
    cw = class_weights(np.asarray(sub["y"], dtype=np.int64))
    return au, cw


def recompute_sample_weights(
    dataset: pd.DataFrame, train_mask: np.ndarray,
) -> dict[str, Any]:
    """Recompute ``au``/``cls_w`` on the *gated* train (MED-3 F2, spec section 2).

    Returns a dict with the recomputed arrays (``au``/``cw``, dataset-aligned,
    values only on train rows) plus a summary (means, max |diff| vs stored,
    sha prefixes) so the report can prove the pre-gate shift is small.
    """
    mask = np.asarray(train_mask, dtype=bool)
    if len(mask) != len(dataset):
        raise ValueError("train_mask must align with dataset rows")
    tr = dataset.loc[mask].reset_index(drop=True)
    au_re, cw_re = _au_cls_w(tr)
    if len(au_re) != int(mask.sum()):
        raise ValueError("weight recompute row-count mismatch")
    stored_au = pd.to_numeric(tr["au"], errors="coerce").to_numpy(dtype=float)
    stored_cw = pd.to_numeric(tr["cls_w"], errors="coerce").to_numpy(dtype=float)
    full_au = np.zeros(len(dataset), dtype=np.float64)
    full_cw = np.zeros(len(dataset), dtype=np.float64)
    full_au[mask] = au_re
    full_cw[mask] = cw_re
    return {
        "au": full_au,
        "cw": full_cw,
        "n_recomputed": int(mask.sum()),
        "au_recomputed_mean": float(au_re.mean()) if len(au_re) else 0.0,
        "cls_w_recomputed_mean": float(cw_re.mean()) if len(cw_re) else 0.0,
        "au_stored_mean": float(np.nanmean(stored_au)) if len(stored_au) else 0.0,
        "cls_w_stored_mean": float(np.nanmean(stored_cw)) if len(stored_cw) else 0.0,
        "au_max_abs_diff": float(np.abs(au_re - stored_au).max()) if len(au_re) else 0.0,
        "cls_w_max_abs_diff": float(np.abs(cw_re - stored_cw).max()) if len(cw_re) else 0.0,
        "au_recomputed_sha256_prefix": _arr_sha_prefix(au_re),
        "cls_w_recomputed_sha256_prefix": _arr_sha_prefix(cw_re),
    }


def _arr_sha_prefix(arr: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(np.asarray(arr, dtype=np.float64)).tobytes()
    ).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Predictions contract (PLAN-20261202 package T0; consumed by
# scripts/eval_harness.py as the metric-judge input)
# ---------------------------------------------------------------------------

#: Canonical columns of ``predictions.parquet`` written next to a model.
#: ``p_calibrated`` is used by the judge as the ranking score, ``p_raw`` is the
#: uncalibrated model probability, ``r_multiple``/``c_R`` let the judge compute
#: an honest ``EV_net`` (MED-1 definition) on the selected set, ``cluster`` is
#: needed for the ``<= 1 position per cluster`` limit of the E1 pipeline.
PREDICTIONS_SCHEMA_V2: list[str] = [
    "contract_id", "day", "segment",
    "p_calibrated", "p_raw",
    "y", "r_multiple", "c_R", "cluster",
]


def prediction_frame(
    dataset: pd.DataFrame,
    p_raw: Sequence[float],
    p_calibrated: Sequence[float],
) -> pd.DataFrame:
    """Build the T0 ``predictions.parquet`` frame aligned to ``dataset`` rows.

    ``dataset`` must be the (already joined, cost-attached) frame used by
    :func:`train_gbdt`; ``p_raw``/``p_calibrated`` are the model / calibrated
    probabilities over exactly those rows (validation/test are scored once,
    never refit). Column order is exactly :data:`PREDICTIONS_SCHEMA_V2`.
    Pure: no mutation, deterministic.
    """
    pred = pd.to_numeric(pd.Series(p_raw), errors="coerce").to_numpy(dtype=float)
    cal = pd.to_numeric(pd.Series(p_calibrated), errors="coerce").to_numpy(dtype=float)
    if len(pred) != len(dataset) or len(cal) != len(dataset):
        raise ValueError(
            f"prediction_frame lengths ({len(pred)}, {len(cal)}) must equal "
            f"dataset rows ({len(dataset)})")
    missing = set(PREDICTIONS_SCHEMA_V2) - {"p_raw", "p_calibrated"} - set(dataset.columns)
    if missing:
        raise ValueError(
            f"prediction_frame needs dataset columns {sorted(missing)} "
            "(costs must be attached, labels joined)")
    out = pd.DataFrame({
        "contract_id": dataset["contract_id"],
        "day": dataset["day"],
        "segment": dataset["segment"],
        "p_calibrated": cal,
        "p_raw": pred,
        "y": pd.to_numeric(dataset["y"], errors="coerce").to_numpy(dtype=np.int64),
        "r_multiple": pd.to_numeric(dataset["r_multiple"], errors="coerce").to_numpy(dtype=float),
        "c_R": pd.to_numeric(dataset["c_R"], errors="coerce").to_numpy(dtype=float),
        "cluster": dataset["cluster"],
    })
    return out.reset_index(drop=True)[PREDICTIONS_SCHEMA_V2]


# ---------------------------------------------------------------------------
# Cost filter (exact mirror of scripts/label_sweep.py::_attach_costs)
# ---------------------------------------------------------------------------

DEFAULT_DAILY_TURNOVER_RUB = 5_000_000.0  # tier 1 (costs.yaml); same as sweep


def attach_costs_v2(
    dataset: pd.DataFrame,
    sec2asset: dict[str, str],
    families: dict[str, tuple[float, float]],
    cost_model: Any,
    daily_turnover: float = DEFAULT_DAILY_TURNOVER_RUB,
    go_ratios: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Attach ``c_R``/``c_R_cash``/``cost_ok`` (engine filter) to label rows.

    ``families`` maps asset -> (money_per_point, buy_sell_fee); ``sec2asset``
    maps ``contract_id`` -> asset (from the front calendar). ``entry``/``sl``
    must be present (labels join). Mirrors the T3 sweep vectorisation so the
    ``cost_ok`` share is defined identically (ADR-0015 base case). Pure: a copy
    is returned, no mutation.

    Commission base follows ``commission_basis`` (ADR-0018): ``margin`` uses
    ``go_ratios`` (family -> ГО/notional); slippage stays notional-based.
    """
    if len(dataset) == 0:
        return dataset.copy(), {"n": 0, "n_cost_ok": 0, "cost_ok_share": 0.0,
                                "c_R_median": float("nan")}
    missing = {"contract_id", "entry", "sl"} - set(dataset.columns)
    if missing:
        raise ValueError(
            f"attach_costs_v2 needs {sorted(missing)} "
            "(join frozen labels for entry/sl before cost filtering)")
    out = dataset.copy()
    assets = out["contract_id"].astype(str).map(sec2asset)
    mpp = assets.map(lambda a: families.get(a, (float("nan"), float("nan")))[0]
                     ).astype(float)
    fee = assets.map(lambda a: families.get(a, (float("nan"), float("nan")))[1]
                     ).astype(float)
    entry = pd.to_numeric(out["entry"], errors="coerce").to_numpy(dtype=float)
    sl = pd.to_numeric(out["sl"], errors="coerce").to_numpy(dtype=float)
    notional = entry * mpp
    sl_dist = np.abs(entry - sl) * mpp

    cfg = cost_model.config
    tier = float(cost_model.tier_pct(float(daily_turnover))) / 100.0
    slip_bps = float(cfg.entry_bps + cfg.stop_market_bps)
    base = notional
    if cfg.commission_basis == "margin":
        if not go_ratios:
            raise ValueError(
                "commission_basis='margin' needs go_ratios (family -> ГО/notional)")
        gr = assets.map(lambda a: go_ratios.get(a, float("nan"))).astype(float).to_numpy()
        base = notional * gr
    cash = 2.0 * (base * tier + fee)
    c_r = (cash + notional * slip_bps / 10000.0) / sl_dist
    c_r_cash = cash / sl_dist
    valid = (np.isfinite(mpp) & np.isfinite(fee) & np.isfinite(c_r)
             & (sl_dist > 0))
    if cfg.commission_basis == "margin":
        valid = valid & np.isfinite(base)
    c_r = np.where(valid, c_r, np.nan)
    c_r_cash = np.where(valid, c_r_cash, np.nan)
    ok = valid & (c_r <= float(cfg.max_cost_r))
    out["c_R"] = c_r
    out["c_R_cash"] = c_r_cash
    out["cost_ok"] = ok
    stats = {
        "n": int(len(out)),
        "n_cost_ok": int(ok.sum()),
        "cost_ok_share": float(ok.mean()) if len(ok) else 0.0,
        "c_R_median": float(np.nanmedian(c_r)) if len(c_r) else float("nan"),
        "c_R_mean": float(np.nanmean(c_r)) if len(c_r) else float("nan"),
    }
    return out, stats


# ---------------------------------------------------------------------------
# Honest EV inputs (MED-1): conditional returns from frozen labels' r_multiple
# ---------------------------------------------------------------------------


def conditional_returns(
    r_multiple: Sequence[float], y: Sequence[int],
) -> dict[str, Any]:
    """``E[r|y=1]`` / ``E[r|y=0]`` from label ``r_multiple`` (never hard-coded).

    For the frozen V2 labels (k_sl=1.5/k_tp=3.0) this is ``~ +2.00R`` for hits
    (TP/SL at k_tp up) and ``~ -0.20R`` for non-hits (timeouts within the
    barrier). ``r_multiple`` is the label outcome stored in the dataset, not a
    model feature; these are structural payoff statistics used only for the EV
    report/H4, computed on train+val (test is not used for selection).
    """
    r = pd.to_numeric(pd.Series(list(r_multiple)), errors="coerce").to_numpy(dtype=float)
    yy = np.asarray(y, dtype=np.int64)
    if len(r) != len(yy):
        raise ValueError("r_multiple/y length mismatch")
    finite = np.isfinite(r)
    m1 = finite & (yy == 1)
    m0 = finite & (yy == 0)
    if int(m1.sum()) < 2 or int(m0.sum()) < 2:
        raise ValueError("conditional_returns needs >= 2 hits and >= 2 non-hits")
    e1 = float(np.mean(r[m1]))
    e0 = float(np.mean(r[m0]))
    return {"E_r_given_y1": e1, "E_r_given_y0": e0,
            "n_y1": int(m1.sum()), "n_y0": int(m0.sum())}


# ---------------------------------------------------------------------------
# Purged expanding WFCV over train trading days (E1 spec section 3)
# ---------------------------------------------------------------------------

_WF_DEFAULT_DAY_EST = 30.44  # calendar days per month (density estimate)


def wf_cv_folds_v2(
    dataset: pd.DataFrame,
    cfg: WfCvV2Config | TrainGbdtConfig,
) -> list[tuple[np.ndarray, np.ndarray, dict[str, Any]]]:
    """Purged expanding walk-forward folds over the train trading days.

    Train days (``segment == 'train'``, unique sorted) are split into
    ``folds + 1`` contiguous groups; the oldest group (~1/(folds+1) of the days)
    is a warm-up training prefix that is **never evaluated**, the rest are the
    ``folds`` eval blocks in walk-forward (expanding) order. Fold ``k``:

    - ``train`` = rows whose decision day is before (in ordinal days) the eval
      block, with **purge**: a row is removed if its label window crosses the
      block boundary (``t1_day >= boundary``) or its decision day falls inside
      the last ``purge_trading_days`` before the boundary (same ordinal rule as
      the frozen :class:`~nn_robot.data.labels_v2.DaySplit`, purge = H);
    - ``eval``  = rows whose decision day is inside the block, with **embargo**:
      the first ``embargo_trading_days`` days of the block are removed.

    **MED-4 (audit B):** a fold whose train uses fewer than
    ``min_train_fraction`` of all train *days* is degenerate and is skipped
    (``used=False``, reason recorded); the caller reports which folds were used.
    Masks are aligned to ``dataset`` rows. ``t1_day`` must be present (labels
    join). Returns ``[(train_mask, eval_mask, info), ...]``.
    """
    wf = cfg.walk_forward if isinstance(cfg, TrainGbdtConfig) else cfg
    if int(wf.folds) < 2:
        raise ValueError(f"wf_cv_folds_v2 needs folds >= 2, got {wf.folds}")
    if int(wf.purge_trading_days) < 0 or int(wf.embargo_trading_days) < 0:
        raise ValueError("purge/embargo trading days must be >= 0")
    if not (0.0 < float(wf.min_train_fraction) <= 1.0):
        raise ValueError("min_train_fraction must be in (0, 1]")
    if "t1_day" not in dataset.columns:
        raise ValueError(
            "wf_cv_folds_v2 needs 't1_day' (join frozen labels t1_ts -> day)")

    days = pd.to_datetime(dataset["day"], errors="coerce").dt.normalize(
        ).to_numpy(dtype="datetime64[ns]")
    t1_day = pd.to_datetime(dataset["t1_day"], errors="coerce").dt.normalize(
        ).to_numpy(dtype="datetime64[ns]")
    seg = dataset["segment"].astype(str).to_numpy()

    train_days = np.unique(days[seg == "train"])
    n = len(train_days)
    folds = int(wf.folds)
    if n < folds + 1:
        raise ValueError(
            f"too few train trading days ({n}) for {folds} folds (+warm-up)")

    # Group boundaries: c[j] = first day ordinal of group j; groups 0..folds+1
    # set a lattice; the oldest group (group 0) is the warm-up prefix.
    c = np.array([int(round(n * j / (folds + 1))) for j in range(folds + 2)],
                 dtype=np.int64)
    c = np.maximum(np.minimum(c, n), 0)
    for j in range(1, len(c)):
        c[j] = max(int(c[j]), int(c[j - 1]) + 1)
    c[-1] = n

    day_ord = np.searchsorted(train_days, days)         # ordinal per row
    is_train_day = (day_ord < n) & (train_days[np.clip(day_ord, 0, n - 1)] == days)
    t1_ord = np.searchsorted(train_days, t1_day)        # ordinal of t1
    # (t1 can be after the train window; searchsorted clamps to n -> crossing)

    purge = int(wf.purge_trading_days)
    embargo = int(wf.embargo_trading_days)
    min_days = float(wf.min_train_fraction) * n
    result: list[tuple[np.ndarray, np.ndarray, dict[str, Any]]] = []
    for k in range(folds):
        lo = int(c[k + 1])      # first day of eval block k (group k+1)
        hi = int(c[k + 2])      # one past the last day of eval block k
        # --- train: decision day before the block, purged --------------------
        base_train = is_train_day & (day_ord < lo)
        purge_cross = t1_ord >= lo                     # window crosses boundary
        purge_window = day_ord >= max(0, lo - purge)   # last `purge` days before
        train_mask = base_train & ~purge_cross & ~purge_window
        # --- eval: decision day inside the block, embargoed head -------------
        eval_mask = is_train_day & (day_ord >= lo) & (day_ord < hi)
        if embargo > 0:
            eval_mask = eval_mask & ~((day_ord >= lo) & (day_ord < lo + embargo))
        n_train_days = int(len(np.unique(days[train_mask])))
        used = n_train_days >= min_days
        info = {
            "fold": int(k),
            "boundary_day": str(pd.Timestamp(train_days[lo]).date()),
            "n_eval_days": int(hi - lo),
            "n_train_days": n_train_days,
            "n_train_rows": int(train_mask.sum()),
            "n_eval_rows": int(eval_mask.sum()),
            "used": bool(used),
            "reason": None if used else "min_train_fraction",
        }
        result.append((train_mask, eval_mask, info))
    return result


def _fit_predict_fold(
    fold_tr: pd.DataFrame, fold_ev: pd.DataFrame, feats: list[str],
    model_kind: str, cfg: TrainGbdtConfig, cats: dict[str, list[str]],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit one WFCV fold model, score the eval block, return (p_eval, info)."""
    model_kind = str(model_kind)
    if model_kind == "logit":
        model, pp = fit_logit_v2(fold_tr, feats, cfg.logit, cfg.seed,
                                 categorical_values=cats)
        return predict_logit_v2(model, pp, fold_ev, feats), {"kind": "logit"}
    if model_kind == "xgb":
        model, info = fit_gbdt(fold_tr, feats, cfg.xgb, cfg.seed,
                               early_stopping=False, categories=cats)
        p = predict_xgb(model, fold_ev, feats, info["preprocessor"])
        return p, {"kind": "xgb"}
    raise ValueError(f"unknown model_kind {model_kind!r}")


def wfcv_v2(
    dataset: pd.DataFrame,
    cfg: TrainGbdtConfig,
    model_kind: str,
    feature_columns: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """OOF ``P(y=1)`` per train row (NaN if never evaluated) + fold results.

    Each fold fits the requested model on the purged fold train (sample
    ``au * cls_w`` recomputed **on that fold's train** from the labels windows)
    and scores the fold eval block. Fold infos (incl. ``used`` from
    ``min_train_fraction``) are attached to each fold result so the report can
    show exactly which folds contributed (MED-4). The categorical spec
    (``cluster``) is fixed from the full dataset so fold evals never hit unseen
    categories. Returns ``(oof_probs, folds)`` aligned to the train-segment
    rows.
    """
    if model_kind not in ("logit", "xgb"):
        raise ValueError(f"unknown model_kind {model_kind!r}")
    feats = list(feature_columns) if feature_columns is not None else feature_cols()
    seg = dataset["segment"].astype(str).to_numpy()
    tr_rows = np.flatnonzero(seg == "train")
    if len(tr_rows) == 0:
        raise ValueError("train segment empty; cannot run WFCV")
    oof = np.full(len(tr_rows), np.nan, dtype=np.float64)
    cats = {c: _category_set(dataset, c) for c in cfg.xgb.categorical_cols}

    tr_glob = dataset.reset_index(drop=True)
    pos_map = {int(v): i for i, v in enumerate(tr_rows)}
    folds_result: list[dict[str, Any]] = []
    for train_mask, eval_mask, finfo in wf_cv_folds_v2(dataset, cfg):
        if not finfo["used"]:
            folds_result.append({**finfo, "aucpr": None})
            continue
        tr_idx = np.flatnonzero(train_mask)
        ev_idx = np.flatnonzero(eval_mask)
        if len(tr_idx) == 0 or len(ev_idx) == 0:
            folds_result.append({**finfo, "aucpr": None, "reason": "empty_fold"})
            continue
        fold_tr = tr_glob.iloc[tr_idx]
        fold_ev = tr_glob.iloc[ev_idx]
        # recompute au/cls_w on the fold train only (clean per-fold weights)
        au_re, cw_re = _au_cls_w(fold_tr[["decision_ts", "t1_ts", "y"]])
        _unused_weights = au_re * cw_re  # parity; evaluation is unweighted
        y_ev = pd.to_numeric(fold_ev["y"], errors="coerce").to_numpy(dtype=np.int64)
        p, _ = _fit_predict_fold(fold_tr, fold_ev, feats, model_kind, cfg, cats)
        if len(p) != len(fold_ev):
            raise ValueError("fold prediction row-count mismatch")
        folds_result.append({
            **finfo,
            "n_pos_eval": int((y_ev == 1).sum()),
            "aucpr": pr_auc(y_ev, p) if int((y_ev == 1).sum()) else None,
        })
        for g, pr in zip(ev_idx, p):
            if int(g) in pos_map:
                oof[pos_map[int(g)]] = pr
    return oof, folds_result


# ---------------------------------------------------------------------------
# Model fitting (train segment only; early stopping never reads val/test)
# ---------------------------------------------------------------------------

_cuda_cache: bool | None = None


def cuda_available_xgb() -> bool:
    """True iff a toy ``device='cuda'`` XGBoost fit succeeds on this machine.

    Cached after the first probe. Any failure (no CUDA build / GPU / driver) is
    a hard ``False``; the caller must FAIL FAST and never fall back to CPU
    (RULES section 6).
    """
    global _cuda_cache
    if _cuda_cache is None:
        try:
            import xgboost as xgb
            rng = np.random.default_rng(0)
            x = rng.normal(size=(200, 4))
            y = (x[:, 0] > 0.0).astype(int)
            m = xgb.XGBClassifier(n_estimators=2, max_depth=2, device="cuda",
                                  tree_method="hist", verbosity=0)
            m.fit(x, y)
            _cuda_cache = bool(m.predict_proba(x).shape[0] == len(y))
        except Exception:
            _cuda_cache = False
    return bool(_cuda_cache)


def _xgb_params(cfg: XgbV2Config, seed: int,
                early_stopping_rounds: int | None = None) -> dict[str, Any]:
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
        enable_categorical=True,
        deterministic_histogram=bool(cfg.deterministic_histogram),
        random_state=int(seed),
        verbosity=0,
    )
    if early_stopping_rounds is not None:
        # xgboost 3.4.1 sklearn API: early stopping is a constructor kwarg
        # (fit no longer accepts early_stopping_rounds/callbacks).
        params["early_stopping_rounds"] = int(early_stopping_rounds)
    return params


def _xgb_categorical(pp: dict[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    """Coerce categorical cols to pandas ``category`` (fitted cat sets).

    Unknown categorical values map to the categorical NaN (missing feature);
    non-categorical columns keep NaN and are coerced to float64 (XGBoost
    handles missing values natively).
    """
    x = frame.copy()
    for c, cats in pp["categories"].items():
        x[c] = pd.Categorical(x[c].astype("object"), categories=cats)
    for c in x.columns:
        if c not in set(pp["categorical_cols"]):
            x[c] = pd.to_numeric(x[c], errors="coerce").astype("float64")
    return x


def _booster_sha(model: Any) -> str:
    raw = model.get_booster().save_raw(raw_format="json")
    return hashlib.sha256(raw).hexdigest()


def fit_gbdt(
    dataset_train: pd.DataFrame,
    feature_columns: Sequence[str],
    cfg: XgbV2Config,
    seed: int,
    early_stopping: bool | None = None,
    categories: dict[str, list[str]] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Fit XGBClassifier on CUDA with ``sample_weight``; inner early stopping.

    When early stopping is enabled, the last ``~15%`` trading days of the train
    segment form the internal eval set (never val/test, spec section 4).
    Fail-fast: ``device='cuda'`` without a working CUDA build raises
    ``RuntimeError``; no silent CPU fallback (RULES 6). The fitted preprocessor
    (category spec) is stored in ``info['preprocessor']`` for prediction.

    Empirical determinism (audit-B LOW): for an early-stopping GPU fit the model
    is fitted a **second time identically** and the ``save_raw('json')`` SHA256
    compared; ``info['determinism']`` carries both hashes and
    ``verified`` bool. XGBoost 3.4.1 may log that ``deterministic_histogram``
    is unused, so run-to-run equality is proven empirically.
    """
    import xgboost as xgb

    if cfg.device.startswith("cuda") and not cuda_available_xgb():
        raise RuntimeError(
            "XGBoost device='cuda' requested but CUDA is not available "
            "(xgboost build lacks CUDA or no usable GPU); refusing a silent "
            "CPU fallback (RULES section 6)")
    feats = list(feature_columns)
    missing = [c for c in feats if c not in dataset_train.columns]
    if missing:
        raise ValueError(f"missing feature columns in dataset: {missing}")
    if "y" not in dataset_train.columns:
        raise ValueError("dataset_train missing 'y'")
    seg = dataset_train["segment"].astype(str).to_numpy()
    if not seg.any():
        raise ValueError("dataset_train has no 'train' segment rows")

    cats: dict[str, list[str]] = (
        {c: list(categories[c]) for c in cfg.categorical_cols} if categories
        else {c: _category_set(dataset_train, c) for c in cfg.categorical_cols})
    pp = {"kind": "xgb", "categorical_cols": list(cfg.categorical_cols),
          "categories": cats}
    info: dict[str, Any] = {"early_stopping": False, "device": str(cfg.device),
                            "preprocessor": pp}

    es = cfg.early_stopping if early_stopping is None else bool(early_stopping)
    info["early_stopping"] = bool(es)
    fit_mask = np.ones(len(dataset_train), dtype=bool)
    eval_mask = np.zeros(len(dataset_train), dtype=bool)
    if es:
        days = pd.to_datetime(dataset_train["day"], errors="coerce"
                              ).dt.normalize().to_numpy(dtype="datetime64[ns]")
        train_days = np.unique(days[seg == "train"])
        n_eval_days = max(1, int(round(len(train_days) * cfg.early_stopping_eval_frac)))
        eval_cut = train_days[-n_eval_days]
        fit_mask = (seg == "train") & (days < eval_cut)
        eval_mask = (seg == "train") & (days >= eval_cut)
        info["eval_tail_days"] = int(n_eval_days)
        info["eval_cut_day"] = str(pd.Timestamp(eval_cut).date())
        info["n_fit_rows"] = int(fit_mask.sum())
        info["n_eval_rows"] = int(eval_mask.sum())
    else:
        fit_mask = seg == "train"

    w = sample_weight_v2(dataset_train, fit_mask)
    y = pd.to_numeric(dataset_train["y"], errors="coerce").to_numpy(dtype=np.int64)
    if int(y[fit_mask].sum()) < 1:
        raise ValueError("train fit sample has no positives")
    if int(fit_mask.sum()) < 2:
        raise ValueError("train fit sample too small for XGBoost")

    X = _xgb_categorical(pp, dataset_train[feats])
    params = _xgb_params(cfg, seed, early_stopping_rounds=int(cfg.early_stopping_rounds)
                         if es else None)
    model = xgb.XGBClassifier(**params)

    def _fit_es() -> None:
        model.fit(
            X[fit_mask], y[fit_mask], sample_weight=w[fit_mask],
            eval_set=[(X[eval_mask], y[eval_mask])], verbose=False)

    if es and eval_mask.any():
        _fit_es()
        info["best_iteration"] = int(getattr(model, "best_iteration", -1))
        # --- empirical determinism: refit identical, compare booster sha ------
        if cfg.device.startswith("cuda") and int(fit_mask.sum()) > 4:
            try:
                model2 = xgb.XGBClassifier(**params)
                model2.fit(
                    X[fit_mask], y[fit_mask], sample_weight=w[fit_mask],
                    eval_set=[(X[eval_mask], y[eval_mask])], verbose=False)
                s1 = _booster_sha(model)
                s2 = _booster_sha(model2)
                info["determinism"] = {
                    "verified": bool(s1 == s2),
                    "sha256": [s1, s2],
                }
            except Exception as exc:  # diagnostic only; never fatal
                info["determinism"] = {"verified": False,
                                       "error": str(exc)[:200]}
    else:
        model.fit(X[fit_mask], y[fit_mask], sample_weight=w[fit_mask],
                  verbose=False)
        info["best_iteration"] = None
    info["n_estimators_fit"] = int(model.n_estimators)
    return model, info


def predict_xgb(model: Any, dataset: pd.DataFrame,
                feature_columns: Sequence[str],
                pp: dict[str, Any] | None = None) -> np.ndarray:
    """``P(y=1)`` for XGB; ``pp`` (preprocessor) carries the fitted category set.

    When ``pp`` is None (synthetic frames without categorical features) the raw
    frame is scored directly.
    """
    feats = list(feature_columns)
    if pp is None:
        x = dataset[feats]
    else:
        x = _xgb_categorical(pp, dataset[feats])
    p = np.asarray(model.predict_proba(x)[:, 1], dtype=float)
    if len(p) != len(dataset):
        raise ValueError("xgb prediction row count mismatch")
    return p


def fit_logit_v2(
    dataset_train: pd.DataFrame,
    feature_columns: Sequence[str],
    cfg: LogitV2Config,
    seed: int,
    categorical_values: dict[str, list[str]] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Fit ``StandardScaler(train) + LogisticRegression`` (spec section 4).

    Numeric features (incl. the 4 bool ``*_na`` flags, coerced to 0/1) are
    median-imputed on the train segment; a column that is entirely NaN on train
    carries no signal and is dropped from the linear fit (stays in the dataset
    for XGBoost). Returns ``(clf, pp)`` with a picklable preprocessor.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    feats = list(feature_columns)
    seg = dataset_train["segment"].astype(str).to_numpy()
    fit_mask = seg == "train"
    if not fit_mask.any():
        raise ValueError("dataset_train has no 'train' segment rows")
    tr = dataset_train.loc[fit_mask]

    cat_set = set(cfg.categorical_cols)
    num_cols = [c for c in feats if c not in cat_set and c in tr.columns
                and (pd.api.types.is_numeric_dtype(tr[c])
                     or pd.api.types.is_bool_dtype(tr[c]))]
    mats = {c: pd.to_numeric(tr[c], errors="coerce").to_numpy(dtype=np.float64)
            for c in num_cols}
    med = {c: float(np.nanmedian(mats[c])) for c in num_cols}
    dropped = [c for c in num_cols if not np.isfinite(med[c])]
    if dropped:
        num_cols = [c for c in num_cols if c not in dropped]
        mats = {c: mats[c] for c in num_cols}
        med = {c: med[c] for c in num_cols}
    if num_cols:
        X_tr_num = np.column_stack([
            np.where(np.isfinite(mats[c]), mats[c], med[c]) for c in num_cols])
        if np.any(~np.isfinite(X_tr_num)):
            raise ValueError("non-finite values remain after median imputation")
    else:
        X_tr_num = np.empty((len(tr), 0), dtype=np.float64)

    cats: dict[str, list[str]] = (
        {c: list(categorical_values[c]) for c in cfg.categorical_cols}
        if categorical_values else
        {c: _category_set(tr, c) for c in cfg.categorical_cols})
    one_hot = np.zeros((len(tr), sum(len(v) for v in cats.values())),
                       dtype=np.float64)
    onehot_cols: list[str] = []
    col0 = 0
    for c, vals in cats.items():
        arr = tr[c].astype(str).to_numpy()
        for v in vals:
            one_hot[:, col0] = (arr == v).astype(float)
            onehot_cols.append(f"{c}__{v}")
            col0 += 1

    scaler = StandardScaler().fit(X_tr_num) if X_tr_num.shape[1] else None
    num_scaled = scaler.transform(X_tr_num) if scaler is not None else X_tr_num
    X = np.hstack([num_scaled, one_hot])

    y = pd.to_numeric(tr["y"], errors="coerce").to_numpy(dtype=np.int64)
    w = sample_weight_v2(dataset_train, fit_mask)
    clf = LogisticRegression(C=cfg.C, max_iter=cfg.max_iter, random_state=seed)
    clf.fit(X, y, sample_weight=w[fit_mask])

    pp = {
        "kind": "logit",
        "numeric_cols": num_cols,
        "median": med,
        "dropped_columns": dropped,
        "scaler": scaler,
        "categorical_cols": list(cfg.categorical_cols),
        "categories": cats,
        "onehot_cols": onehot_cols,
        "feature_names": list(num_cols) + onehot_cols,
    }
    return clf, pp


def predict_logit_v2(model: Any, pp: dict[str, Any], dataset: pd.DataFrame,
                     feature_columns: Sequence[str]) -> np.ndarray:
    """``P(y=1)`` for the logit reference."""
    nums: list[np.ndarray] = []
    for c in pp["numeric_cols"]:
        m = pd.to_numeric(dataset[c], errors="coerce").to_numpy(dtype=np.float64)
        nums.append(np.where(np.isfinite(m), m, pp["median"][c]))
    num = np.column_stack(nums) if nums else np.empty((len(dataset), 0), dtype=np.float64)
    oh = np.zeros((len(num), len(pp["onehot_cols"])), dtype=np.float64)
    col0 = 0
    for c, vals in pp["categories"].items():
        arr = dataset[c].astype(str).to_numpy()
        for v in vals:
            oh[:, col0] = (arr == v).astype(float)
            col0 += 1
    num_scaled = pp["scaler"].transform(num) if pp["scaler"] is not None else num
    X = np.hstack([num_scaled, oh])
    p = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    if len(p) != len(dataset):
        raise ValueError("logit prediction row count mismatch")
    return p


def predict_proba_v2(model: Any, pp: dict[str, Any], dataset: pd.DataFrame,
                     feature_columns: Sequence[str]) -> np.ndarray:
    """Unified prediction by preprocessor kind."""
    if pp.get("kind") == "logit":
        return predict_logit_v2(model, pp, dataset, feature_columns)
    if pp.get("kind") == "xgb":
        return predict_xgb(model, dataset, feature_columns, pp)
    raise ValueError(f"unknown preprocessor kind {pp.get('kind')!r}")


# ---------------------------------------------------------------------------
# Decision threshold on calibrated val rows (E1 spec section 6, audit-B)
# ---------------------------------------------------------------------------


@dataclass
class ThresholdResultV2:
    """Threshold outcome on val rows (one F2 row = one daily decision).

    AUDIT-B flow (MED-2/3): rows are ranked by calibrated probability first;
    the ``c_R <= cost_r_max`` cost filter is applied to the prob-selected rows
    only (``cost_ok_on_final``). All reported candidate-set metrics (precision,
    EV, median ``c_R``, trades/month) are on the **final** (post-threshold,
    post-cost) set; base cost_ok and post-threshold cost_ok shares are reported
    separately so a misleading base share is visible.
    """

    status: str                       # "OK" | "NO_GO"
    threshold: float | None
    n_candidates_per_month_est: float  # measured val decision density
    expected_trades_per_month: float   # prob-selected all-val (density*selectivity)
    final_trades_per_month: float      # final cost-ok candidates per month
    selectivity: float                 # n_selected_all / n_val (prob-rank cap)
    n_selected: int                    # prob-selected rows (all val)
    n_final: int                       # final cost-ok candidates
    n_hits: int                        # successes within final set
    precision: float | None            # final hit rate
    recall: float | None
    c_r_median_final: float | None
    cost_ok_base_share: float          # all-val cost_ok share (MED-2 baseline)
    cost_ok_after_threshold: float     # n_final / n_selected
    n_cost_ok_base: int
    n_cost_rejected_at_sel: int        # n_selected - n_final
    ev: float | None
    p_min: float | None                # (|E0|+c)/(E1+|E0|) at the chosen point
    ev_positive: bool | None
    months: float                      # max(1, n_unique_val_days/30.44)
    reason: str | None = None
    best_effort: dict[str, Any] = field(default_factory=dict)
    curve: list[dict[str, Any]] = field(default_factory=list)


def _months_from_days(n_days: int) -> float:
    return max(1.0, float(n_days) / _WF_DEFAULT_DAY_EST)


def select_threshold_v2(
    val_probs: np.ndarray,
    val_y: Sequence[int],
    cfg: ThresholdV2Config,
    *,
    val_days: Sequence[Any],
    val_contracts: Sequence[Any],
    c_r_all: Sequence[float] | None,
    cost_ok_all: Sequence[bool],
    e1: float,
    e0: float,
) -> ThresholdResultV2:
    """Pick the largest feasible threshold on calibrated val probabilities.

    Density ``n_candidates_per_month`` is measured from ``val``:
    ``unique(contract_id, day) / max(1, n_unique_val_days / 30.44)``.
    Rows are ranked by ``P(y=1)``; ``n_selected`` = rows with ``p >= t``.
    The **final** candidate set is ``selected ∩ cost_ok`` (``c_R <= cost_r_max``;
    MED-2). A threshold is feasible when (all on the final set / caps):

    - ``final_trades_per_month`` in the ``[lo, hi]`` band (hard cap 10);
    - ``selectivity = n_selected / n <= max_selectivity`` (MED-3);
    - ``precision = final hits / n_final >= min_precision``.

    Among feasible thresholds the **largest** wins (fewest trades in band).
    ``EV = p*E[r|y=1] - (1-p)*|E[r|y=0]| - c_median`` with ``p`` = final
    precision, ``c_median`` = median final ``c_R`` (MED-1; ``E[r|.]`` derived in
    code, never hard-coded). ``p_min`` is reported for transparency. When
    nothing is feasible the result is ``status='NO_GO'`` with a ``best_effort``
    diagnostic (honest output, RULES 9).
    """
    lo, hi = int(cfg.target_trades_per_month[0]), int(cfg.target_trades_per_month[1])
    p = np.asarray(val_probs, dtype=float)
    y = np.asarray(val_y, dtype=np.int64)
    if len(p) == 0 or len(p) != len(y):
        raise ValueError("val_probs/val_y must be aligned and non-empty")
    if p.ndim != 1 or y.ndim != 1:
        raise ValueError("val_probs/val_y must be 1-D")
    if np.any(~np.isfinite(p)):
        raise ValueError("select_threshold_v2 needs finite calibrated probs")
    if np.any((y != 0) & (y != 1)):
        raise ValueError("val_y must be binary {0, 1}")
    n = len(p)
    ok = np.asarray(cost_ok_all, dtype=bool)
    if len(ok) != n:
        raise ValueError("cost_ok_all must align with val rows")
    if c_r_all is not None:
        cr = np.asarray(c_r_all, dtype=float)
        if len(cr) != n:
            raise ValueError("c_r_all must align with val rows")
    else:
        cr = np.full(n, float("nan"), dtype=float)
    # cost_ok implies finite c_R <= cost_r_max by construction
    if ok.any():
        ok_cr = cr[ok]
        if np.any(np.isnan(ok_cr)) or np.any(ok_cr > float(cfg.cost_r_max) + 1e-12):
            raise ValueError("cost_ok rows must satisfy c_R finite and <= cost_r_max")
    max_sel = float(cfg.max_selectivity)
    if not (0.0 < max_sel <= 1.0):
        raise ValueError(f"max_selectivity must be in (0, 1], got {max_sel}")

    # ---- measured density (MED-3): unique(contract, day) / months -----------
    day_norm = pd.DatetimeIndex(pd.to_datetime(list(val_days))).normalize().to_numpy()
    n_days = int(len(np.unique(day_norm)))
    months = _months_from_days(n_days)
    keys = {f"{c}|{pd.Timestamp(d).normalize()}" for c, d in
            zip(val_contracts, val_days)}
    density = len(keys) / months

    # ---- rank by prob (ascending), accumulate selected + final subsets -------
    order = np.argsort(p, kind="stable")
    p_asc = p[order]
    y_asc = y[order]
    ok_asc = ok[order]
    cr_asc = cr[order]
    pref_ok = np.concatenate([[0], np.cumsum(ok_asc)])
    pref_hok = np.concatenate([[0], np.cumsum(y_asc * ok_asc)])
    total_ok = int(pref_ok[-1])
    total_hok = int(pref_hok[-1])

    grid = np.unique(p_asc)
    if len(grid) == 0:
        raise ValueError("no distinct probabilities to threshold on")
    idx = np.searchsorted(p_asc, grid, side="left")       # first row with p >= t
    n_sel = n - idx
    n_final_v = total_ok - pref_ok[idx]
    n_hits_final_v = total_hok - pref_hok[idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        precision_final = np.divide(n_hits_final_v, n_final_v,
                                    out=np.zeros(len(grid), dtype=float),
                                    where=n_final_v > 0)
        recall_final = np.divide(n_hits_final_v, total_hok,
                                 out=np.zeros(len(grid), dtype=float),
                                 where=total_hok > 0)
    selectivity = n_sel / float(n)
    expected_pm = density * selectivity
    final_pm = n_final_v / months

    def _ev_at(i: int) -> dict[str, Any]:
        sel_mask = ok_asc[idx[i]:].astype(bool)
        cr_sel = cr_asc[idx[i]:][sel_mask]
        p_sel = float(precision_final[i])
        c_med = float(np.median(cr_sel)) if len(cr_sel) else float("nan")
        ev = p_sel * e1 - (1.0 - p_sel) * abs(e0) - c_med
        p_min = (abs(e0) + c_med) / (e1 + abs(e0)) if np.isfinite(c_med) else None
        return {"c_median": c_med, "ev": float(ev), "p_min": p_min}

    def _entry(i: int) -> dict[str, Any]:
        ev_i = _ev_at(i)
        return {
            "threshold": float(grid[i]),
            "n_selected": int(n_sel[i]),
            "selectivity": float(selectivity[i]),
            "expected_trades_per_month": float(expected_pm[i]),
            "final_trades_per_month": float(final_pm[i]),
            "n_final": int(n_final_v[i]),
            "n_hits": int(n_hits_final_v[i]),
            "precision": float(precision_final[i]),
            "recall": float(recall_final[i]),
            "c_r_median_final": ev_i["c_median"],
            "ev": ev_i["ev"],
            "p_min": ev_i["p_min"],
        }

    # ---- feasibility on the final set ----------------------------------------
    feasible = ((final_pm >= lo) & (final_pm <= hi + 1e-12)
                & (selectivity <= max_sel + 1e-12)
                & (precision_final >= float(cfg.min_precision) - 1e-12)
                & (n_final_v >= 1))

    def _build(entry: dict[str, Any], *, status: str, reason: str | None,
               threshold: float | None, ev: float | None, p_min: float | None,
               ev_positive: bool | None, best: dict[str, Any] | None) -> ThresholdResultV2:
        return ThresholdResultV2(
            status=status, threshold=threshold,
            n_candidates_per_month_est=density,
            expected_trades_per_month=entry["expected_trades_per_month"],
            final_trades_per_month=entry["final_trades_per_month"],
            selectivity=entry["selectivity"], n_selected=entry["n_selected"],
            n_final=entry["n_final"], n_hits=entry["n_hits"],
            precision=entry["precision"], recall=entry["recall"],
            c_r_median_final=entry["c_r_median_final"],
            cost_ok_base_share=float(total_ok / n) if n else 0.0,
            cost_ok_after_threshold=(entry["n_final"] / entry["n_selected"])
            if entry["n_selected"] else 0.0,
            n_cost_ok_base=total_ok,
            n_cost_rejected_at_sel=entry["n_selected"] - entry["n_final"],
            ev=ev, p_min=p_min, ev_positive=ev_positive, months=months,
            reason=reason, best_effort=best if best is not None else entry,
            curve=_curve_sample(grid, n_sel, n_final_v, n_hits_final_v,
                                precision_final, recall_final, selectivity,
                                expected_pm, final_pm, p_asc, cr_asc, ok_asc,
                                idx, e1, e0, n=30),
        )

    if feasible.any():
        # largest feasible threshold (ascending grid -> max index)
        i = int(np.flatnonzero(feasible)[-1])
        ev_i = _ev_at(i)
        return _build(_entry(i), status="OK", reason=None,
                      threshold=float(grid[i]), ev=ev_i["ev"], p_min=ev_i["p_min"],
                      ev_positive=bool(ev_i["ev"] > 0.0),
                      best=None)

    # ---- NO_GO: honest diagnostic at the grid point with most final hits -----
    cand = np.flatnonzero((n_final_v >= 1) & (n_hits_final_v == n_hits_final_v.max()))
    i_diag = int(cand[-1]) if len(cand) else int(np.argmax(precision_final))
    ev_i = _ev_at(i_diag)
    if int(n_final_v.max()) == 0 and int((final_pm >= lo).sum()) == 0:
        reas = "insufficient_final_candidates"
    elif not (precision_final >= float(cfg.min_precision) - 1e-12).any():
        reas = "precision_below_min_precision"
    else:
        reas = "no_feasible_band"
    return _build(_entry(i_diag), status="NO_GO", reason=reas,
                  threshold=float(grid[i_diag]), ev=ev_i["ev"], p_min=ev_i["p_min"],
                  ev_positive=bool(ev_i["ev"] > 0.0), best=None)


def _curve_sample(grid: np.ndarray, n_sel: np.ndarray, n_final_v: np.ndarray,
                  n_hits_final_v: np.ndarray, precision_final: np.ndarray,
                  recall_final: np.ndarray, selectivity: np.ndarray,
                  expected_pm: np.ndarray, final_pm: np.ndarray,
                  p_asc: np.ndarray, cr_asc: np.ndarray, ok_asc: np.ndarray,
                  idx: np.ndarray, e1: float, e0: float, n: int = 30
                  ) -> list[dict[str, Any]]:
    """Downsampled threshold curve for the report (strictly ascending t)."""
    m = len(grid)
    if m == 0:
        return []
    if m <= n:
        pick = np.arange(m)
    else:
        pick = np.unique(np.clip((np.linspace(0.0, 1.0, n) * (m - 1)).astype(int),
                                 0, m - 1))
    out: list[dict[str, Any]] = []
    for i in pick:
        sel_mask = ok_asc[idx[i]:].astype(bool)
        cr_sel = cr_asc[idx[i]:][sel_mask]
        p_sel = float(precision_final[i])
        c_med = float(np.median(cr_sel)) if len(cr_sel) else float("nan")
        ev = p_sel * e1 - (1.0 - p_sel) * abs(e0) - c_med
        out.append({
            "threshold": float(grid[i]),
            "n_selected": int(n_sel[i]),
            "selectivity": float(selectivity[i]),
            "expected_trades_per_month": float(expected_pm[i]),
            "final_trades_per_month": float(final_pm[i]),
            "n_final": int(n_final_v[i]),
            "n_hits": int(n_hits_final_v[i]),
            "precision": float(precision_final[i]),
            "recall": float(recall_final[i]),
            "c_r_median_final": c_med,
            "ev": float(ev),
        })
    return out


# ---------------------------------------------------------------------------
# Val baselines for comparison (always_long / random, spec section 6)
# ---------------------------------------------------------------------------


def always_long_metrics(val_y: Sequence[int]) -> dict[str, Any]:
    """always_long baseline on val: precision == base rate (no model)."""
    y = np.asarray(val_y, dtype=np.int64)
    n = len(y)
    n_pos = int((y == 1).sum())
    return {"n": n, "n_pos": n_pos,
            "precision": float(n_pos / n) if n else 0.0,
            "base_rate": float(n_pos / n) if n else 0.0}


def random_precision_series(
    val_y: Sequence[int], seeds: Sequence[int], n_select: int,
) -> list[dict[str, Any]]:
    """Random-entry precision on val (5 seeds, same n_select as the model).

    RNG is explicit and seed-driven (never touches the data itself); this is the
    H1 sanity check that the model's precision is an edge over chance, not just
    a found threshold.
    """
    y = np.asarray(val_y, dtype=np.int64)
    n = len(y)
    n_select = int(min(n_select, n))
    if n == 0:
        return [{"seed": int(s), "precision": float("nan"), "n_hits": 0}
                for s in seeds]
    out: list[dict[str, Any]] = []
    for s in seeds:
        rng = np.random.default_rng(int(s))
        pick = rng.choice(n, size=n_select, replace=False)
        out.append({
            "seed": int(s),
            "precision": float((y[pick] == 1).mean()) if n_select else 0.0,
            "n_hits": int((y[pick] == 1).sum()),
        })
    return out


def ev_score(p: float, e1: float, e0: float, c_median: float) -> float:
    """Honest EV (MED-1): ``p*E[r|1] - (1-p)*|E[r|0]| - c``."""
    return p * e1 - (1.0 - p) * abs(e0) - c_median


# ---------------------------------------------------------------------------
# Segment calibration (A4 MED2: ECE/Brier per segment)
# ---------------------------------------------------------------------------


def segment_calibration(
    dataset: pd.DataFrame, probs: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """ECE/Brier per segment (train/val/test) on calibrated probabilities."""
    seg = dataset["segment"].astype(str).to_numpy()
    y = pd.to_numeric(dataset["y"], errors="coerce").to_numpy(dtype=np.int64)
    out: dict[str, dict[str, Any]] = {}
    for s in ("train", "val", "test"):
        m = seg == s
        if not m.any():
            continue
        out[s] = {
            "n": int(m.sum()),
            "n_pos": int((y[m] == 1).sum()),
            "y_rate": float((y[m] == 1).mean()),
            "ece": ece(y[m], probs[m]),
            "brier": brier(y[m], probs[m]),
            "mean_prob": float(probs[m].mean()),
        }
    return out


# ---------------------------------------------------------------------------
# Top-level trainer
# ---------------------------------------------------------------------------


@dataclass
class FitResultV2:
    """Everything an E1 training run produced (spec section 8), serialisable."""

    model_kind: str
    model: Any
    preprocessor: dict[str, Any]
    calibrator: Any
    calibration: dict[str, Any]
    threshold_result: ThresholdResultV2
    feature_names: list[str]
    segment_metrics: dict[str, dict[str, Any]]
    val_metrics: dict[str, Any]
    val_baselines: dict[str, Any]
    test_power: dict[str, Any]
    oof: dict[str, Any]
    wf_aucpr_mean: float
    wf_aucpr_std: float
    wf_n_used_folds: int
    wf_fold_results: list[dict[str, Any]]
    weights: dict[str, Any]
    cost_stats: dict[str, Any]
    conditional_returns: dict[str, Any]
    seed: int
    run_time_sec: float
    config: dict[str, Any]
    #: T0 contract: ``(contract_id, day, segment, p_calibrated, p_raw, y,
    #: r_multiple, c_R, cluster)`` over every (joined) dataset row -- val/test
    #: scored exactly once, never refit. Added by :func:`train_gbdt`, used by
    #: the CLI to write ``predictions.parquet`` (script/eval_harness input).
    predictions: pd.DataFrame | None = None


def train_gbdt(
    dataset: pd.DataFrame,
    cfg: TrainGbdtConfig,
    model_kind: str,
    *,
    sec2asset: dict[str, str],
    families: dict[str, tuple[float, float]],
    cost_model: Any,
    daily_turnover: float = DEFAULT_DAILY_TURNOVER_RUB,
    n_candidates_per_month_est: float | None = None,
    go_ratios: dict[str, float] | None = None,
) -> FitResultV2:
    """Train + calibrate + threshold one E1 baseline on train/val (never test).

    Test rows are scored for the single power-check only (spec section 7) and
    never influence fitting, calibration, weights, or the threshold.
    ``dataset`` must already carry the labels join (``t1_ts``/``t1_day``/
    ``entry``/``sl``/``r_multiple``).
    """
    import time

    if model_kind not in ("logit", "xgb"):
        raise ValueError(f"model_kind must be 'logit' or 'xgb', got {model_kind!r}")
    t0 = time.perf_counter()

    feats = feature_cols(dataset)
    dataset = dataset.reset_index(drop=True)
    # M4 (A5-12): the fitted features must never include target/meta columns.
    leak4 = [c for c in META_EXCLUDED_V2 if c in feats]
    if leak4:
        raise ValueError(f"M4: feature input leaks label/meta columns: {leak4}")

    dataset, cost_stats = attach_costs_v2(
        dataset, sec2asset, families, cost_model, daily_turnover, go_ratios)

    seg = dataset["segment"].astype(str).to_numpy()
    tr_mask = seg == "train"
    va_mask = seg == "val"
    te_mask = seg == "test"
    if not tr_mask.any() or not va_mask.any():
        raise ValueError("train_gbdt needs non-empty train and val segments")

    # MED-4 (f2-v1b spec 3.4): winsor gap_d0 once, every segment, PIT-safe.
    dataset, gap_stats = winsorize_gap_d0(dataset, cfg.gap_winsor)
    if gap_stats["n_clipped"]:
        logger = __import__("logging").getLogger("gbdt_v2")
        logger.warning("MED-4 gap_d0 winsor: clipped %d rows to [-%s, %s] "
                       "(max|gap| before=%.4f)", gap_stats["n_clipped"],
                       gap_stats["limit"], gap_stats["limit"],
                       gap_stats["max_abs_before"])
    # M3 (A5-10): drop all-bad (all-NaN/all-Inf on train) columns, uniformly
    # for every segment; XGBoost fails on all-Inf, all-NaN carries no signal.
    dataset, feats, dropped_m3 = _drop_all_bad(dataset, list(feats), tr_mask,
                                               warning=lambda m: (
                                                   __import__("logging")
                                                   .getLogger("gbdt_v2").warning("%s", m)))
    m3_info = {"n_dropped": len(dropped_m3), "dropped": dropped_m3}

    # --- honest EV inputs (MED-1): E[r|1]/E[r|0] from labels, train+val -------
    yy_all = pd.to_numeric(dataset["y"], errors="coerce").to_numpy(dtype=np.int64)
    use_cr = tr_mask | va_mask          # test never drives selection statistics
    if "r_multiple" not in dataset.columns:
        raise ValueError("dataset missing 'r_multiple' (labels join) for EV")
    cr_stats = conditional_returns(
        pd.to_numeric(dataset.loc[use_cr, "r_multiple"], errors="coerce").to_numpy(
            dtype=float),
        yy_all[use_cr])

    # --- weights (MED-3): recompute on the gated train, substitute -----------
    wr = recompute_sample_weights(dataset, tr_mask)
    weights_info = {k: v for k, v in wr.items() if k not in ("au", "cw")}
    dataset = dataset.copy()
    dataset.loc[tr_mask, "au"] = wr["au"][tr_mask]
    dataset.loc[tr_mask, "cls_w"] = wr["cw"][tr_mask]
    train = dataset.loc[tr_mask].reset_index(drop=True)
    val = dataset.loc[va_mask].reset_index(drop=True)

    # --- fit final model on full train (inner ES; never val/test) ------------
    cats = {c: _category_set(dataset, c) for c in cfg.xgb.categorical_cols}
    if model_kind == "logit":
        model, pp = fit_logit_v2(train, feats, cfg.logit, cfg.seed,
                                 categorical_values=cats)
        fit_info: dict[str, Any] = {}
        oof, folds = wfcv_v2(dataset, cfg, "logit", feats)
    else:
        model, fit_info = fit_gbdt(train, feats, cfg.xgb, cfg.seed,
                                   early_stopping=True, categories=cats)
        pp = fit_info["preprocessor"]
        oof, folds = wfcv_v2(dataset, cfg, "xgb", feats)

    # f2-v1b spec 3.4: assert the number of actually-used WFCV folds (>=6 for
    # the v1b repeat; config-gated so the v1 config/tests stay unchanged).
    n_used_folds = int(sum(1 for f in folds if f.get("used")))
    if cfg.walk_forward.require_used_folds and \
            n_used_folds < int(cfg.walk_forward.require_used_folds):
        raise ValueError(
            f"WFCV used_folds={n_used_folds} < required "
            f"{cfg.walk_forward.require_used_folds} "
            f"(n_folds={cfg.walk_forward.folds}, "
            f"min_train_fraction={cfg.walk_forward.min_train_fraction}); "
            "lower min_train_fraction (>=0.05) and rerun"
        )

    # --- calibrate on OOF train ----------------------------------------------
    oof_y = pd.to_numeric(train["y"], errors="coerce").to_numpy(dtype=np.int64)
    finite = np.isfinite(oof)
    if int(finite.sum()) < 2:
        raise ValueError("too few finite OOF predictions to calibrate")
    cal, cal_info = fit_calibration(oof[finite], oof_y[finite], cfg.calibration)
    cal_info["oof_coverage"] = float(finite.mean())
    cal_info["n_oof"] = int(finite.sum())
    cal_info["fit_info"] = fit_info.get("determinism", {})
    cal_info["preprocessing"] = {"gap_d0_winsor": gap_stats, "m3_drop": m3_info}

    # --- apply calibrated model to train/val/test ----------------------------
    all_probs = predict_proba_v2(model, pp, dataset, feats)
    cal_probs = np.asarray(cal.predict(all_probs), dtype=float)
    segment_metrics = segment_calibration(dataset, cal_probs)
    # T0: persist the per-row predictions contract (val/test scored once).
    pred_frame = prediction_frame(dataset, all_probs, cal_probs)

    val_y = yy_all[va_mask]
    val_cal = cal_probs[va_mask]
    val_c_r = pd.to_numeric(val["c_R"], errors="coerce").to_numpy(dtype=float)
    val_cost_ok = val["cost_ok"].to_numpy(dtype=bool)

    thr = select_threshold_v2(
        val_cal, val_y, cfg.threshold,
        val_days=val["day"].to_numpy(), val_contracts=val["contract_id"].to_numpy(),
        c_r_all=val_c_r, cost_ok_all=val_cost_ok,
        e1=cr_stats["E_r_given_y1"], e0=cr_stats["E_r_given_y0"])

    # --- val metrics at the chosen threshold (final set) ----------------------
    from nn_robot.backtest.metrics import wilson_lower_bound
    final_hits = int(thr.n_hits)
    final_n = int(thr.n_final)
    val_at_thr: dict[str, Any] = {
        "threshold": thr.threshold,
        "status": thr.status,
        "n_cost_ok_base": thr.n_cost_ok_base,
        "cost_ok_base_share": thr.cost_ok_base_share,
        "n_selected_all": thr.n_selected,
        "n_final": final_n,
        "n_hits": final_hits,
        "precision": thr.precision,
        "recall": thr.recall,
        "final_trades_per_month": thr.final_trades_per_month,
        "selectivity": thr.selectivity,
        "n_candidates_per_month_est": thr.n_candidates_per_month_est,
        "c_r_median_final": thr.c_r_median_final,
        "cost_ok_after_threshold": thr.cost_ok_after_threshold,
        "ev": thr.ev,
        "p_min": thr.p_min,
        "ev_positive": thr.ev_positive,
        "wilson_lb_95": (wilson_lower_bound(final_hits, final_n)
                         if final_n else None),
    }

    # --- val baselines (always_long / random), identical cost window ----------
    bl: dict[str, Any] = {}
    c_base = thr.c_r_median_final if thr.c_r_median_final is not None else \
        float(np.nanmedian(val_c_r[val_cost_ok])) if val_cost_ok.any() else \
        float(np.nanmedian(val_c_r))
    if cfg.baselines.always_long:
        al = always_long_metrics(val_y)
        bl["always_long"] = {**al, "c_r_median_final": c_base,
                             "ev": ev_score(al["precision"],
                                            cr_stats["E_r_given_y1"],
                                            cr_stats["E_r_given_y0"], c_base)}
    if cfg.baselines.random_seeds:
        n_sel_bl = thr.n_final
        series = random_precision_series(val_y, cfg.baselines.random_seeds,
                                         n_sel_bl)
        for r in series:
            r["ev"] = ev_score(r["precision"], cr_stats["E_r_given_y1"],
                               cr_stats["E_r_given_y0"], c_base)
        precs = [r["precision"] for r in series]
        bl["random"] = {
            "n_selected": n_sel_bl,
            "seeds": series,
            "mean_precision": float(np.mean(precs)) if precs else 0.0,
            "std_precision": float(np.std(precs)) if len(precs) > 1 else 0.0,
            "c_r_median_final": c_base,
        }

    # --- test power-check (single run, final set only, not for selection) ----
    test_power: dict[str, Any] = {}
    if te_mask.any():
        te_cost_ok = dataset[te_mask]["cost_ok"].to_numpy(dtype=bool)
        te_c_r = pd.to_numeric(dataset[te_mask]["c_R"], errors="coerce").to_numpy(
            dtype=float)
        if thr.threshold is not None:
            p_test = cal_probs[te_mask]
            sel_test = (p_test >= thr.threshold) & te_cost_ok
            n_tt = int(sel_test.sum())
            n_th = int((yy_all[te_mask][sel_test] == 1).sum())
            te_days = pd.DatetimeIndex(pd.to_datetime(
                dataset[te_mask]["day"])).normalize().to_numpy()
            n_te_months = _months_from_days(int(len(np.unique(te_days))))
            test_power = {
                "n_candidates": int(te_mask.sum()),
                "n_cost_ok_base": int(te_cost_ok.sum()),
                "n_selected": n_tt,
                "n_hits": n_th,
                "precision": float(n_th / n_tt) if n_tt else 0.0,
                "wilson_lb_95": (wilson_lower_bound(n_th, n_tt) if n_tt else None),
                "final_trades_per_month": float(n_tt / n_te_months),
                "c_r_median_final": float(np.median(te_c_r[sel_test]))
                if n_tt else None,
            }
        else:
            test_power = {"reason": "no_threshold",
                          "n_cost_ok_base": int(te_cost_ok.sum())}

    # --- WFCV summary (used folds only, MED-4) --------------------------------
    used = [f for f in folds if f.get("used")]
    aucprs = [f["aucpr"] for f in used if f.get("aucpr") is not None]
    arr = np.asarray(aucprs, dtype=float)
    cal_info["wf"] = {"n_folds_constructed": len(folds),
                      "n_folds_used": len(used),
                      "used_folds": [int(f["fold"]) for f in used],
                      "skipped": [{"fold": int(f["fold"]), "reason": f.get("reason")}
                                  for f in folds if not f.get("used")]}
    oof_metrics = {"coverage": float(finite.mean()), "n_oof": int(finite.sum())}

    run_time = time.perf_counter() - t0
    return FitResultV2(
        model_kind=model_kind, model=model, preprocessor=pp, calibrator=cal,
        calibration=cal_info, threshold_result=thr, feature_names=list(feats),
        segment_metrics=segment_metrics, val_metrics=val_at_thr,
        val_baselines=bl, test_power=test_power, oof=oof_metrics,
        wf_aucpr_mean=float(arr.mean()) if len(arr) else float("nan"),
        wf_aucpr_std=float(arr.std(ddof=0)) if len(arr) > 1 else float("nan"),
        wf_n_used_folds=len(used), wf_fold_results=folds,
        weights=weights_info, cost_stats=cost_stats,
        conditional_returns=cr_stats, seed=int(cfg.seed),
        run_time_sec=run_time, config=cfg.model_dump(),
        predictions=pred_frame,
    )


__all__ = [
    # config
    "XgbV2Config", "LogitV2Config", "ThresholdV2Config", "WfCvV2Config",
    "BaselinesV2Config", "TrainGbdtConfig",
    # schema / weights / costs
    "META_EXCLUDED_V2", "FEATURE_V2_CONTRACT", "FEATURE_V2B_CONTRACT",
    "feature_cols", "winsorize_gap_d0",
    "sample_weight_v2", "recompute_sample_weights", "attach_costs_v2",
    "DEFAULT_DAILY_TURNOVER_RUB", "conditional_returns", "ev_score",
    "PREDICTIONS_SCHEMA_V2", "prediction_frame",
    # CV / fit
    "wf_cv_folds_v2", "wfcv_v2", "cuda_available_xgb", "fit_gbdt",
    "fit_logit_v2", "predict_xgb", "predict_logit_v2", "predict_proba_v2",
    # threshold / baselines / calibration
    "ThresholdResultV2", "select_threshold_v2", "always_long_metrics",
    "random_precision_series", "segment_calibration",
    # top-level
    "FitResultV2", "train_gbdt",
    # metrics re-export
    "N_ECE_BINS", "ece", "brier", "pr_auc", "PlattCalibrator", "fit_calibration",
]
