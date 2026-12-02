"""D1 tree-based learning on the F3/v1 feature store (PLAN-20261202 section 7 P5).

Two model families fed by one config (``configs/train_d1.yaml``):

- ``xgb_ranker``: XGBoost ``rank:pairwise`` with the query group = **a decision
  day** (``rank_group_by='day'``) -- the model is optimised for the same
  within-day ranking the metric judge (``scripts/eval_harness.py``) consumes
  (rank within day -> cost filter -> portfolio limits -> precision@k). The raw
  output is a margin (a score, not a probability); ``p_calibrated`` is the
  OOF-recalibrated probability in ``[0, 1]`` satisfying the T0 predictions
  contract (``PREDICTIONS_SCHEMA_V2``).
- ``lgbm``: LightGBM ``binary`` ``LGBMClassifier`` (deterministic,
  ``deterministic=True / force_col_wise=True``), optional *focal* objective
  (``lgbm.focal_gamma`` / ``focal_alpha``) via ``lgb.train`` with a custom
  objective, auto ``scale_pos_weight`` from the train fit subset, and
  monotone constraints on **numeric** features only (0 on categorical).

The F3 feature list is *config / manifest-driven*: the CLI reads the F3
``run.json`` ``model_columns`` (or the acceptance CSV via
``model_columns_from_acceptance``) and passes them as ``extra`` to
:func:`feature_columns_v3`. This module never hardcodes F3 block counts -- it
only validates (missing columns, label/meta leak) and resolves the G-block
base contract (v1b 53 / v1 45, detected from the frame).

The whole E1 pipeline (cost filter ``attach_costs_v2``, purged WFCV geometry
``wf_cv_folds_v2``, OOF recalibration, ``select_threshold_v2``, T0
predictions) is **reused** from ``nn_robot.models.gbdt_v2`` so a D1 artifact
is a drop-in for the metric judge and keeps the RULES ``single code`` rule
(one cost/label/weights path for backtest and live).

Pure and deterministic besides the model libraries themselves: no I/O, no
network, no RNG in the feature/label path; determinism of a fit is shown
empirically by a byte-identical repeat fit (as in ``fit_gbdt``).
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from nn_robot.data.features_v2 import (
    FEATURE_V2_NAMES,
    FEATURE_V2B_NAMES,
    G4_COLUMNS,
    FLAG_COLUMNS_V2,
    FLAG_COLUMNS_V2B,
)
from nn_robot.models.baselines import CalibrationConfig, fit_calibration, pr_auc
from nn_robot.models.gbdt_v2 import (
    META_EXCLUDED_V2,
    PREDICTIONS_SCHEMA_V2,
    WfCvV2Config,
    ThresholdV2Config,
    BaselinesV2Config,
    ThresholdResultV2,
    attach_costs_v2,
    conditional_returns,
    ev_score,
    prediction_frame,
    random_precision_series,
    recompute_sample_weights,
    select_threshold_v2,
    segment_calibration,
    always_long_metrics,
    cuda_available_xgb,
    wf_cv_folds_v2,
    winsorize_gap_d0,
    sample_weight_v2,
    _drop_all_bad,
)
from nn_robot.models.gbdt_v2 import DEFAULT_DAILY_TURNOVER_RUB

MODEL_KINDS_D1: tuple[str, ...] = ("xgb_ranker", "lgbm")

#: Example F3 extra model features exercised by the synthetic fixture/smoke
#: (C/M/X/R/E block names that actually exist in ``features_v3`` schemas).
F3_EXTRA_EXAMPLE: list[str] = [
    "roll_yield_ann", "cal_spread", "carry_z_252", "carry_rank",
    "basis_slope", "dte_norm_spread",
    "rv_1m_ma5", "x_dispersion16", "r_roll_week", "e_dist",
]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class XgbRankerV3Config(BaseModel):
    """XGBoost pairwise within-day ranker config (train_d1.yaml ``xgb_ranker``)."""

    device: str = "cuda"                       # fail-fast: no CUDA -> RuntimeError
    n_estimators: int = 800
    learning_rate: float = 0.05
    max_depth: int = 6
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: float = 5.0
    reg_lambda: float = 1.0
    gamma: float = 0.0
    eval_metric: str = "ndcg"
    early_stopping: bool = True
    early_stopping_eval_frac: float = 0.15    # tail fraction of train days (inner)
    early_stopping_rounds: int = 50
    deterministic_histogram: bool = True
    monotone_columns: dict[str, int] = Field(default_factory=dict)
    categorical_cols: tuple[str, ...] = ("cluster",)


class LgbmV3Config(BaseModel):
    """LightGBM binary config (train_d1.yaml ``lgbm``)."""

    n_estimators: int = 800
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_data_in_leaf: int = 20
    feature_fraction: float = 0.8
    bagging_fraction: float = 0.8
    bagging_freq: int = 1
    # None -> auto-balanced ``n_neg / max(1, n_pos)`` on the train fit subset.
    scale_pos_weight: float | None = None
    # Focal objective (optional): both must be set to enable; when enabled the
    # custom objective is used via ``lgb.train`` (predictions = margins, no
    # early stopping -- documented limitation of the focal path).
    focal_alpha: float | None = None
    focal_gamma: float | None = None
    early_stopping: bool = True
    early_stopping_eval_frac: float = 0.15
    early_stopping_rounds: int = 50
    num_threads: int = 0
    monotone_columns: dict[str, int] = Field(default_factory=dict)
    categorical_cols: tuple[str, ...] = ("cluster",)


class TreesV3Config(BaseModel):
    """Whole ``train_d1`` block of configs/train_d1.yaml."""

    seed: int = 7
    #: Never features (from the served F3 parquet); superset of META_EXCLUDED_V2.
    feature_meta_excluded: tuple[str, ...] = ()
    feature_categorical_extra: tuple[str, ...] = ("cluster",)
    include_na_flags: bool = True              # *_na missingness as features
    rank_group_by: str = "day"                 # pairwise group axis
    recompute_weights: bool = True             # au/cls_w on the gated train
    gap_winsor: float | None = 0.10            # MED-4 gap_d0 winsor (None/0 = off)
    walk_forward: WfCvV2Config = Field(default_factory=WfCvV2Config)
    xgb_ranker: XgbRankerV3Config = Field(default_factory=XgbRankerV3Config)
    lgbm: LgbmV3Config = Field(default_factory=LgbmV3Config)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    threshold: ThresholdV2Config = Field(default_factory=ThresholdV2Config)
    baselines: BaselinesV2Config = Field(default_factory=BaselinesV2Config)


# ---------------------------------------------------------------------------
# F3 feature contract (config/manifest-driven; never hardcoded block counts)
# ---------------------------------------------------------------------------


def feature_columns_v3(
    dataset: pd.DataFrame | None = None,
    *,
    extra: Sequence[str] = (),
    categorical: Sequence[str] = ("cluster",),
    meta_excluded: Sequence[str] = (),
    include_na_flags: bool = True,
) -> list[str]:
    """The exact F3 feature list for a D1 model.

    Resolution order (deterministic):
    1. G-block base -- the F2/v1b 53-column contract when the frame carries G4
       columns, else the v1 45-column contract;
    2. ``extra`` block model columns (from the F3 manifest ``model_columns``);
    3. the categorical columns (``cluster`` ...);
    4. any ``*_na`` missingness flag columns present in the frame (when
       ``include_na_flags``).

    Columns in ``meta_excluded`` or :data:`META_EXCLUDED_V2` (labels/outcome/
    meta/cost) are rejected -- a feature list may never contain them (M4).
    When ``dataset`` is given every feature must exist in its columns.
    """
    meta = set(META_EXCLUDED_V2) | set(str(c) for c in meta_excluded)
    v2b = dataset is not None and (
        "intraday_na" in dataset.columns
        or any(c in dataset.columns for c in G4_COLUMNS))
    base = (
        [*FEATURE_V2B_NAMES, "cluster", *FLAG_COLUMNS_V2B]
        if v2b else [*FEATURE_V2_NAMES, "cluster", *FLAG_COLUMNS_V2])
    cols: list[str] = []
    seen: set[str] = set()

    def _add(c: str) -> None:
        if c in seen or c in meta:
            return
        seen.add(c)
        cols.append(c)

    for c in base:
        _add(str(c))
    for c in extra:
        _add(str(c))
    for c in categorical:
        _add(str(c))
    if dataset is not None and include_na_flags:
        for c in dataset.columns:
            if str(c).endswith("_na"):
                _add(str(c))
    if dataset is not None:
        missing = [c for c in cols if c not in dataset.columns]
        if missing:
            raise ValueError(f"F3 dataset missing feature columns: {missing}")
    leak = [c for c in cols if c in meta]
    if leak:
        raise ValueError(
            f"feature set must not include label/meta columns: {leak}")
    return cols


# ---------------------------------------------------------------------------
# Within-day groups (rank:pairwise axis -- the judge's ranking key)
# ---------------------------------------------------------------------------


def rank_groups_v3(dataset: pd.DataFrame, by: str = "day") -> np.ndarray:
    """Int64 decision-group id per row (the ``group`` axis for ``rank:pairwise``).

    ``by == 'day'``: one group per normalized decision day -- the same key the
    judge uses to rank candidates within a day. Deterministic (sorted
    factorise); the caller derives group sizes with :func:`_group_sizes`.
    """
    if by != "day":
        raise ValueError(f"rank_group_by must be 'day', got {by!r}")
    if "day" not in dataset.columns:
        raise ValueError("rank_groups_v3 needs a 'day' column")
    day = pd.to_datetime(dataset["day"], errors="coerce").dt.normalize()
    if day.isna().any():
        raise ValueError("rank_groups_v3: unparseable decision day")
    codes, _ = pd.factorize(day, sort=True)
    return codes.astype(np.int64)


def _group_sizes(groups: np.ndarray) -> np.ndarray:
    """Per-group row counts (XGBoost ``group`` / ``eval_group`` array)."""
    return np.bincount(groups).astype(np.int64)


# ---------------------------------------------------------------------------
# Categorical / numeric frame helpers
# ---------------------------------------------------------------------------


def _categorical_spec(dataset: pd.DataFrame,
                      cols: Sequence[str]) -> dict[str, list[str]]:
    """Sorted unique non-null string categories for the categorical columns."""
    out: dict[str, list[str]] = {}
    for c in cols:
        if c not in dataset.columns:
            continue
        out[c] = sorted({str(v) for v in dataset[c].astype(str).unique()
                         if not pd.isna(v)})
    return out


def _cat_frame(pp: dict[str, Any], frame: pd.DataFrame,
               feats: Sequence[str]) -> pd.DataFrame:
    """Coerce a feature frame for tree models.

    Categorical columns become pandas ``category`` with the *fitted* category
    set (unknown values -> categorical NaN); numeric columns keep NaN and are
    coerced to float64 (XGBoost/LightGBM handle missing natively).
    """
    x = frame[list(feats)].copy()
    for c, cats in pp["categories"].items():
        x[c] = pd.Categorical(x[c].astype("object"), categories=cats)
    for c in x.columns:
        if c not in set(pp["categorical_cols"]):
            x[c] = pd.to_numeric(x[c], errors="coerce").astype("float64")
    return x


def _sigmoid(m: Sequence[float]) -> np.ndarray:
    m = np.asarray(m, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(m, -600.0, 600.0)))


def _booster_sha(model: Any) -> str:
    raw = model.get_booster().save_raw(raw_format="json")
    return hashlib.sha256(raw).hexdigest()


def _early_split(dataset: pd.DataFrame, eval_frac: float,
                 ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Inner early-stopping split: last ``eval_frac`` train *days* form the
    eval set (never val/test). Returns (fit_mask, eval_mask, info)."""
    days = pd.to_datetime(dataset["day"], errors="coerce").dt.normalize().to_numpy(
        dtype="datetime64[ns]")
    seg = dataset["segment"].astype(str).to_numpy()
    train_days = np.unique(days[seg == "train"])
    if not train_days.any():
        raise ValueError("no train segment rows for the early-stopping split")
    n_eval_days = max(1, int(round(len(train_days) * float(eval_frac))))
    eval_cut = train_days[-n_eval_days]
    fit_mask = (seg == "train") & (days < eval_cut)
    eval_mask = (seg == "train") & (days >= eval_cut)
    info = {
        "eval_tail_days": int(n_eval_days),
        "eval_cut_day": str(pd.Timestamp(eval_cut).date()),
        "n_fit_rows": int(fit_mask.sum()),
        "n_eval_rows": int(eval_mask.sum()),
    }
    return fit_mask, eval_mask, info


# ---------------------------------------------------------------------------
# XGBoost within-day ranker
# ---------------------------------------------------------------------------


def _ranker_params(cfg: XgbRankerV3Config, seed: int, feature_names: Sequence[str],
                   early_stopping_rounds: int | None = None) -> dict[str, Any]:
    params: dict[str, Any] = dict(
        n_estimators=int(cfg.n_estimators),
        learning_rate=float(cfg.learning_rate),
        max_depth=int(cfg.max_depth),
        subsample=float(cfg.subsample),
        colsample_bytree=float(cfg.colsample_bytree),
        min_child_weight=float(cfg.min_child_weight),
        reg_lambda=float(cfg.reg_lambda),
        gamma=float(cfg.gamma),
        objective="rank:pairwise",
        eval_metric=str(cfg.eval_metric),
        device=str(cfg.device),
        tree_method="hist",
        enable_categorical=True,
        deterministic_histogram=bool(cfg.deterministic_histogram),
        random_state=int(seed),
        verbosity=0,
    )
    if cfg.monotone_columns:
        # LTR (_create_ltr_dmatrix) drops feature names, so monotone must be a
        # positional string "(1,0,-1,...)" aligned to ``feature_names`` order.
        mono = [int(cfg.monotone_columns.get(str(f), 0)) for f in feature_names]
        params["monotone_constraints"] = "(" + ",".join(map(str, mono)) + ")"
    if early_stopping_rounds is not None:
        params["early_stopping_rounds"] = int(early_stopping_rounds)
    return params


def fit_xgb_ranker_v3(
    dataset_train: pd.DataFrame,
    feature_columns: Sequence[str],
    cfg: XgbRankerV3Config,
    seed: int,
    *,
    early_stopping: bool | None = None,
    categories: dict[str, list[str]] | None = None,
    group_by: str = "day",
) -> tuple[Any, dict[str, Any]]:
    """Fit the XGBoost pairwise within-day ranker (train rows only).

    Fail-fast: ``device='cuda'`` without a working CUDA build raises
    ``RuntimeError`` -- no silent CPU fallback (RULES 6). When early stopping
    is on, the last ``early_stopping_eval_frac`` train days form the internal
    eval set (never val/test) with its own ``eval_group``. Predictions are raw
    margins. Empirical determinism (double-fit ``save_raw('json')`` SHA256) is
    recorded on the CUDA early-stopping path exactly like ``fit_gbdt``.
    """
    import xgboost as xgb

    if cfg.device.startswith("cuda") and not cuda_available_xgb():
        raise RuntimeError(
            "XGBoost ranker device='cuda' requested but CUDA is not available "
            "(xgboost build lacks CUDA or no usable GPU); refusing a silent "
            "CPU fallback (RULES section 6)")
    feats = list(feature_columns)
    missing = [c for c in feats if c not in dataset_train.columns]
    if missing:
        raise ValueError(f"missing feature columns in train set: {missing}")
    if "y" not in dataset_train.columns:
        raise ValueError("dataset_train missing 'y'")
    seg = dataset_train["segment"].astype(str).to_numpy()
    if not (seg == "train").any():
        raise ValueError("dataset_train has no 'train' segment rows")

    cats: dict[str, list[str]] = (
        {c: list(categories.get(c, [])) for c in cfg.categorical_cols}
        if categories else _categorical_spec(dataset_train,
                                             cfg.categorical_cols))
    pp: dict[str, Any] = {
        "kind": "xgb_ranker", "score_kind": "margin",
        "categorical_cols": list(cfg.categorical_cols), "categories": cats,
        "group_by": group_by,
    }
    info: dict[str, Any] = {"early_stopping": False, "device": str(cfg.device),
                            "preprocessor": pp, "group_by": group_by}
    es = cfg.early_stopping if early_stopping is None else bool(early_stopping)
    info["early_stopping"] = bool(es)
    if es:
        fit_mask, eval_mask, esinfo = _early_split(dataset_train,
                                                   cfg.early_stopping_eval_frac)
        info.update(esinfo)
    else:
        fit_mask = seg == "train"
        eval_mask = np.zeros(len(dataset_train), dtype=bool)
        info.update({"n_fit_rows": int(fit_mask.sum()),
                     "n_eval_rows": 0, "eval_tail_days": 0})

    # XGBoost pairwise requires rows of one group to be *contiguous*; sort the
    # fit/eval chunks by decision day (stable) so ``group`` sizes are valid
    # regardless of the frame's physical order.
    fit_chunk = dataset_train.loc[fit_mask].sort_values(
        "day", kind="stable").reset_index(drop=True)
    if int(fit_chunk.shape[0]) < 2:
        raise ValueError("train fit sample too small for XGBRanker")
    y = pd.to_numeric(fit_chunk["y"], errors="coerce").to_numpy(dtype=np.int64)
    if int(y.sum()) < 1:
        raise ValueError("train fit sample has no positives")
    w = sample_weight_v2(fit_chunk, np.full(len(fit_chunk), True))
    x_fit = _cat_frame(pp, fit_chunk, feats)
    g_fit = rank_groups_v3(fit_chunk, group_by)
    if not (np.bincount(g_fit) >= 2).any():
        raise ValueError("rank:pairwise needs a group with >= 2 rows in the "
                         "fit sample (within-day groups are empty/singletons)")
    # XGBoost LTR expects ONE weight per query group (not per row); aggregate
    # the per-row au/class weights to the day group by mean.
    w_group = np.array([float(np.mean(w[g_fit == gid]))
                        for gid in np.unique(g_fit)], dtype=np.float64)

    params = _ranker_params(cfg, seed, feats, early_stopping_rounds=int(
        cfg.early_stopping_rounds) if es else None)
    model = xgb.XGBRanker(**params)

    if es and eval_mask.any():
        ev = dataset_train.loc[eval_mask].sort_values(
            "day", kind="stable").reset_index(drop=True)
        g_ev = rank_groups_v3(ev, group_by)
        if not (np.bincount(g_ev) >= 2).any():
            raise ValueError("early-stopping eval set needs a group with >= 2 "
                             "rows")
        x_ev = _cat_frame(pp, ev, feats)
        y_ev = pd.to_numeric(ev["y"], errors="coerce").to_numpy(dtype=np.int64)
        model.fit(x_fit, y, group=_group_sizes(g_fit), sample_weight=w_group,
                  eval_set=[(x_ev, y_ev)],
                  eval_group=[_group_sizes(g_ev)], verbose=False)
        info["best_iteration"] = int(getattr(model, "best_iteration", -1))
        # --- empirical determinism on the CUDA early-stopping path -----------
        if cfg.device.startswith("cuda") and int(fit_mask.sum()) > 4:
            try:
                model2 = xgb.XGBRanker(**params)
                model2.fit(x_fit, y, group=_group_sizes(g_fit),
                           sample_weight=w_group, eval_set=[(x_ev, y_ev)],
                           eval_group=[_group_sizes(g_ev)], verbose=False)
                s1, s2 = _booster_sha(model), _booster_sha(model2)
                info["determinism"] = {"verified": bool(s1 == s2),
                                       "sha256": [s1, s2]}
            except Exception as exc:  # diagnostic only; never fatal
                info["determinism"] = {"verified": False,
                                       "error": str(exc)[:200]}
    else:
        model.fit(x_fit, y, group=_group_sizes(g_fit), sample_weight=w_group,
                  verbose=False)
        info["best_iteration"] = None
    info["n_estimators_fit"] = int(model.n_estimators)
    info["n_groups_fit"] = int(len(np.unique(g_fit)))
    return model, info


def predict_xgb_ranker_v3(
    model: Any,
    dataset: pd.DataFrame,
    feature_columns: Sequence[str],
    pp: dict[str, Any],
) -> np.ndarray:
    """Raw margin per row for the within-day ranker (aligned to ``dataset``)."""
    x = _cat_frame(pp, dataset, list(feature_columns))
    p = np.asarray(model.predict(x), dtype=float)
    if len(p) != len(dataset):
        raise ValueError("ranker prediction row-count mismatch")
    return p


# ---------------------------------------------------------------------------
# LightGBM binary (standard + optional focal)
# ---------------------------------------------------------------------------


def _focal_objective(alpha: float, gamma: float):
    """Focal-loss gradient/Hessian on logits (canonical LightGBM formulation).

    ``preds`` are interpreted as logits; the custom objective is passed via
    ``params['objective']`` (LightGBM 4.x ``lgb.train`` contract). Determinism
    verified empirically (``deterministic=True, force_col_wise=True``).
    """
    alpha = float(alpha)
    gamma = float(gamma)

    def _obj(preds: np.ndarray, dtrain: Any):
        labels = dtrain.get_label().astype(int)
        p = 1.0 / (1.0 + np.exp(-np.asarray(preds, dtype=float)))
        one = np.ones_like(labels, dtype=float)
        pt = np.where(labels == 1, p, one - p)
        a_t = np.where(labels == 1, alpha, one - alpha)
        grad = (p - labels.astype(float)) * a_t * (1.0 - pt) ** gamma
        c = gamma * pt * np.log(pt + 1e-12)
        hess = ((c * (1.0 - pt) - 1.0) ** 2) * ((1.0 - pt) ** gamma) * a_t
        return grad, hess

    return _obj


class _FocalLgbmModel:
    """Thin booster wrapper: ``predict_proba`` = sigmoid of the raw margin."""

    def __init__(self, booster: Any) -> None:
        self._booster = booster

    def get_booster(self) -> Any:
        return self._booster

    def predict_margin(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self._booster.predict(X), dtype=float)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return _sigmoid(self.predict_margin(X))


def _lgbm_monotone_list(feats: Sequence[str], mono: dict[str, int],
                        cats: dict[str, list[str]]) -> list[int]:
    """Monotone constraint vector aligned to feature order (0 on categorical)."""
    spec = {str(k): int(v) for k, v in mono.items()}
    n_cat = set(cats)
    out: list[int] = []
    for c in feats:
        v = spec.get(str(c), 0)
        if c in n_cat and v != 0:
            raise ValueError(
                f"LGBM monotone constraint {v} on categorical feature {c!r} "
                "is not supported; use 0")
        out.append(v)
    return out


def fit_lgbm_v3(
    dataset_train: pd.DataFrame,
    feature_columns: Sequence[str],
    cfg: LgbmV3Config,
    seed: int,
    *,
    early_stopping: bool | None = None,
    categories: dict[str, list[str]] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Fit LightGBM ``binary`` on train rows (standard or focal objective).

    Standard path uses ``LGBMClassifier`` (deterministic, ``eval_X``/``eval_y``
    inner early stopping); the focal path uses ``lgb.train`` with the custom
    objective -- predictions are margins and early stopping is disabled
    (documented limitation). ``p_raw`` therefore equals the model's native
    score (probability for standard, margin for focal/ranker); the calibrator
    maps it into ``[0, 1]`` for the T0 ``p_calibrated`` contract.
    """
    import lightgbm as lgb

    feats = list(feature_columns)
    missing = [c for c in feats if c not in dataset_train.columns]
    if missing:
        raise ValueError(f"missing feature columns in train set: {missing}")
    if "y" not in dataset_train.columns:
        raise ValueError("dataset_train missing 'y'")
    seg = dataset_train["segment"].astype(str).to_numpy()
    if not (seg == "train").any():
        raise ValueError("dataset_train has no 'train' segment rows")

    cats: dict[str, list[str]] = (
        {c: list(categories.get(c, [])) for c in cfg.categorical_cols}
        if categories else _categorical_spec(dataset_train,
                                             cfg.categorical_cols))
    focal = cfg.focal_gamma is not None and cfg.focal_alpha is not None
    pp: dict[str, Any] = {
        "kind": "lgbm", "score_kind": "margin" if focal else "prob",
        "categorical_cols": list(cfg.categorical_cols), "categories": cats,
        "focal": focal,
    }
    es = cfg.early_stopping if early_stopping is None else bool(early_stopping)
    if focal:
        es = False                  # documented: no ES on the focal path
    info: dict[str, Any] = {"early_stopping": bool(es), "focal": focal,
                            "preprocessor": pp,
                            "monotone_columns": dict(cfg.monotone_columns)}
    if es:
        fit_mask, eval_mask, esinfo = _early_split(dataset_train,
                                                   cfg.early_stopping_eval_frac)
        info.update(esinfo)
    else:
        fit_mask = seg == "train"
        eval_mask = np.zeros(len(dataset_train), dtype=bool)
        info.update({"eval_tail_days": 0, "n_fit_rows": int(fit_mask.sum()),
                     "n_eval_rows": 0})

    X = _cat_frame(pp, dataset_train, feats)
    y = pd.to_numeric(dataset_train["y"], errors="coerce").to_numpy(dtype=np.int64)
    w = sample_weight_v2(dataset_train, fit_mask)
    if int(y[fit_mask].sum()) < 1:
        raise ValueError("train fit sample has no positives")
    if int(fit_mask.sum()) < 2:
        raise ValueError("train fit sample too small for LightGBM")

    n_pos = int((y[fit_mask] == 1).sum())
    n_neg = int(fit_mask.sum()) - n_pos
    spo = cfg.scale_pos_weight if cfg.scale_pos_weight is not None \
        else (n_neg / max(1, n_pos))
    info["scale_pos_weight"] = float(spo)

    mono_list = _lgbm_monotone_list(feats, cfg.monotone_columns, cats)
    X_fit = X.loc[fit_mask]
    X_ev = X.loc[eval_mask] if eval_mask.any() else None
    y_fit = y[fit_mask]
    y_ev = y[eval_mask] if eval_mask.any() else None
    w_fit = w[fit_mask]

    if focal:
        params: dict[str, Any] = dict(
            objective=_focal_objective(float(cfg.focal_alpha),
                                       float(cfg.focal_gamma)),
            learning_rate=float(cfg.learning_rate),
            num_leaves=int(cfg.num_leaves),
            min_data_in_leaf=int(cfg.min_data_in_leaf),
            feature_fraction=float(cfg.feature_fraction),
            bagging_fraction=float(cfg.bagging_fraction),
            bagging_freq=int(cfg.bagging_freq),
            seed=int(seed),
            num_threads=int(cfg.num_threads),
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
            monotone_constraints=mono_list,
        )
        dtr = lgb.Dataset(X_fit, label=y_fit, weight=w_fit)
        booster = lgb.train(params, dtr, num_boost_round=int(cfg.n_estimators))
        model: Any = _FocalLgbmModel(booster)
        info["best_iteration"] = None
        info["n_estimators_fit"] = int(booster.num_trees())
    else:
        model = lgb.LGBMClassifier(
            n_estimators=int(cfg.n_estimators),
            learning_rate=float(cfg.learning_rate),
            num_leaves=int(cfg.num_leaves),
            min_data_in_leaf=int(cfg.min_data_in_leaf),
            feature_fraction=float(cfg.feature_fraction),
            bagging_fraction=float(cfg.bagging_fraction),
            bagging_freq=int(cfg.bagging_freq),
            scale_pos_weight=float(spo),
            num_threads=int(cfg.num_threads),
            random_state=int(seed),
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
            monotone_constraints=mono_list,
        )
        if es and X_ev is not None and len(X_ev) >= 1:
            model.fit(
                X_fit, y_fit, sample_weight=w_fit,
                eval_X=X_ev, eval_y=y_ev,
                callbacks=[lgb.early_stopping(
                    int(cfg.early_stopping_rounds), first_metric_only=True,
                    verbose=False)],
                categorical_feature=list(cats),
            )
            info["best_iteration"] = int(getattr(model, "best_iteration_", -1))
        else:
            model.fit(X_fit, y_fit, sample_weight=w_fit,
                      categorical_feature=list(cats))
            info["best_iteration"] = None
        info["n_estimators_fit"] = int(model.n_estimators)
    return model, info


def predict_lgbm_v3(model: Any, dataset: pd.DataFrame,
                    feature_columns: Sequence[str],
                    pp: dict[str, Any]) -> np.ndarray:
    """Native per-row score (probability for standard LGBM, margin for focal)."""
    x = _cat_frame(pp, dataset, list(feature_columns))
    proba = np.asarray(model.predict_proba(x), dtype=float)
    if proba.ndim == 2 and proba.shape[1] >= 2:
        p = proba[:, 1]
    else:
        p = proba.ravel()              # focal wrapper: sigmoid margin, 1-D
    if len(p) != len(dataset):
        raise ValueError("lgbm prediction row-count mismatch")
    return p


def _calibration_input(raw: Sequence[float], score_kind: str) -> np.ndarray:
    """Map a native score to a ``[0, 1]``-ish input for the recalibrator."""
    r = np.asarray(raw, dtype=float)
    if score_kind == "margin":
        return _sigmoid(r)
    return np.clip(r, 1e-12, 1.0 - 1e-12)


# ---------------------------------------------------------------------------
# Unified scoring / WFCV
# ---------------------------------------------------------------------------


def predict_score_v3(
    model: Any, pp: dict[str, Any], dataset: pd.DataFrame,
    feature_columns: Sequence[str],
) -> np.ndarray:
    """Native per-row score (margin for ranker/focal, proba for standard LGBM)."""
    kind = pp.get("kind")
    if kind == "xgb_ranker":
        return predict_xgb_ranker_v3(model, dataset, feature_columns, pp)
    if kind == "lgbm":
        return predict_lgbm_v3(model, dataset, feature_columns, pp)
    raise ValueError(f"unknown D1 preprocessor kind {kind!r}")


def _fit_predict_fold_d1(
    fold_tr: pd.DataFrame,
    fold_ev: pd.DataFrame,
    feats: list[str],
    model_kind: str,
    cfg: TreesV3Config,
    cats: dict[str, list[str]],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit one WFCV fold model, score the eval block, return (scores, info)."""
    if model_kind == "xgb_ranker":
        model, info = fit_xgb_ranker_v3(
            fold_tr, feats, cfg.xgb_ranker, cfg.seed,
            early_stopping=False, categories=cats, group_by=cfg.rank_group_by)
        return predict_xgb_ranker_v3(model, fold_ev, feats, info["preprocessor"]), \
            {"kind": model_kind}
    if model_kind == "lgbm":
        model, info = fit_lgbm_v3(
            fold_tr, feats, cfg.lgbm, cfg.seed,
            early_stopping=False, categories=cats)
        return predict_lgbm_v3(model, fold_ev, feats, info["preprocessor"]), \
            {"kind": model_kind}
    raise ValueError(f"unknown model_kind {model_kind!r}")


def wfcv_d1(
    dataset: pd.DataFrame,
    cfg: TreesV3Config,
    model_kind: str,
    feature_columns: Sequence[str],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """OOF native scores per train row + WFCV fold results (purge/embargo).

    Uses the same purged expanding walk-forward geometry as E1
    (``wf_cv_folds_v2``); fold models are fitted on each fold's purged train
    with ``early_stopping=False`` and evaluated on the embargoed eval block.
    Returns ``(oof, folds)`` aligned to the train-segment rows; AUC-PR is
    computed on the native scores per used fold.
    """
    if model_kind not in MODEL_KINDS_D1:
        raise ValueError(f"unknown model_kind {model_kind!r}")
    feats = list(feature_columns)
    seg = dataset["segment"].astype(str).to_numpy()
    tr_rows = np.flatnonzero(seg == "train")
    if len(tr_rows) == 0:
        raise ValueError("train segment empty; cannot run WFCV")
    oof = np.full(len(tr_rows), np.nan, dtype=np.float64)
    cats = {
        c: _categorical_spec(dataset, [c]).get(c, [])
        for c in (cfg.xgb_ranker.categorical_cols
                  + cfg.lgbm.categorical_cols)}
    cats = {c: v for c, v in cats.items() if v}

    tr_glob = dataset.reset_index(drop=True)
    pos_map = {int(v): i for i, v in enumerate(tr_rows)}
    folds_result: list[dict[str, Any]] = []
    for train_mask, eval_mask, finfo in wf_cv_folds_v2(dataset, cfg.walk_forward):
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
        y_ev = pd.to_numeric(fold_ev["y"], errors="coerce").to_numpy(dtype=np.int64)
        p, _ = _fit_predict_fold_d1(fold_tr, fold_ev, feats, model_kind, cfg,
                                    cats)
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
# Top-level trainer (mirrors ``gbdt_v2.train_gbdt``; different model backends)
# ---------------------------------------------------------------------------


@dataclass
class FitResultV3:
    """Everything a D1 training run produced, serialisable (prediction contract
    identical to E1's ``FitResultV2``)."""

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
    #: T0 contract ``(contract_id, day, segment, p_calibrated, p_raw, y,
    #: r_multiple, c_R, cluster)`` over every (joined) dataset row.
    predictions: pd.DataFrame | None = None


def train_d1(
    dataset: pd.DataFrame,
    cfg: TreesV3Config,
    model_kind: str,
    *,
    sec2asset: dict[str, str],
    families: dict[str, tuple[float, float]],
    cost_model: Any,
    daily_turnover: float = DEFAULT_DAILY_TURNOVER_RUB,
    go_ratios: dict[str, float] | None = None,
    feature_columns: Sequence[str] | None = None,
    n_candidates_per_month_est: float | None = None,
) -> FitResultV3:
    """Train + calibrate + threshold one D1 model on train/val (never test).

    Test rows are scored once for the single power-check only; they never
    influence fitting, calibration, weights or the threshold. ``dataset`` must
    already carry the labels join (``t1_ts``/``t1_day``/``entry``/``sl``/
    ``r_multiple``) and the F3 feature columns. ``feature_columns`` overrides
    the config/manifest-derived list (used by the CLI to pass the F3
    ``model_columns``).
    """
    import time

    if model_kind not in MODEL_KINDS_D1:
        raise ValueError(f"model_kind must be one of {MODEL_KINDS_D1}, "
                         f"got {model_kind!r}")
    t0 = time.perf_counter()

    feats = feature_columns_v3(dataset, extra=feature_columns or (),
                               categorical=cfg.feature_categorical_extra,
                               meta_excluded=cfg.feature_meta_excluded,
                               include_na_flags=cfg.include_na_flags)
    dataset = dataset.reset_index(drop=True)
    # M4: the fitted features must never include target/meta/cost columns.
    leak = [c for c in META_EXCLUDED_V2 if c in feats]
    if leak:
        raise ValueError(f"M4: feature input leaks label/meta columns: {leak}")

    dataset, cost_stats = attach_costs_v2(
        dataset, sec2asset, families, cost_model, daily_turnover, go_ratios)

    seg = dataset["segment"].astype(str).to_numpy()
    tr_mask = seg == "train"
    va_mask = seg == "val"
    te_mask = seg == "test"
    if not tr_mask.any() or not va_mask.any():
        raise ValueError("train_d1 needs non-empty train and val segments")

    dataset, gap_stats = winsorize_gap_d0(dataset, cfg.gap_winsor)
    if gap_stats["n_clipped"]:
        logging.getLogger("trees_v3").warning(
            "MED-4 gap_d0 winsor: clipped %d rows to [-%s, %s]", 
            gap_stats["n_clipped"], gap_stats["limit"], gap_stats["limit"])
    dataset, feats, dropped_m3 = _drop_all_bad(
        dataset, list(feats), tr_mask,
        warning=lambda m: logging.getLogger("trees_v3").warning("%s", m))
    m3_info = {"n_dropped": len(dropped_m3), "dropped": dropped_m3}

    # --- honest EV inputs: E[r|1]/E[r|0] from labels, train+val ------------
    yy_all = pd.to_numeric(dataset["y"], errors="coerce").to_numpy(dtype=np.int64)
    use_cr = tr_mask | va_mask
    if "r_multiple" not in dataset.columns:
        raise ValueError("dataset missing 'r_multiple' for EV")
    cr_stats = conditional_returns(
        pd.to_numeric(dataset.loc[use_cr, "r_multiple"], errors="coerce").to_numpy(
            dtype=float),
        yy_all[use_cr])

    # --- weights (MED-3): recompute on the gated train, substitute ----------
    wr = recompute_sample_weights(dataset, tr_mask)
    weights_info = {k: v for k, v in wr.items() if k not in ("au", "cw")}
    dataset = dataset.copy()
    dataset.loc[tr_mask, "au"] = wr["au"][tr_mask]
    dataset.loc[tr_mask, "cls_w"] = wr["cw"][tr_mask]
    train = dataset.loc[tr_mask].reset_index(drop=True)
    val = dataset.loc[va_mask].reset_index(drop=True)

    # --- fit final model on full train (inner ES; never val/test) -----------
    cats = {
        c: _categorical_spec(dataset, [c]).get(c, [])
        for c in (cfg.xgb_ranker.categorical_cols + cfg.lgbm.categorical_cols)}
    cats = {c: v for c, v in cats.items() if v}
    if model_kind == "xgb_ranker":
        model, fit_info = fit_xgb_ranker_v3(
            train, feats, cfg.xgb_ranker, cfg.seed,
            early_stopping=True, categories=cats, group_by=cfg.rank_group_by)
        pp = fit_info["preprocessor"]
    else:
        model, fit_info = fit_lgbm_v3(
            train, feats, cfg.lgbm, cfg.seed,
            early_stopping=True, categories=cats)
        pp = fit_info["preprocessor"]
    oof, folds = wfcv_d1(dataset, cfg, model_kind, feats)

    n_used_folds = int(sum(1 for f in folds if f.get("used")))
    if cfg.walk_forward.require_used_folds and \
            n_used_folds < int(cfg.walk_forward.require_used_folds):
        raise ValueError(
            f"WFCV used_folds={n_used_folds} < required "
            f"{cfg.walk_forward.require_used_folds}")

    # --- calibrate on OOF train ---------------------------------------------
    oof_y = pd.to_numeric(train["y"], errors="coerce").to_numpy(dtype=np.int64)
    finite = np.isfinite(oof)
    if int(finite.sum()) < 2:
        raise ValueError("too few finite OOF predictions to calibrate")
    oof_cal = _calibration_input(oof[finite], pp["score_kind"])
    cal, cal_info = fit_calibration(oof_cal, oof_y[finite], cfg.calibration)
    cal_info["oof_coverage"] = float(finite.mean())
    cal_info["n_oof"] = int(finite.sum())
    cal_info["fit_info"] = fit_info.get(
        "determinism") or fit_info.get("best_iteration")
    cal_info["preprocessing"] = {"gap_d0_winsor": gap_stats, "m3_drop": m3_info}
    cal_info["score_kind"] = pp["score_kind"]

    # --- apply to train/val/test ---------------------------------------------
    all_scores = predict_score_v3(model, pp, dataset, feats)
    cal_probs = np.asarray(
        cal.predict(_calibration_input(all_scores, pp["score_kind"])),
        dtype=float)
    segment_metrics = segment_calibration(dataset, cal_probs)
    pred_frame = prediction_frame(dataset, all_scores, cal_probs)

    val_y = yy_all[va_mask]
    val_cal = cal_probs[va_mask]
    val_c_r = pd.to_numeric(val["c_R"], errors="coerce").to_numpy(dtype=float)
    val_cost_ok = val["cost_ok"].to_numpy(dtype=bool)

    thr = select_threshold_v2(
        val_cal, val_y, cfg.threshold,
        val_days=val["day"].to_numpy(), val_contracts=val["contract_id"].to_numpy(),
        c_r_all=val_c_r, cost_ok_all=val_cost_ok,
        e1=cr_stats["E_r_given_y1"], e0=cr_stats["E_r_given_y0"])

    # --- val metrics at the chosen threshold ---------------------------------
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

    # --- test power-check (single run, not for selection) --------------------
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
            n_te_months = max(1.0, float(len(np.unique(te_days))) / 30.44)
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

    # --- WFCV summary ---------------------------------------------------------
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
    return FitResultV3(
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


# ---------------------------------------------------------------------------
# Synthetic F3-shape fixture (tests / CPU smoke ONLY, never production)
# ---------------------------------------------------------------------------


def synthetic_f3_frame(
    *,
    seed: int = 3,
    n_train_days: int = 91,
    n_val_days: int = 30,
    n_test_days: int = 30,
    n_families: int = 4,
    pos_rate: float = 0.22,
    extra_features: Sequence[str] = F3_EXTRA_EXAMPLE,
) -> pd.DataFrame:
    """Deterministic synthetic F3-shape frame for tests and the CPU smoke.

    Mirrors the F3 served contract: identity + labels + split masks + G-block
    (v1b 53 columns) + the C/M/X/R/E model columns (``extra_features``).
    ``carry_rank`` is made informative -- ``P(y=1)`` increases with it (the
    monotone direction used by the monotone-constraint test) and it varies
    *within* a day across families, so the pairwise within-day ranking has a
    real signal. **Never used in production training** (RULES 7 / 9).
    """
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2020-01-06",
                          periods=n_train_days + n_val_days + n_test_days)
    seg_map: dict[int, str] = {}
    for i in range(len(days)):
        if i < n_train_days:
            seg_map[i] = "train"
        elif i < n_train_days + n_val_days:
            seg_map[i] = "val"
        else:
            seg_map[i] = "test"

    rows: list[dict[str, Any]] = []
    for i, d in enumerate(days):
        seg = seg_map[i]
        t1 = days[min(i + 7, len(days) - 1)]
        for f in range(n_families):
            contract = f"C{f + 1}"
            cluster = f"c{f % 2}"
            # informative within-day feature (monotone direction: high -> win)
            carry_rank = f / max(1, n_families - 1) + rng.normal() * 0.02
            carry_rank = float(np.clip(carry_rank, 0.0, 1.0))
            p_win = pos_rate + 0.30 * carry_rank
            y = 1 if rng.random() < p_win else 0
            rm = 2.0 if y else -0.2
            entry = 100_000.0 + rng.normal() * 100.0
            rows.append({
                "contract_id": contract, "day": d, "segment": seg,
                "decision_ts": pd.Timestamp(d).tz_localize("UTC")
                + pd.Timedelta(hours=16, minutes=5),
                "t1_ts": pd.Timestamp(t1).tz_localize("UTC")
                + pd.Timedelta(hours=16, minutes=5),
                "t1_day": t1, "side": 1, "y": y, "r_multiple": rm,
                "barrier": 3.0, "is_timeout": 0 if y else 1,
                "is_gap_sl": 0, "entry": entry,
                "sl": entry - 1600.0, "tp": entry + 3200.0,
                "fill_price": entry, "atr_pct": 0.016, "k_sl": 1.5,
                "k_tp": 3.0, "h": 7,
                "au": 0.4 + rng.random() * 0.6, "cls_w": 1.0 + rng.random(),
                "cluster": cluster,
                "n_daily_closed": 120,
                "carry_rank": carry_rank,
            })
    df = pd.DataFrame(rows)
    # G-block (v1b 53): numeric + bool missingness flags
    for col in FEATURE_V2_NAMES:
        df[col] = rng.normal(size=len(df))
    for col in G4_COLUMNS:
        df[col] = rng.normal(size=len(df))
    for col in FLAG_COLUMNS_V2:
        df[col] = rng.random(len(df)) < 0.02
    df["intraday_na"] = rng.random(len(df)) < 0.01
    # F3 block extra features (carry_rank kept informative; the rest noise)
    for col in extra_features:
        if col == "carry_rank":
            continue                     # already set above, per row
        elif col == "carry_na":
            df[col] = False
        elif col == "micro_na":
            df[col] = False
        else:
            df[col] = rng.normal(size=len(df))
    return df.reset_index(drop=True)


__all__ = [
    # config
    "XgbRankerV3Config", "LgbmV3Config", "TreesV3Config",
    # F3 feature contract / groups
    "MODEL_KINDS_D1", "F3_EXTRA_EXAMPLE",
    "feature_columns_v3", "rank_groups_v3",
    # models
    "fit_xgb_ranker_v3", "predict_xgb_ranker_v3",
    "fit_lgbm_v3", "predict_lgbm_v3", "predict_score_v3",
    "wfcv_d1",
    # top-level
    "FitResultV3", "train_d1",
    # test/smoke fixture
    "synthetic_f3_frame",
    # re-export
    "PREDICTIONS_SCHEMA_V2",
]
