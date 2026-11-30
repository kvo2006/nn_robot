"""Baseline models for phase 2, step 8: logit + XGBoost-GPU.

Spec: ``docs/architecture/features.md`` sections 8--11, ``ADR-0012``,
``configs/features.yaml`` ``models:`` (the module defaults mirror the YAML so
the module stays dependency-free at import time; ``tests/test_models_baselines.py``
pins the two together). Pure, deterministic functions -- no I/O, no config-file
reads, no network, no tokens.

Dataset contract (features.md section 6): rows carry ``secid`` (str),
``t0``/``t1`` (UTC datetimes), ``y`` (int 0/1), ``side``, ``segment``
(``train``/``val``/``test``), ``au``, ``cls_w``, plus numeric features
(float64), missingness flags ``*_na`` (0/1) and categorical ``cluster``/``secid``.
Missing numeric values are allowed (XGBoost handles NaN natively; the logit
layer median-implores from train). ``sample_weight = au * cls_w`` on the train
segment only (features.md section 7).

Model families (spec section 8):

- ``logit`` -- ``StandardScaler`` (fit on train) + ``LogisticRegression`` with
  ``sample_weight``; categorical ``cluster`` one-hot; class imbalance handled by
  ``au * cls_w`` weights -- no ``class_weight`` knob.
- ``xgb`` -- ``XGBClassifier(device='cuda', tree_method='hist', ...)`` with
  ``enable_categorical`` (pandas ``category`` dtype for ``cluster``/``secid``).
  **Fail-fast**: requesting ``device='cuda'`` without a working CUDA build
  raises ``RuntimeError`` -- there is never a silent CPU fallback (RULES 6).

Pipeline: ``train_baseline`` fits a model on train, evaluates it with purged
walk-forward CV (OOF, ``split.walk_forward_folds``), calibrates on OOF-train
predictions (isotonic with Platt fallback), selects a decision threshold on
calibrated **validation** probabilities using the daily-channel candidate
density, and returns a :class:`FitResult`. Test is never touched (ADR-0012).

Probabilistic metrics only (spec 8.5): PR-AUC, ECE/Brier, hit@threshold,
precision/recall, recall@k. Profit factor / expectancy are computed later by the
step-7 engine on daily candidates, not here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from nn_robot.data.split import walk_forward_folds

# ---------------------------------------------------------------------------
# Config (mirrors configs/features.yaml ``models:``; pinned by a test)
# ---------------------------------------------------------------------------


class LogitConfig(BaseModel):
    """Logistic-regression baseline config (features.yaml ``models.logit``)."""

    enabled: bool = True
    C: float = 1.0
    max_iter: int = 2000
    categorical_cols: tuple[str, ...] = ("cluster",)


class XgbConfig(BaseModel):
    """XGBoost-GPU baseline config (features.yaml ``models.xgb``)."""

    enabled: bool = True
    device: str = "cuda"
    n_estimators: int = 600
    learning_rate: float = 0.05
    max_depth: int = 6
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    min_child_weight: float = 5.0
    reg_lambda: float = 1.0
    eval_metric: str = "aucpr"
    early_stopping: bool = False
    categorical_cols: tuple[str, ...] = ("cluster", "secid")


class CalibrationConfig(BaseModel):
    """Probability recalibration on OOF-train predictions (features.yaml)."""

    method: Literal["isotonic", "platt"] = "isotonic"
    min_pos_isotonic: int = 30


class ThresholdConfig(BaseModel):
    """Decision threshold on calibrated validation probabilities (spec 8.4)."""

    target_trades_per_month: tuple[int, int] = (6, 10)
    min_precision: float = 0.70
    #: Optional explicit override of the daily-channel candidate density
    #: (``daily_candidates_per_month`` est.). ``None`` -> estimate from val.
    n_candidates_per_month_est: float | None = None


class WfCvConfig(BaseModel):
    """Purged expanding walk-forward CV inside train (spec 7, 8.1)."""

    folds: int = 6
    step: str = "1M"
    min_train_fraction: float = 0.40
    embargo_trading_days: int = 5


class BaselinesConfig(BaseModel):
    """Whole ``models:`` block of configs/features.yaml."""

    seed: int = 7
    logit: LogitConfig = Field(default_factory=LogitConfig)
    xgb: XgbConfig = Field(default_factory=XgbConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    threshold: ThresholdConfig = Field(default_factory=ThresholdConfig)
    walk_forward: WfCvConfig = Field(default_factory=WfCvConfig)


# ---------------------------------------------------------------------------
# Probabilistic metrics (spec 8.5)
# ---------------------------------------------------------------------------

N_ECE_BINS = 10


def ece(y_true: Sequence[int] | np.ndarray, probs: Sequence[float] | np.ndarray,
        bins: int = N_ECE_BINS) -> float:
    """Expected calibration error over ``bins`` equiprobable prob bins.

    ``ECE = sum_b (n_b/N) | mean(p_b) - mean(y_b)|`` over the evenly spaced
    ``[0,1]`` bin grid ``np.linspace(0,1,bins+1)`` (right edges inclusive for
    ``p == 1``). Empty bins contribute zero mass.
    """
    if isinstance(bins, bool) or not isinstance(bins, int):
        raise TypeError(f"bins must be an int, got {bins!r}")
    if bins < 1:
        raise ValueError(f"bins must be >= 1, got {bins}")
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probs, dtype=float)
    if len(y) == 0:
        return 0.0
    if p.ndim != 1 or len(p) != len(y):
        raise ValueError("probs must be 1-D and match y length")
    if np.any(~np.isfinite(p)) or np.any(~np.isfinite(y)):
        raise ValueError("ece requires finite y and probs")
    if np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError(f"probs must be in [0, 1], got range [{p.min()}, {p.max()}]")
    if np.any((y != 0.0) & (y != 1.0)):
        raise ValueError("ece requires binary y in {0, 1}")
    bin_idx = np.minimum(np.floor(p * bins), bins - 1).astype(np.int64)
    total = 0.0
    n = len(y)
    for b in range(bins):
        sel = bin_idx == b
        nb = int(sel.sum())
        if nb == 0:
            continue
        total += (nb / n) * abs(float(p[sel].mean()) - float(y[sel].mean()))
    return float(total)


def brier(y_true: Sequence[int] | np.ndarray,
          probs: Sequence[float] | np.ndarray) -> float:
    """Brier score ``mean((p - y)^2)`` (lower is better)."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probs, dtype=float)
    if len(y) == 0:
        return float("nan")
    if p.ndim != 1 or len(p) != len(y):
        raise ValueError("probs must be 1-D and match y length")
    if np.any(~np.isfinite(p)) or np.any(~np.isfinite(y)):
        raise ValueError("brier requires finite y and probs")
    return float(np.mean((p - y) ** 2))


def pr_auc(y_true: Sequence[int] | np.ndarray,
           probs: Sequence[float] | np.ndarray) -> float:
    """Precision-recall AUC (sklearn ``average_precision_score``)."""
    from sklearn.metrics import average_precision_score

    y = np.asarray(y_true)
    p = np.asarray(probs, dtype=float)
    if len(y) == 0:
        return float("nan")
    if int((y == 1).sum()) == 0:
        return float("nan")
    if np.any(~np.isfinite(p)):
        raise ValueError("pr_auc requires finite probs")
    return float(average_precision_score(y, p))


def precision_at(y_true: Sequence[int] | np.ndarray,
                 probs: Sequence[float] | np.ndarray, threshold: float) -> float:
    """Precision (hit rate) of ``probs >= threshold``; 0.0 when nothing selected."""
    y = np.asarray(y_true)
    p = np.asarray(probs, dtype=float)
    sel = p >= threshold
    if not sel.any():
        return 0.0
    return float((y[sel] == 1).mean())


def recall_at(y_true: Sequence[int] | np.ndarray,
              probs: Sequence[float] | np.ndarray, threshold: float,
              n_pos: int | None = None) -> float:
    """Recall of ``probs >= threshold`` over all positives; 0.0 with no positives."""
    y = np.asarray(y_true)
    p = np.asarray(probs, dtype=float)
    n_pos = int((y == 1).sum()) if n_pos is None else int(n_pos)
    if n_pos == 0:
        return 0.0
    sel = p >= threshold
    return float((y[sel] == 1).sum()) / n_pos


def recall_at_k(y_true: Sequence[int] | np.ndarray,
                probs: Sequence[float] | np.ndarray, k: int) -> float:
    """Fraction of positives inside the top-``k`` by probability."""
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(f"k must be an int, got {k!r}")
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    y = np.asarray(y_true)
    p = np.asarray(probs, dtype=float)
    n_pos = int((y == 1).sum())
    if n_pos == 0 or k == 0:
        return 0.0
    top = np.argsort(-p, kind="stable")[:k]
    return float((y[top] == 1).sum()) / n_pos


def metrics_summary(y_true: Sequence[int] | np.ndarray,
                    probs: Sequence[float] | np.ndarray,
                    threshold: float | None = None,
                    n_pos: int | None = None) -> dict[str, Any]:
    """Probabilistic metrics table (spec 8.5).

    Always: ``n``, ``n_pos``, ``base_rate``, ``pr_auc``, ``brier``, ``ece``.
    With ``threshold``: ``hit_rate`` (== precision), ``precision``, ``recall``,
    ``n_selected``, ``n_hits``, ``recall_at_k`` (k = selected count).
    """
    y = np.asarray(y_true)
    p = np.asarray(probs, dtype=float)
    n = len(y)
    if n == 0:
        return {"n": 0, "n_pos": 0, "base_rate": 0.0,
                "pr_auc": float("nan"), "brier": float("nan"), "ece": 0.0}
    np_ = int((y == 1).sum()) if n_pos is None else int(n_pos)
    out: dict[str, Any] = {
        "n": n,
        "n_pos": np_,
        "base_rate": float(np_ / n),
        "pr_auc": pr_auc(y, p),
        "brier": brier(y, p),
        "ece": ece(y, p),
        "mean_prob": float(p.mean()),
        "mean_prob_pos": float(p[y == 1].mean()) if np_ else float("nan"),
    }
    if threshold is not None:
        sel = p >= threshold
        n_sel = int(sel.sum())
        n_hits = int((y[sel] == 1).sum())
        prec = (n_hits / n_sel) if n_sel else 0.0
        rec = (n_hits / np_) if np_ else 0.0
        out.update({
            "threshold": float(threshold),
            "n_selected": n_sel,
            "n_hits": n_hits,
            "hit_rate": prec,
            "precision": prec,
            "recall": rec,
            "recall_at_k": recall_at_k(y, p, n_sel),
        })
    return out


# ---------------------------------------------------------------------------
# Dataset schema helpers
# ---------------------------------------------------------------------------

# Columns that are never features (id / label / weight / segment bookkeeping).
# ``secid`` doubles as a categorical contract feature (features.md section 6) so
# it is NOT excluded here; the logit layer drops it via numeric-dtype selection.
META_COLUMNS = frozenset({"t0", "t1", "y", "side", "segment", "au", "cls_w"})
VALID_SEGMENTS = ("train", "val", "test")


def feature_columns(dataset: pd.DataFrame) -> list[str]:
    """Feature column names = dataset columns minus the non-feature columns."""
    missing = META_COLUMNS - set(dataset.columns)
    if missing:
        raise ValueError(f"dataset missing contract columns: {sorted(missing)}")
    return [c for c in dataset.columns if c not in META_COLUMNS]


def sample_weight(dataset: pd.DataFrame) -> np.ndarray:
    """``au * cls_w`` as float64 (features.md section 7); pure, no mutation."""
    au = np.asarray(dataset["au"], dtype=float)
    cw = np.asarray(dataset["cls_w"], dtype=float)
    if len(au) != len(dataset) or len(cw) != len(dataset):
        raise ValueError("au/cls_w must align with dataset rows")
    w = au * cw
    if np.any(~np.isfinite(w)):
        raise ValueError("sample weight must be finite (NaN au/cls_w?)")
    if np.any(w < 0.0):
        raise ValueError("sample weight must be non-negative")
    return w


def segment_mask(dataset: pd.DataFrame, segment: str) -> np.ndarray:
    """Boolean mask for a ``segment`` value, guarded against unknown labels."""
    if segment not in VALID_SEGMENTS:
        raise ValueError(f"segment must be one of {VALID_SEGMENTS}, got {segment!r}")
    vals = dataset.get("segment")
    if vals is None:
        raise ValueError("dataset has no 'segment' column")
    return np.asarray(vals == segment, dtype=bool)


def _trade_days(dataset: pd.DataFrame) -> pd.Series:
    """Trading-day calendar = unique normalized ``t0`` days (features.md 7)."""
    t0 = pd.DatetimeIndex(pd.to_datetime(dataset["t0"], utc=True))
    return pd.Series(t0.tz_localize(None).normalize())


# ---------------------------------------------------------------------------
# Preprocessing (pure). Logit: median-impute + StandardScaler + one-hot
# ``cluster``. XGBoost: categorical dtype + native NaN (no imputation).
# ---------------------------------------------------------------------------


def _median_map(frame: pd.DataFrame, numeric_cols: Sequence[str]) -> dict[str, float]:
    return {c: float(frame[c].median()) for c in numeric_cols}


def _onehot(cluster: pd.Series, categories: Sequence[str]) -> np.ndarray:
    """One-hot indicator matrix for ``cluster`` (unknown -> all-zero row)."""
    n = len(cluster)
    x = np.zeros((n, len(categories)), dtype=np.float64)
    for j, v in enumerate(categories):
        x[:, j] = (cluster.to_numpy() == v).astype(np.float64)
    return x


def fit_preprocess_logit(dataset_train: pd.DataFrame,
                         numeric_cols: Sequence[str] | None = None,
                         categorical_cols: Sequence[str] = ("cluster",)) -> dict[str, Any]:
    """Fit logit preprocessor on the train segment: median + scaler + onehot.

    Numeric columns are selected by numpy/pandas numeric dtype (so the string
    ``secid`` id column and any ``cluster`` category are excluded automatically
    when not listed in ``categorical_cols``). Returns a picklable artifact dict
    consumed by :func:`apply_preprocess_logit`.
    """
    from sklearn.preprocessing import StandardScaler

    cat_set = set(categorical_cols)
    if numeric_cols is not None:
        fcols = list(numeric_cols)
    else:
        fcols = [c for c in feature_columns(dataset_train)
                 if c not in cat_set
                 and pd.api.types.is_numeric_dtype(dataset_train[c])]
        fcols = [c for c in fcols if c in dataset_train.columns]
    missing = [c for c in fcols if c not in dataset_train.columns]
    if missing:
        raise ValueError(f"numeric feature columns missing in dataset: {missing}")
    med = _median_map(dataset_train, fcols)
    # A numeric column that is entirely NaN on train (e.g. vwap_dev_d0 when the
    # source feed reports value==0) carries no learnable signal and cannot be
    # median-imputed: drop it from the linear model instead of feeding NaN to
    # sklearn. The column stays in the dataset (XGBoost uses its *_na flag).
    dropped = [c for c in fcols if not np.isfinite(med[c])]
    if dropped:
        fcols = [c for c in fcols if c not in dropped]
        med = {c: med[c] for c in fcols}
    num = dataset_train[fcols].fillna(med).to_numpy(dtype=np.float64)
    if np.any(~np.isfinite(num)):
        bad = [c for c in fcols if not np.all(np.isfinite(
            dataset_train[c].fillna(med[c]).to_numpy(dtype=np.float64)))]
        raise ValueError(f"non-finite values remain after median imputation: {bad}")
    scaler = StandardScaler().fit(num)

    cats: dict[str, list[str]] = {}
    onehot_cols: list[str] = []
    for c in categorical_cols:
        if c not in dataset_train.columns:
            raise ValueError(f"categorical feature column missing: {c!r}")
        vals = sorted({v for v in dataset_train[c].astype(str).unique() if not pd.isna(v)})
        cats[c] = vals
        onehot_cols += [f"{c}__{v}" for v in vals]

    return {
        "kind": "logit",
        "numeric_cols": fcols,
        "median": med,
        "dropped_columns": dropped,
        "scaler": scaler,
        "categorical_cols": list(categorical_cols),
        "categories": cats,
        "onehot_cols": onehot_cols,
        "feature_names": list(fcols) + onehot_cols,
    }


def apply_preprocess_logit(pp: dict[str, Any], dataset: pd.DataFrame
                           ) -> tuple[np.ndarray, list[str]]:
    """Apply a logit preprocessor -> float64 ``(X, feature_names)``."""
    if pp.get("kind") != "logit":
        raise ValueError(f"expected a logit preprocessor, got {pp.get('kind')!r}")
    fcols = pp["numeric_cols"]
    num = dataset[fcols].fillna(pp["median"]).to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(num)):
        bad = [c for c in fcols if not np.all(np.isfinite(
            dataset[c].fillna(pp["median"][c]).to_numpy(dtype=np.float64)))]
        raise ValueError(f"non-finite values remain after median imputation: {bad}")
    num = pp["scaler"].transform(num)
    blocks = [num]
    for c in pp["categorical_cols"]:
        blocks.append(_onehot(dataset[c], pp["categories"][c]))
    x = np.hstack(blocks)
    if x.shape[0] != len(dataset):
        raise ValueError("preprocessed row count mismatch")
    return x, pp["feature_names"]


def fit_preprocess_xgb(dataset_train: pd.DataFrame,
                       categorical_cols: Sequence[str] = ("cluster", "secid")
                       ) -> dict[str, Any]:
    """Fit XGBoost preprocessor: fixed category sets + feature column order."""
    fcols = feature_columns(dataset_train)
    cats: dict[str, list[str]] = {}
    for c in categorical_cols:
        if c not in dataset_train.columns:
            raise ValueError(f"categorical feature column missing: {c!r}")
        vals = sorted({v for v in dataset_train[c].astype(str).unique() if not pd.isna(v)})
        cats[c] = vals
    return {
        "kind": "xgb",
        "categorical_cols": list(categorical_cols),
        "categories": cats,
        "feature_names": fcols,
    }


def apply_preprocess_xgb(pp: dict[str, Any], dataset: pd.DataFrame) -> pd.DataFrame:
    """Apply an XGBoost preprocessor -> DataFrame with ``category`` dtypes.

    Numeric columns keep their NaN (XGBoost handles missing natively); unknown
    categorical values map to the categorical NaN (missing feature).
    """
    if pp.get("kind") != "xgb":
        raise ValueError(f"expected an xgb preprocessor, got {pp.get('kind')!r}")
    x = dataset[pp["feature_names"]].copy()
    for c, cats in pp["categories"].items():
        x[c] = pd.Categorical(x[c].astype("object"), categories=cats)
    for c in x.columns:
        if c not in set(pp["categorical_cols"]):
            x[c] = x[c].astype("float64")
    return x


# ---------------------------------------------------------------------------
# Model fitting (train segment only)
# ---------------------------------------------------------------------------

_cuda_cache: bool | None = None


def cuda_available_xgb() -> bool:
    """True iff a toy ``device='cuda'`` XGBoost fit succeeds on this machine.

    Cached after the first probe so a test suite polls it cheaply. Any failure
    (missing CUDA build, no GPU, driver trouble) is a hard ``False``.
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


def fit_logit(dataset_train: pd.DataFrame, cfg: LogitConfig, seed: int) -> tuple[Any, dict[str, Any]]:
    """Fit LogisticRegression with ``sample_weight = au*cls_w`` -> ``(model, pp)``."""
    from sklearn.linear_model import LogisticRegression

    pp = fit_preprocess_logit(dataset_train, categorical_cols=cfg.categorical_cols)
    X, _ = apply_preprocess_logit(pp, dataset_train)
    y = np.asarray(dataset_train["y"], dtype=np.int64 if hasattr(np, "int64") else int)
    w = sample_weight(dataset_train)
    clf = LogisticRegression(C=cfg.C, max_iter=cfg.max_iter, random_state=seed)
    clf.fit(X, y, sample_weight=w)
    return clf, pp


def fit_xgb(dataset_train: pd.DataFrame, cfg: XgbConfig, seed: int) -> tuple[Any, dict[str, Any]]:
    """Fit XGBClassifier on CUDA with ``sample_weight``. Fail-fast on missing CUDA."""
    import xgboost as xgb

    if cfg.device.startswith("cuda") and not cuda_available_xgb():
        raise RuntimeError(
            "XGBoost device='cuda' requested but CUDA is not available "
            "(xgboost build lacks CUDA or no usable GPU); refusing a silent "
            "CPU fallback (RULES section 6)"
        )
    pp = fit_preprocess_xgb(dataset_train, categorical_cols=cfg.categorical_cols)
    X = apply_preprocess_xgb(pp, dataset_train)
    y = np.asarray(dataset_train["y"], dtype=np.int64 if hasattr(np, "int64") else int)
    w = sample_weight(dataset_train)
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
        deterministic_histogram=True,
        random_state=int(seed),
        verbosity=0,
    )
    model = xgb.XGBClassifier(**params)
    model.fit(X, y, sample_weight=w, verbose=False)
    return model, pp


def predict_proba(model: Any, pp: dict[str, Any], dataset: pd.DataFrame) -> np.ndarray:
    """Calibrated-score ``P(y=1)`` for one preprocessed frame."""
    if pp.get("kind") == "logit":
        X, _ = apply_preprocess_logit(pp, dataset)
    elif pp.get("kind") == "xgb":
        X = apply_preprocess_xgb(pp, dataset)
    else:
        raise ValueError(f"unknown preprocessor kind {pp.get('kind')!r}")
    p = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    if len(p) != len(dataset):
        raise ValueError("prediction row count mismatch")
    return p


# ---------------------------------------------------------------------------
# Purged walk-forward CV (OOF) + calibration
# ---------------------------------------------------------------------------


def wfcv_oof_predictions(dataset_train: pd.DataFrame, model_kind: str,
                         cfg: BaselinesConfig) -> tuple[np.ndarray, list[float]]:
    """OOF ``P(y=1)`` per train row (NaN if never in a fold) + fold PR-AUCs.

    Expands ``walk_forward_folds`` over the train segment; each fold fits the
    requested baseline on ``train_mask`` rows and scores ``eval_mask`` rows.
    Evaluation is unweighted (the fold's natural distribution).

    Returns ``(oof_probs, fold_aucprs)`` aligned to the *train segment* rows.
    """
    if model_kind not in ("logit", "xgb"):
        raise ValueError(f"unknown model_kind {model_kind!r}")
    tr_mask = segment_mask(dataset_train, "train")
    tr = dataset_train[tr_mask].reset_index(drop=True)
    if len(tr) < 1:
        raise ValueError("train segment is empty; cannot run WFCV")
    folds = walk_forward_folds(
        tr["t0"], tr["t1"], _trade_days(dataset_train),
        folds=cfg.walk_forward.folds, step=cfg.walk_forward.step,
        min_train_fraction=cfg.walk_forward.min_train_fraction,
        embargo_trading_days=cfg.walk_forward.embargo_trading_days,
    )
    oof = np.full(len(tr), np.nan, dtype=np.float64)
    aucprs: list[float] = []
    for train_mask, eval_mask in folds:
        if model_kind == "logit":
            m, pp = fit_logit(tr[train_mask], cfg.logit, seed=cfg.seed)
        else:
            m, pp = fit_xgb(tr[train_mask], cfg.xgb, seed=cfg.seed)
        eval_df = tr[eval_mask]
        if len(eval_df) == 0:
            continue
        p = predict_proba(m, pp, eval_df)
        y_eval = np.asarray(eval_df["y"], dtype=int)
        if int((y_eval == 1).sum()) > 0:
            aucprs.append(pr_auc(y_eval, p))
        oof[eval_mask] = p
    return oof, aucprs


def purged_wf_cv_aucpr(dataset_train: pd.DataFrame, folds: int | None = None, *,
                       model_kind: str = "logit",
                       cfg: BaselinesConfig | None = None) -> tuple[float, float]:
    """Mean +/- std of fold PR-AUC over purged walk-forward folds (spec 8.1/8.2).

    ``folds``/other CV knobs come from ``cfg.walk_forward`` unless overridden.
    Returns ``(mean, std)``; ``std`` is NaN when fewer than two folds ran.
    """
    cfg = cfg or BaselinesConfig()
    if folds is not None:
        cfg = cfg.model_copy(update={"walk_forward": cfg.walk_forward.model_copy(
            update={"folds": folds})})
    _oof, aucprs = wfcv_oof_predictions(dataset_train, model_kind, cfg)
    arr = np.asarray(aucprs, dtype=float)
    if len(arr) == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(arr.std(ddof=0))


class PlattCalibrator:
    """Platt (sigmoid) recalibration on a scalar logit of input probabilities.

    ``P(y=1|p) = sigmoid(a * logit(p) + b)`` fitted with a regularised
    logistic regression. Picklable via joblib by the CLI (spec 10).
    """

    def __init__(self, lr: Any) -> None:
        self._lr = lr

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        eps = np.finfo(np.float64).eps
        p = np.clip(p, eps, 1.0 - eps)
        return np.log(p / (1.0 - p))

    def predict(self, p: Sequence[float]) -> np.ndarray:
        x = np.asarray(p, dtype=float)
        if np.any(~np.isfinite(x)):
            raise ValueError("Platt calibrator requires finite input probs")
        return np.asarray(self._lr.predict_proba(self._logit(x)[:, None])[:, 1],
                          dtype=float)


def fit_calibration(oof_probs: np.ndarray, oof_y: Sequence[int],
                    cfg: CalibrationConfig) -> tuple[Any, dict[str, Any]]:
    """Fit a probability recalibrator on OOF-train predictions (spec 8.3).

    isotonic when ``n_posites >= min_pos_isotonic`` and positives allow it,
    otherwise Platt. Returns ``(calibrator, info)`` where ``calibrator`` has a
    ``predict(p) -> calibrated P(y=1)`` method (``IsotonicRegression`` or
    :class:`PlattCalibrator``). ``info`` carries method + fit evidence.
    """
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    p = np.asarray(oof_probs, dtype=float)
    y = np.asarray(oof_y, dtype=np.int64 if hasattr(np, "int64") else int)
    if len(p) != len(y):
        raise ValueError("oof_probs/oof_y length mismatch")
    finite = np.isfinite(p)
    if not finite.any():
        raise ValueError("no finite OOF predictions to calibrate on")
    p, y = p[finite], y[finite]
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        raise ValueError("OOF-train has no positives; cannot fit calibration")
    if cfg.method == "platt" or n_pos < cfg.min_pos_isotonic:
        lr = LogisticRegression(C=1e6, max_iter=2000)
        lr.fit(PlattCalibrator._logit(p)[:, None], y)
        cal = PlattCalibrator(lr)
        used = "platt"
    else:
        cal = IsotonicRegression(out_of_bounds="clip", increasing=True)
        cal.fit(p, y)
        used = "isotonic"
    info = {
        "method": used,
        "requested": cfg.method,
        "min_pos_isotonic": int(cfg.min_pos_isotonic),
        "n_pos_oof": int(n_pos),
        "n_bins_or_flags": {"n_oof": int(len(p))},
    }
    return cal, info


def apply_calibrated(model: Any, pp: dict[str, Any], cal: Any, dataset: pd.DataFrame) -> np.ndarray:
    """``P(y=1)`` from a model + calibrator for a preprocessed dataset."""
    raw = predict_proba(model, pp, dataset)
    return np.asarray(cal.predict(raw), dtype=float)


# ---------------------------------------------------------------------------
# Decision threshold on calibrated validation probabilities (spec 8.4)
# ---------------------------------------------------------------------------


def daily_candidates_per_month(dataset: pd.DataFrame, segment: str = "val") -> float:
    """Daily-channel candidate density (per calendar month) for a segment.

    The daily channel (step 7) keeps one bar per ``(secid, day)`` inside the
    decision window, so the number of candidates per month is estimated as
    ``unique(secid, date) / months_spanned`` over the segment (features.md
    section 6 / ADR-0012 serve-side density).
    """
    mask = segment_mask(dataset, segment)
    d = dataset[mask]
    if len(d) == 0:
        return 0.0
    t0 = pd.DatetimeIndex(pd.to_datetime(d["t0"], utc=True)).as_unit("ns")
    day = t0.normalize().view("int64") // 86_400_000_000_000  # day index, UTC
    keys = set(zip(d["secid"].to_numpy(), day))
    n_cands = len(keys)
    t_min, t_max = t0.min(), t0.max()
    months = (t_max.year - t_min.year) * 12 + (t_max.month - t_min.month) + 1
    return float(n_cands / max(1, months))


def _months_spanned(t0: Sequence[Any]) -> int:
    """Inclusive calendar-month span of ``t0`` timestamps (>= 1)."""
    ts = pd.DatetimeIndex(pd.to_datetime(np.asarray(list(t0)), utc=True))
    if len(ts) == 0:
        return 1
    lo, hi = ts.min(), ts.max()
    return int((hi.year - lo.year) * 12 + (hi.month - lo.month) + 1)


def daily_candidate_rows(
    dataset: pd.DataFrame,
    time_utc: str = "15:55",
    window_utc_min: Sequence[str] = ("15:45", "16:05"),
) -> pd.DataFrame:
    """Rows of the step-7 serving channel: one decision bar per ``(secid, day)``.

    The model is *trained* on the whole label population (ADR-0012), but the
    threshold, the candidate precision and the trades/month estimate must be
    measured on exactly the rows the live engine will trade. Reuses the one
    canonical selector (``nn_robot.backtest.baselines.select_daily_candidates``)
    so backtest and live cannot drift apart.
    """
    from nn_robot.backtest.baselines import select_daily_candidates

    if not isinstance(dataset, pd.DataFrame):
        raise TypeError(f"dataset must be a pandas DataFrame, got {type(dataset)!r}")
    missing = {"secid", "t0"} - set(dataset.columns)
    if missing:
        raise ValueError(f"dataset missing columns {sorted(missing)} for the daily channel")
    return select_daily_candidates(
        dataset, time_utc=time_utc, window_utc_min=window_utc_min
    )


@dataclass
class ThresholdResult:
    """Decision threshold outcome (spec 8.4 / ADR-0012).

    ``channel`` records *where* the threshold was fitted: ``"daily"`` = the
    step-7 serving channel (one decision bar per ``(secid, day)``, the spec
    default), ``"all_rows"`` = the explicit all-minute mode, ``"all_rows_fallback"``
    = daily mode requested but the segment contained no daily candidate (recorded,
    never silent). ``n_candidates``/``months`` describe that channel.
    """

    status: str                       # "OK" | "NO_GO"
    threshold: float | None
    expected_trades_per_month: float | None
    n_candidates_per_month_est: float
    precision: float | None
    recall: float | None
    n_selected: int = 0
    n_hits: int = 0
    reason: str | None = None
    best_effort: dict[str, Any] = field(default_factory=dict)
    curve: list[dict[str, Any]] = field(default_factory=list)
    channel: str | None = None
    n_candidates: int | None = None
    months: int | None = None


def _expected_trades(threshold: float, probs: np.ndarray,
                     n_cands_per_month: float) -> float:
    """Trades/month if every row ``>= threshold`` is taken (diagnostic helper)."""
    if len(probs) == 0:
        return 0.0
    return n_cands_per_month * float((probs >= threshold).mean())


def select_threshold(val_probs: np.ndarray, val_y: Sequence[int],
                     cfg: ThresholdConfig,
                     n_candidates_per_month: float) -> ThresholdResult:
    """Pick the largest threshold meeting trade frequency and precision.

    A threshold ``t`` is feasible when
    ``lo <= expected_trades_per_month(t) <= hi`` (density
    ``n_candidates_per_month``) and ``precision(t) >= min_precision``, where
    precision is measured on the rows passed in (the caller passes the daily
    serving channel, features.md section 8.4). Among feasible thresholds the
    largest ``t`` wins (fewest trades while staying in the target band).

    Complexity ``O(n log n)``: probabilities are sorted once and selected
    counts/hits are read from prefix sums, so the real validation population
    (hundreds of thousands of rows) never triggers an ``O(n^2)`` scan.

    When no threshold is feasible the result carries ``status='NO_GO'`` plus a
    ``best_effort`` table (the most precise threshold that still yields the
    minimum trade frequency, or the unconditionally-bounded case). Validation
    only -- test is never consulted (ADR-0012).
    """
    lo, hi = int(cfg.target_trades_per_month[0]), int(cfg.target_trades_per_month[1])
    p = np.asarray(val_probs, dtype=float)
    y = np.asarray(val_y, dtype=np.int64 if hasattr(np, "int64") else int)
    if len(p) == 0 or len(p) != len(y):
        raise ValueError("val_probs/val_y must be 1-D and non-empty, aligned")
    if p.ndim != 1 or y.ndim != 1:
        raise ValueError("val_probs/val_y must be 1-D")
    if np.any(~np.isfinite(p)):
        raise ValueError("select_threshold needs finite calibrated probs")
    if np.any((y != 0) & (y != 1)):
        raise ValueError("val_y must be binary {0, 1}")
    if not np.isfinite(n_candidates_per_month) or n_candidates_per_month < 0.0:
        raise ValueError(
            f"n_candidates_per_month must be finite and >= 0, got {n_candidates_per_month!r}"
        )
    n = len(p)
    n_pos = int((y == 1).sum())

    order = np.argsort(p, kind="stable")
    p_sorted = p[order]
    y_sorted = (y[order] == 1).astype(np.int64)
    prefix = np.concatenate(([0], np.cumsum(y_sorted)))
    total_pos = int(prefix[-1])

    grid = np.unique(p_sorted)                    # ascending thresholds
    idx = np.searchsorted(p_sorted, grid, side="left")
    n_sel = n - idx
    n_hits = total_pos - prefix[idx]
    precision = np.divide(n_hits, n_sel, out=np.zeros(len(grid), dtype=float),
                          where=n_sel > 0)
    recall = (n_hits / total_pos) if total_pos else np.zeros(len(grid), dtype=float)
    expected = n_candidates_per_month * (n_sel / float(n))
    min_prec = float(cfg.min_precision)

    def _entry(i: int) -> dict[str, Any]:
        return {
            "threshold": float(grid[i]),
            "n_selected": int(n_sel[i]),
            "n_hits": int(n_hits[i]),
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "expected_trades_per_month": float(expected[i]),
        }

    curve = _curve_sample_arrays(grid, n_sel, n_hits, precision, recall, expected)
    feasible = (expected >= lo) & (expected <= hi) & (precision >= min_prec - 1e-12)

    if feasible.any():
        i = int(np.flatnonzero(feasible)[-1])     # largest feasible threshold
        return ThresholdResult(
            status="OK", threshold=float(grid[i]),
            expected_trades_per_month=float(expected[i]),
            n_candidates_per_month_est=n_candidates_per_month,
            precision=float(precision[i]), recall=float(recall[i]),
            n_selected=int(n_sel[i]), n_hits=int(n_hits[i]), curve=curve,
        )

    # --- NO_GO: no threshold hits both criteria ------------------------------
    at_lo = expected >= lo
    if at_lo.any():
        cand = np.flatnonzero(at_lo)
        i = int(cand[int(np.argmax(precision[cand]))])  # first max, ascending
        return ThresholdResult(
            status="NO_GO", threshold=float(grid[i]),
            expected_trades_per_month=float(expected[i]),
            n_candidates_per_month_est=n_candidates_per_month,
            precision=float(precision[i]), recall=float(recall[i]),
            n_selected=int(n_sel[i]), n_hits=int(n_hits[i]),
            reason="precision_below_min_precision",
            best_effort=_entry(i), curve=curve,
        )
    # min trade frequency unreachable even taking every candidate
    i = int(np.argmax(precision))
    return ThresholdResult(
        status="NO_GO", threshold=None,
        expected_trades_per_month=float(expected.max()),
        n_candidates_per_month_est=n_candidates_per_month,
        precision=float(precision[i]), recall=float(recall[i]),
        n_selected=int(n_sel[i]), n_hits=int(n_hits[i]),
        reason="insufficient_daily_candidates",
        best_effort=_entry(i), curve=curve,
    )


def _curve_sample_arrays(grid: np.ndarray, n_sel: np.ndarray, n_hits: np.ndarray,
                         precision: np.ndarray, recall: np.ndarray,
                         expected: np.ndarray, n: int = 25) -> list[dict[str, Any]]:
    """Downsample the threshold curve for the report (strictly ascending t)."""
    m = len(grid)
    if m == 0:
        return []
    if m <= n:
        pick = np.arange(m)
    else:
        pick = np.unique(np.clip(
            (np.linspace(0.0, 1.0, n) * (m - 1)).astype(int), 0, m - 1
        ))
    return [
        {
            "threshold": float(grid[i]),
            "n_selected": int(n_sel[i]),
            "n_hits": int(n_hits[i]),
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "expected_trades_per_month": float(expected[i]),
        }
        for i in pick
    ]


# ---------------------------------------------------------------------------
# Top-level pure trainer
# ---------------------------------------------------------------------------

@dataclass
class FitResult:
    """Everything a step-8 baseline produced (spec 8 / 10), serialisable."""

    model_kind: str
    model: Any
    preprocessor: dict[str, Any]
    calibrator: Any
    calibration: dict[str, Any]
    threshold_result: ThresholdResult
    feature_names: list[str]
    train_metrics: dict[str, Any]
    val_metrics: dict[str, Any]
    val_daily_metrics: dict[str, Any]
    oof_metrics: dict[str, Any]
    wf_aucpr_mean: float
    wf_aucpr_std: float
    wf_fold_aucprs: list[float]
    seed: int
    run_time_sec: float
    config: dict[str, Any]


def train_baseline(dataset: pd.DataFrame, cfg: BaselinesConfig,
                   model_kind: str = "logit",
                   n_candidates_per_month_est: float | None = None,
                   *,
                   decision_time_utc: str = "15:55",
                   window_utc_min: Sequence[str] = ("15:45", "16:05"),
                   threshold_channel: Literal["daily", "all_rows"] = "daily") -> FitResult:
    """Train + calibrate + threshold one baseline on train/val (never test).

    Steps (spec 8): fit on train → purged WFCV OOF on train → recalibrate on
    OOF → apply to train/val → threshold on calibrated **daily-channel**
    validation candidates → metrics. Test segment rows are ignored by
    construction (``segment_mask``).

    ``threshold_channel='daily'`` (spec 8.4) measures precision/trades-per-month
    on one decision bar per ``(secid, day)`` (the serving channel). If the val
    segment has no bar inside the decision window the result records
    ``channel='all_rows_fallback'`` and falls back to all val rows — the
    fallback is explicit in the artifact, never silent.
    """
    import time

    if model_kind not in ("logit", "xgb"):
        raise ValueError(f"model_kind must be 'logit' or 'xgb', got {model_kind!r}")
    if threshold_channel not in ("daily", "all_rows"):
        raise ValueError(
            f"threshold_channel must be 'daily' or 'all_rows', got {threshold_channel!r}"
        )
    t0 = time.perf_counter()

    tr_mask = segment_mask(dataset, "train")
    val_mask = segment_mask(dataset, "val")
    train = dataset[tr_mask]
    val = dataset[val_mask]
    if len(train) == 0 or len(val) == 0:
        raise ValueError("train_baseline needs non-empty train and val segments")

    if model_kind == "logit":
        model, pp = fit_logit(train, cfg.logit, seed=cfg.seed)
    else:
        model, pp = fit_xgb(train, cfg.xgb, seed=cfg.seed)
    feature_names = pp["feature_names"]

    # OOF on train + recalibration
    oof, fold_aucprs = wfcv_oof_predictions(train, model_kind, cfg)
    finite = np.isfinite(oof)
    cal, cal_info = fit_calibration(oof[finite], train["y"].to_numpy()[finite],
                                    cfg.calibration)
    cal_info["oof_coverage"] = float(finite.mean())

    train_probs = apply_calibrated(model, pp, cal, train)
    val_probs = apply_calibrated(model, pp, cal, val)
    tr_y = np.asarray(train["y"], dtype=np.int64 if hasattr(np, "int64") else int)
    val_y = np.asarray(val["y"], dtype=np.int64 if hasattr(np, "int64") else int)

    val_daily = daily_candidate_rows(val, decision_time_utc, window_utc_min)
    val_daily_metrics: dict[str, Any] = {}
    if threshold_channel == "daily" and len(val_daily) > 0:
        daily_probs = apply_calibrated(model, pp, cal, val_daily)
        daily_y = np.asarray(val_daily["y"],
                             dtype=np.int64 if hasattr(np, "int64") else int)
        months = _months_spanned(val_daily["t0"])
        dens = len(val_daily) / float(months)
        thr = select_threshold(daily_probs, daily_y, cfg.threshold,
                               n_candidates_per_month=dens)
        thr.channel = "daily"
        thr.n_candidates = int(len(val_daily))
        thr.months = int(months)
        val_daily_metrics = metrics_summary(daily_y, daily_probs,
                                            threshold=thr.threshold)
    else:
        dens = n_candidates_per_month_est
        if dens is None:
            dens = cfg.threshold.n_candidates_per_month_est
        if dens is None:
            dens = daily_candidates_per_month(dataset, "val")
        thr = select_threshold(val_probs, val_y, cfg.threshold,
                               n_candidates_per_month=dens)
        thr.channel = ("all_rows_fallback" if threshold_channel == "daily"
                       else "all_rows")

    # OOF sanity metrics for the report (uncalibrated model quality)
    oof_metrics = metrics_summary(train["y"].to_numpy()[finite], oof[finite])

    train_metrics = metrics_summary(tr_y, train_probs, threshold=thr.threshold)
    val_metrics = metrics_summary(val_y, val_probs, threshold=thr.threshold)

    arr = np.asarray(fold_aucprs, dtype=float)
    run_time = time.perf_counter() - t0
    return FitResult(
        model_kind=model_kind, model=model, preprocessor=pp, calibrator=cal,
        calibration=cal_info, threshold_result=thr, feature_names=feature_names,
        train_metrics=train_metrics, val_metrics=val_metrics,
        val_daily_metrics=val_daily_metrics, oof_metrics=oof_metrics,
        wf_aucpr_mean=float(arr.mean()) if len(arr) else float("nan"),
        wf_aucpr_std=float(arr.std(ddof=0)) if len(arr) > 1 else float("nan"),
        wf_fold_aucprs=[float(a) for a in arr],
        seed=int(cfg.seed), run_time_sec=run_time,
        config=cfg.model_dump(),
    )


# Kept for API compatibility with the fold-count override used in tests.
def with_folds(cfg: BaselinesConfig, folds: int) -> BaselinesConfig:
    """Return a copy of ``cfg`` with a different WFCV fold count."""
    return cfg.model_copy(update={"walk_forward": cfg.walk_forward.model_copy(
        update={"folds": int(folds)})})


__all__ = [
    # config
    "LogitConfig", "XgbConfig", "CalibrationConfig", "ThresholdConfig",
    "WfCvConfig", "BaselinesConfig",
    # metrics
    "ece", "brier", "pr_auc", "precision_at", "recall_at", "recall_at_k",
    "metrics_summary", "N_ECE_BINS",
    # schema / preprocessing
    "META_COLUMNS", "VALID_SEGMENTS", "feature_columns", "sample_weight",
    "segment_mask", "fit_preprocess_logit", "apply_preprocess_logit",
    "fit_preprocess_xgb", "apply_preprocess_xgb",
    # fitting / CV
    "fit_logit", "fit_xgb", "predict_proba", "cuda_available_xgb",
    "wfcv_oof_predictions", "purged_wf_cv_aucpr", "PlattCalibrator",
    "fit_calibration", "apply_calibrated",
    # threshold
    "daily_candidates_per_month", "daily_candidate_rows", "ThresholdResult",
    "select_threshold",
    # top-level
    "FitResult", "train_baseline",
]
