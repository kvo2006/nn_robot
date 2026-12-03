"""D4/D5 -- constrained ensemble stack + conformal abstention + veto
(PLAN-20261202 section 5 D4/D5, section 7 P8).

Design (task brief, must):

- *Inputs*: base-model decision scores ``p_tree`` (D1 xgb_ranker), ``p_tcn``
  (D2 TCN) and ``p_attn`` (D3 attention) from the frozen prediction parquets,
  plus three PIT priors from the F3 store (carry/term structure ``carry_rank``,
  regime trend ``mkt_trend_60``, regime vol ``x_vol_percentile_252``). Because
  the D2/D3 ``p_raw`` is near-degenerate on val (approx [0.9999, 1.0], few
  unique values, STATE 2026-12-03) the *default* input mode is the within-day
  percentile rank of ``p_raw`` (``stack_input_mode: rank|raw|mix``).
- *Stack*: constrained logistic stacking -- a probability model over the
  normalised inputs whose weight vector is constrained to the probability
  simplex (non-negative, sum 1). Default loss is Brier on the convex
  combination ``p = X . w`` (a proper weighted average of the votes);
  ``loss: logit`` fits the logistic link ``p = sigmoid(X . w)`` under the same
  simplex constraint (both via scipy SLSQP, deterministic). The fit is honest:
  an *own* purged expanding WFCV over the train days
  (:func:`nn_robot.models.gbdt_v2.wf_cv_folds_v2`), OOF predictions on train,
  final weights = fold mean + stability report.
- *Calibration*: isotonic per cluster (fall-back to the global calibrator when
  a cluster has fewer than ``min_pos_isotonic`` positives); ECE target < 0.05,
  ECE reported overall and per cluster.
- *D5*: (a) split-conformal abstention computed on the OOF-train *conformal*
  subset (score := 1 - p, or ``|y - p|`` on the conformal set only, level
  1 - alpha); (b) EV condition reusing :func:`select_threshold_v2` (feasible
  best-effort threshold or ``p_min``); (c) veto -- no trade when both the carry
  and the trend prior sit in their bottom tercile. Rows rejected by any layer
  are written into the T0 ``predictions.parquet`` with ``p_calibrated = 0`` so
  the judge (``scripts/eval_harness.py``) never selects them (worst within-day
  rank); raw/plain scores are preserved in extra columns and ``p_raw`` for the
  signal-level comparison.

Imports are CPU-only (scipy/sklearn/pandas/numpy). test is never used for
selection (report-only power-check). Pure functions, no file I/O, no tokens.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator
from scipy.optimize import minimize

from nn_robot.models.baselines import (
    CalibrationConfig,
    brier,
    ece,
    fit_calibration,
)
from nn_robot.models.gbdt_v2 import (
    PREDICTIONS_SCHEMA_V2,
    BaselinesV2Config,
    ThresholdResultV2,
    ThresholdV2Config,
    WfCvV2Config,
    attach_costs_v2,
    conditional_returns,
    select_threshold_v2,
    segment_calibration,
    wf_cv_folds_v2,
)

logger = logging.getLogger("ensemble_v4")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class ConformalV4Config(BaseModel):
    """Split-conformal abstention layer (D5)."""

    alpha: float = Field(default=0.10, gt=0.0, lt=1.0)   # level 1 - alpha
    score: Literal["1_minus_p", "abs_diff"] = "1_minus_p"
    #: Fraction of the OOF-train *days* (chronological) used to fit the
    #: cluster calibrators + veto terciles; the remaining days are the
    #: disjoint conformal calibration subset (split-conformal validity).
    fit_frac: float = Field(default=0.5, gt=0.0, lt=1.0)


class VetoV4Config(BaseModel):
    """D5 veto: no trade when both carry and trend priors are in the bottom
    tercile (configurable quantile)."""

    enabled: bool = True
    tercile_q: float = Field(default=1.0 / 3.0, gt=0.0, lt=1.0)


class EnsembleV4Config(BaseModel):
    """Whole ``train_d4:`` block of configs/train_d4.yaml."""

    seed: int = 7
    stack_input_mode: Literal["rank", "raw", "mix"] = "rank"
    loss: Literal["brier", "logit"] = "brier"   # constrained (simplex) loss
    #: Keys of the base predictions (each pred parquet is joined as
    #: ``p_<key>_raw`` / ``p_<key>_cal`` / ``p_<key>_std`` by the CLI).
    base_model_keys: tuple[str, ...] = ("tree", "tcn", "attn")
    #: Prior (non-model) input columns served by the F3 store.
    prior_cols: dict[str, str] = Field(default_factory=lambda: {
        "carry": "carry_rank",
        "trend": "mkt_trend_60",
        "regime": "x_vol_percentile_252",
    })
    cluster_col: str = "cluster"
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    walk_forward: WfCvV2Config = Field(default_factory=WfCvV2Config)
    conformal: ConformalV4Config = Field(default_factory=ConformalV4Config)
    threshold: ThresholdV2Config = Field(default_factory=ThresholdV2Config)
    veto: VetoV4Config = Field(default_factory=VetoV4Config)
    baselines: BaselinesV2Config = Field(default_factory=BaselinesV2Config)

    @model_validator(mode="after")
    def _check_inputs(self) -> "EnsembleV4Config":
        if not self.base_model_keys:
            raise ValueError("base_model_keys must name at least one model")
        if not self.prior_cols:
            raise ValueError("prior_cols must name at least one prior")
        return self


# ---------------------------------------------------------------------------
# Input normalisation (pure)
# ---------------------------------------------------------------------------


def within_day_pct(
    values: pd.Series,
    days: pd.Series,
    *,
    fill: float = 0.5,
) -> np.ndarray:
    """Within-day percentile rank of ``values`` (0 = worst, 1 = best).

    Ranked *within* each normalized decision day using ``method='average'``;
    ``(rank - 1) / (n - 1)`` maps the ascending rank to [0, 1] with the highest
    score -> 1. A day with a single finite value yields ``fill`` (no
    information); non-finite values yield ``fill``. A day with no finite value
    yields ``fill`` for all its rows. Pure: never crosses day boundaries, so
    the transform uses only same-day (decision-time) scores and is PIT-safe.
    """
    v = pd.to_numeric(values, errors="coerce")
    d = pd.to_datetime(days, errors="coerce").dt.normalize()
    df = pd.DataFrame({"v": v.to_numpy(dtype=float), "d": d.to_numpy()})
    out = np.full(len(df), float(fill), dtype=float)
    finite = np.isfinite(df["v"].to_numpy(dtype=float))
    if not finite.any():
        return out
    grp = df.loc[finite].groupby("d")["v"]
    rank = grp.rank(method="average").to_numpy(dtype=float)
    n = grp.transform("size").to_numpy(dtype=float)
    out[finite] = np.divide(
        rank - 1.0, np.maximum(1.0, n - 1.0),
        out=np.full(int(finite.sum()), float(fill), dtype=float),
        where=n > 1,
    )
    return out


def fit_train_median_minmax(values_train: Sequence[float]) -> dict[str, float]:
    """PIT prior stats: train median (impute) + train [min, max] (normalise)."""
    a = np.asarray(values_train, dtype=float)
    finite = np.isfinite(a)
    if not finite.any():
        raise ValueError("prior has no finite train values")
    med = float(np.median(a[finite]))
    lo = float(a[finite].min())
    hi = float(a[finite].max())
    return {"median": med, "lo": lo, "hi": hi}


def apply_train_median_minmax(
    values: Sequence[float], stats: dict[str, float],
) -> np.ndarray:
    """Apply ``fit_train_median_minmax`` to new data (NaN -> train median)."""
    a = np.asarray(values, dtype=float)
    imputed = np.where(np.isfinite(a), a, float(stats["median"]))
    lo, hi = float(stats["lo"]), float(stats["hi"])
    span = (hi - lo) if hi > lo else 1.0
    return np.clip((imputed - lo) / span, 0.0, 1.0)


def stack_matrix(
    df: pd.DataFrame,
    cfg: EnsembleV4Config,
    *,
    model_pct: dict[str, np.ndarray],
    prior_stats: dict[str, dict[str, float]],
    model_raw: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, list[str], dict[str, np.ndarray]]:
    """Build the stack design matrix ``X`` (rows aligned to ``df``).

    Each feature is in [0, 1]:

    - model features: within-day pct (``rank`` mode) or clipped raw ``p_raw``
      (``raw`` mode) or both (``mix``);
    - prior features: F3 priors median-imputed + train min-max normalised.

    Returns ``(X, names, normalized)`` where ``normalized`` holds every
    per-feature [0, 1] array (for the veto/report) keyed by feature name.
    """
    keys = list(cfg.base_model_keys)
    priors = list(cfg.prior_cols.keys())
    mode = cfg.stack_input_mode

    norm: dict[str, np.ndarray] = {}
    cols: list[np.ndarray] = []
    names: list[str] = []

    def _add(name: str, arr: np.ndarray) -> None:
        arr = np.asarray(arr, dtype=float)
        if not np.isfinite(arr).all():
            raise ValueError(f"stack feature {name!r} has non-finite values")
        norm[name] = arr
        cols.append(arr)
        names.append(name)

    if mode in ("rank", "mix"):
        for k in keys:
            _add(f"p_{k}_rank", model_pct[k])
    if mode in ("raw", "mix"):
        if model_raw is None:
            raise ValueError("stack_input_mode='raw'/'mix' needs model_raw p")
        for k in keys:
            raw = np.asarray(model_raw[k], dtype=float)
            _add(f"p_{k}_raw", np.clip(raw, 0.0, 1.0))
    for p in priors:
        col = cfg.prior_cols[p]
        if col not in df.columns:
            raise ValueError(f"F3 store missing prior column {col!r}")
        fl = col if col.endswith("_na") else col
        _add(f"{p}_norm",
             apply_train_median_minmax(df[fl], prior_stats[p]))

    if len(cols) == 0:
        raise ValueError("stack design matrix is empty")
    X = np.column_stack(cols)
    return X.astype(np.float64), names, norm


# ---------------------------------------------------------------------------
# Constrained (simplex) fit -- the actual "constrained logit"
# ---------------------------------------------------------------------------


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _simplex_loss_grad(
    w: np.ndarray, X: np.ndarray, y: np.ndarray, loss: str,
) -> tuple[float, np.ndarray]:
    p = _sigmoid(X @ w) if loss == "logit" else X @ w
    if loss == "brier":
        resid = p - y
        f = float(np.dot(resid, resid))
        g = 2.0 * (X.T @ resid)
        return f, g
    # logistic NLL
    eps = np.finfo(np.float64).eps
    p = np.clip(p, eps, 1.0 - eps)
    f = float(-(np.dot(y, np.log(p)) + np.dot(1.0 - y, np.log1p(-p))))
    g = X.T @ (p - y)
    return f, g


def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection onto ``{w : w >= 0, sum(w) = 1}`` (water filling).

    Deterministic; returns the closest point to any input vector. Handles
    all-negative and degenerate inputs without special cases.
    """
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho = int(np.nonzero(u * np.arange(1, len(u) + 1) > cssv - 1.0)[0][-1])
    theta = (cssv[rho] - 1.0) / float(rho + 1)
    return np.maximum(v - theta, 0.0)


def _fit_projected_gradient(
    X: np.ndarray, y: np.ndarray, loss: str, w0: np.ndarray,
    *,
    max_iter: int = 3000,
    tol: float = 1e-12,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministic projected-gradient solve of the simplex-constrained loss.

    Robust fallback for SLSQP when the objective is flat / ill-conditioned
    (real F3 stack inputs are near-degenerate: within-day ranks of correlated
    scores + priors; SLSQP can stall with "Positive directional derivative for
    linesearch"). Same constraint as SLSQP (``w >= 0``, ``sum(w) = 1``); the
    step size uses the Brier Lipschitz constant ``2*||X||_2^2`` so the iterate
    sequence is bounded and reproducible -- no randomness, no data access.
    """
    n = len(X)
    lip = 2.0 * float(np.linalg.norm(X, ord=2) ** 2) + 1e-12
    lr = min(1.0, 1.0 / lip)
    w = np.asarray(w0, dtype=float).copy()
    w = np.maximum(w, 0.0)
    w = w / w.sum()
    last_f = float("inf")
    for it in range(int(max_iter)):
        f, g = _simplex_loss_grad(w, X, y, loss)
        if abs(last_f - f) < tol:
            break
        last_f = f
        w = _project_simplex(w - lr * g)
    w = np.maximum(np.asarray(w, dtype=float), 0.0)
    w = w / w.sum()
    f, _ = _simplex_loss_grad(w, X, y, loss)
    info = {
        "loss": loss,
        "success": True,
        "message": "projected-gradient fallback (SLSQP stalled on flat direction)",
        "solver": "projected_gradient",
        "fallback": True,
        "n_iter": int(max_iter),
        "objective": float(f),
        "weight_sum": float(w.sum()),
        "min_weight": float(w.min()),
        "lr": float(lr),
    }
    return w, info


def fit_simplex_weights(
    X: np.ndarray,
    y: np.ndarray,
    loss: str = "brier",
    *,
    x0: np.ndarray | None = None,
    tol: float = 1e-12,
    max_iter: int = 3000,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Non-negative weights summing to 1 that minimise the (loss) objective.

    ``loss='brier'`` -> ``min ||y - Xw||^2`` (weighted average of votes);
    ``loss='logit'`` -> logistic NLL of ``p = sigmoid(Xw)``. Both under
    ``w >= 0``, ``sum(w) = 1`` (probability simplex). Primary solver is scipy
    SLSQP with analytic gradients -- deterministic for fixed input; when SLSQP
    stalls on a flat/degenerate direction it falls back to a deterministic
    projected-gradient solve (:func:`_fit_projected_gradient`). Returns
    ``(w, info)``.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError("X must be 2-D and aligned with y")
    if not np.isfinite(X).all():
        raise ValueError("fit_simplex_weights needs finite X")
    if np.any((y != 0) & (y != 1)):
        raise ValueError("fit_simplex_weights needs binary y in {0, 1}")
    d = X.shape[1]
    if d < 1:
        raise ValueError("fit_simplex_weights needs >= 1 feature")
    w0 = np.full(d, 1.0 / d) if x0 is None else np.asarray(x0, dtype=float)
    w0 = np.clip(w0, 0.0, 1.0)
    w0 = w0 / max(1e-9, w0.sum())
    if len(w0) != d:
        raise ValueError("x0 length must match X columns")

    def _fun(w: np.ndarray) -> tuple[float, np.ndarray]:
        return _simplex_loss_grad(w, X, y, loss)

    res = minimize(
        _fun, w0, method="SLSQP", jac=True,
        bounds=[(0.0, 1.0)] * d,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0),
                     "jac": lambda w: np.ones_like(w)},
        options={"ftol": tol, "maxiter": 2000, "disp": False},
    )
    if not res.success:
        return _fit_projected_gradient(X, y, loss, w0, max_iter=max_iter,
                                       tol=tol)
    w = np.asarray(res.x, dtype=float)
    w = np.maximum(w, 0.0)
    w = w / w.sum()
    info = {
        "loss": loss,
        "success": bool(res.success),
        "message": str(res.message),
        "solver": "slsqp",
        "fallback": False,
        "n_iter": int(res.nit),
        "objective": float(res.fun),
        "weight_sum": float(w.sum()),
        "min_weight": float(w.min()),
    }
    return w, info


def apply_weights(X: np.ndarray, w: np.ndarray, loss: str) -> np.ndarray:
    """Stack raw score for new rows: ``X . w`` (brier) or sigmoid (logit)."""
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float)
    if X.shape[1] != len(w):
        raise ValueError("apply_weights feature-column mismatch")
    z = X @ w
    if loss == "logit":
        z = _sigmoid(z)
    return np.clip(z, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Honest fit: own purged WFCV of the stack over train days
# ---------------------------------------------------------------------------


def wfcv_stack(
    dataset: pd.DataFrame,
    X: np.ndarray,
    y: np.ndarray,
    cfg: EnsembleV4Config,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Purged expanding WFCV of the stack over the train trading days.

    Reuses :func:`wf_cv_folds_v2` (same purge=H / embargo=5 semantics as the
    D1/D2/D3 configs). For every *used* fold the simplex weights are fit on the
    fold-train rows and applied to the fold-eval rows -> OOF on train. Final
    weights are the mean of the used folds' weights (stability in the report).
    Returns ``(oof, fold_results)`` aligned to ``dataset`` rows.
    """
    if len(X) != len(dataset) or len(y) != len(dataset):
        raise ValueError("dataset/X/y length mismatch in wfcv_stack")
    oof = np.full(len(dataset), np.nan, dtype=float)
    folds = wf_cv_folds_v2(dataset, cfg.walk_forward)
    fold_weights: list[tuple[int, np.ndarray, dict[str, Any]]] = []
    results: list[dict[str, Any]] = []
    for tr_mask, ev_mask, info in folds:
        entry: dict[str, Any] = dict(info)
        if not info.get("used", False):
            results.append(entry)
            continue
        w, fit = fit_simplex_weights(X[tr_mask], y[tr_mask], cfg.loss)
        p_ev = apply_weights(X[ev_mask], w, cfg.loss)
        oof[ev_mask] = p_ev
        entry["weight"] = [float(v) for v in w]
        entry["fit"] = fit
        entry["aucpr"] = _aucpr(y[ev_mask], p_ev)
        entry["precision"] = float((y[ev_mask][p_ev >= 0.5] == 1).mean()) \
            if int((p_ev >= 0.5).sum()) else float("nan")
        fold_weights.append((int(info.get("fold", 0)), w, entry))
        results.append(entry)
    return oof, results


def _aucpr(y: np.ndarray, score: np.ndarray) -> float:
    if int((y == 1).sum()) == 0 or int((y == 0).sum()) == 0:
        return float("nan")
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, score))


# ---------------------------------------------------------------------------
# Cluster calibrators (isotonic per cluster, global fall-back)
# ---------------------------------------------------------------------------


def fit_cluster_calibrators(
    p: np.ndarray,
    y: np.ndarray,
    cluster: Sequence[Any],
    cfg: CalibrationConfig,
) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    """Isotonic calibrator per cluster; global fall-back for weak clusters.

    A cluster with fewer than ``min_pos_isotonic`` positives (or that fails to
    fit) uses the *global* calibrator (fit on all rows) instead of a weak
    cluster-specific one. ``p``/``y`` must be the (OOF-train, fit-subset) rows.
    Returns ``(cal_map, global_cal, info)`` where ``global_cal`` has a
    ``predict(p) -> P(y=1)`` method and ``cal_map`` maps cluster -> calibrator.
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=np.int64)
    cl = np.asarray(cluster, dtype=str)
    finite = np.isfinite(p)
    if int(finite.sum()) == 0:
        raise ValueError("no finite OOF probabilities to calibrate on")
    if int((y == 1).sum()) == 0:
        raise ValueError("calibration needs >= 1 positive on the fit subset")
    global_cal, g_info = fit_calibration(p[finite], y[finite], cfg)
    cal_map: dict[str, Any] = {}
    cl_info: dict[str, Any] = {}
    seen: set[str] = set()
    for c in sorted(set(cl[finite])):
        if c in seen:
            continue
        seen.add(c)
        m = finite & (cl == c)
        n_pos = int((y[m] == 1).sum())
        if n_pos < cfg.min_pos_isotonic:
            cal_map[c] = global_cal
            cl_info[c] = {"method": "global_fallback",
                          "n_pos": n_pos, "min_pos_isotonic": cfg.min_pos_isotonic}
            continue
        cal, info = fit_calibration(p[m], y[m], cfg)
        cal_map[c] = cal
        cl_info[c] = {"method": info["method"], "n_pos": int(n_pos)}
    info = {
        "global": g_info,
        "per_cluster": cl_info,
        "n_clusters": len(cal_map),
        "min_pos_isotonic": int(cfg.min_pos_isotonic),
    }
    return cal_map, global_cal, info


def apply_cluster_calibrators(
    p: np.ndarray,
    cluster: Sequence[Any],
    cal_map: dict[str, Any],
    global_cal: Any,
) -> np.ndarray:
    """Calibrate ``p`` using the cluster map, global for unseen clusters."""
    p = np.asarray(p, dtype=float)
    cl = np.asarray(cluster, dtype=str)
    out = np.full(len(p), np.nan, dtype=float)
    for c in np.unique(cl):
        m = cl == c
        cal = cal_map.get(c, global_cal)
        out[m] = np.asarray(cal.predict(p[m]), dtype=float)
    if not np.isfinite(out).all():
        raise ValueError("cluster calibration produced non-finite output")
    return out


# ---------------------------------------------------------------------------
# Conformal abstention + veto (D5)
# ---------------------------------------------------------------------------


def conformal_quantile(scores: Sequence[float], alpha: float) -> float:
    """Split-conformal quantile: ``ceil((n+1)(1-alpha))/n`` finite-sample.

    ``n = len(scores)``; returns ``inf`` when ``n == 0`` or the correction
    exceeds ``n`` (i.e. no row may be rejected).
    """
    s = np.asarray(scores, dtype=float)
    n = len(s)
    if n == 0:
        return float("inf")
    if np.any(~np.isfinite(s)):
        raise ValueError("conformal scores must be finite")
    k = int(math.ceil((n + 1.0) * (1.0 - float(alpha))))
    if k > n:
        return float("inf")
    if k < 1:
        k = 1
    return float(np.partition(s, k - 1)[k - 1])


def veto_quantiles(
    carry: np.ndarray, trend: np.ndarray, q: float,
) -> tuple[float, float]:
    """Bottom-tercile thresholds of the carry/trend priors (train fit subset)."""
    c = np.asarray(carry, dtype=float)
    t = np.asarray(trend, dtype=float)
    if not np.isfinite(c).any() or not np.isfinite(t).any():
        raise ValueError("veto priors have no finite values")
    return float(np.nanquantile(c, q)), float(np.nanquantile(t, q))


# ---------------------------------------------------------------------------
# Predictions contract (T0 + D5 diagnostic columns)
# ---------------------------------------------------------------------------

#: Extra columns appended after PREDICTIONS_SCHEMA_V2 in ``predictions.parquet``
#: (the judge only requires the 9 schema columns; extras are diagnostics).
PREDICTIONS_EXTRA_V4: list[str] = [
    "p_cal_no_abstain",   # calibrated probability before D5 abstention
    "p_stack_raw",        # raw stack score (== p_raw, kept explicit)
    "conformal_score",    # 1 - p_cal_no_abstain at decision time
    "conformal_reject",   # split-conformal abstention flag
    "below_threshold",    # EV/select_threshold_v2 reject flag
    "vetoed",             # D5 veto flag
    "rejected",           # any of the above
    "carry_norm", "trend_norm", "regime_norm",  # [0,1] priors (for audit)
]

#: Optional base-model within-day pct columns (set by train_ens_v4).


def predictions_frame_v4(
    dataset: pd.DataFrame,
    cfg: EnsembleV4Config,
    *,
    p_raw: Sequence[float],
    p_cal_no_abstain: Sequence[float],
    conformal_score: Sequence[float],
    conformal_reject: Sequence[bool],
    below_threshold: Sequence[bool],
    vetoed: Sequence[bool],
    rejected: Sequence[bool],
    norm: dict[str, np.ndarray],
    model_pct: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """T0 ``predictions.parquet`` frame (9 schema cols + D5 diagnostics).

    ``p_calibrated`` carries the *abstaining* probability (0 on rejected rows
    so the judge never selects them); ``p_raw`` is the raw stack score on every
    row (signal-level comparison). Pure, deterministic.
    """
    n = len(dataset)
    arr = {
        "contract_id": dataset["contract_id"].to_numpy(),
        "day": dataset["day"].to_numpy(),
        "segment": dataset["segment"].to_numpy(),
        "p_calibrated": np.asarray(p_cal_no_abstain, dtype=float) * 0.0,
        "p_raw": np.asarray(p_raw, dtype=float),
        "y": pd.to_numeric(dataset["y"], errors="coerce").to_numpy(dtype=np.int64),
        "r_multiple": pd.to_numeric(dataset["r_multiple"], errors="coerce").to_numpy(dtype=float),
        "c_R": pd.to_numeric(dataset["c_R"], errors="coerce").to_numpy(dtype=float),
        "cluster": dataset[cfg.cluster_col].to_numpy(),
    }
    out = pd.DataFrame(arr)
    abstain = np.asarray(rejected, dtype=bool)
    out["p_calibrated"] = np.where(
        abstain, 0.0,
        np.clip(np.asarray(p_cal_no_abstain, dtype=float), 0.0, 1.0))
    out["p_cal_no_abstain"] = np.clip(
        np.asarray(p_cal_no_abstain, dtype=float), 0.0, 1.0)
    out["p_stack_raw"] = np.asarray(p_raw, dtype=float)
    out["conformal_score"] = np.asarray(conformal_score, dtype=float)
    out["conformal_reject"] = np.asarray(conformal_reject, dtype=bool)
    out["below_threshold"] = np.asarray(below_threshold, dtype=bool)
    out["vetoed"] = np.asarray(vetoed, dtype=bool)
    out["rejected"] = abstain
    for name in ("carry_norm", "trend_norm", "regime_norm"):
        if name in norm:
            out[name] = norm[name]
    if model_pct is not None:
        for k in cfg.base_model_keys:
            if k in model_pct:
                out[f"p_{k}_pct"] = model_pct[k]
    required = [c for c in PREDICTIONS_SCHEMA_V2 if c not in out.columns]
    if required:
        raise ValueError(f"predictions frame missing {required}")
    extra = [*PREDICTIONS_EXTRA_V4,
             *(f"p_{k}_pct" for k in cfg.base_model_keys
               if f"p_{k}_pct" in out.columns)]
    return out.reset_index(drop=True)[PREDICTIONS_SCHEMA_V2 + extra]


# ---------------------------------------------------------------------------
# Fit result + top-level trainer
# ---------------------------------------------------------------------------


@dataclass
class StackStability:
    """Weight stability across the used WFCV folds."""

    feature_names: list[str]
    final: np.ndarray
    per_fold: list[tuple[int, np.ndarray]]
    mean: np.ndarray
    std: np.ndarray
    min: np.ndarray
    max: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": self.feature_names,
            "final": [float(v) for v in self.final],
            "per_fold": [
                {"fold": int(f), "weight": [float(v) for v in w]}
                for f, w in self.per_fold],
            "mean": [float(v) for v in self.mean],
            "std": [float(v) for v in self.std],
            "min": [float(v) for v in self.min],
            "max": [float(v) for v in self.max],
        }


@dataclass
class FitResultV4:
    """Everything a D4/D5 run produced (serialisable)."""

    feature_names: list[str]
    weight_stability: StackStability
    oof: dict[str, Any]
    calibration: dict[str, Any]
    conformal: dict[str, Any]
    veto: dict[str, Any]
    threshold_result: ThresholdResultV2
    conditional_returns: dict[str, Any]
    segment_metrics: dict[str, dict[str, Any]]
    cluster_ece: dict[str, Any]
    val_metrics: dict[str, Any]
    val_baselines: dict[str, Any]
    test_power: dict[str, Any]
    predictions: pd.DataFrame | None
    cost_stats: dict[str, Any]
    n_base_models: int
    n_priors: int
    run_time_sec: float
    config: dict[str, Any]


def _train_val_conditional_returns(df: pd.DataFrame) -> dict[str, Any]:
    m = df["segment"].astype(str).isin(["train", "val"]).to_numpy()
    y = pd.to_numeric(df.loc[m, "y"], errors="coerce")
    return conditional_returns(df.loc[m, "r_multiple"], y)


def train_ens_v4(
    dataset: pd.DataFrame,
    cfg: EnsembleV4Config,
    *,
    sec2asset: dict[str, str],
    families: dict[str, tuple[float, float]],
    cost_model: Any,
    go_ratios: dict[str, float] | None = None,
) -> FitResultV4:
    """Fit the D4/D5 stack: costs -> normalise -> own WFCV -> cluster
    calibration -> conformal + EV + veto -> T0 predictions.

    ``dataset`` must be the joined F3 + frozen base-prediction frame with
    columns ``p_<key>_raw`` for every ``cfg.base_model_keys`` and the F3 prior
    columns, restricted to ``segment in {train, val, test}`` (the CLI drops the
    ``excluded`` gate rows). ``t1_ts`` is required; ``t1_day`` is derived when
    absent. Costs are attached with :func:`attach_costs_v2` (ADR-0010/0018).
    """
    import time as _time

    t0 = _time.perf_counter()
    need = {"contract_id", "day", "segment", "y", "r_multiple", "entry", "sl",
            "t1_ts", cfg.cluster_col}
    missing = [c for c in need if c not in dataset.columns]
    if missing:
        raise ValueError(f"train_ens_v4 dataset missing: {missing}")
    for k in cfg.base_model_keys:
        col = f"p_{k}_raw"
        if col not in dataset.columns:
            raise ValueError(f"joined dataset missing {col!r}")
    bad_seg = [s for s in dataset["segment"].astype(str).unique()
               if s not in ("train", "val", "test")]
    if bad_seg:
        raise ValueError(f"dataset must be train/val/test only, got {bad_seg}")

    df = dataset.copy()
    if "t1_day" not in df.columns:
        df["t1_day"] = (
            pd.to_datetime(df["t1_ts"], errors="coerce")
            .dt.tz_localize(None).dt.normalize())
    df, cost_stats = attach_costs_v2(
        df, sec2asset, families, cost_model, go_ratios=go_ratios)

    seg = df["segment"].astype(str).to_numpy()
    tr = seg == "train"
    va = seg == "val"
    y = pd.to_numeric(df["y"], errors="coerce").to_numpy(dtype=np.int64)

    # --- normalise inputs ----------------------------------------------------
    model_pct: dict[str, np.ndarray] = {}
    model_raw: dict[str, np.ndarray] = {}
    for k in cfg.base_model_keys:
        raw = pd.to_numeric(df[f"p_{k}_raw"], errors="coerce").to_numpy(dtype=float)
        model_raw[k] = raw
        model_pct[k] = within_day_pct(df[f"p_{k}_raw"], df["day"])
    prior_stats: dict[str, dict[str, float]] = {}
    for p in cfg.prior_cols:
        col = cfg.prior_cols[p]
        prior_stats[p] = fit_train_median_minmax(df.loc[tr, col])
    X, names, norm = stack_matrix(
        df, cfg, model_pct=model_pct, prior_stats=prior_stats,
        model_raw=model_raw if cfg.stack_input_mode in ("raw", "mix") else None,
    )

    # --- own purged WFCV of the stack ----------------------------------------
    oof, fold_results = wfcv_stack(df, X, y, cfg)
    used = [f for f in fold_results if f.get("used")]
    if cfg.walk_forward.require_used_folds and \
            len(used) < cfg.walk_forward.require_used_folds:
        raise RuntimeError(
            f"require_used_folds={cfg.walk_forward.require_used_folds} but "
            f"only {len(used)} WFCV folds used")
    if len(used) == 0:
        raise RuntimeError("no used WFCV folds -- stack fit impossible")
    weights = np.stack([np.asarray(f["weight"], dtype=float) for f in used])
    final_w = weights.mean(axis=0)
    stability = StackStability(
        feature_names=names, final=final_w, per_fold=[
            (int(f["fold"]), np.asarray(f["weight"], dtype=float))
            for f in used],
        mean=weights.mean(axis=0), std=weights.std(axis=0),
        min=weights.min(axis=0), max=weights.max(axis=0))
    oof_finite = np.isfinite(oof)
    oof_metrics = {
        "coverage": float(oof_finite.mean()) if len(oof) else 0.0,
        "n_oof": int(oof_finite.sum()),
        "n_folds": len(fold_results),
        "n_used_folds": len(used),
        "require_used_folds": int(cfg.walk_forward.require_used_folds),
    }

    # --- chronological split of the OOF-train rows ----------------------------
    oof_p = oof.copy()
    tr_days = pd.DatetimeIndex(pd.to_datetime(df.loc[tr, "day"]))
    days_all = tr_days.normalize().to_numpy(dtype="datetime64[ns]")
    unique_days = np.unique(days_all)
    split_at = int(round(cfg.conformal.fit_frac * len(unique_days)))
    fit_days = set(unique_days[:split_at])
    conf_days = set(unique_days[split_at:])
    fit_rows = np.zeros(len(df), dtype=bool)
    fit_rows[tr] = oof_finite[tr] & np.isin(days_all, list(fit_days))
    conf_rows = np.zeros(len(df), dtype=bool)
    conf_rows[tr] = oof_finite[tr] & np.isin(days_all, list(conf_days))
    if int(fit_rows.sum()) < 2 or int(conf_rows.sum()) < 2:
        raise RuntimeError(
            "OOF-train split too small for calibration/conformal: "
            f"fit={int(fit_rows.sum())} conf={int(conf_rows.sum())}")

    # --- calibration (fit subset) --------------------------------------------
    cal_map, global_cal, cal_info = fit_cluster_calibrators(
        oof_p[fit_rows], y[fit_rows], df.loc[fit_rows, cfg.cluster_col],
        cfg.calibration)

    # --- conformal (disjoint subset) -----------------------------------------
    # OOF covers train only; val/test rows have NaN OOF -> calibrate only the
    # finite-OOF rows (the conformal subset is by construction inside them).
    oof_p_cal = np.full(len(df), np.nan, dtype=float)
    oof_p_finite = np.isfinite(oof_p)
    oof_p_cal[oof_p_finite] = apply_cluster_calibrators(
        oof_p[oof_p_finite],
        df.loc[oof_p_finite, cfg.cluster_col].to_numpy(dtype=str),
        cal_map, global_cal)
    if cfg.conformal.score == "abs_diff":
        conf_score_cal = np.abs(
            y[conf_rows].astype(float) - oof_p_cal[conf_rows])
    else:
        conf_score_cal = 1.0 - oof_p_cal[conf_rows]
    q = conformal_quantile(conf_score_cal, cfg.conformal.alpha)
    conformal_info = {
        "alpha": float(cfg.conformal.alpha),
        "score": cfg.conformal.score,
        "fit_frac": float(cfg.conformal.fit_frac),
        "n_fit_rows": int(fit_rows.sum()),
        "n_conformal_rows": int(conf_rows.sum()),
        "quantile": float(q),
        "n_rejected_train": int((conf_score_cal > q).sum()),
    }

    # --- stack score / calibrated prob on all rows ---------------------------
    p_stack_all = apply_weights(X, final_w, cfg.loss)
    p_cal_all = apply_cluster_calibrators(
        p_stack_all, df[cfg.cluster_col].to_numpy(dtype=str), cal_map, global_cal)

    # --- veto terciles (fit subset) ------------------------------------------
    carry_norm = norm.get("carry_norm")
    trend_norm = norm.get("trend_norm")
    if cfg.veto.enabled and (carry_norm is None or trend_norm is None):
        raise ValueError("veto needs 'carry' and 'trend' prior columns in config")
    qc = qt = None
    if cfg.veto.enabled:
        qc, qt = veto_quantiles(
            carry_norm[fit_rows], trend_norm[fit_rows], cfg.veto.tercile_q)
    veto_info = {
        "enabled": bool(cfg.veto.enabled),
        "tercile_q": float(cfg.veto.tercile_q),
        "carry_q": qc, "trend_q": qt,
    }

    # --- conditional returns + threshold on val (protocol, safe to call) ------
    cr = _train_val_conditional_returns(df)
    e1, e0 = float(cr["E_r_given_y1"]), float(cr["E_r_given_y0"])
    val_p_cal = p_cal_all[va]
    thr = select_threshold_v2(
        val_p_cal, y[va], cfg.threshold,
        val_days=df.loc[va, "day"], val_contracts=df.loc[va, "contract_id"],
        c_r_all=df.loc[va, "c_R"], cost_ok_all=df.loc[va, "cost_ok"],
        e1=e1, e0=e0)
    t = thr.threshold
    ev_use_p_min = bool(cfg.threshold.ev_min_p_rule)
    if ev_use_p_min and thr.p_min is not None:
        t = float(thr.p_min)

    # --- decision layers (all segments) ---------------------------------------
    below_threshold = np.zeros(len(df), dtype=bool)
    if t is not None:
        below_threshold = p_cal_all < float(t)
    conf_score = 1.0 - np.clip(p_cal_all, 0.0, 1.0)
    conformal_reject = conf_score > q
    vetoed = np.zeros(len(df), dtype=bool)
    if cfg.veto.enabled and qc is not None and qt is not None:
        vetoed = (
            (~below_threshold) & (~conformal_reject)
            & (carry_norm < qc) & (trend_norm < qt))
    rejected = below_threshold | conformal_reject | vetoed
    if not np.all(np.isfinite(p_cal_all)):
        raise ValueError("stack produced non-finite calibrated probabilities")

    # --- metrics --------------------------------------------------------------
    seg_metrics = segment_calibration(df, p_cal_all)          # no-abstain ECE
    cluster_ece = _cluster_ece(df, p_cal_all, cfg.cluster_col)
    val_metrics = {
        "n_val": int(va.sum()),
        "auc_pr_p_raw": _aucpr(y[va], p_stack_all[va]),
        "auc_pr_p_cal_no_abstain": _aucpr(y[va], p_cal_all[va]),
        "n_rejected_val": int(rejected[va].sum()),
        "n_rejected_val_conformal": int(conformal_reject[va].sum()),
        "n_rejected_val_below_threshold": int(below_threshold[va].sum()),
        "n_rejected_val_veto": int(vetoed[va].sum()),
        "n_val_kept": int((~rejected[va]).sum()),
    }
    te = seg == "test"
    test_power = _test_power(
        df, p_cal_all, rejected, t, cost_ok=df["cost_ok"].to_numpy(dtype=bool),
        va_mask=va, te_mask=te, e1=e1, e0=e0)

    val_baselines = _val_baselines(
        y[va], df.loc[va, "cost_ok"].to_numpy(dtype=bool), cfg.baselines)

    predictions = predictions_frame_v4(
        df, cfg,
        p_raw=p_stack_all, p_cal_no_abstain=p_cal_all,
        conformal_score=conf_score, conformal_reject=conformal_reject,
        below_threshold=below_threshold, vetoed=vetoed, rejected=rejected,
        norm=norm, model_pct=model_pct)

    return FitResultV4(
        feature_names=names, weight_stability=stability,
        oof=oof_metrics, calibration=cal_info, conformal=conformal_info,
        veto=veto_info, threshold_result=thr, conditional_returns=cr,
        segment_metrics=seg_metrics, cluster_ece=cluster_ece,
        val_metrics=val_metrics, val_baselines=val_baselines,
        test_power=test_power, predictions=predictions,
        cost_stats=cost_stats,
        n_base_models=len(cfg.base_model_keys), n_priors=len(cfg.prior_cols),
        run_time_sec=_time.perf_counter() - t0,
        config=cfg.model_dump())


def _cluster_ece(
    df: pd.DataFrame, probs: np.ndarray, cluster_col: str,
) -> dict[str, Any]:
    """ECE per cluster on the (no-abstain) calibrated probabilities."""
    cl = df[cluster_col].astype(str).to_numpy()
    y = pd.to_numeric(df["y"], errors="coerce").to_numpy(dtype=np.int64)
    out: dict[str, Any] = {}
    for c in np.unique(cl):
        m = cl == c
        out[str(c)] = {
            "n": int(m.sum()),
            "n_pos": int((y[m] == 1).sum()),
            "ece": ece(y[m], probs[m]),
            "mean_prob": float(probs[m].mean()),
        }
    out["_overall"] = {"n": int(len(df)), "n_pos": int((y == 1).sum()),
                       "ece": ece(y, probs), "mean_prob": float(probs.mean())}
    return out


def _val_baselines(
    val_y: np.ndarray,
    val_cost_ok: np.ndarray,
    cfg: BaselinesV2Config,
) -> dict[str, Any]:
    """always_long + random@k baselines on the cost-ok val rows (judge T3
    semantics: cost filter before counting)."""
    ok = np.asarray(val_cost_ok, dtype=bool)
    y_ok = np.asarray(val_y, dtype=np.int64)[ok]
    n_ok = int(len(y_ok))
    always = {"n": n_ok,
              "n_pos": int((y_ok == 1).sum()),
              "precision": float((y_ok == 1).mean()) if n_ok else 0.0}
    n_pick = min(int(round(0.025 * len(val_y))), n_ok)
    rand = gbdt_random_precision(y_ok, cfg.random_seeds, n_pick) \
        if n_pick else [{"seed": int(s), "precision": float("nan"), "n_hits": 0}
                        for s in cfg.random_seeds]
    precs = [r["precision"] for r in rand if isinstance(r["precision"], float)
             and math.isfinite(r["precision"])]
    return {
        "always_long": always,
        "random": {"n_pick": n_pick, "seeds": rand,
                   "mean": float(np.mean(precs)) if precs else float("nan"),
                   "std": float(np.std(precs)) if precs else float("nan")},
    }


def gbdt_random_precision(
    val_y: np.ndarray, seeds: Sequence[int], n_select: int,
) -> list[dict[str, Any]]:
    """Random@{n_select} precision on the cost-ok val rows (5 seeds)."""
    y = np.asarray(val_y, dtype=np.int64)
    n = len(y)
    out: list[dict[str, Any]] = []
    for s in seeds:
        rng = np.random.default_rng(int(s))
        pick = rng.choice(n, size=min(n_select, n), replace=False)
        out.append({"seed": int(s),
                    "precision": float((y[pick] == 1).mean()) if len(pick) else 0.0,
                    "n_hits": int((y[pick] == 1).sum())})
    return out


def _test_power(
    df: pd.DataFrame,
    p_cal_all: np.ndarray,
    rejected: np.ndarray,
    threshold: float | None,
    *,
    cost_ok: np.ndarray,
    va_mask: np.ndarray,
    te_mask: np.ndarray,
    e1: float,
    e0: float,
) -> dict[str, Any]:
    """Single-run test power-check (report only; never for selection)."""
    if not int(te_mask.sum()):
        return {"reason": "no_test_rows", "n": 0}
    if threshold is None:
        return {"reason": "no_threshold", "n": int(te_mask.sum())}
    sel = te_mask & (~rejected) & (p_cal_all >= float(threshold))
    n = int(sel.sum())
    hits = int((pd.to_numeric(df["y"], errors="coerce").to_numpy(dtype=np.int64)[sel] == 1).sum())
    days = pd.DatetimeIndex(pd.to_datetime(df.loc[sel, "day"])).normalize()
    months = max(1.0, float(len(np.unique(days))) / 30.44)
    c_med = float(np.median(df.loc[sel, "c_R"].to_numpy(dtype=float))) if n else None
    precision = float(hits / n) if n else 0.0
    ev = ev_score_v4(precision, e1, e0, c_med if c_med is not None else 0.0) \
        if n and c_med is not None else None
    return {
        "n": int(te_mask.sum()),
        "n_selected": n, "n_hits": hits,
        "precision": precision,
        "final_trades_per_month": float(n / months),
        "c_r_median_final": c_med,
        "ev_net": ev,
    }


def ev_score_v4(p: float, e1: float, e0: float, c_median: float) -> float:
    """Honest EV (MED-1) mirror of ``gbdt_v2.ev_score``."""
    return p * e1 - (1.0 - p) * abs(e0) - c_median


__all__ = [
    "ConformalV4Config", "VetoV4Config", "EnsembleV4Config",
    "within_day_pct", "fit_train_median_minmax", "apply_train_median_minmax",
    "stack_matrix", "fit_simplex_weights", "apply_weights", "wfcv_stack",
    "fit_cluster_calibrators", "apply_cluster_calibrators",
    "conformal_quantile", "veto_quantiles", "predictions_frame_v4",
    "StackStability", "FitResultV4", "train_ens_v4",
    "PREDICTIONS_EXTRA_V4", "PREDICTIONS_SCHEMA_V2",
]
