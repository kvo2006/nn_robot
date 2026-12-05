"""D5 -- thin composition helpers for the tail-first TCN (PLAN-20261204 step 3).

The D5 harness reuses the D2/W2 TCN core (``tcn_v3``) and the E1 threshold /
calibration machinery (``gbdt_v2``) and adds two things that the judge needs and
the W2 predictions lacked:

* **c_R_cash emission**: the W0.2/single-source cost model
  (``gbdt_v2.attach_costs_v2`` / ``costs.attach_costs_to_labels``, margin basis,
  ADR-0018) attaches ``c_R``/``c_R_cash``/``cost_ok`` to the dataset; the T0
  ``prediction_frame`` keeps only ``c_R``.  :func:`predictions_frame_d5`
  re-attaches ``c_R_cash`` (per-row, geometry 1.0/1.65/H30) so the judge's
  ``ev_net`` uses ``c_R_cash`` (MED-1 A5 fix) instead of falling back to ``c_R``.
* **split-conformal abstention** (like ``ensemble_v4`` D5): a disjoint conformal
  calibration subset of the OOF-train *days*, ``score = 1 - p_calibrated``,
  level ``1 - alpha``; rows whose score exceeds the ``conformal_quantile``
  threshold on the conformity set are rejected (abstain).  The calibrator is
  fitted on the first ``fit_frac`` of the OOF train days and the conformal set
  is the (disjoint) rest, so the property holds (split-conformal validity).

Pure module: no I/O, no GPU, no network; all functions deterministic (no RNG).
The model / calibration / threshold all live in ``tcn_v3`` + ``gbdt_v2``;
nothing here rewrites the core.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from typing_extensions import Literal

from nn_robot.models.ensemble_v4 import conformal_quantile
from nn_robot.models.gbdt_v2 import PREDICTIONS_SCHEMA_V2, prediction_frame


class ConformalD5Config(BaseModel):
    """Split-conformal abstention layer (mirrors ``ensemble_v4.ConformalV4Config``)."""

    enabled: bool = True
    alpha: float = Field(default=0.10, gt=0.0, lt=1.0)   # level 1 - alpha
    score: Literal["1_minus_p"] = "1_minus_p"
    #: Fraction of the OOF-train *days* (chronological) used to fit the
    #: isotonic calibrator; the remaining days are the **disjoint** conformal
    #: calibration subset (split-conformal validity, ensembles_v4-style).
    fit_frac: float = Field(default=0.5, gt=0.0, lt=1.0)


def conformal_day_split(
    dataset: pd.DataFrame,
    oof_train_rows: Sequence[int],
    finite: Sequence[bool],
    fit_frac: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Chronological split of the finite OOF-train rows by decision day.

    ``oof_train_rows`` are the train-segment dataset row indices; ``finite`` is
    a per-row mask aligned to ``oof_train_rows`` (True = the row got a WFCV OOF
    prediction).  The finite rows' days are sorted and the first ``fit_frac``
    fraction of the *unique days* becomes the calibrator-fit subset, the rest
    the (disjoint) conformal calibration subset.  Returns two arrays of
    **dataset row indices** (``fit_idx``, ``cal_idx``).  Pure / deterministic.
    """
    oof_rows = np.asarray(list(oof_train_rows), dtype=np.int64)
    finite = np.asarray(finite, dtype=bool)
    if len(finite) != len(oof_rows):
        raise ValueError("finite mask must align with oof_train_rows")
    fin_rows = oof_rows[finite]
    if len(fin_rows) < 3:
        raise ValueError(f"too few finite OOF rows for conformal split: {len(fin_rows)}")
    days = pd.DatetimeIndex(
        pd.to_datetime(dataset.iloc[fin_rows]["day"], errors="coerce")).normalize()
    uniq = np.sort(days.unique().to_numpy()) if hasattr(days.unique(), "to_numpy") \
        else np.sort(pd.Index(days.unique()).to_numpy())
    n_cut = int(round(float(fit_frac) * len(uniq)))
    if n_cut < 1 or n_cut >= len(uniq):
        raise ValueError(
            f"conformal fit_frac={fit_frac} on {len(uniq)} OOF days gives an "
            f"empty calibration or conformity subset")
    cut = uniq[n_cut]
    fit_mask = days < cut
    cal_mask = ~fit_mask
    if int(fit_mask.sum()) < 2 or int(cal_mask.sum()) < 1:
        raise ValueError("conformal day split produced a degenerate subset")
    return fin_rows[fit_mask], fin_rows[cal_mask]


def conformal_abstain(
    p_calibrated: Sequence[float],
    cal_rows: Sequence[int],
    alpha: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Conformal abstention mask from the calibration subset.

    ``score = 1 - p_calibrated``; ``q`` = split-conformal quantile of the scores
    on ``cal_rows`` at level ``1 - alpha`` (
    :func:`nn_robot.models.ensemble_v4.conformal_quantile`); a row is rejected
    when its own score ``> q``.  Returns ``(q, score_all, reject_all)`` aligned
    to ``p_calibrated``.  Pure / deterministic.
    """
    p = np.asarray(list(p_calibrated), dtype=float)
    if np.any(~np.isfinite(p)):
        raise ValueError("conformal_abstain needs finite calibrated probs")
    cal_idx = np.asarray(list(cal_rows), dtype=np.int64)
    if len(cal_idx) == 0:
        raise ValueError("conformal calibration subset is empty")
    conf_scores = 1.0 - p[cal_idx]
    q = conformal_quantile(conf_scores, alpha)
    scores_all = 1.0 - p
    reject = scores_all > q
    return float(q), scores_all, reject


def predictions_frame_d5(
    dataset: pd.DataFrame,
    cfg: ConformalD5Config | None,
    *,
    p_raw: Sequence[float],
    p_calibrated: Sequence[float],
    p_std: Sequence[float],
    per_seed: Sequence[Sequence[float]],
    seeds: Sequence[int],
    conformal_score: Sequence[float] | None = None,
    conformal_reject: Sequence[bool] | None = None,
) -> pd.DataFrame:
    """T0 predictions + the D5 diagnostics (deterministic column order).

    Adds over :func:`gbdt_v2.prediction_frame` (which already carries
    ``contract_id/day/segment/p_calibrated/p_raw/y/r_multiple/c_R/cluster``):
    ``p_std``, per-seed ``p_seed_<i>`` (MED-3), ``c_R_cash`` (re-attached from
    the cost-attached ``dataset``, ADR-0018 margin basis -- the judge uses it
    for ``ev_net``), ``conformal_score``/``conformal_reject``.  Rows align
    positionally with ``dataset`` rows (same order as ``prediction_frame``).
    """
    base = prediction_frame(dataset, p_raw, p_calibrated)
    if len(base) != len(dataset):
        raise ValueError("prediction_frame row count != dataset row count")
    out = base.copy()
    p_std_arr = np.asarray(list(p_std), dtype=float)
    if len(p_std_arr) != len(dataset):
        raise ValueError("p_std length mismatch")
    out["p_std"] = p_std_arr
    seeds_list = [int(s) for s in seeds]
    if len(per_seed) != len(seeds_list):
        raise ValueError("per_seed must align with seeds")
    for i, seed in enumerate(seeds_list):
        arr = np.asarray(list(per_seed[i]), dtype=float)
        if len(arr) != len(dataset):
            raise ValueError(f"p_seed_{seed} length mismatch")
        out[f"p_seed_{seed}"] = arr
    if "c_R_cash" not in dataset.columns:
        raise ValueError(
            "c_R_cash missing from dataset (attach_costs_v2 / "
            "attach_costs_to_labels must run first, ADR-0018 margin basis)")
    c_cash = pd.to_numeric(dataset["c_R_cash"], errors="coerce").to_numpy(dtype=float)
    if len(c_cash) != len(dataset):
        raise ValueError("c_R_cash length mismatch")
    out["c_R_cash"] = c_cash
    enabled = bool(cfg.enabled) if cfg is not None else False
    if enabled:
        if conformal_score is None or conformal_reject is None:
            raise ValueError("conformal_score/conformal_reject required when enabled")
        out["conformal_score"] = np.asarray(list(conformal_score), dtype=float)
        out["conformal_reject"] = np.asarray(list(conformal_reject), dtype=bool)

    schema = [*PREDICTIONS_SCHEMA_V2, "p_std", "c_R_cash"]
    schema += [f"p_seed_{s}" for s in seeds_list]
    if enabled:
        schema += ["conformal_score", "conformal_reject"]
    missing = [c for c in schema if c not in out.columns]
    if missing:
        raise ValueError(f"predictions_frame_d5 missing columns {missing}")
    return out[schema].reset_index(drop=True)


def predictions_abstain_variant(
    pred: pd.DataFrame,
    conf_reject: Sequence[bool],
) -> pd.DataFrame:
    """Judge-ready abstain variant: mask rejected rows' ranking scores to 0.0.

    The judge v2 ranks by ``p_raw`` (default) and the threshold protocol needs
    ``p_calibrated`` in [0, 1] while ``average_precision_score`` rejects
    non-finite scores (sklearn ``_assert_all_finite``), so the mask is **0.0**
    (finite, sorts to the bottom of every within-day rank, and is below any
    feasible threshold) -- never ``-inf``/``NaN``.  ``p_raw`` and every
    ``p_seed_<i>`` column are masked so ±conformal compare under the exact same
    judge command; day count / rate are unchanged (rows are kept).  Pure /
    deterministic.
    """
    rej = np.asarray(list(conf_reject), dtype=bool)
    if len(rej) != len(pred):
        raise ValueError("conf_reject must align with pred rows")
    out = pred.copy()
    score_cols = ["p_raw"]
    score_cols += [c for c in out.columns if str(c).startswith("p_seed_")]
    missing = [c for c in score_cols if c not in out.columns]
    if missing and "p_raw" in missing:
        raise ValueError("abstain variant needs a p_raw column")
    out.loc[rej, [c for c in score_cols if c in out.columns]] = 0.0
    return out


__all__ = [
    "ConformalD5Config",
    "conformal_abstain",
    "conformal_day_split",
    "predictions_abstain_variant",
    "predictions_frame_d5",
]
