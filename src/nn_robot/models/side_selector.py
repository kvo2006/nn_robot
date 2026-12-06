"""W2 (PLAN-20261206 SS2): side selector — PIT dynamic long/short choice per pair.

Decision: for each ``(contract_id, day)`` pair choose **long** or **short**.
The target is the *direction of the label race*: on pairs where exactly one
side wins (``d_y != 0``), ``y_side = 1`` means long wins (``d_y == 1``).  The
chosen side minimises the error of picking the winner; the judge
(``scripts/eval_harness.py``) later turns the pair-level confidence into a
rate-capped portfolio (``EV_net``, stress).

Models (pre-registered T-20261206-02, TRIALS.md):

* (a) rule ``sign(carry_rank - 0.5) * sign(vol_adj_trend)`` — classic
  carry-trend combo; **abstains** when the two disagree or either is missing;
* (b) purged walk-forward XGBoost on the 18 PIT drift features
  (:data:`features_drift.DRIFT_RAW_FEATURES`), 7 folds, purge 30 / embargo 5, a
  final fit on all train rows, Platt calibration fit on OOF predictions.

Gate: ``accuracy >= 0.62`` AND day-block 95% CI LB ``>= 0.56`` (<=> ``L_side
>= 1.20x`` = ``2*accuracy``); WFCV ``>= 4/5`` used folds above
``fold_accuracy_floor``; within-day perm-null ``p <= 0.05`` (999); ``>= 5/7``
years ``> 0.55``; judge ``EV_net > 0`` at ``rate >= 7.5/мес`` and stress
``x1.5 > 0``. Partial PASS (0.56-0.62) -> the score becomes a feature in the
W4/W6 stack.

All functions in this module are **pure** (I/O and RNG live in the CLI; RNG is
seeded and passed explicitly). Read-only w.r.t. test (day > 2025-09-26): the
CLI asserts the input frame contains no such rows.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from nn_robot.models.baselines import CalibrationConfig, fit_calibration
from nn_robot.models.gbdt_v2 import WfCvV2Config, wf_cv_folds_v2

SIDE_LONG = 1
SIDE_SHORT = -1
SIDE_ABSTAIN = 0
DECISION_THRESHOLD = 0.5

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class SideSelectorConfig(BaseModel):
    """Hyperparameters of the W2 side GBDT + gate parameters (pinned once)."""

    # purged WFCV geometry (frozen labels ADR-0020: H = 30, embargo as frozen)
    folds: int = 7
    purge_trading_days: int = 30
    embargo_trading_days: int = 5
    min_train_fraction: float = 0.10

    # XGBoost-GPU (deterministic histogram; tiny dataset -> fixed rounds)
    n_estimators: int = 500
    learning_rate: float = 0.05
    max_depth: int = 4
    subsample: float = 0.85
    colsample_bytree: float = 0.85
    min_child_weight: float = 5.0
    reg_lambda: float = 1.0
    max_bin: int = 256
    eval_metric: str = "logloss"
    device: str = "cuda"
    deterministic_histogram: bool = True
    seed: int = 20261206

    calibration: CalibrationConfig = Field(
        default_factory=lambda: CalibrationConfig(method="platt"))

    # gate parameters (pre-registered, TRIALS.md T-20261206-02)
    decision_threshold: float = DECISION_THRESHOLD
    accuracy_target: float = 0.62
    ci_lb_floor: float = 0.56
    fold_accuracy_floor: float = 0.55
    wfcv_n_pass_min: int = 4
    wfcv_n_used_min: int = 5
    year_accuracy_floor: float = 0.55
    min_years_over_floor: int = 5
    year_min_n: int = 20
    null_reps: int = 999
    null_seed: int = 20261206
    maxcell_reps: int = 199
    boot_b: int = 2000
    boot_seed: int = 20261205


# ---------------------------------------------------------------------------
# Targets and decisions (pure)
# ---------------------------------------------------------------------------


def d_y_nonzero(frame_or_dy: Any) -> np.ndarray:
    """Boolean mask of pairs where exactly one side wins (``d_y != 0``)."""
    d = _dy_values(frame_or_dy)
    return (np.abs(d) > 0.0).astype(bool)


def longwin_target(frame_or_dy: Any) -> np.ndarray:
    """Binary target ``y_side = 1`` when long wins (``d_y == 1``), else 0.

    Only defined on ``d_y != 0`` rows; rows with ``d_y == 0`` give 0.
    """
    d = _dy_values(frame_or_dy)
    return (d == 1.0).astype(np.int64)


def _dy_values(frame_or_dy: Any) -> np.ndarray:
    if isinstance(frame_or_dy, pd.DataFrame):
        return pd.to_numeric(frame_or_dy["d_y"], errors="coerce").to_numpy(dtype=float)
    return np.asarray(frame_or_dy, dtype=float)


def side_decision(p: Sequence[float], threshold: float = DECISION_THRESHOLD) -> np.ndarray:
    """Chosen side per pair: long when ``p >= threshold`` else short.

    ``p`` = P(long wins | features). NaN -> short (documented; a NaN raw may
    only appear for missing-rule rows, GBDT never emits NaN).
    """
    arr = pd.to_numeric(pd.Series(p), errors="coerce").to_numpy(dtype=float)
    out = np.where(np.isfinite(arr) & (arr >= threshold), SIDE_LONG, SIDE_SHORT)
    return out.astype(np.int64)


def side_correct(decision: Sequence[int], d_y: Sequence[float]) -> np.ndarray:
    """Per-row correctness of the choice on ``d_y != 0`` rows (masked input).

    ``decision`` and ``d_y`` must be aligned and already restricted to rows
    where exactly one side wins. Correct = ``(chosen long) == (long wins)``.
    """
    dec = np.asarray(decision, dtype=np.float64)
    d = np.asarray(d_y, dtype=np.float64)
    return ((dec == SIDE_LONG) == (d == 1.0)).astype(bool)


def rule_decision(
    frame: pd.DataFrame,
    *,
    carry_col: str = "carry_rank",
    trend_col: str = "vol_adj_trend",
    threshold: float = 0.5,
) -> np.ndarray:
    """Rule (a): ``sign(carry * trend)`` — long/short only when sign agrees.

    ``carry`` = ``carry_rank - threshold`` (cross-sectional rank centred at
    0.5); ``trend`` = ``vol_adj_trend`` (signed ATR units). Returns
    ``{SIDE_LONG, SIDE_SHORT, SIDE_ABSTAIN}`` per row.
    """
    c = pd.to_numeric(frame[carry_col], errors="coerce").to_numpy(dtype=float) - float(threshold)
    t = pd.to_numeric(frame[trend_col], errors="coerce").to_numpy(dtype=float)
    dec = np.zeros(len(frame), dtype=np.int64)
    dec[(c > 0.0) & (t > 0.0)] = SIDE_LONG
    dec[(c < 0.0) & (t < 0.0)] = SIDE_SHORT
    return dec


# ---------------------------------------------------------------------------
# Accuracy / CI / null (pure)
# ---------------------------------------------------------------------------


def accuracy_ci_by_day(
    day: Sequence[Any],
    correct: Sequence[bool],
    n_boot: int = 2000,
    seed: int = 20261205,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Accuracy with a day-block bootstrap CI (resample days, take all rows).

    The day axis is the natural block: pairs of one day share the market and
    the cross-sectional component (plan SS0.4 measured day explains 22% of ``d_y
    variance``). Returns ``accuracy`` / ``ci_lb`` / ``ci_ub`` + bookkeeping.
    """
    if int(n_boot) < 2 or int(n_boot) > 100_000:
        raise ValueError(f"n_boot out of range: {n_boot}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha out of range: {alpha}")
    days = pd.to_datetime(pd.Series(day), errors="coerce").dt.normalize().to_numpy()
    corr = np.asarray(correct, dtype=float)
    if days.ndim != 1 or len(days) != len(corr):
        raise ValueError("day/correct length mismatch")
    finite = ~np.isnat(days) & np.isfinite(corr)
    if not finite.any():
        raise ValueError("no finite day/correct inputs")
    days, corr = days[finite], corr[finite]
    uniq, idx = np.unique(days, return_inverse=True)
    n_day = int(len(uniq))
    n_rows = np.bincount(idx, minlength=n_day).astype(np.float64)
    n_corr = np.bincount(idx, weights=corr, minlength=n_day).astype(np.float64)
    if n_rows.sum() == 0:
        raise ValueError("empty row pool")
    observed = float(n_corr.sum() / n_rows.sum())
    rng = np.random.default_rng(int(seed))
    counts = rng.multinomial(n_day, np.full(n_day, 1.0 / n_day), size=int(n_boot))
    tot_rows = counts @ n_rows
    tot_corr = counts @ n_corr
    with np.errstate(divide="ignore", invalid="ignore"):
        acc = np.where(tot_rows > 0, tot_corr / tot_rows, np.nan)
    lb, ub = (float(v) for v in np.nanpercentile(acc, [100.0 * alpha / 2.0,
                                                      100.0 * (1.0 - alpha / 2.0)]))
    return {
        "accuracy": observed,
        "ci_lb": lb,
        "ci_ub": ub,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "n_days": n_day,
        "n_rows": int(n_rows.sum()),
    }


def _day_groups(days: np.ndarray) -> list[np.ndarray]:
    """Row-index groups per unique day (deterministic order = sorted days)."""
    uniq = np.unique(days)
    return [np.flatnonzero(days == u) for u in uniq]


def _shuffle_within_day(dy: np.ndarray, days: np.ndarray, rng: np.random.Generator) -> None:
    """In-place shuffle of ``dy`` so each day's values are re-ordered internally."""
    for g in _day_groups(days):
        if len(g) > 1:
            dy[g] = rng.permutation(dy[g])


def null_accuracy_within_day(
    day: Sequence[Any],
    decision: Sequence[int],
    d_y: Sequence[float],
    *,
    dy_mask: Sequence[bool],
    n_perm: int = 999,
    seed: int = 20261206,
) -> dict[str, Any]:
    """Permutation null: shuffle the winning side ``within each day``.

    Keeps the decision and the day structure fixed; only the identity of the
    winning side is reshuffled inside a day, so the null accuracy is 0.5 and
    any above-chance order inside the day is destroyed. ``dy_mask`` selects the
    ``d_y != 0`` rows over which accuracy is measured. Returns ``observed``,
    null mean/std and the conservative ``p = (>=observed + 1)/(n_perm + 1)``.
    """
    dm = np.asarray(dy_mask, dtype=bool)
    if int(dm.sum()) == 0:
        raise ValueError("dy_mask selects no rows")
    days = pd.to_datetime(pd.Series(day), errors="coerce").dt.normalize().to_numpy()[dm]
    if np.isnat(days).any():
        raise ValueError("day contains NaT; build the within-day null only on valid ISO days")
    dec = np.asarray(decision, dtype=np.int64)[dm]
    dy_orig = np.asarray(d_y, dtype=float)[dm]
    correct = ((dec == SIDE_LONG) == (dy_orig == 1.0)).astype(float)
    observed = float(correct.mean())
    rng = np.random.default_rng(int(seed))
    nulls = np.empty(int(n_perm), dtype=float)
    dy = dy_orig.copy()
    for k in range(int(n_perm)):
        _shuffle_within_day(dy, days, rng)
        nulls[k] = float(((dec == SIDE_LONG) == (dy == 1.0)).mean())
    p = (float(np.sum(nulls >= observed)) + 1.0) / (int(n_perm) + 1.0)
    return {
        "observed": observed,
        "null_mean": float(nulls.mean()),
        "null_std": float(nulls.std(ddof=0)),
        "null_max": float(nulls.max()),
        "p": p,
        "n_perm": int(n_perm),
        "seed": int(seed),
    }


def maxcell_accuracy_null(
    day: Sequence[Any],
    asset: Sequence[Any],
    decision: Sequence[int],
    d_y: Sequence[float],
    *,
    dy_mask: Sequence[bool],
    min_cell_n: int = 50,
    n_perm: int = 199,
    seed: int = 20261206,
) -> dict[str, Any]:
    """Max-cell permutation null over the within-day shuffle.

    Observed statistic = the largest per-asset accuracy (over ``d_y != 0``
    rows, on assets with at least ``min_cell_n`` dy-rows); a large max cell can
    be a multiple-comparison artefact, so it is matched against the *same*
    statistic under the within-day label shuffle (:func:`null_accuracy_within_day`).
    Returns observed max-cell, the cell that produced it, null distribution of
    the max and the conservative ``p``. ``asset`` must be a string-like column.
    """
    dm = np.asarray(dy_mask, dtype=bool)
    if int(dm.sum()) == 0:
        raise ValueError("dy_mask selects no rows")
    days = pd.to_datetime(pd.Series(day), errors="coerce").dt.normalize().to_numpy()[dm]
    if np.isnat(days).any():
        raise ValueError("day contains NaT; build the max-cell null only on valid ISO days")
    dec = np.asarray(decision, dtype=np.int64)[dm]
    dy_orig = np.asarray(d_y, dtype=float)[dm]
    asset = np.asarray(asset, dtype=object)[dm]

    def stat(dy: np.ndarray) -> tuple[float, Any]:
        rows = ((dec == SIDE_LONG) == (dy == 1.0)).astype(float)
        best_acc, best_cell = float("nan"), None
        for a in pd.unique(pd.Series(asset)):
            m = asset == a
            if int(m.sum()) < int(min_cell_n):
                continue
            acc = float(rows[m].mean())
            if not np.isfinite(best_acc) or acc > best_acc:
                best_acc, best_cell = acc, a
        if best_cell is None:
            raise ValueError(f"no asset cell with >= min_cell_n={min_cell_n} dy-rows")
        return best_acc, best_cell

    observed, obs_cell = stat(dy_orig)
    rng = np.random.default_rng(int(seed))
    nulls = np.empty(int(n_perm), dtype=float)
    dy = dy_orig.copy()
    for k in range(int(n_perm)):
        _shuffle_within_day(dy, days, rng)
        v, _ = stat(dy)
        nulls[k] = v
    p = (float(np.sum(nulls >= observed)) + 1.0) / (int(n_perm) + 1.0)
    return {
        "observed": observed,
        "max_cell": None if obs_cell is None else str(obs_cell),
        "null_mean": float(nulls.mean()),
        "null_std": float(nulls.std(ddof=0)),
        "null_max": float(nulls.max()),
        "p": p,
        "n_perm": int(n_perm),
        "min_cell_n": int(min_cell_n),
        "seed": int(seed),
    }


def accuracy_by_year(
    frame: pd.DataFrame,
    p_cal: Sequence[float],
    *,
    feature_denom: str,
    threshold: float = DECISION_THRESHOLD,
    min_n: int = 20,
) -> pd.DataFrame:
    """Per-calendar-year accuracy of a chosen-side map over ``d_y != 0`` rows.

    ``feature_denom`` labels the origin of ``p_cal`` (e.g. ``'oof'`` for train
    years scored by WFCV fold models, ``'holdout'`` for val scored by the final
    fit) and is echoed as ``p_origin``. Rows with NaN ``p_cal`` are skipped
    (warm-up prefix), reported as ``n_skipped``.
    """
    dy = (np.abs(pd.to_numeric(frame["d_y"], errors="coerce").to_numpy(dtype=float)) > 0.0)
    yr = frame["year"].astype(str).to_numpy()
    p = pd.to_numeric(pd.Series(p_cal), errors="coerce").to_numpy(dtype=float)
    d = pd.to_numeric(frame["d_y"], errors="coerce").to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    for y in sorted(pd.unique(yr)):
        m = dy & (yr == y) & np.isfinite(p)
        if m.sum() == 0:
            continue
        dec = side_decision(p[m], threshold=threshold)
        corr = side_correct(dec, d[m])
        rows.append({
            "year": str(y),
            "n": int(m.sum()),
            "base": float((d[m] == 1.0).mean()),
            "accuracy": float(corr.mean()),
            "over_floor": bool(float(corr.mean()) > float(threshold)),
            "p_origin": str(feature_denom),
        })
    if not rows:
        raise ValueError("no d_y != 0 rows with finite p_cal for year table")
    out = pd.DataFrame(rows).sort_values("year").reset_index(drop=True)
    out["adequate_n"] = out["n"] >= int(min_n)
    return out


# ---------------------------------------------------------------------------
# Purged WFCV + calibration (pure fit/predict helpers)
# ---------------------------------------------------------------------------


def cuda_available_xgb() -> bool:
    """Best-effort CUDA availability check for xgboost (returns False on any error).

    Fail-closed: if ``xgb.device_count`` is unavailable we return False rather
    than silently assuming CUDA exists (RULES 6: no silent CPU fallback)."""
    import xgboost as xgb

    try:
        if hasattr(xgb, "device_count"):
            return bool(xgb.device_count(xgb.DEVICE_CUDA) > 0)
        return False  # fail-closed; the fitting call will raise as desired
    except Exception:
        return False


def _fit_xgb(frame: pd.DataFrame, cfg: SideSelectorConfig, feature_columns: Sequence[str]):
    """Deterministic XGBoost-GPU classifier on ``frame[feature_columns] -> longwin``."""
    import xgboost as xgb

    if cfg.device.startswith("cuda") and not cuda_available_xgb():
        raise RuntimeError(
            "side-selector XGBoost device='cuda' requested but CUDA unavailable; "
            "refusing silent CPU fallback (RULES 6)")
    X = frame[list(feature_columns)]
    y = longwin_target(frame)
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


def _predict_xgb(model: Any, frame: pd.DataFrame, feature_columns: Sequence[str]) -> np.ndarray:
    X = frame[list(feature_columns)]
    return model.predict_proba(X)[:, 1].astype(np.float64)


def wfcv_side(
    dataset: pd.DataFrame,
    cfg: SideSelectorConfig,
    feature_columns: Sequence[str],
) -> dict[str, Any]:
    """Purged walk-forward 7-fold WFCV of the side GBDT on the train segment.

    Uses the project's expanding purged geometry (:func:`wf_cv_folds_v2`, needs
    ``t1_day``). Each used fold fits on its purged train ``d_y != 0`` rows and
    is evaluated on its embargoed eval ``d_y != 0`` rows (accuracy at the
    0.5 decision). Returns ``oof_p`` (P(long wins) per row, NaN for rows never
    evaluated) and per-fold result rows.
    """
    dy = d_y_nonzero(dataset)
    wf = WfCvV2Config(
        folds=int(cfg.folds),
        purge_trading_days=int(cfg.purge_trading_days),
        embargo_trading_days=int(cfg.embargo_trading_days),
        min_train_fraction=float(cfg.min_train_fraction),
    )
    folds = wf_cv_folds_v2(dataset, wf)
    oof = np.full(len(dataset), np.nan, dtype=np.float64)
    fold_rows: list[dict[str, Any]] = []
    d = _dy_values(dataset)
    for tr_mask, ev_mask, info in folds:
        row: dict[str, Any] = dict(info)
        if not row["used"]:
            row.update(accuracy=float("nan"), base=float("nan"),
                       n_eval_dy=0, oof_rows=0)
            fold_rows.append(row)
            continue
        tr = tr_mask & dy
        ev = ev_mask & dy
        if int(tr.sum()) < 2 or int(ev.sum()) < 2:
            row["used"] = False
            row["reason"] = "too_few_dy_rows"
            row.update(accuracy=float("nan"), base=float("nan"),
                       n_eval_dy=0, oof_rows=0)
            fold_rows.append(row)
            continue
        model = _fit_xgb(dataset.loc[tr], cfg, feature_columns)
        p = _predict_xgb(model, dataset.loc[ev], feature_columns)
        oof[np.flatnonzero(ev)] = p
        dec = side_decision(p, threshold=cfg.decision_threshold)
        corr = side_correct(dec, d[ev])
        row.update(
            accuracy=float(corr.mean()),
            base=float((d[ev] == 1.0).mean()),
            n_eval_dy=int(ev.sum()),
            oof_rows=int(ev.sum()),
        )
        fold_rows.append(row)
    return {"oof_p": oof, "folds": fold_rows}


def wfcv_summary(folds: Sequence[dict[str, Any]], cfg: SideSelectorConfig) -> dict[str, Any]:
    """Collapse ``wfcv_side`` fold rows into the gate summary (>= 4/5 used)."""
    used = [r for r in folds if r.get("used")]
    n_used = len(used)
    accs = [float(r["accuracy"]) for r in used if np.isfinite(r["accuracy"])]
    n_pass = int(sum(a > float(cfg.fold_accuracy_floor) for a in accs))
    frac = (n_pass / n_used) if n_used else 0.0
    return {
        "n_used": n_used,
        "n_folds_configured": len(folds),
        "n_pass": n_pass,
        "pass_fraction": frac,
        "fold_accuracy_floor": float(cfg.fold_accuracy_floor),
        "gate_ok": bool(n_used >= int(cfg.wfcv_n_used_min)
                        and n_pass >= int(cfg.wfcv_n_pass_min)
                        and frac >= 4.0 / 5.0),
        "fold_accuracies": [float(a) for a in accs],
        "reasons": {r["fold"]: r.get("reason") for r in folds if not r.get("used")},
    }


# ---------------------------------------------------------------------------
# Judge-ready predictions frame (pure)
# ---------------------------------------------------------------------------


PREDICTION_COLS = [
    "contract_id", "day", "segment",
    "p_calibrated", "p_raw",
    "y", "r_multiple", "c_R", "cluster",
]

SIDE_PREDICTIONS_SCHEMA: list[str] = list(PREDICTION_COLS) + ["t1_ts", "c_R_cash", "side"]


def side_chosen_columns(
    pairs: pd.DataFrame,
    decision: Sequence[int],
) -> np.ndarray:
    """Column selector per row: 0 -> long source, 1 -> short source.

    ``pairs`` must carry both sides' outcome columns with suffixes
    ``_long``/``_short`` (e.g. ``y_long``/``y_short``, ``r_long``/``r_short``,
    ``t1_long``/``t1_short``, ``entry_long``/``entry_short``...). Returns a
    bool array ``is_short`` aligned to ``pairs`` rows (used for ``np.where``).
    """
    dec = np.asarray(decision, dtype=np.int64)
    if len(dec) != len(pairs):
        raise ValueError("decision length != pairs rows")
    known = {SIDE_LONG, SIDE_SHORT}
    if not set(np.unique(dec)).issubset(known):
        raise ValueError(f"side_decision may only produce {sorted(known)}")
    return dec == SIDE_SHORT


def build_side_predictions(
    pairs: pd.DataFrame,
    *,
    p_raw: Sequence[float],
    p_calibrated: Sequence[float],
) -> pd.DataFrame:
    """Judge-ready ``predictions.parquet`` for the side selector.

    ``pairs`` must carry: ``contract_id, day, segment, asset`` and, per both
    sides, ``y_<side>, r_<side>, t1_ts_<side>, c_R, c_R_cash`` (the latter two
    shared across sides -- symmetric geometry, attach once). Score = confidence
    in the *chosen* side: ``max(p, 1-p)``, so the judge ranks by how sure we
    are about the pick regardless of direction. ``y``/``r_multiple``/
    ``t1_ts`` are taken from the chosen side. Schema: canonical 9 columns (in
    order) + ``t1_ts``/``c_R_cash``/``side`` extras (judge tolerates extras).

    ``day`` is emitted as tz-naive ``datetime64[ns]`` at midnight, matching the
    canonical judge contract (all verified prediction frames store ns-days).
    The judge's ``_union_day_rank`` assumes both ``day`` and ``t1_ts``
    normalize to nanosecond int64; a string ``day`` column would parse to
    ``datetime64[us]`` in pandas>=3 and put the two axes on different scales
    (disjoint ranks - the portfolio would see every slot as perpetually
    occupied). Normalising here at the single choke point keeps the frame
    canonical regardless of how the caller built ``pairs``.
    """
    day_idx = pd.DatetimeIndex(pd.to_datetime(pairs["day"], errors="coerce"))
    if day_idx.tz is not None:
        day_idx = day_idx.tz_convert("UTC").tz_localize(None)
    day_ns = day_idx.normalize().to_numpy(dtype="datetime64[ns]")
    p0 = pd.to_numeric(pd.Series(p_raw), errors="coerce").to_numpy(dtype=float)
    p1 = pd.to_numeric(pd.Series(p_calibrated), errors="coerce").to_numpy(dtype=float)
    if len(p0) != len(pairs) or len(p1) != len(pairs):
        raise ValueError("p_raw/p_calibrated length != pairs rows")
    if np.any(~np.isfinite(p1)):
        raise ValueError("p_calibrated must be finite for every pair")
    is_short = side_chosen_columns(pairs, side_decision(p1, threshold=DECISION_THRESHOLD))
    need = {"contract_id", "day", "segment", "asset",
            "y_long", "y_short", "r_long", "r_short",
            "t1_ts_long", "t1_ts_short", "c_R", "c_R_cash"}
    missing = need - set(pairs.columns)
    if missing:
        raise ValueError(f"pairs missing columns: {sorted(missing)}")

    def pick(long_col: str, short_col: str) -> np.ndarray:
        lo = pd.to_numeric(pairs[long_col], errors="coerce").to_numpy(dtype=float)
        sh = pd.to_numeric(pairs[short_col], errors="coerce").to_numpy(dtype=float)
        return np.where(is_short, sh, lo)

    def pick_ts(long_col: str, short_col: str) -> np.ndarray:
        def norm(col: str) -> np.ndarray:
            idx = pd.DatetimeIndex(pd.to_datetime(pairs[col], errors="coerce"))
            if idx.tz is not None:
                idx = idx.tz_convert("UTC").tz_localize(None)
            return idx.normalize().to_numpy(dtype="datetime64[ns]")
        lo = norm(long_col)
        sh = norm(short_col)
        return np.where(is_short, sh.astype("datetime64[ns]"), lo).astype("datetime64[ns]")

    out = pd.DataFrame({
        "contract_id": pairs["contract_id"].astype(str),
        "day": day_ns,
        "segment": pairs["segment"].astype(str),
        "p_calibrated": np.maximum(p1, 1.0 - p1),
        "p_raw": np.maximum(p0, 1.0 - p0),
        "y": pick("y_long", "y_short").astype(np.int64),
        "r_multiple": pick("r_long", "r_short"),
        "c_R": pairs["c_R"].to_numpy(dtype=float),
        "cluster": pairs["asset"].astype(str),
        "t1_ts": pick_ts("t1_ts_long", "t1_ts_short"),
        "c_R_cash": pairs["c_R_cash"].to_numpy(dtype=float),
        "side": np.where(is_short, SIDE_SHORT, SIDE_LONG).astype(np.int64),
    })
    return out[list(SIDE_PREDICTIONS_SCHEMA)].reset_index(drop=True)


__all__ = [
    "SIDE_LONG", "SIDE_SHORT", "SIDE_ABSTAIN", "DECISION_THRESHOLD",
    "SideSelectorConfig", "PREDICTION_COLS", "SIDE_PREDICTIONS_SCHEMA",
    "d_y_nonzero", "longwin_target", "side_decision", "side_correct",
    "rule_decision", "accuracy_ci_by_day", "null_accuracy_within_day",
    "maxcell_accuracy_null", "accuracy_by_year", "wfcv_side", "wfcv_summary", "side_chosen_columns",
    "build_side_predictions",
]
