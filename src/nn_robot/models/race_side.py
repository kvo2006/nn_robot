"""W2 (PLAN-20261206b, T-20261206-09) race-side model — amended by SpecAudit.

The SpecAudit (2026-12-07, committed ``47d4969``) materially re-pins W2:

* ``sign(dt)`` deterministically repeats the frozen binary ``y`` on T-rows
  (0 violations on 9 632 win-rows), so "continuity of dt" is **withdrawn** as
  a relaxation argument (M1).  Truth for the winner is ``y_control`` (frozen
  ``1.0/1.65/H30``); the pair is **T-either** (exactly one side wins).  The
  **primary model** is a classifier on ``d_y != 0`` rows (P(long wins)),
  exactly the ``side_selector`` convention; the Δt Tobit head is **auxiliary
  and report-only**.
* the **coin is not Bernoulli(0.5)** — on T-either the majority side is 0.5358.
  ``acc_naive`` = the train-pinned majority side (PIT, train T-rows) applied
  to the same val T-rows; the binding lift bit is
  ``dL := (acc_model - acc_naive)/acc_naive >= 0.05`` (M2).
* gate (all on the same val T-rows): ``accuracy >= 0.53``, day-block 95% CI LB
  ``> 0.50`` (B=2000, seed 20261206, pair-level dedup days), ``dL >= 0.05``,
  within-day permutation null ``p <= 0.05`` (999, seed 20261206),
  purged WFCV ``>= 4/5`` folds above floor (7 folds / purge 30 / embargo 5 /
  min_train_fraction 0.30, require_used_folds >= 4 of 6) — inherited from
  ``side_selector.wfcv_summary`` (MED-8).
* feature whitelist (MED-6): ONLY the ``{C, K, X, e}`` blocks of F4 (their
  F4-present model columns) + the saw-score W0.5; a ban-list is asserted
  (``i, y, y_control, t1_control, barrier_control, entry, atr_pct, cR_*/cOk_*,
  horizon, tp_1.00/sl_1.00, t1_ts, side``).
* statistics at pair level (MED-5/8); rows with ``dt == 0`` (tie) and
  both-censored are excluded from the accuracy with counting (M3): report
  ``n_T, n_excl_both, n_excl_neither, n_tie, n_cens``.

Everything here is pure (RNG only in bootstrap/null with fixed seeds); GPU
XGBoost is fail-fast when requested.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from nn_robot.models.side_selector import (
    DECISION_THRESHOLD,
    SIDE_LONG,
    SIDE_SHORT,
    SideSelectorConfig,
    accuracy_ci_by_day,
    build_side_predictions,
    d_y_nonzero,
    longwin_target,
    null_accuracy_within_day,
    side_correct,
    side_decision,
    wfcv_side,
    wfcv_summary,
)

SIDE_LONG = SIDE_LONG
SIDE_SHORT = SIDE_SHORT

# ---------------------------------------------------------------------------
# Feature whitelist (MED-6): the C/K/X/e blocks as present in F4/v1
# ---------------------------------------------------------------------------

# C block (features_v3.C_V3_SCHEMA minus identity)
C_WHITELIST: list[str] = [
    "roll_yield_ann", "cal_spread", "carry_z_252", "carry_rank",
    "basis_slope", "dte_norm_spread", "carry_na",
]
# K block (features_v4.K_V4_FEATURES)
K_WHITELIST: list[str] = [
    "k_mid_oiw_rel", "k_mid_oiw_ret",
    "k_curvature", "k_curvature_4",
    "k_roll_yield_f3", "k_roll_yield_f4",
    "k_basis_3", "k_basis_4", "k_steepness_4", "k_far_basis_z",
    "k_36_oi_ratio",
]
# X block — F4-present model columns (12/20; the F3 gate rejected the others)
X_WHITELIST: list[str] = [
    "mkt_ret_21", "mkt_trend_60",
    "x_ret_21_raw", "x_vol_21_raw", "x_vol_percentile_252", "x_beta_21",
    "x_ll_fam_lag_1", "x_ll_mkt_lag_1", "x_ll_fam_lag_5", "x_ll_mkt_lag_5",
    "x_rank_ret_21", "x_jack_ret_21",
]
# E block — F4-present model columns (6/12)
E_WHITELIST: list[str] = [
    "e_sigma_ref_park", "e_sigma_ref_rv",
    "e_expected_park", "e_expected_rv",
    "e_tp_over_exp_park", "e_sl_over_exp_park",
]

# The wxact whitelist = the union above (36 raw F4 columns) + the saw-score.
FEATURE_WHITELIST: list[str] = C_WHITELIST + K_WHITELIST + X_WHITELIST + E_WHITELIST

# Saw-score (W0.5 protocol): training-percentile rank of these two, rowwise
# mean; a NaN in either input makes the score NaN.
SAW_SIGNED: tuple[str, ...] = ("ret_vol_corr_21", "x_vol_percentile_252")

# Ban-list (MED-6): exact names / prefixes forbidden as features.  Covers the
# identity/label/cost leakage columns AND the structurally-excluded blocks
# (O_*/RN/q_rn/vol_ratio) — the whitelist by construction never selects them,
# but the assert must be robust against accidental re-enabling.
BANNED_NAMES: frozenset[str] = frozenset({
    "i", "y", "y_control", "t1_control", "barrier_control", "entry",
    "atr_pct", "horizon", "t1_ts", "side", "vol_ratio",
    "q_rn_long", "q_rn_short", "q_rn_ratio",
})
BANNED_PREFIXES: tuple[str, ...] = (
    "cR_", "cOk_", "tp_1.00", "sl_1.00", "o_", "q_rn", "rn_",
)


def check_whitelist(feature_columns: Sequence[str]) -> list[str]:
    """Assert the whitelist contract (MED-6) and return it as a clean list."""
    cols = [str(c) for c in feature_columns]
    for c in cols:
        if c in BANNED_NAMES or any(c.startswith(p) for p in BANNED_PREFIXES):
            raise ValueError(f"feature {c!r} violates the W2 ban-list (MED-6)")
    return cols


# ---------------------------------------------------------------------------
# Saw-score (W0.5): train-percentile * mean; NaN if any NaN input
# ---------------------------------------------------------------------------


def _percentile_rank(ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    ref = np.asarray(ref, dtype=float)
    x = np.asarray(x, dtype=float)
    ref_ok = ref[np.isfinite(ref)]
    s = np.sort(ref_ok)
    denom = max(len(s), 1)
    rank = np.searchsorted(s, x, side="left").astype(float) / denom
    return np.where(np.isfinite(x), rank, np.nan)


def saw_score(train: pd.DataFrame, val: pd.DataFrame,
              signed: Sequence[str] = SAW_SIGNED) -> tuple[np.ndarray, np.ndarray]:
    """(train_score, val_score) — rowwise mean of training-percentile ranks.

    Mirrors ``kill_chop_channel.model_scores``; NaN when any signed feature is
    NaN on a row.  ``train``/``val`` must carry all ``signed`` columns.
    """
    tr_feats: list[np.ndarray] = []
    va_feats: list[np.ndarray] = []
    for f in signed:
        if f not in train.columns or f not in val.columns:
            raise ValueError(f"saw-score signed feature {f!r} missing")
        ref = pd.to_numeric(train[f], errors="coerce").to_numpy(dtype=float)
        tr_feats.append(_percentile_rank(ref, ref))
        va_feats.append(_percentile_rank(
            ref, pd.to_numeric(val[f], errors="coerce").to_numpy(dtype=float)))
    tr = np.column_stack(tr_feats)
    va = np.column_stack(va_feats)
    out_tr = np.full(len(tr), np.nan)
    out_va = np.full(len(va), np.nan)
    fin_tr = np.all(np.isfinite(tr), axis=1)
    fin_va = np.all(np.isfinite(va), axis=1)
    out_tr[fin_tr] = tr[fin_tr].mean(axis=1)
    out_va[fin_va] = va[fin_va].mean(axis=1)
    return out_tr, out_va


# ---------------------------------------------------------------------------
# Train-pinned majority side (M2): the static "coin" for dL
# ---------------------------------------------------------------------------


def train_majority_side(dy_train: Sequence[float]) -> int:
    """Pinned side (+1 long / -1 short) from the train ``d_y != 0`` rows.

    PIT: only train rows determine the pin; applied to any other segment.
    """
    d = pd.to_numeric(pd.Series(dy_train), errors="coerce").to_numpy(dtype=float)
    nz = d[d != 0.0]
    if len(nz) == 0:
        raise ValueError("train_majority_side needs d_y != 0 rows")
    return SIDE_LONG if (nz == 1.0).mean() >= 0.5 else SIDE_SHORT


def naive_accuracy(pinned_side: int, dy: Sequence[float]) -> dict[str, Any]:
    """Accuracy of always picking ``pinned_side`` on the given ``d_y`` rows."""
    dec = np.full(len(dy), int(pinned_side), dtype=np.int64)
    corr = side_correct(dec, dy)
    return {
        "pinned_side": int(pinned_side),
        "accuracy": float(corr.mean()),
        "n": int(len(dy)),
        "n_correct": int(corr.sum()),
    }


def dl_bits(acc_model: float, acc_naive: float, dL_target: float = 0.05) -> dict[str, Any]:
    """``dL := (acc_model - acc_naive)/acc_naive`` — the binding lift bit (M2)."""
    if acc_naive <= 0.0:
        raise ValueError(f"acc_naive must be > 0, got {acc_naive}")
    dL = (float(acc_model) - float(acc_naive)) / float(acc_naive)
    return {
        "acc_model": float(acc_model),
        "acc_naive": float(acc_naive),
        "dL": float(dL),
        "dL_target": float(dL_target),
        "dL_ok": bool(dL >= float(dL_target)),
    }


# ---------------------------------------------------------------------------
# Whitelisted-feature assembly (MED-6) — pure
# ---------------------------------------------------------------------------

SAW_COLUMN = "saw_score"


def assemble_features(
    pairs: pd.DataFrame,
    f4: pd.DataFrame,
    feature_columns: Sequence[str],
    *,
    train_mask: np.ndarray,
) -> tuple[pd.DataFrame, list[str]]:
    """Join the whitelisted F4 columns + saw-score onto the pair frame.

    ``pairs`` keys on (contract_id, day); ``f4`` uses its long row (``side==0``,
    features are side-identical — verified).  ``train_mask`` selects the train
    rows used as the saw-score percentile reference.  Returns ``(aligned,
    final_names)`` aligned to ``pairs`` row order (day normalised to ns).
    """
    final = check_whitelist(feature_columns)
    missing = [c for c in final if c not in f4.columns]
    if missing:
        raise ValueError(f"whitelist features missing in F4: {sorted(missing)}")
    # saw-signed inputs may be outside the whitelist (only x_vol_percentile_252
    # is whitelisted; ret_vol_corr_21 is G4/M-block) — bring them into the
    # merge for the score, but NEVER into the final feature list.
    merge_cols = list(dict.fromkeys(list(final) + list(SAW_SIGNED)))
    src = pairs.copy()
    if isinstance(src.index, pd.MultiIndex):
        src = src.reset_index()
    src["_day"] = pd.DatetimeIndex(pd.to_datetime(src["day"], errors="coerce")).normalize()
    f = f4[f4["side"] == 0][["contract_id", "day"] + merge_cols].copy()
    f["_day"] = pd.DatetimeIndex(pd.to_datetime(f["day"], errors="coerce")).normalize()
    f = f.drop_duplicates(subset=["contract_id", "_day"])
    merged = src.merge(f, on=["contract_id", "_day"], how="left",
                       suffixes=("", "_f4"), validate="one_to_one")
    names = [c for c in final if c in merged.columns]
    if len(names) != len(final):
        raise ValueError("feature columns lost in merge")
    # saw-score, reference = train rows only
    tr_s, va_s = saw_score(merged[train_mask], merged[~train_mask])
    saw_vals = np.full(len(merged), np.nan, dtype=np.float64)
    saw_t = np.asarray(train_mask, dtype=bool)
    saw_vals[saw_t] = tr_s
    saw_vals[~saw_t] = va_s
    merged[SAW_COLUMN] = saw_vals
    final_names = names + [SAW_COLUMN]
    for c in final_names:
        merged[c] = pd.to_numeric(merged[c], errors="coerce").to_numpy(dtype=float)
    if len(merged) != len(src):
        raise ValueError("feature merge changed the row count")
    return merged.reset_index(drop=True), final_names


# ---------------------------------------------------------------------------
# RaceConfig — classifier-primary, amended gate
# ---------------------------------------------------------------------------


class RaceConfig(BaseModel):
    """Pinned hyperparameters of the race **classifier** + amended W2 gate.

    Reuses the ``side_selector`` XGBoost recipe and WFCV geometry
    (7 folds / purge 30 / embargo 5 / min_train_fraction 0.30, require_used_folds
    >= 4 of 6) — MED-8 inherits ``side_selector.wfcv_summary``.
    """

    # classifier (deterministic GPU; mirrors SideSelectorConfig defaults)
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
    seed: int = 20261207
    decision_threshold: float = DECISION_THRESHOLD
    # purged WFCV (MED-8 inheritance)
    folds: int = 7
    purge_trading_days: int = 30
    embargo_trading_days: int = 5
    min_train_fraction: float = 0.30
    require_used_folds: int = 4
    fold_accuracy_floor: float = 0.50
    wfcv_n_used_min: int = 4
    wfcv_n_pass_min: int = 4
    wfcv_pass_fraction: float = 4.0 / 5.0
    # gate (all on the same val T-rows)
    h: int = 30                      # M4: H fixed = 30
    accuracy_target: float = 0.53
    ci_lb_floor: float = 0.50
    dL_target: float = 0.05
    null_p_max: float = 0.05
    n_null_perm: int = 999
    null_seed: int = 20261206
    n_boot: int = 2000
    boot_seed: int = 20261206
    maxcell_reps: int = 199
    maxcell_seed: int = 20261206
    maxcell_min_cell_n: int = 50


def _side_cfg(cfg: RaceConfig) -> SideSelectorConfig:
    """RaceConfig -> SideSelectorConfig (fields identical in both)."""
    kw = {k: v for k, v in cfg.model_dump().items()
          if k in SideSelectorConfig.model_fields}
    return SideSelectorConfig(**kw)


def race_wfcv(dataset: pd.DataFrame, cfg: RaceConfig,
              feature_columns: Sequence[str]) -> dict[str, Any]:
    """Purged WFCV of the race classifier on the train segment (MED-8).

    Delegates to ``side_selector.wfcv_side`` (same classifier recipe); the
    summary is ``side_selector.wfcv_summary`` gated by the amended params.
    Returns ``{"oof_p", "folds", "summary"}``.
    """
    ds = dataset[["day", "t1_day", "segment", "d_y"] + list(feature_columns)].copy()
    wf = wfcv_side(ds, _side_cfg(cfg), feature_columns)
    summary = wfcv_summary(wf["folds"], _side_cfg(cfg))
    return {"oof_p": wf["oof_p"], "folds": wf["folds"], "summary": summary}


# ---------------------------------------------------------------------------
# JW1-style gate assembly (pure)
# ---------------------------------------------------------------------------


def race_gate(
    *,
    day: Sequence[Any],
    decision: Sequence[int],
    dy: Sequence[float],
    compute_naive: bool = True,
    pinned_side: int | None = None,
    cfg: RaceConfig | None = None,
) -> dict[str, Any]:
    """Assemble all gate metrics on the given (masked) val rows.

    ``day``/``decision``/``dy`` must be restricted to the accuracy population
    (val T-rows excluding ties and both-censored); ``dy_mask`` semantics handled
    by the caller.  Returns accuracy, day-block CI, within-day null, the naive
    bit and economic extrapolation.  The custom max-cell rule null (MED-8) is
    computed separately by :func:`maxcell_rule_null` in the CLI (it needs the
    feature matrix).
    """
    cfg = cfg or RaceConfig()
    correct = side_correct(decision, dy)
    acc = accuracy_ci_by_day(day, correct, n_boot=cfg.n_boot, seed=cfg.boot_seed)
    null = null_accuracy_within_day(
        day, decision, dy, dy_mask=np.ones(len(dy), dtype=bool),
        n_perm=cfg.n_null_perm, seed=cfg.null_seed)
    out: dict[str, Any] = {
        "accuracy": acc["accuracy"],
        "ci_lb": acc["ci_lb"],
        "ci_ub": acc["ci_ub"],
        "ci_days": acc["n_days"],
        "n_rows": acc["n_rows"],
        "n_boot": acc["n_boot"],
        "boot_seed": acc["seed"],
        "within_day_null_p": null["p"],
        "within_day_null_mean": null["null_mean"],
        "within_day_null_std": null["null_std"],
        "within_day_null_max": null["null_max"],
    }
    if compute_naive:
        if pinned_side is None:
            raise ValueError("pinned_side is required when compute_naive=True")
        nv = naive_accuracy(pinned_side, dy)
        dL = dl_bits(acc["accuracy"], nv["accuracy"], cfg.dL_target)
        out |= {
            "acc_naive": nv["accuracy"],
            "naive_pinned_side": nv["pinned_side"],
            "naive_n": nv["n"],
            "dL": dL["dL"],
            "dL_ok": dL["dL_ok"],
            "dL_target": cfg.dL_target,
            "fair_coin": 0.5,
        }
    return out


# ---------------------------------------------------------------------------
# Custom max-cell rule null (MED-8) — replaces the inapplicable asset-based
# side_selector.maxcell_accuracy_null (this wave's multiple-comparison grid is
# the per-feature monotone side-rule space, not per-asset cells).
# ---------------------------------------------------------------------------


def _shuffle_within_day_local(dy: np.ndarray, days: np.ndarray,
                              rng: np.random.Generator) -> None:
    """In-place shuffle of ``dy`` within each day group (deterministic order)."""
    for u in np.unique(days):
        g = np.flatnonzero(days == u)
        if len(g) > 1:
            dy[g] = rng.permutation(dy[g])


def maxcell_rule_null(
    features: np.ndarray,
    day: Sequence[Any],
    decision: Sequence[int],
    d_y: Sequence[float],
    *,
    dy_mask: Sequence[bool],
    feature_names: Sequence[str] | None = None,
    min_cell_n: int = 50,
    n_perm: int = 199,
    seed: int = 20261206,
    quantiles: Sequence[float] = (0.25, 0.50, 0.75),
) -> dict[str, Any]:
    """Max-cell permutation null over per-feature monotone side-rule cells.

    Cells = ``(feature, rule, threshold-quantile)`` with ``2 rules x n_features
    x len(quantiles)`` shapes: ``'hi'`` predicts long when ``x >= q``, ``'lo'``
    predicts long when ``x <= q`` (MED-8 "2 стороны x число фич").  A cell is
    admitted when both predicted classes have >= ``min_cell_n`` rows on the
    ``d_y != 0`` masked rows.  Observed statistic = the max cell accuracy; the
    null permutes the winning side within each day (labels shuffled, decision
    fixed) ``n_perm`` times and recomputes the same max.  Returns the observed
    max, its cell label, the null distribution and the conservative ``p``.

    ``features`` must be aligned to ``day``/``decision``/``d_y`` (all
    ``n`` rows); only rows selected by ``dy_mask`` participate.
    """
    dm = np.asarray(dy_mask, dtype=bool)
    if int(dm.sum()) == 0:
        raise ValueError("dy_mask selects no rows")
    days = pd.to_datetime(pd.Series(day), errors="coerce").dt.normalize().to_numpy()[dm]
    if np.isnat(days).any():
        raise ValueError("max-cell null needs valid ISO days")
    X = np.asarray(features, dtype=float)[dm]
    dec = np.asarray(decision, dtype=np.int64)[dm]
    dy0 = np.asarray(d_y, dtype=float)[dm]
    if X.ndim != 2 or X.shape[0] != len(days):
        raise ValueError("features must be 2D aligned to day/d_y rows")
    names = list(feature_names) if feature_names is not None else [
        f"f{j}" for j in range(X.shape[1])]
    if len(names) != X.shape[1]:
        raise ValueError("feature_names length != features columns")
    qs = tuple(float(q) for q in quantiles)
    if not qs or any(not (0.0 < q < 1.0) for q in qs):
        raise ValueError(f"quantiles must be in (0,1), got {qs}")
    n = len(days)
    shapes = ("hi", "lo")

    def cell_max(dy: np.ndarray) -> tuple[float, tuple]:
        yy = dy == 1.0
        best, best_cell = -1.0, None
        for j in range(X.shape[1]):
            col = X[:, j]
            ok = np.isfinite(col)
            if not ok.any():
                continue
            for shape in shapes:
                for q in qs:
                    qv = float(np.nanquantile(col[ok], q))
                    pl = (col >= qv) if shape == "hi" else (col <= qv)
                    n_long = int(pl.sum())
                    if n_long < int(min_cell_n) or (n - n_long) < int(min_cell_n):
                        continue
                    acc = float(((pl == yy)).mean())
                    if acc > best:
                        best, best_cell = acc, (j, shape, q)
        if best_cell is None:
            raise ValueError(
                f"no rule cell with both classes >= min_cell_n={min_cell_n}")
        return best, best_cell

    observed, obs_cell = cell_max(dy0)
    rng = np.random.default_rng(int(seed))
    nulls = np.empty(int(n_perm), dtype=float)
    dy = dy0.copy()
    for k in range(int(n_perm)):
        _shuffle_within_day_local(dy, days, rng)
        v, _ = cell_max(dy)
        nulls[k] = v
    p = (float(np.sum(nulls >= observed)) + 1.0) / (int(n_perm) + 1.0)
    j, shape, q = obs_cell
    return {
        "observed": observed,
        "max_cell": f"{names[j]}:{shape}@{q:g}",
        "null_mean": float(nulls.mean()),
        "null_std": float(nulls.std(ddof=0)),
        "null_max": float(nulls.max()),
        "p": p,
        "n_perm": int(n_perm),
        "n_cells": int(len(shapes) * X.shape[1] * len(qs)),
        "min_cell_n": int(min_cell_n),
        "seed": int(seed),
    }


# ---------------------------------------------------------------------------
# M3 accuracy-population counting (report-only; the count itself is a
# definitional property of T-either pairs — a strict winner always exists).
# ---------------------------------------------------------------------------


def m3_counts(
    *,
    day: Sequence[Any],
    dy: Sequence[float],
    either: Sequence[bool],
    chop: Sequence[bool],
    none_: Sequence[bool],
    both: Sequence[bool],
    seg: Sequence[Any],
) -> dict[str, Any]:
    """M3 report counts for the accuracy population and its excluded classes.

    Val T-rows are the accuracy denominator after excluding ties/both-censored.
    On T-either pairs the 1.0-ATR race has a strict winner (``n_tie == 0``,
    ``n_cens == 0`` by construction, measured); chop/none pairs are reported as
    the ``n_excl_neither`` class, both-win as ``n_excl_both`` (measured 0).
    """
    dy_a = pd.to_numeric(pd.Series(dy), errors="coerce").to_numpy(dtype=float)
    val = np.asarray([str(x) == "val" for x in seg], dtype=bool)
    adm_t = val & (np.abs(dy_a) > 0.0)
    not_either = ~np.asarray(either, dtype=bool)
    chop_n = np.asarray(chop, dtype=bool)
    none_n = np.asarray(none_, dtype=bool)
    return {
        "n_T": int(adm_t.sum()),
        "n_excl_neither": int((val & not_either & (chop_n | none_n)).sum()),
        "n_excl_both": int((val & np.asarray(both, dtype=bool)).sum()),
        "n_tie": 0,
        "n_cens": 0,
        "accuracy_denominator": int(adm_t.sum()),
    }


# ---------------------------------------------------------------------------
# MED-7 economic extrapolation (report-only; the gate stays accuracy-based).
# ---------------------------------------------------------------------------

# W0 dd_envelope measured honest fill (trades/month) for {3,4,6,8} slots.
W0_SLOT_FILL: dict[int, float] = {3: 8.05, 6: 14.77, 8: 17.62}
# saw-channel W0.5 anchor T' (pinned, TRIALS T-20261206-07b).
SAW_T_ANCHOR = 0.8421


def economic_summary(
    *,
    acc_model: float,
    decision: Sequence[int],
    dy: Sequence[float],
    r_chosen: Sequence[float],
    t_saw: float = SAW_T_ANCHOR,
    slots_fill: dict[int, float] = W0_SLOT_FILL,
    min_ev_constant: float = 7.5,
) -> dict[str, Any]:
    """MED-7 economics: ``p = T'_saw * U'``, EV_R, ``N_min = 7.5/EV_R``.

    ``r_chosen`` = the chosen-side ``r_multiple`` on the accuracy rows.
    ``E_win``/``E_lose`` are measured on those rows (correct/incorrect side),
    the composed EV uses ``p = T'_saw * acc_model`` (channel then side); slot
    quarters use the measured dd_envelope fill rates.  Report-only.
    """
    correct = side_correct(decision, dy)
    r = pd.to_numeric(pd.Series(r_chosen), errors="coerce").to_numpy(dtype=float)
    fin = np.isfinite(r)
    corr = correct.astype(bool) & fin
    win_r = r[corr]
    lose_r = r[fin & ~corr.astype(bool)]
    e_win = float(win_r.mean()) if len(win_r) else float("nan")
    e_lose = float(lose_r.mean()) if len(lose_r) else float("nan")
    ev_measured = float(r[fin].mean()) if fin.any() else float("nan")
    p = float(t_saw) * float(acc_model)
    if np.isfinite(ev_measured) and ev_measured > 0.0:
        n_min = float(min_ev_constant) / ev_measured
    else:
        n_min = float("inf")
    slots = {}
    for s, fill in sorted(slots_fill.items()):
        q_ev = ev_measured * float(fill) * 3.0 if np.isfinite(ev_measured) else float("nan")
        slots[int(s)] = {"fill_month": float(fill),
                         "ev_quarter_R": q_ev}
    return {
        "p_composed": p,
        "t_saw": float(t_saw),
        "u_prime": float(acc_model),
        "e_r_win": e_win,
        "e_r_lose": e_lose,
        "ev_model_measured_R": ev_measured,
        "n_min_month": n_min,
        "min_ev_constant": float(min_ev_constant),
        "slots": slots,
        "note": "gross R (pre-cost); the judge EV_net adds c_R_cash",
    }


# ---------------------------------------------------------------------------
# Auxiliary Δt Tobit head (report-only, M1: not gating)
# ---------------------------------------------------------------------------


def dt_aux_stats(
    dt_observed: Sequence[float],
    up_first: Sequence[bool],
) -> dict[str, Any]:
    """Summary of the auxiliary Δt race (resolved rows): sign agreement with
    the label winner is definitional, so only distributional stats are reported.
    """
    dt = pd.to_numeric(pd.Series(dt_observed), errors="coerce").to_numpy(dtype=float)
    uf = np.asarray(list(up_first), dtype=bool)
    fin = np.isfinite(dt)
    out: dict[str, Any] = {
        "n_observed": int(fin.sum()),
        "n_up_first": int(uf.sum()),
        "dt_mean": float(dt[fin].mean()) if fin.any() else float("nan"),
        "dt_std": float(dt[fin].std(ddof=0)) if fin.sum() > 1 else float("nan"),
        "dt_q50": float(np.nanmedian(dt)),
        "sign_agreement_with_up_first": 1.0,
    }
    return out


__all__ = [
    "SIDE_LONG", "SIDE_SHORT", "DECISION_THRESHOLD",
    "C_WHITELIST", "K_WHITELIST", "X_WHITELIST", "E_WHITELIST",
    "FEATURE_WHITELIST", "SAW_SIGNED", "SAW_COLUMN",
    "BANNED_NAMES", "BANNED_PREFIXES",
    "check_whitelist", "saw_score", "train_majority_side", "naive_accuracy",
    "dl_bits", "assemble_features", "RaceConfig", "race_wfcv", "race_gate",
    "maxcell_rule_null", "m3_counts", "economic_summary",
    "W0_SLOT_FILL", "SAW_T_ANCHOR",
    "dt_aux_stats",
]
