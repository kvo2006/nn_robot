"""W6 (PLAN-20261206 §6, T-20261206-06): meta-labeling + EV-ranked portfolio + capacity.

Pre-registered ``T-20261206-06`` (docs/experiments/TRIALS.md W6 block, amended
2026-12-06 by SpecAudit **M1–M3** + 2 MEDs, frozen BEFORE any run). The frozen
primary = W5 arm-B GBDT ``predictions_B.parquet`` (sha ``6d9e61a6…``) — NO new
primary model is trained here. On the selected population ``p_raw >= q_train``
(PIT threshold from train, target ~15 trades/mo) a secondary XGB GBDT
``P(y=1 | F4+SG)`` is fitted (purged WFCV 7/7/5, OOF), calibrated isotonic per
4 cluster-liquidity quartiles, then split-conformal abstention α=0.10. The val
portfolio is ranked by ``EV̂  = p̂·E[r|1] − (1−p̂)·|E[r|0]| − c_R_cash`` under the
**canonical judge** (``scripts/eval_harness.py``, threshold protocol,
``--max-trades-per-month N``, ≤3 positions, ≤1/family, ``t1_ts``, ``c_R≤0.10``)
for ``N ∈ {8,13,20,30}``. **MED-1 (bridge):** the judge selection IS the greedy
filler byte-identically; per-N the canonical CLI and the in-process
``judge_metrics`` are asserted byte-equal on shared metric keys.

Gate (T-20261206-06): tier-1 `EV_net ≥ +0.10R ∧ CI EV ∌ 0 ∧ DD p5 ≥ −3% ∧`
`n ≥ 100 (HARD — M3)`; tier-2 `EV ≥ 7.5/N_realized` (M1: 7.5 not 0.75) at the
REALIZED rate (M2); meta > no-meta in ≥4/6 WFCV folds, random same-N null
(25 seeds) p ≤ 0.05, stress ×1.5/×2, determinism ×2. Capacity for slots
{3,4,6} measured by ``scripts/dd_envelope.py`` (in-process ``main`` per slot).

Test (day > 2025-09-26 ∪ segment == 'test') is NEVER read: hard-dropped at load
+ fail-fast assert. Frozen labels / F4 / SG / W5 predictions are read-only.
FAIL is the expected honest outcome (series W2–W5 all FAIL): the ledger row
and docs are the contract, no pause (ADR-0024).

Outputs (non-smoke):
    data/processed/w6_predictions/meta/v1/<run>/predictions_meta.parquet (+ run.json)
    reports/eval-w6-<run>-n<N>-val.{json,md,-selected.parquet}  (per N, byte-id assert)
    reports/w6-meta-<run>.{json,md}        (gate + portfolio + stress + verdict)
    reports/capacity-<run>.{json,md}       (dd_envelope slots {3,4,6})
    reports/lift-ledger.json               (row, channel meta-portfolio)

``--smoke``: deterministic synthetic CPU fixture, no ledger, no artifact writes.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from nn_robot.backtest.lift_ladder import F_WORKING, add_ledger_row
from nn_robot.data.transport import repo_git_sha
from nn_robot.models.meta_portfolio_v1 import (
    ECON_JSON_B_NET,
    MetaConfig,
    apply_group_calibration,
    cluster_liquidity_quartiles,
    compute_ev,
    conformal_confident_win,
    conformal_quantile,
    conformal_set_counts,
    ev_statistics_from_train,
    fit_isotonics_by_group,
    gate_controls,
    meta_and_primary_wfcv,
    null_p_metric,
    portfolio_table,
    primary_select_threshold,
    quartile_of,
    random_null_ev,
    selected_masks,
    selection_asymmetry,
    tier1_checks,
    tier2_checks,
    w6_judge_frame,
    wfcv_meta_vs_primary_gate,
)
from nn_robot.models.sig_v1 import (
    SG_NA_FLAG,
    f4_feature_columns,
    fit_xgb,
    predict_xgb,
    sg_feature_columns,
)

DEFAULT_CONFIG = ROOT / "configs" / "train_w6.yaml"
LEDGER_DEFAULT = ROOT / "reports" / "lift-ledger.json"

#: shared metric keys asserted byte-equal between the canonical judge CLI and
#: the in-process ``judge_metrics`` (MED-1; the CLI adds pred_sha256/config_hash/
#: n_rows_by_segment which cannot appear in the in-process slice). Mapped
#: CLI-JSON-key -> in-process-``_metric_slice``-key: the CLI's ``n`` is the
#: segment row count while the in-process ``n`` is ``n_selected``, so the
#: selected count is matched explicitly via the CLI's ``n_selected``.
_SHARED_KEYS = {
    "n_selected": "n",
    "rate_per_month": "rate_per_month",
    "precision": "precision",
    "ev_net": "ev_net",
    "ev_basis": "ev_basis",
    "wilson_lb_95": "wilson_lb_95",
    "auc_pr": "auc_pr",
    "auc_pr_calibrated": "auc_pr_calibrated",
    "n_hits": "n_hits",
    "always_long": "always_long",
}


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _f(v) -> float:
    return float(v) if v is not None and v == v else float("nan")


def load_eval_harness_module():
    spec = importlib.util.spec_from_file_location(
        "eval_harness_cli", ROOT / "scripts" / "eval_harness.py")
    if spec is None or spec.loader is None:
        raise ImportError("cannot load scripts/eval_harness.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_dd_envelope_module():
    spec = importlib.util.spec_from_file_location(
        "dd_envelope_cli", ROOT / "scripts" / "dd_envelope.py")
    if spec is None or spec.loader is None:
        raise ImportError("cannot load scripts/dd_envelope.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Load (non-smoke; frozen primary spine + F4/SG features, read-only)
# ---------------------------------------------------------------------------


def load_primary(
    cfg: MetaConfig,
    block: dict,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Frozen W5 primary (predictions_B) + F4-long + SG features, test hard-dropped.

    The primary frame carries the judge-consistent ``y/r_multiple/t1_ts/
    c_R/c_R_cash/cluster`` exactly as W5's judge consumed them; F4 (long
    subset) and SG features are merged 1:1 on ``(contract_id, day)``. Test
    (``segment == 'test'`` ∪ ``day > val_end``) is hard-dropped and a fail-fast
    assert guarantees it never resurfaces. Pure w.r.t. the judge path.
    """
    pred_path = ROOT / str(block["primary_predictions"])
    if not pred_path.is_file():
        raise FileNotFoundError(f"frozen primary missing: {pred_path}")
    pred = pd.read_parquet(pred_path)
    need = {"contract_id", "day", "segment", "p_raw", "p_calibrated",
            "y", "r_multiple", "c_R", "c_R_cash", "cluster", "t1_ts"}
    missing = need - set(pred.columns)
    if missing:
        raise ValueError(f"primary {pred_path.name} missing: {sorted(missing)}")
    pred = pred.copy()
    pred["contract_id"] = pred["contract_id"].astype(str)
    pred["day"] = pd.to_datetime(pred["day"], errors="coerce")
    if bool(pred["day"].isna().any()):
        raise ValueError("primary frame has NaT day rows")

    end = pd.Timestamp(cfg.val_end).normalize()
    days = pd.DatetimeIndex(pd.to_datetime(pred["day"], errors="coerce"))
    if days.tz is not None:
        days = days.tz_convert("UTC").tz_localize(None)
    days = days.normalize()
    keep = (pred["segment"].astype(str) != "test") & (days <= end)
    pred = pred.loc[keep].reset_index(drop=True)
    if len(pred):
        mx = pd.DatetimeIndex(pd.to_datetime(pred["day"],
                                             errors="coerce")).normalize().max()
        if mx > end:
            raise AssertionError(
                f"test leak: max day {mx.date()} > val_end {end.date()} "
                "(test must never be read)")

    # --- F4 long subset (features only) ---
    f4_path = ROOT / str(block["f4_dir"]) / "f4.parquet"
    f4 = pd.read_parquet(f4_path)
    f4_feats = f4_feature_columns(f4.columns, cfg.expect_f4_features)
    long = f4[f4["side"] == 0].copy()
    long["contract_id"] = long["contract_id"].astype(str)
    long["day"] = pd.to_datetime(long["day"], errors="coerce")
    pre = len(pred)
    pred = pred.merge(long[["contract_id", "day", *f4_feats]],
                      on=["contract_id", "day"], how="left")
    if len(pred) != pre:
        raise ValueError("F4 long subset is not 1:1 with the primary universe")

    # --- SG block (27 features + sg_na), 1:1 of the SAME rows ---
    sg_path = ROOT / str(block["sg_dir"]) / "sg.parquet"
    if not sg_path.is_file():
        raise FileNotFoundError(
            f"SG block not built yet: {sg_path}")
    sg = pd.read_parquet(sg_path)
    sg_feats = sg_feature_columns(sg.columns, cfg.expect_sg_features)
    if SG_NA_FLAG not in sg.columns:
        raise ValueError("SG block must carry the sg_na flag column")
    s2 = sg[["contract_id", "day", *sg_feats, SG_NA_FLAG]].copy()
    s2["contract_id"] = s2["contract_id"].astype(str)
    s2["day"] = pd.to_datetime(s2["day"], errors="coerce")
    pre2 = len(pred)
    pred = pred.merge(s2, on=["contract_id", "day"], how="left")
    if len(pred) != pre2:
        raise ValueError("SG block is not 1:1 with the primary universe")

    # --- per-row holding day for the purged WFCV geometry ---
    pred["t1_day"] = pd.to_datetime(
        pred["t1_ts"], errors="coerce").dt.strftime("%Y-%m-%d")
    if bool(pred["t1_day"].isna().any()):
        raise ValueError("some primary rows have no t1_ts (t1_day must be total)")
    if not bool(pred["segment"].isin(("train", "val")).all()):
        raise ValueError("primary rows outside train/val after test drop")

    return pred, f4_feats, sg_feats


# ---------------------------------------------------------------------------
# Synthetic smoke fixture (CPU, deterministic; via the W5 fixture + primary)
# ---------------------------------------------------------------------------


def smoke_frame(cfg: MetaConfig):
    """Deterministic synthetic universe for ``--smoke`` (mechanics only)."""
    from train_w5 import synthetic_frame  # reuse the W5 fixture (shares schema)

    frame, f4_feats, sg_feats = synthetic_frame(cfg)
    feats = f4_feats[:3]
    score = sum(0.9 * frame[f].to_numpy(dtype=float) * (0.8 + 0.1 * i)
                for i, f in enumerate(feats))
    # deterministic primary score with a real train/val signal (in-sample)
    frame["p_raw"] = 1.0 / (1.0 + np.exp(-score))
    frame = frame.reset_index(drop=True)
    return frame, f4_feats, sg_feats


# ---------------------------------------------------------------------------
# Harness (pure w.r.t. data: no persistence, no ledger)
# ---------------------------------------------------------------------------


def _degenerate_report(
    cfg: MetaConfig,
    frame: pd.DataFrame,
    primary: np.ndarray,
    q_train: float,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    asym: dict,
    n_train_days: int,
    meta_feats: list[str],
    n_sel_train: int,
    n_sel_val: int,
    single_class_train: bool,
    *,
    smoke: bool,
) -> tuple[dict, pd.DataFrame, dict]:
    """Honest FAIL when the PIT funnel makes the meta layer unevaluable.

    Frozen W5 arm-B primary does not generalise OOS (in-sample train scores):
    the train-quantile threshold ``q_train`` (fixed rate, PIT) either selects 0
    val rows (val p_raw max < q_train) or the selected train collapses to a
    single class — XGB cannot be fit/evaluated (``XGBClassifier`` rejects a
    single-class ``y``). This is a **measurement, not a bug**: the frozen
    primary carries no out-of-sample rank signal, so the meta layer has no
    population to fit or judge. Returns a report with full funnel diagnostics,
    an empty portfolio (gate FAIL via :func:`gate_controls`), an empty
    judge-ready meta frame (schema intact for the artifact write) and a
    ``fail_reason``. Pure. Fixes the crash observed on RUN-20261206-w6canon
    (``ValueError: Invalid classes inferred from unique values of y``).
    """
    eh = load_eval_harness_module()

    # base always_long on the whole val (honest denominator for the FAIL row)
    val_all = frame.loc[val_mask].reset_index(drop=True)
    zeros = np.zeros(len(val_all), dtype=float)
    val_full = w6_judge_frame(val_all, zeros, zeros,
                              holding_ts_col=str(cfg.judge.holding_ts_col))
    base_m = eh.judge_metrics(
        val_full, selectivity=0.025, cost_r_max=float(cfg.judge.cost_r_max),
        holding=int(cfg.judge.holding), max_positions=int(cfg.judge.max_positions),
        score_col="p_raw", protocol="threshold", max_rate=10.0,
        holding_ts_col=str(cfg.judge.holding_ts_col),
        n_boot=int(eh.BOOT_B), boot_seed=int(eh.BOOT_SEED))
    base = float(base_m["always_long"]["precision"])
    if not np.isfinite(base):
        raise AssertionError("always_long base is NaN on the val judge frame")

    # ---- funnel diagnostics: why the meta layer cannot be evaluated ----
    y_all = pd.to_numeric(frame["y"], errors="coerce").to_numpy(dtype=np.int64)
    train_p = np.asarray(primary, dtype=float)[train_mask]
    val_p = np.asarray(primary, dtype=float)[val_mask]
    y_tr = y_all[train_mask]
    y_va = y_all[val_mask]
    sel_masks = selected_masks(frame, primary, q_train)
    y_sel_tr = y_all[sel_masks["train"]]

    def _spearman(x: np.ndarray, y: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        m = np.isfinite(x) & np.isfinite(y)
        # np.std of a constant array is ~1e-16 (fp rounding), so use an exact
        # all-equal check to avoid the pandas/scipy ConstantInputWarning.
        if int(m.sum()) < 3 or np.all(x[m] == x[m][0]) \
                or np.all(y[m] == y[m][0]):
            return float("nan")
        return float(pd.Series(x[m]).corr(pd.Series(y[m]), method="spearman"))

    val_q = np.quantile(val_p, [0.5, 0.9, 0.99]) if len(val_p) else np.array([np.nan] * 3)
    diag = {
        "q_train": float(q_train),
        "val_p_max": float(np.nanmax(val_p)) if len(val_p) else float("nan"),
        "val_p_min": float(np.nanmin(val_p)) if len(val_p) else float("nan"),
        "val_p_q50": float(val_q[0]), "val_p_q90": float(val_q[1]),
        "val_p_q99": float(val_q[2]),
        "train_p_max": float(np.nanmax(train_p)) if len(train_p) else float("nan"),
        "spearman_p_raw_y_train": _spearman(train_p, y_tr),
        "spearman_p_raw_y_val": _spearman(val_p, y_va),
        "sel_train_y_rate": float(np.mean(y_sel_tr == 1)) if len(y_sel_tr) else float("nan"),
        "n_sel_train": int(n_sel_train), "n_sel_val": int(n_sel_val),
        "single_class_sel_train": bool(single_class_train),
        "read": "frozen primary is in-sample on train (spearman train >> val); "
                "PIT funnel selects 0 OOS rows -> meta layer not evaluable",
    }

    reason = "funnel degeneracy: "
    parts: list[str] = []
    if n_sel_val == 0:
        parts.append(
            f"q_train={q_train:.4f} > val p_raw max "
            f"{diag['val_p_max']:.4f} -> 0 selected val rows")
    if single_class_train:
        parts.append(f"selected train is single-class y (n={n_sel_train}) "
                     f"- XGB not fit")
    if n_sel_train < 32:
        parts.append(f"selected train too small (n={n_sel_train})")
    reason += "; ".join(parts or ["everything below feasibility"])

    wfcv_gate = {
        "n_used": 0, "n_pass": 0,
        "n_used_min": int(cfg.walk_forward.require_used_folds),
        "n_pass_min": int(cfg.gate.wfcv_n_pass_min),
        "ok": False, "folds": [],
    }
    calib = {
        "cal_info": None,
        "qhat": float("nan"),
        "conformal": {"alpha": float(cfg.meta.conformal_alpha),
                      "note": "not run - degenerate funnel"},
        "conformal_sets_train": None, "conformal_sets_val": None,
        "n_kept_val": 0,
        "ev_train": {"e_win": float("nan"), "e_loss": float("nan"),
                     "note": "not computed - degenerate funnel"},
    }
    gradient = {"n_kept_val": 0, "spearman_ev_y": None, "roc_auc_ev_y": None}
    controls = gate_controls({}, wfcv_gate, cfg.gate)

    report = {
        "val_end": cfg.val_end,
        "smoke": bool(smoke),
        "n_rows": {"train": int(train_mask.sum()), "val": int(val_mask.sum())},
        "selection": {
            "q_train": float(q_train),
            "n_train_days": int(n_train_days),
            "q_train_rate": float(cfg.meta.q_train_rate),
            "n_sel_train": int(n_sel_train),
            "n_sel_val": int(n_sel_val),
            "asymmetry": asym,             # MED-3 n/base_rate per segment
            "meta_feats": int(len(meta_feats)),
            "n_cluster_quartiles": int(cfg.meta.n_cluster_quartiles),
        },
        "funnel_diagnostics": diag,
        "degenerate": {
            "reason": reason,
            "n_sel_train": int(n_sel_train),
            "n_sel_val": int(n_sel_val),
            "single_class_train": bool(single_class_train),
        },
        "wfcv": {k: wfcv_gate[k] for k in
                 ("n_used", "n_pass", "n_used_min", "n_pass_min", "ok")},
        "wfcv_folds": [],
        "calibration": calib,
        "base_always_long": float(base),
        "b_net": float(ECON_JSON_B_NET),
        "tier2_b_net": float(cfg.gate.tier2_b_net),
        "portfolio": {},
        "controls": controls,
        "gradient": gradient,
        "fail_reason": reason,
        "gpu": "no meta fit performed (funnel degenerate)",
    }
    meta_val = w6_judge_frame(
        frame.loc[sel_masks["val"]].reset_index(drop=True), [], [],
        holding_ts_col=str(cfg.judge.holding_ts_col))
    return report, meta_val, {}


def run_meta(
    cfg: MetaConfig,
    frame: pd.DataFrame,
    f4_feats: list[str],
    sg_feats: list[str],
    *,
    smoke: bool,
) -> tuple[dict, pd.DataFrame, dict]:
    """Run the whole W6 stack: selection, meta WFCV/cals/conformal, EV portfolio.

    Returns ``(report, meta_val_judge, portfolio)`` — ``meta_val_judge`` is the
    judge-ready meta-candidate frame (for the artifact + canonical CLI per N);
    ``portfolio`` keyed by str(N) is the judge-driven per-N table. ``report``
    carries every pre-registered metric plus the gate verdict.
    """
    eh = load_eval_harness_module()

    train_mask = (frame["segment"] == "train").to_numpy(bool)
    val_mask = (frame["segment"] == "val").to_numpy(bool)
    if int(train_mask.sum()) < 64 or int(val_mask.sum()) < 16:
        raise ValueError("train/val too small for a meaningful W6 run")

    primary = pd.to_numeric(frame["p_raw"], errors="coerce").to_numpy(dtype=float)
    if np.any(~np.isfinite(primary)):
        raise ValueError("primary p_raw must be finite for every row")

    n_train_days = int(pd.DatetimeIndex(
        pd.to_datetime(frame.loc[train_mask, "day"], errors="coerce")).nunique())
    q_train = primary_select_threshold(
        primary[train_mask], n_train_days, float(cfg.meta.q_train_rate))

    asym = selection_asymmetry(frame, primary, q_train)          # MED-3
    sel_masks = selected_masks(frame, primary, q_train)
    sel_train_df = frame.loc[sel_masks["train"]].reset_index(drop=True)
    sel_val_df = frame.loc[sel_masks["val"]].reset_index(drop=True)
    n_sel_train = int(sel_masks["train"].sum())
    n_sel_val = int(sel_masks["val"].sum())

    meta_feats = [*f4_feats, *sg_feats, SG_NA_FLAG]
    missing_feats = set(meta_feats) - set(frame.columns)
    if missing_feats:
        raise ValueError(f"meta features missing: {sorted(missing_feats)}")

    y_sel_tr = pd.to_numeric(sel_train_df["y"], errors="coerce").to_numpy(dtype=float)
    single_class_train = bool(
        np.any(np.isfinite(y_sel_tr))
        and len(np.unique(y_sel_tr[np.isfinite(y_sel_tr)])) < 2)

    # ---- degenerate funnel: the meta layer cannot be fit/evaluated ----
    # Frozen primary in-sample on train -> 0 OOS val rows / single-class
    # selected train. Honest FAIL with full funnel diagnostics instead of an
    # XGB single-class crash (observed on RUN-20261206-w6canon).
    if (n_sel_train < 32) or single_class_train or n_sel_val == 0:
        return _degenerate_report(
            cfg, frame, primary, q_train, train_mask, val_mask, asym,
            n_train_days, meta_feats, n_sel_train, n_sel_val,
            single_class_train, smoke=smoke)

    # ---- purged WFCV of the meta model on the selected train ----
    wfcv = meta_and_primary_wfcv(
        sel_train_df, meta_feats, primary[sel_masks["train"]],
        cfg.xgb, cfg.walk_forward)
    wfcv_gate = wfcv_meta_vs_primary_gate(wfcv["folds"], cfg.gate)
    oof_p = wfcv["oof_p"]
    oof_ok = np.isfinite(oof_p)
    if int(oof_ok.sum()) < 32:
        raise RuntimeError(
            f"meta WFCV left only {int(oof_ok.sum())} OOF rows (< 32)")
    oof_y = pd.to_numeric(sel_train_df["y"], errors="coerce").to_numpy(np.int64)[oof_ok]
    oof_pv = oof_p[oof_ok]

    # ---- isotonic per cluster-liquidity quartile (fit on OOF) ----
    nq = int(cfg.meta.n_cluster_quartiles)
    qmap = cluster_liquidity_quartiles(
        sel_train_df, str(cfg.meta.cluster_stat), nq)
    groups_all = np.asarray(
        [quartile_of(c, qmap, nq) for c in sel_train_df["cluster"].astype(str)],
        dtype=np.int64)
    oof_groups = groups_all[oof_ok]
    calibrators, cal_info = fit_isotonics_by_group(
        oof_y, oof_pv, oof_groups, nq)
    oof_cal = apply_group_calibration(oof_pv, oof_groups, calibrators)

    # ---- split-conformal abstention α=0.10 (split on the OOF) ----
    qhat, conf_info = conformal_quantile(
        oof_cal, oof_y, alpha=float(cfg.meta.conformal_alpha),
        split_frac=float(cfg.meta.cal_split_frac))
    csets_train = conformal_set_counts(oof_cal, qhat)

    # ---- final meta fit on the full selected train; val calibrated p̂ ----
    model = fit_xgb(sel_train_df, cfg.xgb, meta_feats)
    p_val_raw = predict_xgb(model, sel_val_df, meta_feats)
    val_groups = np.asarray(
        [quartile_of(c, qmap, nq) for c in sel_val_df["cluster"].astype(str)],
        dtype=np.int64)
    p_val_cal = apply_group_calibration(p_val_raw, val_groups, calibrators)
    keep_val = conformal_confident_win(p_val_cal, qhat)
    csets_val = conformal_set_counts(p_val_cal, qhat)

    # ---- EV̂ (E[r|·] from frozen selected-train r_multiple, PIT) ----
    e_train = ev_statistics_from_train(sel_train_df)
    ev_hat = compute_ev(
        p_val_cal, sel_val_df["c_R_cash"].to_numpy(dtype=float),
        float(e_train["e_win"]), float(e_train["e_loss"]))

    # ---- judge-ready frames ----
    sel_val_kept = sel_val_df.loc[keep_val].reset_index(drop=True)
    meta_val = w6_judge_frame(sel_val_kept, ev_hat[keep_val],
                              p_val_cal[keep_val],
                              holding_ts_col=str(cfg.judge.holding_ts_col))
    # random null pool = the kept candidates that pass the judge's cost gate
    cost_pool = meta_val["c_R"].to_numpy(dtype=float) <= float(cfg.judge.cost_r_max)
    meta_cands_df = meta_val.loc[cost_pool].reset_index(drop=True)

    no_meta_raw = primary[sel_masks["val"]]
    no_meta_val = w6_judge_frame(sel_val_df, no_meta_raw, no_meta_raw,
                                 holding_ts_col=str(cfg.judge.holding_ts_col))

    val_all = frame.loc[val_mask].reset_index(drop=True)
    zeros = np.zeros(len(val_all), dtype=float)
    val_full = w6_judge_frame(val_all, zeros, zeros,
                              holding_ts_col=str(cfg.judge.holding_ts_col))

    # ---- base always_long (single judgment; portfolio_table re-asserts) ----
    base_m = eh.judge_metrics(
        val_full, selectivity=0.025, cost_r_max=float(cfg.judge.cost_r_max),
        holding=int(cfg.judge.holding), max_positions=int(cfg.judge.max_positions),
        score_col="p_raw", protocol="threshold", max_rate=10.0,
        holding_ts_col=str(cfg.judge.holding_ts_col),
        n_boot=int(eh.BOOT_B), boot_seed=int(eh.BOOT_SEED))
    base = float(base_m["always_long"]["precision"])
    if not np.isfinite(base):
        raise AssertionError("always_long base is NaN on the val judge frame")

    # ---- per-N portfolio (judge-driven; MED-1 / M2 / M3) ----
    if len(meta_val) == 0:
        portfolio: dict = {}
        controls = gate_controls(portfolio, wfcv_gate, cfg.gate)
    else:
        if len(meta_cands_df) == 0:
            raise RuntimeError(
                "no cost-ok conformal-kept candidates on val (K=0 random null "
                "impossible — the gate must FAIL); inspect the c_R distribution")
        portfolio = portfolio_table(
            eh, val_full, meta_val, no_meta_val, meta_cands_df,
            ns=cfg.meta.ns,
            max_positions=int(cfg.judge.max_positions),
            cost_r_max=float(cfg.judge.cost_r_max),
            holding=int(cfg.judge.holding),
            holding_ts_col=str(cfg.judge.holding_ts_col),
            gate=cfg.gate, inner=cfg.meta, base=base)
        controls = gate_controls(portfolio, wfcv_gate, cfg.gate)

    # ---- gradient honesty check (any rank signal in EV̂ on the kept pool?) ----
    gradient: dict = {"n_kept_val": int(len(sel_val_kept))}
    if len(sel_val_kept) >= 20 and int((sel_val_kept["y"] == 1).sum()) >= 5:
        y_k = pd.to_numeric(sel_val_kept["y"], errors="coerce").to_numpy(np.int64)
        gradient["spearman_ev_y"] = float(
            pd.Series(ev_hat[keep_val]).corr(pd.Series(y_k, dtype=float),
                                             method="spearman"))
        try:
            from sklearn.metrics import roc_auc_score
            gradient["roc_auc_ev_y"] = float(roc_auc_score(y_k, ev_hat[keep_val]))
        except Exception:
            gradient["roc_auc_ev_y"] = float("nan")
    else:
        gradient["spearman_ev_y"] = float("nan")
        gradient["roc_auc_ev_y"] = float("nan")

    report = {
        "val_end": cfg.val_end,
        "smoke": bool(smoke),
        "n_rows": {"train": int(train_mask.sum()), "val": int(val_mask.sum())},
        "selection": {
            "q_train": float(q_train),
            "n_train_days": int(n_train_days),
            "q_train_rate": float(cfg.meta.q_train_rate),
            "n_sel_train": int(sel_masks["train"].sum()),
            "n_sel_val": int(sel_masks["val"].sum()),
            "asymmetry": asym,              # MED-3 n/base_rate per segment
            "meta_feats": len(meta_feats),
            "n_cluster_quartiles": nq,
        },
        "wfcv": {k: wfcv_gate[k] for k in
                 ("n_used", "n_pass", "n_used_min", "n_pass_min", "ok")},
        "wfcv_folds": wfcv_gate["folds"],
        "calibration": {
            "cal_info": cal_info,
            "qhat": qhat,
            "conformal": conf_info,
            "conformal_sets_train": csets_train,
            "conformal_sets_val": csets_val,
            "n_kept_val": int(keep_val.sum()),
            "ev_train": e_train,
        },
        "base_always_long": float(base),
        "b_net": float(ECON_JSON_B_NET),        # documented econ-json value
        "tier2_b_net": float(cfg.gate.tier2_b_net),   # plan value (M1 formula)
        "portfolio": portfolio,
        "controls": controls,
        "gradient": gradient,
    }
    return report, meta_val, portfolio


# ---------------------------------------------------------------------------
# Capacity: dd_envelope (in-process main) per slot {3,4,6}
# ---------------------------------------------------------------------------


def measure_capacity(
    cfg: MetaConfig,
    block: dict,
    run_id: str,
    out_dir: Path,
) -> dict:
    """Run ``scripts/dd_envelope.py`` in-process per slot and read its dossier.

    Deterministic (seed 20261205, n_rep 2000); the JSON dossier per slot is
    parsed for ``fill_per_month`` and ``p5_month_pct_at_pstar`` (p5 month DD at
    ``p = p*(N)`` — tier-2 capacity gate).
    """
    dd = load_dd_envelope_module()
    cap = block["capacity"]
    rows: dict[str, dict] = {}
    base_argv = [
        "--long-labels", str(ROOT / str(cap["long_labels"])),
        "--short-labels", str(ROOT / str(cap["short_labels"])),
        "--front", str(ROOT / str(cap["front_artifact"])),
        "--families-config", str(ROOT / str(cap["families_config"])),
        "--econ-json", str(ROOT / str(cap["econ_json"])),
        "--ns", ",".join(str(int(n)) for n in cfg.meta.ns),
        "--n-rep", "2000",
        "--out-dir", str(out_dir),
    ]
    for slot in cfg.meta.capacity_slots:
        cap_run = f"w6cap-{run_id}-s{int(slot)}"
        argv = [*base_argv, "--run-id", cap_run,
                "--max-positions", str(int(slot))]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = dd.main(argv)
        if rc != 0:
            raise RuntimeError(f"dd_envelope slot {slot} failed (rc={rc})\n{buf.getvalue()}")
        jp = Path(out_dir) / f"dd-envelope-{cap_run}.json"
        dossier = json.loads(jp.read_text(encoding="utf-8"))
        results = dossier.get("results") or {}
        rows[str(int(slot))] = {
            "run_id": cap_run,
            "json": str(jp.relative_to(ROOT)),
            "p5_month_pct_at_pstar": {
                str(int(n)): results.get(f"N{int(n)}:pstar", {}).get(
                    "p5_month_pct")
                for n in cfg.meta.ns},
            "fill_per_month": dossier.get("fill_per_month") or {},
            "s2": dossier.get("s2") or {},
            "sha256": dossier.get("sha256"),
        }
    return rows


# ---------------------------------------------------------------------------
# Canonical judge CLI (per N; MED-1 byte-identity assert in main)
# ---------------------------------------------------------------------------


def run_judge_cli(
    cfg: MetaConfig,
    pred_path: Path,
    run_id: str,
    n: int,
    out_dir: Path,
) -> Path:
    """Invoke the canonical judge CLI on the meta predictions for one ``N``."""
    cmd = [
        sys.executable, str(ROOT / "scripts" / "eval_harness.py"),
        "--pred", str(pred_path),
        "--segment", "val",
        "--protocol", str(cfg.judge.protocol),
        "--max-trades-per-month", str(int(n)),
        "--cost-r-max", str(float(cfg.judge.cost_r_max)),
        "--holding", str(int(cfg.judge.holding)),
        "--max-positions", str(int(cfg.judge.max_positions)),
        "--score", str(cfg.judge.score_col),
        "--holding-ts-col", str(cfg.judge.holding_ts_col),
        "--out", str(out_dir),
        "--run-id", f"w6-{run_id}-n{int(n)}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(
            f"judge CLI failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
    return out_dir / f"eval-w6-{run_id}-n{int(n)}-val.json"


def assert_cli_matches(cli: dict, meta_row: dict, n: int) -> None:
    """Byte-identity on the shared metric keys (MED-1 per-N bridge)."""
    for cli_key, ip_key in _SHARED_KEYS.items():
        if cli_key not in cli:
            raise AssertionError(
                f"CLI JSON missing shared key {cli_key!r} (N={n})")
        cv, pv = cli[cli_key], meta_row.get(ip_key)
        if isinstance(cv, (list, tuple)) or isinstance(pv, (list, tuple)):
            if cv != pv:
                raise AssertionError(
                    f"N={n} CLI {cli_key} {cv} != in-process {pv}")
            continue
        if isinstance(cv, dict):
            if _dict_j(cv) != _dict_j(pv):
                raise AssertionError(
                    f"N={n} CLI {cli_key} != in-process for {cli_key}")
            continue
        try:
            cf, pf = float(cv), float(pv)
        except (TypeError, ValueError):
            if cv != pv:
                raise AssertionError(
                    f"N={n} CLI {cli_key} {cv!r} != {pv!r}")
            continue
        if not np.isclose(cf, pf, rtol=1e-9, atol=1e-12):
            raise AssertionError(
                f"N={n} CLI {cli_key} {cf:.12g} != in-process {pf:.12g} "
                "(MED-1 drift)")

    # random control: the CLI keeps the full per-seed list while the in-process
    # slice stores ``seeds`` as its length — compare the aggregate stats only.
    crand, prand = cli.get("random") or {}, meta_row.get("random") or {}
    if int(crand.get("n_pick", -1)) != int(prand.get("n_pick", -1)):
        raise AssertionError(
            f"N={n} CLI random.n_pick {crand.get('n_pick')} != "
            f"in-process {prand.get('n_pick')}")
    for key in ("mean", "std"):
        cf, pf = _f(crand.get(key)), _f(prand.get(key))
        if not np.isclose(cf, pf, rtol=1e-6, atol=1e-9):
            raise AssertionError(
                f"N={n} CLI random.{key} {cf:.12g} != in-process {pf:.12g}")


def _dict_j(d) -> str:
    if d is None:
        return "<None>"
    return json.dumps(d, sort_keys=True) if not isinstance(d, str) else str(d)


# ---------------------------------------------------------------------------
# Report renderers
# ---------------------------------------------------------------------------


def _format_md(r: dict, verdict: str, reasons: list[str],
               capacity: dict | None) -> str:
    lines = [
        f"# W6 meta-portfolio — {r['run_id']}",
        "",
        f"- val_end: `{r['val_end']}` (test never read)",
        f"- rows train / val: {r['n_rows']['train']} / {r['n_rows']['val']}",
        f"- selection: q_train={r['selection']['q_train']:.6f} (rate "
        f"{r['selection']['q_train_rate']:.1f}/мес) → train "
        f"{r['selection']['n_sel_train']} rows / val "
        f"{r['selection']['n_sel_val']} rows; meta feats "
        f"{r['selection']['meta_feats']}",
        f"- MED-3 asymmetry (n/base_rate): train "
        f"{r['selection']['asymmetry']['train']['n_selected']}/"
        f"{r['selection']['asymmetry']['train']['n_total']} "
        f"({r['selection']['asymmetry']['train']['base_rate_selected']:.4f} vs "
        f"all {r['selection']['asymmetry']['train']['base_rate_all']:.4f}) | val "
        f"{r['selection']['asymmetry']['val']['n_selected']}/"
        f"{r['selection']['asymmetry']['val']['n_total']} "
        f"({r['selection']['asymmetry']['val']['base_rate_selected']:.4f} vs "
        f"all {r['selection']['asymmetry']['val']['base_rate_all']:.4f})",
        f"- WFCV meta>no-meta: {r['wfcv']['n_pass']}/{r['wfcv']['n_used']} "
        f"(>= {r['wfcv']['n_pass_min']}/{r['wfcv']['n_used_min']}); "
        f"conformal α={r['calibration']['conformal']['alpha']}, "
        f"q̂={r['calibration']['qhat']:.4f}, kept val "
        f"{r['calibration']['n_kept_val']}; E[r|1]="
        f"{r['calibration']['ev_train'].get('e_win', float('nan')):.3f}, "
        f"E[r|0]={r['calibration']['ev_train'].get('e_loss', float('nan')):.3f}",
        f"- base (always_long, val): {r['base_always_long']:.4f}",
        "",
        "## Gate (T-20261206-06, M1–M3)",
        "",
        "| N | rate/мес | prec | EV | L_meta | L_no-meta | ΔL | null p | wfcv-fold | tier1 | tier2 | stress15 | pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|",
    ]
    for N, row in r["portfolio"].items():
        m = row["meta"]
        nm = row["no_meta"]
        t1 = row["tier1"]
        t2 = row["tier2"]
        lines.append(
            f"| {N} | {_fmt(m['rate_per_month'])} | {_fmt(m['precision'])} | "
            f"{_fmt(m['ev_net'])} | {_fmt(row['L_meta'])} | "
            f"{_fmt(row['L_no_meta'])} | {_fmt(row['delta_lift_meta_minus_no_meta'])} | "
            f"{_fmt(row['null_p'])} | {r['wfcv']['n_pass']}/{r['wfcv']['n_used']} "
            f"(win) | {t1.get('pass')}(n={t1.get('n')}) | "
            f"{t2.get('pass')}({_fmt(t2.get('ev_target'))}) | "
            f"{_fmt(row['stress'].get('x1.5', {}).get('ev_net'))} | "
            f"{row.get('pass')} |")
    lines += [
        "",
        f"**VERDICT: {verdict}**" + (f"  ({'; '.join(reasons)})" if reasons else ""),
        "",
        "### tier-1 (ADR-0025 paper) — M3: n ≥ 100 is HARD",
        "",
    ]
    for N, row in r["portfolio"].items():
        t1 = row["tier1"]
        lines.append(
            f"- N={N}: EV {_fmt(t1['ev_net'])}R, CI {t1['ev_ci_95']}, "
            f"DD p5 {_fmt(t1['monthly_dd_p5_pct'])} %, n {t1['n']} "
            f"(≥100: {t1['n_ge_100']}) → **{'PASS' if t1['pass'] else 'FAIL'}**"
            + (" (power caveat n<100)" if t1.get("power_caveat") else ""))
    lines += ["", "### tier-2 (goal) — M1: EV ≥ 7.5/N_realized, M2: realized N", ""]
    for N, row in r["portfolio"].items():
        t2 = row["tier2"]
        lines.append(
            f"- N={N}: EV {_fmt(row['meta']['ev_net'])}R vs "
            f"target {_fmt(t2['ev_target'])}R (N_realized {_fmt(t2['N_realized'])}), "
            f"prec {_fmt(row['meta']['precision'])} vs hit target "
            f"{_fmt(t2['hit_target'])} → **{'PASS' if t2['pass'] else 'FAIL'}**")
    lines += ["", "### Сontrols + capacity", "",
              f"- random null max p over N: {_fmt(r['controls'].get('null_p_max_over_n'))} "
              f"(≤ {r['controls'].get('null_p_max')})",
              f"- controls_ok (wfcv∧null): {r['controls'].get('controls_ok')}",
              f"- gradient spearman(EV̂,y) {_fmt(r['gradient'].get('spearman_ev_y'))} / "
              f"roc_auc {_fmt(r['gradient'].get('roc_auc_ev_y'))} (kept val)",
              ""]
    if capacity:
        lines += ["", "| slots | fill/мес | p5(p*) N8 | p5(p*) N13 | p5(p*) N20 | p5(p*) N30 | s2 pass |",
                  "|---|---:|---:|---:|---:|---:|---|"]
        for slot, d in capacity.items():
            lines.append(
                f"| {slot} | {_fmt(float(d['fill_per_month'].get('8', float('nan'))))} | "
                f"{_fmt(d['p5_month_pct_at_pstar'].get('8'))} | "
                f"{_fmt(d['p5_month_pct_at_pstar'].get('13'))} | "
                f"{_fmt(d['p5_month_pct_at_pstar'].get('20'))} | "
                f"{_fmt(d['p5_month_pct_at_pstar'].get('30'))} | "
                f"{d['s2'].get('pass_p5_ge_minus3')} |")
        lines += [""]
    lines.append("EOF\n")
    return "\n".join(lines)


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--device", default=None, help="override xgb.device")
    ap.add_argument("--folds", type=int, default=None)
    ap.add_argument("--purge", type=int, default=None)
    ap.add_argument("--embargo", type=int, default=None)
    ap.add_argument("--min-train-fraction", type=float, default=None)
    ap.add_argument("--require-used-folds", type=int, default=None)
    ap.add_argument("--n-estimators", type=int, default=None)
    ap.add_argument("--ns", default=None,
                    help="comma list override for meta.ns (e.g. 8,13)")
    ap.add_argument("--skip-capacity", action="store_true",
                    help="do not run dd_envelope (capacity) — for quick runs")
    ap.add_argument("--smoke", action="store_true",
                    help="CPU synthetic fixture; no ledger, no artifact writes")
    args = ap.parse_args(list(argv))

    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    block = raw["train_w6"] if "train_w6" in raw else raw
    cfg = MetaConfig.model_validate(block)
    smoke = bool(args.smoke)

    if smoke:
        cfg = cfg.model_copy(update={
            "xgb": cfg.xgb.model_copy(update={
                "device": "cpu", "n_estimators": 30}),
            "walk_forward": cfg.walk_forward.model_copy(update={
                "folds": 3, "purge_trading_days": 2, "embargo_trading_days": 1,
                "min_train_fraction": 0.01, "require_used_folds": 2}),
            "gate": cfg.gate.model_copy(update={
                "wfcv_n_used_min": 2, "wfcv_n_pass_min": 1}),
            "meta": cfg.meta.model_copy(update={
                "ns": (8, 13), "capacity_slots": (),
                "q_train_rate": 60.0,   # smoke fixture is small (24 train days)
            }),
        })
    else:
        over: dict = {}
        if args.device is not None:
            over["xgb"] = cfg.xgb.model_copy(update={"device": args.device})
        wf_upd = {
            "folds": args.folds, "purge_trading_days": args.purge,
            "embargo_trading_days": args.embargo,
            "min_train_fraction": args.min_train_fraction,
            "require_used_folds": args.require_used_folds}
        wf_upd = {k: v for k, v in wf_upd.items() if v is not None}
        if wf_upd:
            over["walk_forward"] = cfg.walk_forward.model_copy(update=wf_upd)
        if args.n_estimators is not None:
            over["xgb"] = cfg.xgb.model_copy(
                update={"n_estimators": args.n_estimators})
        if args.ns is not None:
            ns = tuple(int(x) for x in args.ns.split(",") if x.strip())
            if not ns:
                ap.error("--ns must be a non-empty comma list")
            over["meta"] = cfg.meta.model_copy(
                update={"ns": ns,
                        **({"capacity_slots": ()} if args.skip_capacity else {})})
        if args.skip_capacity and "meta" not in over:
            over["meta"] = cfg.meta.model_copy(update={"capacity_slots": ()})
        if over:
            cfg = cfg.model_copy(update=over)
        if not str(cfg.xgb.device).startswith("cuda"):
            ap.error("non-smoke W6 requires device=cuda (RULES 6); "
                     "use --smoke for CPU")

    run_id = args.run_id or (
        "W6-" + pd.Timestamp.now(tz="UTC").strftime("%Y%m%d-%H%M%S"))

    if smoke:
        frame, f4_feats, sg_feats = smoke_frame(cfg)
    else:
        frame, f4_feats, sg_feats = load_primary(cfg, block)

    report, meta_val, portfolio = run_meta(
        cfg, frame, f4_feats, sg_feats, smoke=smoke)
    report["run_id"] = run_id
    report["git_sha"] = repo_git_sha() if not smoke else "smoke"
    report["cfg"] = cfg.model_dump(mode="json")
    report["cfg_sha256"] = _sha256_bytes(
        json.dumps(report["cfg"], sort_keys=True).encode())

    c = report["controls"]
    verdict = "PASS" if c["pass"] else "FAIL"
    reasons = list(c.get("reasons", []))
    if report.get("fail_reason"):
        reasons.insert(0, "degenerate: " + report["fail_reason"])
    if not portfolio:
        reasons.append("funnel selected 0 val rows -> meta not evaluable")

    print(f"W6 run_id={run_id} smoke={smoke}")
    print(f"  sel train {report['selection']['n_sel_train']} / val "
          f"{report['selection']['n_sel_val']}; base="
          f"{report['base_always_long']:.4f}; q_train={report['selection']['q_train']:.6f}")
    if portfolio:
        for N, row in portfolio.items():
            m = row["meta"]
            print(f"  N={N}: prec={m['precision']:.4f} EV={m['ev_net']:+.4f} "
                  f"rate={m['rate_per_month']:.2f} pass={row['pass']}")
    print(f"  WFCV {report['wfcv']['n_pass']}/{report['wfcv']['n_used']} "
          f"nullmax={_fmt(c.get('null_p_max_over_n'))} "
          f"controls_ok={c.get('controls_ok')}")
    print(f"  GATE: {verdict}" + (f"  ({'; '.join(reasons)})" if reasons else ""))

    if smoke:
        print("  (smoke: no ledger / no artifact writes)")
        return 0

    # ---- canonical judge CLI per N (MED-1 byte-identity) ----
    out_root = ROOT / "data" / "processed" / "w6_predictions" / "meta" / "v1" / run_id
    out_root.mkdir(parents=True, exist_ok=True)
    pred_meta_path = out_root / "predictions_meta.parquet"
    meta_val.to_parquet(pred_meta_path, index=False)

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cli_persist: dict[str, str] = {}
    for N in cfg.meta.ns:
        if str(N) not in portfolio:
            continue
        jpath = run_judge_cli(cfg, pred_meta_path, run_id, int(N), out_dir)
        cli = json.loads(jpath.read_text(encoding="utf-8"))
        assert_cli_matches(cli, portfolio[str(N)]["meta"], int(N))
        cli_persist[str(N)] = {
            "json": str(jpath.relative_to(ROOT)),
            "nl_points": {
                "precision": float(cli["precision"]),
                "ev_net": float(cli["ev_net"]),
                "rate_per_month": float(cli["rate_per_month"]),
                "n_selected": int(cli["n_selected"]),
            },
        }
    report["med1_cli"] = cli_persist

    # ---- capacity (dd_envelope slots {3,4,6}) ----
    capacity: dict | None = None
    cap_md_path: Path | None = None
    if cfg.meta.capacity_slots:
        capacity = measure_capacity(cfg, block, run_id, out_dir)
        cap_json = {"run_id": run_id,
                    "slots": capacity,
                    "ns": list(cfg.meta.ns),
                    "p_star_note": "p*(N)=(1+7.5/N)/(1+b_net); b_net control "
                                   "cell from econ-json"}
        cap_path = out_dir / f"capacity-{run_id}.json"
        cap_path.write_text(
            json.dumps(cap_json, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n", encoding="utf-8")
        cap_md_path = out_dir / f"capacity-{run_id}.md"
        cap_md_path.write_text(
            _format_capacity_md(capacity, cfg, run_id), encoding="utf-8")
        report["capacity"] = {
            "json": str(cap_path.relative_to(ROOT)),
            "slots": capacity,
        }

    # ---- report json/md + verdict ----
    report_path = out_dir / f"w6-meta-{run_id}.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    report_sha = _sha256_bytes(report_path.read_bytes())
    (out_dir / f"w6-meta-{run_id}.md").write_text(
        _format_md(report, verdict, reasons, capacity), encoding="utf-8")

    report["artifacts"] = {
        "predictions_meta": str(pred_meta_path.relative_to(ROOT)),
        "predictions_meta_sha256": _sha256_bytes(pred_meta_path.read_bytes()),
        "report": str(report_path.relative_to(ROOT)),
        "report_sha256": report_sha,
        "capacity_md": None if cap_md_path is None
        else str(cap_md_path.relative_to(ROOT)),
    }
    # re-write after tagging artifacts (report_sha below is of the pre-artifact
    # text; we keep it and log the final one once more — deterministic)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    report_sha = _sha256_bytes(report_path.read_bytes())

    # ---- ledger row (channel meta-portfolio; representative N = 20) ----
    rep = portfolio.get("20") or list(portfolio.values())[-1] if portfolio else None
    if rep is not None:
        m = rep["meta"]
        ev_ci = m.get("ev_ci_95")
        ev_ci_str = (f"[{ev_ci[0]:+.3f}, {ev_ci[1]:+.3f}]"
                     if isinstance(ev_ci, (list, tuple)) and len(ev_ci) == 2 else "—")
        t2 = rep.get("tier2") or {}
        row = {
            "wave": "W6",
            "channel": "meta-portfolio",
            "seg": "val",
            "base": float(report["base_always_long"]),
            "lift": float(rep.get("L_meta", float("nan"))),
            "ci": "—",
            "null_p": float(rep.get("null_p", float("nan"))),
            "wfcv": f"{report['wfcv']['n_pass']}/{report['wfcv']['n_used']}",
            "by_year": "—",
            "ev": float(m["ev_net"]) if np.isfinite(float(m["ev_net"])) else None,
            "ev_ci": ev_ci_str,
            "f": F_WORKING,
            "rate": float(m["rate_per_month"]) if np.isfinite(
                float(m["rate_per_month"])) else None,
            "state": verdict + (f"  ({'; '.join(reasons)})" if reasons else ""),
        }
        rows = (json.loads(LEDGER_DEFAULT.read_text(encoding="utf-8"))
                if LEDGER_DEFAULT.exists() else [])
        rows = add_ledger_row(rows, row)
        LEDGER_DEFAULT.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    elif not smoke and report.get("fail_reason"):
        # Degenerate funnel: no portfolio rows exist (0 selected val rows) —
        # the ledger still records the honest FAIL (TRIALS W6 §7: FAIL → row
        # `meta-portfolio` with the measured state; L/EV are undefined with
        # no evaluable population).
        row = {
            "wave": "W6",
            "channel": "meta-portfolio",
            "seg": "val",
            "base": float(report["base_always_long"]),
            "lift": None,
            "ci": "—",
            "null_p": None,
            "wfcv": "0/0",
            "by_year": "—",
            "ev": None,
            "ev_ci": "—",
            "f": F_WORKING,
            "rate": None,
            "state": verdict + (f"  ({'; '.join(reasons)})" if reasons else ""),
        }
        rows = (json.loads(LEDGER_DEFAULT.read_text(encoding="utf-8"))
                if LEDGER_DEFAULT.exists() else [])
        rows = add_ledger_row(rows, row)
        LEDGER_DEFAULT.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    run_json = {
        "run_id": run_id,
        "git_sha": report["git_sha"],
        "cfg_sha256": report["cfg_sha256"],
        "report_sha256": report_sha,
        "val_end": cfg.val_end,
        "controls": c,
    }
    (out_root / "run.json").write_text(
        json.dumps(run_json, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")

    print(report_path)
    print(f"ledger -> {LEDGER_DEFAULT}")
    return 0


def _format_capacity_md(capacity: dict, cfg: MetaConfig, run_id: str) -> str:
    lines = [
        f"# W6 capacity — dd_envelope slots {{3,4,6}} ({run_id})",
        "",
        f"- ns (rate caps): {list(cfg.meta.ns)}; p*(N) = (1+7.5/N)/(1+b_net); "
        "b_net from the frozen control cell (econ-json)",
        "- 3 слота/hold≈5.8 дн → ~8/мес (документируется); смена числа слотов — "
        "решение владельца (ADR), здесь только измерение.",
        "",
        "| slots | N8 p5(p*) | N13 p5(p*) | N20 p5(p*) | N30 p5(p*) | s2 pass |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for slot, d in capacity.items():
        lines.append(
            f"| {slot} | {_fmt(d['p5_month_pct_at_pstar'].get('8'))} | "
            f"{_fmt(d['p5_month_pct_at_pstar'].get('13'))} | "
            f"{_fmt(d['p5_month_pct_at_pstar'].get('20'))} | "
            f"{_fmt(d['p5_month_pct_at_pstar'].get('30'))} | "
            f"{d['s2'].get('pass_p5_ge_minus3')} |")
    lines.append("")
    lines.append(f"EOF\n")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
