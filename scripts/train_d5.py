"""D5 tail-first TCN on the F5/F4 feature store (PLAN-20261204 step 3, ADR-0023, T-20261204-03).

CPU-side plumbing for the orchestrator. Reads a feature store -- prefer F5
(``data/processed/features_v5/F5/v1/f5.parquet`` = F4 + the O_* option block of
``docs/architecture/options-o-block.md`` §4, built concurrently by TASK-A),
fall back to the frozen F4 store (``data/processed/features_v4/F4/v1/f4.parquet``)
so the harness **validates now** (schema-driven, ``dataset_v5``) -- through the
adapter ``nn_robot.data.dataset_v5``: schema-driven F4/F5 mode, 0-drop O_*-NaN
masking for MMI/PT/PD and pre-listing days, canonical ADR-0020 labels re-join,
side bijection assert, ``t1_day``/``cluster``-constant/``au``/``cls_w``.

The model reuses the same D2/W2 TCN core (``tcn_v3``) and E1 threshold /
calibration machinery (``gbdt_v2`` + ``baselines``), composed with the explicit
feature list from the adapter (F4 160 / F5 182).  ``tcn_v3.py`` /
``scripts/train_w2.py`` stay byte-identical.

Additions over train_w2:
- **c_R_cash emission**: ``attach_costs_v2`` (margin basis, ADR-0018) attaches
  ``c_R``/``c_R_cash``/``cost_ok`` per row and ``predictions_frame_d5`` carries
  ``c_R_cash`` into ``predictions.parquet`` (the W2 predictions lacked it, so the
  judge's ``ev_net`` fell back to ``c_R`` -- MED-1 A5 fix).
- **split-conformal abstention** (α=0.10, ensemble_v4-style): the calibrator is
  fitted on the first ``fit_frac`` of the finite-OOF train *days* and the
  disjoint remainder is the conformity subset; ``score = 1 - p_calibrated``,
  rows with score > quantile are rejected (abstain).  Columns
  ``conformal_score``/``conformal_reject`` land in the predictions, and a
  second `predictions_abstain.parquet` masks rejected rows' ranking scores
  (``p_raw`` + ``p_seed_<i>``) to ``0.0`` (finite / judge-valid, yet sorted to
  the bottom of every within-day rank) so the judge v2 can compare ±conformal
  under the same command.
- per-seed probabilities ``p_seed_<i>`` (MED-3), ``p_std``.

Artifacts (non-smoke):
    data/processed/models_v5/D5tcn/v1/<run>/
        model_seed<seed>.pt ; preprocessor.joblib ; calibrator.joblib
        predictions.parquet ; predictions_abstain.parquet
        fit_result.json ; run.json ; manifest.json
plus ``reports/train_d5-<run>.{json,md}``. test is never read for selection.

Judge (val-only, run by orchestrator):
    .\\scripts\\run.ps1 scripts\\eval_harness.py --pred .../predictions.parquet \\
        --segment val --protocol threshold --max-trades-per-month 10 --score p_raw \\
        --cluster-calendar .../front_calendar.parquet \\
        --run-id judge-<id>-val <same on predictions_abstain.parquet>

Stop-rule (PLAN-20261204, ADR-0023): ``lift < 1.20`` on val vs F4 W2 baseline
(prec@k W2 = 0.2703 reclust) -> NO_GO without test + ceiling report.

Usage:
    .\\scripts\\run.ps1 scripts\\train_d5.py --run-id RUN-... --config configs/train_d5.yaml
    .\\scripts\\run.ps1 scripts\\train_d5.py --smoke --config configs/train_d5.yaml
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import subprocess
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import joblib
import numpy as np
import pandas as pd
import torch
import yaml

from nn_robot.backtest.costs import CostModel, CostsConfig
from nn_robot.data import dataset_v5 as dv5
from nn_robot.data.transport import PROJECT_ROOT
from nn_robot.models import gbdt_v2, tcn_v3
from nn_robot.models.baselines import fit_calibration
from nn_robot.models.conformal_d5 import (
    ConformalD5Config,
    conformal_abstain,
    conformal_day_split,
    predictions_abstain_variant,
    predictions_frame_d5,
)

logger = logging.getLogger("train_d5")

CONFIG_DEFAULT = PROJECT_ROOT / "configs" / "train_d5.yaml"
FRONT_DEFAULT = PROJECT_ROOT / "data" / "reference" / "front_v2" \
    / "RUN-20261201-062645-b199927" / "front_calendar.parquet"
MODULES_CODE = (
    PROJECT_ROOT / "src" / "nn_robot" / "models" / "tcn_v3.py",
    PROJECT_ROOT / "src" / "nn_robot" / "models" / "gbdt_v2.py",
    PROJECT_ROOT / "src" / "nn_robot" / "models" / "baselines.py",
    PROJECT_ROOT / "src" / "nn_robot" / "models" / "conformal_d5.py",
    PROJECT_ROOT / "src" / "nn_robot" / "models" / "ensemble_v4.py",
    PROJECT_ROOT / "src" / "nn_robot" / "data" / "dataset_v4.py",
    PROJECT_ROOT / "src" / "nn_robot" / "data" / "dataset_v5.py",
    PROJECT_ROOT / "src" / "nn_robot" / "data" / "weights.py",
    PROJECT_ROOT / "src" / "nn_robot" / "backtest" / "costs.py",
    PROJECT_ROOT / "scripts" / "train_d5.py",
)

#: Fixed clock for --smoke so two runs are byte-identical to the second.
SMOKE_UTC_STAMP = "2026-12-04T00:00:00+00:00"
SMOKE_RUN_ID = "smoke-d5-cpu"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="D5 tail-first TCN on F5/F4 store (train+val only).")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--config", default=None, type=Path)
    parser.add_argument("--store", default=None, type=Path,
                        help="override store parquet (F5 or F4; auto-detected)")
    parser.add_argument("--labels-long", default=None, type=Path)
    parser.add_argument("--labels-short", default=None, type=Path)
    parser.add_argument("--front", default=None, type=Path)
    parser.add_argument("--families-config", default=None, type=Path)
    parser.add_argument("--out-root", default=None, type=Path)
    parser.add_argument("--reports-dir", default=None, type=Path)
    parser.add_argument("--smoke", action="store_true",
                        help="full adapter path + 1 CPU training step on a small "
                             "slice of the REAL F4/F5 store")
    parser.add_argument("--smoke-contracts", type=int, default=5)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    return _sha256_bytes(path.read_bytes()) if path.exists() else "missing"


def _git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True, timeout=10)
        return out.stdout.strip()
    except Exception:
        return "unknown"


def load_config(path: Path) -> tuple[tcn_v3.TcnV3Config, dict, ConformalD5Config]:
    """Load ``train_d5:`` block; return (tcn cfg, raw block, conformal cfg)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    block = raw["train_d5"]
    cfg = tcn_v3.TcnV3Config.model_validate(block)
    conf = ConformalD5Config.model_validate(block.get("conformal", {}))
    return cfg, block, conf


def resolve_store(
    block: dict,
    override: Path | None,
) -> tuple[Path, str]:
    """Pick the store parquet: override > F5 (if built) > F4 (freeze).

    F5 may still be under construction by TASK-A, so the harness validates on
    the frozen F4 store until ``f5.parquet`` appears; ``mode`` tells the caller
    which store actually ran (for honest reporting / F5-vs-F4 comparison).
    """
    if override is not None:
        p = Path(override)
        if not p.is_file():
            raise FileNotFoundError(f"--store not found: {p}")
        return p, "override"
    f5 = PROJECT_ROOT / block.get(
        "store_path", "data/processed/features_v5/F5/v1/f5.parquet")
    if f5.is_file():
        return f5, "F5"
    f4 = PROJECT_ROOT / block.get(
        "f4_path", "data/processed/features_v4/F4/v1/f4.parquet")
    if f4.is_file():
        logger.warning("F5 store %s missing - validating/falling back to F4 %s",
                       f5, f4)
        return f4, "F4-fallback"
    raise FileNotFoundError(
        f"neither F5 ({f5}) nor F4 ({f4}) store present")


def load_sec2asset(front: Path) -> dict[str, str]:
    """contract_id (secid) -> asset from the front calendar."""
    if not front.is_file():
        raise FileNotFoundError(f"front calendar not found: {front}")
    fc = pd.read_parquet(front, columns=["secid", "asset"])
    fc = fc.dropna(subset=["asset"])
    return {str(s): str(a) for s, a in zip(fc["secid"], fc["asset"])}


def load_families(path: Path) -> dict[str, tuple[float, float]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    fam = raw.get("families")
    if fam is None:
        raise ValueError(f"{path}: expected top-level 'families'")
    return {str(k): (float(v["mpp"]), float(v["fee"])) for k, v in fam.items()}


def load_go_ratios(path: Path) -> dict[str, float]:
    """family -> ГО/нотионал (ADR-0018; needed when commission_basis is margin)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    fam = raw.get("families") or {}
    return {str(k): float(v.get("go_ratio", float("nan"))) for k, v in fam.items()}


# ---------------------------------------------------------------------------
# Composed D5 TCN pipeline (mirrors train_w2 with conformal + c_R_cash)
# ---------------------------------------------------------------------------


def _tcn_targets(dataset: pd.DataFrame, cfg: tcn_v3.TcnV3Config) -> tcn_v3.TcnTargets:
    """Per-row multi-task targets (mirror of tcn_v3._build_targets, public API)."""
    dur_bin, event = tcn_v3.time_to_barrier_targets(dataset, cfg.hazard_bins,
                                                    cfg.barrier_classes)
    idmap = tcn_v3.barrier_id_map(cfg.barrier_classes)
    bar = dataset["barrier"].astype(str).to_numpy()
    bad = [b for b in bar if b not in idmap]
    if bad:
        raise ValueError(f"unknown barrier classes {sorted(set(bad))}")
    barrier_id = np.array([idmap[b] for b in bar], dtype=np.int64)
    y = pd.to_numeric(dataset["y"], errors="coerce").to_numpy(dtype=np.int64)
    r = pd.to_numeric(dataset["r_multiple"], errors="coerce").to_numpy(dtype=np.float64)
    return tcn_v3.TcnTargets(y=y, r=r, barrier_id=barrier_id, dur_bin=dur_bin,
                             event=event)


def _baseline_metrics(
    val_y: np.ndarray, thr: Any, cr_stats: dict[str, float], cfg: tcn_v3.TcnV3Config,
    val_cal: np.ndarray, val_cost_ok: np.ndarray, val_c_r: np.ndarray,
) -> dict[str, Any]:
    """Val-only always_long / random comparisons (mirror of tcn_v3._baselines)."""
    bl: dict[str, Any] = {}
    c_base = thr.c_r_median_final if thr.c_r_median_final is not None else \
        (float(np.nanmedian(val_c_r[val_cost_ok])) if val_cost_ok.any() else
         float(np.nanmedian(val_c_r)))
    if cfg.baselines.always_long:
        al = gbdt_v2.always_long_metrics(val_y)
        bl["always_long"] = {**al, "c_r_median_final": c_base,
                             "ev": gbdt_v2.ev_score(al["precision"],
                                                    cr_stats["E_r_given_y1"],
                                                    cr_stats["E_r_given_y0"],
                                                    c_base)}
    if cfg.baselines.random_seeds:
        series = gbdt_v2.random_precision_series(val_y, cfg.baselines.random_seeds,
                                                 int(thr.n_final))
        for r in series:
            r["ev"] = gbdt_v2.ev_score(r["precision"], cr_stats["E_r_given_y1"],
                                       cr_stats["E_r_given_y0"], c_base)
        precs = [r["precision"] for r in series]
        bl["random"] = {"n_selected": int(thr.n_final), "seeds": series,
                        "mean_precision": float(np.mean(precs)) if precs else 0.0,
                        "std_precision": float(np.std(precs)) if len(precs) > 1 else 0.0,
                        "c_r_median_final": c_base}
    return bl


def _threshold_dict(thr: tcn_v3.ThresholdResultV2) -> dict:
    return {
        "status": thr.status,
        "reason": thr.reason,
        "threshold": thr.threshold,
        "n_candidates_per_month_est": thr.n_candidates_per_month_est,
        "expected_trades_per_month": thr.expected_trades_per_month,
        "final_trades_per_month": thr.final_trades_per_month,
        "selectivity": thr.selectivity,
        "n_selected": thr.n_selected,
        "n_final": thr.n_final,
        "n_hits": thr.n_hits,
        "precision": thr.precision,
        "recall": thr.recall,
        "c_r_median_final": thr.c_r_median_final,
        "cost_ok_base_share": thr.cost_ok_base_share,
        "cost_ok_after_threshold": thr.cost_ok_after_threshold,
        "n_cost_ok_base": thr.n_cost_ok_base,
        "n_cost_rejected_at_sel": thr.n_cost_rejected_at_sel,
        "ev": thr.ev,
        "p_min": thr.p_min,
        "ev_positive": thr.ev_positive,
        "months": thr.months,
        "best_effort": thr.best_effort,
        "curve": thr.curve,
    }


def _run_d5_tcn(
    dataset: pd.DataFrame,
    cfg: tcn_v3.TcnV3Config,
    conf_cfg: ConformalD5Config,
    feats: Sequence[str],
    sec2asset: dict[str, str],
    families: dict[str, tuple[float, float]],
    cost_model: Any,
    go_ratios: dict[str, float],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, list, dict[str, Any], Any]:
    """Five-seed D5 TCN: WFCV OOF + conformal split + calib + val thr + test power.

    Mirrors ``train_w2._run_w2_tcn`` with: split-conformal abstention
    (``conf_cfg``) and ``c_R_cash`` per-row in the predictions (MED-1 A5 fix).
    Never reads test for selection.
    Returns ``(res_dict, predictions, predictions_abstain, models, pp, calibrator)``.
    """
    t0 = time.perf_counter()
    dataset = dataset[dataset["segment"].astype(str).isin(
        ["train", "val", "test"])].reset_index(drop=True)
    feats = [str(c) for c in feats]
    dv5.guard_no_label_leak(feats)

    dataset, cost_stats = gbdt_v2.attach_costs_v2(dataset, sec2asset, families,
                                                  cost_model, go_ratios=go_ratios)
    num_feats = [c for c in feats if c != cfg.cat_column]
    pp = tcn_v3.fit_sequence_preprocessor(dataset, num_feats, cfg.cat_column,
                                          cfg.window)
    X, cat_ids = tcn_v3.build_sequences(dataset, pp)
    tgts = _tcn_targets(dataset, cfg)
    seg = dataset["segment"].astype(str).to_numpy()
    tr_mask = seg == "train"
    va_mask = seg == "val"
    te_mask = seg == "test"
    if not tr_mask.any() or not va_mask.any():
        raise ValueError("train_d5 needs non-empty train and val segments")
    device = tcn_v3.resolve_device(cfg.device)
    weights = (gbdt_v2.sample_weight_v2(dataset, tr_mask)
               if cfg.use_sample_weights
               else np.ones(len(dataset), dtype=np.float64))

    per_seed_probs: list[np.ndarray] = []
    per_seed_oof: list[np.ndarray] = []
    per_seed_info: list[dict[str, Any]] = []
    per_seed_wf: list[float] = []
    all_folds: list[dict[str, Any]] = []
    models: list = []
    for seed in [int(s) for s in cfg.seeds]:
        oof_s, folds_s = tcn_v3.wfcv_tcn(dataset, pp, X, cat_ids, tgts, cfg,
                                         seed, device)
        model_s, info_s = tcn_v3.fit_tcn_model(dataset, pp, X, cat_ids, tgts,
                                               cfg, seed, device, tr_mask,
                                               weights)
        p_s = tcn_v3.predict_tcn(model_s, X, cat_ids, cfg, device)
        models.append(model_s)
        per_seed_probs.append(p_s)
        per_seed_oof.append(oof_s)
        per_seed_info.append(info_s)
        used = [f for f in folds_s if f.get("used") and f.get("aucpr") is not None]
        arr = np.asarray([f["aucpr"] for f in used], dtype=float)
        per_seed_wf.append(float(arr.mean()) if len(arr) else float("nan"))
        all_folds.extend(folds_s)
        if cfg.walk_forward.require_used_folds and int(
                sum(1 for f in folds_s if f.get("used"))) < int(
                cfg.walk_forward.require_used_folds):
            raise ValueError(
                f"TCN WFCV used_folds < {cfg.walk_forward.require_used_folds} "
                f"(seed {seed})")

    ens = tcn_v3.ensemble_stats(per_seed_probs)
    p_raw = ens["mean"]
    p_std = ens["std"]
    oof_rows = np.flatnonzero(tr_mask)
    # wfcv_tcn returns OOF aligned to train rows -> scatter to a full-length
    # array so the conformal day-split can work on dataset row indices.
    oof_full = np.full(len(dataset), np.nan, dtype=np.float64)
    oof_train = np.column_stack(per_seed_oof)
    valid_oof = np.isfinite(oof_train)
    counts = np.count_nonzero(valid_oof, axis=1)
    sums = np.where(valid_oof, oof_train, 0.0).sum(axis=1)
    oof_full[oof_rows] = np.divide(sums, counts, out=np.full(len(oof_rows), np.nan),
                                   where=counts > 0)
    finite = np.isfinite(oof_full)
    if int(finite.sum()) < 3:
        raise ValueError("too few finite TCN OOF predictions to calibrate")

    # ---- split-conformal (ensemble_v4 style): disjoint days ----------------
    conf_report: dict[str, Any] = {"enabled": bool(conf_cfg.enabled)}
    conf_score: np.ndarray | None = None
    conf_reject: np.ndarray | None = None
    if conf_cfg.enabled:
        fit_idx, cal_idx = conformal_day_split(
            dataset, np.flatnonzero(finite), np.ones(int(finite.sum()), dtype=bool),
            conf_cfg.fit_frac)
        cal, cal_info = fit_calibration(oof_full[fit_idx], tgts.y[fit_idx],
                                        cfg.calibration)
        p_cal_all = np.asarray(
            cal.predict(np.clip(p_raw, 1e-12, 1.0 - 1e-12)), dtype=float)
        q, conf_score, conf_reject = conformal_abstain(
            p_cal_all, cal_idx, conf_cfg.alpha)
        conf_report = {
            "enabled": True, "alpha": conf_cfg.alpha,
            "score": conf_cfg.score, "fit_frac": conf_cfg.fit_frac,
            "n_fit_oof_rows": int(len(fit_idx)),
            "n_cal_oof_rows": int(len(cal_idx)),
            "conformal_quantile": q,
            "n_rejected_total": int(conf_reject.sum()),
            "coverage": float(1.0 - conf_reject.mean()),
            "n_rejected_val": int(conf_reject[va_mask].sum()),
            "coverage_val": float(1.0 - conf_reject[va_mask].mean())
            if int(va_mask.sum()) else float("nan"),
        }
        cal_info["conformal_split"] = conf_report
        cal_info["calibrator_fit"] = {
            "n_oof_fit": int(len(fit_idx)), "n_oof_total_finite": int(finite.sum())}
    else:
        fin_idx = np.flatnonzero(finite)
        cal, cal_info = fit_calibration(oof_full[fin_idx], tgts.y[fin_idx],
                                        cfg.calibration)
        p_cal_all = np.asarray(cal.predict(np.clip(p_raw, 1e-12, 1.0 - 1e-12)),
                               dtype=float)
    cal_info["oof_coverage"] = float(finite.mean())
    cal_info["n_oof"] = int(finite.sum())
    cal_info["ensemble"] = {
        "n_seeds": len(cfg.seeds),
        "mean_params": float(np.mean([i["params"] for i in per_seed_info])),
        "params_total": int(per_seed_info[0]["params"]) if per_seed_info else 0,
    }
    p_cal = p_cal_all
    segment_metrics = gbdt_v2.segment_calibration(dataset, p_cal)

    val_cal = p_cal[va_mask]
    val_y = np.asarray(tgts.y[va_mask], dtype=np.int64)
    val_c_r = pd.to_numeric(dataset[va_mask]["c_R"], errors="coerce").to_numpy(
        dtype=float)
    val_cost_ok = dataset[va_mask]["cost_ok"].to_numpy(dtype=bool)
    use_cr = tr_mask | va_mask
    cr_stats = gbdt_v2.conditional_returns(
        pd.to_numeric(dataset.loc[use_cr, "r_multiple"], errors="coerce").to_numpy(
            dtype=float),
        np.asarray(tgts.y[use_cr], dtype=np.int64))
    thr = gbdt_v2.select_threshold_v2(
        val_cal, val_y, cfg.threshold,
        val_days=dataset.loc[va_mask, "day"].to_numpy(),
        val_contracts=dataset.loc[va_mask, "contract_id"].to_numpy(),
        c_r_all=val_c_r, cost_ok_all=val_cost_ok,
        e1=cr_stats["E_r_given_y1"], e0=cr_stats["E_r_given_y0"])

    from nn_robot.backtest.metrics import wilson_lower_bound
    val_metrics: dict[str, Any] = {
        "threshold": thr.threshold, "status": thr.status,
        "n_cost_ok_base": thr.n_cost_ok_base,
        "cost_ok_base_share": thr.cost_ok_base_share,
        "n_selected_all": thr.n_selected, "n_final": thr.n_final,
        "n_hits": thr.n_hits,
        "precision": thr.precision, "recall": thr.recall,
        "final_trades_per_month": thr.final_trades_per_month,
        "selectivity": thr.selectivity,
        "n_candidates_per_month_est": thr.n_candidates_per_month_est,
        "c_r_median_final": thr.c_r_median_final,
        "cost_ok_after_threshold": thr.cost_ok_after_threshold,
        "ev": thr.ev, "p_min": thr.p_min, "ev_positive": thr.ev_positive,
        "wilson_lb_95": (wilson_lower_bound(thr.n_hits, thr.n_final)
                         if thr.n_final else None),
    }
    val_baselines = _baseline_metrics(val_y, thr, cr_stats, cfg, val_cal,
                                      val_cost_ok, val_c_r)

    test_power: dict[str, Any] = {}
    if te_mask.any():
        te_cost_ok = dataset[te_mask]["cost_ok"].to_numpy(dtype=bool)
        te_c_r = pd.to_numeric(dataset[te_mask]["c_R"], errors="coerce").to_numpy(
            dtype=float)
        if thr.threshold is not None:
            p_test = p_cal[te_mask]
            sel = (p_test >= thr.threshold) & te_cost_ok
            n_tt = int(sel.sum())
            n_th = int((np.asarray(tgts.y[te_mask], dtype=np.int64)[sel] == 1).sum())
            te_days = pd.DatetimeIndex(pd.to_datetime(
                dataset[te_mask]["day"])).normalize().to_numpy()
            months = max(1.0, float(len(np.unique(te_days))) / 30.44)
            test_power = {
                "n_candidates": int(te_mask.sum()),
                "n_cost_ok_base": int(te_cost_ok.sum()),
                "n_selected": n_tt, "n_hits": n_th,
                "precision": float(n_th / n_tt) if n_tt else 0.0,
                "wilson_lb_95": (wilson_lower_bound(n_th, n_tt) if n_tt else None),
                "final_trades_per_month": float(n_tt / months),
                "c_r_median_final": float(np.median(te_c_r[sel])) if n_tt else None,
            }
        else:
            test_power = {"reason": "no_threshold",
                          "n_cost_ok_base": int(te_cost_ok.sum())}

    used = [f for f in all_folds if f.get("used")]
    aucprs = [f["aucpr"] for f in used if f.get("aucpr") is not None]
    arr = np.asarray(aucprs, dtype=float)
    wf_mean = float(arr.mean()) if len(arr) else float("nan")
    wf_std = float(arr.std(ddof=0)) if len(arr) > 1 else float("nan")

    pred, pred_abstain = _predictions_pair(
        dataset, p_raw, p_cal, p_std, per_seed_probs, cfg.seeds, conf_cfg,
        conf_score, conf_reject)

    ensemble_uncertainty = {
        "mean_p_std": float(np.nanmean(p_std)),
        "pct90_p_std": float(np.nanquantile(p_std, 0.90)),
        "max_p_std": float(np.nanmax(p_std)),
        "n_seeds": int(len(cfg.seeds)),
    }
    res: dict[str, Any] = {
        "model_kind": "tcn",
        "seeds": [int(s) for s in cfg.seeds],
        "feature_names": list(feats),
        "feature_count_without_cat": len(num_feats),
        "cat_column": cfg.cat_column,
        "per_seed_fit": per_seed_info,
        "calibration": cal_info,
        "conformal": conf_report,
        "conditional_returns": cr_stats,
        "threshold": _threshold_dict(thr),
        "val_metrics": val_metrics,
        "val_baselines": val_baselines,
        "test_power": test_power,
        "segment_metrics": segment_metrics,
        "oof": {"coverage": float(finite.mean()), "n_oof": int(finite.sum())},
        "cost_stats": cost_stats,
        "ensemble_uncertainty": ensemble_uncertainty,
        "wf_cv": {
            "aucpr_mean": wf_mean,
            "aucpr_std": wf_std,
            "n_used_folds": sum(1 for f in all_folds if f.get("used"))
            // max(1, len(cfg.seeds)) if len(cfg.seeds) else 0,
            "wf_aucpr_per_seed": per_seed_wf,
            "fold_results": all_folds,
        },
        "params_total": int(per_seed_info[0]["params"]) if per_seed_info else 0,
        "run_time_sec": float(time.perf_counter() - t0),
        "device": device,
        "X_bytes": int(X.nbytes),
    }
    return res, pred, pred_abstain, models, pp, cal


def _predictions_pair(
    dataset: pd.DataFrame,
    p_raw: np.ndarray,
    p_cal: np.ndarray,
    p_std: np.ndarray,
    per_seed_probs: Sequence[Sequence[float]],
    seeds: Sequence[int],
    conf_cfg: ConformalD5Config | None,
    conf_score: np.ndarray | None,
    conf_reject: np.ndarray | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``predictions_frame_d5`` + the judge-ready abstain variant.

    The abstain variant (``predictions_abstain.parquet``) masks rejected rows'
    ranking scores (``p_raw`` + every ``p_seed_<i>``) with ``0.0`` -- finite
    and valid for the judge (sklearn rejects non-finite AUC scores) yet sorted
    to the bottom of every within-day rank, so ±conformal compare under the
    exact same judge command.  Pure / deterministic; the shared logic lives in
    ``conformal_d5.predictions_abstain_variant``.
    """
    pred = predictions_frame_d5(
        dataset, conf_cfg,
        p_raw=p_raw, p_calibrated=p_cal, p_std=p_std,
        per_seed=per_seed_probs, seeds=seeds,
        conformal_score=conf_score, conformal_reject=conf_reject)
    if conf_cfg is not None and conf_cfg.enabled:
        if conf_reject is None:
            raise ValueError("conf_reject required for the abstain variant")
        return pred, predictions_abstain_variant(pred, conf_reject)
    return pred, pred.copy()


# ---------------------------------------------------------------------------
# Artifacts / reports
# ---------------------------------------------------------------------------


def _save_ensemble(models: list, pp: dict[str, Any], calibrator: Any,
                   out_dir: Path) -> dict[str, str]:
    """Persist per-seed state_dicts + preprocessor + calibrator; return sha map."""
    artifacts: dict[str, str] = {}
    for model, seed in zip(models, range(len(models))):
        path = out_dir / f"model_seed{seed}.pt"
        torch.save(model.state_dict(), path)
        artifacts[path.name] = _file_sha256(path)
    pp_path = out_dir / "preprocessor.joblib"
    joblib.dump(pp, pp_path)
    artifacts[pp_path.name] = _file_sha256(pp_path)
    cal_path = out_dir / "calibrator.joblib"
    joblib.dump(calibrator, cal_path)
    artifacts[cal_path.name] = _file_sha256(cal_path)
    return artifacts


def _write_report_md(out_md: Path, res: dict[str, Any], predictions: pd.DataFrame,
                     run_id: str, git_sha: str, cfg: tcn_v3.TcnV3Config,
                     smoke: bool) -> None:
    thr = res["threshold"]
    lines = [
        f"# train_d5 D5 tail-first TCN — {run_id}",
        "",
        f"- git_sha: `{git_sha}`; seeds: {res['seeds']}; smoke: {smoke}",
        f"- WFCV PR-AUC (mean/std across seeds): {res['wf_cv']['aucpr_mean']:.4f} ± "
        f"{res['wf_cv']['aucpr_std']:.4f} (used folds {res['wf_cv']['n_used_folds']}); "
        f"per-seed: {[f'{v:.4f}' for v in res['wf_cv']['wf_aucpr_per_seed']]}",
        f"- conditional returns: E[r|y=1]={res['conditional_returns']['E_r_given_y1']:.4f}, "
        f"E[r|y=0]={res['conditional_returns']['E_r_given_y0']:.4f}",
        f"- conformal: {res['conformal']}",
        "",
        "## Input matrix (explicit adapter feature list, store schema order)",
        "",
        "| parameter | value |",
        "|---|---|",
        f"| window (W) | {cfg.window} |",
        f"| n_features (channels, no cat) | {res['feature_count_without_cat']} |",
        f"| categorical | {cfg.cat_column} |",
        f"| d_model | {cfg.d_model} |",
        f"| blocks | {cfg.blocks} |",
        f"| kernel / dropout | {cfg.kernel} / {cfg.dropout} |",
        f"| max_epochs / lr / batch | {cfg.max_epochs} / {cfg.lr} / {cfg.batch_size} |",
        f"| seeds (ensemble {len(cfg.seeds)}) | {list(cfg.seeds)} |",
        f"| WFCV folds / purge / embargo | {cfg.walk_forward.folds} / "
        f"{cfg.walk_forward.purge_trading_days} / "
        f"{cfg.walk_forward.embargo_trading_days} |",
        f"| params (per seed, < 2M) | {res['params_total']} |",
        f"| device / amp_bf16 | {res['device']} / {cfg.amp_bf16} |",
        "",
        "## Threshold (val, final set, cost-ok)",
        "",
        "| metric | value |",
        "|---|---|",
        f"| status | {thr['status']} |",
        f"| threshold | {thr['threshold']} |",
        f"| reason | {thr['reason']} |",
        f"| final_trades_per_month | {thr['final_trades_per_month']:.2f} |",
        f"| n_selected (all val) | {thr['n_selected']} |",
        f"| n_final (cost-ok) | {thr['n_final']} |",
        f"| n_hits | {thr['n_hits']} |",
        f"| precision | {thr['precision']} |",
        f"| EV (honest) | {thr['ev']} |",
        f"| p_min (EV>0) | {thr['p_min']} |",
        "",
        "## Segments (calibrated)",
        "",
        "| segment | n | y_rate | ece | brier |",
        "|---|---|---|---|---|",
    ]
    for seg, m in res["segment_metrics"].items():
        lines.append(f"| {seg} | {m['n']} | {m['y_rate']:.4f} |"
                     f" {m['ece']:.4f} | {m['brier']:.4f} |")
    lines += ["", "## Test (power-check, one run, not used for selection)", ""]
    tp = res["test_power"]
    if tp:
        lines.append("| metric | value |")
        lines.append("|---|---|")
        for k, v in tp.items():
            vv = f"{v:.4f}" if isinstance(v, float) else v
            lines.append(f"| {k} | {vv} |")
    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# --smoke: FULL adapter path + 1 CPU training step on a REAL-F4/F5 slice
# ---------------------------------------------------------------------------


def _smoke_config() -> tcn_v3.TcnV3Config:
    """Small CPU config (mirrors the pipeline, not the budget)."""
    return tcn_v3.TcnV3Config(
        window=12, d_model=16, blocks=2, kernel=3, dropout=0.10,
        max_epochs=1, lr=1e-3, weight_decay=1e-5, batch_size=64,
        early_stopping_rounds=2, early_stopping_eval_frac=0.15,
        device="cpu", amp_bf16=False, seeds=(7,),
        walk_forward=gbdt_v2.WfCvV2Config(
            folds=3, purge_trading_days=30, embargo_trading_days=5,
            min_train_fraction=0.05, require_used_folds=0),
        baselines=gbdt_v2.BaselinesV2Config(always_long=False, random_seeds=()),
    )


def _check_cuda_off() -> bool:
    """True unless CUDA tensors are actually allocated (smoke uses CPU)."""
    return bool(torch.cuda.is_available()) is False or torch.cuda.memory_allocated() == 0


@contextlib.contextmanager
def _traced_peak() -> Callable[[], int]:
    tracemalloc.start()
    try:
        yield lambda: int(tracemalloc.get_traced_memory()[1])
    finally:
        tracemalloc.stop()


def _smoke_slice(dataset: pd.DataFrame, n: int) -> pd.DataFrame:
    """Deterministic contract slice with train+val/test coverage (no RNG)."""
    cids = np.array(sorted(set(dataset["contract_id"].astype(str).unique().tolist())))
    if len(cids) < n:
        raise ValueError(f"smoke: only {len(cids)} contracts available")
    grp = dataset.assign(_tr=dataset["segment"].astype(str) == "train",
                         _val=dataset["segment"].astype(str) == "val",
                         _test=dataset["segment"].astype(str) == "test") \
        .groupby("contract_id")
    has_train = grp["_tr"].any()
    has_val = grp["_val"].any()
    has_test = grp["_test"].any()

    def _spread(cands: list[str], k: int) -> list[str]:
        cands = list(dict.fromkeys(cands))
        if len(cands) <= k:
            return cands
        idx = np.linspace(0, len(cands) - 1, k).round().astype(int)
        return [cands[i] for i in idx]

    fit_cand = [c for c in cids.tolist()
                if bool(has_train.get(c, False))
                and (bool(has_val.get(c, False)) or bool(has_test.get(c, False)))]
    test_cand = [c for c in cids.tolist() if bool(has_test.get(c, False))]
    if not fit_cand:
        fit_cand = [c for c in cids.tolist() if bool(has_train.get(c, False))]
    k_test = min(2, len(test_cand)) if test_cand else 0
    k_fit = n - k_test
    if k_fit < 1:
        k_fit, k_test = 1, min(n - 1, len(test_cand)) if test_cand else 0
    picks = _spread(fit_cand, k_fit) + _spread(test_cand, k_test)
    pool = cids.tolist()
    for c in pool:
        if len(picks) >= n:
            break
        if c not in picks:
            picks.append(c)
    pick = set(picks[:n])
    idx = dataset["contract_id"].astype(str).isin(pick).to_numpy()
    return dataset.loc[idx].reset_index(drop=True)


def _run_smoke(args: argparse.Namespace, cfg_path: Path, block: dict,
               out_root: Path, reports_dir: Path) -> int:
    """Deterministic smoke: full adapter on real F4/F5 slice, 1 training step."""
    labels_long = PROJECT_ROOT / block.get(
        "labels_long", "data/processed/labels_v2/RUN-20261203-W02lab-1/long")
    labels_short = PROJECT_ROOT / block.get(
        "labels_short", "data/processed/labels_v2/RUN-20261203-W03lab-short/short")
    front = PROJECT_ROOT / block.get(
        "front_artifact", str(FRONT_DEFAULT.relative_to(PROJECT_ROOT)))
    fam_path = PROJECT_ROOT / block.get("families_config",
                                        "configs/contract_families.yaml")

    store, store_mode = resolve_store(block, args.store)
    with _traced_peak() as peak_now:
        dataset, info = dv5.build_dataset5(
            store, labels_long, labels_short)
        feats = info["features"]
        sub = _smoke_slice(dataset, max(1, int(args.smoke_contracts)))
        logger.info("smoke slice: %d contracts (%s), %d rows", sub["contract_id"]
                    .nunique(), store_mode, len(sub))

        cfg = _smoke_config()
        sec2asset = load_sec2asset(front)
        families = load_families(fam_path)
        go_ratios = load_go_ratios(fam_path)
        cost_model = CostModel(CostsConfig.from_yaml())
        sub, cost_stats = gbdt_v2.attach_costs_v2(sub, sec2asset, families,
                                                  cost_model, go_ratios=go_ratios)
        num_feats = [c for c in feats if c != cfg.cat_column]
        pp = tcn_v3.fit_sequence_preprocessor(sub, num_feats, cfg.cat_column,
                                              cfg.window)
        X, cat_ids = tcn_v3.build_sequences(sub, pp)
        tgts = _tcn_targets(sub, cfg)
        tr_mask = np.asarray(sub["segment"].astype(str) == "train", dtype=bool)
        if not tr_mask.any():
            raise ValueError("smoke slice has no train rows")
        weights = gbdt_v2.sample_weight_v2(sub, tr_mask)
        model, fit_info = tcn_v3.fit_tcn_model(sub, pp, X, cat_ids, tgts, cfg,
                                               7, "cpu", tr_mask, weights)
        p = tcn_v3.predict_tcn(model, X, cat_ids, cfg, "cpu")
        cuda_off = _check_cuda_off()
        peak_py = peak_now()
        x_bytes = int(X.nbytes)
        cost_stats = dict(cost_stats)
        cost_stats["c_R_cash_median"] = float(np.nanmedian(sub["c_R_cash"]))

    assert cuda_off, "smoke must never allocate a CUDA tensor (device='cpu')"
    assert x_bytes < 2 * 2 ** 30, f"smoke X tensor {x_bytes}B >= 2 GiB"
    assert peak_py < 2 * 2 ** 30, f"smoke tracemalloc peak {peak_py}B >= 2 GiB"

    pred = pd.DataFrame({
        "contract_id": sub["contract_id"].astype(str),
        "day": sub["day"],
        "side": sub["side"].astype(int),
        "segment": sub["segment"].astype(str),
        "y": tgts.y,
        "p_raw": p,
        "p_std": np.zeros(len(sub), dtype=np.float64),
        "p_seed_7": p,
        "c_R_cash": pd.to_numeric(sub["c_R_cash"], errors="coerce").to_numpy(),
    })

    run_id = SMOKE_RUN_ID
    version = "D5tcn/smoke"
    out_dir = out_root / version / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "smoke_predictions.parquet"
    pred.to_parquet(pred_path, index=False)

    model_path = out_dir / "model_seed7.pt"
    torch.save(model.state_dict(), model_path)
    artifacts = {"model_seed7.pt": _file_sha256(model_path),
                 "preprocessor.joblib": "skipped",
                 "smoke_predictions.parquet": _file_sha256(pred_path)}

    code_sha = _sha256_bytes(b"".join(_file_sha256(p).encode() for p in MODULES_CODE))
    config_sha = _file_sha256(cfg_path)
    git_sha = _git_sha()
    smoke_report = {
        "run_id": run_id,
        "model": "tcn",
        "version": version,
        "smoke": True,
        "git_sha": git_sha,
        "config_sha256": config_sha,
        "code_sha256": code_sha,
        "mode": f"{store_mode} slice / CPU / 1 training step",
        "store_path": str(store.relative_to(PROJECT_ROOT)
                          if store.is_relative_to(PROJECT_ROOT) else store),
        "store_mode": store_mode,
        "n_contracts": int(sub["contract_id"].nunique()),
        "n_rows": int(len(sub)),
        "split": {s: int((sub["segment"] == s).sum())
                  for s in ("train", "val", "test")},
        "n_features": len(feats),
        "adapter": {
            "store_mode": info["store_mode"],
            "n_o_features": info["o_feature_count"],
            "n_rows_total": info["n_rows"],
            "bijection": info["bijection"],
            "features_sha256": _sha256_bytes(
                json.dumps(feats, ensure_ascii=False).encode())[:12],
        },
        "training": {
            "window": cfg.window, "d_model": cfg.d_model, "blocks": cfg.blocks,
            "max_epochs": cfg.max_epochs, "seed": 7, "device": "cpu",
            "state_dict_sha256": fit_info["state_dict_sha256"],
            "params": fit_info["params"],
            "p_range": [float(p.min()), float(p.max())],
            "X_bytes": x_bytes,
            "tracemalloc_peak_under_2G": bool(peak_py < 2 * 2 ** 30),
            "cuda_allocated_bytes": int(torch.cuda.memory_allocated())
            if torch.cuda.is_available() else 0,
            "cuda_used": not cuda_off,
            "cost_stats": cost_stats,
        },
        "determinism": {
            "run_id_fixed": run_id,
            "started_utc_fixed": SMOKE_UTC_STAMP,
            "smoke_predictions_sha256": artifacts["smoke_predictions.parquet"],
            "note": "two runs must be byte-identical: same run_id + fixed clock "
                    "+ seeded single-thread CPU fit",
        },
        "started_utc": SMOKE_UTC_STAMP,
        "elapsed_sec": 0.0,
    }
    (out_dir / "smoke_report.json").write_text(
        json.dumps(smoke_report, indent=2, ensure_ascii=False), encoding="utf-8")

    stem = f"train_d5-{run_id}"
    (reports_dir / f"{stem}.json").write_text(
        json.dumps(smoke_report, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(
        "smoke OK: rows=%d contracts=%d feats=%d y=%.4f p=[%.4f, %.4f] "
        "c_R_cash_med=%.4f cuda_used=%s peak_py=%d X_bytes=%d state_sha=%s "
        "pred_sha=%s store=%s",
        len(sub), int(sub["contract_id"].nunique()), len(feats),
        float(sub["y"].mean()), float(p.min()), float(p.max()),
        cost_stats["c_R_cash_median"], not cuda_off, peak_py, x_bytes,
        fit_info["state_dict_sha256"][:12],
        artifacts["smoke_predictions.parquet"][:12], store_mode)
    logger.info("smoke artifacts at %s", out_dir)
    return 0


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg_path = args.config or CONFIG_DEFAULT
    cfg, block, conf = load_config(cfg_path)

    out_root = (args.out_root or PROJECT_ROOT / block.get(
        "out_root", "data/processed/models_v5"))
    reports_dir = args.reports_dir or PROJECT_ROOT / block.get("reports_root", "reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        return _run_smoke(args, cfg_path, block, out_root, reports_dir)

    labels_long = args.labels_long or PROJECT_ROOT / block.get(
        "labels_long", "data/processed/labels_v2/RUN-20261203-W02lab-1/long")
    labels_short = args.labels_short or PROJECT_ROOT / block.get(
        "labels_short", "data/processed/labels_v2/RUN-20261203-W03lab-short/short")
    front = args.front or PROJECT_ROOT / block.get(
        "front_artifact", str(FRONT_DEFAULT.relative_to(PROJECT_ROOT)))
    fam_path = args.families_config or PROJECT_ROOT / block.get(
        "families_config", "configs/contract_families.yaml")
    store, store_mode = resolve_store(block, args.store)
    run_id = args.run_id or f"RUN-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-d5tcn"
    version = str(block.get("version", "D5tcn/v1"))

    dataset, info = dv5.build_dataset5(store, labels_long, labels_short)
    feats = info["features"]
    logger.info(
        "%s: %d rows x %d cols, %d features (explicit adapter order, window=%d, "
        "cat=%s); split %s; O_*=%d",
        store_mode, len(dataset), dataset.shape[1], len(feats), cfg.window,
        cfg.cat_column, info["split"], info["o_feature_count"])
    logger.info("side bijection: %s", info["bijection"])
    if info["o_feature_count"]:
        n_na = sum(info["missing_by_feature"].get(c, 0)
                   for c in info["o_features"])
        logger.info("O_* NaN cells: %d (masked to channel zero)", n_na)

    sec2asset = load_sec2asset(front)
    families = load_families(fam_path)
    go_ratios = load_go_ratios(fam_path)
    cost_model = CostModel(CostsConfig.from_yaml())
    logger.info("cost: c_R filter vs max_cost_r=%.4f, tier1=%.3f%%, commission_basis=%s",
                cost_model.config.max_cost_r, cost_model.tier_pct(5_000_000),
                cost_model.config.commission_basis)

    code_sha = _sha256_bytes(b"".join(_file_sha256(p).encode() for p in MODULES_CODE))
    config_sha = _file_sha256(cfg_path)
    git_sha = _git_sha()

    out_dir = out_root / version / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    res, predictions, predictions_abstain, models, pp, cal = _run_d5_tcn(
        dataset, cfg, conf, feats, sec2asset, families, cost_model, go_ratios)
    elapsed = datetime.now(timezone.utc) - started

    artifacts = _save_ensemble(models, pp, cal, out_dir)
    pred_path = out_dir / "predictions.parquet"
    predictions.to_parquet(pred_path, index=False)
    artifacts["predictions.parquet"] = _file_sha256(pred_path)
    abstain_path = out_dir / "predictions_abstain.parquet"
    predictions_abstain.to_parquet(abstain_path, index=False)
    artifacts["predictions_abstain.parquet"] = _file_sha256(abstain_path)

    thr = res["threshold"]
    fit_result = dict(res)
    fit_result["run_id"] = run_id
    fit_result["version"] = version
    fit_result["store"] = str(
        store.relative_to(PROJECT_ROOT) if store.is_relative_to(PROJECT_ROOT) else store)
    fit_result["store_mode"] = store_mode
    fit_result["conformal"] = res["conformal"]
    fit_result["predictions"] = {
        "file": "predictions.parquet",
        "schema": predictions.columns.tolist(),
        "n_rows": int(len(predictions)),
        "n_rows_by_segment": {
            s: int((predictions["segment"] == s).sum())
            for s in ("train", "val", "test")},
        "sha256": artifacts["predictions.parquet"],
        "abstain_sha256": artifacts["predictions_abstain.parquet"],
        "p_calibrated_range": [float(predictions["p_calibrated"].min()),
                               float(predictions["p_calibrated"].max())],
        "p_std_range": [float(predictions["p_std"].min()),
                        float(predictions["p_std"].max())],
        "c_R_cash_range": [float(pd.to_numeric(predictions["c_R_cash"],
                                               errors="coerce").min()),
                           float(pd.to_numeric(predictions["c_R_cash"],
                                               errors="coerce").max())],
        "per_seed_columns": [f"p_seed_{s}" for s in res["seeds"]],
        "has_conformal": bool("conformal_reject" in predictions.columns),
    }
    (out_dir / "fit_result.json").write_text(
        json.dumps(fit_result, indent=2, ensure_ascii=False, allow_nan=True),
        encoding="utf-8")
    run_json = {
        "run_id": run_id, "model": "tcn", "version": version,
        "smoke": False, "git_sha": git_sha, "config": cfg.model_dump(),
        "store_mode": store_mode,
        "config_sha256": config_sha, "code_sha256": code_sha,
        "store_manifest": {"run_id": None, "split": info["split"],
                           "bijection": info["bijection"]},
        "front_artifact": str(
            front.relative_to(PROJECT_ROOT) if front.is_relative_to(PROJECT_ROOT) else front),
        "module_sha256": {str(p.relative_to(PROJECT_ROOT)): _file_sha256(p)
                          for p in MODULES_CODE},
        "artifacts_sha256": artifacts,
        "started_utc": str(started),
        "elapsed_sec": float(elapsed.total_seconds()),
        "gpu": tcn_v3.gpu_info(),
        "params_total": res["params_total"],
    }
    (out_dir / "run.json").write_text(
        json.dumps(run_json, indent=2, ensure_ascii=False, allow_nan=True),
        encoding="utf-8")
    manifest = {
        "run_id": run_id, "model": "tcn", "version": version,
        "artifacts_sha256": artifacts, "git_sha": git_sha,
        "config_sha256": config_sha, "code_sha256": code_sha,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    stem = f"train_d5-{run_id}"
    (reports_dir / f"{stem}.json").write_text(
        json.dumps(fit_result, indent=2, ensure_ascii=False, allow_nan=True),
        encoding="utf-8")
    _write_report_md(reports_dir / f"{stem}.md", res, predictions, run_id,
                     git_sha, cfg, False)

    logger.info(
        "tcn: status=%s reason=%s thr=%s precision=%s n_final=%d EV=%s "
        "wf_aucpr=%.4f±%.4f used_folds=%d params=%d seeds=%d p_std_mean=%.5f "
        "conformal_q=%.4f n_rej_val=%d run_time=%.1fs predictor_sha=%s",
        thr["status"], thr["reason"], thr["threshold"], thr["precision"],
        thr["n_final"], thr["ev"], res["wf_cv"]["aucpr_mean"],
        res["wf_cv"]["aucpr_std"], res["wf_cv"]["n_used_folds"],
        res["params_total"], len(res["seeds"]),
        res["ensemble_uncertainty"]["mean_p_std"],
        res["conformal"].get("conformal_quantile", float("nan")) if isinstance(
            res["conformal"], dict) else float("nan"),
        res["conformal"].get("n_rejected_val", 0) if isinstance(
            res["conformal"], dict) else 0,
        res["run_time_sec"], artifacts["predictions.parquet"][:12])
    logger.info("tcn artifacts at %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
