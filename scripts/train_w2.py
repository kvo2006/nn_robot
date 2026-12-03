"""W2 TCN on the F4/v1 feature store (PLAN-20261203-goal-recovery section W2, T-12).

CPU-side plumbing for the orchestrator. Reads the **read-only frozen** F4 store
(``data/processed/features_v4/F4/v1/f4.parquet``) through the adapter
``nn_robot.data.dataset_v4`` (re-joins the canonical ADR-0020 labels, renames
``split`` -> ``segment``, adds ``t1_day``/``cluster``/``au``/``cls_w`` and
asserts the side bijection), plus the frozen front calendar (contract_id ->
asset), ``configs/contract_families.yaml`` (family -> mpp/fee/go_ratio, ADR-0018
margin basis) and the project cost model.

The model reuses the D2 TCN (``nn_robot.models.tcn_v3``) via its low-level
helpers -- ``fit_sequence_preprocessor`` / ``build_sequences`` / ``fit_tcn_model``
/ ``wfcv_tcn`` / ``predict_tcn`` / ``ensemble_stats`` -- plus the E1 threshold/
calibration machinery (``gbdt_v2`` + ``baselines``), composed here with the
**explicit 160-feature W2 list** (``dataset_v4.f4_feature_columns``; the F3-style
``feature_columns_v3`` resolution is NOT used because F4 has no cluster / v2b
``*_na`` flags). ``tcn_v3.py`` and ``scripts/train_d2.py`` stay byte-identical.

Additions over train_d2:
- per-seed probabilities are written as ``p_seed_<i>`` columns in
  ``predictions.parquet`` (judge MED-3);
- ``--smoke`` runs the FULL adapter path on a small CPU slice of the REAL F4
  store + ONE ``fit_tcn_model`` training step (device='cpu', deterministic,
  asserts no CUDA tensor is ever allocated and peak memory < 2 GiB), writing a
  byte-identical ``smoke_predictions.parquet`` so two runs can be compared.

Artifacts (non-smoke):
    data/processed/models_v4/W2tcn/v1/<run>/
        model_seed<seed>.pt ; preprocessor.joblib ; calibrator.joblib
        predictions.parquet ; fit_result.json ; run.json ; manifest.json
plus ``reports/train_w2-<run>.{json,md}``. test is never read for selection.

Usage:
    .\\scripts\\run.ps1 scripts\\train_w2.py --run-id RUN-... --config configs/train_w2.yaml
    .\\scripts\\run.ps1 scripts\\train_w2.py --smoke --config configs/train_w2.yaml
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
from nn_robot.data import dataset_v4 as dv4
from nn_robot.data.transport import PROJECT_ROOT
from nn_robot.models import gbdt_v2, tcn_v3
from nn_robot.models.baselines import fit_calibration

logger = logging.getLogger("train_w2")

CONFIG_DEFAULT = PROJECT_ROOT / "configs" / "train_w2.yaml"
FRONT_DEFAULT = PROJECT_ROOT / "data" / "reference" / "front_v2" \
    / "RUN-20261201-062645-b199927" / "front_calendar.parquet"
MODULES_CODE = (
    PROJECT_ROOT / "src" / "nn_robot" / "models" / "tcn_v3.py",
    PROJECT_ROOT / "src" / "nn_robot" / "models" / "gbdt_v2.py",
    PROJECT_ROOT / "src" / "nn_robot" / "models" / "baselines.py",
    PROJECT_ROOT / "src" / "nn_robot" / "data" / "dataset_v4.py",
    PROJECT_ROOT / "src" / "nn_robot" / "data" / "weights.py",
    PROJECT_ROOT / "src" / "nn_robot" / "backtest" / "costs.py",
    PROJECT_ROOT / "scripts" / "train_w2.py",
)

#: Fixed clock for --smoke so two runs are byte-identical to the second.
SMOKE_UTC_STAMP = "2026-12-04T00:00:00+00:00"
SMOKE_RUN_ID = "smoke-w2-cpu"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="W2 TCN on the frozen F4/v1 store (train+val only).")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--config", default=None, type=Path)
    parser.add_argument("--f4-dir", default=None, type=Path)
    parser.add_argument("--labels-long", default=None, type=Path)
    parser.add_argument("--labels-short", default=None, type=Path)
    parser.add_argument("--front", default=None, type=Path)
    parser.add_argument("--families-config", default=None, type=Path)
    parser.add_argument("--out-root", default=None, type=Path)
    parser.add_argument("--reports-dir", default=None, type=Path)
    parser.add_argument("--smoke", action="store_true",
                        help="full adapter path + 1 CPU training step on a small "
                             "slice of the REAL F4 (no test label access issues)")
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


def load_config(path: Path) -> tuple[tcn_v3.TcnV3Config, dict]:
    """Load ``train_w2:`` block; return (pydantic cfg, raw block for paths)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    block = raw["train_w2"]
    cfg = tcn_v3.TcnV3Config.model_validate(block)
    return cfg, block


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
# Composed W2 TCN pipeline (mirrors train_tcn_v3 with an explicit 160 list)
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


def _run_w2_tcn(
    dataset: pd.DataFrame,
    cfg: tcn_v3.TcnV3Config,
    feats: Sequence[str],
    sec2asset: dict[str, str],
    families: dict[str, tuple[float, float]],
    cost_model: Any,
    go_ratios: dict[str, float],
) -> tuple[dict[str, Any], pd.DataFrame, list, dict[str, Any], Any]:
    """Five-seed W2 TCN: WFCV OOF + calibration + val threshold + test power.

    Mirrors ``tcn_v3.train_tcn_v3`` body with an explicit feature list and
    per-seed prediction columns (MED-3). Never reads test for selection.
    Returns ``(res_dict, predictions, models, preprocessor, calibrator)``.
    """
    t0 = time.perf_counter()
    dataset = dataset[dataset["segment"].astype(str).isin(
        ["train", "val", "test"])].reset_index(drop=True)
    feats = [str(c) for c in feats]
    dv4.guard_no_label_leak(feats)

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
        raise ValueError("train_w2 needs non-empty train and val segments")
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
    oof_arr = np.column_stack(per_seed_oof)
    valid_oof = np.isfinite(oof_arr)
    counts = np.count_nonzero(valid_oof, axis=1)
    sums = np.where(valid_oof, oof_arr, 0.0).sum(axis=1)
    oof = np.divide(sums, counts, out=np.full(len(counts), np.nan),
                    where=counts > 0)
    finite = np.isfinite(oof)
    if int(finite.sum()) < 2:
        raise ValueError("too few finite TCN OOF predictions to calibrate")

    cal, cal_info = fit_calibration(oof[finite], tgts.y[oof_rows][finite],
                                    cfg.calibration)
    cal_info["oof_coverage"] = float(finite.mean())
    cal_info["n_oof"] = int(finite.sum())
    cal_info["ensemble"] = {
        "n_seeds": len(cfg.seeds),
        "mean_params": float(np.mean([i["params"] for i in per_seed_info])),
        "params_total": int(per_seed_info[0]["params"]) if per_seed_info else 0,
    }
    p_cal = np.asarray(cal.predict(np.clip(p_raw, 1e-12, 1.0 - 1e-12)),
                       dtype=float)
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

    pred = gbdt_v2.prediction_frame(dataset, p_raw, p_cal)
    pred["p_std"] = p_std
    for i, seed in enumerate([int(s) for s in cfg.seeds]):
        pred[f"p_seed_{seed}"] = per_seed_probs[i]
    pred = pred[tcn_v3.PREDICTIONS_SCHEMA_TCN + [f"p_seed_{seed}" for seed in cfg.seeds]]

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
    return res, pred, models, pp, cal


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
        f"# train_w2 W2 TCN — {run_id}",
        "",
        f"- git_sha: `{git_sha}`; seeds: {res['seeds']}; smoke: {smoke}",
        f"- WFCV PR-AUC (mean/std across seeds): {res['wf_cv']['aucpr_mean']:.4f} ± "
        f"{res['wf_cv']['aucpr_std']:.4f} (used folds {res['wf_cv']['n_used_folds']}); "
        f"per-seed: {[f'{v:.4f}' for v in res['wf_cv']['wf_aucpr_per_seed']]}",
        f"- conditional returns: E[r|y=1]={res['conditional_returns']['E_r_given_y1']:.4f}, "
        f"E[r|y=0]={res['conditional_returns']['E_r_given_y0']:.4f}",
        "",
        "## Input matrix (explicit W2 feature list, F4 schema order)",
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
# --smoke: FULL adapter path + 1 CPU training step on a REAL-F4 slice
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


def _run_smoke(args: argparse.Namespace, cfg_path: Path, block: dict,
               out_root: Path, reports_dir: Path) -> int:
    """Deterministic smoke: full adapter on real F4, slice, 1 training step."""

    # ---- full data path (adapter reads the REAL frozen F4 + labels) --------
    f4_dir = PROJECT_ROOT / block.get("f4_dir", "data/processed/features_v4/F4/v1")
    labels_long = PROJECT_ROOT / block.get(
        "labels_long", "data/processed/labels_v2/RUN-20261203-W02lab-1/long")
    labels_short = PROJECT_ROOT / block.get(
        "labels_short", "data/processed/labels_v2/RUN-20261203-W03lab-short/short")
    front = PROJECT_ROOT / block.get(
        "front_artifact", str(FRONT_DEFAULT.relative_to(PROJECT_ROOT)))
    fam_path = PROJECT_ROOT / block.get("families_config",
                                        "configs/contract_families.yaml")

    with _traced_peak() as peak_now:
        dataset, info = dv4.build_dataset4(
            f4_dir / "f4.parquet", labels_long, labels_short)
        feats = info["features"]

        # deterministic slice: prefer contracts that carry non-train rows so the
        # smoke actually scores val/test rows too; fall back to an even spread
        # across the sorted timeline (no RNG; stable for byte-identity)
        n = max(1, int(args.smoke_contracts))
        cids = dataset["contract_id"].astype(str).unique()
        cids = np.array(sorted(set(cids.tolist())))
        if len(cids) < n:
            raise ValueError(f"smoke: only {len(cids)} contracts available")
        nontr = (dataset["segment"].astype(str) != "train").to_numpy()
        grp = dataset.assign(_tr=(dataset["segment"].astype(str) == "train"),
                             _val=(dataset["segment"].astype(str) == "val"),
                             _test=(dataset["segment"].astype(str) == "test")) \
            .groupby("contract_id")
        has_train = grp["_tr"].any()
        has_val = grp["_val"].any()
        has_test = grp["_test"].any()

        def _spread(cands: list[str], k: int) -> list[str]:
            cands = list(dict.fromkeys(cands))  # drop dup, keep order
            if len(cands) <= k:
                return cands
            idx = np.linspace(0, len(cands) - 1, k).round().astype(int)
            return [cands[i] for i in idx]

        # fit needs train rows; scoring needs val/test rows. Front contracts live
        # ~1 quarter so no single one spans all three segments -> pick a mix.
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
        # top up if the union is short (e.g. tiny universe)
        pool = cids.tolist()
        for c in pool:
            if len(picks) >= n:
                break
            if c not in picks:
                picks.append(c)
        pick = set(picks[:n])
        idx = dataset["contract_id"].astype(str).isin(pick).to_numpy()
        sub = dataset.loc[idx].reset_index(drop=True)
        logger.info("smoke slice: %d contracts, %d rows (train %d / val %d / test %d)",
                    len(pick), len(sub), int((sub["segment"] == "train").sum()),
                    int((sub["segment"] == "val").sum()),
                    int((sub["segment"] == "test").sum()))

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
    })

    # ---- deterministic artifacts (fixed run_id / clock) ---------------------
    run_id = SMOKE_RUN_ID
    version = "W2tcn/smoke"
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
        "mode": "real-F4 slice / CPU / 1 training step",
        "n_contracts": len(pick),
        "n_rows": int(len(sub)),
        "split": {s: int((sub["segment"] == s).sum())
                  for s in ("train", "val", "test")},
        "n_features": len(feats),
        "adapter": {
            "n_f4_rows": info["n_rows"],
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

    stem = f"train_w2-{run_id}"
    (reports_dir / f"{stem}.json").write_text(
        json.dumps(smoke_report, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(
        "smoke OK: rows=%d contracts=%d feats=%d y=%.4f p=[%.4f, %.4f] "
        "cuda_used=%s peak_py=%d X_bytes=%d state_sha=%s pred_sha=%s",
        len(sub), len(pick), len(feats), float(sub["y"].mean()), float(p.min()),
        float(p.max()), not cuda_off, peak_py, x_bytes,
        fit_info["state_dict_sha256"][:12], artifacts["smoke_predictions.parquet"][:12])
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
    cfg, block = load_config(cfg_path)

    out_root = (args.out_root or PROJECT_ROOT / block.get(
        "out_root", "data/processed/models_v4"))
    reports_dir = args.reports_dir or PROJECT_ROOT / block.get("reports_root", "reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        return _run_smoke(args, cfg_path, block, out_root, reports_dir)

    f4_dir = (args.f4_dir or PROJECT_ROOT / block.get(
        "f4_dir", "data/processed/features_v4/F4/v1"))
    labels_long = args.labels_long or PROJECT_ROOT / block.get(
        "labels_long", "data/processed/labels_v2/RUN-20261203-W02lab-1/long")
    labels_short = args.labels_short or PROJECT_ROOT / block.get(
        "labels_short", "data/processed/labels_v2/RUN-20261203-W03lab-short/short")
    front = args.front or PROJECT_ROOT / block.get(
        "front_artifact", str(FRONT_DEFAULT.relative_to(PROJECT_ROOT)))
    fam_path = args.families_config or PROJECT_ROOT / block.get(
        "families_config", "configs/contract_families.yaml")
    run_id = args.run_id or f"RUN-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-w2tcn"
    version = str(block.get("version", "W2tcn/v1"))

    dataset, info = dv4.build_dataset4(f4_dir / "f4.parquet", labels_long,
                                       labels_short)
    feats = info["features"]
    logger.info(
        "F4: %d rows x %d cols, %d features (explicit schema order, window=%d, "
        "cat=%s); split %s",
        len(dataset), dataset.shape[1], len(feats), cfg.window, cfg.cat_column,
        info["split"])
    logger.info("side bijection: %s", info["bijection"])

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
    res, predictions, models, pp, cal = _run_w2_tcn(
        dataset, cfg, feats, sec2asset, families, cost_model, go_ratios)
    elapsed = datetime.now(timezone.utc) - started

    artifacts = _save_ensemble(models, pp, cal, out_dir)
    pred_path = out_dir / "predictions.parquet"
    predictions.to_parquet(pred_path, index=False)
    artifacts["predictions.parquet"] = _file_sha256(pred_path)

    thr = res["threshold"]
    fit_result = dict(res)
    fit_result["run_id"] = run_id
    fit_result["version"] = version
    fit_result["f4_dir"] = str(
        f4_dir.relative_to(PROJECT_ROOT) if f4_dir.is_relative_to(PROJECT_ROOT) else f4_dir)
    fit_result["predictions"] = {
        "file": "predictions.parquet",
        "schema": predictions.columns.tolist(),
        "n_rows": int(len(predictions)),
        "n_rows_by_segment": {
            s: int((predictions["segment"] == s).sum())
            for s in ("train", "val", "test")},
        "sha256": artifacts["predictions.parquet"],
        "p_calibrated_range": [float(predictions["p_calibrated"].min()),
                               float(predictions["p_calibrated"].max())],
        "p_std_range": [float(predictions["p_std"].min()),
                        float(predictions["p_std"].max())],
        "per_seed_columns": [f"p_seed_{s}" for s in res["seeds"]],
    }
    (out_dir / "fit_result.json").write_text(
        json.dumps(fit_result, indent=2, ensure_ascii=False, allow_nan=True),
        encoding="utf-8")
    run_json = {
        "run_id": run_id, "model": "tcn", "version": version,
        "smoke": False, "git_sha": git_sha, "config": cfg.model_dump(),
        "config_sha256": config_sha, "code_sha256": code_sha,
        "f4_manifest": {"run_id": None, "split": info["split"],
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

    stem = f"train_w2-{run_id}"
    (reports_dir / f"{stem}.json").write_text(
        json.dumps(fit_result, indent=2, ensure_ascii=False, allow_nan=True),
        encoding="utf-8")
    _write_report_md(reports_dir / f"{stem}.md", res, predictions, run_id,
                     git_sha, cfg, False)

    logger.info(
        "tcn: status=%s reason=%s thr=%s precision=%s n_final=%d EV=%s "
        "wf_aucpr=%.4f±%.4f used_folds=%d params=%d seeds=%d p_std_mean=%.5f "
        "run_time=%.1fs predictor_sha=%s",
        thr["status"], thr["reason"], thr["threshold"], thr["precision"],
        thr["n_final"], thr["ev"], res["wf_cv"]["aucpr_mean"],
        res["wf_cv"]["aucpr_std"], res["wf_cv"]["n_used_folds"],
        res["params_total"], len(res["seeds"]),
        res["ensemble_uncertainty"]["mean_p_std"], res["run_time_sec"],
        artifacts["predictions.parquet"][:12])
    logger.info("tcn artifacts at %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
