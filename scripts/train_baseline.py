"""Train step-8 baseline models (logit / XGBoost-GPU) on a frozen dataset.

Reads ``data/processed/datasets/<feature_set>/<version>/<SECID>.parquet``
(concatenated; features.md section 6 schema) and the ``models:`` block of
``configs/features.yaml``, trains the requested baselines on train + validation
only (test is never touched, ADR-0012), and persists spec-10 artifacts:

    data/processed/models/<model>/<version>/
        model.json    (XGBoost booster) | model.joblib (logit)
        preprocessor.joblib             # scaler/median/onehot/categories
        calibrator.joblib               # isotonic / platt
        fit_result.json                 # metrics + threshold + calibration
        run.json                        # seed, hashes, versions, git sha
        manifest.json                   # artifact SHA256 index

Usage:
    .\\scripts\\run.ps1 scripts\\train_baseline.py \\
        --run-id RUN-... --side long --feature-set F1 --version v1 --models logit,xgb
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import yaml

from nn_robot.data.transport import PROJECT_ROOT
from nn_robot.models import baselines as bl

logger = logging.getLogger("train_baseline")

DATASETS_DEFAULT = PROJECT_ROOT / "data" / "processed" / "datasets"
MODELS_DEFAULT = PROJECT_ROOT / "data" / "processed" / "models"
REPORTS_DEFAULT = PROJECT_ROOT / "reports"
FEATURES_YAML = PROJECT_ROOT / "configs" / "features.yaml"
MODELS_CODE = PROJECT_ROOT / "src" / "nn_robot" / "models" / "baselines.py"
SELF = PROJECT_ROOT / "scripts" / "train_baseline.py"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train baseline models (step 8) on a frozen dataset."
    )
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--side", default="long", choices=["long", "short"])
    parser.add_argument("--feature-set", default="F1")
    parser.add_argument("--version", default="v1")
    parser.add_argument(
        "--models", default="logit,xgb",
        help="comma-separated subset of logit,xgb",
    )
    parser.add_argument("--datasets-dir", default=None, type=Path)
    parser.add_argument("--models-dir", default=None, type=Path)
    parser.add_argument("--reports-dir", default=None, type=Path)
    parser.add_argument("--config", default=None, type=Path)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=10,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def _file_sha256(path: Path) -> str:
    return _sha256_bytes(path.read_bytes()) if path.exists() else "missing"


def load_dataset(datasets_dir: Path, feature_set: str, version: str) -> tuple[pd.DataFrame, str]:
    """Concatenate per-contract dataset parquets; return (df, manifest sha256)."""
    d = datasets_dir / feature_set / version
    if not d.is_dir():
        raise FileNotFoundError(f"dataset dir not found: {d}")
    manifest_path = d / "manifest.json"
    manifest_sha = (
        _sha256_bytes(manifest_path.read_bytes())
        if manifest_path.exists() else "missing"
    )
    frames = [pd.read_parquet(p) for p in sorted(d.glob("*.parquet"))]
    if not frames:
        raise FileNotFoundError(f"no dataset parquets under {d}")
    df = pd.concat(frames, ignore_index=True)
    logger.info("loaded %d dataset rows from %d parquets (%s/%s)",
                len(df), len(frames), feature_set, version)
    return df, manifest_sha


def _save_model(model, pp: dict, calibrator, out_dir: Path, kind: str
                ) -> dict[str, str]:
    """Persist model/preprocessor/calibrator; return artifact sha256 index."""
    artifacts: dict[str, str] = {}
    if kind == "xgb":
        model_path = out_dir / "model.json"
        model.save_model(str(model_path))
    else:
        model_path = out_dir / "model.joblib"
        joblib.dump(model, model_path)
    artifacts[model_path.name] = _file_sha256(model_path)
    pp_path = out_dir / "preprocessor.joblib"
    joblib.dump(pp, pp_path)
    artifacts[pp_path.name] = _file_sha256(pp_path)
    cal_path = out_dir / "calibrator.joblib"
    joblib.dump(calibrator, cal_path)
    artifacts[cal_path.name] = _file_sha256(cal_path)
    return artifacts


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg_path = args.config or FEATURES_YAML
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    models_raw = raw_cfg["models"]
    cfg = bl.BaselinesConfig.model_validate(models_raw)
    decision_time_utc = str(raw_cfg.get("decision_time_utc", "15:55"))
    window_utc_min = tuple(raw_cfg.get("window_utc_min", ["15:45", "16:05"]))

    datasets_dir = args.datasets_dir or DATASETS_DEFAULT
    models_dir = args.models_dir or MODELS_DEFAULT
    reports_dir = args.reports_dir or REPORTS_DEFAULT
    dataset, manifest_sha = load_dataset(datasets_dir, args.feature_set, args.version)

    bl.feature_columns(dataset)   # validates the contract columns early
    for seg in ("train", "val"):
        if not bl.segment_mask(dataset, seg).any():
            logger.error("dataset has empty segment %r (needed for training)", seg)
            return 2

    chosen = [m for m in re.split(r"[\s,;]+", args.models) if m]
    bad = [m for m in chosen if m not in ("logit", "xgb")]
    if not chosen or bad:
        logger.error("unknown models: %s (use logit,xgb)", bad or args.models)
        return 2

    code_sha = _sha256_bytes(MODELS_CODE.read_bytes() + SELF.read_bytes())
    config_sha = _sha256_bytes(cfg_path.read_bytes())
    git_sha = _git_sha()

    for kind in chosen:
        out_dir = models_dir / kind / args.version
        out_dir.mkdir(parents=True, exist_ok=True)
        from datetime import datetime, timezone
        started = datetime.now(timezone.utc)
        res = bl.train_baseline(
            dataset, cfg, model_kind=kind,
            decision_time_utc=decision_time_utc,
            window_utc_min=window_utc_min,
        )
        elapsed = datetime.now(timezone.utc) - started

        artifacts = _save_model(res.model, res.preprocessor, res.calibrator,
                                out_dir, kind)
        thr = res.threshold_result
        fit_result = {
            "model_kind": kind,
            "run_id": args.run_id,
            "side": args.side,
            "feature_set": args.feature_set,
            "version": args.version,
            "feature_names": res.feature_names,
            "calibration": res.calibration,
            "threshold": {
                "status": thr.status,
                "reason": thr.reason,
                "threshold": thr.threshold,
                "channel": thr.channel,
                "n_candidates": thr.n_candidates,
                "months": thr.months,
                "expected_trades_per_month": thr.expected_trades_per_month,
                "n_candidates_per_month_est": thr.n_candidates_per_month_est,
                "precision": thr.precision,
                "recall": thr.recall,
                "n_selected": thr.n_selected,
                "n_hits": thr.n_hits,
                "best_effort": thr.best_effort,
                "curve": thr.curve,
            },
            "wf_cv": {
                "aucpr_mean": res.wf_aucpr_mean,
                "aucpr_std": res.wf_aucpr_std,
                "fold_aucprs": res.wf_fold_aucprs,
            },
            "train_metrics": res.train_metrics,
            "val_metrics": res.val_metrics,
            "val_daily_metrics": res.val_daily_metrics,
            "oof_metrics": res.oof_metrics,
            "run_time_sec": res.run_time_sec,
        }
        (out_dir / "fit_result.json").write_text(
            json.dumps(fit_result, indent=2, ensure_ascii=False,
                       allow_nan=True), encoding="utf-8"
        )
        run_json = {
            "run_id": args.run_id,
            "side": args.side,
            "feature_set": args.feature_set,
            "version": args.version,
            "model": kind,
            "seed": res.seed,
            "git_sha": git_sha,
            "config": res.config,
            "config_sha256": config_sha,
            "code_sha256": code_sha,
            "dataset_manifest_sha256": manifest_sha,
            "module_sha256": {
                "src/nn_robot/models/baselines.py": _file_sha256(MODELS_CODE),
                "scripts/train_baseline.py": _file_sha256(SELF),
            },
            "artifacts_sha256": artifacts,
            "started_utc": str(started),
            "elapsed_sec": float(elapsed.total_seconds()),
            "gpu": {"xgboost_device": cfg.xgb.device},
        }
        (out_dir / "run.json").write_text(
            json.dumps(run_json, indent=2, ensure_ascii=False, allow_nan=True),
            encoding="utf-8",
        )
        manifest = {
            "model": kind,
            "version": args.version,
            "artifacts_sha256": artifacts,
            "git_sha": git_sha,
            "config_sha256": config_sha,
            "code_sha256": code_sha,
            "dataset_manifest_sha256": manifest_sha,
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        logger.info(
            "%s: seed=%d status=%s channel=%s threshold=%s exp_tpm=%s "
            "precision=%s n_cand=%s wf_aucpr=%.4f+-%.4f train_aucpr=%.4f "
            "val_aucpr=%.4f val_daily_pos=%s (%d artifacts) run_time=%.1fs",
            kind, res.seed, thr.status, thr.channel, thr.threshold,
            thr.expected_trades_per_month, thr.precision, thr.n_candidates,
            res.wf_aucpr_mean, res.wf_aucpr_std,
            res.train_metrics.get("pr_auc") or float("nan"),
            res.val_metrics.get("pr_auc") or float("nan"),
            res.val_daily_metrics.get("n_pos"),
            len(artifacts), res.run_time_sec,
        )
        logger.info("%s artifacts written to %s", kind, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
