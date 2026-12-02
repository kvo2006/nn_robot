"""E1 GBDT baseline trainer on the frozen F2/v1 dataset (V2, week 3).

Reads the read-only frozen artifacts:
- features: ``data/processed/features_v2/F2/v1/*.parquet`` (515, gated F2);
- labels:   ``data/processed/labels_v2/RUN-20261201-112000-b4cbe99/long``
  (``t1_ts`` for purged WFCV, ``entry``/``sl`` for the cost filter);
- front calendar: ``data/reference/front_v2/RUN-20261201-062645-b199927``
  (contract_id -> asset for the family mpp/fee lookup);
- ``configs/contract_families.yaml`` + cost model (ADR-0010).

Trains the requested baseline (xgb GPU / logit reference) on train + validation
only (test is never touched, ADR-0016) via ``nn_robot.models.gbdt_v2`` and
persists artifacts (spec section 8):

    data/processed/models_v2/E1/v1/<model>/<run>/
        model.json | model.joblib ; preprocessor.joblib ; calibrator.joblib
        fit_result.json ; run.json ; manifest.json

plus ``reports/train_gbdt-<run>-<model>.{json,md}``.

Usage:
    .\\scripts\\run.ps1 scripts\\train_gbdt.py \\ 
        --run-id RUN-... --model xgb --config configs/train_gbdt.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import yaml

from nn_robot.backtest.costs import CostModel, CostsConfig
from nn_robot.data.transport import PROJECT_ROOT
from nn_robot.models import gbdt_v2 as gv2

logger = logging.getLogger("train_gbdt")

CONFIG_DEFAULT = PROJECT_ROOT / "configs" / "train_gbdt.yaml"
FRONT_DEFAULT = (PROJECT_ROOT / "data" / "reference" / "front_v2"
                 / "RUN-20261201-062645-b199927" / "front_calendar.parquet")
MODULES_CODE = (
    PROJECT_ROOT / "src" / "nn_robot" / "models" / "gbdt_v2.py",
    PROJECT_ROOT / "scripts" / "train_gbdt.py",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="E1 GBDT baseline on frozen F2/v1 (train+val only).")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--model", default="xgb", help="comma-separated logit,xgb")
    parser.add_argument("--config", default=None, type=Path)
    parser.add_argument("--features-dir", default=None, type=Path)
    parser.add_argument("--labels-dir", default=None, type=Path)
    parser.add_argument("--front", default=None, type=Path)
    parser.add_argument("--families-config", default=None, type=Path)
    parser.add_argument("--out-root", default=None, type=Path)
    parser.add_argument("--reports-dir", default=None, type=Path)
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


def load_config(path: Path) -> tuple[gv2.TrainGbdtConfig, dict]:
    """Load ``train_gbdt:`` block; return (pydantic cfg, raw block for paths)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    block = raw["train_gbdt"]
    cfg = gv2.TrainGbdtConfig.model_validate(block)
    return cfg, block


def load_features(features_dir: Path) -> tuple[pd.DataFrame, dict, dict, str]:
    """Concatenate F2 parquets; return (df, f2_run, f2_manifest, manifest_sha)."""
    if not features_dir.is_dir():
        raise FileNotFoundError(f"features dir not found: {features_dir}")
    run = json.loads((features_dir / "run.json").read_text(encoding="utf-8"))
    manifest = json.loads((features_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest_sha = _file_sha256(features_dir / "manifest.json")
    frames = [pd.read_parquet(p) for p in sorted(features_dir.glob("*.parquet"))]
    if not frames:
        raise FileNotFoundError(f"no feature parquets under {features_dir}")
    df = pd.concat(frames, ignore_index=True)
    # feature contract validated early (A4 MED1)
    gv2.feature_cols(df)
    logger.info("F2/v1: %d rows / %d parquets, manifest_sha %s",
                len(df), len(frames), manifest_sha[:12])
    return df, run, manifest, manifest_sha


def load_labels(labels_dir: Path) -> pd.DataFrame:
    """Concatenate frozen labels; keep only the join/cost columns."""
    keys = ["contract_id", "day", "t1_ts", "entry", "sl"]
    frames = []
    for p in sorted(labels_dir.glob("*.parquet")):
        d = pd.read_parquet(p, columns=keys)
        d["t1_day"] = (pd.to_datetime(d["t1_ts"], errors="coerce")
                       .dt.tz_localize(None).dt.normalize())
        frames.append(d)
    if not frames:
        raise FileNotFoundError(f"no label parquets under {labels_dir}")
    return pd.concat(frames, ignore_index=True)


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


def _save_model(model, pp: dict, calibrator, out_dir: Path, kind: str
                ) -> dict[str, str]:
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


def _threshold_dict(thr: gv2.ThresholdResultV2) -> dict:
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


def _write_report_md(out_md: Path, res: gv2.FitResultV2, run_id: str, kind: str,
                     git_sha: str) -> None:
    thr = res.threshold_result
    lines = [
        f"# train_gbdt E1 {kind} — {run_id}",
        "",
        f"- git_sha: `{git_sha}`; seed: {res.seed}; model_kind: {kind}",
        f"- WFCV PR-AUC: {res.wf_aucpr_mean:.4f} ± {res.wf_aucpr_std:.4f} "
        f"(used folds {res.wf_n_used_folds}/{len(res.wf_fold_results)})",
        f"- conditional returns: E[r|y=1]={res.conditional_returns['E_r_given_y1']:.4f}, "
        f"E[r|y=0]={res.conditional_returns['E_r_given_y0']:.4f}",
        "",
        "## Threshold (val, final set)",
        "",
        "| metric | value |",
        "|---|---|",
        f"| status | {thr.status} |",
        f"| threshold | {thr.threshold} |",
        f"| reason | {thr.reason} |",
        f"| n_candidates_per_month_est | {thr.n_candidates_per_month_est:.2f} |",
        f"| expected_trades_per_month (prob-sel) | {thr.expected_trades_per_month:.2f} |",
        f"| final_trades_per_month | {thr.final_trades_per_month:.2f} |",
        f"| n_selected (all val) | {thr.n_selected} |",
        f"| n_final (cost-ok) | {thr.n_final} |",
        f"| n_hits | {thr.n_hits} |",
        f"| precision | {thr.precision} |",
        f"| recall | {thr.recall} |",
        f"| c_R median (final) | {thr.c_r_median_final} |",
        f"| cost_ok base share | {thr.cost_ok_base_share:.3f} |",
        f"| cost_ok after threshold | {thr.cost_ok_after_threshold:.3f} |",
        f"| EV (honest) | {thr.ev} |",
        f"| p_min (EV>0) | {thr.p_min} |",
        "",
        "## Segments (calibrated)",
        "",
        "| segment | n | y_rate | ece | brier |",
        "|---|---|---|---|---|",
    ]
    for seg, m in res.segment_metrics.items():
        lines.append(f"| {seg} | {m['n']} | {m['y_rate']:.4f} |"
                     f" {m['ece']:.4f} | {m['brier']:.4f} |")
    lines += ["", "## Test (power-check, one run, not used for selection)", ""]
    tp = res.test_power
    if tp:
        lines.append("| metric | value |")
        lines.append("|---|---|")
        for k, v in tp.items():
            vv = f"{v:.4f}" if isinstance(v, float) else v
            lines.append(f"| {k} | {vv} |")
    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg_path = args.config or CONFIG_DEFAULT
    cfg, block = load_config(cfg_path)

    features_dir = (args.features_dir or PROJECT_ROOT / block.get(
        "features_dir", "data/processed/features_v2/F2/v1"))
    labels_dir = (args.labels_dir or PROJECT_ROOT / block.get(
        "labels_dir", "data/processed/labels_v2/RUN-20261201-112000-b4cbe99/long"))
    front = args.front or PROJECT_ROOT / block.get(
        "front_artifact", str(FRONT_DEFAULT.relative_to(PROJECT_ROOT)))
    fam_path = (args.families_config or PROJECT_ROOT / block.get(
        "families_config", "configs/contract_families.yaml"))
    out_root = (args.out_root or PROJECT_ROOT / block.get(
        "out_root", "data/processed/models_v2"))
    reports_dir = args.reports_dir or PROJECT_ROOT / block.get("reports_root", "reports")
    version = str(block.get("version", "E1/v1"))

    chosen = [m.strip() for m in re_split(args.model) if m]
    bad = [m for m in chosen if m not in ("logit", "xgb")]
    if not chosen or bad:
        logger.error("unknown models: %s (use logit,xgb)", bad or args.model)
        return 2

    f2, f2_run, f2_manifest, dataset_manifest_sha = load_features(features_dir)
    labels = load_labels(labels_dir)
    logger.info("labels join: %d rows", len(labels))

    # 1:1 join by (contract_id, day); assert no explosion / no missing
    keys = ["contract_id", "day"]
    before = len(f2)
    f2 = f2.merge(labels[keys + ["t1_ts", "t1_day", "entry", "sl"]],
                  how="left", on=keys, validate="one_to_one")
    n_missing = int(f2[["t1_ts", "entry", "sl"]].isna().any(axis=1).sum())
    if n_missing:
        logger.error("labels join left %d rows without t1_ts/entry/sl", n_missing)
        return 2
    logger.info("joined %d -> %d rows (missing label join: %d)", before, len(f2),
                n_missing)

    sec2asset = load_sec2asset(front)
    families = load_families(fam_path)
    go_ratios = load_go_ratios(fam_path)
    cost_model = CostModel(CostsConfig.from_yaml())   # project costs.yaml + risk
    logger.info("cost: c_R filter vs max_cost_r=%.4f, tier1=%.3f%%, commission_basis=%s",
                cost_model.config.max_cost_r, cost_model.tier_pct(5_000_000),
                cost_model.config.commission_basis)

    code_sha = _sha256_bytes(b"".join(_file_sha256(p).encode() for p in MODULES_CODE))
    config_sha = _file_sha256(cfg_path)
    git_sha = _git_sha()
    run_id = args.run_id

    for kind in chosen:
        out_dir = out_root / version / kind
        if run_id:
            out_dir = out_dir / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        started = datetime.now(timezone.utc)
        res = gv2.train_gbdt(
            f2, cfg, model_kind=kind, sec2asset=sec2asset, families=families,
            cost_model=cost_model, go_ratios=go_ratios)
        elapsed = datetime.now(timezone.utc) - started

        artifacts = _save_model(res.model, res.preprocessor, res.calibrator,
                                out_dir, kind)
        # T0 (PLAN-20261202): persist the per-row predictions contract so the
        # metric judge (scripts/eval_harness.py) can rank/cost/filter without
        # refitting. Val/test are scored exactly once inside train_gbdt.
        if res.predictions is None:
            raise RuntimeError("train_gbdt did not return a predictions frame")
        pred_path = out_dir / "predictions.parquet"
        res.predictions.to_parquet(pred_path, index=False)
        artifacts["predictions.parquet"] = _file_sha256(pred_path)
        thr = res.threshold_result
        fit_result = {
            "model_kind": kind,
            "run_id": run_id,
            "version": version,
            "feature_names": res.feature_names,
            "calibration": res.calibration,
            "conditional_returns": res.conditional_returns,
            "threshold": _threshold_dict(thr),
            "val_metrics": res.val_metrics,
            "val_baselines": res.val_baselines,
            "test_power": res.test_power,
            "segment_metrics": res.segment_metrics,
            "predictions": {
                "file": "predictions.parquet",
                "schema": res.predictions.columns.tolist(),
                "n_rows": int(len(res.predictions)),
                "n_rows_by_segment": {
                    s: int((res.predictions["segment"] == s).sum())
                    for s in ("train", "val", "test")
                },
                "sha256": artifacts["predictions.parquet"],
                "p_calibrated_range": [
                    float(res.predictions["p_calibrated"].min()),
                    float(res.predictions["p_calibrated"].max()),
                ],
            },
            "oof": res.oof,
            "weights": res.weights,
            "cost_stats": res.cost_stats,
            "wf_cv": {
                "aucpr_mean": res.wf_aucpr_mean,
                "aucpr_std": res.wf_aucpr_std,
                "n_used_folds": res.wf_n_used_folds,
                "fold_results": res.wf_fold_results,
            },
            "run_time_sec": res.run_time_sec,
        }
        (out_dir / "fit_result.json").write_text(
            json.dumps(fit_result, indent=2, ensure_ascii=False, allow_nan=True),
            encoding="utf-8")
        run_json = {
            "run_id": run_id,
            "model": kind,
            "version": version,
            "seed": res.seed,
            "git_sha": git_sha,
            "config": res.config,
            "config_sha256": config_sha,
            "code_sha256": code_sha,
            "dataset_manifest_sha256": dataset_manifest_sha,
            "features_run_id": f2_run.get("run_id"),
            "features_config_sha256": f2_run.get("config_sha256"),
            "front_artifact": f2_run.get("front_artifact"),
            "labels_artifact": f2_run.get("labels_artifact"),
            "parquet_sha256_count": len(f2_manifest.get("parquet_sha256", {})),
            "module_sha256": {str(p.relative_to(PROJECT_ROOT)): _file_sha256(p)
                              for p in MODULES_CODE},
            "artifacts_sha256": artifacts,
            "started_utc": str(started),
            "elapsed_sec": float(elapsed.total_seconds()),
            "gpu": {"xgboost_device": cfg.xgb.device},
        }
        (out_dir / "run.json").write_text(
            json.dumps(run_json, indent=2, ensure_ascii=False, allow_nan=True),
            encoding="utf-8")
        manifest = {
            "run_id": run_id,
            "model": kind,
            "version": version,
            "artifacts_sha256": artifacts,
            "git_sha": git_sha,
            "config_sha256": config_sha,
            "code_sha256": code_sha,
            "dataset_manifest_sha256": dataset_manifest_sha,
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        reports_dir.mkdir(parents=True, exist_ok=True)
        stem = f"train_gbdt-{run_id or 'run'}-{kind}"
        (reports_dir / f"{stem}.json").write_text(
            json.dumps(fit_result, indent=2, ensure_ascii=False, allow_nan=True),
            encoding="utf-8")
        _write_report_md(reports_dir / f"{stem}.md", res, run_id or "run", kind,
                         git_sha)

        logger.info(
            "%s: stratus=%s reason=%s thr=%s exp_tpm=%.2f final_pm=%.2f "
            "precision=%s n_final=%d EV=%s wf_aucpr=%.4f+-%.4f used_folds=%d "
            "run_time=%.1fs deter=%s",
            kind, thr.status, thr.reason, thr.threshold,
            thr.expected_trades_per_month, thr.final_trades_per_month,
            thr.precision, thr.n_final, thr.ev, res.wf_aucpr_mean,
            res.wf_aucpr_std, res.wf_n_used_folds, res.run_time_sec,
            res.calibration.get("fit_info", {}).get("verified"),
        )
        logger.info("%s artifacts at %s", kind, out_dir)
    return 0


def re_split(models: str) -> list[str]:
    import re
    return [m for m in re.split(r"[\s,;]+", models) if m]


if __name__ == "__main__":
    sys.exit(main())
