"""D3 cross-asset attention on the F3/v1 feature store (PLAN-20261202 §5 D3 / §7 P7).

Reads the read-only frozen F3 store (``data/processed/features_v3/F3/v1``:

- ``f3.parquet`` (23 890 x 155, labels already joined: ``t1_ts``/``entry``/``sl``/
  ``r_multiple``/``au``/``cls_w``; split frozen 15 799 / 3 827 / 3 898);
- ``run.json`` (``schema`` = full manifest of served columns -- the F3 feature
  list is *resolved from this manifest*, never hardcoded; X/R/E are the
  gate-passing model columns);

plus the frozen front calendar (contract_id -> asset), ``configs/contract_families.yaml``
(family -> mpp/fee/go_ratio, ADR-0018 margin basis) and the project cost model.

Train + calibration + threshold via ``nn_robot.models.attention_v3`` (sparse
causal panel self-attention over the 16-family day-D panel, purged WFCV per
seed, oof calibration (platt default -- D2 isotonic-degeneracy lesson), val
threshold, single test power-check) and persists:

    data/processed/models_v3/E3attn/v1/<run>/
        model_seed<seed>.pt ; preprocessor.joblib ; calibrator.joblib
        fit_result.json ; run.json ; manifest.json ; predictions.parquet

plus ``reports/train_d3-<run>.{json,md}``. ``--smoke`` runs the same pipeline on a
small synthetic F3-shape fixture (CPU, never touches the real store / test).

Usage:
    .\\scripts\\run.ps1 scripts\\train_d3.py --run-id RUN-... --config configs/train_d3.yaml
    .\\scripts\\run.ps1 scripts\\train_d3.py --smoke --config configs/train_d3.yaml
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
import torch
import yaml

from nn_robot.backtest.costs import CostModel, CostsConfig
from nn_robot.data.transport import PROJECT_ROOT
from nn_robot.models import gbdt_v2, tcn_v3, attention_v3

logger = logging.getLogger("train_d3")

CONFIG_DEFAULT = PROJECT_ROOT / "configs" / "train_d3.yaml"
FRONT_DEFAULT = PROJECT_ROOT / "data" / "reference" / "front_v2" \
    / "RUN-20261201-062645-b199927" / "front_calendar.parquet"
MODULES_CODE = (
    PROJECT_ROOT / "src" / "nn_robot" / "models" / "attention_v3.py",
    PROJECT_ROOT / "src" / "nn_robot" / "models" / "tcn_v3.py",
    PROJECT_ROOT / "src" / "nn_robot" / "models" / "gbdt_v2.py",
    PROJECT_ROOT / "src" / "nn_robot" / "models" / "baselines.py",
    PROJECT_ROOT / "src" / "nn_robot" / "models" / "trees_v3.py",
    PROJECT_ROOT / "scripts" / "train_d3.py",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="D3 cross-asset attention on the frozen F3/v1 store (train+val only).")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--config", default=None, type=Path)
    parser.add_argument("--f3-dir", default=None, type=Path)
    parser.add_argument("--front", default=None, type=Path)
    parser.add_argument("--families-config", default=None, type=Path)
    parser.add_argument("--out-root", default=None, type=Path)
    parser.add_argument("--reports-dir", default=None, type=Path)
    parser.add_argument("--smoke", action="store_true",
                        help="run on a synthetic F3-shape fixture (CPU, no real data)")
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


def load_config(path: Path) -> tuple[attention_v3.AttnV3Config, dict]:
    """Load ``train_d3:`` block; return (pydantic cfg, raw block for paths)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    block = raw["train_d3"]
    cfg = attention_v3.AttnV3Config.model_validate(block)
    return cfg, block


def load_f3(f3_dir: Path) -> tuple[pd.DataFrame, dict, str]:
    """Read the F3 store + run.json; derive ``t1_day`` from ``t1_ts`` if absent."""
    if not f3_dir.is_dir():
        raise FileNotFoundError(f"F3 store dir not found: {f3_dir}")
    run = json.loads((f3_dir / "run.json").read_text(encoding="utf-8"))
    manifest_sha = _file_sha256(f3_dir / "run.json")
    f3_path = f3_dir / "f3.parquet"
    if not f3_path.is_file():
        raise FileNotFoundError(f"f3.parquet not found under {f3_dir}")
    df = pd.read_parquet(f3_path)
    if "t1_day" not in df.columns:
        if "t1_ts" not in df.columns:
            raise ValueError("F3 store lacks t1_ts (WFCV needs t1_day)")
        df["t1_day"] = (pd.to_datetime(df["t1_ts"], errors="coerce")
                        .dt.tz_localize(None).dt.normalize())
    return df, run, manifest_sha


def resolve_f3_features(df: pd.DataFrame, run: dict) -> list[str]:
    """Manifest-driven F3 feature list (D1 parity; never hardcoded counts)."""
    schema = run.get("schema") or list(df.columns)
    base = attention_v3.feature_columns_v3(df, extra=())
    base_set = set(base)
    extra = [c for c in schema if c not in base_set and not str(c).endswith("_na")]
    return attention_v3.feature_columns_v3(df, extra=extra)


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


def _save_ensemble(res: attention_v3.FitResultAttnV3, out_dir: Path) -> dict[str, str]:
    """Persist per-seed state_dicts + preprocessor + calibrator; return sha map."""
    artifacts: dict[str, str] = {}
    for model, info in zip(res.model_ensemble, res.per_seed_fit_info):
        seed = int(info["seed"])
        path = out_dir / f"model_seed{seed}.pt"
        torch.save(model.state_dict(), path)
        artifacts[path.name] = _file_sha256(path)
    pp_path = out_dir / "preprocessor.joblib"
    joblib.dump(res.preprocessor, pp_path)
    artifacts[pp_path.name] = _file_sha256(pp_path)
    cal_path = out_dir / "calibrator.joblib"
    joblib.dump(res.calibrator, cal_path)
    artifacts[cal_path.name] = _file_sha256(cal_path)
    return artifacts


def _threshold_dict(thr: attention_v3.ThresholdResultV2) -> dict:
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


def _write_report_md(out_md: Path, res: attention_v3.FitResultAttnV3, run_id: str,
                     git_sha: str, cfg: attention_v3.AttnV3Config, smoke: bool) -> None:
    thr = res.threshold_result
    n_feat = int(len([c for c in res.feature_names if c != cfg.cat_column]))
    lines = [
        f"# train_d3 D3 cross-asset attention — {run_id}",
        "",
        f"- git_sha: `{git_sha}`; seeds: {res.seeds}; smoke: {smoke}",
        f"- WFCV PR-AUC (mean/std across seeds): {res.wf_aucpr_mean:.4f} ± "
        f"{res.wf_aucpr_std:.4f} (used folds {res.wf_n_used_folds}); "
        f"per-seed: {[f'{v:.4f}' for v in res.wf_aucpr_per_seed]}",
        f"- conditional returns: E[r|y=1]={res.conditional_returns['E_r_given_y1']:.4f}, "
        f"E[r|y=0]={res.conditional_returns['E_r_given_y0']:.4f}",
        "",
        "## Input matrix (from config / manifest, not hardcoded)",
        "",
        "| parameter | value |",
        "|---|---|",
        f"| window (panel days W) | {cfg.window} |",
        f"| n_channels (no cat / no days_to_expiry) | {n_feat} |",
        f"| d_model / layers / heads | {cfg.d_model} / {cfg.layers} / {cfg.n_heads} |",
        f"| dim_feedforward / dropout | {cfg.dim_feedforward} / {cfg.dropout} |",
        f"| n_d2e_bins (days-to-expiry embedding) | {cfg.n_d2e_bins} |",
        f"| max_epochs / lr / batch | {cfg.max_epochs} / {cfg.lr} / {cfg.batch_size} |",
        f"| seeds (ensemble 5) | {list(cfg.seeds)} |",
        f"| WFCV folds / purge / embargo | {cfg.walk_forward.folds} / "
        f"{cfg.walk_forward.purge_trading_days} / {cfg.walk_forward.embargo_trading_days} |",
        f"| params (per seed, < 3M) | {res.params_total} |",
        f"| device / amp_bf16 | {cfg.device} / {cfg.amp_bf16} |",
        f"| calibration.method | {res.calibration.get('method')} |",
        f"| n_unique p_calibrated (val) / n_unique p_raw (val) | "
        f"{res.n_unique_p_calibrated_val} / {res.n_unique_p_raw_val} |",
        f"| p_std (cross-seed) mean / p90 / max | "
        f"{res.ensemble_uncertainty['mean_p_std']:.5f} / "
        f"{res.ensemble_uncertainty['pct90_p_std']:.5f} / "
        f"{res.ensemble_uncertainty['max_p_std']:.5f} |",
        "",
        "## Threshold (val, final set, cost-ok)",
        "",
        "| metric | value |",
        "|---|---|",
        f"| status | {thr.status} |",
        f"| threshold | {thr.threshold} |",
        f"| reason | {thr.reason} |",
        f"| n_candidates_per_month_est | {thr.n_candidates_per_month_est:.2f} |",
        f"| final_trades_per_month | {thr.final_trades_per_month:.2f} |",
        f"| n_selected (all val) | {thr.n_selected} |",
        f"| n_final (cost-ok) | {thr.n_final} |",
        f"| n_hits | {thr.n_hits} |",
        f"| precision | {thr.precision} |",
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


# ---------------------------------------------------------------------------
# --smoke: synthetic F3-shape environment (CPU; never touches the real store)
# ---------------------------------------------------------------------------

def _smoke_config() -> attention_v3.AttnV3Config:
    """Small CPU config for the smoke (mirrors the pipeline, not the budget)."""
    return attention_v3.AttnV3Config(
        window=4, d_model=16, layers=2, n_heads=4, dim_feedforward=64,
        dropout=0.10,
        feature_meta_excluded=("days_to_expiry",),
        max_epochs=2, lr=1e-3, weight_decay=1e-5, batch_size=64,
        early_stopping_rounds=2, early_stopping_eval_frac=0.15,
        device="cpu", amp_bf16=False,
        seeds=(3, 7),
        calibration=gbdt_v2.CalibrationConfig(method="platt", min_pos_isotonic=30),
        walk_forward=gbdt_v2.WfCvV2Config(
            folds=4, purge_trading_days=7, embargo_trading_days=5,
            min_train_fraction=0.05, require_used_folds=0),
        baselines=gbdt_v2.BaselinesV2Config(
            always_long=True, random_seeds=(11, 17)),
    )


def _smoke_env(out_root: Path) -> dict:
    """Write a synthetic F3-shape store + front + families under the smoke dir."""
    run_id = f"RUN-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-attn-smoke"
    env_dir = out_root / "E3attn" / f"smoke-{run_id}" / "inputs"
    env_dir.mkdir(parents=True, exist_ok=True)
    df = tcn_v3.synthetic_tcn_frame(n_train_days=60, n_val_days=18,
                                    n_test_days=18, n_families=6)
    df.to_parquet(env_dir / "f3.parquet", index=False)
    schema = [str(c) for c in df.columns]
    run = {
        "run_id": run_id, "version": "F3/v1",
        "split": {"rows_train": int((df["segment"] == "train").sum()),
                  "rows_val": int((df["segment"] == "val").sum()),
                  "rows_test": int((df["segment"] == "test").sum())},
        "schema": schema,
    }
    (env_dir / "run.json").write_text(
        json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    front = pd.DataFrame({
        "secid": [f"C{i + 1}" for i in range(6)],
        "asset": [f"C{i + 1}" for i in range(6)],
    })
    front.to_parquet(env_dir / "front_calendar.parquet", index=False)
    fam = {"families": {f"C{i + 1}": {"mpp": 1.0, "fee": 3.88,
                                      "go_ratio": 0.15} for i in range(6)}}
    (env_dir / "families.yaml").write_text(
        yaml.safe_dump(fam, allow_unicode=True), encoding="utf-8")
    return {"f3_dir": env_dir, "front": env_dir / "front_calendar.parquet",
            "families": env_dir / "families.yaml", "run_id": run_id}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg_path = args.config or CONFIG_DEFAULT
    cfg, block = load_config(cfg_path)

    out_root = (args.out_root or PROJECT_ROOT / block.get(
        "out_root", "data/processed/models_v3"))
    reports_dir = args.reports_dir or PROJECT_ROOT / block.get("reports_root", "reports")

    if args.smoke:
        env = _smoke_env(out_root)
        cfg = _smoke_config()
        f3_dir, front, fam_path = env["f3_dir"], env["front"], env["families"]
        f3_run_id = env["run_id"]
        run_id = args.run_id or f3_run_id
        logger.info("smoke env: %s (synthetic, CPU)", f3_dir)
        version = "E3attn/smoke"
    else:
        f3_dir = (args.f3_dir or PROJECT_ROOT / block.get(
            "f3_dir", "data/processed/features_v3/F3/v1"))
        front = args.front or PROJECT_ROOT / block.get(
            "front_artifact", str(FRONT_DEFAULT.relative_to(PROJECT_ROOT)))
        fam_path = (args.families_config or PROJECT_ROOT / block.get(
            "families_config", "configs/contract_families.yaml"))
        f3_run_id = args.run_id
        run_id = args.run_id or (f"RUN-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-attn")
        version = str(block.get("version", "E3attn/v1"))

    f3, f3_run, f3_manifest_sha = load_f3(f3_dir)
    feats = resolve_f3_features(f3, f3_run)
    logger.info("F3: %d rows x %d cols, %d features resolved from manifest "
                "(window=%d; label/meta/cost + days_to_expiry columns are rejected "
                "inside the module per feature_meta_excluded)",
                len(f3), f3.shape[1], len(feats), cfg.window)
    logger.info("F3 split: train %d / val %d / test %d",
                int((f3["segment"] == "train").sum()),
                int((f3["segment"] == "val").sum()),
                int((f3["segment"] == "test").sum()))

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

    out_dir = out_root / version
    if run_id:
        out_dir = out_dir / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    res = attention_v3.train_attn_v3(
        f3, cfg,
        sec2asset=sec2asset, families=families, cost_model=cost_model,
        go_ratios=go_ratios,
        feature_columns=feats if not args.smoke else None)
    elapsed = datetime.now(timezone.utc) - started

    artifacts = _save_ensemble(res, out_dir)
    if res.predictions is None:
        raise RuntimeError("train_attn_v3 did not return a predictions frame")
    pred_path = out_dir / "predictions.parquet"
    res.predictions.to_parquet(pred_path, index=False)
    artifacts["predictions.parquet"] = _file_sha256(pred_path)

    thr = res.threshold_result
    fit_result = {
        "model_kind": "attn",
        "run_id": run_id,
        "version": version,
        "f3_dir": str(f3_dir.relative_to(PROJECT_ROOT)) if f3_dir.is_relative_to(PROJECT_ROOT) else str(f3_dir),
        "feature_names": res.feature_names,
        "per_seed_fit": res.per_seed_fit_info,
        "calibration": res.calibration,
        "conditional_returns": res.conditional_returns,
        "threshold": _threshold_dict(thr),
        "val_metrics": res.val_metrics,
        "val_baselines": res.val_baselines,
        "test_power": res.test_power,
        "segment_metrics": res.segment_metrics,
        "n_unique_p_calibrated_val": res.n_unique_p_calibrated_val,
        "n_unique_p_raw_val": res.n_unique_p_raw_val,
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
            "p_std_range": [
                float(res.predictions["p_std"].min()),
                float(res.predictions["p_std"].max()),
            ],
        },
        "oof": res.oof,
        "weights": res.weights,
        "cost_stats": res.cost_stats,
        "ensemble_uncertainty": res.ensemble_uncertainty,
        "wf_cv": {
            "aucpr_mean": res.wf_aucpr_mean,
            "aucpr_std": res.wf_aucpr_std,
            "n_used_folds": res.wf_n_used_folds,
            "wf_aucpr_per_seed": res.wf_aucpr_per_seed,
            "fold_results": res.wf_fold_results,
        },
        "params_total": res.params_total,
        "run_time_sec": res.run_time_sec,
    }
    (out_dir / "fit_result.json").write_text(
        json.dumps(fit_result, indent=2, ensure_ascii=False, allow_nan=True),
        encoding="utf-8")
    run_json = {
        "run_id": run_id,
        "model": "attn",
        "version": version,
        "seeds": res.seeds,
        "smoke": bool(args.smoke),
        "git_sha": git_sha,
        "config": res.config,
        "config_sha256": config_sha,
        "code_sha256": code_sha,
        "f3_manifest_sha256": f3_manifest_sha,
        "f3_run_id": f3_run.get("run_id"),
        "f3_split": f3_run.get("split"),
        "front_artifact": str(front.relative_to(PROJECT_ROOT)) if front.is_relative_to(PROJECT_ROOT) else str(front),
        "module_sha256": {str(p.relative_to(PROJECT_ROOT)): _file_sha256(p)
                          for p in MODULES_CODE},
        "artifacts_sha256": artifacts,
        "started_utc": str(started),
        "elapsed_sec": float(elapsed.total_seconds()),
        "gpu": tcn_v3.gpu_info(),
        "params_total": res.params_total,
    }
    (out_dir / "run.json").write_text(
        json.dumps(run_json, indent=2, ensure_ascii=False, allow_nan=True),
        encoding="utf-8")
    manifest = {
        "run_id": run_id,
        "model": "attn",
        "version": version,
        "artifacts_sha256": artifacts,
        "git_sha": git_sha,
        "config_sha256": config_sha,
        "code_sha256": code_sha,
        "f3_manifest_sha256": f3_manifest_sha,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = f"train_d3-{run_id or 'run'}"
    (reports_dir / f"{stem}.json").write_text(
        json.dumps(fit_result, indent=2, ensure_ascii=False, allow_nan=True),
        encoding="utf-8")
    _write_report_md(reports_dir / f"{stem}.md", res, run_id or "run", git_sha,
                     cfg, bool(args.smoke))

    logger.info(
        "attn: status=%s reason=%s thr=%s precision=%s n_final=%d EV=%s "
        "wf_aucpr=%.4f±%.4f used_folds=%d params=%d seeds=%d p_std_mean=%.5f "
        "n_unique_cal_val=%d run_time=%.1fs predictor_sha=%s",
        thr.status, thr.reason, thr.threshold, thr.precision, thr.n_final, thr.ev,
        res.wf_aucpr_mean, res.wf_aucpr_std, res.wf_n_used_folds, res.params_total,
        len(res.seeds), res.ensemble_uncertainty["mean_p_std"],
        res.n_unique_p_calibrated_val, res.run_time_sec, artifacts["predictions.parquet"][:12])
    logger.info("attn artifacts at %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
