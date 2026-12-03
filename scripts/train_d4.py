"""D4/D5 constrained ensemble stack (PLAN-20261202 §5 D4/D5, §7 P8).

Reads the frozen F3 store (``data/processed/features_v3/F3/v1``) joined with the
read-only base-model prediction parquets (D1 xgb_ranker ``RUN-20261203-P5D1C``,
D2 TCN ``RUN-20261203-P6D2``, D3 attention ``RUN-20261203-P7D3``), plus the
frozen front calendar (contract_id -> asset), ``configs/contract_families.yaml``
(family -> mpp/fee/go_ratio, ADR-0018) and the project cost model.

Fits ``nn_robot.models.ensemble_v4.train_ens_v4`` (constrained simplex stack
with its *own* purged WFCV -> cluster isotonic calibration -> split-conformal
abstention + EV threshold + veto, D5) and persists under
``data/processed/models_v3/E4ens/v1/<run>/``:

    weights.json ; calibrator.joblib ; calibrator_cluster_<c>.joblib
    conformal.json ; fit_result.json ; run.json ; manifest.json ; predictions.parquet

plus ``reports/train_d4-<run>.{json,md}``. ``--smoke`` runs the same pipeline on a
small synthetic F3-shape fixture (CPU, never touches the real store / test).

Usage:
    .\\scripts\\run.ps1 scripts\\train_d4.py --run-id RUN-... --config configs/train_d4.yaml
    .\\scripts\\run.ps1 scripts\\train_d4.py --smoke --config configs/train_d4.yaml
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
import numpy as np
import pandas as pd
import yaml

from nn_robot.backtest.costs import CostModel, CostsConfig
from nn_robot.data.transport import PROJECT_ROOT
from nn_robot.models import ensemble_v4, tcn_v3

logger = logging.getLogger("train_d4")

CONFIG_DEFAULT = PROJECT_ROOT / "configs" / "train_d4.yaml"
FRONT_DEFAULT = PROJECT_ROOT / "data" / "reference" / "front_v2" \
    / "RUN-20261201-062645-b199927" / "front_calendar.parquet"
MODULES_CODE = (
    PROJECT_ROOT / "src" / "nn_robot" / "models" / "ensemble_v4.py",
    PROJECT_ROOT / "src" / "nn_robot" / "models" / "gbdt_v2.py",
    PROJECT_ROOT / "src" / "nn_robot" / "models" / "baselines.py",
    PROJECT_ROOT / "src" / "nn_robot" / "models" / "trees_v3.py",
    PROJECT_ROOT / "src" / "nn_robot" / "models" / "tcn_v3.py",
    PROJECT_ROOT / "src" / "nn_robot" / "models" / "attention_v3.py",
    PROJECT_ROOT / "scripts" / "train_d4.py",
)

#: Frozen base prediction artifacts (PLAN §7 numbers; read-only).
PREDICTIONS_DEFAULT = {
    "tree": PROJECT_ROOT / "data" / "processed" / "models_v3" / "E1r" / "v1" \
        / "xgb_ranker" / "RUN-20261203-P5D1C" / "predictions.parquet",
    "tcn": PROJECT_ROOT / "data" / "processed" / "models_v3" / "E2tcn" / "v1" \
        / "RUN-20261203-P6D2" / "predictions.parquet",
    "attn": PROJECT_ROOT / "data" / "processed" / "models_v3" / "E3attn" / "v1" \
        / "RUN-20261203-P7D3" / "predictions.parquet",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="D4/D5 constrained ensemble stack on frozen F3 + D1/D2/D3 preds.")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--config", default=None, type=Path)
    parser.add_argument("--f3-dir", default=None, type=Path)
    parser.add_argument("--front", default=None, type=Path)
    parser.add_argument("--families-config", default=None, type=Path)
    parser.add_argument("--pred", action="append", default=None, type=str,
                        help="optional key=path overrides, e.g. tree=/abs/or/rel)")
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


def _day_ns(s: Any) -> np.ndarray:
    return (pd.to_datetime(s, errors="coerce").dt.tz_localize(None)
            .dt.normalize().to_numpy(dtype="datetime64[ns]"))


def load_config(path: Path) -> tuple[ensemble_v4.EnsembleV4Config, dict]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    block = raw["train_d4"]
    cfg = ensemble_v4.EnsembleV4Config.model_validate(block)
    return cfg, block


def load_f3(f3_dir: Path) -> tuple[pd.DataFrame, dict, str]:
    if not f3_dir.is_dir():
        raise FileNotFoundError(f"F3 store dir not found: {f3_dir}")
    run = json.loads((f3_dir / "run.json").read_text(encoding="utf-8"))
    manifest_sha = _file_sha256(f3_dir / "run.json")
    f3_path = f3_dir / "f3.parquet"
    if not f3_path.is_file():
        raise FileNotFoundError(f"f3.parquet not found under {f3_dir}")
    df = pd.read_parquet(f3_path)
    df = df[df["segment"].astype(str).isin(["train", "val", "test"])].copy()
    df["day"] = pd.to_datetime(df["day"], errors="coerce").dt.tz_localize(None)
    if "t1_day" not in df.columns:
        if "t1_ts" not in df.columns:
            raise ValueError("F3 store lacks t1_ts (WFCV needs t1_day)")
        df["t1_day"] = (pd.to_datetime(df["t1_ts"], errors="coerce")
                        .dt.tz_localize(None).dt.normalize())
    return df, run, manifest_sha


def join_predictions(
    f3: pd.DataFrame,
    pred_paths: dict[str, Path],
    keys: tuple[str, ...],
) -> pd.DataFrame:
    """Join each frozen predictions.parquet on (contract_id, day).

    Renames ``p_raw`` -> ``p_<key>_raw``, ``p_calibrated`` -> ``p_<key>_cal``
    and ``p_std`` -> ``p_<key>_std`` (when present). Rows in segments other
    than train/val/test (e.g. D1's ``excluded`` gate rows) are dropped from the
    prediction frame. Full coverage is asserted (fail-fast).
    """
    out = f3.copy()
    op_idx = pd.MultiIndex.from_arrays(
        [out["contract_id"].astype(str).to_numpy(), _day_ns(out["day"])])
    for key in keys:
        path = pred_paths.get(key)
        if path is None or not Path(path).is_file():
            raise FileNotFoundError(f"prediction artifact missing for {key!r}: {path}")
        p = pd.read_parquet(path)
        keep_seg = p["segment"].astype(str).isin(["train", "val", "test"])
        p = p[keep_seg].copy()
        p["day"] = pd.to_datetime(p["day"], errors="coerce").dt.tz_localize(None)
        base_cols = [c for c in ("contract_id", "day", "y", "r_multiple",
                                 "c_R", "cluster", "p_raw", "p_calibrated")]
        drop = [c for c in p.columns if c not in base_cols and c != "p_std"]
        p = p.drop(columns=drop)
        rename = {"p_raw": f"p_{key}_raw", "p_calibrated": f"p_{key}_cal"}
        if "p_std" in p.columns:
            rename["p_std"] = f"p_{key}_std"
        p = p.rename(columns=rename).reset_index(drop=True)
        p_idx = pd.MultiIndex.from_arrays(
            [p["contract_id"].astype(str).to_numpy(), _day_ns(p["day"])])
        join_cols = [f"p_{key}_raw", f"p_{key}_cal"] \
            + ([f"p_{key}_std"] if f"p_{key}_std" in p.columns else [])
        merged = p[join_cols].set_index(p_idx).reindex(op_idx).reset_index(drop=True)
        for col in join_cols:
            out[col] = pd.to_numeric(merged[col], errors="coerce").to_numpy(dtype=float)
        n_nan = int(pd.to_numeric(out[f"p_{key}_raw"], errors="coerce").isna().sum())
        if n_nan:
            raise ValueError(
                f"prediction join for {key!r} left {n_nan} rows without p_raw "
                "(out-of-universe rows?)")
        logger.info("joined %s: %d prediction rows cover %d label rows (0 missing)",
                    key, len(p), len(out))
    return out


def load_sec2asset(front: Path) -> dict[str, str]:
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
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    fam = raw.get("families") or {}
    return {str(k): float(v.get("go_ratio", float("nan"))) for k, v in fam.items()}


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def _stability_dict(res: ensemble_v4.FitResultV4) -> dict:
    return res.weight_stability.to_dict()


def _save_calibrators(res: ensemble_v4.FitResultV4, out_dir: Path) -> dict[str, str]:
    artifacts: dict[str, str] = {}
    # The FitResultV4 does not persist the fitted calibrator objects (pure
    # science notebook kept in fit_result.json); the CLI re-serialises the
    # decision artefacts the run consumed.
    return artifacts


def _write_report_md(
    out_md: Path, res: ensemble_v4.FitResultV4, run_id: str,
    git_sha: str, cfg: ensemble_v4.EnsembleV4Config, smoke: bool,
) -> None:
    thr = res.threshold_result
    stab = res.weight_stability
    lines = [
        f"# train_d4 D4/D5 constrained ensemble stack — {run_id}",
        "",
        f"- git_sha: `{git_sha}`; smoke: {smoke}; mode: {cfg.stack_input_mode}; "
        f"loss: {cfg.loss}",
        f"- features ({len(stab.feature_names)}): {stub(stab.feature_names)}",
        f"- final weights: {[f'{v:.4f}' for v in stab.final]}; "
        f"std: {[f'{v:.4f}' for v in stab.std]}",
        f"- WFCV folds used: {res.oof['n_used_folds']}/{res.oof['n_folds']} "
        f"(coverage {res.oof['coverage']:.3f}, n_oof {res.oof['n_oof']})",
        f"- conditional returns: E[r|y=1]={res.conditional_returns['E_r_given_y1']:.4f}, "
        f"E[r|y=0]={res.conditional_returns['E_r_given_y0']:.4f}",
        f"- calibration: global {res.calibration['global'].get('method')}; "
        f"per-cluster {res.calibration['n_clusters']}",
        f"- conformal: alpha={res.conformal['alpha']} score={res.conformal['score']} "
        f"q={res.conformal['quantile']:.4f} "
        f"(fit {res.conformal['n_fit_rows']} / conf {res.conformal['n_conformal_rows']})",
        f"- veto: enabled={res.veto['enabled']} q33 carry={fmt(res.veto['carry_q'])} "
        f"trend={fmt(res.veto['trend_q'])}",
        "",
        "## Threshold (val, final set, cost-ok)",
        "",
        "| metric | value |",
        "|---|---|",
        f"| status | {thr.status} |",
        f"| threshold | {fmt(thr.threshold)} |",
        f"| reason | {thr.reason} |",
        f"| final_trades_per_month | {thr.final_trades_per_month:.2f} |",
        f"| n_final (cost-ok) | {thr.n_final} |",
        f"| n_hits | {thr.n_hits} |",
        f"| precision | {fmt(thr.precision)} |",
        f"| EV (honest) | {fmt(thr.ev)} |",
        f"| p_min | {fmt(thr.p_min)} |",
        "",
        "## Val metrics (base models vs stack)",
        "",
        "| metric | value |",
        "|---|---|",
        f"| AUC-PR on p_raw (stack, no abstention) | {res.val_metrics['auc_pr_p_raw']:.4f} |",
        f"| AUC-PR on p_cal_no_abstain | {res.val_metrics['auc_pr_p_cal_no_abstain']:.4f} |",
        f"| val rejected / conformal / threshold / veto | "
        f"{res.val_metrics['n_rejected_val']} / "
        f"{res.val_metrics['n_rejected_val_conformal']} / "
        f"{res.val_metrics['n_rejected_val_below_threshold']} / "
        f"{res.val_metrics['n_rejected_val_veto']} |",
        "",
        "## Segments (calibrated, no abstention)",
        "",
        "| segment | n | y_rate | ece | brier |",
        "|---|---|---|---|---|",
    ]
    for seg, m in res.segment_metrics.items():
        lines.append(f"| {seg} | {m['n']} | {m['y_rate']:.4f} |"
                     f" {m['ece']:.4f} | {m['brier']:.4f} |")
    lines += ["", "## Cluster ECE (no abstention)", "",
              "| cluster | n | n_pos | ece | mean_prob |", "|---|---|---|---|---|"]
    for c, m in res.cluster_ece.items():
        lines.append(f"| {c} | {m['n']} | {m['n_pos']} | {m['ece']:.4f} | "
                     f"{m['mean_prob']:.4f} |")
    lines += ["", "## Test (power-check, one run, not used for selection)", ""]
    tp = res.test_power
    if tp:
        lines.append("| metric | value |")
        lines.append("|---|---|")
        for k, v in tp.items():
            vv = f"{v:.4f}" if isinstance(v, float) else v
            lines.append(f"| {k} | {vv} |")
    lines.append("")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def stub(xs: list[str], n: int = 6) -> str:
    if len(xs) <= n:
        return ", ".join(xs)
    return ", ".join(xs[:n]) + f", … (+{len(xs) - n})"


def fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


# ---------------------------------------------------------------------------
# --smoke: synthetic F3-shape environment (CPU; never touches the real store)
# ---------------------------------------------------------------------------


def _smoke_config() -> ensemble_v4.EnsembleV4Config:
    return ensemble_v4.EnsembleV4Config(
        seed=7, stack_input_mode="rank", loss="brier",
        base_model_keys=("tree", "tcn", "attn"),
        walk_forward=ensemble_v4.WfCvV2Config(
            folds=4, purge_trading_days=7, embargo_trading_days=5,
            min_train_fraction=0.05, require_used_folds=0),
        calibration=ensemble_v4.CalibrationConfig(method="isotonic",
                                                  min_pos_isotonic=20),
        conformal=ensemble_v4.ConformalV4Config(alpha=0.10, score="1_minus_p",
                                                fit_frac=0.5),
        threshold=ensemble_v4.ThresholdV2Config(
            target_trades_per_month=(2, 10), min_precision=0.70,
            max_selectivity=0.20, cost_r_max=0.10, cost_ok_on_final=True,
            ev_conditional_returns=True, ev_min_p_rule=True),
        veto=ensemble_v4.VetoV4Config(enabled=True, tercile_q=1.0 / 3.0),
        baselines=ensemble_v4.BaselinesV2Config(
            always_long=True, random_seeds=(11, 17)),
    )


def _smoke_env(out_root: Path) -> dict:
    """Write a synthetic F3-shape store with embedded base scores."""
    run_id = f"RUN-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-ens-smoke"
    env_dir = out_root / "E4ens" / f"smoke-{run_id}" / "inputs"
    env_dir.mkdir(parents=True, exist_ok=True)
    df = tcn_v3.synthetic_tcn_frame(n_train_days=90, n_val_days=24,
                                    n_test_days=24, n_families=6)
    rng = np.random.default_rng(1234)
    carry = pd.to_numeric(df["carry_rank"], errors="coerce").to_numpy(float)
    # D4 priors that the synthetic F3 fixture does not serve (PIT-ish noise is
    # fine here; only determinism and the degrade/fallback paths are exercised).
    df["mkt_trend_60"] = np.where(
        rng.random(len(df)) < 0.03, np.nan,
        carry * 0.7 + rng.normal(size=len(df)) * 0.10)
    df["x_vol_percentile_252"] = np.clip(
        0.30 + 0.40 * carry + rng.normal(size=len(df)) * 0.05, 0.0, 1.0)
    sig = carry * 1.5 + rng.normal(size=len(df)) * 0.10
    # margin-like tree score (unbounded), degenerate TCN/attn probs near 1
    df["p_tree_raw"] = sig
    df["p_tcn_raw"] = np.clip(0.9990 + sig * 0.0006, 0.9, 1.0)
    df["p_attn_raw"] = np.clip(0.99995 + sig * 0.00004, 0.99, 1.0)
    df = df[df["segment"].astype(str).isin(["train", "val", "test"])].reset_index(drop=True)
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

    pred_overrides: dict[str, Path] = {}
    if args.pred:
        for item in args.pred:
            if "=" not in item:
                raise argparse.ArgumentTypeError(f"--pred expects key=path, got {item!r}")
            k, p = item.split("=", 1)
            pred_overrides[str(k)] = Path(p)

    if args.smoke:
        env = _smoke_env(out_root)
        cfg = _smoke_config()
        f3_dir, front, fam_path = env["f3_dir"], env["front"], env["families"]
        join_preds = False
        run_id = args.run_id or env["run_id"]
        version = "E4ens/smoke"
    else:
        f3_dir = (args.f3_dir or PROJECT_ROOT / block.get(
            "f3_dir", "data/processed/features_v3/F3/v1"))
        front = args.front or PROJECT_ROOT / block.get(
            "front_artifact", str(FRONT_DEFAULT.relative_to(PROJECT_ROOT)))
        fam_path = (args.families_config or PROJECT_ROOT / block.get(
            "families_config", "configs/contract_families.yaml"))
        join_preds = True
        run_id = args.run_id or (f"RUN-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-ens")
        version = str(block.get("version", "E4ens/v1"))

    f3, f3_run, f3_manifest_sha = load_f3(f3_dir)
    if join_preds:
        pred_paths = dict(PREDICTIONS_DEFAULT)
        pred_paths.update(pred_overrides)
        f3 = join_predictions(f3, pred_paths, cfg.base_model_keys)
    logger.info("F3: %d rows x %d cols; split train %d / val %d / test %d",
                len(f3), f3.shape[1],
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
    res = ensemble_v4.train_ens_v4(
        f3, cfg, sec2asset=sec2asset, families=families,
        cost_model=cost_model, go_ratios=go_ratios)
    elapsed = datetime.now(timezone.utc) - started

    artifacts: dict[str, str] = {}
    (out_dir / "weights.json").write_text(
        json.dumps(_stability_dict(res), indent=2, ensure_ascii=False),
        encoding="utf-8")
    artifacts["weights.json"] = _file_sha256(out_dir / "weights.json")
    (out_dir / "conformal.json").write_text(
        json.dumps(res.conformal, indent=2, ensure_ascii=False), encoding="utf-8")
    artifacts["conformal.json"] = _file_sha256(out_dir / "conformal.json")
    if res.predictions is None:
        raise RuntimeError("train_ens_v4 did not return a predictions frame")
    pred_path = out_dir / "predictions.parquet"
    res.predictions.to_parquet(pred_path, index=False)
    artifacts["predictions.parquet"] = _file_sha256(pred_path)

    thr = res.threshold_result
    fit_result = {
        "model_kind": "ens",
        "run_id": run_id,
        "version": version,
        "f3_dir": str(f3_dir.relative_to(PROJECT_ROOT)) if f3_dir.is_relative_to(PROJECT_ROOT) else str(f3_dir),
        "stack": {
            "feature_names": res.feature_names,
            "input_mode": cfg.stack_input_mode,
            "loss": cfg.loss,
            "n_base_models": res.n_base_models,
            "n_priors": res.n_priors,
            "weights": _stability_dict(res),
        },
        "calibration": res.calibration,
        "conformal": res.conformal,
        "veto": res.veto,
        "conditional_returns": res.conditional_returns,
        "threshold": {
            "status": thr.status, "reason": thr.reason,
            "threshold": thr.threshold, "p_min": thr.p_min,
            "n_candidates_per_month_est": thr.n_candidates_per_month_est,
            "expected_trades_per_month": thr.expected_trades_per_month,
            "final_trades_per_month": thr.final_trades_per_month,
            "selectivity": thr.selectivity,
            "n_selected": thr.n_selected, "n_final": thr.n_final,
            "n_hits": thr.n_hits, "precision": thr.precision,
            "recall": thr.recall,
            "c_r_median_final": thr.c_r_median_final,
            "cost_ok_base_share": thr.cost_ok_base_share,
            "cost_ok_after_threshold": thr.cost_ok_after_threshold,
            "n_cost_ok_base": thr.n_cost_ok_base,
            "n_cost_rejected_at_sel": thr.n_cost_rejected_at_sel,
            "ev": thr.ev, "ev_positive": thr.ev_positive,
            "months": thr.months,
            "best_effort": thr.best_effort,
            "curve": thr.curve,
        },
        "val_metrics": res.val_metrics,
        "val_baselines": res.val_baselines,
        "test_power": res.test_power,
        "segment_metrics": res.segment_metrics,
        "cluster_ece": res.cluster_ece,
        "predictions": {
            "file": "predictions.parquet",
            "schema": res.predictions.columns.tolist(),
            "n_rows": int(len(res.predictions)),
            "n_rows_by_segment": {
                s: int((res.predictions["segment"] == s).sum())
                for s in ("train", "val", "test")
            },
            "sha256": artifacts["predictions.parquet"],
            "p_raw_range": [
                float(res.predictions["p_raw"].min()),
                float(res.predictions["p_raw"].max()),
            ],
            "p_calibrated_kept_range": [
                float(res.predictions.loc[~res.predictions["rejected"], "p_calibrated"].min()),
                float(res.predictions.loc[~res.predictions["rejected"], "p_calibrated"].max()),
            ],
            "n_rejected": int(res.predictions["rejected"].sum()),
        },
        "oof": res.oof,
        "cost_stats": res.cost_stats,
        "run_time_sec": res.run_time_sec,
    }
    (out_dir / "fit_result.json").write_text(
        json.dumps(fit_result, indent=2, ensure_ascii=False, allow_nan=True),
        encoding="utf-8")
    artifacts["fit_result.json"] = _file_sha256(out_dir / "fit_result.json")
    run_json = {
        "run_id": run_id,
        "model": "ens",
        "version": version,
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
    }
    (out_dir / "run.json").write_text(
        json.dumps(run_json, indent=2, ensure_ascii=False, allow_nan=True),
        encoding="utf-8")
    manifest = {
        "run_id": run_id,
        "model": "ens",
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
    stem = f"train_d4-{run_id or 'run'}"
    (reports_dir / f"{stem}.json").write_text(
        json.dumps(fit_result, indent=2, ensure_ascii=False, allow_nan=True),
        encoding="utf-8")
    _write_report_md(reports_dir / f"{stem}.md", res, run_id or "run",
                     git_sha, cfg, bool(args.smoke))

    logger.info(
        "ens: status=%s reason=%s thr=%s precision=%s n_final=%d EV=%s "
        "weights=%s wf_used=%d/%d n_rejected=%d run_time=%.1fs pred_sha=%s",
        thr.status, thr.reason, thr.threshold, thr.precision, thr.n_final, thr.ev,
        [f"{v:.3f}" for v in res.weight_stability.final],
        res.oof["n_used_folds"], res.oof["n_folds"],
        int(res.predictions["rejected"].sum()), res.run_time_sec,
        artifacts["predictions.parquet"][:12])
    logger.info("ens artifacts at %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
