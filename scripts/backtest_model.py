"""Backtest a step-8 baseline through the step-7 event-driven engine.

Spec: ``docs/architecture/features.md`` section 9. This is the integration
layer: it does **not** retrain or re-select anything. It loads the frozen
dataset (features), the trained artifact (model + preprocessor + calibrator)
and the frozen labels, scores the **daily serving channel** (one bar per
``(secid, day)`` around 15:55 UTC), applies the calibrated threshold through
``backtest.baselines.model_probability_mask`` and runs the step-7 engine with
its costs / sizing / portfolio limits.

Hard rules:

- Only ``segment in {train, val}`` candidates are fed to the engine; rows of
  the test segment are counted and excluded (ADR-0012: test stays untouched at
  step 8).
- Threshold comes from ``fit_result.json`` (validation, daily channel) unless
  ``--threshold`` overrides it; a ``NO_GO`` fit without an override is an error.
- Every drop is counted and written to the report/manifest (missing features,
  missing probabilities, test exclusion, engine skips).

Outputs::

    reports/backtest-model/<run_id>/<side>/<model>.json|.md
    reports/backtest-model/<run_id>/<side>/manifest.json
    reports/baselines-<run_id>-<side>.md      (comparison with step-7 baselines)

Usage::

    .\\scripts\\run.ps1 scripts\\backtest_model.py --run-id RUN-... --side long --model logit
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import yaml

from nn_robot.backtest.baselines import (
    missing_probability_mask,
    model_probability_mask,
    select_daily_candidates,
)
from nn_robot.backtest.engine import BacktestConfig, BacktestEngine
from nn_robot.backtest.metrics import segment_metrics
from nn_robot.backtest.reports import build_report_json, render_markdown
from nn_robot.backtest.stress import cost_sensitivity
from nn_robot.data.transport import PROJECT_ROOT
from nn_robot.models import baselines as bl

logger = logging.getLogger("backtest_model")

LABELS_DEFAULT = PROJECT_ROOT / "data" / "processed" / "labels"
DATASETS_DEFAULT = PROJECT_ROOT / "data" / "processed" / "datasets"
MODELS_DEFAULT = PROJECT_ROOT / "data" / "processed" / "models"
REPORTS_DEFAULT = PROJECT_ROOT / "reports" / "backtest-model"
STEP7_REPORTS = PROJECT_ROOT / "reports" / "backtest"
BACKTEST_YAML = PROJECT_ROOT / "configs" / "backtest.yaml"
CONTRACTS_YAML = PROJECT_ROOT / "configs" / "contracts.yaml"

ENGINE_COLUMNS = (
    "secid", "t0", "t1", "side", "entry", "sl", "tp", "y", "barrier",
    "is_timeout", "gap_sl", "fill_price", "r_multiple",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a step-8 baseline through the step-7 backtest engine."
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--side", default="long", choices=["long", "short"])
    parser.add_argument("--feature-set", default="F1")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--model", default="logit", choices=["logit", "xgb"])
    parser.add_argument(
        "--threshold", default=None, type=float,
        help="override the validation threshold stored in fit_result.json",
    )
    parser.add_argument("--labels-dir", default=None, type=Path)
    parser.add_argument("--datasets-dir", default=None, type=Path)
    parser.add_argument("--models-dir", default=None, type=Path)
    parser.add_argument("--reports-dir", default=None, type=Path)
    parser.add_argument("--config", default=None, type=Path)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            check=True, timeout=10,
        )
        return out.stdout.strip()
    except Exception:  # pragma: no cover - best effort
        return "unknown"

def load_labels(labels_root: Path, run_id: str, side: str) -> tuple[pd.DataFrame, str]:
    """Concatenate frozen label parquets; return (df, manifest sha256)."""
    d = labels_root / run_id / side
    if not d.is_dir():
        raise FileNotFoundError(f"labels dir not found: {d}")
    manifest = d / "manifest.json"
    sha = _sha256_file(manifest) if manifest.exists() else "missing"
    frames = [pd.read_parquet(p) for p in sorted(d.glob("*.parquet"))]
    if not frames:
        raise FileNotFoundError(f"no label parquets under {d}")
    df = pd.concat(frames, ignore_index=True).reset_index(drop=True)
    logger.info("labels: %d rows from %d contracts", len(df), len(frames))
    return df, sha


def load_dataset(datasets_dir: Path, feature_set: str, version: str,
                 run_id: str) -> tuple[pd.DataFrame, str]:
    """Concatenate dataset parquets; verify the manifest run_id (fail-fast)."""
    d = datasets_dir / feature_set / version
    if not d.is_dir():
        raise FileNotFoundError(f"dataset dir not found: {d}")
    frames = [pd.read_parquet(p) for p in sorted(d.glob("*.parquet"))]
    if not frames:
        raise FileNotFoundError(f"no dataset parquets under {d}")
    manifest = d / "manifest.json"
    sha = _sha256_file(manifest) if manifest.exists() else "missing"
    if manifest.exists():
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        if meta.get("run_id") != run_id:
            raise ValueError(
                f"dataset {feature_set}/{version} belongs to run {meta.get('run_id')!r}, "
                f"not {run_id!r}"
            )
    df = pd.concat(frames, ignore_index=True).reset_index(drop=True)
    logger.info("dataset: %d rows from %d parquets", len(df), len(frames))
    return df, sha


def load_contracts_meta(path: Path) -> dict[str, dict]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))["contracts"]
    return {
        str(secid): {
            "money_per_point": float(v["money_per_point"]),
            "cluster": str(v["cluster"]),
            "additional_list": bool(v["additional_list"]),
            "buy_sell_fee": float(v["buy_sell_fee"]),
            "go": float(v["go"]),
        }
        for secid, v in raw.items()
    }


def load_model_bundle(models_dir: Path, kind: str, version: str) -> tuple:
    """Load model + preprocessor + calibrator + fit_result for one artifact."""
    d = models_dir / kind / version
    fit_path = d / "fit_result.json"
    if not fit_path.exists():
        raise FileNotFoundError(
            f"model artifact missing: {fit_path} (train it with scripts/train_baseline.py)"
        )
    fit = json.loads(fit_path.read_text(encoding="utf-8"))
    if kind == "xgb":
        import xgboost as xgb
        model = xgb.XGBClassifier()
        model.load_model(str(d / "model.json"))
    elif kind == "logit":
        model = joblib.load(d / "model.joblib")
    else:
        raise ValueError(f"unknown model kind {kind!r}")
    pp = joblib.load(d / "preprocessor.joblib")
    cal = joblib.load(d / "calibrator.joblib")
    artifacts = {
        name: _sha256_file(d / name)
        for name in ("model.json", "model.joblib", "preprocessor.joblib",
                     "calibrator.joblib", "fit_result.json")
        if (d / name).exists()
    }
    logger.info("%s model loaded from %s (%d artifacts)", kind, d, len(artifacts))
    return model, pp, cal, fit, artifacts


def _as_utc_ns(values: pd.Series) -> pd.Series:
    """Normalise timestamps to ``datetime64[ns, UTC]`` for safe joins."""
    return pd.to_datetime(values, errors="raise", utc=True).astype("datetime64[ns, UTC]")


def _compare_table(rows: dict[str, dict]) -> str:
    """Markdown comparison of the model run vs step-7 baselines."""
    lines = [
        "# Baseline comparison (validation = only step-8 OOS window; test untouched)",
        "",
        "| policy | candidates | trades | hit | Wilson LB | PF_net | exp_R | maxDD % |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in rows.items():
        def f(key: str, fmt: str = "{:.4f}") -> str:
            v = r.get(key)
            if v is None:
                return "n/a"
            return fmt.format(v) if isinstance(v, float) else str(v)
        lines.append(
            f"| {name} | {r.get('n_candidates', 'n/a')} | {r.get('n_trades', 'n/a')} | "
            f"{f('hit_rate')} | {f('wilson_lb_95')} | {f('profit_factor_net')} | "
            f"{f('expectancy_r')} | {f('max_monthly_dd_pct', '{:.2f}')} |"
        )
    lines += [
        "",
        "Notes: step-7 rows use their own ``val`` segment metrics; model rows use",
        "the calibrated daily-channel threshold and the same engine skip logic.",
        "``val`` is the only out-of-sample window at step 8 (the model saw train);",
        "test is excluded from every model run (ADR-0012). n_candidates for step-7",
        "rows lives in their own reports (the val candidate count differs).",
        "",
    ]
    return "\n".join(lines)


def _step7_rows(run_id: str, side: str) -> dict[str, dict]:
    """Val-segment metrics of step-7 reports (if present), for a like-for-like table.

    Step-7 reports include test trades in ``metrics_overall``; the model run
    stops at validation (ADR-0012), so the comparison uses the ``val`` segment
    of both sides. The test segment is never inspected here.
    """
    out: dict[str, dict] = {}
    d = STEP7_REPORTS / run_id / side
    if not d.is_dir():
        return out
    for p in sorted(d.glob("*.json")):
        if p.name == "manifest.json":
            continue
        try:
            rep = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        m = (rep.get("metrics_by_segment", {}) or {}).get("val", {})
        out[f"step7/{p.stem}"] = {
            "n_candidates": None,
            "n_trades": m.get("n_trades"),
            "hit_rate": m.get("hit_rate"),
            "wilson_lb_95": m.get("wilson_lb_95"),
            "profit_factor_net": m.get("profit_factor_net"),
            "expectancy_r": m.get("expectancy_r"),
            "max_monthly_dd_pct": m.get("max_monthly_dd_pct"),
        }
    return out


def _model_rows(reports_dir: Path, run_id: str, side: str) -> dict[str, dict]:
    """Val/train+val metrics of every model report already written (aggregate)."""
    out: dict[str, dict] = {}
    d = reports_dir / run_id / side
    if not d.is_dir():
        return out
    for p in sorted(d.glob("*.json")):
        if p.name == "manifest.json":
            continue
        try:
            rep = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        kind = (rep.get("model", {}) or {}).get("kind", p.stem)
        for tag, m in (("val", (rep.get("metrics_by_segment", {}) or {}).get("val", {})),
                       ("train+val", rep.get("metrics_overall", {}))):
            out[f"model/{kind}/{tag}"] = {
                "n_candidates": rep.get("counts", {}).get("n_candidates"),
                "n_trades": m.get("n_trades"),
                "hit_rate": m.get("hit_rate"),
                "wilson_lb_95": m.get("wilson_lb_95"),
                "profit_factor_net": m.get("profit_factor_net"),
                "expectancy_r": m.get("expectancy_r"),
                "max_monthly_dd_pct": m.get("max_monthly_dd_pct"),
            }
    return out


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg_path = args.config or BACKTEST_YAML
    cfg = BacktestConfig.from_yaml(cfg_path)
    labels_root = args.labels_dir or LABELS_DEFAULT
    datasets_dir = args.datasets_dir or DATASETS_DEFAULT
    models_dir = args.models_dir or MODELS_DEFAULT
    reports_dir = args.reports_dir or REPORTS_DEFAULT

    labels, labels_sha = load_labels(labels_root, args.run_id, args.side)
    dataset, dataset_sha = load_dataset(datasets_dir, args.feature_set, args.version,
                                        args.run_id)
    contracts_meta = load_contracts_meta(CONTRACTS_YAML)

    known = sorted(set(labels["secid"].astype(str)) & set(contracts_meta))
    if not known:
        logger.error("no candidate secid has a contracts.yaml entry")
        return 2
    orphan = sorted(set(labels["secid"].astype(str)) - set(contracts_meta))
    if orphan:
        logger.warning("dropping label rows without contracts.yaml entry: %s", orphan)
    labels = labels[labels["secid"].astype(str).isin(known)].reset_index(drop=True)

    # --- serving channel: one decision bar per (secid, day) --------------------
    # feature_columns() keeps 'secid' (an XGBoost categorical); drop it here so
    # the selector frame has no duplicated column label.
    feats = [c for c in bl.feature_columns(dataset) if c != "secid"]
    ds = dataset[["secid", "t0", "segment", *feats]].copy()
    ds["secid"] = ds["secid"].astype(str)
    ds["t0"] = _as_utc_ns(ds["t0"])
    ds = ds[ds["secid"].isin(known)]
    daily = select_daily_candidates(
        ds, time_utc=cfg.decision_time_utc, window_utc_min=cfg.window_utc_min
    )
    n_daily_all = int(len(daily))
    n_test_excluded = int((daily["segment"] == "test").sum())
    daily = daily[daily["segment"].isin(["train", "val"])].reset_index(drop=True)
    logger.info(
        "daily candidates: %d total, %d test rows excluded, %d train+val",
        n_daily_all, n_test_excluded, len(daily),
    )

    lab = labels[list(ENGINE_COLUMNS)].copy()
    lab["secid"] = lab["secid"].astype(str)
    lab["t0"] = _as_utc_ns(lab["t0"])
    if lab.duplicated(["secid", "t0"]).any():
        raise ValueError("frozen labels contain duplicate (secid, t0) keys")
    cand = daily.merge(lab, on=["secid", "t0"], how="left", validate="one_to_one")
    n_missing_labels = int(cand["t1"].isna().sum())
    if n_missing_labels:
        logger.warning("%d daily candidates have no frozen label row -- dropped",
                       n_missing_labels)
    cand = cand[cand["t1"].notna()].reset_index(drop=True)

    model, pp, cal, fit, artifacts = load_model_bundle(models_dir, args.model,
                                                       args.version)
    stored = fit.get("threshold", {}) or {}
    if args.threshold is not None:
        threshold = float(args.threshold)
        threshold_source = "cli_override"
    else:
        if stored.get("status") != "OK" or stored.get("threshold") is None:
            logger.error(
                "fit_result threshold status=%r (reason=%r); pass --threshold to run "
                "an explicit NO_GO scenario", stored.get("status"), stored.get("reason"),
            )
            return 2
        threshold = float(stored["threshold"])
        threshold_source = "fit_result.json"

    probs = bl.apply_calibrated(model, pp, cal, cand[["secid", "t0", *feats]])
    table = pd.DataFrame({"secid": cand["secid"], "t0": cand["t0"], "prob": probs})
    missing_prob = missing_probability_mask(cand, table)
    mask = model_probability_mask(cand, table, threshold)
    selected = cand[mask]
    logger.info(
        "threshold=%.6f (%s): selected %d of %d candidates (missing prob %d)",
        threshold, threshold_source, len(selected), len(cand), int(missing_prob.sum()),
    )


    engine = BacktestEngine(config=cfg)
    result = engine.run(selected, contracts_meta)
    overall, by_segment, purged = segment_metrics(
        result.trades, labels["t0"], equity=cfg.equity_rub
    )
    stress = cost_sensitivity(result.trades)

    out_dir = reports_dir / args.run_id / args.side
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_sha = _sha256_bytes(cfg_path.read_bytes() + CONTRACTS_YAML.read_bytes())
    git_sha = _git_sha()
    code_sha = {
        "src/nn_robot/models/baselines.py": _sha256_file(
            PROJECT_ROOT / "src" / "nn_robot" / "models" / "baselines.py"),
        "src/nn_robot/backtest/baselines.py": _sha256_file(
            PROJECT_ROOT / "src" / "nn_robot" / "backtest" / "baselines.py"),
        "scripts/backtest_model.py": _sha256_file(Path(__file__).resolve()),
    }
    basename = f"{args.model}_thr{threshold:.4f}"
    report = build_report_json(
        result, basename, overall, by_segment, stress,
        config_sha=cfg_sha, git_sha=git_sha, seed=None, labels_sha=labels_sha,
        module_versions={**code_sha, **artifacts},
    )
    report["counts"].update({
        "n_daily_candidates_total": n_daily_all,
        "n_test_excluded": n_test_excluded,
        "n_candidates": int(len(cand)),
        "n_missing_labels": n_missing_labels,
        "n_missing_probabilities": int(missing_prob.sum()),
        "n_selected": int(mask.sum()),
    })
    report["model"] = {
        "kind": args.model,
        "feature_set": args.feature_set,
        "version": args.version,
        "threshold": threshold,
        "threshold_source": threshold_source,
        "fit_threshold_status": stored.get("status"),
        "val_daily_metrics": fit.get("val_daily_metrics", {}),
        "test_touched": False,
    }

    (out_dir / f"{args.model}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / f"{args.model}.md").write_text(render_markdown(report), encoding="utf-8")

    manifest = {
        "run_id": args.run_id,
        "side": args.side,
        "model": args.model,
        "feature_set": args.feature_set,
        "version": args.version,
        "threshold": threshold,
        "threshold_source": threshold_source,
        "test_touched": False,
        "git_sha": git_sha,
        "config_sha256": cfg_sha,
        "labels_manifest_sha256": labels_sha,
        "dataset_manifest_sha256": dataset_sha,
        "code_sha256": code_sha,
        "artifact_sha256": artifacts,
        "counts": report["counts"],
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # --- comparison with step-7 baselines --------------------------------------
    # Like-for-like: the val segment is the only out-of-sample window at step 8
    # (the model saw train); step-7 rows therefore also come from their ``val``
    # segment. The train+val overall row is kept for the cost/portfolio picture.
    rows = _step7_rows(args.run_id, args.side)
    rows.update(_model_rows(reports_dir, args.run_id, args.side))
    summary = PROJECT_ROOT / "reports" / f"baselines-{args.run_id}-{args.side}.md"
    summary.write_text(_compare_table(rows), encoding="utf-8")
    logger.info("report: %s", out_dir / f"{args.model}.json")
    logger.info("comparison: %s", summary)
    logger.info(
        "%s: trades=%d hit=%.4f wilson_lb=%.4f PF_net=%.3f exp_R=%.3f purged=%d",
        basename, overall["n_trades"], overall["hit_rate"] or 0.0,
        overall["wilson_lb_95"] or 0.0, overall["profit_factor_net"] or 0.0,
        overall["expectancy_r"] or 0.0, purged,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

