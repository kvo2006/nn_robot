"""W2 (PLAN-20261206): train the side selector and emit judge-ready predictions.

Canonical gate (TRIALS.md T-20261206-02, PLAN §2): ``accuracy >= 0.62`` AND 95%
day-block CI LB ``>= 0.56`` (<=> ``L_side = 2*accuracy >= 1.20x``); purged WFCV
``>= 4/5`` used folds above ``0.55``; within-day perm-null ``p <= 0.05`` (999);
max-cell null ``p <= 0.05`` (bonus); ``>= 5/7`` years ``> 0.55``; judge
``EV_net > 0`` at ``rate >= 7.5/мес`` (threshold protocol, cap 10/мес,
``c_R <= 0.10``, per-row ``t1_ts`` holding, cluster = family) and stress
``x1.5 > 0``.

Read-only w.r.t. test: asserts no row with ``day > VAL_END`` (2025-09-26).
Frozen labels / F2-F5 / oracle are never touched. Determinism: xgboost
``deterministic_histogram`` + seeded RNG; byte-identity is verified by
re-running (predictions / report SHA256 identical).

Outputs:
  data/processed/side_predictions/v1/<run-id>/predictions.parquet (+ run.json, manifest)
  artifacts/side_model/v1/<run-id>/{model.joblib, calib.joblib, cfg.json}
  reports/eval-w2side-<run-id>-val.{json,md,selected.parquet}   (canonical judge CLI)
  reports/w2-side-<run-id>.{json,md}                            (gate + stress + verdict)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nn_robot.backtest.costs import CostModel, CostsConfig, attach_costs_to_labels
from nn_robot.data.features_drift import DRIFT_RAW_FEATURES
from nn_robot.data.side_labels import attach_features, validate_side_frame
from nn_robot.data.transport import repo_git_sha
from nn_robot.models.baselines import CalibrationConfig, fit_calibration
from nn_robot.models.side_selector import (
    DECISION_THRESHOLD,
    SideSelectorConfig,
    _fit_xgb,
    _predict_xgb,
    accuracy_by_year,
    accuracy_ci_by_day,
    build_side_predictions,
    d_y_nonzero,
    longwin_target,
    maxcell_accuracy_null,
    null_accuracy_within_day,
    rule_decision,
    side_correct,
    side_decision,
    wfcv_side,
    wfcv_summary,
)

DEFAULT_SIDE = ROOT / "data" / "processed" / "side" / "v1" / "side.parquet"
DEFAULT_DRIFT = ROOT / "data" / "processed" / "side_drift" / "v1" / "drift.parquet"
DEFAULT_LONG = ROOT / "data" / "processed" / "labels_v2" / "RUN-20261203-W02lab-1" / "long"
DEFAULT_SHORT = ROOT / "data" / "processed" / "labels_v2" / "RUN-20261203-W03lab-short" / "short"
DEFAULT_FRONT = (ROOT / "data" / "reference" / "front_v2"
                 / "RUN-20261201-062645-b199927" / "front_calendar.parquet")
DEFAULT_FAMILIES = ROOT / "configs" / "contract_families.yaml"
VAL_END = "2025-09-26"


def _dt_ns(series) -> np.ndarray:
    idx = pd.DatetimeIndex(pd.to_datetime(series, errors="coerce"))
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.normalize().to_numpy(dtype="datetime64[ns]")


def _load_families(path: Path) -> dict[str, tuple[float, float]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "families" not in raw:
        raise ValueError(f"{path}: expected top-level 'families'")
    return {str(k): (float(v["mpp"]), float(v["fee"]))
            for k, v in raw["families"].items()}


def _load_go_ratios(path: Path) -> dict[str, float]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {str(k): float(v.get("go_ratio", float("nan")))
            for k, v in raw["families"].items()}


def load_labels_ts(labels_dir: Path) -> pd.DataFrame:
    """Label exit timestamps per (contract_id, day) — one column per side."""
    parts = sorted(labels_dir.glob("*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no label parquet under {labels_dir}")
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df = df[["contract_id", "day", "t1_ts"]].copy()
    df["day"] = pd.to_datetime(df["day"], errors="coerce").dt.strftime("%Y-%m-%d")
    df["contract_id"] = df["contract_id"].astype(str)
    return df.dropna(subset=["day"])


def attach_costs_to_pairs(
    df: pd.DataFrame,
    long_full: pd.DataFrame,
    front: pd.DataFrame,
    families: dict[str, tuple[float, float]],
    go_ratios: dict[str, float] | None,
    cost_model: CostModel,
) -> pd.DataFrame:
    """Attach c_R/c_R_cash to pairs from the LONG label frame (symmetric geometry)."""
    out = df.copy()
    sec2asset = dict(zip(front["secid"].astype(str), front["asset"].astype(str)))
    for c, a in zip(out["contract_id"], out["asset"]):
        sec2asset.setdefault(str(c), str(a))
    long_cost = attach_costs_to_labels(long_full, sec2asset, families, go_ratios,
                                       cost_model)
    cost_map = long_cost[["contract_id", "day", "c_R", "c_R_cash"]].copy()
    cost_map["contract_id"] = cost_map["contract_id"].astype(str)
    cost_map["day"] = pd.to_datetime(cost_map["day"], errors="coerce").dt.strftime("%Y-%m-%d")
    cost_map = cost_map.drop_duplicates(subset=["contract_id", "day"])
    out = out.merge(cost_map, on=["contract_id", "day"], how="left")
    n_missing = int(out["c_R"].isna().sum())
    if n_missing:
        raise ValueError(f"{n_missing} pairs lack c_R (cost attach must be total)")
    return out


def merge_side_data(
    side: pd.DataFrame,
    drift: pd.DataFrame,
    long_ts: pd.DataFrame,
    short_ts: pd.DataFrame,
) -> pd.DataFrame:
    """side pairs + drift features + per-side t1_ts + conservative t1_day."""
    out = attach_features(side, drift, feature_cols=list(DRIFT_RAW_FEATURES))
    if len(out) != len(side):
        raise ValueError(f"attach_features changed row count {len(side)} -> {len(out)}")
    out["day"] = pd.to_datetime(out["day"], errors="coerce").dt.strftime("%Y-%m-%d")
    out["contract_id"] = out["contract_id"].astype(str)

    lo = long_ts.rename(columns={"t1_ts": "t1_ts_long_label"}).drop_duplicates(
        subset=["contract_id", "day"])
    sh = short_ts.rename(columns={"t1_ts": "t1_ts_short_label"}).drop_duplicates(
        subset=["contract_id", "day"])
    out = out.merge(lo, on=["contract_id", "day"], how="left")
    out = out.merge(sh, on=["contract_id", "day"], how="left")

    t1a = _dt_ns(out["t1_ts_long_label"])
    t1b = _dt_ns(out["t1_ts_short_label"])
    t1_max = np.maximum(
        np.where(np.isnat(t1a), t1b, t1a),
        np.where(np.isnat(t1b), t1a, t1b))
    out["t1_day"] = pd.Series(t1_max).dt.strftime("%Y-%m-%d")
    out["t1_ts_long"] = pd.Series(t1a)
    out["t1_ts_short"] = pd.Series(t1b)
    if out["t1_day"].isna().any():
        raise ValueError("some pairs lack both t1_ts_long and t1_ts_short")
    return out


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def run_judge_cli(pred_path: Path, run_id: str, out_dir: Path) -> Path:
    """Invoke the canonical judge CLI (real artifact) and return its JSON path."""
    cmd = [
        sys.executable, str(ROOT / "scripts" / "eval_harness.py"),
        "--pred", str(pred_path),
        "--segment", "val",
        "--protocol", "threshold",
        "--max-trades-per-month", "10",
        "--cost-r-max", "0.10",
        "--holding-ts-col", "t1_ts",
        "--out", str(out_dir),
        "--run-id", f"w2side-{run_id}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"judge CLI failed:\n{proc.stdout}\n{proc.stderr}")
    return out_dir / f"eval-w2side-{run_id}-val.json"


def load_eval_harness_module():
    spec = importlib.util.spec_from_file_location(
        "eval_harness_cli", ROOT / "scripts" / "eval_harness.py")
    if spec is None or spec.loader is None:
        raise ImportError("cannot load scripts/eval_harness.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _select_eval_kw() -> dict:
    return dict(selectivity=0.025, cost_r_max=0.10, holding=7, max_positions=3,
                score_col="p_raw", protocol="threshold", max_rate=10.0,
                holding_ts_col="t1_ts")


def main(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--side", type=Path, default=DEFAULT_SIDE)
    ap.add_argument("--drift", type=Path, default=DEFAULT_DRIFT)
    ap.add_argument("--long-labels", type=Path, default=DEFAULT_LONG)
    ap.add_argument("--short-labels", type=Path, default=DEFAULT_SHORT)
    ap.add_argument("--front", type=Path, default=DEFAULT_FRONT)
    ap.add_argument("--families", type=Path, default=DEFAULT_FAMILIES)
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--folds", type=int, default=None)
    ap.add_argument("--purge", type=int, default=None)
    ap.add_argument("--embargo", type=int, default=None)
    ap.add_argument("--n-estimators", type=int, default=None)
    ap.add_argument("--min-train-fraction", type=float, default=None)
    ap.add_argument("--with-asset", action="store_true",
                    help="ablation: one-hot asset as extra features (diagnostic only)")
    args = ap.parse_args(argv)

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or (
        "W2SIDE-" + pd.Timestamp.utcnow().strftime("%Y%m%d-%H%M%S"))

    # ---- load + join ----
    side = pd.read_parquet(args.side)
    validate_side_frame(side)
    drift = pd.read_parquet(args.drift)
    long_ts = load_labels_ts(args.long_labels)
    short_ts = load_labels_ts(args.short_labels)
    df = merge_side_data(side, drift, long_ts, short_ts)
    if (df["day"] > VAL_END).any():
        raise ValueError(f"side frame contains rows with day > {VAL_END} "
                         f"(test must not be read)")

    front = pd.read_parquet(args.front)
    families = _load_families(args.families)
    go_ratios = _load_go_ratios(args.families)
    cost_model = CostModel(CostsConfig.from_yaml())
    long_full = pd.concat([pd.read_parquet(p) for p in sorted(
        Path(args.long_labels).glob("*.parquet"))], ignore_index=True)
    df = attach_costs_to_pairs(df, long_full, front, families, go_ratios, cost_model)

    cfg_kw: dict = {"device": args.device, "seed": args.seed}
    if args.folds is not None:
        cfg_kw["folds"] = int(args.folds)
    if args.purge is not None:
        cfg_kw["purge_trading_days"] = int(args.purge)
    if args.embargo is not None:
        cfg_kw["embargo_trading_days"] = int(args.embargo)
    if args.n_estimators is not None:
        cfg_kw["n_estimators"] = int(args.n_estimators)
    if args.min_train_fraction is not None:
        cfg_kw["min_train_fraction"] = float(args.min_train_fraction)
    cfg = SideSelectorConfig(**cfg_kw)
    feature_columns = list(DRIFT_RAW_FEATURES)
    if args.with_asset:
        asset_dummies = pd.get_dummies(df["asset"], prefix="asset").astype(np.float64)
        df = pd.concat([df, asset_dummies], axis=1)
        feature_columns = [*feature_columns, *asset_dummies.columns.tolist()]

    dy = d_y_nonzero(df)
    train_mask = (df["segment"] == "train").to_numpy(bool)
    val_mask = (df["segment"] == "val").to_numpy(bool)
    d_full = df["d_y"].to_numpy(dtype=float)

    # ---- purged WFCV (train) ----
    train_sub = df.loc[train_mask].reset_index(drop=True)
    wfcv = wfcv_side(train_sub, cfg, feature_columns)
    oof_p_full = np.full(len(df), np.nan, dtype=np.float64)
    train_idx = np.flatnonzero(train_mask)
    oof_p_full[train_idx] = wfcv["oof_p"]
    wfcv_sum = wfcv_summary(wfcv["folds"], cfg)

    # ---- final fit on all train dy rows ----
    model = _fit_xgb(df.loc[train_mask & dy].reset_index(drop=True), cfg,
                     feature_columns)
    p_raw_full = np.full(len(df), np.nan, dtype=np.float64)
    p_raw_full[train_mask] = _predict_xgb(
        model, df.loc[train_mask].reset_index(drop=True), feature_columns)
    p_raw_full[val_mask] = _predict_xgb(
        model, df.loc[val_mask].reset_index(drop=True), feature_columns)

    # ---- Platt calibration on WFCV OOF (train dy rows) ----
    oof_dy = np.isfinite(oof_p_full) & dy
    if int(oof_dy.sum()) < 30:
        raise ValueError(f"too few OOF train rows for calibration: {int(oof_dy.sum())}")
    cal, cal_info = fit_calibration(
        oof_p_full[oof_dy], longwin_target(df.loc[oof_dy]),
        CalibrationConfig(method="platt"))
    p_cal_full = np.full(len(df), np.nan, dtype=np.float64)
    finite_raw = np.isfinite(p_raw_full)
    p_cal_full[finite_raw] = cal.predict(p_raw_full[finite_raw])

    # ---- gate metrics on val ----
    dec_val = side_decision(p_cal_full[val_mask], threshold=DECISION_THRESHOLD)
    dim = dy[val_mask]
    acc_dy_dec = side_correct(dec_val[dim], d_full[val_mask][dim])
    acc = float(acc_dy_dec.mean())
    ci = accuracy_ci_by_day(df["day"].to_numpy()[val_mask][dim], acc_dy_dec,
                            n_boot=cfg.boot_b, seed=cfg.boot_seed)
    null = null_accuracy_within_day(
        df["day"].to_numpy()[val_mask], dec_val, df["d_y"].to_numpy(dtype=float)[val_mask],
        dy_mask=dy[val_mask], n_perm=cfg.null_reps, seed=cfg.null_seed)
    maxcell = maxcell_accuracy_null(
        df["day"].to_numpy()[val_mask], df["asset"].to_numpy()[val_mask],
        dec_val, df["d_y"].to_numpy(dtype=float)[val_mask],
        dy_mask=dy[val_mask], n_perm=cfg.maxcell_reps, seed=cfg.null_seed)

    # ---- year table: train via OOF-calibrated, val via holdout-calibrated ----
    p_cal_oof_train = np.full(len(df), np.nan, dtype=np.float64)
    p_cal_oof_train[oof_dy] = cal.predict(oof_p_full[oof_dy])
    yy_train = accuracy_by_year(df.loc[train_mask].copy(),
                                p_cal_oof_train[train_mask],
                                feature_denom="oof",
                                threshold=DECISION_THRESHOLD, min_n=cfg.year_min_n)
    yy_val = accuracy_by_year(df.loc[val_mask].copy(), p_cal_full[val_mask],
                              feature_denom="holdout",
                              threshold=DECISION_THRESHOLD, min_n=cfg.year_min_n)
    years = pd.concat([yy_train, yy_val], ignore_index=True).sort_values("year")
    years_adequate = years[years["adequate_n"]]
    n_strong = int((years_adequate["accuracy"] > cfg.year_accuracy_floor).sum())
    year_gate_ok = n_strong >= cfg.min_years_over_floor

    # ---- rule baseline (a): sign(carry x trend), abstains on disagreement ----
    rule = rule_decision(df, carry_col="carry_rank", trend_col="vol_adj_trend")
    rule_decided = val_mask & dy & (rule != 0)
    rule_acc = (float(side_correct(rule[rule_decided],
                                   d_full[rule_decided]).mean())
                if int(rule_decided.sum()) else float("nan"))
    rule_n = int(rule_decided.sum())

    # ---- chosen-side predictions frame (all rows, no test) ----
    preds = build_side_predictions(df, p_raw=p_raw_full, p_calibrated=p_cal_full)

    # ---- persist ----
    env = ROOT / "data" / "processed" / "side_predictions" / "v1" / run_id
    env.mkdir(parents=True, exist_ok=True)
    pred_path = env / "predictions.parquet"
    preds.to_parquet(pred_path, index=False)
    pred_sha = _sha256_bytes(pred_path.read_bytes())

    art = ROOT / "artifacts" / "side_model" / "v1" / run_id
    art.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, art / "model.joblib")
    joblib.dump(cal, art / "calib.joblib")
    (art / "cfg.json").write_text(cfg.model_dump_json(indent=2) + "\n", encoding="utf-8")

    # ---- canonical judge CLI + stress (judge_metrics import, mirror of tests) ----
    judge_json = run_judge_cli(pred_path, run_id, out_dir)
    judge = json.loads(judge_json.read_text(encoding="utf-8"))

    eh = load_eval_harness_module()
    val_frame = preds[preds["segment"] == "val"].reset_index(drop=True)
    kw = _select_eval_kw()
    stress = {}
    for mult in (1.5, 2.0):
        tmp = val_frame.copy()
        mult_f = float(mult)
        tmp["c_R"] = tmp["c_R"].to_numpy(dtype=float) * mult_f
        tmp["c_R_cash"] = tmp["c_R_cash"].to_numpy(dtype=float) * mult_f
        m = eh.judge_metrics(tmp, **kw)
        stress[f"x{mult:g}"] = {
            "ev_net": float(m["ev_net"]),
            "n_selected": int(m["n_selected"]),
            "rate_per_month": float(m["rate_per_month"])}

    ev_net = float(judge["ev_net"])
    rate = float(judge["rate_per_month"])

    # ---- gradient check (honesty): any usable rank signal at all? ----
    val_dy_idx = np.flatnonzero(val_mask & dy)
    if len(val_dy_idx) >= 50:
        pr_v = p_raw_full[val_dy_idx]
        lw_v = (d_full[val_dy_idx] == 1.0)
        okv = np.isfinite(pr_v)
        if int(okv.sum()) >= 50:
            spearman = float(pd.Series(pr_v[okv]).corr(
                pd.Series(lw_v[okv]), method="spearman"))
            try:
                from sklearn.metrics import roc_auc_score
                auc = float(roc_auc_score(lw_v[okv], pr_v[okv]))
            except Exception:
                auc = float("nan")
        else:
            spearman, auc = float("nan"), float("nan")
        gradient = {"n_dy_val": int(okv.sum()),
                    "spearman_p_raw_longwin": spearman,
                    "roc_auc_p_raw_longwin": auc}
    else:
        gradient = {"n_dy_val": 0}

    # ---- verdict ----
    gate = {
        "accuracy": acc,
        "accuracy_target": cfg.accuracy_target,
        "accuracy_ok": bool(acc >= cfg.accuracy_target),
        "ci_lb": float(ci["ci_lb"]),
        "ci_lb_floor": cfg.ci_lb_floor,
        "ci_lb_ok": bool(float(ci["ci_lb"]) >= cfg.ci_lb_floor),
        "L_side": 2.0 * acc,
        "L_side_ok": bool(2.0 * acc >= 1.20),
        "wfcv": wfcv_sum,
        "wfcv_ok": bool(wfcv_sum["gate_ok"]),
        "null_p": float(null["p"]),
        "null_ok": bool(float(null["p"]) <= 0.05),
        "maxcell_p": float(maxcell["p"]),
        "maxcell_ok": bool(float(maxcell["p"]) <= 0.05),
        "year_ok": year_gate_ok,
        "years_n_strong": int(n_strong),
        "years_n_adequate": int(len(years_adequate)),
        "ev_net": ev_net,
        "ev_ok": bool(ev_net > 0.0),
        "rate": rate,
        "rate_ok": bool(rate >= 7.5),
        "stress": stress,
        "stress_ok": bool(stress["x1.5"]["ev_net"] > 0.0),
        "pass": bool(
            acc >= cfg.accuracy_target
            and float(ci["ci_lb"]) >= cfg.ci_lb_floor
            and wfcv_sum["gate_ok"]
            and float(null["p"]) <= 0.05
            and year_gate_ok
            and ev_net > 0.0
            and rate >= 7.5
            and stress["x1.5"]["ev_net"] > 0.0),
    }
    # partial PASS (accuracy 0.56-0.62) -> score becomes a W4/W6 stack feature
    partial_pass = (not gate["pass"]) and (0.56 <= acc < cfg.accuracy_target)
    gate["partial"] = bool(gate["pass"]) or partial_pass

    report = {
        "run_id": run_id,
        "git_sha": repo_git_sha(),
        "pred_sha256": pred_sha,
        "cfg": cfg.model_dump(mode="json"),
        "n_pairs_total": int(len(df)),
        "n_pairs_train": int(train_mask.sum()),
        "n_pairs_val": int(val_mask.sum()),
        "n_dy_val": int((val_mask & dy).sum()),
        "anchors": {"pooled": 0.3699, "either": 0.7398, "ceiling_lift": 2.0,
                    "always_long_ref": 0.3713, "always_short_ref": 0.3652,
                    "static_side_lift_ref": 1.008, "expanding_pit_lift_ref": 0.998},
        "feature_columns": feature_columns,
        "feature_n": len(feature_columns),
        "with_asset_ablation": bool(args.with_asset),
        "calibration": cal_info,
        "oof": {"n_rows": int(oof_dy.sum()),
                "fold_accs": [r.get("accuracy") for r in wfcv["folds"]],
                "fold_base": [r.get("base") for r in wfcv["folds"]]},
        "rule_baseline": {"accuracy_decided": rule_acc,
                          "n_decided_val": rule_n,
                          "n_total_val": int(val_mask.sum()),
                          "coverage": float(rule_n / val_mask.sum())},
        "gradient": gradient,
        "accuracy": acc,
        "accuracy_ci": {k: ci[k] for k in ("ci_lb", "ci_ub", "n_days", "n_rows")},
        "L_side": 2.0 * acc,
        "null_within_day": {k: null[k] for k in
                            ("observed", "null_mean", "null_std", "p")},
        "maxcell_null": {k: maxcell[k] for k in
                         ("observed", "max_cell", "null_mean", "p")},
        "years": years.to_dict(orient="records"),
        "year_gate": {"n_strong": int(n_strong),
                      "n_adequate": int(len(years_adequate)), "ok": year_gate_ok},
        "judge": {k: judge[k] for k in (
            "n", "n_days", "n_selected", "rate_per_month", "p_min", "n_cost_ok",
            "n_hits", "precision", "wilson_lb_95", "ev_net", "ev_basis",
            "auc_pr", "auc_pr_calibrated", "always_long", "random", "curve",
            "bootstrap", "holding_source", "cluster_nunique")},
        "judge_json": str(judge_json.relative_to(ROOT)),
        "stress": stress,
        "gate": gate,
    }
    report_path = out_dir / f"w2-side-{run_id}.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    md_out = _format_md(report)
    md_path = out_dir / f"w2-side-{run_id}.md"
    md_path.write_text(md_out, encoding="utf-8")

    run_json = {
        "run_id": run_id,
        "pred_sha256": pred_sha,
        "report_sha256": _sha256_bytes(report_path.read_bytes()),
        "git_sha": report["git_sha"],
        "cfg": cfg.model_dump(mode="json"),
        "val_end": VAL_END,
    }
    (env / "run.json").write_text(
        json.dumps(run_json, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    (env / "predictions.parquet.sha256").write_text(
        pred_sha + "  predictions.parquet\n", encoding="utf-8")

    print(report_path)
    print("GATE:", "PASS" if gate["pass"] else "FAIL",
          f"(partial={gate['partial']}) " if not gate["pass"] else "",
          f"acc={acc:.4f} ci_lb={float(ci['ci_lb']):.4f} "
          f"L_side={2*acc:.4f} null_p={float(null['p']):.3f} "
          f"maxcell_p={float(maxcell['p']):.3f} "
          f"wfcv={wfcv_sum['n_pass']}/{wfcv_sum['n_used']} "
          f"ev={ev_net:+.4f} rate={rate:.2f} stress15={stress['x1.5']['ev_net']:+.4f} "
          f"years_strong={n_strong}/{len(years_adequate)}")
    return 0


def _format_md(r: dict) -> str:
    g = r["gate"]
    lines = [
        f"# W2 side selector — {r['run_id']}",
        "",
        f"- predictions.parquet SHA256: `{r['pred_sha256']}`",
        f"- git SHA: `{r['git_sha']}`",
        f"- pairs total / train / val: {r['n_pairs_total']} / {r['n_pairs_train']} / {r['n_pairs_val']}",
        f"- dy rows val: {r['n_dy_val']}",
        "",
        "## Gradient check (honesty: any usable rank signal?)",
        "",
        f"- spearman(p_raw, longwin | dy) val = {r.get('gradient', {}).get('spearman_p_raw_longwin', float('nan')):.4f}",
        f"- roc_auc(p_raw, longwin | dy) val = {r.get('gradient', {}).get('roc_auc_p_raw_longwin', float('nan')):.4f}",
        "",
        "## Gate (T-20261206-02)",
        "",
        "| criterion | value | target | ok |",
        "|---|---|---|---|",
        f"| accuracy | {r['accuracy']:.4f} | >= 0.62 | {g['accuracy_ok']} |",
        f"| 95% day-CI LB | {g['ci_lb']:.4f} | >= 0.56 | {g['ci_lb_ok']} |",
        f"| L_side | {r['L_side']:.4f} | >= 1.20 | {g['L_side_ok']} |",
        f"| WFCV | {g['wfcv']['n_pass']}/{g['wfcv']['n_used']} | >= 4/5 | {g['wfcv_ok']} |",
        f"| within-day null p | {g['null_p']:.3f} | <= 0.05 | {g['null_ok']} |",
        f"| max-cell null p | {g['maxcell_p']:.3f} | <= 0.05 | {g['maxcell_ok']} |",
        f"| years strong/adequate | {g['years_n_strong']}/{g['years_n_adequate']} | >=5 | {g['year_ok']} |",
        f"| judge EV_net | {g['ev_net']:+.4f}R | > 0 | {g['ev_ok']} |",
        f"| rate | {g['rate']:.2f}/мес | >= 7.5 | {g['rate_ok']} |",
        f"| stress x1.5 EV | {g['stress']['x1.5']['ev_net']:+.4f}R | > 0 | {g['stress_ok']} |",
        "",
        f"**VERDICT: {'PASS' if g['pass'] else 'part-PASS (stack W4/W6)' if g.get('partial') else 'FAIL'}**",
        "",
        "## Features",
        "",
        f"- {len(r['feature_columns'])} features; ablation with_asset={r['with_asset_ablation']}",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
