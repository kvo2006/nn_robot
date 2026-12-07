"""W2 race-of-times (PLAN-20261206b, T-20261206-09) — classifier-primary side selector.

SpecAudit-amended contract (TRIALS.md, committed ``47d4969``):

* **population** = T-either pairs (exactly one side ``y_control=1``, frozen
  1.0/1.65/H30); chop/none/both excluded from accuracy & classifier training
  (both-win measured 0);
* **truth** = ``y_control`` (``pool.y_control ≡ F4.y``, 25 880/25 880);
* **model** = purged WFCV XGBoost classifier on P(long wins), Platt on OOF,
  final fit on train T-rows (recipe inherited from ``side_selector``);
* **features (MED-6 whitelist)** = F4 ``{C_*, K_*, X_*, e_*}`` (36) + saw-score
  W0.5 (37); ban-list asserted in ``race_side.assemble_features``;
* **gate** (all on the same val T-rows): ``accuracy >= 0.53`` ∧ day-block 95% CI
  LB ``> 0.50`` ∧ ``dL := (acc_model - acc_naive)/acc_naive >= 0.05`` (coin =
  train-pinned majority side, M2) ∧ within-day null ``p <= 0.05`` (999,
  seed 20261206) ∧ purged WFCV >= 4/5 (MED-8 inheritance);
* **report-only**: M3 tie/both-censored exclusions (definitional 0 on T-rows,
  pinned 267/10 reproduced as a row-population construction check), max-cell
  rule null (MED-8 custom), MED-7 economics, judge v2 (EV_net + stress), Δt
  Tobit auxiliary head (M1).

Read-only w.r.t. test: asserts no row with ``day > VAL_END`` (2025-09-26) and
never loads the test segment. Frozen labels / F2-F5 / oracle untouched.
Determinism: xgboost ``deterministic_histogram`` + seeded RNG; byte-identity is
verified by re-running (predictions / report SHA256 identical).

Outputs:
  data/processed/race_predictions/v1/<run-id>/predictions.parquet (+ run.json, sha256)
  reports/eval-race-<run-id>-val.{json,md,selected.parquet}   (canonical judge CLI)
  reports/race-W2-<run-id>.{json,md}                          (gate + stress + verdict)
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

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nn_robot.backtest.costs import CostModel, CostsConfig, attach_costs_to_labels
from nn_robot.data.transport import repo_git_sha
from nn_robot.models.baselines import CalibrationConfig, fit_calibration
from nn_robot.models.race_side import (
    FEATURE_WHITELIST,
    RaceConfig,
    assemble_features,
    check_whitelist,
    dl_bits,
    economic_summary,
    m3_counts,
    maxcell_rule_null,
    naive_accuracy,
    race_gate,
    race_wfcv,
    train_majority_side,
)
from nn_robot.models.side_selector import (
    SIDE_LONG,
    SIDE_SHORT,
    _fit_xgb,
    _predict_xgb,
    build_side_predictions,
    longwin_target,
    side_decision,
)

DEFAULT_CONFIG = ROOT / "configs" / "train_w2_race.yaml"
DEFAULT_OUT = ROOT / "reports"
VAL_END = "2025-09-26"
K_SL, K_TP, H = 1.0, 1.65, 30          # control cell (ADR-0020)
OBS_LIMIT = 60                          # pool HMAX for the auxiliary Δt race


def _dt_ns(series) -> np.ndarray:
    idx = pd.DatetimeIndex(pd.to_datetime(series, errors="coerce"))
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.normalize().to_numpy(dtype="datetime64[ns]")


def _load_families(path: Path) -> dict[str, tuple[float, float]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {str(k): (float(v["mpp"]), float(v["fee"]))
            for k, v in raw["families"].items()}


def _load_go_ratios(path: Path) -> dict[str, float]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {str(k): float(v.get("go_ratio", float("nan")))
            for k, v in raw["families"].items()}


def load_labels(labels_dir: Path) -> pd.DataFrame:
    parts = sorted(labels_dir.glob("*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no label parquet under {labels_dir}")
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    # entry/sl kept for the cost mirror (attach_costs_to_labels); r_multiple/t1_ts
    # for the per-side outcome attach; y for the cost-ok/base accounting.
    df = df[["contract_id", "day", "y", "r_multiple", "t1_ts", "entry", "sl"]].copy()
    df["day"] = pd.to_datetime(df["day"], errors="coerce").dt.strftime("%Y-%m-%d")
    df["contract_id"] = df["contract_id"].astype(str)
    return df


def pair_frame(pool: pd.DataFrame) -> pd.DataFrame:
    """Long x short pairs on (contract_id, day); test excluded (mirrors
    decomp_diag) and restricted to control-cell admitted rows (adm_30 == 1 on
    both sides) — the frozen-label population that carries c_R costs."""
    d = pool[pool["segment"] != "test"].copy()
    key = ["contract_id", "day"]
    lg = d[(d["side"] > 0) & (d["adm_30"] == 1)].set_index(key)
    sh = d[(d["side"] < 0) & (d["adm_30"] == 1)].set_index(key)
    pair = lg.join(sh, lsuffix="_L", rsuffix="_S", how="inner")
    day_idx = pd.DatetimeIndex(pair.index.get_level_values("day"))
    pair["_day"] = day_idx.as_unit("ns").to_numpy()
    return pair.reset_index()


def cell_mask(pair: pd.DataFrame) -> dict[str, np.ndarray]:
    """Control-cell masks (mirror decomp_diag._cell_mask) for 1.0/1.65/H30."""
    adm = (pair[f"adm_{H}_L"].to_numpy() == 1) & (pair[f"adm_{H}_S"].to_numpy() == 1)
    tp_l = pair[f"tp_{K_TP:.2f}_L"].to_numpy(dtype=int)
    sl_l = pair[f"sl_{K_SL:.2f}_L"].to_numpy(dtype=int)
    tp_s = pair[f"tp_{K_TP:.2f}_S"].to_numpy(dtype=int)
    sl_s = pair[f"sl_{K_SL:.2f}_S"].to_numpy(dtype=int)
    yl = (tp_l <= H) & (sl_l > tp_l)
    ys = (tp_s <= H) & (sl_s > tp_s)
    travel = (tp_l <= H) | (tp_s <= H)
    either = yl | ys
    return {
        "adm": adm, "y_long": yl, "y_short": ys, "travel": travel,
        "either": either, "chop": travel & ~either, "none": ~travel,
        "both": yl & ys,
    }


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
    asset_col = "asset_L" if "asset_L" in out.columns else "asset"
    sec2asset = dict(zip(front["secid"].astype(str), front["asset"].astype(str)))
    for c, a in zip(out["contract_id"], out[asset_col]):
        sec2asset.setdefault(str(c), str(a))
    long_cost = attach_costs_to_labels(long_full, sec2asset, families, go_ratios,
                                       cost_model)
    cost_map = long_cost[["contract_id", "day", "c_R", "c_R_cash"]].copy()
    cost_map["contract_id"] = cost_map["contract_id"].astype(str)
    cost_map["day"] = pd.to_datetime(cost_map["day"], errors="coerce").dt.normalize().dt.as_unit("ns")
    out["day"] = pd.to_datetime(out["day"], errors="coerce").dt.normalize().dt.as_unit("ns")
    cost_map = cost_map.drop_duplicates(subset=["contract_id", "day"])
    out = out.merge(cost_map, on=["contract_id", "day"], how="left")
    n_missing = int(out["c_R"].isna().sum())
    if n_missing:
        raise ValueError(f"{n_missing} pairs lack c_R (cost attach must be total)")
    return out


def attach_outcomes(pairs: pd.DataFrame, long_lab: pd.DataFrame,
                    short_lab: pd.DataFrame) -> pd.DataFrame:
    """Per-side r_multiple / t1_ts onto pairs (left join; NaN for uncovered)."""
    out = pairs.copy()
    out["_day_s"] = pd.DatetimeIndex(pd.to_datetime(out["_day"], errors="coerce")).strftime("%Y-%m-%d")
    out["contract_id"] = out["contract_id"].astype(str)

    def lab(sel: pd.DataFrame, side: str) -> pd.DataFrame:
        df = sel[["contract_id", "day", "r_multiple", "t1_ts"]].rename(
            columns={"day": "_day_s", "r_multiple": f"r_{side}",
                     "t1_ts": f"t1_ts_{side}"})
        df["_day_s"] = pd.to_datetime(df["_day_s"], errors="coerce").dt.strftime("%Y-%m-%d")
        df["contract_id"] = df["contract_id"].astype(str)
        return df.drop_duplicates(subset=["contract_id", "_day_s"])

    out = out.merge(lab(long_lab, "long"), on=["contract_id", "_day_s"], how="left")
    out = out.merge(lab(short_lab, "short"), on=["contract_id", "_day_s"], how="left")
    return out


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def run_judge_cli(pred_path: Path, run_id: str, out_dir: Path,
                  cluster_calendar: Path) -> Path:
    cmd = [
        sys.executable, str(ROOT / "scripts" / "eval_harness.py"),
        "--pred", str(pred_path),
        "--segment", "val",
        "--protocol", "threshold",
        "--max-trades-per-month", "10",
        "--cost-r-max", "0.10",
        "--holding-ts-col", "t1_ts",
        "--cluster-calendar", str(cluster_calendar),
        "--out", str(out_dir),
        "--run-id", f"race-{run_id}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"judge CLI failed:\n{proc.stdout}\n{proc.stderr}")
    return out_dir / f"eval-race-{run_id}-val.json"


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
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    cfg_yaml = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    race_kw = dict(cfg_yaml["race"])
    if args.device is not None:
        race_kw["device"] = str(args.device)
    cfg = RaceConfig(**race_kw)
    inputs = cfg_yaml["inputs"]

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or ("W2RACE-" + pd.Timestamp.utcnow().strftime("%Y%m%d-%H%M%S"))

    # ---- load raw inputs ----
    pool = pd.read_parquet(ROOT / inputs["pool"])
    f4 = pd.read_parquet(ROOT / inputs["f4"])
    front = pd.read_parquet(ROOT / inputs["front"])
    long_full = load_labels(ROOT / inputs["long_labels"])
    short_full = load_labels(ROOT / inputs["short_labels"])

    # ---- pairs + control-cell masks (test excluded by pair_frame) ----
    pairs = pair_frame(pool)
    if (pd.to_datetime(pairs["day"]) > pd.Timestamp(VAL_END)).any():
        raise ValueError(f"pair frame contains rows with day > {VAL_END} (test must not be read)")
    m = cell_mask(pairs)
    for k, v in m.items():
        m[k] = np.asarray(v, dtype=bool)
    d_y = m["y_long"].astype(int) - m["y_short"].astype(int)
    T = np.abs(d_y) > 0.0
    seg = pairs["segment_L"].astype(str).to_numpy()
    train_mask = seg == "train"
    val_mask = seg == "val"

    pairs["d_y"] = d_y.astype(float)
    pairs["y_long"] = m["y_long"].astype(int)
    pairs["y_short"] = m["y_short"].astype(int)
    m3 = m3_counts(day=pairs["_day"], dy=d_y, either=m["either"], chop=m["chop"],
                   none_=m["none"], both=m["both"], seg=seg)
    # row-population construction check (reproduces the pinned M3 both-censored 10:
    # all train+val adm rows; ties on val T-rows are definitional 0)
    adm_r = m["adm"] & (seg != "test")
    n_tie_rows = int(((pairs["tp_1.00_L"].to_numpy(dtype=int)
                       == pairs["sl_1.00_L"].to_numpy(dtype=int)) & adm_r).sum())
    n_bothcens_rows = int(
        ((pairs["tp_1.00_L"].to_numpy(dtype=int) > OBS_LIMIT)
         & (pairs["sl_1.00_L"].to_numpy(dtype=int) > OBS_LIMIT) & adm_r).sum())
    m3["n_tie_rows_tv_adm"] = n_tie_rows
    m3["n_bothcens_rows_tv_adm"] = n_bothcens_rows

    # ---- costs (c_R / c_R_cash) + per-side outcomes ----
    families = _load_families(ROOT / inputs["families"])
    go_ratios = _load_go_ratios(ROOT / inputs["families"])
    cost_model = CostModel(CostsConfig.from_yaml())
    pairs = attach_costs_to_pairs(pairs, long_full, front, families, go_ratios,
                                  cost_model)
    pairs = attach_outcomes(pairs, long_full, short_full)

    # ---- features (MED-6 whitelist + saw) on F4 long rows ----
    feat, final_names = assemble_features(
        pairs, f4, FEATURE_WHITELIST, train_mask=train_mask)
    for c in final_names:
        pairs[c] = pd.to_numeric(feat[c], errors="coerce").to_numpy(dtype=float)
    check_whitelist(final_names)
    covered = pairs[final_names].notna().any(axis=1).to_numpy(bool)

    # ---- population asserts ----
    if not covered[train_mask & T].all():
        raise ValueError("some train T-rows lack F4 features (must be total)")
    if not covered[val_mask & T].all():
        raise ValueError("some val T-rows lack F4 features (accuracy population incomplete)")
    n_pairs = len(pairs)
    n_covered = int(covered.sum())

    # ---- purged WFCV on train T-rows (MED-8) ----
    tr_T = covered & train_mask & T
    ds = pairs.loc[tr_T, ["day", "d_y", "segment_L"] + final_names].copy()
    # t1_day from t1_ts (max of both sides), needed by wf_cv_folds_v2 purge
    t1a = _dt_ns(pairs["t1_ts_long"].loc[tr_T])
    t1b = _dt_ns(pairs["t1_ts_short"].loc[tr_T])
    t1_max = np.maximum(t1a, t1b)
    ds["t1_day"] = pd.Series(t1_max).dt.strftime("%Y-%m-%d").to_numpy()
    ds["day"] = pd.DatetimeIndex(pd.to_datetime(ds["day"])).normalize()
    ds = ds.rename(columns={"segment_L": "segment"}).reset_index(drop=True)
    wfcv = race_wfcv(ds, cfg, final_names)
    wfcv_sum = wfcv["summary"]

    # ---- final fit + Platt on OOF ----
    dy_tr = T[tr_T]
    fit_df = pairs.loc[tr_T].reset_index(drop=True)
    model = _fit_xgb(fit_df, _side_cfg(cfg), final_names)
    p_raw_full = np.full(n_pairs, np.nan, dtype=np.float64)
    p_raw_full[tr_T] = _predict_xgb(model, fit_df, final_names)
    p_raw_full[covered & (train_mask | val_mask)] = _predict_xgb(
        model, pairs.loc[covered & (train_mask | val_mask)].reset_index(drop=True),
        final_names)

    oof_p = wfcv["oof_p"]
    oof_dy = np.isfinite(oof_p) & T[tr_T]
    if int(oof_dy.sum()) < 30:
        raise ValueError(f"too few OOF train T-rows for calibration: {int(oof_dy.sum())}")
    y_oof = longwin_target(d_y[tr_T].astype(float))[oof_dy]
    cal, cal_info = fit_calibration(oof_p[oof_dy], y_oof,
                                    CalibrationConfig(method="platt"))
    p_cal_full = np.full(n_pairs, np.nan, dtype=np.float64)
    fin_raw = np.isfinite(p_raw_full)
    p_cal_full[fin_raw] = cal.predict(p_raw_full[fin_raw])

    # ---- gate on val T-rows ----
    vt = covered & val_mask & T
    day_vt = pd.DatetimeIndex(pd.to_datetime(pairs["_day"].loc[vt]))
    dy_vt = d_y[vt].astype(float)
    dec_cal = side_decision(p_cal_full[vt], threshold=cfg.decision_threshold)
    pinned = train_majority_side(d_y[tr_T])
    gate = race_gate(day=day_vt, decision=dec_cal, dy=dy_vt,
                     compute_naive=True, pinned_side=pinned, cfg=cfg)
    # naive on the same rows (M2)
    nv = naive_accuracy(pinned, dy_vt)
    dL = dl_bits(gate["accuracy"], nv["accuracy"], cfg.dL_target)
    gate |= {"acc_naive": nv["accuracy"], "naive_pinned_side": nv["pinned_side"],
             "naive_n_rows": nv["n"], "dL": dL["dL"], "dL_ok": dL["dL_ok"]}
    gate |= {"accuracy_ok": bool(gate["accuracy"] >= cfg.accuracy_target),
             "ci_lb_ok": bool(gate["ci_lb"] > cfg.ci_lb_floor),
             "wfcv_n_used": int(wfcv_sum["n_used"]),
             "wfcv_n_pass": int(wfcv_sum["n_pass"]),
             "wfcv_gate_ok": bool(wfcv_sum["gate_ok"]),
             "null_ok": bool(gate["within_day_null_p"] <= cfg.null_p_max)}

    # custom max-cell rule null (MED-8), on the val T-rows feature matrix
    X_vt = pairs.loc[vt, final_names].to_numpy(dtype=float)
    maxcell = maxcell_rule_null(
        X_vt, day=day_vt, decision=dec_cal, d_y=dy_vt,
        dy_mask=np.ones(int(vt.sum()), dtype=bool),
        feature_names=final_names, min_cell_n=cfg.maxcell_min_cell_n,
        n_perm=cfg.maxcell_reps, seed=cfg.maxcell_seed)

    # MED-7 economics (report-only) with measured chosen-side r_multiple
    chosen = np.where(dec_cal == SIDE_SHORT,
                      pd.to_numeric(pairs["r_short"].loc[vt], errors="coerce").to_numpy(dtype=float),
                      pd.to_numeric(pairs["r_long"].loc[vt], errors="coerce").to_numpy(dtype=float))
    econ = economic_summary(acc_model=gate["accuracy"], decision=dec_cal, dy=dy_vt,
                            r_chosen=chosen)

    gate_pass = bool(
        gate["accuracy_ok"] and gate["ci_lb_ok"] and gate["dL_ok"]
        and gate["null_ok"] and gate["wfcv_gate_ok"])
    gate["pass"] = gate_pass

    # ---- judge-ready predictions on covered train+val pairs ----
    judge_df = pairs.loc[covered & (train_mask | val_mask)].reset_index(drop=True)
    judge_df["d_y"] = d_y[covered & (train_mask | val_mask)].astype(float)
    judge_df = judge_df.rename(columns={"segment_L": "segment", "asset_L": "asset"})
    missing = {"contract_id", "day", "segment", "asset", "y_long", "y_short",
               "r_long", "r_short", "t1_ts_long", "t1_ts_short", "c_R", "c_R_cash"}
    miss = missing - set(judge_df.columns)
    if miss:
        raise ValueError(f"judge pairs missing columns: {sorted(miss)}")
    preds = build_side_predictions(
        judge_df, p_raw=p_raw_full[covered & (train_mask | val_mask)],
        p_calibrated=p_cal_full[covered & (train_mask | val_mask)])

    # ---- persist ----
    env = ROOT / "data" / "processed" / "race_predictions" / "v1" / run_id
    env.mkdir(parents=True, exist_ok=True)
    pred_path = env / "predictions.parquet"
    preds.to_parquet(pred_path, index=False)
    pred_sha = _sha256_bytes(pred_path.read_bytes())

    judge_json = run_judge_cli(pred_path, run_id, out_dir, ROOT / inputs["front"])
    judge = json.loads(judge_json.read_text(encoding="utf-8"))

    eh = load_eval_harness_module()
    val_frame = preds[preds["segment"] == "val"].reset_index(drop=True)
    kw = _select_eval_kw()
    stress = {}
    for mult in (1.5, 2.0):
        tmp = val_frame.copy()
        mul = float(mult)
        tmp["c_R"] = tmp["c_R"].to_numpy(dtype=float) * mul
        tmp["c_R_cash"] = tmp["c_R_cash"].to_numpy(dtype=float) * mul
        me = eh.judge_metrics(tmp, **kw)
        stress[f"x{mult:g}"] = {"ev_net": float(me["ev_net"]),
                                "n_selected": int(me["n_selected"]),
                                "rate_per_month": float(me["rate_per_month"])}

    ev_net = float(judge["ev_net"])
    rate = float(judge["rate_per_month"])

    # auxiliary Δt race head (M1, report-only) — long-side race of the control cell
    from nn_robot.data.race_times import race_attributes
    ra = race_attributes(pairs, h=H, obs_limit=OBS_LIMIT,
                         tp_col="tp_1.00_L", sl_col="sl_1.00_L")
    obs = ra["observed"].to_numpy(dtype=bool)
    dt_obs = ra["dt"].to_numpy(dtype=float)
    dt_aux = {
        "n_observed": int((obs & m["adm"]).sum()),
        "n_resolved_T": int(((ra["resolved"].to_numpy(dtype=bool)) & m["adm"]).sum()),
        "dt_mean": float(np.nanmean(dt_obs[m["adm"]])) if m["adm"].any() else float("nan"),
        "dt_median": float(np.nanmedian(dt_obs[m["adm"]])) if m["adm"].any() else float("nan"),
        "note": "sign(dt)==winner is definitional on T-rows (M1); stats only",
    }

    report = {
        "run_id": run_id,
        "git_sha": repo_git_sha(),
        "pred_sha256": pred_sha,
        "val_end": VAL_END,
        "cfg": cfg.model_dump(mode="json"),
        "config_file": str(Path(args.config).relative_to(ROOT)),
        "n_pairs": n_pairs, "n_covered": n_covered,
        "n_train_T": int(tr_T.sum()), "n_val_T": int(vt.sum()),
        "m3": m3,
        "feature_columns": final_names,
        "feature_n": len(final_names),
        "whitelist_blocks": list(cfg_yaml.get("features", {}).get("whitelist_blocks", [])),
        "calibration": cal_info,
        "wfcv": {"oof_rows": int(oof_dy.sum()),
                 "n_used": wfcv_sum["n_used"], "n_pass": wfcv_sum["n_pass"],
                 "fold_accuracies": wfcv_sum["fold_accuracies"],
                 "fold_reasons": wfcv_sum["reasons"]},
        "gate": gate,
        "maxcell_rule_null": {k: maxcell[k] for k in
                              ("observed", "max_cell", "null_mean", "null_std",
                               "null_max", "p", "n_perm", "n_cells", "min_cell_n")},
        "economics_med7": econ,
        "dt_aux": dt_aux,
        "judge": {k: judge[k] for k in (
            "n", "n_days", "n_selected", "rate_per_month", "p_min", "n_cost_ok",
            "n_hits", "precision", "wilson_lb_95", "ev_net", "ev_basis",
            "auc_pr", "auc_pr_calibrated", "always_long", "random", "curve",
            "bootstrap", "holding_source", "cluster_nunique")},
        "judge_json": str(judge_json.relative_to(ROOT)),
        "stress": stress,
        "anchors": {"pooled": 0.3699, "either": 0.7398, "oracle_prec_79": 0.9324,
                    "saw_T_anchor": 0.8421, "pinned_majority_ref": 0.5358},
    }
    report_path = out_dir / f"race-W2-{run_id}.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    md_path = out_dir / f"race-W2-{run_id}.md"
    md_path.write_text(_format_md(report), encoding="utf-8")

    run_json = {"run_id": run_id, "pred_sha256": pred_sha,
                "report_sha256": _sha256_bytes(report_path.read_bytes()),
                "git_sha": report["git_sha"], "cfg": cfg.model_dump(mode="json"),
                "val_end": VAL_END}
    (env / "run.json").write_text(
        json.dumps(run_json, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    (env / "predictions.parquet.sha256").write_text(
        pred_sha + "  predictions.parquet\n", encoding="utf-8")

    g = gate
    print(report_path)
    print("GATE:", "PASS" if gate_pass else "FAIL",
          f"acc={g['accuracy']:.4f} ci_lb={g['ci_lb']:.4f} dL={g['dL']:+.4f} "
          f"(naive {g['acc_naive']:.4f}) null_p={g['within_day_null_p']:.3f} "
          f"wfcv={g['wfcv_n_pass']}/{g['wfcv_n_used']} "
          f"judge_ev={ev_net:+.4f} rate={rate:.2f} "
          f"stress15={stress['x1.5']['ev_net']:+.4f}")
    return 0


def _side_cfg(cfg: RaceConfig):
    """Mapper RaceConfig -> SideSelectorConfig (mirrors race_side._side_cfg)."""
    from nn_robot.models.race_side import _side_cfg as mapper
    return mapper(cfg)


def _format_md(r: dict) -> str:
    g = r["gate"]
    m3 = r["m3"]
    mc = r["maxcell_rule_null"]
    econ = r["economics_med7"]
    j = r["judge"]

    if isinstance(j["always_long"], dict):
        al_str = f"{j['always_long']['precision']:.4f}"
    elif isinstance(j["always_long"], (int, float)):
        al_str = f"{j['always_long']:.4f}"
    else:
        al_str = str(j["always_long"])

    rd = j["random"]
    if isinstance(rd, dict):
        rnd_str = f"{rd['mean']:.4f} ± {rd.get('std', float('nan')):.4f}"
    elif isinstance(rd, (int, float)):
        rnd_str = f"{rd:.4f}"
    else:
        rnd_str = str(rd)

    lines = [
        f"# W2 race side (classifier-primary) — {r['run_id']}",
        "",
        f"- predictions.parquet SHA256: `{r['pred_sha256']}`",
        f"- git SHA: `{r['git_sha']}` · config: `{r['config_file']}`",
        f"- pairs / covered / train-T / val-T: {r['n_pairs']} / {r['n_covered']} / {r['n_train_T']} / {r['n_val_T']}",
        f"- features: {r['feature_n']} ({', '.join([f'{b}' for b in r['whitelist_blocks']])})",
        "",
        "## M3 population (report)",
        "",
        f"- n_T (val T-either) = **{m3['n_T']}**; n_tie = {m3['n_tie']} (definitional), n_cens = {m3['n_cens']}",
        f"- n_excl_neither (chop+none) = {m3['n_excl_neither']}; n_excl_both = {m3['n_excl_both']}",
        f"- row-level train+val adm: n_tie_rows = {m3['n_tie_rows_tv_adm']}, n_bothcens_rows = {m3['n_bothcens_rows_tv_adm']} "
        f"(pinned bcens ref = 10; pinned tie 267 includes the test-only rows — construction check, test not evaluated)",
        "",
        "## Gate (T-20261206-09, amended)",
        "",
        "| criterion | value | target | ok |",
        "|---|---|---|---|",
        f"| accuracy | {g['accuracy']:.4f} | >= 0.53 | {g['accuracy_ok']} |",
        f"| 95% day-CI LB | {g['ci_lb']:.4f} | > 0.50 | {g['ci_lb_ok']} |",
        f"| acc_naive (coin) | {g['acc_naive']:.4f} (side {g['naive_pinned_side']:+d}) | fair 0.5 / pinned ref 0.5358 | — |",
        f"| dL | {g['dL']:+.4f} | >= 0.05 | {g['dL_ok']} |",
        f"| within-day null p | {g['within_day_null_p']:.3f} | <= 0.05 | {g['null_ok']} |",
        f"| WFCV | {g['wfcv_n_pass']}/{g['wfcv_n_used']} | >= 4/5 | {g['wfcv_gate_ok']} |",
        "",
        "## Max-cell rule null (MED-8, custom)",
        "",
        f"- observed max-cell: **{mc['observed']:.4f}** ({mc['max_cell']}); p = {mc['p']:.3f}, "
        f"n_cells = {mc['n_cells']}, null mean {mc['null_mean']:.4f} / max {mc['null_max']:.4f}",
        "",
        "## MED-7 economics (report)",
        "",
        f"- p_composed = {econ['p_composed']:.4f} (T'_saw {econ['t_saw']} x U' {econ['u_prime']:.4f})",
        f"- E[r|win] = {econ['e_r_win']:+.3f}R, E[r|lose] = {econ['e_r_lose']:+.3f}R, "
        f"EV_model_measured = {econ['ev_model_measured_R']:+.4f}R, N_min = {econ['n_min_month']:.1f}/мес",
        "",
        "## Judge (val, threshold, cap 10/мес, c_R<=0.10, t1_ts, cluster=family)",
        "",
        f"- n = {j['n']}, n_selected = {j['n_selected']}, rate = {j['rate_per_month']:.2f}/мес",
        f"- precision = {j['precision']:.4f}, Wilson LB = {j['wilson_lb_95']:.4f}",
        f"- EV_net = {j['ev_net']:+.4f}R, AUC-PR = {j['auc_pr']:.4f}",
        f"- baseline always_long = {al_str}, random@k = {rnd_str}",
        "",
        f"- stress: x1.5 EV = {r['stress']['x1.5']['ev_net']:+.4f}R, x2 EV = {r['stress']['x2']['ev_net']:+.4f}R",
        "",
        f"**VERDICT: {'PASS' if g.get('pass') else 'FAIL'}**",
        "",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
