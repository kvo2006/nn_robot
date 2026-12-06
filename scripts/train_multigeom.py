"""W4 dense touch-grid supervision -- train + decide + judge bridge + ledger.

Reads ``pool.parquet`` (touch_grid 576 geometry cells, already computed by
``first_passage.py``, NOT recomputed) and the F4 feature store.  Trains a
shared MLP encoder with a factorized (k_sl, k_tp, H) head: 5 pinball quantiles
of ``r_multiple`` (diagnostics only) + BCE ``P(y=1)`` per cell.  Purged WFCV 7
folds (purge 7 / embargo 5, by day) is a diagnostic on the control cell;
the final ensemble refits on the full train and predicts train+val (test is
excluded at load and never touched).

Decision (TRIALS W4 protocol, T-20261206-04-A correction):
  ``EV = p*g_win - (1-p)*|g_loss| - c_R``  (train-only g_win/g_loss from the
  ``r_multiple`` distribution; ``c_R = cR_<k_sl>`` counted exactly once --
  the econ ``b_net`` is archive/sanity only).  Eligible cell =
  ``cOk_<k_sl> /\\ adm_<H> /\\ train_n_cost_ok >= 300``; no eligible cell ->
  no-trade.  Judge ranks by EV_hat (``p_raw``), not ``p``; ``t1_ts`` is the
  first-passage exit of the chosen geometry (datetime64[ns]); ``c_R_cash =
  cR_<k_sl>`` (touch-grid has no exit slippage).

Artifacts (``data/processed/models_v4/train_multigeom/v1/<run>``):
  predictions.parquet, run.json, manifest.json; plus
  ``reports/train_multigeom-<run>.{json,md}``, a lift-ledger row and the
  canonical judge reports ``reports/eval-w4-<run>-val.*``.

Usage:
  .\\scripts\\run.ps1 python scripts\\train_multigeom.py --run-id RUN-... \\
      --config configs/train_multigeom.yaml
  (--smoke runs a tiny subset + GPU determinism self-check on seed 0)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nn_robot.backtest.lift_ladder import (
    F_WORKING, add_ledger_row, validate_ledger_row,
)
from nn_robot.backtest.selection_bias import deflated_aupr
from nn_robot.models import multigeom_v1 as mg
from nn_robot.models.gbdt_v2 import PREDICTIONS_SCHEMA_V2

SEG_TRAIN_BOUND = pd.Timestamp("2024-07-26")
SEG_VAL_BOUND = pd.Timestamp("2025-09-26")

DEFAULT_CONFIG = ROOT / "configs" / "train_multigeom.yaml"
VERSION = "v1"
ENV_ROOT = ROOT / "data" / "processed" / "models_v4" / "train_multigeom" / VERSION
ART_ROOT = ROOT / "artifacts" / "multigeom" / VERSION
LOG_ROOT = ROOT / "logs" / "train_multigeom"

log = logging.getLogger("train_multigeom")


# ---------------------------------------------------------------------------
# CLI-level config (the MultiGeomConfig model fields are peeled inside)
# ---------------------------------------------------------------------------


class JudgeSettings(BaseModel):
    segment: str = "val"
    protocol: str = "threshold"
    max_trades_per_month: float = 10.0
    cost_r_max: float = 0.10
    holding: int = 7
    max_positions: int = 3
    score: str = "p_raw"
    holding_ts_col: str = "t1_ts"
    selectivity: float = 0.025


class ControlCell(BaseModel):
    k_sl: float = 1.0
    k_tp: float = 1.65
    h: int = 30


class TrainMultiGeomCli(BaseModel):
    pool: Path
    f4: Path
    econ: Path
    control: ControlCell
    judge: JudgeSettings
    n_trials_deflate: int = 576
    exclude_test: bool = True


# ---------------------------------------------------------------------------
# Small pure helpers (no secrets, no network)
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _assert_close(a: float, b: float, what: str, tol: float = 1e-9) -> None:
    """Fail-fast if two numbers are not equal (guards greed-vs-direct drift)."""
    if not math.isfinite(a) or not math.isfinite(b):
        raise RuntimeError(f"{what}: non-finite comparison {a!r} vs {b!r}")
    if abs(a - b) > tol * max(1.0, abs(a), abs(b)):
        raise RuntimeError(f"{what}: {a!r} != {b!r}")


def gate_dl(precision: float, prec_ctrl_same: float, base: float) -> float:
    """ΔL in *x*-units on the SAME selected rows: (p − p_ctrl)/base.

    Same base, same rows -> pure geometry/rank-skill gain over the frozen
    1.0/1.65/30 control (no geometry-skew credit). NaN when undefined.
    """
    if base <= 0 or not (math.isfinite(precision)
                         and math.isfinite(prec_ctrl_same)):
        return float("nan")
    return (precision - prec_ctrl_same) / base



def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=str(ROOT), check=True)
        return out.stdout.strip()
    except Exception:  # noqa: BLE001 -- best effort
        return "unknown"


def _log_setup(run_id: str) -> None:
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    h = logging.FileHandler(LOG_ROOT / f"{run_id}.log", encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(h)
    root.addHandler(logging.StreamHandler(sys.stdout))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny subset + GPU determinism self-check")
    ap.add_argument("--device", default=None,
                    help="override config device (e.g. cpu for CPU smoke)")
    return ap.parse_args(list(argv) if argv is not None else None)


def _make_run_id() -> str:
    return f"RUN-{pd.Timestamp.now(tz='UTC').strftime('%Y%m%d-%H%M%S')}-w4mg"


# ---------------------------------------------------------------------------
# Data loading / matrix assembly (pure-ish, no test segment)
# ---------------------------------------------------------------------------


def _side_to_pool(side: Any) -> int:
    return 1 if int(side) == 1 else -1


def load_joined(pool_path: Path, f4_path: Path) -> pd.DataFrame:
    """F4 ∩ pool on (contract_id, day, side 0/1 <-> pool ±1); test rows never
    enter (frozen SEG_VAL_BOUND).  Returns the joined frame with F4 features +
    pool grid/asset columns, sorted deterministically.

    F4 ``side`` is {0, 1}; pool ``side`` is {−1, +1}.  The join key uses the
    pool convention on both sides (0 -> -1, 1 -> +1)."""
    pool = pd.read_parquet(pool_path)
    pool["day"] = pd.to_datetime(pool["day"], errors="coerce").dt.normalize()
    pool["contract_id"] = pool["contract_id"].astype(str)
    # test excluded at load -- the judge/test slice is never used as a target
    pool = pool[pool["segment"] != "test"].reset_index(drop=True)
    f4 = pd.read_parquet(f4_path)
    f4["day"] = pd.to_datetime(f4["day"], errors="coerce").dt.normalize()
    f4["contract_id"] = f4["contract_id"].astype(str)
    f4 = f4[f4["split"] != "test"].reset_index(drop=True)
    # canonicalize the join key: pool convention {−1, +1}
    pool["side"] = pool["side"].map(lambda v: _side_to_pool(v)).astype(np.int64)
    f4["side"] = f4["side"].map(lambda v: _side_to_pool(v)).astype(np.int64)
    # F4 is the source of truth for column values: drop pool-side copies of any
    # column the F4 store also carries (else the merge suffix would rename F4
    # FEATURE columns -- e.g. ``atr_pct``, ``k_roll_yield`` -- to ``*_f4`` and
    # drop them from the encoder, breaking the 160-feature contract).
    _f4_owns = set(f4.columns) - {"contract_id", "day", "side"}
    pool = pool.drop(columns=[c for c in _f4_owns if c in pool.columns])
    df = pool.merge(
        f4, on=["contract_id", "day", "side"],
        how="inner", suffixes=("", "_f4"), validate="one_to_one",
    )
    if int(df["day"].max().toordinal()) > int(SEG_VAL_BOUND.toordinal()):
        raise ValueError(
            f"joined frame contains days > SEG_VAL_BOUND {SEG_VAL_BOUND.date()} "
            "-- test slice must never enter; fix the split filter")
    df = df.sort_values(["day", "contract_id", "side"]).reset_index(drop=True)
    return df


def feature_matrix(df: pd.DataFrame, train_mask: np.ndarray,
                   ) -> tuple[np.ndarray, mg.FeatureScaler]:
    """(x, scaler): F4 features standardised with stats fitted on train rows
    only (point-in-time; val/test rows transformed, never fitted)."""
    core = set(mg.F4_CORE_COLUMNS)
    # NOTE: no suffix-filter here. Real F4 features legitimately end in ``_f4``
    # (e.g. ``k_roll_yield_f4``), and load_joined already drops pool-side copies
    # of overlapping columns, so no ``*_f4`` merge artifacts survive.
    cols = [c for c in df.columns if c not in core]
    # grid columns never enter the encoder; keep only F4 feature columns
    grid_cols = set()
    for k in mg.KSL_LEVELS:
        grid_cols |= {f"cR_{k:.2f}", f"cOk_{k:.2f}", f"sl_{k:.2f}"}
    for k in mg.KTP_LEVELS:
        grid_cols.add(f"tp_{k:.2f}")
    for h in mg.H_LEVELS:
        grid_cols.add(f"adm_{h}")
    # pool-wide metadata never enter the encoder; the F4 feature ``atr_pct`` is
    # NOT excluded here (F4 is the source of truth after load_joined dropped the
    # pool-side duplicate).
    grid_cols |= {"asset", "segment", "entry", "horizon", "i",
                  "y_control", "barrier_control", "t1_control"}
    feats = [c for c in cols if c not in grid_cols]
    if len(feats) != 160:
        raise ValueError(
            f"expected 160 F4 feature columns, got {len(feats)} "
            f"(missing/extra: {sorted(set(cols) - set(feats))[:8]})")
    x_all = df[feats].to_numpy(dtype=np.float64)
    tr = np.asarray(train_mask, dtype=bool)
    if len(tr) != len(df):
        raise ValueError("train_mask must align with df rows")
    scaler = mg.FeatureScaler(include_na_flags=True)
    scaler.fit(x_all[tr], feats)
    return scaler.transform(x_all), scaler


def grid_matrices(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(n, C) c_ok / c_r / adm matrices (per-cell, from pool grid columns)."""
    n = len(df)
    C = mg.N_CELLS
    c_ok = np.zeros((n, C), dtype=bool)
    c_r = np.zeros((n, C), dtype=np.float64)
    adm = np.zeros((n, C), dtype=bool)
    for ksl in mg.KSL_LEVELS:
        ok = df[f"cOk_{ksl:.2f}"].to_numpy(dtype=bool)
        cr = df[f"cR_{ksl:.2f}"].to_numpy(dtype=float)
        for ktp in mg.KTP_LEVELS:
            for h in mg.H_LEVELS:
                c = mg.cell_index(float(ksl), float(ktp), int(h))
                c_ok[:, c] = ok
                c_r[:, c] = cr
                adm[:, c] = df[f"adm_{h}"].to_numpy(dtype=bool)
    return c_ok, c_r, adm


# ---------------------------------------------------------------------------
# Predictions frame (judge contract)
# ---------------------------------------------------------------------------


def _rank_pct(score: np.ndarray) -> np.ndarray:
    """Monotone (0, 1) transform of the EV score for the p_calibrated column
    (judge ranks by p_raw = EV; p_calibrated only needs to be within [0, 1])."""
    s = np.asarray(score, dtype=float)
    order = np.argsort(np.argsort(s, kind="stable"), kind="stable")
    return (order + 0.5) / max(len(s), 1)


def build_predictions(
    df: pd.DataFrame,
    dense: mg.DenseTargets,
    t1_ns_mat: np.ndarray,
    c_r: np.ndarray,
    dec: mg.DecisionResult,
    per_seed_ev: list[np.ndarray],
    seeds: tuple[int, ...],
    control_cell: int,
) -> pd.DataFrame:
    """Marketable rows (chosen cell >= 0) -> judge frame with
    ``PREDICTIONS_SCHEMA_V2`` + ``t1_ts`` + ``c_R_cash`` + ``p_seed_<i>`` +
    ``y_control`` (frozen 1.0/1.65/30 labels per row; for the same-rows
    ``dL`` gate base, TRIALS W4 #7 amend)."""
    rows = np.flatnonzero(dec.cell >= 0)
    cells = dec.cell[rows]
    out = pd.DataFrame({
        "contract_id": df["contract_id"].iloc[rows].to_numpy(dtype=object),
        "day": df["day"].iloc[rows].to_numpy(dtype="datetime64[ns]"),
        "segment": df["split"].iloc[rows].to_numpy(dtype=object),
        "p_calibrated": _rank_pct(dec.ev[rows]),
        "p_raw": dec.ev[rows].astype(np.float64),
        "y": dense.y[rows, cells].astype(np.int64),
        "r_multiple": dense.r[rows, cells].astype(np.float32),
        "c_R": c_r[rows, cells].astype(np.float64),
        "cluster": df["asset"].iloc[rows].to_numpy(dtype=object),
        "t1_ts": t1_ns_mat[rows, cells].astype("datetime64[ns]"),
        "c_R_cash": c_r[rows, cells].astype(np.float64),
        "y_control": dense.y[rows, control_cell].astype(np.int64),
    })
    ev = np.asarray(dec.ev, dtype=np.float64)
    chosen = dec.cell[rows]
    for s, ev_s in zip(seeds, per_seed_ev):
        out[f"p_seed_{int(s)}"] = ev_s[rows, chosen].astype(np.float64)
    out["day"] = pd.to_datetime(out["day"]).dt.normalize().to_numpy(
        dtype="datetime64[ns]")
    for col in ("y",):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.int64)
    return out[PREDICTIONS_SCHEMA_V2 + ["t1_ts", "c_R_cash", "y_control"] +
               [f"p_seed_{int(s)}" for s in seeds]]


def run_judge_cli(pred_path: Path, run_id: str, out_dir: Path) -> Path:
    js = _CLI.judge
    cmd = [
        sys.executable, str(ROOT / "scripts" / "eval_harness.py"),
        "--pred", str(pred_path),
        "--segment", str(js.segment),
        "--protocol", str(js.protocol),
        "--max-trades-per-month", f"{js.max_trades_per_month:g}",
        "--cost-r-max", f"{js.cost_r_max:g}",
        "--holding-ts-col", str(js.holding_ts_col),
        "--score", str(js.score),
        "--out", str(out_dir),
        "--run-id", f"w4-{run_id}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"judge CLI failed:\n{proc.stdout}\n{proc.stderr}")
    return out_dir / f"eval-w4-{run_id}-val.json"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


_CLI: TrainMultiGeomCli


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    global _CLI
    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))[
        "train_multigeom"]
    model_fields = set(mg.MultiGeomConfig.model_fields)
    cfg = mg.MultiGeomConfig(**{k: v for k, v in raw.items() if k in model_fields})
    if args.device is not None:
        cfg.device = args.device
    _CLI = TrainMultiGeomCli(**{k: v for k, v in raw.items() if k not in model_fields})
    # smoke: reduced-compute overrides (plumbing + determinism proof only; the
    # canonical protocol values in the YAML stay authoritative).
    if args.smoke:
        cfg.max_epochs = min(int(cfg.max_epochs), 4)
        cfg.seeds = tuple(int(s) for s in (cfg.seeds[:2]))
        cfg.walk_forward.folds = 3
        cfg.walk_forward.require_used_folds = 2
        cfg.walk_forward.min_train_fraction = 0.05
        if args.device is None and not torch_cuda():
            cfg.device = "cpu"
    run_id = args.run_id or _make_run_id()
    _log_setup(run_id)
    git_sha = _git_sha()
    log.info("W4 train_multigeom %s git=%s smoke=%s", run_id, git_sha, args.smoke)

    device = mg.resolve_device(cfg.device)  # hard fail-fast when no GPU
    log.info("device=%s cuda_available=%s", device, torch_cuda())

    env = ENV_ROOT / run_id
    env.mkdir(parents=True, exist_ok=True)
    art = ART_ROOT / run_id
    art.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    # ---- data (test excluded at load) ----
    df = load_joined(_CLI.pool, _CLI.f4)
    seg = df["split"].to_numpy(dtype=object)
    train_mask = (seg == "train")
    x, scaler = feature_matrix(df, train_mask)
    dense = mg.build_dense(df)
    c_ok, c_r, adm = grid_matrices(df)
    day_ns = df["day"].to_numpy(dtype="datetime64[ns]")
    cid = df["contract_id"].astype(str).to_numpy(dtype=object)
    n_train, n_total = int(train_mask.sum()), len(df)
    log.info("joined rows=%d (train=%d val=%d), features=%d, cells=%d",
             n_total, n_train, int(n_total - n_train), x.shape[1], mg.N_CELLS)

    calendar = mg.contract_calendar(df)
    t1_ns = mg.t1_matrix(dense, day_ns, cid, calendar)
    control_cell = mg.cell_index(_CLI.control.k_sl, _CLI.control.k_tp,
                                 int(_CLI.control.h))
    r = dense.r.astype(np.float32)
    y = dense.y.astype(np.float32)

    stats = mg.cell_stats_train(dense, train_mask, c_ok)
    n_elig_cells = int((stats.n_cost_ok >= cfg.min_cell_train_n_cost_ok).sum())
    log.info("cells with train_n_cost_ok>=%d: %d/%d",
             cfg.min_cell_train_n_cost_ok, n_elig_cells, mg.N_CELLS)

    # ---- weights (au * cls_w, purged-train only, per cell) ----
    w = mg.cell_weights(dense, train_mask, day_ns, t1_ns)
    w = np.where(w == 0.0, 0.0, w)  # keep zeros explicit

    # ---- WFCV diagnostic (control cell) ----
    wfcv = mg.run_wfcv_diagnostic(
        x, w, r, y, np.flatnonzero(train_mask), day_ns,
        t1_ns[:, control_cell], cfg, device, control_cell)
    log.info("WFCV diagnostic PR-AUC per seed=%s (folds %d/%d)",
             [f"{v:.4f}" for v in wfcv.aucpr_per_seed],
             wfcv.used_folds, wfcv.n_folds)

    # ---- final ensemble refit on full train ----
    per_seed_p = mg.fit_refit_ensemble(
        x, w, r, y, np.flatnonzero(train_mask), cfg, device)
    p_mean = np.mean(np.stack(per_seed_p), axis=0)

    # ---- decision (argmax EV; no double cost count) ----
    dec = mg.decide_cells(p_mean, stats, c_r, c_ok, adm,
                          min_train_n=cfg.min_cell_train_n_cost_ok)
    per_seed_ev = [mg.ev_matrix(p, stats, c_r, c_ok, adm) for p in per_seed_p]
    n_no_trade = int((dec.cell < 0).sum())
    log.info("decision: marketable rows=%d no-trade=%d",
             int(n_total - n_no_trade), n_no_trade)

    # ---- predictions frame ----
    preds = build_predictions(
        df, dense, t1_ns, c_r, dec, per_seed_ev, tuple(cfg.seeds),
        control_cell)
    pred_path = env / "predictions.parquet"
    preds.to_parquet(pred_path, index=False)
    pred_sha = _file_sha256(pred_path)
    log.info("predictions.parquet sha256=%s rows=%d", pred_sha, len(preds))

    # ---- deterministic refit self-check (GPU smoke) ----
    if args.smoke:
        set_det = mg.set_determinism
        p0 = per_seed_p[0]
        mg.set_determinism(int(cfg.seeds[0]))
        m0 = mg.build_model(x.shape[1], cfg)
        m0 = mg.fit_single(m0, x, w, r, y,
                           np.flatnonzero(train_mask), cfg, device)
        p0b = mg.predict_p(m0, x, cfg, device)
        assert np.array_equal(p0, p0b), "determinism self-check FAILED"
        log.info("GPU determinism self-check OK (seed %s)", cfg.seeds[0])

    # ---- judge (canonical CLI val) + stress + gates ----
    judge_json = run_judge_cli(pred_path, run_id, args.out)
    judge = json.loads(judge_json.read_text(encoding="utf-8"))

    eh = load_eval_harness_module()
    val_frame = preds[preds["segment"] == "val"].reset_index(drop=True)
    kw = dict(selectivity=_CLI.judge.selectivity, cost_r_max=_CLI.judge.cost_r_max,
              holding=_CLI.judge.holding, max_positions=_CLI.judge.max_positions,
              score_col=_CLI.judge.score, protocol=_CLI.judge.protocol,
              max_rate=_CLI.judge.max_trades_per_month,
              holding_ts_col=_CLI.judge.holding_ts_col)
    stress: dict[str, Any] = {}
    for mult in (1.5, 2.0):
        tmp = val_frame.copy()
        tmp["c_R"] = tmp["c_R"].to_numpy(dtype=float) * mult
        tmp["c_R_cash"] = tmp["c_R_cash"].to_numpy(dtype=float) * mult
        m = eh.judge_metrics(tmp, **kw)
        stress[f"x{mult:g}"] = {
            "ev_net": float(m["ev_net"]),
            "n_selected": int(m["n_selected"]),
            "rate_per_month": float(m["rate_per_month"]),
            "precision": float(m["precision"]),
        }

    # gate bases on the SAME W4 rows (TRIALS W4 #7 amend 2026-12-06: dL in
    # *x*-units, control on the SAME selected rows -> no geometry-skew credit).
    # base_always_long = judge always_long precision (occupancy base of the
    # chosen-cell y over cost-ok val rows); control = frozen 1.0/1.65/30 labels
    # (y_control) evaluated on the model's own selected trades.
    val_market = preds[preds["segment"] == "val"].reset_index(drop=True)
    base_always_long = float(judge["always_long"]["precision"])  # occupancy base
    ctrl_elig = (c_ok[seg == "val"] & adm[seg == "val"])
    ctrl_mask = ctrl_elig[:, control_cell]
    y_ctrl = dense.y[seg == "val", control_cell]
    ctrl_base = (
        float(y_ctrl[ctrl_mask].mean()) if int(ctrl_mask.sum()) > 0
        else float("nan"))          # frozen-geometry base (diagnostic only)
    precision = float(judge["precision"])
    lift = precision / base_always_long if base_always_long > 0 else float("nan")
    # direct module call == CLI (identical kwargs); returns the canonical
    # selected set which carries y_control for the same-rows dL gate.
    mcan = eh.judge_metrics(
        val_frame.sort_values(["day", "contract_id"]).reset_index(drop=True),
        **kw)
    _assert_close(float(mcan["precision"]), float(judge["precision"]),
                  what="judge direct-vs-CLI precision")
    msel = mcan["selected"]
    if len(msel):
        prec_ctrl_same = float(
            pd.to_numeric(msel["y_control"], errors="coerce").mean())
    else:
        prec_ctrl_same = float("nan")
    l_ctrl = (prec_ctrl_same / base_always_long
              if base_always_long > 0 else float("nan"))
    d_lift = gate_dl(precision, prec_ctrl_same, base_always_long)
    ev_ci = judge.get("ev_ci_95")
    ev_ci_ok = bool(ev_ci and len(ev_ci) == 2 and ev_ci[0] > 0.0)
    stress_ok = bool(stress.get("x1.5", {}).get("ev_net", float("-inf")) > 0.0)

    deflat = deflated_aupr(float(judge["auc_pr"]),
                           int(_CLI.n_trials_deflate))
    gate = (lift >= 1.25 or d_lift >= 0.12) and ev_ci_ok and stress_ok
    state = "PASS" if gate else "FAIL"
    log.info("judge precision=%.4f base=%.4f L=%.4f dL=%.4f (%s)",
             precision, base_always_long, lift, d_lift, state)

    # ---- ledger row (never mutated by a smoke run) ----
    row = {
        "wave": "W4", "channel": "multigeom-576", "seg": "val",
        "base": base_always_long, "lift": lift, "d_lift": d_lift,
        "prec_ctrl_same": prec_ctrl_same, "L_ctrl": l_ctrl,
        "ci": judge.get("precision_ci_95"), "null_p": float(deflat["p_beat_max"]),
        "wfcv": f"{wfcv.used_folds}/{wfcv.n_folds}",
        "by_year": f"{int(judge.get('n_days', 0))}d",
        "ev": float(judge["ev_net"]), "ev_ci": ev_ci,
        "f": F_WORKING, "rate": float(judge["rate_per_month"]),
        "state": state,
    }
    if not args.smoke:
        validate_ledger_row(row)
        ledger_rows = add_ledger_row(_load_ledger(), row)
        _save_ledger(ledger_rows)
        (args.out / "lift-ledger.md").write_text(
            render_ledger_md(ledger_rows), encoding="utf-8")

    # ---- run.json / manifest / report ----
    res = {
        "run_id": run_id, "git_sha": git_sha, "smoke": bool(args.smoke),
        "device": str(device), "config": cfg.model_dump(mode="json"),
        "pred_sha256": pred_sha,
        "rows": {"train": n_train, "val": int(n_total - n_train), "total": n_total},
        "cells": {"n": mg.N_CELLS, "n_eligible_cells": int(n_elig_cells),
                  "control": {"cell": int(control_cell), "k_sl": _CLI.control.k_sl,
                              "k_tp": _CLI.control.k_tp, "h": _CLI.control.h}},
        "decision": {"n_marketable": int(n_total - n_no_trade),
                     "n_no_trade": int(n_no_trade)},
        "wfcv": {"aupr_per_seed": wfcv.aucpr_per_seed,
                 "used_folds": wfcv.used_folds, "n_folds": wfcv.n_folds,
                 "fold_info": wfcv.fold_info},
        "judge": judge,
        "stress": stress,
        "bases": {"base_always_long": base_always_long,
                  "control_base": ctrl_base, "prec_ctrl_same": prec_ctrl_same,
                  "L_control": l_ctrl, "L": lift, "dL": d_lift},
        "deflated_aupr": deflat,
        "gate": {"pass": bool(gate), "lift_ge_1_25": bool(lift >= 1.25),
                 "dlift_ge_0_12": bool(d_lift >= 0.12), "ev_ci_pos": ev_ci_ok,
                 "stress_x1_5_pos": stress_ok},
        "ledger": row,
    }
    (env / "run.json").write_text(json.dumps(res, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
    manifest = {"run_id": run_id, "git_sha": git_sha,
                "sha256": {p.name: _file_sha256(p)
                           for p in [pred_path, env / "run.json"]}}
    (env / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    (env / "scaler_stats.json").write_text(
        json.dumps({"n_features": int(x.shape[1]),
                    "n_na_flags": int(int(cfg.include_na_flags) * x.shape[1] // 2)}),
        encoding="utf-8")

    rep = args.out / f"train_multigeom-{run_id}.json"
    rep.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / f"train_multigeom-{run_id}.md").write_text(
        render_report(args.out, run_id, res), encoding="utf-8")
    log.info("report=%s", rep)
    return 0


# ---------------------------------------------------------------------------
# ledger + report plumbing
# ---------------------------------------------------------------------------


def load_eval_harness_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "eval_harness_cli", ROOT / "scripts" / "eval_harness.py")
    if spec is None or spec.loader is None:
        raise ImportError("cannot load scripts/eval_harness.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def torch_cuda() -> bool:
    import torch
    return bool(torch.cuda.is_available())


def _load_ledger() -> list[dict[str, Any]]:
    p = ROOT / "reports" / "lift-ledger.json"
    if not p.is_file():
        return []
    return json.loads(p.read_text(encoding="utf-8"))


def _save_ledger(rows: list[dict[str, Any]]) -> None:
    (ROOT / "reports" / "lift-ledger.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


def render_ledger_md(rows: list[dict[str, Any]]) -> str:
    lines = ["# Lift-ledger — траектория к 9 %/квартал (PLAN-20261206 W1)",
             "", "Read-only: test (day > 2025-09-26) не читается.",
             "", "| wave | channel | seg | base | lift | null_p | ev | ev_ci | state |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r.get('wave', '')} | {r.get('channel', '')} | "
                     f"{r.get('seg', '')} | {r.get('base', '')} | "
                     f"{r.get('lift', '')} | {r.get('null_p', '')} | "
                     f"{r.get('ev', '')} | {r.get('ev_ci', '')} | "
                     f"{r.get('state', '')} |")
    return "\n".join(lines) + "\n"


def render_report(out_dir: Path, run_id: str, res: dict[str, Any]) -> str:
    g = res["gate"]
    j = res["judge"]
    b = res["bases"]
    lines = [
        f"# W4 train_multigeom — {run_id}",
        "",
        f"- git_sha: `{res['git_sha']}`; device `{res['device']}`; smoke `{res['smoke']}`",
        f"- rows train/val: {res['rows']['train']} / {res['rows']['val']} "
        f"({res['rows']['total']}); marketable {res['decision']['n_marketable']} "
        f"/ no-trade {res['decision']['n_no_trade']}",
        f"- features {res['config']['hidden_dims']} -> embed "
        f"{res['config']['embedding_dim']}, cells {res['cells']['n']}; "
        f"eligible(train_n_cost_ok>=300) {res['cells']['n_eligible_cells']}",
        f"- WFCV PR-AUC (control cell) per seed: "
        f"{[f'{v:.4f}' for v in res['wfcv']['aupr_per_seed']]} "
        f"(folds {res['wfcv']['used_folds']}/{res['wfcv']['n_folds']})",
        f"- judge val: precision **{j['precision']:.4f}** "
        f"(CI {j.get('precision_ci_95')}), AUC-PR {j['auc_pr']:.4f}, "
        f"EV_net {j['ev_net']:.4f} (CI {j.get('ev_ci_95')}), "
        f"rate {j['rate_per_month']:.2f}/mo, n_selected {j['n_selected']}",
        f"- bases (same W4 rows): always_long {b['base_always_long']:.4f}, "
        f"control_base(1.0/1.65/30) {b['control_base']:.4f}, "
        f"prec_ctrl_same(selected) {b['prec_ctrl_same']:.4f} -> "
        f"**L = {b['L']:.4f}, L_ctrl(same rows) = {b['L_control']:.4f}, "
        f"dL = {b['dL']:+.4f}**",
        f"- stress: x1.5 EV {res['stress'].get('x1.5', {}).get('ev_net')}, "
        f"x2 EV {res['stress'].get('x2', {}).get('ev_net')}",
        f"- deflated AUPR (N={res['deflated_aupr'].get('n_trials')}): "
        f"E[max|null] {res['deflated_aupr'].get('e_max_null')}, "
        f"p_beat_max {res['deflated_aupr'].get('p_beat_max')}",
        f"- gate: PASS={g['pass']} "
        f"(L>=1.25 {g['lift_ge_1_25']} / dL>=0.12 {g['dlift_ge_0_12']}, "
        f"ev_ci_pos {g['ev_ci_pos']}, stress_x1_5_pos {g['stress_x1_5_pos']})",
        f"- predictions sha256: `{res['pred_sha256']}`",
        "",
        "## Репродукция",
        f"```\n.\\\\scripts\\\\run.ps1 python scripts\\\\train_multigeom.py "
        f"--run-id {run_id} --config configs/train_multigeom.yaml\n```",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
