"""W5 (PLAN-20261206 §5): train three GBDT arms and judge the SG-path lift.

Pre-registered ``T-20261206-05`` (docs/experiments/TRIALS.md W5 block):
path-signature features ``SG`` (27 deterministic features + ``sg_na`` flag) are
tested for an incremental lift over the frozen F4 stack on the FROZEN long
universe (labels_v2 ``RUN-20261203-W02lab-1/long``, ADR-0020).

Arms (GBDT-XGBoost-GPU, ``device: cuda``, ``deterministic_histogram``):
    A   = GBDT(F4, 160)
    B   = GBDT(F4 + SG, 160 + 27 + sg_na)
    N_k = GBDT(F4 + SG_shuf_k)         k = 1..K (seeds 2026120601..2026120621)

``SG_shuf_k`` is the same-SG-schema shuffled path (``sg_shuf_<seed>.parquet``);
the N_k arm therefore swaps the canonical SG feature VALUES for the shuffled
ones and fits on the same F4+SG feature blocks (TRIALS W5 ¶4: null is about the
order of the *own* path; ``X_final``/``V_final`` are order-invariant by design).

Protocol per arm: purged WFCV 7 / purge 7 / embargo 5 (``wf_cv_folds_v2``; fold
0 = warm-up, >= 6 used), final fit on full train, val ``p_raw`` (no calibration
-- the judge ranks by ``p_raw``, ``DEFAULT_SCORE_COL``).

Judge: canonical ``scripts/eval_harness.py`` (subprocess on B, in-process
``judge_metrics`` with the same kwargs for A / N_k / stress ×1.5 ×2).

Gate (T-20261206-05, pre-registered):
    base = judge always_long precision on val (occupancy base)
    L_A = prec_A / base,  L_B = prec_B / base,  ΔL = L_B − L_A   (×-units)
    p    = (1 + #{k : prec(N_k) >= prec(B)}) / (K + 1)
    wfcv_ok = B PR-AUC > A PR-AUC in >= 4/6 used WFCV folds
    PASS  ⇔  ΔL >= +0.07  ∧  p <= 0.05  ∧  wfcv_ok

Test (day > 2025-09-26) is NEVER read: hard-dropped at load + fail-fast assert
``day.max() <= 2025-09-26``. Frozen labels / F4 / SG / 1m are read-only and
never rebuilt here (the SG + shuffled files are built by
``scripts/build_signature_features.py``, a separate task).

Outputs (non-smoke):
    data/processed/w5_predictions/v1/<run>/predictions_{A,B}.parquet (+ run.json)
    reports/eval-w5-<run>-val.{json,md,...}      (canonical judge CLI on B)
    reports/w5-sig-<run>.{json,md}               (gate + stress + verdict)
    reports/lift-ledger.json                     (row, channel sig-path)

``--smoke``: deterministic synthetic CPU fixture (no SG files needed), no
ledger, no artifact writes, prints only.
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
from nn_robot.backtest.lift_ladder import F_WORKING, add_ledger_row
from nn_robot.data.transport import repo_git_sha
from nn_robot.models.sig_v1 import (
    SG_FEATURE_COLUMNS,
    SG_NA_FLAG,
    SigTrainConfig,
    build_judge_frame,
    drop_test_rows,
    f4_feature_columns,
    fit_xgb,
    lift_metrics,
    null_p_from_precisions,
    predict_xgb,
    select_judge_kw,
    sg_feature_columns,
    wfcv_arm,
    wfcv_gate,
)

DEFAULT_CONFIG = ROOT / "configs" / "train_w5.yaml"
LEDGER_DEFAULT = ROOT / "reports" / "lift-ledger.json"


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _dt_ns(series) -> np.ndarray:
    idx = pd.DatetimeIndex(pd.to_datetime(series, errors="coerce"))
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.normalize().to_numpy(dtype="datetime64[ns]")


# ---------------------------------------------------------------------------
# Load (non-smoke; real frozen data, read-only)
# ---------------------------------------------------------------------------


def _load_families(path: Path) -> dict[str, tuple[float, float]]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    out: dict[str, tuple[float, float]] = {}
    for k, v in raw["families"].items():
        out[str(k)] = (float(v["mpp"]), float(v["fee"]))
    return out


def _load_go_ratios(path: Path) -> dict[str, float]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {str(k): float(v.get("go_ratio", float("nan")))
            for k, v in raw["families"].items()}


def missing_sg_rows(
    frame: pd.DataFrame,
    sg_feats: list[str],
    sg_na_flag: str,
) -> pd.Series:
    """Rows that are all-NaN across SG features AND not flagged as thin.

    Thin days (min_bars < threshold) legitimately carry all-NaN SG features but
    keep the row with ``sg_na == 1`` (TRIALS W5 item 2); only unflagged all-NaN
    rows indicate an SG/long alignment leak. Pure, testable.
    """
    all_na = frame[sg_feats].isna().all(axis=1)
    flagged = pd.Series(frame[sg_na_flag].fillna(0).astype(int) == 1,
                        index=frame.index)
    return all_na & ~flagged


def drop_label_collisions(labels: pd.DataFrame, long: pd.DataFrame) -> pd.DataFrame:
    """Drop label copies of columns F4 also carries so a later merge keeps F4's
    plain feature names (no ``_x``/``_y`` suffix landmine).

    F4's long subset carries byte-identical copies of the label target columns
    (verified 2026-12-06, 12 940/12 940) and ``atr_pct`` is at the same time an
    F4 FEATURE. ``side`` is superseded by long's constant 0 and is not equality-
    checked. Mismatched copies -> hard ValueError (data-integrity). Pure.
    """
    collide = [c for c in ("atr_pct", "barrier", "r_multiple", "y", "side")
               if c in labels.columns and c in long.columns]
    if not collide:
        return labels
    _id = labels.merge(
        long[["contract_id", "day", *collide]],
        on=["contract_id", "day"], how="inner", suffixes=("_L", "_F"))
    bad = [c for c in collide if c != "side"
           and not _id[c + "_L"].equals(_id[c + "_F"])]
    if bad:
        raise ValueError(
            f"F4 long copies differ from label copies on {bad}; "
            "refuse to merge (data-integrity)")
    return labels.drop(columns=collide)


def load_real(
    cfg: SigTrainConfig,
    block: dict,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Load+join frozen long labels / F4 / SG (+shuffled), attach costs, drop test.

    Returns ``(frame, f4_feats, sg_feats)`` where ``frame`` carries the canonical
    SG columns plus, for every null seed, ``shuf_<seed>_<sg_feature>`` columns
    holding the shuffled (same-schema) values that the N_k arm swaps in. Test
    (day > ``val_end``) is hard-dropped here and asserted gone; frozen inputs
    are read-only.
    """
    labels_dir = ROOT / str(block["labels_long"])
    f4_dir = ROOT / str(block["f4_dir"])
    sg_dir = ROOT / str(block["sg_dir"])

    # --- long labels (authoritative t1_ts / entry / sl; y/r_multiple/atr_pct/
    #      barrier come from the F4 store -- verified byte-identical to labels) ---
    parts = sorted(labels_dir.glob("*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no long label parquet under {labels_dir}")
    labels = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    labels["contract_id"] = labels["contract_id"].astype(str)
    labels["day"] = pd.to_datetime(labels["day"], errors="coerce")

    # --- F4 long subset (features only) ---
    f4 = pd.read_parquet(f4_dir / "f4.parquet")
    f4_feats = f4_feature_columns(f4.columns, cfg.expect_f4_features)
    long = f4[f4["side"] == 0].copy()
    long["contract_id"] = long["contract_id"].astype(str)
    long["day"] = pd.to_datetime(long["day"], errors="coerce")

    # F4 carries byte-identical copies of the label target columns (verified
    # 2026-12-06, 12 940/12 940) and ``atr_pct`` is at the same time an F4
    # FEATURE; drop the label copies so the merge keeps F4's plain names --
    # otherwise pandas suffixes them atr_pct_x/_y and ``fit_xgb`` cannot find
    # ``atr_pct``.
    labels = drop_label_collisions(labels, long)

    # y / r_multiple / barrier are label meta (in F4's ``core``, excluded from
    # ``f4_feats``) but frame still needs them: y is the fit target, r_multiple
    # drives the judge. F4's copies are byte-identical to labels, so keep them.
    f4_label_meta = {"y", "r_multiple", "barrier"} & set(long.columns)
    long = long[["contract_id", "day", "split", *f4_feats, *sorted(f4_label_meta)]]

    frame = labels.merge(long, on=["contract_id", "day"], how="left")
    if len(frame) != len(labels) or bool(frame["split"].isna().any()):
        raise ValueError(
            "F4 long subset is not 1:1 with long labels on (contract_id, day)")

    # --- SG block (27 features + sg_na), 1:1 of the SAME rows ---
    sg_path = sg_dir / "sg.parquet"
    if not sg_path.is_file():
        raise FileNotFoundError(
            f"SG block not built yet: {sg_path}. Run "
            "scripts/build_signature_features.py before the W5 canonical run.")
    sg = pd.read_parquet(sg_path)
    sg_feats = sg_feature_columns(sg.columns, cfg.expect_sg_features)
    sgk = ["contract_id", "day", *sg_feats]
    if SG_NA_FLAG not in sg.columns:
        raise ValueError("SG block must carry the sg_na flag column")
    sgk.append(SG_NA_FLAG)
    s2 = sg[sgk].copy()
    s2["contract_id"] = s2["contract_id"].astype(str)
    s2["day"] = pd.to_datetime(s2["day"], errors="coerce")
    pre = len(frame)
    frame = frame.merge(s2, on=["contract_id", "day"], how="left")
    if len(frame) != pre:
        raise ValueError("SG block is not 1:1 with the long universe (row leak)")
    bad = missing_sg_rows(frame, sg_feats, SG_NA_FLAG)
    if int(bad.sum()):
        raise ValueError(
            "some rows lack every SG feature but are NOT flagged sg_na=1 "
            f"({int(bad.sum())} rows; e.g. {[str(k) for k in frame.loc[bad, 'day'].head(3)]}"
            "); the SG block must be 1:1 with the long universe (a thin day "
            "keeps sg_na=1 rows, not drop)")

    # --- shuffled SG nulls: same schema (TRIALS ¶4) stored as shuf_<name> ---
    for seed in cfg.null_seeds:
        spath = sg_dir / f"sg_shuf_{seed}.parquet"
        if not spath.is_file():
            raise FileNotFoundError(
                f"SG shuffled null missing: {spath} (seeds 2026120601..21)")
        sh = pd.read_parquet(spath)
        sh_need = {"contract_id", "day", *sg_feats, SG_NA_FLAG}
        missing = sh_need - set(sh.columns)
        if missing:
            raise ValueError(f"sg_shuf_{seed} missing columns: {sorted(missing)}")
        ren = {c: f"shuf_{seed}_{c}"
               for c in sh_need if c not in ("contract_id", "day")}
        shf = sh[["contract_id", "day", *sg_feats, SG_NA_FLAG]].rename(
            columns=ren).copy()
        shf["contract_id"] = shf["contract_id"].astype(str)
        shf["day"] = pd.to_datetime(shf["day"], errors="coerce")
        pre2 = len(frame)
        frame = frame.merge(shf, on=["contract_id", "day"], how="left")
        if len(frame) != pre2:
            raise ValueError(f"sg_shuf_{seed} is not 1:1 with the long universe")

    # --- costs (single source, ADR-0010/0018) + family cluster ---
    front = pd.read_parquet(ROOT / str(block["front_artifact"]))
    sec2asset = dict(zip(front["secid"].astype(str), front["asset"].astype(str)))
    families = _load_families(ROOT / str(block["families_config"]))
    go_ratios = _load_go_ratios(ROOT / str(block["families_config"]))
    cm = CostModel(CostsConfig.from_yaml())
    frame = attach_costs_to_labels(frame, sec2asset, families, go_ratios, cm)
    if bool(frame["c_R"].isna().any()):
        raise ValueError("attach_costs_to_labels left c_R NaN (must be total)")
    frame["cluster"] = frame["contract_id"].map(sec2asset).astype(str)
    if bool((frame["cluster"] == "nan").any()) or bool(frame["cluster"].isna().any()):
        raise ValueError("some long-universe contract_id is not in the front calendar")

    frame["segment"] = frame["split"].astype(str)
    frame["t1_day"] = pd.to_datetime(
        frame["t1_ts"], errors="coerce").dt.strftime("%Y-%m-%d")
    if bool(frame["t1_day"].isna().any()):
        raise ValueError("some labels have no t1_ts (t1_day must be total)")

    frame = drop_test_rows(frame, cfg.val_end)
    return frame, f4_feats, sg_feats


# ---------------------------------------------------------------------------
# Synthetic smoke fixture (CPU, offline, no ledger, no artifact writes)
# ---------------------------------------------------------------------------


def synthetic_frame(cfg: SigTrainConfig) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Deterministic synthetic universe for ``--smoke`` (mechanics only).

    F4 = 12 raw ``f_*``; SG = deterministic functions of the F4 row (a
    *real* signal, so the harness does its job); shuffled SG = global per-seed
    rotation (fixture -- the correctness of the within-day path shuffle lives
    in the SG builder, not in this harness). ``sg_na`` is always 0.
    """
    rng = np.random.default_rng(20261206)
    fams = {"Si": ["SiH0", "SiM0"], "RI": ["RIH0", "RIM0"],
            "BR": ["BRH0", "BRM0"], "GD": ["GDH0", "GDM0"]}
    contracts = [(c, a) for a, cs in fams.items() for c in cs]
    days = list(pd.bdate_range("2019-01-02", periods=32))
    train_days = set(days[:24])

    rows = []
    for seed_offset, (c, a) in enumerate(contracts):
        for d in days:
            r2 = np.random.default_rng(20261206_000 + seed_offset * 1000
                                       + int(d.toordinal()))
            feat = r2.normal(size=12)
            score = 0.5 * feat[0] + 0.3 * feat[1] + 0.2 * feat[2]
            p = 1.0 / (1.0 + np.exp(-score))
            y = int(r2.random() < p)
            r_multiple = 1.65 if y else -float(abs(r2.uniform(1.0, 1.65)))
            rows.append({
                "contract_id": c, "day": pd.Timestamp(d), "side": 0,
                "split": "train" if d in train_days else "val",
                "y": y, "r_multiple": r_multiple, "barrier": "tp" if y else "sl",
                "hazard": int(y), "entry": 100.0, "sl": 98.0, "tp": 103.3,
                # short horizon: labels resolve inside the (small) synthetic
                # train window so WFCV purge (t1 crossing) keeps train rows
                "t1_ts": pd.Timestamp(d) + pd.tseries.offsets.BDay(3),
                **{f"f_{i}": float(feat[i]) for i in range(12)},
            })
    frame = pd.DataFrame(rows)
    for i, name in enumerate(SG_FEATURE_COLUMNS):
        frame[name] = frame[f"f_{i % 12}"] * (1.0 + 0.01 * i) + 0.001 * i
    frame[SG_NA_FLAG] = 0.0
    n = len(frame)
    for seed in cfg.null_seeds:
        off = int(seed) % max(1, n)
        for name in SG_FEATURE_COLUMNS:
            frame[f"shuf_{seed}_{name}"] = np.roll(
                frame[name].to_numpy(dtype=float), off)
        frame[f"shuf_{seed}_{SG_NA_FLAG}"] = np.roll(
            frame[SG_NA_FLAG].to_numpy(dtype=float), off)

    frame["segment"] = frame["split"].astype(str)
    frame["t1_day"] = pd.to_datetime(frame["t1_ts"]).dt.strftime("%Y-%m-%d")
    frame["cluster"] = frame["contract_id"].map(
        {c: a for (c, a) in contracts}).astype(str)
    frame["c_R"] = 0.06
    frame["c_R_cash"] = 0.03
    frame["cost_ok"] = True
    f4_feats = [f"f_{i}" for i in range(12)]
    sg_feats = list(SG_FEATURE_COLUMNS)
    frame = drop_test_rows(frame, cfg.val_end)
    return frame, f4_feats, sg_feats


# ---------------------------------------------------------------------------
# Judge plumbing (canonical eval_harness)
# ---------------------------------------------------------------------------


def run_judge_cli(pred_path: Path, run_id: str, out_dir: Path) -> Path:
    """Invoke the canonical judge CLI (real artifact) on B's predictions."""
    cmd = [
        sys.executable, str(ROOT / "scripts" / "eval_harness.py"),
        "--pred", str(pred_path),
        "--segment", "val",
        "--protocol", "threshold",
        "--max-trades-per-month", "10",
        "--cost-r-max", "0.10",
        "--holding", "7",
        "--max-positions", "3",
        "--score", "p_raw",
        "--holding-ts-col", "t1_ts",
        "--out", str(out_dir),
        "--run-id", f"w5-{run_id}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(
            f"judge CLI failed (rc={proc.returncode}):\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
    return out_dir / f"eval-w5-{run_id}-val.json"


def load_eval_harness_module():
    spec = importlib.util.spec_from_file_location(
        "eval_harness_cli", ROOT / "scripts" / "eval_harness.py")
    if spec is None or spec.loader is None:
        raise ImportError("cannot load scripts/eval_harness.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Harness (pure w.r.t. data: no persistence, no ledger)
# ---------------------------------------------------------------------------


def run_harness(
    cfg: SigTrainConfig,
    frame: pd.DataFrame,
    f4_feats: list[str],
    sg_feats: list[str],
    *,
    smoke: bool,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Run WFCV, final fits, judge (in-process) and gate on the joined frame.

    Returns ``(report, judge_a, judge_b)`` where ``judge_a``/``judge_b`` are the
    full-frame judge-ready predictions (for the non-smoke artifact + canonical
    CLI, which the caller runs). ``report`` carries every pre-registered metric
    plus the gate verdict; ``smoke`` only affects reporting flags.
    """
    eh = load_eval_harness_module()
    kw = select_judge_kw(cfg)

    train_mask = (frame["segment"] == "train").to_numpy(bool)
    val_mask = (frame["segment"] == "val").to_numpy(bool)
    if int(train_mask.sum()) < 2 or int(val_mask.sum()) < 2:
        raise ValueError("train/val must each have >= 2 rows")

    b_feats = [*f4_feats, *sg_feats, SG_NA_FLAG]

    # ---- purged WFCV for A and B (shared fold geometry) ----
    folds_a = wfcv_arm(frame, cfg, f4_feats)
    folds_b = wfcv_arm(frame, cfg, b_feats)
    n_used_a = int(sum(r.get("used", False) for r in folds_a["folds"]))
    if n_used_a < int(cfg.walk_forward.require_used_folds):
        raise RuntimeError(
            f"WFCV used {n_used_a} folds < require_used_folds "
            f"{cfg.walk_forward.require_used_folds}; check min_train_fraction")
    wfcv = wfcv_gate(folds_a["folds"], folds_b["folds"], cfg)

    # ---- final fits on full train; p_raw over train+val (full-frame p for A/B
    #      is what the artifact + canonical judge CLI consume; val p for the
    #      in-process judge is the same values sliced at the val rows) ----
    tr = frame.loc[train_mask].reset_index(drop=True)
    val = frame.loc[val_mask].reset_index(drop=True)
    model_a = fit_xgb(tr, cfg.xgb, f4_feats)
    model_b = fit_xgb(tr, cfg.xgb, b_feats)
    full = frame.reset_index(drop=True)
    p_full_a = predict_xgb(model_a, full, f4_feats)
    p_full_b = predict_xgb(model_b, full, b_feats)
    p_raw = {
        "A": p_full_a[val_mask],
        "B": p_full_b[val_mask],
    }
    for seed in cfg.null_seeds:
        frame_k = frame.copy()
        for c in sg_feats:                       # swap SG values for shuffled
            frame_k[c] = frame_k[f"shuf_{seed}_{c}"].to_numpy(dtype=float)
        frame_k[SG_NA_FLAG] = frame_k[
            f"shuf_{seed}_{SG_NA_FLAG}"].to_numpy(dtype=float)
        tr_k = frame_k.loc[train_mask].reset_index(drop=True)
        val_k = frame_k.loc[val_mask].reset_index(drop=True)
        model_k = fit_xgb(tr_k, cfg.xgb, b_feats)
        p_raw[f"N_{seed}"] = predict_xgb(model_k, val_k, b_feats)

    # ---- judge-ready frames (full rows) for artifacts + canonical CLI ----
    judge_a = _arm_judge_frame(frame, p_full_a)
    judge_b = _arm_judge_frame(frame, p_full_b)

    # ---- in-process judge for every arm on val (same universe / same base) ----
    val_full = _val_judge_frame(frame)
    precisions: dict[str, float] = {}
    auc_pr: dict[str, float] = {}
    n_selected: dict[str, int] = {}
    jb_val_m: dict | None = None
    for arm, p in p_raw.items():
        m = eh.judge_metrics(_add_score(val_full, p), **kw)
        precisions[arm] = _f(m["precision"])
        auc_pr[arm] = _f(m["auc_pr"])
        n_selected[arm] = int(m["n_selected"])
        if arm == "B":
            jb_val_m = m
    assert jb_val_m is not None
    base = float(jb_val_m["always_long"]["precision"])

    # ---- stress (B, scaled costs) ----
    stress: dict[str, dict] = {}
    jb_val = val_full.copy()
    jb_val["p_raw"] = p_raw["B"]; jb_val["p_calibrated"] = p_raw["B"]
    for mult in (1.5, 2.0):
        tmp = jb_val.copy()
        tmp["c_R"] = tmp["c_R"].to_numpy(dtype=float) * float(mult)
        tmp["c_R_cash"] = tmp["c_R_cash"].to_numpy(dtype=float) * float(mult)
        m = eh.judge_metrics(tmp, **kw)
        stress[f"x{mult:g}"] = {
            "ev_net": float(m["ev_net"]) if m["ev_net"] == m["ev_net"]
            else float("nan"),
            "n_selected": int(m["n_selected"]),
            "rate_per_month": float(m["rate_per_month"]),
        }

    # ---- gate (T-20261206-05) ----
    prec_a = precisions["A"]
    prec_b = precisions["B"]
    lift = lift_metrics(prec_a, prec_b, base)
    nulld = null_p_from_precisions(
        prec_b, [precisions[f"N_{s}"] for s in cfg.null_seeds])
    delta_ok = bool(lift["delta_lift"] >= float(cfg.gate.delta_lift_min))
    null_ok = bool(nulld["p"] <= float(cfg.gate.null_p_max))
    wfcv_ok = bool(wfcv["ok"])
    gate = {
        "delta_lift_min": float(cfg.gate.delta_lift_min),
        "delta_lift": float(lift["delta_lift"]),
        "delta_lift_ok": delta_ok,
        "null_p_max": float(cfg.gate.null_p_max),
        "null_p": float(nulld["p"]),
        "null_n_ge": int(nulld["n_ge"]),
        "null_K": int(nulld["K"]),
        "null_ok": null_ok,
        "wfcv": {k: wfcv[k]
                 for k in ("n_used", "n_pass", "n_used_min", "n_pass_min", "ok")},
        "wfcv_ok": wfcv_ok,
        "pass": bool(delta_ok and null_ok and wfcv_ok),
    }

    # ---- gradient check (honesty: any usable rank signal at all?) ----
    y_v = val["y"].to_numpy(dtype=np.int64) if len(val) else np.array([], dtype=np.int64)
    pr_v = p_raw["B"]
    gradient: dict = {"n_val": int(len(val))}
    if len(val) >= 20 and int((val["y"] == 1).sum()) >= 5:
        gradient["spearman_p_raw_y"] = float(
            pd.Series(pr_v).corr(pd.Series(y_v, dtype=float), method="spearman"))
        try:
            from sklearn.metrics import roc_auc_score
            gradient["roc_auc_p_raw_y"] = float(roc_auc_score(y_v, pr_v))
        except Exception:
            gradient["roc_auc_p_raw_y"] = float("nan")
    else:
        gradient["spearman_p_raw_y"] = float("nan")
        gradient["roc_auc_p_raw_y"] = float("nan")

    # ---- SG coverage ----
    sg_mat = frame[sg_feats].to_numpy(dtype=float)
    na_col = frame[SG_NA_FLAG].to_numpy(dtype=float)
    coverage = {
        "n_rows": int(len(frame)),
        "n_full_finite": int(np.isfinite(sg_mat).all(axis=1).sum()),
        "n_sg_na": int((na_col != 0).sum()),
        "fraction_full_finite": float(np.isfinite(sg_mat).all(axis=1).mean()),
    }

    report = {
        "val_end": cfg.val_end,
        "smoke": bool(smoke),
        "n_rows": {"train": int(train_mask.sum()), "val": int(val_mask.sum())},
        "features": {"f4": len(f4_feats), "sg": len(sg_feats),
                     "b_total": len(b_feats), "null_seeds": list(cfg.null_seeds)},
        "sg_coverage": coverage,
        "wfcv": {k: wfcv[k]
                 for k in ("n_used", "n_pass", "n_used_min", "n_pass_min", "ok")},
        "wfcv_folds": wfcv["folds"],
        "judge_kw": kw | {"max_rate": float(cfg.judge.max_rate)},
        "precisions": {k: float(v) for k, v in precisions.items()},
        "auc_pr": {k: float(v) for k, v in auc_pr.items()},
        "n_selected": {k: int(v) for k, v in n_selected.items()},
        "base_always_long": float(base),
        "lift": {k: float(v) for k, v in lift.items()},
        "null": {k: v for k, v in nulld.items()},
        "gate": gate,
        "stress": stress,
        "gradient": gradient,
        "judge_b_ev_net": _f(jb_val_m["ev_net"]),
        "judge_b_ev_ci": list(jb_val_m["ev_ci_95"]) if jb_val_m["ev_ci_95"] else None,
        "judge_b_rate": _f(jb_val_m["rate_per_month"]),
        "judge_b_wilson_lb": jb_val_m["wilson_lb_95"],
        "judge_b_cluster_warning": jb_val_m["cluster_warning"],
    }
    return report, judge_a, judge_b


def _f(v) -> float:
    return float(v) if v is not None and v == v else float("nan")


def _val_judge_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Judge-ready frame for the val rows (day/t1_ts already ns from builder)."""
    out = build_judge_frame(frame, np.zeros(len(frame), dtype=float))
    return out.loc[out["segment"] == "val"].reset_index(drop=True)


def _add_score(val_frame: pd.DataFrame, p: Sequence[float]) -> pd.DataFrame:
    out = val_frame.copy()
    out["p_raw"] = np.asarray(p, dtype=float)
    out["p_calibrated"] = out["p_raw"]
    return out


def _arm_judge_frame(frame: pd.DataFrame, p: Sequence[float]) -> pd.DataFrame:
    """Full-frame judge frame for one arm (all segments) -- for artifacts."""
    return build_judge_frame(frame, np.asarray(p, dtype=float))


# ---------------------------------------------------------------------------
# Report renderers
# ---------------------------------------------------------------------------


def _format_md(r: dict, verdict: str, reasons: list[str]) -> str:
    g = r["gate"]
    lift = r["lift"]
    lines = [
        f"# W5 sig-path — {r['run_id']}",
        "",
        f"- val_end: `{r['val_end']}` (test never read)",
        f"- rows train / val: {r['n_rows']['train']} / {r['n_rows']['val']}",
        f"- features: F4 {r['features']['f4']} + SG {r['features']['sg']} + na "
        f"= {r['features']['b_total']}",
        f"- SG coverage full-finite: {r['sg_coverage']['fraction_full_finite']:.4f} "
        f"(n_sg_na={r['sg_coverage']['n_sg_na']})",
        "",
        "## Gate (T-20261206-05)",
        "",
        "| criterion | value | target | ok |",
        "|---|---|---|---|",
        f"| base (always_long) | {r['base_always_long']:.4f} | — | — |",
        f"| L_A = prec_A/base | {lift['L_A']:.4f} | — | — |",
        f"| L_B = prec_B/base | {lift['L_B']:.4f} | — | — |",
        f"| ΔL = L_B − L_A | {lift['delta_lift']:+.4f} | >= +0.07 | "
        f"{g['delta_lift_ok']} |",
        f"| real-vs-shuffled p | {g['null_p']:.4f} | <= 0.05 | {g['null_ok']} |",
        f"| WFCV B>A | {g['wfcv']['n_pass']}/{g['wfcv']['n_used']} | >= 4/6 | "
        f"{g['wfcv_ok']} |",
        "",
        f"**VERDICT: {verdict}**" + (f"  ({'; '.join(reasons)})" if reasons else ""),
        "",
        "## Judge (B)",
        "",
        f"- precision {r['precisions']['B']:.4f} "
        f"(n_selected {r['n_selected']['B']})",
        f"- EV_net {r['judge_b_ev_net']:+.4f}R  ev_ci {r['judge_b_ev_ci']}",
        f"- rate {r['judge_b_rate']:.2f}/мес  wilson LB "
        f"{r['judge_b_wilson_lb']}",
        f"- AUC-PR A {r['auc_pr']['A']:.4f} / B {r['auc_pr']['B']:.4f}",
        f"- stress x1.5 EV {r['stress']['x1.5']['ev_net']:+.4f}R / "
        f"x2 {r['stress']['x2']['ev_net']:+.4f}R",
        f"- gradient spearman {r['gradient'].get('spearman_p_raw_y', float('nan')):.4f} / "
        f"roc_auc {r['gradient'].get('roc_auc_p_raw_y', float('nan')):.4f} (val)",
        "",
        "## Null (real-vs-shuffled)",
        "",
        f"- p = (1 + {r['null']['n_ge']}) / ({r['null']['K']}+1) = {r['null']['p']:.4f}",
        "",
        "| arm | precision | AUC-PR | n_selected |",
        "|---|---:|---:|---:|",
    ]
    for arm in sorted(r["precisions"]):
        lines.append(f"| {arm} | {r['precisions'][arm]:.4f} | "
                     f"{r['auc_pr'][arm]:.4f} | {r['n_selected'][arm]} |")
    lines += ["", "## WFCV folds", "",
              "| fold | used | PR-AUC(A) | PR-AUC(B) | B>A |",
              "|---|---:|---:|---:|---:|"]
    for fold in r["wfcv_folds"]:
        a_txt = "—" if fold["pr_auc_a"] is None else f"{fold['pr_auc_a']:.4f}"
        b_txt = "—" if fold["pr_auc_b"] is None else f"{fold['pr_auc_b']:.4f}"
        gt_txt = "—" if fold["b_gt_a"] is None else f"{fold['b_gt_a']}"
        lines.append(f"| {fold['fold']} | {fold['used']} | {a_txt} | "
                     f"{b_txt} | {gt_txt} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, default=ROOT / "reports")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--device", default=None, help="override xgb.device")
    ap.add_argument("--folds", type=int, default=None)
    ap.add_argument("--purge", type=int, default=None)
    ap.add_argument("--embargo", type=int, default=None)
    ap.add_argument("--min-train-fraction", type=float, default=None)
    ap.add_argument("--require-used-folds", type=int, default=None)
    ap.add_argument("--n-estimators", type=int, default=None)
    ap.add_argument("--null-k", type=int, default=None, help="use first K null seeds")
    ap.add_argument("--smoke", action="store_true",
                    help="CPU synthetic fixture; no ledger, no artifact writes")
    args = ap.parse_args(list(argv))

    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    block = raw["train_w5"] if "train_w5" in raw else raw
    cfg = SigTrainConfig.model_validate(block)
    smoke = bool(args.smoke)

    if smoke:
        cfg = cfg.model_copy(update={
            "xgb": cfg.xgb.model_copy(update={
                "device": "cpu", "n_estimators": 30}),
            "walk_forward": cfg.walk_forward.model_copy(update={
                "folds": 3, "purge_trading_days": 2, "embargo_trading_days": 1,
                "min_train_fraction": 0.01, "require_used_folds": 2}),
            "gate": cfg.gate.model_copy(update={
                "wfcv_n_used_min": 2, "wfcv_n_pass_min": 1}),
            "null_seeds": tuple(cfg.null_seeds[:3]),
            "expect_f4_features": 0,
        })
    else:
        over: dict = {}
        if args.device is not None:
            over["xgb"] = cfg.xgb.model_copy(update={"device": args.device})
        wf_upd = {
            "folds": args.folds, "purge_trading_days": args.purge,
            "embargo_trading_days": args.embargo,
            "min_train_fraction": args.min_train_fraction,
            "require_used_folds": args.require_used_folds}
        wf_upd = {k: v for k, v in wf_upd.items() if v is not None}
        if wf_upd:
            over["walk_forward"] = cfg.walk_forward.model_copy(update=wf_upd)
        if args.n_estimators is not None:
            over["xgb"] = cfg.xgb.model_copy(
                update={"n_estimators": args.n_estimators})
        if args.null_k is not None:
            over["null_seeds"] = tuple(cfg.null_seeds[: int(args.null_k)])
        if over:
            cfg = cfg.model_copy(update=over)
        if not str(cfg.xgb.device).startswith("cuda"):
            ap.error("non-smoke W5 requires device=cuda (RULES 6); "
                     "use --smoke for CPU")

    run_id = args.run_id or (
        "W5-" + pd.Timestamp.now(tz="UTC").strftime("%Y%m%d-%H%M%S"))

    if smoke:
        frame, f4_feats, sg_feats = synthetic_frame(cfg)
    else:
        frame, f4_feats, sg_feats = load_real(cfg, block)

    report, judge_a, judge_b = run_harness(
        cfg, frame, f4_feats, sg_feats, smoke=smoke)
    report["run_id"] = run_id
    report["git_sha"] = repo_git_sha() if not smoke else "smoke"
    report["cfg"] = cfg.model_dump(mode="json")
    report["cfg_sha256"] = _sha256_bytes(
        json.dumps(report["cfg"], sort_keys=True).encode())

    g = report["gate"]
    lift = report["lift"]
    verdict = "PASS" if g["pass"] else "FAIL"
    reasons = []
    if not g["delta_lift_ok"]:
        reasons.append(f"dL={g['delta_lift']:+.4f}<{g['delta_lift_min']}")
    if not g["null_ok"]:
        reasons.append(f"null_p={g['null_p']:.3f}>{g['null_p_max']}")
    if not g["wfcv_ok"]:
        reasons.append(f"wfcv {g['wfcv']['n_pass']}/{g['wfcv']['n_used']}")

    print(f"W5 run_id={run_id} smoke={smoke}")
    print(f"  base={report['base_always_long']:.4f} "
          f"L_A={lift['L_A']:.4f} L_B={lift['L_B']:.4f} "
          f"dL={lift['delta_lift']:+.4f} "
          f"null_p={report['null']['p']:.4f} "
          f"wfcv={g['wfcv']['n_pass']}/{g['wfcv']['n_used']}")
    print(f"  EV={report['judge_b_ev_net']:+.4f} "
          f"rate={report['judge_b_rate']:.2f} "
          f"stress15={report['stress'].get('x1.5', {}).get('ev_net', float('nan')):+.4f}")
    print(f"  GATE: {verdict}" + (f"  ({'; '.join(reasons)})" if reasons else ""))

    if smoke:
        print("  (smoke: no ledger / no artifact writes)")
        return 0

    # ---- canonical judge CLI on B (real artifact) + A control ----
    out_root = ROOT / "data" / "processed" / "w5_predictions" / "v1" / run_id
    out_root.mkdir(parents=True, exist_ok=True)
    pred_b_path = out_root / "predictions_B.parquet"
    pred_a_path = out_root / "predictions_A.parquet"
    judge_b.to_parquet(pred_b_path, index=False)
    judge_a.to_parquet(pred_a_path, index=False)

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    judge_json_path = run_judge_cli(pred_b_path, run_id, out_dir)
    cli = json.loads(judge_json_path.read_text(encoding="utf-8"))
    cli_prec = cli.get("precision")
    cli_base = (cli.get("always_long") or {}).get("precision")
    if cli_prec is None or not np.isfinite(float(cli_prec)):
        raise AssertionError("canonical judge CLI returned no precision on B")
    if not np.isclose(float(cli_prec), float(report["precisions"]["B"]),
                      rtol=1e-9, atol=1e-12):
        raise AssertionError(
            f"canonical judge CLI precision {float(cli_prec)} != in-process "
            f"{report['precisions']['B']:.9g} (persistence/judge drift)")
    if not np.isclose(float(cli_base), float(report["base_always_long"]),
                      rtol=1e-9, atol=1e-12):
        raise AssertionError(
            f"canonical judge CLI base {float(cli_base)} != in-process "
            f"{report['base_always_long']:.9g}")

    report["artifacts"] = {
        "predictions_A": str(pred_a_path.relative_to(ROOT)),
        "predictions_A_sha256": _sha256_bytes(pred_a_path.read_bytes()),
        "predictions_B": str(pred_b_path.relative_to(ROOT)),
        "predictions_B_sha256": _sha256_bytes(pred_b_path.read_bytes()),
        "eval_cli": str(judge_json_path.relative_to(ROOT)),
        "cli_precision": float(cli_prec),
        "cli_base": float(cli_base),
    }

    # ---- gate line + json/md ----
    report_path = out_dir / f"w5-sig-{run_id}.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    report_sha = _sha256_bytes(report_path.read_bytes())
    (out_dir / f"w5-sig-{run_id}.md").write_text(
        _format_md(report, verdict, reasons), encoding="utf-8")

    # ---- ledger row (channel sig-path) ----
    ev_ci = report["judge_b_ev_ci"]
    ev_ci_str = (f"[{ev_ci[0]:+.3f}, {ev_ci[1]:+.3f}]"
                 if isinstance(ev_ci, (list, tuple)) and len(ev_ci) == 2 else "—")
    row = {
        "wave": "W5",
        "channel": "sig-path",
        "seg": "val",
        "base": float(report["base_always_long"]),
        "lift": float(lift["L_B"]),
        "ci": "—",
        "null_p": float(report["null"]["p"]),
        "wfcv": f"{g['wfcv']['n_pass']}/{g['wfcv']['n_used']}",
        "by_year": "—",
        "ev": float(report["judge_b_ev_net"]),
        "ev_ci": ev_ci_str,
        "f": F_WORKING,
        "rate": float(report["judge_b_rate"]),
        "state": verdict + (f"  ({'; '.join(reasons)})" if reasons else ""),
    }
    rows = (json.loads(LEDGER_DEFAULT.read_text(encoding="utf-8"))
            if LEDGER_DEFAULT.exists() else [])
    rows = add_ledger_row(rows, row)
    LEDGER_DEFAULT.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    run_json = {
        "run_id": run_id,
        "git_sha": report["git_sha"],
        "cfg_sha256": report["cfg_sha256"],
        "report_sha256": report_sha,
        "val_end": cfg.val_end,
        "gate": g,
    }
    (out_root / "run.json").write_text(
        json.dumps(run_json, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")

    print(report_path)
    print(f"ledger -> {LEDGER_DEFAULT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
