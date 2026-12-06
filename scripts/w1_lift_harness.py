"""W1 lift harness (T-20261203-07/08): pre-registered block gate in lift units.

Implements the W1 acceptance contract from ``docs/experiments/TRIALS.md``
"W1 — pre-registration гейта" (2026-12-03, ADR-0017 amend) verbatim:

    Блок ПРИНЯТ ⇔ ∃ фича (терциль lo/mid/hi, порог на 1-й половине train,
    оценка на 2-й + val; test не читается): lift ≥ 1.20 при n_cost_ok ≥ 300,
    per-cell perm p ≤ 0.05 (shared-relabeling, 999), WFCV ≥ 4/5 фолдов train с
    lift > 0, И block max-cell permutation null p < 0.05 (множественные
    сравнения). Каждый признак блока считается один раз; post-hoc выбор порога
    после просмотра запрещён (новый триал).

Design (mirrors ``scripts/reachability.py``, W0.3 protocol):
- day axis = the front calendar's unique trading days (``day_axis_split``,
  1400/299/299); search = 1st half of train, confirm = 2nd half of train + val;
  test is never read as a decision (excluded entirely).
- thresholds = tercile quantiles (1/3, 2/3) of a feature's NON-NaN values on the
  **search** half only; cells ``lo`` = v <= q1, ``mid`` = q1 < v <= q2,
  ``hi`` = v > q2; NaN rows go to a ``_na`` bin that is recorded but EXCLUDED
  from acceptance and from the max-cell null.
- cost columns via the single ``attach_costs_to_labels`` (ADR-0018 margin
  basis); ``cost_ok`` = y-independent tradability gate of the row.
- per-cell p(perm) = shared cost-ok relabeling of ``y`` on **confirm**
  (999 relabelings, fixed seed): re-measure every cell's base_cost_ok under
  each relabeling -> one-sided upper p.
- WFCV = the project's purged expanding walk-forward geometry
  (``wf_cv_folds_v2``, purge=30/embargo=5, min_train_fraction=0.05) over train;
  per fold the cell's base_cost_ok vs the fold's pop base_cost_ok -> lift_fold;
  count folds with lift > 1 ("positive"). Gate: n_computable >= 4 and n_pos >= 4.
- block max-cell permutation null on **confirm** over the accept cells (999
  relabelings, an independent stream): distribution of per-relabeling max
  base_cost_ok; empirical p = P(null >= observed max).

Deterministic: two rng streams derived from one master ``seed`` in a fixed
order (per-cell confirm null, then max-cell confirm null); WFCV has no RNG.
Same inputs + same --run-id + same --seed -> byte-identical json/md.

Usage:
    .\\scripts\\run.ps1 scripts\\w1_lift_harness.py --block data\\processed\\
        features_v4\\S\\v1\\s.parquet --labels-dir data\\processed\\labels_v2\\
        RUN-20261203-W02lab-1\\long --front data\\reference\\front_v2\\
        RUN-20261201-062645-b199927\\front_calendar.parquet \\
        --families-config configs\\contract_families.yaml --side long \\
        --run-id W1-S-orch-001 --out-prefix reports/w1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from nn_robot.backtest.costs import CostModel, CostsConfig, attach_costs_to_labels
from nn_robot.data.labels_v2 import day_axis_split
from nn_robot.data.transport import repo_git_sha
from nn_robot.models.gbdt_v2 import WfCvV2Config, wf_cv_folds_v2

# ---------------------------------------------------------------------------
# Constants (the pre-registered contract -- do not edit)
# ---------------------------------------------------------------------------
N_PERM = 999                # per-cell p and max-cell null permutations
DEFAULT_SEED = 20261203
TRADING_DAYS_PER_MONTH = 21.0
LIFT_MIN = 1.20             # acceptance: lift >= 1.20 (ADR-0017 amend, lift units)
N_MIN_ACCEPT = 300          # acceptance: n_cost_ok >= 300
P_MAX = 0.05                # acceptance: per-cell perm p <= 0.05
WFCV_FOLDS = 5              # acceptance: >= 4/5 folds with positive lift
WFCV_MIN_POS = 4
WFCV_MIN_COMPUTABLE = 4
PURGE_DAYS = 30             # = H (ADR-0020 geometry), WFCV purge
EMBARGO_DAYS = 5            # WFCV embargo
MIN_TRAIN_FRACTION = 0.05   # wf_cv_folds_v2 validation: fraction in (0, 1]
SIDES = {"long": 1, "short": -1}
SIDE_NAMES = {1: "long", -1: "short"}
DEFAULT_FAMILIES = Path("configs/contract_families.yaml")


def _dt_ns(series: pd.Series) -> np.ndarray:
    """Trading-day-normalized datetime64[ns] array (labels_daily._dt_ns)."""
    idx = pd.DatetimeIndex(pd.to_datetime(series))
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.normalize().to_numpy(dtype="datetime64[ns]")


def _load_families(path: str | Path) -> dict[str, tuple[float, float]]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "families" not in raw:
        raise ValueError(f"{path}: expected top-level 'families'")
    return {str(k): (float(v["mpp"]), float(v["fee"]))
            for k, v in raw["families"].items()}


def _load_go_ratios(path: str | Path) -> dict[str, float]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {str(k): float(v.get("go_ratio", float("nan")))
            for k, v in raw["families"].items()}


def load_labels(labels_dir: str | Path) -> pd.DataFrame:
    """Concatenate all per-contract label parquet files (deterministic order)."""
    root = Path(labels_dir)
    parts = sorted(root.glob("*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no label parquet under {root}")
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)


def load_block(path: str | Path) -> pd.DataFrame:
    """Load the block parquet; identity+features (never label-meta)."""
    df = pd.read_parquet(path)
    for col in ("contract_id", "day"):
        if col not in df.columns:
            raise ValueError(f"{path}: block must have a {col!r} column")
    feats = [c for c in df.columns if c not in ("contract_id", "day")]
    if not feats:
        raise ValueError(f"{path}: block has no feature columns")
    return df


def merge_block(labels: pd.DataFrame, block: pd.DataFrame) -> pd.DataFrame:
    """Merge block PIT features on (contract_id, day) -- must be 1:1, no drops."""
    lab = labels.copy()
    blk = block.copy()
    for d in (lab, blk):
        d["day"] = _dt_ns(d["day"])
        d["contract_id"] = d["contract_id"].astype(str)
    blk = blk.drop_duplicates(subset=["contract_id", "day"])
    m = lab.merge(blk, on=["contract_id", "day"], how="left", indicator=True)
    left_only = int((m["_merge"] == "left_only").sum())
    if left_only:
        raise ValueError(
            f"merge: {left_only} label rows not in block (expect 0) -- "
            f"labels-to-block must be 1:1 on (contract_id, day)")
    if len(m) != len(lab):
        raise ValueError(
            f"merge multiplied rows: {len(lab)} -> {len(m)} (duplicates in block?)")
    feats = [c for c in blk.columns if c not in ("contract_id", "day")]
    for c in feats:
        m[c] = pd.to_numeric(m[c], errors="coerce")
    return m.drop(columns=["_merge"])


def attach_cost(df: pd.DataFrame, front: pd.DataFrame, families: dict,
                go_ratios: dict, cost_model: CostModel) -> pd.DataFrame:
    """Attach c_R/c_R_cash/cost_ok via the single attach_costs_to_labels."""
    sec2asset = dict(zip(front["secid"].astype(str), front["asset"].astype(str)))
    return attach_costs_to_labels(df, sec2asset, families, go_ratios, cost_model)


def segment_masks(df: pd.DataFrame, trade_days: np.ndarray,
                  n_train: int, n_val: int) -> dict:
    """Search (1st half of train) / confirm (2nd half train + val) / test.

    Day axis = the full front-calendar trading-day axis (1998 days -> train
    1400 / val 299 / test 299); labels are ranked against it, so days without
    label rows contribute none (identical to ``reachability.segment_masks``).
    """
    days = np.unique(np.asarray(trade_days, dtype="datetime64[ns]"))
    if len(days) < n_train + n_val:
        raise ValueError(
            f"only {len(days)} trade days in the calendar, need >= {n_train + n_val}")
    rank = np.searchsorted(days, _dt_ns(df["day"]))
    n_search = n_train // 2
    search = rank < n_search
    confirm = (rank >= n_search) & (rank < n_train + n_val)
    test = rank >= n_train + n_val
    n_days = {"search": int(n_search),
              "confirm": int((n_train + n_val) - n_search),
              "test": int(len(days) - n_train - n_val)}
    return {"search": search, "confirm": confirm, "test": test,
            "n_days": n_days, "rank": rank}


def feature_thresholds(df: pd.DataFrame, seg_mask: np.ndarray,
                       features: list[str]) -> dict[str, tuple[float, float] | None]:
    """Tercile thresholds (1/3, 2/3 quantiles) on the SEARCH half only.

    A feature with < 20 non-NaN search values gets ``None`` (only its ``_na``
    bin is recorded; no lo/mid/hi accept cells).
    """
    out: dict[str, tuple[float, float] | None] = {}
    for col in features:
        v = pd.to_numeric(df[col], errors="coerce")
        sv = v.loc[seg_mask].dropna().to_numpy(dtype=float)
        if len(sv) < 20:
            out[col] = None
            continue
        q1 = float(np.quantile(sv, 1.0 / 3.0))
        q2 = float(np.quantile(sv, 2.0 / 3.0))
        q2 = max(q2, q1)  # degenerate flat feature -> hi/lo split still safe
        out[col] = (q1, q2)
    return out


def build_cells(df: pd.DataFrame, features: list[str],
                thr: dict[str, tuple[float, float] | None]) -> list[dict]:
    """Tercile cells per feature + a ``_na`` bin (recorded, excluded)."""
    cells: list[dict] = []
    for col in features:
        v = pd.to_numeric(df[col], errors="coerce")
        arr = v.to_numpy(dtype=float)
        notna = ~np.isnan(arr)
        t = thr[col]
        if t is None:
            cells.append({"id": f"{col}__na", "feature": col, "bin": "_na",
                          "mask": v.isna().to_numpy()})
            continue
        q1, q2 = t
        cells.append({"id": f"{col}__lo", "feature": col, "bin": "lo",
                      "mask": notna & (arr <= q1)})
        cells.append({"id": f"{col}__mid", "feature": col, "bin": "mid",
                      "mask": notna & (arr > q1) & (arr <= q2)})
        cells.append({"id": f"{col}__hi", "feature": col, "bin": "hi",
                      "mask": notna & (arr > q2)})
        cells.append({"id": f"{col}__na", "feature": col, "bin": "_na",
                      "mask": v.isna().to_numpy()})
    return cells


def shared_null(df: pd.DataFrame, cells: list[dict], seg_mask: np.ndarray,
                rng: np.random.Generator, n_perm: int = N_PERM) -> dict:
    """Shared cost-ok relabeling null over one segment's pool (all cells).

    Permutes ``y`` across the segment's cost-ok pool (cost_ok is a
    y-independent property) and re-measures base_cost_ok of every cell under
    each relabeling (non-degenerate; each cell's ones count varies). Cells with
    < 2 cost-ok rows get NaN columns (never used).
    """
    y_all = df["y"].to_numpy(float)
    okm = df["cost_ok"].fillna(False).to_numpy(bool)
    pool = seg_mask & okm
    n_pool = int(pool.sum())
    if n_pool < 2:
        raise ValueError(f"segment cost-ok pool too small: {n_pool}")
    pool_idx = np.flatnonzero(pool)
    y_pool = y_all[pool_idx]
    cell_pool = np.stack([cell["mask"][pool_idx] for cell in cells], axis=1)
    cell_sizes = cell_pool.sum(axis=0)
    denom = np.maximum(cell_sizes, 1)
    null_base = np.full((n_perm, len(cells)), np.nan, dtype=float)
    for i in range(n_perm):
        yp = rng.permutation(y_pool)
        null_base[i] = np.where(cell_pool, yp[:, None], 0.0).sum(axis=0) / denom
    null_base[:, cell_sizes < 2] = np.nan
    return {"null_base": null_base, "cell_sizes": cell_sizes,
            "n_pool": n_pool, "pool_mean": float(y_pool.mean())}


def _p_from_null(null_col: np.ndarray | None, obs: float | None,
                 n_perm: int | None = None) -> float | None:
    """One-sided upper p: (# null values >= obs + 1)/(n_perm + 1)."""
    if null_col is None or obs is None:
        return None
    ok = null_col[np.isfinite(null_col)]
    if len(ok) < 2:
        return None
    n = n_perm if n_perm is not None else len(ok)
    return float((int((ok >= obs).sum()) + 1.0) / (n + 1.0))


def _t1_day(df: pd.DataFrame) -> np.ndarray:
    """t1 as normalized trading day (labels carry t1_ts; guard t1_day)."""
    if "t1_day" in df.columns:
        src = df["t1_day"]
    elif "t1_ts" in df.columns:
        src = df["t1_ts"]
    else:
        return np.full(len(df), np.datetime64("NaT", "ns"))
    return pd.to_datetime(src, errors="coerce").dt.normalize().to_numpy(
        dtype="datetime64[ns]")


def wfcv_cell(df: pd.DataFrame, cell_mask: np.ndarray, *, folds: int,
              purge: int, embargo: int, train_mask: np.ndarray) -> dict:
    """Purged walk-forward lift of one cell over the train segment.

    Reuses the canonical ``wf_cv_folds_v2`` geometry (purge=H, embargo=5,
    min_train_fraction=0.05). Per fold: cell's base_cost_ok vs the fold's pop
    base_cost_ok on the embargoed eval block; lift_fold > 1 counts as a
    positive fold. ``min_train_fraction`` stays small because W1's WFCV is a
    *rate* stability check (no model is refit per fold).
    """
    ds = pd.DataFrame(index=df.index)
    ds["day"] = pd.to_datetime(df["day"], errors="coerce").dt.normalize().to_numpy(
        dtype="datetime64[ns]")
    ds["t1_day"] = _t1_day(df)
    ds["segment"] = np.where(train_mask, "train", "x")
    cfg = WfCvV2Config(folds=int(folds), purge_trading_days=int(purge),
                       embargo_trading_days=int(embargo),
                       min_train_fraction=MIN_TRAIN_FRACTION)
    y = df["y"].to_numpy(dtype=float)
    okm = df["cost_ok"].fillna(False).to_numpy(bool)
    cell_mask = np.asarray(cell_mask, dtype=bool).reshape(len(df))
    fold_rows: list[dict] = []
    for _tr, ev, info in wf_cv_folds_v2(ds, cfg):
        m = ev & okm
        n_ok = int(m.sum())
        g = float(y[m].mean()) if n_ok else np.nan
        cm = m & cell_mask
        n_cok = int(cm.sum())
        c = float(y[cm].mean()) if n_cok else np.nan
        lift = (c / g) if (n_ok and n_cok and np.isfinite(g) and g > 0.0) \
            else None
        fold_rows.append({
            "fold": int(info["fold"]), "used": bool(info["used"]),
            "n_eval_rows": int(ev.sum()), "n_ok": n_ok, "n_cok": n_cok,
            "base_ok_fold": g if n_ok else None,
            "cell_base_fold": c if n_cok else None,
            "lift_fold": None if lift is None else float(lift),
        })
    computable = [r for r in fold_rows if r["lift_fold"] is not None]
    pos = [r for r in computable if r["lift_fold"] > 1.0]
    return {"n_folds": len(fold_rows),
            "n_computable": len(computable), "n_pos": len(pos),
            "frac_pos": (len(pos) / len(fold_rows)) if fold_rows else 0.0,
            "pass_pos": bool(len(computable) >= WFCV_MIN_COMPUTABLE
                             and len(pos) >= WFCV_MIN_POS),
            "folds": fold_rows}


def max_cell_null(null_base: np.ndarray, observed_bases: list[float | None],
                  n_perm: int = N_PERM) -> dict:
    """Per-relabeling max base_cost_ok over the accept cells; empirical p."""
    if null_base.shape[0] == 0 or null_base.shape[1] == 0:
        raise ValueError("empty null matrix")
    null_max = np.nanmax(null_base, axis=1)
    obs_max = max((b for b in observed_bases if b is not None), default=None)
    if obs_max is None:
        raise ValueError("no observed base_cost_ok over accept cells")
    emp_p = float((int((null_max >= obs_max).sum()) + 1.0) / (n_perm + 1.0))
    q = {f"{k:.2f}": float(np.quantile(null_max, k))
         for k in (0.50, 0.90, 0.95, 0.99)}
    return {"observed_max": obs_max, "n_perm": n_perm,
            "mean": float(np.nanmean(null_max)), "std": float(np.nanstd(null_max)),
            "quantiles": q, "emp_p": emp_p,
            "null_max": [float(v) for v in null_max]}


def cell_confirm_metrics(
        df: pd.DataFrame, cell: dict, seg_mask: np.ndarray,
        n_days_confirm: int, global_base: float | None,
        null_col: np.ndarray | None, train_mask: np.ndarray, *,
        folds: int, purge: int, embargo: int) -> dict:
    """Per-cell metrics on confirm (n, base, lift, p, wfcv)."""
    sub_mask = cell["mask"] & seg_mask
    n = int(sub_mask.sum())
    okm = df["cost_ok"].fillna(False).to_numpy(bool)
    sub_ok = sub_mask & okm
    n_ok = int(sub_ok.sum())
    y_all = df["y"].to_numpy(float)
    base_all = float(y_all[sub_mask].mean()) if n else None
    base_ok = float(y_all[sub_ok].mean()) if n_ok else None
    lift = (float(base_ok / global_base) if (base_ok is not None and global_base)
            else None)
    throughput = float(n_ok / (n_days_confirm / TRADING_DAYS_PER_MONTH)) \
        if n_days_confirm else 0.0
    p_perm = _p_from_null(null_col, base_ok) \
        if (n_ok and null_col is not None) else None
    wfcv = wfcv_cell(df, cell["mask"], folds=folds, purge=purge,
                     embargo=embargo, train_mask=train_mask)
    return {"n": int(n), "n_cost_ok": int(n_ok),
            "base_all": base_all, "base_cost_ok": base_ok,
            "throughput": round(throughput, 6), "lift": lift, "p_perm": p_perm,
            "wfcv": wfcv}


def run_harness(labels: pd.DataFrame, block: pd.DataFrame, front: pd.DataFrame,
                families: dict, go_ratios: dict, cost_model: CostModel, *,
                seed: int = DEFAULT_SEED, n_perm: int = N_PERM,
                folds: int = WFCV_FOLDS, purge: int = PURGE_DAYS,
                embargo: int = EMBARGO_DAYS) -> dict:
    """The W1 gate for one block (S or K) on one side."""
    df = merge_block(labels, block)
    df = attach_cost(df, front, families, go_ratios, cost_model)
    features = [c for c in block.columns if c not in ("contract_id", "day")]

    trade_days = np.unique(_dt_ns(front["day"]))
    split = day_axis_split(trade_days)
    masks = segment_masks(df, trade_days, int(split.n_train), int(split.n_val))
    # WFCV runs over the whole train segment (search + 2nd half of train).
    train_mask = masks["rank"] < int(split.n_train)

    thr = feature_thresholds(df, masks["search"], features)
    cells = build_cells(df, features, thr)
    accept_cells = [c for c in cells if c["bin"] != "_na"]

    # rng streams fixed order (master seed -> per-cell -> max-cell)
    rng = np.random.default_rng(seed)
    rng_cell = np.random.default_rng(int(rng.integers(0, 2**31)))
    rng_max = np.random.default_rng(int(rng.integers(0, 2**31)))

    null_cell = shared_null(df, cells, masks["confirm"], rng_cell, n_perm)
    nb = null_cell["null_base"]

    # global confirm base = pop cell base_cost_ok on confirm
    pop_ok = masks["confirm"] & df["cost_ok"].fillna(False).to_numpy(bool)
    global_base = float(df["y"].to_numpy(float)[pop_ok].mean())

    metrics: list[dict] = []
    n_days_confirm = masks["n_days"]["confirm"]
    for i, cell in enumerate(cells):
        row = {k: v for k, v in cell.items() if k != "mask"}
        row.update(cell_confirm_metrics(
            df, cell, masks["confirm"], n_days_confirm, global_base,
            nb[:, i] if cell["bin"] != "_na" else None, train_mask,
            folds=folds, purge=purge, embargo=embargo))
        metrics.append(row)

    # max-cell null over accept cells on confirm (separate stream)
    null_max = shared_null(df, accept_cells, masks["confirm"], rng_max, n_perm)
    obs_bases = [m["base_cost_ok"] for m in metrics if m["bin"] != "_na"]
    max_null = max_cell_null(null_max["null_base"], obs_bases, n_perm)

    # verdict per the pre-registered gate
    passing_cells: list[dict] = []
    for m in metrics:
        if m["bin"] == "_na":
            continue
        ok_lift = m["lift"] is not None and m["lift"] >= LIFT_MIN
        ok_n = m["n_cost_ok"] is not None and m["n_cost_ok"] >= N_MIN_ACCEPT
        ok_p = m["p_perm"] is not None and m["p_perm"] <= P_MAX
        ok_w = m["wfcv"]["pass_pos"]
        m["gate"] = bool(ok_lift and ok_n and ok_p and ok_w)
        m["gate_bits"] = {"lift": ok_lift, "n": ok_n, "p": ok_p, "wfcv": ok_w}
        if m["gate"]:
            passing_cells.append({"feature": m["feature"], "bin": m["bin"],
                                  "cell": m["id"], "lift": m["lift"],
                                  "n_cost_ok": m["n_cost_ok"],
                                  "p_perm": m["p_perm"],
                                  "wfcv_pos": m["wfcv"]["n_pos"],
                                  "wfcv_computable": m["wfcv"]["n_computable"]})
    block_accepted = bool(len(passing_cells) > 0 and max_null["emp_p"] < P_MAX)

    meta = {
        "task": "T-20261203-07/08",
        "run_id": None,
        "side": None,
        "block": None,
        "seed": seed, "n_perm": n_perm, "wfcv_folds": folds,
        "purge_days": purge, "embargo_days": embargo,
        "n_features": int(len(features)),
        "n_cells": int(len(cells)),
        "n_accept_cells": int(len(accept_cells)),
        "n_days_train": int(split.n_train), "n_days_val": int(split.n_val),
        "n_days_search": int(masks["n_days"]["search"]),
        "n_days_confirm": int(masks["n_days"]["confirm"]),
        "n_days_test": int(masks["n_days"]["test"]),
        "thr": {c: (None if thr[c] is None else [thr[c][0], thr[c][1]])
                for c in features},
        "gate": {"lift_min": LIFT_MIN, "n_min": N_MIN_ACCEPT,
                 "p_max": P_MAX,
                 "wfcv_min_pos": WFCV_MIN_POS,
                 "wfcv_folds": folds,
                 "max_cell_perm": "confirm shared cost-ok relabeling (999), "
                                  "accept cells only; independent stream"},
        "perm_null_design": (
            "shared segment cost-ok relabeling (999; not-within-cell); "
            "per-cell p and max-cell null on confirm, independent streams"),
        "git_sha": repo_git_sha(),
    }
    return {
        "meta": meta,
        "segments": {"search": {"n_days": masks["n_days"]["search"]},
                     "confirm": {"n_days": n_days_confirm,
                                 "global_base_all": float(df["y"]
                                     [masks["confirm"]].mean()),
                                 "global_base_cost_ok": global_base,
                                 "n_pool_cost_ok": int(null_cell["n_pool"])},
                     "test": {"n_days": masks["n_days"]["test"]}},
        "cells": metrics,
        "max_cell_null_confirm": max_null,
        "verdict": {"block_accepted": block_accepted,
                    "passing_cells": passing_cells,
                    "n_passing_cells": int(len(passing_cells))},
    }


def render_markdown(result: dict, report_sha256: str | None = None) -> str:
    m = result["meta"]
    g = result["segments"]["confirm"]
    lines = [f"# W1 lift harness — block {m['block']} · side {m['side']} "
             f"({m['run_id']})",
             "",
             f"seed {m['seed']} · n_perm {m['n_perm']} · wfcv {m['wfcv_folds']} "
             f"folds (purge {m['purge_days']}/embargo {m['embargo_days']}) · "
             f"{m['n_features']} features / {m['n_cells']} cells "
             f"({m['n_accept_cells']} accept) · train {m['n_days_train']} / "
             f"val {m['n_days_val']} / test {m['n_days_test']} days · "
             f"search {m['n_days_search']} / confirm {m['n_days_confirm']} · "
             f"git {m['git_sha'][:7]}"
             + (f" · json sha256 {report_sha256}" if report_sha256 else ""),
             "",
             f"## Confirm — global base_cost_ok {g['global_base_cost_ok']} "
             f"(n_pool_cost_ok {g['n_pool_cost_ok']}, "
             f"base_all {g['global_base_all']})",
             "",
             "| feature | bin | n | n_cost_ok | base_cost_ok | lift | p(perm) "
             "| wfcv pos/comp | gate |",
             "|---|---|---|---|---|---|---|---|---|"]
    for c in result["cells"]:
        if c["bin"] != "_na":
            gn = f"{c['wfcv']['n_pos']}/{c['wfcv']['n_computable']}"
        else:
            gn = "-"
        lines.append(
            f"| {c['feature']} | {c['bin']} | {c['n']} | {c['n_cost_ok']} | "
            f"{c['base_cost_ok'] if c['base_cost_ok'] is not None else '-'} | "
            f"{c['lift'] if c['lift'] is not None else '-'} | "
            f"{c['p_perm'] if c['p_perm'] is not None else '-'} | {gn} | "
            f"{'PASS' if c.get('gate') else ''} |")
    lines.append("")
    n = result["max_cell_null_confirm"]
    lines += [
        "## Max-cell permutation null (confirm, accept cells)",
        "",
        f"- observed max base_cost_ok: {n['observed_max']}",
        f"- null: mean {n['mean']} · std {n['std']} · "
        f"q50 {n['quantiles']['0.50']} · q90 {n['quantiles']['0.90']} · "
        f"q95 {n['quantiles']['0.95']} · q99 {n['quantiles']['0.99']}",
        f"- empirical p: {n['emp_p']}",
        "",
    ]
    v = result["verdict"]
    if v["passing_cells"]:
        pass_str = ", ".join(
            f"{p['cell']} lift {p['lift']} n {p['n_cost_ok']} p {p['p_perm']}"
            for p in v["passing_cells"])
    else:
        pass_str = "(none)"
    lines += [
        "## Verdict",
        "",
        f"- block_accepted: {v['block_accepted']}",
        f"- passing cells: {v['n_passing_cells']} {pass_str}",
        "",
    ]
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="W1 lift harness: pre-registered block gate in lift units.")
    p.add_argument("--block", required=True, help="block parquet (S or K)")
    p.add_argument("--labels-dir", required=True)
    p.add_argument("--front", required=True)
    p.add_argument("--families-config", default=str(DEFAULT_FAMILIES))
    p.add_argument("--side", default=None, choices=sorted(SIDES))
    p.add_argument("--run-id", required=True)
    p.add_argument("--out-prefix", default="reports/w1")
    p.add_argument("--block-name", default=None,
                   help="S or K; default = uppercase of the parquet stem")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--n-perm", type=int, default=N_PERM)
    p.add_argument("--wfcv-folds", type=int, default=WFCV_FOLDS)
    p.add_argument("--purge-days", type=int, default=PURGE_DAYS)
    p.add_argument("--embargo-days", type=int, default=EMBARGO_DAYS)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    labels = load_labels(args.labels_dir)
    side = args.side or SIDE_NAMES.get(int(labels["side"].iloc[0]))
    if side not in SIDE_NAMES.values():
        raise ValueError(f"cannot infer side; pass --side, got labels side "
                         f"{labels['side'].iloc[0]}")
    block = load_block(args.block)
    block_name = (args.block_name or Path(args.block).stem.upper())
    if block_name not in ("S", "K", "B", "V", "O", "Q", "M", "W", "I5", "RN"):
        raise ValueError(f"cannot determine block name from {args.block}; "
                         f"pass --block-name S|K|B|V|O|Q|M|W|I5|RN")
    front = pd.read_parquet(args.front)
    families = _load_families(args.families_config)
    go_ratios = _load_go_ratios(args.families_config)
    cost_model = CostModel(CostsConfig.from_yaml())

    result = run_harness(labels, block, front, families, go_ratios, cost_model,
                         seed=args.seed, n_perm=args.n_perm,
                         folds=args.wfcv_folds, purge=args.purge_days,
                         embargo=args.embargo_days)
    result["meta"]["run_id"] = args.run_id
    result["meta"]["side"] = side
    result["meta"]["block"] = block_name
    result["meta"]["block_sha256"] = hashlib.sha256(
        Path(args.block).read_bytes()).hexdigest()

    # run.json cross-check: reproduce the canonical 1400/299 train/val
    run_json = Path(args.labels_dir) / "run.json"
    if run_json.exists():
        rd = json.loads(run_json.read_text(encoding="utf-8")).get("split", {})
        exp_tr, exp_va = rd.get("n_days_train"), rd.get("n_days_val")
        if exp_tr is not None and int(exp_tr) != result["meta"]["n_days_train"]:
            raise ValueError(
                f"run.json n_days_train {exp_tr} != harness "
                f"{result['meta']['n_days_train']}")
        if exp_va is not None and int(exp_va) != result["meta"]["n_days_val"]:
            raise ValueError(
                f"run.json n_days_val {exp_va} != harness "
                f"{result['meta']['n_days_val']}")

    prefix = Path(args.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = prefix.parent / (
        f"{prefix.name}-{block_name}-{side}-{args.run_id}.json")
    md_path = prefix.parent / (
        f"{prefix.name}-{block_name}-{side}-{args.run_id}.md")
    body0 = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    result["meta"]["report_sha256"] = hashlib.sha256(
        body0.encode("utf-8")).hexdigest()
    body1 = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    json_path.write_text(body1, encoding="utf-8")
    file_sha = hashlib.sha256(json_path.read_bytes()).hexdigest()
    md_path.write_text(render_markdown(result, report_sha256=file_sha),
                       encoding="utf-8")
    print(f"wrote {json_path} / {md_path}")
    print(json.dumps({
        "side": side, "block": block_name,
        "confirm_global_base_cost_ok": result["segments"]["confirm"]
        ["global_base_cost_ok"],
        "max_cell_null": {k: result["max_cell_null_confirm"][k]
                          for k in ("observed_max", "emp_p", "mean", "std",
                                    "quantiles")},
        "verdict": result["verdict"],
        "report_sha256": result["meta"]["report_sha256"],
        "file_sha256": file_sha},
        ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
