"""W0.3 reachability map (T-20261203-05/06): pre-registered 22-cell grid screen.

Cell = `pop` OR a median-split quant cell on one PIT feature of F3
(`x_vol_percentile_252`, `carry_rank`, `days_to_expiry`; threshold computed ONLY
on the search half of train) OR a family cell (the pre-registered 15 families).
Search = 1st half of train by day; confirm = 2nd half of train + val; test is
never read as a decision (excluded entirely).

Metrics per (cell, segment): n, base_all, base_cost_ok (via the single
``attach_costs_to_labels``, ADR-0018), throughput = n_cost_ok/(n_days/21),
lift = base_cost_ok / global_base_cost_ok, p(perm) = 999 permutations of ``y``
across the segment's cost-ok pool (shared relabeling; conditioning on cost_ok,
which is a y-independent property) re-measuring every cell -- NOT within-cell
relabeling, which is degenerate (permuting a fixed multiset leaves its mean
invariant -> every p=1.0). Plus a max-cell permutation null over the 22 cells
on search (distribution of max base_cost_ok under the same relabelings) -- the
honest multiple-comparison adjustment for "best of 22".

Deterministic: fixed permutation seed ``numpy.random.default_rng(20261203)``;
same inputs -> byte-identical json/md. CPU only. See
``docs/experiments/TRIALS.md`` "W0.3 — pre-registration" and
[VER-20261203-004](verification/VER-20261203-004-geometry-refreeze.md).

Usage:
    .\\scripts\\run.ps1 scripts\\reachability.py --labels-dir data\\processed\\
        labels_v2\\RUN-20261203-W02lab-1\\long --f3 data\\processed\\features_v3\\
        F3\\v1\\f3.parquet --front data\\reference\\front_v2\\
        RUN-20261201-062645-b199927\\front_calendar.parquet --run-id ORCH-W03-long \\
        --side long --out-prefix reports/reachability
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

# ---------------------------------------------------------------------------
# Constants (grid is pre-registered in docs/experiments/TRIALS.md -- do not extend)
# ---------------------------------------------------------------------------
QUANT_FEATURES = ("x_vol_percentile_252", "carry_rank", "days_to_expiry")
# The pre-registered 15 families (TRIALS.md W0.3); order fixed for the report.
FAMILIES_15 = ["PT", "Si", "EU", "GD", "SV", "PD", "AF",
               "LK", "SR", "GZ", "RI", "SF", "CR", "NA", "MMI"]
N_PERM = 999            # p(perm) and max-cell null permutations
DEFAULT_SEED = 20261203
TRADING_DAYS_PER_MONTH = 21.0
N_MIN_ACCEPT = 300      # acceptance 1: cells with n_cost_ok >= 300
THROUGHPUT_MIN = 7.5    # acceptance 2: cells with throughput >= 7.5 trades/month
SIDE_NAMES = {1: "long", -1: "short"}
SIDES = {"long": 1, "short": -1}
# F3 columns merged into labels; NEVER the label-meta (y/tp/fill_price/k_*/h/barrier).
F3_KEYS = ["contract_id", "day", *QUANT_FEATURES]
DEFAULT_FAMILIES = Path("configs/contract_families.yaml")


def _dt_ns(series: pd.Series) -> np.ndarray:
    """Trading-day-normalized datetime64[ns] array (labels_daily._dt_ns)."""
    idx = pd.DatetimeIndex(pd.to_datetime(series))
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.normalize().to_numpy(dtype="datetime64[ns]")


def _load_families(path: str | Path) -> dict[str, tuple[float, float]]:
    """family -> (money_per_point, buy_sell_fee) -- labels_daily convention."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "families" not in raw:
        raise ValueError(f"{path}: expected top-level 'families'")
    return {str(k): (float(v["mpp"]), float(v["fee"]))
            for k, v in raw["families"].items()}


def _load_go_ratios(path: str | Path) -> dict[str, float]:
    """family -> GO/notional (ADR-0018, needed for commission_basis=margin)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {str(k): float(v.get("go_ratio", float("nan")))
            for k, v in raw["families"].items()}


def load_labels(labels_dir: str | Path) -> pd.DataFrame:
    """Concatenate all per-contract label parquet files (deterministic order)."""
    root = Path(labels_dir)
    parts = sorted(root.glob("*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no label parquet under {root}")
    frames = [pd.read_parquet(p) for p in parts]
    return pd.concat(frames, ignore_index=True)


def attach_cost(df: pd.DataFrame, front: pd.DataFrame, families: dict,
                go_ratios: dict, cost_model: CostModel) -> pd.DataFrame:
    """Add c_R/c_R_cash/cost_ok via the single attach_costs_to_labels; also add
    the ``asset`` (family) column from the front calendar secid->asset map."""
    sec2asset = dict(zip(front["secid"].astype(str), front["asset"].astype(str)))
    out = attach_costs_to_labels(df, sec2asset, families, go_ratios, cost_model)
    out = out.copy()
    out["asset"] = out["contract_id"].astype(str).map(sec2asset)
    return out


def merge_f3(labels: pd.DataFrame, f3_path: str | Path) -> pd.DataFrame:
    """Merge ONLY the F3 PIT feature columns on (contract_id, day). Must be 1:1
    (the merged-in features are pure PIT info; y stays from the label frame)."""
    f3 = pd.read_parquet(f3_path)[F3_KEYS].copy()
    lab = labels.copy()
    f3["day"] = pd.to_datetime(f3["day"]).dt.normalize()
    lab["day"] = pd.to_datetime(lab["day"]).dt.normalize()
    f3["contract_id"] = f3["contract_id"].astype(str)
    lab["contract_id"] = lab["contract_id"].astype(str)
    f3 = f3.drop_duplicates(subset=["contract_id", "day"])
    m = lab.merge(f3, on=["contract_id", "day"], how="left", indicator=True)
    left_only = int((m["_merge"] == "left_only").sum())
    if left_only:
        raise ValueError(
            f"merge: {left_only} label rows not in F3 (expect 0) -- "
            f"labels-to-F3 must be 1:1 on (contract_id, day)")
    if len(m) != len(lab):
        raise ValueError(
            f"merge multiplied rows: {len(lab)} -> {len(m)} (duplicate "
            f"(contract_id, day) in F3?) -- the reachability grid needs 1:1")
    return m.drop(columns=["_merge"])


def segment_masks(df: pd.DataFrame, trade_days: np.ndarray,
                  n_train: int, n_val: int) -> dict:
    """Search = 1st half of train by day; confirm = 2nd half train + val;
    test is excluded (never a decision, W0.3 protocol).

    The day axis is the FULL trading-day axis from the front calendar (the W0.2
    canonical axis: 1998 days -> train 1400 / val 299); labels are ranked
    against it, so days without label rows simply contribute none. This keeps
    the split identical to run.json (boundary_train_val = days[1400]).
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
    # Per-segment day counts = number of DISTINCT trade days in the segment.
    n_days = {"search": n_search,
              "confirm": (n_train + n_val) - n_search,
              "test": len(days) - n_train - n_val}
    return {"search": search, "confirm": confirm, "test": test,
            "n_days": n_days}


def quant_thresholds(df: pd.DataFrame, seg_mask: np.ndarray) -> dict[str, float]:
    """Median of each quant feature computed ONLY on the search half of train
    (non-NaN values); thresholds are fixed before any confirm look."""
    sub = df.loc[seg_mask]
    out = {}
    for col in QUANT_FEATURES:
        vals = pd.to_numeric(sub[col], errors="coerce").dropna()
        if not len(vals):
            raise ValueError(f"no non-NaN {col} on search half")
        out[col] = float(vals.median())
    return out


def build_cells(df: pd.DataFrame, thr: dict[str, float]) -> list[dict]:
    """The pre-registered 22 cells as (cell_id, mask). Quant cells exclude NaN
    rows of their feature (those stay in pop/family); family cells take asset."""
    cells: list[dict] = []
    cells.append({"id": "pop", "type": "pop", "mask": np.ones(len(df), bool)})
    for col in QUANT_FEATURES:
        v = pd.to_numeric(df[col], errors="coerce")
        t = thr[col]
        lo = v.notna().to_numpy() & (v.to_numpy() <= t)
        hi = v.notna().to_numpy() & (v.to_numpy() > t)
        cells.append({"id": f"{col}_lo", "type": "quant",
                      "feature": col, "rel": "lo", "mask": lo})
        cells.append({"id": f"{col}_hi", "type": "quant",
                      "feature": col, "rel": "hi", "mask": hi})
    asset = df["asset"].astype(str)
    for fam in FAMILIES_15:
        cells.append({"id": f"family_{fam}", "type": "family",
                      "family": fam, "mask": (asset == fam).to_numpy()})
    return cells


def _base(seg_y: np.ndarray) -> float | None:
    return float(seg_y.mean()) if len(seg_y) else None


def _p_from_null(null_col: np.ndarray, obs: float | None,
                 n_perm: int | None = None) -> float | None:
    """One-sided upper p from a shared-relabeling null column:
    (# null values >= obs + 1) / (n_perm + 1). None when obs is None or the
    null column has < 2 finite values (cell too small / not computed)."""
    if obs is None:
        return None
    ok = null_col[np.isfinite(null_col)]
    if len(ok) < 2:
        return None
    n = n_perm if n_perm is not None else len(ok)
    return float((int((ok >= obs).sum()) + 1.0) / (n + 1.0))


def shared_null(df: pd.DataFrame, cells: list[dict], seg_mask: np.ndarray,
                rng: np.random.Generator, n_perm: int = N_PERM) -> dict:
    """Shared-relabeling null for one segment.

    Permutes ``y`` across the segment's cost-ok pool (conditioning on cost_ok,
    a y-independent property) and re-measures base_cost_ok for every cell under
    each of ``n_perm`` relabelings. Returns the (n_perm, n_cells) matrix, the
    per-cell cost-ok pool sizes, and pool size/mean. Cells with < 2 cost-ok rows
    get all-NaN columns (never used). This is the non-degenerate null: each
    cell's ones count varies across relabelings, so base_cost_ok is random.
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


def cell_metrics(df: pd.DataFrame, cell: dict, seg_mask: np.ndarray,
                 n_days: int, global_base: float | None,
                 null_col: np.ndarray | None = None) -> dict:
    """Per-cell metrics on one segment (search or confirm). p(perm) is read from
    the shared-relabeling null column (same relabelings as the max-cell null)."""
    sub = df.loc[cell["mask"] & seg_mask]
    n = int(len(sub))
    okm = sub["cost_ok"].fillna(False).to_numpy(bool)
    n_ok = int(okm.sum())
    y_all = sub["y"].to_numpy(float) if n else np.array([], float)
    y_ok = sub.loc[okm, "y"].to_numpy(float) if n_ok else np.array([], float)
    base_all = _base(y_all)
    base_ok = _base(y_ok)
    throughput = float(n_ok / (n_days / TRADING_DAYS_PER_MONTH)) if n_days else 0.0
    lift = (float(base_ok / global_base) if (base_ok is not None and global_base)
            else None)
    p_perm = _p_from_null(null_col, base_ok) if n_ok else None
    return {"n": n, "n_cost_ok": n_ok, "base_all": base_all,
            "base_cost_ok": base_ok, "throughput": round(throughput, 6),
            "lift": lift, "p_perm": p_perm}


def max_cell_null(null_base: np.ndarray, observed_bases: list[float | None],
                  n_perm: int = N_PERM) -> dict:
    """Max-cell permutation null on search: from the shared-relabeling matrix,
    per-relabeling max base_cost_ok over the cells (nanmax ignores cells too
    small to use); empirical p = (# max-null >= observed max + 1)/(n_perm+1)."""
    if null_base.shape[0] == 0 or null_base.shape[1] == 0:
        raise ValueError("empty null matrix")
    null_max = np.nanmax(null_base, axis=1)
    obs_max = max((b for b in observed_bases if b is not None), default=None)
    if obs_max is None:
        raise ValueError("no observed base_cost_ok on search")
    emp_p = float((int((null_max >= obs_max).sum()) + 1.0) / (n_perm + 1.0))
    q = {f"{k:.2f}": float(np.quantile(null_max, k)) for k in (0.50, 0.90, 0.95, 0.99)}
    return {"observed_max": obs_max, "n_perm": n_perm,
            "mean": float(np.nanmean(null_max)), "std": float(np.nanstd(null_max)),
            "quantiles": q, "emp_p": emp_p,
            "null_max": [float(v) for v in null_max]}


def acceptance(cells_metrics_confirm: list[dict]) -> dict:
    """Two acceptance numbers on confirm over the 22 cells."""
    def _best(key, cond):
        cands = [c for c in cells_metrics_confirm if cond(c)]
        if not cands:
            return None
        return max(cands, key=lambda c: c["base_cost_ok"] or -np.inf)
    n300 = _best("n300", lambda c: (c["base_cost_ok"] is not None)
                 and c["n_cost_ok"] >= N_MIN_ACCEPT)
    thr = _best("thr", lambda c: (c["base_cost_ok"] is not None)
                and c["throughput"] is not None and c["throughput"] >= THROUGHPUT_MIN)
    out = {}
    if n300:
        out["n300"] = {"cell": n300["id"], "n_cost_ok": n300["n_cost_ok"],
                       "base_cost_ok": n300["base_cost_ok"]}
    else:
        out["n300"] = None
    if thr:
        out["thr75"] = {"cell": thr["id"], "throughput": thr["throughput"],
                        "base_cost_ok": thr["base_cost_ok"]}
    else:
        out["thr75"] = None
    return out


def run_screen(labels: pd.DataFrame, f3_path: str | Path, front: pd.DataFrame,
               families: dict, go_ratios: dict, cost_model: CostModel, *,
               seed: int = DEFAULT_SEED, n_perm: int = N_PERM) -> dict:
    """Core: attach costs, merge F3, build grid, compute metrics + null."""
    df = merge_f3(labels, f3_path)
    df = attach_cost(df, front, families, go_ratios, cost_model)
    # The canonical split axis = the front calendar's unique trading days (the
    # W0.2 axis: 1998 -> train 1400 / val 299 / test 299); labels are ranked
    # against it so search/confirm match run.json exactly.
    trade_days = np.unique(_dt_ns(front["day"]))
    split = day_axis_split(trade_days)
    masks = segment_masks(df, trade_days, int(split.n_train), int(split.n_val))
    thr = quant_thresholds(df, masks["search"])
    cells = build_cells(df, thr)
    assert len(cells) == 1 + 2 * len(QUANT_FEATURES) + len(FAMILIES_15) == 22

    # One rng drives the shared-relabeling nulls in fixed order (search <->
    # confirm); each segment gets its own (n_perm, n_cells) matrix (determinism).
    rng = np.random.default_rng(seed)
    null_by_seg = {seg: shared_null(df, cells, masks[seg], rng, n_perm)
                   for seg in ("search", "confirm")}
    seg_out = {}
    metrics_by_cell = {}
    for seg in ("search", "confirm"):
        nb = null_by_seg[seg]["null_base"]
        # global base = pop cell base_cost_ok on this segment
        pop = cell_metrics(df, cells[0], masks[seg], masks["n_days"][seg],
                           None, nb[:, 0])
        rows = []
        for j, cell in enumerate(cells):
            row = {k: v for k, v in cell.items() if k != "mask"}  # no ndarray
            row["seg"] = seg
            row.update(cell_metrics(df, cell, masks[seg], masks["n_days"][seg],
                                    pop["base_cost_ok"], nb[:, j]))
            rows.append(row)
        metrics_by_cell[seg] = rows
        seg_out[seg] = {"n_days": masks["n_days"][seg],
                        "global_base_all": pop["base_all"],
                        "global_base_cost_ok": pop["base_cost_ok"]}

    # Max-cell permutation null on search = same relabelings as the per-cell
    # p(perm) (single shared draw stream, no extra rng consumption).
    null = max_cell_null(
        null_by_seg["search"]["null_base"],
        [m["base_cost_ok"] for m in metrics_by_cell["search"]], n_perm)

    accep = acceptance(metrics_by_cell["confirm"])
    meta = {
        "task": "T-20261203-05",
        "run_id": None,  # filled by caller
        "side": None,
        "seed": seed, "n_perm": n_perm, "grid_size": len(cells),
        "n_days_train": int(split.n_train), "n_days_val": int(split.n_val),
        "n_days_search": int(masks["n_days"]["search"]),
        "n_days_confirm": int(masks["n_days"]["confirm"]),
        "thresholds": {k: float(v) for k, v in thr.items()},
        "perm_null_design": "shared segment cost-ok relabeling (999; not-within-cell)",
        "git_sha": repo_git_sha(),
    }
    return {"meta": meta, "segments": seg_out, "cells": metrics_by_cell,
            "acceptance": accep, "max_cell_null_search": null}


def render_markdown(result: dict, report_sha256: str | None = None) -> str:
    """Deterministic markdown the acceptance can reference (`reports/reachability-W0.md`)."""
    lines = [f"# W0.3 reachability map — {result['meta']['side']} "
             f"({result['meta']['run_id']})",
             "",
             f"Grid: {result['meta']['grid_size']} pre-registered cells · seed "
             f"{result['meta']['seed']} · n_perm {result['meta']['n_perm']} · "
             f"train {result['meta']['n_days_train']} дн / val "
             f"{result['meta']['n_days_val']} дн · search "
             f"{result['meta']['n_days_search']} дн / confirm "
             f"{result['meta']['n_days_confirm']} дн · git "
             f"{result['meta']['git_sha'][:7]}"
             + (f" · json sha256 {report_sha256}" if report_sha256 else ""),
             ""]
    for seg in ("search", "confirm"):
        g = result["segments"][seg]
        lines += [f"## {seg} — global base_all {g['global_base_all']} / "
                  f"base_cost_ok {g['global_base_cost_ok']} (n_days {g['n_days']})",
                  "",
                  "| cell | n | n_cost_ok | base_all | base_cost_ok | throughput | lift | p(perm) |",
                  "|---|---|---|---|---|---|---|---|"]
        for c in result["cells"][seg]:
            lines.append(
                f"| {c['id']} | {c['n']} | {c['n_cost_ok']} | "
                f"{c['base_all'] if c['base_all'] is not None else '-'} | "
                f"{c['base_cost_ok'] if c['base_cost_ok'] is not None else '-'} | "
                f"{c['throughput']} | {c['lift'] if c['lift'] is not None else '-'} | "
                f"{c['p_perm'] if c['p_perm'] is not None else '-'} |")
        lines.append("")
    a = result["acceptance"]
    n300 = a.get("n300")
    thr = a.get("thr75")
    lines += [
        "## Acceptance (confirm)",
        "",
        f"- max base_cost_ok, n_cost_ok>=300: "
        f"{n300['cell'] if n300 else '-'} ({n300['base_cost_ok'] if n300 else '-'}, "
        f"n_cost_ok {n300['n_cost_ok'] if n300 else '-'})",
        f"- max base_cost_ok, throughput>=7.5/мес: "
        f"{thr['cell'] if thr else '-'} ({thr['base_cost_ok'] if thr else '-'}, "
        f"throughput {thr['throughput'] if thr else '-'})",
        "",
    ]
    n = result["max_cell_null_search"]
    lines += [
        "## Max-cell permutation null (search)",
        "",
        f"- observed max base_cost_ok (22 cells): {n['observed_max']}",
        f"- null: mean {n['mean']} · std {n['std']} · "
        f"q50 {n['quantiles']['0.50']} · q90 {n['quantiles']['0.90']} · "
        f"q95 {n['quantiles']['0.95']} · q99 {n['quantiles']['0.99']}",
        f"- empirical p (observed >= null): {n['emp_p']}",
        "",
    ]
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="W0.3 reachability map (T-20261203-05/06)")
    p.add_argument("--labels-dir", required=True)
    p.add_argument("--f3", required=True)
    p.add_argument("--front", required=True)
    p.add_argument("--families-config", default=str(DEFAULT_FAMILIES))
    p.add_argument("--run-id", required=True)
    p.add_argument("--side", default=None, choices=sorted(SIDES))
    p.add_argument("--out-prefix", required=True)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--n-perm", type=int, default=N_PERM)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    labels = load_labels(args.labels_dir)
    side = args.side or SIDE_NAMES.get(int(labels["side"].iloc[0]))
    if side not in SIDE_NAMES.values():
        raise ValueError(f"cannot infer side; pass --side, got labels side {labels['side'].iloc[0]}")
    front = pd.read_parquet(args.front)
    families = _load_families(args.families_config)
    go_ratios = _load_go_ratios(args.families_config)
    cost_model = CostModel(CostsConfig.from_yaml())
    result = run_screen(labels, args.f3, front, families, go_ratios,
                        cost_model, seed=args.seed, n_perm=args.n_perm)
    result["meta"]["run_id"] = args.run_id
    result["meta"]["side"] = side
    # Cross-check the split against the frozen run.json artifact (W0.2):
    # search/confirm must reproduce the canonical 1400/299 train/val axis.
    run_json = Path(args.labels_dir) / "run.json"
    if run_json.exists():
        rd = json.loads(run_json.read_text(encoding="utf-8")).get("split", {})
        exp_tr, exp_va = rd.get("n_days_train"), rd.get("n_days_val")
        if exp_tr is not None and int(exp_tr) != result["meta"]["n_days_train"]:
            raise ValueError(
                f"run.json n_days_train {exp_tr} != screen {result['meta']['n_days_train']}")
        if exp_va is not None and int(exp_va) != result["meta"]["n_days_val"]:
            raise ValueError(
                f"run.json n_days_val {exp_va} != screen {result['meta']['n_days_val']}")

    prefix = Path(args.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = prefix.parent / f"{prefix.name}-{args.run_id}.{side}.json"
    md_path = prefix.parent / f"{prefix.name}-{args.run_id}.{side}.md"
    # report_sha256 = hash of the json body WITHOUT the self-hash field (mirrors
    # the labels_daily manifest convention); the file's own sha is printed too.
    body0 = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    result["meta"]["report_sha256"] = hashlib.sha256(
        body0.encode("utf-8")).hexdigest()
    body1 = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    json_path.write_text(body1, encoding="utf-8")
    file_sha = hashlib.sha256(json_path.read_bytes()).hexdigest()
    md_path.write_text(render_markdown(result, report_sha256=file_sha),
                       encoding="utf-8")
    print(f"wrote {json_path} / {md_path}")
    print(json.dumps({"side": side, "segments": result["segments"],
                      "acceptance": result["acceptance"],
                      "max_cell_null_search": {k: result["max_cell_null_search"][k]
                                               for k in ("observed_max", "emp_p",
                                                         "mean", "std", "quantiles")},
                      "report_sha256": result["meta"]["report_sha256"],
                      "file_sha256": file_sha},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
