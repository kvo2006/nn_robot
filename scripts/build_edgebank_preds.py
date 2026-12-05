"""Build edge-bank ``predictions.parquet`` for the M_* rule (PLAN-20261205 S1/W0.3).

Turns the screened rule ``close_loc_ma21|hi`` (the project's only positive-EV
cell at the ADR-0020 geometry) into judge-v2-ready ``predictions.parquet``
(``PREDICTIONS_SCHEMA_V2``, 9 columns) for the **long** side only.

Reuses the single source of truth for cost/segment:
``scripts/w1_lift_harness.py`` (``load_labels``/``merge_block``/
``attach_cost``/``segment_masks``/``feature_thresholds``/``build_cells``/
``cell_confirm_metrics``) -- no duplicated cost/segment logic (RULES 7).

Pre-registered variants (PROMPT-20261205-W0):
  A -- p_raw = within-day percentile rank of ``close_loc_ma21``
       (NaN-feature rows -> 0, worst rank for determinism);
  B -- p_raw = A, but 0 for rows at/below the 2/3-quantile ``q2`` estimated on
       the search half (first 700 train days) -- the exact screened ``hi`` cell;
  p_calibrated = p_raw; cluster = constant ``'F4'`` (the judge re-clusters by
  family from ``--cluster-calendar`` at evaluation time).

Mandatory sanity (fail-fast, no tuning): on the **confirm** segment (2nd half
of train + val) B's terciles must reproduce the W1-M report
(``reports/w1-M-long-W1-M-I1-20261205.md``): base_cost_ok lo/mid/hi =
0.358 / 0.306 / 0.432 and hi n_cost_ok ~ 1208; deviation > tol -> SystemExit.

Deterministic (two runs with the same inputs produce byte-identical parquet
and an identical manifest modulo ``created_utc``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from w1_lift_harness import (  # noqa: E402  (reused single source, RULES 7)
    _dt_ns,
    _load_families,
    _load_go_ratios,
    attach_cost,
    build_cells,
    cell_confirm_metrics,
    feature_thresholds,
    load_labels,
    merge_block,
    segment_masks,
)

from nn_robot.backtest.costs import CostModel, CostsConfig  # noqa: E402
from nn_robot.data.labels_v2 import day_axis_split  # noqa: E402
from nn_robot.data.transport import repo_git_sha  # noqa: E402
from nn_robot.models.gbdt_v2 import PREDICTIONS_SCHEMA_V2  # noqa: E402

DEFAULT_LABELS_DIR = Path("data/processed/labels_v2/RUN-20261203-W02lab-1/long")
DEFAULT_MGRID = Path("data/processed/features_v4/M/grid/mgrid.parquet")
DEFAULT_FRONT = Path(
    "data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet")
DEFAULT_FAMILIES = Path("configs/contract_families.yaml")
DEFAULT_OUT_ROOT = Path("data/processed/models_edgebank/v1")
FEATURE = "close_loc_ma21"
CLUSTER = "F4"
SANITY_TOL_BASE = 0.005
SANITY_TOL_N = 25


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _within_day_pct(tbl: pd.DataFrame, col: str) -> pd.Series:
    """Within-day rank percentile (1 = best score) with NaN -> 0.

    ``tbl`` must be sorted deterministically (``day``, ``contract_id``);
    ties break by row order. Pure.
    """
    g = tbl.groupby("day", sort=False)[col]
    drank = g.rank(method="first", ascending=False)
    d_size = g.transform("size").astype(float)
    pct = drank / d_size
    return pct.fillna(0.0)


def sanity_confirm(df: pd.DataFrame, masks: dict, n_train: int) -> dict[str, Any]:
    """Reproduce the W1-M confirm terciles of close_loc_ma21 (fail-fast)."""
    thr = feature_thresholds(df, masks["search"], [FEATURE])
    cells = build_cells(df, [FEATURE], thr)
    okm = df["cost_ok"].fillna(False).to_numpy(bool)
    pop_ok = masks["confirm"] & okm
    global_base = float(df["y"].to_numpy(float)[pop_ok].mean())
    train_mask = masks["rank"] < int(n_train)
    rows: dict[str, dict[str, Any]] = {}
    for cell in cells:
        if cell["bin"] == "_na":
            continue
        m = cell_confirm_metrics(
            df, cell, masks["confirm"], int(masks["n_days"]["confirm"]),
            global_base, None, train_mask,
            folds=5, purge=30, embargo=5)
        rows[cell["bin"]] = {
            "base_cost_ok": float(m["base_cost_ok"]),
            "n_cost_ok": int(m["n_cost_ok"]),
            "lift": None if m["lift"] is None else float(m["lift"]),
            "wfcv_pos": int(m["wfcv"]["n_pos"]),
            "wfcv_computable": int(m["wfcv"]["n_computable"]),
        }
    expected = {
        "lo": (0.3582, 1689),
        "mid": (0.3065, 1501),
        "hi": (0.4321, 1208),
    }
    problems: list[str] = []
    for bin_, (e_base, e_n) in expected.items():
        got = rows.get(bin_)
        if got is None:
            problems.append(f"{bin_}: missing (expect base {e_base}, n {e_n})")
            continue
        db = abs(got["base_cost_ok"] - e_base)
        dn = abs(got["n_cost_ok"] - e_n)
        if db > SANITY_TOL_BASE or dn > SANITY_TOL_N:
            problems.append(
                f"{bin_}: base {got['base_cost_ok']:.4f} (expect {e_base}, "
                f"dev {db:.4f}) n {got['n_cost_ok']} (expect {e_n}, dev {dn})")
    return {
        "expected": expected,
        "observed": rows,
        "global_base_cost_ok": global_base,
        "pass": not problems,
        "problems": problems,
    }


def build_preds(df: pd.DataFrame, p_raw: pd.Series) -> pd.DataFrame:
    """Judge-ready frame: required ``PREDICTIONS_SCHEMA_V2`` + ``t1_ts`` extra.

    The 9 canonical columns are required in canonical order (schema contract);
    ``t1_ts`` is appended so the judge's per-row holding (``--holding-ts-col
    t1_ts``, P0 PLAN-20261205) is effective. ``validate_predictions`` only
    checks *presence* of the 9 columns, so an extra column is allowed.
    """
    out = pd.DataFrame({
        "contract_id": df["contract_id"].astype(str),
        "day": df["day"],
        "segment": df["segment"],
        "p_calibrated": p_raw.to_numpy(dtype=float),
        "p_raw": p_raw.to_numpy(dtype=float),
        "y": df["y"].to_numpy(dtype=int),
        "r_multiple": df["r_multiple"].to_numpy(dtype=float),
        "c_R": df["c_R"].to_numpy(dtype=float),
        "cluster": CLUSTER,
    })
    missing = [c for c in PREDICTIONS_SCHEMA_V2 if c not in out.columns]
    if missing:
        raise ValueError(f"output missing schema columns: {missing}")
    # t1_ts must be tz-naive UTC (judge merges it with the naive ``day`` axis
    # into one dense rank -- labels carry tz-aware t1_ts; labels_daily._dt_ns).
    if "t1_ts" in df.columns:
        idx = pd.DatetimeIndex(pd.to_datetime(df["t1_ts"], errors="coerce"))
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        out["t1_ts"] = idx.normalize().to_numpy(dtype="datetime64[ns]")
    else:
        out["t1_ts"] = np.datetime64("NaT", "ns")
    return out[list(PREDICTIONS_SCHEMA_V2) + ["t1_ts"]].reset_index(drop=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--labels-dir", default=str(DEFAULT_LABELS_DIR), type=Path)
    p.add_argument("--mgrid", default=str(DEFAULT_MGRID), type=Path)
    p.add_argument("--front", default=str(DEFAULT_FRONT), type=Path)
    p.add_argument("--families-config", default=str(DEFAULT_FAMILIES), type=Path)
    p.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT), type=Path)
    p.add_argument("--sanity-tol-base", default=SANITY_TOL_BASE, type=float)
    return p.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    global SANITY_TOL_BASE
    args = parse_args(argv)
    SANITY_TOL_BASE = float(args.sanity_tol_base)

    labels = load_labels(args.labels_dir)
    if len(labels) != 12940:
        raise SystemExit(f"labels: expected 12940 long rows, got {len(labels)}")
    block = pd.read_parquet(args.mgrid)
    if FEATURE not in block.columns:
        raise SystemExit(f"mgrid missing {FEATURE!r}")

    df = merge_block(labels, block)
    if len(df) != len(labels):
        raise SystemExit(
            f"merge multiplied rows: {len(labels)} -> {len(df)} (dup keys?)")

    front = pd.read_parquet(args.front)
    families = _load_families(args.families_config)
    go_ratios = _load_go_ratios(args.families_config)
    cost_model = CostModel(CostsConfig.from_yaml())
    df = attach_cost(df, front, families, go_ratios, cost_model)
    if df["c_R"].isna().any() or df["cost_ok"].isna().any():
        raise SystemExit("attach_cost left NaN c_R/cost_ok (check family map)")

    trade_days = np.unique(_dt_ns(front["day"]))
    split = day_axis_split(trade_days)

    # deterministic row order for rank computation; masks/segment are computed
    # AFTER the sort so boolean arrays stay aligned with the working rows.
    work = df.sort_values(["day", "contract_id"]).reset_index(drop=True)
    masks = segment_masks(work, trade_days, int(split.n_train), int(split.n_val))
    seg = pd.Series(np.where(
        masks["rank"] < int(split.n_train), "train",
        np.where(masks["rank"] < int(split.n_train + split.n_val), "val", "test")))
    work = work.assign(segment=seg)

    fval = pd.to_numeric(work[FEATURE], errors="coerce")

    sanity = sanity_confirm(work, masks, int(split.n_train))
    if not sanity["pass"]:
        raise SystemExit(f"SANITY FAIL: {json.dumps(sanity['problems'])}")

    thr = feature_thresholds(work, masks["search"], [FEATURE])
    q1, q2 = thr[FEATURE]
    pct = _within_day_pct(work.assign(fv=fval), "fv")
    notna = fval.notna().to_numpy()
    above = notna & (fval.to_numpy(dtype=float) > q2)

    variants = {
        "A": pct,
        "B": pd.Series(np.where(above, pct.to_numpy(dtype=float), 0.0),
                       index=work.index),
    }

    out_root = args.out_root / f"RUN-{args.run_id}"
    input_shas = {
        "labels_dir": str(args.labels_dir),
        "mgrid": _sha256(args.mgrid),
        "front": _sha256(args.front),
        "families_config": _sha256(args.families_config),
    }
    variant_info: dict[str, dict[str, Any]] = {}
    for name, pr in variants.items():
        preds = build_preds(work, pr)
        vdir = out_root / name
        vdir.mkdir(parents=True, exist_ok=True)
        pred_path = vdir / "predictions.parquet"
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        preds.to_parquet(pred_path, index=False)
        variant_info[name] = {
            "predictions_sha256": _sha256(pred_path),
            "n_rows": int(len(preds)),
            "n_train": int((preds["segment"] == "train").sum()),
            "n_val": int((preds["segment"] == "val").sum()),
            "n_test": int((preds["segment"] == "test").sum()),
            "n_p_raw_zero": int((preds["p_raw"] == 0.0).sum()),
            "n_p_raw_pos": int((preds["p_raw"] > 0.0).sum()),
        }

    manifest = {
        "artifact": "models_edgebank",
        "run_id": f"RUN-{args.run_id}",
        "description": "edge-bank rule predictions (M_* close_loc_ma21, long "
                       "only, ADR-0020 geometry) -- W0.3 pre-registered A/B",
        "git_sha": repo_git_sha(),
        "feature": FEATURE,
        "q1_search": float(q1), "q2_search": float(q2),
        "n_search_days": int(masks["n_days"]["search"]),
        "n_confirm_days": int(masks["n_days"]["confirm"]),
        "n_train_val_test_days": [
            int(split.n_train), int(split.n_val), int(split.n_test)],
        "sanity_confirm": sanity,
        "inputs": input_shas,
        "variants": variant_info,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "schema": list(PREDICTIONS_SCHEMA_V2),
        "cluster": CLUSTER,
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "run_id": manifest["run_id"],
        "q2_search": q2,
        "sanity_pass": sanity["pass"],
        "sanity": sanity["observed"],
        "sanity_global_base": sanity["global_base_cost_ok"],
        "variants": {k: {"sha256": v["predictions_sha256"][:16],
                         **{kk: vv for kk, vv in v.items()
                            if kk in ("n_rows", "n_val", "n_p_raw_zero")}}
                     for k, v in variant_info.items()},
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
