"""Build the F4/v1 feature store (PLAN-20261203-goal-recovery section W2, trial T-12).

Aligns the canonical ADR-0020 labels (long ``RUN-20261203-W02lab-1`` + short
``RUN-20261203-W03lab-short``, 12 940 rows each) with the feature blocks
G/C (from the F3/v1 store), X/R/E (model columns only) and the W1 blocks
S/K/B/V, into one table with ``side`` as an input channel:

    data/processed/features_v4/F4/v1/f4.parquet
    data/processed/features_v4/F4/v1/{manifest,run}.json
    reports/f4-store-<run_id>.json

Rules (task contract):
- F3 features are ONLY its G(47)/C(7)/X(12)/R(7)/E(6) = 79 model columns -- no
  M_*, no cluster/`*_na`/g_na, no label metadata as features.
- The F3 store must cover the label grid (missing > 0.1% -> BLOCKED, no fill).
- S/K/B/V must align exactly to the label grid (0 left_only / right_only).
- ``side``: 0=long, 1=short; ``split`` from the front-calendar day axis
  (1998 days) exactly as labels_v2.day_axis_split; purge/embargo recorded only.
- Output ordered by (contract_id, day, side); byte-deterministic parquet.

Determinism: no RNG/network/GPU; same inputs -> byte-identical parquet (SHA256
in the report); only ``created_utc`` differs in the JSONs.

Usage:
    .\\scripts\\run.ps1 scripts\\build_f4.py --run-id RUN-<id>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from nn_robot.data.f3_store import (
    assert_expected_model_columns,
    model_columns_from_manifest,
)
from nn_robot.data.f4_store import (
    F4_BLOCK_ORDER,
    F4_CORE_COLUMNS,
    assemble_f4,
    block_ablation_f4,
    f4_schema,
    key_set,
)
from nn_robot.data.labels_v2 import day_axis_split

logger = logging.getLogger("build_f4")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_F4_YAML = PROJECT_ROOT / "configs" / "f4_store.yaml"

# Column count pins from the P3 gate (expected by the frozen manifests).
_XRE_COUNTS = {"X": 12, "R": 7, "E": 6}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="F4/v1 feature store from canonical labels + frozen blocks (W2).")
    parser.add_argument("--run-id", required=True, help="artifact run id, e.g. RUN-<id>")
    parser.add_argument("--config", default=None, type=Path)
    parser.add_argument("--out-root", default=None, type=Path)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str | None:
    import subprocess

    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=PROJECT_ROOT, timeout=10,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:  # pragma: no cover - best-effort
        return None
    return None


def _load_label_dir(labels_dir: Path) -> pd.DataFrame:
    files = sorted(labels_dir.glob("*.parquet"), key=lambda p: p.stem)
    if not files:
        raise SystemExit(f"no label parquets in {labels_dir}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def _load_split_from_run(labels_dir: Path) -> dict | None:
    run_path = labels_dir / "run.json"
    if not run_path.exists():
        return None
    raw = json.loads(run_path.read_text(encoding="utf-8"))
    split = raw.get("split") if isinstance(raw, dict) and "split" in raw else raw
    needed = ("n_days_total", "n_days_train", "n_days_val", "n_days_test",
              "boundary_train_val", "boundary_val_test", "purge_days", "embargo_days")
    if not isinstance(split, dict) or any(k not in split for k in needed):
        raise SystemExit(f"{labels_dir}/run.json: split missing keys {needed}")
    return {k: (int(split[k]) if k.startswith("n_") or k in ("purge_days", "embargo_days")
                else str(split[k])) for k in needed}


def _block_parquet_sha(manifest_dir: Path, brand: str) -> str | None:
    m = json.loads((manifest_dir / "manifest.json").read_text(encoding="utf-8"))
    art = m.get("artifacts")
    if isinstance(art, dict):
        for name, meta in art.items():
            if name.startswith(brand.lower()) and name.endswith(".parquet") \
                    and isinstance(meta, dict):
                return str(meta.get("sha256", ""))
    return None


def _load_f3_run(f3_dir: Path) -> dict:
    m = json.loads((f3_dir / "run.json").read_text(encoding="utf-8"))
    return m


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg_path = Path(args.config) if args.config else DEFAULT_F4_YAML
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    f4 = raw["f4"]
    if not isinstance(f4, dict):
        raise SystemExit(f"{cfg_path}: expected 'f4' section")

    # ---- inputs ---------------------------------------------------------------
    labels_long = PROJECT_ROOT / f4["labels_long"]
    labels_short = PROJECT_ROOT / f4["labels_short"]
    f3_path = PROJECT_ROOT / f4["f3_store"]
    block_root = PROJECT_ROOT / f4["block_root"]
    front_cal_path = PROJECT_ROOT / f4["front_calendar"]
    if not (labels_long.is_dir() and labels_short.is_dir()):
        raise SystemExit(f"labels dirs not found: {labels_long} / {labels_short}")
    if not f3_path.exists():
        raise SystemExit(f"F3 store not found: {f3_path}")
    if not front_cal_path.exists():
        raise SystemExit(f"front_calendar not found: {front_cal_path}")

    expected_long = _load_split_from_run(labels_long)
    expected_short = _load_split_from_run(labels_short)
    if expected_long != expected_short:
        raise SystemExit(
            "long/short labels run.json splits differ:\n"
            f"  long  {expected_long}\n  short {expected_short}")
    expected = expected_long

    # day-axis split over the front-calendar trading days (NOT the 1211-day
    # label grid) -- identical axis to labels_v2.day_axis_split at labeling time.
    front_cal = pd.read_parquet(front_cal_path)
    trade_days = np.sort(np.unique(
        pd.to_datetime(front_cal["day"], errors="coerce").dt.normalize()
        .to_numpy(dtype="datetime64[ns]")))
    if len(trade_days) != int(expected["n_days_total"]):
        raise SystemExit(
            f"front-calendar days {len(trade_days)} != labels n_days_total "
            f"{expected['n_days_total']}")
    split = day_axis_split(trade_days, train_fraction=0.70,
                           validation_fraction=0.15, test_fraction=0.15)
    for attr, key in (("n_train", "n_days_train"), ("n_val", "n_days_val"),
                      ("n_test", "n_days_test")):
        if int(getattr(split, attr)) != int(expected[key]):
            raise SystemExit(
                f"DaySplit {attr} {int(getattr(split, attr))} != labels "
                f"{key} {expected[key]}")
    for attr, key in (("boundary_train_val", "boundary_train_val"),
                      ("boundary_val_test", "boundary_val_test")):
        got = pd.Timestamp(getattr(split, attr)).strftime("%Y-%m-%d")
        if got != expected[key]:
            raise SystemExit(f"DaySplit {key} {got} != labels {expected[key]}")
    logger.info("DaySplit: %d/%d/%d days, train->val %s, val->test %s (purge=%s, "
                "embargo=%s)", split.n_train, split.n_val, split.n_test,
                split.boundary_train_val.date(), split.boundary_val_test.date(),
                expected["purge_days"], expected["embargo_days"])

    labels_dfs = {
        "long": (_load_label_dir(labels_long), 0, labels_long),
        "short": (_load_label_dir(labels_short), 1, labels_short),
    }
    # label-grid days must be a subset of the front-calendar axis
    for name, (df, _side, _d) in labels_dfs.items():
        dset = set(pd.to_datetime(df["day"], errors="coerce").dt.normalize())
        fset = set(pd.DatetimeIndex(trade_days))
        lap = dset - fset
        if lap:
            raise SystemExit(f"{name}: {len(lap)} label days outside the front "
                             f"calendar axis; sample {sorted(lap)[:5]}")

    # ---- blocks ---------------------------------------------------------------
    f3 = pd.read_parquet(f3_path)
    blocks = {"F3": f3}
    blocks_meta: dict[str, dict] = {}
    for blk in F4_BLOCK_ORDER:
        p = PROJECT_ROOT / f4["blocks"][blk]
        if not p.exists():
            raise SystemExit(f"block {blk}: {p} not found")
        blocks[blk] = pd.read_parquet(p)
        sha = _block_parquet_sha(p.parent, blk)
        if not sha:
            raise SystemExit(f"block {blk}: no artifacts.<brand>.parquet.sha256 "
                             f"in {p.parent / 'manifest.json'}")
        blocks_meta[blk] = {"sha256": sha}

    # X/R/E model columns pinned by the frozen P3 manifests (source of truth).
    x_model: list[str] = []
    r_model: list[str] = []
    e_model: list[str] = []
    for block in ("X", "R", "E"):
        man_dir = block_root / block / "v1"
        cols = model_columns_from_manifest(
            json.loads((man_dir / "manifest.json").read_text(encoding="utf-8")),
            block)
        assert_expected_model_columns(block, cols)
        if len(cols) != _XRE_COUNTS[block]:
            raise SystemExit(f"{block}: got {len(cols)} model columns")
        (x_model if block == "X" else r_model if block == "R" else e_model
         ).extend(cols)

    # per-block input shas (G/C/X/R/E from the frozen F3 run.json inputs.blocks;
    # S/K/B/V from their own manifests).
    f3_run = _load_f3_run(f3_path.parent)
    for blk in ("G", "C", "X", "R", "E"):
        sha = f3_run.get("inputs", {}).get("blocks", {}).get(blk, {}).get("sha256")
        blocks_meta[blk] = {"sha256": sha}

    # ---- assemble -------------------------------------------------------------
    long_df, short_df = labels_dfs["long"][0], labels_dfs["short"][0]
    try:
        out = assemble_f4(
            long_df, short_df, blocks,
            x_model=x_model, r_model=r_model, e_model=e_model,
            split=split,
            f3_tolerance=float(f4.get("f3_coverage_tolerance", 0.001)),
            hazard_bins=int(f4.get("hazard_bins", 8)),
        )
    except ValueError as exc:  # >0.1% F3 gap / S/K/B/V misalignment -> BLOCKED
        print("BLOCKED: F4 assembly failed (no improvised fill):", file=sys.stderr)
        print(f"  {exc}", file=sys.stderr)
        return 2

    schema = f4_schema(x_model, r_model, e_model,
                       {blk: [c for c in out.columns
                              if c.startswith(blk.lower() + "_")]
                        for blk in F4_BLOCK_ORDER})
    assert list(out.columns) == schema, "F4 schema order mismatch"
    assert len(out) == 2 * len(long_df), "F4 row count != 2 x labels grid"

    # no row outside the W1 block / F3 coverage was introduced by the merge
    grid_keys = key_set(pd.concat([long_df[["contract_id", "day"]],
                                   short_df[["contract_id", "day"]]]))
    n_grid = len(grid_keys)

    # segment counts on the day-axis split (no purge applied in the store)
    segments: dict[str, dict[str, int]] = {}
    for seg in ("train", "val", "test"):
        m = (out["split"] == seg).to_numpy()
        if m.any():
            segments[seg] = {
                "n": int(m.sum()),
                "n_pos": int(pd.to_numeric(out.loc[m, "y"], errors="coerce")
                             .fillna(0).sum()),
            }

    ablation = block_ablation_f4(out, blocks_meta, x_model=x_model,
                                 r_model=r_model, e_model=e_model)
    n_features = len(schema) - len(F4_CORE_COLUMNS)

    # ---- write ----------------------------------------------------------------
    out_root = Path(args.out_root or PROJECT_ROOT / f4["out_root"]) / f4["version"]
    out_root.mkdir(parents=True, exist_ok=True)
    parquet_path = out_root / "f4.parquet"
    out.to_parquet(parquet_path, index=False)
    f4_sha = _sha256(parquet_path)

    config_sha = _sha256(cfg_path)
    git_sha = _git_sha()
    code_hashes = {
        "scripts/build_f4.py": _sha256(Path(__file__).resolve()),
        "src/nn_robot/data/f4_store.py": _sha256(
            PROJECT_ROOT / "src" / "nn_robot" / "data" / "f4_store.py"),
    }

    meta = {
        "run_id": args.run_id,
        "feature_set": f4["feature_set"],
        "version": f4["version"],
        "labels_long": str(labels_long),
        "labels_short": str(labels_short),
        "f3_store": str(f3_path),
        "front_calendar": str(front_cal_path),
        "git_sha": git_sha,
        "config_sha256": config_sha,
        "code_sha256": code_hashes,
        "seed": None,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": {
            "labels_long_run_json_sha256": _sha256(labels_long / "run.json"),
            "labels_long_manifest_sha256": _sha256(labels_long / "manifest.json"),
            "labels_short_run_json_sha256": _sha256(labels_short / "run.json"),
            "labels_short_manifest_sha256": _sha256(labels_short / "manifest.json"),
            "f3_parquet_sha256": str(
                f3_run.get("determinism", {}).get("f3_parquet_sha256")),
            "f3_run_json_sha256": _sha256(f3_path.parent / "run.json"),
            "blocks": blocks_meta,
        },
        "model_columns": {"X": x_model, "R": r_model, "E": e_model},
        "split_record": {
            "axis": "front-calendar day axis",
            "n_days_total": int(expected["n_days_total"]),
            "n_days_train": int(expected["n_days_train"]),
            "n_days_val": int(expected["n_days_val"]),
            "n_days_test": int(expected["n_days_test"]),
            "boundary_train_val": expected["boundary_train_val"],
            "boundary_val_test": expected["boundary_val_test"],
            "purge_days": int(expected["purge_days"]),
            "embargo_days": int(expected["embargo_days"]),
            "labels_grid_days": len(set(
                pd.to_datetime(long_df["day"], errors="coerce").dt.normalize())),
        },
    }
    run_doc = {
        **meta,
        "totals": {
            "n_rows": len(out),
            "n_contracts": int(out["contract_id"].nunique()),
            "n_sides": 2,
            "n_grid_rows": int(2 * len(long_df)),
            "n_columns": int(len(schema)),
            "n_feature_columns": n_features,
            "n_core_columns": int(len(F4_CORE_COLUMNS)),
        },
        "segment_counts": segments,
        "labels_split_reference": {
            "rows_train": int(expected_long["rows_train"]) if "rows_train" in expected_long else None,
        },
        "ablation": ablation,
        "schema": schema,
        "determinism": {
            "f4_parquet_sha256": f4_sha,
            "config_sha256": config_sha,
            "git_sha": git_sha,
        },
    }
    (out_root / "run.json").write_text(
        json.dumps(run_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "manifest.json").write_text(
        json.dumps({**meta, "f4_parquet_sha256": f4_sha, "schema": schema,
                    "segment_counts": segments, "ablation": ablation},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    report_path = (PROJECT_ROOT / f4["reports_root"]
                   / f"f4-store-{args.run_id}.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps({
            "run_id": args.run_id,
            "labels_long": str(labels_long),
            "labels_short": str(labels_short),
            "n_rows": len(out),
            "n_columns": int(len(schema)),
            "n_feature_columns": n_features,
            "n_grid_rows": int(n_grid),
            "segment_counts": segments,
            "split_record": meta["split_record"],
            "ablation": ablation,
            "model_columns": meta["model_columns"],
            "f4_parquet_sha256": f4_sha,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- concise summary --------------------------------------------------------
    print("=" * 70)
    print(f"F4/v1 feature store  run_id={args.run_id}  version={f4['version']}")
    print(f"  labels : long {len(long_df)} / short {len(short_df)} "
          f"(grid {n_grid} keys, {len(out)} rows, 0 drop)")
    print(f"  split  : {split.n_train}/{split.n_val}/{split.n_test} days "
          f"(purge={expected['purge_days']}, embargo={expected['embargo_days']})")
    for seg in ("train", "val", "test"):
        if seg in segments:
            print(f"    {seg:5s}: {segments[seg]['n']:5d} rows, "
                  f"{segments[seg]['n_pos']} pos")
    print(f"  columns: {len(schema)} total = {len(F4_CORE_COLUMNS)} core "
          f"+ {n_features} features")
    print(f"  ablation: " + json.dumps(
        {k: (v.get("n_columns"), v.get("coverage")) for k, v in ablation.items()}))
    print(f"  parquet : {parquet_path} (sha {f4_sha[:12]}\u2026)")
    print(f"  report  : {report_path}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
