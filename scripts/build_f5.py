"""Build the F5/v1 feature store (PLAN-20261204 step 2 -> 3, ADR-0023, TRIALS
T-20261204-04): ``F5 = F4 store + O_*`` 22-feature block.

    data/processed/features_v5/F5/v1/f5.parquet   (0 drop, 25 880 rows)
    data/processed/features_v5/F5/v1/{run,manifest}.json
    reports/f5-store-<run_id>.json

Contract (pinned by ``dataset_v5``): F4 core columns are preserved exactly as
stored (``split`` left as-is; the D5 adapter renames ``split -> segment``), the
``O_*`` columns are appended in spec §4 order, and the feature count is exactly
``F4 (160) + O_* (22) = 182``.  Determinism: no RNG/network/GPU; same inputs
-> byte-identical parquet (SHA256 in run/manifest/report).

Usage:
    .\\scripts\\run.ps1 scripts\\build_f5.py --config configs/f5_store.yaml --run-id RUN-<id>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from nn_robot.data.f4_store import key_set as f4_key_set
from nn_robot.data.f5_store import O_FEATURES, assemble_f5
from nn_robot.data.options_ingest import sha256_file
from nn_robot.data.transport import repo_git_sha

logger = logging.getLogger("build_f5")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_F5_YAML = PROJECT_ROOT / "configs" / "f5_store.yaml"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="scripts/build_f5.py",
                                description="F5/v1 feature store (F4 + O_*)")
    p.add_argument("--config", default=None, type=Path)
    p.add_argument("--run-id", required=True)
    p.add_argument("--out-root", default=None, type=Path)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg_path = Path(args.config) if args.config else DEFAULT_F5_YAML
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    f5 = raw["f5_store"]
    if not isinstance(f5, dict):
        raise SystemExit(f"{cfg_path}: expected 'f5_store' section")

    f4_path = PROJECT_ROOT / f5["f4_store"]
    o_path = PROJECT_ROOT / f5["o_block"]
    for name, p in (("f4_store", f4_path), ("o_block", o_path)):
        if not p.exists():
            raise SystemExit(f"{name} not found: {p}")

    f4 = pd.read_parquet(f4_path)
    o_block = pd.read_parquet(o_path)
    n_grid = len(f4_key_set(f4[["contract_id", "day"]]))
    logger.info("F4: %d rows / %d unique keys; O_*: %d rows",
                len(f4), n_grid, len(o_block))

    out = assemble_f5(f4, o_block,
                      o_features=O_FEATURES,
                      expected_o=int(f5.get("expected_o_features", 22)))
    assert len(out) == len(f4), "F5 row count != F4 row count"
    o_cols = [c for c in out.columns if str(c).startswith("o_")]
    assert len(o_cols) == 22, f"F5 O_* column count {len(o_cols)} != 22"

    # feature count check = 182 (160 F4 + 22 O_*) vs the 8 F4 core columns.
    core = ["contract_id", "day", "side", "split", "y",
            "r_multiple", "barrier", "hazard"]
    for c in core:
        if c not in out.columns:
            raise SystemExit(f"F5 store missing core column {c}")
    n_feat = len([c for c in out.columns if c not in core])
    if n_feat != 182:
        raise SystemExit(f"F5 feature count {n_feat} != 182 (160 F4 + 22 O_*)")

    # ---- write --------------------------------------------------------------
    out_root = Path(args.out_root) if args.out_root else PROJECT_ROOT / f5["out_root"]
    out_root = out_root / f5["feature_set"] / f5["version"]
    out_root.mkdir(parents=True, exist_ok=True)
    pq = out_root / "f5.parquet"
    out.to_parquet(pq, index=False)
    pq_sha = sha256_file(pq)

    seg = out["split"].astype(str) if "split" in out.columns else None
    segments = {}
    if seg is not None:
        for s in ("train", "val", "test"):
            m = (seg == s).to_numpy()
            if m.any():
                segments[s] = {
                    "n": int(m.sum()),
                    "n_pos": int(pd.to_numeric(out.loc[m, "y"],
                                               errors="coerce").fillna(0).sum()),
                }

    run_doc = {
        "run_id": args.run_id,
        "feature_set": f5["feature_set"],
        "version": f5["version"],
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": repo_git_sha(),
        "config_sha256": _sha256(cfg_path),
        "inputs": {
            "f4_store": str(f4_path),
            "o_block": str(o_path),
            "f4_parquet_sha256": sha256_file(f4_path),
            "o_block_sha256": sha256_file(o_path),
            "n_o_columns": int(len(o_cols)),
        },
        "totals": {
            "n_rows": int(len(out)),
            "n_contracts": int(out["contract_id"].nunique()),
            "n_sides": int(out["side"].nunique()),
            "n_columns": int(len(out.columns)),
            "n_core_columns": int(len(core)),
            "n_feature_columns": n_feat,
            "n_F4_features": n_feat - 22,
            "n_O_features": 22,
        },
        "segment_counts": segments,
        "schema": list(out.columns),
        "o_features": o_cols,
        "determinism": {"f5_parquet_sha256": pq_sha,
                        "config_sha256": _sha256(cfg_path)},
    }
    (out_root / "run.json").write_text(
        json.dumps(run_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "manifest.json").write_text(
        json.dumps({**run_doc,
                    "artifacts": {"f5.parquet": {"sha256": pq_sha,
                                                 "rows": int(len(out))},
                                  "run.json": {"sha256": sha256_file(out_root / "run.json")}}},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    report_path = PROJECT_ROOT / f5["reports_root"] / f"f5-store-{args.run_id}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({
        "run_id": args.run_id,
        "n_rows": int(len(out)),
        "n_columns": int(len(out.columns)),
        "n_feature_columns": n_feat,
        "segment_counts": segments,
        "f5_parquet_sha256": pq_sha,
        "o_block_sha256": sha256_file(o_path),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 70)
    print(f"F5/v1 feature store  run_id={args.run_id}  version={f5['version']}")
    print(f"  F4 : {len(f4)} rows / {n_grid} keys; O_* : {len(o_block)} rows")
    print(f"  F5 : {len(out)} rows (0 drop), {n_feat} features "
          f"= {n_feat - 22} F4 + {len(o_cols)} O_*")
    for s, v in segments.items():
        print(f"    {s:5s}: {v['n']} rows, {v['n_pos']} pos")
    print(f"  parquet: {pq} (sha {pq_sha[:12]}...)")
    print(f"  report : {report_path}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
