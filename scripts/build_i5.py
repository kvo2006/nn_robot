"""Build the I5 full-curve block (T-20261205-16): ``I5_*`` far-rank features.

Reads (read-only, never modified):
- labels ``data/processed/labels_v2/RUN-20261203-W02lab-1/long`` (W0.2 grid,
  12 940 ``(contract_id, day)``; symmetric with the short grid) -- the grid;
- the v3 daily lake ``data/raw/moex_iss_v3/RUN-.../daily`` merged with v1/v2
  later-wins (``front_v2.load_daily_lake``) -- the FULL curve of every family.

and writes:
    data/processed/features_v4/I5/v1/i5.parquet   (I5_SCHEMA rows)
    data/processed/features_v4/I5/v1/{run,manifest}.json
    data/processed/features_v4/I5/v1/coverage_by_family.csv
    reports/features-I5-v1-<run>.json

PIT: every I5 value at decision day ``D`` uses the family's last completed
day ``< D`` (``<= D-1`` only, ``attach_curve_to_labels``). 0 row drops:
``n_rows == len(labels)``. Deterministic (no RNG/network); rerun with the same
--run-id is byte-identical (fixed created_utc).

Usage:
    .\\scripts\\run.ps1 scripts\\build_i5.py --run-id RUN-...-i5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from nn_robot.data.features_i5 import (
    DEFAULT_FEATURES_I5_YAML,
    I5Config,
    I5_FEATURES,
    I5_SCHEMA,
    build_all_family_frames_i5,
)
from nn_robot.data.features_v4 import (
    attach_curve_to_labels,
    curve_coverage_report,
)
from nn_robot.data.front_v2 import UniverseV2Config, family_of_secid, load_daily_lake
from nn_robot.data.transport import repo_git_sha, sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UNIVERSE_V2_YAML = PROJECT_ROOT / "configs" / "universe_v2.yaml"
_FIXED_RUN_UTC = datetime(2026, 12, 5, 0, 0, 0, tzinfo=timezone.utc)
_RUN_TS_RE = re.compile(r"RUN-(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})-")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_timestamp(run_id: str) -> str:
    m = _RUN_TS_RE.match(str(run_id))
    if m:
        y, mo, d, hh, mi, ss = (int(x) for x in m.groups())
        return datetime(y, mo, d, hh, mi, ss, tzinfo=timezone.utc).isoformat()
    return _FIXED_RUN_UTC.isoformat()


def _load_yaml(path: Path) -> dict:
    import yaml
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "features_i5" not in raw:
        raise ValueError(f"{path}: expected top-level 'features_i5'")
    return raw["features_i5"]


def _load_labels(labels_dir: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    files = sorted(labels_dir.glob("*.parquet"), key=lambda p: p.stem)
    if not files:
        raise SystemExit(f"no label parquets under {labels_dir}")
    univ = UniverseV2Config.from_yaml(UNIVERSE_V2_YAML)
    parts: list[pd.DataFrame] = []
    family_of: dict[str, str] = {}
    for f in files:
        secid = f.stem
        asset = family_of_secid(secid, univ)
        if asset is None:
            raise SystemExit(f"{secid}: cannot map to a V2 family")
        family_of[secid] = asset
        parts.append(pd.read_parquet(f))
    return pd.concat(parts, ignore_index=True), family_of


def _build_block(labels: pd.DataFrame, family_of: dict[str, str],
                 frames: dict, feature_cols: list[str],
                 family_to_files: dict[str, list[str]]) -> pd.DataFrame:
    """Attach the I5 block to every label row (0 drops)."""
    parts: list[pd.DataFrame] = []
    for file_stem in sorted(family_to_files):
        asset = family_of[file_stem]
        labels_c = labels[labels["contract_id"].astype(str) == file_stem]
        parts.append(attach_curve_to_labels(
            labels_c, asset, frames, feature_cols))
    table = pd.concat(parts, ignore_index=True)
    table = table.sort_values(["contract_id", "day"], kind="stable") \
        .reset_index(drop=True)
    if len(table) != len(labels):
        raise SystemExit(
            f"block rows {len(table)} != label population {len(labels)} "
            f"-- misalignment")
    if not table["day"].notna().all():
        raise SystemExit("block contains NaT days")
    return table


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="scripts/build_i5.py", description="Build the I5 full-curve block")
    p.add_argument("--run-id", required=True)
    p.add_argument("--config", default=None, type=Path)
    p.add_argument("--labels-dir", default=None, type=Path)
    p.add_argument("--daily-dir", action="append", default=None, type=Path)
    p.add_argument("--out-root", default=None, type=Path)
    p.add_argument("--reports-root", default=None, type=Path)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config) if args.config else DEFAULT_FEATURES_I5_YAML
    raw = _load_yaml(cfg_path)
    config_sha = _sha256(cfg_path)

    labels_dir = Path(args.labels_dir) if args.labels_dir \
        else PROJECT_ROOT / raw["labels_dir"]
    daily_dirs = [Path(d) for d in raw["daily_dirs"]]
    if args.daily_dir:
        for d in args.daily_dir:
            if d not in daily_dirs:
                daily_dirs.append(d)
    out_root = Path(args.out_root) if args.out_root else PROJECT_ROOT / raw["out_root"]
    reports_root = Path(args.reports_root) if args.reports_root \
        else PROJECT_ROOT / raw["reports_root"]

    ict = I5Config(
        n_contracts=int(raw["n_contracts"]),
        far_start=int(raw["far_start"]),
        far_ref=int(raw["far_ref"]),
        ma_window=int(raw["ma_window"]),
        days_per_year=int(raw["days_per_year"]),
    )
    print(f"[build_i5] run={args.run_id} labels={labels_dir}")
    print(f"[build_i5] daily dirs (later wins): {daily_dirs}")

    univ = UniverseV2Config.from_yaml(UNIVERSE_V2_YAML)
    lake = load_daily_lake(daily_dirs)
    print(f"[build_i5] merged daily lake: {len(lake)} contracts")
    frames = build_all_family_frames_i5(lake, univ, ict)
    print(f"[build_i5] family frames: {sorted(frames)}")

    labels, family_of = _load_labels(labels_dir)
    label_files = sorted(labels_dir.glob("*.parquet"), key=lambda p: p.stem)
    family_to_files = {f.stem: None for f in label_files}  # order keeper
    print(f"[build_i5] labels: n_rows={len(labels)} "
          f"n_contracts={labels['contract_id'].nunique()}")

    table = _build_block(labels, family_of, frames, I5_FEATURES,
                         family_to_files)
    out_dir = out_root / "I5" / "v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    pq_path = out_dir / "i5.parquet"
    table[I5_SCHEMA].to_parquet(pq_path, index=False)
    pq_sha = _sha256(pq_path)

    cov = curve_coverage_report(table, family_of, I5_FEATURES)
    cov.to_csv(out_dir / "coverage_by_family.csv", index=False)
    cov_json = {r["asset"]: {"n_rows": int(r["n_rows"]),
                             "n_covered": int(r["n_covered"]),
                             "coverage": None if pd.isna(r["coverage"])
                             else float(r["coverage"])}
                for r in cov.to_dict("records")}
    total_cov = cov_json.get("TOTAL", {})
    per_feature = {col: float(table[col].notna().mean())
                   for col in I5_FEATURES}
    code_shas = {
        "scripts/build_i5.py": _sha256(Path(__file__).resolve()),
        "src/nn_robot/data/features_i5.py": _sha256(
            PROJECT_ROOT / "src" / "nn_robot" / "data" / "features_i5.py"),
    }
    meta = {
        "run_id": args.run_id, "version": "I5/v1", "block": "I5",
        "side": "long-grid (grid symmetric to short)",
        "git_sha": repo_git_sha(), "config_sha256": config_sha,
        "code_sha256": code_shas, "created_utc": _run_timestamp(args.run_id),
        "config": {"n_contracts": ict.n_contracts, "far_start": ict.far_start,
                   "far_ref": ict.far_ref, "ma_window": ict.ma_window,
                   "days_per_year": ict.days_per_year},
    }
    totals = {
        "n_labels": int(len(table)), "n_rows": int(len(table)),
        "n_covered": int(total_cov.get("n_covered", 0)),
        "coverage_total": total_cov.get("coverage"),
        "n_families": int(sum(1 for k in cov_json if k != "TOTAL")),
        "n_features": int(len(I5_FEATURES)),
    }
    run_doc = {**meta, "labels_dir": str(labels_dir),
               "daily_dirs": [str(d) for d in daily_dirs],
               "schema": I5_SCHEMA, "totals": totals,
               "coverage_by_family": cov_json,
               "feature_finite_share": per_feature}
    (out_dir / "run.json").write_text(
        json.dumps(run_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest_doc = {
        **meta, "labels_dir": str(labels_dir),
        "daily_dirs": [str(d) for d in daily_dirs],
        "artifacts": {
            "i5.parquet": {"sha256": pq_sha, "rows": int(len(table))},
            "coverage_by_family.csv": {
                "sha256": _sha256(out_dir / "coverage_by_family.csv"),
                "rows": int(len(cov))},
            "run.json": {"sha256": sha256_file(out_dir / "run.json")},
        },
        "totals": totals, "coverage_by_family": cov_json,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    reports_root.mkdir(parents=True, exist_ok=True)
    report_json = {**meta, "totals": totals, "schema": I5_SCHEMA,
                   "parquet_sha256": pq_sha,
                   "coverage_by_family": cov_json,
                   "feature_finite_share": per_feature}
    (reports_root / f"features-I5-v1-{args.run_id}.json").write_text(
        json.dumps(report_json, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[build_i5] I5/v1: n={len(table)} "
          f"coverage={total_cov.get('coverage')} sha {pq_sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
