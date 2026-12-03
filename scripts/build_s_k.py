"""Build the W1 feature blocks ``S_*`` (settlement/OI-flow) and ``K_*`` (curve
3rd/4th) from the already-downloaded v3 daily lake (PLAN-20261203 W1).

Reads (read-only, never modified):
- labels ``data/processed/labels_v2/RUN-20261203-W02lab-1/[long|short]`` (W0.2
  canonical ADR-0020 geometry) -- the (contract_id, day) decision grid;
- the v3 daily lake ``data/raw/moex_iss_v3/RUN-.../daily`` (full 11-column
  DAILY_HISTORY_COLUMNS) merged with v1/v2 later-wins so every label front
  keeps full history (``front_v2.load_daily_lake``, later roots win);

and writes per side:
    data/processed/features_v4/S/v1/s.parquet   (S_V4_SCHEMA rows)
    data/processed/features_v4/S/v1/{run,manifest}.json
    data/processed/features_v4/K/v1/k.parquet   (K_V4_SCHEMA rows)
    data/processed/features_v4/K/v1/{run,manifest}.json
    reports/features-S-v1-<run>.json / features-K-v1-<run>.json

PIT: every S/K value at decision day ``D`` uses the family's last completed
day ``< D`` (data ``<= D-1`` only, ``attach_curve_to_labels``). 0 row drops:
``n_rows == len(labels)``. Deterministic (no RNG/network); rerun with the same
--run-id is byte-identical (fixed created_utc).

Usage:
    .\\scripts\\run.ps1 scripts\\build_s_k.py --run-id RUN-... --side long
        --labels-dir data\\processed\\labels_v2\\RUN-20261203-W02lab-1\\long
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

from nn_robot.data.features_v4 import (
    DEFAULT_SK_FEATURES_V4_YAML,
    K_V4_FEATURES,
    K_V4_SCHEMA,
    S_V4_FEATURES,
    S_V4_SCHEMA,
    attach_curve_to_labels,
    build_all_family_frames,
    curve_coverage_report,
)
from nn_robot.data.front_v2 import UniverseV2Config, family_of_secid, load_daily_lake
from nn_robot.data.transport import repo_git_sha, sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UNIVERSE_V2_YAML = PROJECT_ROOT / "configs" / "universe_v2.yaml"
DEFAULT_OUT_ROOT = PROJECT_ROOT / "data" / "processed" / "features_v4"
DEFAULT_REPORTS = PROJECT_ROOT / "reports"
# merged daily lake: frozen v1 + v2 + the full-column v3 re-ingest (later wins)
DEFAULT_DAILY = [
    Path("data/raw/moex_iss/daily/RUN-20261128-211210-3fe426b"),
    Path("data/raw/moex_iss_v2/RUN-20261130-214437-b199927/daily"),
    Path("data/raw/moex_iss_v3/RUN-20261202-114407-209a008/daily"),
]
FIXED_RUN_UTC = datetime(2026, 12, 3, 0, 0, 0, tzinfo=timezone.utc)
_RUN_TS_RE = re.compile(r"RUN-(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})-")
SIDES = {"long": 1, "short": -1}


def _run_timestamp(run_id: str) -> str:
    """Deterministic created_utc (labels_daily convention)."""
    m = _RUN_TS_RE.match(str(run_id))
    if m:
        y, mo, d, h, mi, s = (int(x) for x in m.groups())
        return datetime(y, mo, d, h, mi, s, tzinfo=timezone.utc).isoformat()
    return FIXED_RUN_UTC.isoformat()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_labels(labels_dir: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    """Concatenate all label parquets (deterministic order) + family_of map."""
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


def _build_block(labels: pd.DataFrame, family_of: dict[str, str], frames: dict,
                 feature_cols: list[str], univ: UniverseV2Config,
                 family_to_files: dict[str, list[str]]) -> pd.DataFrame:
    """Attach the S or K block to every label row (0 drops)."""
    parts: list[pd.DataFrame] = []
    for file_stem in sorted(family_to_files):
        asset = family_of[file_stem]
        labels_c = labels[labels["contract_id"].astype(str) == file_stem]
        parts.append(attach_curve_to_labels(
            labels_c, asset, frames, feature_cols))
    table = pd.concat(parts, ignore_index=True)
    table = table.sort_values(["contract_id", "day"], kind="stable").reset_index(drop=True)
    if len(table) != len(labels):
        raise SystemExit(
            f"block rows {len(table)} != label population {len(labels)} -- misalignment")
    if not table["day"].notna().all():
        raise SystemExit("block contains NaT days")
    return table


def _write_block(out_root: Path, parquet_name: str, table: pd.DataFrame,
                 schema: list[str], family_of: dict[str, str],
                 feature_cols: list[str], run_id: str, side: str,
                 labels_dir: str, daily_dirs: list[str],
                 config_sha256: str, code_shas: dict[str, str],
                 report_path: Path) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    pq_path = out_root / parquet_name
    table[schema].to_parquet(pq_path, index=False)
    pq_sha = _sha256(pq_path)
    cov = curve_coverage_report(table, family_of, feature_cols)
    cov.to_csv(out_root / "coverage_by_family.csv", index=False)
    cov_json = {r["asset"]: {"n_rows": int(r["n_rows"]),
                             "n_covered": int(r["n_covered"]),
                             "coverage": None if pd.isna(r["coverage"])
                             else float(r["coverage"])}
                for r in cov.to_dict("records")}
    total_cov = cov_json.get("TOTAL", {})
    per_feature = {col: float(table[col].notna().mean()) for col in feature_cols}
    meta = {
        "run_id": run_id,
        "version": "S/v1" if parquet_name == "s.parquet" else "K/v1",
        "block": parquet_name[0].upper(),
        "side": side,
        "git_sha": repo_git_sha(),
        "config_sha256": config_sha256,
        "code_sha256": code_shas,
        "created_utc": _run_timestamp(run_id),
    }
    totals = {
        "n_labels": int(len(table)),
        "n_rows": int(len(table)),
        "n_covered": int(total_cov.get("n_covered", 0)),
        "coverage_total": total_cov.get("coverage"),
        "n_families": int(sum(1 for k in cov_json if k != "TOTAL")),
    }
    run_doc = {**meta, "labels_dir": labels_dir, "daily_dirs": daily_dirs,
               "schema": schema, "totals": totals,
               "coverage_by_family": cov_json, "feature_finite_share": per_feature}
    (out_root / "run.json").write_text(
        json.dumps(run_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest_doc = {
        **meta, "labels_dir": labels_dir, "daily_dirs": daily_dirs,
        "artifacts": {
            parquet_name: {"sha256": pq_sha, "rows": int(len(table))},
            "coverage_by_family.csv": {
                "sha256": _sha256(out_root / "coverage_by_family.csv"),
                "rows": int(len(cov))},
            "run.json": {"sha256": sha256_file(out_root / "run.json")},
        },
        "totals": totals, "coverage_by_family": cov_json,
    }
    (out_root / "manifest.json").write_text(
        json.dumps(manifest_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_json = {**meta, "totals": totals, "schema": schema,
                   "parquet_sha256": pq_sha,
                   "coverage_by_family": cov_json,
                   "feature_finite_share": per_feature}
    report_path.write_text(
        json.dumps(report_json, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  {parquet_name}: n={len(table)} coverage={total_cov.get('coverage')} "
          f"sha {pq_sha}")

    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build W1 feature blocks S_* (settlement/OI-flow) and "
                    "K_* (curve 3rd/4th) from the v3 daily lake.")
    p.add_argument("--run-id", required=True)
    p.add_argument("--side", default="long", choices=sorted(SIDES))
    p.add_argument("--labels-dir", required=True, type=Path)
    p.add_argument("--out-root", default=DEFAULT_OUT_ROOT, type=Path)
    p.add_argument("--reports-root", default=DEFAULT_REPORTS, type=Path)
    p.add_argument("--features-yaml", default=None, type=Path)
    p.add_argument("--daily-dir", action="append", default=None, type=Path)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    yaml_path = args.features_yaml or DEFAULT_SK_FEATURES_V4_YAML
    config_sha = _sha256(yaml_path)
    code_shas = {"scripts/build_s_k.py": _sha256(Path(__file__).resolve()),
                 "src/nn_robot/data/features_v4.py": _sha256(
                     PROJECT_ROOT / "src" / "nn_robot" / "data" / "features_v4.py")}

    labels_dir = args.labels_dir
    if not labels_dir.is_dir():
        raise SystemExit(f"labels-dir not found: {labels_dir}")
    daily_dirs = [str(d) for d in DEFAULT_DAILY]
    if args.daily_dir:
        for d in args.daily_dir:
            p = str(d)
            if p not in daily_dirs:
                daily_dirs.append(p)
    print(f"[build_s_k] run={args.run_id} side={args.side}")
    print(f"[build_s_k] labels={labels_dir}")
    print(f"[build_s_k] daily dirs (later wins): {daily_dirs}")

    univ = UniverseV2Config.from_yaml(UNIVERSE_V2_YAML)
    lake = load_daily_lake([Path(d) for d in daily_dirs])
    print(f"[build_s_k] merged daily lake: {len(lake)} contracts (v1+v2+v3)")
    frames = build_all_family_frames(lake, univ)
    print(f"[build_s_k] curve frames: {sorted(frames)}")

    labels, family_of = _load_labels(labels_dir)
    label_files = sorted(labels_dir.glob("*.parquet"), key=lambda p: p.stem)
    family_to_files = {f.stem: None for f in label_files}  # order keeper

    print(f"[build_s_k] labels: n_rows={len(labels)} n_contracts="
          f"{labels['contract_id'].nunique()}")

    for block, feature_cols, schema, parquet_name in (
            ("S", S_V4_FEATURES, S_V4_SCHEMA, "s.parquet"),
            ("K", K_V4_FEATURES, K_V4_SCHEMA, "k.parquet")):
        print(f"[build_s_k] building {block} block ...")
        table = _build_block(labels, family_of, frames, feature_cols,
                             univ, family_to_files)
        out_root = args.out_root / f"{block}/v1"
        report_path = args.reports_root / f"features-{block}-v1-{args.run_id}.json"
        _write_block(out_root, parquet_name, table, schema, family_of,
                     feature_cols, args.run_id, args.side, str(labels_dir),
                     daily_dirs, config_sha, code_shas, report_path)
    print("[build_s_k] done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
