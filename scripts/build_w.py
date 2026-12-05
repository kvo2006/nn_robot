"""Build the W3 ``W_*`` global-macro block (PLAN-20261205 §W3, T-20261205-14).

Reads (read-only):
- the cached raw macro series from ``data/raw/external/w_venue/<run>/`` (fetched
  by ``scripts/features_w.py``; per-key normalized (TRADEDATE, CLOSE) parquet);
- the decision grid = unique ``(contract_id, day)`` keys of the long labels
  ``RUN-20261203-W02lab-1/long`` (12 940 rows, ADR-0020 geometry).

and writes:
    data/processed/features_v4/W/v1/w.parquet   (W_SCHEMA rows)
    data/processed/features_v4/W/v1/{run,manifest}.json
    data/processed/features_v4/W/v1/coverage_by_family.csv
    reports/features-W-v1-<run>.json
    reports/w1-W-<run>.json|md                  (raw coverage/status only)

PIT: every W_* value at decision day ``D`` uses the last completed macro day
strictly before ``D`` (``<= D-1``; US closes and ^TNX/^VIX all complete after
15:45 UTC, so day-D US closes are never used). 0 row drops
(n_rows == len(grid)); missing -> NaN (coverage reported per family/feature).
Deterministic (no RNG/network; raw cache reused; created_utc fixed from
run-id): rerunning with the same ``--run-id`` is byte-identical for the parquet
and the JSON reports.

Usage:
    .\\scripts\\run.ps1 scripts\\build_w.py --run-id RUN-20261205-HHMMSS-w1w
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

from nn_robot.data.features_w import (
    DEFAULT_FEATURES_W_YAML,
    W1MacroConfig,
    W_FEATURES,
    W_SCHEMA,
)
from nn_robot.data.front_v2 import UniverseV2Config, family_of_secid
from nn_robot.data.transport import repo_git_sha, sha256_file
from nn_robot.data.w1_bv import alignment_stats, coverage_by_family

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
    m = _RUN_TS_RE.match(run_id)
    if m:
        y, mo, d, hh, mi, ss = (int(x) for x in m.groups())
        return datetime(y, mo, d, hh, mi, ss, tzinfo=timezone.utc).isoformat()
    return _FIXED_RUN_UTC.isoformat()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="scripts/build_w.py", description="Build the W_* macro block")
    p.add_argument("--config", default=None, type=Path)
    p.add_argument("--run-id", required=True)
    p.add_argument("--raw-dir", default=None, type=Path,
                   help="data/raw/external/w_venue/<run-id> (default from config)")
    p.add_argument("--labels-dir", default=None, type=Path)
    p.add_argument("--out-root", default=None, type=Path)
    p.add_argument("--reports-root", default=None, type=Path)
    return p.parse_args(argv)


def _load_grid(labels_dir: Path) -> pd.DataFrame:
    if not labels_dir.is_dir():
        raise SystemExit(f"labels-dir not found: {labels_dir}")
    parts = []
    for f in sorted(labels_dir.glob("*.parquet")):
        parts.append(pd.read_parquet(f, columns=["contract_id", "day"]))
    lab = pd.concat(parts, ignore_index=True)
    grid = (lab.drop_duplicates(subset=["contract_id", "day"])
            .sort_values(["contract_id", "day"], kind="stable")
            .reset_index(drop=True))
    grid["contract_id"] = grid["contract_id"].astype(str)
    grid["day"] = pd.to_datetime(grid["day"], errors="coerce").dt.normalize()
    if grid["day"].isna().any():
        raise SystemExit("grid contains NaT days")
    return grid


def _load_raw(raw_dir: Path) -> dict[str, pd.DataFrame]:
    if not raw_dir.is_dir():
        raise SystemExit(f"raw dir not found: {raw_dir}")
    frames: dict[str, pd.DataFrame] = {}
    for key in ("brn", "wti", "dxy", "ust10", "vix", "vix9d", "vxmt",
                "spx", "hg", "gld"):
        cache = raw_dir / f"{key}.parquet"
        if cache.is_file():
            frames[key] = pd.read_parquet(cache)
        else:
            frames[key] = pd.DataFrame(columns=["TRADEDATE", "CLOSE"])
    return frames


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config) if args.config else DEFAULT_FEATURES_W_YAML
    cfg = W1MacroConfig.from_yaml(cfg_path)
    config_sha = _sha256(cfg_path)

    labels_dir = Path(args.labels_dir) if args.labels_dir else \
        PROJECT_ROOT / cfg.labels_dir
    grid = _load_grid(labels_dir)
    n_grid = int(len(grid))
    print(f"[build_w] grid: n_rows={n_grid} "
          f"range {grid['day'].min().date()}..{grid['day'].max().date()}")

    univ = UniverseV2Config.from_yaml(UNIVERSE_V2_YAML)
    family_of: dict[str, str] = {}
    for secid in grid["contract_id"].unique():
        asset = family_of_secid(secid, univ)
        if asset is None:
            raise SystemExit(f"{secid}: cannot map to a V2 family")
        family_of[secid] = asset

    raw_dir = Path(args.raw_dir) if args.raw_dir else \
        Path(cfg.raw_root) / "w_venue" / args.run_id
    frames = _load_raw(raw_dir)
    print(f"[build_w] raw keys present: "
          f"{sorted(k for k, f in frames.items() if len(f))}")

    from nn_robot.data.features_w import build_w_table
    table = build_w_table(grid, frames, cfg)
    table = table.sort_values(["contract_id", "day"], kind="stable") \
        .reset_index(drop=True)
    if len(table) != n_grid:
        raise SystemExit(f"W rows {len(table)} != grid {len(grid)} "
                         f"-- misalignment")

    out_root = Path(args.out_root) if args.out_root else Path(cfg.out_root)
    out_dir = out_root / "W" / "v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    pq_path = out_dir / "w.parquet"
    table[W_SCHEMA].to_parquet(pq_path, index=False)
    pq_sha = _sha256(pq_path)

    covered = table[W_FEATURES].notna().any(axis=1).to_numpy()
    cov = coverage_by_family(table, family_of, covered=covered)
    cov.to_csv(out_dir / "coverage_by_family.csv", index=False)
    cov_json = {r["asset"]: {"n_rows": int(r["n_rows"]),
                             "n_covered": int(r["n_covered"]),
                             "coverage": None if pd.isna(r["coverage"])
                             else float(r["coverage"])}
                for r in cov.to_dict("records")}
    per_feature = {c: round(float(table[c].notna().mean()), 6)
                   for c in W_FEATURES}

    meta = {
        "run_id": args.run_id, "version": "W/v1", "block": "W",
        "git_sha": repo_git_sha(), "config_sha256": config_sha,
        "created_utc": _run_timestamp(args.run_id),
        "code_sha256": {
            "scripts/build_w.py": _sha256(Path(__file__).resolve()),
            "scripts/features_w.py": _sha256(PROJECT_ROOT /
                                             "scripts/features_w.py"),
            "src/nn_robot/data/features_w.py": _sha256(
                PROJECT_ROOT / "src" / "nn_robot" / "data" / "features_w.py"),
        },
    }
    totals = {
        "n_grid": n_grid, "n_rows": int(len(table)),
        "n_covered": int(covered.sum()),
        "coverage_total": total_cov(cov_json),
        "n_families": int(sum(1 for k in cov_json if k != "TOTAL")),
        "n_features": int(len(W_FEATURES)),
    }
    run_doc = {**meta, "labels_dir": str(labels_dir),
               "raw_dir": str(raw_dir),
               "schema": W_SCHEMA, "feature_coverage": per_feature,
               "totals": totals, "coverage_by_family": cov_json,
               "alignment": alignment_stats(table, grid)}
    (out_dir / "run.json").write_text(
        json.dumps(run_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest_doc = {
        **meta, "labels_dir": str(labels_dir), "raw_dir": str(raw_dir),
        "schema": W_SCHEMA, "feature_coverage": per_feature,
        "totals": totals, "coverage_by_family": cov_json,
        "artifacts": {
            "w.parquet": {"sha256": pq_sha, "rows": int(len(table))},
            "coverage_by_family.csv":
                {"sha256": _sha256(out_dir / "coverage_by_family.csv")},
            "run.json": {"sha256": sha256_file(out_dir / "run.json")},
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    reports_root = Path(args.reports_root) if args.reports_root \
        else Path(cfg.reports_root)
    reports_root.mkdir(parents=True, exist_ok=True)
    report_json = {**meta, "totals": totals, "schema": W_SCHEMA,
                   "parquet_sha256": pq_sha,
                   "coverage_by_family": cov_json,
                   "feature_coverage": per_feature}
    (reports_root / f"features-W-v1-{args.run_id}.json").write_text(
        json.dumps(report_json, ensure_ascii=False, indent=2), encoding="utf-8")

    # raw-level coverage/status report (the lift verdict is the harness's job).
    status = {
        "run_id": args.run_id, "block": "W", "n_rows": n_grid,
        "n_contracts": int(grid["contract_id"].nunique()),
        "coverage_total": total_cov(cov_json),
        "coverage_by_family": cov_json,
        "parquet_sha256": pq_sha,
        "note": "raw coverage/status only; lift-gate verdict is produced by "
                "scripts/w1_lift_harness.py --block <...> --block-name W",
    }
    (reports_root / f"w1-W-{args.run_id}.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"# W3 W_* block -- raw coverage ({args.run_id})", "",
             f"- rows: {n_grid}  contracts: {status['n_contracts']}  "
             f"sha: {pq_sha[:16]}...",
             f"- coverage TOTAL: {status['coverage_total']:.4f}"
             if status["coverage_total"] is not None
             else "- coverage TOTAL: n/a",
             "",
             "| asset | n_rows | n_covered | coverage |", "|---|---|---|---|"]
    for r in cov.to_dict("records"):
        lines.append(
            f"| {r['asset']} | {r['n_rows']} | {r['n_covered']} | "
            f"{r['coverage']:.4f}"
            if pd.notna(r["coverage"]) else
            f"| {r['asset']} | {r['n_rows']} | {r['n_covered']} | n/a |")
    (reports_root / f"w1-W-{args.run_id}.md").write_text(
        "\n".join(lines), encoding="utf-8")

    print(f"[build_w] W/v1: n={n_grid} coverage="
          f"{total_cov(cov_json)} sha {pq_sha}")
    return 0


def total_cov(cov_json: dict) -> float | None:
    return cov_json.get("TOTAL", {}).get("coverage")


if __name__ == "__main__":
    sys.exit(main())
