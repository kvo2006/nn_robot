"""Build the F3/v1 carry/term-structure C-block (B1, PLAN-20261202 section 8 T2).

Reads the frozen V2 inputs (read-only):
- labels  ``RUN-20261201-112000-b4cbe99/long`` (ADR-0015 frozen 1.5/3.0/H7);
- daily lake ``front_v2.load_daily_lake`` (merged v1+v2, later roots win);
- ``configs/universe_v2.yaml`` (16 families / secid prefixes / clusters);

and writes the C-block table + coverage report:

    data/processed/features_v3/<C>/<v1>/carry.parquet       (C_V3_SCHEMA rows)
    data/processed/features_v3/<C>/<v1>/manifest.json
    data/processed/features_v3/<C>/<v1>/run.json
    data/processed/features_v3/<C>/<v1>/coverage_by_family.{csv,json}
    reports/features-C-v1-<run_id>.json

The pure core lives in ``src/nn_robot/data/features_v3.py``; the CLI only
loads data, slices the lake by family, and reports coverage.

Determinism: no RNG/network; same inputs -> byte-identical ``carry.parquet``
(SHA256 in the manifest/report; ``created_utc`` differs only in the JSONs).
No row of the label population is dropped: ``n_rows == len(labels)``.

Usage:
    .\\scripts\\run.ps1 scripts\\features_v3.py --run-id RUN-<id> --block C
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from nn_robot.data.features_v3 import (
    DEFAULT_FEATURES_V3_YAML,
    C_V3_SCHEMA,
    CarryV3Config,
    attach_carry_to_labels,
    build_all_family_frames,
    build_rank_frame,
    coverage_report,
)
from nn_robot.data.front_v2 import (
    UniverseV2Config,
    family_of_secid,
    load_daily_lake,
)

logger = logging.getLogger("features_v3")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UNIVERSE_V2_YAML = PROJECT_ROOT / "configs" / "universe_v2.yaml"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="F3/v1 carry/term-structure C-block from the two daily lakes."
    )
    parser.add_argument("--run-id", required=True,
                        help="artifact run id, e.g. RUN-<id> or smoke-<suffix>")
    parser.add_argument("--block", default="C",
                        help="feature block to build; only 'C' is implemented")
    parser.add_argument("--out-root", default=None, type=Path)
    parser.add_argument("--features-yaml", default=None, type=Path)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str | None:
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


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.block.upper() != "C":
        raise SystemExit(f"--block {args.block!r}: only block 'C' is implemented")

    cfg = CarryV3Config.from_yaml(args.features_yaml)
    labels_dir = Path(cfg.labels_dir)
    if not labels_dir.is_dir():
        raise SystemExit(f"labels_dir not found: {labels_dir}")

    univ = UniverseV2Config.from_yaml(UNIVERSE_V2_YAML)
    lake = load_daily_lake([Path(d) for d in cfg.daily_dirs])
    logger.info("daily lake: %d contracts (merged v1+v2, later wins)", len(lake))

    # ---- per-family carry frames + cross-sectional ranks --------------------
    frames = build_all_family_frames(lake, univ, cfg)
    wide_roll, rank_wide = build_rank_frame(frames, cfg)
    logger.info("carry frames: %d families; rank_wide %s x %s",
                len(frames), rank_wide.shape[0] if len(rank_wide) else 0,
                rank_wide.shape[1] if len(rank_wide) else 0)

    # ---- align to every label row (no drops) --------------------------------
    label_files = sorted(labels_dir.glob("*.parquet"), key=lambda p: p.stem)
    if not label_files:
        raise SystemExit(f"no label parquets in {labels_dir}")
    parts: list[pd.DataFrame] = []
    family_of: dict[str, str] = {}
    n_labels = 0
    for f in label_files:
        secid = f.stem
        asset = family_of_secid(secid, univ)
        if asset is None:
            raise SystemExit(f"{secid}: cannot map to a V2 family (family_of_secid=None)")
        family_of[secid] = asset
        labels_c = pd.read_parquet(f)
        n_labels += int(len(labels_c))
        parts.append(attach_carry_to_labels(labels_c, asset, frames, rank_wide, cfg))
    table = pd.concat(parts, ignore_index=True)
    table = table.sort_values(["contract_id", "day"], kind="stable").reset_index(drop=True)
    if len(table) != n_labels:
        raise SystemExit(
            f"C-block rows {len(table)} != label population {n_labels} -- misalignment")
    if not table["day"].notna().all():
        raise SystemExit("C-block contains NaT days")

    # ---- write artifacts ------------------------------------------------------
    out_root = Path(args.out_root or cfg.out_root) / cfg.version
    out_root.mkdir(parents=True, exist_ok=True)
    carry_path = out_root / "carry.parquet"
    table[C_V3_SCHEMA].to_parquet(carry_path, index=False)
    carry_sha = _sha256(carry_path)

    cov = coverage_report(table, family_of)
    cov_path = out_root / "coverage_by_family.csv"
    cov.to_csv(cov_path, index=False)
    cov_json = {r["asset"]: {"n_rows": int(r["n_rows"]),
                             "n_covered": int(r["n_covered"]),
                             "coverage": None if pd.isna(r["coverage"])
                             else float(r["coverage"])}
                for r in cov.to_dict("records")}
    (out_root / "coverage_by_family.json").write_text(
        json.dumps(cov_json, ensure_ascii=False, indent=2), encoding="utf-8")

    total_cov = cov_json.get("TOTAL", {})
    config_sha = _sha256(args.features_yaml or DEFAULT_FEATURES_V3_YAML)
    git_sha = _git_sha()
    code_hashes = {
        "scripts/features_v3.py": _sha256(Path(__file__).resolve()),
        "src/nn_robot/data/features_v3.py": _sha256(
            PROJECT_ROOT / "src" / "nn_robot" / "data" / "features_v3.py"),
    }
    meta = {
        "run_id": args.run_id,
        "feature_set": cfg.feature_set,
        "version": cfg.version,
        "block": cfg.block,
        "labels_artifact": cfg.labels_dir,
        "daily_dirs": list(cfg.daily_dirs),
        "git_sha": git_sha,
        "config_sha256": config_sha,
        "code_sha256": code_hashes,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    totals = {
        "n_labels": n_labels,
        "n_rows": int(len(table)),
        "n_covered": int(total_cov.get("n_covered", 0)),
        "coverage_total": total_cov.get("coverage"),
        "n_families": int(sum(1 for k in cov_json if k != "TOTAL")),
    }
    run_doc = {
        **meta,
        "schema": C_V3_SCHEMA,
        "totals": totals,
        "coverage_by_family": cov_json,
    }
    (out_root / "run.json").write_text(
        json.dumps(run_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "manifest.json").write_text(
        json.dumps({
            **meta,
            "artifacts": {
                "carry.parquet": {"sha256": carry_sha, "rows": int(len(table))},
                "coverage_by_family.csv": {"sha256": _sha256(cov_path),
                                           "rows": int(len(cov))},
            },
            "totals": totals,
            "coverage_by_family": cov_json,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    report_path = PROJECT_ROOT / cfg.reports_root / (
        f"features-{cfg.version.replace('/', '-')}-{args.run_id}.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps({**meta, "totals": totals,
                    "coverage_by_family": cov_json, "carry_sha256": carry_sha},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- concise summary -------------------------------------------------------
    print("=" * 70)
    print(f"F3/C carry block  run_id={args.run_id}  version={cfg.version}")
    print(f"  labels      : {cfg.labels_dir} ({n_labels} rows)")
    print(f"  daily lake  : {len(lake)} contracts (merged v1+v2)")
    print(f"  carry table : {len(table)} rows, {table['contract_id'].nunique()} contracts")
    print(f"  coverage    : total {total_cov.get('coverage')} "
          f"({total_cov.get('n_covered')}/{total_cov.get('n_rows')} rows)")
    for _, r in cov[cov["asset"] != "TOTAL"].iterrows():
        print(f"    {str(r['asset']):4s}: n={int(r['n_rows']):5d} "
              f"covered={int(r['n_covered']):5d} cov={float(r['coverage']):6.3%}")
    print(f"  carry.parquet sha256: {carry_sha}")
    print(f"  artifacts   : {out_root}")
    print(f"  report      : {report_path}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
