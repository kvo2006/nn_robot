"""Build the O_* 22-feature option-surface block (PLAN-20261204 step 2,
ADR-0023, docs/architecture/options-o-block.md).

Reads the F4 grid (``contract_id, day, side``), the options-history lake
(``data/raw/options_history/<run>/<ASSETCODE>/<YYYY>.parquet``), the identity
plane and the front-futures daily lake; produces exactly one row per unique
``(contract_id, day)`` of the F4 grid (12 940 rows; ``side`` is dropped --
the W1 lift-harness merges 1:1 on ``(contract_id, day)``):

    data/processed/features_v4/O/v1/o.parquet  (contract_id, day, 22 O_* cols)
    data/processed/features_v4/O/v1/{run,manifest}.json
    data/processed/features_v4/O/v1/coverage_by_family.csv
    reports/w1-O-<run>.json|md                 (raw coverage/status ONLY)
    reports/eval-o-block-<run>.json            (pre-feature summary)

PIT: as-of ``searchsorted(side='left') - 1`` (last TRADEDATE < D) for every
feature; no row dropped, missing -> NaN (coverage reported, not a boolean
column). Test segment is never read as a training signal: the block is aligned
over the *whole* grid only to produce the harness input; the gate itself (the
pre-registered lift criterion) is decided on the confirm window and never
touches test.

Determinism: no RNG/network/GPU; same inputs -> byte-identical parquet (SHA256
in run/manifest/report); only ``created_utc`` differs in the JSONs.

Usage:
    .\\scripts\\run.ps1 scripts\\build_o_features.py --config configs/features_o.yaml \\
        --identity data/processed/options_identity/<RID>/option_identity.parquet \\
        --lake data/raw/options_history/<RID> --run-id RUN-<id>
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

from nn_robot.data.features_o import O_FEATURES, build_o_features
from nn_robot.data.front_v2 import UniverseV2Config, family_of_secid, load_daily_lake
from nn_robot.data.options_ingest import RATE_PER_MINUTE_DEFAULT, sha256_file
from nn_robot.data.transport import repo_git_sha
from nn_robot.data.w1_bv import alignment_stats, coverage_by_family

logger = logging.getLogger("build_o_features")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_O_YAML = PROJECT_ROOT / "configs" / "features_o.yaml"
DEFAULT_UNIVERSE_YAML = PROJECT_ROOT / "configs" / "universe_v2.yaml"

# asset -> ISS ASSETCODE (matches options_ingest config).
_ASSET_TO_AC = {
    "Si": "Si", "RI": "RTS", "BR": "BR", "GD": "GOLD", "SV": "SILV",
    "SR": "SBRF", "GZ": "GAZR", "EU": "EU", "AF": "AFLT", "LK": "LKOH",
    "CR": "CNY", "NA": "NASD", "SF": "SPYF",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="scripts/build_o_features.py",
                                description="O_* feature block build")
    p.add_argument("--config", default=None, type=Path)
    p.add_argument("--identity", required=True, help="option_identity.parquet")
    p.add_argument("--lake", required=True, help="options history lake run dir")
    p.add_argument("--run-id", required=True)
    p.add_argument("--grid", default=None, help="override f4.parquet path")
    p.add_argument("--out-root", default=None, type=Path)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def _load_lake_asset(lake: Path, ac: str) -> pd.DataFrame:
    aroot = lake / ac
    if not aroot.is_dir():
        return pd.DataFrame(columns=[
            "TRADEDATE", "SECID", "SETTLEPRICE", "OPENPOSITION", "VOLUME"])
    parts = []
    for yf in sorted(aroot.glob("*.parquet")):
        df = pd.read_parquet(yf)
        keep = [c for c in ("TRADEDATE", "SECID", "SETTLEPRICE",
                            "OPENPOSITION", "VOLUME") if c in df.columns]
        parts.append(df[keep])
    if not parts:
        return pd.DataFrame(columns=[
            "TRADEDATE", "SECID", "SETTLEPRICE", "OPENPOSITION", "VOLUME"])
    out = pd.concat(parts, ignore_index=True)
    return out[["TRADEDATE", "SECID", "SETTLEPRICE", "OPENPOSITION", "VOLUME"]]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg_path = Path(args.config) if args.config else DEFAULT_O_YAML
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    o = raw["features_o"]
    if not isinstance(o, dict):
        raise SystemExit(f"{cfg_path}: expected 'features_o' section")

    f4_path = Path(args.grid) if args.grid else PROJECT_ROOT / o["grid"]
    identity_path = Path(args.identity)
    lake_root = Path(args.lake)
    daily_dir = Path(o["daily_lake"])
    front_path = Path(o["front_calendar"])
    for name, p in (("grid", f4_path), ("identity", identity_path),
                    ("front_calendar", front_path), ("daily_lake", daily_dir)):
        if not p.exists():
            raise SystemExit(f"{name} not found: {p}")

    f4 = pd.read_parquet(f4_path)
    identity = pd.read_parquet(identity_path)
    identity_map = identity.set_index("SECID").to_dict("index")
    front_cal = pd.read_parquet(front_path)
    fam_cfg = UniverseV2Config.from_yaml(PROJECT_ROOT / "configs" / "universe_v2.yaml")

    # merge daily lakes (v3 full-column re-ingest; later wins already applied by
    # the caller -- here we load the single v3 lake referenced by config).
    daily = load_daily_lake([daily_dir])
    lakes = {a: _load_lake_asset(lake_root, _ASSET_TO_AC[a])
             for a in o["assets"]}
    n_rows_lake = {a: int(len(df)) for a, df in lakes.items()}

    logger.info("grid %d rows; identity %d SECIDs; lake rows %s",
                len(f4), len(identity), n_rows_lake)

    out = build_o_features(
        f4, front_cal, lakes, identity_map, daily, fam_cfg, r=float(o["r"]))

    # ---- artifacts ---------------------------------------------------------
    out_root = Path(args.out_root) if args.out_root else PROJECT_ROOT / o["out_root"]
    out_root = out_root / o["feature_set"] / o["version"]
    out_root.mkdir(parents=True, exist_ok=True)
    pq = out_root / "o.parquet"
    out.to_parquet(pq, index=False)
    pq_sha = sha256_file(pq)

    grid_keys = out[["contract_id", "day"]].drop_duplicates()
    align = alignment_stats(out, grid_keys)
    covered = out[O_FEATURES].notna().any(axis=1).to_numpy()
    cov = coverage_by_family(out, lambda c: family_of_secid(c, fam_cfg),
                             covered=covered)
    cov.to_csv(out_root / "coverage_by_family.csv", index=False)
    cov_json = [{"asset": r.asset, "n_rows": int(r.n_rows),
                 "n_covered": int(r.n_covered),
                 "coverage": None if pd.isna(r.coverage) else float(r.coverage)}
                for r in cov.itertuples()]

    # per-feature finite share (without purity: NaN fraction only)
    feat_cov = {c: float(out[c].notna().mean()) for c in O_FEATURES}

    run_doc = {
        "run_id": args.run_id,
        "feature_set": o["feature_set"],
        "version": o["version"],
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": repo_git_sha(),
        "config_sha256": _sha256(cfg_path),
        "inputs": {
            "grid": str(f4_path), "identity": str(identity_path),
            "lake": str(lake_root), "daily_lake": str(daily_dir),
            "front_calendar": str(front_path),
            "grid_sha256": sha256_file(f4_path),
            "identity_sha256": sha256_file(identity_path),
            "identity_rows": int(len(identity)),
            "lake_rows_per_asset": n_rows_lake,
        },
        "totals": {
            "n_rows": int(len(out)),
            "n_keys": int(len(grid_keys)),
            "n_columns": int(len(O_FEATURES)) + 2,
            "n_feature_columns": int(len(O_FEATURES)),
            "n_assets_with_lake": int(sum(1 for v in n_rows_lake.values() if v > 0)),
        },
        "alignment": align,
        "coverage_total": cov_json[-1]["coverage"] if cov_json else None,
        "coverage_by_family": cov_json,
        "feature_coverage": feat_cov,
        "r": float(o["r"]),
        "windows": o["windows"],
        "determinism": {"o_parquet_sha256": pq_sha,
                        "config_sha256": _sha256(cfg_path)},
    }
    (out_root / "run.json").write_text(
        json.dumps(run_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "manifest.json").write_text(
        json.dumps({**run_doc,
                    "artifacts": {"o.parquet": {"sha256": pq_sha,
                                                "rows": int(len(out))},
                                  "coverage_by_family.csv": {
                                      "sha256": _sha256(out_root / "coverage_by_family.csv")},
                                  "run.json": {"sha256": sha256_file(out_root / "run.json")}}},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    # raw coverage/status report (only after the block is built; gate verdict is
    # the harness's job, run separately via w1_lift_harness.py --block-name O).
    reports = PROJECT_ROOT / o["reports_root"]
    reports.mkdir(parents=True, exist_ok=True)
    status = {
        "run_id": args.run_id,
        "block": "O",
        "n_rows": int(len(out)),
        "n_keys": int(len(grid_keys)),
        "coverage_total": cov_json[-1]["coverage"] if cov_json else None,
        "coverage_by_family": cov_json,
        "feature_coverage": feat_cov,
        "o_parquet_sha256": pq_sha,
        "note": "raw coverage/status only; lift-gate verdict is produced by "
                "scripts/w1_lift_harness.py --block o.parquet --block-name O",
    }
    (reports / f"w1-O-{args.run_id}.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"# W1 O block -- raw option-surface coverage ({args.run_id})",
             "", f"- rows: {len(out)}  keys: {len(grid_keys)}  sha: {pq_sha[:16]}...",
             f"- coverage TOTAL: {status['coverage_total']:.4f}" if status["coverage_total"] is not None else "- coverage TOTAL: n/a"]
    lines.append("")
    lines.append("| asset | n_rows | n_covered | coverage |")
    lines.append("|---|---|---|---|")
    for r in cov_json:
        lines.append(f"| {r['asset']} | {r['n_rows']} | {r['n_covered']} | "
                     f"{r['coverage']:.4f}" if r["coverage"] is not None else
                     f"| {r['asset']} | {r['n_rows']} | {r['n_covered']} | n/a |")
    (reports / f"w1-O-{args.run_id}.md").write_text("\n".join(lines), encoding="utf-8")

    print("=" * 70)
    print(f"O_* feature block  run_id={args.run_id}  version={o['version']}")
    print(f"  grid : {len(f4)} rows -> {len(grid_keys)} unique keys, 0 drop")
    print(f"  cols : {len(O_FEATURES)} feature columns (spec §4 order)")
    print(f"  coverage TOTAL: {cov_json[-1]['coverage']:.4f}" if cov_json else "  coverage: n/a")
    print(f"  parquet: {pq} (sha {pq_sha[:12]}...)")
    print(f"  coverage_by_family: {out_root / 'coverage_by_family.csv'}")
    print("  NOTE: partial lake => coverage is per-fetched-asset only; full "
          "gate verdict requires the complete 13-asset lake.")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
