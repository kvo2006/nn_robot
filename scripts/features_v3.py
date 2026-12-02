"""Build F3/v1 feature blocks for frozen V2 labels (PLAN-20261202 section 8 T2/T-B2).

Reads the frozen V2 inputs (read-only):
- labels  ``RUN-20261201-112000-b4cbe99/long`` (ADR-0015 frozen 1.5/3.0/H7);
- daily lake ``front_v2.load_daily_lake`` (merged v1+v2, later roots win);
- 1m candles ``<candles_root>/<secid>/1m.parquet`` (v1 + v2, later roots win);

and writes a block table + coverage report per ``--block``:

C (B1, carry/term structure, PLAN section 3 B1):
    data/processed/features_v3/<C>/<v1>/carry.parquet       (C_V3_SCHEMA rows)
    data/processed/features_v3/<C>/<v1>/{manifest,run}.json
    data/processed/features_v3/<C>/<v1>/coverage_by_family.{csv,json}
    reports/features-C-v1-<run_id>.json

M (B2, microstructure 1m, PLAN section 3 B2):
    data/processed/features_v3/<M>/<v1>/micro.parquet       (M_V3_SCHEMA rows)
    data/processed/features_v3/<M>/<v1>/{manifest,run}.json
    data/processed/features_v3/<M>/<v1>/coverage_by_family.{csv,json}
    reports/features-M-v1-<run_id>.json

The pure core lives in ``src/nn_robot/data/features_v3.py``; the CLI only
loads data and reports coverage/determinism.

PIT: the M block uses only 1m bars with ``begin < 16:05 UTC`` of the decision
day D and only completed prior trading days for the moving averages
(``_rolling_prev_mean``, min_periods = w).

Determinism: no RNG/network; same inputs -> byte-identical parquet (SHA256 in
the manifest/report; ``created_utc`` differs only in the JSONs). No row of the
label population is dropped: ``n_rows == len(labels)``.

Usage:
    .\\scripts\\run.ps1 scripts\\features_v3.py --run-id RUN-<id> --block C
    .\\scripts\\run.ps1 scripts\\features_v3.py --run-id RUN-<id> --block M
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from nn_robot.data.features_v3 import (
    DEFAULT_FEATURES_V3_YAML,
    DEFAULT_MICROSTRUCTURE_V3_YAML,
    C_V3_SCHEMA,
    M_V3_SCHEMA,
    MICRO_RAW_COLUMNS,
    CarryV3Config,
    MicrostructureV3Config,
    attach_carry_to_labels,
    attach_micro_to_labels,
    build_all_family_frames,
    build_rank_frame,
    coverage_report,
    micro_coverage_report,
    per_day_micro_frame,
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
        description="F3/v1 feature blocks C (carry) / M (microstructure) "
                    "for the frozen V2 labels."
    )
    parser.add_argument("--run-id", required=True,
                        help="artifact run id, e.g. RUN-<id> or smoke-<suffix>")
    parser.add_argument("--block", default="C", choices=["C", "M"],
                        help="feature block to build: C (carry) or M (microstructure)")
    parser.add_argument("--out-root", default=None, type=Path)
    parser.add_argument("--features-yaml", default=None, type=Path,
                        help="config yaml; C uses features_v3.yaml, M uses "
                             "microstructure_v3.yaml unless overridden")
    parser.add_argument("--daily-dir", action="append", default=None, type=Path,
                        help="extra/override daily lake dir for --block C")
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


def _meta(main_cfg: object, run_id: str, config_path: Path) -> dict:
    return {
        "run_id": run_id,
        "feature_set": main_cfg.feature_set,
        "version": main_cfg.version,
        "block": main_cfg.block,
        "git_sha": _git_sha(),
        "config_sha256": _sha256(config_path),
        "code_sha256": {
            "scripts/features_v3.py": _sha256(Path(__file__).resolve()),
            "src/nn_robot/data/features_v3.py": _sha256(
                PROJECT_ROOT / "src" / "nn_robot" / "data" / "features_v3.py"),
        },
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _write_artifacts(out_root: Path, block_lower: str, table: pd.DataFrame,
                     schema: list[str], parquet_name: str, family_of: dict[str, str],
                     run_id: str, cfg: object, report_path: Path,
                     extra_totals: dict | None = None,
                     extra_report: dict | None = None) -> int:
    """Shared artifact writer for C/M blocks (schema, coverage, run/manifest)."""
    out_root.mkdir(parents=True, exist_ok=True)
    parquet_path = out_root / parquet_name
    table[schema].to_parquet(parquet_path, index=False)
    pq_sha = _sha256(parquet_path)

    if block_lower == "c":
        cov = coverage_report(table, family_of)
    else:
        cov = micro_coverage_report(table, family_of)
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
    meta = _meta(cfg, run_id, cfg.path if hasattr(cfg, "path") else
                 (cfg._yaml_path if hasattr(cfg, "_yaml_path") else
                  (DEFAULT_MICROSTRUCTURE_V3_YAML if block_lower == "m"
                   else DEFAULT_FEATURES_V3_YAML)))
    totals = {
        "n_labels": int(len(table)),
        "n_rows": int(len(table)),
        "n_covered": int(total_cov.get("n_covered", 0)),
        "coverage_total": total_cov.get("coverage"),
        "n_families": int(sum(1 for k in cov_json if k != "TOTAL")),
    }
    if extra_totals:
        totals.update(extra_totals)
    run_doc = {**meta, "labels_artifact": getattr(cfg, "labels_dir", None),
               "schema": schema, "totals": totals,
               "coverage_by_family": cov_json}
    if block_lower == "c":
        run_doc["daily_dirs"] = list(getattr(cfg, "daily_dirs", []))
    else:
        run_doc["candles_roots"] = list(getattr(cfg, "candles_roots", []))
    (out_root / "run.json").write_text(
        json.dumps(run_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "manifest.json").write_text(
        json.dumps({
            **meta, "labels_artifact": getattr(cfg, "labels_dir", None),
            "artifacts": {
                parquet_name: {"sha256": pq_sha, "rows": int(len(table))},
                "coverage_by_family.csv": {"sha256": _sha256(cov_path),
                                           "rows": int(len(cov))},
            },
            "totals": totals, "coverage_by_family": cov_json,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_json = {**meta, "totals": totals, "coverage_by_family": cov_json,
                   "schema": schema}
    if block_lower == "c":
        report_json["carry_sha256"] = pq_sha
    else:
        report_json["micro_sha256"] = pq_sha
    if extra_report:
        report_json.update(extra_report)
    report_path.write_text(
        json.dumps(report_json, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- concise summary -------------------------------------------------------
    print("=" * 70)
    print(f"F3/{block_lower.upper()} block  run_id={run_id}  version={cfg.version}")
    print(f"  labels      : {getattr(cfg, 'labels_dir', '?')} ({len(table)} rows)")
    print(f"  table       : {len(table)} rows, {table['contract_id'].nunique()} contracts")
    print(f"  coverage    : total {total_cov.get('coverage')} "
          f"({total_cov.get('n_covered')}/{total_cov.get('n_rows')} rows)")
    for _, r in cov[cov["asset"] != "TOTAL"].iterrows():
        print(f"    {str(r['asset']):4s}: n={int(r['n_rows']):5d} "
              f"covered={int(r['n_covered']):5d} cov={float(r['coverage']):6.3%}")
    print(f"  {parquet_name} sha256: {pq_sha}")
    print(f"  artifacts   : {out_root}")
    print(f"  report      : {report_path}")
    print("=" * 70)
    return 0


def _build_c(args: argparse.Namespace) -> int:
    cfg = CarryV3Config.from_yaml(args.features_yaml)
    labels_dir = Path(cfg.labels_dir)
    if not labels_dir.is_dir():
        raise SystemExit(f"labels_dir not found: {labels_dir}")

    univ = UniverseV2Config.from_yaml(UNIVERSE_V2_YAML)
    daily_dirs = list(cfg.daily_dirs)
    if args.daily_dir:
        for d in args.daily_dir:
            if d not in daily_dirs:
                daily_dirs.append(str(d))
    lake = load_daily_lake([Path(d) for d in daily_dirs])
    logger.info("daily lake: %d contracts (merged v1+v2, later wins)", len(lake))

    frames = build_all_family_frames(lake, univ, cfg)
    wide_roll, rank_wide = build_rank_frame(frames, cfg)
    logger.info("carry frames: %d families; rank_wide %s x %s",
                len(frames), rank_wide.shape[0] if len(rank_wide) else 0,
                rank_wide.shape[1] if len(rank_wide) else 0)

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

    out_root = Path(args.out_root or cfg.out_root) / cfg.version
    report_path = PROJECT_ROOT / cfg.reports_root / (
        f"features-{cfg.version.replace('/', '-')}-{args.run_id}.json")
    return _write_artifacts(out_root, "c", table, C_V3_SCHEMA, "carry.parquet",
                            family_of, args.run_id, cfg, report_path)


def _load_candles(secid: str, roots: list[str]) -> pd.DataFrame:
    """Load the 1m candles of ``secid`` from the given roots, later wins.

    Roots are checked in order; the first existing file wins. A missing file in
    every root is a hard error (the label population must be fully covered).
    """
    last_missing: list[Path] = []
    for root in roots:
        p = Path(root) / secid / "1m.parquet"
        if p.is_file():
            return pd.read_parquet(p)
        last_missing.append(p)
    raise SystemExit(
        f"{secid}: 1m candles not found in any root: "
        + ", ".join(str(p) for p in last_missing))


def _build_m(args: argparse.Namespace) -> int:
    cfg_path = args.features_yaml or DEFAULT_MICROSTRUCTURE_V3_YAML
    cfg = MicrostructureV3Config.from_yaml(cfg_path)
    # remember the config path for the meta block regardless of how it was loaded
    object.__setattr__(cfg, "_yaml_path", cfg_path)
    labels_dir = Path(cfg.labels_dir)
    if not labels_dir.is_dir():
        raise SystemExit(f"labels_dir not found: {labels_dir}")
    roots = [str(r) for r in cfg.candles_roots]
    if not roots:
        raise SystemExit("candles_roots is empty in the microstructure config")

    univ = UniverseV2Config.from_yaml(UNIVERSE_V2_YAML)
    label_files = sorted(labels_dir.glob("*.parquet"), key=lambda p: p.stem)
    if not label_files:
        raise SystemExit(f"no label parquets in {labels_dir}")

    parts: list[pd.DataFrame] = []
    family_of: dict[str, str] = {}
    n_labels = 0
    n_contracts = 0
    n_candle_rows = 0
    for f in label_files:
        secid = f.stem
        asset = family_of_secid(secid, univ)
        if asset is None:
            raise SystemExit(f"{secid}: cannot map to a V2 family (family_of_secid=None)")
        family_of[secid] = asset
        labels_c = pd.read_parquet(f)
        n_labels += int(len(labels_c))
        n_contracts += 1

        bars = _load_candles(secid, roots)
        if "begin" not in bars.columns:
            raise SystemExit(f"{secid}: 1m candles missing 'begin' column")
        n_candle_rows += int(len(bars))
        frame = per_day_micro_frame(bars, cfg)
        logger.info("M block: %s %d labels, %d bars -> %d day rows",
                    secid, len(labels_c), len(bars), len(frame))
        parts.append(attach_micro_to_labels(labels_c, frame, cfg))

    table = pd.concat(parts, ignore_index=True)
    table = table.sort_values(["contract_id", "day"], kind="stable").reset_index(drop=True)
    if len(table) != n_labels:
        raise SystemExit(
            f"M-block rows {len(table)} != label population {n_labels} -- misalignment")
    if not table["day"].notna().all():
        raise SystemExit("M-block contains NaT days")
    if set(table.columns) != set(M_V3_SCHEMA):
        raise SystemExit("M-block schema mismatch vs M_V3_SCHEMA")

    # MA-finite share per raw feature over the whole table (= share of label rows
    # where the shortest-window MA exists; longer windows are a subset >= w window)
    ma_finite_share: dict[str, float] = {}
    for col in MICRO_RAW_COLUMNS:
        ma_finite_share[col] = float(table[f"{col}_ma5"].notna().mean())

    cfg_path_s = Path(cfg_path)
    config_sha = _sha256(cfg_path_s)
    # byte-level cover of the two roots actually used (for the report)
    used_roots = sorted({str(Path(r)) for r in roots})

    out_root = Path(args.out_root or cfg.out_root) / cfg.version
    report_path = PROJECT_ROOT / cfg.reports_root / (
        f"features-{cfg.version.replace('/', '-')}-{args.run_id}.json")
    extra_totals = {
        "n_contracts": n_contracts,
        "n_candle_rows": int(n_candle_rows),
        "min_bars": int(cfg.min_bars_for_features),
        "decision_utc_time": cfg.decision_utc_time,
    }
    extra_report = {
        "candles_roots": used_roots,
        "ma_windows": list(cfg.ma_windows),
        "ma_finite_share": ma_finite_share,
        "config_sha256": config_sha,
    }
    # decode cfg to plain dict-attrs for the shared writer metadata
    return _write_artifacts(out_root, "m", table, M_V3_SCHEMA, "micro.parquet",
                            family_of, args.run_id, cfg, report_path,
                            extra_totals=extra_totals, extra_report=extra_report)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    block = args.block.upper()
    if block == "C":
        return _build_c(args)
    if block == "M":
        return _build_m(args)
    raise SystemExit(f"--block {block!r}: must be C or M")


if __name__ == "__main__":
    sys.exit(main())
