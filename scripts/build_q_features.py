"""Build the I1 Q_* block and the M_* grid-rebuild ablation baseline (ADR-0024).

Reads the F4 grid (``contract_id, day, side``), the 1m candle lake (canonical
v2 root wins) and produces one row per unique ``(contract_id, day)`` of the F4
grid (12 940 rows; ``side`` dropped -- the W1 lift-harness merges 1:1):

    data/processed/features_v4/Q/v1/q.parquet    (contract_id, day, 17 Q_* cols)
    data/processed/features_v4/Q/v1/{run,manifest}.json
    data/processed/features_v4/Q/v1/coverage_by_family.csv
    data/processed/features_v4/M/grid/mgrid.parquet  (M_* rebuild, same keys)
    data/processed/features_v4/M/grid/{run,manifest}.json
    reports/w1-Q-<run>.json|md , reports/w1-M-<run>.json|md   (raw coverage only)

PIT: every feature from the day-D 1m window ``[00:00, 16:05 UTC)`` only; no
row dropped, missing -> NaN (coverage reported). Test segment is never read as
a training signal: the gate (pre-registered lift criterion) decides on the
confirm window (w1_lift_harness.py). Determinism: no RNG/network/GPU; same
inputs -> byte-identical parquet (SHA256 in run/manifest/report); only
``created_utc`` differs in the JSONs.

Usage:
    .\\scripts\\run.ps1 scripts\\build_q_features.py --run-id I1-Q-... [--config configs/features_q.yaml]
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

import numpy as np

from nn_robot.data.features_q import (
    DEFAULT_FEATURES_Q_YAML,
    QConfig,
    Q_FEATURES,
    attach_q_to_grid,
    per_day_q_frame,
    q_coverage_table,
)
from nn_robot.data.features_v3 import (
    M_V3_SCHEMA,
    MicrostructureV3Config,
    attach_micro_to_labels,
    per_day_micro_frame,
)
from nn_robot.data.front_v2 import (
    UniverseV2Config,
    family_of_secid,
)
from nn_robot.data.options_ingest import sha256_file
from nn_robot.data.transport import PROJECT_ROOT, repo_git_sha
from nn_robot.data.w1_bv import alignment_stats

logger = logging.getLogger("build_q_features")

DEFAULT_UNIVERSE_YAML = PROJECT_ROOT / "configs" / "universe_v2.yaml"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="scripts/build_q_features.py", description="Q_* feature block build")
    p.add_argument("--config", default=None, type=Path)
    p.add_argument("--run-id", required=True)
    p.add_argument("--grid", default=None, help="override f4.parquet path")
    p.add_argument("--out-root", default=None, type=Path)
    p.add_argument("--m-out-root", default=None, type=Path)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def _load_candles_canonical(secid: str, roots: list[str]) -> pd.DataFrame:
    """Load 1m candles; the FIRST existing root that carries the contract wins
    (roots are checked in order), matching ``scripts/features_v3._load_candles``
    so Q_* and the M_* grid-rebuild read byte-identical candles. Hard error if
    none."""
    last_missing: list[Path] = []
    for root in roots:
        p = Path(root) / secid / "1m.parquet"
        if p.is_file():
            return pd.read_parquet(p)
        last_missing.append(p)
    raise SystemExit(
        f"{secid}: 1m candles not found in any root: "
        + ", ".join(str(p) for p in last_missing))


def _write_block(out_root: Path, version: str, filename: str, table: pd.DataFrame,
                 family_of: dict[str, str], run_id: str,
                 cfg: QConfig, cfg_path: Path, block: str, config_sha: str,
                 n_keys: int, n_candle_rows: int, extra: dict) -> tuple[Path, str, list]:
    out_dir = out_root / version
    out_dir.mkdir(parents=True, exist_ok=True)
    pq = out_dir / filename
    table.to_parquet(pq, index=False)
    pq_sha = sha256_file(pq)

    covered = table[Q_FEATURES].notna().any(axis=1).to_numpy() \
        if block == "Q" else table["micro_na"].eq(False).to_numpy()
    cov = q_coverage_table(table, lambda c: family_of.get(c, "UNKNOWN")) \
        if block == "Q" else _micro_coverage(table, family_of)
    cov.to_csv(out_dir / "coverage_by_family.csv", index=False)
    cov_json = [{"asset": r.asset, "n_rows": int(r.n_rows),
                 "n_covered": int(r.n_covered),
                 "coverage": None if pd.isna(r.coverage) else float(r.coverage)}
                for r in cov.itertuples()]

    feat_cov = {}
    feats = Q_FEATURES if block == "Q" else [
        c for c in table.columns if c not in ("contract_id", "day")]
    for c in feats:
        feat_cov[c] = float(table[c].notna().mean()) if c in table.columns else None

    keys = table[["contract_id", "day"]].drop_duplicates()
    align = alignment_stats(table, keys)

    run_doc = {
        "run_id": run_id,
        "block": block,
        "feature_set": cfg.feature_set,
        "version": version,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": repo_git_sha(),
        "config_sha256": config_sha,
        "inputs": {
            "grid": str(cfg.grid),
            "candles_roots": list(cfg.candles_roots),
            "grid_sha256": sha256_file(cfg.grid),
        },
        "totals": {
            "n_rows": int(len(table)),
            "n_keys": int(len(keys)),
            "n_columns": int(len(table.columns)),
            "n_feature_columns": int(len(feats)),
            "n_candle_rows": int(n_candle_rows),
        },
        "alignment": align,
        "coverage_total": cov_json[-1]["coverage"] if cov_json else None,
        "coverage_by_family": cov_json,
        "feature_coverage": feat_cov,
        "determinism": {"parquet_sha256": pq_sha, "config_sha256": config_sha},
        **extra,
    }
    (out_dir / "run.json").write_text(
        json.dumps(run_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "manifest.json").write_text(
        json.dumps({**run_doc, "artifacts": {
            filename: {"sha256": pq_sha, "rows": int(len(table))},
            "coverage_by_family.csv": {"sha256": _sha256(out_dir / "coverage_by_family.csv")},
            "run.json": {"sha256": sha256_file(out_dir / "run.json")}}},
            ensure_ascii=False, indent=2), encoding="utf-8")
    return pq, pq_sha, cov_json


def _micro_coverage(table: pd.DataFrame, family_of: dict[str, str]) -> pd.DataFrame:
    rows = table.copy()
    rows["asset"] = rows["contract_id"].map(family_of).fillna("UNKNOWN")
    rows["_covered"] = rows["micro_na"].eq(False)
    g = rows.groupby("asset", sort=True).agg(
        n_rows=("day", "size"), n_covered=("_covered", "sum")).reset_index()
    ok_cov = g["n_rows"] > 0
    g["coverage"] = np.where(ok_cov, g["n_covered"] / g["n_rows"], np.nan)
    total = pd.DataFrame([{
        "asset": "TOTAL", "n_rows": int(len(rows)),
        "n_covered": int(rows["_covered"].sum()),
        "coverage": float(rows["_covered"].mean()) if len(rows) else np.nan}])
    return pd.concat([g, total], ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg_path = Path(args.config) if args.config else DEFAULT_FEATURES_Q_YAML
    cfg = QConfig.from_yaml(cfg_path)
    config_sha = _sha256(cfg_path)

    grid_path = Path(args.grid) if args.grid else Path(cfg.grid)
    if not grid_path.is_file():
        raise SystemExit(f"grid not found: {grid_path}")
    f4 = pd.read_parquet(grid_path)
    keys = f4[["contract_id", "day"]].drop_duplicates().reset_index(drop=True)
    n_keys = int(len(keys))
    print(f"grid rows {len(f4)} -> unique keys {n_keys}")
    if n_keys < 1000:
        raise SystemExit(f"suspicious key count {n_keys}; aborting")

    roots = [str(r) for r in cfg.candles_roots]
    if not roots:
        raise SystemExit("candles_roots is empty in the config")

    univ = UniverseV2Config.from_yaml(DEFAULT_UNIVERSE_YAML)
    family_of: dict[str, str] = {}
    for secid in keys["contract_id"].astype(str).unique():
        asset = family_of_secid(secid, univ)
        if asset is None:
            raise SystemExit(
                f"{secid}: cannot map to a V2 family (family_of_secid=None)")
        family_of[secid] = asset

    m_cfg = MicrostructureV3Config()

    q_parts: list[pd.DataFrame] = []
    m_parts: list[pd.DataFrame] = []
    n_contracts = 0
    n_candle_rows = 0
    for secid in sorted(keys["contract_id"].astype(str).unique()):
        keys_c = keys[keys["contract_id"].astype(str) == secid].copy()
        bars = _load_candles_canonical(secid, roots)
        if "begin" not in bars.columns:
            raise SystemExit(f"{secid}: 1m candles missing 'begin' column")
        n_candle_rows += int(len(bars))
        q_frame = per_day_q_frame(bars, cfg)
        m_frame = per_day_micro_frame(bars, m_cfg)
        q_parts.append(attach_q_to_grid(keys_c, q_frame, cfg))
        m_parts.append(attach_micro_to_labels(keys_c, m_frame, m_cfg))
        n_contracts += 1
        logger.info("%s: %d keys, %d bars -> q %d / m %d days",
                    secid, len(keys_c), len(bars), len(q_frame), len(m_frame))

    q_table = pd.concat(q_parts, ignore_index=True)
    q_table = q_table.sort_values(["contract_id", "day"], kind="stable") \
        .reset_index(drop=True)
    if len(q_table) != n_keys:
        raise SystemExit(f"Q rows {len(q_table)} != keys {n_keys} -- misalignment")
    if set(q_table.columns) != {"contract_id", "day", *Q_FEATURES}:
        raise SystemExit(f"Q schema mismatch: {sorted(q_table.columns)}")

    m_table = pd.concat(m_parts, ignore_index=True)
    m_table = m_table.sort_values(["contract_id", "day"], kind="stable") \
        .reset_index(drop=True)
    if len(m_table) != n_keys:
        raise SystemExit(f"M rows {len(m_table)} != keys {n_keys} -- misalignment")
    if set(m_table.columns) != set(M_V3_SCHEMA):
        raise SystemExit(f"M schema mismatch: {sorted(m_table.columns)}")

    out_root = Path(args.out_root) if args.out_root else Path(cfg.out_root)
    m_out_root = Path(args.m_out_root) if args.m_out_root else Path(cfg.m_out_root)

    extra = {
        "decision_utc_time": cfg.decision_utc_time,
        "min_bars_for_features": int(cfg.min_bars_for_features),
        "window_bars": int(cfg.window_bars),
        "stride": int(cfg.stride),
        "hour_minutes": int(cfg.hour_minutes),
        "n_contracts": n_contracts,
    }
    q_pq, q_sha, q_cov = _write_block(
        out_root, "Q/v1",
        "q.parquet", q_table, family_of, args.run_id, cfg, cfg_path,
        "Q", config_sha, n_keys, n_candle_rows, extra)
    m_pq, m_sha, m_cov = _write_block(
        m_out_root, "grid", "mgrid.parquet", m_table, family_of,
        args.run_id + "-M", cfg, cfg_path, "M", config_sha, n_keys,
        n_candle_rows, extra)

    # raw coverage/status reports (lift-gate verdict is the harness's job).
    reports = Path(cfg.reports_root)
    reports.mkdir(parents=True, exist_ok=True)
    for block, sha, cov in (("Q", q_sha, q_cov), ("M", m_sha, m_cov)):
        status = {
            "run_id": args.run_id, "block": block, "n_rows": n_keys,
            "n_contracts": n_contracts,
            "coverage_total": cov[-1]["coverage"] if cov else None,
            "coverage_by_family": cov,
            "parquet_sha256": sha,
            "note": "raw coverage/status only; lift-gate verdict is produced by "
                    f"scripts/w1_lift_harness.py --block <...> --block-name {block}",
        }
        (reports / f"w1-{block}-{args.run_id}.json").write_text(
            json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        lines = [f"# W1 {block} block -- raw coverage ({args.run_id})",
                 "",
                 f"- rows: {n_keys}  contracts: {n_contracts}  sha: {sha[:16]}...",
                 f"- coverage TOTAL: {status['coverage_total']:.4f}"
                 if status["coverage_total"] is not None
                 else "- coverage TOTAL: n/a"]
        lines.append("")
        lines.append("| asset | n_rows | n_covered | coverage |")
        lines.append("|---|---|---|---|")
        for r in cov:
            lines.append(
                f"| {r['asset']} | {r['n_rows']} | {r['n_covered']} | "
                f"{r['coverage']:.4f}" if r["coverage"] is not None else
                f"| {r['asset']} | {r['n_rows']} | {r['n_covered']} | n/a |")
        (reports / f"w1-{block}-{args.run_id}.md").write_text(
            "\n".join(lines), encoding="utf-8")

    print("=" * 70)
    print(f"Q_* block   run_id={args.run_id}  Q  -> {q_pq} (sha {q_sha[:12]}...)")
    print(f"M_* rebuild run_id={args.run_id}  M  -> {m_pq} (sha {m_sha[:12]}...)")
    print(f"keys={n_keys} contracts={n_contracts} candle_rows={n_candle_rows}")
    print(f"Q coverage TOTAL: {q_cov[-1]['coverage']:.4f}" if q_cov else "Q coverage n/a")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
