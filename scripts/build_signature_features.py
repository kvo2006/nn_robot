"""Build the W5 SG_* block (log-signature / path-order features, T-20261206-05).

Reads the F4 grid keys (``contract_id, day``, 12 940 unique; ``side`` dropped),
the 1m candle lake (canonical v2 root wins) and produces one row per unique
``(contract_id, day)`` of the F4 grid, keyed on the same F4 keys the W1
lift-harness merges 1:1 against:

    data/processed/features_v4/SG/v1/sg.parquet               (contract_id, day, 27 SG_*, sg_na)
    data/processed/features_v4/SG/v1/sg_shuf_20/26211NNN.parquet
        (21 within-day permutation-null replicas, same schema, K=21)
    data/processed/features_v4/SG/v1/{run,manifest}.json
    data/processed/features_v4/SG/v1/coverage_by_family.csv
    reports/w1-SG-<run>.json|md                                  (raw coverage only)

PIT: every feature from the day-D 1m window ``[00:00, 16:05 UTC)`` only; no row
dropped, missing -> NaN + ``sg_na=1``. Test segment day > 2025-09-26 is never
used as a signal: this block only builds PIT day-window features for the F4 grid
keys (the lift-gate decides on the confirm window in w1_lift_harness.py / the
train_w5 harness hard-drops test at load). Determinism: no RNG in the real
block; null replicas use ``np.random.default_rng(seed)`` with pinned seeds;
same inputs -> byte-identical parquet.

Usage:
    .\\scripts\\run.ps1 scripts\\build_signature_features.py --run-id RUN-20261206-SGreal [--config configs/features_signature.yaml]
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

from nn_robot.data.features_signature import (
    DEFAULT_FEATURES_SIGNATURE_YAML,
    SIG_FLAG,
    SIGNATURE_FEATURES,
    SignatureConfig,
    five_min_increments,
    market_path_from_day,
    shuffle_signatures,
    signature_coverage_table,
    signature_day_features_from_increments,
)
from nn_robot.data.front_v2 import (
    UniverseV2Config,
    family_of_secid,
)
from nn_robot.data.options_ingest import sha256_file
from nn_robot.data.transport import PROJECT_ROOT, repo_git_sha
from nn_robot.data.w1_bv import alignment_stats

logger = logging.getLogger("build_signature_features")

DEFAULT_UNIVERSE_YAML = PROJECT_ROOT / "configs" / "universe_v2.yaml"
PIT_NS = 16 * 3600 * 10**9 + 5 * 60 * 10**9  # 16:05 UTC decision cutoff


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="scripts/build_signature_features.py", description="SG_* feature block build")
    p.add_argument("--config", default=None, type=Path)
    p.add_argument("--run-id", required=True)
    p.add_argument("--grid", default=None, help="override f4.parquet path")
    p.add_argument("--out-root", default=None, type=Path)
    p.add_argument("--null-replicas", default=None, type=int,
                   help="number of shuffle replicas (default: cfg K = 21)")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def _load_candles_canonical(secid: str, roots: list[str]) -> pd.DataFrame:
    """1m candles; FIRST existing root wins (matches build_q_features)."""
    last_missing: list[Path] = []
    for root in roots:
        p = Path(root) / secid / "1m.parquet"
        if p.is_file():
            return pd.read_parquet(p)
        last_missing.append(p)
    raise SystemExit(
        f"{secid}: 1m candles not found in any root: "
        + ", ".join(str(p) for p in last_missing))


def _write_parquet(table: pd.DataFrame, out_dir: Path, filename: str,
                   cast_int_flag: bool = True) -> tuple[Path, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t = table.copy()
    if cast_int_flag and SIG_FLAG in t.columns:
        t[SIG_FLAG] = t[SIG_FLAG].astype("int8")
    pq = out_dir / filename
    t.to_parquet(pq, index=False)
    return pq, sha256_file(pq)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg_path = Path(args.config) if args.config else DEFAULT_FEATURES_SIGNATURE_YAML
    cfg = SignatureConfig.from_yaml(cfg_path)
    config_sha = _sha256(cfg_path)

    grid_path = Path(args.grid) if args.grid else Path(cfg.grid)
    if not grid_path.is_file():
        raise SystemExit(f"grid not found: {grid_path}")
    f4 = pd.read_parquet(grid_path)
    keys = f4[["contract_id", "day"]].drop_duplicates().reset_index(drop=True)
    keys["contract_id"] = keys["contract_id"].astype(str)
    n_keys = int(len(keys))
    print(f"grid rows {len(f4)} -> unique keys {n_keys}")
    if n_keys < 1000:
        raise SystemExit(f"suspicious key count {n_keys}; aborting")

    roots = [str(r) for r in cfg.candles_roots]
    if not roots:
        raise SystemExit("candles_roots is empty in the config")

    univ = UniverseV2Config.from_yaml(DEFAULT_UNIVERSE_YAML)
    family_of: dict[str, str] = {}
    for secid in keys["contract_id"].unique():
        asset = family_of_secid(secid, univ)
        if asset is None:
            raise SystemExit(
                f"{secid}: cannot map to a V2 family (family_of_secid=None)")
        family_of[secid] = asset

    # ---- pass A: per (contract, day) 5-min increments ----------------------
    # meta: list of (contract, day_idx, d|None, b|None, n1m)
    meta: list[dict] = []
    # day_fams[day] -> list of (family, d, buckets_abs) for non-thin days
    day_fams: dict[pd.Timestamp, list] = {}
    n_candle_rows = 0
    n_contracts = 0

    for secid in sorted(keys["contract_id"].unique()):
        keys_c = keys[keys["contract_id"] == secid].copy()
        keys_c["day"] = pd.to_datetime(keys_c["day"], errors="coerce", utc=True) \
            .dt.tz_convert(None).dt.normalize()
        bars = _load_candles_canonical(secid, roots)
        n_candle_rows += int(len(bars))
        if "begin" not in bars.columns or "close" not in bars.columns:
            raise SystemExit(f"{secid}: 1m candles missing begin/close")
        begin = pd.to_datetime(bars["begin"], errors="coerce", utc=True)
        keep = (~begin.isna()).to_numpy()
        ns = begin[keep].dt.tz_convert(None) \
            .astype("datetime64[ns]").to_numpy(dtype="datetime64[ns]").view("int64")
        cs = pd.to_numeric(bars.loc[keep, "close"], errors="coerce") \
            .to_numpy(dtype=float)
        order = np.argsort(ns, kind="stable")
        ns, cs = ns[order], cs[order]
        day_ns = (ns // (24 * 3600 * 10**9)) * (24 * 3600 * 10**9)
        uniq_days = np.unique(day_ns)

        for dd_micro in keys_c["day"].to_numpy():
            dd = int(pd.Timestamp(dd_micro).value)
            lo = int(np.searchsorted(ns, dd, side="left"))
            hi = int(np.searchsorted(ns, dd + PIT_NS, side="left"))
            win = ns[lo:hi] - dd
            cw = cs[lo:hi]
            fam = family_of[secid]
            rec: dict = {
                "contract_id": secid,
                "day": pd.Timestamp(dd, unit="ns").normalize(),
                "family": fam,
                "d": None, "b": None, "n1m": int(len(win)),
            }
            if len(win) >= int(cfg.min_bars_for_features):
                res = five_min_increments(cw, win, cfg)
                if res is not None:
                    d, b, n1m = res
                    rec["d"], rec["b"], rec["n1m"] = d, b, int(n1m)
                    day_fams.setdefault(rec["day"], []).append((fam, d, b))
            meta.append(rec)
        n_contracts += 1
        logger.info("%s: %d keys done", secid, len(keys_c))

    # ---- pass B: per-day market path M (covariate, not permuted) -----------
    day_market: dict[pd.Timestamp, np.ndarray] = {}
    for day, fam_incr in day_fams.items():
        n_buckets = max(int(b.max()) + 1 for _, _, b in fam_incr) if fam_incr else 0
        day_market[day] = market_path_from_day(
            [(d, b) for _, d, b in fam_incr], n_buckets,
            int(cfg.min_families_for_market))

    # ---- real table (no RNG) ------------------------------------------------
    records: list[dict] = []
    for rec in meta:
        feats: dict[str, float]
        if rec["d"] is None:
            feats = {c: float("nan") for c in SIGNATURE_FEATURES}
        else:
            feats = signature_day_features_from_increments(
                rec["d"], rec["b"], day_market.get(rec["day"]), cfg)
        row = {"contract_id": rec["contract_id"], "day": rec["day"], **feats}
        row[SIG_FLAG] = 0 if all(np.isfinite(v) for v in feats.values()) else 1
        records.append(row)
    real = pd.DataFrame(records)
    real = real[["contract_id", "day", *SIGNATURE_FEATURES, SIG_FLAG]] \
        .sort_values(["contract_id", "day"], kind="stable").reset_index(drop=True)
    del records
    if len(real) != n_keys:
        raise SystemExit(f"real rows {len(real)} != keys {n_keys} -- misalignment")

    out_root = Path(args.out_root) if args.out_root else Path(cfg.out_root)
    out_dir = out_root / str(cfg.version)
    out_dir.mkdir(parents=True, exist_ok=True)

    real_pq, real_sha = _write_parquet(real, out_dir, "sg.parquet")
    print(f"real sg.parquet rows={len(real)} sha={real_sha[:16]}...")

    # coverage (real block only)
    cov = signature_coverage_table(real, family_of)
    cov.to_csv(out_dir / "coverage_by_family.csv", index=False)
    cov_json = [{"asset": r.asset, "n_rows": int(r.n_rows),
                 "n_covered": int(r.n_covered),
                 "coverage": None if pd.isna(r.coverage) else float(r.coverage)}
                for r in cov.itertuples()]
    feat_cov = {c: float(real[c].notna().mean()) for c in SIGNATURE_FEATURES}
    keys2 = real[["contract_id", "day"]].drop_duplicates()
    align = alignment_stats(real, keys2)

    # ---- shuffle null replicas (K=21, pinned seeds) ------------------------
    seeds = cfg.null_seeds()
    n_rep = args.null_replicas if args.null_replicas is not None else len(seeds)
    if not (1 <= n_rep <= len(seeds)):
        raise SystemExit(f"--null-replicas {n_rep} out of [1, {len(seeds)}]")
    seeds = seeds[:n_rep]
    shuf_files: list[dict] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        shuf_records: list[dict] = []
        for rec in meta:
            feats: dict[str, float]
            if rec["d"] is None or len(rec["d"]) == 0:
                feats = {c: float("nan") for c in SIGNATURE_FEATURES}
            else:
                feats = shuffle_signatures(
                    rec["d"], rec["b"], day_market.get(rec["day"]), rng, cfg)
            row = {"contract_id": rec["contract_id"], "day": rec["day"], **feats}
            row[SIG_FLAG] = 0 if all(np.isfinite(v) for v in feats.values()) else 1
            shuf_records.append(row)
        shuf = pd.DataFrame(shuf_records)
        shuf = shuf[["contract_id", "day", *SIGNATURE_FEATURES, SIG_FLAG]] \
            .sort_values(["contract_id", "day"], kind="stable").reset_index(drop=True)
        del shuf_records
        if len(shuf) != n_keys:
            raise SystemExit(f"shuf seed {seed} rows {len(shuf)} != keys {n_keys}")
        fn = f"{cfg.null_marker}_{seed}.parquet"
        _pq, _sha = _write_parquet(shuf, out_dir, fn)
        shuf_files.append({"seed": seed, "file": fn, "sha256": _sha, "rows": int(len(shuf))})
        print(f"shuffle {seed}: file={fn} sha={_sha[:16]}...")

    # ---- run.json / manifest.json --------------------------------------------
    run_doc = {
        "run_id": args.run_id,
        "block": "SG",
        "feature_set": cfg.feature_set,
        "version": cfg.version,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": repo_git_sha(),
        "config_sha256": config_sha,
        "inputs": {
            "grid": str(cfg.grid),
            "candles_roots": list(cfg.candles_roots),
            "grid_sha256": sha256_file(grid_path),
        },
        "totals": {
            "n_rows": int(len(real)),
            "n_keys": int(n_keys),
            "n_columns": int(len(real.columns)),
            "n_feature_columns": int(len(SIGNATURE_FEATURES)),
            "n_candle_rows": int(n_candle_rows),
            "n_contracts": int(n_contracts),
        },
        "alignment": align,
        "coverage_total": cov_json[-1]["coverage"] if cov_json else None,
        "coverage_by_family": cov_json,
        "feature_coverage": feat_cov,
        "determinism": {"parquet_sha256": real_sha, "config_sha256": config_sha},
        "null": {
            "K": int(len(shuf_files)),
            "seeds": [f["seed"] for f in shuf_files],
            "files": shuf_files,
        },
        "params": {
            "decision_utc_time": cfg.decision_utc_time,
            "min_bars_for_features": int(cfg.min_bars_for_features),
            "resample_minutes": int(cfg.resample_minutes),
            "min_families_for_market": int(cfg.min_families_for_market),
            "min_buckets_for_corr": int(cfg.min_buckets_for_corr),
        },
    }
    (out_dir / "run.json").write_text(
        json.dumps(run_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    artifacts = {
        "sg.parquet": {"sha256": real_sha, "rows": int(len(real))},
        "coverage_by_family.csv": {
            "sha256": _sha256(out_dir / "coverage_by_family.csv")},
        "run.json": {"sha256": sha256_file(out_dir / "run.json")},
        **{f["file"]: {"sha256": f["sha256"], "rows": f["rows"]}
           for f in shuf_files},
    }
    (out_dir / "manifest.json").write_text(
        json.dumps({**run_doc, "artifacts": artifacts},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- raw coverage report ---------------------------------------------------
    reports = Path(cfg.reports_root)
    reports.mkdir(parents=True, exist_ok=True)
    status = {
        "run_id": args.run_id, "block": "SG", "n_rows": n_keys,
        "n_contracts": n_contracts,
        "coverage_total": cov_json[-1]["coverage"] if cov_json else None,
        "coverage_by_family": cov_json,
        "parquet_sha256": real_sha,
        "null": {"K": int(len(shuf_files)), "seeds": [f["seed"] for f in shuf_files]},
        "note": "raw coverage/status only; lift-gate verdict is produced by "
                "scripts/w1_lift_harness.py --block SG --block-name SG",
    }
    (reports / f"w1-SG-{args.run_id}.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"# W1 SG block -- raw coverage ({args.run_id})", "",
             f"- rows: {n_keys}  contracts: {n_contracts}  sha: {real_sha[:16]}...",
             f"- null replicas: {len(shuf_files)} seeds {seeds[0]}..{seeds[-1]}",
             f"- coverage TOTAL: {status['coverage_total']:.4f}"
             if status["coverage_total"] is not None else "- coverage TOTAL: n/a"]
    lines.append("")
    lines.append("| asset | n_rows | n_covered | coverage |")
    lines.append("|---|---|---|---|")
    for r in cov_json:
        lines.append(f"| {r['asset']} | {r['n_rows']} | {r['n_covered']} | "
                     f"{r['coverage']:.4f}" if r["coverage"] is not None else
                     f"| {r['asset']} | {r['n_rows']} | {r['n_covered']} | n/a |")
    (reports / f"w1-SG-{args.run_id}.md").write_text("\n".join(lines), encoding="utf-8")

    print("=" * 70)
    print(f"SG_* block run_id={args.run_id}  -> {real_pq} (sha {real_sha[:12]}...)")
    print(f"keys={n_keys} contracts={n_contracts} candle_rows={n_candle_rows} "
          f"null_replicas={len(shuf_files)}")
    print(f"SG coverage TOTAL: {cov_json[-1]['coverage']:.4f}" if cov_json
          else "SG coverage n/a")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
