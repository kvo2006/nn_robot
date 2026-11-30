"""Build the PIT feature dataset for step-8 baselines (features.md §6/§13).

Reads the frozen labelled lake + 1m/daily candles + contracts.yaml and writes,
per contract:

    data/processed/datasets/<feature_set>/<version>/<SECID>.parquet
    data/processed/datasets/<feature_set>/<version>/manifest.json

The pipeline (pure core in ``src/nn_robot/data/{features,dataset}.py``):
features per contract -> concat -> :func:`assemble_dataset` (segment/au/cls_w)
-> :func:`apply_liquidity_gate` (PIT drop) -> per-contract parquets.

Determinism: no RNG/network; the same inputs produce byte-identical parquets
(re-run the script and compare the SHA256 in the manifest). The manifest adds
``created_utc`` (so manifest bytes differ), the parquets must not.

Usage:
    .\\scripts\\run.ps1 scripts\\features.py --run-id RUN-20261128-211210-3fe426b --side long
    .\\scripts\\run.ps1 scripts\\features.py --run-id RUN-... --side long --feature-set F1 --version v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from nn_robot.data.dataset import (
    DATASET_SCHEMA,
    FEATURE_NAMES,
    FLAG_COLUMNS,
    apply_liquidity_gate,
    assemble_dataset,
    build_manifest,
)
from nn_robot.data.features import PROJECT_ROOT, DEFAULT_FEATURES_YAML, FeatureConfig, build_features_for_contract

logger = logging.getLogger("features")

DATA_ROOT_DEFAULT = PROJECT_ROOT / "data" / "raw" / "moex_iss"
LABELS_ROOT_DEFAULT = PROJECT_ROOT / "data" / "processed" / "labels"
DATASETS_ROOT_DEFAULT = PROJECT_ROOT / "data" / "processed" / "datasets"
CONTRACTS_YAML = PROJECT_ROOT / "configs" / "contracts.yaml"

SIDES = {"long": 1, "short": -1}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PIT feature dataset from the frozen labelled lake."
    )
    parser.add_argument("--run-id", required=True, help="RUN-YYYYMMDD-HHMMSS-<sha7>")
    parser.add_argument("--side", default="long", choices=sorted(SIDES))
    parser.add_argument("--feature-set", default=None, help="override configs/features.yaml feature_set")
    parser.add_argument("--version", default=None, help="override configs/features.yaml version")
    parser.add_argument("--secids", default=None,
                        help="comma-separated override of configs/features.yaml inputs.secids")
    parser.add_argument("--features-yaml", default=None, type=Path)
    parser.add_argument("--labels-root", default=None, type=Path)
    parser.add_argument("--data-root", default=None, type=Path)
    parser.add_argument("--datasets-root", default=None, type=Path)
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


def _contracts_meta() -> dict[str, dict]:
    """configs/contracts.yaml -> {secid: meta} (money_per_point/cluster/.../go)."""
    raw = yaml.safe_load(CONTRACTS_YAML.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "contracts" not in raw:
        raise ValueError(f"{CONTRACTS_YAML}: expected top-level 'contracts' key")
    out: dict[str, dict] = {}
    for secid, entry in raw["contracts"].items():
        out[str(secid)] = {
            "secid": str(secid),
            "cluster": str(entry["cluster"]),
            "money_per_point": float(entry["money_per_point"]),
            "go": float(entry["go"]),
            "buy_sell_fee": float(entry["buy_sell_fee"]),
        }
    return out


def _load_contract(run_id: str, secid: str, side: str, data_root: Path,
                   labels_root: Path, meta: dict, config: FeatureConfig
                   ) -> tuple[pd.DataFrame, dict]:
    """Features (PIT) for one contract -- returns (features_df, meta_entry)."""
    labels_path = labels_root / run_id / side / f"{secid}.parquet"
    candle_path = data_root / "candles" / run_id / secid / "1m.parquet"
    daily_path = data_root / "daily" / run_id / f"{secid}.parquet"
    missing = [p for p in (labels_path, candle_path, daily_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{secid}: missing inputs {[str(p) for p in missing]}")

    labels_df = pd.read_parquet(labels_path)
    minute_df = pd.read_parquet(candle_path)
    daily_df = pd.read_parquet(daily_path)
    feats = build_features_for_contract(
        labels_df, minute_df, daily_df, meta, config=config
    )
    return feats


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = FeatureConfig.from_yaml(args.features_yaml)
    if args.feature_set is not None:
        config = config.model_copy(update={"feature_set": args.feature_set})
    if args.version is not None:
        config = config.model_copy(update={"version": args.version})

    run_id = args.run_id
    side = args.side
    if args.secids is not None:
        secids = [s for s in re.split(r"[\s,;]+", args.secids) if s]
    else:
        secids = list(config.inputs.secids)
    if not secids:
        raise SystemExit("--secids: no contracts parsed")

    data_root = args.data_root or DATA_ROOT_DEFAULT
    labels_root = args.labels_root or LABELS_ROOT_DEFAULT
    out_root = (args.datasets_root or DATASETS_ROOT_DEFAULT) / config.feature_set / config.version
    out_root.mkdir(parents=True, exist_ok=True)

    meta = _contracts_meta()
    feature_dfs: list[pd.DataFrame] = []
    entries: list[dict] = []

    for secid in secids:
        if secid not in meta:
            logger.error("%s: missing in configs/contracts.yaml; skipping", secid)
            continue
        try:
            feats = _load_contract(run_id, secid, side, data_root, labels_root,
                                   meta[secid], config)
        except FileNotFoundError as exc:
            logger.warning("%s", exc)
            continue
        feature_dfs.append(feats)
        entries.append({
            "secid": secid,
            "n_input": int(len(feats)),
            "n_dropped": 0,
            "n_kept": 0,
            "sha256": None,
        })
        logger.info("%-8s features built: %d rows", secid, len(feats))

    if not feature_dfs:
        logger.error("no contracts could be built (run_id/side/data missing?)")
        return 2

    population = pd.concat(feature_dfs, ignore_index=True)
    logger.info("population: %d rows across %d contracts", len(population), len(feature_dfs))

    assembled = assemble_dataset(population, config)
    kept, drop_stats = apply_liquidity_gate(assembled, config)
    logger.info(
        "gate: input=%d kept=%d dropped=%d (fraction=%.4f) by_reason=%s",
        drop_stats["n_input"], drop_stats["n_kept"], drop_stats["n_dropped"],
        drop_stats["drop_fraction"], drop_stats["by_reason"],
    )

    kept_by_secid = {s: g for s, g in kept.groupby("secid", sort=False)}
    parquet_sha: dict[str, str] = {}
    for idx, entry in enumerate(entries):
        secid = entry["secid"]
        df = kept_by_secid.get(secid)
        if df is None or len(df) == 0:
            entry["n_dropped"] = entry["n_input"]
            continue
        entry["n_dropped"] = entry["n_input"] - int(len(df))
        entry["n_kept"] = int(len(df))
        out = out_root / f"{secid}.parquet"
        df[DATASET_SCHEMA].to_parquet(out, index=False)
        entry["sha256"] = _sha256(out)
        parquet_sha[str(secid)] = entry["sha256"]
        logger.info("%-8s written: n_kept=%d sha256=%s", secid, len(df), entry["sha256"][:12])

    boundaries = _split_boundaries(assembled, config)
    manifest = build_manifest(
        run_id=run_id,
        side=side,
        feature_set=config.feature_set,
        version=config.version,
        config=config,
        git_sha=_git_sha(),
        config_sha256=_sha256(args.features_yaml or DEFAULT_FEATURES_YAML),
        code_sha256={
            "features.py": _sha256(Path(__file__).resolve()),
            "src/nn_robot/data/features.py": _sha256(PROJECT_ROOT / "src" / "nn_robot" / "data" / "features.py"),
            "src/nn_robot/data/dataset.py": _sha256(PROJECT_ROOT / "src" / "nn_robot" / "data" / "dataset.py"),
        },
        per_contract=entries,
        drop_stats=drop_stats,
        split_boundaries=boundaries,
        feature_list=[*FEATURE_NAMES, *FLAG_COLUMNS],
        segment_stats={
            "pre_gate": _segment_y_stats(assembled),
            "post_gate": _segment_y_stats(kept),
        },
    )
    manifest["created_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (out_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("manifest: %s", out_root / "manifest.json")
    logger.info("totals: %s", manifest["totals"])
    return 0


def _segment_y_stats(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Per-segment row/positive counts (manifest evidence, features.md §6)."""
    out: dict[str, dict[str, int]] = {}
    if "segment" not in df.columns or "y" not in df.columns:
        return out
    for seg in ("train", "val", "test", "excluded"):
        m = (df["segment"] == seg).to_numpy()
        if not m.any():
            continue
        out[seg] = {
            "n": int(m.sum()),
            "n_pos": int(pd.to_numeric(df.loc[m, "y"], errors="coerce").fillna(0).sum()),
        }
    return out


def _split_boundaries(assembled: pd.DataFrame, config: FeatureConfig) -> dict[str, str]:
    """Re-derive B1/B2 from the assembled population for the manifest (spec §7)."""
    from nn_robot.data import dataset as ds
    _, _, _, bounds = ds.split_population(assembled, config)
    out: dict[str, str] = {}
    for key, val in bounds.items():
        ts = pd.Timestamp(val)
        out[key] = ts.isoformat()
    return out


if __name__ == "__main__":
    sys.exit(main())
