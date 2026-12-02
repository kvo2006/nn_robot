"""A6 NN preprocessing runner (PLAN-20261202 section 3 A6, section 8 P2).

Fits the winsor/rank-gauss/cluster preprocessor on a *train* features frame and
saves the params artifact (NPZ + sidecar JSON) so any val/test transform is a
pure apply that cannot influence the fit.

    .\\scripts\\run.ps1 scripts\\preprocess_v3.py --run-id RUN-<id> --train-parquet <f3-frame.parquet> [--cluster-col family]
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

import pandas as pd

from nn_robot.data.preprocess_v3 import (
    PARAMS_ARTIFACT_NAME,
    PP3Config,
    PP3Preprocessor,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREPROCESS_V3_YAML = PROJECT_ROOT / "configs" / "preprocess_v3.yaml"
_IDENTITY_COLS = ("contract_id", "day")

logger = logging.getLogger("preprocess_v3")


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
    except Exception:  # pragma: no cover - best effort
        return None
    return None


def _meta(cfg: PP3Config, run_id: str, yaml_path: Path) -> dict:
    return {
        "run_id": run_id,
        "feature_set": cfg.feature_set,
        "version": cfg.version,
        "block": cfg.block,
        "git_sha": _git_sha(),
        "config_sha256": _sha256(yaml_path),
        "code_sha256": {
            "scripts/preprocess_v3.py": _sha256(Path(__file__)),
            "src/nn_robot/data/preprocess_v3.py": _sha256(
                PROJECT_ROOT / "src" / "nn_robot" / "data" / "preprocess_v3.py"),
        },
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True,
                        help="artifact run id, e.g. RUN-<id> or smoke-<suffix>")
    parser.add_argument("--train-parquet", required=True, type=Path,
                        help="train features frame to fit params on")
    parser.add_argument("--cluster-col", default=None,
                        help="categorical column mapped to cluster_id (optional)")
    parser.add_argument("--feature-cols", default=None,
                        help="comma-separated numeric feature columns; default = "
                             "all columns except identity + cluster col")
    parser.add_argument("--yaml", default=None, type=Path,
                        help="config yaml (default configs/preprocess_v3.yaml)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    yaml_path = Path(args.yaml) if args.yaml is not None else DEFAULT_PREPROCESS_V3_YAML
    cfg = PP3Config.from_yaml(yaml_path)

    train_path = Path(args.train_parquet)
    if not train_path.is_file():
        raise SystemExit(f"train parquet not found: {train_path}")
    train = pd.read_parquet(train_path)

    if args.feature_cols:
        feature_cols = [c.strip() for c in args.feature_cols.split(",") if c.strip()]
    else:
        exclude = set(_IDENTITY_COLS)
        if args.cluster_col:
            exclude.add(args.cluster_col)
        feature_cols = [c for c in train.columns
                        if c not in exclude and c not in _IDENTITY_COLS]
    missing = [c for c in feature_cols if c not in train.columns]
    if missing:
        raise SystemExit(f"feature cols missing from train frame: {missing}")
    if args.cluster_col and args.cluster_col not in train.columns:
        raise SystemExit(f"cluster col missing from train frame: {args.cluster_col}")

    pp = PP3Preprocessor(cfg).fit(
        train, feature_cols=feature_cols, cluster_col=args.cluster_col)
    out_root = PROJECT_ROOT / cfg.out_root / cfg.version
    params_path = out_root / PARAMS_ARTIFACT_NAME
    params_path = pp.params.save(params_path)
    pq_sha = _sha256(params_path)
    j_sha = _sha256(params_path.with_suffix(".json"))

    meta = _meta(cfg, args.run_id, yaml_path)
    totals = {
        "train_rows": int(len(train)),
        "n_features": len(feature_cols),
        "cluster_col": args.cluster_col,
        "n_clusters": pp.params.n_clusters if pp.params else 0,
        "winsor_low_pct": cfg.winsor_low_pct,
        "winsor_high_pct": cfg.winsor_high_pct,
        "rank_gauss_eps": cfg.rank_gauss_eps,
        "na_fill": cfg.na_fill,
    }
    run_doc = {**meta, "train_parquet": str(train_path),
               "feature_cols": feature_cols, "totals": totals}
    (out_root / "run.json").write_text(
        json.dumps(run_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "manifest.json").write_text(
        json.dumps({
            **meta, "train_parquet": str(train_path),
            "feature_cols": feature_cols,
            "artifacts": {
                "params.npz": {"sha256": pq_sha, "rows": None},
                "params.json": {"sha256": j_sha, "rows": None},
            },
            "totals": totals,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = PROJECT_ROOT / cfg.reports_root / (
        f"preprocess-{cfg.version.replace('/', '-')}-{args.run_id}.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps({**meta, "feature_cols": feature_cols, "totals": totals,
                    "params_npz_sha256": pq_sha, "params_json_sha256": j_sha},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 70)
    print(f"A6 preprocess fit  run_id={args.run_id}  version={cfg.version}")
    print(f"  train       : {train_path} ({len(train)} rows)")
    print(f"  features    : {len(feature_cols)} numeric -> winsor "
          f"{cfg.winsor_low_pct}/{cfg.winsor_high_pct} + rank-gauss + NaN-mask")
    if args.cluster_col:
        print(f"  cluster     : {args.cluster_col} -> {pp.params.n_clusters} ids")
    print(f"  params.npz sha256: {pq_sha}  params.json sha256: {j_sha}")
    print(f"  artifacts   : {out_root}")
    print(f"  report      : {report_path}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
