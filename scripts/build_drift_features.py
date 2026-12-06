"""W2 (PLAN-20261206): build the drift feature store for side pairs.

Inputs (all read-only, test never touched):
- ``data/processed/side/v1/side.parquet``  (10 883 pairs, day <= 2025-09-26)
- v3 daily lake (``data/raw/moex_iss_v3/RUN-.../daily``, later-wins over v1/v2)
- front calendar ``data/reference/front_v2/RUN-20261201-062645-b199927/``
  (contract_id -> asset map)

Outputs:
- ``data/processed/side_drift/<ver>/drift.parquet`` (schema DRIFT_SCHEMA)
- ``manifest.json`` / ``run.json``  (SHA256, deterministic)
- ``reports/side_drift-<run-id>.{json,md}``

Determinism: reruns produce byte-identical parquet (checked by the caller with
a second ``--run-id`` invocation).

Repro:
    .\\scripts\\run.ps1 scripts\\build_drift_features.py --run-id W2DRIFT1
    .\\scripts\\run.ps1 scripts\\build_drift_features.py --run-id W2DRIFT2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from nn_robot.data import features_drift as fd
from nn_robot.data.transport import repo_git_sha

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SIDE_PARQUET = PROJECT_ROOT / "data" / "processed" / "side" / "v1" / "side.parquet"
FRONT_CAL = PROJECT_ROOT / "data" / "reference" / "front_v2" / "RUN-20261201-062645-b199927" / "front_calendar.parquet"
DAILY_DIRS = [
    PROJECT_ROOT / "data" / "raw" / "moex_iss" / "daily" / "RUN-20261128-211210-3fe426b",
    PROJECT_ROOT / "data" / "raw" / "moex_iss_v2" / "RUN-20261130-214437-b199927" / "daily",
    PROJECT_ROOT / "data" / "raw" / "moex_iss_v3" / "RUN-20261202-114407-209a008" / "daily",
]
OUT_ROOT = PROJECT_ROOT / "data" / "processed" / "side_drift"
REPORTS = PROJECT_ROOT / "reports"
VALID_END = "2025-09-26"  # test boundary -- never read beyond

_FIXED_RUN_UTC = datetime(2026, 12, 6, 0, 0, 0, tzinfo=timezone.utc)
_RUN_TS_RE = re.compile(r"RUN-(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})-")


def _sha256_file(path: Path) -> str:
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


def _load_lake() -> dict[str, pd.DataFrame]:
    from nn_robot.data.front_v2 import load_daily_lake

    return load_daily_lake([d for d in DAILY_DIRS if d.is_dir()])


def _load_asset_map() -> dict[str, str]:
    cal = pd.read_parquet(FRONT_CAL, columns=["secid", "asset"])
    return dict(zip(cal["secid"].astype(str), cal["asset"].astype(str)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", default="W2DRIFT")
    ap.add_argument("--version", default="v1", help="store subdir under side_drift")
    args = ap.parse_args()

    if not SIDE_PARQUET.exists():
        raise SystemExit(f"missing side pair store: {SIDE_PARQUET}")
    pairs = pd.read_parquet(SIDE_PARQUET)
    if set(pairs["day"]).issubset({d for d in pairs["day"] if d <= VALID_END}) is False:
        raise SystemExit("side pairs contain test rows -- refusing to build")
    print(f"[build_drift] pairs: {len(pairs)} (day <= {VALID_END})")

    lake = _load_lake()
    print(f"[build_drift] lake contracts: {len(lake)}")

    # contract_id present in the lake? (labels use front secid; fall back to a
    # family-aware map for robustness but drop nothing)
    cid_map = _load_asset_map()
    expected = set(pairs["contract_id"].astype(str))
    found = expected & set(lake.keys())
    missing = expected - set(lake.keys())
    if len(found) == 0:
        raise SystemExit("no pair contract has a daily frame in the lake")
    print(f"[build_drift] lake coverage of pair contracts: {len(found)}/{len(expected)} "
          f"(missing {len(missing)})")

    drift = fd.build_drift_frame(pairs, lake, cid_map)
    fd.validate_drift_frame(drift)
    print(f"[build_drift] drift rows: {len(drift)} cols: {len(drift.columns)}")

    out_dir = OUT_ROOT / args.version
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet = out_dir / "drift.parquet"
    drift.to_parquet(parquet, index=False)
    sha = _sha256_file(parquet)

    cfg = {
        "feature_set": "SIDE-DRIFT",
        "version": args.version,
        "n_features": len(fd.DRIFT_RAW_FEATURES),
        "sources": {
            "pairs": str(SIDE_PARQUET),
            "front_calendar": str(FRONT_CAL),
            "daily_dirs": [str(d) for d in DAILY_DIRS],
        },
        "val_end": VALID_END,
        "fxs": list(fd.FX_PROXY_ASSETS),
    }
    manifest = {
        "run_id": args.run_id,
        "artifact": str(parquet),
        "sha256": sha,
        "n_rows": int(len(drift)),
        "columns": list(drift.columns),
        "config": cfg,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    run_json = {
        "run_id": args.run_id,
        "created_utc": _run_timestamp(args.run_id),
        "git_sha": repo_git_sha(),
        "python": __import__("sys").version.split()[0],
        "manifest_sha256": _sha256_file(out_dir / "manifest.json"),
        "n_rows": int(len(drift)),
        "n_features": len(fd.DRIFT_RAW_FEATURES),
        "coverage": {c: float(round(drift[c].notna().mean(), 6))
                     for c in fd.DRIFT_RAW_FEATURES},
    }
    (out_dir / "run.json").write_text(
        json.dumps(run_json, ensure_ascii=False, indent=2), encoding="utf-8")

    REPORTS.mkdir(parents=True, exist_ok=True)
    rep_json = REPORTS / f"side_drift-{args.run_id}.json"
    rep_md = REPORTS / f"side_drift-{args.run_id}.md"
    rep_json.write_text(json.dumps(run_json, ensure_ascii=False, indent=2), encoding="utf-8")
    cov = run_json["coverage"]
    lines = [
        f"# Side drift store (W2) — {args.run_id}",
        "",
        f"Read-only: test (day > {VALID_END}) не читается; цель/риск/сплит не меняются.",
        "",
        f"- **rows {len(drift)} / features {len(fd.DRIFT_RAW_FEATURES)} / """
        f"sha256 `{sha[:16]}…`**",
        f"- lake coverage of pair contracts: {len(found)}/{len(expected)}",
        "",
        "| feature | finite share |",
        "|---|---:|",
    ]
    for c in fd.DRIFT_RAW_FEATURES:
        lines.append(f"| {c} | {cov[c]:.4f} |")
    lines.append("")
    rep_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[build_drift] artifact -> {parquet}  sha256={sha}")
    print(f"[build_drift] report   -> {rep_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
