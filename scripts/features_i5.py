"""I5 raw curve status report (T-20261205-16): full-curve depth and far-rank
coverage before the lift gate.

Read-only, deterministic (no RNG/network/GPU).  Loads the merged v1+v2+v3
daily lake, builds the per-family I5 curve frames (the exact code path of
``scripts/build_i5.py``) and reports:

- per-family depth of the full curve (median / p90 / max live ranks per day),
- share of family-days with a 5th / 6th / 10th contract (rank 4/5/9),
- coverage of the key far features (``i5_basis_5``, ``i5_basis_10``,
  ``i5_basis_far``, ``i5_oi_far_share``, ``i5_corr_1_far``).

The lift-gate verdict is the harness's job; this is raw status only (the same
role as ``scripts/features_w.py`` for the W block).

Usage:
    .\\scripts\\run.ps1 scripts\\features_i5.py --run-id RUN-20261205-HHMMSS-i5raw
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

from nn_robot.data.features_i5 import (
    DEFAULT_FEATURES_I5_YAML,
    I5_FEATURES,
    I5Config,
    family_curve_frame_i5,
)
from nn_robot.data.front_v2 import UniverseV2Config, family_of_secid, load_daily_lake
from nn_robot.data.transport import repo_git_sha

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
    m = _RUN_TS_RE.match(str(run_id))
    if m:
        y, mo, d, hh, mi, ss = (int(x) for x in m.groups())
        return datetime(y, mo, d, hh, mi, ss, tzinfo=timezone.utc).isoformat()
    return _FIXED_RUN_UTC.isoformat()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="scripts/features_i5.py",
        description="I5 raw full-curve depth/coverage status (before the gate)")
    p.add_argument("--run-id", required=True)
    p.add_argument("--config", default=None, type=Path)
    p.add_argument("--daily-dir", action="append", default=None, type=Path)
    p.add_argument("--reports-root", default=None, type=Path)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config) if args.config else DEFAULT_FEATURES_I5_YAML
    raw = _load_yaml(cfg_path)
    daily_dirs = [Path(d) for d in raw["daily_dirs"]]
    if args.daily_dir:
        for d in args.daily_dir:
            if d not in daily_dirs:
                daily_dirs.append(d)
    reports_root = Path(args.reports_root) if args.reports_root \
        else PROJECT_ROOT / raw["reports_root"]

    univ = UniverseV2Config.from_yaml(UNIVERSE_V2_YAML)
    lake = load_daily_lake(daily_dirs)
    ict = I5Config(
        n_contracts=int(raw["n_contracts"]),
        far_start=int(raw["far_start"]),
        far_ref=int(raw["far_ref"]),
        ma_window=int(raw["ma_window"]),
        days_per_year=int(raw["days_per_year"]),
    )

    family_rows: list[dict] = []
    n_all_days = 0
    for fam in univ.families:
        fam_contracts = {
            sid: df for sid, df in lake.items()
            if family_of_secid(sid, univ) == fam.asset and df is not None
            and len(df)
        }
        if not fam_contracts:
            family_rows.append({
                "asset": fam.asset, "n_contracts": 0, "n_days": 0,
                "depth_median": None, "depth_p90": None, "depth_max": None,
                "share_rank5": None, "share_rank6": None, "share_rank10": None,
                "cov_basis_5": None, "cov_basis_10": None, "cov_basis_far": None,
                "cov_oi_far_share": None, "cov_corr_1_far": None})
            continue
        frame = family_curve_frame_i5(fam_contracts, ict)
        nd = len(frame)
        n_all_days += nd
        depth = (frame["i5_oi_depth_share"].to_numpy(float)
                 * ict.n_contracts)
        depth = depth[np.isfinite(depth)]
        def _share(col: str) -> float | None:
            v = frame[col].to_numpy(float)
            finite = np.isfinite(v)
            return float(finite.mean()) if nd else None
        family_rows.append({
            "asset": fam.asset, "n_contracts": len(fam_contracts),
            "n_days": int(nd),
            "depth_median": (float(np.median(depth)) if len(depth) else None),
            "depth_p90": (float(np.quantile(depth, 0.9)) if len(depth) else None),
            "depth_max": (float(depth.max()) if len(depth) else None),
            "share_rank5": _share("i5_basis_5"),
            "share_rank6": _share("i5_basis_6"),
            "share_rank10": _share("i5_basis_10"),
            "cov_basis_5": _share("i5_basis_5"),
            "cov_basis_10": _share("i5_basis_10"),
            "cov_basis_far": _share("i5_basis_far"),
            "cov_oi_far_share": _share("i5_oi_far_share"),
            "cov_corr_1_far": _share("i5_corr_1_far"),
        })

    meta = {
        "run_id": args.run_id, "block": "I5", "version": "raw-status",
        "git_sha": repo_git_sha(), "created_utc": _run_timestamp(args.run_id),
        "config_sha256": _sha256(cfg_path),
        "note": "raw full-curve depth/coverage only; lift-gate verdict is "
                "scripts/w1_lift_harness.py --block <i5.parquet> --block-name I5",
    }
    doc = {"meta": meta, "families": family_rows,
           "n_total_family_days": n_all_days}
    reports_root.mkdir(parents=True, exist_ok=True)
    (reports_root / f"w1-I5-raw-{args.run_id}.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"# I5 full-curve raw status ({args.run_id})", "",
             f"n_total_family_days: {n_all_days}  (git {meta['git_sha'][:7]})", "",
             "| asset | n_contracts | n_days | depth med/p90/max | "
             "sh5 | sh6 | sh10 | cov basis5 | cov basis10 | cov basis_far | "
             "cov oi_far | cov corr1far |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in family_rows:
        def _f(x):
            return "-" if x is None else f"{x:.3f}"
        lines.append(
            f"| {r['asset']} | {r['n_contracts']} | {r['n_days']} | "
            f"{_f(r['depth_median'])}/{_f(r['depth_p90'])}/{_f(r['depth_max'])} "
            f"| {_f(r['share_rank5'])} | {_f(r['share_rank6'])} | "
            f"{_f(r['share_rank10'])} | {_f(r['cov_basis_5'])} | "
            f"{_f(r['cov_basis_10'])} | {_f(r['cov_basis_far'])} | "
            f"{_f(r['cov_oi_far_share'])} | {_f(r['cov_corr_1_far'])} |")
    (reports_root / f"w1-I5-raw-{args.run_id}.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")

    print(f"[features_i5] run={args.run_id} families={len(family_rows)} "
          f"total_family_days={n_all_days} status written")
    return 0


def _load_yaml(path: Path) -> dict:
    import yaml
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "features_i5" not in raw:
        raise ValueError(f"{path}: expected top-level 'features_i5'")
    return raw["features_i5"]


if __name__ == "__main__":
    sys.exit(main())
