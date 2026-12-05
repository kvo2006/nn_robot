"""P1 (PLAN-20261205): build the continuous first-passage (touch-grid) pool.

Reads the front calendar + the merged daily lake and writes the decision pool:
per-level touch arrays ``T_profit[k_tp]`` / ``T_loss[k_sl]``, per-H admission
masks (``_span_reason`` for each H separately), per-k_sl costs (ADR-0018 margin)
and the frozen-control label/barrier/t1 for ``(1.0, 1.65, 30)``, then runs the
mandatory control (TRIALS T-20261205-05):

* intersection (contract_id, day, side) with frozen labels == 25 880;
* recomputed ``y`` == frozen ``y``: 25 880/25 880 (0 mismatch);
* ``barrier`` match: 25 880/25 880;
* ``base`` (density of y=1 on all control rows, both sides, all segments) ==
  0.37218 (fact 0.372179).

If the control does not converge the engine is considered broken and the cell
economics must not be published (geometry_econ checks ``control_ok``).

Artifacts:
    data/processed/touch_grid/v1/<run>/pool.parquet
    data/processed/touch_grid/v1/<run>/manifest.json
    data/processed/touch_grid/v1/<run>/run.json
    reports/touch-grid-<run>.{json,md}

Deterministic: no RNG/network; same --run-id -> byte-identical parquet.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from nn_robot.backtest.costs import CostModel, CostsConfig
from nn_robot.backtest.first_passage import (
    CONTROL_H,
    CONTROL_K_SL,
    CONTROL_K_TP,
    H_LEVELS,
    HMAX_DEFAULT,
    KSL_LEVELS,
    KTP_LEVELS,
    build_pool,
    load_family_costs,
)
from nn_robot.data.front_v2 import load_daily_lake
from nn_robot.data.ingest import make_run_id
from nn_robot.data.labels_v2 import LabelsV2Config
from nn_robot.data.transport import repo_git_sha, sha256_file, write_manifest

logger = logging.getLogger("build_touch_grid")

DEFAULT_FRONT = Path(
    "data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet")
DEFAULT_DAILY = [
    Path("data/raw/moex_iss/daily/RUN-20261128-211210-3fe426b"),
    Path("data/raw/moex_iss_v2/RUN-20261130-214437-b199927/daily"),
]
DEFAULT_FROZEN_LONG = Path(
    "data/processed/labels_v2/RUN-20261203-W02lab-1/long")
DEFAULT_FROZEN_SHORT = Path(
    "data/processed/labels_v2/RUN-20261203-W03lab-short/short")
DEFAULT_CONFIG = Path("configs/labels_v2.yaml")
DEFAULT_PROCESSED = Path("data/processed/touch_grid/v1")
DEFAULT_REPORTS = Path("reports")

# Deterministic created_utc for explicit (non-embedded-timestamp) run ids so a
# rebuild with the same --run-id is byte-identical (A1 rerun; mirrors labels_daily).
FIXED_RUN_UTC = datetime(2026, 12, 5, 0, 0, 0, tzinfo=timezone.utc)
_RUN_TS_RE = re.compile(r"RUN-(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})-")

FROZEN_COLS = ["day", "contract_id", "side", "y", "barrier"]


def _run_timestamp(run_id: str) -> str:
    m = _RUN_TS_RE.match(run_id)
    if m:
        y, mo, d, h, mi, s = (int(x) for x in m.groups())
        return datetime(y, mo, d, h, mi, s, tzinfo=timezone.utc).isoformat()
    return FIXED_RUN_UTC.isoformat()


def _parse_grid(arg: str, default: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(float(x) for x in arg.split(",")) if arg else default


def load_frozen_labels(dirs: list[Path]) -> pd.DataFrame:
    """Concatenate frozen labels (long+short) into a control frame."""
    frames: list[pd.DataFrame] = []
    for d in dirs:
        if not d.is_dir():
            raise FileNotFoundError(f"frozen labels dir not found: {d}")
        for p in sorted(d.glob("*.parquet")):
            frames.append(pd.read_parquet(p)[FROZEN_COLS])
    if not frames:
        raise ValueError("no frozen label parquets found")
    out = pd.concat(frames, ignore_index=True)
    out["day"] = pd.to_datetime(out["day"], errors="coerce").dt.normalize()
    out["contract_id"] = out["contract_id"].astype(str)
    out["side"] = out["side"].astype(int)
    out["y"] = pd.to_numeric(out["y"], errors="coerce").astype("Int64")
    out["barrier"] = out["barrier"].astype(str)
    return out.dropna(subset=["day"])


def run_control(pool: pd.DataFrame, frozen: pd.DataFrame) -> dict:
    """Mandatory control for the frozen geometry (TRIALS T-20261205-05)."""
    adm_col = f"adm_{CONTROL_H}"
    if adm_col not in pool.columns:
        raise ValueError(f"pool missing {adm_col!r}")
    pool_sel = pool[pool[adm_col] == 1][[
        "contract_id", "day", "side",
        "y_control", "barrier_control", "t1_control",
    ]].copy()
    pool_sel["day"] = pd.to_datetime(pool_sel["day"]).dt.normalize()
    pool_sel["contract_id"] = pool_sel["contract_id"].astype(str)
    pool_sel["side"] = pool_sel["side"].astype(int)

    inner = pool_sel.merge(frozen, on=["contract_id", "day", "side"], how="inner")
    outer = pool_sel.merge(frozen, on=["contract_id", "day", "side"], how="left",
                           indicator=True)
    n_intersect = int(len(inner))
    y_mismatch = int((inner["y_control"].astype(int) != inner["y"].astype(int)).sum())
    bar_mismatch = int(
        (inner["barrier_control"].astype(str) != inner["barrier"].astype(str)).sum())
    base = float(inner["y_control"].mean()) if n_intersect else float("nan")
    n_pool_only = int((outer["_merge"] == "left_only").sum())
    # Superset guard (A2, VER-20261205-001): the pool must contain EXACTLY the
    # frozen H=30 row set, no extras -- otherwise the "population replaces frozen"
    # contract silently drifts while y/barrier still match.
    ok = (n_intersect == 25880 and y_mismatch == 0 and bar_mismatch == 0
          and n_pool_only == 0)
    return {
        "k_sl": CONTROL_K_SL, "k_tp": CONTROL_K_TP, "h": CONTROL_H,
        "n_intersect": n_intersect, "n_frozen_total": int(len(frozen)),
        "y_mismatch": y_mismatch, "barrier_mismatch": bar_mismatch,
        "base": base, "n_pool_only": n_pool_only, "control_ok": bool(ok),
        "expected": {"n_intersect": 25880, "y_mismatch": 0,
                     "barrier_mismatch": 0, "base": 0.372179},
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="build the continuous first-passage touch-grid pool")
    p.add_argument("--run-id", default=None)
    p.add_argument("--front", default=str(DEFAULT_FRONT))
    p.add_argument("--daily-dir", action="append", default=[])
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--frozen-long-dir", default=str(DEFAULT_FROZEN_LONG))
    p.add_argument("--frozen-short-dir", default=str(DEFAULT_FROZEN_SHORT))
    p.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED))
    p.add_argument("--reports-dir", default=str(DEFAULT_REPORTS))
    p.add_argument("--ksl", default="")
    p.add_argument("--ktp", default="")
    p.add_argument("--h", default="", dest="h_levels")
    p.add_argument("--hmax", default=HMAX_DEFAULT, type=int)
    p.add_argument("--no-cuda-check", action="store_true",
                   help="(accepted for symmetry; this pipeline is CPU-only I/O)")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = LabelsV2Config.from_yaml(args.config)
    run_id = args.run_id or make_run_id()
    created_utc = _run_timestamp(run_id)
    cost_model = CostModel(CostsConfig.from_yaml())
    processed_root = (Path(args.processed_dir) / run_id)
    processed_root.mkdir(parents=True, exist_ok=True)
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    front = pd.read_parquet(args.front)
    if not len(front):
        logger.error("front calendar empty: %s", args.front)
        return 2
    daily_dirs = [Path(p) for p in args.daily_dir] or DEFAULT_DAILY
    lake = load_daily_lake(daily_dirs)
    if not lake:
        logger.error("daily lake empty")
        return 2

    ksl = _parse_grid(args.ksl, KSL_LEVELS)
    ktp = _parse_grid(args.ktp, KTP_LEVELS)
    hlevels = tuple(int(x) for x in _parse_grid(args.h_levels, H_LEVELS))
    if (CONTROL_K_SL, CONTROL_K_TP, CONTROL_H) not in {
            (a, b, h) for a in ksl for b in ktp for h in hlevels}:
        logger.error("control combo (1.0,1.65,30) not in the grid; abort")
        return 2

    pool = build_pool(
        front, lake, cfg=cfg, ksl=ksl, ktp=ktp, hlevels=hlevels,
        hmax=args.hmax, cost_model=cost_model)

    # population facts (front calendar dedup * 2)
    fr = front.dropna(subset=["secid"])
    n_front_unique = int(fr.drop_duplicates(subset=["secid", "day"]).shape[0])
    population = n_front_unique * 2

    seg_counts = pool.groupby("segment", sort=False).size().to_dict()
    n_rows = int(len(pool))

    frozen = load_frozen_labels([Path(args.frozen_long_dir),
                                 Path(args.frozen_short_dir)])
    control = run_control(pool, frozen)

    # --- artifacts ----------------------------------------------------------
    pool_path = processed_root / "pool.parquet"
    pool.reset_index(drop=True).to_parquet(pool_path, index=False)
    sha = sha256_file(pool_path)

    config_hash = hashlib.sha256(
        json.dumps({"k_sl": list(ksl), "k_tp": list(ktp), "h": list(hlevels),
                    "hmax": args.hmax, "config": str(args.config),
                    "front": str(args.front)},
                   sort_keys=True).encode()).hexdigest()[:16]

    run = {
        "run_id": run_id, "created_utc": created_utc,
        "git_sha": repo_git_sha(),
        "config": cfg.model_dump(),
        "config_hash": config_hash,
        "grid": {"k_sl": list(ksl), "k_tp": list(ktp), "h": list(hlevels),
                 "n_combos": len(ksl) * len(ktp) * len(hlevels),
                 "hmax": args.hmax},
        "inputs": {
            "front": {"path": str(args.front), "rows": int(len(front)),
                      "n_front_unique": n_front_unique},
            "daily_dirs": [str(p) for p in daily_dirs],
            "frozen_labels": {"n_total": int(len(frozen))},
        },
        "pool": {
            "population": population,         # 57 538 (front dedup * 2, plan 2.1)
            "rows": n_rows,                   # computable rows actually stored
            "segment_counts": {str(k): int(v) for k, v in seg_counts.items()},
            "contracts": int(pool["contract_id"].nunique()),
            "assets": sorted(pool["asset"].dropna().unique().astype(str).tolist()),
            "sha256": sha,
        },
        "control": control,
    }
    (processed_root / "run.json").write_text(
        json.dumps(run, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8")

    # manifest: deterministic ingest_ts_utc (byte-identical rerun, A1)
    write_manifest(
        processed_root, source="touch_grid", dataset="touch_grid_v1",
        url="local", params={"run_id": run_id, "grid": run["grid"]},
        rows=n_rows, min_ts=pool["day"].min(), max_ts=pool["day"].max(),
        sha256=sha, schema_version="1.0", git_sha=run["git_sha"],
        overwrite=True, ingest_ts_utc=created_utc,
        control=control, config_hash=config_hash,
    )

    report = {
        "run_id": run_id, "created_utc": created_utc,
        "population": population, "pool_rows": n_rows,
        "segment_counts": run["pool"]["segment_counts"],
        "grid": run["grid"],
        "control": control,
    }
    (reports_dir / f"touch-grid-{run_id}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8")
    (reports_dir / f"touch-grid-{run_id}.md").write_text(
        _md_report(run_id, report), encoding="utf-8")

    logger.info("pool rows=%d population=%d sha256=%s", n_rows, population, sha)
    logger.info("control_ok=%s n_intersect=%d y_mismatch=%d base=%.6f",
                control["control_ok"], control["n_intersect"],
                control["y_mismatch"], control["base"])
    if not control["control_ok"]:
        logger.error("MANDATORY CONTROL FAILED -- engine is broken, cells must "
                     "not be published (PLAN-20261205 2.4).")
        return 3
    return 0


def _md_report(run_id: str, report: dict) -> str:
    c = report["control"]
    lines = [
        f"# touch-grid pool — {run_id}",
        f"- created_utc: `{report['created_utc']}`",
        f"- population (front dedup × 2): **{report['population']}**",
        f"- pool rows (computable): **{report['pool_rows']}**",
        f"- segment counts: `{report['segment_counts']}`",
        f"- grid: K_SL {len(report['grid']['k_sl'])} × K_TP "
        f"{len(report['grid']['k_tp'])} × H {len(report['grid']['h'])} "
        f"= **{report['grid']['n_combos']}**",
        "",
        "## Mandatory control (frozen geometry 1.0/1.65/30)",
        f"- intersection (contract_id, day, side): **{c['n_intersect']}** "
        f"(expected 25 880)",
        f"- recomputed y == frozen y: mismatch **{c['y_mismatch']}** "
        f"(expected 0)",
        f"- barrier match: mismatch **{c['barrier_mismatch']}** (expected 0)",
        f"- base (all control rows): **{c['base']:.5f}** (expected 0.37218)",
        f"- pool-only rows not in frozen: {c['n_pool_only']}",
        f"- **control_ok: {c['control_ok']}**",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())
