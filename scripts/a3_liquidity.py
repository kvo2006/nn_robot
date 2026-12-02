"""A3 PIT liquidity gate runner (PLAN-20261202 section 3 A3, section 8 P2).

Reads the frozen labels + the enriched v3 daily lake (A5), computes as-of-D-1
trailing liquidity stats, applies the three gates, and writes a label-aligned
``liquidity.parquet`` plus ``run.json``/``manifest.json``/report with the
per-year + per-segment ``drop_stats`` (and the +/-pp stability check).

    .\\scripts\\run.ps1 scripts\\a3_liquidity.py --run-id RUN-<id>
    .\\scripts\\run.ps1 scripts\\a3_liquidity.py --run-id smoke-p2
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

from nn_robot.data.labels_v2 import day_axis_split
from nn_robot.data.liquidity_v3 import (
    LIQUIDITY_V3_SCHEMA,
    LiquidityV3Config,
    amihud_threshold,
    contract_window_stats,
    liquidity_drop_stats,
    liquidity_pass_mask,
    liquidity_series,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIQUIDITY_V3_YAML = PROJECT_ROOT / "configs" / "liquidity_v3.yaml"

logger = logging.getLogger("a3_liquidity")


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


def _meta(cfg: LiquidityV3Config, run_id: str, yaml_path: Path) -> dict:
    return {
        "run_id": run_id,
        "feature_set": cfg.feature_set,
        "version": cfg.version,
        "block": cfg.block,
        "git_sha": _git_sha(),
        "config_sha256": _sha256(yaml_path),
        "code_sha256": {
            "scripts/a3_liquidity.py": _sha256(Path(__file__)),
            "src/nn_robot/data/liquidity_v3.py": _sha256(
                PROJECT_ROOT / "src" / "nn_robot" / "data" / "liquidity_v3.py"),
        },
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True,
                        help="artifact run id, e.g. RUN-<id> or smoke-<suffix>")
    parser.add_argument("--yaml", default=None, type=Path,
                        help="config yaml (default configs/liquidity_v3.yaml)")
    return parser.parse_args(argv)


def build_table(cfg: LiquidityV3Config) -> tuple[pd.DataFrame, dict[str, np.ndarray],
                                                  np.ndarray, np.ndarray]:
    """Load labels + v3 daily, compute stats/gates (deterministic row order)."""
    labels_dir = Path(cfg.labels_dir)
    if not labels_dir.is_dir():
        raise SystemExit(f"labels_dir not found: {labels_dir}")
    files = sorted(labels_dir.glob("*.parquet"), key=lambda p: p.stem)
    if not files:
        raise SystemExit(f"no label parquets in {labels_dir}")
    labels = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    labels["day"] = pd.to_datetime(labels["day"], errors="coerce").dt.normalize()

    fc_path = Path(cfg.front_calendar_path)
    fc = pd.read_parquet(fc_path)
    fdays = pd.to_datetime(fc["day"], errors="coerce").dt.normalize().dropna().unique()
    split = day_axis_split(fdays)
    trm, vam, tem = split.masks(
        labels["day"], purge_days=cfg.purge_days, embargo_days=cfg.embargo_days)
    segment = np.select([np.asarray(trm), np.asarray(vam), np.asarray(tem)],
                        ["train", "val", "test"], "excluded")
    year = pd.DatetimeIndex(labels["day"].to_numpy()).year.to_numpy()

    daily_dir = Path(cfg.daily_dir)
    stats_rows: list[pd.DataFrame] = []
    for secid in sorted(labels["contract_id"].unique()):
        gmask = (labels["contract_id"] == secid).to_numpy()
        gdays = labels.loc[gmask, "day"]
        daily_path = daily_dir / f"{secid}.parquet"
        if daily_path.is_file():
            stats = contract_window_stats(
                liquidity_series(pd.read_parquet(daily_path)),
                gdays, window=cfg.turnover_window)
        else:
            stats = np.full((int(gmask.sum()), 3), np.nan)
        tmp = pd.DataFrame(stats, columns=["med_turnover", "med_numtrades",
                                           "mean_amihud"])
        tmp["contract_id"] = secid
        tmp["day"] = gdays.to_numpy(dtype="datetime64[ns]")
        tmp["segment"] = segment[gmask]
        stats_rows.append(tmp)
    R = pd.concat(stats_rows, ignore_index=True)
    if len(R) != len(labels):
        raise SystemExit(f"stats rows {len(R)} != label population {len(labels)}")
    return R, segment, year, labels


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    yaml_path = Path(args.yaml) if args.yaml is not None else DEFAULT_LIQUIDITY_V3_YAML
    cfg = LiquidityV3Config.from_yaml(yaml_path)
    R, segment, year, labels = build_table(cfg)

    ref = segment == "train"
    ami_cut = amihud_threshold(R, ref, quantile=cfg.amihud_quantile)
    pass_mask = liquidity_pass_mask(
        R,
        min_median_turnover=cfg.min_median_turnover,
        min_median_numtrades=cfg.min_median_numtrades,
        amihud_cutoff=ami_cut,
    )
    drops = liquidity_drop_stats(
        R, segment=segment, year=year, pass_mask=pass_mask,
        tolerance_pp=cfg.stability_tolerance_pp,
    )

    table = pd.DataFrame({
        "contract_id": R["contract_id"],
        "day": R["day"],
        "segment": R["segment"],
        "med_turnover": R["med_turnover"],
        "med_numtrades": R["med_numtrades"],
        "mean_amihud": R["mean_amihud"],
        "liquidity_ok": pass_mask,
    }, columns=LIQUIDITY_V3_SCHEMA)
    table = table.sort_values(["contract_id", "day"], kind="stable").reset_index(drop=True)

    out_root = PROJECT_ROOT / cfg.out_root / cfg.version
    out_root.mkdir(parents=True, exist_ok=True)
    pq_path = out_root / "liquidity.parquet"
    table[LIQUIDITY_V3_SCHEMA].to_parquet(pq_path, index=False)
    pq_sha = _sha256(pq_path)
    # byte-determinism check: rewrite the same frame and compare bytes
    det_path = PROJECT_ROOT / ".tmp" / f"liquidity-{args.run_id}-rewrite.parquet"
    det_path.parent.mkdir(parents=True, exist_ok=True)
    table[LIQUIDITY_V3_SCHEMA].to_parquet(det_path, index=False)
    det_sha = _sha256(det_path)
    det_path.unlink(missing_ok=True)

    meta = _meta(cfg, args.run_id, yaml_path)
    totals = {
        "n_labels": int(len(table)),
        "n_kept": int(drops["kept"]),
        "n_dropped": int(drops["dropped"]),
        "kept_ratio": round(int(drops["kept"]) / len(table), 4),
        "year_spread_pp": drops["year_spread_pp"],
        "stability_ok": drops["stability_ok"],
    }
    gates = {
        "turnover_window": cfg.turnover_window,
        "min_median_turnover": cfg.min_median_turnover,
        "min_median_numtrades": cfg.min_median_numtrades,
        "amihud_quantile": cfg.amihud_quantile,
        "amihud_reference": cfg.amihud_reference,
        "amihud_cutoff_train": ami_cut,
        "stability_tolerance_pp": cfg.stability_tolerance_pp,
    }
    run_doc = {**meta, "labels_artifact": cfg.labels_dir,
               "schema": LIQUIDITY_V3_SCHEMA, "totals": totals,
               "gates": gates, "drop_stats": drops}
    (out_root / "run.json").write_text(
        json.dumps(run_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "manifest.json").write_text(
        json.dumps({
            **meta, "labels_artifact": cfg.labels_dir,
            "artifacts": {"liquidity.parquet": {"sha256": pq_sha,
                                                "rows": int(len(table))}},
            "totals": totals, "gates": gates, "drop_stats": drops,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path = PROJECT_ROOT / cfg.reports_root / (
        f"liquidity-{cfg.version.replace('/', '-')}-{args.run_id}.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps({**meta, "totals": totals, "gates": gates,
                    "drop_stats": drops, "liquidity_sha256": pq_sha},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- concise summary ------------------------------------------------------
    print("=" * 70)
    print(f"A3 liquidity gate  run_id={args.run_id}  version={cfg.version}")
    print(f"  labels      : {cfg.labels_dir} ({len(table)} rows)")
    print(f"  gates       : turnover>={cfg.min_median_turnover:.3g} "
          f"numtrades>={cfg.min_median_numtrades:.0f} "
          f"amihud<={ami_cut:.3e} (train q{cfg.amihud_quantile:.2f})")
    print(f"  kept/dropped: {totals['n_kept']}/{totals['n_dropped']} "
          f"(kept {totals['kept_ratio']:.4f})")
    for r in drops["by_year"]:
        print(f"    {r['year']}: keep {r['keep_ratio']:.4f} "
              f"({r['kept']}/{r['n']})")
    print(f"  year_spread : {drops['year_spread_pp']}pp "
          f"(tolerance +/-{cfg.stability_tolerance_pp}pp -> "
          f"{'OK' if drops['stability_ok'] else 'NOT-STABLE (finding, see report)'})")
    for seg in ("train", "val", "test"):
        d = drops["by_segment"][seg]
        print(f"    seg {seg}: keep {d['keep_ratio']} ({d['kept']}/{d['n']})")
    print(f"  liquidity.parquet sha256: {pq_sha} (deterministic: {det_sha == pq_sha})")
    print(f"  artifacts   : {out_root}")
    print(f"  report      : {report_path}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
