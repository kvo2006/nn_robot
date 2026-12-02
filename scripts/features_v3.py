"""Build F3/v1 feature blocks for frozen V2 labels (PLAN-20261202 section 8
T2/T-B2 and P3 B3/B4/B5).

Reads the frozen V2 inputs (read-only):
- labels  ``RUN-20261201-112000-b4cbe99/long`` (ADR-0015 frozen 1.5/3.0/H7);
- daily lake ``front_v2.load_daily_lake`` (merged v1+v2, later roots win);
- 1m candles ``<candles_root>/<secid>/1m.parquet`` (v1 + v2, later roots win);

and writes a block table + coverage report per ``--block``:

C (B1, carry/term structure, PLAN section 3 B1):
    data/processed/features_v3/C/v1/carry.parquet          (C_V3_SCHEMA rows)
    data/processed/features_v3/C/v1/{manifest,run}.json
    data/processed/features_v3/C/v1/coverage_by_family.{csv,json}
    reports/features-C-v1-<run_id>.json

M (B2, microstructure 1m, PLAN section 3 B2):
    data/processed/features_v3/M/v1/micro.parquet          (M_V3_SCHEMA rows)
    data/processed/features_v3/M/v1/{manifest,run}.json
    data/processed/features_v3/M/v1/coverage_by_family.{csv,json}
    reports/features-M-v1-<run_id>.json

X (B3, cross-section & regimes, PLAN section 3 B3; configs/xsection_v3.yaml):
    data/processed/features_v3/X/v1/x.parquet             (X_V3_SCHEMA rows)
    data/processed/features_v3/X/v1/{manifest,run}.json
    data/processed/features_v3/X/v1/coverage_by_family.{csv,json}
    reports/features-X-v1-<run_id>.json

R (B4, calendar, PLAN section 3 B4; configs/calendar_v3.yaml):
    data/processed/features_v3/R/v1/r.parquet             (R_V3_SCHEMA rows)
    data/processed/features_v3/R/v1/{manifest,run}.json
    data/processed/features_v3/R/v1/coverage_by_family.{csv,json}
    reports/features-R-v1-<run_id>.json

E (B5, distance to barrier, PLAN section 3 B5 + section 12 re-check;
   configs/target_distance_v3.yaml):
    data/processed/features_v3/E/v1/e.parquet             (E_V3_SCHEMA rows)
    data/processed/features_v3/E/v1/{manifest,run}.json
    data/processed/features_v3/E/v1/coverage_by_family.{csv,json}
    reports/features-E-v1-<run_id>.json

The pure core lives in ``src/nn_robot/data/features_v3.py``; the CLI only
loads data and reports coverage/determinism.

PIT: the M block uses only 1m bars with ``begin < 16:05 UTC`` of the decision
day D and only completed prior trading days for the moving averages
(``_rolling_prev_mean``, min_periods = w). X/R/E use only data ``<= D-1``:
X family/regime frames at the last completed day ``t < D``; R uses opaque
calendar facts (expiry, month/quarter ends, the frozen public CBR calendar);
E uses the Parkinson sigma of trailing days ``< D``, the M block's
``rv_1m_ma21`` (mean over days ``< D``) and the frozen label's atr_pct/k/h.

Macro (X_MACRO_COLUMNS) and CBR meeting dates have NO source in the project
(network ingest forbidden) -> all-NaN + ``x_macro_na`` / ``r_calendar_na``
flags (P1-ready). Every new row is a config change only (deterministic rerun).

Determinism: no RNG/network; same inputs -> byte-identical parquet (SHA256 in
the manifest/report; ``created_utc`` differs only in the JSONs). No row of the
label population is dropped: ``n_rows == len(labels)``.

Usage:
    .\\scripts\\run.ps1 scripts\\features_v3.py --run-id RUN-<id> --block C
    .\\scripts\\run.ps1 scripts\\features_v3.py --run-id RUN-<id> --block M
    .\\scripts\\run.ps1 scripts\\features_v3.py --run-id RUN-<id> --block X
    .\\scripts\\run.ps1 scripts\\features_v3.py --run-id RUN-<id> --block R
    .\\scripts\\run.ps1 scripts\\features_v3.py --run-id RUN-<id> --block E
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
import yaml

from nn_robot.backtest.costs import CostModel, CostsConfig
from nn_robot.data.features_v3 import (
    DEFAULT_CALENDAR_V3_YAML,
    DEFAULT_FEATURES_V3_YAML,
    DEFAULT_MICROSTRUCTURE_V3_YAML,
    DEFAULT_TARGET_DISTANCE_V3_YAML,
    DEFAULT_XSECTION_V3_YAML,
    C_V3_SCHEMA,
    E_V3_SCHEMA,
    M_V3_SCHEMA,
    MICRO_RAW_COLUMNS,
    R_V3_SCHEMA,
    X_FAMILY_FRAME_COLUMNS,
    X_V3_SCHEMA,
    CalendarV3Config,
    CarryV3Config,
    MicrostructureV3Config,
    TargetDistanceV3Config,
    XSectionV3Config,
    acceptance_stats,
    model_columns_from_acceptance,
    attach_carry_to_labels,
    attach_e_to_labels,
    attach_micro_to_labels,
    attach_r_to_labels,
    attach_x_to_labels,
    build_all_family_frames,
    build_rank_frame,
    coverage_report,
    day_regime_frame,
    e_coverage_report,
    family_x_frame,
    micro_coverage_report,
    per_day_micro_frame,
    r_coverage_report,
    trading_days_calendar,
    wide_family_frame,
    x_coverage_report,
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
        description="F3/v1 feature blocks C (carry) / M (microstructure) / "
                    "X (cross-section) / R (calendar) / E (distance-to-barrier) "
                    "for the frozen V2 labels."
    )
    parser.add_argument("--run-id", required=True,
                        help="artifact run id, e.g. RUN-<id> or smoke-<suffix>")
    parser.add_argument("--block", default="C", choices=["C", "M", "X", "R", "E"],
                        help="feature block to build: C / M / X / R / E")
    parser.add_argument("--out-root", default=None, type=Path)
    parser.add_argument("--features-yaml", default=None, type=Path,
                        help="config yaml; C uses features_v3.yaml, M uses "
                             "microstructure_v3.yaml, X xsection_v3.yaml, R "
                             "calendar_v3.yaml, E target_distance_v3.yaml "
                             "unless overridden")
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
                     extra_report: dict | None = None,
                     extra_run: dict | None = None) -> int:
    """Shared artifact writer for C/M blocks (schema, coverage, run/manifest)."""
    out_root.mkdir(parents=True, exist_ok=True)
    parquet_path = out_root / parquet_name
    table[schema].to_parquet(parquet_path, index=False)
    pq_sha = _sha256(parquet_path)

    _COV = {
        "c": coverage_report, "m": micro_coverage_report,
        "x": x_coverage_report, "r": r_coverage_report, "e": e_coverage_report,
    }
    cov = _COV[block_lower](table, family_of)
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
    if extra_run:
        run_doc.update(extra_run)
    if block_lower == "m":
        run_doc["candles_roots"] = list(getattr(cfg, "candles_roots", []))
    else:
        run_doc["daily_dirs"] = list(getattr(cfg, "daily_dirs", []))
    (out_root / "run.json").write_text(
        json.dumps(run_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest_doc = {
        **meta, "labels_artifact": getattr(cfg, "labels_dir", None),
        "artifacts": {
            parquet_name: {"sha256": pq_sha, "rows": int(len(table))},
            "coverage_by_family.csv": {"sha256": _sha256(cov_path),
                                       "rows": int(len(cov))},
        },
        "totals": totals, "coverage_by_family": cov_json,
    }
    if extra_run:
        manifest_doc.update(extra_run)
    (out_root / "manifest.json").write_text(
        json.dumps(manifest_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_json = {**meta, "totals": totals, "coverage_by_family": cov_json,
                   "schema": schema}
    report_json[f"{block_lower}_sha256"] = pq_sha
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


def _load_daily_lake(cfg_dirs: list[str], extra: list[Path] | None) -> dict:
    """Merged v1+v2 daily lake from the config + optional CLI overrides."""
    daily_dirs = list(cfg_dirs)
    if extra:
        for d in extra:
            if d not in daily_dirs:
                daily_dirs.append(str(d))
    return load_daily_lake([Path(d) for d in daily_dirs])


def _label_files(labels_dir: Path) -> list[Path]:
    files = sorted(labels_dir.glob("*.parquet"), key=lambda p: p.stem)
    if not files:
        raise SystemExit(f"no label parquets in {labels_dir}")
    return files


def _acceptance_package(table: pd.DataFrame, schema: list[str],
                        collinear_columns=(), future_note: str = "",
                        label: str = "") -> tuple[dict, dict]:
    """Plan-ticket P3 screen: per-column gate/reason + the model subset.

    Returns ``(run_extra, report_extra)`` keyed for ``_write_artifacts`` and the
    per-block report. Raw columns are NEVER removed -- only the model subset is
    recorded (``model_columns``); ``acceptance_pass`` reflects the full raw set,
    ``model_ready`` the subset (honest bookkeeping).
    """
    acc = acceptance_stats(table, schema, collinear_columns=collinear_columns)
    model_cols = model_columns_from_acceptance(acc)
    fails = acc[acc["gate"] == "fail"]
    gate_summary = {
        "total": int(len(acc)),
        "pass": int((acc["gate"] == "pass").sum()),
        "fail": int((acc["gate"] == "fail").sum()),
        "by_reason": {r: int((fails["reason"] == r).sum())
                      for r in ("time_trend", "constant", "no_data")},
    }
    acceptance_doc = {
        "label": label,
        "acceptance_pass": bool((acc["gate"] == "pass").all()),
        "model_ready": bool(len(model_cols) > 0),
        "n_model": int(len(model_cols)),
        "model_columns": list(model_cols),
        "gate_summary": gate_summary,
        "columns": acc.to_dict("records"),
    }
    run_extra = {"acceptance": acceptance_doc, "future": future_note}
    report_extra = {
        "acceptance_stats": acc.to_dict("records"),
        "model_columns": list(model_cols),
        "acceptance_pass": bool((acc["gate"] == "pass").all()),
        "model_ready": bool(len(model_cols) > 0),
        "gate_summary": gate_summary,
        "future": future_note,
    }
    return run_extra, report_extra


def _build_x(args: argparse.Namespace) -> int:
    cfg_path = args.features_yaml or DEFAULT_XSECTION_V3_YAML
    cfg = XSectionV3Config.from_yaml(cfg_path)
    object.__setattr__(cfg, "_yaml_path", cfg_path)
    labels_dir = Path(cfg.labels_dir)
    if not labels_dir.is_dir():
        raise SystemExit(f"labels_dir not found: {labels_dir}")

    univ = UniverseV2Config.from_yaml(UNIVERSE_V2_YAML)
    lake = _load_daily_lake(list(cfg.daily_dirs), args.daily_dir)
    # carry frames are rebuilt with the canonical C knobs so F_front /
    # roll_yield_ann are byte-identical to the C block's intermediate frames.
    carry_cfg = CarryV3Config.from_yaml()
    frames = build_all_family_frames(lake, univ, carry_cfg)
    wide1, wide21, wide_roll, wide_vol = wide_family_frame(frames, cfg)
    mkt1 = wide1.mean(axis=1, skipna=True) if len(wide1) else pd.Series(dtype=float)
    regime = day_regime_frame(wide1, wide21, wide_roll, cfg)
    fam_frames: dict[str, pd.DataFrame] = {}
    for asset, ff in frames.items():
        if ff is None or len(ff) == 0:
            continue
        fam_frames[asset] = family_x_frame(ff, asset, mkt1, wide21, cfg)
    logger.info("X block: %d families; regime %d rows; wide21 %s x %s",
                len(frames), len(regime),
                wide21.shape[0] if len(wide21) else 0,
                wide21.shape[1] if len(wide21) else 0)

    parts: list[pd.DataFrame] = []
    family_of: dict[str, str] = {}
    n_labels = 0
    for f in _label_files(labels_dir):
        secid = f.stem
        asset = family_of_secid(secid, univ)
        if asset is None:
            raise SystemExit(f"{secid}: cannot map to a V2 family (family_of_secid=None)")
        family_of[secid] = asset
        labels_c = pd.read_parquet(f)
        n_labels += int(len(labels_c))
        fam_frame = fam_frames.get(asset, pd.DataFrame(columns=X_FAMILY_FRAME_COLUMNS))
        parts.append(attach_x_to_labels(labels_c, asset, fam_frame, regime, cfg))
    table = pd.concat(parts, ignore_index=True)
    table = table.sort_values(["contract_id", "day"], kind="stable").reset_index(drop=True)
    if len(table) != n_labels:
        raise SystemExit(
            f"X-block rows {len(table)} != label population {n_labels} -- misalignment")
    if not table["day"].notna().all():
        raise SystemExit("X-block contains NaT days")
    if set(table.columns) != set(X_V3_SCHEMA):
        raise SystemExit("X-block schema mismatch vs X_V3_SCHEMA")

    out_root = Path(args.out_root or cfg.out_root) / cfg.version
    report_path = PROJECT_ROOT / cfg.reports_root / (
        f"features-{cfg.version.replace('/', '-')}-{args.run_id}.json")
    run_extra, extra_report = _acceptance_package(
        table, X_V3_SCHEMA,
        future_note=("PIT trailing-21d z-score variants of the time-trend regime "
                     "columns (dispersion16, eig1_21, eig2_21, fx_carry_spread) "
                     "are candidates for D1/D3 feature-engineering; decide then."),
        label=cfg.version)
    extra_report["macro_na_share"] = (
        float(table["x_macro_na"].mean()) if len(table) else 1.0)
    return _write_artifacts(out_root, "x", table, X_V3_SCHEMA, "x.parquet",
                            family_of, args.run_id, cfg, report_path,
                            extra_report=extra_report, extra_run=run_extra)


def _build_r(args: argparse.Namespace) -> int:
    cfg_path = args.features_yaml or DEFAULT_CALENDAR_V3_YAML
    cfg = CalendarV3Config.from_yaml(cfg_path)
    object.__setattr__(cfg, "_yaml_path", cfg_path)
    labels_dir = Path(cfg.labels_dir)
    if not labels_dir.is_dir():
        raise SystemExit(f"labels_dir not found: {labels_dir}")

    univ = _load_univ()
    lake = _load_daily_lake(list(cfg.daily_dirs), args.daily_dir)
    cal = trading_days_calendar(lake)
    logger.info("R block: %d contracts in lake, %d trading days",
                len(lake), len(cal))

    parts: list[pd.DataFrame] = []
    family_of: dict[str, str] = {}
    n_labels = 0
    for f in _label_files(labels_dir):
        secid = f.stem
        asset = family_of_secid(secid, univ)
        if asset is None:
            raise SystemExit(f"{secid}: cannot map to a V2 family (family_of_secid=None)")
        family_of[secid] = asset
        labels_c = pd.read_parquet(f)
        n_labels += int(len(labels_c))
        parts.append(attach_r_to_labels(labels_c, lake, cal, family_of, cfg))
    table = pd.concat(parts, ignore_index=True)
    table = table.sort_values(["contract_id", "day"], kind="stable").reset_index(drop=True)
    if len(table) != n_labels:
        raise SystemExit(
            f"R-block rows {len(table)} != label population {n_labels} -- misalignment")
    if not table["day"].notna().all():
        raise SystemExit("R-block contains NaT days")
    if set(table.columns) != set(R_V3_SCHEMA):
        raise SystemExit("R-block schema mismatch vs R_V3_SCHEMA")

    out_root = Path(args.out_root or cfg.out_root) / cfg.version
    report_path = PROJECT_ROOT / cfg.reports_root / (
        f"features-{cfg.version.replace('/', '-')}-{args.run_id}.json")
    run_extra, extra_report = _acceptance_package(
        table, R_V3_SCHEMA,
        future_note=("No time-trend features in R; r_is_roll_week is structurally "
                     "constant on the front label population (roll ~5 trading days "
                     "before expiry) and r_cbr_meeting* are P1 (empty config) -- "
                     "keep raw for ablation, exclude from model_columns."),
        label=cfg.version)
    extra_report["calendar_na_share"] = (
        float(table["r_calendar_na"].mean()) if len(table) else 1.0)
    return _write_artifacts(out_root, "r", table, R_V3_SCHEMA, "r.parquet",
                            family_of, args.run_id, cfg, report_path,
                            extra_report=extra_report, extra_run=run_extra)


def _load_univ() -> "UniverseV2Config":
    return UniverseV2Config.from_yaml(UNIVERSE_V2_YAML)


def _build_e(args: argparse.Namespace) -> int:
    cfg_path = args.features_yaml or DEFAULT_TARGET_DISTANCE_V3_YAML
    cfg = TargetDistanceV3Config.from_yaml(cfg_path)
    object.__setattr__(cfg, "_yaml_path", cfg_path)
    labels_dir = Path(cfg.labels_dir)
    if not labels_dir.is_dir():
        raise SystemExit(f"labels_dir not found: {labels_dir}")
    micro_path = PROJECT_ROOT / cfg.micro_parquet
    if not micro_path.is_file():
        raise SystemExit(f"micro.parquet (M block) not found: {micro_path}")
    fam_path = PROJECT_ROOT / cfg.families_config
    if not fam_path.is_file():
        raise SystemExit(f"families config not found: {fam_path}")

    lake = _load_daily_lake(list(cfg.daily_dirs), args.daily_dir)
    micro = pd.read_parquet(micro_path, columns=["contract_id", "day", "rv_1m_ma21"])
    micro_rv_ma: dict[tuple[str, pd.Timestamp], float] = {}
    for cid, day, rv in zip(micro["contract_id"], micro["day"], micro["rv_1m_ma21"]):
        if pd.notna(rv):
            micro_rv_ma[(str(cid), pd.Timestamp(day).normalize())] = float(rv)

    raw = yaml.safe_load(fam_path.read_text(encoding="utf-8"))
    family_params: dict[str, tuple[float, float, float]] = {}
    for k, v in (raw.get("families") or {}).items():
        family_params[str(k)] = (
            float(v["mpp"]), float(v["fee"]),
            float(v.get("go_ratio", float("nan"))))
    cost_model = CostModel(CostsConfig.from_yaml())

    univ = _load_univ()
    parts: list[pd.DataFrame] = []
    family_of: dict[str, str] = {}
    n_labels = 0
    for f in _label_files(labels_dir):
        secid = f.stem
        asset = family_of_secid(secid, univ)
        if asset is None:
            raise SystemExit(f"{secid}: cannot map to a V2 family (family_of_secid=None)")
        family_of[secid] = asset
        labels_c = pd.read_parquet(f)
        n_labels += int(len(labels_c))
        parts.append(attach_e_to_labels(labels_c, lake, micro_rv_ma, family_params,
                                        family_of, cost_model, cfg))
    table = pd.concat(parts, ignore_index=True)
    table = table.sort_values(["contract_id", "day"], kind="stable").reset_index(drop=True)
    if len(table) != n_labels:
        raise SystemExit(
            f"E-block rows {len(table)} != label population {n_labels} -- misalignment")
    if not table["day"].notna().all():
        raise SystemExit("E-block contains NaT days")
    if set(table.columns) != set(E_V3_SCHEMA):
        raise SystemExit("E-block schema mismatch vs E_V3_SCHEMA")

    run_extra, extra_report = _acceptance_package(
        table, E_V3_SCHEMA,
        collinear_columns=("e_c_R", "e_edge_room_R", "e_cost_share"),
        future_note=("PIT trailing-21d z-score variants of e_tp_over_exp_rv / "
                     "e_sl_over_exp_rv (1m-RV ratio) are candidates for D1/D3 "
                     "feature-engineering; e_c_R/e_edge_room_R/e_cost_share are "
                     "cost constraints (c_R gates cost_ok), NOT signal features -- "
                     "kept raw for ablation (plan section 6 E4), excluded from "
                     "model_columns."),
        label=cfg.version)
    out_root = Path(args.out_root or cfg.out_root) / cfg.version
    report_path = PROJECT_ROOT / cfg.reports_root / (
        f"features-{cfg.version.replace('/', '-')}-{args.run_id}.json")
    return _write_artifacts(out_root, "e", table, E_V3_SCHEMA, "e.parquet",
                            family_of, args.run_id, cfg, report_path,
                            extra_report=extra_report, extra_run=run_extra)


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
    if block == "X":
        return _build_x(args)
    if block == "R":
        return _build_r(args)
    if block == "E":
        return _build_e(args)
    raise SystemExit(f"--block {block!r}: must be C, M, X, R or E")


if __name__ == "__main__":
    sys.exit(main())
