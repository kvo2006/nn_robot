"""Build the F2/v1 point-in-time feature dataset for the E1 GBDT baseline.

Reads the frozen V2 inputs (features-v2.md §6):
- labels  ``RUN-20261201-112000-b4cbe99/long`` (ADR-0015 frozen 1.5/3.0/H7);
- daily lake ``load_daily_lake`` (merged v1+v2, later roots win);
- front calendar ``RUN-20261201-062645-b199927/front_calendar.parquet``;
- ``contract_families.yaml`` (mpp/fee) + ``universe_v2.yaml`` (cluster/prefix);

and writes:

    data/processed/features_v2/<F2>/<v1>/<SECID>.parquet    (dataset schema)
    data/processed/features_v2/<F2>/<v1>/manifest.json
    data/processed/features_v2/<F2>/<v1>/run.json
    reports/features-F2-v1.json

The pure core lives in ``src/nn_robot/data/{features_v2,dataset_v2}.py``:
per-contract PIT features -> :func:`assemble_dataset` (segment via the frozen
DaySplit masks purge=7/embargo=5 + au/cls_w on train, split assert vs the
labels run.json) -> :func:`apply_liquidity_gate` (min_daily_days, PIT).

Determinism: no RNG/network; same inputs -> byte-identical parquets (SHA256 in
the report); only ``created_utc`` differs in the JSONs.

Usage:
    .\\scripts\\run.ps1 scripts\\features_v2.py --run-id smoke-<suffix>
    .\\scripts\\run.ps1 scripts\\features_v2.py --run-id RUN-... --verbose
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
import yaml

from nn_robot.data.dataset_v2 import (
    apply_liquidity_gate,
    assemble_dataset,
    dataset_schema_v2,
    segment_stats,
)
from nn_robot.data.features_v2 import (
    DEFAULT_FEATURES_V2_YAML,
    FeatureV2Config,
    as_of_trailing_coverage_ok,
    build_cross_asset_series,
    build_features_for_contract,
    feature_names,
)
from nn_robot.data.front_v2 import (
    UniverseV2Config,
    family_of_secid,
    load_daily_lake,
)
from nn_robot.data.labels_v2 import day_axis_split

logger = logging.getLogger("features_v2")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UNIVERSE_V2_YAML = PROJECT_ROOT / "configs" / "universe_v2.yaml"
CONTRACT_FAMILIES_YAML = PROJECT_ROOT / "configs" / "contract_families.yaml"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="F2/v1 PIT feature dataset from the frozen V2 inputs."
    )
    parser.add_argument("--run-id", required=True, help="artifact run id, e.g. smoke-<suffix>")
    parser.add_argument("--features-yaml", default=None, type=Path)
    parser.add_argument("--out-root", default=None, type=Path)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str | None:
    import subprocess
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


def _load_label_split(labels_dir: Path) -> dict | None:
    """The frozen labels ``run.json['split']`` (rows/y per segment)."""
    run_path = labels_dir / "run.json"
    if not run_path.exists():
        return None
    raw = json.loads(run_path.read_text(encoding="utf-8"))
    split = raw.get("split") if isinstance(raw, dict) and "split" in raw else raw
    needed = ("rows_train", "rows_val", "rows_test", "y_train", "y_val", "y_test")
    if not isinstance(split, dict) or any(k not in split for k in needed):
        logger.warning("labels run.json split missing keys; skipping split assert")
        return None
    out = {k: int(split[k]) for k in needed}
    out["n_days_total"] = int(split.get("n_days_total", 0))
    out["n_days_train"] = int(split.get("n_days_train", 0))
    out["n_days_val"] = int(split.get("n_days_val", 0))
    out["n_days_test"] = int(split.get("n_days_test", 0))
    out["boundary_train_val"] = str(split.get("boundary_train_val", ""))
    out["boundary_val_test"] = str(split.get("boundary_val_test", ""))
    return out


def _load_family_meta() -> dict[str, dict]:
    """contract_families.yaml families -> {asset: {mpp, fee}}."""
    raw = yaml.safe_load(CONTRACT_FAMILIES_YAML.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "families" not in raw:
        raise ValueError(f"{CONTRACT_FAMILIES_YAML}: expected 'families' key")
    out: dict[str, dict] = {}
    for asset, entry in raw["families"].items():
        out[str(asset)] = {"mpp": float(entry["mpp"]), "fee": float(entry["fee"])}
    return out


def _load_intraday(secid: str, roots) -> pd.DataFrame:
    """The contract's canonical 1m bars ``<root>/<secid>/1m.parquet``.

    Later roots win (like ``load_daily_lake``): the config lists the v1 lake
    before the canonical *v2* 1m-лейк, so the **last** root holding the file is
    authoritative (the v2 file is the QA-passed canonical source). A contract
    with label rows and no 1m file in ANY root is a hard error (SystemExit).
    """
    found: Path | None = None
    for root in roots:
        p = Path(root) / str(secid) / "1m.parquet"
        if p.is_file():
            found = p  # later (higher-priority) root shadows earlier ones
    if found is None:
        raise SystemExit(f"{secid}: no <secid>/1m.parquet in candles_roots "
                         f"({[str(Path(r)) for r in roots]})")
    df = pd.read_parquet(found, columns=["begin", "open", "high", "low",
                                         "close", "volume"])
    logger.info("%-8s intraday bars: %s (%d rows)", secid, found, len(df))
    return df


def _make_front_close(front_cal: pd.DataFrame, lake: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Wide per-asset front-close series (index=front day, cols=assets).

    Row ``(day, asset)`` = daily CLOSE of the front contract that day; NaN when
    the front contract has no completed bar (kept as a G3 gap, ffill-limited in
    the pure builder). Fully vectorized via a long merge.
    """
    rows: list[pd.DataFrame] = []
    for sid, df in lake.items():
        if len(df) == 0 or "CLOSE" not in df.columns:
            continue
        part = df[["TRADEDATE", "CLOSE"]].copy()
        part["secid"] = str(sid)
        part["day"] = pd.to_datetime(part["TRADEDATE"], errors="coerce").dt.normalize()
        rows.append(part[["secid", "day", "CLOSE"]].rename(columns={"CLOSE": "close"}))
    clos = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        {"secid": [], "day": [], "close": []})
    m = front_cal[["day", "asset", "secid"]].merge(
        clos, on=["secid", "day"], how="left")
    wide = m.pivot_table(index="day", columns="asset", values="close", aggfunc="first")
    wide = wide.reindex(sorted(wide.columns), axis=1).sort_index()
    wide.index = pd.DatetimeIndex(pd.to_datetime(wide.index)).normalize()
    return wide


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = FeatureV2Config.from_yaml(args.features_yaml)
    cfg.check_intraday_flag()

    labels_dir = Path(cfg.labels_dir)
    if not labels_dir.is_dir():
        raise SystemExit(f"labels_dir not found: {labels_dir}")
    front_cal_path = Path(cfg.front_calendar)
    if not front_cal_path.exists():
        raise SystemExit(f"front_calendar not found: {front_cal_path}")

    # ---- G4 1m-coverage gate --------------------------------------------------
    # ``legacy`` reads the frozen qa/coverage.parquet full-year (secid, year)
    # coverage (byte-identical F2/v1b). ``as_of_trailing`` is PIT (per decision
    # day D over the contract's own completed front days D-W..D-1 with bars
    # begin < decision_utc_time): no coverage.parquet read, no lookahead.
    coverage: dict[tuple[str, int], float] = {}
    if cfg.include_intraday and cfg.coverage_mode == "legacy":
        cov_path = Path(cfg.coverage_path)
        if not cov_path.exists():
            raise SystemExit(f"coverage_path not found: {cov_path} (required for G4 legacy)")
        for row in pd.read_parquet(cov_path).itertuples():
            coverage[(str(row.secid), int(row.year))] = float(row.coverage)
        logger.info("1m coverage pairs: %d (coverage_min=%.2f, mode=legacy)",
                    len(coverage), float(cfg.coverage_min))
    elif cfg.include_intraday and cfg.coverage_mode == "as_of_trailing":
        logger.info("coverage gate: mode=as_of_trailing window=%d cutoff=%s",
                    int(cfg.coverage_trailing_days), cfg.decision_utc_time)

    # ---- inputs -------------------------------------------------------------
    expected_split = _load_label_split(labels_dir)
    front_cal = pd.read_parquet(front_cal_path)
    front_cal["day"] = pd.to_datetime(front_cal["day"], errors="coerce").dt.normalize()
    if expected_split and expected_split.get("n_days_total"):
        n_days = int(front_cal["day"].nunique())
        if n_days != expected_split["n_days_total"]:
            raise SystemExit(
                f"front calendar days {n_days} != labels run n_days_total "
                f"{expected_split['n_days_total']}"
            )
    lake = load_daily_lake([Path(d) for d in cfg.daily_dirs])
    logger.info("daily lake: %d contracts", len(lake))

    univ = UniverseV2Config.from_yaml(UNIVERSE_V2_YAML)
    fam_by_asset = {fam.asset: fam for fam in univ.families}
    fam_mpf = _load_family_meta()
    missing_fam = set(fam_by_asset) - set(fam_mpf)
    if missing_fam:
        raise SystemExit(f"families missing mpp/fee: {sorted(missing_fam)}")

    # ---- G3 per-asset (built once; reused by every contract of the family) ----
    wide = _make_front_close(front_cal, lake)
    g3_by_asset: dict[str, pd.DataFrame] = {}
    for asset in wide.columns:
        g3_by_asset[str(asset)] = build_cross_asset_series(wide, str(asset), cfg)
    logger.info("G3 cross series: %d assets x %d front days",
                len(g3_by_asset), len(wide))

    # ---- DaySplit (frozen boundaries) ----------------------------------------
    trade_days = np.sort(np.unique(front_cal["day"].to_numpy(dtype="datetime64[ns]")))
    split = day_axis_split(
        trade_days,
        train_fraction=float(cfg.split_fractions[0]),
        validation_fraction=float(cfg.split_fractions[1]),
        test_fraction=float(cfg.split_fractions[2]),
    )
    if expected_split:
        for attr, key in (("boundary_train_val", "boundary_train_val"),
                          ("boundary_val_test", "boundary_val_test")):
            got = pd.Timestamp(getattr(split, attr)).strftime("%Y-%m-%d")
            if expected_split.get(key) and got != expected_split[key]:
                raise SystemExit(
                    f"DaySplit boundary {key} {got} != labels run.json "
                    f"{expected_split[key]}"
                )
        for attr, key in (("n_train", "n_days_train"), ("n_val", "n_days_val"),
                          ("n_test", "n_days_test")):
            if key in expected_split and int(getattr(split, attr)) != int(expected_split[key]):
                raise SystemExit(
                    f"DaySplit {attr} {int(getattr(split, attr))} != labels run.json "
                    f"{key} {expected_split[key]}"
                )
        logger.info("DaySplit: %d/%d/%d days, train->val %s, val->test %s",
                    split.n_train, split.n_val, split.n_test,
                    split.boundary_train_val.date(), split.boundary_val_test.date())

    # ---- per-contract features (labels & features in the same sorted order) --
    # sort by stem (case-sensitive) so this matches assemble_dataset's
    # ``sorted(features_by_contract)`` (Path sorting is casefolded on Windows
    # and would put Si* before SR* -> 1:1 alignment would break).
    label_files = sorted(labels_dir.glob("*.parquet"), key=lambda p: p.stem)
    if not label_files:
        raise SystemExit(f"no label parquets in {labels_dir}")
    # contract's own front days (as-of coverage window denominator; PIT)
    _fc = front_cal.dropna(subset=["secid"])
    front_days_by_secid: dict[str, np.ndarray] = {}
    for _sid, _g in _fc.groupby("secid"):
        front_days_by_secid[str(_sid)] = np.sort(
            pd.to_datetime(_g["day"], errors="coerce").dt.normalize()
            .to_numpy(dtype="datetime64[ns]"))
    feature_dfs: dict[str, pd.DataFrame] = {}
    labels_list: list[pd.DataFrame] = []
    entries: list[dict] = []
    for f in label_files:
        secid = f.stem
        asset = family_of_secid(secid, univ)
        if asset is None:
            raise SystemExit(f"{secid}: cannot map to a V2 family (family_of_secid=None)")
        fam = fam_by_asset[asset]
        meta = fam_mpf[asset]
        family = {
            "asset": asset,
            "cluster": fam.cluster,
            "mpp": meta["mpp"],
            "fee": meta["fee"],
        }
        daily = lake.get(secid)
        if daily is None:
            raise SystemExit(f"{secid}: daily lake missing")
        front_slice = (front_cal[front_cal["asset"] == asset]
                       [["day", "days_to_expiry", "is_roll_window", "front_switch"]]
                       .set_index("day").sort_index())
        labels_c = pd.read_parquet(f)
        cross = {"g3": g3_by_asset[asset], "asset": asset}
        intraday_df = None
        coverage_ok = None
        if cfg.include_intraday:
            intraday_df = _load_intraday(secid, cfg.candles_roots)
            if cfg.coverage_mode == "legacy":
                years = pd.DatetimeIndex(pd.to_datetime(labels_c["day"], errors="coerce")
                                         ).year.to_numpy()
                coverage_ok = np.asarray(
                    [coverage.get((secid, int(y)), 0.0) >= float(cfg.coverage_min)
                     for y in years], dtype=bool)
            else:
                fd = front_days_by_secid.get(secid)
                if fd is None or len(fd) == 0:
                    raise SystemExit(
                        f"{secid}: no front days in the front calendar "
                        f"(as_of_trailing gate needs the contract's front days)")
                coverage_ok = as_of_trailing_coverage_ok(
                    labels_c["day"], fd, intraday_df,
                    window=int(cfg.coverage_trailing_days),
                    coverage_min=float(cfg.coverage_min),
                    decision_utc_time=cfg.decision_utc_time)
        feats = build_features_for_contract(
            daily, labels_c, front_slice, family, cross, cfg=cfg,
            intraday=intraday_df, coverage_ok=coverage_ok)
        feature_dfs[secid] = feats
        labels_list.append(labels_c)
        entries.append({"secid": secid, "asset": asset,
                        "n_input": int(len(feats)), "n_kept": 0, "n_dropped": 0,
                        "sha256": None})
        logger.info("%-8s (%-4s) features built: %d rows", secid, asset, len(feats))

    labels_full = pd.concat(labels_list, ignore_index=True)
    logger.info("population: %d rows across %d contracts",
                len(labels_full), len(feature_dfs))

    # ---- assemble + gate ------------------------------------------------------
    assembled = assemble_dataset(feature_dfs, labels_full, split,
                                 config=cfg, expected_split=expected_split)
    kept, drop_stats = apply_liquidity_gate(assembled, cfg.min_daily_days)
    logger.info(
        "gate: input=%d kept=%d dropped=%d (fraction=%.4f) by_reason=%s",
        drop_stats["n_input"], drop_stats["n_kept"], drop_stats["n_dropped"],
        drop_stats["drop_fraction"], drop_stats["by_reason"],
    )

    # ---- write per-contract parquets -----------------------------------------
    out_schema = dataset_schema_v2(config=cfg, columns=kept.columns)
    # out_root = <features-root>/F2/v1  (cfg.out_root already names the root;
    # cfg.version already carries the "F2/v1" path segment -> do NOT append
    # cfg.feature_set again or the path duplicates to .../F2/F2/v1).
    out_root = Path(args.out_root or cfg.out_root) / cfg.version
    out_root.mkdir(parents=True, exist_ok=True)
    kept_by_secid = {s: g for s, g in kept.groupby("contract_id", sort=False)}
    parquet_sha: dict[str, str] = {}
    n_written = 0
    for entry in entries:
        secid = entry["secid"]
        df = kept_by_secid.get(secid)
        if df is None or len(df) == 0:
            entry["n_dropped"] = entry["n_input"]
            continue
        df = df.sort_values("day").reset_index(drop=True)
        entry["n_dropped"] = entry["n_input"] - int(len(df))
        entry["n_kept"] = int(len(df))
        out_path = out_root / f"{secid}.parquet"
        df[out_schema].to_parquet(out_path, index=False)
        entry["sha256"] = _sha256(out_path)
        parquet_sha[str(secid)] = entry["sha256"]
        n_written += 1
    logger.info("written %d contract parquets to %s", n_written, out_root)

    # ---- run.json + manifest + report ------------------------------------------
    pre_gate = segment_stats(assembled)
    post_gate = segment_stats(kept)
    config_sha = _sha256(args.features_yaml or DEFAULT_FEATURES_V2_YAML)
    git_sha = _git_sha()
    code_hashes = {
        "scripts/features_v2.py": _sha256(Path(__file__).resolve()),
        "src/nn_robot/data/features_v2.py": _sha256(
            PROJECT_ROOT / "src" / "nn_robot" / "data" / "features_v2.py"),
        "src/nn_robot/data/dataset_v2.py": _sha256(
            PROJECT_ROOT / "src" / "nn_robot" / "data" / "dataset_v2.py"),
    }
    meta = {
        "run_id": args.run_id,
        "feature_set": cfg.feature_set,
        "version": cfg.version,
        "include_intraday": bool(cfg.include_intraday),
        "labels_artifact": cfg.labels_dir,
        "front_artifact": cfg.front_calendar,
        "daily_dirs": list(cfg.daily_dirs),
        "min_intraday_minutes": int(cfg.min_intraday_minutes),
        "coverage_min": float(cfg.coverage_min),
        "coverage_mode": str(cfg.coverage_mode),
        "coverage_trailing_days": int(cfg.coverage_trailing_days),
        "candles_roots": list(cfg.candles_roots),
        "git_sha": git_sha,
        "config_sha256": config_sha,
        "code_sha256": code_hashes,
        "seed": None,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    run_doc = {
        **meta,
        "split": expected_split,
        "totals": {
            "n_contracts_input": len(entries),
            "n_rows_input": drop_stats["n_input"],
            "n_contracts_written": n_written,
            "n_rows_kept": drop_stats["n_kept"],
            "n_rows_dropped": drop_stats["n_dropped"],
            "drop_fraction": drop_stats["drop_fraction"],
        },
        "drop_stats": drop_stats,
        "segment_stats": {"pre_gate": pre_gate, "post_gate": post_gate},
        "schema": out_schema,
        "feature_list": feature_names(cfg),
        "n_features": len(feature_names(cfg)),
    }
    (out_root / "run.json").write_text(
        json.dumps(run_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "manifest.json").write_text(
        json.dumps({**meta, "per_contract": entries, "parquet_sha256": parquet_sha,
                    "split_assert": "PASS" if expected_split else "SKIPPED",
                    "totals": run_doc["totals"]},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    # report name is version-derived: "F2/v1" -> features-F2-v1.json (unchanged),
    # "F2/v1b" -> features-F2-v1b.json (does not overwrite the v1 report).
    report_path = PROJECT_ROOT / cfg.reports_root / (
        f"features-{cfg.version.replace('/', '-')}.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps({
            "run_id": args.run_id,
            "labels": cfg.labels_dir,
            "n_contracts_input": len(entries),
            "n_rows_input": drop_stats["n_input"],
            "n_rows_kept": drop_stats["n_kept"],
            "n_contracts_written": n_written,
            "drop_stats": drop_stats,
            "segment_counts": post_gate,
            "labels_split": expected_split,
            "split_boundaries": {
                "boundary_train_val": str(split.boundary_train_val.date()),
                "boundary_val_test": str(split.boundary_val_test.date()),
                "n_days": (split.n_train, split.n_val, split.n_test),
            },
            "determinism": {
                "config_sha256": config_sha,
                "git_sha": git_sha,
                "n_parquet_sha": len(parquet_sha),
                "parquet_sha256": parquet_sha,
            },
            "schema": out_schema,
            "n_features": len(feature_names(cfg)),
            "created_utc": meta["created_utc"],
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- concise summary -------------------------------------------------------
    labels_split = expected_split or {}
    print("=" * 70)
    print(f"F2/v1 feature dataset  run_id={args.run_id}  version={cfg.version}")
    print(f"  labels      : {cfg.labels_dir}")
    print(f"  front       : {cfg.front_calendar}")
    print(f"  daily lake  : {len(lake)} contracts; G3 {len(g3_by_asset)} assets x {len(wide)} days")
    print(f"  split days  : train {split.n_train} / val {split.n_val} / test {split.n_test}"
          f"  (train->val {split.boundary_train_val.date()}, val->test {split.boundary_val_test.date()})")
    if expected_split:
        print(f"  labels split: train {labels_split['rows_train']} / val {labels_split['rows_val']}"
              f" / test {labels_split['rows_test']} rows; y {labels_split['y_train']}"
              f"/{labels_split['y_val']}/{labels_split['y_test']} -- ASSERT PASS on assembly")
    print(f"  population  : {drop_stats['n_input']} rows, {len(entries)} contracts")
    print(f"  gate        : kept {drop_stats['n_kept']} dropped {drop_stats['n_dropped']}"
          f" ({drop_stats['drop_fraction']:.4%}); reasons {drop_stats['by_reason']}")
    for seg in ("train", "val", "test"):
        if seg in post_gate:
            print(f"    {seg:5s}: n={post_gate[seg]['n']:6d} n_pos={post_gate[seg]['n_pos']}")
    print(f"  parquets    : {n_written} written under {out_root}")
    print(f"  run.json    : {out_root / 'run.json'}")
    print(f"  report      : {report_path}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
