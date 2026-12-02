"""Build the F3/v1 feature store (PLAN-20261202 section 7 P4).

Aligns every frozen block (G-asof + C + M + X + R + E) 1:1 to the **full** frozen
V2 label population (23 890 rows, no drop) and writes one table:

    data/processed/features_v3/F3/v1/f3.parquet
    data/processed/features_v3/F3/v1/{manifest,run}.json
    reports/features-F3-v1-<run_id>.json

G block: recomputed with the pure ``features_v2.build_features_for_contract`` in
*align-to-labels* mode -- the same as-of pipeline as the frozen F2/v1b-asof store,
but WITHOUT the liquidity gate, so all 23 890 label rows keep their (possibly
mostly-NaN) features + ``*_na`` flags + a composite ``g_na``. A read-only
verification step re-checks the align-mode values against the frozen F2/v1b-asof
store (230 128 kept rows) and fails fast on any divergence.

X/R/E blocks serve only their ``acceptance.model_columns`` (X 12, R 7, E 6),
pinned by each block's manifest; C/M serve all their columns.

Determinism: no RNG/network; same inputs -> byte-identical parquet (SHA256 in the
report); only ``created_utc`` differs in the JSONs.

Usage:
    .\\scripts\\run.ps1 scripts\\build_f3.py --run-id RUN-<id>
    .\\scripts\\run.ps1 scripts\\build_f3.py --run-id RUN-<id> --skip-verify-frozen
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

from nn_robot.data.dataset_v2 import DATASET_V2_SCHEMA_V2B, assemble_dataset
from nn_robot.data.f3_store import (
    F3_LABEL_TARGET_COLUMNS,
    assert_expected_model_columns,
    attach_blocks,
    block_ablation,
    f3_schema,
    finalize_f3,
    g_na_mask,
    model_columns_from_manifest,
    segment_counts,
)
from nn_robot.data.features_v2 import (
    DEFAULT_FEATURES_V2_YAML,
    FEATURE_V2B_NAMES,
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

logger = logging.getLogger("build_f3")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UNIVERSE_V2_YAML = PROJECT_ROOT / "configs" / "universe_v2.yaml"
CONTRACT_FAMILIES_YAML = PROJECT_ROOT / "configs" / "contract_families.yaml"
DEFAULT_F3_YAML = PROJECT_ROOT / "configs" / "f3_store.yaml"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="F3/v1 feature store from the frozen V2 blocks (P4)."
    )
    parser.add_argument("--run-id", required=True, help="artifact run id, e.g. RUN-<id>")
    parser.add_argument("--config", default=None, type=Path)
    parser.add_argument("--out-root", default=None, type=Path)
    parser.add_argument("--skip-verify-frozen", action="store_true")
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
    raw = yaml.safe_load(CONTRACT_FAMILIES_YAML.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "families" not in raw:
        raise ValueError(f"{CONTRACT_FAMILIES_YAML}: expected 'families' key")
    out: dict[str, dict] = {}
    for asset, entry in raw["families"].items():
        out[str(asset)] = {"mpp": float(entry["mpp"]), "fee": float(entry["fee"])}
    return out


def _load_intraday(secid: str, roots) -> pd.DataFrame:
    """The contract's canonical 1m bars ``<root>/<secid>/1m.parquet`` (later wins)."""
    found: Path | None = None
    for root in roots:
        p = Path(root) / str(secid) / "1m.parquet"
        if p.is_file():
            found = p
    if found is None:
        raise SystemExit(f"{secid}: no <secid>/1m.parquet in candles_roots")
    return pd.read_parquet(
        found, columns=["begin", "open", "high", "low", "close", "volume"])


def _make_front_close(front_cal: pd.DataFrame, lake: dict[str, pd.DataFrame]) -> pd.DataFrame:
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


def _values_equal(a: pd.Series, b: pd.Series) -> bool:
    """NaN-aware element equality over two length-matched series."""
    a = a.to_numpy()
    b = b.to_numpy()
    if a.size != b.size:
        return False
    if a.size == 0:
        return True
    if a.dtype.kind in "fc" or b.dtype.kind in "fc":
        try:
            af = a.astype(float)
            bf = b.astype(float)
        except (TypeError, ValueError):
            return bool(np.array_equal(a, b))
        na, nb = np.isnan(af), np.isnan(bf)
        return bool(np.array_equal(na, nb)) and bool(np.array_equal(af[~na], bf[~nb]))
    return bool(np.array_equal(a, b))


def verify_frozen_g(
    assembled: pd.DataFrame,
    frozen_dir: Path,
) -> dict:
    """Value-check the align-mode G frame against the frozen F2/v1b-asof store.

    Read-only. For every frozen contract parquet compares the cumulative features
    on the common (contract_id, day) rows; fails fast on the first divergence.
    """
    schema = DATASET_V2_SCHEMA_V2B
    checked_contracts = 0
    matched_cols = 0
    total_cols = 0
    problems: list[str] = []
    for f in sorted(frozen_dir.glob("*.parquet")):
        secid = f.stem
        fr = pd.read_parquet(f)
        mine = assembled[assembled["contract_id"] == secid]
        frk = fr.set_index(["contract_id", "day"]).sort_index()
        mk = mine.set_index(["contract_id", "day"]).sort_index()
        common = frk.index.intersection(mk.index)
        if len(common) != len(frk):
            problems.append(f"{secid}: frozen {len(frk)} rows vs {len(common)} common")
            continue
        mine2 = mk.loc[common]
        for col in schema:
            if col not in frk.columns or col not in mine2.columns:
                continue
            total_cols += 1
            if _values_equal(frk[col], mine2[col]):
                matched_cols += 1
            else:
                problems.append(f"{secid}:{col} diverges from frozen store")
        checked_contracts += 1
    ok = len(problems) == 0 and checked_contracts > 0
    if not ok:
        raise RuntimeError(
            "align-mode G diverges from the frozen F2/v1b-asof store:\n"
            + "\n".join(problems[:20])
            + (f"\n... {len(problems) - 20} more" if len(problems) > 20 else ""))
    return {
        "checked_contracts": checked_contracts,
        "matched_column_values": matched_cols,
        "total_column_values": total_cols,
        "ok": bool(ok),
    }


def _load_manifest(block_dir: Path) -> dict:
    m = json.loads((block_dir / "manifest.json").read_text(encoding="utf-8"))
    return m


def _block_sha(manifest: dict, brand: str) -> str | None:
    art = manifest.get("artifacts")
    if isinstance(art, dict):
        for name, meta in art.items():
            if name.startswith(brand) and name.endswith(".parquet") and isinstance(meta, dict):
                return str(meta.get("sha256", ""))
    for name, meta in (art or {}).items():
        if name.endswith(".parquet"):
            return str(meta.get("sha256", ""))
    return None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg_path = Path(args.config) if args.config else DEFAULT_F3_YAML
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg = FeatureV2Config.model_validate(raw["features_v2"])
    cfg.check_intraday_flag()
    f3 = raw["f3"]
    if not isinstance(f3, dict):
        raise ValueError(f"{cfg_path}: expected 'f3' section")

    n_block_root = f3.get("block_root", "data/processed/features_v3")
    block_root = PROJECT_ROOT / n_block_root

    labels_dir = Path(f3["labels_artifact"])
    if not labels_dir.is_dir():
        raise SystemExit(f"labels_artifact not found: {labels_dir}")
    expected_split = _load_label_split(labels_dir)
    frozen_g = PROJECT_ROOT / f3["frozen_g_store"]
    if not frozen_g.is_dir():
        raise SystemExit(f"frozen_g_store not found: {frozen_g}")

    # ---- 1m coverage gate (as_of_trailing, PIT) -------------------------------
    if cfg.include_intraday and cfg.coverage_mode != "as_of_trailing":
        raise SystemExit("F3 align mode requires coverage_mode=as_of_trailing")

    # ---- inputs ---------------------------------------------------------------
    front_cal_path = PROJECT_ROOT / cfg.front_calendar
    if not front_cal_path.exists():
        raise SystemExit(f"front_calendar not found: {front_cal_path}")
    front_cal = pd.read_parquet(front_cal_path)
    front_cal["day"] = pd.to_datetime(front_cal["day"], errors="coerce").dt.normalize()
    if expected_split and expected_split.get("n_days_total"):
        n_days = int(front_cal["day"].nunique())
        if n_days != expected_split["n_days_total"]:
            raise SystemExit(
                f"front calendar days {n_days} != labels n_days_total "
                f"{expected_split['n_days_total']}")
    lake = load_daily_lake([PROJECT_ROOT / d for d in cfg.daily_dirs])
    logger.info("daily lake: %d contracts", len(lake))

    univ = UniverseV2Config.from_yaml(UNIVERSE_V2_YAML)
    fam_by_asset = {fam.asset: fam for fam in univ.families}
    fam_mpf = _load_family_meta()
    missing_fam = set(fam_by_asset) - set(fam_mpf)
    if missing_fam:
        raise SystemExit(f"families missing mpp/fee: {sorted(missing_fam)}")

    wide = _make_front_close(front_cal, lake)
    g3_by_asset: dict[str, pd.DataFrame] = {}
    for asset in wide.columns:
        g3_by_asset[str(asset)] = build_cross_asset_series(wide, str(asset), cfg)
    logger.info("G3 cross series: %d assets x %d front days",
                len(g3_by_asset), len(wide))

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
                    f"{expected_split[key]}")
        for attr, key in (("n_train", "n_days_train"), ("n_val", "n_days_val"),
                          ("n_test", "n_days_test")):
            if key in expected_split and int(getattr(split, attr)) != int(expected_split[key]):
                raise SystemExit(
                    f"DaySplit {attr} {int(getattr(split, attr))} != labels run.json "
                    f"{key} {expected_split[key]}")
        logger.info("DaySplit: %d/%d/%d days, train->val %s, val->test %s",
                    split.n_train, split.n_val, split.n_test,
                    split.boundary_train_val.date(), split.boundary_val_test.date())

    # ---- shared contract state ------------------------------------------------
    _fc = front_cal.dropna(subset=["secid"])
    front_days_by_secid: dict[str, np.ndarray] = {}
    for _sid, _g in _fc.groupby("secid"):
        front_days_by_secid[str(_sid)] = np.sort(
            pd.to_datetime(_g["day"], errors="coerce").dt.normalize()
            .to_numpy(dtype="datetime64[ns]"))

    # ---- per-contract features (align mode: EVERY label row) -------------------
    label_files = sorted(labels_dir.glob("*.parquet"), key=lambda p: p.stem)
    if not label_files:
        raise SystemExit(f"no label parquets in {labels_dir}")
    feature_dfs: dict[str, pd.DataFrame] = {}
    labels_list: list[pd.DataFrame] = []
    for f in label_files:
        secid = f.stem
        asset = family_of_secid(secid, univ)
        if asset is None:
            raise SystemExit(f"{secid}: cannot map to a V2 family")
        fam = fam_by_asset[asset]
        meta = fam_mpf[asset]
        family = {"asset": asset, "cluster": fam.cluster,
                  "mpp": meta["mpp"], "fee": meta["fee"]}
        daily = lake.get(secid)
        if daily is None:
            raise SystemExit(f"{secid}: daily lake missing")
        front_slice = (front_cal[front_cal["asset"] == asset]
                       [["day", "days_to_expiry", "is_roll_window", "front_switch"]]
                       .set_index("day").sort_index())
        labels_c = pd.read_parquet(f)
        cross = {"g3": g3_by_asset[asset], "asset": asset}
        if cfg.include_intraday:
            intraday_df = _load_intraday(secid, cfg.candles_roots)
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
        else:
            feats = build_features_for_contract(
                daily, labels_c, front_slice, family, cross, cfg=cfg)
        feature_dfs[secid] = feats
        labels_list.append(labels_c)
        logger.debug("%-8s features built: %d rows", secid, len(feats))

    labels_full = pd.concat(labels_list, ignore_index=True)
    logger.info("align population: %d rows across %d contracts (0 drop)",
                len(labels_full), len(feature_dfs))

    # ---- assemble (no gate) -----------------------------------------------------
    assembled = assemble_dataset(feature_dfs, labels_full, split,
                                 config=cfg, expected_split=expected_split)
    assert len(assembled) == len(labels_full) == 23_890, (
        f"F3 must be 1:1 to the labels (23 890), got {len(assembled)}")

    verify = None
    if not args.skip_verify_frozen:
        verify = verify_frozen_g(assembled, frozen_g)
        logger.info("frozen-G verify: %s", verify)

    # ---- blocks ---------------------------------------------------------------
    blocks_tables: dict[str, pd.DataFrame] = {}
    blocks_meta: dict[str, dict] = {}
    x_model: list[str] = []
    r_model: list[str] = []
    e_model: list[str] = []
    for block, rel in f3["blocks"].items():
        p = PROJECT_ROOT / rel
        if not p.exists():
            raise SystemExit(f"block {block}: {p} not found")
        blocks_tables[block] = pd.read_parquet(p)
        block_dir = p.parent
        man = _load_manifest(block_dir)
        sha = _block_sha(man, block.lower())
        blocks_meta[block] = {"sha256": sha}
        logger.info("block %s: %d rows, sha=%s", block,
                    len(blocks_tables[block]), sha)
    for block in ("X", "R", "E"):
        man = _load_manifest((block_root / block / "v1"))
        cols = model_columns_from_manifest(man, block)
        assert_expected_model_columns(block, cols)
        if block == "X":
            x_model = list(cols)
        elif block == "R":
            r_model = list(cols)
        else:
            e_model = list(cols)
    for block, flag in (("C", "carry_na"), ("M", "micro_na")):
        # sanity: the block still carries its missingness flag (unused by F3
        # serving; coverage is computed from the F3 frame itself)
        if flag not in blocks_tables[block].columns:
            raise SystemExit(f"block {block} missing '{flag}'")
    # G "source" = the frozen F2/v1b-asof store manifest (align re-derives the
    # same values; see verify_frozen_g).
    blocks_meta.setdefault("G", {})["sha256"] = _sha256(frozen_g / "manifest.json")

    # ---- F3 assembly ------------------------------------------------------------
    out = attach_blocks(
        assembled, blocks_tables, labels_full,
        x_model=x_model, r_model=r_model, e_model=e_model)
    out["g_na"] = g_na_mask(out, FEATURE_V2B_NAMES)
    schema = f3_schema(x_model, r_model, e_model)
    f3_frame = finalize_f3(out, x_model=x_model, r_model=r_model, e_model=e_model)
    assert list(f3_frame.columns) == schema
    assert len(f3_frame) == 23_890

    # ---- write -------------------------------------------------------------------
    out_path = Path(args.out_root or PROJECT_ROOT / f3["out_root"]) / f3["version"]
    out_path.mkdir(parents=True, exist_ok=True)
    parquet_path = out_path / "f3.parquet"
    f3_frame.to_parquet(parquet_path, index=False)
    f3_sha = _sha256(parquet_path)

    seg_counts = segment_counts(f3_frame)
    g_any = int(g_na_mask(f3_frame, FEATURE_V2B_NAMES).sum())
    g_all = int(f3_frame[FEATURE_V2B_NAMES].isna().all(axis=1).sum())
    n = len(f3_frame)
    ablation = block_ablation(
        f3_frame, blocks_meta, x_model=x_model, r_model=r_model, e_model=e_model)

    config_sha = _sha256(cfg_path)
    git_sha = _git_sha()
    code_hashes = {
        "scripts/build_f3.py": _sha256(Path(__file__).resolve()),
        "src/nn_robot/data/f3_store.py": _sha256(
            PROJECT_ROOT / "src" / "nn_robot" / "data" / "f3_store.py"),
        "src/nn_robot/data/features_v2.py": _sha256(
            PROJECT_ROOT / "src" / "nn_robot" / "data" / "features_v2.py"),
        "src/nn_robot/data/dataset_v2.py": _sha256(
            PROJECT_ROOT / "src" / "nn_robot" / "data" / "dataset_v2.py"),
        "src/nn_robot/data/features_v3.py": _sha256(
            PROJECT_ROOT / "src" / "nn_robot" / "data" / "features_v3.py"),
    }

    meta = {
        "run_id": args.run_id,
        "feature_set": f3["feature_set"],
        "version": f3["version"],
        "labels_artifact": str(labels_dir),
        "frozen_g_store": str(Path(f3["frozen_g_store"])),
        "git_sha": git_sha,
        "config_sha256": config_sha,
        "code_sha256": code_hashes,
        "seed": None,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": {
            "labels_run_json_sha256": _sha256(labels_dir / "run.json"),
            "labels_manifest_sha256": _sha256(labels_dir / "manifest.json"),
            "frozen_g_manifest_sha256": _sha256(frozen_g / "manifest.json"),
            "blocks": blocks_meta,
        },
        "split": expected_split,
    }
    run_doc = {
        **meta,
        "totals": {
            "n_rows": n,
            "n_contracts": int(f3_frame["contract_id"].nunique()),
            "n_columns": int(len(schema)),
            "n_feature_columns": int(len(schema) - 2 - len(F3_LABEL_TARGET_COLUMNS)
                                     - 3),  # identity + target + split
            "g_na_rows": g_any,
            "g_all_nan_rows": g_all,
            "g_na_rate": float(g_any / n) if n else 0.0,
        },
        "segment_counts": seg_counts,
        "verify_frozen_g": verify,
        "ablation": ablation,
        "schema": schema,
        "n_features": int(len(FEATURE_V2B_NAMES)),
        "determinism": {
            "f3_parquet_sha256": f3_sha,
            "config_sha256": config_sha,
            "git_sha": git_sha,
        },
    }
    (out_path / "run.json").write_text(
        json.dumps(run_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_path / "manifest.json").write_text(
        json.dumps({**meta, "f3_parquet_sha256": f3_sha,
                    "schema": schema, "segment_counts": seg_counts,
                    "ablation": ablation},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    report_path = PROJECT_ROOT / f3["reports_root"] / f"features-F3-v1-{args.run_id}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps({
            "run_id": args.run_id,
            "labels": str(labels_dir),
            "n_rows": n,
            "n_columns": len(schema),
            "segment_counts": seg_counts,
            "labels_split": expected_split,
            "verify_frozen_g": verify,
            "ablation": ablation,
            "g_na_rate": run_doc["totals"]["g_na_rate"],
            "f3_parquet_sha256": f3_sha,
            "schema": schema,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- concise summary ----------------------------------------------------------
    print("=" * 70)
    print(f"F3/v1 feature store      run_id={args.run_id}  version={f3['version']}")
    print(f"  labels    : {labels_dir}")
    print(f"  align pop : 23 890 rows, 0 drop; split-assert "
          f"t/v/test={expected_split['rows_train'] if expected_split else '?'}/"
          f"{expected_split['rows_val'] if expected_split else '?'}/"
          f"{expected_split['rows_test'] if expected_split else '?'} "
          f"(y {expected_split['y_train'] if expected_split else '?'}/"
          f"{expected_split['y_val'] if expected_split else '?'}/"
          f"{expected_split['y_test'] if expected_split else '?'})")
    for seg in ("train", "val", "test", "excluded"):
        if seg in seg_counts:
            print(f"    {seg:8s}: {seg_counts[seg]['n']:5d} rows, "
                  f"{seg_counts[seg]['n_pos']} pos")
    print(f"  G verify : {verify}")
    print(f"  ablation : " + json.dumps(
        {k: (v.get("n_columns"), v.get("coverage")) for k, v in ablation.items()}))
    print(f"  parquet  : {parquet_path} (sha {f3_sha[:12]}…)")
    print(f"  report   : {report_path}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
