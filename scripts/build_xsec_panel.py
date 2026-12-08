"""Build the frozen cross-sectional share panel (PLAN-20261208d W0).

Reads (read-only):
- the S0 daily lake ``data/raw/moex_shares/<RUN>/daily/*.parquet`` (TQBR rows,
  BOARDID..VOLUME; the recheck universe 583,262 rows / 496 names / 2749 days);
- the cached IMOEX daily close reference
  ``data/raw/imoex/<run>/imoex_daily.parquet`` (scripts/fetch_imoex.py) -- the
  market component for the adjusted forward returns.

Writes (all inside the project, frozen artifact + integrity):
    data/reference/xsec_panel/<run_id>/panel.parquet   (frozen panel)
    data/reference/xsec_panel/<run_id>/manifest.json
    data/reference/xsec_panel/<run_id>/run.json
    reports/xsec-panel-<run_id>.json                    (W0 done_when summary)

Deterministic: the panel builder is pure (no RNG, no network, stable dtypes
and column order); rerunning the same build reuses the verified artifact and
the same bytes (sha256 matched against the manifest).

Done_when gates (fail-fast, exit code 1 on any FAIL):
    overlap test_days & train_days == 0
    chronology_ok == True   (max train_day < min val_day AND no test/train
                             day overlap AND block_changes <= 2)
    rows >= 550 000
    forward-coverage >= 0.95 for h in {1,3,5,10}
    sha256 stable (reuse verified)

Usage:
    .\\scripts\\run.ps1 scripts\\build_xsec_panel.py
        --lake data/raw/moex_shares/RUN-20261207-224128-ca68936
        --imoex data/raw/imoex/<RUN>          (optional: newest cached run)
        --run-id RUN-20261208-HHMMSS-xsec     (optional)
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from nn_robot.data.ingest import make_run_id
from nn_robot.data.transport import repo_git_sha, sha256_file, write_manifest
from nn_robot.data.xsec_panel import (DEFAULT_PURGE_TRADING_DAYS, FORWARD_H,
                                      build_panel, panel_summary)

SCHEMA_VERSION = "1.0"
DEFAULT_LAKE = "data/raw/moex_shares/RUN-20261207-224128-ca68936"
DEFAULT_REF_ROOT = Path("data/reference/xsec_panel")
DEFAULT_IMOEX_ROOT = Path("data/raw/imoex")
MIN_ROWS = 550_000
FORWARD_COVERAGE_MIN = 0.95  # done_when gate (h <= 10)


def _discover_imoex(root: Path, explicit: str | None) -> tuple[Path, dict]:
    """Locate the newest cached IMOEX run (run-id embeds a timestamp) and
    verify its manifest/sha before use -- fail-fast, never fetch here."""
    if explicit:
        run_dir = Path(explicit)
    else:
        runs = sorted(p for p in root.glob("RUN-*/")
                      if (p / "imoex_daily.parquet").exists())
        if not runs:
            raise FileNotFoundError(
                f"no cached IMOEX run under {root} -- run "
                f"scripts/fetch_imoex.py first")
        run_dir = runs[-1]
    target = run_dir / "imoex_daily.parquet"
    manifest = run_dir / "manifest.json"
    if not manifest.exists():
        raise FileNotFoundError(f"{manifest} missing -- cannot verify IMOEX")
    mdoc = json.loads(manifest.read_text(encoding="utf-8"))
    digest = sha256_file(target)
    if (mdoc.get("sha256") or "").lower() != digest:
        raise ValueError(
            f"IMOEX {target} sha {digest} != manifest {mdoc.get('sha256')} -- "
            f"corrupt cache, re-run scripts/fetch_imoex.py")
    df = pd.read_parquet(target)
    return target, {
        "path": str(target), "sha256": digest, "rows": int(len(df)),
        "first": str(df["TRADEDATE"].min()),
        "last": str(df["TRADEDATE"].max()),
    }


def load_lake(lake: Path) -> pd.DataFrame:
    """Concat the S0 daily lake into one long frame (TQBR rows preserved;
    normalize_daily does the TQBR/dedup/normalize work)."""
    frames: list[pd.DataFrame] = []
    for path in sorted((lake / "daily").glob("*.parquet")):
        if path.stem.endswith("_parts"):
            continue
        df = pd.read_parquet(path)
        if len(df):
            frames.append(df)
    if not frames:
        raise ValueError(f"daily lake empty: {lake / 'daily'}")
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lake", default=DEFAULT_LAKE)
    ap.add_argument("--imoex", default=None,
                    help="explicit cached IMOEX run dir; default: newest")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out-root", default=str(DEFAULT_REF_ROOT))
    ap.add_argument("--reuse", action="store_true",
                    help="reuse an existing frozen artifact for run-id")
    ap.add_argument("--purge", type=int, default=DEFAULT_PURGE_TRADING_DAYS)
    ap.add_argument("--embargo", type=int, default=5)
    args = ap.parse_args()

    run_id = args.run_id or make_run_id()
    lake = Path(args.lake)
    out_dir = Path(args.out_root) / run_id
    target = out_dir / "panel.parquet"
    imoex_path, imoex_doc = _discover_imoex(
        Path(DEFAULT_IMOEX_ROOT), args.imoex)
    imoex = pd.read_parquet(imoex_path)

    if target.exists() and (out_dir / "manifest.json").exists():
        mdoc = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        digest = sha256_file(target)
        if (mdoc.get("sha256") or "").lower() != digest:
            raise ValueError(
                f"panel.parquet sha {digest} != manifest {mdoc.get('sha256')} -- "
                f"corrupt, rebuild into a fresh --run-id")
        if not args.reuse:
            raise FileExistsError(
                f"frozen artifact already exists at {target} -- pass --reuse to "
                f"re-verify or use a fresh --run-id (never overwrite a frozen panel)")
        panel = pd.read_parquet(target)
        summary = panel_summary(panel, imoex_sha=imoex_doc["sha256"],
                                purge=args.purge, embargo=args.embargo,
                                imoex_path=str(imoex_path))
        summary["sha256"] = digest
    else:
        raw = load_lake(lake)
        panel = build_panel(raw, imoex, purge=args.purge, embargo=args.embargo)
        out_dir.mkdir(parents=True, exist_ok=True)
        panel.to_parquet(target, index=False)
        digest = sha256_file(target)
        write_manifest(
            out_dir, source="moex_shares", dataset="xsec_panel",
            url="local", params={"run_id": run_id, "lake": str(lake),
                                 "imoex": imoex_doc["path"],
                                 "split": "day_axis",
                                 "purge": args.purge,
                                 "embargo": args.embargo,
                                 "forward_h": list(FORWARD_H)},
            rows=int(len(panel)),
            min_ts=(panel["day"].min() if len(panel) else None),
            max_ts=(panel["day"].max() if len(panel) else None),
            sha256=digest, schema_version=SCHEMA_VERSION,
            git_sha=repo_git_sha(),
        )
        summary = panel_summary(panel, imoex_sha=imoex_doc["sha256"],
                                purge=args.purge, embargo=args.embargo,
                                imoex_path=str(imoex_path))
        summary["sha256"] = digest
        (out_dir / "run.json").write_text(json.dumps({
            "artifact": "xsec_panel", "run_id": run_id,
            "panel.parquet": {"sha256": digest, "rows": int(len(panel)),
                              "cols": list(panel.columns)},
            "fractions": summary["fractions"],
            "n_excluded": summary["n_excluded"],
            "chronology_ok": summary["chronology_ok"],
            "n_test_days_overlap_train": summary["n_test_days_overlap_train"],
            "forward_coverage_ok": summary["forward_coverage_ok"],
            "imoex": imoex_doc, "purge": args.purge, "embargo": args.embargo,
            "git_sha": repo_git_sha(),
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    report: dict = {
        "run_id": run_id, "artifact": "xsec_panel",
        "panel.parquet": target.as_posix().replace("/", "\\"),
        "sha256": digest,
        "imoex": imoex_doc,
        **{k: v for k, v in summary.items()
           if k not in ("imoex_sha256", "imoex_path")},
        "gates": {
            "overlap_zero": summary["n_test_days_overlap_train"] == 0,
            "chronology_ok": summary["chronology_ok"],
            "rows_ge": summary["rows"] >= MIN_ROWS,
            "forward_coverage_ok": all(
                summary["forward_coverage"][h] >= FORWARD_COVERAGE_MIN
                for h in FORWARD_H if h <= 10),
            "sha_stable": bool(summary["sha256"] == digest),
            "all_pass": bool(
                summary["n_test_days_overlap_train"] == 0
                and summary["chronology_ok"]
                and summary["rows"] >= MIN_ROWS
                and all(summary["forward_coverage"][h] >= FORWARD_COVERAGE_MIN
                        for h in FORWARD_H if h <= 10)),
        },
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": repo_git_sha(),
    }
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / f"xsec-panel-{run_id}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                      default=str), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    g = report["gates"]
    if not g["all_pass"]:
        raise SystemExit(f"W0 done_when FAIL: {g}")
    print(f"W0 GATE PASS: rows={summary['rows']} "
          f"chronology_ok={summary['chronology_ok']} "
          f"forward_coverage={summary['forward_coverage']}")


if __name__ == "__main__":
    main()
