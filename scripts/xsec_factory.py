"""B2 stage-2 CLI: run the W1 xsec alpha-factory grid (PLAN-20261208d).

Stages:
  1. load   - frozen panel + IMOEX + B1 features (full history; PIT) and build
              the wide [day x secid] representation (GridData) incl. forward
              returns 1/3/5/10/21;
  2. grid   - run 2 240 real + 2 240 placebo cells over the sim window
              (default: all train days; ``--smoke-days N`` = last N train days);
  3. gate   - deflated-Sharpe/PSR/year/placebo gate (report-only in smoke);
  4. write  - ``reports/xsec-factory-<run>.{json,md}`` +
              ``data/reference/xsec_factory/<run>/{run.json,manifest.json}``.

Determinism: pure compute (fixed seeds), the grid payload is byte-identical
across two fresh runs with the same inputs (only run-id / git sha /
generated_utc differ).  ``--reuse`` on an existing run-id is an error (exit 1) --
the grid is compute-only and never overwrites a frozen artifact.

``test`` segment days never contribute to any statistic (sim == train only).
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from nn_robot.data.ingest import make_run_id
from nn_robot.data.transport import repo_git_sha, write_manifest
from nn_robot.data.xsec_factory import (AUX_COLUMNS, FEATURE_NAMES,
                                        build_all_features, load_imoex_close,
                                        load_panel)
from nn_robot.data.xsec_grid import (CONDITIONS, DEFAULT_COSTS, FAMILIES_GRID,
                                     HS, TRANSFORMS, WEIGHTS, GridData,
                                     run_grid)

SCHEMA_VERSION = "1.0"
DEFAULT_PANEL = "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
DEFAULT_LAKE = "data/raw/moex_shares/RUN-20261207-224128-ca68936"
DEFAULT_IMOEX = "data/raw/imoex/RUN-20261208-imoex-full/imoex_daily.parquet"
FWD_COLS = {h: f"fwd_ret_{h}" for h in HS}


def _wide_frame(frame: pd.DataFrame, col: str) -> pd.DataFrame:
    """Long (secid, day, value) -> wide [day x secid]; day/cols sorted."""
    tmp = pd.DataFrame({"day": frame["day"].values,
                        "secid": frame["secid"].values,
                        "v": frame[col].to_numpy(dtype="float64")})
    w = tmp.pivot(index="day", columns="secid", values="v")
    return w.sort_index().sort_index(axis=1)


def build_gdata(panel: pd.DataFrame, lake: Path, imoex: pd.DataFrame,
                features_cache: str | None) -> tuple[GridData, pd.DataFrame]:
    """Stage 1: B1 features -> wide GridData + the features long frame."""
    if features_cache and Path(features_cache).exists():
        feats = pd.read_parquet(features_cache)
    else:
        feats = build_all_features(panel, lake, imoex)
        if features_cache:
            Path(features_cache).parent.mkdir(parents=True, exist_ok=True)
            feats.to_parquet(features_cache, index=False)

    feats = feats.sort_values(["day", "secid"]).reset_index(drop=True)
    days = pd.DatetimeIndex(sorted(feats["day"].unique()))
    secids = np.asarray(sorted(feats["secid"].unique()), dtype=object)

    features: dict[str, np.ndarray] = {}
    for name in FEATURE_NAMES:
        features[name] = _wide_frame(feats, name).reindex(
            index=days, columns=secids).to_numpy(dtype="float64")
    eligible = _wide_frame(feats, "eligible").reindex(
        index=days, columns=secids).to_numpy(dtype="bool")

    # forward returns are never emitted by B1 (target hygiene) -- they come
    # from the frozen panel itself, aligned to the same (day, secid) grid.
    fwd_ret: dict[int, np.ndarray] = {}
    for h in HS:
        if FWD_COLS[h] not in panel.columns:
            raise ValueError(f"panel lacks {FWD_COLS[h]}")
        fwd_ret[h] = _wide_frame(panel, FWD_COLS[h]).reindex(
            index=days, columns=secids).to_numpy(dtype="float64")

    seg = feats.groupby("day")["segment"].first().reindex(days).to_numpy(
        dtype=object)
    seg = np.asarray([str(s) for s in seg], dtype=object)

    gdata = GridData(day=days, secid=secids, features=features,
                     eligible=eligible, fwd_ret=fwd_ret, segment_of_day=seg)
    return gdata, feats


def _sim_mask(gdata: GridData, segments: tuple[str, ...],
              smoke_days: int) -> np.ndarray:
    """[n_day] bool over the chosen segment(s); last ``smoke_days`` if set."""
    seg_set = set(segments)
    mask = np.array([s in seg_set for s in gdata.segment_of_day])
    if smoke_days and int(smoke_days) > 0:
        idx = np.flatnonzero(mask)
        if len(idx) > smoke_days:
            keep = set(idx[len(idx) - int(smoke_days):])
            mask = np.array([i in keep for i in range(len(mask))])
    return mask


def _strip_cells(cells: list[dict]) -> list[dict]:
    """Report-serializable cells: drop monthly arrays, string costs keys."""
    out = []
    for c in cells:
        row = {k: v for k, v in c.items() if k != "monthly"}
        row["costs"] = {f"{float(k):.6f}": v
                        for k, v in sorted(c["costs"].items())}
        out.append(row)
    return out


def _render_md(report: dict, cells: list[dict]) -> str:
    g = report["grid"]
    lines = [
        f"# xsec-factory {report['run_id']}",
        "",
        f"- real cells: {g['n_real']} / placebo: {g['n_placebo']}",
        f"- months {g['n_months']}, years {g['n_years']}",
        f"- gate: pass={g['gate'].get('pass') if g.get('gate') else 'n/a'}"
        f" (real {g['gate'].get('n_pass_real') if g.get('gate') else 0}"
        f" / placebo {g['gate'].get('n_pass_placebo') if g.get('gate') else 0})",
        "",
        "## best passing cell",
        (json.dumps(g.get("best"), ensure_ascii=False, indent=2)
         if g.get("best") else "- none"),
        "",
        "## top-5 cells by primary Sharpe/mo",
        "",
        "| # | family | transform | h | weight | condition | sharpe/mo | "
        "mean %/mo | dd p5 % | n_days |",
        "|---|---|---|---|---|---|---:|---:|---:|---:|",
    ]
    cost_key = f"{float(report['config']['costs'][0]):.6f}"  # cell cost key
    for i, c in enumerate(sorted(
            cells, key=lambda c: (c["costs"][cost_key].get("sharpe_mo")
                                  or -1.0), reverse=True)[:5]):
        st = c["costs"][cost_key]
        lines.append(
            f"| {i + 1} | {c['family']} | {c['transform']} | {c['h']} | "
            f"{c['weight']} | {c['condition']} | {st.get('sharpe_mo')} | "
            f"{st['mean_mo_pct']} | {st.get('dd_p5_pct')} | {st['n_days']} |")
    lines += ["", "## sync / structure",
              f"- sim window: {report['sync']['sim_first']} .. "
              f"{report['sync']['sim_last']} ({report['sync']['sim_days']} days)",
              f"- structure_ok: {report['structure_ok']}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default=DEFAULT_PANEL)
    ap.add_argument("--lake", default=DEFAULT_LAKE)
    ap.add_argument("--imoex", default=DEFAULT_IMOEX)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out", default="reports")
    ap.add_argument("--data-root", default="data/reference/xsec_factory")
    ap.add_argument("--costs", default="0.0010,0.0007",
                    help="comma list of net costs (primary first)")
    ap.add_argument("--segments", default="train",
                    help="comma list of segments allowed into the sim window")
    ap.add_argument("--fresh", action="store_true", dest="fresh")
    ap.add_argument("--reuse", action="store_true",
                    help="accepted for CLI compatibility; an existing run-id "
                         "is ALWAYS an error (grid is compute-only)")
    ap.add_argument("--smoke-days", type=int, default=0,
                    help="if >0, sim window = last N days of the segments")
    ap.add_argument("--features-cache", default=None,
                    help="optional parquet cache of the B1 features frame")
    ap.add_argument("--no-pbo", action="store_true",
                    help="skip the (report-only) PBO block")
    args = ap.parse_args()

    run_id = args.run_id or make_run_id()
    out_root = Path(args.out)
    data_root = Path(args.data_root)
    out_dir = data_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "run.json").exists():
        raise SystemExit(
            f"run-id exists: {out_dir} -- grid is compute-only, never "
            f"overwrite a frozen artifact (use a fresh --run-id); exit 1")

    panel = load_panel(Path(args.panel))
    imoex = load_imoex_close(Path(args.imoex))
    gdata, feats = build_gdata(panel, Path(args.lake), imoex,
                               args.features_cache)
    costs = tuple(float(c) for c in args.costs.split(","))
    if not costs or len(costs) < 1:
        raise SystemExit("--costs must be a non-empty comma list")
    segments = tuple(s.strip() for s in args.segments.split(",") if s.strip())
    sim_mask = _sim_mask(gdata, segments, args.smoke_days)
    if not sim_mask.any():
        raise SystemExit(f"no days match segments {segments}")

    grid = run_grid(gdata, sim_mask, costs=costs, placebo=True,
                    run_pbo=not args.no_pbo, smoke=bool(args.smoke_days))

    # structure dict for the report payload (before stripping monthly)
    cells_slim = _strip_cells(grid["cells"])
    placebo_slim = _strip_cells(grid["placebo_cells"])
    report_grid = {
        "n_real": grid["n_real"], "n_placebo": grid["n_placebo"],
        "n_months": grid["n_months"], "n_years": grid["n_years"],
        "month_grid": grid["month_grid"], "year_grid": grid["year_grid"],
        "gate": grid["gate"], "deflated": grid["deflated"],
        "pbo": grid["pbo"], "best": grid["best"],
        "ci": {k: (grid["ci"][k][:3] if isinstance(grid["ci"][k], list)
                   else grid["ci"][k]) for k in grid["ci"]},
    }
    report = {
        "run_id": run_id,
        "artifact": "xsec_factory_grid",
        "schema_version": SCHEMA_VERSION,
        "config": {"panel": args.panel, "lake": args.lake,
                   "imoex": args.imoex, "smoke_days": args.smoke_days,
                   "segments": list(segments), "costs": list(costs)},
        "grid": report_grid,
        "sync": {
            "sim_first": str(gdata.day[sim_mask][0].date()),
            "sim_last": str(gdata.day[sim_mask][-1].date()),
            "sim_days": int(sim_mask.sum()),
            "active_days": int((sim_mask
                                & (gdata.eligible.sum(axis=1) >= 40)).sum()),
            "n_features": len(FEATURE_NAMES),
            "n_secids": int(len(gdata.secid)),
        },
        "structure_ok": bool(grid["n_real"] == 8 * 4 * 5 * 2 * 7
                             and grid["n_placebo"] == grid["n_real"]),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": repo_git_sha(),
        "cells": cells_slim,
        "placebo_cells": placebo_slim,
    }

    # --- stage 4: write artifacts -------------------------------------------
    # full cell ledger -> gitignored reference dir (sha recorded in manifest);
    # the committed report keeps the compact summary only (repo convention).
    (out_dir / "cells.json").write_text(
        json.dumps({"cells": cells_slim, "placebo_cells": placebo_slim},
                   ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    report["cells"] = f"{out_dir}/cells.json"
    report["placebo_cells"] = f"{out_dir}/cells.json"

    payload = {k: report[k] for k in ("run_id", "artifact", "schema_version",
                                      "config", "grid", "sync",
                                      "structure_ok", "git_sha")}
    payload_text = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                              separators=(",", ":"))
    import hashlib
    digest = hashlib.sha256(payload_text.encode("utf-8")).hexdigest()

    (out_dir / "run.json").write_text(
        json.dumps({"artifact": "xsec_factory_grid", "run_id": run_id,
                    "grid": report_grid, "sync": report["sync"],
                    "structure_ok": report["structure_ok"],
                    "config": report["config"], "git_sha": repo_git_sha(),
                    "payload_sha256": digest},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    write_manifest(out_dir, source="xsec_panel",
                   dataset="xsec_factory_grid", url="local",
                   params={"run_id": run_id, "panel": args.panel,
                           "lake": args.lake, "costs": list(costs),
                           "segments": list(segments),
                           "smoke_days": args.smoke_days},
                   rows=int(grid["n_real"]),
                   min_ts=gdata.day[0], max_ts=gdata.day[-1],
                   sha256=digest, schema_version=SCHEMA_VERSION,
                   git_sha=repo_git_sha())

    out_root.mkdir(parents=True, exist_ok=True)
    report_path = out_root / f"xsec-factory-{run_id}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                      default=str), encoding="utf-8")
    md_path = out_root / f"xsec-factory-{run_id}.md"
    md_path.write_text(_render_md(report, cells_slim), encoding="utf-8")

    summary = {
        "run_id": run_id, "n_real": grid["n_real"],
        "n_placebo": grid["n_placebo"],
        "gate_pass": (grid["gate"].get("pass") if grid.get("gate") else None),
        "structure_ok": report["structure_ok"], "payload_sha256": digest,
        "report_json": str(report_path), "git_sha": repo_git_sha(),
    }
    print(json.dumps(summary, ensure_ascii=False))
    if not report["structure_ok"]:
        raise SystemExit(f"structure FAIL: {summary['n_real']} cells; exit 1")
    print(f"structure OK: {summary['n_real']} real / {summary['n_placebo']} "
          f"placebo cells; payload sha {digest}")


if __name__ == "__main__":
    main()
