"""F3/R4 passive-fill measurement CLI (PLAN-20261209f, wave F3, ``wip/ic-first``).

    .\\scripts\\run.ps1 scripts\\xsec_f3.py --run-id F3-SMOKE --futures-limit 4
    .\\scripts\\run.ps1 scripts\\xsec_f3.py --canonical

Reports:
  * without ``--canonical``: ``reports/passive-fill-F3-<run_id>.{json,md}``
  * with ``--canonical``:    ``reports/passive-fill-F3.{json,md}``

What it does (mirrors F1 conventions, pre-reg T-20261209-03):
  1. share universe = names with 1m coverage >= 0.95 (QA rule) + futures group;
  2. union 1m day grid over the share universe -> chronological 70/15/15 split;
  3. per name: PIT Roll half-spread -> limit at ``P = mid - h`` -> conservative
     fill (``low_{t+1}<P``) -> per-fill edge bps; test days never loaded
     (``begin.date() < test_start`` filter at read);
  4. tiers narrow/mid/wide by the name-level median PIT h over TRAIN; gate is
     evaluated on the *wide* tier (futures report-only);
  5. day-block bootstrap 95% CI + passive-sleeve monthly IR (report-only);
  6. gate per PLAN §4.4/§5 F3 (PASS/PARTIAL/FAIL) + payload sha256 on stable
     keys (``_META_KEYS`` excluded, as F1).

CPU-only measurement (no training): the work is parquet I/O + vectorised numpy;
GPU gives nothing here.  Frozen stores are read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from nn_robot.data.ingest import make_run_id
from nn_robot.data.passive_fill import (DaySplit, PassiveFillConfig,
                                        assign_tiers, coverage_of,
                                        evaluate_gate, ir_equiv_lowturn,
                                        pit_h_per_bar, day_roll_half_spread,
                                        simulate_name, split_on_days,
                                        tier_stats, universe_names)
from nn_robot.data.transport import repo_git_sha

REPORT_BASE = "reports/passive-fill-F3"
_META_KEYS = ("run_id", "git_sha", "generated_utc", "canonical")


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="F3 passive-fill edge (R4, PLAN-20261209f)")
    ap.add_argument("--config", default="configs/passive_fill.yaml")
    ap.add_argument("--run-id", default=None, help="override the run id")
    ap.add_argument("--canonical", action="store_true",
                    help="write canonical reports/passive-fill-F3.{json,md}")
    ap.add_argument("--report", default=None, help="override output report path")
    ap.add_argument("--no-futures", dest="futures", action="store_false",
                    default=True, help="skip the futures report-only group")
    ap.add_argument("--futures-limit", type=int, default=None,
                    help="cap futures contracts to the first N (sorted) for smoke")
    ap.add_argument("--names-limit", type=int, default=None,
                    help="cap share names to the first N (sorted) for smoke")
    ap.add_argument("--bootstrap-b", type=int, default=None,
                    help="override bootstrap draws (smoke)")
    return ap.parse_args()


def _read_name_frame(path: Path, cols: tuple[str, ...]) -> pd.DataFrame:
    """Read one consolidated 1m parquet with the OHLCV subset."""
    return pd.read_parquet(path, columns=list(cols))


_EPOCH_TO_ORDINAL = 719163  # date(1970,1,1).toordinal(): datetime64[D] epoch -> ordinal


def _prepare(frame: pd.DataFrame, test_start: date):
    """Normalize begin -> naive days + int ordinals + test filter (never loaded)."""
    b = frame["begin"]
    if getattr(b.dt, "tz", None) is not None:
        b = b.dt.tz_localize(None)
    days = b.dt.normalize()                     # datetime64[ns], naive
    test_ns = np.datetime64(test_start)          # midnight
    keep = days.to_numpy() < test_ns
    n_test_bars = int((~keep).sum())
    days = days.to_numpy()[keep]
    # date.toordinal() == days-since-epoch + 719163; vectorised (no Python loop)
    day_ord = days.astype("datetime64[D]").astype(np.int64) + _EPOCH_TO_ORDINAL
    vals = {c: frame[c].to_numpy()[keep] for c in
            ("high", "low", "close", "volume")}
    return days, day_ord, vals, n_test_bars


def _simulate_one(path: Path, cfg: PassiveFillConfig, split: DaySplit,
                  group: str) -> dict:
    """Full per-name pipeline: read -> PIT h -> simulate. Returns dict."""
    frame = _read_name_frame(path, ("begin", "high", "low", "close", "volume"))
    days, day_ord, vals, n_test_bars = _prepare(frame, split.test_start)
    if len(days) < 8:
        res = {"fills_day": np.zeros(0, dtype=np.int64),
               "fills_seg": np.zeros(0, dtype=np.int64),
               "fills_edge_bp": np.zeros(0, dtype=float),
               "fills_saved_bp": np.zeros(0, dtype=float),
               "fills_as_bp": np.zeros(0, dtype=float),
               "fills_h_bp": np.zeros(0, dtype=float),
               "fills_month": np.zeros(0, dtype=np.int64),
               "n_fills_train": 0, "n_fills_val": 0,
               "n_attempts_train": 0, "n_attempts_val": 0,
               "train_median_h": None}
        res["n_test_bars_dropped"] = n_test_bars
        return res
    roll = day_roll_half_spread(vals["close"], day_ord,
                                ddof=cfg.roll_cov_ddof,
                                min_pairs=cfg.roll_min_pairs)
    h = pit_h_per_bar(day_ord, roll, window=cfg.roll_window,
                      min_valid=cfg.roll_min_valid)
    res = simulate_name(vals["high"], vals["low"], vals["close"],
                        vals["volume"], h, days, day_ord, cfg, split, group)
    res["n_test_bars_dropped"] = n_test_bars
    return res


def _collect_share_days(root: Path, names: list[str]) -> list[date]:
    """Union of 1m days across the selected share names."""
    day_set: set[date] = set()
    for name in names:
        path = root / name / "1m.parquet"
        if not path.exists():
            continue
        b = pd.read_parquet(path, columns=["begin"])["begin"]
        if getattr(b.dt, "tz", None) is not None:
            b = b.dt.tz_localize(None)
        for d in pd.DatetimeIndex(b.dt.normalize().unique()):
            day_set.add(d.date())
    return sorted(day_set)


def _group_res(res: list[dict]) -> dict:
    """Concatenate per-name results for the gate/report."""
    out = {}
    for k in ("fills_day", "fills_seg", "fills_edge_bp", "fills_saved_bp",
              "fills_as_bp", "fills_h_bp", "fills_month"):
        out[k] = np.concatenate([r[k] for r in res]) if res else np.zeros(0)
    out["n_attempts_train"] = int(sum(r["n_attempts_train"] for r in res))
    out["n_attempts_val"] = int(sum(r["n_attempts_val"] for r in res))
    out["n_fills_train"] = int(sum(r["n_fills_train"] for r in res))
    out["n_fills_val"] = int(sum(r["n_fills_val"] for r in res))
    out["n_test_bars_dropped"] = int(sum(r["n_test_bars_dropped"] for r in res))
    return out


def _names_medians(res: list[dict], names: list[str]) -> dict[str, float | None]:
    return {n: r["train_median_h"] for n, r in zip(names, res)}


def _write_md(md_path: Path, payload: dict) -> None:
    lines = [f"# Passive-fill edge report — {payload.get('run_id')}",
             "",
             f"- run: `{payload['run_id']}` (git `{payload['git_sha'][:7]}`)",
             f"- verdict: **{payload['gate']['verdict']}**",
             f"- deterministic_payload_sha256: `{payload['deterministic_payload_sha256']}`",
             "", "## Universe",
             f"- shares (coverage >= {payload['universe']['coverage_min']}): "
             f"{payload['universe']['n_shares_selected']} selected / "
             f"{payload['universe']['n_shares_total']} total; "
             f"{payload['universe']['n_tier_none_excluded']} excluded (no valid h)",
             f"- futures group: {payload['universe']['n_futures']} contracts "
             f"(report-only)",
             "", "## Split (union 1m day calendar)",
             f"- train {payload['split']['n_train']} / val {payload['split']['n_val']} "
             f"/ test {payload['split']['n_test']} days; "
             f"val_start {payload['split']['val_start']}, test_start {payload['split']['test_start']}",
             "- test days never loaded; audit `n_test_days_never_loaded` = "
             f"{payload['audit']['n_test_days_never_loaded']}, "
             f"bars dropped = {payload['audit']['n_test_day_bars_dropped']}",
             "", "## Per-tier edge (mean bp/fill)", "",
             "| tier | segment | n_fills | fill_rate | edge bp | CI | saved bp | as bp | h bp | sleeve IR |",
             "|---|---|---|---|---|---|---|---|---|---|",
             ]
    for s in payload["stats"]:
        lines.append(
            f"| {s['tier']} | {s['segment']} | {s['n_fills']} | {s['fill_rate']} | "
            f"{s['edge_bp_mean']} | {s['edge_bp_dayblock_ci']} | {s['saved_bp_mean']} | "
            f"{s['as_bp_mean']} | {s['h_bp_mean']} | {s['sleeve_ir_mo']} |")
    lines += ["", "## Gate (wide tier)", "- bits:", "- " + "; ".join(
        f"`{k}`={v}" for k, v in payload["gate"]["bits"].items()),
        f"- verdict: **{payload['gate']['verdict']}**",
        f"- ir_equiv_lowturn(train) = {payload['gate']['ir_equiv_lowturn_train']}",
        "", payload.get("note", "")]
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = _parse_args()
    cfg: PassiveFillConfig = PassiveFillConfig.from_yaml(args.config)
    if args.bootstrap_b:
        cfg.bootstrap_b = args.bootstrap_b
    shares_root = Path(cfg.shares_candles_root)
    fut_root = Path(cfg.futures_candles_root)

    # --- 1. universe ---------------------------------------------------------
    shares = universe = sorted(
        d.name for d in shares_root.iterdir() if d.is_dir())
    fil_named = universe_names(str(shares_root), cfg.coverage_min,
                               cfg.coverage_min_bars)
    share_names = sorted(fil_named)
    if args.names_limit:
        share_names = share_names[: args.names_limit]
    universe_coverage = {n: coverage_of(n, str(shares_root),
                                        cfg.coverage_min_bars)
                         for n in share_names}

    fut_names: list[str] = []
    if args.futures:
        fut_names = sorted(d.name for d in fut_root.iterdir() if d.is_dir())
        if args.futures_limit:
            fut_names = fut_names[: args.futures_limit]

    # --- 2. union day grid + split ------------------------------------------
    union_days = _collect_share_days(shares_root, share_names)
    split = split_on_days(union_days, cfg.val_frac, 0.15)

    # --- 3. measure shares ----------------------------------------------------
    share_res: list[dict] = []
    for name in share_names:
        p = shares_root / name / "1m.parquet"
        if not p.exists():
            continue
        share_res.append(_simulate_one(p, cfg, split, "share"))

    # tiers by train-median PIT h
    meds = _names_medians(share_res, [n for n in share_names
                                      if (shares_root / n / "1m.parquet").exists()])
    tiers = assign_tiers(meds)

    # --- 4. measure futures (report-only) -------------------------------------
    fut_res: list[dict] = []
    for name in fut_names:
        p = fut_root / name / "1m.parquet"
        if not p.exists():
            continue
        fut_res.append(_simulate_one(p, cfg, split, "futures"))

    # --- 5. aggregate per (tier, segment) --------------------------------------
    by_tier: dict[str, list[dict]] = {t: [] for t in ("narrow", "mid", "wide")}
    n_none_tier = 0
    for r, n in zip(share_res, [x for x in share_names
                                if (shares_root / x / "1m.parquet").exists()]):
        t = tiers[n]
        if t in by_tier:
            by_tier[t].append(r)
        else:
            n_none_tier += 1

    stats: list[dict] = []
    for t in ("narrow", "mid", "wide"):
        for seg in ("train", "val"):
            stats.append(tier_stats(t, seg, by_tier[t], cfg).as_payload())
    if fut_res:
        for seg in ("train", "val"):
            s = tier_stats("futures", seg, fut_res, cfg).as_payload()
            s["tier"] = "futures"
            stats.append(s)

    wide_tr = tier_stats("wide", "train", by_tier["wide"], cfg)
    wide_va = tier_stats("wide", "val", by_tier["wide"], cfg)
    gate = evaluate_gate(wide_tr, wide_va, cfg)

    ir_eq = (ir_equiv_lowturn(wide_tr.edge_bp_mean, cfg)
             if np.isfinite(wide_tr.edge_bp_mean) else None)

    run_id = args.run_id or make_run_id()
    payload: dict = {
        "run_id": run_id,
        "git_sha": repo_git_sha(),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "canonical": bool(args.canonical),
        "report_kind": "passive-fill-F3",
        "config": cfg.model_dump(),
        "universe": {
            "coverage_min": cfg.coverage_min,
            "n_shares_selected": len(share_names),
            "n_shares_total": len(universe),
            "n_futures": len(fut_names),
            "n_tier_none_excluded": int(n_none_tier),
            "share_coverage": {k: round(v, 4)
                               for k, v in sorted(universe_coverage.items())},
        },
        "split": split.as_payload(),
        "stats": stats,
        "gate": {
            "bits": gate.bits,
            "verdict": gate.verdict,
            "wide_train_edge_bp": (round(wide_tr.edge_bp_mean, 6)
                                   if np.isfinite(wide_tr.edge_bp_mean) else None),
            "wide_val_edge_bp": (round(wide_va.edge_bp_mean, 6)
                                 if np.isfinite(wide_va.edge_bp_mean) else None),
            "wide_train_n": int(wide_tr.n_fills),
            "wide_val_n": int(wide_va.n_fills),
            "wide_train_ci": ([round(wide_tr.edge_bp_ci[0], 6),
                               round(wide_tr.edge_bp_ci[1], 6)]
                              if wide_tr.edge_bp_ci else None),
            "wide_val_ci": ([round(wide_va.edge_bp_ci[0], 6),
                             round(wide_va.edge_bp_ci[1], 6)]
                            if wide_va.edge_bp_ci else None),
            "ir_equiv_lowturn_train": round(ir_eq, 6) if ir_eq is not None else None,
            "lowturn_anchor": {
                "turnover_units": cfg.lowturn_turnover_units,
                "sigma_pct_mo": cfg.lowturn_sigma_pct_mo,
                "grossIR": round(cfg.lowturn_gross_pct_mo if hasattr(cfg, "lowturn_gross_pct_mo") else 0.3451, 6),
            },
        },
        "audit": {
            "n_test_days_never_loaded": int(split.n_test),
            "n_test_day_bars_dropped": int(
                sum(r["n_test_bars_dropped"] for r in share_res)
                + sum(r["n_test_bars_dropped"] for r in fut_res)),
            "note": "test day bars filtered at read (begin.date() < test_start); "
                    "never enter simulation or statistics",
        },
        "note": ("R4 passive execution (PLAN §4.4/§5 F3). Gate on the wide tier "
                 "(names with the widest PIT half-spreads). Futures/narrow/mid "
                 "report-only. corr-to-F2 and book level IR are measured at wave F2; "
                 "standalone sleeve IR reported as fill-level income only."),
    }

    stable = {k: v for k, v in payload.items() if k not in _META_KEYS}
    payload["deterministic_payload_sha256"] = hashlib.sha256(
        json.dumps(stable, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    if args.report:
        report = Path(args.report)
    elif args.canonical:
        report = Path(REPORT_BASE + ".json")
    else:
        report = Path(f"{REPORT_BASE}-{run_id}.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    _write_md(report.with_suffix(".md"), payload)

    print(f"F3 passive-fill -> {report}  (verdict={gate.verdict})")
    print(f"wide tier: train edge={payload['gate']['wide_train_edge_bp']} bp "
          f"(n={payload['gate']['wide_train_n']}), "
          f"val edge={payload['gate']['wide_val_edge_bp']} bp (n={payload['gate']['wide_val_n']})")
    print(f"universe: {len(share_names)} shares / {len(fut_names)} futures; "
          f"split {split.n_train}/{split.n_val}/{split.n_test} days "
          f"(val_start {split.val_start}, test_start {split.test_start})")
    print(f"test never loaded: {payload['audit']['n_test_days_never_loaded']} days, "
          f"{payload['audit']['n_test_day_bars_dropped']} bars dropped")
    print(f"payload sha = {payload['deterministic_payload_sha256']}")


if __name__ == "__main__":
    main()
