"""S0 judge CLI (IC-first, PLAN-20261208e): xsec_eval_baseline as a production
instrument for the quadruple.

Usage:
    .\\scripts\\run.ps1 scripts\\xsec_eval.py --signal lowturn --signal lowrange \
        --hold 5 --cost 0.0007 --report reports/xsec-eval-S0.json

What it does:
  1. load configs/xsec_eval.yaml (defaults) + CLI overrides;
  2. load the frozen panel once, build the wide judge inputs
     (test segment read from disk but NEVER enters a statistic);
  3. run the judge for the requested signals (train+val only);
  4. diff vs the canonical baseline report (reports/xsec-s0-baseline.json)
     within the PROMPT tolerances and run the lowrange anti-test;
  5. write reports/xsec-eval-<id>.{json,md} and print the summary table.

Deterministic: pure compute, no RNG; two runs with identical inputs produce a
byte-identical JSON modulo run-id / git sha / generated_utc.  The judge itself
never reads ``fwd_ret_*`` and never censor returns; ``bad_event`` stays a flag
(RULES §9 / PROMPT §S0).

Scroll of the wave report (PROMPT §11):
    ВОЛНА: S0
    СДЕЛАНО: src/nn_robot/data/xsec_eval.py, scripts/xsec_eval.py,
             configs/xsec_eval.yaml, tests/test_xsec_eval.py,
             docs/architecture/xsec-eval.md, docs/experiments/EXP-20261208-003-...
    ЭТАЛОН: rankIC +0.0241/+0.0341; net Sh +0.110/+0.144; turn 0.316/0.306
            (канон reports/xsec-s0-baseline.json, рецепт identical)
    ТЕСТЫ: <N> passed, exit 0
    ВЕРДИКТ: PASS / FAIL по критерию |ΔIC|<=0.0005, |ΔSharpe|<=0.005, |Δturn|<=0.002
    СЛЕДУЮЩИЙ ШАГ: S2a (ранговый буфер 0.25-0.75, EWMA 3-5d, hold 10-15)
    COMMIT: <sha>
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from nn_robot.data.ingest import make_run_id
from nn_robot.data.transport import repo_git_sha
from nn_robot.data.xsec_eval import (XsecJudgeConfig, anti_test,
                                     build_judge_frames, diff_vs_baseline,
                                     judge_report, lowrange_signal,
                                     lowturn_signal)

# signal name -> builder (wide frames from build_judge_frames)
SIGNAL_BUILDERS = {"lowturn": (lambda f, c: lowturn_signal(
                       f["value"], c.value_window, c.value_min_periods)),
                   "lowrange": (lambda f, c: lowrange_signal(
                       f["high"], f["low"], c.range_window, c.range_min_periods))}


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="S0 judge (quadruple) on the frozen panel")
    ap.add_argument("--config", default="configs/xsec_eval.yaml")
    ap.add_argument("--panel", default=None, help="override frozen panel path")
    ap.add_argument("--signal", action="append", default=None,
                    help="signal name (repeatable); default: from config")
    ap.add_argument("--hold", type=int, default=None, help="override hold (tranches)")
    ap.add_argument("--cost", type=float, default=None, help="override one-way cost")
    ap.add_argument("--baseline", default=None,
                    help="baseline report for diffing (default: from config; "
                         "--baseline none to disable)")
    ap.add_argument("--report", default=None,
                    help="output JSON report (default reports/xsec-eval-<id>.json)")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = XsecJudgeConfig.from_yaml(args.config)
    if args.panel is not None:
        cfg.panel = args.panel
    if args.hold is not None:
        cfg.hold = args.hold
    if args.cost is not None:
        cfg.cost_one_way = args.cost
    names = list(args.signal) if args.signal else list(cfg.signals)
    unknown = [n for n in names if n not in SIGNAL_BUILDERS]
    if unknown:
        raise ValueError(f"unknown signals {unknown}; known: {sorted(SIGNAL_BUILDERS)}")

    frames = build_judge_frames(cfg.panel, cfg)
    signals = {n: SIGNAL_BUILDERS[n](frames, cfg) for n in names}
    meta, results = judge_report(cfg, frames, signals)

    run_id = make_run_id()
    payload: dict = {
        "run_id": run_id,
        "git_sha": repo_git_sha(),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        **meta, "signals": results,
    }

    baseline_path = args.baseline if args.baseline is not None else cfg.baseline_report
    diffs: dict = {}
    baseline_ok: bool | None = None
    if baseline_path and str(baseline_path).lower() != "none" and Path(baseline_path).exists():
        baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
        diffs, baseline_ok = diff_vs_baseline(results, baseline, cfg.tolerance)
        payload["baseline_report"] = str(baseline_path)
        payload["baseline_ok"] = bool(baseline_ok)
    payload["diffs_vs_baseline"] = diffs

    at = anti_test(results)
    payload["anti_test"] = at
    payload["verdict"] = ("PASS" if baseline_ok and at.get("pass")
                          else "FAIL")

    report = Path(args.report if args.report else f"reports/xsec-eval-{run_id}.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    _write_md(report.with_suffix(".md"), payload)
    _print_table(payload)
    print(f"report -> {report}  (verdict={payload['verdict']})")


def _print_table(payload: dict) -> None:
    print(f"panel={payload['panel']}  hold={payload['hold']}  "
          f"cost_one_way={payload['cost_one_way']}  train_end={payload['train_end']}")
    hdr = ("signal", "seg", "rankIC", "t", "mono", "gross bps/d", "turn/d",
           "net Sh", "net %/mo", "down/up bps")
    print("%-10s %-6s %8s %6s %6s %12s %7s %7s %8s %14s" % hdr)
    for name, per_seg in payload["signals"].items():
        for segment, st in per_seg.items():
            print("%-10s %-6s %+8.4f %+6.2f %+6.3f %+12.2f %7.4f %+7.3f %+8.3f %+6.1f/%+6.1f" % (
                name, segment, st["rank_ic"], st["rank_ic_t"], st["monotonicity"],
                st["gross_bps_day"], st["turnover_day"], st["net_sharpe_mo"],
                st["net_mean_pct_mo"], st["pnl_bps_down"], st["pnl_bps_up"]))


def _write_md(path: Path, payload: dict) -> None:
    lines = [f"# xsec-eval {payload['run_id']}", "",
             f"- **verdict**: `{payload['verdict']}`",
             f"- **panel**: `{payload['panel']}`",
             f"- **hold**={payload['hold']} **cost_one_way**={payload['cost_one_way']} "
             f"**train_end**={payload['train_end']}",
             f"- **git_sha** {payload['git_sha']} / generated {payload['generated_utc']}",
             f"- **test read but never used days**: {payload['n_test_days_read_but_never_used']}",
             ""]
    lines.append("| signal | seg | rankIC | t | mono | gross bps/d | turn/d | "
                 "net Sh | net %/mo | down/up bps |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for name, per_seg in payload["signals"].items():
        for segment, st in per_seg.items():
            lines.append("| %s | %s | %+.4f | %+.2f | %+.3f | %+.2f | %.4f | %+.3f | "
                         "%+.3f | %+.1f/%+.1f |" % (
                             name, segment, st["rank_ic"], st["rank_ic_t"],
                             st["monotonicity"], st["gross_bps_day"],
                             st["turnover_day"], st["net_sharpe_mo"],
                             st["net_mean_pct_mo"], st["pnl_bps_down"],
                             st["pnl_bps_up"]))
    lines.append("")
    lines.append("## rank-IC by year (знак по каждому году)")
    lines.append("| signal | seg | year | ic | t | days |")
    lines.append("|---|---|---|---|---|---|")
    for name, per_seg in payload["signals"].items():
        for segment, st in per_seg.items():
            for yy, v in st.get("rank_ic_by_year", {}).items():
                t = v["t"] if v["t"] is not None else "n/a"
                lines.append("| %s | %s | %d | %+.4f | %s | %d |" %
                             (name, segment, yy, v["ic"], t, v["days"]))
    at = payload.get("anti_test", {})
    lines += ["", "## anti-test (lowrange = ставка на падение рынка)",
              f"- lowrange train monotonicity **{at.get('lowrange_train_monotonicity')}** "
              f"(треб < −0.5), down/up {at.get('lowrange_train_pnl_down_bps')}/"
              f"{at.get('lowrange_train_pnl_up_bps')} bps (треб flip)",
              f"- **anti-test pass**: `{at.get('pass')}`"]
    if payload.get("diffs_vs_baseline"):
        lines += ["", "## diff vs baseline (канон)", "| signal | seg | metric | diff |"]
        lines.append("|---|---|---|---|")
        for name, per_seg in payload["diffs_vs_baseline"].items():
            for segment, d in per_seg.items():
                for k in ("rank_ic", "rank_ic_t", "monotonicity", "gross_bps_day",
                          "turnover_day", "net_sharpe_mo", "net_mean_pct_mo",
                          "pnl_bps_down", "pnl_bps_up"):
                    if d.get(k) is not None:
                        lines.append("| %s | %s | %s | %+.6f |" % (name, segment, k, d[k]))
                lines.append("| %s | %s | monthly_series_equal | %s |" %
                             (name, segment, d["net_pct_mo_plain_equal"]))
                lines.append("| %s | %s | month_labels_equal | %s |" %
                             (name, segment, d["month_labels_equal"]))
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
