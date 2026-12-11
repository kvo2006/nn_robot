"""F0 forced-flow CLI (PLAN-20261211i, wave F0, ADR-0032).

Runs the whole F0 stage (CPU-only, numpy/pandas):

  1. budget reproduction -- 784 train/val events -> 767 after the
     ``(secid, d_ex)`` dedup; quintile table asserror vs
     ``reports/plan-ev-budget-20261111.json`` (Q5 R 0.7892 / hit 0.7338,
     tolerance +/-0.02R);
  2. matched controls (same secid / calendar month / weekday, non-event days,
     sigma +/-20 %, turnover +/-50 %) -> residual ``y`` in R units + factor
     kill branch (ordinary short-z of the same names >= 0.5 -> M1b);
  3. sigma-selection: per-event E1 cost -> ``cost_R``, how many <= 0.069;
  4. ``EV_max`` at the ideal geometry (closed-form first-passage, oracle
     ceiling) -> ``n(EV_max >= 0.72)`` rate/month;
  gate + decision-tree branch (plan 8) and the F0 verdict.

Persists every intermediate frame under ``data/processed/ff_f0/<run_id>/`` so
F1 (auction cost model) and F3 (structural model) can reuse the matched
controls / residual / EV_max frame without recomputing the 1m halves.

Determinism contract: no RNG on the residual; the only RNG is the seeded
day-block/quintile bootstrap (``rng_seed``).  Two runs give a byte-identical
payload modulo run_id / git_sha / generated_utc; ``payload_sha256`` is the
stable fingerprint (volatile fields excluded) for the A1 byte-repro.

Run ONLY through ``scripts/run.ps1`` (PATH 'python' is a foreign venv):
    .\\scripts\\run.ps1 scripts\\ff_f0.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from nn_robot.data.event_controls import F0Config, F0_VERSION, compute_controls
from nn_robot.data.ingest import make_run_id
from nn_robot.data.transport import PROJECT_ROOT, repo_git_sha, sha256_file

# keys excluded from the stable payload fingerprint (run-variant metadata)
_VOLATILE = {"run_id", "git_sha", "generated_utc", "payload_sha256", "frames"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="F0 forced-flow (controls/residual/EV_max)")
    ap.add_argument("--config", default="configs/forced_flow.yaml")
    ap.add_argument("--report", default=None,
                    help="output JSON report; default reports/ff-f0-<run_id>.json")
    ap.add_argument("--data-root", default="data/processed/ff_f0",
                    help="persist root for the F0 frames (per run_id)")
    return ap.parse_args()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def stable_payload_sha(payload: dict) -> str:
    """SHA256 of the report with run-variant/volatile keys excluded (A1 repro)."""
    core = {k: v for k, v in payload.items() if k not in _VOLATILE}
    blob = json.dumps(core, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def write_md(path: Path, p: dict) -> None:
    L: list[str] = [f"# F0 forced-flow — {p['run_id']}", "",
                    f"- **verdict**: `{p['verdict']}`",
                    f"- **branch**: `{p['decision_tree']['branch']}`",
                    f"- **ledger_version**: `{p['ledger_version']}`",
                    f"- **git_sha** {p['git_sha']} / generated {p['generated_utc']}",
                    f"- **GPU**: {p['gpu']} (F0 is CPU numpy/pandas)",
                    f"- **payload_sha256** `{p['payload_sha256']}`", ""]

    c = p["counts"]
    L += ["## Шаг 1 — канон бюджета (784 -> 767)",
          f"- n_raw={c['n_raw']}, n_trainval={c['n_trainval']}, "
          f"n_dedup={c['n_dedup']} (tv seg {c['tv_seg_counts']})",
          f"- n_months={p['n_months']}, rate={round(c['n_dedup'] / p['n_months'], 2)}/мес",
          f"- **step1 pass**: `{p['reproduction']['pass']}` "
          f"(issues={len(p['reproduction']['issues'])})", ""]
    r = p["reproduction"]
    q5 = r["q5"]
    L += ["| поле | computed | canonical | tolerance |",
          "|---|---|---|---|"]
    for it in r["issues"]:
        L.append(f"| {it['field']} | {it['computed']} | {it['canonical']} "
                 f"| {it['tolerance']} |")
    L += ["", "Q5 (top-20 % by dyield rank): "
          f"n={q5['n']}, R={q5['R_gross']} CI{q5['R_ci95']}, "
          f"hit={q5['hit']}, yield={q5['dyield_mean_pct']}%, "
          f"rate={q5['rate_per_month']}/мес", ""]

    rg = p["residual"]
    L += ["## Шаг 2 — matched controls + остаток y (§4.1)",
          f"- matched {rg['n_matched']}/{p['counts']['n_dedup']}, "
          f"unmatched {rg['n_unmatched']}; "
          f"ctrl-days/event median={rg['ctrl_days_per_event_median']}",
          f"- Q5 y mean **{rg['q5_y_mean']}** CI{rg['q5_y_ci95']} "
          f"(LB {rg['q5_y_lb']}, n {rg['q5_y_n']}, days {rg['q5_y_n_days']})",
          f"- all y mean {rg['all_y_mean']} CI{rg['all_y_ci95']}",
          f"- q5 point>=0.30: {rg['q5_y_point_ge_030']}; LB>0: {rg['q5_y_lb_gt_0']}",
          f"- factor-kill: mean_z={rg['factor']['mean_z']} "
          f"(n_ctrl_days {rg['factor']['n_ctrl_days']}, hit {rg['factor']['hit_short']}, "
          f"threshold {rg['factor']['kill_threshold']}) -> "
          f"factor={rg['factor']['factor']}", ""]

    ss = p["sigma_selection"]
    L += ["## Шаг 3 — σ-селекция (cost_R, E1-схема)",
          f"- n_costed {ss['n_costed']}/{ss['n_events']} (h-coverage {ss['h_coverage']}); "
          f"gaps {ss['gaps']['n_names_without_pit_half']}",
          f"- cost_R mean={ss['cost_R']['mean']} median={ss['cost_R']['median']} "
          f"p95={ss['cost_R']['p95']}",
          f"- **n cost_R <= {ss['cost_threshold_sigma']}**: "
          f"{ss['n_cost_R_le_threshold']} ({ss['rate_per_month_le_threshold']}/мес)",
          f"- σ-ярусы (0.01-0.015/0.015-0.02/0.02-0.03): {ss['sigma_tiers_by_count']}; "
          f"σ>=2 %: n {ss['n_sigma_ge_2pct']} cost_R<=thr "
          f"{ss['cost_R_le_threshold_sigma_ge_2pct']}", ""]

    evm = p["ev_max_ceiling"]
    L += ["## Шаг 4 — EV_max (идеальная геометрия, §4.2 oracle)",
          f"- EV_max median={evm['EV_max']['median']} p90={evm['EV_max']['p90']} "
          f"(n {evm['n_with_residual_and_cost']})",
          f"- **n EV_max>={evm['ev_target']}**: {evm['n_events_EV_max_ge_target']} "
          f"= {evm['rate_per_month_ge_target']}/мес (target {evm['rate_target_per_month']}) "
          f"-> tail_ok={evm['tail_ok']}",
          f"- Q5 subset: n {evm['q5_subset']['n']}, EV finite {evm['q5_subset']['n_ev_finite']}, "
          f"n >={evm['ev_target']} {evm['q5_subset']['n_EV_max_ge_target']}", ""]

    dt = p["decision_tree"]
    L += ["## Дерево решений (§8)",
          f"- step1_reprod_ok {dt['step1_reprod_ok']}; "
          f"q5_y>=0.30 & LB>0 {dt['q5_y_ge_030_lb_gt_0']}; "
          f"n(EV_max>=0.72)/мес>=6 {dt['n_ev_max_ge_072_per_month_ge_6']}",
          f"- factor_kill {dt['factor_kill']} -> **branch {dt['branch']}**", ""]
    ab = p["audit_bits"]
    L += ["## Audit",
          f"- n_test_events_read_but_never_used = {ab['n_test_events_read_but_never_used']}",
          f"- n_test_days_used_as_control_exclusion = "
          f"{ab['n_test_days_used_as_control_exclusion']}",
          f"- test_events_in_report_aggregates = {ab['test_events_in_report_aggregates']}",
          "", "## Артефакты"]
    for name, meta in p.get("frames", {}).items():
        L.append(f"- {name}.parquet: `{meta['path']}` (sha {meta['sha256'][:16]}, "
                 f"rows {meta['rows']})")
    path.write_text("\n".join(L), encoding="utf-8")


def print_summary(p: dict) -> None:
    r = p["reproduction"]
    print(f"F0 v{p['ledger_version']} run_id={p['run_id']} gpu={p['gpu']}")
    print(f"step1: n_dedup {p['counts']['n_dedup']} / Q5 R {r['q5']['R_gross']} "
          f"/ hit {r['q5']['hit']}  pass={r['pass']}")
    rg = p["residual"]
    print(f"controls: matched {rg['n_matched']}; Q5 y mean {rg['q5_y_mean']} "
          f"CI{rg['q5_y_ci95']} lb {rg['q5_y_lb']}; all y {rg['all_y_mean']}")
    print(f"factor: mean_z {rg['factor']['mean_z']} -> {rg['factor']['factor']}")
    ss = p["sigma_selection"]
    print(f"cost: n_costed {ss['n_costed']}; cost_R median {ss['cost_R']['median']}; "
          f"n<=thr {ss['n_cost_R_le_threshold']} ({ss['rate_per_month_le_threshold']}/мес)")
    evm = p["ev_max_ceiling"]
    print(f"ev_max: n>={evm['ev_target']} {evm['n_events_EV_max_ge_target']} "
          f"({evm['rate_per_month_ge_target']}/мес, target {evm['rate_target_per_month']}) "
          f"tail_ok={evm['tail_ok']}")
    dt = p["decision_tree"]
    print(f"gate: q5_y_gate {dt['q5_y_ge_030_lb_gt_0']} / ev_gate "
          f"{dt['n_ev_max_ge_072_per_month_ge_6']} -> branch {dt['branch']}")
    print(f"audit: test_read_never_used={p['audit_bits']['n_test_events_read_but_never_used']}, "
          f"test_days_as_exclusion={p['audit_bits']['n_test_days_used_as_control_exclusion']}")
    print(f"verdict={p['verdict']}  payload_sha256={p['payload_sha256'][:16]}")


def main() -> None:
    args = parse_args()
    cfg = F0Config.from_yaml(args.config)
    report, frames = compute_controls(cfg)

    run_id = make_run_id()
    root = PROJECT_ROOT
    out_dir = root / args.data_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # persist frames (F1/F3 reusable inputs) + manifest
    frame_meta: dict[str, dict] = {}
    for name in ("events", "tv", "ev", "controls_by_event", "controls_long",
                 "residual", "ev_max"):
        df = frames[name]
        path = out_dir / f"{name}.parquet"
        df.to_parquet(path, index=False)
        frame_meta[name] = {
            "path": path.as_posix(),
            "sha256": sha256_bytes(path.read_bytes()),
            "rows": int(len(df)),
        }

    git_sha = repo_git_sha()
    now = datetime.now(timezone.utc).isoformat()
    payload: dict = {
        "run_id": run_id,
        "git_sha": git_sha,
        "generated_utc": now,
        "ledger_version": F0_VERSION,
        "gpu": "CPU",  # F0 stages are numpy/pandas; GPU enters at F3
        "configs": {
            "f0": cfg.model_dump(),
            "events_config": cfg.events_config,
            "panel": cfg.panel,
            "shares_candles_root": cfg.shares_candles_root,
            "budget_report": cfg.budget_report,
            "panel_sha256": sha256_file(root / cfg.panel),
        },
        "frames": frame_meta,
        **{k: v for k, v in report.items()},
    }
    payload["payload_sha256"] = stable_payload_sha(payload)

    rpt = root / (args.report or f"reports/ff-f0-{run_id}.json")
    rpt.parent.mkdir(parents=True, exist_ok=True)
    rpt.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    write_md(rpt.with_suffix(".md"), payload)

    man = {
        "run_id": run_id,
        "git_sha": git_sha,
        "generated_utc": now,
        "ledger_version": F0_VERSION,
        "gpu": "CPU",
        "verdict": payload["verdict"],
        "branch": payload["decision_tree"]["branch"],
        "payload_sha256": payload["payload_sha256"],
        "frames": {k: v["sha256"] for k, v in frame_meta.items()},
        "inputs": {
            "dividends": cfg.is_dividends_ref() if hasattr(cfg, "is_dividends_ref")
            else cfg.events_config,
            "panel": cfg.panel,
            "panel_sha256": sha256_file(root / cfg.panel),
            "budget_report": cfg.budget_report,
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")

    print_summary(payload)
    print(f"report -> {rpt}  (verdict={payload['verdict']}, "
          f"payload_sha {payload['payload_sha256'][:16]})")
    print(f"frames -> {out_dir.as_posix()}")


if __name__ == "__main__":
    main()
