"""E0 событийный леджер CLI (PLAN-20261210h, event-first).

    .\\scripts\\run.ps1 scripts\\events_ledger.py --stage all

Что делает:
  1. грузит frozen dividend-lake (T-Invest PIT) + frozen xsec-панель;
  2. строит события ex-date (экс-дата = следующий торговый день после
     `last_buy_date`, каноническая семантика verify5c) и маскирует
     seg∈{train,val} ДО любой агрегации (audit-бит);
  3. считает канонические статистики: квинтили по yield (R/hit по сегментам,
     bootstrap CI), all, Spearman, placebo 500 перестановок;
  4. аудит дубликатов (co-clearing vs истинный дубль лейка) и календарные
     заглушки (BLOCKED-for-data);
  5. пишет `data/processed/events/<run>/events.parquet` + manifest,
     `reports/events-E0.{json,md}`;
  6. reconcile field-for-field против committed
     `reports/verify-events-LPNET-20261210.json` (fail-closed) -> verdict.

Детерминизм: фиксированный seed / порядок розыгрыша RNG (bootstrap по квинтилям
q0..q4, затем placebo); события НЕ сортируются (канонический row-order = порядок
лейка, от него зависят index-based bootstrap draws). Два прогона -> байт-идентичный
payload modulo run_id / git_sha / generated_utc.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from nn_robot.data.events import EventsConfig, compute_events
from nn_robot.data.ingest import make_run_id
from nn_robot.data.transport import PROJECT_ROOT, repo_git_sha, sha256_file


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="E0 event ledger (dividend ex-dates)")
    ap.add_argument("--config", default="configs/events.yaml")
    ap.add_argument("--stage", default="all",
                    help="stage selector (only 'all' implemented for E0)")
    ap.add_argument("--report", default="reports/events-E0.json",
                    help="output JSON report (default reports/events-E0.json)")
    ap.add_argument("--data-root", default="data/processed/events",
                    help="root for events.parquet + manifest")
    return ap.parse_args()


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    args = _parse_args()
    cfg = EventsConfig.from_yaml(args.config)

    report, events, tv = compute_events(cfg)

    run_id = make_run_id()
    root = PROJECT_ROOT

    # persist ledger (+ manifest) -- all segments kept (E1 masks its own
    # train/val window); E0 report aggregates train/val only (audit bit).
    out_dir = Path(args.data_root) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    ev_path = out_dir / "events.parquet"
    events.to_parquet(ev_path, index=False)
    ev_sha = _sha256_bytes(ev_path.read_bytes())
    run_json = {
        "run_id": run_id,
        "git_sha": repo_git_sha(),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "ledger_version": report["ledger_version"],
        "files": {"events.parquet": {"path": (Path(args.data_root) / run_id
                                              / "events.parquet").as_posix(),
                                     "sha256": ev_sha,
                                     "rows": int(len(events))}},
        "inputs": {
            "dividends": cfg.dividends,
            "dividends_sha256": sha256_file(root / cfg.dividends),
            "panel": cfg.panel,
            "panel_sha256": sha256_file(root / cfg.panel),
            "canonical_report": cfg.canonical_report,
        },
        "n_raw_events": report["n_raw_events"],
        "n_trainval": report["n_trainval"],
        "seg_counts": report["raw_seg_counts"],
        "verdict": report["verdict"],
    }
    man_path = out_dir / "manifest.json"
    man_path.write_text(json.dumps(run_json, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    man_sha = _sha256_bytes(man_path.read_bytes())

    payload: dict = {
        "run_id": run_id,
        "git_sha": repo_git_sha(),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "ledger_version": report["ledger_version"],
        "dividends": cfg.dividends,
        "panel": cfg.panel,
        "canonical_report": cfg.canonical_report,
        "yield_filter": report["yield_filter"],
        "artifacts": {
            "events.parquet": (Path(args.data_root) / run_id
                               / "events.parquet").as_posix(),
            "events_parquet_sha256": ev_sha,
            "manifest.json": (Path(args.data_root) / run_id
                              / "manifest.json").as_posix(),
            "manifest_sha256": man_sha,
        },
        **{k: report[k] for k in report if k != "yield_filter"},
    }

    rpt = Path(args.report)
    rpt.parent.mkdir(parents=True, exist_ok=True)
    rpt.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    _write_md(rpt.with_suffix(".md"), payload)
    _print_summary(payload)
    print(f"report -> {rpt}  (verdict={payload['verdict']})")
    print(f"ledger -> {(Path(args.data_root) / run_id).as_posix()}  "
          f"sha {ev_sha[:16]}  manifest {man_sha[:16]}")


def _print_summary(p: dict) -> None:
    print(f"events ledger v{p['ledger_version']}  run_id={p['run_id']}")
    print(f"n_raw_events={p['n_raw_events']} "
          f"raw_seg={p['raw_seg_counts']} tv={p['tv_seg_counts']}")
    a = p["all"]
    print(f"all: R {a['R']} hit {a['hit']} (train {a['R_train']}/{a['hit_train']}, "
          f"val {a['R_val']}/{a['hit_val']})  spearman {p['spearman']}")
    q4 = p["quintiles"][4]
    # (in-memory keys are int 0..n-1; the JSON file serializes them as "0".."4")
    print(f"Q5: n {q4['n']} yield {q4['yield_pct']}% R {q4['R']} "
          f"{q4['R_ci95']} hit {q4['hit']} (train {q4['hit_train']}, "
          f"val {q4['hit_val']})")
    pb = p["placebo_top"]
    print(f"placebo: real {pb['real']} mean {pb['mean']} q95 {pb['q95']} "
          f"p_real_ge {pb['p_real_ge']}")
    print(f"dupe: raw {p['dupe_audit']['n_dupe_groups_raw']} / "
          f"trainval {p['dupe_audit']['n_dupe_groups_trainval']} / "
          f"co-clearing {p['dupe_audit']['n_distinct_co_clearing']} / "
          f"true-dup {p['dupe_audit']['n_true_lake_dup']}")
    ab = p["audit_bits"]
    print(f"audit: test_events_read_but_never_used="
          f"{ab['n_test_events_read_but_never_used']} "
          f"(after filter {ab['n_test_events_after_yield_filter']}); "
          f"aggregates {ab['test_events_in_report_aggregates']}")
    rc = p["canonical_reconcile"]
    print(f"reconcile(canonical {rc['canonical_path']}): pass={rc['pass']} "
          f"issues={len(rc['issues'])}")


def _write_md(path: Path, p: dict) -> None:
    L: list[str] = [f"# E0 событийный леджер — {p['run_id']}", "",
                    f"- **verdict**: `{p['verdict']}`",
                    f"- **ledger_version**: `{p['ledger_version']}`",
                    f"- **git_sha** {p['git_sha']} / generated {p['generated_utc']}",
                    f"- **inputs**: dividends `{p['dividends']}`, panel `{p['panel']}`",
                    f"- **canonical**: `{p['canonical_report']}` "
                    f"(reconcile pass={p['canonical_reconcile']['pass']}, "
                    f"issues={len(p['canonical_reconcile']['issues'])})", ""]
    L += ["## Вселенная",
          f"- n_raw_events = **{p['n_raw_events']}** "
          f"(raw seg {p['raw_seg_counts']})",
          f"- mask BEFORE aggregation: tv = **{p['n_trainval']}** "
          f"({p['tv_seg_counts']})",
          f"- n_unique_secid (tv) = {p['n_unique_secid_trainval']}",
          f"- mean gap at d_ex = {p['mean_gap_pct']} %; "
          f"mean dyield = {p['mean_dyield_pct']} %", ""]
    L += ["## Квинтили yield (train/val only)",
          "| q | n | yield % | R | CI95 | hit | R_train | R_val | "
          "hit_train | hit_val |", "|---|---|---|---|---|---|---|---|---|---|"]
    for qk in sorted(p["quintiles"], key=int):
        q = p["quintiles"][qk]
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            int(qk) + 1, q["n"], q["yield_pct"], q["R"],
            q["R_ci95"], q["hit"], q["R_train"], q["R_val"],
            q["hit_train"], q["hit_val"]))
    a = p["all"]
    L += ["", "## All (train/val)",
          f"- R **{a['R']}** / hit **{a['hit']}**  "
          f"(train {a['R_train']}/{a['hit_train']}, val {a['R_val']}/{a['hit_val']})",
          f"- Spearman(dyield, R) = **{p['spearman']}**",
          f"- placebo: real {p['placebo_top']['real']} vs mean "
          f"{p['placebo_top']['mean']} / q95 {p['placebo_top']['q95']} / "
          f"p_real_ge **{p['placebo_top']['p_real_ge']}**", ""]
    yf = p["yield_filter"]
    L += ["## Yield-фильтр (артефактов)",
          f"- bounds {yf['yield_min']} < yield < {yf['yield_max']}: "
          f"pre {yf['n_pre_filter_trainval']} -> dropped {yf['n_dropped']} "
          f"(<=min {yf['n_dropped_le_min']}, >=max {yf['n_dropped_ge_max']})", ""]
    du = p["dupe_audit"]
    L += ["## Аудит дубликатов",
          f"- (secid,d_ex) groups: raw {du['n_dupe_groups_raw']} / "
          f"trainval {du['n_dupe_groups_trainval']}; co-clearing "
          f"{du['n_distinct_co_clearing']}; true lake dup "
          f"{du['n_true_lake_dup']}",
          f"- note: {du['note']}", ""]
    cb = p["calendars"]
    L += ["## Календарные заглушки",
          f"- rebalance: {cb['rebalance']['status']} "
          f"({cb['rebalance']['n_events']})",
          f"- expiry: {cb['expiry']['status']} ({cb['expiry']['n_events']})", ""]
    ab = p["audit_bits"]
    L += ["## Audit (quarantine test)",
          f"- n_test_events_read_but_never_used = "
          f"{ab['n_test_events_read_but_never_used']} "
          f"(after yield filter {ab['n_test_events_after_yield_filter']})",
          f"- test_events_in_report_aggregates = "
          f"{ab['test_events_in_report_aggregates']}",
          f"- note: {ab['note']}", ""]
    ra = p["record_date_audit"]
    L += ["## Record-date audit (справочно, не каноническая статистика)",
          f"- mean gap_rd = {ra['mean_gap_rd_pct']} % (n {ra['n_gap_rd']})",
          f"- record_date == d_ex in {ra['n_record_date_eq_d_ex']}/{p['n_trainval']}, "
          f"== d_lb in {ra['n_record_date_eq_d_lb']}",
          f"- note: {ra['note']}", ""]
    L += ["",
          "## Артефакты",
          f"- events.parquet: `{p['artifacts']['events.parquet']}` "
          f"(sha {p['artifacts']['events_parquet_sha256']})",
          f"- manifest.json: `{p['artifacts']['manifest.json']}` "
          f"(sha {p['artifacts']['manifest_sha256']})"]
    path.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
