"""E1 событийный baseline CLI (PLAN-20261210h, wave E1).

    .\\scripts\\run.ps1 scripts\\event_baseline.py
    .\\scripts\\run.ps1 scripts\\event_baseline.py --refresh-shares

Что делает:
  1. грузит frozen-входы (E0 events + xsec-панель + 1m-лейк акций);
  2. пересчитывает канонический train/val-фрейм (784 события) и проверяет
     baseline R 0.362 / hit 0.607 в +-0.02 (гейт плана E1);
  3. считает издержки в R (комиссия 0.05 %/сторона + PIT-Roll half-spread
     1m-лейка, окно предыдущих торговых дней < d_ex; НДФЛ отдельной строкой);
  4. шорт-доступность: T-Invest Shares TQBR/SMAL shortEnabledFlag — снимок
     пишется один раз (+ sidecar as_of), повторные прогоны читают его;
  5. месячную DD (0.4 % риска × sum(net_R), p5 против -3 %/мес);
  6. пишет `reports/event-baseline-E1.<runid>.{json,md}` + payload sha
     (run_id / git_sha / generated_utc — единственные изменяемые поля;
     детерминизм: без RNG, per-name 1m-чтения в порядке файлов).

test НЕ агрегируется: маска seg∈{train,val} применяется внутри
events.compute_events до любой статистики (audit-бит в отчёте).
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from nn_robot.data.event_baseline import (
    EventBaselineConfig, compute_baseline,
)
from nn_robot.data.ingest import make_run_id
from nn_robot.data.transport import PROJECT_ROOT, repo_git_sha

DEFAULT_REPORT = "reports/event-baseline-E1.json"


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="E1 event baseline (costs/short/DD)")
    ap.add_argument("--config", default="configs/event_baseline.yaml")
    ap.add_argument("--report", default=DEFAULT_REPORT,
                    help="output JSON report (default reports/event-baseline-E1.json)")
    ap.add_argument("--refresh-shares", action="store_true",
                    help="force a live T-Invest Shares re-fetch (overwrites snapshot)")
    ap.add_argument("--shares", default=None,
                    help="optional injected snapshot parquet (A1 repro / tests)")
    ap.add_argument("--shares-as-of", default=None,
                    help="as_of_utc override for the injected snapshot")
    return ap.parse_args()


def _print_summary(p: dict) -> None:
    b = p["baseline"]
    print(f"event baseline v{p['ledger_version']}  run_id={p['run_id']}")
    print(f"n_trainval={p['n_trainval']} seg={p['tv_seg_counts']}")
    pb = b["pass"]
    print(f"baseline: R {b['computed']['R']} (tol {b['tolerance']['R']}) "
          f"hit {b['computed']['hit']} (tol {b['tolerance']['hit']}) "
          f"-> within {b['within_tolerance']} pass={pb}")
    c = p["costs"]
    print(f"costed {c['n_costed']}/{p['n_trainval']} "
          f"(h_na {c['n_h_na']}, coverage {c['h_coverage']})")
    print(f"gross all: R {c['gross_all']['R']} hit {c['gross_all']['hit']}")
    print(f"net costed: R {c['net_costed']['R']} hit {c['net_hit_costed']['hit']} "
          f"(train {c['net_hit_costed']['hit_train']}, "
          f"val {c['net_hit_costed']['hit_val']})")
    print(f"spread round-trip bp: mean {c['spread_round_trip_bp']['mean']} "
          f"median {c['spread_round_trip_bp']['median']} "
          f"p95 {c['spread_round_trip_bp']['p95']}")
    sa = p["short_availability"]
    print(f"shortable(as-of {sa['as_of_utc']}): "
          f"{sa['n_shortable_covered_secids']}/{sa['n_unique_secids_events']} "
          f"secids, events {sa['n_events_on_shortable']}/{sa['n_events_total']} "
          f"({sa['pct_events_on_shortable']:.2%})")
    d = p["dd"]
    print(f"DD(monthly, net costed): p5 {d['net_costed']['p5_pct']}% "
          f"worst {d['net_costed']['worst_pct']}%  "
          f"p5>= -3% : {d['p5_meets_stop']}")
    ab = p["audit_bits"]
    print(f"audit: test_events_read_but_never_used="
          f"{ab['n_test_events_read_but_never_used']} "
          f"aggregates={ab['test_events_in_report_aggregates']}")
    print(f"verdict: {p['verdict']}")


def _write_md(path: Path, p: dict) -> None:
    b = p["baseline"]
    c = p["costs"]
    sa = p["short_availability"]
    d = p["dd"]
    ab = p["audit_bits"]
    L: list[str] = [
        f"# E1 событийный baseline — {p['run_id']}", "",
        f"- **verdict**: `{p['verdict']}`",
        f"- **ledger_version**: `{p['ledger_version']}`",
        f"- **git_sha** {p['git_sha']} / generated {p['generated_utc']}",
        f"- train/val событий = **{p['n_trainval']}** ({p['tv_seg_counts']})", "",
        "## Baseline (канон, гейт E1)",
        f"- computed: R **{b['computed']['R']}** / hit **{b['computed']['hit']}** "
        f"(train {b['computed']['R_train']}/{b['computed']['hit_train']}, "
        f"val {b['computed']['R_val']}/{b['computed']['hit_val']})",
        f"- canonical: R **{b['canonical']['R']}** / hit **{b['canonical']['hit']}** "
        f"(tol +-{b['tolerance']['R']}/+-{b['tolerance']['hit']})",
        f"- within_tolerance: {b['within_tolerance']} -> **pass={b['pass']}**",
        f"- note: {b['note']}", "",
        "## Издержки (в R)",
        f"- {c['method']}",
        f"- commission **{c['commission_pct_side']:.4%}/сторона** "
        f"(round-trip {c['commission_round_trip_pct']:.4%})",
        f"- спред 2h: mean **{c['spread_round_trip_bp']['mean']} бп** / "
        f"median {c['spread_round_trip_bp']['median']} / p95 {c['spread_round_trip_bp']['p95']}",
        f"- cost_R: mean **{c['cost_R']['mean']}** / median {c['cost_R']['median']} / "
        f"p95 {c['cost_R']['p95']}",
        f"- покрытие h: **{c['h_coverage']}** ({c['n_costed']}/{p['n_trainval']}); "
        f"h_na {c['n_h_na']}; gaps {c['gaps']}",
        f"- **gross (all)**: R {c['gross_all']['R']} / hit {c['gross_all']['hit']}",
        f"- **gross (costed)**: R {c['gross_costed']['R']} / hit {c['gross_costed']['hit']}",
        f"- **net (costed)**: R **{c['net_costed']['R']}** / "
        f"hit **{c['net_hit_costed']['hit']}** "
        f"(train {c['net_hit_costed']['hit_train']}, val {c['net_hit_costed']['hit_val']})",
        f"- **Q5 (costed)**: n {c['q5']['n_costed']}, "
        f"yield {c['q5']['yield_pct_mean']:.2f}%, "
        f"gross R {c['q5']['gross_all']['R']}/hit {c['q5']['gross_all']['hit']}, "
        f"net R {c['q5']['net_costed']['R']}/*hit {c['q5']['net_costed']['hit']}* "
        f"(train {c['q5']['net_costed']['hit_train']}, val {c['q5']['net_costed']['hit_val']})",
        f"- НДФЛ {c['ndfl']['rate']:.0%} — отдельной строкой: {c['ndfl']['note']}", "",
        "## Шорт-доступность (T-Invest Shares, read-only)",
        f"- as_of: **{sa['as_of_utc']}**; снимок `{sa['snapshot_path']}` "
        f"(sha {sa['snapshot_sha256'][:16]})",
        f"- шортуемых TQBR/SMAL : **{sa['n_shortable_tqbr_smal']}** "
        f"(non-qual {sa['n_shortable_nonqual']})",
        f"- покрытие событий: **{sa['n_shortable_covered_secids']}/"
        f"{sa['n_unique_secids_events']} secids**, "
        f"**{sa['n_events_on_shortable']}/{sa['n_events_total']} событий "
        f"({sa['pct_events_on_shortable']:.2%})**",
        f"- unmatched secids: {sa['n_unmatched_secids']}",
        f"- tradable (шортуемые, costed): "
        f"n {sa['tradable_costed']['n_events']}, "
        f"gross R {sa['tradable_costed']['gross']['R']}/"
        f"hit {sa['tradable_costed']['gross']['hit']}, "
        f"net R {sa['tradable_costed']['net']['R']}/"
        f"hit {sa['tradable_costed']['net_hit']}",
        f"- note: {sa['note']}", "",
        "## DD (месячная, 0.4 % риска × sum(net_R))",
        "| серия | n_мес | n_событ | mean % | p5 % | worst % | std % |",
        "|---|---|---|---|---|---|---|"]
    for label, key in (("gross_all", "gross_all"),
                       ("net_costed", "net_costed"),
                       ("net_costed_train", "net_costed_train"),
                       ("net_costed_val", "net_costed_val"),
                       ("net_costed_q5", "net_costed_q5"),
                       ("net_costed_dedup_one_trade_per_exdate",
                        "net_costed_dedup_one_trade_per_exdate"),
                       ("net_tradable_costed", "net_tradable_costed")):
        m = d[key]
        L.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            label, m["n_months"], m["n_events"], m["mean_pct"],
            m["p5_pct"], m["worst_pct"], m["std_pct"]))
    L += [
        f"- p5(month) >= -3 % : **{d['p5_meets_stop']}** "
        f"(target {d['monthly_stop_target_pct']} %; Q5: {d['p5_meets_stop_q5']})",
        f"- note: {d['note']}", "",
        "## Throughput",
        f"- событий: {p['throughput']['n_events']} -> costed {p['throughput']['n_costed']} "
        f"(`{p['throughput']['events_per_month']}`/мес; "
        f"шортуемые `{p['throughput']['shortable_events_per_month']}`/мес)", "",
        "## Audit (quarantine test)",
        f"- n_test_events_read_but_never_used = "
        f"{ab['n_test_events_read_but_never_used']}",
        f"- test_events_in_report_aggregates = {ab['test_events_in_report_aggregates']}", "",
        "## Артефакты",
        f"- отчёт: `{Path(p['report_path']).as_posix()}` "
        f"(payload sha {p['payload_sha256'][:16]})",
    ]
    path.write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    args = _parse_args()
    cfg = EventBaselineConfig.from_yaml(args.config)
    root = PROJECT_ROOT

    fetch_shares = None
    shares = None
    shares_as_of = args.shares_as_of
    if args.shares:
        from pathlib import Path as _P
        shares = pd_read_parquet(_P(args.shares))
    elif args.refresh_shares:
        from nn_robot.data.event_baseline import fetch_shares_from_client
        from nn_robot.data.tinkoff_rest import TinkoffRestClient
        fetch_shares = lambda: fetch_shares_from_client(TinkoffRestClient())  # noqa: E731

    report = compute_baseline(cfg, shares=shares, shares_as_of=shares_as_of,
                              fetch_shares=fetch_shares)

    run_id = make_run_id()
    payload: dict = {
        "run_id": run_id,
        "git_sha": repo_git_sha(),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        **report,
    }

    rpt = Path(args.report)
    rpt.parent.mkdir(parents=True, exist_ok=True)
    rpt.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    payload_sha = _sha256_bytes(rpt.read_bytes())
    payload["payload_sha256"] = payload_sha

    # rewrite with the payload sha included (byte-stable modulo run fields)
    rpt.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    payload["report_path"] = rpt.as_posix()
    md_path = rpt.with_name(f"{rpt.stem}-{run_id}.md")
    _write_md(md_path, payload)
    _print_summary(payload)
    print(f"report -> {rpt}  payload sha {payload_sha[:16]}  verdict={report['verdict']}")


def _sha256_bytes(b: bytes) -> str:
    import hashlib
    return hashlib.sha256(b).hexdigest()


def pd_read_parquet(path: Path):
    import pandas as pd
    return pd.read_parquet(path)


if __name__ == "__main__":
    main()
