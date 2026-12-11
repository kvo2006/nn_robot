"""F1 forced-flow auction cost-model CLI: M1 (dividend ex-date short) via
auction prints.

Runs the F1 cost-model per PLAN-20261211i "6-F1" (ADR-0032) and the
pre-registered protocol TRIALS T-20261211-21:

    entry   opening-auction print 09:59 MSK (minute 599, single high==low bar)
    exit    closing-auction print  18:45 MSK (minute 1125, single high==low bar)
    R_print = -ret_print / sigma20  (short M1 on d_ex)
    costs   E1-identical per-event: cost_frac = 2*0.05% + 2*Roll-PIT h_frac;
            cost_R = cost_frac / sigma20 (NOT a single 0.2133σ constant)
    capacity notional = 0.228·E, participation ≤5% -> min auction value
            ≥ 4.56·E (= 1 140 000 ₽ at E = 250 000);
            pass_capacity = auc_ok ∧ min(value_599, value_1125) ≥ threshold.

Gate F1 (fail-closed, on the masked train/val footprint):
    cost_bit = median(cost_R) ≤ 0.08σ ∧ p90(cost_R) ≤ 0.08σ  (Q5∧capacity∧cost)
    rate_bit = n_pass_capacity ≥ 6/мес (months = unique (year,month) of d_ex)
    PASS <=> cost_bit ∧ rate_bit.

Kill rules (primary in the report):
    kill_1 = mean(cost_R) on Q5∧capacity > 0.10σ (M1 does not scale);
    kill_2 = pass_capacity < 3/мес (auction path closed by number; M1 goes
             continuous with cost_R 0.21σ and does not enter the book).

Report-only: Q5∧capacity economics (gross/net mean, hits, n/мес at
cost_R ≤ 0.069σ), cost-ladder 3/5/7/10 bp × σ-tiers {1.5,2,3} %, σ20 tiers of
the Q5 footprint, loss breakdown, participation p50/p90 of the pass_capacity
names.

Persists the event frames under ``data/processed/ff_f1/<run_id>/`` (gitignored)
+ a committed JSON/MD report ``reports/ff-f1-RUN-<run_id>.{json,md}``.
Determinism contract: no RNG anywhere in the stats; two runs are byte-identical
modulo run_id/git_sha/generated_utc/frames; ``payload_sha256`` is the stable
fingerprint for the A1 byte-repro.

Audit: test rows are read from the lake/panel as an exclusion mask only
(``n_test_events_read_but_never_used``, ``test_events_in_aggregates=0``).

Dev smoke limiter: ``--limit-names N`` / ``--limit-days M`` keep only the first
N names / first M distinct d_ex dates (chronological). This is a DEVELOPER-SMOKE
flag ONLY — the canonical F1 run passes 0/0 and is the orchestrator's job.

Run ONLY through ``scripts/run.ps1`` (PATH 'python' is a foreign venv):
    .\\scripts\\run.ps1 scripts\\auction_cost.py --limit-names 4 --limit-days 20
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone

from nn_robot.backtest.auction_cost import (
    AuctionCostConfig,
    LEDGER_VERSION,
    capacity_threshold,
    compute_auction_cost,
    trade_notional,
)
from nn_robot.data.ingest import make_run_id
from nn_robot.data.transport import PROJECT_ROOT, repo_git_sha

_VOLATILE = {"run_id", "git_sha", "generated_utc", "payload_sha256", "frames"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="F1 auction cost-model for mechanism M1 (dividend ex-date)")
    ap.add_argument("--config", default="configs/auction_cost.yaml")
    ap.add_argument("--report", default=None,
                    help="output JSON report; default reports/ff-f1-RUN-<run_id>.json")
    ap.add_argument("--data-root", default="data/processed/ff_f1",
                    help="persist root for the F1 frames (per run_id)")
    ap.add_argument("--limit-names", type=int, default=0,
                    help="dev smoke: keep only the first N names (sorted); 0 = all")
    ap.add_argument("--limit-days", type=int, default=0,
                    help="dev smoke: keep only the first M distinct d_ex dates; 0 = all")
    return ap.parse_args()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def stable_payload_sha(payload: dict) -> str:
    core = {k: v for k, v in payload.items() if k not in _VOLATILE}
    blob = json.dumps(core, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# markdown
# ---------------------------------------------------------------------------
def write_md(path, p: dict) -> None:
    ab = p["audit_bits"]
    f = p["footprint"]
    g = p["gate"]
    k = p["kill"]
    econ = p["economy_q5cap"]
    cap = p["capacity"]

    def _v(x):
        """Render a possibly-None number as '-' (degenerate/empty sample)."""
        return x if x is not None else "-"

    L: list[str] = [
        f"# F1 аукционная cost-модель M1 (дивидендная отсечка) — {p['run_id']}",
        "",
        f"- **verdict**: `{p['verdict']}`",
        f"- **ledger_version**: `{p['ledger_version']}`",
        f"- **git_sha** {p['git_sha']} / generated {p['generated_utc']}",
        f"- **GPU**: {p['gpu']} (F1 — CPU numpy/pandas)",
        f"- **payload_sha256** `{p['payload_sha256']}`",
        "",
        "## Footprint (train/val, test — только маска)",
        f"- n_raw_events={f['n_raw_events']}, n_masked={f['n_trainval_masked']}, "
        f"n_dedup={f['n_dedup']}, n_dedup_q5={f['n_dedup_q5']}",
        f"- audit: test_read_never_used={ab['n_test_events_read_but_never_used']}, "
        f"test_in_aggregates={ab['n_test_events_in_aggregates']}",
        "",
        "## Гейт F1", 
        f"- **verdict = {p['verdict']}**",
        f"- cost_bit={g['cost_bit']} (n {g['cost_stats']['n']}, median "
        f"{_v(g['cost_stats']['median'])}σ, p90 {_v(g['cost_stats']['p90'])}σ; "
        f"порог {p['configs']['cost_gate_sigma']}σ)",
        f"- rate_bit={g['rate_bit']} ({g['rate_per_month']}/мес; "
        f"n_pass_capacity={g['n_pass_capacity']}, месяцев участия "
        f"{g['n_months_participation']})", 
        "- kill: kill_1=%s, kill_2=%s (mean_cost_R_q5cap=%s)" % (
            k["kill_1"], k["kill_2"], _v(k["mean_cost_R_q5cap"])),
        "",
        "## Экономика Q5∧capacity (report-only)",
        f"- n={econ['n']}, месяцев {econ['n_months']}",
        f"- gross R {_v(econ.get('gross_R'))} / hit {_v(econ.get('gross_hit'))}, "
        f"net R {_v(econ.get('net_R'))} / hit {_v(econ.get('net_hit'))}",
        f"- n(cost_R ≤ budget_sigma) = {_v(econ.get('n_cost_le_budget'))} "
        f"({_v(econ.get('rate_cost_le_budget'))}/мес)",
        "",
        "## Capacity",
        f"- notional {cap['notional']:.0f} ₽ = {p['configs']['notional_factor']}·E; "
        f"порог аукционного объёма ≥ {cap['threshold_value']:.0f} ₽ (≤5 % участия)",
        f"- pass_capacity: n_events={cap['n_events']}, n_names={cap['n_names']}, "
        f"participation p50={_v(cap['p50'])}, p90={_v(cap['p90'])}",
        "",
        "## Потери (не дизъюнктно)",
        f"- total {p['loss_breakdown']['n_total_footprint']}: no_print "
        f"{p['loss_breakdown']['n_no_print']}, auc_ok "
        f"{p['loss_breakdown']['n_auc_ok']}, low_capacity "
        f"{p['loss_breakdown']['n_low_capacity']}, cost_na "
        f"{p['loss_breakdown']['n_cost_na']}",
        "",
        "Полный машинный отчёт: "
        f"`reports/ff-f1-{p['run_id']}.json` (payload_sha256 "
        f"`{p['payload_sha256'][:16]}`).",
    ]
    for name, meta in p.get("frames", {}).items():
        L.append(f"- {name}.parquet: `{meta['path']}` "
                 f"(sha {meta['sha256'][:16]}, rows {meta['rows']})")
    path.write_text("\n".join(L), encoding="utf-8")


def print_summary(p: dict) -> None:
    g = p["gate"]
    k = p["kill"]
    print(f"F1 {p['ledger_version']} run_id={p['run_id']} gpu={p['gpu']}")
    print(f"footprint: n_raw={p['footprint']['n_raw_events']} "
          f"n_dedup={p['footprint']['n_dedup']} "
          f"n_dedup_q5={p['footprint']['n_dedup_q5']}")
    print(f"gate: cost_bit={g['cost_bit']} "
          f"(median {g['cost_stats']['median']} p90 {g['cost_stats']['p90']}, "
          f"n {g['cost_stats']['n']})  rate_bit={g['rate_bit']} "
          f"({g['rate_per_month']}/мес, n_pass {g['n_pass_capacity']})")
    print(f"kill: kill_1={k['kill_1']} kill_2={k['kill_2']} "
          f"mean_cost_R_q5cap={k['mean_cost_R_q5cap']}")
    print(f"q5cap econ: n={p['economy_q5cap']['n']} "
          f"gross_R={p['economy_q5cap'].get('gross_R')} "
          f"net_R={p['economy_q5cap'].get('net_R')}")
    print(f"audit: test_read_never_used="
          f"{p['audit_bits']['n_test_events_read_but_never_used']}, "
          f"test_in_aggregates={p['audit_bits']['n_test_events_in_aggregates']}")
    print(f"verdict={p['verdict']}  payload_sha256={p['payload_sha256'][:16]}")


def main() -> None:
    args = parse_args()
    cfg = AuctionCostConfig.from_yaml(args.config)
    root = PROJECT_ROOT

    out = compute_auction_cost(
        cfg,
        limit_names=args.limit_names,
        limit_days=args.limit_days,
    )
    report = out["report"]
    ev = out["events"]
    q5cap = out["q5_capacity"]

    run_id = make_run_id()
    out_dir = root / args.data_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_meta: dict[str, dict] = {}
    for name, df in (("ev", ev), ("q5_capacity", q5cap)):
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
        "ledger_version": LEDGER_VERSION,
        "gpu": "CPU",
        "configs": cfg.model_dump(),
        "mechanism": "M1 dividend ex-date short (auction prints 09:59/18:45 MSK)",
        "capacity_rule": {
            "notional": trade_notional(cfg),
            "notional_factor": cfg.notional_factor,
            "participation_max": cfg.participation_max,
            "threshold_value": capacity_threshold(cfg),
        },
        "frames": frame_meta,
    }
    payload.update({k: v for k, v in report.items()})
    payload["payload_sha256"] = stable_payload_sha(payload)

    rpt = root / (args.report or f"reports/ff-f1-{run_id}.json")
    rpt.parent.mkdir(parents=True, exist_ok=True)
    rpt.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    write_md(rpt.with_suffix(".md"), payload)

    man = {
        "run_id": run_id,
        "git_sha": git_sha,
        "generated_utc": now,
        "ledger_version": LEDGER_VERSION,
        "gpu": "CPU",
        "verdict": payload["verdict"],
        "payload_sha256": payload["payload_sha256"],
        "frames": {k: v["sha256"] for k, v in frame_meta.items()},
        "inputs": {
            "events_config": cfg.events_config,
            "panel": cfg.panel,
            "shares_candles_root": cfg.shares_candles_root,
            "entry_m": cfg.entry_m,
            "exit_m": cfg.exit_m,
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
