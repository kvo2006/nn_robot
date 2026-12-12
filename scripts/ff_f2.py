"""F2 forced-flow implied-prior CLI: M1 (dividend ex-date short) + options leg.

Runs the F2 implied-prior leg per PLAN-20261211i "6-F2" (ADR-0032) and the
pre-registered protocol TRIALS T-20261211-22:

    implied   CPS (put-call) parity from the options lake on the front expiry
              that *straddles* d_ex (LASTDELDATE > d_ex), measured as-of d_lb
              (PIT): F = K + exp(rT)(C-P);  D̂ = S - F·exp(-rT)  (median over
              the both-side strikes); impl_yield = D̂ / spot (spot = pre).
    fund      fundamental yield = dividend_net / dyield (lake, PIT).
    consensus FILTER (not a ranking feature): trade <=> sign agreement AND
              |impl_yield - fund_yield| ≤ q75 threshold (train-subset OOF);
    ΔEV       EV(consensus leg) - EV(blind, same events) in net_R units
              (E1-identical costs: 2*0.05% commission + 2*Roll-PIT h_frac).
    BL        Breeden-Litzenberger mixture on the SAME straddling expiry
              (F3 prior on sigma-hat / lambda-hat), report-only.

Gate F2 (fail-closed, on the masked train/val footprint; test — mask only):
    coverage  share of M1 events with a working implied estimate;
    PASS <=> ΔEV ≥ +0.10R  ∧  R²(implied D̂ → gap) ≥ 0.20  (options subset);
    KILL <== ΔEV < +0.05R -> leg off, F3 runs without it (kill-wins).
Coverage was probed at 21/784 = 2.7 % (expected 15-25 %) -- the gate is
structurally un-passable at n≈21; the honest measurement is the deliverable.

Persists the event frames under ``data/processed/ff_f2/<run_id>/`` (gitignored)
+ a committed JSON/MD report ``reports/ff-f2-RUN-<run_id>.{json,md}``.
Determinism contract: no network, no live RNG (only the seeded day-block
bootstrap); two runs are byte-identical modulo run_id/git_sha/generated_utc;
``payload_sha256`` is the stable fingerprint for the A1 byte-repro.

Audit: test rows (293 M1) are read from the lake/panel as an exclusion mask
only (``n_test_events_read_but_never_used``, ``test_events_in_aggregates=0``).

Run ONLY through ``scripts/run.ps1`` (PATH 'python' is a foreign venv):
    .\\scripts\\run.ps1 scripts\\ff_f2.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone

from nn_robot.backtest.implied_prior import (
    Ff2Config,
    LEDGER_VERSION,
    compute_implied,
)
from nn_robot.data.ingest import make_run_id
from nn_robot.data.transport import PROJECT_ROOT, repo_git_sha

_VOLATILE = {"run_id", "git_sha", "generated_utc", "payload_sha256", "frames"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="F2 implied-prior consensus leg for mechanism M1 (dividend "
                    "ex-date)")
    ap.add_argument("--config", default="configs/ff_f2.yaml")
    ap.add_argument("--report", default=None,
                    help="output JSON report; default reports/ff-f2-RUN-<run_id>.json")
    ap.add_argument("--data-root", default="data/processed/ff_f2",
                    help="persist root for the F2 frames (per run_id)")
    ap.add_argument("--limit-names", type=int, default=0,
                    help="dev smoke: keep only the first N sorted secids")
    ap.add_argument("--limit-days", type=int, default=0,
                    help="dev smoke: keep only the first N distinct d_ex days")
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
def _v(x):
    """Render a possibly-None number as '-' (degenerate/empty sample)."""
    return x if x is not None else "-"


def write_md(path, p: dict) -> None:
    ab = p["audit_bits"]
    f = p["footprint"]
    g = p["gate"]            # {verdict, pass_bit, kill_bit, gate{...}}
    gm = p["gate_metrics"]
    cs = p["consensus"]
    bl = p["bl_deliverable"]

    L: list[str] = [
        f"# F2 implied-prior нога M1 (дивидендная отсечка) — {p['run_id']}",
        "",
        f"- **verdict**: `{p['verdict']}`",
        f"- **ledger_version**: `{p['ledger_version']}`",
        f"- **git_sha** {p['git_sha']} / generated {p['generated_utc']}",
        f"- **GPU**: {p['gpu']} (F2 — CPU numpy/pandas + опционный лейк)",
        f"- **payload_sha256** `{p['payload_sha256']}`",
        "",
        "## Footprint (train/val, test — только маска)",
        f"- n_masked={f['n_trainval_masked']}, "
        f"n_options_asset_events={f['n_options_asset_events']}, "
        f"n_options_subset={f['n_options_subset']}, "
        f"coverage={_v(f['coverage_pct'])}% (ожидание 15–25 %)",
        f"- tv_seg_counts {f['tv_seg_counts']}",
        f"- audit: test_read_never_used="
        f"{ab['n_test_events_read_but_never_used']}, "
        f"test_in_aggregates={ab['n_test_events_in_aggregates']}",
        "",
        "## Гейт F2 (fail-closed)",
        f"- **verdict = {p['verdict']}**  (pass {g['pass_bit']}, "
        f"kill {g['kill_bit']})",
        f"- ΔEV = {_v(gm.get('delta_ev'))}R  "
        f"[{_v(gm.get('delta_ev_ci95', [None, None])[0])}, "
        f"{_v(gm.get('delta_ev_ci95', [None, None])[1])}]  "
        f"(гейт ≥ {g['gate']['gate_delta_ev']}R; kill < "
        f"{g['gate']['kill_delta_ev']}R)",
        f"- R²(implied → gap) = {_v(gm.get('r2_dhat_gap'))} "
        f"(гейт ≥ {g['gate']['gate_r2_dhat_gap']}; n_r2 {_v(gm.get('n_r2'))}, "
        f"slope {_v(gm.get('r2_gap_slope'))})",
        f"- ev_base={_v(gm.get('ev_base'))}R, ev_leg={_v(gm.get('ev_leg'))}R, "
        f"n_subset={gm.get('n_subset')}, n_impl_ok={gm.get('n_impl_ok')}",
        f"- R²(implied → fund) = {_v(gm.get('r2_dhat_fund'))} (report-only)",
        "",
        "## Consensus-правило",
        f"- {cs['rule']}",
        f"- q_diff_threshold={_v(cs['q_diff_threshold'])}, "
        f"n_traded={cs['n_traded']}, n_abstain={cs['n_abstain']}",
        "",
        "## BL-плотность (F3 prior, report-only)",
        f"- {bl['note']}; n_surf_ok={bl['n_surf_ok']}",
        "",
        "## По именам (опционное подмножество)",
    ]
    by_name = gm.get("by_name", {})
    if by_name:
        L.append("| secid | n | n_impl_ok | mean_net_R | mean_gap % |")
        L.append("|---|--:|--:|--:|--:|")
        for sid, row in sorted(by_name.items()):
            L.append(f"| {sid} | {row['n']} | {row['n_impl_ok']} | "
                     f"{row['mean_net_R']} | {row['mean_gap_pct']} |")
    else:
        L.append("- by_name: пусто")
    L.append("")
    L.append("Полный машинный отчёт: "
             f"`reports/ff-f2-{p['run_id']}.json` (payload_sha256 "
             f"`{p['payload_sha256'][:16]}`).")
    for name, meta in p.get("frames", {}).items():
        L.append(f"- {name}.parquet: `{meta['path']}` "
                 f"(sha {meta['sha256'][:16]}, rows {meta['rows']})")
    path.write_text("\n".join(L), encoding="utf-8")


def print_summary(p: dict) -> None:
    g = p["gate"]
    gm = p["gate_metrics"]
    f = p["footprint"]
    print(f"F2 {p['ledger_version']} run_id={p['run_id']} gpu={p['gpu']}")
    print(f"footprint: n_masked={f['n_trainval_masked']} "
          f"n_options_subset={f['n_options_subset']} "
          f"coverage={f['coverage_pct']}%")
    print(f"gate: delta_ev={gm.get('delta_ev')} "
          f"ci95={gm.get('delta_ev_ci95')} "
          f"(gate {g['gate']['gate_delta_ev']}, kill "
          f"{g['gate']['kill_delta_ev']})  "
          f"r2_dhat_gap={gm.get('r2_dhat_gap')} (gate "
          f"{g['gate']['gate_r2_dhat_gap']})  pass={g['pass_bit']} "
          f"kill={g['kill_bit']}")
    print(f"consensus: q_diff_threshold={gm.get('q_diff_threshold')} "
          f"n_traded={gm.get('n_traded')} n_abstain={gm.get('n_abstain')}")
    print(f"by_name n/r2: n_subset={gm.get('n_subset')} "
          f"n_impl_ok={gm.get('n_impl_ok')} n_r2={gm.get('n_r2')}")
    print(f"audit: test_read_never_used="
          f"{p['audit_bits']['n_test_events_read_but_never_used']}, "
          f"test_in_aggregates="
          f"{p['audit_bits']['n_test_events_in_aggregates']}")
    print(f"verdict={p['verdict']}  payload_sha256={p['payload_sha256'][:16]}")


def main() -> None:
    args = parse_args()
    cfg = Ff2Config.from_yaml(args.config)
    root = PROJECT_ROOT

    out = compute_implied(cfg,
                          limit_names=args.limit_names,
                          limit_days=args.limit_days)
    report = out["report"]
    ev = out["events"]
    subset = out["options_subset"]

    run_id = make_run_id()
    out_dir = root / args.data_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_meta: dict[str, dict] = {}
    for name, df in (("ev", ev), ("options_subset", subset)):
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
        "mechanism": ("M1 dividend ex-date short (continuous E1 form) + "
                      "F2 implied-prior consensus leg (CPS parity, PIT as-of d_lb)"),
        "frames": frame_meta,
    }
    payload.update({k: v for k, v in report.items()})
    payload["verdict"] = report["gate"]["verdict"]
    payload["payload_sha256"] = stable_payload_sha(payload)

    rpt = root / (args.report or f"reports/ff-f2-{run_id}.json")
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
            "options_lake": cfg.options_lake,
            "option_identity": cfg.option_identity,
            "r": cfg.r,
            "min_both_strikes": cfg.min_both_strikes,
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
