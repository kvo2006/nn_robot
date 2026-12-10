"""F2 empirical net-book CLI (PLAN-20261209f, wave F2, ``wip/ic-first``).

    .\\scripts\\run.ps1 scripts\\xsec_f2.py --run-id F2-SMOKE
    .\\scripts\\run.ps1 scripts\\xsec_f2.py --canonical

Reports:
  * without ``--canonical``: ``reports/xsec-book-F2-<run_id>.{json,md}``
  * with ``--canonical``:    ``reports/xsec-book-F2.{json,md}`` (canonical names)

What it does (pre-reg T-20261209-04; all knobs fixed in ``configs/xsec_f2.yaml``):
  1. load the frozen panel once (judge frames + the extra ``open`` wide);
  2. the 6 fixed component signals (lowturn judge #1 + 5 zoo), books on the
     primary tier (S0/F1/F3 canonical quintile path, signs embedded, never
     flipped);
  3. weights: cluster IPF risk-parity on the **train-active-day-only** cluster
     P&L covariance, equal within-cluster shares, 0.35 tail-cap, equal-cluster
     fallback;  weights are OOF (train-only);
  4. net book ``B = sum_i w_i*book_i``, per-segment cost ladder 7/5/3/2/1/0 bp,
     turn ratio ``turn_net/sum_turn``, monthly net series, yearly net IR;
  5. the OOF gate (5 bits, fail-closed): turn ratio <= 0.8 both segments;
     empirical OOF ``IR_p(val,@3bp) >= 0.70``; delta vs lowturn-alone(val,@3bp)
     ``>= +0.35``; month-block bootstrap (B=2000, seed 20261209) 95% LB of the
     mean monthly net profit (val, @3bp) ``> 0``; test never in statistics;
  6. report-only: component passports, placebo (sign-permutation, 200, seed),
     rho-bar, IR_p projection, budget audit.

Determinism: pure compute + RNG only with fixed seeds (bootstrap/placebo) ->
byte-identical modulo run_id / git_sha / generated_utc / canonical
(a deterministic-payload sha256 is reported for the audit).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from nn_robot.data.ingest import make_run_id
from nn_robot.data.transport import repo_git_sha
from nn_robot.data.xsec_book import (COMPONENT_NAMES, F2Config, f2_compute)
from nn_robot.data.xsec_zoo import universes, zoo_frames

REPORT_BASE = "reports/xsec-book-F2"


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="F2 ∑IR² net-book (PLAN-20261209f)")
    ap.add_argument("--config", default="configs/xsec_f2.yaml")
    ap.add_argument("--panel", default=None, help="override frozen panel path")
    ap.add_argument("--hold", type=int, default=None, help="override hold")
    ap.add_argument("--cost", type=float, default=None,
                    help="override one-way cost (report-only passport basis)")
    ap.add_argument("--costs-bp", default=None,
                    help="comma-separated ladder basis, e.g. '7,5,3,2,1,0'")
    ap.add_argument("--tier", default=None, choices=("liquid", "nonexc", "all"),
                    help="override the primary breadth tier")
    ap.add_argument("--run-id", default=None, help="override the run id")
    ap.add_argument("--canonical", action="store_true",
                    help="write canonical reports/xsec-book-F2.{json,md}")
    ap.add_argument("--report", default=None, help="override output report path")
    return ap.parse_args()


def _parse_costs_bp(s: str | None,
                    default: tuple[float, ...]) -> list[float]:
    if s is None:
        return list(default)
    return [float(v) for v in s.replace(" ", "").split(",")]


def _n3(x: float | None) -> str:
    return "-" if x is None else f"{x:+.3f}"


def _write_md(path: Path, p: dict) -> None:
    L: list[str] = [f"# ΣIR²-ledger F2 (нетто-книга) — {p['run_id']}", "",
                    f"- **verdict**: `{p['gate']['verdict']}`",
                    f"- **gate_pass**: `{p['gate']['gate_pass']}`",
                    f"- **canonical**: `{p['canonical']}`",
                    f"- **panel**: `{p['panel']}`",
                    f"- **tier**: `{p['tier']}`  **hold**={p['hold']}  "
                    f"**side_frac**={p['side_frac']}",
                    f"- **cost ladder**: {p['costs_bp']} bp; "
                    f"**gate base**: {p['gate_cost_bp']} bp",
                    f"- **git_sha** {p['git_sha']} / generated {p['generated_utc']}",
                    f"- **deterministic_payload_sha256**: "
                    f"`{p['deterministic_payload_sha256']}`",
                    f"- **test read but never used days**: "
                    f"{p['n_test_days_read_but_never_used']}", ""]

    g = p["gate"]
    L += ["", "## Гейт (T-20261209-04, 5 бит fail-closed)",
          f"- gate bits: {json.dumps(g['gate_bits'], ensure_ascii=False)}",
          f"- **gate_pass** = `{g['gate_pass']}`",
          f"- IR_p(train,@3bp) = `{g['ir_p_train@3bp']}`   "
          f"IR_p(val,@3bp) = `{g['ir_p_val@3bp']}`",
          f"- lowturn-alone IR_p(val,@3bp) = "
          f"`{g['lowturn_alone_ir_p_val@3bp']}`   "
          f"**Δ = {g['delta_lowturn']}**",
          f"- turn_ratio (train/val) = {g['turn_ratio'].get('train')} / "
          f"{g['turn_ratio'].get('val')}",
          f"- bootstrap: {json.dumps(g['bootstrap'], ensure_ascii=False)}", ""]

    w = p["weights"]
    L += ["", "## Веса (train-only ковариация, OOF)",
          f"- components: {json.dumps(w['components'], ensure_ascii=False)}",
          f"- cluster_weights: {json.dumps(w['cluster_weights'], ensure_ascii=False)}",
          f"- cov_meta: {json.dumps(w['cov_meta'], ensure_ascii=False)}",
          f"- fallback: `{w['fallback']}`  ipf_converged: `{w['ipf_converged']}`",
          f"- tail_cap: {json.dumps(w['tail_cap'], ensure_ascii=False)}", ""]

    lad = p["book"]["ladder"]
    L += ["", "## Cost-ladder нетто-книги (net IR/mo по прямым месячным суммам)",
          "| seg | grossIR | 7bp | 5bp | 3bp | 2bp | 1bp | 0bp | turn_ratio |",
          "|---|---|---|---|---|---|---|---|---|"]
    for seg in ("train", "val"):
        c = lad[seg]["costs"]
        L.append("| %s | %s | %s | %s | **%s** | %s | %s | %s | %.3f |" % (
            seg, lad[seg]["gross_IR_mo"],
            c["7bp"]["net_IR_mo"], c["5bp"]["net_IR_mo"],
            c["3bp"]["net_IR_mo"], c["2bp"]["net_IR_mo"],
            c["1bp"]["net_IR_mo"], c["0bp"]["net_IR_mo"],
            p["book"]["turn_ratio"][seg]))

    L += ["", "## Паспорта компонент (net IR/mo по прямым месячным суммам)",
          "| comp | cluster | train 7bp | train 3bp | val 7bp | val 3bp |",
          "|---|---|---|---|---|---|"]
    for name in COMPONENT_NAMES:
        cp = p["component_passports"][name]
        tr = cp["ladder"]["train"]["costs"]
        va = cp["ladder"]["val"]["costs"]
        L.append("| %s | %s | %s | %s | %s | %s |" % (
            name, cp["cluster"], tr["7bp"]["net_IR_mo"],
            tr["3bp"]["net_IR_mo"], va["7bp"]["net_IR_mo"],
            va["3bp"]["net_IR_mo"]))

    low = p["lowturn_alone"]
    L += ["", "## lowturn-alone (референс, гейт-Δ)",
          "| seg | grossIR | 7bp | 5bp | 3bp |",
          "|---|---|---|---|---|"]
    for seg in ("train", "val"):
        c = low[seg]["costs"]
        L.append("| %s | %s | %s | %s | %s |" % (
            seg, low[seg]["gross_IR_mo"], c["7bp"]["net_IR_mo"],
            c["5bp"]["net_IR_mo"], c["3bp"]["net_IR_mo"]))

    corr = p["corr_matrix"]
    L += ["", "## ρ̄ (Pearson corr daily rank-IC, train+val common days)",
          f"- names: {corr['names']}, **ρ̄ = {corr['rho_bar']}**, "
          f"n_common_days = {corr['n_common_days']}",
          f"- note: {corr['note']}", ""]

    proj = p["projection"]
    L += ["", "## Проекция IR_p (report-only, §1)",
          f"- n={proj['n']}, avg_net_ir_val={proj['avg_net_ir_val']}, "
          f"ρ̄_used={proj['rho_bar_used']}",
          f"- **IR_p_projected** = `{proj['ir_p_projected']}`  ({proj['note']})",
          ""]

    ba = p["budget_audit"]
    L += ["", "## Аудит бюджета (§10)",
          f"- avg IR_c {ba['avg_net_ir_c']} → IR_p {ba['ir_p_projected']} → "
          f"**{ba['pct_mo']} %/мес = {ba['pct_quarter_pct']} %/кв**",
          f"- required avg IR_c: {ba['required_avg_ir']} "
          f"(gap {ba['gap_pct']}%) → target_met={ba['target_met']}",
          f"- note: {ba['note']}", ""]

    pl = p["placebo"]
    L += ["", "## Placebo (report-only): sign-перестановка 5 не-lowturn книг, "
              "фикс-веса",
          f"- {json.dumps(pl, ensure_ascii=False)}", ""]

    yearly = p["book"]["yearly_net_ir_at_gate"]
    L += ["", "## Годовая таблица net IR (@3bp, прямой счёт месячных сумм)",
          "| year | seg | months | net %/мо | net IR |",
          "|---|---|---|---|---|"]
    for seg in ("train", "val"):
        for y, yr in yearly[seg].items():
            L.append("| %s | %s | %d | %s | %s |" % (
                y, seg, yr["months"], yr["net_pct_mo"], yr["net_IR_mo"]))
    L.append("")
    path.write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    args = _parse_args()
    cfg = F2Config.from_yaml(args.config)
    if args.panel is not None:
        cfg.panel = args.panel
    if args.hold is not None:
        cfg.hold = args.hold
    if args.cost is not None:
        cfg.cost_one_way = args.cost
    if args.costs_bp is not None:
        cfg.costs_bp = tuple(_parse_costs_bp(args.costs_bp, cfg.costs_bp))
    if args.tier is not None:
        cfg.tier = args.tier

    # load the frozen panel once; pass frames/tier into the pure compute so a
    # canonical/rerun reads the same bytes
    frames = zoo_frames(cfg.panel)
    tier = universes(frames)[cfg.tier]
    payload = f2_compute(cfg, frames, tier)

    run_id = args.run_id or make_run_id()
    payload.update({
        "run_id": run_id,
        "git_sha": repo_git_sha(),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "canonical": bool(args.canonical),
    })

    _META_KEYS = ("run_id", "git_sha", "generated_utc", "canonical")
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

    g = payload["gate"]
    print(f"F2 net-book -> {report}  (verdict={g['verdict']}  "
          f"gate_pass={g['gate_pass']})")
    print(f"IR_p val@{cfg.gate_cost_bp:g}bp = {g['ir_p_val@3bp']}  "
          f"lowturn-alone = {g['lowturn_alone_ir_p_val@3bp']}  "
          f"delta = {g['delta_lowturn']}")
    print(f"turn_ratio(train/val) = {g['turn_ratio'].get('train')} / "
          f"{g['turn_ratio'].get('val')}")
    print(f"placebo p(null>=obs) = {payload['placebo'].get('p_null_ge_observed')}  "
          f"rho_bar = {payload['rho_bar_measured']}")
    print(f"test read but never used: {payload['n_test_days_read_but_never_used']}")


if __name__ == "__main__":
    main()
