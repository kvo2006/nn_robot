"""F0 ΣIR²-ledger CLI (PLAN-20261209f): публикуемый леджер для ир-бука.

    .\\scripts\\run.ps1 scripts\\xsec_ledger.py --report reports/xsec-ledger-F0.json

Что делает:
  1. грузит frozen-панель + канон S0 (configs/xsec_ledger.yaml);
  2. судья S0 для `lowturn` -> паспорт компоненты #1 (train+val, test не читается);
  3. прямой счёт месячных сумм -> cost-ladder 7/5/3/2/1/0 бп;
     F0-гейт: train gross 0.5704 %/мес / σ 1.6529 в допуске <=2%;
  4. corr-матрица (machinery; 1 компонента -> 1x1 placeholder),
     проекция IR_p (§1), аудит бюджета Приложения A (§10);
  5. diff vs канон S0 в жёстких допусках + verdict PASS/FAIL
     (fail-closed: нет канона -> FAIL);
  6. пишет `reports/xsec-ledger-<id>.{json,md}`.

Детерминизм: чистый счёт без RNG; два прогона с одинаковыми входами дают
байт-идентичный payload modulo run_id / git_sha / generated_utc.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from nn_robot.data.ingest import make_run_id
from nn_robot.data.transport import repo_git_sha
from nn_robot.data.xsec_ledger import (LedgerConfig, compute_ledger,
                                       load_ledger_frames)


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="F0 ΣIR²-ledger")
    ap.add_argument("--config", default="configs/xsec_ledger.yaml")
    ap.add_argument("--panel", default=None, help="override frozen panel path")
    ap.add_argument("--hold", type=int, default=None, help="override hold")
    ap.add_argument("--cost", type=float, default=None,
                    help="override one-way cost for the passport net")
    ap.add_argument("--baseline", default=None,
                    help="canonical S0 baseline report (default: from config; "
                         "--baseline none to disable)")
    ap.add_argument("--report", default="reports/xsec-ledger-F0.json",
                    help="output JSON report (default reports/xsec-ledger-F0.json)")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = LedgerConfig.from_yaml(args.config)
    if args.panel is not None:
        cfg.panel = args.panel
    if args.hold is not None:
        cfg.hold = args.hold
    if args.cost is not None:
        cfg.cost_one_way = args.cost

    baseline_path = (args.baseline if args.baseline is not None
                     else cfg.baseline_report)
    baseline: dict | None = None
    if baseline_path and str(baseline_path).lower() != "none" \
            and Path(baseline_path).exists():
        baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    elif not (baseline_path and str(baseline_path).lower() == "none"):
        print(f"[warn] baseline report not found: {baseline_path} "
              "(verdict will be fail-closed)")

    frames = load_ledger_frames(cfg)
    data = compute_ledger(cfg, frames, baseline=baseline)

    run_id = make_run_id()
    payload: dict = {
        "run_id": run_id,
        "git_sha": repo_git_sha(),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "panel": cfg.panel,
        "hold": cfg.hold,
        "cost_one_way": cfg.cost_one_way,
        "baseline_report": (baseline_path
                            if baseline_path and str(baseline_path).lower()
                            != "none" else None),
        **data,
    }

    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    _write_md(report.with_suffix(".md"), payload)
    _print_summary(payload)
    print(f"report -> {report}  (verdict={payload['verdict']})")


def _print_summary(p: dict) -> None:
    c = p["components"]["lowturn"]
    print(f"ledger v{p['ledger_version']}  invariant: IR_p>={p['invariant']['target_ir_p']} "
          f"= ΣIR² {p['invariant']['sigma_ir2']}")
    for seg in ("train", "val"):
        st = c["passport"][seg]
        lad = c["cost_ladder"][seg]
        print(f"lowturn[{seg}] rankIC {st['rank_ic']:+.4f} (t {st['rank_ic_t']:.2f}) "
              f"mono {st['monotonicity']:+.3f} gross {st['gross_bps_day']:+.2f} bps/d "
              f"turn {st['turnover_day']:.4f} netSh {st['net_sharpe_mo']:+.3f} "
              f"net {st['net_mean_pct_mo']:+.3f} %/mo | "
              f"direct gross {lad['gross_pct_mo']}%/mo sigma {lad['sigma_pct_mo']} "
              f"grossIR {lad['gross_IR_mo']}")
    rep = p["ladder_reproduced"]
    print(f"ladder_reproduced(train): pass={rep['pass']} "
          + " ".join(f"{k} {v['rel_diff_pct']}%" for k, v in rep["checks"].items()))
    proj = p["ir_p_projection"]
    print(f"Appendix A: avg IR_c={proj['appendix_a_avg_net_ir_c']} -> "
          f"IR_p({proj['appendix_a_n']},{proj['appendix_a_rho']})="
          f"{proj['ir_p_14_010_print']}")
    audit = p["budget_audit"]
    print(f"budget audit: {audit['pct_mo']}%/mo {audit['pct_quarter_pct']}%/q "
          f"gap {audit['gap_pct']}% target_met={audit['target_met']}")
    print(f"s0_baseline_ok={p['s0_baseline_ok']}  "
          f"test_days_read_but_never_used="
          f"{p['audit_bits']['n_test_days_read_but_never_used']}")


def _write_md(path: Path, p: dict) -> None:
    c = p["components"]["lowturn"]
    L: list[str] = [f"# ΣIR²-ledger F0 — {p['run_id']}", "",
                    f"- **verdict**: `{p['verdict']}`",
                    f"- **panel**: `{p['panel']}`",
                    f"- **hold**={p['hold']} **cost_one_way**={p['cost_one_way']}",
                    f"- **invariant**: IR_p ≥ {p['invariant']['target_ir_p']} "
                    f"(ΣIR² {p['invariant']['sigma_ir2']}, σ_max "
                    f"{p['invariant']['sigma_max_pct_mo']} %/мес)",
                    f"- **git_sha** {p['git_sha']} / generated {p['generated_utc']}",
                    f"- **test read but never used days**: "
                    f"{p['audit_bits']['n_test_days_read_but_never_used']}", ""]

    L += ["## Компонента #1 — lowturn (паспорт судьи S0)",
          "| seg | rankIC | t | mono | gross bps/d | turn/d | net Sh | net %/mo | "
          "gross IR (direct) |", "|---|---|---|---|---|---|---|---|---|"]
    for seg in ("train", "val"):
        st = c["passport"][seg]
        lad = c["cost_ladder"][seg]
        L.append("| %s | %+.4f | %+.2f | %+.3f | %+.2f | %.4f | %+.3f | %+.3f | "
                 "**%s** |" % (seg, st["rank_ic"], st["rank_ic_t"],
                               st["monotonicity"], st["gross_bps_day"],
                               st["turnover_day"], st["net_sharpe_mo"],
                               st["net_mean_pct_mo"], lad["gross_IR_mo"]))
    L += ["",
          "## cost-ladder (прямой счёт месячных сумм, %/мес и net-IR)",
          "| seg | cost | cost %/mo | net %/mo | net IR/mo | net/gross |",
          "|---|---|---|---|---|---|"]
    for seg in ("train", "val"):
        lad = c["cost_ladder"][seg]
        for ck, v in lad["costs"].items():
            L.append("| %s | %s | %s | %s | %s | %s |" % (
                seg, ck, v["cost_pct_mo"], v["net_pct_mo"],
                v["net_IR_mo"], v["net_gross_ratio"]))
    L += ["",
          "## F0-гейт: прямой счёт vs план §2.2 (≤2%)",
          f"- train: pass={p['ladder_reproduced']['pass']} " +
          "; ".join(f"{k} {v['actual']} vs {v['expected']} ({v['rel_diff_pct']}%)"
                    for k, v in p["ladder_reproduced"]["checks"].items())]
    if p.get("ladder_reproduced_val"):
        L.append(f"- val (информационно): pass={p['ladder_reproduced_val']['pass']} " +
                 "; ".join(f"{k} {v['actual']} vs {v['expected']}"
                           for k, v in p["ladder_reproduced_val"]["checks"].items()))
    L += ["",
          "## corr-матрица (daily rank-IC)",
          f"- names: {p['corr_matrix']['names']}, ρ̄ = {p['corr_matrix']['rho_bar']}, "
          f"n_common_days = {p['corr_matrix']['n_common_days']}",
          f"- note: {p['corr_matrix']['note']}",
          "",
          "## Проекция IR_p (§1)",
          f"- формула: {p['ir_p_projection']['formula']}",
          f"- Appendix A: avg net IR_c = {p['ir_p_projection']['appendix_a_avg_net_ir_c']} "
          f"→ **IR_p({p['ir_p_projection']['appendix_a_n']}, "
          f"{p['ir_p_projection']['appendix_a_rho']}) = "
          f"{p['ir_p_projection']['ir_p_14_010_print']}**"]
    tbl = p["ir_p_projection"]["table"]
    first_row = list(tbl.values())[0]
    rho_cols = [k.split("=")[1] for k in first_row]     # ["0.05", "0.1", ...]
    L += ["| n \\ ρ̄ | " + " | ".join(f"ρ̄={v}" for v in rho_cols) + " |",
          "|" + "---|" * (1 + len(rho_cols))]
    for nrow, row in tbl.items():
        L.append("| %s | %s |" % (nrow, " | ".join(str(v) for v in row.values())))
    audit = p["budget_audit"]
    L += ["",
          "## Аудит бюджета (§10)",
          f"- avg IR_c {audit['avg_net_ir_c']} → IR_p {audit['ir_p_projected']} → "
          f"**{audit['pct_mo']} %/мес = {audit['pct_quarter_pct']} %/кв**",
          f"- required avg IR_c: {audit['required_avg_ir']} (gap {audit['gap_pct']}%) "
          f"→ target_met={audit['target_met']}",
          f"- note: {audit['note']}",
          "",
          "## S0-канон (diff, жёсткие допуски)",
          f"- **s0_baseline_ok**: `{p['s0_baseline_ok']}`"]
    for seg in ("train", "val"):
        d = p["s0_baseline_diff"]["lowturn"][seg]
        L.append(f"- {seg}: ΔrankIC {d['rank_ic']} ΔnetSh {d['net_sharpe_mo']} "
                 f"Δturn {d['turnover_day']}")
    path.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
