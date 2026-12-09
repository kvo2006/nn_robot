"""F1 zoo-of-components CLI (PLAN-20261209f, wave F1, ``wip/ic-first``).

    .\\scripts\\run.ps1 scripts\\xsec_f1.py --run-id F1-SMOKE
    .\\scripts\\run.ps1 scripts\\xsec_f1.py --canonical --cpcv

Reports:
  * without ``--canonical``: ``reports/xsec-ledger-F1-<run_id>.{json,md}``
  * with ``--canonical``:    ``reports/xsec-ledger-F1.{json,md}`` (canonical names)

What it does (mirrors the F0 ledger):
  1. load the frozen panel once (judge frames + the extra ``open`` wide);
  2. optional dividend store (``nn_robot.data.dividends``, read-only; missing ->
     ``div_yield``/``ex_date`` all-NaN, no error) -- the smoke path;
  3. build the 11-signal zoo (pre-reg T-20261209-02, signs embedded);
     ``lowturn`` is measured as component #1 reference but NOT re-selected;
  4. per signal x primary tier: judge passport (train+val), direct monthly-sum
     cost ladder 7/5/3/2/1/0 bp, yearly net IR, CPCV stability (6 contiguous
     train folds, purge 11 / embargo 5, net IR @7bp);
  5. gate (PLAN §5 F1 + §8): >=10 components net IR_c >= +0.10 in BOTH segments
     AND rho_bar <= 0.15 AND avg net IR_c selected >= 0.25 AND
     IR_p(avg, n_sel, rho_bar) >= 0.50;  verdict falls back to the projected
     IR_p: >=0.50 -> "F2", [0.40,0.50) -> "F2 w/ R1+R4", <0.40 ->
     "zoo insufficient, R4 main";
  6. budget audit (Appendix A + the measured lowturn net @2bp) + div coverage;
     test rows are never used (only train/val masks); audit bit carried.

Determinism: pure compute, no RNG -> byte-identical modulo run_id / git_sha /
generated_utc (a deterministic-payload sha256 is reported for the audit).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from nn_robot.data.dividends import load_dividends
from nn_robot.data.ingest import make_run_id
from nn_robot.data.transport import repo_git_sha
from nn_robot.data.xsec_eval import (MIN_NAMES_FOR_STAT, SIDE_FRAC, build_book,
                                     evaluate_signal, lowturn_signal)
from nn_robot.data.xsec_ledger import (LedgerConfig, budget_audit,
                                       component_corr, daily_ic_series,
                                       ir_p, ir_p_table, monthly_ladder)
from nn_robot.data.xsec_zoo import (AVG_IR_GATE, GATE_NET_IR, RHO_BAR_GATE,
                                    SIGNAL_META, SIGNAL_NAMES, VERDICT_F2,
                                    VERDICT_F2_R1R4, dividend_coverage,
                                    project_ir_p, select_components,
                                    universes, yearly_net_ir, zoo_cpcv,
                                    zoo_frames, zoo_signals, zoo_verdict)

REPORT_BASE = "reports/xsec-ledger-F1"


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="F1 ∑IR²-zoo (PLAN-20261209f)")
    ap.add_argument("--config", default="configs/xsec_ledger.yaml")
    ap.add_argument("--panel", default=None, help="override frozen panel path")
    ap.add_argument("--hold", type=int, default=None, help="override hold")
    ap.add_argument("--cost", type=float, default=None,
                    help="override one-way cost (passport/gate basis, 7 bp)")
    ap.add_argument("--costs-bp", default=None,
                    help="comma-separated ladder basis, e.g. '7,5,3,2,1,0'")
    ap.add_argument("--dividends", default="latest",
                    help="dividend store: parquet path, 'latest' (auto under "
                         "data/raw/dividends), or 'none' to force all-NaN")
    ap.add_argument("--tier", default="liquid",
                    choices=("liquid", "nonexc", "all"),
                    help="primary breadth tier for passport/gate")
    ap.add_argument("--run-id", default=None, help="override the run id")
    ap.add_argument("--canonical", action="store_true",
                    help="write canonical reports/xsec-ledger-F1.{json,md}")
    ap.add_argument("--report", default=None, help="override output report path")
    ap.add_argument("--cpcv", dest="cpcv", action="store_true", default=True,
                    help="compute 6-fold CPCV stability (default)")
    ap.add_argument("--no-cpcv", dest="cpcv", action="store_false",
                    help="skip the CPCV block (faster smoke)")
    return ap.parse_args()


def _parse_costs_bp(s: str | None,
                    default: tuple[float, ...]) -> list[float]:
    if s is None:
        return list(default)
    return [float(v) for v in s.replace(" ", "").split(",")]


def _measure(name: str, sig, frames: dict, tier: dict,
             cfg: LedgerConfig, costs_bp: list[float],
             do_cpcv: bool) -> dict:
    """Passport + ladder + yearly + CPCV for one signal on the primary tier."""
    el, active = tier["el"], tier["active"]
    judge = evaluate_signal(sig, frames["r_next"], el, active, frames["seg"],
                            frames["months"], frames["mkt"],
                            cost=cfg.cost_one_way, hold=cfg.hold,
                            min_names_for_stat=cfg.min_names_for_stat)
    book = build_book(sig, el, active, hold=cfg.hold, side=cfg.side_frac)
    turn = (book - book.shift(1)).abs().sum(axis=1)
    gross = (book * frames["r_next"]).sum(axis=1)
    ladders: dict = {}
    yearly: dict = {}
    for seg in ("train", "val"):
        m = ((frames["seg"] == seg) & active)
        ladders[seg] = monthly_ladder(gross, turn, frames["months"], m,
                                      costs_bp)
        yearly[seg] = yearly_net_ir(gross, turn, frames["months"], m,
                                    cfg.cost_one_way * 1e4)
    cpcv = (zoo_cpcv(sig, frames, tier, cost=cfg.cost_one_way,
                     hold=cfg.hold, min_names=cfg.min_names_for_stat)
            if do_cpcv else None)
    return {"mechanism": SIGNAL_META[name]["mechanism"],
            "expected_sign": SIGNAL_META[name]["expected_sign"],
            "passport": judge, "cost_ladder": ladders,
            "yearly_net_ir": yearly, "cpcv": cpcv}


def _net_ir_map(measured: dict, costs_bp: list[float],
                gate_bp: float) -> dict[str, dict[str, float]]:
    """name -> {'net_ir_train','net_ir_val'} at ``gate_bp`` (7 bp default)."""
    if not any(abs(c - gate_bp) < 1e-9 for c in costs_bp):
        raise ValueError("the F1 gate is defined at 7 bp; '--costs-bp' "
                         "must include 7")
    key = f"{gate_bp:g}bp"
    out: dict[str, dict[str, float]] = {}
    for name, m in measured.items():
        out[name] = {
            "net_ir_train": m["cost_ladder"]["train"]["costs"][key]["net_IR_mo"],
            "net_ir_val": m["cost_ladder"]["val"]["costs"][key]["net_IR_mo"],
        }
    return out


def _write_md(path: Path, p: dict) -> None:
    def _n3(x: float | None) -> str:
        return "-" if x is None else f"{x:+.3f}"

    L: list[str] = [f"# ΣIR²-ledger F1 (зоопарк) — {p['run_id']}", "",
                    f"- **verdict**: `{p['verdict']}`",
                    f"- **canonical**: `{p['canonical']}`",
                    f"- **panel**: `{p['panel']}`",
                    f"- **tier**: `{p['tier']}`  **hold**={p['hold']}  "
                    f"**cost_one_way**={p['cost_one_way']}",
                    f"- **git_sha** {p['git_sha']} / generated {p['generated_utc']}",
                    f"- **deterministic_payload_sha256**: "
                    f"`{p['deterministic_payload_sha256']}`",
                    f"- **test read but never used days**: "
                    f"{p['n_test_days_read_but_never_used']}",
                    f"- **dividends_source**: `{p['dividends_source']}`", ""]

    L += ["## Паспорт сигналов (7 бп, прямой счёт месячных сумм)",
          "| sig | train netIR | val netIR | train rankIC (t) | val rankIC (t) | "
          "train mono | val mono | gross bps/d | turn/d | select |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    sel = set(p["selection"]["selected"])
    for name in SIGNAL_NAMES:
        m = p["signals"][name]
        tr = m["cost_ladder"]["train"]["costs"]["7bp"]["net_IR_mo"]
        va = m["cost_ladder"]["val"]["costs"]["7bp"]["net_IR_mo"]
        pt, pv = m["passport"], m["passport"]
        t0, v0 = pt.get("train", {}), pv.get("val", {})
        rict = f"{t0.get('rank_ic')}(t {t0.get('rank_ic_t')})" if t0 else "-"
        ricv = f"{v0.get('rank_ic')}(t {v0.get('rank_ic_t')})" if v0 else "-"
        L.append("| %s | %s | %s | %s | %s | %+.3f | %+.3f | %+.2f | "
                 "%.4f | %s |" % (
                     name, _n3(tr), _n3(va), rict, ricv,
                     t0.get("monotonicity"), v0.get("monotonicity"),
                     t0.get("gross_bps_day"), t0.get("turnover_day"),
                     "✓" if name in sel else "–"))

    L += ["", "## cost-ladder (net IR/mo по прямым месячным суммам)",
          "| sig | seg | 7bp | 5bp | 3bp | 2bp | 1bp | 0bp |",
          "|---|---|---|---|---|---|---|---|"]
    for name in SIGNAL_NAMES:
        lad = p["signals"][name]["cost_ladder"]
        for seg in ("train", "val"):
            c = lad[seg]["costs"]
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
                name, seg,
                *(f"{c[f'{d:g}bp']['net_IR_mo']}" if c[f'{d:g}bp']['net_IR_mo']
                  is not None else "-" for d in (7, 5, 3, 2, 1, 0))))

    L += ["", "## CPCV (6 contiguous train folds, purge 11 / embargo 5, @7bp)",
          "| sig | mean_net_ir | n_positive | stability_ok |",
          "|---|---|---|---|"]
    for name in SIGNAL_NAMES:
        c = p["signals"][name].get("cpcv")
        if c:
            L.append("| %s | %s | %d | %s |" % (
                name, c["mean_net_ir"], c["n_positive"], c["stability_ok"]))
        else:
            L.append(f"| {name} | – (cpcv off) | – | – |")

    corr = p["corr_matrix"]
    L += ["", "## ρ̄ (Pearson corr daily rank-IC, train+val common days)",
          f"- names: {corr['names']}, **ρ̄ = {corr['rho_bar']}**, "
          f"n_common_days = {corr['n_common_days']}",
          f"- note: {corr['note']}", ""]

    sel_block = p["selection"]
    L += ["", "## Отбор (гейт PLAN §5 F1, net IR_c ≥ +0.10 в обоих сегментах)",
          f"- selected ({sel_block['n_selected']}): {sel_block['selected']}",
          f"- avg net IR_c (train/val): {sel_block['avg_net_ir_train']} / "
          f"{sel_block['avg_net_ir_val']}",
          f"- gate bits: {json.dumps(sel_block['gate_bits'], ensure_ascii=False)}",
          f"- **gate_pass** = `{sel_block['gate_pass']}`", ""]

    proj = p["projection"]
    L += ["", "## Проекция IR_p (§1)",
          f"- формула: IR_p = IR_c·√(n/(1+(n−1)ρ̄))",
          f"- n={proj['n']}, avg train={proj['avg_net_ir_train']}, "
          f"avg val={proj['avg_net_ir_val']}, ρ̄_used={proj['rho_bar_used']}",
          f"- **IR_p(train)**={proj['ir_p_train']}  "
          f"**IR_p(val)**={proj['ir_p_val']}",
          f"- **IR_p (conserv, min)** = `{proj['ir_p_used_min']}`", ""]

    ba = p["budget_audit"]
    L += ["", "## Аудит бюджета (§10)",
          f"- avg IR_c {ba['avg_net_ir_c']} → IR_p {ba['ir_p_projected']} → "
          f"**{ba['pct_mo']} %/мес = {ba['pct_quarter_pct']} %/кв**",
          f"- required avg IR_c: {ba['required_avg_ir']} "
          f"(gap {ba['gap_pct']}%) → target_met={ba['target_met']}",
          f"- note: {ba['note']}", ""]

    dc = p["dividend_coverage"]
    L += ["", "## Покрытие дивидендов",
          (f"- store: {dc}"
           if not dc.get("has_store")
           else f"- events {dc['n_events_total']} / secids {dc['n_secids']} / "
                f"matched_u {dc['n_matched']} / ≥3 события {dc['n_ge3_events']}")]

    low = p["lowturn_reference"]
    L += ["", "## Компонента #1 — lowturn (референс, НЕ в отборе)"] + [
        "| seg | rankIC | mono | gross bps/d | turn/d | grossIR(direct) | "
        "netIR@7bp |", "|---|---|---|---|---|---|---|"]
    for seg in ("train", "val"):
        st = low["passport"][seg]
        lad = low["cost_ladder"][seg]
        L.append("| %s | %+.4f | %+.3f | %+.2f | %.4f | %s | %s |" % (
            seg, st["rank_ic"], st["monotonicity"], st["gross_bps_day"],
            st["turnover_day"], lad["gross_IR_mo"],
            lad["costs"]["7bp"]["net_IR_mo"]))
    L.append("")
    path.write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    args = _parse_args()
    cfg = LedgerConfig.from_yaml(args.config)
    if args.panel is not None:
        cfg.panel = args.panel
    if args.hold is not None:
        cfg.hold = args.hold
    if args.cost is not None:
        cfg.cost_one_way = args.cost
    costs_bp = _parse_costs_bp(args.costs_bp, cfg.costs_bp)

    # dividends: read-only, graceful None (missing store -> all-NaN div signals)
    div_df = None
    if str(args.dividends).lower() != "none":
        div_df = load_dividends(args.dividends)
        print("[dividends]", "auto-detected" if div_df is not None
              else "store unavailable -> div signals all-NaN")

    frames = zoo_frames(cfg.panel)
    sigs = zoo_signals(frames, div_df)
    tier_map = universes(frames)
    tier = tier_map[args.tier]

    measured: dict = {}
    for name in SIGNAL_NAMES:
        measured[name] = _measure(name, sigs[name], frames, tier, cfg,
                                  costs_bp, args.cpcv)

    # lowturn reference (component #1, measured, NOT re-selected)
    low = lowturn_signal(frames["value"], cfg.value_window,
                         cfg.value_min_periods)
    low_judge = evaluate_signal(
        low, frames["r_next"], tier["el"], tier["active"], frames["seg"],
        frames["months"], frames["mkt"], cost=cfg.cost_one_way,
        hold=cfg.hold, min_names_for_stat=cfg.min_names_for_stat)
    low_book = build_book(low, tier["el"], tier["active"], hold=cfg.hold,
                          side=cfg.side_frac)
    low_turn = (low_book - low_book.shift(1)).abs().sum(axis=1)
    low_gross = (low_book * frames["r_next"]).sum(axis=1)
    low_ladders: dict = {}
    for seg in ("train", "val"):
        m = ((frames["seg"] == seg) & tier["active"])
        low_ladders[seg] = monthly_ladder(low_gross, low_turn,
                                          frames["months"], m, costs_bp)
    lowturn_ref = {"id": 1, "mechanism": "премия за ликвидность: -z20 ln(value)",
                   "passport": low_judge, "cost_ladder": low_ladders}

    # selection + gate
    gate_bp = 7.0
    net_ir = _net_ir_map(measured, costs_bp, gate_bp)
    selected = select_components(net_ir, GATE_NET_IR)
    keep = selected or list(SIGNAL_NAMES)   # corr needs >= 2 series
    ic_series = {
        name: daily_ic_series(sigs[name], frames["r_next"], tier["el"],
                              (frames["seg"] != "test") & tier["active"],
                              min_names=cfg.min_names_for_stat)
        for name in keep}
    # drop fully-empty daily-IC series (all-NaN signals: e.g. ex_date without
    # a dividend store) -- otherwise one empty column wipes every common day
    # and `component_corr` degenerates to NaN rho
    ic_in = {k: v for k, v in ic_series.items() if len(v) > 0}
    if not ic_in:
        corr = {"names": [], "matrix": [], "rho_bar": None,
                "n_common_days": 0,
                "note": "no common days across signals -> rho_bar unavailable"}
    else:
        corr = component_corr(ic_in)
    rho_bar = corr.get("rho_bar")

    avg_tr = (float(sum(float(net_ir[n]["net_ir_train"]) if net_ir[n][
        "net_ir_train"] is not None else 0.0 for n in selected))
              / len(selected)) if selected else None
    avg_va = (float(sum(float(net_ir[n]["net_ir_val"]) if net_ir[n][
        "net_ir_val"] is not None else 0.0 for n in selected))
              / len(selected)) if selected else None
    proj = project_ir_p(net_ir, selected,
                        rho_bar if rho_bar is not None else 0.10)
    ir_p_min = proj["ir_p_used_min"]

    gate_bits = {
        "n_ge_10": bool(len(selected) >= 10),
        "rho_le_015": bool(rho_bar is not None and rho_bar <= RHO_BAR_GATE),
        "avg_ge_025": bool(avg_tr is not None and avg_va is not None
                           and min(avg_tr, avg_va) >= AVG_IR_GATE),
        "ir_p_ge_050": bool(ir_p_min is not None and ir_p_min >= VERDICT_F2),
    }
    gate_pass = bool(all(gate_bits.values()))
    verdict = zoo_verdict(ir_p_min)

    # budget audit (Appendix A + the measured lowturn net @2bp as #1)
    low_net2 = low_ladders.get("val", {}).get("costs", {}).get("2bp", {})
    low_net2_train = low_ladders.get("train", {}).get("costs", {}).get("2bp", {})
    comp = list(cfg.appendix_a_net_ir)
    comp[0] = low_net2_train.get("net_IR_mo") or comp[0]
    audit = budget_audit(comp, cfg.appendix_a_n, cfg.appendix_a_rho,
                         cfg.sigma_max_pct_mo, cfg.target_ir_p)
    audit_zoo = budget_audit(
        [float(net_ir[n]["net_ir_val"]) for n in selected] if selected else [0.0],
        len(selected) if selected else 1,
        rho_bar if rho_bar is not None else 0.10,
        cfg.sigma_max_pct_mo, VERDICT_F2)

    run_id = args.run_id or make_run_id()
    payload: dict = {
        "run_id": run_id,
        "git_sha": repo_git_sha(),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "canonical": bool(args.canonical),
        "report_kind": "xsec-ledger-F1",
        "panel": cfg.panel,
        "tier": args.tier,
        "hold": cfg.hold,
        "cost_one_way": cfg.cost_one_way,
        "costs_bp": [float(c) for c in costs_bp],
        "dividends_source": (str(div_df.attrs.get("source_path"))
                             if div_df is not None else None),
        "n_test_days_read_but_never_used": int(frames["n_test_days"]),
        "signals": measured,
        "lowturn_reference": lowturn_ref,
        "selection": {
            "gate_bp": gate_bp,
            "net_ir_train": {n: net_ir[n]["net_ir_train"] for n in net_ir},
            "net_ir_val": {n: net_ir[n]["net_ir_val"] for n in net_ir},
            "selected": sorted(selected),
            "n_selected": len(selected),
            "avg_net_ir_train": round(avg_tr, 4) if avg_tr is not None else None,
            "avg_net_ir_val": round(avg_va, 4) if avg_va is not None else None,
            "gate_bits": gate_bits,
            "gate_pass": gate_pass,
        },
        "corr_matrix": corr,
        "rho_bar_measured": rho_bar,
        "projection": proj,
        "verdict": verdict,
        "budget_audit": audit,
        "budget_audit_zoo": audit_zoo,
        "dividend_coverage": dividend_coverage(div_df, frames["close"].columns),
    }

    # Runtime/metadata fields that do not affect the computed science payload
    # must not enter the determinism hash: ``run_id``/``git_sha``/``generated_utc``
    # (wall-clock/instance) and ``canonical`` (CLI output-flag, only changes the
    # output filename).  Everything else (inputs + measured outputs) is hashed so
    # that two runs of the same computation are byte-comparable.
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

    # summary
    print(f"F1 zoo -> {report}  (verdict={verdict}  gate_pass={gate_pass})")
    print(f"selected {len(selected)}: {selected}")
    print(f"rho_bar={rho_bar}  avg_IR(train/val)={avg_tr:.3f}/{avg_va:.3f}"
          if avg_tr is not None and avg_va is not None
          else f"rho_bar={rho_bar}")
    print(f"ir_p train={proj['ir_p_train']} val={proj['ir_p_val']} "
          f"conserv(min)={ir_p_min}")
    print(f"audit(App.A): {audit['pct_mo']}%/mo {audit['pct_quarter_pct']}%/q "
          f"target_met={audit['target_met']}")
    print(f"test read but never used: {frames['n_test_days']}")


if __name__ == "__main__":
    main()
