"""R3 second-tranche breadth CLI (PLAN-20261209f, wave R3, ``wip/ic-first``).

    .\\scripts\\run.ps1 scripts\\xsec_r3.py --run-id R3-SMOKE
    .\\scripts\\run.ps1 scripts\\xsec_r3.py --canonical

Reports:
  * without ``--canonical``: ``reports/xsec-ledger-R3-<run_id>.{json,md}``
  * with ``--canonical``:    ``reports/xsec-ledger-R3.{json,md}`` (canonical names)

What it does (mirrors F0/F1, pre-reg T-20261209-05 -- signs/gate fixed before
any run):
  1. load the frozen panel once (zoo frames: judge frames + ``open``);
  2. read the R3 proxies read-only: RGBI / USD (w1_basis), Brent (external),
     ISSUESIZE snapshot, frozen front calendar + v3 daily lake (FORTS EW
     front basket);
  3. build the 5-signal R3 zoo (signs embedded, PIT <= D-1; coverage-holes
     2016-2019 -> NaN registered):
     rate_load / fx_load / fut_load / oil_load / size_small;
  4. per signal x primary tier: judge passport (train+val), direct monthly-sum
     cost ladder 7/5/3/2/1/0 bp, yearly net IR, CPCV stability;
  5. selection (PLAN §8 + §13.1): into the book -- net IR_c >= +0.30 in BOTH
     segments (tier liquid, @7bp; |IR_c| >= 0.30 counted separately, a strong
     NEGATIVE IR_c is reported but NOT flipped / NOT selected);
  6. rho matrices: r3-only / r3+lowturn / r3+6-F2-book (Pearson of daily
     rank-IC on common train+val days); gate rho = r3+book <= 0.15;
  7. budget §10: R3 tranche audit + the existing book reference (F2: avg
     0.0953 -> 2.09 %/q, required 0.413, gap 333%) reproduced from the same
     frozen components (book-reconstruction guard) + the combined expanded
     book audit + the 14-position target avg 0.3333;
  8. verdict fail-closed: PASS <=> R3 gate; FAIL -> honest FAIL (committed),
     ceiling argument in the report.  test never enters any statistic (the
     judge only produces train/val; audit bit carried).

Determinism: pure compute, no RNG -> byte-identical modulo run_id / git_sha /
generated_utc / canonical (a deterministic-payload sha256 is reported).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from nn_robot.data.front_v2 import load_daily_lake
from nn_robot.data.ingest import make_run_id
from nn_robot.data.transport import repo_git_sha
from nn_robot.data.xsec_eval import (SIDE_FRAC, build_book, evaluate_signal,
                                     lowturn_signal)
from nn_robot.data.xsec_ledger import (budget_audit, component_corr,
                                       daily_ic_series, ir_p, monthly_ladder,
                                       required_avg_ir)
from nn_robot.data.xsec_r3 import (R3_SIGNAL_META, R3_SIGNAL_NAMES,
                                   R3Config, build_signals, coverage_report,
                                   load_issuesize, load_proxy_close,
                                   r3_abs_ge, r3_gate, r3_selection)
from nn_robot.data.xsec_zoo import (universes, yearly_net_ir, zoo_cpcv,
                                    zoo_frames, zoo_signals)

REPORT_BASE = "reports/xsec-ledger-R3"

# F2 canonical book components (reproduced here read-only for the rho/rho-noise
# and budget-consistency guard against `reports/xsec-book-F2.json`):
#   lowturn + month_end + maxret_20 + low_vol + res_mom + mom_12_1
F2_BOOK_SIGNALS = ("lowturn", "month_end", "maxret_20", "low_vol", "res_mom",
                   "mom_12_1")
F2_BOOK_AVG_IR_VAL_3BP = 0.0953   # F2 report: avg net IR_c @3bp val, n=6
BOOK_RECON_TOL = 0.02             # relative tolerance of the reconstruction
GATE_BP = 7.0                     # selection basis (PLAN §8): @7bp
LIBRARY_BP = 3.0                  # budget/library basis @3bp (F2 reference)


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="R3 ∑IR²-breadth (PLAN-20261209f)")
    ap.add_argument("--config", default="configs/xsec_r3.yaml")
    ap.add_argument("--panel", default=None, help="override frozen panel path")
    ap.add_argument("--front-calendar", default=None,
                    help="override frozen front calendar path")
    ap.add_argument("--daily-lake", default=None,
                    help="override v3 daily lake root")
    ap.add_argument("--hold", type=int, default=None, help="override hold")
    ap.add_argument("--cost", type=float, default=None,
                    help="override one-way cost (passport/gate basis, 7 bp)")
    ap.add_argument("--costs-bp", default=None,
                    help="comma-separated ladder basis, e.g. '7,5,3,2,1,0'")
    ap.add_argument("--tier", default="liquid",
                    choices=("liquid", "nonexc", "all"),
                    help="primary breadth tier for passport/gate")
    ap.add_argument("--run-id", default=None, help="override the run id")
    ap.add_argument("--canonical", action="store_true",
                    help="write canonical reports/xsec-ledger-R3.{json,md}")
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


def _book_signals(frames: dict, cfg: R3Config) -> dict[str, object]:
    """The 6 F2-book components as wide frames (build_book/gate inputs).

    Reuses the frozen F1/zoo construction so the rho-noise matrix and the
    budget-consistency guard reproduce the F2 book 1-1 (read-only).
    """
    zoo = zoo_signals(frames, None)
    low = lowturn_signal(frames["value"], cfg.value_window,
                         cfg.value_min_periods)
    return {
        "lowturn": low,
        "month_end": zoo["month_end"],
        "maxret_20": zoo["maxret_20"],
        "low_vol": zoo["low_vol"],
        "res_mom": zoo["res_mom"],
        "mom_12_1": zoo["mom_12_1"],
    }


def _measure(name: str, sig, frames: dict, tier: dict,
             cfg: R3Config, costs_bp: list[float],
             do_cpcv: bool) -> dict:
    """Passport + ladder + yearly + CPCV for one R3 signal (primary tier)."""
    el, active = tier["el"], tier["active"]
    judge = evaluate_signal(sig, frames["r_next"], el, active, frames["seg"],
                            frames["months"], frames["mkt"],
                            cost=cfg.cost_one_way, hold=cfg.hold,
                            min_names_for_stat=cfg.min_names_for_stat)
    book = build_book(sig, el, active, hold=cfg.hold, side=SIDE_FRAC)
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
    meta = R3_SIGNAL_META[name]
    return {"mechanism": meta["mechanism"],
            "expected_sign": meta["expected_sign"],
            "proxy": meta["proxy"], "since": meta["since"],
            "passport": judge, "cost_ladder": ladders,
            "yearly_net_ir": yearly, "cpcv": cpcv}


def _net_ir_map(measured: dict, costs_bp: list[float],
                gate_bp: float) -> dict[str, dict[str, float]]:
    """name -> {'net_ir_train','net_ir_val'} at ``gate_bp`` (7 bp default)."""
    if not any(abs(c - gate_bp) < 1e-9 for c in costs_bp):
        raise ValueError("R3 selection is defined at 7 bp; '--costs-bp' "
                         "must include 7")
    key = f"{gate_bp:g}bp"
    out: dict[str, dict[str, float]] = {}
    for name, m in measured.items():
        out[name] = {
            "net_ir_train": m["cost_ladder"]["train"]["costs"][key]["net_IR_mo"],
            "net_ir_val": m["cost_ladder"]["val"]["costs"][key]["net_IR_mo"],
        }
    return out


def _ir_at(measured: dict, name: str, seg: str, bp: float) -> float | None:
    """net_IR_mo of one signal at ``bp`` on ``seg`` (ladder has the key)."""
    return measured[name]["cost_ladder"][seg]["costs"][f"{bp:g}bp"]["net_IR_mo"]


def _ic_map(sigs: dict, frames: dict, tier: dict,
            names: list[str], cfg: R3Config) -> dict[str, object]:
    """Daily rank-IC series for ``names`` on train+val common active days."""
    keep = (frames["seg"] != "test") & tier["active"]
    out: dict[str, object] = {}
    for name in names:
        s = daily_ic_series(sigs[name], frames["r_next"], tier["el"], keep,
                            min_names=cfg.min_names_for_stat).dropna()
        if len(s) > 0:
            out[name] = s
    return out


def _rho_matrix(ic: dict) -> dict:
    """component_corr over the (non-empty) IC map, fail-soft on 0 series."""
    nonempty = {k: v for k, v in ic.items() if len(v) > 0}
    if not nonempty:
        return {"names": [], "matrix": [], "rho_bar": None,
                "n_common_days": 0,
                "note": "no common days across signals -> rho_bar unavailable"}
    if len(nonempty) == 1:
        return {"names": list(nonempty), "matrix": [[1.0]], "rho_bar": None,
                "n_common_days": 0,
                "note": "single component -> 1x1 placeholder"}
    return component_corr(nonempty)


def _write_md(path: Path, p: dict) -> None:
    def _n3(x: float | None) -> str:
        return "-" if x is None else f"{x:+.3f}"

    L: list[str] = [f"# ΣIR²-ledger R3 (второй транш широты) — {p['run_id']}", "",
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
                    f"- **front_calendar**: `{p['front_calendar']}`",
                    f"- **daily_lake**: `{p['daily_lake']}`", ""]

    L += ["## Паспорт сигналов (7 бп, прямой счёт месячных сумм)",
          "| sig | mech sign | train netIR | val netIR | train rankIC (t) | "
          "val rankIC (t) | train mono | val mono | gross bps/d | turn/d | "
          "\\|IR\\|≥0.30 | select |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    sel = set(p["selection"]["selected"])
    absge = set(p["selection"]["abs_ge_030"])
    for name in R3_SIGNAL_NAMES:
        m = p["signals"][name]
        tr = m["cost_ladder"]["train"]["costs"]["7bp"]["net_IR_mo"]
        va = m["cost_ladder"]["val"]["costs"]["7bp"]["net_IR_mo"]
        pt, pv = m["passport"].get("train", {}), m["passport"].get("val", {})
        rict = f"{pt.get('rank_ic')}(t {pt.get('rank_ic_t')})" if pt else "-"
        ricv = f"{pv.get('rank_ic')}(t {pv.get('rank_ic_t')})" if pv else "-"
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %.4f | %s | "
                 "%s |" % (
                     name, m["expected_sign"], _n3(tr), _n3(va), rict, ricv,
                     _n3(pt.get("monotonicity")), _n3(pv.get("monotonicity")),
                     _n3(pt.get("gross_bps_day")), pt.get("turnover_day", 0.0),
                     "✓" if name in absge else "–",
                     "✓" if name in sel else "–"))

    L += ["", "## cost-ladder (net IR/mo по прямым месячным суммам)",
          "| sig | seg | 7bp | 5bp | 3bp | 2bp | 1bp | 0bp |",
          "|---|---|---|---|---|---|---|---|"]
    for name in R3_SIGNAL_NAMES:
        lad = p["signals"][name]["cost_ladder"]
        for seg in ("train", "val"):
            c = lad[seg]["costs"]
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
                name, seg,
                *(f"{c[f'{d:g}bp']['net_IR_mo']}" if c[f'{d:g}bp']['net_IR_mo']
                  is not None else "-" for d in (7, 5, 3, 2, 1, 0))))

    L += ["", "## yearly net IR (по календарным годам, @7 бп)",
          "| sig | seg | годы (net IR/мес) |", "|---|---|---|"]
    for name in R3_SIGNAL_NAMES:
        for seg in ("train", "val"):
            y = p["signals"][name]["yearly_net_ir"][seg]
            parts = " ".join(
                f"{yr}:{d['net_IR_mo']}" if d["net_IR_mo"] is not None
                else f"{yr}:-" for yr, d in sorted(y.items()))
            L.append(f"| {name} | {seg} | {parts} |")

    L += ["", "## CPCV (6 contiguous train folds, purge 11 / embargo 5, @7bp)",
          "| sig | mean_net_ir | n_positive | stability_ok |",
          "|---|---|---|---|"]
    for name in R3_SIGNAL_NAMES:
        c = p["signals"][name].get("cpcv")
        if c:
            L.append("| %s | %s | %d | %s |" % (
                name, c["mean_net_ir"], c["n_positive"], c["stability_ok"]))
        else:
            L.append(f"| {name} | – (cpcv off) | – | – |")

    for label, key in (("r3-only", "corr_r3_only"),
                       ("r3 + lowturn", "corr_r3_lowturn"),
                       ("r3 + 6-F2-книга", "corr_r3_book")):
        corr = p[key]
        L += ["", f"## ρ̄ — {label}",
              f"- names: {corr['names']}, **ρ̄ = {corr['rho_bar']}**, "
              f"n_common_days = {corr['n_common_days']}",
              f"- note: {corr['note']}", ""]

    sel_block = p["selection"]
    L += ["", "## Отбор (план §8, net IR_c ≥ +0.30 в обоих сегментах, @7 бп)",
          f"- selected (signed, {sel_block['n_selected']}): "
          f"{sel_block['selected']}",
          f"- abs-ge-0.30 (report): {sel_block['abs_ge_030']}",
          f"- avg net IR_c (train/val): {sel_block['avg_net_ir_train']} / "
          f"{sel_block['avg_net_ir_val']} (train-only @{GATE_BP:g} бп)",
          f"- gate bits: {json.dumps(sel_block['gate_bits'], ensure_ascii=False)}",
          f"- **gate_pass** = `{sel_block['gate_pass']}`", ""]

    proj = p["projection"]
    L += ["", "## Проекция IR_p (§1)",
          f"- формула: IR_p = IR_c·√(n/(1+(n−1)ρ̄))",
          f"- n={proj['n']} (selected), ρ̄_used={proj['rho_bar_used']} "
          f"(r3+book)",
          f"- **IR_p(train)**={proj['ir_p_train']}  "
          f"**IR_p(val)**={proj['ir_p_val']}  "
          f"**conserv(min)**=`{proj['ir_p_used_min']}`", ""]

    ba = p["budget_audits"]
    L += ["", "## Бюджет §10 (@3 бп, val)",
          f"- R3-tranche audit: avg IR_c {ba['r3_tranche']['avg_net_ir_c']} "
          f"→ IR_p {ba['r3_tranche']['ir_p_projected']} → "
          f"{ba['r3_tranche']['pct_quarter_pct']} %/кв "
          f"(n={ba['r3_tranche']['n_comps']}, ρ̄={ba['r3_tranche']['rho']})",
          f"- existing-book reference (F2): avg {F2_BOOK_AVG_IR_VAL_3BP} → "
          f"2.09 %/кв, required_avg_ir {ba['existing_book']['required_avg_ir']}, "
          f"gap 333%",
          f"- book reconstruction (this run, 6 components @{LIBRARY_BP:g} бп): "
          f"avg {ba['book_recon']['avg_net_ir_c']} "
          f"(rel-diff {ba['book_recon']['rel_diff_pct']}% vs F2 "
          f"{F2_BOOK_AVG_IR_VAL_3BP}, tol {BOOK_RECON_TOL*100:g}%) → "
          f"recon_ok={ba['book_recon']['ok']}",
          f"- combined (book + R3 selected): n={ba['combined']['n_comps']}, "
          f"avg {ba['combined']['avg_net_ir_c']} → IR_p "
          f"{ba['combined']['ir_p_projected']} → "
          f"**{ba['combined']['pct_quarter_pct']} %/кв**, "
          f"required {ba['combined']['required_avg_ir']} "
          f"(gap {ba['combined']['gap_pct']}%) → "
          f"target_met={ba['combined']['target_met']}",
          f"- 14-position target: avg {ba['target_avg_14']} "
          f"(= required_avg_ir(14, 0.10))", ""]

    cov = p["coverage"]
    L += ["", "## Покрытие (coverage-holes регистрируются, не ошибка)"]
    for name in R3_SIGNAL_NAMES:
        c = cov[name]
        L.append(f"- {name}: days-with-data train {c['train']['n_days_with_data']}"
                 f"/{c['train']['n_days']}, val {c['val']['n_days_with_data']}"
                 f"/{c['val']['n_days']}, non-NaN cells "
                 f"{c['n_non_nan_cells']}")
    L.append("")
    path.write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    args = _parse_args()
    cfg = R3Config.from_yaml(args.config)
    if args.panel is not None:
        cfg.panel = args.panel
    if args.front_calendar is not None:
        cfg.front_calendar = args.front_calendar
    if args.daily_lake is not None:
        cfg.daily_lake_root = args.daily_lake
    if args.hold is not None:
        cfg.hold = args.hold
    if args.cost is not None:
        cfg.cost_one_way = args.cost
    costs_bp = _parse_costs_bp(args.costs_bp, cfg.costs_bp)

    frames = zoo_frames(cfg.panel)

    # read-only proxies (plain I/O; missing file -> fail-fast, never silent)
    rgbi = load_proxy_close(cfg.rate_proxy)
    usd = load_proxy_close(cfg.fx_proxy)
    brn = load_proxy_close(cfg.oil_proxy)
    size_map = load_issuesize(cfg.issuesize)
    front_cal = pd.read_parquet(cfg.front_calendar)
    daily_lake = load_daily_lake([cfg.daily_lake_root])

    sigs = build_signals(frames["close"], rgbi, usd, brn, front_cal,
                         daily_lake, size_map, cfg)
    tier_map = universes(frames)
    tier = tier_map[args.tier]

    measured: dict = {}
    for name in R3_SIGNAL_NAMES:
        measured[name] = _measure(name, sigs[name], frames, tier, cfg,
                                  costs_bp, args.cpcv)

    # selection (pre-reg T-20261209-05, @7bp)
    net_ir = _net_ir_map(measured, costs_bp, GATE_BP)
    selected = r3_selection(net_ir, cfg.gate_abs_ir)
    abs_ge = r3_abs_ge(R3_SIGNAL_NAMES, net_ir, cfg.gate_abs_ir)
    avg_tr = (float(sum(float(net_ir[n]["net_ir_train"]) for n in selected))
              / len(selected)) if selected else None
    avg_va = (float(sum(float(net_ir[n]["net_ir_val"]) for n in selected))
              / len(selected)) if selected else None

    # rho matrices: r3-only / r3+lowturn / r3+book
    close = frames["close"]
    book = _book_signals(frames, cfg)
    ic_all: dict = {}
    for name in R3_SIGNAL_NAMES:
        s = daily_ic_series(sigs[name], frames["r_next"], tier["el"],
                            (frames["seg"] != "test") & tier["active"],
                            min_names=cfg.min_names_for_stat).dropna()
        if len(s) > 0:
            ic_all[name] = s
    ic_low = ic_all | {"lowturn": daily_ic_series(
        book["lowturn"], frames["r_next"], tier["el"],
        (frames["seg"] != "test") & tier["active"],
        min_names=cfg.min_names_for_stat).dropna()}
    ic_book = dict(ic_low)
    for name in F2_BOOK_SIGNALS:
        if name == "lowturn":
            continue
        s = daily_ic_series(book[name], frames["r_next"], tier["el"],
                            (frames["seg"] != "test") & tier["active"],
                            min_names=cfg.min_names_for_stat).dropna()
        if len(s) > 0:
            ic_book[name] = s
    corr_r3 = _rho_matrix(ic_all)
    corr_low = _rho_matrix(ic_low)
    corr_book = _rho_matrix(ic_book)
    rho_bar_book = corr_book.get("rho_bar")

    # projection over the SELECTED (gate rho = r3+book)
    rho_use = rho_bar_book if rho_bar_book is not None else 0.10
    proj = project_ir_p_local(net_ir, selected, rho_use)

    gate_bits, gate_pass = r3_gate(selected, abs_ge, avg_tr, avg_va,
                                   rho_bar_book,
                                   gate_abs=cfg.gate_abs_ir,
                                   gate_avg=cfg.gate_avg_ir,
                                   rho_gate=cfg.rho_gate)

    # budget §10 (@3bp val): F2 book reconstruction + combined + target
    book_measured = _measure_book(book, frames, tier, cfg)
    book_ir3 = {n: _ir_at(book_measured, n, "val", LIBRARY_BP)
                for n in F2_BOOK_SIGNALS}
    book_vals = [v for v in book_ir3.values() if v is not None]
    recon_avg = float(sum(book_vals)) / len(book_vals) if book_vals else None
    recon_rel = (abs((recon_avg - F2_BOOK_AVG_IR_VAL_3BP)
                     / F2_BOOK_AVG_IR_VAL_3BP) * 100.0
                 if recon_avg else None)
    recon_ok = bool(recon_rel is not None and recon_rel <= BOOK_RECON_TOL * 100)

    sel_ir3 = [_ir_at(measured, n, "val", LIBRARY_BP) for n in selected]
    sel_ir3v = [v for v in sel_ir3 if v is not None]
    combined_ir = book_vals + sel_ir3v
    combined_n = len(combined_ir)
    combined_rho = rho_bar_book if rho_bar_book is not None else 0.10
    audit_f2_ref = {"n": len(F2_BOOK_SIGNALS),
                    "required_avg_ir": required_avg_ir(
                        len(F2_BOOK_SIGNALS), combined_rho)}
    audit_r3 = budget_audit(sel_ir3v if sel_ir3v else [0.0],
                            len(sel_ir3v) if sel_ir3v else 1,
                            combined_rho, cfg.sigma_max_pct_mo,
                            cfg.target_ir_p)
    audit_combined = budget_audit(combined_ir if combined_ir else [0.0],
                                  max(combined_n, 1), combined_rho,
                                  cfg.sigma_max_pct_mo, cfg.target_ir_p)
    target_avg_14 = required_avg_ir(cfg.n_budget, cfg.rho_budget,
                                    cfg.target_ir_p)

    coverage = {name: coverage_report(sigs[name], frames["seg"])
                for name in R3_SIGNAL_NAMES}

    run_id = args.run_id or make_run_id()
    payload: dict = {
        "run_id": run_id,
        "git_sha": repo_git_sha(),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "canonical": bool(args.canonical),
        "report_kind": "xsec-ledger-R3",
        "panel": cfg.panel,
        "front_calendar": cfg.front_calendar,
        "daily_lake": cfg.daily_lake_root,
        "tier": args.tier,
        "hold": cfg.hold,
        "cost_one_way": cfg.cost_one_way,
        "costs_bp": [float(c) for c in costs_bp],
        "selection_bp": GATE_BP,
        "library_bp": LIBRARY_BP,
        "n_test_days_read_but_never_used": int(frames["n_test_days"]),
        "signals": measured,
        "selection": {
            "gate_bp": GATE_BP,
            "net_ir_train": {n: net_ir[n]["net_ir_train"] for n in net_ir},
            "net_ir_val": {n: net_ir[n]["net_ir_val"] for n in net_ir},
            "selected": sorted(selected),
            "n_selected": len(selected),
            "abs_ge_030": sorted(abs_ge),
            "avg_net_ir_train": round(avg_tr, 4) if avg_tr is not None else None,
            "avg_net_ir_val": round(avg_va, 4) if avg_va is not None else None,
            "gate_bits": gate_bits,
            "gate_pass": gate_pass,
        },
        "corr_r3_only": corr_r3,
        "corr_r3_lowturn": corr_low,
        "corr_r3_book": corr_book,
        "rho_bar_book": rho_bar_book,
        "projection": proj,
        "verdict": "PASS" if gate_pass else "FAIL",
        "budget_audits": {
            "r3_tranche": audit_r3,
            "existing_book": audit_f2_ref,
            "book_recon": {"avg_net_ir_c": recon_avg,
                           "rel_diff_pct": round(recon_rel, 4)
                           if recon_rel is not None else None,
                           "ok": recon_ok,
                           "f2_reference": F2_BOOK_AVG_IR_VAL_3BP,
                           "tol_rel_pct": BOOK_RECON_TOL * 100.0},
            "combined": audit_combined,
            "target_avg_14": round(target_avg_14, 4),
            "note": "budget @3bp val; combined = F2 book (6) + R3 selected; "
                    "target avg 0.3333 = required_avg_ir(14, 0.10), PLAN §10",
        },
        "coverage": coverage,
    }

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

    print(f"R3 breadth -> {report}  (verdict={payload['verdict']}  "
          f"gate_pass={gate_pass})")
    print(f"selected {len(selected)}: {selected}  abs-ge: {abs_ge}")
    print(f"rho_bar r3-only={corr_r3.get('rho_bar')}  r3+lowturn="
          f"{corr_low.get('rho_bar')}  r3+book={rho_bar_book}")
    print(f"avg_IR train/val="
          f"{(f'{avg_tr:.3f}' if avg_tr is not None else '-')}/"
          f"{(f'{avg_va:.3f}' if avg_va is not None else '-')}  "
          f"proj IR_p(train/val)="
          f"{proj['ir_p_train']}/{proj['ir_p_val']}")
    print(f"book recon avg={recon_avg} rel={recon_rel}% ok={recon_ok}")
    print(f"combined audit: {audit_combined['pct_quarter_pct']}%/q "
          f"target_met={audit_combined['target_met']}")
    print(f"test read but never used: {frames['n_test_days']}")


# --- small local helpers (kept near the bottom to mirror the F1 CLI) --------
def _measure_book(book: dict, frames: dict, tier: dict,
                  cfg: R3Config) -> dict:
    """The 6 F2-book components' passports (val @3bp for the audit only)."""
    el, active = tier["el"], tier["active"]
    out: dict = {}
    for name, sig in book.items():
        b = build_book(sig, el, active, hold=cfg.hold, side=SIDE_FRAC)
        turn = (b - b.shift(1)).abs().sum(axis=1)
        gross = (b * frames["r_next"]).sum(axis=1)
        lad: dict = {}
        for seg in ("train", "val"):
            m = ((frames["seg"] == seg) & active)
            lad[seg] = monthly_ladder(gross, turn, frames["months"], m,
                                      [LIBRARY_BP])
        out[name] = {"cost_ladder": lad}
    return out


def project_ir_p_local(net_ir: dict, selected: list[str],
                       rho_bar: float) -> dict:
    """Average IR_c -> IR_p for train and val, worst = used (plan-gate)."""
    if not selected:
        return {"n": 0, "avg_net_ir_train": None, "avg_net_ir_val": None,
                "rho_bar_used": rho_bar, "ir_p_train": None,
                "ir_p_val": None, "ir_p_used_min": None}
    tr = [float(net_ir[n]["net_ir_train"]) for n in selected]
    va = [float(net_ir[n]["net_ir_val"]) for n in selected]
    avg_tr = float(sum(tr)) / len(tr)
    avg_va = float(sum(va)) / len(va)
    n = len(selected)
    ir_tr = ir_p(avg_tr, n, rho_bar)
    ir_va = ir_p(avg_va, n, rho_bar)
    used = min(ir_tr, ir_va)
    return {"n": n, "avg_net_ir_train": avg_tr, "avg_net_ir_val": avg_va,
            "rho_bar_used": rho_bar, "ir_p_train": round(ir_tr, 4),
            "ir_p_val": round(ir_va, 4), "ir_p_used_min": round(used, 4)}


if __name__ == "__main__":
    main()
