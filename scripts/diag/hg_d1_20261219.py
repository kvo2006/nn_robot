"""D1 «Гипотезы с механизмом» — PLAN-20261219s (pre-reg T-20261219-62).

Six event-conditional hypotheses with an economic mechanism (see
:mod:`nn_robot.signal.hg_d1_hypo`), each run through the canonical hourly judge
(G0 plan+guards: k=5, trail 8 %, TP 20 %, T+7′, plan sizing, allow=both,
7.25 bp/side).  Every hypothesis is (score, sides) on the hourly 40u object;
outside its event cells score=NaN / sides=0.  Books are compared to the
same-universe ``comp`` base via paired month-block bootstrap (B=2000, seed
20261219).  Metrics are in the decision space: net EV/trade (% NAV), trades,
book mean/p5/worst/maxDD/cost, {active,stable} calendar years for the
positive-sign criterion, Δmean/CI/p as diagnostics.

Selection is pre-registered (no fitting): candidate ⇔ net EV/trade > 0 ∧
trades_total >= 100 ∧ stable_years >= 5 ∧ active_years >= 5; select <= 3 by point
net EV; at 0 candidates the fallback is the top-2 by point EV (honest).  Sanity on
the lead (diagnostic, NOT a gate): direction-placebo within month (seed 20261219)
and +15′ stress.

Determinism: seeds only in bootstrap/placebo; ``kind='stable'`` sorts -> canon ==
RERUN (byte-identical payload; ``generated_utc``/``timing_s`` excluded).  CPU-only
(40u).  ``test`` (>= 2025-04-24) never read; ``data/raw/forward`` unused; frozen
read-only; живая торговля запрещена (G7/G8).  Output:
``reports/df-d1-20261219.{json,md}``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nn_robot.signal import hg_portfolio_metrics as jm          # noqa: E402
from nn_robot.signal import hg_hourly_judge as hj               # noqa: E402
from nn_robot.signal import hg_hourly_screen as hsc            # noqa: E402
from nn_robot.signal import hg_screen as hs                    # noqa: E402
from nn_robot.signal import hg_d1_hypo as d1                   # noqa: E402

HOURLY_CACHE = ROOT / ".tmp/probe_hourly40.parquet"
HOURLY_ENTRY = ROOT / ".tmp/hg_hourly_entry_40.parquet"
DIV = ROOT / "data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet"
OUT_J = ROOT / "reports" / "df-d1-20261219.json"
OUT_MD = ROOT / "reports" / "df-d1-20261219.md"

# frozen G0 base reference (sanity anchor, NOT a gate)
BASE_REF = {"mean": 0.074, "maxdd": -16.17, "empty": 46.3, "trades_pm": 9.86}


def git_sha() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def _roll(panel, score, ent, *, delay=7, allow=None, sides=None):
    return hj.judge_rollout_hourly(panel, score, ent, k=5, trail=0.08, tp=0.20,
                                   delay_min=delay, allow=allow, sizing="plan",
                                   guards=True, sides=sides)


def _daily_allow_to_slots(panel: hj.HourlyPanel, allow_daily: np.ndarray) -> np.ndarray:
    n = panel.n
    rank_map = {}
    uniq = sorted(set(int(d) for d in panel.day_idx))
    for i, d in enumerate(uniq):
        rank_map[d] = i
    out = np.zeros(n, dtype=bool)
    for s in range(n):
        out[s] = bool(allow_daily[rank_map[int(panel.day_idx[s])]])
    return out


def _monthly_of_eq(res: hj.HourlyJudgedResult, hidx: pd.DatetimeIndex) -> pd.Series:
    s = pd.Series(res.eq, index=hidx).dropna()
    return s.resample("ME").last().pct_change().dropna()


def _book_block(panel, base_eq, base_src, score, ent, allow, *, sides=None,
                name=""):
    """Book + paired bootstrap for one hypothesis (serializable block)."""
    res = _roll(panel, score, ent, allow=allow, sides=sides)
    src = hsc.book_src(res)
    src["trades_total"] = int(res.metrics["trades_total"])
    src["n_attempts"] = int(res.n_attempts)
    src["avg_positions"] = res.metrics["avg_positions"]
    # net EV per trade in % NAV (D0 semantics): monthly mean / trades per month
    net_ev = (src["mean"] / src["trades_pm"]) if src["trades_pm"] > 0 else None
    boot = None
    mret = _monthly_of_eq(res, panel.hidx)
    if len(mret) >= 2:
        b = hs.paired_bootstrap(pd.Series(res.eq, index=panel.hidx),
                                base_eq, b=d1.BOOT_B, seed=d1.BOOT_SEED)
        boot = {k: b[k] for k in ("d_mean_pct_month", "d_mean_ci_lb", "p_mean",
                                  "d_maxdd_pp", "n_months")}
    return {
        "name": name,
        "book": src,
        "net_ev_pct_trade": round(net_ev, 4) if net_ev is not None else None,
        "yearly": d1.year_stability(mret),
        "boot": boot,
        "res": res,
    }


def _build_all(d1_meta, div_entries, panel, R):
    """Deterministic (score, sides, n_trigger, n_trigger_warm) for all 6."""
    out = {}
    warm = R["warm_start"]
    for name in d1.HYPONAMES:
        if name == "H-div-pre":
            sdf, sides, tr = d1.trigger_from_entry_days(
                panel, div_entries["pre"], d1.DIV_PRE_SIGN, R)
        elif name == "H-div-ex":
            sdf, sides, tr = d1.trigger_from_entry_days(
                panel, div_entries["ex"], d1.DIV_EX_SIGN, R)
        elif name == "H-shock":
            sdf, sides, tr = d1.h_shock(panel, R)
        elif name == "H-vol":
            sdf, sides, tr = d1.h_vol(panel, R)
        elif name == "H-gap":
            sdf, sides, tr = d1.h_gap(panel, R)
        else:  # H-exp
            sdf, sides, tr = d1.h_exp(panel, R)
        tr_warm = int((sides[warm:] != 0).sum())
        out[name] = {"score": sdf, "sides": sides, "n_trigger": tr,
                     "n_trigger_warm": tr_warm}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="bootstrap reduced -> .tmp/, plumbing only")
    args = ap.parse_args(argv)
    smoke = args.smoke
    b = 200 if smoke else d1.BOOT_B
    out_dir = ROOT / ".tmp" if smoke else ROOT / "reports"
    out_j = out_dir / ("df-d1-20261219-smoke.json" if smoke else "df-d1-20261219.json")
    out_md = out_dir / ("df-d1-20261219-smoke.md" if smoke else "df-d1-20261219.md")

    t0 = time.time()
    h = jm.load_hourly(HOURLY_CACHE)
    panel = hj.build_hourly_panels(h)
    daily_panels = jm.build_daily_panels(h)
    allow = _daily_allow_to_slots(panel, daily_panels.allow_both)
    ent = pd.read_parquet(HOURLY_ENTRY)
    R = d1.metric_pack(panel)
    div_ex = d1.load_div_ex_dates(DIV, panel.secids)
    div_entries, div_audit = d1.build_div_entries(panel, div_ex)
    meta = d1.hypothesis_meta()
    t1 = time.time()

    # ---- base comp (same universe, G0 canonical object) ------------------
    comp_h = hj.daily_composite_scores(panel, daily_panels.signals, "composite")
    base = _roll(panel, comp_h, ent, allow=allow)
    base_src = hsc.book_src(base)
    base_src["trades_total"] = int(base.metrics["trades_total"])
    base_eq = pd.Series(base.eq, index=panel.hidx)
    base_matches_g0 = bool(abs(base_src["mean"] - BASE_REF["mean"]) <= 0.005
                           and abs(base_src["maxdd"] - BASE_REF["maxdd"]) <= 0.05)
    t2 = time.time()

    # ---- build all hypotheses (deterministic) -----------------------------
    built = _build_all(meta, div_entries, panel, R)
    # determinism of builders: rebuild once and compare
    built2 = _build_all(meta, div_entries, panel, R)
    build_det = all(
        built[n]["score"].equals(built2[n]["score"])
        and np.array_equal(built[n]["sides"], built2[n]["sides"])
        for n in d1.HYPONAMES)
    t3 = time.time()

    # ---- run every hypothesis through the judge ---------------------------
    out_h: dict[str, dict] = {}
    recs: list[dict] = []
    for name in d1.HYPONAMES:
        blk = _book_block(panel, base_eq, base_src, built[name]["score"], ent,
                          allow, sides=built[name]["sides"], name=name)
        yrs = blk["yearly"]
        recs.append({"name": name, "net_ev_pct": blk["net_ev_pct_trade"],
                     "trades_total": blk["book"]["trades_total"],
                     "stable_years": yrs["stable_years"],
                     "active_years": yrs["active_years"]})
        out_h[name] = {
            "description": meta[name]["direction"] + "; " + meta[name]["mechanism"],
            "expected": meta[name]["expected"],
            "n_trigger": built[name]["n_trigger"],
            "n_trigger_warm": built[name]["n_trigger_warm"],
            "book": {k: blk["book"][k] for k in
                     ("mean", "p5", "worst", "maxdd", "trades_pm", "cost",
                      "empty", "trades_total", "n_entered", "n_attempts",
                      "missed", "missed_share", "avg_positions",
                      "n_test", "lookahead_ok")},
            "net_ev_pct_trade": blk["net_ev_pct_trade"],
            "yearly": yrs,
            "boot": blk["boot"],
        }
        if smoke:
            print(f"[{name}] trig={built[name]['n_trigger_warm']} "
                  f"trades={blk['book']['trades_total']} "
                  f"mean={blk['book']['mean']} maxdd={blk['book']['maxdd']} "
                  f"netEV={blk['net_ev_pct_trade']}", flush=True)
    t4 = time.time()

    # ---- selection (pre-registered) ---------------------------------------
    selection = d1.select_hypos(recs)

    # ---- sanity on the lead (diagnostic, NOT a gate) ----------------------
    lead_name = max(recs, key=lambda r: (r["net_ev_pct"] is not None, r["net_ev_pct"]))
    lead_name = lead_name["name"]
    lead_score = built[lead_name]["score"]
    lead_sides = built[lead_name]["sides"]
    lead_mean = out_h[lead_name]["book"]["mean"]
    # placebo: direction-shuffle within month (same cells, same calendar)
    pl_sides = d1.direction_placebo(lead_sides, R["slot_day"], seed=d1.PLACEBO_SEED)
    pl = _roll(panel, lead_score, ent, allow=allow, sides=pl_sides)
    pl_mean = pl.metrics["monthly_mean_pct"]
    placebo_worse = bool(pl_mean < lead_mean)
    # stress +15'
    s15 = _roll(panel, lead_score, ent, allow=allow, delay=15, sides=lead_sides)
    s15_mean = s15.metrics["monthly_mean_pct"]
    sign15_preserved = bool(np.sign(s15_mean) == np.sign(lead_mean))
    sanity = {
        "lead": lead_name,
        "lead_mean_pct": round(float(lead_mean), 3),
        "placebo": {"mean_pct": round(float(pl_mean), 3),
                    "worse_than_lead": placebo_worse},
        "stress15": {"mean_pct": round(float(s15_mean), 3),
                     "sign15_preserved": sign15_preserved,
                     "note": "diagnostics (NOT gates)"},
    }
    t5 = time.time()

    # ---- FDR across hypotheses (p_mean vs comp; BH q=0.10) ----------------
    pvals = {name: rec["boot"]["p_mean"]
             for name, rec in out_h.items() if rec["boot"] is not None}
    fdr = hs.bh_fdr(pvals, q=0.10) if pvals else {"q": 0.10, "n_tests": 0, "tests": {}}

    # ---- invariants -------------------------------------------------------
    det_judge = _roll(panel, comp_h, ent, allow=allow)
    det_judge2 = _roll(panel, comp_h, ent, allow=allow)
    judge_det = bool(det_judge.metrics == det_judge2.metrics
                     and np.array_equal(np.nan_to_num(det_judge.eq),
                                        np.nan_to_num(det_judge2.eq)))
    all_books_finite = all(
        np.isfinite(rec["book"]["mean"]) and np.isfinite(rec["book"]["maxdd"])
        for rec in out_h.values())
    inv = {
        "builders_deterministic": build_det,
        "judge_deterministic": judge_det,
        "n_test_in_aggregates_is_zero": bool(base.audit["n_test_in_aggregates"] == 0),
        "lookahead_ok": bool(base.audit["lookahead_ok"]),
        "panel_bounded_le_val_end": bool(
            pd.Timestamp(max(panel.slot_day)) <= pd.Timestamp(jm.VAL_END)),
        "all_hypo_books_audited_zero_test": all(
            rec["book"]["n_test"] == 0 and rec["book"]["lookahead_ok"]
            for rec in out_h.values()),
        "missed_le_1pct": bool(base.latency["missed_share"] <= 0.01),
        "avg_positions_le_5": bool(base.metrics["avg_positions"] <= 5.0 + 1e-9),
        "finite_book_metrics": all_books_finite,
        "base_matches_g0": base_matches_g0,
        "div_entries_bounded_le_val_end": bool(
            all(pd.Timestamp(d) <= pd.Timestamp(jm.VAL_END)
                for kinds in div_entries.values() for days in kinds.values()
                for d in days)),
        "div_source_may_contain_later_ex_dates_inert": True,
    }
    inv_ok = bool(all(bool(v) for v in inv.values()))

    results = {
        "dataset": {
            "hourly_cache": str(HOURLY_CACHE), "n_slots": int(panel.n),
            "n_names": int(panel.m),
            "n_trading_days": int(len(set(panel.slot_day))),
            "period": [str(panel.hidx.min().date()), str(panel.hidx.max().date())],
            "val_end": str(jm.VAL_END),
            "n_years": 7, "n_test_in_aggregates_lock": 0,
        },
        "dividends": {"audit": div_audit,
                      "source_stem": str(DIV.relative_to(ROOT)),
                      "note": "ex = last_buy_date+1 (PIT); entry days > VAL_END dropped (inert)"},
        "base_comp": base_src,
        "base_matches_g0": base_matches_g0,
        "hypotheses": {k: {kk: vv for kk, vv in v.items() if kk != "res"}
                       for k, v in out_h.items()},
        "selection": {
            "rule": ("candidate iff net_ev>0 AND trades_total>=100 AND "
                     "stable_years>=5 AND active_years>=5; select <=3 by point "
                     "net EV; else fallback top-2 by point EV"),
            "candidates": selection["candidates"],
            "selected": selection["selected"],
            "mode": selection["mode"],
            "fallback_reason": selection["fallback_reason"],
            "selected_point_ev": {
                n: out_h[n]["net_ev_pct_trade"] for n in selection["selected"]},
            "all_6_protocoled": True,
        },
        "sanity": sanity,
        "fdr_bh_10": fdr,
        "invariants": inv,
        "gate": {
            "pre_reg": "T-20261219-62",
            "gate_type": "informational (no gate): wave selects 2-3 hypotheses for D2/D3",
            "single_numeric_gate": "T-20261217-54 (D5 only, not applied here)",
            "invariants_ok": inv_ok,
            "transition": "report -> D2 (features/targets under the selected zones)",
        },
        "timing_s": {"load": round(t1 - t0, 1), "build": round(t2 - t1, 1),
                     "hypo_build": round(t3 - t2, 1),
                     "judge_6": round(t4 - t3, 1),
                     "selection_sanity": round(t5 - t4, 1)},
    }

    out = {
        "wave": "D1",
        "pre_reg": "T-20261219-62",
        "git_sha": git_sha(),
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "params": {
            "object": "hourly 40u GOAL-3 rev2 (G0/G1 canonical)",
            "judge": {"k": 5, "trail": 0.08, "tp": 0.20, "delay_min": 7,
                      "sizing": "plan", "guards": True, "allow": "both",
                      "cost_bp_per_side": jm.COST_BP_PER_SIDE},
            "bootstrap": {"b": b, "seed": d1.BOOT_SEED, "block": "month"},
            "placebo": {"seed": d1.PLACEBO_SEED, "type": "direction-shuffle within month"},
            "selection": {"max": d1.MAX_SELECT, "fallback": d1.FALLBACK_SELECT,
                          "min_trades_total": d1.MIN_TRADES_TOTAL,
                          "min_stable_years": d1.NEED_STABLE_YEARS},
            "metrics": "decision space: net EV/trade, book, yearly sign stability; mean IC = diagnostics (not used)",
            "smoke": smoke,
        },
        "results": results,
    }
    _hashme = {k: v for k, v in out.items() if k != "generated_utc"}
    _hashme["results"] = {kk: vv for kk, vv in out["results"].items()
                          if kk != "timing_s"}
    payload = json.dumps(_hashme, ensure_ascii=False, sort_keys=True,
                         default=str).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                     encoding="utf-8")
    out_md.write_text(render_md(out), encoding="utf-8")

    print(json.dumps({
        "n_slots": panel.n, "n_names": panel.m,
        "base_mean": base_src["mean"], "base_matches_g0": base_matches_g0,
        "div_audit": div_audit,
        "hypotheses": {n: {"trig": out_h[n]["n_trigger_warm"],
                           "trades": out_h[n]["book"]["trades_total"],
                           "mean": out_h[n]["book"]["mean"],
                           "netEV": out_h[n]["net_ev_pct_trade"],
                           "stable": out_h[n]["yearly"]["stable_years"]}
                       for n in d1.HYPONAMES},
        "selection_mode": selection["mode"], "selected": selection["selected"],
        "lead": sanity["lead"], "placebo_worse": sanity["placebo"]["worse_than_lead"],
        "sign15": sanity["stress15"]["sign15_preserved"],
        "invariants_ok": inv_ok,
        "payload_sha256": out["payload_sha256"], "smoke": smoke,
    }, ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {out_j}\nwrote {out_md}")
    return 0


def _mm(x):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) \
        else f"{x:+.3f}"


def render_md(out: dict) -> str:
    r = out["results"]
    p = out["params"]
    L = ["# D1 — «Гипотезы с механизмом» (PLAN-20261219s), pre-reg T-20261219-62\n"]
    L.append(f"- git `{out['git_sha']}`, payload `{out['payload_sha256']}`")
    ds = r["dataset"]
    L.append(f"- объект: часовой GOAL-3 rev2 — **{ds['n_slots']} слотов / {ds['n_names']} имён / "
             f"{ds['n_trading_days']} дней ({ds['period']})**, 7 календарных лет; `test` "
             f"(≥ {ds['val_end']} + 1 д) не читался; судья G0: k={p['judge']['k']}, trailing/"
             f"TP {p['judge']['trail']}/{p['judge']['tp']}, T+{p['judge']['delay_min']}′, "
             f"plan+guards, allow=both, {p['judge']['cost_bp_per_side']} бп/сторона")
    L.append(f"- дивиденды: {r['dividends']['audit']}")
    b = r["base_comp"]
    L.append(f"- база comp: mean {_mm(b['mean'])} / maxDD {b['maxdd']} / пусто {b['empty']}% / "
             f"{b['trades_pm']} сд/мес — **matches G0 {r['base_matches_g0']}** "
             f"(ожид. {BASE_REF})")
    L.append(f"- метрики — решательное пространство: **net EV/сделку (% NAV)** = "
             f"monthly_mean/trades_per_month; книга; стабильность знака по календарным годам "
             f"(референс «книга > 0», ≥5/7 лет); CI vs comp (парный месяц-блок, B={p['bootstrap']['b']}); "
             f"средний IC — не используется (диагностика D0-D)")
    L.append("")
    L.append("| гипотеза | триггер(warm) | сделок | trades/мес | book mean | p5 | worst | maxDD | "
             "cost | пусто% | **net EV/сделку** | стаб(акт) | Δmean | LB | p | отбор |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    sel = set(r["selection"]["selected"])
    for n in d1.HYPONAMES:
        h = r["hypotheses"][n]
        bk = h["book"]; yr = h["yearly"]; bt = h["boot"]
        boot = (f"{_mm(bt['d_mean_pct_month'])} | {_mm(bt['d_mean_ci_lb'])} | "
                f"{bt['p_mean']}") if bt else "- | - | -"
        mark = "✅" if n in sel else "—"
        L.append(f"| **{n}** | {h['n_trigger_warm']} | {bk['trades_total']} | "
                 f"{bk['trades_pm']} | {_mm(bk['mean'])} | {_mm(bk['p5'])} | "
                 f"{_mm(bk['worst'])} | {bk['maxdd']} | {bk['cost']} | {bk['empty']} | "
                 f"**{_mm(h['net_ev_pct_trade'])}** | {yr['stable_years']}/{yr['active_years']} "
                 f"| {boot} | {mark} |")
    selr = r["selection"]
    L.append(f"\n**Отбор ({selr['mode']}):** {selr['selected']}")
    L.append(f"- кандидатов: {selr['candidates'] or '—'}")
    if selr["fallback_reason"]:
        L.append(f"- fallback: {selr['fallback_reason']}")
    L.append(f"- point net EV отобранных: {selr['selected_point_ev']}")
    L.append(f"- все 6 гипотез протоколированы: {selr['all_6_protocoled']}")
    sa = r["sanity"]
    L.append(f"- **sanity (диагностика, не гейт)** lead={sa['lead']}: placebo mean "
             f"{_mm(sa['placebo']['mean_pct'])} (хуже lead = {sa['placebo']['worse_than_lead']}); "
             f"стресс +15′ mean {_mm(sa['stress15']['mean_pct'])}, знак сохранён = "
             f"{sa['stress15']['sign15_preserved']}")
    fdr = r["fdr_bh_10"]
    sig = sum(1 for t in fdr["tests"].values() if t["significant"]) if fdr.get("tests") else 0
    L.append(f"- **FDR (BH q=0.10)** по p_mean vs comp: {fdr['n_tests']} тестов, "
             f"значимых {sig}; значимые: {[k for k, t in fdr['tests'].items() if t['significant']] or '—'}")
    L.append(f"- гейт: {r['gate']['gate_type']}; единственный числовой порог "
             f"T-20261217-54 (только D5); переход **{r['gate']['transition']}**")
    inv = r["invariants"]
    ok = "PASS" if r["gate"]["invariants_ok"] else "FAIL"
    L.append(f"\n## Инварианты D1 → **{ok}**")
    for k, v in inv.items():
        L.append(f"- {k}: **{v}**")
    L.append(f"- тайминг: {r['timing_s']}")
    L.append("\n- `test` не читался; frozen read-only; цель/риск/сплит/порог T-20261217-54 не менялись; "
             "живая торговля запрещена (G7/G8); `data/raw/forward` не используется; CPU-only (40u), "
             "GPU не задействован (D1 без GPU по плану §3).")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
