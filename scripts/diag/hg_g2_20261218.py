"""G2 «Событийный трек X5 в часовом судье» — GOAL-3 (PLAN-20261218p, pre-reg T-20261218-57).

Frozen ``sf_ds1`` dividend events (M1a = SHORT ex-date, M1b = LONG announcement
5d; direction inside ``R``) expressed on the **hourly** G0 object
(:func:`nn_robot.signal.hg_hourly_judge.judge_rollout_hourly` with the G2
``sides`` short support): each usable event marks its secid as a candidate on
the entry day (score finite; M1a/M1b entry basis = d_ex / declared_date, PIT),
sized by the canonical plan sizing (f_i<=1.5 %, sum<=5 %), SL/TP with TP>=2*SL
(short mirrored), trailing each hour, guards (daily stop 2 %/-3 %, checkpoint
-3 % -> defensive), 7.25 bps/side, delay 7'.

For every scenario (presence_both primary + presence_long / presence_short /
dyield_both ablations): book vs the same-universe ``comp`` base via paired
month-block bootstrap (B=2000, seed 20261218) — the full H3-gate of plan §1:
mean >= 3.0 %/мес ∧ p5 >= -3.0 ∧ worst stopped >= -3.0 ∧ maxDD >= -10 ∧ CI LB>0
∧ FDR (BH q<=0.10) ∧ placebo хуже ∧ +15' знак сохранён ∧ cost drag <=0.30 ∧
missed <=1 % ∧ n_test_in_aggregates=0 ∧ lookahead_ok ∧ OOF IC >= IC_bar
(0.4145).  Sparse-event IC is computed honestly: usually undefined (<
MIN_IC_NAMES co-occurring events per slot) -> the IC gate fails by construction.

Branching per PLAN-20261218p §4: PASS -> D5 -> G3; FAIL ∧ G1 FAIL -> D6 -> X5
закрыт (``test`` не сжигать) -> G4.

Determinism: fixed seeds -> canon == RERUN byte-identical (payload excludes
``generated_utc`` and ``results.timing_s``).  CPU-only.  ``test`` (>= VAL_END
2025-04-23) never read.  Output: ``reports/hg-g2-20261218.{json,md}``.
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
from nn_robot.signal import hg_hourly_event as hge             # noqa: E402

HOURLY40 = ROOT / ".tmp/probe_hourly40.parquet"
ENTRY40 = ROOT / ".tmp/hg_hourly_entry_40.parquet"
SF_DS1 = hge.SF_DS1

OUT_J = ROOT / "reports" / "hg-g2-20261218.json"
OUT_MD = ROOT / "reports" / "hg-g2-20261218.md"

BOOT_SEED = 20261218            # paired month-block bootstrap (gate spec)
BOOT_B = 2000


def git_sha() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def _roll(panel, score, ent, *, allow, delay=7, trail=0.08, tp=0.20,
          k=5, sizing="plan", guards=True, sides=None):
    return hj.judge_rollout_hourly(panel, score, ent, k=k, trail=trail, tp=tp,
                                   delay_min=delay, allow=allow, sizing=sizing,
                                   guards=guards, sides=sides)


def _daily_allow_to_slots(panel: hj.HourlyPanel, allow_daily: np.ndarray) -> np.ndarray:
    n = panel.n
    out = np.zeros(n, dtype=bool)
    rank_map = {d: i for i, d in enumerate(sorted(set(int(d) for d in panel.day_idx)))}
    for s in range(n):
        out[s] = bool(allow_daily[rank_map[int(panel.day_idx[s])]])
    return out


def _book_block(panel, base, base_src, score, ent, allow, *, delay=7,
                sides=None, name=""):
    """Book + paired bootstrap + gate_result for one event scenario."""
    res = _roll(panel, score, ent, allow=allow, delay=delay, sides=sides)
    src = hsc.book_src(res)
    boot = hs.paired_bootstrap(pd.Series(res.eq, index=panel.hidx),
                               pd.Series(base.eq, index=panel.hidx),
                               b=BOOT_B, seed=BOOT_SEED)
    gate = hsc.gate_result(base_src, src, boot)
    return {
        "name": name,
        "book": src,
        "boot": {"d_mean_pct_month": boot["d_mean_pct_month"],
                 "d_mean_ci_lb": boot["d_mean_ci_lb"],
                 "d_maxdd_pp": boot["d_maxdd_pp"],
                 "d_maxdd_ci_lb": boot["d_maxdd_ci_lb"],
                 "p_mean": boot["p_mean"], "p_maxdd": boot["p_maxdd"],
                 "n_months": boot["n_months"]},
        "gate": {k: gate[k] for k in ("d_mean_ok", "d_maxdd_ok", "book_ok",
                                      "cost_ok", "missed_ok",
                                      "n_test_in_aggregates", "lookahead_ok")},
        "res": res,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="plumbing only -> .tmp/, bootstrap reduced")
    args = ap.parse_args(argv)
    smoke = args.smoke
    b = 200 if smoke else BOOT_B
    out_dir = ROOT / ".tmp" if smoke else ROOT / "reports"
    out_j = out_dir / ("hg-g2-20261218-smoke.json" if smoke else "hg-g2-20261218.json")
    out_md = out_dir / ("hg-g2-20261218-smoke.md" if smoke else "hg-g2-20261218.md")

    t0 = time.time()
    h = jm.load_hourly(HOURLY40)
    ent = pd.read_parquet(ENTRY40)
    panel = hj.build_hourly_panels(h)
    daily_panels = jm.build_daily_panels(h)
    allow = _daily_allow_to_slots(panel, daily_panels.allow_both)

    # base comp book (same universe, long-only canonical G0 object)
    comp_h = hj.daily_composite_scores(panel, daily_panels.signals, "composite")
    base = _roll(panel, comp_h, ent, allow=allow)
    base_src = hsc.book_src(base)

    # usable events
    events = hge.load_events(SF_DS1)
    ev, ev_audit = hge.usable_events(events, panel)
    sdf_all, sides_all = hge.build_event_scores(panel, ev, "presence")
    ev_long = ev[ev["direction"] == hge.M1B_DIR]
    ev_short = ev[ev["direction"] == hge.M1A_DIR]
    sdf_la, sides_la = hge.build_event_scores(panel, ev_long, "presence")
    sdf_sh, sides_sh = hge.build_event_scores(panel, ev_short, "presence")
    sdf_dy, sides_dy = hge.build_event_scores(panel, ev, "dyield")

    scenarios = {
        "presence_both": (sdf_all, sides_all, "presence", "M1a short + M1b long"),
        "presence_long": (sdf_la, sides_la, "presence", "M1b long only"),
        "presence_short": (sdf_sh, sides_sh, "presence", "M1a short only"),
        "dyield_both": (sdf_dy, sides_dy, "dyield", "M1a+M1b, score=dyield(PIT)"),
    }

    t1 = time.time()
    out_sc: dict[str, dict] = {}
    for key, (sdf, sd, mode, desc) in scenarios.items():
        blk = _book_block(panel, base, base_src, sdf, ent, allow,
                          sides=sd, name=desc)
        ic = hge.sparse_ic_audit(panel, sdf)
        ms = hge.apply_monthly_stop(
            pd.Series(pd.Series(blk["res"].eq, index=panel.hidx)
                      .resample("ME").last().pct_change().dropna().to_numpy() * 100))
        out_sc[key] = {
            "mode": mode, "description": desc,
            "book": blk["book"], "boot": blk["boot"], "gate": blk["gate"],
            "sparse_ic": ic,
            "monthly_stop": ms,
            "res": blk["res"],
        }
        if smoke:
            print(f"[{key}] mean={blk['book']['mean']} maxdd={blk['book']['maxdd']} "
                  f"trades={blk['book']['trades_pm']} cost={blk['book']['cost']}",
                  flush=True)

    # placebo + +15' on the primary (presence_both)
    primary = "presence_both"
    pv = hge.event_placebo(ev, panel, seed=hge.PLACEBO_SEED)
    p_sdf, p_sd = hge.build_event_scores(panel, pv, "presence")
    pblk = _book_block(panel, base, base_src, p_sdf, ent, allow, sides=p_sd,
                       name="placebo")
    pub = out_sc[primary]
    pub["placebo_mean_pct"] = round(pblk["book"]["mean"], 4)
    pub["placebo_worse"] = bool(pblk["book"]["mean"] < pub["book"]["mean"])
    s15 = _roll(panel, sdf_all, ent, allow=allow, delay=15, sides=sides_all)
    pub["stress15_mean_pct"] = round(s15.metrics["monthly_mean_pct"], 4)
    pub["sign15_preserved"] = bool(
        np.sign(s15.metrics["monthly_mean_pct"]) == np.sign(pub["book"]["mean"]))

    # FDR across scenarios (p_mean, one-sided improvement vs comp)
    pvals = {k: v["boot"]["p_mean"] for k, v in out_sc.items() if v["boot"]["p_mean"] is not None}
    fdr = hs.bh_fdr(pvals, q=0.10) if pvals else {"n_tests": 0, "tests": {}}

    # per-scenario full-H3 gate
    pass_rows = []
    for k, v in out_sc.items():
        g = v["gate"]
        bk = v["book"]
        ms = v["monthly_stop"]
        ic = v["sparse_ic"]
        # H3-gate §1 absolute + infra
        ok_mean = bool(bk["mean"] >= 3.0)
        ok_p5 = bool(bk["p5"] >= -3.0)
        ok_worst = bool(ms["worst_stopped_ge_floor"])
        ok_dd = bool(bk["maxdd"] >= -10.0)
        ok_ci = bool(g["book_ok"] and v["boot"]["d_mean_ci_lb"] > 0)
        ok_ic = bool(ic["meets_ic_bar"])
        ok_cost = bool(g["cost_ok"])
        ok_missed = bool(g["missed_ok"])
        ok_audit = bool(g["n_test_in_aggregates"] == 0 and g["lookahead_ok"])
        ok_fdr = bool(fdr["tests"].get(k, {}).get("significant", False))
        ok_placebo = bool(v.get("placebo_worse", False))
        ok_sign = bool(v.get("sign15_preserved", False))
        v["h3"] = {
            "mean_ge_3": ok_mean, "p5_ge_minus3": ok_p5, "worst_ge_minus3": ok_worst,
            "maxdd_ge_minus10": ok_dd, "ci_lb_gt_0": ok_ci, "ic_ge_ic_bar": ok_ic,
            "cost_ok": ok_cost, "missed_ok": ok_missed, "audit_ok": ok_audit,
            "fdr_q_le_0_1": ok_fdr, "placebo_worse": ok_placebo,
            "sign15_preserved": ok_sign,
            "pass": bool(all([ok_mean, ok_p5, ok_worst, ok_dd, ok_ci, ok_ic,
                              ok_cost, ok_missed, ok_audit, ok_fdr, ok_placebo,
                              ok_sign])),
        }
        if v["h3"]["pass"]:
            pass_rows.append(k)

    any_pass = bool(pass_rows)
    branch = ("D5 -> G3" if any_pass else
              "D6 -> X5 закрыт (test не сжигать) -> G4  [G1 also FAIL]")

    results = {
        "frequency": "hourly",
        "judge": {"k": 5, "trail": 0.08, "tp": 0.20, "delay_min": 7,
                  "sizing": "plan", "guards": True, "allow": "both",
                  "cost_bp_per_side": jm.COST_BP_PER_SIDE,
                  "shorts": "optional `sides` (M1a=-1, M1b=+1), default long-only"},
        "base_comp": base_src,
        "events": ev_audit,
        "scenarios": {k: {kk: vv for kk, vv in v.items() if kk != "res"}
                      for k, v in out_sc.items()},
        "fdr_bh": fdr,
        "gate": {
            "pre_reg": "T-20261218-57",
            "ic_bar": hge.IC_BAR,
            "h3_formula": ("mean>=3.0 ∧ p5>=-3.0 ∧ worst stopped>=-3.0 ∧ "
                           "maxDD>=-10 ∧ CI LB>0 ∧ FDR q<=0.10 ∧ placebo ∧ "
                           "+15′ ∧ cost<=0.30 ∧ missed<=1 % ∧ n_test=0 ∧ "
                           "lookahead ∧ OOF IC>=IC_bar"),
            "any_scenario_pass": any_pass,
            "passing_scenarios": pass_rows,
            "branch": branch,
        },
        "audit": {
            "n_test_in_aggregates": int(base.audit["n_test_in_aggregates"]),
            "lookahead_ok": bool(base.audit["lookahead_ok"]),
            "n_slots": panel.n, "n_names": panel.m,
        },
        "timing_s": {"build": round(t1 - t0, 1), "total": round(time.time() - t0, 1)},
    }

    out = {
        "wave": "G2",
        "pre_reg": "T-20261218-57",
        "git_sha": git_sha(),
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "params": {
            "universe": "40u", "source": str(SF_DS1.relative_to(ROOT)),
            "score_modes": ["presence", "dyield"],
            "bootstrap": {"b": b, "seed": BOOT_SEED, "block": "month"},
            "placebo": {"seed": hge.PLACEBO_SEED},
            "smoke": smoke,
        },
        "results": results,
    }
    _hashme = {k: v for k, v in out.items() if k != "generated_utc"}
    _hashme["results"] = {kk: vv for kk, vv in out["results"].items() if kk != "timing_s"}
    payload = json.dumps(_hashme, ensure_ascii=False, sort_keys=True, default=str) \
        .encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                     encoding="utf-8")
    out_md.write_text(render_md(out), encoding="utf-8")

    print(json.dumps({
        "wave": "G2", "smoke": smoke,
        "n_usable_events": ev_audit["n_usable"],
        "by_family": ev_audit["by_family"],
        "any_scenario_pass": any_pass, "passing": pass_rows,
        "primary_mean": out_sc[primary]["book"]["mean"],
        "primary_maxdd": out_sc[primary]["book"]["maxdd"],
        "primary_cost": out_sc[primary]["book"]["cost"],
        "ic": out_sc[primary]["sparse_ic"]["mean_ic"],
        "payload_sha256": out["payload_sha256"],
    }, ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {out_j}\nwrote {out_md}")
    print(f"branch: {branch}")
    return 0


def _mm(x):
    return "-" if x is None else f"{x:+.3f}"


def render_md(out: dict) -> str:
    r = out["results"]
    L = ["# G2 — событийный трек X5 в часовом судье (GOAL-3, часовая частота), pre-reg T-20261218-57\n"]
    L.append(f"- git `{out['git_sha']}`, payload `{out['payload_sha256']}`")
    L.append(f"- вход: frozen `sf_ds1` ({r['events']['n_events_trainval']} train/val, "
             f"{r['events']['n_usable']} usable on 40u: {r['events']['by_family']}); "
             f"часовой судья G0 + `sides` (M1a short, M1b long), план-сайзинг, guards, 7′")
    L.append(f"- base comp: {_mm(r['base_comp']['mean'])}/maxDD {r['base_comp']['maxdd']}, "
             f"cost {r['base_comp']['cost']}, empty {r['base_comp']['empty']}%")
    L.append(f"- **IC_bar (G0) = {r['gate']['ic_bar']}** (спарс-событийный гейт)")
    L.append("")
    L.append("| сценарий | book mean | p5 | worst(stop) | maxDD | cost | trades/мес | "
             "Δmean | LB | p | IC | placebo | +15′ | H3 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, v in sorted(r["scenarios"].items()):
        b = v["book"]; bt = v["boot"]; ms = v["monthly_stop"]; ic = v["sparse_ic"]; h3 = v["h3"]
        L.append(f"| {k} | {_mm(b['mean'])} | {_mm(b['p5'])} | {_mm(ms['worst_stopped_pct'])} "
                 f"| {b['maxdd']} | {b['cost']} | {b['trades_pm']} | {_mm(bt['d_mean_pct_month'])} "
                 f"| {_mm(bt['d_mean_ci_lb'])} | {bt['p_mean']} | {ic['mean_ic']} "
                 f"| {'✅' if v.get('placebo_worse') else '—'} "
                 f"| {'✅' if v.get('sign15_preserved') else '—'} "
                 f"| {'✅' if h3['pass'] else '—'} |")
    g = r["gate"]
    L.append(f"\n**Гейт → any_scenario_pass = {g['any_scenario_pass']}** "
             f"(прошёл: {g['passing_scenarios'] or '—'})")
    L.append(f"- ветвление §4: **{g['branch']}**")
    L.append(f"- sparse-IC: {r['scenarios']['presence_both']['sparse_ic']['note']}; "
             f"max_finite_per_slot = {r['scenarios']['presence_both']['sparse_ic']['max_finite_per_slot']}"
             f" < {r['scenarios']['presence_both']['sparse_ic']['min_names']}")
    L.append(f"- FDR: {r['fdr_bh']['n_tests']} тестов, значимых: "
             f"{sum(1 for t in r['fdr_bh']['tests'].values() if t['significant']) if r['fdr_bh']['tests'] else 0}")
    L.append("\n- `test` не читался (n_test_in_aggregates=0); frozen `sf_ds1` read-only; "
             "цель/риск/сплит/гейт T-20261217-54 не менялись; живая торговля запрещена (G7/G8); CPU-only.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
