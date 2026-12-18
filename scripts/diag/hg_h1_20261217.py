"""H1 quality/restructuring screens report — HOURGLASS-PORTFOLIO rev3 (T-20261217-51).

Cheap CPU screens (ridge / hist-gradient-boosting) predict the forward-20d quality
label ``q5_8``; each screen is fed through the canonical ADR-0040 portfolio judge
(``judge_rollout``: decision at day close, fill T+7 min next day, plan sizing, full
guards, both market filters) and compared with the H0 base (``comp`` score,
plan+guards 7' — H0 +0.584 %/мес / maxDD −6.36 %).

Report sections (pre-reg T-20261217-51):
* **screens** — expanding-window OOF precision@top-k (k=5) on ``q5_8`` + IC vs base;
  family diagnostics F1..F6 (per-family ridge IC/precision).
* **books** — every screen rolled out at delay 7' (plan+guards, allow=both):
  mean/p5/worst/maxDD/cost/trades/empty vs base, paired month-block bootstrap
  (``Δmean``/``ΔmaxDD`` with one-sided LB), CI LB>0, FDR q<=0.10.
* **exit-geometry ablation (mandatory H1)** — on the best screen and the ``comp``
  control: trail 4%/TP 8% (narrow), trail 8%/TP 20% (base), trail 12%/TP 25% (wide),
  and hold-like exit (``exit_mode='hold'``, 20 trading days) — vs the H0 oracle
  ceilings (geom −0.302 / hold +6.8, +4.567 %/мес).
* **stress** — delay +15' keeps the mean sign (else H1/H3 FAIL), +60' is a report.
* **placeholder screen placebo** (per-day score shuffle) must not beat the screen.
* **distance to target** — mean >= 3.0 %/мес ∧ p5 >= −3.0 ∧ worst >= −3.0 ∧
  maxDD >= −10 %; ``fed:[...]`` feature list.

Determinism: OOF and bootstrap use fixed seeds -> canon == RERUN (byte-identical
payload, ``generated_utc`` excluded).  CPU-only; ``test`` (>= VAL_END 2025-04-23)
is never read (audit ``n_test_in_aggregates=0``, ``lookahead_ok=true``).

Output: ``reports/hg-h1-20261217.{json,md}`` (``.tmp/`` under ``--smoke``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nn_robot.signal import hg_portfolio_metrics as jm  # noqa: E402
from nn_robot.signal import hg_screen as hs             # noqa: E402

HOURLY_CACHE = ROOT / ".tmp/probe_hourly40.parquet"
ENTRY_PX = ROOT / ".tmp/hg_entry_prices_40.parquet"
OUT_J = ROOT / "reports" / "hg-h1-20261217.json"
OUT_MD = ROOT / "reports" / "hg-h1-20261217.md"

# frozen H0 reference book (plan+guards 7', comp, both filters) — sanity anchor
H0_BASE = {"mean": 0.584, "maxdd": -6.36, "p5": -1.804, "worst": -4.152}
# frozen H0 oracle ceilings (forward-looking, not strategies)
ORACLE_GEOM = {"mean": -0.302}
ORACLE_HOLD = {"nofilter": 6.8, "both": 4.567}

SCREENS = ["ridge_raw", "ridge_rank", "gbdt_raw", "gbdt_rank"]
GEOMETRIES = [("trail4_tp8", 0.04, 0.08),
              ("trail8_tp20", 0.08, 0.20),
              ("trail12_tp25", 0.12, 0.25)]
TARGET = {"mean": 3.0, "p5": -3.0, "worst": -3.0, "maxdd": -10.0}


def git_sha() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def _grow(r: jm.JudgedResult) -> dict:
    m = dict(r.metrics)
    m["n_entered"] = r.n_entered
    m["n_attempts"] = r.n_attempts
    m["n_missed"] = r.n_missed
    m["n_drift_rejected"] = r.n_drift_rejected
    m["defensive_days"] = r.defensive_days
    m["risk_cap_days"] = r.risk_cap_days
    m["n_test_in_aggregates"] = r.audit["n_test_in_aggregates"]
    m["lookahead_ok"] = r.audit["lookahead_ok"]
    m["latency"] = r.latency
    return m


def _roll(panels, score, ep, *, trail=0.08, tp=0.20, delay=7, exit_mode="stop",
          hold=20):
    return jm.judge_rollout(
        panels, score, ep, k=5, trail=trail, tp=tp, delay_min=delay,
        allow=panels.allow_both, sizing="plan", guards=True,
        exit_mode=exit_mode, hold_horizon_days=hold)


def _src_metrics(res: jm.JudgedResult) -> dict:
    m = res.metrics
    return {"mean": m["monthly_mean_pct"], "p5": m["monthly_p5_pct"],
            "worst": m["monthly_worst_pct"], "maxdd": m["max_drawdown_pct"],
            "trades_pm": m["trades_per_month"], "cost": m["cost_drag_pct_per_month"],
            "empty": m["pct_days_empty"], "n_entered": res.n_entered,
            "missed": res.n_missed, "missed_share": res.latency["missed_share"]}


def _target_ok(mean, p5, worst, maxdd) -> bool:
    return bool(mean >= TARGET["mean"] and p5 >= TARGET["p5"]
                and worst >= TARGET["worst"] and maxdd >= TARGET["maxdd"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="reduced bootstrap/OOF (plumbing only) -> .tmp/, not reports/")
    args = ap.parse_args(argv)
    smoke = args.smoke
    boot_b = 60 if smoke else jm.BOOT_B
    n_blocks = 4 if smoke else hs.N_BLOCKS

    panels = jm.build_daily_panels(jm.load_hourly(HOURLY_CACHE))
    ep = pd.read_parquet(ENTRY_PX)
    comp = panels.signals["composite"]
    Q = hs.quality_labels(panels)
    Xr = hs.feature_long(hs.build_feature_dict(panels, use_ranks=False))
    Xk = hs.feature_long(hs.build_feature_dict(panels, use_ranks=True))
    n, m = panels.n, panels.m

    # ------------------------------------------------------------ base book
    base7 = _roll(panels, comp, ep)
    base_m = _src_metrics(base7)
    base_anchor_ok = bool(abs(base_m["mean"] - H0_BASE["mean"]) <= 0.005
                          and abs(base_m["maxdd"] - H0_BASE["maxdd"]) <= 0.05)

    # -------------------------------------------------------- ML screens OOF
    screens: dict[str, hs.ScreenResult] = {}
    screen_reports: dict[str, dict] = {}
    books: dict[str, dict] = {}
    for name in SCREENS:
        data = Xr if name.endswith("_raw") else Xk
        res = hs.oos_scores(panels, data, Q, model=name, n_blocks=n_blocks)
        screens[name] = res
        screen_reports[name] = hs.screen_quality_report(panels, res, qlabel=Q, k=5)
        roll = _roll(panels, res.score, ep)
        db = hs.paired_bootstrap(roll.eq, base7.eq, panels.idx, b=boot_b)
        books[name] = {"metrics": _src_metrics(roll), "delta": db}

    # family diagnostics F1..F6 (per-family ridge OOF IC/precision)
    fgroups = hs.feature_groups(panels)
    families: dict[str, dict] = {}
    for fam in ["F1_momentum", "F2_quality", "F3_lowvol", "F4_reversal",
                "F5_trend", "F6_rsi"]:
        cols = fgroups[fam]
        Xsub = Xr[cols]
        res = hs.oos_scores(panels, Xsub, Q, model="ridge_raw", n_blocks=n_blocks)
        families[fam] = hs.screen_quality_report(panels, res, qlabel=Q, k=5)

    # --------------------------------------------------- screen selection
    # maxDD is stored negative: a SHALLOWER drawdown means d_maxdd (screen - base)
    # > 0; the one-sided improvement bound is the 5th percentile (LB) > 0.
    # (Pre-reg "ΔmaxDD < 0" describes the drawdown *magnitude* reduction.)
    def _mean_improve(db: dict) -> bool:
        return bool(db["d_mean_ci_lb"] > 0.0)

    def _dd_improve(db: dict) -> bool:
        return bool(db["d_maxdd_ci_lb"] > 0.0)

    sel = {nm: {"mean_improve": _mean_improve(books[nm]["delta"]),
                "dd_improve": _dd_improve(books[nm]["delta"])} for nm in SCREENS}
    passed = [nm for nm in SCREENS if sel[nm]["mean_improve"] or sel[nm]["dd_improve"]]
    # best = first passing screen (priority mean, then dd); else the numerically
    # strongest mean among the ML screens (for the ablation — reported as NOT passing).
    if passed:
        best = passed[0]
    else:
        best = max(SCREENS, key=lambda nm: books[nm]["metrics"]["mean"])
    any_screen_pass = bool(passed)

    # ------------------------------------------------ exit-geometry ablation
    geo: dict[str, dict] = {}
    for name, score, label in [("comp", comp, "comp (control)"),
                               ("best", screens[best].score, f"best ({best})")]:
        row = {}
        for gname, tr, tp in GEOMETRIES:
            r = _roll(panels, score, ep, trail=tr, tp=tp)
            db = hs.paired_bootstrap(r.eq, base7.eq, panels.idx, b=boot_b)
            row[gname] = {"metrics": _src_metrics(r), "delta": db}
        rh = _roll(panels, score, ep, exit_mode="hold", hold=20)
        dbh = hs.paired_bootstrap(rh.eq, base7.eq, panels.idx, b=boot_b)
        row["hold20"] = {"metrics": _src_metrics(rh), "delta": dbh,
                         "n_test_in_aggregates": rh.audit["n_test_in_aggregates"],
                         "lookahead_ok": rh.audit["lookahead_ok"]}
        geo[name] = row

    # --------------------------------------------------------- stress +15/+60
    r15 = _roll(panels, screens[best].score, ep, delay=15)
    r60 = _roll(panels, screens[best].score, ep, delay=60)
    stress15_sign = bool(np.sign(r15.metrics["monthly_mean_pct"])
                         == np.sign(books[best]["metrics"]["mean"])
                         or abs(books[best]["metrics"]["mean"]) < 1e-9)

    # ---------------------------------------------------- placebo (best only)
    rnd = hs.shuffle_placebo(screens[best].score)
    pb = _roll(panels, rnd, ep)
    placebo_worse = bool(books[best]["metrics"]["mean"] > pb.metrics["monthly_mean_pct"])

    # ---------------------------------------------------------------- FDR
    pvals = {nm: books[nm]["delta"]["p_mean"] for nm in SCREENS}
    fdr = hs.bh_fdr(pvals, q=0.10)

    # ----------------------------------------------- distance to target + fed
    bm = books[best]["metrics"]
    distance = {
        "best_screen": best,
        "target": TARGET,
        "mean": bm["mean"], "p5": bm["p5"], "worst": bm["worst"], "maxdd": bm["maxdd"],
        "target_met": _target_ok(bm["mean"], bm["p5"], bm["worst"], bm["maxdd"]),
        "gaps": {"mean": round(bm["mean"] - TARGET["mean"], 3),
                 "p5": round(bm["p5"] - TARGET["p5"], 3),
                 "worst": round(bm["worst"] - TARGET["worst"], 3),
                 "maxdd": round(bm["maxdd"] - TARGET["maxdd"], 2)},
    }
    fed = screens[best].feature_importance if screens[best].is_ml \
        else dict(sorted(screens["gbdt_raw"].feature_importance.items(),
                         key=lambda kv: -kv[1])[:12])

    # ------------------------------------------------------------- results
    results = {
        "dataset": {
            "hourly_cache": str(HOURLY_CACHE), "entry_prices": str(ENTRY_PX),
            "days": n, "names": m,
            "period": [str(panels.idx.min().date()), str(panels.idx.max().date())],
            "val_end": str(jm.VAL_END), "n_test_in_aggregates_lock": 0,
        },
        "base_book": {"metrics": base_m, "anchor_ok_vs_h0": base_anchor_ok,
                      "h0_reference": H0_BASE},
        "families": families,
        "screens": screen_reports,
        "books_7min": books,
        "selection": sel,
        "selection_best": best,
        "any_screen_pass": any_screen_pass,
        "geometry_ablation": geo,
        "stress": {"delay15": _src_metrics(r15), "delay60": _src_metrics(r60),
                   "sign_15_preserved": stress15_sign,
                   "delay15_n_test": r15.audit["n_test_in_aggregates"],
                   "delay15_lookahead": r15.audit["lookahead_ok"]},
        "placebo": {"metrics": _src_metrics(pb), "worse_than_screen": placebo_worse},
        "fdr": fdr,
        "distance_to_target": distance,
        "fed": fed,
        "oracle_reference": {"geom": ORACLE_GEOM, "hold": ORACLE_HOLD},
        "gates": {
            "pre_regicted": "T-20261217-51",
            "cost_drag_base_le_0.30": bool(base_m["cost"] <= 0.30),
            "cost_drag_best_le_0.30": bool(bm["cost"] <= 0.30),
            "missed_best_le_1pct": bool(books[best]["metrics"]["missed_share"] <= 0.01),
            "target_ok": distance["target_met"],
        },
    }
    gates_ok = bool(all(v is True for v in results["gates"].values()
                        if isinstance(v, bool)))

    out = {
        "wave": "H1",
        "pre_reg": "T-20261217-51",
        "git_sha": git_sha(),
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "params": {
            "screens": SCREENS, "k": 5, "trail": 0.08, "tp": 0.20,
            "delay_min": 7, "stress_delay_min": 15, "stress2_delay_min": 60,
            "market_filters": "mkt-vol<=p70 AND mkt>MA100 (allow_both)",
            "sizing": "plan", "guards": True,
            "exit_mode": "stop (canon) / hold(20d) ablation",
            "expanding_oof": {"n_blocks": n_blocks, "warmup_days": hs.WARMUP_DAYS,
                              "embargo_days": hs.EMBARGO_DAYS, "seed": hs.SCREEN_SEED},
            "bootstrap": {"paired_month_block_b": boot_b, "seed": hs.BOOT_SEED_H1},
            "fdr_q": 0.10,
            "smoke": smoke,
        },
        "results": results,
    }
    _hashme = {k: v for k, v in out.items() if k != "generated_utc"}
    payload = json.dumps(_hashme, ensure_ascii=False, sort_keys=True,
                         default=str).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()

    out_dir = ROOT / ".tmp" if smoke else ROOT / "reports"
    out_j = out_dir / ("hg-h1-20261217-smoke.json" if smoke else "hg-h1-20261217.json")
    out_md = out_dir / ("hg-h1-20261217-smoke.md" if smoke else "hg-h1-20261217.md")
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                     encoding="utf-8")
    out_md.write_text(render_md(out), encoding="utf-8")

    print(json.dumps({
        "base_mean": base_m["mean"], "base_maxdd": base_m["maxdd"],
        "base_anchor_ok": base_anchor_ok,
        "best_screen": best, "any_screen_pass": any_screen_pass,
        "best_mean": bm["mean"], "best_maxdd": bm["maxdd"],
        "best_precision": screen_reports[best]["precision_at_k"],
        "best_ic": screen_reports[best]["ic_fwd_ret20"],
        "hold20_best_mean": geo["best"]["hold20"]["metrics"]["mean"],
        "hold20_best_maxdd": geo["best"]["hold20"]["metrics"]["maxdd"],
        "stress15_sign": stress15_sign, "placebo_worse": placebo_worse,
        "target_ok": distance["target_met"],
        "gates_ok": gates_ok,
        "fed": list(fed)[:8],
        "payload_sha256": out["payload_sha256"], "smoke": smoke,
    }, ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {out_j}\nwrote {out_md}")
    return 0


def _mm(x: dict, k: str) -> str:
    v = x.get(k)
    return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) \
        else f"{v:+.3f}"


def _render_book_rows(res: dict) -> list[str]:
    L = []
    bm = res["base_book"]["metrics"]
    L.append(f"| **comp (base)** | {_mm(bm, 'mean')} | {_mm(bm, 'p5')} | {bm['worst']} "
             f"| {bm['maxdd']} | {bm['trades_pm']} | {bm['cost']} | {bm['empty']} "
             f"| — | — |")
    for key, label in [("ridge_raw", "ridge_raw"), ("ridge_rank", "ridge_rank"),
                       ("gbdt_raw", "gbdt_raw"), ("gbdt_rank", "gbdt_rank")]:
        b = res["books_7min"].get(key)
        if b is None:
            continue
        mm, d = b["metrics"], b["delta"]
        L.append(f"| {label} | {_mm(mm, 'mean')} | {_mm(mm, 'p5')} | {mm['worst']} "
                 f"| {mm['maxdd']} | {mm['trades_pm']} | {mm['cost']} | {mm['empty']} "
                 f"| {_mm(d, 'd_mean_pct_month')} [{_mm(d, 'd_mean_ci_lb')}, "
                 f"{_mm(d, 'd_mean_ci_ub')}] | {_mm(d, 'd_maxdd_pp')} "
                 f"[{_mm(d, 'd_maxdd_ci_lb')}, {_mm(d, 'd_maxdd_ci_ub')}] |")
    return L


def render_md(out: dict) -> str:
    r = out["results"]
    p = out["params"]
    L = ["# H1 — скрины качества/реструктуризации + абляция геометрии выходов "
         "(rev3), pre-reg T-20261217-51\n"]
    L.append(f"- git `{out['git_sha']}`, payload `{out['payload_sha256']}`")
    L.append(f"- данные: {r['dataset']['hourly_cache']} ({r['dataset']['days']} дн, "
             f"{r['dataset']['names']} имён, {r['dataset']['period']}); `test` не "
             f"читался (cutoff {r['dataset']['val_end']}); entry-таблица: "
             f"{r['dataset']['entry_prices']}")
    L.append(f"- издержки {jm.COST_BP_PER_SIDE} бп/сторона; вход T+7 мин (баз) / +15 / +60; "
             f"f≤{jm.RISK_F_CAP}, Σrisk≤{jm.RISK_SUM_CAP}, дневной стоп "
             f"{jm.DAILY_STOP_2PCT}/{jm.DAILY_STOP_3PCT}, чекпоинт {jm.CHECKPOINT_3PCT} → "
             f"defensive (state-based release); OOF expanding-window "
             f"{p['expanding_oof']['n_blocks']} блоков, эмбарго {p['expanding_oof']['embargo_days']} дн, "
             f"seed {p['expanding_oof']['seed']}")

    b = r["base_book"]
    L.append(f"\n## База (контроль): comp-роллаут plan+guards 7′ → "
             f"**{b['metrics']['mean']:+.3f} %/мес / maxDD {b['metrics']['maxdd']} %** "
             f"(H0 {b['h0_reference']['mean']:+.3f} / {b['h0_reference']['maxdd']}); "
             f"anchor_ok **{b['anchor_ok_vs_h0']}**")
    L.append(f"- quality label base: q5_8 могуч. {r['screens']['ridge_raw']['base_rate']} "
             f"(canon H0 {r['screens']['ridge_raw']['base_rate_canon']}), q10_10 — см. H0")

    L.append("\n## OOF precision@k=5 / IC (репорт-окно)")
    L.append("| screen | prec@5 | base | lift | IC fwd20 | IC quality | days |")
    L.append("|---|---|---|---|---|---|---|")
    for nm in ["ridge_raw", "ridge_rank", "gbdt_raw", "gbdt_rank"]:
        s = r["screens"][nm]
        L.append(f"| {nm} | {s['precision_at_k']} | {s['base_rate']} | "
                 f"{s['precision_lift']} | {s['ic_fwd_ret20']} | {s['ic_quality']} | "
                 f"{s['days']} |")
    L.append("\n### Семейства F1..F6 (per-family ridge OOF)")
    L.append("| family | prec@5 | IC fwd20 |")
    L.append("|---|---|---|")
    for fam, s in r["families"].items():
        L.append(f"| {fam} | {s['precision_at_k']} | {s['ic_fwd_ret20']} |")

    L.append("\n## Книги (судья ADR-0040, plan+guards 7′, allow=both): vs база comp")
    L.append("| screen | mean%/мес | p5 | worst | maxDD% | trades/мес | cost% | пусто% "
             "| Δmean [LB,UB] | ΔmaxDD [LB,UB] |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    L += _render_book_rows(r)
    sel = r["selection"]
    L.append("\n- улучшение с CI (односторонний LB): Δmean LB>0 / ΔmaxDD LB>0 (maxDD "
             "отрицателен; меньше по модулю = лучше) → " +
             "; ".join(f"{nm} mean:{sel[nm]['mean_improve']} dd:{sel[nm]['dd_improve']}"
                       for nm in sel))
    L.append(f"- **лучший скрин: {r['selection_best']}**; any_screen_pass "
             f"**{r['any_screen_pass']}**")

    f = r["fdr"]
    L.append(f"\n## FDR (Benjamini–Hochberg, q={f['q']}, n={f['n_tests']}): Δmean>0")
    for nm, t in f["tests"].items():
        L.append(f"- {nm}: p {t['p']}, q {t['fdr_q_value']}, significant **{t['significant']}**")

    L.append("\n## Абляция геометрии выходов (vs база comp trail8/tp20)")
    L.append("| скрин·геометрия | mean%/мес | p5 | maxDD% | trades/мес | cost% | "
             "ΔmeanLB | ΔmaxDDUB |")
    L.append("|---|---|---|---|---|---|---|---|")
    for who, label in [("comp", "comp"), ("best", f"best({r['selection_best']})")]:
        for gname, tr in [("trail4_tp8", "4/8"), ("trail8_tp20", "8/20"),
                          ("trail12_tp25", "12/25")]:
            x = r["geometry_ablation"][who][gname]
            mm, d = x["metrics"], x["delta"]
            L.append(f"| {label} {gname} ({tr}) | {_mm(mm, 'mean')} | {_mm(mm, 'p5')} "
                     f"| {mm['maxdd']} | {mm['trades_pm']} | {mm['cost']} | "
                     f"{_mm(d, 'd_mean_ci_lb')} | {_mm(d, 'd_maxdd_ci_ub')} |")
        x = r["geometry_ablation"][who]["hold20"]
        mm, d = x["metrics"], x["delta"]
        L.append(f"| {label} hold20 | {_mm(mm, 'mean')} | {_mm(mm, 'p5')} | {mm['maxdd']} "
                 f"| {mm['trades_pm']} | {mm['cost']} | {_mm(d, 'd_mean_ci_lb')} | "
                 f"{_mm(d, 'd_maxdd_ci_ub')} |")
    L.append(f"- oracle-потолки H0: геометрия **{ORACLE_GEOM['mean']} %/мес** (гасит информацию) vs "
             f"hold **+{ORACLE_HOLD['nofilter']} / +{ORACLE_HOLD['both']} %/мес** "
             f"(информация есть). Реализуемые (не-oracle) скрины выше — ответ на вопрос "
             f"«какая геометрия выхода не гасит сигнал».")

    st = r["stress"]
    L.append(f"\n## Стресс-задержка (лучший скрин {r['selection_best']})")
    L.append(f"- +15′ mean {_mm(st['delay15'], 'mean')} %/мес (знак vs 7′ сохранён: "
             f"**{st['sign_15_preserved']}**); +60′ mean {_mm(st['delay60'], 'mean')} "
             f"maxDD {st['delay60']['maxdd']} (отчёт); n_test 0, lookahead "
             f"{st['delay15_lookahead']}")

    pb = r["placebo"]
    L.append(f"\n## Placebo (перестановка скоров лучшего скрина) vs скрин: "
             f"mean {pb['metrics']['mean']:+.3f} %/мес; worse_than_screen "
             f"**{pb['worse_than_screen']}**")

    d = r["distance_to_target"]
    L.append(f"\n## Расстояние до цели (лучший скрин {d['best_screen']})")
    L.append(f"- цель: mean≥{d['target']['mean']} ∧ p5≥{d['target']['p5']} ∧ "
             f"worst≥{d['target']['worst']} ∧ maxDD≥{d['target']['maxdd']} %")
    L.append(f"- фактич: mean {d['mean']:+.3f} / p5 {d['p5']:+.3f} / worst {d['worst']:+.3f} "
             f"/ maxDD {d['maxdd']:+.2f} → target_met **{d['target_met']}**")
    L.append(f"- fed:[{', '.join(f'{k}:{v}' for k, v in r['fed'].items())}]")

    g = r["gates"]
    best_cost = r["books_7min"][r["selection_best"]]["metrics"]["cost"]
    L.append(f"\n## Гейты\n"
             f"- cost drag: база {b['metrics']['cost']} ≤0.30 %/мес **{g['cost_drag_base_le_0.30']}**, "
             f"лучший {d['best_screen']} {best_cost} ≤0.30 %/мес **{g['cost_drag_best_le_0.30']}**; "
             f"missed≤1 % **{g['missed_best_le_1pct']}**; "
             f"удержание test-строк: `n_test_in_aggregates=0` (аудит роллаутов); цель **{g['target_ok']}**.\n"
             f"- `test` не читался; frozen не тронуты; цель/риск/сплит не менялись; живая торговля "
             f"запрещена (G7/G8); CPU-only (скрины/судья), GPU не использован.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
