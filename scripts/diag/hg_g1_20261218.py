"""G1 «Часовые скрины и правила» — GOAL-3 (PLAN-20261218p, pre-reg T-20261218-56).

Hourly quality screens (S_H0/S_H1/S_H2/S_M/S_ALL on the 40-name universe; S_U on the
153-name wide universe) with forward-H quality labels H in {8, 24} (embargo = H slots),
models ridge_rank + HistGB_rank (per-slot cross-sectional rank features), OOF scores fed
through the G0 hourly judge (plan sizing, guards, allow=both, delay 7').  For every
(screen, model, H): OOF IC vs fwd-H-own-bar return (gate: >= IC_bar=0.4145), book vs the
same-universe comp base via paired month-block bootstrap (B=2000, seed 20261218), FDR
(BH q<=0.10), placebo (day/slot shuffle), +15' stress (sign preserved), cost drag<=0.30,
missed<=1 %, n_test_in_aggregates=0, lookahead_ok.

Gate: any_screen_pass (book deltas with one-sided CI LB>0) AND FDR AND placebo AND +15'
AND cost/missed/audit AND OOF IC >= IC_bar.  Branching per PLAN-20261218p §4: PASS -> G3
(D2); PASS ∧ IC<IC_bar -> G2 (D3); FAIL -> G2 (D4).

Determinism: fixed seeds -> canon == RERUN byte-identical (payload excludes
``generated_utc`` and ``timing_s``).  CPU-only.  ``test`` (>= VAL_END 2025-04-23) never
read (panel/entry asserts + audit).  Output: ``reports/hg-g1-20261218.{json,md}``.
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

from nn_robot.signal import hg_portfolio_metrics as jm      # noqa: E402
from nn_robot.signal import hg_hourly_judge as hj           # noqa: E402
from nn_robot.signal import hg_hourly_screen as hsc         # noqa: E402
from nn_robot.signal import hg_screen as hs                # noqa: E402

HOURLY40 = ROOT / ".tmp/probe_hourly40.parquet"
ENTRY40 = ROOT / ".tmp/hg_hourly_entry_40.parquet"
HOURLY300 = ROOT / ".tmp/hg_hourly_300.parquet"
ENTRY300 = ROOT / ".tmp/hg_hourly_entry_300.parquet"

OUT_J = ROOT / "reports" / "hg-g1-20261218.json"
OUT_MD = ROOT / "reports" / "hg-g1-20261218.md"


def git_sha() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def _roll(panel, score, ent, *, default_allow, delay=7, trail=0.08, tp=0.20,
          k=5, sizing="plan", guards=True):
    return hj.judge_rollout_hourly(panel, score, ent, k=k, trail=trail, tp=tp,
                                   delay_min=delay, allow=default_allow,
                                   sizing=sizing, guards=guards)


def _daily_allow_to_slots(panel: hj.HourlyPanel, allow_daily: np.ndarray) -> np.ndarray:
    n = panel.n
    out = np.zeros(n, dtype=bool)
    rank_map = {d: i for i, d in enumerate(sorted(set(int(d) for d in panel.day_idx)))}
    for s in range(n):
        out[s] = bool(allow_daily[rank_map[int(panel.day_idx[s])]])
    return out


def run_universe(h: pd.DataFrame, ent: pd.DataFrame, label: str, screens: list[str],
                 *, n_blocks: int, smoke: bool) -> dict:
    """Run the screen battery for one universe; return the results sub-block."""
    panel = hj.build_hourly_panels(h)
    daily_panels = jm.build_daily_panels(h)
    allow = _daily_allow_to_slots(panel, daily_panels.allow_both)

    # base comp book (same universe) — reference for every screen/H
    comp_h = hj.daily_composite_scores(panel, daily_panels.signals, "composite")
    base = _roll(panel, comp_h, ent, default_allow=allow)
    base_src = hsc.book_src(base)
    base_dd = base.metrics["max_drawdown_pct"]
    base_mean = base.metrics["monthly_mean_pct"]

    # features (once per universe)
    daily_feats = hsc.hourly_daily_features(daily_panels)
    feats = hsc.hourly_feature_dict(panel, daily_feats=daily_feats, market=True)

    screens_out: dict[str, dict] = {}
    ic_rows: list[dict] = []
    for H in hsc.LABEL_H:
        Q = hsc.hourly_quality_labels(panel, H)
        for scn in screens:
            cols = hsc.screen_feature_names(scn, feats)
            Xraw = hsc.feature_long(feats, cols, panel)
            Xrank = hsc.rank_features_long(Xraw, panel)
            for model in hsc.MODELS:
                key = f"{scn}|{model}|H{H}"
                res = hsc.oos_scores_hourly(panel, Xrank, Q, screen=scn, model=model,
                                            H=H, n_blocks=n_blocks, warmup_days=hsc.WARMUP_DAYS,
                                            seed=hsc.G1_SEED)
                ic = hsc.oof_ic(panel, res.score, H)
                # score used for the book = OOF score (NaN outside OOF)
                book = _roll(panel, res.score, ent, default_allow=allow)
                book_src = hsc.book_src(book)
                boot = hs.paired_bootstrap(pd.Series(book.eq, index=panel.hidx),
                                           pd.Series(base.eq, index=panel.hidx),
                                           b=2000, seed=hsc.BOOT_SEED_G1)
                gate = hsc.gate_result(base_src, book_src, boot)
                # placebo: slot-wise shuffle, same judge, same allow
                shuf = hs.shuffle_placebo(res.score, seed=hsc.G1_SEED)
                pbook = _roll(panel, shuf, ent, default_allow=allow)
                placebo_mean = pbook.metrics["monthly_mean_pct"]
                # +15' stress of the screen book
                s15 = _roll(panel, res.score, ent, default_allow=allow, delay=15)
                s15_mean = s15.metrics["monthly_mean_pct"]
                screens_out[key] = {
                    "screen": scn, "model": model, "H": H,
                    "n_fits": res.n_fits, "dropped_blocks": res.dropped_blocks,
                    "oof_ic": ic,
                    "book": book_src,
                    "base_src": base_src,
                    "gate": gate,
                    "placebo_mean_pct": round(placebo_mean, 4),
                    "placebo_worse": bool(placebo_mean < book_src["mean"]),
                    "stress15_mean_pct": round(s15_mean, 4),
                    "sign15_preserved": bool(np.sign(s15_mean) == np.sign(book_src["mean"])),
                    "prec_at5": _precision_at_k(panel, res.score, Q, k=5),
                    "feature_importance": res.feature_importance,
                }
                ic_rows.append({
                    "key": key, "ic": ic["mean_ic"], "meets": ic["meets_ic_bar"],
                    "fee": None,
                })
                if smoke:
                    print(f"[{label}] {key} ic={ic['mean_ic']} mean={book_src['mean']} "
                          f"dd={book_src['maxdd']} p={gate['p_mean']}", flush=True)
    return {
        "label": label,
        "n_names": panel.m, "n_slots": panel.n,
        "base": base_src,
        "base_anchor_daily": None,
        "screens": screens_out,
    }


def _precision_at_k(panel, score: pd.DataFrame, Q: np.ndarray, k: int = 5) -> dict:
    """Diagnostic: mean fraction of the top-k-by-OOF-score names realizing quality_H."""
    S = score.to_numpy(float)
    precs, ics_q = [], []
    base_num, base_den = 0.0, 0
    for s in range(panel.n):
        qrow = Q[s]
        qfin = np.isfinite(qrow)
        if qfin.sum() >= k:
            base_num += float(np.nansum(qrow)); base_den += int(qfin.sum())
        fin = np.isfinite(S[s]) & qfin
        if fin.sum() < k:
            continue
        top = np.argsort(-S[s][fin], kind="stable")[:k]
        precs.append(float(qrow[fin][top].mean()))
        if np.nanstd(qfin.astype(float)) > 0:
            ics_q.append(spearman(S[s], qrow).statistic)
    base = base_num / base_den if base_den else float("nan")
    return {
        "precision_at_5": round(float(np.mean(precs)), 4) if precs else None,
        "base_rate": round(base, 4),
    }


def spearman(a: np.ndarray, b: np.ndarray) -> object:
    from scipy.stats import spearmanr
    return spearmanr(a, b, nan_policy="omit")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="reduced blocks (plumbing only) -> .tmp/, not reports/")
    ap.add_argument("--blocks", type=int, default=None,
                    help="override N_BLOCKS (smoke plumbing)")
    ap.add_argument("--screen-filter", default=None,
                    help="comma list to run a subset (e.g. S_H0,S_H1)")
    args = ap.parse_args(argv)
    smoke = args.smoke
    n_blocks = args.blocks or (2 if smoke else hsc.N_BLOCKS)
    out_dir = ROOT / ".tmp" if smoke else ROOT / "reports"
    out_j = out_dir / ("hg-g1-20261218-smoke.json" if smoke else "hg-g1-20261218.json")
    out_md = out_dir / ("hg-g1-20261218-smoke.md" if smoke else "hg-g1-20261218.md")

    t0 = time.time()
    # ---- 40-name universe
    h40 = jm.load_hourly(HOURLY40)
    ent40 = pd.read_parquet(ENTRY40)
    scr40 = [s for s in ("S_H0", "S_H1", "S_H2", "S_M", "S_ALL")
             if args.screen_filter is None or s in args.screen_filter.split(",")]
    r40 = run_universe(h40, ent40, "40u", scr40, n_blocks=n_blocks, smoke=smoke)
    t1 = time.time()
    # ---- S_U wide universe
    scrU = ["S_U"] if (args.screen_filter is None or "S_U" in args.screen_filter.split(",")) else []
    rU = {}
    if scrU:
        h300 = jm.load_hourly(HOURLY300)
        ent300 = pd.read_parquet(ENTRY300)
        rU = run_universe(h300, ent300, "SU", scrU, n_blocks=n_blocks, smoke=smoke)
    t2 = time.time()

    # ---- FDR BH across all (screen, model, H) on p_mean (one-sided improvement)
    all_screens: dict[str, dict] = {}
    for r in (r40, rU):
        all_screens.update(r.get("screens", {}))
    pvals = {key: v["gate"]["p_mean"] for key, v in all_screens.items()}
    fdr = hs.bh_fdr(pvals, q=0.10)

    # ---- any_screen_pass
    any_pass = False
    pass_rows: list[str] = []
    for key, v in all_screens.items():
        g = v["gate"]
        book_ok = g["book_ok"] and g["cost_ok"] and g["missed_ok"] \
            and g["n_test_in_aggregates"] == 0 and g["lookahead_ok"]
        ic_ok = bool(v["oof_ic"]["meets_ic_bar"])
        fdr_ok = bool(fdr["tests"][key]["significant"])
        placebo_ok = bool(v["placebo_worse"])
        sign_ok = bool(v["sign15_preserved"])
        v["screen_pass"] = bool(book_ok and ic_ok and fdr_ok and placebo_ok and sign_ok)
        if v["screen_pass"]:
            any_pass = True
            pass_rows.append(key)

    results = {
        "frequency": "hourly",
        "screens": all_screens,
        "fdr_bh": fdr,
        "gate": {
            "pre_reg": "T-20261218-56",
            "ic_bar": hsc.IC_BAR,
            "any_screen_pass": any_pass,
            "passing_screens": pass_rows,
            "formula": ("any_screen_pass (Δmean>0 ∨ Δ|maxDD|<0, one-sided CI LB>0, "
                        "paired month-block B=2000 seed 20261218) ∧ FDR q≤0.10 ∧ "
                        "placebo ⊕ +15′ знак ∧ cost drag≤0.30 ∧ missed≤1 % ∧ "
                        "n_test=0 ∧ lookahead_ok ∧ OOF IC ≥ IC_bar"),
        },
        "universe": {"40u": r40, "SU": rU},
        "labels": {str(H): hsc.QUALITY_TH[H] for H in hsc.LABEL_H},
        "timing_s": {"40u": round(t1 - t0, 1), "SU": round(t2 - t1, 1)},
    }

    out = {
        "wave": "G1",
        "pre_reg": "T-20261218-56",
        "git_sha": git_sha(),
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "params": {
            "models": list(hsc.MODELS), "label_h": list(hsc.LABEL_H),
            "n_blocks": int(n_blocks), "warmup_days": hsc.WARMUP_DAYS,
            "embargo": "H slots", "seed": hsc.G1_SEED,
            "bootstrap": {"b": 2000, "seed": hsc.BOOT_SEED_G1, "block": "month"},
            "judge": {"k": 5, "trail": 0.08, "tp": 0.20, "delay_min": 7,
                      "sizing": "plan", "guards": True, "allow": "both"},
            "cost_bp_per_side": jm.COST_BP_PER_SIDE,
            "ic_bar_source": "G0 STATE §0 (max(MDE80=0.015, IC_req/3=0.4145))",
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
        "wave": "G1", "n_blocks": n_blocks, "smoke": smoke,
        "any_screen_pass": any_pass, "passing_screens": pass_rows,
        "n_tested": len(all_screens), "ic_bar": hsc.IC_BAR,
        "best_ic": round(max((v["oof_ic"]["mean_ic"] or -9) for v in all_screens.values()), 4)
        if all_screens else None,
        "best_book_mean": round(max(v["book"]["mean"] for v in all_screens.values()), 4)
        if all_screens else None,
        "payload_sha256": out["payload_sha256"], "smoke": smoke,
    }, ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {out_j}\nwrote {out_md}")
    return 0


def _mm(x, k):
    v = x.get(k)
    return "-" if v is None else f"{v:+.3f}"


def _amt(x, k):
    v = x.get(k)
    return "-" if v is None else f"{v}"


def render_md(out: dict) -> str:
    r = out["results"]
    L = ["# G1 — часовые скрины и правила (GOAL-3, часовая частота), pre-reg T-20261218-56\n"]
    L.append(f"- git `{out['git_sha']}`, payload `{out['payload_sha256']}`")
    L.append(f"- модели {out['params']['models']}, горизонты метки H={out['params']['label_h']} "
             f"(эмбарго = H слотов), блоков OOF {out['params']['n_blocks']}; "
             f"метки качества {r['labels']}; судья G0 (план, guards, allow=both, 7′)")
    L.append(f"- **IC_bar (G0) = {hsc.IC_BAR}** — гейт OOF IC (дизайн-жёсткий)")

    for ul, ur in (("40u", r["universe"].get("40u")), ("SU", r["universe"].get("SU"))):
        if not ur:
            continue
        b = ur["base"]
        L.append(f"\n## Универсум {ul} ({ur['n_names']} имён, {ur['n_slots']} слотов) — база comp "
                 f"{_mm(b, 'mean')}/maxDD {b['maxdd']}, cost {b['cost']}, empty {b['empty']}%")
        rows = sorted(ur["screens"].items())
        L.append("| скрин|модель|H|IC OOF|bar|книга mean|maxDD|cost%|Δmean|LB|p|ΔmaxDD|LB|FDRq|placebo|+15'|pass|")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for key, v in rows:
            g = v["gate"]
            t = v["oof_ic"]
            kv = fdr_sig(out, key)
            L.append(f"| {v['screen']} | {v['model']} | H{v['H']} | {_amt(t,'mean_ic')} | "
                     f"{'✅' if t['meets_ic_bar'] else '—'} | {_mm(v['book'],'mean')} | "
                     f"{v['book']['maxdd']} | {v['book']['cost']} | "
                     f"{_mm(g,'d_mean_pct_month')} | {_mm(g,'d_mean_ci_lb')} | "
                     f"{g['p_mean']} | {_amt(g,'d_maxdd_pp')} | {_amt(g,'d_maxdd_ci_lb')} | "
                     f"{kv} | {'✅' if v['placebo_worse'] else '—'} | "
                     f"{'✅' if v['sign15_preserved'] else '—'} | "
                     f"{'✅' if v['screen_pass'] else '—'} |")
    g0 = r["gate"]
    L.append(f"\n## Гейт → **any_screen_pass = {g0['any_screen_pass']}**")
    if g0["passing_screens"]:
        L.append(f"- прошедшие: {g0['passing_screens']}")
    L.append(f"- IC_bar = {g0['ic_bar']}; FDR: {r['fdr_bh']['n_tests']} тестов, "
             f"значимых: {sum(1 for t in r['fdr_bh']['tests'].values() if t['significant'])}")
    L.append(f"- ветвление §4: {'D2 → G3' if g0['any_screen_pass'] else 'D4 → G2'} "
             f"(PASS∧IC<IC_bar → D3 → G2)")
    L.append("\n- `test` не читался (аудит n_test=0); frozen не тронуты; цель/риск/сплит/гейт "
             "T-20261217-54 не менялись; живая торговля запрещена (G7/G8); CPU-only.")
    return "\n".join(L) + "\n"


def fdr_sig(out: dict, key: str) -> str:
    t = out["results"]["fdr_bh"]["tests"].get(key, {})
    return f"{t.get('fdr_q_value', '-')}{'*' if t.get('significant') else ''}"


if __name__ == "__main__":
    raise SystemExit(main())
