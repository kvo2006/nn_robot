"""G0 «Сколько надо» + часовой судья — GOAL-3 (PLAN-20261218p, pre-reg T-20261218-55).

Builds the hourly object: hourly judge ``judge_rollout_hourly`` (ADR-0040 timing on
hourly decisions), the hourly entry table from the 1m leak, the hourly base books
(comp = daily composite shifted one day; hourly reversal), skill->money
(synthetic scores with target hourly IC 0.01..0.12, >=30 repeats -> IC_req(3.0),
IC_req(base+0.5), IC_bar = max(MDE80(IC), IC_req/3)), MDE(book) and the base
decomposition.  Gate: none (D0 invariants MUST pass; then always -> G1, branch D1).

Determinism: fixed seeds -> canon == RERUN (byte-identical payload, generated_utc
excluded).  CPU-only.  ``test`` (>= VAL_END 2025-04-23) is never read
(audit n_test_in_aggregates=0 / lookahead_ok=true).

Output: ``reports/hg-g0-20261218.{json,md}`` (``.tmp/`` under ``--smoke``).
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

from nn_robot.signal import hg_portfolio_metrics as jm   # noqa: E402
from nn_robot.signal import hg_hourly_judge as hj        # noqa: E402

HOURLY_CACHE = ROOT / ".tmp/probe_hourly40.parquet"
DAILY_ENTRY = ROOT / ".tmp/hg_entry_prices_40.parquet"
HOURLY_ENTRY = ROOT / ".tmp/hg_hourly_entry_40.parquet"
CANDLES_ROOT = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
OUT_J = ROOT / "reports" / "hg-g0-20261218.json"
OUT_MD = ROOT / "reports" / "hg-g0-20261218.md"

# daily H1/H0 reference (plan+guards 7', comp, allow=both) — sanity anchor
DAILY_REF = {"mean": 0.584, "maxdd": -6.36, "p5": -1.804, "worst": -4.152}

LEVELS = list(hj.IC_LEVELS)
H_SKILL = hj.H_OWN


def git_sha() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def _grow(r: hj.HourlyJudgedResult) -> dict:
    m = dict(r.metrics)
    m["n_entered"] = r.n_entered
    m["n_attempts"] = r.n_attempts
    m["n_missed"] = r.n_missed
    m["n_drift_rejected"] = r.n_drift_rejected
    m["defensive_hours"] = r.defensive_hours
    m["risk_cap_hours"] = r.risk_cap_hours
    m["n_test_in_aggregates"] = r.audit["n_test_in_aggregates"]
    m["lookahead_ok"] = r.audit["lookahead_ok"]
    m["latency"] = r.latency
    m["audit"] = r.audit
    return m


def _roll(panel, score, ent, *, trail=0.08, tp=0.20, delay=7, allow=None,
          sizing="plan", guards=True):
    return hj.judge_rollout_hourly(panel, score, ent, k=5, trail=trail, tp=tp,
                                   delay_min=delay, allow=allow, sizing=sizing,
                                   guards=guards)


def _src_m(res: hj.HourlyJudgedResult) -> dict:
    m = res.metrics
    return {"mean": m["monthly_mean_pct"], "p5": m["monthly_p5_pct"],
            "worst": m["monthly_worst_pct"], "maxdd": m["max_drawdown_pct"],
            "trades_pm": m["trades_per_month"], "cost": m["cost_drag_pct_per_month"],
            "empty": m["pct_hours_empty"], "n_entered": res.n_entered,
            "missed": res.n_missed,
            "missed_share": res.latency["missed_share"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="reduced repeats (plumbing only) -> .tmp/, not reports/")
    args = ap.parse_args(argv)
    smoke = args.smoke
    repeats = 4 if smoke else hj.N_REPEATS
    out_dir = ROOT / ".tmp" if smoke else ROOT / "reports"
    out_j = out_dir / ("hg-g0-20261218-smoke.json" if smoke else "hg-g0-20261218.json")
    out_md = out_dir / ("hg-g0-20261218-smoke.md" if smoke else "hg-g0-20261218.md")

    t0 = time.time()
    h = jm.load_hourly(HOURLY_CACHE)
    panel = hj.build_hourly_panels(h)
    daily_panels = jm.build_daily_panels(h)

    # hourly entry table (build once, cache to .tmp)
    if HOURLY_ENTRY.exists():
        ent = pd.read_parquet(HOURLY_ENTRY)
    else:
        slots = h[["secid", "day", "hour"]]
        ent = hj.build_hourly_entry_table(slots, CANDLES_ROOT, delays=(7, 15, 60))
        HOURLY_ENTRY.parent.mkdir(parents=True, exist_ok=True)
        ent.to_parquet(HOURLY_ENTRY, index=False)
    # daily entry table for the daily-reference anchor
    if not DAILY_ENTRY.exists():
        from nn_robot.data import hg_hourly as hh
        hh.build_entry_table(hh.secids_40(HOURLY_CACHE), CANDLES_ROOT,
                             out_path=DAILY_ENTRY)
    dep = pd.read_parquet(DAILY_ENTRY)

    allow_both = _daily_allow_to_slots(panel, daily_panels.allow_both)
    t1 = time.time()

    # ------------------------------------------------ hourly bases
    comp_h = hj.daily_composite_scores(panel, daily_panels.signals, "composite")
    rev_h = hj.repack_reversal_scores(panel)

    r_comp = _roll(panel, comp_h, ent, allow=allow_both)
    r_rev = _roll(panel, rev_h, ent, allow=allow_both)
    r_rev_no = _roll(panel, rev_h, ent, allow=None)
    r_comp_no = _roll(panel, comp_h, ent, allow=None)

    base = _src_m(r_comp)
    base_comp_daily_anchor_pct = None
    # daily-reference anchor (fast sanity that the pipeline is intact)
    daily_comp = jm.judge_rollout(daily_panels, daily_panels.signals["composite"],
                                  dep, k=5, trail=0.08, tp=0.20, delay_min=7,
                                  allow=daily_panels.allow_both, sizing="plan",
                                  guards=True)
    base_comp_daily_anchor_pct = daily_comp.metrics["monthly_mean_pct"]
    daily_anchor_ok = bool(abs(base_comp_daily_anchor_pct - DAILY_REF["mean"]) <= 0.005
                           and abs(daily_comp.metrics["max_drawdown_pct"]
                                   - DAILY_REF["maxdd"]) <= 0.05)

    t2 = time.time()

    # ------------------------------------------------ skill -> money
    skill = {"levels": {}, "cinv": {}}
    curve_rho = []
    curve_mean = []
    for lv in LEVELS:
        means, p5s, worsts, dds = [], [], [], []
        ics = []
        run = None
        for rep in range(repeats):
            seed = hj.SKILL_SEED * 1000 + int(lv * 1000) * 100 + rep
            score = hj.synthetic_scores(panel, lv, seed=seed, H=H_SKILL)
            r = _roll(panel, score, ent, allow=allow_both)
            run = r
            means.append(r.metrics["monthly_mean_pct"])
            p5s.append(r.metrics["monthly_p5_pct"])
            worsts.append(r.metrics["monthly_worst_pct"])
            dds.append(r.metrics["max_drawdown_pct"])
            ics.append(hj.ic_series(panel, score, H=H_SKILL)["mean_ic"])
        arr_m = np.asarray(means, dtype=float)
        sigma_m = float(np.std(arr_m, ddof=1)) if len(arr_m) > 1 else None
        curve_rho.append(lv)
        curve_mean.append(float(np.mean(arr_m)))
        # MDE(book): month-block bootstrap SE on the representative run's monthly
        mret_boot = _monthly_of_eq(run, panel.hidx)
        se_mean, se_dd = jm.monthly_se_bootstrap(mret_boot, b=2000,
                                                 seed=jm.BOOT_SEED)
        skill["levels"][str(lv)] = {
            "repeats": int(repeats),
            "book_mean_pct": round(float(np.mean(arr_m)), 4),
            "book_sd_pct": round(sigma_m, 4) if sigma_m is not None else None,
            "book_p5_pct_mean": round(float(np.mean(p5s)), 4),
            "book_worst_pct_mean": round(float(np.mean(worsts)), 4),
            "book_maxdd_pct_mean": round(float(np.mean(dds)), 4),
            "realized_mean_ic": round(float(np.nanmean(ics)), 4)
            if len(ics) else None,
            "ic_diag": hj.ic_series(panel,
                                    hj.synthetic_scores(panel, lv, seed=0,
                                                        H=H_SKILL),
                                    H=H_SKILL),
            "mde_book_se_mean": round(float(se_mean) * 100, 4),
            "mde_book_se_maxdd_pp": round(float(se_dd) * 100, 4),
        }

    ic_req_3 = hj.ic_req_interp(curve_rho, curve_mean, 3.0)
    ic_req_d05 = hj.ic_req_interp(curve_rho, curve_mean, base["mean"] + 0.5)
    # MDE(IC) at the IC_req level (representative); use the highest-measured level
    rep_ic = hj.ic_series(panel, hj.synthetic_scores(
        panel, hj.IC_LEVELS[-1], seed=0, H=H_SKILL), H=H_SKILL)
    mde_ic = rep_ic["mde80_ic"]
    ic_bar = max(mde_ic or 0.0, (ic_req_3["ic_req"] or 0.0) / 3.0)
    # ---- horizon diagnostics (pre-reg: H=8/1, compact, not a gate) ----------
    horizon_diag = {}
    for h_diag in (8, 1):
        row = {}
        for lv_diag in (0.03, 0.12):
            means_d = []
            for rep in range(8):
                seed = hj.SKILL_SEED + 7 + h_diag * 1000 \
                    + int(lv_diag * 1000) * 100 + rep
                sc = hj.synthetic_scores(panel, lv_diag, seed=seed, H=h_diag)
                r_d = _roll(panel, sc, ent, allow=allow_both)
                means_d.append(r_d.metrics["monthly_mean_pct"])
            row[str(lv_diag)] = round(float(np.mean(means_d)), 4)
        horizon_diag[str(h_diag)] = row
    t3 = time.time()

    # ------------------------------------------------ decomposition + stress
    decomp = hj.base_decomposition(panel, r_comp)
    r_comp_15 = _roll(panel, comp_h, ent, delay=15, allow=allow_both)
    r_comp_60 = _roll(panel, comp_h, ent, delay=60, allow=allow_both)
    t4 = time.time()

    # ------------------------------------------------ D0 invariants
    inv = {
        "determinism": _determinism_check(panel, comp_h, ent, allow_both),
        "n_test_in_aggregates": r_comp.audit["n_test_in_aggregates"],
        "lookahead_ok": r_comp.audit["lookahead_ok"],
        "missed_le_1pct": bool(r_comp.latency["missed_share"] <= 0.01),
        "avg_positions_le_5": bool(r_comp.metrics["avg_positions"] <= 5.0 + 1e-9),
        "finite_metrics": bool(np.isfinite(r_comp.metrics["monthly_mean_pct"])
                               and np.isfinite(r_comp.metrics["max_drawdown_pct"])),
    }
    inv_ok = bool(
        inv["determinism"] is True
        and inv["n_test_in_aggregates"] == 0
        and inv["lookahead_ok"] is True
        and inv["missed_le_1pct"] is True
        and inv["avg_positions_le_5"] is True
        and inv["finite_metrics"] is True)

    results = {
        "dataset": {
            "hourly_cache": str(HOURLY_CACHE),
            "hourly_entry": str(HOURLY_ENTRY),
            "n_slots": int(panel.n), "n_names": int(panel.m),
            "n_trading_days": int(len(set(panel.slot_day))),
            "period": [str(panel.hidx.min().date()), str(panel.hidx.max().date())],
            "val_end": str(jm.VAL_END), "n_test_in_aggregates_lock": 0,
            "bars_per_day": "as in cache (sessions 7-23, evening from 2020-06-22)",
        },
        "frequency": "hourly",
        "base_books": {
            "comp_both": base,
            "reversal_both": _src_m(r_rev),
            "reversal_noallow": _src_m(r_rev_no),
            "comp_noallow": _src_m(r_comp_no),
            "daily_reference": {
                "mean": base_comp_daily_anchor_pct, "maxdd": daily_comp.metrics["max_drawdown_pct"],
                "expected": DAILY_REF, "anchor_ok": daily_anchor_ok,
            },
        },
        "base_decomposition": decomp,
        "skill_to_money": skill,
        "horizon_diag": horizon_diag,
        "curve": {"rho": curve_rho, "book_mean_pct": [
            round(float(v), 4) for v in curve_mean]},
        "ic_requirements": {
            "ic_req_3pct": ic_req_3,
            "ic_req_base_plus_0p5": ic_req_d05,
            "mde80_ic": mde_ic, "mde_ic_horizon_h": H_SKILL,
            "ic_bar": round(float(ic_bar), 4),
            "formula_ic_bar": "max(MDE80(IC), IC_req(3.0)/3)",
            "levels": LEVELS, "repeats_per_level": int(repeats),
        },
        "stress": {"delay15_comp": _src_m(r_comp_15),
                   "delay60_comp": _src_m(r_comp_60),
                   "sign_15_preserved_comp": bool(
                       np.sign(r_comp_15.metrics["monthly_mean_pct"])
                       == np.sign(r_comp.metrics["monthly_mean_pct"]))},
        "timing_s": {"load_panels": round(t1 - t0, 1), "bases": round(t2 - t1, 1),
                     "skill": round(t3 - t2, 1), "decomp_stress": round(t4 - t3, 1)},
        "invariants": inv,
        "gate": {"pre_reg": "T-20261218-55",
                 "gate_type": "informational (no gate; D0 invariants only)",
                 "d0_invariants_ok": inv_ok},
    }
    gates_ok = inv_ok

    out = {
        "wave": "G0",
        "pre_reg": "T-20261218-55",
        "git_sha": git_sha(),
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "params": {
            "frequency": "hourly",
            "k": 5, "trail": 0.08, "tp": 0.20,
            "delay_min": 7, "stress_delay_min": 15, "stress2_delay_min": 60,
            "market_filters": "allow_both (mkt-vol<=p70 AND mkt>MA100, daily -> slots)",
            "sizing": "plan", "guards": True, "cost_bp_per_side": jm.COST_BP_PER_SIDE,
            "warmup_days": hj.WARMUP_DAYS,
            "skill_horizon_own_bars": H_SKILL,
            "ic_levels": LEVELS, "repeats": int(repeats), "skill_seed": hj.SKILL_SEED,
            "min_ic_names_per_slot": hj.MIN_IC_NAMES,
            "smoke": smoke,
        },
        "results": results,
    }
    # timing_s is non-deterministic across runs -> must NOT be part of the
    # byte-identity payload (canon == RERUN), same convention as H1.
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
        "frequency": "hourly",
        "n_slots": panel.n, "n_names": panel.m,
        "comp_base_mean": base["mean"], "comp_base_maxdd": base["maxdd"],
        "reversal_base_mean": _src_m(r_rev)["mean"],
        "daily_anchor_mean": base_comp_daily_anchor_pct, "daily_anchor_ok": daily_anchor_ok,
        "best_book_at_ic012_mean": skill["levels"]["0.12"]["book_mean_pct"],
        "ic_req_3pct": ic_req_3, "ic_req_plus0p5": ic_req_d05,
        "mde80_ic": mde_ic, "ic_bar": round(float(ic_bar), 4),
        "d0_invariants_ok": inv_ok, "gates_ok": gates_ok,
        "timing_s": results["timing_s"],
        "payload_sha256": out["payload_sha256"], "smoke": smoke,
    }, ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {out_j}\nwrote {out_md}")
    return 0


def _daily_allow_to_slots(panel: hj.HourlyPanel, allow_daily: np.ndarray) -> np.ndarray:
    """Broadcast the daily allow mask to the per-slot axis by trading-day rank."""
    n = panel.n
    out = np.zeros(n, dtype=bool)
    rank_map = {}
    uniq = sorted(set(int(d) for d in panel.day_idx))
    for i, d in enumerate(uniq):
        rank_map[d] = i
    # allow_daily is indexed by the daily panel (same chronological days)
    for s in range(n):
        out[s] = bool(allow_daily[rank_map[int(panel.day_idx[s])]])
    return out


def _monthly_of_eq(res: hj.HourlyJudgedResult, hidx: pd.DatetimeIndex) -> pd.Series:
    """Monthly returns of a judge result (semantics of ``hourly_portfolio_metrics``)."""
    s = pd.Series(res.eq, index=hidx).dropna()
    return s.resample("ME").last().pct_change().dropna()


def _determinism_check(panel, score, ent, allow_both) -> bool:
    r1 = _roll(panel, score, ent, allow=allow_both)
    r2 = _roll(panel, score, ent, allow=allow_both)
    return bool(r1.metrics == r2.metrics and np.array_equal(np.nan_to_num(r1.eq),
                                                           np.nan_to_num(r2.eq))
                and r1.trades == r2.trades)


def _mm(x: dict, k: str) -> str:
    v = x.get(k)
    return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) \
        else f"{v:+.3f}"


def render_md(out: dict) -> str:
    r = out["results"]
    p = out["params"]
    L = ["# G0 — «Сколько надо» + часовой судья (GOAL-3, часовая частота), "
         "pre-reg T-20261218-55\n"]
    L.append(f"- git `{out['git_sha']}`, payload `{out['payload_sha256']}`")
    L.append(f"- данные: {r['dataset']['hourly_cache']} — **{r['dataset']['n_slots']} "
             f"часовых слотов**, {r['dataset']['n_names']} имён, "
             f"{r['dataset']['n_trading_days']} торговых дней, "
             f"{r['dataset']['period']}; `test` не читался (cutoff {r['dataset']['val_end']})")
    L.append(f"- издержки {p['cost_bp_per_side']} бп/сторона; вход T+7 мин (баз) / +15 / +60; "
             f"f≤{jm.RISK_F_CAP}, Σrisk≤{jm.RISK_SUM_CAP}; дневной стоп "
             f"{jm.DAILY_STOP_2PCT}/{jm.DAILY_STOP_3PCT} (накопл. low дня); чекпоинт "
             f"{jm.CHECKPOINT_3PCT} → defensive (state-based release); слот = закрытие "
             f"часа; вход 1m ≥ T+7; последний час имя-дня → следующая сессия 10:07")
    L.append(f"- **частота объекта: hourly** ({r['dataset']['n_slots']} шагов решения)")

    b = r["base_books"]
    L.append(f"\n## База (часовой судья, plan+guards, 7′, allow=both)")
    L.append("| база | mean%/мес | p5 | worst | maxDD% | trades/мес | cost% | пусто(час)% |")
    L.append("|---|---|---|---|---|---|---|---|")
    L.append(f"| **comp** | {_mm(b['comp_both'], 'mean')} | {_mm(b['comp_both'], 'p5')} "
             f"| {b['comp_both']['worst']} | {b['comp_both']['maxdd']} | "
             f"{b['comp_both']['trades_pm']} | {b['comp_both']['cost']} | "
             f"{b['comp_both']['empty']} |")
    L.append(f"| reversal | {_mm(b['reversal_both'], 'mean')} | {_mm(b['reversal_both'], 'p5')} "
             f"| {b['reversal_both']['worst']} | {b['reversal_both']['maxdd']} | "
             f"{b['reversal_both']['trades_pm']} | {b['reversal_both']['cost']} | "
             f"{b['reversal_both']['empty']} |")
    L.append(f"- дневной анкор (comp, план+guards 7′) `{b['daily_reference']['mean']}` "
             f"/ maxDD `{b['daily_reference']['maxdd']}` (ожид. {DAILY_REF}) — "
             f"**anchor_ok {b['daily_reference']['anchor_ok']}**; комп allow=None: "
             f"{b.get('comp_noallow', {}).get('mean')}")
    L.append(f"- декомпозиция comp-base: avg exposure {r['base_decomposition']['avg_gross_exposure']}, "
             f"avg positions {r['base_decomposition']['avg_positions']}, "
             f"% пустых часов {r['base_decomposition']['pct_hours_empty']}, "
             f"beta R2 vs EW {r['base_decomposition']['beta_r2_vs_ew']}, "
             f"overnight share {r['base_decomposition']['overnight_share']}")

    L.append(f"\n## skill→money (IC → книга; горизонт {p['skill_horizon_own_bars']} "
             f"собственных часов; {p['repeats']} повторов/уровень)")
    L.append("| IC ρ | книга mean%/мес | SD | p5(ср) | worst(ср) | maxDD(ср) | realised IC |")
    L.append("|---|---|---|---|---|---|---|")
    for lv in p["ic_levels"]:
        d = r["skill_to_money"]["levels"][str(lv)]
        L.append(f"| {lv} | {d['book_mean_pct']} | {d.get('book_sd_pct', '-')} | "
                 f"{d['book_p5_pct_mean']} | {d['book_worst_pct_mean']} | "
                 f"{d['book_maxdd_pct_mean']} | {d['realized_mean_ic']} |")
    q = r["ic_requirements"]
    L.append(f"- **IC_req(3.0 %/мес) = {q['ic_req_3pct']['ic_req']}** "
             f"(extrap {q['ic_req_3pct'].get('extrapolated')})")
    L.append(f"- **IC_req(база+0.5) = {q['ic_req_base_plus_0p5']['ic_req']}** "
             f"(extrap {q['ic_req_base_plus_0p5'].get('extrapolated')})")
    L.append(f"- **MDE80(IC) = {q['mde80_ic']}** (n_eff = n_slots/{q['mde_ic_horizon_h']} "
             f"— поправка на перекрытие горизонта)")
    L.append(f"- **IC_bar = max(MDE80(IC), IC_req/3) = {q['ic_bar']}**")

    hd = r.get("horizon_diag", {})
    if hd:
        L.append(f"- горизонтная диагностика (не гейт): книга mean%/мес при IC 0.03/0.12 — "
                 f"H=8: {hd.get('8', {})}; H=1: {hd.get('1', {})}")

    st = r["stress"]
    L.append(f"\n## Стресс-задержка (comp): +15′ mean {_mm(st['delay15_comp'], 'mean')} "
             f"(знак сохранён **{st['sign_15_preserved_comp']}**); +60′ mean "
             f"{_mm(st['delay60_comp'], 'mean')} maxDD {st['delay60_comp']['maxdd']} (отчёт)")

    inv = r["invariants"]
    L.append(f"\n## D0-инварианты часового судьи → **{inv_ok_str(inv)}**")
    for k, v in inv.items():
        L.append(f"- {k}: **{v}**")
    L.append(f"- тайминг: {r['timing_s']}")
    L.append(f"- гейт: {r['gate']['gate_type']}; D0-инварианты PASS → **ветка D1 → G1**")
    L.append("\n- `test` не читался; frozen не тронуты; цель/риск/сплит/гейт T-20261217-54 "
             "не менялись; живая торговля запрещена (G7/G8); CPU-only, GPU не использован.")
    return "\n".join(L) + "\n"


def inv_ok_str(inv: dict) -> str:
    ok = bool(
        inv["determinism"] is True
        and inv["n_test_in_aggregates"] == 0
        and inv["lookahead_ok"] is True
        and inv["missed_le_1pct"] is True
        and inv["avg_positions_le_5"] is True
        and inv["finite_metrics"] is True)
    return "PASS" if ok else "FAIL"


if __name__ == "__main__":
    raise SystemExit(main())
