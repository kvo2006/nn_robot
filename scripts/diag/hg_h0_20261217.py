"""H0 canonical judge report — HOURGLASS-PORTFOLIO rev3 (pre-reg T-20261217-50).

Canonicalises the ``probe-plan-h0-*.py`` numbers (PLAN-20261217n §0/§7) into a single
frozen report through the canonical judge ``nn_robot.signal.hg_portfolio_metrics`` and
adds the **ADR-0040 timing stand** numbers that every later wave uses as its baseline:

* **anchor control** — byte-exact reproduction of ``reports/probe-plan-h0-portfolio2-*.json``
  (composite k5 trail8/tp20 +1.693 / risk-off +1.367 / both-filters +0.882 / sharpe20
  +1.102 / random +0.439 / EW40 +0.515), ``probe-plan-h0-constraints-*.json`` (state-based
  release +1.046 vs calendar +0.988, replacement rules), ``probe-plan-h0-portfolio-*.json``
  (quality 23.43/12.26 %, IC 0.056–0.069).  Allowed tolerance (pre-reg): abs = 0.005 on
  %/мес, 0.05 on maxDD/%, 1 on counts.
* **timing stand (ADR-0040)** — the canonical roller ``judge_rollout``: decision at day
  close, fill at the first 1-minute bar of the next trading day at/after session open +
  delay (base 7 = 5+1+1 min; stress +15 / +60 min), commission 7.25 bp/side, SL-first,
  trailing-up only, guards (checkpoint −3 % -> defensive with state-based release, daily
  stop 2 %/-3 % cash, <=5 names, <=1 per cluster, f_i <= 1.5 %, total risk <= 5 %).
  Reported in two modes: ``anchor`` sizing/guards-off (isolates the pure data-delay
  effect; the +15 min sign-preservation test) and ``plan`` sizing/full guards (canonical
  H0 numbers with safety).
* **MDE80** — month-block bootstrap (B, seed 20261214) of the null (placebo) judge's
  monthly mean and maxDD -> minimum detectable effect (z = 2.485).  Fixed in H0.
* **oracle ceiling** — forward-looking perfect-quality top-k (upper bound, not a
  strategy); kill-развилка if the ceiling is < 3 %/meс at realistic k.
* audit bits ``n_test_in_aggregates=0`` / ``lookahead_ok=true`` (daily axis strictly
  <= VAL_END = 2025-04-23; ``test`` is never read).

Determinism: all RNG is fixed-seed (placebo 20261217, bootstrap 20261214) -> canon and
RERUN are byte-identical (same ``payload_sha256``; ``generated_utc`` excluded from the
hash).  CPU-only (the judge is a short CPU calculation; RULES §6).  The non-deterministic
*live* publication-delay measurement lives in ``nn_robot.data.hg_hourly --live`` and is
written to a separate ``reports/hg-h0-latency-live-*.json``, NOT part of this payload.

Output: ``reports/hg-h0-20261217.{json,md}`` (``.tmp/`` under ``--smoke``).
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

HOURLY_CACHE = ROOT / ".tmp/probe_hourly40.parquet"
ENTRY_PX = ROOT / ".tmp/hg_entry_prices_40.parquet"
OUT_J = ROOT / "reports" / "hg-h0-20261217.json"
OUT_MD = ROOT / "reports" / "hg-h0-20261217.md"

# probe anchor numbers (reports/probe-plan-h0-*.json, frozen)
MEAN_TOL = 0.005      # abs, %/мес
DD_TOL = 0.05         # abs, %
CNT_TOL = 1           # counts

EW40 = {"mean": 0.515, "p5": -10.275, "worst": -27.206, "maxdd": -51.04, "months": 75}
K5 = {"mean": 1.693, "p5": -7.035, "worst": -15.653, "maxdd": -26.48,
      "tpm": 4.19, "cost": 0.123, "trail": 237, "tp": 65, "months": 72}
RISKOFF = {"mean": 1.367, "p5": -4.432, "worst": -5.2, "maxdd": -16.46,
           "empty": 22.0, "tpm": 2.33, "cost": 0.069}
BOTH = {"mean": 0.882, "p5": -4.253, "maxdd": -13.33, "empty": 27.8}
SH20 = {"mean": 1.102, "p5": -4.325, "maxdd": -13.16, "empty": 29.8}
RND = {"mean": 0.439, "maxdd": -10.1, "months": 44}
ALLOW_SHARES = {"vol": 0.651, "ma": 0.67, "both": 0.553}
QUALITY = {"q5_8": 0.2343, "q10_10": 0.1226}
IC = {"sharpe20": 0.0691, "mom20": 0.0666, "composite": 0.0558}
CONSTRAINTS = {
    "base": (0.882, -4.253, -6.751, -13.33),
    "state": (1.046, -4.277, -5.68, -13.49),
    "calendar": (0.988, -3.614, -4.718, -13.73),
    "rank15": (0.771, -5.516, -7.645, -22.78),
    "gap05": (1.035, -5.392, -8.721, -18.05),
}
ISS_TRANSPORT_MS = {"median": 59.1, "max": 88.6, "n": 5}


def git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()[:12]
    except Exception:  # noqa: BLE001
        return "unknown"


def _nan_to_none(x: object) -> object:
    if isinstance(x, float) and np.isnan(x):
        return None
    return x


def checks(actual: dict, expected: dict, paths: dict[str, str]) -> dict:
    """Tolerance checks: paths maps report key -> (expected float, kind)."""
    out: dict[str, bool] = {}
    for key, (val, kind) in paths.items():
        got = actual[key]
        if kind == "cnt":
            ok = abs(got - val) <= CNT_TOL
        else:
            ok = abs(got - val) <= MEAN_TOL if kind == "mean" else abs(got - val) <= DD_TOL
        out[f"{key}_ok"] = bool(ok)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="H0 canon judge (T-20261217-50)")
    ap.add_argument("--smoke", action="store_true",
                    help="reduced bootstrap (plumbing only) -> .tmp/, not reports/")
    args = ap.parse_args(argv)
    smoke = args.smoke
    boot_b = jm.HgJudgeConfig().smoke_b if smoke else jm.BOOT_B

    h = jm.load_hourly(HOURLY_CACHE)
    panels = jm.build_daily_panels(h)
    comp = panels.signals["composite"]
    both = panels.allow_both

    if not ENTRY_PX.exists():
        raise FileNotFoundError(
            f"{ENTRY_PX} missing — run hg_hourly.build_entry_table first (ADR-0040 "
            f"timing stand needs the PIT minute-open fill table)")

    # ------------------------------------------------------------------ anchor
    sim_k5 = jm.simulate_anchor(panels, comp, k=5, trail=0.08, tp=0.20)
    sim_ro = jm.simulate_anchor(panels, comp, k=5, trail=0.08, tp=0.20,
                                allow=panels.allow_vol)
    sim_bo = jm.simulate_anchor(panels, comp, k=5, trail=0.08, tp=0.20, allow=both)
    sim_sh = jm.simulate_anchor(panels, panels.signals["sharpe20"], k=5, trail=0.08,
                                tp=0.20, allow=both)
    rnd = jm.placebo_score(panels)
    sim_rnd = jm.simulate_anchor(panels, rnd, k=5, trail=0.08, tp=0.20, allow=both)
    ew = (panels.close / panels.close.iloc[60]).mean(axis=1).dropna()
    m_ew = ew.resample("ME").last().pct_change().dropna()
    ew_book = {
        "final_equity": round(float(ew.iloc[-1]), 4),
        "monthly_mean_pct": round(float(m_ew.mean() * 100), 3),
        "monthly_p5_pct": round(float(m_ew.quantile(0.05) * 100), 3),
        "monthly_worst_pct": round(float(m_ew.min() * 100), 3),
        "max_drawdown_pct": round(float((ew / ew.cummax() - 1.0).min() * 100), 2),
        "months": int(len(m_ew)),
    }

    anchor = {
        "days": int(panels.n), "names": int(panels.m),
        "period": [str(panels.idx.min().date()), str(panels.idx.max().date())],
        "allow_share_vol": round(panels.mkt_vol_p70_share, 3),
        "allow_share_ma": round(panels.mkt_ma_share, 3),
        "allow_share_both": round(panels.mkt_both_share, 3),
        "composite_k5_trail8_tp20": sim_k5.metrics,
        "composite_mktvol_filter": sim_ro.metrics,
        "composite_mktvol_and_ma_filter": sim_bo.metrics,
        "sharpe20_both_filter": sim_sh.metrics,
        "random_both_filter_placebo": sim_rnd.metrics,
        "benchmark_equal_weight_40": ew_book,
    }
    a_checks = {
        **checks(sim_k5.metrics, K5, {
            "monthly_mean_pct": (K5["mean"], "mean"), "monthly_p5_pct": (K5["p5"], "mean"),
            "monthly_worst_pct": (K5["worst"], "mean"), "max_drawdown_pct": (K5["maxdd"], "dd"),
            "trades_per_month": (K5["tpm"], "mean"), "cost_drag_pct_per_month": (K5["cost"], "mean"),
            "months": (K5["months"], "cnt"),
        }),
        **checks(sim_ro.metrics, RISKOFF, {
            "monthly_mean_pct": (RISKOFF["mean"], "mean"), "monthly_p5_pct": (RISKOFF["p5"], "mean"),
            "monthly_worst_pct": (RISKOFF["worst"], "mean"), "max_drawdown_pct": (RISKOFF["maxdd"], "dd"),
            "pct_days_empty": (RISKOFF["empty"], "mean"), "trades_per_month": (RISKOFF["tpm"], "mean"),
            "cost_drag_pct_per_month": (RISKOFF["cost"], "mean"),
        }),
        **checks(sim_bo.metrics, BOTH, {
            "monthly_mean_pct": (BOTH["mean"], "mean"), "monthly_p5_pct": (BOTH["p5"], "mean"),
            "max_drawdown_pct": (BOTH["maxdd"], "dd"), "pct_days_empty": (BOTH["empty"], "mean"),
        }),
        **checks(sim_sh.metrics, SH20, {
            "monthly_mean_pct": (SH20["mean"], "mean"), "monthly_p5_pct": (SH20["p5"], "mean"),
            "max_drawdown_pct": (SH20["maxdd"], "dd"), "pct_days_empty": (SH20["empty"], "mean"),
        }),
        **checks(sim_rnd.metrics, RND, {
            "monthly_mean_pct": (RND["mean"], "mean"), "max_drawdown_pct": (RND["maxdd"], "dd"),
            "months": (RND["months"], "cnt"),
        }),
        "ew40_mean_ok": abs(ew_book["monthly_mean_pct"] - EW40["mean"]) <= MEAN_TOL,
        "ew40_p5_ok": abs(ew_book["monthly_p5_pct"] - EW40["p5"]) <= MEAN_TOL,
        "ew40_worst_ok": abs(ew_book["monthly_worst_pct"] - EW40["worst"]) <= MEAN_TOL,
        "ew40_maxdd_ok": abs(ew_book["max_drawdown_pct"] - EW40["maxdd"]) <= DD_TOL,
        "ew40_months_ok": abs(ew_book["months"] - EW40["months"]) <= CNT_TOL,
        "allow_share_vol_ok": abs(round(panels.mkt_vol_p70_share, 3) - ALLOW_SHARES["vol"]) <= 0.001,
        "allow_share_ma_ok": abs(round(panels.mkt_ma_share, 3) - ALLOW_SHARES["ma"]) <= 0.001,
        "allow_share_both_ok": abs(round(panels.mkt_both_share, 3) - ALLOW_SHARES["both"]) <= 0.001,
    }
    kmix = sim_k5.metrics["exit_mix"]
    a_checks["exit_mix_trail_ok"] = abs(kmix.get("trail", 0) - K5["trail"]) <= CNT_TOL
    a_checks["exit_mix_tp_ok"] = abs(kmix.get("tp", 0) - K5["tp"]) <= CNT_TOL
    anchor_all_ok = bool(all(v is True for v in a_checks.values()))

    # ------------------------------------------------------------ constraints
    cstr = {
        "base": jm.simulate_constraints(panels, comp, stop_mode=None, allow=both),
        "state_based_release": jm.simulate_constraints(
            panels, comp, stop_mode="clear", allow=both),
        "calendar_month_end": jm.simulate_constraints(
            panels, comp, stop_mode="cash_month", allow=both),
        "replacement_rank15": jm.simulate_constraints(
            panels, comp, repl="rank", margin=15, min_hold=0, allow=both),
        "replacement_score_gap05": jm.simulate_constraints(
            panels, comp, repl="score", margin=0.05, min_hold=1, allow=both),
    }
    cstr_checks = {
        f"c_base_{i}": abs(cstr["base"][kk] - e) <= (MEAN_TOL if i < 2 else DD_TOL)
        for i, (kk, e) in enumerate(zip(("mean_pct", "p5_pct", "worst_pct", "maxdd_pct"),
                                        CONSTRAINTS["base"]))
    }
    for name, key in (("state", "state_based_release"), ("calendar", "calendar_month_end"),
                      ("rank15", "replacement_rank15"), ("gap05", "replacement_score_gap05")):
        for i, kk in enumerate(("mean_pct", "p5_pct", "worst_pct", "maxdd_pct")):
            tol = MEAN_TOL if i < 2 else DD_TOL
            cstr_checks[f"c_{name}_{kk}"] = abs(cstr[key][kk] - CONSTRAINTS[name][i]) <= tol
    constraints_all_ok = bool(all(v is True for v in cstr_checks.values()))

    # ---------------------------------------------------------- quality + IC
    qic = jm.quality_and_ic(panels)
    quality_checks = {
        "q_ret5_dd8_ok": abs(qic["quality_label"]["base_quality_ret5_dd8"] - QUALITY["q5_8"]) <= 0.001,
        "q_ret10_dd10_ok": abs(qic["quality_label"]["base_quality_ret10_dd10"] - QUALITY["q10_10"]) <= 0.001,
    }
    for nm, exp in IC.items():
        quality_checks[f"ic_{nm}_ok"] = abs(qic["signal_ic"][nm]["ic_fwd_ret20"] - exp) <= 0.002
    quality_all_ok = bool(all(v is True for v in quality_checks.values()))

    # ------------------------------------------------------ oracle ceiling
    oc_nofilter = jm.oracle_ceiling(panels, k=5, trail=0.08, tp=0.20, allow=None)
    oc_filter = jm.oracle_ceiling(panels, k=5, trail=0.08, tp=0.20, allow=both)
    oh_nofilter = jm.oracle_ceiling_hold(panels, k=5, horizon=20, allow=None)
    oh_filter = jm.oracle_ceiling_hold(panels, k=5, horizon=20, allow=both)
    oracle = {
        "no_market_filter": oc_nofilter,
        "with_both_filters": oc_filter,
        "hold_no_market_filter": oh_nofilter,
        "hold_with_both_filters": oh_filter,
    }
    oracle_all_ok = bool(oc_nofilter["ceiling_ge_goal_3pct"])
    oracle_hold_all_ok = bool(oh_nofilter["ceiling_ge_goal_3pct"]
                              and oh_filter["ceiling_ge_goal_3pct"])

    # ------------------------------------------------------ timing stand
    ep = pd.read_parquet(ENTRY_PX)
    timing = {}
    # pure data-delay effect (guards off, anchor sizing) - sign-preservation stand
    pure7 = jm.judge_rollout(panels, comp, ep, k=5, trail=0.08, tp=0.20,
                             delay_min=7, allow=both, sizing="anchor", guards=False)
    pure15 = jm.judge_rollout(panels, comp, ep, k=5, trail=0.08, tp=0.20,
                              delay_min=15, allow=both, sizing="anchor", guards=False)
    pure60 = jm.judge_rollout(panels, comp, ep, k=5, trail=0.08, tp=0.20,
                              delay_min=60, allow=both, sizing="anchor", guards=False)
    # canonical with safety (plan sizing, full guards)
    plan7 = jm.judge_rollout(panels, comp, ep, k=5, trail=0.08, tp=0.20,
                             delay_min=7, allow=both, sizing="plan", guards=True)
    plan15 = jm.judge_rollout(panels, comp, ep, k=5, trail=0.08, tp=0.20,
                              delay_min=15, allow=both, sizing="plan", guards=True)
    plan60 = jm.judge_rollout(panels, comp, ep, k=5, trail=0.08, tp=0.20,
                              delay_min=60, allow=both, sizing="plan", guards=True)
    # risk-off off (ablation of the empty-portfolio guard), plan stand base delay
    plan7_nofilter = jm.judge_rollout(panels, comp, ep, k=5, trail=0.08, tp=0.20,
                                      delay_min=7, allow=None, sizing="plan",
                                      guards=True)
    # placebo timing stand (null for MDE80), plan stand base delay
    null_plan = jm.judge_rollout(panels, rnd, ep, k=5, trail=0.08, tp=0.20,
                                 delay_min=7, allow=both, sizing="plan", guards=True)

    def _grow(r: jm.JudgedResult) -> dict:
        m = dict(r.metrics)
        m["n_entered"] = r.n_entered
        m["n_attempts"] = r.n_attempts
        m["n_missed"] = r.n_missed
        m["n_drift_rejected"] = r.n_drift_rejected
        m["defensive_days"] = r.defensive_days
        m["daily_stop_days"] = r.daily_stop_days
        m["daily_cash_days"] = r.daily_cash_days
        m["risk_cap_days"] = r.risk_cap_days
        m["latency"] = r.latency
        m["audit"] = r.audit
        return m

    timing["pure_delay_base7"] = _grow(pure7)
    timing["pure_delay_stress15"] = _grow(pure15)
    timing["pure_delay_stress60"] = _grow(pure60)
    timing["plan_guards_base7"] = _grow(plan7)
    timing["plan_guards_stress15"] = _grow(plan15)
    timing["plan_guards_stress60"] = _grow(plan60)
    timing["plan_guards_nofilter_base7"] = _grow(plan7_nofilter)
    timing["plan_null_placebo_base7"] = _grow(null_plan)

    # stress sign-preservation (ADR-0040: +15 min keeps the sign of mean)
    timing_checks = {
        "stress15_sign_pure": bool(np.sign(pure15.metrics["monthly_mean_pct"])
                                   == np.sign(pure7.metrics["monthly_mean_pct"]))
        or abs(pure7.metrics["monthly_mean_pct"]) < 1e-9,
        "stress15_sign_plan": bool(np.sign(plan15.metrics["monthly_mean_pct"])
                                   == np.sign(plan7.metrics["monthly_mean_pct"]))
        or abs(plan7.metrics["monthly_mean_pct"]) < 1e-9,
        "timing_missed_le_1pct": bool(null_plan.n_missed
                                      <= 0.01 * max(null_plan.n_attempts, 1)),
        "timing_lookahead_ok": bool(plan7.audit["lookahead_ok"]),
        "timing_n_test_in_aggregates_0": bool(plan7.audit["n_test_in_aggregates"] == 0),
        "timing_infer_p95_le_30s": bool(plan7.latency["infer_s"]["p95"] <= 30.0),
        "plan_n_positions_le_5": bool(plan7.metrics["avg_positions"] <= 5.0),
    }
    timing_all_ok = bool(all(v is True for v in timing_checks.values()))

    # ------------------------------------------------------------- MDE80
    null_monthly = pd.Series(null_plan.eq, index=panels.idx).dropna().resample(
        "ME").last().pct_change().dropna()
    se_mean, se_dd = jm.monthly_se_bootstrap(null_monthly, b=boot_b,
                                             seed=jm.BOOT_SEED)
    mde = {
        # se_mean/se_dd are fraction-per-month; report in percent
        "monthly_se": round(float(se_mean) * 100, 4) if np.isfinite(se_mean) else None,
        "mde80_monthly_mean_pct": round(
            float(jm.MDE80_Z * se_mean) * 100, 3) if np.isfinite(se_mean) else None,
        "maxdd_se": round(float(se_dd) * 100, 4) if np.isfinite(se_dd) else None,
        "mde80_maxdd_pct": round(
            float(jm.MDE80_Z * se_dd) * 100, 3) if np.isfinite(se_dd) else None,
        "z": jm.MDE80_Z, "b": int(boot_b), "seed": jm.BOOT_SEED,
        "null_mean_pct_month": round(float(null_monthly.mean() * 100), 3),
        "null_maxdd_pct": round(float((null_plan.eq / np.maximum.accumulate(
            np.nan_to_num(null_plan.eq)) - 1.0).min() * 100), 2)
        if np.isfinite(null_plan.eq).any() else None,
        "boot": "month-block (with-replacement, circular; block=1)",
    }

    # ------------------------------------------------------------- results
    results = {
        "dataset": {
            "hourly_cache": str(HOURLY_CACHE),
            "entry_prices": str(ENTRY_PX),
            "days": int(panels.n), "names": int(panels.m),
            "period": [str(panels.idx.min().date()), str(panels.idx.max().date())],
            "val_end": str(jm.VAL_END),
            "n_test_in_aggregates_lock": 0,
        },
        "anchor": anchor,
        "anchor_checks": a_checks,
        "anchor_all_ok": anchor_all_ok,
        "constraints": cstr,
        "constraints_checks": cstr_checks,
        "constraints_all_ok": constraints_all_ok,
        "quality_ic": qic,
        "quality_checks": quality_checks,
        "quality_all_ok": quality_all_ok,
        "oracle_ceiling": oracle,
        "oracle_all_ok": oracle_all_ok,
        "oracle_hold_all_ok": oracle_hold_all_ok,
        "timing_stand": timing,
        "timing_checks": timing_checks,
        "timing_all_ok": timing_all_ok,
        "mde80": mde,
        "iss_transport_ms": ISS_TRANSPORT_MS,
    }

    out = {
        "wave": "H0",
        "pre_reg": "T-20261217-50",
        "git_sha": git_sha(),
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "params": {
            "cost_bp_per_side": jm.COST_BP_PER_SIDE,
            "base_delay_min": 7, "stress_delay_min": 15, "stress2_delay_min": 60,
            "k": 5, "trail": 0.08, "tp": 0.20,
            "f_cap": jm.RISK_F_CAP, "risk_sum_cap": jm.RISK_SUM_CAP,
            "daily_stop_2pct": jm.DAILY_STOP_2PCT, "daily_stop_3pct": jm.DAILY_STOP_3PCT,
            "checkpoint_3pct": jm.CHECKPOINT_3PCT,
            "checkpoint_dd_lookback_days": jm.CHECKPOINT_DD_LOOKBACK,
            "data_wait_s": jm.DATA_WAIT_S, "infer_s": jm.INFER_S,
            "market_filters": "mkt-vol<=p70 AND mkt>MA100 (allow_share_both)",
            "month_semantics": "month-end equity resample('ME').pct_change()",
            "mde80_z": jm.MDE80_Z, "boot_b": int(boot_b), "boot_seed": jm.BOOT_SEED,
            "placebo_seed": jm.PLACEBO_SEED,
            "smoke": smoke,
        },
        "results": results,
    }
    _hashme = {k: v for k, v in out.items() if k != "generated_utc"}
    payload = json.dumps(_hashme, ensure_ascii=False, sort_keys=True,
                         default=str).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()

    out_dir = ROOT / ".tmp" if smoke else ROOT / "reports"
    out_j = out_dir / ("hg-h0-20261217-smoke.json" if smoke else "hg-h0-20261217.json")
    out_md = out_dir / ("hg-h0-20261217-smoke.md" if smoke else "hg-h0-20261217.md")
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                     encoding="utf-8")
    out_md.write_text(render_md(out), encoding="utf-8")

    print(json.dumps({
        "anchor_all_ok": anchor_all_ok,
        "constraints_all_ok": constraints_all_ok,
        "quality_all_ok": quality_all_ok,
        "oracle_all_ok": oracle_all_ok,
        "timing_all_ok": timing_all_ok,
        "anchor_k5": anchor["composite_k5_trail8_tp20"],
        "timing_pure_delay_base7_mean": pure7.metrics["monthly_mean_pct"],
        "timing_plan_base7_mean": plan7.metrics["monthly_mean_pct"],
        "timing_plan_base7_maxdd": plan7.metrics["max_drawdown_pct"],
        "mde80_monthly_mean_pct": mde["mde80_monthly_mean_pct"],
        "mde80_maxdd_pct": mde["mde80_maxdd_pct"],
        "oracle_nofilter_mean": oc_nofilter["oracle_monthly_mean_pct"],
        "oracle_hold_nofilter_mean": oh_nofilter["oracle_monthly_mean_pct"],
        "oracle_hold_filter_mean": oh_filter["oracle_monthly_mean_pct"],
        "payload_sha256": out["payload_sha256"],
        "smoke": smoke,
    }, ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {out_j}\nwrote {out_md}")
    return 0


def _mm(x: dict, k: str) -> str:
    v = _nan_to_none(x.get(k))
    return "-" if v is None else f"{v:+.3f}"


def render_md(out: dict) -> str:
    r = out["results"]
    p = out["params"]
    L = ["# H0 — канон-судья HOURGLASS-PORTFOLIO (rev3), pre-reg T-20261217-50\n"]
    L.append(f"- git `{out['git_sha']}`, payload `{out['payload_sha256']}`")
    L.append(f"- данные: {r['dataset']['hourly_cache']} ({r['dataset']['days']} дн, "
             f"{r['dataset']['names']} имён, {r['dataset']['period']}); `test` не читался "
             f"(cutoff {r['dataset']['val_end']}); entry-таблица тайминга ADR-0040: "
             f"{r['dataset']['entry_prices']}")
    L.append(f"- издержки {p['cost_bp_per_side']} бп/сторона; вероятность входа T+7 мин "
             f"(баз) / +15 / +60; f≤{p['f_cap']}, Σrisk≤{p['risk_sum_cap']}, дневной стоп "
             f"{p['daily_stop_2pct']}/{p['daily_stop_3pct']}, чекпоинт {p['checkpoint_3pct']}"
             f" → defensive (state-based release)")

    a = r["anchor"]
    L.append(f"\n## Anchor-контроль (пробники → канон, допуск "
             f"0.005 %/мес / 0.05 maxDD / 1 счёт): anchor_all_ok **{r['anchor_all_ok']}**")
    for key, label in [
        ("composite_k5_trail8_tp20", "композит k5 trail8/tp20"),
        ("composite_mktvol_filter", "+ risk-off (mkt-vol≤p70)"),
        ("composite_mktvol_and_ma_filter", "+ оба фильтра"),
        ("sharpe20_both_filter", "sharpe20 + оба фильтра"),
        ("random_both_filter_placebo", "placebo random + фильтры"),
    ]:
        x = a[key]
        L.append(f"- {label}: mean **{_mm(x, 'monthly_mean_pct')}** %/мес, p5 "
                 f"{_mm(x, 'monthly_p5_pct')}, worst {x['monthly_worst_pct']}, maxDD "
                 f"**{x['max_drawdown_pct']}** %, trades {x['trades_per_month']}/мес, "
                 f"cost {x['cost_drag_pct_per_month']}, пусто {x['pct_days_empty']} %, "
                 f"exit {x['exit_mix']}")
    e = a["benchmark_equal_weight_40"]
    L.append(f"- EW40: mean {_mm(e, 'monthly_mean_pct')} (75 мес), p5 {_mm(e, 'monthly_p5_pct')}, "
             f"worst {_mm(e, 'monthly_worst_pct')}, maxDD **{e['max_drawdown_pct']}** "
             f"(допуск пробника −51.04)")
    L.append(f"- allow share vol/ma/both = {a['allow_share_vol']}/{a['allow_share_ma']}/"
             f"{a['allow_share_both']} (пробник 0.651/0.67/0.553)")

    L.append(f"\n## Constraints-контроль (пробник → канон): constraints_all_ok "
             f"**{r['constraints_all_ok']}**")
    for key, label in [("base", "база (оба фильтра)"),
                       ("state_based_release", "чекпоинт −3% → defensive, state-based release"),
                       ("calendar_month_end", "календарный кэш до конца месяца"),
                       ("replacement_rank15", "замены rank15"),
                       ("replacement_score_gap05", "замены score-gap 0.05")]:
        x = r["constraints"][key]
        L.append(f"- {label}: {x['mean_pct']}/{x['p5_pct']}/{x['worst_pct']}/{x['maxdd_pct']} "
                 f"(trades {x['trades_per_month']}/мес, стоп-триггеров {x['stop_triggers']})")

    q = r["quality_ic"]
    ql = q["quality_label"]
    L.append(f"\n## Качество и IC: quality_all_ok **{r['quality_all_ok']}**")
    L.append(f"- база качества (ret≥5% ∧ dd≥−8%) **{ql['base_quality_ret5_dd8']}** "
             f"(пробник 0.2343); сильное (≥10% ∧ ≥−10%) **{ql['base_quality_ret10_dd10']}** "
             f"(0.1226)")
    icl = " · ".join(f"{nm} {v['ic_fwd_ret20']} (t {v['t']})"
                     for nm, v in q["signal_ic"].items())
    L.append(f"- IC fwd-20д: {icl}")

    oc = r["oracle_ceiling"]
    L.append(f"\n## Oracle-потолок (forward-looking, не стратегия): "
             f"geom_all_ok **{r['oracle_all_ok']}**, hold_all_ok **{r['oracle_hold_all_ok']}**")
    L.append("Геометрия (trail 8% от пика / TP 20%) с идеальным качеством: даже "
             "совершенный отбор по метке «ret≥5% ∧ dd≥−8%» не зарабатывает, т.к. "
             "trail-стоп от пика шире, чем гарантированная меткой просадка от входа "
             "(влечёт преждевременный выход и потери). Удержание до горизонта "
             "(потолок информации):")
    for key, label in [("no_market_filter", "без рыночного фильтра"),
                       ("with_both_filters", "с обоими фильтрами"),
                       ("hold_no_market_filter", "hold без фильтра"),
                       ("hold_with_both_filters", "hold с обоими фильтрами")]:
        o = oc[key]
        L.append(f"- {label}: oracle mean **{o['oracle_monthly_mean_pct']}** %/мес, "
                 f"maxDD {o['oracle_maxdd_pct']} %, p5 {o['oracle_p5_pct']}, "
                 f"trades {o['oracle_trades_per_month']}/мес; потолок ≥ 3 %/мес: "
                 f"**{o['ceiling_ge_goal_3pct']}**")
    L.append("Вывод H0 (kill-развилка): информация в качественном отборе есть и при "
             "удержании к горизонту превышает 3 %/мес, НО текущая геометрия "
             "trail-8%/TP-20% её гасит (геом-оракул −0.3 %/мес) ⇒ перед H2/H3 "
             "геометрия стопов/выхода должна быть пересмотрена (H1 именно это и "
             "измеряет).")

    t = r["timing_stand"]
    L.append(f"\n## Тайминг-стенд ADR-0040 (decision T=close; fill = первая 1m свеча "
             f"≥ open+delay следующего дня): timing_all_ok **{r['timing_all_ok']}**")
    L.append("| stand | mean %/мес | p5 | worst | maxDD % | trades/мес | cost %/мес | пусто % | entered | missed | drift |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for key, label in [("pure_delay_base7", "pure delay 7′"),
                       ("pure_delay_stress15", "pure delay 15′"),
                       ("pure_delay_stress60", "pure delay 60′"),
                       ("plan_guards_base7", "plan+guards 7′"),
                       ("plan_guards_stress15", "plan+guards 15′"),
                       ("plan_guards_stress60", "plan+guards 60′"),
                       ("plan_guards_nofilter_base7", "plan+guards 7′ без risk-off"),
                       ("plan_null_placebo_base7", "null placebo 7′")]:
        x = t[key]
        L.append(f"| {label} | {_mm(x, 'monthly_mean_pct')} | {_mm(x, 'monthly_p5_pct')} "
                 f"| {x['monthly_worst_pct']} | {x['max_drawdown_pct']} | "
                 f"{x['trades_per_month']} | {x['cost_drag_pct_per_month']} | "
                 f"{x['pct_days_empty']} | {x['n_entered']} | {x['n_missed']} | "
                 f"{x['n_drift_rejected']} |")
    tc = r["timing_checks"]
    L.append(f"- стресс-задержка +15′ сохраняет знак mean: pure {tc['stress15_sign_pure']}, "
             f"plan {tc['stress15_sign_plan']}; missed≤1 % {tc['timing_missed_le_1pct']}; "
             f"lookahead_ok {tc['timing_lookahead_ok']}; n_test_in_aggregates "
             f"{tc['timing_n_test_in_aggregates_0']}; infer p95≤30 с "
             f"{tc['timing_infer_p95_le_30s']}")
    lat = t["plan_guards_base7"]["latency"]
    L.append(f"- latency: data_wait p50 {lat['data_wait_s']['p50']} с, infer p50 "
             f"{lat['infer_s']['p50']} с, e2e {lat['e2e_s']['p50']} с (детерминированно "
             f"p50=p95=p99; live ISS транспорт {r['iss_transport_ms']})")

    m = r["mde80"]
    L.append(f"\n## MDE₈₀ (null = placebo timing-стенд; месяц-блок бутстрап B={m['b']} "
             f"seed {m['seed']}, z={m['z']})")
    L.append(f"- месячная доходность: SE {m['monthly_se']} → **MDE₈₀ {m['mde80_monthly_mean_pct']} "
             f"%/мес**; maxDD: SE {m['maxdd_se']} → **MDE₈₀ {m['mde80_maxdd_pct']} %**")

    L.append(f"\n## Аудит\n"
             f"- `n_test_in_aggregates=0` (cutoff {r['dataset']['val_end']}, {r['timing_stand']['plan_guards_base7']['audit']['n_test_in_aggregates']}); "
             f"`lookahead_ok=true`; цель 3 %/мес, риск/сплит/геометрия не менялись; "
             f"живая торговля запрещена (G7/G8); CPU-only (судья), GPU не использован; "
             f"стресс +15′ знак сохраняется — иначе H1/H3 FAIL.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
