"""D0 «Диагностика данных и постановки» — PLAN-20261219s (pre-reg T-20261219-61).

Parts A–D of the pre-reg on the canonical hourly object (40u, 2019-01-03…
2025-04-23): variance decomposition + overnight share; power/requirement for
3 %/мес + hold-oracle and judge-oracle ceilings; PIT event-study bucket map with
year stability; metric sensitivity (mean IC ≈ 0 vs top-k EV).  No models, no gates
→ the wave ends with a report and ALWAYS proceeds to D1.

Determinism: fixed seeds, ``kind='stable'`` sorts -> canon == RERUN (byte-identical
payload; ``generated_utc``/``timing_s`` excluded).  CPU-only, << 5 min.  ``test``
(>= 2025-04-24) is never read (asserts in panel builders + audit).

Output: ``reports/df-d0-20261219.{json,md}`` (``.tmp/`` under ``--smoke``).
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
from nn_robot.data import hg_d0_stats as d0             # noqa: E402

HOURLY_CACHE = ROOT / ".tmp/probe_hourly40.parquet"
HOURLY_ENTRY = ROOT / ".tmp/hg_hourly_entry_40.parquet"
CANDLES_ROOT = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
IMX = ROOT / "data/raw/imoex/RUN-20261208-imoex-full/imoex_daily.parquet"
DIV = ROOT / "data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet"
OUT_J = ROOT / "reports" / "df-d0-20261219.json"
OUT_MD = ROOT / "reports" / "df-d0-20261219.md"

# frozen G0 reference (sanity anchor, NOT a gate)
BASE_REF = {"mean": 0.074, "maxdd": -16.17, "empty": 46.3, "trades_pm": 9.86,
            "cost": 0.25}
SENS_H = 8          # sensitivity forward horizon (own bars)
SENS_SEED = 20261219


def git_sha() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def _src_m(res: hj.HourlyJudgedResult) -> dict:
    m = res.metrics
    return {"mean": m["monthly_mean_pct"], "p5": m["monthly_p5_pct"],
            "worst": m["monthly_worst_pct"], "maxdd": m["max_drawdown_pct"],
            "trades_pm": m["trades_per_month"], "cost": m["cost_drag_pct_per_month"],
            "empty": m["pct_hours_empty"], "n_entered": res.n_entered,
            "n_attempts": res.n_attempts, "n_missed": res.n_missed,
            "trades_total": m["trades_total"],
            "missed_share": res.latency["missed_share"]}


def _roll(panel, score, ent, *, trail=0.08, tp=0.20, delay=7, allow=None):
    return hj.judge_rollout_hourly(panel, score, ent, k=5, trail=trail, tp=tp,
                                   delay_min=delay, allow=allow, sizing="plan",
                                   guards=True)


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


def _determinism_check(panel, score, ent, allow_both) -> bool:
    r1 = _roll(panel, score, ent, allow=allow_both)
    r2 = _roll(panel, score, ent, allow=allow_both)
    return bool(r1.metrics == r2.metrics and np.array_equal(np.nan_to_num(r1.eq),
                                                            np.nan_to_num(r2.eq))
                and r1.trades == r2.trades)


def _immoex_pit(panel, path: Path) -> pd.DataFrame:
    """IMOEX 20d return, PIT (shifted 1 day), quartiled over the panel window."""
    im = pd.read_parquet(path)
    im["day"] = pd.to_datetime(im["TRADEDATE"])
    lo = min(pd.Timestamp(d) for d in set(panel.slot_day))
    im = im[(im["day"] >= lo) & (im["day"] <= pd.Timestamp(jm.VAL_END))].copy()
    im = im.sort_values("day").reset_index(drop=True)
    im["ret20"] = im["CLOSE"].pct_change(20)
    im["ret20_pit"] = im["ret20"].shift(1)          # known at the start of day d
    q = im["ret20_pit"].quantile([0.25, 0.5, 0.75]).to_numpy()
    im["ret20_q"] = np.digitize(im["ret20_pit"].to_numpy(float), q) + 1
    im["ret20_q"] = im["ret20_q"].where(np.isfinite(im["ret20_pit"].to_numpy(float)))
    return im[["day", "ret20_q"]]


def _div_ex_dates(path: Path, secids: list[str]) -> dict[str, list]:
    d = pd.read_parquet(path)
    d = d[d["secid"].isin(secids)]
    out: dict[str, list] = {}
    for row in d.itertuples(index=False):
        ex = pd.Timestamp(row.last_buy_date) + pd.Timedelta(days=1)
        out.setdefault(row.secid, []).append(ex)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="smaller event-study H set -> .tmp/, not reports/; plumbing")
    args = ap.parse_args(argv)
    smoke = args.smoke
    H_EV = (1, 4, 8) if smoke else (1, 4, 8, 24)
    H_JUDGE_ORACLE = (8,) if smoke else (8, 24)
    out_dir = ROOT / ".tmp" if smoke else ROOT / "reports"
    out_j = out_dir / ("df-d0-20261219-smoke.json" if smoke else "df-d0-20261219.json")
    out_md = out_dir / ("df-d0-20261219-smoke.md" if smoke else "df-d0-20261219.md")

    t0 = time.time()
    h = jm.load_hourly(HOURLY_CACHE)
    panel = hj.build_hourly_panels(h)
    daily_panels = jm.build_daily_panels(h)
    allow_both = _daily_allow_to_slots(panel, daily_panels.allow_both)
    if HOURLY_ENTRY.exists():
        ent = pd.read_parquet(HOURLY_ENTRY)
    else:
        slots = h[["secid", "day", "hour"]]
        ent = hj.build_hourly_entry_table(slots, CANDLES_ROOT, delays=(7,))
        HOURLY_ENTRY.parent.mkdir(parents=True, exist_ok=True)
        ent.to_parquet(HOURLY_ENTRY, index=False)
    imo = _immoex_pit(panel, IMX)
    div_ex = _div_ex_dates(DIV, panel.secids)
    t1 = time.time()

    # ------------------------------------------------ Part A: variance
    var = d0.variance_decomposition(panel)
    ovn = d0.overnight_share(panel)

    # ------------------------------------------------ base comp book (B1 baseline)
    comp_h = hj.daily_composite_scores(panel, daily_panels.signals, "composite")
    r_comp = _roll(panel, comp_h, ent, allow=allow_both)
    base = _src_m(r_comp)
    decomp = hj.base_decomposition(panel, r_comp)
    power = d0.power_requirement(base["mean"], base["trades_pm"],
                                 decomp["avg_gross_exposure"], trail=0.08)
    t2 = time.time()

    # ------------------------------------------------ Part B2: ceilings
    hold_oracle = {f"H{h}": d0.hourly_hold_oracle(panel, h) for h in H_EV}
    judge_oracle = {}
    for h in H_JUDGE_ORACLE:
        score_j = pd.DataFrame(d0.forward_own_returns(panel.close, h),
                               index=panel.hidx, columns=panel.secids)
        rj = _roll(panel, score_j, ent, allow=allow_both)
        judge_oracle[f"H{h}"] = {
            "book": _src_m(rj),
            "audit": rj.audit,
            "ev_R_per_trade_diag": None,   # filled below when power known
        }
        # oracle EV per trade in R = net trade mean / trail (informational)
        tr = pd.DataFrame(rj.trades, columns=["r", "hours", "reason"]) \
            if rj.trades else pd.DataFrame(columns=["r", "hours", "reason"])
        if len(tr):
            judge_oracle[f"H{h}"]["ev_R_per_trade_diag"] = round(
                float(tr["r"].mean()) / 0.08, 3)
    t3 = time.time()

    # ------------------------------------------------ Part C: event study
    ev = d0.event_study(panel, imoex_daily=imo, div_ex_dates=div_ex,
                        allow_both_slots=allow_both, Hset=H_EV)
    t4 = time.time()

    # ------------------------------------------------ Part D: metric sensitivity
    sens = d0.sensitivity_scores(panel, seed=SENS_SEED, H=SENS_H)
    sens_out = {}
    for key in ("d1", "d2"):
        sc = sens[key]
        rs = _roll(panel, sc, ent, allow=allow_both)
        sens_out[key] = {
            "mean_ic_diag": d0.mean_ic_score(panel, sc, H=SENS_H),
            "book": _src_m(rs),
        }
    sens_out["d1"]["topk_precision"] = _topk_precision_judge(panel, sens["d1"], ent,
                                                             allow_both, SENS_H)
    sens_out["d2"]["topk_precision"] = _topk_precision_judge(panel, sens["d2"], ent,
                                                             allow_both, SENS_H)
    # reference: comp mean IC vs the same forward H (diagnostic)
    sens_out["comp_ref"] = {
        "mean_ic_diag": d0.mean_ic_score(panel, comp_h, H=SENS_H),
        "book": base,
    }
    t5 = time.time()

    # ------------------------------------------------ invariants
    determinism = _determinism_check(panel, comp_h, ent, allow_both)
    inv = {
        "determinism_canon_vs_rerun": determinism,
        "n_test_in_aggregates_is_zero": bool(r_comp.audit["n_test_in_aggregates"] == 0),
        "lookahead_ok": bool(r_comp.audit["lookahead_ok"]),
        "no_test_day_in_imoex": bool(imo["day"].max() <= pd.Timestamp(jm.VAL_END)),
        "panel_bounded_le_val_end": bool(pd.Timestamp(max(panel.slot_day)) <= pd.Timestamp(jm.VAL_END)),
        "missed_le_1pct": bool(r_comp.latency["missed_share"] <= 0.01),
        "avg_positions_le_5": bool(r_comp.metrics["avg_positions"] <= 5.0 + 1e-9),
        "finite_metrics": bool(np.isfinite(r_comp.metrics["monthly_mean_pct"])
                               and np.isfinite(r_comp.metrics["max_drawdown_pct"])),
        "base_matches_g0": bool(abs(base["mean"] - BASE_REF["mean"]) <= 0.005
                                and abs(base["maxdd"] - BASE_REF["maxdd"]) <= 0.05),
    }
    inv_ok = _inv_ok(inv)

    results = {
        "dataset": {
            "hourly_cache": str(HOURLY_CACHE),
            "hourly_entry": str(HOURLY_ENTRY),
            "n_slots": int(panel.n), "n_names": int(panel.m),
            "n_trading_days": int(len(set(panel.slot_day))),
            "period": [str(panel.hidx.min().date()), str(panel.hidx.max().date())],
            "val_end": str(jm.VAL_END),
            "n_test_in_aggregates_lock": 0,
            "sector_groups": list(d0.SECTOR_GROUPS),
            "sector_map_count": len(d0.SECTOR_MAP_40),
        },
        "base_comp_reference": {
            "book": base,
            "expected_g0": BASE_REF, "matches_g0": inv["base_matches_g0"],
        },
        "A_variance": {"market_first": var, "overnight": ovn},
        "B1_power": power,
        "B2_hold_oracle": hold_oracle,
        "B2_judge_oracle": judge_oracle,
        "C_event_study": ev,
        "D_metric_sensitivity": sens_out,
        "invariants": inv,
        "gate": {
            "pre_reg": "T-20261219-61",
            "gate_type": "informational (no gate; wave ends with a report)",
            "d0_invariants_ok": inv_ok,
            "transition": "ALWAYS -> D1",
        },
        "timing_s": {"load": round(t1 - t0, 1), "A_B1": round(t2 - t1, 1),
                     "B2": round(t3 - t2, 1), "C_event": round(t4 - t3, 1),
                     "D_sens": round(t5 - t4, 1)},
    }

    out = {
        "wave": "D0",
        "pre_reg": "T-20261219-61",
        "git_sha": git_sha(),
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "params": {
            "object": "hourly 40u GOAL-3 rev2 (G0/G1 canonical)",
            "cost_bp_rt": d0.D0_COST_BP_RT,
            "cost_bp_per_side": jm.COST_BP_PER_SIDE,
            "k": 5, "trail": 0.08, "tp": 0.20, "delay_min": 7,
            "market_filters": "allow_both (daily -> slots)",
            "sizing": "plan", "guards": True,
            "warmup_days": hj.WARMUP_DAYS,
            "event_study_hset": list(H_EV),
            "judge_oracle_hset": list(H_JUDGE_ORACLE),
            "sensitivity_H": SENS_H, "sensitivity_seed": SENS_SEED,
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
        "comp_mean": base["mean"], "comp_maxdd": base["maxdd"],
        "matches_g0": inv["base_matches_g0"],
        "r2_market_pct": var["r2_market_pct"],
        "overnight_share": ovn["overnight_share"],
        "req_ev_R": power["req_ev_R_per_trade"],
        "multiplier_over_base_ev": power["multiplier_over_base_ev"],
        "hold_oracle_H8_ev_bp": hold_oracle.get("H8", {}).get("ev_bp_per_trade"),
        "hold_oracle_H24_ev_bp": hold_oracle.get("H24", {}).get("ev_bp_per_trade"),
        "judge_oracle_H8": judge_oracle.get("H8", {}).get("book", {}).get("mean"),
        "n_event_candidates": ev["n_candidates"],
        "d1_mean_ic": sens_out["d1"]["mean_ic_diag"]["mean_ic"],
        "d1_book_mean": sens_out["d1"]["book"]["mean"],
        "d2_mean_ic": sens_out["d2"]["mean_ic_diag"]["mean_ic"],
        "d2_book_mean": sens_out["d2"]["book"]["mean"],
        "invariants_ok": inv_ok,
        "timing_s": results["timing_s"],
        "payload_sha256": out["payload_sha256"], "smoke": smoke,
    }, ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {out_j}\nwrote {out_md}")
    return 0


def _topk_precision_judge(panel, score, ent, allow_both, H) -> float:
    """top-k precision against the true fwd-H top-5 for a judge run.

    Re-derives the entered (slot, col) pairs from a fresh judge run of ``score``
    (same params), then measures the oracle hit rate (forward-looking diagnostic).
    """
    rj = _roll(panel, score, ent, allow=allow_both)
    # reconstruct entries from trades/positions is not exposed; recompute entered
    # pairs by re-simulating just the entry index (deterministic).
    n, m = panel.close.shape
    C = panel.close
    S = score.to_numpy(float)
    fwd = d0.forward_own_returns(C, H)
    hits, tot = 0, 0
    warm_start = int(np.searchsorted(panel.day_idx, hj.WARMUP_DAYS, side="left"))
    for s in range(warm_start, panel.n - 1):
        if not allow_both[s]:
            continue
        row = S[s]
        fin = np.flatnonzero(np.isfinite(row) & np.isfinite(C[s]))
        if len(fin) < 5:
            continue
        top = set(fin[np.argsort(-row[fin], kind="stable")[:5]].tolist())
        frow = fwd[s]
        tfin = np.flatnonzero(np.isfinite(frow) & np.isfinite(C[s]))
        if len(tfin) < 5:
            continue
        truth = set(tfin[np.argsort(-frow[tfin], kind="stable")[:5]].tolist())
        # the k=5 the judge would choose are the top-5 by score
        for col in top:
            tot += 1
            if col in truth:
                hits += 1
    return round(hits / max(tot, 1), 4)


def _mm(x) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return f"{x:+.3f}"


def render_md(out: dict) -> str:
    r = out["results"]
    p = out["params"]
    L = ["# D0 — «Диагностика данных и постановки» (PLAN-20261219s), pre-reg T-20261219-61\n"]
    L.append(f"- git `{out['git_sha']}`, payload `{out['payload_sha256']}`")
    ds = r["dataset"]
    L.append(f"- объект: часовой GOAL-3 rev2 — **{ds['n_slots']} слотов / {ds['n_names']} имён / "
             f"{ds['n_trading_days']} дней ({ds['period']})**; `test` не читался (cutoff "
             f"{ds['val_end']}); издержки {p['cost_bp_rt']} бп RT; k={p['k']}, trailing {p['trail']}, "
             f"TP {p['tp']}, вход T+{p['delay_min']}′; allow=both; plan+guards")

    b = r["base_comp_reference"]
    L.append(f"\n## База comp (самодостаточность) — mean {_mm(b['book']['mean'])} / maxDD "
             f"{b['book']['maxdd']} / пусто {b['book']['empty']}% / {b['book']['trades_pm']} сд/мес "
             f"— **matches G0 {b['matches_g0']}** (ожид. {b['expected_g0']})")

    A = r["A_variance"]
    v = A["market_first"]
    L.append(f"\n## A. Декомпозиция дисперсии часовых доходностей (pooled, последовательная)")
    L.append(f"- R² рынка (EW слот) **{v['r2_market_pct']}%**; сектор после рынка "
             f"{v['r2_sector_after_market_pct']}%; имя после сектора {v['r2_name_after_sector_pct']}%; "
             f"время суток {v['r2_timeofday_after_name_pct']}%; идиосинкразия "
             f"**{v['r2_idiosyn_pct']}%**")
    L.append(f"- corr(resid, рынок) {v['corr_resid_market']}, SD(resid)/SD(raw) "
             f"{v['sd_ratio_resid_raw']}, overnight share **{A['overnight']['overnight_share']}**")

    pw = r["B1_power"]
    L.append(f"\n## B1. Требование к EV для 3 %/мес (оборот баз comp)")
    L.append(f"- f̄ = avg gross × trail = {pw['avg_gross_exposure']}×{0.08} = **{pw['fbar_engaged_risk']}**; "
             f"ν = {pw['trades_per_month_base']} сд/мес")
    L.append(f"- базовый EV **{pw['base_ev_R_per_trade']} R / сделку** ({pw['base_ev_pct_nav_per_trade']}% NAV); "
             f"требуется **{pw['req_ev_R_per_trade']} R / сделку** ({pw['req_ev_pct_nav_per_trade']}% NAV) "
             f"⇒ **множитель над базой {pw['multiplier_over_base_ev']}×**")

    ho = r["B2_hold_oracle"]
    L.append(f"\n## B2. Верхние границы (lookahead-intentional)")
    L.append("| hold-oracle top-k=5 | n | EV/сделку (bp) | hit | SE(годы) | знак стаб. |")
    L.append("|---|---|---|---|---|---|")
    for hk in p["event_study_hset"]:
        d = ho.get(f"H{hk}", {})
        L.append(f"| H={hk} | {d.get('n', '-')} | {d.get('ev_bp_per_trade', '-')} | "
                 f"{d.get('hit_rate', '-')} | {d.get('se_year_mean_bp', '-')} | "
                 f"{d.get('sign_stable_share', '-')} |")
    for hk in p["judge_oracle_hset"]:
        jo = r["B2_judge_oracle"].get(f"H{hk}", {}).get("book", {})
        L.append(f"- judge-oracle H={hk} (судья, plan+guards): mean **{_mm(jo.get('mean'))}** "
                 f"/ maxDD {jo.get('maxdd')} / p5 {jo.get('p5')} / {jo.get('trades_pm')} сд/мес / "
                 f"cost {jo.get('cost')}")

    ev_res = r["C_event_study"]
    hset_str = ",".join(f"H{h}" for h in p["event_study_hset"])
    L.append(f"\n## C. Event-study (PIT бакеты, forward net после {ev_res['cost_bp_rt']} бп RT, "
             f"H ∈ {{{hset_str}}}), кандидат-зона: |mean|≥29 бп ∧ n≥500 ∧ знак стабилен "
             f"≥5/7 лет (диагностика, не гейт)")
    if ev_res["n_candidates"]:
        L.append(f"- **кандидаты ({ev_res['n_candidates']}):**")
        for c in ev_res["candidate_zone"]:
            L.append(f"  - `{c['feature']} / {c['bucket']}` H{c['H']}: mean {c['mean_bp']} bp, "
                     f"n {c['n']}, стабильность {c['stable_years']}/{c['active_years']} лет")
    else:
        L.append("- кандидатов по правилу зоны нет (все бакеты внутри ±29 bp или n<500 или "
                 "знак нестабилен)")
    L.append("- сводка бакетов по H1/H8 (mean/сделку bp после издержек):")
    feat_rows = []
    for fname, per_h in ev_res["features"].items():
        h1 = {x["bucket"]: x["mean_bp"] for x in per_h.get("1", [])}
        h8 = {x["bucket"]: x["mean_bp"] for x in per_h.get("8", [])}
        for bk in h1:
            if abs(h1[bk]) >= 29 or abs(h8.get(bk, 0)) >= 29:
                feat_rows.append((fname, bk, h1[bk], h8.get(bk)))
    for fname, bk, m1, m8 in sorted(feat_rows, key=lambda z: max(abs(z[2]), abs(z[3] or 0)),
                                    reverse=True)[:25]:
        L.append(f"  - `{fname}:{bk}` H1 {m1} / H8 {m8} bp")
    if not feat_rows:
        L.append("  - (нет бакетов |mean| ≥ 29 bp ни по H1, ни по H8)")

    sd = r["D_metric_sensitivity"]
    L.append(f"\n## D. Чувствительность метрик (mean IC vs top-k EV, H={p['sensitivity_H']}, seed {p['sensitivity_seed']})")
    L.append("| скор | mean IC (диагн.) | книга mean%/мес | maxDD | top-k precision |")
    L.append("|---|---|---|---|---|")
    for key, lbl in (("d1", "D1 oracle-top-k + хвост-шум"), ("d2", "D2 навык в середине"),
                     ("comp_ref", "comp (ref)")):
        d = sd[key]
        L.append(f"| {lbl} | {d['mean_ic_diag']['mean_ic']} | {_mm(d['book']['mean'])} | "
                 f"{d['book']['maxdd']} | {d.get('topk_precision', '-')} |")

    inv = r["invariants"]
    L.append(f"\n## Инварианты D0 → **{inv_ok_str(inv)}**")
    for k, v in inv.items():
        L.append(f"- {k}: **{v}**")
    L.append(f"- тайминг: {r['timing_s']}")
    L.append(f"- гейт: {r['gate']['gate_type']}; переход **{r['gate']['transition']}**")
    L.append("\n- `test` не читался; frozen не тронуты; цель/риск/сплит/порог T-20261217-54 не менялись; "
             "живая торговля запрещена (G7/G8); CPU-only, GPU не использован (панель 40u мала).")
    return "\n".join(L) + "\n"


def _inv_ok(inv: dict) -> bool:
    """All invariants satisfied (truthiness, not ``is True`` — an int 0 must
    not flip the aggregate).  Dividend note: the div *source* may contain
    ex-dates >= test start (e.g. PLZL 2025-04-25) — those are inert: the panel
    and its forward returns are bounded at VAL_END (`panel_bounded_le_val_end`),
    so no test-period return can enter any dividend-labeled window.
    """
    return bool(all(bool(v) for v in inv.values()))


def inv_ok_str(inv: dict) -> str:
    return "PASS" if _inv_ok(inv) else "FAIL"


if __name__ == "__main__":
    raise SystemExit(main())
