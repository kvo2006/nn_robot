"""A1 (wave 1, reduced 2/2) — blind re-run of N1 core numbers (PLAN-20261230, T-20261230-N1).

Independent reproduction of the N1 report `reports/g6-n1-20261230.md` WITHOUT reading it:
  - book judge v6(rank_gate=True) on dividend-adjusted panel (g5-20261230, shortable 73,
    G3 mask, NO absolute |G| threshold), policy H=24 / k=4 / dec 0.65 / floor -2% / guards=1,
    sl=b.s0.SL_ATR, tp_mult=4.0, wall_cap=48, atr=sh_adj[atr], k_sl=2.0, sl_floor=b.s0.SL_ATR,
    tp_rule=4sl, risk_sum_cap=0.05, allow=M_BOTH, cluster, risk_cap_nav=True, cash_break=True,
    warmup, signed=True, liq=True.
  - per-year profile via g5_judge.book_by_year; ALL + per-year mean sanity.
  - epochs 2019-23 vs 2024-25 implemented HERE from res.eq / trade_geo (own code, not N1-script).
  - top-1 diagnostics k=1 guards in {True, False}.
  - coverage: parade classes (2019-23 only) have n=0 in 2024-25; g5t have n>0;
    panel <= 2025-04-23; n_test=0.
Author: A1 verification subagent (blind). Nothing committed.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scs

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

G5JUDGE = ROOT / "scripts/diag/g5_judge_20261230.py"
G5T_DIR = ROOT / "reports/_ver_a1_g5t-scores"
PARADE = {
    "R1_ridge": ROOT / "reports/g5-r1r2-20261230-scores/r1_ridge_a1.S.npz",
    "R2_xgb": ROOT / "reports/g5-r1r2-20261230-scores/xgb_md6_lr03.S.npz",
    "R3_mlp": ROOT / "reports/g5-r3-mlp-20261230-scores/mlp_h256_e6.S.npz",
    "R4_seq": ROOT / "reports/g5-r4-seq-20261230-scores/seq_lstm.S.npz",
    "R5_ens": ROOT / "reports/g5-r5-ens-20261230-scores/ens_equal.S.npz",
}
BEST = "trend_ret_8_xgb_md6_lr03_n800"
CFG = dict(k=4, H=24, dec=0.65, floor=-0.020, guards=True, k_sl=2.0, wall_cap=48)

MAX_PANEL_DAY = pd.Timestamp("2025-04-23")


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_g5():
    spec = importlib.util.spec_from_file_location("g5_judge_20261230", str(G5JUDGE))
    gj = importlib.util.module_from_spec(spec)
    sys.modules["g5_judge_20261230"] = gj
    spec.loader.exec_module(gj)
    return gj


def load_score(path: Path, shape: tuple) -> np.ndarray:
    z = np.load(path)
    key = "G" if "G" in z.keys() else "score"
    G = np.asarray(z[key], dtype=np.float64)
    assert G.shape == tuple(shape), f"{path}: {G.shape} != {shape}"
    return G


def make_book(p, judge, G, *, k: int, guards: bool):
    """Same mask as N1 (rank_gate deploy): G3 mask + shortable 73, NO abs threshold."""
    g3, b = p["g3"], p["b"]
    sh_adj, panel = p["sh_adj"], p["panel_adj"]
    Gu = g3.restrict_columns(
        g3.mask_score_events(np.array(G, dtype=np.float64, copy=True), p["eslots"]),
        p["secids"], p["shortable"])
    kw = dict(signed=True, k=int(k), liq=True, guards=guards,
              sl=b.s0.SL_ATR, tp_mult=4.0, H=int(CFG["H"]), wall_cap=CFG["wall_cap"],
              atr=sh_adj["atr"], k_sl=CFG["k_sl"], sl_floor=b.s0.SL_ATR, tp_rule="4sl",
              risk_sum_cap=0.05, allow=sh_adj["M_BOTH"], sizing_dec=CFG["dec"],
              floor_mtd=CFG["floor"], cluster=sh_adj["cluster_of"],
              risk_cap_nav=True, cash_break=True,
              warmup_days=int(sh_adj["warmup"]), rank_gate=True)
    res = judge(panel, np.array(Gu, dtype=np.float64, copy=True),
                entry_map=sh_adj["ep"], **kw)
    assert res.audit["n_test_in_aggregates"] == 0, "n_test != 0 at judge"
    stats = g3._book_stats(res, sh_adj)
    stats["n_test"] = int(res.audit["n_test_in_aggregates"])
    stats["n_missed"] = int(res.n_missed_fill)
    stats["n_attempts"] = int(res.n_attempts)
    return stats, res, Gu


# ---------------- own epoch implementation (independent, from res.eq/trade_geo) --------
def my_epochs(res, sh_adj) -> dict:
    """Epochs 2019-23 / 2024-25: own computation.

    mean = mean of calendar-month eq returns in the epoch (pct).
    T    = sum(frac)/n_months, frac = w / eq[s0].
    r_w  = (mean + cost_alloc)/T*100, cost_alloc = global_cost_drag * T_epoch/T_all
           (global cost drag allocated proportionally to turnover, same as per-year book).
    Welch t-test on the two epochs' monthly returns.
    """
    eq = np.asarray(res.eq, dtype=float)
    hidx_dt = sh_adj["hidx_dt"]
    tg = res.trade_geo
    s0 = np.array([t["s0"] for t in tg], dtype=int)
    r = np.array([t["r"] for t in tg], dtype=float)
    w = np.array([t["w"] for t in tg], dtype=float)
    frac = np.where(np.isfinite(eq[s0]), w / eq[s0], np.nan)
    tyear = np.array(pd.DatetimeIndex(hidx_dt[s0]).year, dtype=int)

    s_eq = pd.Series(eq, index=hidx_dt).dropna()
    mret = s_eq.resample("ME").last().pct_change().dropna() * 100
    myear = np.array(mret.index.year, dtype=int)

    n_m_all = int(res.metrics["months"])
    T_all = float(np.nansum(frac)) / max(n_m_all, 1)
    cost_all = float(res.metrics.get("cost_drag_pct_per_month") or 0.0)

    groups = {"early_2019_2023": (2019, 2023), "late_2024_2025": (2024, 2025)}
    out = {}
    for name, (y0, y1) in groups.items():
        sel_t = (tyear >= y0) & (tyear <= y1)
        sel_m = (myear >= y0) & (myear <= y1)
        n_tr, n_m0 = int(sel_t.sum()), int(sel_m.sum())
        mean_ep = float(mret[sel_m].mean()) if sel_m.any() else None
        T_ep = float(np.nansum(frac[sel_t])) / max(n_m0, 1) if n_m0 else 0.0
        cost_ep = cost_all * T_ep / max(T_all, 1e-12) if T_all else 0.0
        rw_ep = ((mean_ep + cost_ep) / max(T_ep, 1e-9) * 100.0
                 if (mean_ep is not None and T_ep > 0) else None)
        out[name] = dict(n_trades=n_tr, n_months=n_m0,
                         mean_pct=(round(mean_ep, 3) if mean_ep is not None else None),
                         T=round(T_ep, 3),
                         r_w_bp=(round(rw_ep, 2) if rw_ep is not None else None),
                         mean_frac=(round(float(np.nanmean(frac[sel_t])), 5) if n_tr else None))
    e1 = mret[(myear >= 2019) & (myear <= 2023)].to_numpy()
    e2 = mret[(myear >= 2024) & (myear <= 2025)].to_numpy()
    if len(e1) >= 3 and len(e2) >= 3:
        tt = scs.ttest_ind(e1, e2, equal_var=False)
        out["t_mean_diff"] = dict(t=round(float(tt.statistic), 4),
                                  p=round(float(tt.pvalue), 5),
                                  n1=len(e1), n2=len(e2),
                                  m1=round(float(e1.mean()), 4), m2=round(float(e2.mean()), 4),
                                  s1=round(float(e1.std(ddof=1)), 4),
                                  s2=round(float(e2.std(ddof=1)), 4))
    return out


def year_coverage(G: np.ndarray, panel) -> dict:
    """Per-year counts of slots with >=1 finite cell; last finite slot day."""
    fin = np.isfinite(G)
    slot_year = np.array(pd.DatetimeIndex(panel.slot_day).year, dtype=int)
    out = {}
    for y in range(2019, 2026):
        m = slot_year == y
        if not m.any():
            continue
        out[str(y)] = int(fin[m].any(axis=1).sum())
    last = int(np.flatnonzero(fin.any(axis=1))[-1]) if fin.any(axis=1).any() else None
    return {"by_year_slots_with_data": out,
            "last_finite_slot": last,
            "last_finite_day": (None if last is None else
                                str(pd.Timestamp(panel.slot_day[last]).date()))}


def main() -> int:
    t0 = time.time()
    gj = load_g5()
    from nn_robot.signal.surge_judge_v6 import judge_hh_v6
    p = gj.provider()
    panel = p["panel_adj"]
    shape = (panel.n, panel.m)
    slot_day_max = pd.Timestamp(max(pd.Timestamp(d) for d in panel.slot_day))
    print(f"panel {panel.n}x{panel.m} · max day {slot_day_max.date()} · "
          f"shortable {len(p['shortable'])} · eslots {len(p['eslots'])}", flush=True)
    assert slot_day_max <= MAX_PANEL_DAY, f"panel exceeds reserve {MAX_PANEL_DAY.date()}"

    best_path = G5T_DIR / f"{BEST}.S.npz"
    Gb = load_score(best_path, shape)
    print(f"best score {BEST}: sha {sha256_of(best_path)[:12]} · n_finite {np.isfinite(Gb).sum()}", flush=True)

    # ---- 1-3: main book k=4 guards=1 ----
    st, res, Gu = make_book(p, judge_hh_v6, Gb, k=4, guards=True)
    by = gj.book_by_year(res, p["sh_adj"])
    my_ep = my_epochs(res, p["sh_adj"])
    print("\n=== BOOK k=4 guards=1 (best score) ===")
    print(f"ALL: mean {st['mean_pct']} %/мес · r_w {st['r_w_bp']} бп · T "
          f"{st['turnover_T_Nav_per_month']} · n {st['n']} · cost {st['cost']} · "
          f"maxDD {st['maxDD']} · n_test {st['n_test']}")
    for y in ("2019", "2020", "2021", "2022", "2023", "2024", "2025", "ALL"):
        v = by.get(y)
        if v is None:
            continue
        print(f"  {y:4s}: mean {v['mean_pct']} · r_w {v['r_w_bp']} · T {v['T']} · n {v['n']}")
    print("  MY EPOCHS:", json.dumps({k: v for k, v in my_ep.items()},
                                     ensure_ascii=False))
    # rank_gate params sanity
    print("  judge params:", json.dumps(res.params, ensure_ascii=False, default=str))

    # ---- 4: top-1 k=1 guards in {T,F} ----
    print("\n=== TOP-1 diagnostics (k=1) ===")
    top = {}
    for guards in (True, False):
        st1, res1, _ = make_book(p, judge_hh_v6, Gb, k=1, guards=guards)
        by1 = gj.book_by_year(res1, p["sh_adj"])
        top[guards] = dict(mean=st1["mean_pct"], r_w=st1["r_w_bp"],
                           T=st1["turnover_T_Nav_per_month"], n=st1["n"],
                           maxDD=st1["maxDD"], cost=st1["cost"],
                           by_year={y: v for y, v in by1.items() if y != "ALL"})
        print(f"  guards={int(guards)}: ALL mean {st1['mean_pct']} · r_w {st1['r_w_bp']} · "
              f"T {st1['turnover_T_Nav_per_month']} · n {st1['n']} · maxDD {st1['maxDD']}")
        for y in ("2019", "2020", "2021", "2022", "2023", "2024", "2025"):
            v = top[guards]["by_year"].get(y)
            if v is None:
                continue
            print(f"    {y}: mean {v['mean_pct']} · r_w {v['r_w_bp']} · n {v['n']}")

    # ---- 5: coverage - all 10 g5t scores (k=4, guards=1) + parade ----
    print("\n=== COVERAGE / CEILING 2024-25 (k=4, guards=1) ===")
    rows = []
    for path in sorted(G5T_DIR.glob("*.S.npz")):
        name = path.stem
        G = load_score(path, shape)
        sti, resi, _ = make_book(p, judge_hh_v6, G, k=4, guards=True)
        epi = my_epochs(resi, p["sh_adj"])
        late = epi["late_2024_2025"]
        rows.append(dict(score=name, cls="g5t", sha=sha256_of(path)[:12],
                         n=int(sti["n"]),
                         late_n=late["n_trades"], late_rw=late["r_w_bp"],
                         late_mean=late["mean_pct"], all_mean=sti["mean_pct"],
                         all_rw=sti["r_w_bp"]))
        print(f"  {name:42s} n={sti['n']} late_n={late['n_trades']} late_rw={late['r_w_bp']}", flush=True)
    for name, path in PARADE.items():
        G = load_score(path, shape)
        sti, resi, _ = make_book(p, judge_hh_v6, G, k=4, guards=True)
        epi = my_epochs(resi, p["sh_adj"])
        cov = year_coverage(G, panel)
        rows.append(dict(score=name, cls="parade", sha=sha256_of(path)[:12],
                         n=int(sti["n"]),
                         late_n=epi["late_2024_2025"]["n_trades"],
                         late_rw=epi["late_2024_2025"]["r_w_bp"],
                         late_mean=epi["late_2024_2025"]["mean_pct"],
                         all_mean=sti["mean_pct"], all_rw=sti["r_w_bp"],
                         coverage=cov))
        print(f"  parade {name:28s} n={sti['n']} late_n="
              f"{epi['late_2024_2025']['n_trades']} cov={cov['by_year_slots_with_data']} "
              f"last_day={cov['last_finite_day']}", flush=True)

    # ceiling: max late r_w among g5t with n>=30
    g5t = [r for r in rows if r["cls"] == "g5t"]
    elig = [r for r in g5t if (r["late_n"] or 0) >= 30 and r["late_rw"] is not None]
    elig.sort(key=lambda r: -r["late_rw"])
    print("\nCeiling candidates (g5t, late_n>=30) sorted by late r_w:")
    for r in elig:
        print(f"   {r['score']:42s} late_rw {r['late_rw']} · late_n {r['late_n']} · "
              f"late_mean {r['late_mean']} · all_rw {r['all_rw']}")

    print(f"\nelapsed {time.time()-t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
