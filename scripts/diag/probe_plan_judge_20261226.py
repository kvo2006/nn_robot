"""План-20261226w (рев.2): зонд по КНИГЕ judge v4 на существующих OOF-скорах.

Пишет ``reports/probe-plan-judge-20261226.{json,md}``: якоря (n1/gbdt70/stack70/m0b70/
mix0.1/orc/rv_1m) по книге judge v4 (4sl, k_sl=2), k∈{5,8,20}, маски allow
{none, both}; быстрый экран D@k (средний signed ret24 выбранных top-k, без барьеров);
диагностика худших месяцев (доля r<-1R, win/loss, σ месяца).

df-h1 (read-only, hard-cut ≤ VAL_END, n_test=0).  CPU ~1.5 мин (книга ~1 с/прогон).
Запуск:  $env:PYTHONPATH="src;scripts"; .\\scripts\\run.ps1 scripts/diag/probe_plan_judge_20261226.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "diag"))
warnings.filterwarnings("ignore", category=RuntimeWarning)

import surge_d0_20261224 as s0  # noqa: E402
from nn_robot.signal.surge_judge_v4 import judge_hh_v4  # noqa: E402
from nn_robot.signal.hg_portfolio_metrics import VAL_END  # noqa: E402

P2_S = ROOT / "reports/surge-p2-20261225-real-b.S.npz"


def zs(M):
    return (M - np.nanmean(M)) / np.nanstd(M)


def d_sel(M, ret24, k, allow=None):
    """Быстрый экран: средний signed ret24 выбранных top-k по |s−mu| (без барьеров)."""
    acc, n_long, cnt, slots = 0.0, 0, 0, 0
    for i in range(M.shape[0]):
        if allow is not None and not allow[i]:
            continue
        row = M[i]
        idx = np.flatnonzero(np.isfinite(row) & np.isfinite(ret24[i]))
        if idx.size < 20:
            continue
        mu = float(np.mean(row[idx]))
        top = idx[np.argsort(-np.abs(row[idx] - mu), kind="stable")[:k]]
        sgn = np.sign(row[top] - mu)
        acc += float(np.mean(sgn * ret24[i, top]))
        n_long += int(np.sum(sgn > 0))
        cnt += top.size
        slots += 1
    return (round(acc / max(slots, 1) * 1e4, 1) if slots else None,
            round(n_long / max(cnt, 1), 3), slots)


def book(panel, ep, atr, Sm, k, k_sl, allow):
    r = judge_hh_v4(panel, np.array(Sm, dtype=np.float64, copy=True), entry_map=ep,
                    signed=True, k=k, liq=True, guards=True, warmup_days=60, sl=s0.SL_ATR,
                    tp_mult=4.0, H=s0.H_CANON, wall_cap=s0.WALL_CANON, atr=atr, k_sl=k_sl,
                    sl_floor=s0.SL_ATR, tp_rule="4sl", risk_sum_cap=0.05, allow=allow)
    b = s0._book(r, k)
    eq = pd.Series(np.asarray(r.eq, dtype=float), index=list(panel.hidx)).dropna()
    m = eq.resample("ME").last().pct_change().dropna() * 100.0
    m = m[m.index <= pd.Timestamp(VAL_END)]
    b = {kk: b[kk] for kk in ("n", "ev_gross_bp", "mean_pct", "p5_pct", "worst_pct",
                              "maxdd_pct", "trades_per_month", "cost_drag_pct")}
    b["sd_month_pct"] = round(float(m.std()), 2)
    b["share_months_below_m3"] = round(float((m < -3).mean()), 3)
    b["PASS"] = bool(b["mean_pct"] >= 3 and b["p5_pct"] >= -3 and b["worst_pct"] >= -3
                     and b["maxdd_pct"] >= -10)
    return b, r, m


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/probe-plan-judge-20261226"))
    ap.add_argument("--skip-books", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    panel, ep, S_n1, idx, fn, tn, fi, ti, X, Y, orc, ret24, mk, atr = s0._load()
    S = {k: v.astype(np.float64) for k, v in np.load(P2_S).items()}
    S["n1"] = np.asarray(S_n1, dtype=np.float64)
    S["orc"] = orc
    S["mix0.1"] = zs(S["n1"]) + 0.10 * zs(orc)
    rv = np.full((panel.n, panel.m), np.nan)
    rv[idx["slot_row"].to_numpy(), idx["name_col"].to_numpy()] = np.asarray(
        X[:, fi["rv_1m"]], dtype=np.float64)
    S["rv_1m"] = rv

    hidx_ts = pd.to_datetime(np.asarray(panel.hidx))
    hour = np.asarray(panel.slot_hour)
    v = pd.Series(mk).rolling(60, min_periods=30).std().to_numpy()
    q90 = float(np.nanquantile(v[hidx_ts <= s0.TRAIN_END], 0.90))     # PIT: только train
    masks = {"none": np.ones(panel.n, bool),
             "h>=11": hour >= 11, "vol<=q90": v <= q90,
             "both": (hour >= 11) & (v <= q90)}
    masks = {k_: np.where(np.isfinite(v), m, True) for k_, m in masks.items()}

    R: dict = {"generated_by": "scripts/diag/probe_plan_judge_20261226.py",
               "judge": "surge_judge_v4 (4sl, k_sl=2, signed, liq, guards, risk_sum_cap=0.05)",
               "dataset": "df-h1-20261220", "n_test_read": 0,
               "val_end": str(VAL_END), "vol_q90_train": round(q90, 6)}
    R["screen_D"] = {}
    for name in ("n1", "gbdt70", "stack70", "m0b70", "mix0.1", "orc", "rv_1m"):
        for k in (5, 8, 20):
            for tag in ("none", "both"):
                D, ls, ns = d_sel(S[name], ret24, k, masks[tag] if tag != "none" else None)
                R["screen_D"][f"{name}__k{k}__{tag}"] = {"D_bp": D, "long_share": ls,
                                                         "n_slots": ns}
        print("D", name, json.dumps({k_: v_ for k_, v_ in R["screen_D"].items()
                                     if k_.startswith(name + "__k8")}, ensure_ascii=False))
    if not a.skip_books:
        R["books"] = {}
        for name in ("n1", "gbdt70", "stack70", "m0b70", "mix0.1", "orc", "rv_1m"):
            for k in (5, 8, 20):
                for tag in ("none", "both"):
                    b, _, _ = book(panel, ep, atr, S[name], k, 2.0,
                                   masks[tag] if tag != "none" else None)
                    R["books"][f"{name}__k{k}__{tag}"] = b
                    print(f"{name:8s} k={k:2d} {tag:4s} mean={b['mean_pct']:+6.3f} "
                          f"p5={b['p5_pct']:+6.2f} worst={b['worst_pct']:+6.2f} "
                          f"dd={b['maxdd_pct']:+7.2f} sd={b['sd_month_pct']:.2f} "
                          f"EVg={b['ev_gross_bp']:6.1f} PASS={b['PASS']} [{time.time()-t0:.0f}s]")
        R["masks_gbdt70"] = {}
        for tag in ("h>=11", "vol<=q90"):
            for k in (5, 8):
                b, _, _ = book(panel, ep, atr, S["gbdt70"], k, 2.0, masks[tag])
                R["masks_gbdt70"][f"k{k}__{tag}"] = b
                print(f"mask gbdt70 k={k} {tag:10s} mean={b['mean_pct']:+6.3f} "
                      f"p5={b['p5_pct']:+6.2f} worst={b['worst_pct']:+6.2f} "
                      f"dd={b['maxdd_pct']:+7.2f}")
        b, r, m = book(panel, ep, atr, S["gbdt70"], 8, 2.0, masks["both"])
        df = pd.DataFrame(r.trade_geo)
        df["month"] = hidx_ts[df["s0"].to_numpy()].to_period("M")
        wm = {}
        for kk in m.sort_values().head(3).index:
            mm = df[df["month"] == kk.to_period("M")]
            rr = mm["r"].to_numpy()
            wm[str(kk)[:7]] = {"eq_pct": round(float(m[kk]), 2), "n": int(len(rr)),
                               "mean_r": round(float(rr.mean()), 4) if len(rr) else None,
                               "n_r_lt_m1R": int((rr < -1.0).sum()) if len(rr) else 0,
                               "min_r": round(float(rr.min()), 3) if len(rr) else None,
                               "n_win": int((rr > 0).sum()), "n_loss": int((rr < 0).sum())}
        R["worst_months_gbdt70_k8_both"] = wm
        R["trade_share_r_lt_m1R"] = round(float((df["r"] < -1.0).mean()), 4)
        R["exit_mix_gbdt70_k8_both"] = df["why"].value_counts().to_dict()
        print("worst months:", json.dumps(wm, ensure_ascii=False))

    R["elapsed_s"] = round(time.time() - t0, 1)
    payload = hashlib.sha256(json.dumps(R, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    R["payload_sha256"] = payload
    out = Path(a.out)
    out.with_suffix(".json").write_text(json.dumps(R, indent=2, ensure_ascii=False, default=str),
                                       encoding="utf-8")
    lines = ["# probe-plan-judge-20261226 — книга judge v4 на существующих OOF (рев.2 плана)", "",
             f"- payload_sha256: `{payload}` · elapsed_s: {R['elapsed_s']} · n_test_read: 0", ""]
    for sec in ("screen_D", "books", "masks_gbdt70", "worst_months_gbdt70_k8_both"):
        if sec in R:
            lines += [f"## {sec}", "", "```json",
                      json.dumps(R[sec], indent=1, ensure_ascii=False, default=str), "```", ""]
    lines += ["## trade_share_r_lt_m1R", "", f"`{R.get('trade_share_r_lt_m1R')}`", "",
              "## exit_mix_gbdt70_k8_both", "",
              f"`{json.dumps(R.get('exit_mix_gbdt70_k8_both'), ensure_ascii=False)}`", ""]
    out.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print("payload_sha256:", payload)
    print("wrote", out.with_suffix(".json"), out.with_suffix(".md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

