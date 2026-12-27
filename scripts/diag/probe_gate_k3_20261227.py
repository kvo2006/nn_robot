"""7-фичный гейт уверенности при k=3/4 (меньше оборот -> запас по cost). Континуальная книга."""
from __future__ import annotations

import json
import pathlib
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / "scripts/diag"):
    sys.path.insert(0, str(p))
import surge_d0_20261224 as s0  # noqa: E402
from nn_robot.signal.surge_judge_v5 import judge_hh_v5  # noqa: E402

panel, ep, S_n1, idx_p, fn_p, tn_p, fi_p, ti_p, X_p, Y_p, orc, ret24m, mk, atr = s0._load()
g = {k: v.astype(np.float64) for k, v in np.load(
    ROOT / "reports/surge-p2-20261225-real-b.S.npz").items()}["gbdt70"]
hidx = pd.to_datetime(np.asarray(panel.hidx))
hour = np.asarray(panel.slot_hour)
v = pd.Series(mk).rolling(60, min_periods=30).std().to_numpy()
q90v = float(np.nanquantile(v[hidx <= s0.TRAIN_END], 0.90))
M_BOTH = np.where(np.isfinite(v), (hour >= 11) & (v <= q90v), True)
n, m = g.shape
feat = np.full((n, 7), np.nan)
ev1 = np.full(n, np.nan)
for i in range(n):
    row = g[i]
    ok = np.isfinite(row) & np.isfinite(ret24m[i])
    if ok.sum() < 20:
        continue
    idx = np.flatnonzero(ok)
    mu = float(np.mean(row[idx]))
    dev = np.abs(row[idx] - mu)
    j = idx[int(np.argmax(dev))]
    ev1[i] = np.sign(row[j] - mu) * ret24m[i, j]
    feat[i] = [dev.max() / (np.std(row[idx]) + 1e-12), np.std(row[idx]),
               v[i] if np.isfinite(v[i]) else np.nan, idx.size, hour[i],
               float(mk[i]) if np.isfinite(mk[i]) else 0.0, float(hour[i] >= 11)]
tr = (hidx <= s0.TRAIN_END) & np.isfinite(ev1)
feat = np.where(np.isfinite(feat), feat, np.nanmedian(feat[tr], axis=0)[None, :])
Z = (feat - feat[tr].mean(0)) / (feat[tr].std(0) + 1e-12)
y = (ev1 > 0).astype(float)


def fit_logit(A, b, lam=1.0, iters=600, lr=0.2):
    A1 = np.c_[np.ones(len(A)), A]
    w = np.zeros(A1.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-A1 @ w))
        w -= lr * (A1.T @ (p - b) / len(b) + lam * np.r_[0.0, w[1:]] / len(b))
    return w


w = fit_logit(Z[tr], y[tr])
p_hat = 1 / (1 + np.exp(-(np.c_[np.ones(n), Z] @ w)))


def prof(k, d=0.65):
    ww = np.array([d ** i for i in range(k)])
    return list(ww / ww.sum())


def run(k, q, dec=0.65, floor=-0.02):
    thr = float(np.nanquantile(p_hat[tr], q))
    allow = M_BOTH & (p_hat >= thr)
    r = judge_hh_v5(panel, np.array(g, dtype=np.float64, copy=True), entry_map=ep, signed=True,
                    k=k, liq=True, guards=True, warmup_days=60, sl=s0.SL_ATR, tp_mult=4.0,
                    H=s0.H_CANON, wall_cap=s0.WALL_CANON, atr=atr, k_sl=2.0, sl_floor=s0.SL_ATR,
                    tp_rule="4sl", risk_sum_cap=0.05, allow=allow, sizing_dec=dec, floor_mtd=floor)
    b = s0._book(r, k)
    eq = np.asarray(r.eq, dtype=float)
    mo = pd.Series(eq, index=list(panel.hidx)).dropna().resample("ME").last().pct_change().dropna() * 100
    mo = mo[mo.index <= pd.Timestamp("2025-04-23")]
    rng = np.random.default_rng(20261225)
    arr = mo.to_numpy()
    lbs = np.array([arr[rng.integers(0, len(arr), len(arr))].mean() for _ in range(1000)])
    o = {"mean": b["mean_pct"], "p5": b["p5_pct"], "worst": b["worst_pct"], "dd": b["maxdd_pct"],
         "cost": b["cost_drag_pct"], "n": b["n"], "tpm": b["trades_per_month"],
         "evg": b["ev_gross_bp"], "lb": round(float(np.percentile(lbs, 2.5)), 2),
         "yr": mo.groupby(mo.index.year).mean().round(2).to_dict()}
    o["PASS"] = bool(o["mean"] >= 3 and o["p5"] >= -3 and o["worst"] >= -3 and o["dd"] >= -10
                     and o["cost"] <= 0.30 and o["n"] >= 100)
    o["PASS_margin"] = bool(o["mean"] >= 3 and o["p5"] >= -3 and o["worst"] >= -2.5 and o["dd"] >= -10
                            and o["cost"] <= 0.27 and o["n"] >= 100)
    return o


out = {}
for k in (3, 4, 5):
    for q in (0.85, 0.88, 0.90):
        o = run(k, q)
        out[f"k{k}_q{q}"] = o
        print(f"k={k} q={q:.2f} mean={o['mean']:+6.3f} p5={o['p5']:+6.2f} worst={o['worst']:+6.2f} "
              f"dd={o['dd']:+7.2f} cost={o['cost']:.3f} EVg={o['evg']:6.1f} tpm={o['tpm']:5.1f} "
              f"n={o['n']:4d} lb={o['lb']:+5.2f} PASS={o['PASS']} MARGIN={o['PASS_margin']}")
(ROOT / ".tmp/gate_k3.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
