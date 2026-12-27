"""Проверка PASS-точки k=3 q=0.85: by-year, train/val, placebo (30 перестановок p_hat)."""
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
thr = float(np.nanquantile(p_hat[tr], 0.85))


def prof(k, d=0.65):
    ww = np.array([d ** i for i in range(k)])
    return list(ww / ww.sum())


def run(k, allow):
    r = judge_hh_v5(panel, np.array(g, dtype=np.float64, copy=True), entry_map=ep, signed=True,
                    k=k, liq=True, guards=True, warmup_days=60, sl=s0.SL_ATR, tp_mult=4.0,
                    H=s0.H_CANON, wall_cap=s0.WALL_CANON, atr=atr, k_sl=2.0, sl_floor=s0.SL_ATR,
                    tp_rule="4sl", risk_sum_cap=0.05, allow=allow, sizing_dec=0.65, floor_mtd=-0.02)
    b = s0._book(r, k)
    eq = np.asarray(r.eq, dtype=float)
    return b, eq


allow = M_BOTH & (p_hat >= thr)
b, eq = run(3, allow)
print("k=3 q0.85:", {x: b[x] for x in ("mean_pct", "p5_pct", "worst_pct", "maxdd_pct",
                                      "cost_drag_pct", "n", "ev_gross_bp")})
D0, D1 = hidx.min(), pd.Timestamp(s0.TRAIN_END)
V0, V1 = pd.Timestamp(s0.FIRST_VAL_DAY), pd.Timestamp("2025-04-23")
print("train:", s0._month_metrics_in(eq, list(panel.hidx), D0, D1))
print("val:  ", s0._month_metrics_in(eq, list(panel.hidx), V0, V1))
mo = pd.Series(eq, index=list(panel.hidx)).dropna().resample("ME").last().pct_change().dropna() * 100
mo = mo[mo.index <= V1]
print("by-year:", mo.groupby(mo.index.year).agg(["mean", "min"]).round(2).to_dict())
print("worst 5:", {str(k)[:7]: round(float(x), 2) for k, x in mo.sort_values().head(5).items()},
      "| доля < -3%:", round(float((mo < -3).mean()), 3))
rng = np.random.default_rng(20261227)
pl = []
for _ in range(30):
    p2 = rng.permutation(p_hat)
    a2 = M_BOTH & (p2 >= thr)
    b2, _ = run(3, a2)
    pl.append(b2["mean_pct"])
pl = np.array(pl)
print("placebo(30): mean=%.3f max=%.3f p=%.3f" % (pl.mean(), pl.max(), float(np.mean(pl >= b["mean_pct"]))))
