"""Абеляция фич слот-тайминга: что именно даёт edge (conv/sd_g vs режим/час)."""
from __future__ import annotations

import importlib.util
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

spec = importlib.util.spec_from_file_location("judge_v5_policy", ROOT / ".tmp/_judge_v5_policy.py")
js = importlib.util.module_from_spec(spec)
sys.modules["judge_v5_policy"] = js
spec.loader.exec_module(js)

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
names = ["conv", "sd_g", "v", "nn", "hour", "mk", "h11"]
tr = (hidx <= s0.TRAIN_END) & np.isfinite(ev1)
feat = np.where(np.isfinite(feat), feat, np.nanmedian(feat[tr], axis=0)[None, :])
Zs = (feat - feat[tr].mean(0)) / (feat[tr].std(0) + 1e-12)
y = (ev1 > 0).astype(float)


def fit_logit(A, b, lam=1.0, iters=600, lr=0.2):
    A1 = np.c_[np.ones(len(A)), A]
    w = np.zeros(A1.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-A1 @ w))
        w -= lr * (A1.T @ (p - b) / len(b) + lam * np.r_[0.0, w[1:]] / len(b))
    return w


def prof(k, d=0.65):
    ww = np.array([d ** i for i in range(k)])
    return list(ww / ww.sum())


def run(k, allow, floor=-0.02, dec=0.65):
    js.W_RANK = prof(k, dec)
    js.FLOOR_MTD = floor
    r = js.judge_hh_v4(panel, np.array(g, dtype=np.float64, copy=True), entry_map=ep,
                       signed=True, k=k, liq=True, guards=True, warmup_days=60, sl=s0.SL_ATR,
                       tp_mult=4.0, H=s0.H_CANON, wall_cap=s0.WALL_CANON, atr=atr, k_sl=2.0,
                       sl_floor=s0.SL_ATR, tp_rule="4sl", risk_sum_cap=0.05, allow=allow)
    b = s0._book(r, k)
    return {"mean": b["mean_pct"], "p5": b["p5_pct"], "worst": b["worst_pct"],
            "dd": b["maxdd_pct"], "cost": b["cost_drag_pct"], "n": b["n"]}


sets = {"all7": names, "score_only(conv,sd_g)": ["conv", "sd_g"],
        "regime_only(v,nn,hour,mk,h11)": ["v", "nn", "hour", "mk", "h11"],
        "conv_only": ["conv"], "sd_g_only": ["sd_g"]}
for tag, cols in sets.items():
    jj = [names.index(c) for c in cols]
    A = Zs[:, jj]
    w = fit_logit(A[tr], y[tr])
    ph = 1 / (1 + np.exp(-(np.c_[np.ones(n), A] @ w)))
    thr = float(np.nanquantile(ph[tr], 0.88))
    allow = M_BOTH & (ph >= thr)
    o = run(4, allow)
    ev_allowed = float(np.nanmean(ev1[allow & np.isfinite(ev1)]) * 1e4)
    print(f"{tag:32s} allowed={int(allow.sum()):5d} ev_allowed={ev_allowed:6.1f} bp | "
          f"mean={o['mean']:+6.3f} p5={o['p5']:+6.2f} worst={o['worst']:+6.2f} dd={o['dd']:+7.2f} "
          f"cost={o['cost']:.3f} n={o['n']:4d}")
