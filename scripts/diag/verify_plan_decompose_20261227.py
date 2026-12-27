"""Перепроверка PASS от декомпозиции: cost drag по разным определениям, by-year, CI, placebo, контроль."""
from __future__ import annotations

import importlib.util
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
thr = float(np.nanquantile(p_hat[tr], 0.88))
print("порог q0.88:", round(thr, 4), "| доля разрешённых слотов OOF:",
      round(float(np.mean((p_hat >= thr) & (hidx <= pd.Timestamp('2025-04-23')))), 3))
print("проверка PIT: фичи не зависят от будущего (conv/sd_g/v/hour/mk/n) — доли корреляций с ev1:")
for jf, nf in enumerate(["conv", "sd_g", "v", "nn", "hour", "mk", "h11"]):
    print(f"   corr({nf}, ev1) train={np.corrcoef(Z[tr, jf], ev1[tr])[0,1]:+.3f}")


def prof(k, d=0.65):
    ww = np.array([d ** i for i in range(k)])
    return list(ww / ww.sum())


def run(k, allow, floor=-0.02, dec=0.65):
    js.W_RANK = prof(k, dec) if dec else None
    js.FLOOR_MTD = floor
    r = js.judge_hh_v4(panel, np.array(g, dtype=np.float64, copy=True), entry_map=ep,
                       signed=True, k=k, liq=True, guards=True, warmup_days=60, sl=s0.SL_ATR,
                       tp_mult=4.0, H=s0.H_CANON, wall_cap=s0.WALL_CANON, atr=atr, k_sl=2.0,
                       sl_floor=s0.SL_ATR, tp_rule="4sl", risk_sum_cap=0.05, allow=allow)
    b = s0._book(r, k)
    eq = pd.Series(np.asarray(r.eq, dtype=float), index=list(panel.hidx)).dropna()
    mo = eq.resample("ME").last().pct_change().dropna() * 100
    months = int(len(mo))
    costs = float(r.costs)
    avg_eq = float(eq.mean())
    wsum = float(sum(t[3] for t in r.trades))
    return r, b, mo, {"n": b["n"], "tpm": b["trades_per_month"], "evg": b["ev_gross_bp"],
                      "mean": b["mean_pct"], "p5": b["p5_pct"], "worst": b["worst_pct"],
                      "dd": b["maxdd_pct"], "sd": round(float(mo.std()), 2),
                      "cost_judge": b["cost_drag_pct"],
                      "cost_pooled_pct": round(costs / months * 100, 3),
                      "cost_avg_eq_pct": round(costs / months / avg_eq * 100, 3),
                      "cost_notional_pct": round(wsum * 0.00145 / months * 100, 3),
                      "months": months, "avg_eq": round(avg_eq, 2)}


allow = M_BOTH & (p_hat >= thr)
r, b, mo, info = run(4, allow)
print("\n=== PASS-конфиг k=4 q0.88 dec 0.65 пол -2 % ===")
print(json.dumps(info, ensure_ascii=False))
by_year = mo.groupby(mo.index.year).agg(["mean", "min"]).round(2)
print("by-year:\n", by_year.to_string())
print("худшие 5 месяцев:", {str(k)[:7]: round(float(x), 2) for k, x in mo.sort_values().head(5).items()})
print("доля месяцев < -3%:", round(float((mo < -3).mean()), 3))

# CI LB (month-block bootstrap)
rng = np.random.default_rng(20261225)
arr = mo.to_numpy()
bs = np.array([arr[rng.integers(0, len(arr), len(arr))].mean() for _ in range(2000)])
print("CI LB(mean, 95%%, B=2000): %.3f | mean=%.3f" % (np.percentile(bs, 2.5), arr.mean()))

# placebo: перемешиваем p_hat между слотами (тайминг разрушен), тот же объём разрешённых слотов
rng2 = np.random.default_rng(20261227)
pl = []
valid = np.flatnonzero(M_BOTH & np.isfinite(p_hat))
k_allow = int((allow).sum())
for it in range(30):
    pick = rng2.choice(valid, size=min(k_allow, valid.size), replace=False)
    a = np.zeros(n, bool)
    a[pick] = True
    _, bb, _, _ = run(4, a)
    pl.append(bb["mean_pct"])
pl = np.array(pl)
print("placebo (30 перестановок p_hat по слотам): mean=%.3f | max=%.3f | p=P(placebo>=fact)=%.3f"
      % (pl.mean(), pl.max(), float(np.mean(pl >= info["mean"]))))

# контроль: та же политика без тайминга (allow только маски)
r0, b0, mo0, info0 = run(4, M_BOTH)
print("\n=== контроль: k=4 dec 0.65 пол -2 %% без тайминга ===")
print(json.dumps(info0, ensure_ascii=False))
r5, b5, mo5, info5 = run(5, M_BOTH)
print("контроль k=5 без тайминга:", json.dumps(info5, ensure_ascii=False))
