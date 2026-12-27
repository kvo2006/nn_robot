"""Декомпозиция задачи (ADR-0058): слот-тайминг как отдельная простая модель.

Пишет ``reports/probe-plan-decompose-20261227.{json,md}``: логит на 7 слот-фичах
(conv, sd_g, market vol, n_names, hour, mkt_ret, h>=11) -> P(пик №1 прибылен),
обучение только на train (≤ TRAIN_END); val-таблица EV по децилям p; книга
judge v5 (сайзинг dec=0.65, пол −2 %, маски h≥11 & vol≤q90) с allow по порогу p:
k ∈ {4,5}, q ∈ {0.88..0.95}. df-h1, ≤ VAL_END, n_test=0. CPU ~40 с.

Запуск: $env:PYTHONPATH="src;scripts"; .\\scripts\\run.ps1 scripts/diag/probe_plan_decompose_20261227.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts", ROOT / "scripts" / "diag"):
    sys.path.insert(0, str(p))
import surge_d0_20261224 as s0  # noqa: E402

TMP_J = ROOT / ".tmp/_judge_v5_policy.py"
assert TMP_J.exists(), "сначала: scripts/diag/probe_plan_policy_20261226.py (создаёт патч judge v5)"
spec = importlib.util.spec_from_file_location("judge_v5_policy", TMP_J)
js = importlib.util.module_from_spec(spec)
sys.modules["judge_v5_policy"] = js
spec.loader.exec_module(js)


def fit_logit(A, b, lam=1.0, iters=600, lr=0.2):
    A1 = np.c_[np.ones(len(A)), A]
    w = np.zeros(A1.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-A1 @ w))
        w -= lr * (A1.T @ (p - b) / len(b) + lam * np.r_[0.0, w[1:]] / len(b))
    return w


def main() -> int:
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
    va = (~tr) & np.isfinite(ev1)
    feat = np.where(np.isfinite(feat), feat, np.nanmedian(feat[tr], axis=0)[None, :])
    Z = (feat - feat[tr].mean(0)) / (feat[tr].std(0) + 1e-12)
    w = fit_logit(Z[tr], (ev1[tr] > 0).astype(float))
    p_hat = 1 / (1 + np.exp(-(np.c_[np.ones(n), Z] @ w)))
    R: dict = {"generated_by": "scripts/diag/probe_plan_decompose_20261227.py",
               "dataset": "df-h1-20261220", "n_test_read": 0,
               "base_ev_rank1_bp": {"train": round(float(ev1[tr].mean() * 1e4), 1),
                                    "val": round(float(ev1[va].mean() * 1e4), 1)}}
    dcs = pd.qcut(pd.Series(p_hat[va]), 10, labels=False)
    R["val_ev_rank1_by_p_decile_bp"] = [
        round(float(x), 1) for x in
        pd.DataFrame({"d": dcs.to_numpy(), "ev": ev1[va] * 1e4}).groupby("d")["ev"].mean().to_numpy()]
    D0, D1 = hidx.min(), pd.Timestamp(s0.TRAIN_END)
    V0, V1 = pd.Timestamp(s0.FIRST_VAL_DAY), pd.Timestamp("2025-04-23")

    def prof(k, d=0.65):
        ww = np.array([d ** i for i in range(k)])
        return list(ww / ww.sum())

    def run(k, q):
        thr = float(np.nanquantile(p_hat[tr], q))
        allow = M_BOTH & (p_hat >= thr)
        js.W_RANK = prof(k)
        js.FLOOR_MTD = -0.02
        r = js.judge_hh_v4(panel, np.array(g, dtype=np.float64, copy=True), entry_map=ep,
                           signed=True, k=k, liq=True, guards=True, warmup_days=60, sl=s0.SL_ATR,
                           tp_mult=4.0, H=s0.H_CANON, wall_cap=s0.WALL_CANON, atr=atr, k_sl=2.0,
                           sl_floor=s0.SL_ATR, tp_rule="4sl", risk_sum_cap=0.05, allow=allow)
        b = s0._book(r, k)
        eq = np.asarray(r.eq, dtype=float)
        trm = s0._month_metrics_in(eq, list(panel.hidx), D0, D1)
        vam = s0._month_metrics_in(eq, list(panel.hidx), V0, V1)
        o = {"mean": b["mean_pct"], "p5": b["p5_pct"], "worst": b["worst_pct"],
             "dd": b["maxdd_pct"], "n": b["n"], "tpm": b["trades_per_month"],
             "evg": b["ev_gross_bp"], "cost": b["cost_drag_pct"],
             "tr_mean": trm["mean_pct"], "tr_worst": trm["worst_pct"],
             "va_mean": vam["mean_pct"], "va_worst": vam["worst_pct"]}
        o["PASS"] = bool(o["mean"] >= 3 and o["p5"] >= -3 and o["worst"] >= -3 and o["dd"] >= -10
                         and o["cost"] <= 0.30 and o["n"] >= 100)
        return o

    R["policy"] = {}
    for k in (4, 5):
        for q in (0.88, 0.90, 0.92, 0.95):
            o = run(k, q)
            R["policy"][f"k{k}_q{q}"] = o
            print(f"k={k} q={q:.2f} mean={o['mean']:+6.3f} p5={o['p5']:+6.2f} worst={o['worst']:+6.2f} "
                  f"dd={o['dd']:+7.2f} cost={o['cost']:.3f} EVg={o['evg']:6.1f} n={o['n']:4d} "
                  f"PASS={o['PASS']} | va {o['va_mean']:+.2f}/{o['va_worst']:+.2f}")
    payload = hashlib.sha256(json.dumps(R, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    R["payload_sha256"] = payload
    out = ROOT / "reports/probe-plan-decompose-20261227"
    out.with_suffix(".json").write_text(json.dumps(R, indent=2, ensure_ascii=False, default=str),
                                       encoding="utf-8")
    out.with_suffix(".md").write_text(
        "# probe-plan-decompose-20261227 — декомпозиция: слот-тайминг (ADR-0058)\n\n"
        f"- payload_sha256: `{payload}` · n_test_read: 0\n\n```json\n"
        + json.dumps(R, indent=1, ensure_ascii=False, default=str) + "\n```\n", encoding="utf-8")
    print("payload_sha256:", payload)
    print("wrote", out.with_suffix(".json"), out.with_suffix(".md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

