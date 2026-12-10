"""Проверка 2b: независимый пересчёт (scipy напрямую, свои маски, свои веса).
Таргеты T1(main)/T2(eve)/T3(oo) целиком из 1m; late_eve + lag-placebo + PIT-вселенная + бутстрэп."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, norm

ROOT = Path(__file__).resolve().parents[1]
OUT: dict[str, object] = {}

feat = pd.read_parquet(ROOT / ".tmp/verify2_feat.parquet")
panel = pd.read_parquet(ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet")
panel["day"] = pd.to_datetime(panel["day"])
days = np.sort(panel["day"].unique())
secids = np.sort(panel["secid"].unique())
col = pd.Index(secids)


def wide(colname: str) -> pd.DataFrame:
    w = feat.pivot_table(index="day", columns="secid", values=colname)
    return w.reindex(index=pd.DatetimeIndex(days), columns=col).astype(float)


late = wide("late_eve")
vwap = wide("vwap_tail")
op, cm, ce = wide("open_main"), wide("close_main"), wide("close_eve")

el = (panel.pivot_table(index="day", columns="secid", values="liquid20").reindex(index=days, columns=col)
      .fillna(0).astype(bool)
      & ~panel.pivot_table(index="day", columns="secid", values="excluded").reindex(index=days, columns=col)
      .fillna(1).astype(bool))
seg = panel.groupby("day")["segment"].first().reindex(pd.DatetimeIndex(days))
active = (el.sum(axis=1) >= 40)

T = {
    "T1_main": cm.shift(-1) / op.shift(-1) - 1.0,
    "T2_eve": ce.shift(-1) / op.shift(-1) - 1.0,
    "T3_oo": op.shift(-2) / op.shift(-1) - 1.0,
}


def daily_ic(sig: pd.DataFrame, tgt: pd.DataFrame, min_names: int = 20) -> pd.Series:
    out = np.full(len(days), np.nan)
    s, t = sig.to_numpy(float), tgt.to_numpy(float)
    m = el.reindex(columns=sig.columns).to_numpy()
    for i in range(len(days)):
        k = m[i] & np.isfinite(s[i]) & np.isfinite(t[i])
        if k.sum() < min_names:
            continue
        a, b = s[i][k], t[i][k]
        if np.ptp(a) == 0 or np.ptp(b) == 0:
            continue
        out[i] = spearmanr(a, b).statistic
    return pd.Series(out, index=pd.DatetimeIndex(days))


def stats(ic: pd.Series, tag: str) -> dict:
    rec = {}
    for s in ("train", "val"):
        x = ic[(seg == s).to_numpy()].dropna()
        rec[s] = {"ic": round(float(x.mean()), 5), "days": int(len(x)),
                  "t": round(float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))), 2) if len(x) > 2 else None}
    rec["by_year"] = {str(k): round(float(v), 5) for k, v in ic.groupby(ic.index.year).mean().items() if v == v}
    OUT[tag] = rec
    print(tag, json.dumps(rec, ensure_ascii=False), flush=True)
    return rec


for tname, tgt in T.items():
    stats(daily_ic(-late, tgt), f"ic_late_eve_{tname}")
    stats(daily_ic(-vwap, tgt), f"ic_vwap_{tname}")

# --- lag-placebo: сигнал вчерашнего дня должен давать ~0 ----------------------
for tname in ("T1_main", "T2_eve"):
    stats(daily_ic(-late.shift(1), T[tname]), f"placebo_lag1_{tname}")

# --- PIT-вселенная: имена отобраны ТОЛЬКО по train-периоду -------------------
train_mask = (seg == "train").to_numpy()
valid = late.notna().to_numpy() & el.to_numpy()
n_train_days = valid[train_mask].sum(axis=0)
pit_names = col[n_train_days >= 400]
print("PIT names:", len(pit_names), "of", late.shape[1], flush=True)
keep = col.isin(pit_names)
OUT["pit_universe"] = {"n_names": int(len(pit_names))}
stats(daily_ic(-late.loc[:, keep], T["T1_main"].loc[:, keep]), "ic_pit_universe_T1")

# --- Bonferroni-порог для N триалов -----------------------------------------
N = 24
OUT["bonferroni"] = {"N_trials": N, "alpha": 0.05,
                     "t_threshold": round(float(norm.ppf(1 - 0.05 / (2 * N))), 2)}
print("bonferroni", OUT["bonferroni"], flush=True)

(ROOT / ".tmp/verify2_ic.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False), encoding="utf-8")
print("saved .tmp/verify2_ic.json")
