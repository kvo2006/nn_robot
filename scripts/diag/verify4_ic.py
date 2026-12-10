"""Проверка 4: IC late_eve на T1 по PIT-вселенной (32 им.), по половинам ликвидности и по годам."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT: dict[str, object] = {}
feat = pd.read_parquet(ROOT / ".tmp/verify2_feat.parquet")
panel = pd.read_parquet(ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet")
panel["day"] = pd.to_datetime(panel["day"])
days = pd.DatetimeIndex(np.sort(panel["day"].unique()))
col = pd.Index(np.sort(panel["secid"].unique()))
P = lambda c: panel.pivot_table(index="day", columns="secid", values=c).reindex(index=days, columns=col)
late = -(feat.pivot_table(index="day", columns="secid", values="late_eve").reindex(index=days, columns=col).astype(float))
op = feat.pivot_table(index="day", columns="secid", values="open_main").reindex(index=days, columns=col)
cm = feat.pivot_table(index="day", columns="secid", values="close_main").reindex(index=days, columns=col)
T1 = cm.shift(-1) / op.shift(-1) - 1.0
el = P("liquid20").fillna(0).astype(bool) & ~P("excluded").fillna(1).astype(bool)
value = P("value")
seg = panel.groupby("day")["segment"].first().reindex(days)
liq_rank = value.where(el).rolling(20, min_periods=12).median().rank(axis=1, pct=True, na_option="keep")


def ic_series(sig, tgt, mask) -> pd.Series:
    out = np.full(len(days), np.nan)
    s, t, m = sig.to_numpy(float), tgt.to_numpy(float), mask
    for i in range(len(days)):
        k = m[i] & np.isfinite(s[i]) & np.isfinite(t[i])
        if k.sum() < 15 or np.ptp(s[i][k]) == 0:
            continue
        out[i] = spearmanr(s[i][k], t[i][k]).statistic
    return pd.Series(out, index=days)


def rep(ic: pd.Series, tag: str) -> dict:
    rec = {}
    for sname in ("train", "val"):
        x = ic[(seg == sname).to_numpy()].dropna()
        rec[sname] = {"ic": round(float(x.mean()), 5), "t": round(float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))), 2),
                      "days": int(len(x))}
    rec["by_year"] = {str(k): [round(float(v.mean()), 5), int(len(v))]
                      for k, v in ic.dropna().groupby(ic.dropna().index.year)}
    OUT[tag] = rec
    print(tag, json.dumps(rec, ensure_ascii=False), flush=True)
    return rec


valid = late.notna().to_numpy() & el.to_numpy()
n_train = valid[(seg == "train").to_numpy()].sum(axis=0)
pit = col[n_train >= 400]
m_all = el.to_numpy()
m_pit = (el[pit].to_numpy())
rep(ic_series(late, T1, m_all), "ic_T1_all")
rep(ic_series(late[pit], T1[pit], m_pit), "ic_T1_pit32")

lr = liq_rank.to_numpy()
rep(ic_series(late, T1, m_all & (lr > 0.5)), "ic_T1_liq_top_half")
rep(ic_series(late, T1, m_all & (lr <= 0.5)), "ic_T1_liq_bottom_half")

# сигнал «последний принт» vs VWAP на одном таргете: доля общего
vw = -(feat.pivot_table(index="day", columns="secid", values="vwap_tail").reindex(index=days, columns=col).astype(float))
rep(ic_series(vw, T1, m_all), "ic_T1_vwap_all")
(ROOT / ".tmp/verify4_ic.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False), encoding="utf-8")
print("saved .tmp/verify4_ic.json")
