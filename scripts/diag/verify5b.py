"""Р§Р°СЃС‚СЊ 2: С‚РѕСЂРіРѕРІР»СЏ РЅР° РџР РђР’РР›Р¬РќРћР™ СЌРєСЃ-РґР°С‚Рµ (last_buy+1). РџР°РЅРµР»СЊ (РІСЃРµ СЃРѕР±С‹С‚РёСЏ) + 1m (РїРѕРґРјРЅРѕР¶РµСЃС‚РІРѕ).
CI, Wilson, placebo РіСЂР°РґРёРµРЅС‚Р°, train/val."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT: dict[str, object] = {}
clean = pd.read_parquet(ROOT / ".tmp/verify_events.parquet").rename(columns={"yield": "dyield"})   # 1m-РїРѕРґРјРЅРѕР¶РµСЃС‚РІРѕ (205)
panel = pd.read_parquet(ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet")
panel["day"] = pd.to_datetime(panel["day"])
panel = panel.sort_values(["secid", "day"]).reset_index(drop=True)
PC = panel.set_index(["secid", "day"]).sort_index()


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return round((c - h) / d, 3), round((c + h) / d, 3)


def summarize(df, rcol, tag):
    rng = np.random.default_rng(20261210)
    rec, allrec = {}, {}
    for q, g in df.groupby("q"):
        hit = int((g["ret"] < 0).sum())
        boot = [float(rng.choice(g[rcol].to_numpy(), size=len(g), replace=True).mean()) for _ in range(2000)]
        rec[int(q)] = {"n": int(len(g)), "yield_pct": round(float(g["dyield"].mean()) * 100, 2),
                       "R": round(float(g[rcol].mean()), 3),
                       "R_ci95": [round(float(np.quantile(boot, .025)), 3), round(float(np.quantile(boot, .975)), 3)],
                       "hit": round(hit / len(g), 3), "hit_wilson95": list(wilson(hit, len(g))),
                       "R_train": round(float(g.loc[g["seg"] == "train", rcol].mean()), 3),
                       "R_val": round(float(g.loc[g["seg"] == "val", rcol].mean()), 3),
                       "hit_train": round(float((g.loc[g["seg"] == "train", "ret"] < 0).mean()), 3),
                       "hit_val": round(float((g.loc[g["seg"] == "val", "ret"] < 0).mean()), 3)}
        print(tag, q, json.dumps(rec[int(q)], ensure_ascii=False), flush=True)
    allrec = {"n": int(len(df)), "R": round(float(df[rcol].mean()), 3),
              "hit": round(float((df["ret"] < 0).mean()), 3),
              "R_train": round(float(df.loc[df["seg"] == "train", rcol].mean()), 3),
              "R_val": round(float(df.loc[df["seg"] == "val", rcol].mean()), 3),
              "hit_train": round(float((df.loc[df["seg"] == "train", "ret"] < 0).mean()), 3),
              "hit_val": round(float((df.loc[df["seg"] == "val", "ret"] < 0).mean()), 3)}
    top = rec[int(df["q"].max())]["R"]
    maxes = []
    for _ in range(500):
        d2 = df.copy()
        d2["q"] = pd.qcut(rng.permutation(d2["dyield"].to_numpy()), 5, labels=False, duplicates="drop")
        maxes.append(float(d2.groupby("q")[rcol].mean().max()))
    allrec["spearman_yield_R"] = round(float(spearmanr(df["dyield"].rank(), df[rcol]).statistic), 4)
    allrec["placebo_top_quintile"] = {"real": top, "mean": round(float(np.mean(maxes)), 3),
                                     "q95": round(float(np.quantile(maxes, .95)), 3),
                                     "p_real_ge": round(float((np.array(maxes) >= top).mean()), 4)}
    OUT[tag] = {"all": allrec, "quintiles": rec}
    print(tag, "ALL", json.dumps(allrec, ensure_ascii=False), flush=True)


summarize(clean, "R", "1m_exdate")

# --- РїР°РЅРµР»СЊРЅС‹Р№ РІР°СЂРёР°РЅС‚: РІСЃРµ СЃРѕР±С‹С‚РёСЏ train/val РЅР° РїСЂР°РІРёР»СЊРЅРѕР№ СЌРєСЃ-РґР°С‚Рµ -------
all_ev = pd.read_parquet(ROOT / ".tmp/verify_events.parquet").rename(columns={"yield": "dyield"})  # СѓР¶Рµ train/val, РЅРѕ С‚РѕР»СЊРєРѕ 1m-РїРѕРґРјРЅРѕР¶РµСЃС‚РІРѕ
# РїРµСЂРµСЃРѕР±СЂР°С‚СЊ РїРѕР»РЅС‹Р№ РЅР°Р±РѕСЂ: Р±РµСЂС‘Рј d_ex/d_lb РёР· part1 (РїРµСЂРµСЃС‡С‘С‚ РїРѕ РїР°РЅРµР»Рё)
out = []
for r in all_ev.itertuples(index=False):
    try:
        o = float(PC.loc[(r.secid, r.d_ex), "open"])
        c = float(PC.loc[(r.secid, r.d_ex), "close"])
    except KeyError:
        continue
    if not (o > 0 and np.isfinite(r.sigma)):
        continue
    out.append({"secid": r.secid, "d_ex": r.d_ex, "dyield": r.dyield, "sigma": r.sigma, "seg": r.seg,
                "ret": c / o - 1.0})
pn = pd.DataFrame(out)
pn["R"] = -pn["ret"] / pn["sigma"]
pn["q"] = pd.qcut(pn["dyield"], 5, labels=False, duplicates="drop")
print("panel subset events:", len(pn), flush=True)
summarize(pn, "R", "panel_exdate")

(ROOT / ".tmp/verify_events2.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False), encoding="utf-8")
print("saved .tmp/verify_events2.json")



