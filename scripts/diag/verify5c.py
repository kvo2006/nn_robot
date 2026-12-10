"""Полная перепроверка событий (все события, панель, ПРАВИЛЬНАЯ экс-дата = last_buy+1), train/val only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT: dict[str, object] = {}
div = pd.read_parquet(ROOT / "data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet")
panel = pd.read_parquet(ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet")
panel["day"] = pd.to_datetime(panel["day"])
panel = panel.sort_values(["secid", "day"]).reset_index(drop=True)
PC = panel.set_index(["secid", "day"]).sort_index()
cal = {s: g["day"].to_numpy() for s, g in panel.groupby("secid", sort=False)}
seg = panel.groupby("day")["segment"].first()
seg.index = pd.to_datetime(seg.index)
sd20 = (panel.pivot_table(index="day", columns="secid", values="close")
        .pct_change(fill_method=None).clip(-0.25, 0.25).rolling(20, min_periods=15).std().shift(1))
for c in ("last_buy_date", "record_date"):
    div[c] = pd.to_datetime(div[c], errors="coerce")

rows = []
for r in div.itertuples(index=False):
    if pd.isna(r.last_buy_date):
        continue
    d = cal.get(r.secid)
    if d is None:
        continue
    i = int(np.searchsorted(d, np.datetime64(r.last_buy_date), side="left"))
    if i + 1 >= len(d) or i == 0:
        continue
    d_lb, d_ex = pd.Timestamp(d[i]), pd.Timestamp(d[i + 1])
    try:
        pre = float(PC.loc[(r.secid, d_lb), "close"])
        o = float(PC.loc[(r.secid, d_ex), "open"])
        c = float(PC.loc[(r.secid, d_ex), "close"])
    except KeyError:
        continue
    sg = float(sd20.loc[d_lb, r.secid]) if (d_lb in sd20.index and r.secid in sd20.columns) else np.nan
    sg = float(sd20.loc[d_lb, r.secid]) if (d_lb in sd20.index and r.secid in sd20.columns) else np.nan
    if not (pre > 0 and o > 0 and np.isfinite(sg) and sg > 0):
        continue
    rows.append({"secid": r.secid, "d_ex": d_ex, "dyield": float(r.dividend_net) / pre,
                 "seg": seg.get(d_ex, "nan"), "sigma": sg,
                 "gap": o / pre - 1.0, "ret": c / o - 1.0})
ev = pd.DataFrame(rows)
ev["R"] = -ev["ret"] / ev["sigma"]
print("events total:", len(ev), ev["seg"].value_counts().to_dict(), flush=True)
tv = ev[(ev["dyield"] > 0.003) & (ev["dyield"] < 0.20) & ev["seg"].isin(["train", "val"])].copy()
tv["q"] = pd.qcut(tv["dyield"], 5, labels=False, duplicates="drop")
OUT["n_trainval"] = int(len(tv))
OUT["mean_gap_pct"] = round(float(tv["gap"].mean()) * 100, 2)
rng = np.random.default_rng(20261210)
rec = {}
for q, g in tv.groupby("q"):
    boot = [float(rng.choice(g["R"].to_numpy(), size=len(g), replace=True).mean()) for _ in range(2000)]
    rec[int(q)] = {"n": int(len(g)), "yield_pct": round(float(g["dyield"].mean()) * 100, 2),
                   "R": round(float(g["R"].mean()), 3),
                   "R_ci95": [round(float(np.quantile(boot, .025)), 3), round(float(np.quantile(boot, .975)), 3)],
                   "hit": round(float((g["ret"] < 0).mean()), 3),
                   "R_train": round(float(g.loc[g["seg"] == "train", "R"].mean()), 3),
                   "R_val": round(float(g.loc[g["seg"] == "val", "R"].mean()), 3),
                   "hit_train": round(float((g.loc[g["seg"] == "train", "ret"] < 0).mean()), 3),
                   "hit_val": round(float((g.loc[g["seg"] == "val", "ret"] < 0).mean()), 3)}
    print(q, json.dumps(rec[int(q)], ensure_ascii=False), flush=True)
OUT["quintiles"] = rec
OUT["all"] = {"R": round(float(tv["R"].mean()), 3), "hit": round(float((tv["ret"] < 0).mean()), 3),
              "R_train": round(float(tv.loc[tv["seg"] == "train", "R"].mean()), 3),
              "R_val": round(float(tv.loc[tv["seg"] == "val", "R"].mean()), 3),
              "hit_train": round(float((tv.loc[tv["seg"] == "train", "ret"] < 0).mean()), 3),
              "hit_val": round(float((tv.loc[tv["seg"] == "val", "ret"] < 0).mean()), 3)}
OUT["spearman"] = round(float(spearmanr(tv["dyield"].rank(), tv["R"]).statistic), 4)
top = rec[int(tv["q"].max())]["R"]
maxes = []
for _ in range(500):
    d2 = tv.copy()
    d2["q"] = pd.qcut(rng.permutation(d2["dyield"].to_numpy()), 5, labels=False, duplicates="drop")
    maxes.append(float(d2.groupby("q")["R"].mean().max()))
OUT["placebo_top"] = {"real": top, "mean": round(float(np.mean(maxes)), 3),
                      "q95": round(float(np.quantile(maxes, .95)), 3),
                      "p_real_ge": round(float((np.array(maxes) >= top).mean()), 4)}
print("all", json.dumps(OUT["all"], ensure_ascii=False), "| spearman", OUT["spearman"], flush=True)
print("placebo", OUT["placebo_top"], flush=True)
(ROOT / ".tmp/verify_events_full.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False), encoding="utf-8")
