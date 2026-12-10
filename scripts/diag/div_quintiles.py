"""Уточнение событийного edge: фильтр артефактов (yield 0.3-20 %), квинтили yield, train/val."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT: dict[str, object] = {}
tr = pd.read_parquet(ROOT / ".tmp/div_tradable.parquet")
panel = pd.read_parquet(ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet")
panel["day"] = pd.to_datetime(panel["day"])
seg = panel.groupby("day")["segment"].first()
seg.index = pd.to_datetime(seg.index)

tr["ex"] = pd.to_datetime(tr["ex"])
tr = tr[(tr["dyield"] > 0.003) & (tr["dyield"] < 0.20)].copy()
tr["seg"] = tr["ex"].map(seg).fillna("nan")
print("events after clean:", len(tr), "| by seg:", tr["seg"].value_counts().to_dict(), flush=True)

tr["R_intraday"] = -tr["intraday"] / tr["sd"]      # шорт open->close дня отсечки, в σ
tr["R_o2o"] = -tr["o2o"] / tr["sd"]
tr["q"] = pd.qcut(tr["dyield"], 5, labels=False, duplicates="drop")
rec = {}
for q, g in tr.groupby("q"):
    rec[int(q)] = {
        "n": int(len(g)), "yield_mean_pct": round(float(g["dyield"].mean()) * 100, 2),
        "blind_R_intraday": round(float(g["R_intraday"].mean()), 3),
        "hit_intraday": round(float((g["intraday"] < 0).mean()), 3),
        "blind_R_o2o": round(float(g["R_o2o"].mean()), 3),
        "hit_train": round(float((g.loc[g["seg"] == "train", "intraday"] < 0).mean()), 3),
        "hit_val": round(float((g.loc[g["seg"] == "val", "intraday"] < 0).mean()), 3),
        "R_train": round(float(g.loc[g["seg"] == "train", "R_intraday"].mean()), 3),
        "R_val": round(float(g.loc[g["seg"] == "val", "R_intraday"].mean()), 3),
    }
OUT["by_yield_quintile"] = rec
for q, v in rec.items():
    print(q, json.dumps(v, ensure_ascii=False), flush=True)

allrec = {
    "n": int(len(tr)), "events_per_month": round(len(tr) / max((tr["ex"].max() - tr["ex"].min()).days / 30.44, 1), 1),
    "blind_R": round(float(tr["R_intraday"].mean()), 3),
    "hit": round(float((tr["intraday"] < 0).mean()), 3),
    "R_train": round(float(tr.loc[tr["seg"] == "train", "R_intraday"].mean()), 3),
    "R_val": round(float(tr.loc[tr["seg"] == "val", "R_intraday"].mean()), 3),
    "hit_train": round(float((tr.loc[tr["seg"] == "train", "intraday"] < 0).mean()), 3),
    "hit_val": round(float((tr.loc[tr["seg"] == "val", "intraday"] < 0).mean()), 3),
}
OUT["all"] = allrec
print("all", json.dumps(allrec, ensure_ascii=False), flush=True)

# сколько событий даёт |intraday| >= 1 % (материальные движения)
OUT["share_abs_intraday_ge1pct"] = round(float((tr["intraday"].abs() >= 0.01).mean()), 3)
print("share |intraday|>=1%:", OUT["share_abs_intraday_ge1pct"], flush=True)
(ROOT / ".tmp/div_quintiles.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False), encoding="utf-8")
