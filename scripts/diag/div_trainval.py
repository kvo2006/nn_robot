"""Событийный edge БЕЗ test-сегмента (train/val only) — числа для плана.
Карантин: test-события исключаются по построению (в предыдущем прогоне 283 test-события попали в сводку)."""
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
tr["seg"] = tr["ex"].map(seg)
OUT["events_by_segment_before_filter"] = tr["seg"].value_counts(dropna=False).to_dict()
tr = tr[(tr["dyield"] > 0.003) & (tr["dyield"] < 0.20)]
tr = tr[tr["seg"].isin(["train", "val"])].copy()          # TEST ИСКЛЮЧЁН
tr["R"] = -tr["intraday"] / tr["sd"]
tr["R_o2o"] = -tr["o2o"] / tr["sd"]
tr["q"] = pd.qcut(tr["dyield"], 5, labels=False, duplicates="drop")

print("events train/val only:", len(tr), tr["seg"].value_counts().to_dict(), flush=True)
rec = {}
for q, g in tr.groupby("q"):
    rec[int(q)] = {
        "n": int(len(g)), "yield_pct": round(float(g["dyield"].mean()) * 100, 2),
        "R_all": round(float(g["R"].mean()), 3),
        "R_train": round(float(g.loc[g["seg"] == "train", "R"].mean()), 3),
        "R_val": round(float(g.loc[g["seg"] == "val", "R"].mean()), 3),
        "hit_all": round(float((g["intraday"] < 0).mean()), 3),
        "hit_train": round(float((g.loc[g["seg"] == "train", "intraday"] < 0).mean()), 3),
        "hit_val": round(float((g.loc[g["seg"] == "val", "intraday"] < 0).mean()), 3),
    }
    print(q, json.dumps(rec[int(q)], ensure_ascii=False), flush=True)
OUT["by_yield_quintile"] = rec
OUT["all"] = {
    "n": int(len(tr)),
    "events_per_month": round(len(tr) / max((tr["ex"].max() - tr["ex"].min()).days / 30.44, 1), 1),
    "R_all": round(float(tr["R"].mean()), 3),
    "R_train": round(float(tr.loc[tr["seg"] == "train", "R"].mean()), 3),
    "R_val": round(float(tr.loc[tr["seg"] == "val", "R"].mean()), 3),
    "hit_all": round(float((tr["intraday"] < 0).mean()), 3),
    "hit_train": round(float((tr.loc[tr["seg"] == "train", "intraday"] < 0).mean()), 3),
    "hit_val": round(float((tr.loc[tr["seg"] == "val", "intraday"] < 0).mean()), 3),
    "share_abs_ge1pct": round(float((tr["intraday"].abs() >= 0.01).mean()), 3),
    "months": int(len(pd.PeriodIndex(tr["ex"], freq="M").unique())),
}
print("all", json.dumps(OUT["all"], ensure_ascii=False), flush=True)
(ROOT / ".tmp/div_trainval.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False), encoding="utf-8")
