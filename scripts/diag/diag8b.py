"""Диагностика 8b: IC вариантов сигнала + разбивка по терцилям ликвидности/оборота вечера."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nn_robot.data import xsec_eval as xe  # noqa: E402

OUT: dict[str, object] = {}
feat = pd.read_parquet(ROOT / ".tmp/diag8_feat.parquet")
panel = pd.read_parquet(ROOT / xe.DEFAULT_PANEL)
close, open_ = xe.wide(panel, "close"), xe.wide(panel, "open")
value = xe.wide(panel, "value")
el = (xe.wide(panel, "liquid20").astype(bool) & ~xe.wide(panel, "excluded").astype(bool))
active = pd.Series(el.sum(axis=1) >= xe.MIN_NAMES_PER_DAY, index=el.index)
mask = xe.day_mask(el, active)
seg = panel.groupby("day")["segment"].first()
seg.index = pd.to_datetime(seg.index)
seg = seg.reindex(close.index)
tgt = close.shift(-1) / open_.shift(-1) - 1.0


def ic_of(w: pd.DataFrame, m: np.ndarray) -> dict[str, object]:
    ic = xe.daily_ic(-w, tgt, m)
    rec = {}
    for s in ("train", "val"):
        x = ic[seg == s].dropna()
        t = float("nan")
        if len(x) > 2 and x.std(ddof=1) > 0:
            t = float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))
        rec[s] = {"ic": round(float(x.mean()), 5), "t": round(t, 2), "days": int(len(x))}
    return rec


for col in ("s1_last", "s2_vwap", "s3_2310"):
    w = feat.pivot_table(index="day", columns="secid", values=col).reindex(index=close.index, columns=close.columns)
    OUT[f"ic_{col}"] = ic_of(w, mask)
    print(col, json.dumps(OUT[f"ic_{col}"], ensure_ascii=False), flush=True)

# --- разбивка по ликвидности: ранг медианного оборота (20д, PIT) -------------
liq = value.rolling(20, min_periods=12).median()
w1 = feat.pivot_table(index="day", columns="secid", values="s1_last").reindex(index=close.index, columns=close.columns)
liq_r = liq.where(el).rank(axis=1, pct=True, na_option="keep")
buckets = {"illiquid": (liq_r <= 1 / 3), "mid": (liq_r > 1 / 3) & (liq_r <= 2 / 3), "liquid": (liq_r > 2 / 3)}
for tag, b in buckets.items():
    m = (b.to_numpy() & mask)
    # активный день требует >=40 имён в бакете
    day_ok = m.sum(axis=1) >= 15
    m2 = m & day_ok[:, None]
    OUT[f"ic_s1_{tag}"] = ic_of(w1, m2)
    print(tag, json.dumps(OUT[f"ic_s1_{tag}"], ensure_ascii=False), flush=True)

# --- stale-фильтр: только дни, где последний бар >= 23:45 -------------------
stale = feat.pivot_table(index="day", columns="secid", values="last_min").reindex(index=close.index, columns=close.columns)
fresh = (stale >= 23 * 60 + 45)
OUT["ic_s1_fresh_only"] = ic_of(w1.where(fresh), mask & fresh.to_numpy())
print("fresh", json.dumps(OUT["ic_s1_fresh_only"], ensure_ascii=False), flush=True)

# --- оборот вечернего хвоста как модификатор --------------------------------
vs = feat.pivot_table(index="day", columns="secid", values="vshare_tail").reindex(index=close.index, columns=close.columns)
thr = vs.where(el).stack().quantile(0.5)
OUT["ic_s1_thin_tail"] = ic_of(w1.where(vs <= thr), mask & (vs <= thr).to_numpy())
OUT["ic_s1_thick_tail"] = ic_of(w1.where(vs > thr), mask & (vs > thr).to_numpy())
print("thin", json.dumps(OUT["ic_s1_thin_tail"], ensure_ascii=False), flush=True)
print("thick", json.dumps(OUT["ic_s1_thick_tail"], ensure_ascii=False), flush=True)

(ROOT / ".tmp/diag8b.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False), encoding="utf-8")
print("saved .tmp/diag8b.json")
