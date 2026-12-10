"""Хвост и барьеры: сколько edge в крайних 1-5 % сигнала и каковы hit-rate/EV сделки
(open D+1 -> барьер внутри основной сессии D+1). Показывает, может ли ОТБОР быть решающим."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
CANDLES = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
cov = pd.read_csv(ROOT / ".tmp/diag4_coverage.csv")
sel = set(cov.loc[cov["days"] >= 400, "secid"])

rows = []
for f in sorted(CANDLES.glob("*/1m.parquet")):
    name = f.parent.name
    if name not in sel:
        continue
    d = pq.read_table(f, columns=["begin", "open", "high", "low", "close"]).to_pandas()
    d["msk"] = pd.to_datetime(d["begin"]).dt.tz_convert("Europe/Moscow").dt.tz_localize(None)
    d["day"] = d["msk"].dt.normalize()
    d["tmin"] = d["msk"].dt.hour * 60 + d["msk"].dt.minute
    for day, g in d.groupby("day", sort=True):
        g = g.sort_values("tmin")
        t = g["tmin"].to_numpy()
        i_open = np.where(t >= 600)[0]
        i_main = np.where(t <= 1130)[0]
        if len(i_open) < 30 or len(i_main) < 60 or t[-1] < 1380:
            continue
        hi = g["high"].to_numpy(float)
        lo = g["low"].to_numpy(float)
        m = i_main
        rows.append((name, day.normalize(),
                     float(g["open"].to_numpy(float)[i_open[0]]),
                     float(g["close"].to_numpy(float)[m[-1]]),
                     float(hi[m].max()), float(lo[m].min()),
                     float(g["close"].to_numpy(float)[-1])))
    print("done", name, len(rows), flush=True)

out = pd.DataFrame(rows, columns=["secid", "day", "open_main", "close_main", "high_main", "low_main", "close_eve"])
out.to_parquet(ROOT / ".tmp/main_hl.parquet", index=False)
print("name-days:", len(out), "names:", out["secid"].nunique())
