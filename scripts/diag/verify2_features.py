"""Проверка 2a: признаки и ТРИ таргета целиком из 1m (без панельных цен — они adjusted/вечерние):
 T1 main: open(первый бар >=10:00) D+1 -> close(последний бар <=18:50) D+1
 T2 eve : open D+1 -> close(23:50) D+1
 T3 oo  : open D+1 -> open D+2
Сигнал: base = close последнего бара <=22:50, last = close последнего бара дня (>=23:00)."""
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
    d = pq.read_table(f, columns=["begin", "open", "close", "volume", "value"]).to_pandas()
    d["msk"] = pd.to_datetime(d["begin"]).dt.tz_convert("Europe/Moscow").dt.tz_localize(None)
    d["day"] = d["msk"].dt.normalize()
    d["tmin"] = d["msk"].dt.hour * 60 + d["msk"].dt.minute
    for day, g in d.groupby("day", sort=True):
        if len(g) < 100:
            continue
        g = g.sort_values("tmin")
        t = g["tmin"].to_numpy()
        op, cl, v, val = (g["open"].to_numpy(float), g["close"].to_numpy(float),
                          g["volume"].to_numpy(float), g["value"].to_numpy(float))
        i_open = np.where(t >= 600)[0]            # первый бар основной сессии (>=10:00)
        i_main = np.where(t <= 1130)[0]           # <=18:50
        i_2250 = np.where(t <= 1370)[0]           # <=22:50
        if len(i_open) < 30 or len(i_main) < 60 or len(i_2250) < 20 or t[-1] < 1380:
            continue
        m_tail = t > 1370
        if not m_tail.any():
            continue
        rows.append((
            name, day.normalize(),
            cl[-1] / cl[i_2250[-1]] - 1.0,                                  # late_eve (last print)
            (val[m_tail].sum() / v[m_tail].sum()) / (cl[i_2250[-1]]) - 1.0,  # vwap_tail vs base
            op[i_open[0]],                                                   # entry open D
            cl[i_main[-1]],                                                  # main close D
            cl[-1],                                                          # eve close D
            float(t[-1]),
        ))
    print("done", name, len(rows), flush=True)

feat = pd.DataFrame(rows, columns=["secid", "day", "late_eve", "vwap_tail", "open_main", "close_main",
                                   "close_eve", "last_min"])
print("name-days:", len(feat), "names:", feat["secid"].nunique())
feat.to_parquet(ROOT / ".tmp/verify2_feat.parquet", index=False)
