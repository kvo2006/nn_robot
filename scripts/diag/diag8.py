"""Диагностика 8: red-team чистого сигнала.
(1) VWAP-версии вместо последнего принта; (2) IC по терцилям ликвидности; (3) филтр stale."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nn_robot.data import xsec_eval as xe  # noqa: E402

CANDLES = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
cov = pd.read_csv(ROOT / ".tmp/diag4_coverage.csv")
sel = set(cov.loc[cov["days"] >= 400, "secid"])
rows = []
for f in sorted(CANDLES.glob("*/1m.parquet")):
    name = f.parent.name
    if name not in sel:
        continue
    d = pq.read_table(f, columns=["begin", "close", "volume", "value"]).to_pandas()
    d["msk"] = pd.to_datetime(d["begin"]).dt.tz_convert("Europe/Moscow").dt.tz_localize(None)
    d["day"] = d["msk"].dt.normalize()
    for day, g in d.groupby("day", sort=True):
        g = g.sort_values("msk")
        if len(g) < 100:
            continue
        t = g["msk"].dt.hour * 60 + g["msk"].dt.minute
        c, v, val = g["close"].to_numpy(float), g["volume"].to_numpy(float), g["value"].to_numpy(float)
        last_t = t.iloc[-1]
        if last_t < 23 * 60:            # нет вечерней сессии
            continue
        i_2250 = np.where(t <= 22 * 60 + 50)[0]
        i_2220 = np.where(t <= 22 * 60 + 20)[0]
        i_2310 = np.where(t <= 23 * 60 + 10)[0]
        if len(i_2250) < 20 or len(i_2220) < 20 or len(i_2310) < 20:
            continue
        k1, k2 = i_2220[-1], i_2250[-1]
        m_tail = (t > 22 * 60 + 50)
        m_prev = (t > 22 * 60 + 20) & (t <= 22 * 60 + 50)
        vw_tail = val[m_tail].sum() / v[m_tail].sum() if v[m_tail].sum() > 0 else np.nan
        vw_prev = val[m_prev].sum() / v[m_prev].sum() if v[m_prev].sum() > 0 else np.nan
        rows.append((
            name, day.normalize(),
            c[-1] / c[k2] - 1.0,                                  # s1: последний принт
            vw_tail / vw_prev - 1.0 if vw_prev > 0 else np.nan,    # s2: VWAP хвоста / VWAP до
            c[i_2310[-1]] / c[k2] - 1.0,                           # s3: последний час (23:10), а не 23:50
            v[m_tail].sum() / v.sum() if v.sum() > 0 else np.nan,  # vshare вечера (хвост 30 мин)
            float(last_t),                                          # время последнего бара (stale-фильтр)
        ))
    print("done", name, len(rows), flush=True)
feat = pd.DataFrame(rows, columns=["secid", "day", "s1_last", "s2_vwap", "s3_2310", "vshare_tail", "last_min"])
print("name-days:", len(feat), "names:", feat["secid"].nunique(), flush=True)
feat.to_parquet(ROOT / ".tmp/diag8_feat.parquet", index=False)
