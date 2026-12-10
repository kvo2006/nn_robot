"""Проверка 1: что такое open/close в frozen-панели относительно 1m-сессий (основная vs вечерняя).
Если close панели = вечернее закрытие, то 'чистый' таргет open->close D+1 НЕ чистый."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CANDLES = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
panel = pd.read_parquet(ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet")
panel["day"] = pd.to_datetime(panel["day"])

for name in ("SBER", "GAZP", "LKOH", "MOEX", "VTBR", "ROSN"):
    f = CANDLES / name / "1m.parquet"
    if not f.exists():
        print(name, "missing")
        continue
    d = pq.read_table(f, columns=["begin", "close"]).to_pandas()
    d["msk"] = pd.to_datetime(d["begin"]).dt.tz_convert("Europe/Moscow").dt.tz_localize(None)
    d["day"] = d["msk"].dt.normalize()
    d["tmin"] = d["msk"].dt.hour * 60 + d["msk"].dt.minute
    p = panel.loc[panel["secid"] == name, ["day", "open", "close"]].set_index("day")
    rows = []
    for day, g in d.groupby("day"):
        if day not in p.index:
            continue
        g = g.sort_values("tmin")
        main = g[g["tmin"] <= 18 * 60 + 50]
        eve = g
        if len(main) == 0:
            continue
        rows.append((day, p.loc[day, "close"], main["close"].iloc[-1], eve["close"].iloc[-1],
                     p.loc[day, "open"], main["close"].iloc[0]))
    r = pd.DataFrame(rows, columns=["day", "panel_close", "main_last", "eve_last", "panel_open", "main_first"])
    r = r[r["day"] >= pd.Timestamp("2021-01-01")]
    rel_main = ((r["panel_close"] / r["main_last"] - 1).abs() * 1e4)
    rel_eve = ((r["panel_close"] / r["eve_last"] - 1).abs() * 1e4)
    same_day = (r["eve_last"] - r["main_last"]).abs() * 1e4
    print(f"{name:5s} n={len(r):4d} |close/main_last| med={rel_main.median():6.2f}bp "
          f"p95={rel_main.quantile(.95):7.2f} | |close/eve_last| med={rel_eve.median():6.2f}bp "
          f"p95={rel_eve.quantile(.95):7.2f} | eve-main med={same_day.median():6.2f}bp "
          f"share_eve_diff>10bp={(same_day > 10).mean():.2f}")
