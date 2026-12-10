"""Диагностика 5: PIT-чистый late-hour признак (основная сессия до 18:30 MSK) vs вечерний,
и три исполнимых таргета (close->close, open->close, open->open). IR + оборот + cost-ladder."""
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
MIN_BARS = 100
cov = pd.read_csv(ROOT / ".tmp/diag4_coverage.csv")
sel = set(cov.loc[cov["days"] >= 400, "secid"])
rows = []
for f in sorted(CANDLES.glob("*/1m.parquet")):
    name = f.parent.name
    if name not in sel:
        continue
    d = pq.read_table(f, columns=["begin", "close"]).to_pandas()
    d["msk"] = pd.to_datetime(d["begin"]).dt.tz_convert("Europe/Moscow").dt.tz_localize(None)
    d["day"] = d["msk"].dt.normalize()
    for day, g in d.groupby("day", sort=True):
        if len(g) < MIN_BARS:
            continue
        g = g.sort_values("msk")
        t = g["msk"].dt.hour * 60 + g["msk"].dt.minute
        c = g["close"].to_numpy(float)
        i_main = np.where(t <= 18 * 60 + 30)[0]
        i_base = np.where(t <= 17 * 60 + 25)[0]
        i_eve = np.where(t <= 22 * 60 + 50)[0]
        if len(i_main) < 30 or len(i_base) < 30:
            continue
        late_main = c[i_main[-1]] / c[i_base[-1]] - 1.0
        late_eve = (c[-1] / c[i_eve[-1]] - 1.0) if (len(i_eve) and t.iloc[-1] >= 23 * 60) else np.nan
        rows.append((name, day.normalize(), late_main, late_eve))
    print("done", name, len(rows), flush=True)

feat = pd.DataFrame(rows, columns=["secid", "day", "late_main", "late_eve"])
feat.to_parquet(ROOT / ".tmp/diag5_feat.parquet", index=False)
print("name-days:", len(feat), "names:", feat["secid"].nunique())
