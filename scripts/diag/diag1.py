"""Диагностика 1: (a) схема 1m, (b) overnight/intraday разложение на панели."""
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

import pyarrow.parquet as pq  # noqa: E402

files = sorted((ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles").glob("*/1m.parquet"))
print("1m files:", len(files))
tbl = pq.read_table(files[0])
print("schema:", tbl.schema.names, "rows", tbl.num_rows, "name", files[0].parent.name)
print(tbl.to_pandas().head(2).to_string())
OUT["n_1m_files"] = len(files)
OUT["schema_1m"] = tbl.schema.names

panel = pd.read_parquet(ROOT / xe.DEFAULT_PANEL)
close = xe.wide(panel, "close")
open_ = xe.wide(panel, "open")
value = xe.wide(panel, "value")
high = xe.wide(panel, "high")
low = xe.wide(panel, "low")
r_next = xe.next_return(close)

el = (xe.wide(panel, "liquid20").astype(bool) & ~xe.wide(panel, "excluded").astype(bool))
active = pd.Series(el.sum(axis=1) >= xe.MIN_NAMES_PER_DAY, index=el.index)
mask = xe.day_mask(el, active)
print("active days:", int(active.sum()), "of", len(active))

seg_by_day = panel.groupby("day")["segment"].first()
seg_by_day.index = pd.to_datetime(seg_by_day.index)
seg_by_day = seg_by_day.reindex(open_.index)


def ic_stats(sig: pd.DataFrame) -> dict[str, object]:
    ic = xe.daily_ic(sig, r_next, mask)
    out = {}
    for seg in ("train", "val"):
        s = ic[seg_by_day == seg].dropna()
        t = float("nan")
        if len(s) > 2 and s.std(ddof=1) > 0:
            t = float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s))))
        out[seg] = {"ic": round(float(s.mean()), 5), "t": round(t, 2), "days": int(len(s))}
    yr = ic.groupby(ic.index.year).mean()
    out["by_year"] = {str(k): round(float(v), 5) for k, v in yr.items()}
    return out


sigs = {
    "overnight_gap": open_ / close.shift(1) - 1.0,
    "intraday_ret": close / open_ - 1.0,
    "close_loc": (close - low) / (high - low).replace(0, np.nan),
}
for name, sig in sigs.items():
    OUT[f"ic_{name}"] = ic_stats(sig)
    print(name, json.dumps(OUT[f"ic_{name}"], ensure_ascii=False))

for name, sig in sigs.items():
    for hold in (1, 5):
        w = xe.build_book(sig, el, active, hold, xe.SIDE_FRAC)
        gross = (w * r_next).sum(axis=1)
        turn = w.diff().abs().sum(axis=1).fillna(0.0)
        net = gross - xe.DEFAULT_COST_ONE_WAY * turn
        rec = {}
        for seg in ("train", "val"):
            m = (seg_by_day == seg).to_numpy()
            g = gross[m].dropna()
            nn_ = net[m].dropna()
            mo = nn_.groupby(pd.Series(nn_.index).dt.to_period("M")).sum()
            rec[seg] = {
                "gross_bps_day": round(float(g.mean()) * 1e4, 3),
                "turn_day": round(float(turn[m].mean()), 4),
                "net_bps_day": round(float(nn_.mean()) * 1e4, 3),
                "net_ir_mo": round(float(mo.mean() / mo.std(ddof=1)), 3) if mo.std(ddof=1) > 0 else None,
            }
        OUT[f"book_{name}_h{hold}"] = rec
        print("book", name, "h", hold, json.dumps(rec, ensure_ascii=False))

(ROOT / ".tmp/diag1.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False), encoding="utf-8")
print("saved .tmp/diag1.json")
