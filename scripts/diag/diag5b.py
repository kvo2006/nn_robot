"""Диагностика 5b: IC/спред/net по late_main и late_eve против трёх исполнимых таргетов."""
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
feat = pd.read_parquet(ROOT / ".tmp/diag5_feat.parquet")
panel = pd.read_parquet(ROOT / xe.DEFAULT_PANEL)
close, open_ = xe.wide(panel, "close"), xe.wide(panel, "open")
el = (xe.wide(panel, "liquid20").astype(bool) & ~xe.wide(panel, "excluded").astype(bool))
active = pd.Series(el.sum(axis=1) >= xe.MIN_NAMES_PER_DAY, index=el.index)
mask = xe.day_mask(el, active)
seg = panel.groupby("day")["segment"].first()
seg.index = pd.to_datetime(seg.index)
seg = seg.reindex(close.index)
act, seg_arr = active.to_numpy(), seg.to_numpy()

targets = {
    "cc": xe.next_return(close),                                       # вход на закрытии D
    "oc": close.shift(-1) / open_.shift(-1) - 1.0,                     # вход на открытии D+1
    "oo": open_.shift(-1) / close - 1.0,                               # только ночь (закрытие->открытие)
    "oo2": open_.shift(-2) / open_.shift(-1) - 1.0,                    # открытие D+1 -> D+2
}


def ir_mo(x: pd.Series) -> float | None:
    if len(x) == 0:
        return None
    mo = x.groupby(pd.Series(x.index).dt.to_period("M")).sum().dropna()
    sd = mo.std(ddof=1)
    return round(float(mo.mean() / sd), 3) if (sd and sd > 0 and len(mo) > 2) else None


for col in ("late_main", "late_eve"):
    w = feat.pivot_table(index="day", columns="secid", values=col).reindex(index=close.index, columns=close.columns)
    for tname, tgt in targets.items():
        ic = xe.daily_ic(-w, tgt, mask)
        rec = {}
        for s in ("train", "val"):
            x = ic[seg == s].dropna()
            t = float("nan")
            if len(x) > 2 and x.std(ddof=1) > 0:
                t = float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))
            rec[s] = {"ic": round(float(x.mean()), 5), "t": round(t, 2), "days": int(len(x))}
        rec["by_year"] = {str(k): round(float(v), 5) for k, v in ic.groupby(ic.index.year).mean().items() if v == v}
        OUT[f"ic_{col}_{tname}"] = rec
        print(col, tname, json.dumps(rec, ensure_ascii=False), flush=True)

# экономика для лучшей пары (late_main / cc) и (late_eve / oc)
for col, tname in (("late_main", "cc"), ("late_main", "oc"), ("late_eve", "oc")):
    w = feat.pivot_table(index="day", columns="secid", values=col).reindex(index=close.index, columns=close.columns)
    tgt = targets[tname]
    for hold in (1, 2, 3):
        book = xe.build_book(-w, el, active, hold, xe.SIDE_FRAC).fillna(0.0)
        g = (book * tgt).sum(axis=1).fillna(0.0).to_numpy() * 1e4
        turn = book.diff().abs().sum(axis=1).fillna(0.0).to_numpy()
        rec = {}
        for s in ("train", "val"):
            m = act & (seg_arr == s)
            for cb in (7, 5, 3):
                net = pd.Series((g - cb * turn), index=close.index)
                rec[f"{s}_net{cb}"] = {"bps": round(float(net.to_numpy()[m].mean()), 2),
                                       "ir_mo": ir_mo(net[seg == s])}
            rec[f"{s}_gross_bps"] = round(float(g[m].mean()), 2)
            rec[f"{s}_turn"] = round(float(turn[m].mean()), 3)
        OUT[f"book_{col}_{tname}_h{hold}"] = rec
        print("book", col, tname, "h", hold, json.dumps(rec, ensure_ascii=False), flush=True)

(ROOT / ".tmp/diag5b.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False), encoding="utf-8")
print("saved .tmp/diag5b.json")
