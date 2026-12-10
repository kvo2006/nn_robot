"""РўРѕСЂРіСѓРµРјР°СЏ С‡Р°СЃС‚СЊ СЃРѕР±С‹С‚РёСЏ: open->close РґРЅСЏ РѕС‚СЃРµС‡РєРё, open->open+1, EV В«СЃР»РµРїРѕР№В» СЃРґРµР»РєРё Рё СЃРІСЏР·СЊ СЃ yield."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT: dict[str, object] = {}
ev = pd.read_parquet(ROOT / ".tmp/div_events.parquet").rename(columns={"yield": "dyield"})
panel = pd.read_parquet(ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet")
panel["day"] = pd.to_datetime(panel["day"])
panel = panel.sort_values(["secid", "day"]).reset_index(drop=True)

rows = []
for sid, g in panel.groupby("secid", sort=False):
    sub = ev[ev["secid"] == sid]
    if sub.empty:
        continue
    days = g["day"].to_numpy()
    o, c, h, l = (g["open"].to_numpy(float), g["close"].to_numpy(float),
                  g["high"].to_numpy(float), g["low"].to_numpy(float))
    for r in sub.itertuples(index=False):
        i = int(np.searchsorted(days, np.datetime64(r.ex)))
        if i < 1 or i + 2 >= len(days):
            continue
        rows.append({
            "secid": sid, "ex": r.ex, "dyield": r.dyield,
            "intraday": c[i] / o[i] - 1.0,                 # open->close РґРЅСЏ РѕС‚СЃРµС‡РєРё (С‚РѕСЂРіСѓРµРјРѕ)
            "o2o": o[i + 1] / o[i] - 1.0,                  # open D -> open D+1
            "o2o2": o[i + 2] / o[i] - 1.0,                 # open D -> open D+2
            "d1_intraday": c[i + 1] / o[i + 1] - 1.0,
            "sd": r.sd, "turn_rub": r.turn_rub,
        })
tr = pd.DataFrame(rows)
print("events with tradable windows:", len(tr), flush=True)

if len(tr):
    for c in ("intraday", "o2o", "o2o2", "d1_intraday"):
        OUT[c] = {"mean_pct": round(float(tr[c].mean()) * 100, 3),
                  "median_pct": round(float(tr[c].median()) * 100, 3),
                  "absmedian_pct": round(float(tr[c].abs().median()) * 100, 3),
                  "share_neg": round(float((tr[c] < 0).mean()), 3),
                  "mean_in_sd": round(float((tr[c] / tr["sd"]).mean()), 3)}
    # В«СЃР»РµРїР°СЏВ» СЃС‚СЂР°С‚РµРіРёСЏ: С€РѕСЂС‚ РЅР° РѕС‚РєСЂС‹С‚РёРё РґРЅСЏ РѕС‚СЃРµС‡РєРё, РІС‹С…РѕРґ РЅР° Р·Р°РєСЂС‹С‚РёРё С‚РѕРіРѕ Р¶Рµ РґРЅСЏ / С‡РµСЂРµР· РґРµРЅСЊ
    for c in ("intraday", "o2o"):
        short = -tr[c]
        OUT[f"blind_short_{c}"] = {
            "mean_R": round(float((short / tr["sd"]).mean()), 3),
            "hit": round(float((short > 0).mean()), 3),
        }
    # СЃРІСЏР·СЊ СЃ РґРѕС…РѕРґРЅРѕСЃС‚СЊСЋ РґРёРІРёРґРµРЅРґР° (РєР»РёРµРЅС‚РµР»Р°/РЅР°Р»РѕРіРѕРІС‹Р№ СЌС„С„РµРєС‚)
    tr["yq"] = pd.qcut(tr["dyield"].rank(method="first"), 4, labels=False)
    OUT["by_yield_quartile"] = {
        str(int(q)): {"n": int(len(g)), "yield_mean_pct": round(float(g["dyield"].mean()) * 100, 2),
                      "intraday_mean_pct": round(float(g["intraday"].mean()) * 100, 3),
                      "o2o_mean_pct": round(float(g["o2o"].mean()) * 100, 3)}
        for q, g in tr.groupby("yq")}
    print(json.dumps(OUT, ensure_ascii=False, indent=1), flush=True)
    tr.to_parquet(ROOT / ".tmp/div_tradable.parquet", index=False)
(ROOT / ".tmp/div_tradable.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False), encoding="utf-8")
