"""Перепроверка событийного слоя (независимый код, 1m-цены). Часть 1: даты, корректировка, признаки."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT: dict[str, object] = {}

div = pd.read_parquet(ROOT / "data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet")
panel = pd.read_parquet(ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet")
panel["day"] = pd.to_datetime(panel["day"])
panel = panel.sort_values(["secid", "day"]).reset_index(drop=True)
hl = pd.read_parquet(ROOT / ".tmp/main_hl.parquet")
hl["day"] = pd.to_datetime(hl["day"])

for c in ("declared_date", "last_buy_date", "record_date"):
    div[c] = pd.to_datetime(div[c], errors="coerce")
OUT["n_raw"] = int(len(div))
OUT["dupes_secid_record"] = int(div.duplicated(["secid", "record_date"]).sum())
OUT["last_buy_missing"] = int(div["last_buy_date"].isna().sum())
OUT["lb_to_rd_days_median"] = float((div["record_date"] - div["last_buy_date"]).dt.days.median())

cal = {s: g["day"].to_numpy() for s, g in panel.groupby("secid", sort=False)}
seg = panel.groupby("day")["segment"].first()
seg.index = pd.to_datetime(seg.index)
hl_idx = hl.set_index(["secid", "day"]).sort_index()
PC = panel.set_index(["secid", "day"]).sort_index()


def next_td(sid, ts, offset=0):
    d = cal.get(sid)
    if d is None:
        return None
    i = int(np.searchsorted(d, np.datetime64(ts), side="left")) + offset
    return pd.Timestamp(d[i]) if 0 <= i < len(d) else None


def px(sid, day, col):
    try:
        return float(hl_idx.loc[(sid, day), col])
    except KeyError:
        return np.nan


def ppx(sid, day, col):
    try:
        return float(PC.loc[(sid, day), col])
    except KeyError:
        return np.nan


rows = []
for r in div.itertuples(index=False):
    if pd.isna(r.record_date) or pd.isna(r.last_buy_date):
        continue
    d_lb = next_td(r.secid, r.last_buy_date, 0)
    d_ex = next_td(r.secid, r.last_buy_date, 1)
    d_rd = next_td(r.secid, r.record_date, 0)
    if d_lb is None or d_ex is None or d_rd is None:
        continue
    rows.append({
        "secid": r.secid, "declared": r.declared_date, "d_lb": d_lb, "d_ex": d_ex, "d_rd": d_rd,
        "div_net": float(r.dividend_net),
        "gap_ex_1m": px(r.secid, d_ex, "open_main") / px(r.secid, d_lb, "close_eve") - 1.0,
        "gap_rd_1m": px(r.secid, d_rd, "open_main") / px(r.secid, d_rd, "close_eve") - 1.0,
        "panel_vs_1m": ppx(r.secid, d_lb, "close") / px(r.secid, d_lb, "close_eve") - 1.0,
        "open_ex": px(r.secid, d_ex, "open_main"), "close_ex": px(r.secid, d_ex, "close_main"),
        "pre_close": px(r.secid, d_lb, "close_eve"),
    })
ev = pd.DataFrame(rows)
ev["yield"] = ev["div_net"] / ev["pre_close"]
ev["seg"] = ev["d_ex"].map(seg)
print("events mapped:", len(ev), "| segments:", ev["seg"].value_counts(dropna=False).to_dict(), flush=True)
OUT["mean_gap_ex_1m_pct"] = round(float(ev["gap_ex_1m"].mean()) * 100, 3)
OUT["mean_gap_rd_1m_pct"] = round(float(ev["gap_rd_1m"].mean()) * 100, 3)
OUT["median_abs_panel_vs_1m_pct"] = round(float(ev["panel_vs_1m"].abs().median()) * 100, 3)
print("gap@ex", OUT["mean_gap_ex_1m_pct"], "| gap@record", OUT["mean_gap_rd_1m_pct"],
      "| |panel/1m-1| median %", OUT["median_abs_panel_vs_1m_pct"], flush=True)

sd20 = (panel.pivot_table(index="day", columns="secid", values="close")
        .pct_change(fill_method=None).clip(-0.25, 0.25)
        .rolling(20, min_periods=15).std().shift(1))
ev["sigma"] = [float(sd20.loc[d, s]) if (d in sd20.index and s in sd20.columns) else np.nan
               for s, d in zip(ev["secid"], ev["d_lb"])]
ev["ret"] = ev["close_ex"] / ev["open_ex"] - 1.0
ev["R"] = -ev["ret"] / ev["sigma"]
clean = ev[(ev["yield"] > 0.003) & (ev["yield"] < 0.20) & ev["sigma"].notna() & ev["R"].notna()].copy()
clean = clean[clean["seg"].isin(["train", "val"])]
clean["q"] = pd.qcut(clean["yield"], 5, labels=False, duplicates="drop")
clean.to_parquet(ROOT / ".tmp/verify_events.parquet", index=False)
print("clean train/val:", len(clean), clean["seg"].value_counts().to_dict(), flush=True)
(ROOT / ".tmp/verify_events_part1.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False), encoding="utf-8")
