"""Событийный тест дивидендных отсечек — векторизованно (searchsorted, без O(n^2))."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT: dict[str, object] = {}
div = pd.read_parquet(ROOT / "data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet")
panel = pd.read_parquet(ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet")
panel["day"] = pd.to_datetime(panel["day"])
panel = panel.sort_values(["secid", "day"]).reset_index(drop=True)
panel["ret1"] = panel.groupby("secid")["close"].pct_change(fill_method=None)
panel["sd20"] = panel.groupby("secid")["ret1"].transform(lambda s: s.rolling(20, min_periods=15).std())

book: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
for sid, g in panel.groupby("secid", sort=False):
    book[sid] = (g["day"].to_numpy(), g["close"].to_numpy(float), g["open"].to_numpy(float),
                 g["sd20"].to_numpy(float), g["value"].to_numpy(float))

div["record_date"] = pd.to_datetime(div["record_date"], errors="coerce")
div["declared_date"] = pd.to_datetime(div["declared_date"], errors="coerce")
div["last_buy_date"] = pd.to_datetime(div["last_buy_date"], errors="coerce")

rows = []
for r in div.itertuples(index=False):
    b = book.get(r.secid)
    if b is None:
        continue
    days, close, op, sd20, val = b
    i = int(np.searchsorted(days, np.datetime64(r.record_date)) if pd.notna(r.record_date) else -1)
    if i < 26 or i >= len(days):
        continue
    sd = sd20[i - 1]
    if not np.isfinite(sd) or sd <= 0 or close[i - 1] <= 0:
        continue
    rows.append({
        "secid": r.secid, "ex": days[i], "yield": r.dividend_net / close[i - 1],
        "decl_lag_d": (days[i] - r.declared_date).days if pd.notna(r.declared_date) else np.nan,
        "r_ex": close[i] / close[i - 1] - 1.0,                       # отсечка: закрытие->закрытие
        "r_gap": op[i] / close[i - 1] - 1.0,                         # гэп на открытии отсечки
        "r_dayafter": close[min(i + 1, len(close) - 1)] / close[i] - 1.0,
        "r_pre5": close[i - 1] / close[i - 6] - 1.0,
        "r_post5": close[min(i + 5, len(close) - 1)] / close[i - 1] - 1.0,
        "sd": sd, "turn_rub": val[i - 1],
    })
ev = pd.DataFrame(rows)
print("events:", len(ev), "names:", ev["secid"].nunique() if len(ev) else 0, flush=True)

if len(ev):
    OUT["n_events"] = int(len(ev))
    OUT["n_names"] = int(ev["secid"].nunique())
    for c in ("yield", "r_ex", "r_gap", "r_dayafter", "r_pre5", "r_post5"):
        OUT[c] = {"mean_pct": round(float(ev[c].mean()) * 100, 3),
                  "median_pct": round(float(ev[c].median()) * 100, 3),
                  "absmedian_pct": round(float(ev[c].abs().median()) * 100, 3)}
    OUT["r_ex_in_sd"] = round(float((ev["r_ex"] / ev["sd"]).mean()), 3)
    OUT["r_gap_in_sd"] = round(float((ev["r_gap"] / ev["sd"]).mean()), 3)
    OUT["share_abs_gap_gt_1pct"] = round(float((ev["r_gap"].abs() > 0.01).mean()), 3)
    OUT["corr_yield_vs_gap"] = round(float(ev["yield"].corr(ev["r_gap"])), 3)
    OUT["corr_pre5_vs_gap"] = round(float(ev["r_pre5"].corr(ev["r_gap"])), 3)
    OUT["corr_pre5_vs_post5"] = round(float(ev["r_pre5"].corr(ev["r_post5"])), 3)
    OUT["events_per_year"] = int(round(len(ev) / max((ev["ex"].max() - ev["ex"].min()).days / 365.25, 1)))
    ev.to_parquet(ROOT / ".tmp/div_events.parquet", index=False)
print(json.dumps(OUT, ensure_ascii=False, indent=1), flush=True)
(ROOT / ".tmp/div_events.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False), encoding="utf-8")
