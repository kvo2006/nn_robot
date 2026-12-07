"""Probe (read-only): monthly volatility of the Russian equity market (IMOEX)
- the number that decides the maximum invested fraction for a long-only
portfolio under the monthly DD >= -3% constraint.

DD constraint: mean - 1.645*sigma >= -3% with mean = +3%/mo  =>  sigma <= 3.65%.
For a long-only portfolio sigma_month ~= w * sigma_market (beta ~ 1),
where w = average invested fraction of equity.
"""
from __future__ import annotations

import json
import urllib.request

import numpy as np
import pandas as pd

from nn_robot.data.transport import make_ssl_context

CTX = make_ssl_context()
BASE = ("https://iss.moex.com/iss/history/engines/stock/markets/index/"
        "securities/IMOEX.json")


def page(start: int) -> dict:
    u = f"{BASE}?from=2018-12-01&till=2026-12-01&start={start}&iss.meta=off"
    req = urllib.request.Request(u, headers={"User-Agent": "nn_robot-research"})
    with urllib.request.urlopen(req, context=CTX, timeout=40) as r:
        return json.load(r)


rows: list[dict] = []
cols = None
start = 0
while True:
    js = page(start)
    blk = js.get("history") or {}
    c, d = blk.get("columns") or [], blk.get("data") or []
    if cols is None:
        cols = c
    if not d:
        break
    rows.extend(dict(zip(c, row)) for row in d)
    start += len(d)
    if len(d) < 100:
        break

df = pd.DataFrame(rows)
df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"])
df["CLOSE"] = pd.to_numeric(df["CLOSE"], errors="coerce")
df = df.dropna(subset=["CLOSE"]).sort_values("TRADEDATE")
print(f"IMOEX daily rows: {len(df)}  {df.TRADEDATE.min().date()} .. {df.TRADEDATE.max().date()}")

daily = df.set_index("TRADEDATE")["CLOSE"]
dret = daily.pct_change().dropna()
m = daily.resample("ME").last().pct_change().dropna()
print(f"daily sigma  : {dret.std()*100:.2f}%/day  (annualized {dret.std()*np.sqrt(252)*100:.1f}%)")
print(f"monthly sigma: {m.std()*100:.2f}%  mean {m.mean()*100:+.2f}%")
print(f"monthly worst: {m.min()*100:.1f}%   P(month < -3%) = {(m < -0.03).mean()*100:.1f}%")

sigma_m = float(m.std())
for name, smkt in (("full 2019-2026", sigma_m),
                   ("last 24 months", float(m.tail(24).std())),
                   ("excl 2022", float(m[m.index.year != 2022].std()))):
    w = 0.0365 / smkt
    print(f"{name:16s}: sigma_m={smkt*100:5.2f}%  -> max invested w={w*100:5.1f}% "
          f"(notional {250000*w:,.0f} RUB)")
