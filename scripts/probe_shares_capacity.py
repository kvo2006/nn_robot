"""Probe (read-only): tradable universe and fill at equity = 250 000 RUB.

risk/trade = 0.4% * 250 000 = 1 000 RUB
notional per position = risk / stop%      (stop 3/5/10/15 %)
max concurrent (no leverage)  = 250 000 / notional
fill ~ max_concurrent * 21 / hold_days

Lot constraint: one lot must fit the per-position notional, otherwise the name
is untradable at this equity (size floor = 1 lot).
"""
from __future__ import annotations

import json
import urllib.request

import pandas as pd

from nn_robot.data.transport import make_ssl_context

CTX = make_ssl_context()
EQUITY = 250_000.0
RISK = 0.004
URL = ("https://iss.moex.com/iss/engines/stock/markets/shares/boards/"
       "TQBR/securities.json?iss.only=securities,marketdata&iss.meta=off")


def fetch(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "nn_robot-research"})
    with urllib.request.urlopen(req, context=CTX, timeout=30) as r:
        return json.load(r)


js = fetch(URL)
sec = pd.DataFrame(js["securities"]["data"], columns=js["securities"]["columns"])
md = pd.DataFrame(js["marketdata"]["data"], columns=js["marketdata"]["columns"])
df = sec.merge(md[["SECID", "VALTODAY", "NUMTRADES", "LAST", "LCLOSEPRICE"]],
               on="SECID", how="left")
df["price"] = pd.to_numeric(df.get("PREVPRICE"), errors="coerce")
df.loc[df["price"].isna(), "price"] = pd.to_numeric(df["LAST"], errors="coerce")
df["lotsize"] = pd.to_numeric(df["LOTSIZE"], errors="coerce")
df["valtoday"] = pd.to_numeric(df["VALTODAY"], errors="coerce")
df["lot_cost"] = df["price"] * df["lotsize"]
risk_rub = EQUITY * RISK
print(f"equity {EQUITY:,.0f} ₽, risk/trade {risk_rub:,.0f} ₽")
print(f"TQBR names: {len(df)}, with price+lot: {int(df['lot_cost'].notna().sum())}")

print("\n=== capital corridor: risk 1 000 ₽ ===")
rows = []
for stop in (3, 5, 10, 15):
    notional = risk_rub / (stop / 100.0)
    max_pos = EQUITY / notional
    for hold in (5, 10, 20):
        rows.append((stop, notional, max_pos, max_pos * 21.0 / hold, hold))
tab = pd.DataFrame(rows, columns=["stop_%", "notional_₽", "max_pos_no_leverage",
                                  "fill/mo@hold", "hold_d"])
print(tab.to_string(index=False, float_format=lambda x: f"{x:,.1f}"))

print("\n=== how many names are tradable at this equity (1 lot must fit) ===")
for stop in (3, 5, 10, 15):
    notional = risk_rub / (stop / 100.0)
    ok = df[(df["lot_cost"] <= notional) & (df["valtoday"] >= 100e6)]
    print(f"  stop {stop:2d}% -> notional/pos {notional:8,.0f} ₽: "
          f"{len(ok):3d} names with lot<=notional AND turnover>=100M₽")
    if stop == 10:
        top = ok.sort_values("valtoday", ascending=False).head(15)
        print("    top-15 by turnover:",
              ", ".join(f"{r.SECID}({r.lot_cost:,.0f}₽,{r.valtoday/1e6:,.0f}M)"
                        for r in top.itertuples()))

print("\n=== cost per trade in R at 250k (risk 1 000 ₽) ===")
for stop in (3, 5, 10, 15):
    notional = risk_rub / (stop / 100.0)
    for name, comm in (("Investor 0.30%", 0.0030), ("Trader 0.04%", 0.0004)):
        rub = 2 * comm * notional + 0.0010 * notional      # +10 bps slippage
        print(f"  stop {stop:2d}% notional {notional:8,.0f} ₽ {name:14s} "
              f"cost {rub:6,.0f} ₽ = {rub/risk_rub:.3f}R")
