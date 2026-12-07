"""Recheck (read-only) of every number claimed in the 'two-sided corridor' step.

Independent routes:
  A. T-Invest InstrumentsService/Shares  -> per-class counts, qual/short flags,
     spot-check of specific tickers (SBER, GAZP, LKOH, PLZL, OZON, POSI, T).
  B. ISS TQBR snapshot -> liquid set (turnover>=50M), lot costs, matched/missing.
  C. IMOEX -> monthly sigma by two independent methods.
  D. tbank.ru/invest/tariffs -> exact lines with 0,04/0,05/390 near 'Трейдер'.
"""
from __future__ import annotations

import json
import re
import urllib.request

import numpy as np
import pandas as pd

from nn_robot.data.tinkoff_rest import TinkoffRestClient
from nn_robot.data.transport import make_ssl_context

ctx = make_ssl_context()
cli = TinkoffRestClient()
resp = cli._request("POST", "InstrumentsService/Shares",
                    body={"instrumentStatus": "INSTRUMENT_STATUS_BASE"})
sh = pd.DataFrame((resp or {}).get("instruments", []))
print(f"[A] shares returned: {len(sh)}")
print("[A] by classCode (top):",
      sh["classCode"].value_counts().head(5).to_dict())
tq = sh[sh["classCode"] == "TQBR"].copy()
print(f"[A] TQBR: {len(tq)}; uniq tickers: {tq['ticker'].nunique()}; "
      f"short={int(tq['shortEnabledFlag'].sum())}; "
      f"qual={int(tq['forQualInvestorFlag'].sum())}; "
      f"apiTrade={int(tq['apiTradeAvailableFlag'].sum())}")
print("[A] qual-flag dtype:", tq["forQualInvestorFlag"].dtype,
      "values:", tq["forQualInvestorFlag"].value_counts().to_dict())
cols = ["ticker", "shortEnabledFlag", "forQualInvestorFlag", "lot", "tradingStatus"]
spot = tq[tq["ticker"].isin(["SBER", "GAZP", "LKOH", "PLZL", "OZON", "POSI", "T", "MTSS", "MOEX"])]
print("[A] spot-check:\n", spot[cols].to_string(index=False))

iss = ("https://iss.moex.com/iss/engines/stock/markets/shares/boards/"
       "TQBR/securities.json?iss.only=securities,marketdata&iss.meta=off")
with urllib.request.urlopen(urllib.request.Request(iss, headers={"User-Agent": "nn"}),
                            context=ctx, timeout=30) as r:
    js = json.load(r)
sec = pd.DataFrame(js["securities"]["data"], columns=js["securities"]["columns"])
md = pd.DataFrame(js["marketdata"]["data"], columns=js["marketdata"]["columns"])
df = sec.merge(md[["SECID", "VALTODAY"]], on="SECID", how="left")
df["val"] = pd.to_numeric(df["VALTODAY"], errors="coerce")
df["price"] = pd.to_numeric(df["PREVPRICE"], errors="coerce")
df["lot"] = pd.to_numeric(df["LOTSIZE"], errors="coerce")
df["lot_cost"] = df["price"] * df["lot"]
print(f"\n[B] ISS TQBR rows: {len(df)}; turnover>=50M: {int((df['val'] >= 50e6).sum())}")
top = df[df["val"] >= 50e6].nlargest(8, "lot_cost")[["SECID", "lot_cost", "val"]]
print("[B] top lot costs among liquid:\n", top.to_string(index=False))
liq = set(df.loc[df["val"] >= 50e6, "SECID"])
matched = tq[tq["ticker"].isin(liq)]
print(f"[B] matched in T-Invest: {len(matched)}; shortable: "
      f"{int(matched['shortEnabledFlag'].sum())}; "
      f"qual-only among matched: {int(matched['forQualInvestorFlag'].sum())}")
missing = sorted(liq - set(tq["ticker"]))
print(f"[B] liquid ISS names absent from T-Invest shares: {len(missing)} -> {missing[:12]}")

base = ("https://iss.moex.com/iss/history/engines/stock/markets/index/"
        "securities/IMOEX.json?from=2018-12-01&till=2026-12-01")
rows, start = [], 0
while True:
    with urllib.request.urlopen(urllib.request.Request(f"{base}&start={start}&iss.meta=off",
                                                       headers={"User-Agent": "nn"}),
                                context=ctx, timeout=40) as r:
        b = json.load(r)["history"]
    d = b.get("data") or []
    if not d:
        break
    rows.extend(dict(zip(b["columns"], x)) for x in d)
    start += len(d)
    if len(d) < 100:
        break
h = pd.DataFrame(rows)
h["TRADEDATE"] = pd.to_datetime(h["TRADEDATE"])
cl = h.set_index("TRADEDATE")["CLOSE"].astype(float).sort_index()
m1 = cl.resample("ME").last().pct_change().dropna()
m2 = cl.pct_change(21).dropna()          # 21-trading-day returns, non-overlapping-ish
print(f"\n[C] IMOEX n={len(cl)}: monthly sigma(end-of-month) {m1.std()*100:.2f}%, "
      f"21d-return sigma {m2.std()*100:.2f}%; P(month<-3%) EOM {(m1 < -0.03).mean()*100:.1f}%")
