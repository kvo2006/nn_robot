"""Probe (read-only): which liquid TQBR names are shortable on T-Invest?

Owner passed the T-Invest tests (margin/short/derivatives) => the cross-section
can be two-sided. The number that matters is the size of the SHORTABLE liquid
universe: T-Invest InstrumentsService/Shares carries shortEnabledFlag.

Joins with the ISS TQBR liquidity snapshot (turnover >= 50M RUB) by ticker.
"""
from __future__ import annotations

import json
import urllib.request

import pandas as pd

from nn_robot.data.tinkoff_rest import TinkoffRestClient
from nn_robot.data.transport import make_ssl_context

cli = TinkoffRestClient()
resp = cli._request("POST", "InstrumentsService/Shares",
                    body={"instrumentStatus": "INSTRUMENT_STATUS_BASE"})
shares = pd.DataFrame((resp or {}).get("instruments", []))
print(f"T-Invest shares returned: {len(shares)}")
tqbr = shares[shares["classCode"] == "TQBR"].copy()
print(f"TQBR shares: {len(tqbr)}")
print(f"shortEnabledFlag=True (TQBR): {int(tqbr['shortEnabledFlag'].sum())}")
print(f"apiTradeAvailable (TQBR): {int(tqbr['apiTradeAvailableFlag'].sum())}")
print(f"forQualInvestorFlag=True (TQBR): {int(tqbr['forQualInvestorFlag'].sum())}")
req = tqbr["requiredTests"].map(lambda v: len(v) if isinstance(v, list) else 0)
print(f"instruments requiring tests (TQBR): {int((req > 0).sum())}")

ctx = make_ssl_context()
iss = ("https://iss.moex.com/iss/engines/stock/markets/shares/boards/"
       "TQBR/securities.json?iss.only=securities,marketdata&iss.meta=off")
with urllib.request.urlopen(urllib.request.Request(iss, headers={"User-Agent": "nn_robot"}),
                            context=ctx, timeout=30) as r:
    js = json.load(r)
sec = pd.DataFrame(js["securities"]["data"], columns=js["securities"]["columns"])
md = pd.DataFrame(js["marketdata"]["data"], columns=js["marketdata"]["columns"])
df = sec.merge(md[["SECID", "VALTODAY"]], on="SECID", how="left")
df["valtoday"] = pd.to_numeric(df["VALTODAY"], errors="coerce")
liq = set(df.loc[df["valtoday"] >= 50e6, "SECID"])

tqbr["in_liquid"] = tqbr["ticker"].isin(liq)
both = tqbr[tqbr["in_liquid"]].copy()
print(f"\nliquid TQBR (turnover>=50M): {len(liq)}")
print(f"matched in T-Invest: {len(both)}")
print(f"of them forQualInvestorFlag=True: {int(both['forQualInvestorFlag'].sum())}")
nq = both[~both["forQualInvestorFlag"]]
print(f"NON-qual eligible (after excluding qual-only): {len(nq)}")
print(f"  shortable among them: {int(nq['shortEnabledFlag'].sum())}")
print(f"  long-only among them: {int((~nq['shortEnabledFlag']).sum())}")
print("  qual-only excluded:", sorted(both.loc[both['forQualInvestorFlag'], 'ticker'])[:25])
print("  shortable (non-qual):", sorted(nq.loc[nq['shortEnabledFlag'], 'ticker'])[:45])


