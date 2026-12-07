"""Recheck #2: (D) tariff text, (E) T-Invest instrument status/flags, (F) PLZL price sanity."""
from __future__ import annotations

import json
import re
import urllib.request

import pandas as pd

from nn_robot.data.tinkoff_rest import TinkoffRestClient
from nn_robot.data.transport import make_ssl_context

ctx = make_ssl_context()

print("=== D. tariff page: exact numbers around 0,04 / 0,05 / 390 ===")
u = "https://www.tbank.ru/invest/tariffs/"
html = urllib.request.urlopen(
    urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}),
    context=ctx, timeout=40).read().decode("utf-8", "replace")
txt = re.sub(r"<script.*?</script>|<style.*?</style>", " ", html, flags=re.S | re.I)
txt = re.sub(r"<[^>]+>", "\n", txt).replace("&nbsp;", " ")
lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
seen = set()
for i, ln in enumerate(lines):
    if re.search(r"0,0[45]|390", ln) and ln not in seen:
        seen.add(ln)
        ctx_lines = " | ".join(lines[max(0, i - 1):i + 2])[:260]
        print(f"  {ctx_lines}")

print("\n=== E. T-Invest TQBR status/flags distribution ===")
cli = TinkoffRestClient()
resp = cli._request("POST", "InstrumentsService/Shares",
                    body={"instrumentStatus": "INSTRUMENT_STATUS_BASE"})
sh = pd.DataFrame((resp or {}).get("instruments", []))
tq = sh[sh["classCode"] == "TQBR"]
for col in ("tradingStatus", "buyAvailableFlag", "sellAvailableFlag",
            "apiTradeAvailableFlag", "shortEnabledFlag", "forQualInvestorFlag",
            "liquidityFlag", "divYieldFlag"):
    if col in tq.columns:
        print(f"  {col}: {tq[col].value_counts().to_dict()}")
req = tq["requiredTests"].map(lambda v: len(v) if isinstance(v, list) else 0)
print(f"  requiredTests non-empty: {int((req > 0).sum())}/{len(tq)}; "
      f"examples: {sorted(set(x for v in tq['requiredTests'] if isinstance(v, list) for x in v))[:6]}")

print("\n=== F. PLZL price sanity (ISS) ===")
u = ("https://iss.moex.com/iss/history/engines/stock/markets/shares/securities/"
     "PLZL.json?from=2026-11-25&till=2026-12-07&iss.meta=off")
js = json.load(urllib.request.urlopen(
    urllib.request.Request(u, headers={"User-Agent": "nn"}), context=ctx, timeout=30))
blk = js["history"]
h = pd.DataFrame(blk["data"], columns=blk["columns"])
h = h[h["BOARDID"] == "TQBR"] if "BOARDID" in h else h
print(h[["TRADEDATE", "CLOSE", "VOLUME", "NUMTRADES"]].tail(6).to_string(index=False))
u2 = ("https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/"
      "securities/PLZL.json?iss.only=securities&iss.meta=off")
js2 = json.load(urllib.request.urlopen(
    urllib.request.Request(u2, headers={"User-Agent": "nn"}), context=ctx, timeout=30))
s = dict(zip(js2["securities"]["columns"], js2["securities"]["data"][0]))
print({k: s.get(k) for k in ("SECID", "PREVPRICE", "LOTSIZE", "ISSUECAPITALIZATION",
                             "PREVLEGALCLOSEPRICE", "FACEVALUE")})
