"""Read-only analysis of the T-Invest account operations history.

Goals (all numbers the plan is currently missing):
  1. actual commission RATE on stock trades (0.30 % "Investor" vs 0.05 % "Trader");
  2. SHORT episodes: reconstruct per-instrument position from BUY/SELL;
  3. borrowing cost: OPERATION_TYPE_MARGIN_FEE during short episodes ->
     implied annualised rate on the borrowed notional;
  4. service fee 390 RUB/month evidence.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from nn_robot.data.tinkoff_rest import TinkoffRestClient

cli = TinkoffRestClient()
acc = cli._account_id
print("account:", acc)
FROM = "2023-01-01T00:00:00Z"
TO = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
resp = cli._request("POST", "OperationsService/GetOperations",
                    body={"accountId": acc, "from": FROM, "to": TO,
                          "state": "OPERATION_STATE_EXECUTED"})
ops = (resp or {}).get("operations") or []
print(f"operations: {len(ops)}")
if not ops:
    raise SystemExit("no operations in range")


def money(v, key="units", nano_key="nano"):
    if isinstance(v, dict):
        return float(v.get(key) or 0) + float(v.get(nano_key) or 0) / 1e9
    return float(v or 0)


rows = []
for o in ops:
    rows.append({
        "date": o.get("date"),
        "type": o.get("operationType"),
        "name": o.get("name"),
        "payment": money(o.get("payment")),
        "price": money(o.get("price")),
        "qty": float(o.get("quantity") or 0),
        "commission": money(o.get("commission")),
        "figi": o.get("figi"),
        "instrument": o.get("instrumentUid"),
        "currency": o.get("currency"),
    })
df = pd.DataFrame(rows)
df["dt"] = pd.to_datetime(df["date"], errors="coerce", utc=True)
df = df.sort_values("dt").reset_index(drop=True)
print("range:", df["dt"].min(), "..", df["dt"].max())
print("\nby operationType:")
g = df.groupby("type").agg(n=("type", "size"), pay=("payment", "sum"),
                           comm=("commission", "sum"))
print(g.sort_values("n", ascending=False).to_string(float_format=lambda x: f"{x:,.2f}"))

print("\n=== attribution: BROKER_FEE -> preceding trade ===")
df["is_fut"] = df["figi"].fillna("").str.startswith("FUT")
trades = df[df["type"].isin(["OPERATION_TYPE_BUY", "OPERATION_TYPE_SELL"])].copy()
fees = df[df["type"] == "OPERATION_TYPE_BROKER_FEE"].copy()
print(f"trades: {len(trades)} (fut {int(trades['is_fut'].sum())}, "
      f"share {int((~trades['is_fut']).sum())}); broker_fee ops: {len(fees)}")
attr = []
for f in fees.itertuples():
    prev = trades[(trades["dt"] <= f.dt) & (trades["dt"] >= f.dt - pd.Timedelta("20min"))]
    if prev.empty:
        continue
    t = prev.iloc[-1]
    attr.append({"fee_dt": f.dt, "fee": -f.payment, "share": not t["is_fut"],
                 "notional": abs(t["payment"]), "ttype": t["type"]})
a = pd.DataFrame(attr)
print(f"attributed: {len(a)}/{len(fees)}; unattributed fee total: "
      f"{fees['payment'].sum() + (-a['fee']).sum() if len(a) else fees['payment'].sum():,.2f}")
for kind, sub in (("SHARES", a[a["share"]]), ("FUTURES", a[~a["share"]])):
    if not len(sub):
        continue
    sub = sub[sub["notional"] > 0].copy()
    sub["rate_pct"] = 100 * sub["fee"] / sub["notional"]
    print(f"{kind}: n={len(sub)}, fee={sub['fee'].sum():,.2f} ₽, "
          f"notional={sub['notional'].sum():,.2f} ₽, "
          f"rate median {sub['rate_pct'].median():.4f}% "
          f"p10 {sub['rate_pct'].quantile(.1):.4f}% p90 {sub['rate_pct'].quantile(.9):.4f}%")

print("\n=== short episodes (shares only) ===")
sh_trades = trades[~trades["is_fut"]].sort_values("dt")
pos: dict[str, float] = {}
episodes, open_short = [], {}
for t in sh_trades.itertuples():
    key = t.figi or t.instrument
    q = t.qty if t.type == "OPERATION_TYPE_BUY" else -t.qty
    pos[key] = pos.get(key, 0.0) + q
    if pos[key] < 0 and key not in open_short:
        open_short[key] = {"start": t.dt, "min": pos[key], "px": t.price}
    elif pos[key] >= 0 and key in open_short:
        e = open_short.pop(key)
        episodes.append({"figi": key, "start": e["start"], "end": t.dt,
                         "days": (t.dt - e["start"]).total_seconds() / 86400,
                         "min_pos": e["min"], "px": e["px"]})
for k, e in open_short.items():
    episodes.append({"figi": k, "start": e["start"], "end": pd.NaT, "days": np.nan,
                     "min_pos": e["min"], "px": e["px"]})
ep = pd.DataFrame(episodes)
print(f"short episodes: {len(ep)}; instruments: {ep['figi'].nunique() if len(ep) else 0}")
if len(ep):
    print(ep.to_string(index=False, max_rows=15))

print("\n=== MARGIN_FEE (borrow cost) ===")
mf = df[df["type"] == "OPERATION_TYPE_MARGIN_FEE"].copy()
print(mf[["dt", "payment", "name", "currency"]].to_string(index=False))
for r in mf.itertuples():
    live = [e for e in episodes
            if e["start"] <= r.dt and (pd.isna(e["end"]) or r.dt <= e["end"])]
    print(f"  {r.dt}: fee {-r.payment:.2f} ₽; open shorts at that moment: "
          f"{[(e['figi'], round(e['min_pos'],1), e['px']) for e in live]}")

print("\n=== service fee / tariff evidence ===")
sf = df[df["type"].isin(["OPERATION_TYPE_SERVICE_FEE", "OPERATION_TYPE_OTHER_FEE"])]
print(f"service-fee operations: {len(sf)}; inputs: "
      f"{int((df['type'] == 'OPERATION_TYPE_INPUT').sum())} "
      f"(total {df.loc[df['type'] == 'OPERATION_TYPE_INPUT', 'payment'].sum():,.2f} ₽)")
print("last 5 operations:")
print(df.tail(5)[["dt", "type", "payment", "qty", "price", "figi"]].to_string(index=False))

