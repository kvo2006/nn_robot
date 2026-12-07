"""Probe (read-only): what do ISS stock data actually give — ruble turnover in
1m candles, daily history fields, available depth, and the size of the liquid
universe (breadth = statistical power = fill).

Also prints a first-order cost table: c_R = (2*comm + slip) / stop% for the
two T-Invest stock tariffs (0.30% "Investor" per side as measured in the
account history, 0.04% "Trader") and typical stock stop widths.
"""
from __future__ import annotations

import json
import urllib.request

from nn_robot.data.transport import make_ssl_context

CTX = make_ssl_context()


def get(url: str) -> tuple[int, dict | None]:
    req = urllib.request.Request(url, headers={"User-Agent": "nn_robot-research"})
    try:
        with urllib.request.urlopen(req, context=CTX, timeout=30) as r:
            return r.status, json.load(r)
    except Exception as e:  # noqa: BLE001
        return -1, {"error": repr(e)}


def block(js: dict, name: str) -> tuple[list[str], list[list]]:
    blk = js.get(name) or {}
    return blk.get("columns") or [], blk.get("data") or []


print("=== 1. stock candles: is `value` populated? ===")
for day, iv in (("2019-01-10", 1), ("2019-01-10", 24), ("2024-01-10", 1),
                ("2026-11-10", 1)):
    u = ("https://iss.moex.com/iss/engines/stock/markets/shares/securities/SBER/"
         f"candles.json?from={day}&till={day}&interval={iv}")
    code, js = get(u)
    if code != 200 or "error" in (js or {}):
        print(f"  {day} iv={iv}: HTTP {code} {str(js)[:120]}")
        continue
    cols, data = block(js, "candles")
    vi, vv = cols.index("value"), cols.index("volume")
    nz = sum(1 for r in data if r[vi])
    print(f"  {day} iv={iv:2d}: rows={len(data):4d} value!=0 {nz}/{len(data)} "
          f"sum(value)={sum((r[vi] or 0) for r in data):,.0f} "
          f"sum(volume)={sum((r[vv] or 0) for r in data):,.0f}")

print("\n=== 2. stock daily history fields ===")
u = ("https://iss.moex.com/iss/history/engines/stock/markets/shares/securities/"
     "SBER.json?from=2024-01-10&till=2024-01-10")
code, js = get(u)
if code == 200:
    cols, data = block(js, "history")
    print("  cols:", cols)
    if data:
        print("  row:", dict(zip(cols, data[0])))

print("\n=== 3. liquid universe size (TQBR board) ===")
u = ("https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/"
     "securities.json?iss.meta=off")
code, js = get(u)
if code == 200:
    cols, data = block(js, "securities")
    li = cols.index("LOTSIZE") if "LOTSIZE" in cols else None
    print(f"  TQBR securities: {len(data)} (cols {len(cols)})")

print("\n=== 4. cost in R: c_R = (2*comm + slip_bps) / stop% ===")
print("  tariff      stop 3%   stop 5%   stop 10%  stop 15%")
for name, comm_pct in (("Investor 0.30%/side", 0.30), ("Trader 0.04%/side", 0.04)):
    row = []
    for stop in (3, 5, 10, 15):
        c = (2 * comm_pct + 0.10) / stop      # +5 bps slippage per side
        row.append(f"{c:9.3f}")
    print(f"  {name:20s}" + "".join(row))
