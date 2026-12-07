"""Probe (read-only): are there alternative sources for VOLUME / ruble turnover /
trade prints for MOEX FORTS, given that ISS 1m candles return value=0?

Checks (project CA bundle, verify=True):
  A. ISS candles 1m vs 10m vs daily: is `value` populated at other intervals?
  B. ISS current trades   /engines/futures/markets/forts/securities/<S>/trades.json
  C. ISS history trades   /iss/history/engines/futures/markets/forts/securities/<S>/trades.json
  D. ISS forts statistics (if any)
  E. MOEX FTP /pub/FORTS listing (anonymous order log / trades archives)

Prints status, columns and a couple of rows per endpoint. Nothing is written.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

from nn_robot.data.transport import make_ssl_context

CTX = make_ssl_context()
SEC = "SiZ5"
DAY = ("2025-11-10", "2025-11-11")
URLS = [
    ("A candles 1m", f"https://iss.moex.com/iss/engines/futures/markets/forts/"
                     f"securities/{SEC}/candles.json?from={DAY[0]}&till={DAY[1]}&interval=1"),
    ("A candles 10m", f"https://iss.moex.com/iss/engines/futures/markets/forts/"
                      f"securities/{SEC}/candles.json?from={DAY[0]}&till={DAY[1]}&interval=10"),
    ("A candles daily", f"https://iss.moex.com/iss/engines/futures/markets/forts/"
                        f"securities/{SEC}/candles.json?from={DAY[0]}&till={DAY[1]}&interval=24"),
    ("A2 stock 1m (sanity)", "https://iss.moex.com/iss/engines/stock/markets/shares/"
                             "securities/SBER/candles.json?from=2025-11-10&till=2025-11-11&interval=1"),
    ("B trades current", f"https://iss.moex.com/iss/engines/futures/markets/forts/"
                         f"securities/{SEC}/trades.json"),
    ("C trades history", f"https://iss.moex.com/iss/history/engines/futures/markets/forts/"
                         f"securities/{SEC}/trades.json?from={DAY[0]}&till={DAY[0]}"),
    ("D forts statistics", "https://iss.moex.com/iss/statistics/engines/futures/markets/"
                           f"forts/securities.json?date={DAY[0]}"),
    ("E ftp FORTS root", "https://ftp.moex.com/pub/FORTS/"),
    ("E2 ftp FORTS historical", "https://ftp.moex.com/pub/FORTS/historical/2025/"),
]


def get(url: str) -> tuple[int, str]:
    req = urllib.request.Request(url, headers={"User-Agent": "nn_robot-research"})
    try:
        with urllib.request.urlopen(req, context=CTX, timeout=30) as r:
            raw = r.read()
            return r.status, raw.decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, ""
    except Exception as e:  # noqa: BLE001
        return -1, repr(e)


for name, url in URLS:
    code, body = get(url)
    print(f"\n=== {name} -> HTTP {code}  ({len(body)} chars)")
    if code != 200:
        if body:
            print("   ", body[:200])
        continue
    if name.startswith("E"):
        hrefs = [h for h in body.split('"') if h and ("/" in h)]
        print("   listing sample:", hrefs[:12])
        continue
    try:
        js = json.loads(body)
    except Exception:  # noqa: BLE001
        print("   non-json body:", body[:200])
        continue
    for k, v in js.items():
        if not isinstance(v, dict) or "columns" not in v:
            continue
        cols, data = v["columns"], v.get("data") or []
        print(f"   block {k!r}: cols={cols} rows={len(data)}")
        for row in data[:2]:
            print("     ", dict(zip(cols, row)))
        if "value" in cols:
            val_i, vol_i = cols.index("value"), cols.index("volume")
            nz = sum(1 for r in data if r[val_i])
            print(f"     value != 0: {nz}/{len(data)}  "
                  f"sum(volume)={sum((r[vol_i] or 0) for r in data)}  "
                  f"sum(value)={sum((r[val_i] or 0) for r in data)}")
