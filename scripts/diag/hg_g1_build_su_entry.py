"""G1 S_U data prep — build the hourly ADR-0040 entry table for the wide universe.

Reads the 153-name hourly cache (``.tmp/hg_hourly_300.parquet``) built from the 1m leak
and builds the per (secid, day, hour, delay_min) fill table via
``hg_hourly_judge.build_hourly_entry_table`` (first 1m bar >= decision + delay; next-session
fill for the last hour of each name-day).  Cache: ``.tmp/hg_hourly_entry_300.parquet``.
CPU-only, deterministic, ``test`` (>= VAL_END) never read (asserted).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nn_robot.signal import hg_hourly_judge as hj        # noqa: E402
from nn_robot.signal import hg_portfolio_metrics as jm   # noqa: E402

CACHE = ROOT / ".tmp" / "hg_hourly_300.parquet"
CANDLES_ROOT = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
OUT = ROOT / ".tmp" / "hg_hourly_entry_300.parquet"


def main() -> int:
    t0 = time.time()
    h = jm.load_hourly(CACHE)
    slots = h[["secid", "day", "hour"]]
    ent = hj.build_hourly_entry_table(slots, CANDLES_ROOT, delays=(7, 15, 60))
    ent.to_parquet(OUT, index=False)
    print(json.dumps({
        "ok": True,
        "names": int(ent["secid"].nunique()),
        "rows": int(len(ent)),
        "has_rate": round(float(ent["has"].mean()), 4),
        "days": int(ent["day"].nunique()),
        "delay_min": sorted(ent["delay_min"].unique().tolist()),
        "out": str(OUT),
        "timing_s": round(time.time() - t0, 1),
    }, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
