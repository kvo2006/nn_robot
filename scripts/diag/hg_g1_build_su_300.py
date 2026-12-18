"""G1 S_U data prep — build the 300-name hourly cache from the 1m leak.

For every name in the 1m leak ``data/raw/moex_shares/RUN-20261207-224128-ca68936/candles``,
build the hourly OHLCV + PIT half-spread via ``hg_hourly.hourly_from_1m`` (day <= VAL_END).
Names failing QA (< 500 hourly bars) are skipped and reported.  Cache is written to
``.tmp/hg_hourly_300.parquet`` (project-local, gitignored) for G1 screen S_U.

Deterministic and CPU-only.  ``test`` (>= VAL_END) is never read (asserted in the builder).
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

from nn_robot.data import hg_hourly  # noqa: E402

CANDLES_ROOT = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
OUT = ROOT / ".tmp" / "hg_hourly_300.parquet"


def main() -> int:
    t0 = time.time()
    secids = sorted(
        p.name for p in CANDLES_ROOT.iterdir()
        if p.is_dir() and (p / "1m.parquet").exists())
    frames = []
    failed: dict[str, str] = {}
    for i, sid in enumerate(secids):
        try:
            g = hg_hourly.hourly_from_1m(sid, CANDLES_ROOT)
        except Exception as exc:  # noqa: BLE001
            failed[sid] = f"{type(exc).__name__}: {exc}"
            continue
        frames.append(g)
        if (i + 1) % 50 == 0:
            print(f"[{i+1}/{len(secids)}] ok={len(frames)} failed={len(failed)}", flush=True)
    if not frames:
        print(json.dumps({"ok": False, "reason": "no name survived QA",
                          "failed": failed}, ensure_ascii=False, indent=2))
        return 1
    out = pd.concat(frames, ignore_index=True)
    max_day = out["day"].max()
    assert max_day <= pd.Timestamp(hg_hourly.VAL_END), f"test leak: {max_day}"
    out.to_parquet(OUT, index=False)
    print(json.dumps({
        "ok": True, "names_ok": len(frames), "names_failed": len(failed),
        "failed": failed,
        "rows": int(len(out)),
        "days": int(out["day"].nunique()),
        "period": [str(out["day"].min().date()), str(out["day"].max().date())],
        "out": str(OUT),
        "timing_s": round(time.time() - t0, 1),
    }, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
