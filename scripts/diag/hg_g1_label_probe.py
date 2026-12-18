"""G1 label threshold design probe (pre-reg data) — hourly quality-label base rates.

For H in {8, 24} own-hour forward horizons, compute the prevalence of
    quality = 1[ fwd_ret >= ret_min  AND  fwd_min_dd >= dd_min ]
on the 40-name hourly panel (union slots, own-bar sequences, entry = close at slot s,
fwd ret = close at own slot s+H, fwd dd = min low of own slots s+1..s+H over entry).
A grid of (ret_min, dd_min) is reported so the G1 pre-reg can freeze thresholds at a
sensible base rate (mirroring H1's frozen 0.2343 q5_8 baseline).  Diagnostic only;
the real gate uses thresholds frozen in TRIALS/OEXP before the G1 canon run.
CPU-only.  ``test`` (>= VAL_END) never read.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nn_robot.signal import hg_portfolio_metrics as jm      # noqa: E402
from nn_robot.signal import hg_hourly_judge as hj           # noqa: E402

HOURLY_CACHE = ROOT / ".tmp/probe_hourly40.parquet"


def own_quality(panel: hj.HourlyPanel, H: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-(slot,name): fwd ret and fwd min-dd over the next H own bars (NaN near tail)."""
    C, L = panel.close, panel.low
    n, m = C.shape
    ret = np.full((n, m), np.nan)
    dmin = np.full((n, m), np.nan)
    for j in range(m):
        col_c = C[:, j]
        col_l = L[:, j]
        own = np.flatnonzero(np.isfinite(col_c))
        if len(own) <= H:
            continue
        for p in range(len(own) - H):
            k = own[p]
            k2 = own[p + H]
            e = col_c[k]
            if not np.isfinite(e) or e <= 0:
                continue
            ret[k, j] = col_c[k2] / e - 1.0
            lows = col_l[own[p + 1:p + H + 1]]
            lows = lows[np.isfinite(lows)]
            if len(lows):
                dmin[k, j] = lows.min() / e - 1.0
    return ret, dmin


def main() -> int:
    h = jm.load_hourly(HOURLY_CACHE)
    panel = hj.build_hourly_panels(h)
    out: dict[str, dict] = {}
    grid_ret = [0.01, 0.015, 0.02, 0.03, 0.05, 0.08]
    grid_dd = [-0.015, -0.02, -0.03, -0.05, -0.08]
    for H in (8, 24):
        ret, dmin = own_quality(panel, H)
        fin = np.isfinite(ret) & np.isfinite(dmin)
        rows = {}
        for r in grid_ret:
            for d in grid_dd:
                cond = fin & (ret >= r) & (dmin >= d)
                prev = float(cond.sum() / max(int(fin.sum()), 1))
                rows[f"r{r:+.3f}/d{d:+.3f}"] = round(prev, 4)
        out[str(H)] = {
            "n_finite": int(fin.sum()),
            "n_total": int(panel.n * panel.m),
            "ret_p50/ret_p90": [round(float(np.nanquantile(ret, q)), 4)
                                for q in (0.50, 0.90)],
            "dd_p10/dd_p50": [round(float(np.nanquantile(dmin, q)), 4)
                              for q in (0.10, 0.50)],
            "prevalence": rows,
        }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
