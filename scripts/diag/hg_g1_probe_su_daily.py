"""Probe: build_daily_panels + build_hourly_panels on the 153-name S_U cache."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nn_robot.signal import hg_portfolio_metrics as jm          # noqa: E402
from nn_robot.signal import hg_hourly_judge as hj               # noqa: E402

h = jm.load_hourly(ROOT / ".tmp/hg_hourly_300.parquet")
p = jm.build_daily_panels(h)
print("daily OK n_days=", p.n, "m=", p.m,
      "signals=", sorted(p.signals.keys()),
      "allow_both_share=", round(float(p.allow_both.mean()), 3))
q = hj.build_hourly_panels(h)
print("hourly OK n_slots=", q.n, "m=", q.m,
      "hbp_len=", len(q.hbp), "val_end_day_ok=",
      pd_max_day := str(max(q.slot_day)) <= "2025-04-23")
