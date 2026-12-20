"""HH-P0 / A — потолок канонического судьи с oracle-скором (probe, не гейт, CPU).

Воспроизводит таблицу A отчёта reports/hh-p0-20261220.md: `judge_rollout_hourly`
(k=5, delay 7, plan+guards, 7.25 бп/сторона) на скоре «идеальное будущее»
(fwd 8/24 own-bar return) и на random-скоре, при разных trail/tp/drift/guards.
Объект: hourly 153u, 2019-01-03…2025-04-23 (`test` не читается)."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nn_robot.signal import hg_portfolio_metrics as jm  # noqa: E402
from nn_robot.signal import hg_hourly_judge as hj  # noqa: E402
from nn_robot.data.hg_d0_stats import forward_own_returns  # noqa: E402

h = pd.read_parquet(ROOT / ".tmp/hg_hourly_300.parquet")
panel = hj.build_hourly_panels(h)
ent = pd.read_parquet(ROOT / ".tmp/hg_hourly_entry_300.parquet")
daily = jm.build_daily_panels(h)
allow = np.zeros(panel.n, dtype=bool)
rank_map = {d: i for i, d in enumerate(sorted(set(int(x) for x in panel.day_idx)))}
for s in range(panel.n):
    allow[s] = bool(daily.allow_both[rank_map[int(panel.day_idx[s])]])


def roll(score, *, trail=0.08, tp=0.20, drift=30.0, guards=True, k=5, allow_arr=None):
    return hj.judge_rollout_hourly(panel, score, ent, k=k, trail=trail, tp=tp,
                                   delay_min=7, allow=allow if allow_arr is None else allow_arr,
                                   sizing="plan", guards=guards, drift_bp=drift)


def show(tag, res):
    m = res.metrics
    tr = pd.DataFrame(res.trades, columns=["r", "hours", "reason"]) if res.trades \
        else pd.DataFrame(columns=["r", "hours", "reason"])
    print(f"{tag:44s} mean {m['monthly_mean_pct']:7.3f} p5 {m['monthly_p5_pct']:7.2f} "
          f"worst {m['monthly_worst_pct']:7.2f} dd {m['max_drawdown_pct']:7.2f} "
          f"tr/mo {m['trades_per_month']:6.2f} hold {m['avg_hold_hours']} "
          f"att {res.n_attempts:6d} driftrej {res.n_drift_rejected:6d} "
          f"entered {res.n_entered:5d} defh {res.defensive_hours:5d} "
          f"dstop {res.daily_stop_hours:4d} mix {dict(m['exit_mix'])}")
    return m


t0 = time.time()
fwd8 = forward_own_returns(panel.close, 8)
Sc8 = pd.DataFrame(fwd8, index=panel.hidx, columns=panel.secids)
fwd24 = forward_own_returns(panel.close, 24)
Sc24 = pd.DataFrame(fwd24, index=panel.hidx, columns=panel.secids)
rng = np.random.default_rng(20261220)
Srand = pd.DataFrame(np.where(np.isfinite(panel.close), rng.normal(size=panel.close.shape), np.nan),
                     index=panel.hidx, columns=panel.secids)

show("oracle H8 canonical (8/20, drift30)", roll(Sc8))
show("oracle H8 drift 300bp", roll(Sc8, drift=300.0))
show("oracle H8 trail2 tp4", roll(Sc8, trail=0.02, tp=0.04))
show("oracle H8 trail3 tp6", roll(Sc8, trail=0.03, tp=0.06))
show("oracle H8 trail5 tp10", roll(Sc8, trail=0.05, tp=0.10))
show("oracle H8 trail2 tp4 + drift300", roll(Sc8, trail=0.02, tp=0.04, drift=300.0))
show("oracle H8 trail2 tp4 noguards", roll(Sc8, trail=0.02, tp=0.04, guards=False))
show("oracle H8 canon noguards", roll(Sc8, guards=False))
show("oracle H24 canon", roll(Sc24))
show("random canon", roll(Srand))
show("random trail2 tp4", roll(Srand, trail=0.02, tp=0.04))
print("elapsed", round(time.time() - t0, 1))

