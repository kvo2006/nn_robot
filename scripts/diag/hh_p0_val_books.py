"""HH-P0 / D2 — портфельные книги val под harness horizon-exit (signed top-5).

Probe (не гейт, CPU): читает .tmp/hh_p0_S_all.npy (rank-pct LGBM, все признаки) и
.tmp/hh_p0_S_nodiv.npy (без дивидендных признаков), прогоняет harness horizon-exit
(SL x, TP=2xSL, time-exit H, guards, k=5, вес 20 % NAV) на окне val
(2024-06-04…2025-04-23) + random-контроль. Воспроизводит книги таблицы D
отчёта reports/hh-p0-20261220.md. `test` не читается."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from nn_robot.signal import hg_hourly_judge as hj  # noqa: E402
from nn_robot.data.hg_d0_stats import forward_own_returns  # noqa: E402

h = pd.read_parquet(ROOT / ".tmp/hg_hourly_300.parquet")
panel = hj.build_hourly_panels(h)
ent = pd.read_parquet(ROOT / ".tmp/hg_hourly_entry_300.parquet")
C, Hi, Lo, Op, Val = panel.close, panel.high, panel.low, panel.open, panel.valid
n, m = C.shape
COST = 7.25 / 1e4
warm = int(np.searchsorted(panel.day_idx, 60, side="left"))
ep = {}
for r in ent[ent["delay_min"] == 7].itertuples(index=False):
    if bool(r.has):
        ep[(r.secid, r.day, r.hour)] = float(r.entry_open)
secids = panel.secids


def sim(S, SD, *, sl=0.015, tp_mult=2.0, Hh=8, k=5, guards=True, warmup=warm):
    tp = sl * tp_mult
    cash = 1.0
    pos = {}
    eq = np.full(n, np.nan)
    trades = []
    day_start = 1.0
    prev_day = None
    day_stop = False
    day_cash = False
    def_hours = 0
    defensive = False
    month_start = 1.0
    cur_month = None
    day_close = {}
    for s in range(warmup, n - 1):
        d = int(panel.day_idx[s])
        for col in list(pos.keys()):
            p = pos[col]
            if s - p["s0"] < 1:
                continue
            lo, hi, cl = Lo[s, col], Hi[s, col], C[s, col]
            if not (np.isfinite(lo) and np.isfinite(hi)):
                continue
            sd = p["sd"]
            x = None
            if sd == 1:
                if lo <= p["level"]:
                    x, why = p["level"], "sl"
                elif hi >= p["tp"]:
                    x, why = p["tp"], "tp"
                elif s - p["s0"] >= Hh:
                    x, why = cl, "time"
            else:
                if hi >= p["level"]:
                    x, why = p["level"], "sl"
                elif lo <= p["tp"]:
                    x, why = p["tp"], "tp"
                elif s - p["s0"] >= Hh:
                    x, why = cl, "time"
            if x is None or not np.isfinite(x):
                continue
            gross = p["units"] * x
            fee = gross * COST
            if sd == 1:
                cash += gross - fee
            else:
                cash -= gross + fee
            r = (x / p["entry"] - 1.0) if sd == 1 else (p["entry"] / x - 1.0)
            trades.append((r, s - p["s0"], why))
            del pos[col]
        nav = cash
        for col, p in pos.items():
            px = C[s, col] if np.isfinite(C[s, col]) else p["entry"]
            nav += p["units"] * (px if p["sd"] == 1 else -px)
        eq[s] = nav
        if prev_day is not None and d != prev_day:
            day_close[prev_day] = eq[s - 1]
            day_start = eq[s - 1] if np.isfinite(eq[s - 1]) else cash
            day_stop = False
            day_cash = False
        prev_day = d
        mk = panel.hidx[s].to_period("M")
        if mk != cur_month:
            cur_month = mk
            month_start = eq[s - 1] if np.isfinite(eq[s - 1]) else cash
        if guards:
            mtd = nav / month_start - 1.0
            recent = [day_close[x] for x in range(d - 21, d) if x in day_close]
            recent.append(nav)
            dd21 = nav / max(max(recent), 1e-12) - 1.0
            trig = (mtd <= -0.03) or (dd21 <= -0.03)
            if trig:
                defensive = True
            elif defensive:
                defensive = False
            if defensive:
                def_hours += 1
            if nav <= day_start * (1 - 0.03):
                day_cash = True
            elif nav <= day_start * (1 - 0.02):
                day_stop = True
            if day_cash and pos:
                for col in list(pos.keys()):
                    p = pos[col]
                    x = C[s, col]
                    if not np.isfinite(x):
                        continue
                    gross = p["units"] * x
                    fee = gross * COST
                    if p["sd"] == 1:
                        cash += gross - fee
                    else:
                        cash -= gross + fee
                    trades.append(((x / p["entry"] - 1.0) if p["sd"] == 1 else (p["entry"] / x - 1.0),
                                   s - p["s0"], "dstop"))
                    del pos[col]
                eq[s] = cash
                nav = cash
        allowed = (not defensive) and (not day_stop) and (not day_cash)
        if allowed and len(pos) < k:
            row = S[s]
            fin = np.isfinite(row) & np.isfinite(C[s])
            idx = np.flatnonzero(fin)
            if len(idx) < 10:
                continue
            mu = float(np.mean(row[idx]))
            order = idx[np.argsort(-np.abs(row[idx] - mu), kind="stable")]
            for col in order:
                if len(pos) >= k:
                    break
                if col in pos:
                    continue
                fill = ep.get((secids[col], panel.slot_day[s], int(panel.slot_hour[s])))
                if fill is None:
                    continue
                w = nav / k
                if cash < w * (1 + COST):
                    break
                sd = int(np.sign(row[col] - mu))
                if sd == 0:
                    continue
                units = w / fill
                fee = w * COST
                if sd == 1:
                    cash -= w + fee
                    lvl, tpl = fill * (1 - sl), fill * (1 + tp)
                else:
                    cash += w - fee
                    lvl, tpl = fill * (1 + sl), fill * (1 - tp)
                pos[col] = dict(entry=fill, units=units, s0=s, level=lvl, tp=tpl, sd=sd)
        eq[s] = cash
        for col, p in pos.items():
            px = C[s, col] if np.isfinite(C[s, col]) else p["entry"]
            eq[s] += p["units"] * (px if p["sd"] == 1 else -px)
    s_eq = pd.Series(eq, index=panel.hidx).dropna()
    mret = s_eq.resample("ME").last().pct_change().dropna()
    dd = (s_eq / s_eq.cummax() - 1).min()
    tr = pd.DataFrame(trades, columns=["r", "hh", "why"])
    return dict(mean=round(float(mret.mean() * 100), 3), p5=round(float(mret.quantile(0.05) * 100), 2),
                worst=round(float(mret.min() * 100), 2), dd=round(float(dd * 100), 2),
                tr_mo=round(len(tr) / max(len(mret), 1), 1),
                ev_bp=round(float(tr["r"].mean() * 1e4), 1) if len(tr) else None,
                hold=round(float(tr["hh"].mean()), 1) if len(tr) else None,
                mix={k2: int(v) for k2, v in tr["why"].value_counts().items()} if len(tr) else {},
                defh=def_hours)


warm = 16627          # first slot row of val (2024-06-04)
Sv = np.load(ROOT / ".tmp/hh_p0_S_all.npy")
pos_side = np.where(np.isfinite(C), 1, 0)
rng = np.random.default_rng(3)
Srand = np.where(np.isfinite(C), rng.normal(size=C.shape), np.nan)

import time
t0 = time.time()
kv = dict(warmup=warm)
print("model   sl1.5 tp3 H8  ", sim(Sv, pos_side, **kv))
print("model   sl1.5 tp3 H8 noguard", sim(Sv, pos_side, guards=False, **kv))
print("model   sl2.0 tp4 H8  ", sim(Sv, pos_side, sl=0.02, **kv))
print("model   sl1.5 tp3 H4  ", sim(Sv, pos_side, Hh=4, **kv))
print("model   sl1.5 tp3 H24 ", sim(Sv, pos_side, Hh=24, **kv))
print("model   sl1.0 tp2 H8  ", sim(Sv, pos_side, sl=0.01, **kv))
print("random  sl1.5 tp3 H8  ", sim(Srand, pos_side, **kv))
Sv3 = np.load(ROOT / ".tmp/hh_p0_S_nodiv.npy")
print("noDiv   sl1.5 tp3 H8  ", sim(Sv3, pos_side, **kv))
print("noDiv   sl1.5 tp3 H8 noguard", sim(Sv3, pos_side, guards=False, **kv))
print("noDiv   sl2.0 tp4 H8  ", sim(Sv3, pos_side, sl=0.02, **kv))
print("noDiv   sl1.5 tp3 H24 ", sim(Sv3, pos_side, Hh=24, **kv))
print("noDiv   sl1.0 tp2 H8  ", sim(Sv3, pos_side, sl=0.01, **kv))
print("elapsed", round(time.time() - t0, 1))


