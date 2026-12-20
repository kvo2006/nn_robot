"""HH-P0 / B — harness horizon-exit: TP=2xSL first-touch + time-exit H, guards.

Probe (не гейт, CPU): oracle fwd8 и random-скор в горизонт-выровненном harness
(SL 1.5 %/2.0 %, TP = 2xSL, time-exit H=8 бар., k=5, вес 20 % NAV, 14.5 бп RT,
дневной стоп 2 %/−3 %, чекпоинт −3 %). Воспроизводит таблицу B отчёта
reports/hh-p0-20261220.md. Объект: hourly 153u, 2019-01-03…2025-04-23."""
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
            sdrow = SD[s]
            fin = np.isfinite(row) & np.isfinite(C[s]) & (sdrow != 0)
            idx = np.flatnonzero(fin)
            order = idx[np.argsort(-(sdrow[idx] * row[idx]), kind="stable")]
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
                sd = int(sdrow[col])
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


pos_side = np.where(np.isfinite(C), 1, 0)
rng = np.random.default_rng(7)
Srand = np.where(np.isfinite(C), rng.normal(size=C.shape), np.nan)
fwd8 = forward_own_returns(C, 8)
Sc8 = fwd8
prevC = np.full_like(C, np.nan)
for j in range(m):
    col = C[:, j]
    own = np.flatnonzero(np.isfinite(col))
    pc = np.full(n, np.nan)
    pc[own[1:]] = col[own[:-1]]
    prevC[:, j] = pc
gap = Op / prevC - 1.0
fh = np.isin(panel.slot_hour, [10, 11])
Sgap = np.where(fh[:, None] & np.isfinite(gap), np.abs(gap), np.nan)
Sgap_up = np.where(fh[:, None] & (gap > 0), gap, np.nan)
Sgap_dn = np.where(fh[:, None] & (gap < 0), -gap, np.nan)

print("random         ", sim(Srand, pos_side))
print("oracle8        ", sim(Sc8, pos_side))
print("oracle8 noguard", sim(Sc8, pos_side, guards=False))
print("gap|abs| long  ", sim(Sgap, pos_side))
print("gap up long    ", sim(Sgap_up, pos_side))
print("gap dn long    ", sim(Sgap_dn, pos_side))
print("gap up short   ", sim(Sgap_up, -pos_side))
print("gap dn short   ", sim(Sgap_dn, -pos_side))
print("oracle8 sl2 h8 ", sim(Sc8, pos_side, sl=0.02, Hh=8))
print("oracle8 sl1.5 h24", sim(Sc8, pos_side, sl=0.015, Hh=24))

