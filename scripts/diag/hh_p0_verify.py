"""HH-P0 / V — верификация зонда (2026-12-20): реалистичный harness + проверки на утечки.

Что проверяет (probe, не гейт, CPU, `test` не читался):
  A. Реалистичные допущения исполнения для горизонтального harness: выход по цене открытия,
     если бар открылся ЗА барьером (gap-fill), выход по времени по собственным барам имени с
     потолком по wall-clock слотам, PIT-фильтр ликвидности (медианный часовой оборот >= 3 млн ₽
     по train), корректная доходность шорта r = sd*(x/entry - 1).
  B. Оракул (будущая 8-баровая доходность) и random в том же harness; канонический судья
     с allow=None / allow_both (сопоставимость «как для какого»).
  C. Утечки: модель на перемешанных внутри слота ярлыках (EV ~ random), EV на сдвинутом
     вперёд/назад таргете, независимый пересчёт signed top-5 EV (pandas) — сверка с отчётом.
  D. Сверка арифметики: Σ w·r ↔ итоговый капитал ↔ комиссии.

Запуск: .\\scripts\\run.ps1 scripts/diag/hh_p0_verify.py  (требует .tmp/hh_p0_S_{all,nodiv}.npy
из scripts/diag/hh_p0_baseline_bridge.py; ~1.5 мин CPU).  Результаты — в reports/hh-p0-20261220.md
(раздел «V. Верификация»)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from nn_robot.signal import hg_hourly_judge as hj  # noqa: E402
from nn_robot.signal import hg_portfolio_metrics as jm  # noqa: E402
from nn_robot.data.hg_d0_stats import forward_own_returns  # noqa: E402

h = pd.read_parquet(ROOT / ".tmp/hg_hourly_300.parquet")
panel = hj.build_hourly_panels(h)
ent = pd.read_parquet(ROOT / ".tmp/hg_hourly_entry_300.parquet")
_d = jm.build_daily_panels(h)
allow = np.zeros(panel.n, dtype=bool)
_rm = {d: i for i, d in enumerate(sorted(set(int(x) for x in panel.day_idx)))}
for s in range(panel.n):
    allow[s] = bool(_d.allow_both[_rm[int(panel.day_idx[s])]])
C, Hi, Lo, Op, Val = panel.close, panel.high, panel.low, panel.open, panel.valid
n, m = C.shape
COST = 7.25 / 1e4
VAL0 = 16627
ep = {}
for r in ent[ent["delay_min"] == 7].itertuples(index=False):
    if bool(r.has):
        ep[(r.secid, r.day, r.hour)] = float(r.entry_open)
secids = panel.secids
fwd8 = forward_own_returns(C, 8)
rng = np.random.default_rng(7)
Srand = np.where(np.isfinite(C), rng.normal(size=C.shape), np.nan)
warm = int(np.searchsorted(panel.day_idx, 60, side="left"))
_trm = panel.hidx <= pd.Timestamp("2023-09-12 23:00")
med_val = np.nanmedian(np.where(_trm[:, None], panel.value, np.nan), axis=0)
liq_ok = np.isfinite(med_val) & (med_val >= 3e6)


def sim(S, *, signed=True, sl=0.02, tp_mult=2.0, Hh=8, k=5, guards=True, start=warm,
        use_allow=False, gap_fill=False, own_bar_time=False, liq=False, detail=False,
        wall_cap=0):
    tp = sl * tp_mult
    cash = 1.0
    pos = {}
    eq = np.full(n, np.nan)
    trades = []
    day_start, prev_day = 1.0, None
    day_stop = day_cash = False
    defensive = False
    month_start, cur_month = 1.0, None
    day_close = {}
    def_hours = 0
    for s in range(start, n - 1):
        d = int(panel.day_idx[s])
        for col in list(pos.keys()):
            p = pos[col]
            if s - p["s0"] < 1:
                continue
            lo, hi, cl, op = Lo[s, col], Hi[s, col], C[s, col], Op[s, col]
            if not (np.isfinite(lo) and np.isfinite(hi)):
                continue
            sd = p["sd"]
            x = None
            why = None
            over = (own_count[s, col] - p["own0"] >= Hh) if own_bar_time else (s - p["s0"] >= Hh)
            if wall_cap and (s - p["s0"] >= wall_cap):
                over = True
            if sd == 1:
                if lo <= p["level"]:
                    x, why = p["level"], "sl"
                    if gap_fill and np.isfinite(op) and op < p["level"]:
                        x = op
                elif hi >= p["tp"]:
                    x, why = p["tp"], "tp"
                    if gap_fill and np.isfinite(op) and op > p["tp"]:
                        x = op
                elif over:
                    x, why = cl, "time"
            else:
                if hi >= p["level"]:
                    x, why = p["level"], "sl"
                    if gap_fill and np.isfinite(op) and op > p["level"]:
                        x = op
                elif lo <= p["tp"]:
                    x, why = p["tp"], "tp"
                    if gap_fill and np.isfinite(op) and op < p["tp"]:
                        x = op
                elif over:
                    x, why = cl, "time"
            if x is None or not np.isfinite(x):
                continue
            gross = p["units"] * x
            fee = gross * COST
            cash += (gross - fee) if sd == 1 else (-gross - fee)
            r = sd * (x / p["entry"] - 1.0)
            trades.append((r, s - p["s0"], why, p["w"]))
            del pos[col]
        nav = cash
        for col, p in pos.items():
            px = C[s, col] if np.isfinite(C[s, col]) else p["entry"]
            nav += p["units"] * (px if p["sd"] == 1 else -px)
        eq[s] = nav
        if prev_day is not None and d != prev_day:
            day_close[prev_day] = eq[s - 1]
            day_start = eq[s - 1] if np.isfinite(eq[s - 1]) else cash
            day_stop = day_cash = False
        prev_day = d
        mk = panel.hidx[s].to_period("M")
        if mk != cur_month:
            cur_month = mk
            month_start = eq[s - 1] if np.isfinite(eq[s - 1]) else cash
        if guards:
            mtd = nav / month_start - 1.0
            rec = [day_close[x] for x in range(d - 21, d) if x in day_close]
            rec.append(nav)
            dd21 = nav / max(max(rec), 1e-12) - 1.0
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
                    cash += (gross - fee) if p["sd"] == 1 else (-gross - fee)
                    trades.append((p["sd"] * (x / p["entry"] - 1.0), s - p["s0"], "dstop", p["w"]))
                    del pos[col]
                eq[s] = cash
                nav = cash
        risk_on = (not use_allow) or bool(allow[s])
        allowed = risk_on and (not defensive) and (not day_stop) and (not day_cash)
        if allowed and len(pos) < k:
            row = S[s]
            fin = np.isfinite(row) & np.isfinite(C[s])
            if liq:
                fin = fin & liq_ok
            idx = np.flatnonzero(fin)
            if len(idx) < 10:
                continue
            mu = float(np.mean(row[idx])) if signed else 0.0
            if signed:
                order = idx[np.argsort(-np.abs(row[idx] - mu), kind="stable")]
            else:
                order = idx[np.argsort(-row[idx], kind="stable")]
            for col in order:
                if len(pos) >= k:
                    break
                if col in pos:
                    continue
                sd = int(np.sign(row[col] - mu)) if signed else 1
                if sd == 0:
                    continue
                fill = ep.get((secids[col], panel.slot_day[s], int(panel.slot_hour[s])))
                if fill is None:
                    continue
                w = nav / k
                if cash < w * (1 + COST):
                    break
                units = w / fill
                fee = w * COST
                if sd == 1:
                    cash -= w + fee
                    lvl, tpl = fill * (1 - sl), fill * (1 + tp)
                else:
                    cash += w - fee
                    lvl, tpl = fill * (1 + sl), fill * (1 - tp)
                pos[col] = dict(entry=fill, units=units, s0=s, level=lvl, tp=tpl, sd=sd,
                                w=w, own0=int(own_count[s, col]))
        eq[s] = cash
        for col, p in pos.items():
            px = C[s, col] if np.isfinite(C[s, col]) else p["entry"]
            eq[s] += p["units"] * (px if p["sd"] == 1 else -px)
    s_eq = pd.Series(eq, index=panel.hidx).dropna()
    mret = s_eq.resample("ME").last().pct_change().dropna()
    dd = (s_eq / s_eq.cummax() - 1).min()
    tr = pd.DataFrame(trades, columns=["r", "hh", "why", "w"]) if trades \
        else pd.DataFrame(columns=["r", "hh", "why", "w"])
    out = dict(mean=round(float(mret.mean() * 100), 3), months=int(len(mret)),
               p5=round(float(mret.quantile(0.05) * 100), 2),
               worst=round(float(mret.min() * 100), 2), dd=round(float(dd * 100), 2),
               trades=int(len(tr)),
               ev_bp=round(float(tr["r"].mean() * 1e4), 1) if len(tr) else None,
               hold=round(float(tr["hh"].mean()), 1) if len(tr) else None)
    if detail and len(tr):
        out["sum_wr_pct"] = round(float((tr["w"] * tr["r"]).sum() * 100), 2)
        out["final_eq"] = round(float(s_eq.iloc[-1]), 4)
        out["mret_pct"] = [round(float(x) * 100, 2) for x in mret.tolist()]
        out["mix"] = {k2: int(v) for k2, v in tr["why"].value_counts().items()}
        out["hold_p90"] = round(float(tr["hh"].quantile(0.9)), 1)
        out["hold_max"] = int(tr["hh"].max())
        out["avg_w"] = round(float(tr["w"].mean()), 4)
    return out

own_count = Val.cumsum(axis=0)
S_all = np.load(ROOT / ".tmp/hh_p0_S_all.npy")
S_nodiv = np.load(ROOT / ".tmp/hh_p0_S_nodiv.npy")


if __name__ == "__main__":
    import json
    import numpy as np
    import lightgbm as lgb
    from scipy.stats import spearmanr  # noqa: F401

    real = dict(gap_fill=True, own_bar_time=True, liq=True)
    print("=== A/B. Реалистичный harness (gap-fill + own-bar + wall-cap + ликвидность) ===")
    rows = [
        ("oracle sl1.5 H8 real", fwd8, 0.015, dict(signed=False, **real)),
        ("oracle sl2   H8 real", fwd8, 0.02, dict(signed=False, **real)),
        ("oracle sl2   H8 real + allow", fwd8, 0.02, dict(signed=False, use_allow=True, **real)),
        ("oracle sl2   H8 real cap16", fwd8, 0.02, dict(signed=False, wall_cap=16, **real)),
        ("random sl1.5 H8 real", Srand, 0.015, dict(signed=False, **real)),
        ("S_all  val sl2 real", S_all, 0.02, dict(start=VAL0, **real)),
        ("S_all  val sl2 real cap16", S_all, 0.02, dict(start=VAL0, wall_cap=16, **real)),
        ("S_nodiv val sl2 real", S_nodiv, 0.02, dict(start=VAL0, **real)),
        ("S_nodiv val sl2 real cap16", S_nodiv, 0.02, dict(start=VAL0, wall_cap=16, **real)),
        ("S_nodiv val sl1.5 real", S_nodiv, 0.015, dict(start=VAL0, **real)),
    ]
    for tag, S, sl, kw in rows:
        r = sim(S, sl=sl, Hh=8, detail=True, **kw)
        print(f"{tag:30s} mean {r['mean']:7.3f} ev_bp {r['ev_bp']:7.1f} n {r['trades']:5d} "
              f"hold {r['hold']:5.1f} p90 {r['hold_p90']:5.1f} dd {r['dd']:7.2f} "
              f"p5 {r['p5']:6.2f} worst {r['worst']:6.2f} sum_wr {r['sum_wr_pct']:8.2f} "
              f"final {r['final_eq']:.4f}")

    print("=== C. Утечки и независимый пересчёт ===")
    idx = pd.read_parquet(ROOT / "data/processed/datasets/df-d2-20261219/index.parquet")
    feats = json.loads((ROOT / "data/processed/datasets/df-d2-20261219/feature_names.json").read_text())
    tgts = json.loads((ROOT / "data/processed/datasets/df-d2-20261219/target_names.json").read_text())
    X = np.memmap(ROOT / "data/processed/datasets/df-d2-20261219/features.raw", dtype=np.float16,
                  mode="r", shape=(len(idx), len(feats))).astype(np.float32)
    T = np.memmap(ROOT / "data/processed/datasets/df-d2-20261219/targets.raw", dtype=np.float32,
                  mode="r", shape=(len(idx), len(tgts)))
    y = np.asarray(T[:, tgts.index("ret_net_h8")], dtype=np.float32)
    split = idx["split"].to_numpy()
    slot_row = idx["slot_row"].to_numpy()
    name_col = idx["name_col"].to_numpy()
    yr = pd.Series(np.where(np.isfinite(y), y, np.nan)).groupby(slot_row).rank(pct=True).to_numpy()
    keep = [i for i in range(len(feats)) if feats[i] not in ("days_to_div", "div_pre_window", "div_ex_day")]
    tr = (split == "train") & np.isfinite(yr)
    va = (split == "val") & np.isfinite(yr)
    rng2 = np.random.default_rng(123)
    yr_perm = yr.copy()
    for sl in np.unique(slot_row):
        msk = slot_row == sl
        yr_perm[msk] = rng2.permutation(yr[msk])
    mdp = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=63, n_jobs=12,
                            verbose=-1, random_state=0)
    mdp.fit(X[tr][:, keep], yr_perm[tr])
    pred = np.full(len(idx), np.nan, dtype=np.float32)
    pred[va] = mdp.predict(X[va][:, keep])
    S_perm = np.full(C.shape, np.nan)
    S_perm[slot_row, name_col] = pred

    def top5_ev(S, fut):
        nets = []
        for s in range(VAL0, n):
            row = S[s]
            fin = np.isfinite(row) & np.isfinite(C[s]) & np.isfinite(fut[s])
            ii = np.flatnonzero(fin)
            if len(ii) < 20:
                continue
            mu = float(np.mean(row[ii]))
            top = ii[np.argsort(-np.abs(row[ii] - mu), kind="stable")[:5]]
            sg = np.sign(row[top] - mu)
            nets.extend((sg * fut[s, top] * 1e4 - 14.5).tolist())
        a = np.asarray(nets)
        return round(float(a.mean()), 2), round(float(a.std() / np.sqrt(len(a))), 2), int(len(a))

    fut_far = np.full_like(fwd8, np.nan)
    fut_far[:-32] = fwd8[32:]
    print("permuted-label (val, fwd8):   ", top5_ev(S_perm, fwd8))
    print("S_nodiv (val, fwd8):          ", top5_ev(S_nodiv, fwd8))
    print("S_all   (val, fwd8):          ", top5_ev(S_all, fwd8))
    print("S_nodiv (val, fwd8 +32 slots):", top5_ev(S_nodiv, fut_far))
    print("random  (val, fwd8):          ", top5_ev(Srand, fwd8))

    print("=== E. Канонический судья с оракулом: allow=None vs allow_both ===")
    Sc = pd.DataFrame(fwd8, index=panel.hidx, columns=panel.secids)
    for tag, kw in (("8/20 allow_both", dict(allow=allow)),
                    ("8/20 allow=None", dict(allow=None)),
                    ("trail2/tp4 allow_both", dict(allow=allow, trail=0.02, tp=0.04)),
                    ("trail2/tp4 allow=None", dict(allow=None, trail=0.02, tp=0.04))):
        rr = hj.judge_rollout_hourly(panel, Sc, ent, k=5, trail=kw.get("trail", 0.08),
                                     tp=kw.get("tp", 0.20), delay_min=7, allow=kw["allow"],
                                     sizing="plan", guards=True, drift_bp=30.0)
        m_ = rr.metrics
        print(f"judge oracle {tag:22s} mean {m_['monthly_mean_pct']:7.3f} "
              f"dd {m_['max_drawdown_pct']:7.2f} tr/mo {m_['trades_per_month']:5.2f} "
              f"entered {rr.n_entered} driftrej {rr.n_drift_rejected}")

