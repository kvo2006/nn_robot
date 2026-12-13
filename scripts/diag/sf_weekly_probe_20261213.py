"""Гипотеза «ловить недельные движения 3–10 %»: поставка, база, требуемый лифт, книга.

Считает на дневной панели (train/val, test только маской):
1. supply: доля «имя-дней», где форвардный ход за 5 дней >= 3/5/10 % (и сколько это в месяц);
2. base rate: P(TP раньше SL) для случайного входа при геометриях TP/SL/H;
3. требуемый hit для EV_R = 0.7285 при этих геометриях (b = TP/SL, c = 37.5бп / SL);
4. лифт простыми сигналами (PIT: ret_5, ret_20, dist52, sigma, vol_z) + книга top-10/мес.
Барьеры по дневным high/low, консервативно: касание обоих в одном баре = SL.
Выход: reports/sf-weekly-probe-20261213.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
OUT = ROOT / "reports" / "sf-weekly-probe-20261213.json"
RISK = 0.004
COST_FRAC = 0.00375          # 37.5 бп round-trip (измерено E1)
TARGET_MONTH = 2.914
EV_REQ = 0.7285
H = 5
GEOMS = [(0.03, 0.015), (0.05, 0.02), (0.07, 0.02), (0.10, 0.02), (0.05, 0.03), (0.10, 0.03)]


def load() -> pd.DataFrame:
    p = pd.read_parquet(PANEL)
    p["day"] = pd.to_datetime(p["day"])
    return p.sort_values(["secid", "day"]).reset_index(drop=True)


def per_name_outcomes(g: pd.DataFrame, tp: float, sl: float, h: int) -> pd.DataFrame:
    """Для каждого t: вход в open[t+1], барьеры tp/sl в долях цены, горизонт h баров."""
    o = g["open"].to_numpy(float)
    hi = g["high"].to_numpy(float)
    lo = g["low"].to_numpy(float)
    cl = g["close"].to_numpy(float)
    n = len(g)
    idx = np.arange(n)
    ent_i = idx + 1
    ok = (ent_i + h) < n
    res = np.full(n, np.nan)
    hit = np.full(n, np.nan)
    nbars = np.full(n, np.nan)
    for t in np.where(ok)[0]:
        e = o[t + 1]
        if not np.isfinite(e) or e <= 0:
            continue
        tp_px, sl_px = e * (1 + tp), e * (1 - sl)
        first = None
        for j in range(h):
            b = t + 1 + j
            if lo[b] <= sl_px:  # консервативно: SL раньше TP в том же баре
                first = ("sl", j + 1)
                break
            if hi[b] >= tp_px:
                first = ("tp", j + 1)
                break
        if first is None:
            b = t + h
            r = (cl[b] / e - 1.0) / sl
            res[t], hit[t], nbars[t] = r, 0.0, h
        elif first[0] == "tp":
            res[t], hit[t], nbars[t] = tp / sl, 1.0, first[1]
        else:
            res[t], hit[t], nbars[t] = -1.0, 0.0, first[1]
    out = pd.DataFrame(
        {
            "day": g["day"].to_numpy(),
            "seg": g["segment"].to_numpy(),
            "R": res,
            "win": hit,
            "bars": nbars,
            "entry": o[ent_i.clip(0, n - 1)],
            "fwd_max": np.nan,
            "fwd_min": np.nan,
        }
    )
    # форвардный размах для supply (5 дней от входа)
    fmax = pd.Series(hi).rolling(h).max().shift(-h).to_numpy()
    fmin = pd.Series(lo).rolling(h).min().shift(-h).to_numpy()
    out["fwd_max"] = fmax / np.where(o > 0, o, np.nan) - 1.0
    out["fwd_min"] = fmin / np.where(o > 0, o, np.nan) - 1.0
    # сигналы PIT (по барам <= t)
    c = pd.Series(cl)
    out["ret_5"] = c / c.shift(5) - 1.0
    out["ret_20"] = c / c.shift(20) - 1.0
    out["sigma20"] = c.pct_change().rolling(20).std().shift(1).to_numpy()
    hi52 = pd.Series(hi).rolling(252, min_periods=60).max().to_numpy()
    out["dist52"] = c.to_numpy() / hi52 - 1.0
    v = pd.Series(g["value"].to_numpy(float))
    out["vol_z"] = ((v - v.rolling(20).mean()) / (v.rolling(20).std() + 1e-9)).shift(1).to_numpy()
    out["secid"] = g["secid"].iloc[0]
    return out


def monthly_book(df: pd.DataFrame, score_col: str, cost_R: float, cap: int = 10) -> dict:
    d = df.dropna(subset=[score_col, "R"]).copy()
    d["month"] = pd.to_datetime(d["day"]).dt.to_period("M").astype(str)
    rows = []
    for m, gg in d.groupby("month"):
        k = min(cap, len(gg))
        idx = gg[score_col].to_numpy().argsort()[::-1][:k]
        rows.append(float(np.sum(gg["R"].to_numpy()[idx] - cost_R)) * RISK * 100.0)
    s = pd.Series(rows)
    return {
        "n_months": int(len(s)),
        "trades_per_month": round(float(d.groupby("month").size().clip(upper=cap).mean()), 2),
        "mean_pct_month": round(float(s.mean()), 3),
        "p5_pct_month": round(float(s.quantile(0.05)), 3),
        "mean_net_R": round(float((d["R"].iloc[0:0]).sum()), 3) if len(d) == 0 else None,
    }


def main() -> None:
    p = load()
    tv = p[p["segment"].isin(["train", "val"])]
    out: dict[str, object] = {"geometries": {}, "signals": {}, "supply": {}}
    frames = []
    for g in tv.groupby("secid", sort=False):
        frames.append(per_name_outcomes(g[1], 0.05, 0.02, H))
    d = pd.concat(frames, ignore_index=True)
    d = d[d["seg"].isin(["train", "val"])].dropna(subset=["R"])
    out["n_name_days"] = int(len(d))
    out["n_month_name_days"] = round(float(len(d) / max(pd.to_datetime(d["day"]).dt.to_period("M").nunique(), 1)), 1)

    # 1) supply: форвардный размах за 5 дней
    for thr in (0.03, 0.05, 0.10):
        up = (d["fwd_max"] >= thr).mean()
        dn = (d["fwd_min"] <= -thr).mean()
        either = ((d["fwd_max"] >= thr) | (d["fwd_min"] <= -thr)).mean()
        out["supply"][f"thr_{thr}"] = {
            "share_up": round(float(up), 4),
            "share_down": round(float(dn), 4),
            "share_either": round(float(either), 4),
            "per_month_either": round(float(either * len(d) / max(pd.to_datetime(d["day"]).dt.to_period("M").nunique(), 1)), 1),
        }

    # 2/3) база и требуемый hit по геометриям
    for tp, sl in GEOMS:
        frames = []
        for g in tv.groupby("secid", sort=False):
            frames.append(per_name_outcomes(g[1], tp, sl, H))
        dd = pd.concat(frames, ignore_index=True)
        dd = dd[dd["seg"].isin(["train", "val"])].dropna(subset=["R"])
        b = tp / sl
        c = COST_FRAC / sl
        p_req = (EV_REQ + 1.0 + c) / (b + 1.0)
        base = float(dd["win"].mean())          # P(TP раньше SL), не «R>0»
        p_sl = float((dd["bars"].notna() & (dd["R"] <= -1.0 + 1e-12)).mean())
        p_to = 1.0 - base - p_sl
        out["geometries"][f"tp{tp}_sl{sl}"] = {
            "b": round(b, 3),
            "cost_R": round(c, 3),
            "hit_base_tp_first": round(base, 4),
            "p_sl_first": round(p_sl, 4),
            "p_timeout": round(max(p_to, 0.0), 4),
            "ev_R_base_net": round(float(dd["R"].mean() - c), 4),
            "hit_required_for_goal": round(float(p_req), 4),
            "lift_required": round(float(p_req / base), 3) if base > 0 else None,
        }

    # 4) лифт простыми сигналами при (5 %, 2 %, 5д)
    tp, sl = 0.05, 0.02
    b, c = tp / sl, COST_FRAC / sl
    p_req = (EV_REQ + 1.0 + c) / (b + 1.0)
    out["base_geometry"] = f"tp{tp}_sl{sl}"
    out["hit_required_for_goal"] = round(float(p_req), 4)
    for name, col, sign in (
        ("momentum_5", "ret_5", 1.0),
        ("reversal_5", "ret_5", -1.0),
        ("momentum_20", "ret_20", 1.0),
        ("reversal_20", "ret_20", -1.0),
        ("short_near_high", "dist52", 1.0),
        ("sigma_low", "sigma20", -1.0),
        ("vol_z_high", "vol_z", 1.0),
    ):
        x = d.dropna(subset=[col]).copy()
        x["_score"] = sign * x[col]
        x["_score_rank"] = x.groupby(pd.to_datetime(x["day"]).dt.to_period("M"))["_score"].rank(pct=True)
        top = x[x["_score_rank"] >= 0.9]
        bk = monthly_book(x, "_score", c)
        out["signals"][name] = {
            "n": int(len(x)),
            "hit_tp_first_all": round(float(x["win"].mean()), 4),
            "hit_tp_first_top10pct": round(float(top["win"].mean()), 4),
            "lift_top10pct": round(float(top["win"].mean() / max(x["win"].mean(), 1e-9)), 3),
            "ev_R_top10pct_net": round(float((top["R"] - c).mean()), 4),
            "book": bk,
        }

    path = OUT
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
