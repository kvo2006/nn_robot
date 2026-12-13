"""Управление недельной позицией (а не часовой вход): плановый TP/SL vs частичный выход + BE + трейл.

Идея владельца: модель считает каждый час, но позиция живёт неделю; каждый час проверяются работающие
сделки и свободные деньги. Здесь измеряется вторая половина этой идеи — как форма выхода меняет
hit и EV при ОДНИХ И ТЕХ ЖЕ входах:

A) plain: TP 10 % / SL 5 % / горизонт 10 дней.
B) managed: половина на +5 % (=+1R), затем SL -> безубыток, остаток до +15 % (=+3R) или выход по времени.
Считаем hit (net>0), EV_R, средний R и худший месяц при 10 сделках/мес (0.4 % риска).
Выход: reports/sf-managed-exit-probe-20261214.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
OUT = ROOT / "reports" / "sf-managed-exit-probe-20261214.json"
RISK = 0.004
COST_FRAC = 0.00375
H = 10
N_NAMES = 60
START, END = "2019-01-01", "2024-12-31"


def run_name(g: pd.DataFrame, tp1: float, tp2: float, sl: float) -> pd.DataFrame:
    o = g["open"].to_numpy(float)
    hi = g["high"].to_numpy(float)
    lo = g["low"].to_numpy(float)
    cl = g["close"].to_numpy(float)
    n = len(g)
    r_plain = np.full(n, np.nan)
    r_mgmt = np.full(n, np.nan)
    for t in range(n - H - 1):
        e = o[t + 1]
        if not np.isfinite(e) or e <= 0:
            continue
        sl_px, tp1_px, tp2_px = e * (1 - sl), e * (1 + tp1), e * (1 + tp2)
        # A: plain
        done = False
        for j in range(1, H + 1):
            b = t + j
            if lo[b] <= sl_px:
                r_plain[t] = -1.0
                done = True
                break
            if hi[b] >= tp2_px:
                r_plain[t] = tp2 / sl
                done = True
                break
        if not done:
            r_plain[t] = (cl[t + H] / e - 1.0) / sl
        # B: managed (половина на +1R, BE, остаток до +3R)
        half = 0.0
        rest = None
        for j in range(1, H + 1):
            b = t + j
            if half == 0.0:
                if lo[b] <= sl_px:
                    half, rest = -0.5 * 1.0, -0.5 * 1.0
                    break
                if hi[b] >= tp1_px:
                    half = 0.5 * (tp1 / sl)          # +1R на половину
                    continue
            else:
                if lo[b] <= e:                        # BE-стоп на остаток
                    rest = 0.0
                    break
                if hi[b] >= tp2_px:
                    rest = 0.5 * (tp2 / sl)
                    break
        if rest is None:
            rest = 0.5 * ((cl[t + H] / e - 1.0) / sl)
        r_mgmt[t] = half + rest
    d = pd.DataFrame({"day": g["day"].to_numpy(), "R_plain": r_plain, "R_mgmt": r_mgmt})
    d["ret_20"] = pd.Series(g["close"].to_numpy()).pct_change(20).to_numpy()
    d["value"] = g["value"].to_numpy()
    d["secid"] = g["secid"].iloc[0]
    return d


def summarise(d: pd.DataFrame, col: str, cost_R: float, label: str) -> dict:
    x = d.dropna(subset=[col]).copy()
    net = x[col] - cost_R
    x["month"] = pd.to_datetime(x["day"]).dt.to_period("M").astype(str)
    rows = []
    for m, gg in x.groupby("month"):
        top = gg.assign(s=gg["value"]).sort_values("s", ascending=False).head(10)
        rows.append(float(np.sum(top[col].to_numpy() - cost_R)) * RISK * 100.0)
    mon = pd.Series(rows)
    return {
        "rule": label,
        "n": int(len(x)),
        "hit_rate_net": round(float((net > 0).mean()), 4),
        "mean_R_gross": round(float(x[col].mean()), 4),
        "mean_R_net": round(float(net.mean()), 4),
        "book_10_per_month_pct": round(float(mon.mean()), 3),
        "book_p5_pct": round(float(mon.quantile(0.05)), 3),
        "book_worst_pct": round(float(mon.min()), 3),
    }


def main() -> None:
    p = pd.read_parquet(PANEL, columns=["secid", "day", "open", "high", "low", "close", "value", "segment"])
    p["day"] = pd.to_datetime(p["day"])
    p = p[(p["day"] >= START) & (p["day"] <= END) & p["segment"].isin(["train", "val"])]
    liq = p.groupby("secid")["value"].median().sort_values(ascending=False).head(N_NAMES).index
    frames = []
    for s in liq:
        g = p[p["secid"] == s].sort_values("day").reset_index(drop=True)
        if len(g) < 100:
            continue
        frames.append(run_name(g, 0.05, 0.15, 0.05))
    d = pd.concat(frames, ignore_index=True)
    sl = 0.05
    c = COST_FRAC / sl
    out = {
        "period": [START, END],
        "n_names": int(len(liq)),
        "n_name_days": int(d.dropna(subset=["R_plain"]).shape[0]),
        "tp1": 0.05, "tp2": 0.15, "sl": sl, "H": H,
        "cost_R": round(c, 4),
        "plain": summarise(d, "R_plain", c, "TP15/SL5 plain"),
        "managed": summarise(d, "R_mgmt", c, "half at +5pct, BE, rest to +15pct"),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
