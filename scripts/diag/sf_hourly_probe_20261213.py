"""Часовая каденция: есть ли эдж на горизонте 1 час и переживает ли он издержки.

1m → часовые бары (MSK), только полные часы; сигналы PIT на закрытии часа;
цель — доходность следующего часа в тот же день.
1. IC «сигнал часа h → доходность h+1» (реверс и моментум) по именам;
2. кросс-секционная книга: каждый час long top-k / short bottom-k по реверсу;
3. перевод в R (SL = 2*часовой sigma) и cost_R при 37.5 бп (акции) и 2.1 бп (фьючерс).
Выход: reports/sf-hourly-probe-20261213.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CANDLES = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
PANEL = ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
OUT = ROOT / "reports" / "sf-hourly-probe-20261213.json"
START, END = "2022-01-01", "2022-12-31"
N_NAMES = 6
COSTS_BP = {"stocks_37.5bp": 37.5, "futures_2.1bp": 2.1}


def pick_names() -> list[str]:
    p = pd.read_parquet(PANEL, columns=["secid", "day", "value"])
    p["day"] = pd.to_datetime(p["day"])
    have = {d.name for d in CANDLES.iterdir() if d.is_dir() and (d / "1m.parquet").exists()}
    w = p[(p["day"] >= START) & (p["day"] <= END)]
    liq = w.groupby("secid")["value"].median().sort_values(ascending=False)
    return [s for s in liq.index if s in have][:N_NAMES]


def hourly(name: str) -> pd.DataFrame:
    d = pd.read_parquet(CANDLES / name / "1m.parquet")
    d["begin"] = pd.to_datetime(d["begin"], utc=True).dt.tz_convert("Europe/Moscow")
    d["day"] = d["begin"].dt.normalize().dt.tz_localize(None)
    d["hour"] = d["begin"].dt.hour
    d = d[(d["day"] >= START) & (d["day"] <= END)]
    g = d.groupby(["day", "hour"], sort=True).agg(
        open=("open", "first"), close=("close", "last"),
        high=("high", "max"), low=("low", "min"),
        volume=("volume", "sum"), n=("close", "size"),
    ).reset_index()
    g = g[g["n"] >= 40].copy()
    g["ret"] = g["close"] / g["open"] - 1.0
    g["secid"] = name
    return g[["day", "hour", "open", "close", "high", "low", "volume", "ret", "secid"]]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 20:
        return np.nan
    ra, rb = pd.Series(a[m]).rank().to_numpy(), pd.Series(b[m]).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    names = pick_names()
    frames = []
    for n in names:
        try:
            frames.append(hourly(n))
        except Exception:
            continue
    d = pd.concat(frames, ignore_index=True).sort_values(["secid", "day", "hour"]).reset_index(drop=True)
    d["next_ret"] = d.groupby(["secid", "day"])["ret"].shift(-1)
    d = d.dropna(subset=["next_ret"])
    d["hourly_sigma"] = d.groupby("secid")["ret"].transform(lambda s: s.rolling(20, min_periods=10).std())

    out: dict[str, object] = {
        "names": names,
        "period": [START, END],
        "n_hour_bars": int(len(d)),
        "mean_abs_hourly_ret_bp": round(float(d["ret"].abs().mean() * 1e4), 2),
        "median_hourly_sigma_bp": round(float(d["hourly_sigma"].median() * 1e4), 1),
    }

    ics_rev, ics_mom = [], []
    for _, g in d.groupby("secid"):
        ics_rev.append(spearman(-g["ret"].to_numpy(), g["next_ret"].to_numpy()))
        ics_mom.append(spearman(g["ret"].to_numpy(), g["next_ret"].to_numpy()))
    out["ic_1h_to_next_1h"] = {
        "reversal_mean": round(float(np.nanmean(ics_rev)), 4),
        "momentum_mean": round(float(np.nanmean(ics_mom)), 4),
        "per_name_reversal": {n: round(v, 4) for n, v in zip(names, ics_rev) if np.isfinite(v)},
    }

    books = {}
    for k in (2, 3):
        rows = []
        for (day, hour), g in d.groupby(["day", "hour"]):
            g = g.dropna(subset=["ret", "next_ret"])
            if len(g) < 2 * k:
                continue
            g = g.sort_values("ret")
            sel = pd.concat([g.head(k), g.tail(k)])
            pnl = float(np.mean(-np.sign(sel["ret"].to_numpy()) * sel["next_ret"].to_numpy()))
            rows.append({"day": day, "pnl": pnl})
        bk = pd.DataFrame(rows)
        if len(bk) == 0:
            continue
        daily = bk.groupby("day")["pnl"].mean()
        books[f"k{k}"] = {
            "n_hours": int(len(bk)),
            "edge_bp_per_trade": round(float(bk["pnl"].mean() * 1e4), 2),
            "t_stat_hour": round(float(bk["pnl"].mean() / (bk["pnl"].std() / np.sqrt(len(bk)))), 2),
            "daily_mean_bp": round(float(daily.mean() * 1e4), 2),
            "daily_std_bp": round(float(daily.std() * 1e4), 2),
            "ir_month": round(float(daily.mean() / daily.std() * np.sqrt(21)), 2) if daily.std() > 0 else None,
            "ir_year": round(float(daily.mean() / daily.std() * np.sqrt(252)), 2) if daily.std() > 0 else None,
        }
    out["xs_book_hourly"] = books

    sig = float(d["hourly_sigma"].median())
    edge_bp = books.get("k3", {}).get("edge_bp_per_trade")
    if edge_bp is not None and np.isfinite(sig) and sig > 0:
        sl_bp = 2.0 * sig * 1e4
        conv = {}
        for cname, c in COSTS_BP.items():
            conv[cname] = {
                "cost_R": round(c / sl_bp, 3),
                "gross_R": round(edge_bp / sl_bp, 3),
                "net_R": round((edge_bp - c) / sl_bp, 3),
            }
        out["transfer_to_R"] = {"sl_2sigma_bp": round(sl_bp, 1), "by_cost": conv}

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
