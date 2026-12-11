"""Структура сессий и «цена исполнения» в 1m-лейке акций (MOEX, MSK = UTC+3).

Зачем: PLAN-20261211i предлагает исполнение в аукционах. Нужны факты, а не мнение:
 1) какие минуты присутствуют (границы сессий, есть ли 09:50-09:59 и 18:40-18:49 MSK);
 2) какая доля дневного объёма в последних 10 мин основной сессии (прокси аукциона закрытия);
 3) насколько VWAP первых 15 мин отличается от open (прокси «цена входа не хуже»).
Только чтение frozen-лейка; test не участвует (это данные, не метрики).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LAKE = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936"
SAMPLE = 40  # имён достаточно для структуры сессий


def main() -> None:
    files = sorted(LAKE.glob("*/*/1m.parquet"))[:SAMPLE]
    if not files:
        files = sorted(LAKE.glob("**/1m.parquet"))[:SAMPLE]
    mod_counts = np.zeros(1440, dtype=np.int64)
    vol_by_mod = np.zeros(1440, dtype=np.float64)
    open_vs_vwap: list[float] = []
    close_share: list[float] = []
    n_rows = 0
    for f in files:
        df = pd.read_parquet(f, columns=["begin", "open", "close", "volume", "value"])
        if df.empty:
            continue
        n_rows += len(df)
        msk = pd.to_datetime(df["begin"], utc=True).dt.tz_convert("Europe/Moscow")
        mod = (msk.dt.hour * 60 + msk.dt.minute).to_numpy()
        np.add.at(mod_counts, mod, 1)
        np.add.at(vol_by_mod, mod, df["value"].fillna(0.0).to_numpy())
        g = df.assign(day=msk.dt.date, mod=mod)
        for _, d in g.groupby("day", sort=False):
            d = d.sort_values("mod")
            if len(d) < 30:
                continue
            v = d["value"].fillna(0.0).to_numpy()
            if v.sum() <= 0:
                continue
            last10 = (d["mod"].to_numpy() >= 18 * 60 + 40) & (d["mod"].to_numpy() < 18 * 60 + 50)
            close_share.append(float(v[last10].sum() / v.sum()))
            first15 = (d["mod"].to_numpy() >= 10 * 60) & (d["mod"].to_numpy() < 10 * 60 + 15)
            if first15.sum() >= 3 and v[first15].sum() > 0:
                vwap = float((d["close"].to_numpy()[first15] * v[first15]).sum() / v[first15].sum())
                o = float(d["open"].to_numpy()[first15][0])
                if o > 0 and vwap > 0:
                    open_vs_vwap.append((vwap - o) / o)
    present = np.flatnonzero(mod_counts > 0)
    out = {
        "n_files": len(files),
        "n_rows": int(n_rows),
        "min_minute_msk": int(present.min()) if len(present) else None,
        "max_minute_msk": int(present.max()) if len(present) else None,
        "bars_before_0950_share": float(mod_counts[: 9 * 60 + 50].sum() / max(mod_counts.sum(), 1)),
        "bars_0950_1000": int(mod_counts[9 * 60 + 50 : 10 * 60].sum()),
        "bars_1840_1850": int(mod_counts[18 * 60 + 40 : 18 * 60 + 50].sum()),
        "bars_1850_1900": int(mod_counts[18 * 60 + 50 : 19 * 60].sum()),
        "bars_evening_1900_2350": int(mod_counts[19 * 60 : 23 * 60 + 50].sum()),
        "volume_share_last10_main_mean": round(float(np.mean(close_share)), 5),
        "volume_share_last10_main_p90": round(float(np.quantile(close_share, 0.90)), 5),
        "open_vs_vwap15_bp_mean": round(float(np.mean(open_vs_vwap)) * 1e4, 3),
        "open_vs_vwap15_bp_median": round(float(np.median(open_vs_vwap)) * 1e4, 3),
        "open_vs_vwap15_abs_median_bp": round(float(np.median(np.abs(open_vs_vwap))) * 1e4, 3),
        "n_days": int(len(close_share)),
        "top_minutes_by_value": [
            {"mod": int(m), "hhmm": f"{m // 60:02d}:{m % 60:02d}", "value_share": round(float(v / vol_by_mod.sum()), 5)}
            for m, v in sorted(zip(np.arange(1440), vol_by_mod), key=lambda t: -t[1])[:8]
        ],
    }
    path = ROOT / "reports" / "plan-session-probe-20261211.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
