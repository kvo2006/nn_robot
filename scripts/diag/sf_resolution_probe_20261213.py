"""Разрешение баров: сколько выводов S0c — артефакт дневных баров (high/low), а сколько реальность.

Сравнивает на ОДНИХ И ТЕХ ЖЕ входах и барьерах:
- daily-bar: касание TP/SL по дневным high/low, SL-первым при совпадении (как в sf_weekly_probe);
- 1m-bar: первое касание в реальной минуте (порядок внутри дня виден).
Выборка: ~12 самых ликвидных имён с 1m, период 2022-01-01…2023-06-30 (внутри train).
Выход: reports/sf-resolution-probe-20261213.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
CANDLES = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
OUT = ROOT / "reports" / "sf-resolution-probe-20261213.json"
START, END = "2022-01-01", "2023-06-30"
H = 5
GEOMS = [(0.05, 0.02), (0.03, 0.015)]
N_NAMES = 12


def pick_names(panel: pd.DataFrame) -> list[str]:
    have = {p.name for p in CANDLES.iterdir() if p.is_dir() and (p / "1m.parquet").exists()}
    w = panel[(panel["day"] >= START) & (panel["day"] <= END)]
    liq = w.groupby("secid")["value"].median().sort_values(ascending=False)
    return [s for s in liq.index if s in have][:N_NAMES]


def load_1m(name: str) -> pd.DataFrame:
    d = pd.read_parquet(CANDLES / name / "1m.parquet")
    d["begin"] = pd.to_datetime(d["begin"], utc=True).dt.tz_convert("Europe/Moscow")
    d["day"] = d["begin"].dt.normalize().dt.tz_localize(None)
    return d[["day", "high", "low"]]


def main() -> None:
    panel = pd.read_parquet(PANEL)
    panel["day"] = pd.to_datetime(panel["day"])
    names = pick_names(panel)
    out: dict[str, object] = {"names": names, "period": [START, END], "geometries": {}}
    res: dict[tuple, list] = {g: [] for g in GEOMS}
    n_days = 0
    for name in names:
        g = panel[panel["secid"] == name].sort_values("day").reset_index(drop=True)
        g = g[(g["day"] >= START) & (g["day"] <= END)].reset_index(drop=True)
        if len(g) < 30:
            continue
        o, hi, lo = g["open"].to_numpy(float), g["high"].to_numpy(float), g["low"].to_numpy(float)
        days = g["day"].to_numpy()
        minute = load_1m(name)
        by_day = {d: (grp["high"].to_numpy(float), grp["low"].to_numpy(float)) for d, grp in minute.groupby("day")}
        for t in range(len(g) - H - 1):
            ent = o[t + 1]
            if not np.isfinite(ent) or ent <= 0:
                continue
            win_days = days[t + 1 : t + 1 + H]
            parts = [by_day[d] for d in win_days if d in by_day]
            if not parts:
                continue
            hi1 = np.concatenate([p[0] for p in parts])
            lo1 = np.concatenate([p[1] for p in parts])
            n_days += 1
            for tp, sl in GEOMS:
                tp_px, sl_px = ent * (1 + tp), ent * (1 - sl)
                # daily-bar (SL-first при совпадении в одном баре)
                d_first = "none"
                for j in range(H):
                    b = t + 1 + j
                    if lo[b] <= sl_px:
                        d_first = "sl"
                        break
                    if hi[b] >= tp_px:
                        d_first = "tp"
                        break
                # 1m-bar
                i_sl = int(np.argmax(lo1 <= sl_px)) if (lo1 <= sl_px).any() else -1
                i_tp = int(np.argmax(hi1 >= tp_px)) if (hi1 >= tp_px).any() else -1
                if i_sl < 0 and i_tp < 0:
                    m_first, bars = "none", -1
                elif i_tp < 0:
                    m_first, bars = "sl", i_sl
                elif i_sl < 0:
                    m_first, bars = "tp", i_tp
                else:
                    m_first, bars = ("tp", i_tp) if i_tp < i_sl else ("sl", i_sl)
                res[(tp, sl)].append((d_first, m_first, bars))

    for (tp, sl), rows in res.items():
        df = pd.DataFrame(rows, columns=["daily", "minute", "bars"])
        d_tp = (df["daily"] == "tp").mean()
        m_tp = (df["minute"] == "tp").mean()
        flipped = ((df["daily"] == "sl") & (df["minute"] == "tp")).mean()
        out["geometries"][f"tp{tp}_sl{sl}"] = {
            "n": int(len(df)),
            "hit_tp_first_daily": round(float(d_tp), 4),
            "hit_tp_first_1m": round(float(m_tp), 4),
            "delta_1m_minus_daily": round(float(m_tp - d_tp), 4),
            "share_daily_sl_but_1m_tp": round(float(flipped), 4),
            "share_daily_tp_but_1m_sl": round(float(((df["daily"] == "tp") & (df["minute"] == "sl")).mean()), 4),
            "median_bars_to_touch_1m": float(df.loc[df["bars"] > 0, "bars"].median()) if (df["bars"] > 0).any() else None,
        }
    out["n_name_days"] = int(n_days)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
