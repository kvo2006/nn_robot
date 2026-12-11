"""Перепроверка утверждений плана PLAN-20261211i (2026-12-11).

Проверяет четыре вещи, заявленные в плане числами:
 1) аукцион закрытия: доля рублёвого объёма минуты 18:45 MSK + «одиночный принт» (high==low);
 2) аукцион открытия: то же для 10:00 MSK;
 3) общность риска R событий: между-дневная доля дисперсии (ANOVA R²) — уточнение к 0.71;
 4) опционный актив: фактическое число строк по всем 13 активам (run.json покрывает подмножество).

Только чтение. Выход: reports/plan-verify-20261211.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LAKE = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936"
OPT = ROOT / "data/raw/options_history/RUN-20261204-142502-dbebb05"
PANEL = ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
DIV = ROOT / "data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet"
SAMPLE = 60


def auction_profile() -> dict:
    files = sorted(LAKE.glob("*/*/1m.parquet"))[:SAMPLE]
    vol = np.zeros(1440, dtype=np.float64)
    single = {"1845": [0, 0], "1000": [0, 0]}
    share_1845: list[float] = []
    share_1000: list[float] = []
    for f in files:
        df = pd.read_parquet(f, columns=["begin", "open", "high", "low", "close", "value"])
        if df.empty:
            continue
        msk = pd.to_datetime(df["begin"], utc=True).dt.tz_convert("Europe/Moscow")
        d = df.assign(day=msk.dt.date, mod=(msk.dt.hour * 60 + msk.dt.minute).to_numpy())
        for _, g in d.groupby("day", sort=False):
            v = g["value"].fillna(0.0)
            tot = float(v.sum())
            if tot <= 0 or len(g) < 30:
                continue
            mm = g["mod"].to_numpy()
            np.add.at(vol, mm, v.to_numpy())
            for mod_key, key in ((1125, "1845"), (600, "1000")):
                sel = mm == mod_key
                if sel.any():
                    single[key][0] += 1
                    row = g[sel].iloc[0]
                    if float(row["high"]) == float(row["low"]):
                        single[key][1] += 1
            share_1845.append(float(v[mm == 1125].sum()) / tot)
            share_1000.append(float(v[mm == 600].sum()) / tot)
    tot_all = float(vol.sum())
    prof = {f"{m // 60:02d}:{m % 60:02d}": round(float(vol[m] / tot_all), 5)
            for m in list(range(1128, 1141)) + list(range(590, 616))}
    return {
        "n_files": len(files),
        "n_days": len(share_1845),
        "share_1845_mean": round(float(np.mean(share_1845)), 5),
        "share_1845_median": round(float(np.median(share_1845)), 5),
        "share_1845_p90": round(float(np.quantile(share_1845, 0.90)), 5),
        "share_1000_mean": round(float(np.mean(share_1000)), 5),
        "share_1000_median": round(float(np.median(share_1000)), 5),
        "single_print_1845": f"{single['1845'][1]}/{single['1845'][0]}",
        "single_print_1000": f"{single['1000'][1]}/{single['1000'][0]}",
        "profile_value_share": prof,
    }


def commonness() -> dict:
    div = pd.read_parquet(DIV)
    panel = pd.read_parquet(PANEL)
    panel["day"] = pd.to_datetime(panel["day"])
    panel = panel.sort_values(["secid", "day"]).reset_index(drop=True)
    pc = panel.set_index(["secid", "day"]).sort_index()
    cal = {s: g["day"].to_numpy() for s, g in panel.groupby("secid", sort=False)}
    seg = panel.groupby("day")["segment"].first()
    seg.index = pd.to_datetime(seg.index)
    sd20 = (panel.pivot_table(index="day", columns="secid", values="close")
            .pct_change(fill_method=None).clip(-0.25, 0.25)
            .rolling(20, min_periods=15).std().shift(1))
    for c in ("last_buy_date", "record_date"):
        div[c] = pd.to_datetime(div[c], errors="coerce")
    rows = []
    for r in div.itertuples(index=False):
        if pd.isna(r.last_buy_date):
            continue
        d = cal.get(r.secid)
        if d is None:
            continue
        i = int(np.searchsorted(d, np.datetime64(r.last_buy_date), side="left"))
        if i + 1 >= len(d) or i == 0:
            continue
        d_lb, d_ex = pd.Timestamp(d[i]), pd.Timestamp(d[i + 1])
        try:
            pre = float(pc.loc[(r.secid, d_lb), "close"])
            o = float(pc.loc[(r.secid, d_ex), "open"])
            c = float(pc.loc[(r.secid, d_ex), "close"])
        except KeyError:
            continue
        sg = sd20.loc[d_lb, r.secid] if (d_lb in sd20.index and r.secid in sd20.columns) else np.nan
        sg = float(sg)
        if not (pre > 0 and o > 0 and np.isfinite(sg) and sg > 0):
            continue
        rows.append({"secid": r.secid, "d_ex": d_ex, "dyield": float(r.dividend_net) / pre,
                     "seg": seg.get(d_ex, "nan"), "sigma": sg, "ret": c / o - 1.0})
    ev = pd.DataFrame(rows)
    ev["R"] = -ev["ret"] / ev["sigma"]
    tv = ev[(ev["dyield"] > 0.003) & (ev["dyield"] < 0.20) & ev["seg"].isin(["train", "val"])]
    tv = tv.drop_duplicates(subset=["secid", "d_ex"]).copy()
    g = tv.groupby("d_ex")["R"]
    grand = float(tv["R"].mean())
    ss_tot = float(((tv["R"] - grand) ** 2).sum())
    ss_bet = float((g.size() * (g.mean() - grand) ** 2).sum())
    day_mean = tv.groupby("d_ex")["R"].transform("mean")
    var_tot = float(tv["R"].var())
    multi = tv.groupby("d_ex").size()
    return {
        "n_events": int(len(tv)),
        "n_days": int(tv["d_ex"].nunique()),
        "n_multi_event_days": int((multi > 1).sum()),
        "anova_r2_between_day": round(ss_bet / ss_tot, 4) if ss_tot > 0 else None,
        "var_of_day_means_over_var": round(float(day_mean.var()) / var_tot, 4) if var_tot > 0 else None,
        "note": "ANOVA R2 = SS_between/SS_total (корректная доля); второй столбец - прежняя грубая метрика",
    }


def options_rows() -> dict:
    out: dict[str, dict] = {}
    import pyarrow.parquet as pq
    for d in sorted(OPT.iterdir()):
        if not d.is_dir():
            continue
        files = sorted(d.rglob("*.parquet"))
        n_rows, ok = 0, 0
        for f in files:
            try:
                n_rows += int(pq.ParquetFile(f).metadata.num_rows)
                ok += 1
            except Exception:
                continue
        out[d.name] = {"files": len(files), "files_read": ok, "rows": n_rows}
    return {"assets": out, "rows_total": int(sum(v["rows"] for v in out.values()))}


def auction_window() -> dict:
    """Точная проверка: какой принт является аукционным (доля дней с high==low) и его вес."""
    files = sorted(LAKE.glob("*/*/1m.parquet"))[:SAMPLE]
    win = [9 * 60 + 55 + i for i in range(8)] + [18 * 60 + 38 + i for i in range(14)]
    single = {m: [0, 0] for m in win}
    share = {m: [] for m in win}
    for f in files:
        df = pd.read_parquet(f, columns=["begin", "open", "high", "low", "close", "value"])
        if df.empty:
            continue
        msk = pd.to_datetime(df["begin"], utc=True).dt.tz_convert("Europe/Moscow")
        d = df.assign(day=msk.dt.date, mod=(msk.dt.hour * 60 + msk.dt.minute).to_numpy())
        for _, g in d.groupby("day", sort=False):
            v = g["value"].fillna(0.0)
            tot = float(v.sum())
            if tot <= 0 or len(g) < 30:
                continue
            mm = g["mod"].to_numpy()
            for m in win:
                sel = mm == m
                if not sel.any():
                    continue
                single[m][0] += 1
                row = g[sel].iloc[0]
                if float(row["high"]) == float(row["low"]):
                    single[m][1] += 1
                share[m].append(float(v[sel].sum()) / tot)
    out = {}
    for m in win:
        if share[m]:
            out[f"{m // 60:02d}:{m % 60:02d}"] = {
                "single_print_share": round(single[m][1] / single[m][0], 4),
                "day_share_mean": round(float(np.mean(share[m])), 5),
                "day_share_median": round(float(np.median(share[m])), 5),
                "n_day_name": single[m][0],
            }
    return out


def main() -> None:
    res = {
        "auction": auction_profile(),
        "auction_window": auction_window(),
        "commonness": commonness(),
        "options": options_rows(),
    }
    path = ROOT / "reports" / "plan-verify-20261211.json"
    path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))



if __name__ == "__main__":
    main()
