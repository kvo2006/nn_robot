"""First-touch barrier по 1m: сетка геометрий TP/SL, hit-rate и EV по силе сигнала.
Отвечает: может ли ОТБОР (модель) давать сделку целевого профиля (p~0.70, EV>=0.75R)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT: dict[str, object] = {}
CANDLES = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
cov = pd.read_csv(ROOT / ".tmp/diag4_coverage.csv")
names = list(cov.sort_values("days", ascending=False)["secid"].head(45))

feat = pd.read_parquet(ROOT / ".tmp/verify2_feat.parquet")
panel = pd.read_parquet(ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet")
panel["day"] = pd.to_datetime(panel["day"])
days_idx = pd.DatetimeIndex(np.sort(panel["day"].unique()))
col = pd.Index(np.sort(panel["secid"].unique()))
P = lambda c: panel.pivot_table(index="day", columns="secid", values=c).reindex(index=days_idx, columns=col)
sig = -feat.pivot_table(index="day", columns="secid", values="late_eve").reindex(index=days_idx, columns=col).astype(float)
el = P("liquid20").fillna(0).astype(bool) & ~P("excluded").fillna(1).astype(bool)
sigma = (P("close").pct_change(fill_method=None).clip(-0.25, 0.25)
         .rolling(20, min_periods=15).std().shift(1))
rank = sig.where(el).rank(axis=1, pct=True, na_option="keep")
seg = panel.groupby("day")["segment"].first().reindex(days_idx)

GEOMS = ((0.3, 0.45), (0.4, 0.6), (0.6, 0.9), (0.8, 1.2))   # (k_tp, k_sl)
rows = []
for f in sorted(CANDLES.glob("*/1m.parquet")):
    name = f.parent.name
    if name not in names or name not in col:
        continue
    d = pq.read_table(f, columns=["begin", "open", "high", "low", "close"]).to_pandas()
    d["msk"] = pd.to_datetime(d["begin"]).dt.tz_convert("Europe/Moscow").dt.tz_localize(None)
    d["day"] = d["msk"].dt.normalize()
    d["tmin"] = d["msk"].dt.hour * 60 + d["msk"].dt.minute
    per_day = {}
    for day, g in d.groupby("day", sort=True):
        g = g.sort_values("tmin")
        t = g["tmin"].to_numpy()
        m = (t >= 600) & (t <= 1130)
        if m.sum() < 60:
            continue
        o = g["open"].to_numpy(float)[np.where(t >= 600)[0][0]]
        per_day[day.normalize()] = (o, g["high"].to_numpy(float)[m], g["low"].to_numpy(float)[m])
    sd = sigma[name].to_dict()
    sg = sig[name].to_dict()
    rk = rank[name].to_dict()
    ordered = sorted(per_day)
    for i in range(len(ordered) - 1):
        d0, d1 = ordered[i], ordered[i + 1]
        if (d1 - d0).days > 4:
            continue
        if d0 not in sg or not np.isfinite(sg[d0]) or d0 not in sd or not np.isfinite(sd[d0]):
            continue
        s0 = sg[d0]
        if not np.isfinite(s0) or s0 == 0 or sd[d0] <= 0:
            continue
        side = 1.0 if s0 > 0 else -1.0
        e, highs, lows = per_day[d1]
        if not np.isfinite(e) or e <= 0 or len(highs) < 60:
            continue
        for k_tp, k_sl in GEOMS:
            tp, sl = e * (1 + side * k_tp * sd[d0]), e * (1 - side * k_sl * sd[d0])
            hi_t = highs >= tp if side > 0 else lows <= tp
            lo_t = lows <= sl if side > 0 else highs >= sl
            a = np.argmax(hi_t) if hi_t.any() else 10**9
            b = np.argmax(lo_t) if lo_t.any() else 10**9
            if a == b == 10**9:
                continue
            R = k_tp if a < b else -k_sl
            rows.append((d0, name, side, rk[d0], k_tp, k_sl, R, 1 if a < b else 0))
    print("done", name, len(rows), flush=True)

tr = pd.DataFrame(rows, columns=["day", "secid", "side", "pct", "k_tp", "k_sl", "R", "hit"])
cost_R = 2 * 3e-4  # ~в R не переводим: стоимость 3 бп к notional >> мала против TP>=0.3*1.85%
tr["seg"] = tr["day"].map(seg)
print("trades:", len(tr), flush=True)

for (k_tp, k_sl) in GEOMS:
    sub = tr[(tr["k_tp"] == k_tp) & (tr["k_sl"] == k_sl)]
    rec = {}
    for tag, mask in (("tail2", (sub["pct"] >= 0.98) | (sub["pct"] <= 0.02)),
                      ("tail5", (sub["pct"] >= 0.95) | (sub["pct"] <= 0.05)),
                      ("tail10", (sub["pct"] >= 0.90) | (sub["pct"] <= 0.10)),
                      ("all", pd.Series(True, index=sub.index))):
        x = sub[mask]
        if len(x) < 50:
            continue
        rec[tag] = {
            "n": int(len(x)),
            "hit_rate": round(float(x["hit"].mean()), 3),
            "mean_R": round(float(x["R"].mean()), 3),
            "per_month": round(len(x) / max(len(pd.PeriodIndex(sub["day"], freq="M").unique()), 1), 1),
            "hit_train": round(float(x.loc[x["seg"] == "train", "hit"].mean()), 3),
            "hit_val": round(float(x.loc[x["seg"] == "val", "hit"].mean()), 3),
        }
    OUT[f"ktp{k_tp}_ksl{k_sl}"] = rec
    print(f"TP={k_tp}σ SL={k_sl}σ", json.dumps(rec, ensure_ascii=False), flush=True)

tr.to_parquet(ROOT / ".tmp/barrier_1m_trades.parquet", index=False)
for (k_tp, k_sl) in GEOMS:
    sub = tr[(tr["k_tp"] == k_tp) & (tr["k_sl"] == k_sl)]
    by = {}
    for tag, mask in (("long", sub["side"] > 0), ("short", sub["side"] < 0)):
        x = sub[mask]
        by[tag] = {"n": int(len(x)), "hit": round(float(x["hit"].mean()), 3), "mean_R": round(float(x["R"].mean()), 3)}
    seg_by = {s: {"hit": round(float(sub.loc[sub["seg"] == s, "hit"].mean()), 3),
                  "mean_R": round(float(sub.loc[sub["seg"] == s, "R"].mean()), 3)} for s in ("train", "val")}
    OUT[f"side_ktp{k_tp}_ksl{k_sl}"] = {"by_side": by, "by_segment": seg_by}
    print(f"side TP={k_tp} SL={k_sl}", json.dumps(OUT[f"side_ktp{k_tp}_ksl{k_sl}"], ensure_ascii=False), flush=True)

(ROOT / ".tmp/barrier_1m.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False), encoding="utf-8")
print("saved .tmp/barrier_1m.json")
