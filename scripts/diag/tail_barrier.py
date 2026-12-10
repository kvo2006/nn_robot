"""Отбор как решающий вклад: барьеры внутри сессии D+1, hit-rate/EV по силе сигнала."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT: dict[str, object] = {}

hl = pd.read_parquet(ROOT / ".tmp/main_hl.parquet")
feat = pd.read_parquet(ROOT / ".tmp/verify2_feat.parquet")
panel = pd.read_parquet(ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet")
panel["day"] = pd.to_datetime(panel["day"])
days = pd.DatetimeIndex(np.sort(panel["day"].unique()))
col = pd.Index(np.sort(panel["secid"].unique()))
P = lambda c: panel.pivot_table(index="day", columns="secid", values=c).reindex(index=days, columns=col)
W = lambda df, c: df.pivot_table(index="day", columns="secid", values=c).reindex(index=days, columns=col).astype(float)

op, cm = W(hl, "open_main"), W(hl, "close_main")
hi, lo = W(hl, "high_main"), W(hl, "low_main")
ce = W(hl, "close_eve")
sig = -W(feat, "late_eve")                       # фейд: >0 => ожидаем рост на D+1
el = P("liquid20").fillna(0).astype(bool) & ~P("excluded").fillna(1).astype(bool)
seg = panel.groupby("day")["segment"].first().reindex(days)

sigma = (P("close").pct_change(fill_method=None).clip(-0.25, 0.25)
         .rolling(20, min_periods=15).std().shift(1))   # PIT на день D, winsorized
print("sigma median %:", round(float(np.nanmedian(sigma.to_numpy())) * 100, 3), flush=True)
rank = sig.where(el).rank(axis=1, pct=True, na_option="keep")

# сдвиг на D+1: вход на открытии следующего дня, барьеры в его основной сессии
nxt = lambda df: df.shift(-1).to_numpy(float)
OP, CM, HI, LO, SG, RK, EL = nxt(op), nxt(cm), nxt(hi), nxt(lo), sigma.to_numpy(float), rank.to_numpy(float), el.to_numpy()
SIDE_SIG = sig.to_numpy(float)


def simulate(k_sl: float, k_tp: float, cost_bp: float = 3.0) -> pd.DataFrame:
    """Возвращает кадр сделок: (day_idx, secid_idx, side, pct, R_net, hit)."""
    rows = []
    for i in range(len(days) - 1):
        for j in np.where(EL[i] & np.isfinite(SIDE_SIG[i]) & np.isfinite(OP[i]) & np.isfinite(OP[i]))[0]:
            # OP[i] = open_main дня i+1 (сдвиг), SG[i] = sigma на день i
            e = OP[i][j]
            sd = SG[i][j]
            if not np.isfinite(e) or not np.isfinite(sd) or sd <= 0 or e <= 0:
                continue
            side = 1.0 if SIDE_SIG[i][j] > 0 else -1.0
            tp = e * (1 + side * k_tp * sd)
            sl = e * (1 - side * k_sl * sd)
            h, l, c = HI[i][j], LO[i][j], CM[i][j]
            if not (np.isfinite(h) and np.isfinite(l) and np.isfinite(c)):
                continue
            hit_tp = (h >= tp) if side > 0 else (l <= tp)
            hit_sl = (l <= sl) if side > 0 else (h >= sl)
            if hit_tp and hit_sl:
                R, hit = -k_sl, 0            # консервативно: оба барьера -> SL
            elif hit_tp:
                R, hit = k_tp, 1
            elif hit_sl:
                R, hit = -k_sl, 0
            else:
                R, hit = (c - e) / (k_sl * sd * e) * side, 0
            rows.append((i, j, side, RK[i][j], R - (2 * cost_bp / 1e4) / (k_sl * sd), hit))
    return pd.DataFrame(rows, columns=["i", "j", "side", "pct", "R", "hit"])


def summarize(tr: pd.DataFrame, tag: str, buckets=((0.02, 1.0), (0.05, 0.95), (0.10, 0.90), (0.20, 0.80), (0.0, 1.0))) -> None:
    rec = {}
    sd = np.array([days[i] for i in tr["i"]])
    for lo_p, hi_p in buckets:
        sel = tr[(tr["pct"] >= hi_p) | (tr["pct"] <= lo_p)] if lo_p > 0 else tr
        if len(sel) == 0:
            continue
        m_sel = pd.Series(sd[sel.index.to_numpy()]) if False else None
        mon = pd.DatetimeIndex([days[i] for i in sel["i"]])
        n_months = len(pd.PeriodIndex(mon, freq="M").unique())
        rec[f"pct>={hi_p:.2f}/<={lo_p:.2f}"] = {
            "n_trades": int(len(sel)),
            "trades_per_month": round(len(sel) / max(n_months, 1), 2),
            "hit_rate": round(float(sel["hit"].mean()), 3),
            "mean_R_net": round(float(sel["R"].mean()), 3),
            "pct_R_positive": round(float((sel["R"] > 0).mean()), 3),
        }
    OUT[tag] = rec
    print(tag, json.dumps(rec, ensure_ascii=False, indent=1), flush=True)


for k_sl, k_tp in ((1.0, 1.5), (1.0, 2.0), (0.7, 2.1)):
    tr = simulate(k_sl, k_tp)
    tr = tr[tr["pct"].notna()]
    summarize(tr, f"ksl{k_sl}_ktp{k_tp}")

# сильнейшие 10 сделок в месяц (как в цели) — чистая селекция по |pct-0.5|
tr = simulate(1.0, 1.5)
tr = tr[tr["pct"].notna()].copy()
tr["strength"] = (tr["pct"] - 0.5).abs()
tr["month"] = pd.PeriodIndex([days[i] for i in tr["i"]], freq="M")
top = tr.sort_values("strength", ascending=False).groupby("month").head(10)
OUT["top10_per_month"] = {
    "n": int(len(top)), "hit_rate": round(float(top["hit"].mean()), 3),
    "mean_R_net": round(float(top["R"].mean()), 3),
    "win_share": round(float((top["R"] > 0).mean()), 3),
    "min_strength": round(float(top["strength"].min()), 4),
}
print("top10", OUT["top10_per_month"], flush=True)
(ROOT / ".tmp/tail_barrier.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False), encoding="utf-8")
print("saved .tmp/tail_barrier.json")
