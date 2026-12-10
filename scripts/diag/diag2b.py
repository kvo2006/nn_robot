"""Диагностика 2b: спред квинтилей ТОЛЬКО на активных днях + канонная книга со сменой знака
+ потолок тайминг-оверлея (маски через numpy, как в судье)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nn_robot.data import xsec_eval as xe  # noqa: E402

OUT: dict[str, object] = {}
panel = pd.read_parquet(ROOT / xe.DEFAULT_PANEL)
close, open_ = xe.wide(panel, "close"), xe.wide(panel, "open")
high, low, value = xe.wide(panel, "high"), xe.wide(panel, "low"), xe.wide(panel, "value")
r_next = xe.next_return(close)
el = (xe.wide(panel, "liquid20").astype(bool) & ~xe.wide(panel, "excluded").astype(bool))
active = pd.Series(el.sum(axis=1) >= xe.MIN_NAMES_PER_DAY, index=el.index)
seg = panel.groupby("day")["segment"].first()
seg.index = pd.to_datetime(seg.index)
seg = seg.reindex(close.index)
act = active.to_numpy()
seg_arr = seg.to_numpy()

sigs = {
    "short_close_loc": -((close - low) / (high - low).replace(0, np.nan)),
    "fade_overnight": -(open_ / close.shift(1) - 1.0),
    "lowturn_ref": xe.lowturn_signal(value),
}


def ir_mo(x: pd.Series) -> float | None:
    mo = x.groupby(pd.Series(x.index).dt.to_period("M")).sum().dropna()
    sd = mo.std(ddof=1)
    return round(float(mo.mean() / sd), 3) if sd and sd > 0 and len(mo) > 2 else None


for name, sig in sigs.items():
    r = sig.where(el).rank(axis=1, pct=True, na_option="keep")
    sp = ((r_next.where(r >= 0.8).mean(axis=1) - r_next.where(r <= 0.2).mean(axis=1)) * 1e4).to_numpy()
    rec = {}
    for s in ("train", "val"):
        m = act & (seg_arr == s)
        x = pd.Series(sp[m]).dropna()
        t = float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 2 else float("nan")
        rec["spread_" + s] = {"bps_day": round(float(x.mean()), 3), "t": round(t, 2), "active_days": int(len(x))}
    for hold in (1, 2, 3, 5):
        w = xe.build_book(sig, el, active, hold, xe.SIDE_FRAC).fillna(0.0)
        g = (w * r_next).sum(axis=1).fillna(0.0)
        turn = w.diff().abs().sum(axis=1).fillna(0.0)
        for cost_bp, tag in ((7, "net7"), (2, "net2")):
            net = g - cost_bp / 1e4 * turn
            for s in ("train", "val"):
                m = seg_arr == s
                rec[f"h{hold}_{tag}_{s}"] = {
                    "gross_bps_day": round(float(g.to_numpy()[m].mean()) * 1e4, 3),
                    "turn_day": round(float(turn.to_numpy()[m].mean()), 4),
                    "ir_mo": ir_mo(net[m]),
                }
    OUT[name] = rec
    print(name, json.dumps(rec, ensure_ascii=False), flush=True)

# --- тайминг-оверлей на канонной книге lowturn (hold 5) ----------------------
lt = sigs["lowturn_ref"]
w0 = xe.build_book(lt, el, active, xe.DEFAULT_HOLD, xe.SIDE_FRAC).fillna(0.0)
g0 = (w0 * r_next).sum(axis=1).fillna(0.0)
t0 = w0.diff().abs().sum(axis=1).fillna(0.0)
net0 = g0 - xe.DEFAULT_COST_ONE_WAY * t0
OUT["base"] = {s: {"ir_mo": ir_mo(net0[seg_arr == s]),
                   "gross_bps_day": round(float(g0.to_numpy()[seg_arr == s].mean()) * 1e4, 3),
                   "turn_day": round(float(t0.to_numpy()[seg_arr == s].mean()), 4)} for s in ("train", "val")}
print("base", json.dumps(OUT["base"], ensure_ascii=False), flush=True)

vol20 = g0.rolling(20, min_periods=10).std().shift(1)
vol250 = g0.rolling(250, min_periods=60).std().shift(1)
mom60 = g0.rolling(60, min_periods=30).sum().shift(1)
tgt = float(pd.Series(vol20.to_numpy()[seg_arr == "train"]).median())
overlays = {
    "voltarget": (tgt / vol20).clip(0.3, 2.0),
    "gate_high_vol": (vol20 / vol250).apply(lambda x: 0.0 if (x == x and x > 1.3) else 1.0),
    "strategy_mom": mom60.apply(lambda x: 1.0 if (x == x and x > 0) else 0.4),
}
for label, sc in overlays.items():
    s = sc.reindex(w0.index).fillna(1.0).clip(0.0, 2.0)
    ws = w0.mul(s, axis=0)
    g = (ws * r_next).sum(axis=1).fillna(0.0)
    tt = ws.diff().abs().sum(axis=1).fillna(0.0)
    net = g - xe.DEFAULT_COST_ONE_WAY * tt
    rec = {sg: {"ir_mo": ir_mo(net[seg_arr == sg]),
                "pct_mo": round(float(net.to_numpy()[seg_arr == sg].mean()) * 21 * 100, 3)} for sg in ("train", "val")}
    rec["mean_scale"] = round(float(s.to_numpy().mean()), 3)
    OUT["overlay_" + label] = rec
    print("overlay", label, json.dumps(rec, ensure_ascii=False), flush=True)

mo = net0.groupby(pd.Series(net0.index).dt.to_period("M")).sum()
orc = {}
for s in ("train", "val"):
    x = mo[mo.index <= pd.Period("2023-09", "M")] if s == "train" else mo[mo.index > pd.Period("2023-09", "M")]
    pos = x[x > 0]
    orc[s] = {"ir_all": ir_mo(x), "ir_pos_only": ir_mo(pos), "n_months": int(len(x)),
              "n_pos": int((x > 0).sum()), "mean_pct": round(float(x.mean()), 3)}
OUT["oracle_month_timing"] = orc
print("oracle", json.dumps(orc, ensure_ascii=False))
(ROOT / ".tmp/diag2b.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False), encoding="utf-8")
print("saved .tmp/diag2b.json")
