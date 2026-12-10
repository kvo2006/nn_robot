"""Диагностика 6: экономика чистого сигнала late_eve -> open(D+1)..close(D+1).
IR/σ, концентрация (квинтили/децили), hold, β-нейтраль, cost-ladder."""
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
feat = pd.read_parquet(ROOT / ".tmp/diag5_feat.parquet")
panel = pd.read_parquet(ROOT / xe.DEFAULT_PANEL)
close, open_ = xe.wide(panel, "close"), xe.wide(panel, "open")
el = (xe.wide(panel, "liquid20").astype(bool) & ~xe.wide(panel, "excluded").astype(bool))
active = pd.Series(el.sum(axis=1) >= xe.MIN_NAMES_PER_DAY, index=el.index)
seg = panel.groupby("day")["segment"].first()
seg.index = pd.to_datetime(seg.index)
seg = seg.reindex(close.index)
act, seg_arr = active.to_numpy(), seg.to_numpy()
tgt = close.shift(-1) / open_.shift(-1) - 1.0        # чистый: открытие D+1 -> закрытие D+1
sig = -feat.pivot_table(index="day", columns="secid", values="late_eve").reindex(
    index=close.index, columns=close.columns)


def stats(net: pd.Series) -> dict[str, object]:
    a = net.to_numpy()[act]
    a = a[~np.isnan(a)]
    mo = net.resample("ME").sum()
    mo = mo[mo.index <= close.index.max()]
    sd = mo.std(ddof=1)
    return {"bps_day_active": round(float(a.mean()) * 1e4, 3),
            "sigma_day_bps": round(float(a.std(ddof=1)) * 1e4, 2),
            "ir_mo": round(float(mo.mean() / sd), 3) if sd and sd > 0 else None,
            "pct_mo": round(float(mo.mean()) * 100, 3),
            "n_active": int(len(a))}


book_h = {}
for side, tag in ((0.20, "q20"), (0.10, "d10"), (0.05, "d5")):
    for hold in (1, 2, 3):
        b = xe.build_book(sig, el, active, hold, side).fillna(0.0)
        g = (b * tgt).sum(axis=1).fillna(0.0)
        turn = b.diff().abs().sum(axis=1).fillna(0.0)
        rec = {"gross": stats(g)}
        for cb in (5, 3, 2):
            rec[f"net{cb}"] = stats(g - cb / 1e4 * turn)
        rec["turn_active"] = round(float(turn.to_numpy()[act].mean()), 3)
        for s in ("train", "val"):
            rec[f"ir_val_{s}"] = None
        # сегментный IR для net5
        net5 = g - 5 / 1e4 * turn
        for s in ("train", "val"):
            x = net5[seg_arr == s].to_numpy() if False else net5[seg == s]
            mo = x.resample("ME").sum()
            sd = mo.std(ddof=1)
            rec[f"ir_mo_net5_{s}"] = round(float(mo.mean() / sd), 3) if sd and sd > 0 else None
        book_h[f"{tag}_h{hold}"] = rec
        print(tag, "h", hold, json.dumps(rec, ensure_ascii=False), flush=True)
OUT["books"] = book_h

# β-нейтраль: резидуализация tgt по рыночному фактору (el-среднее) и vol-targeting
mkt = tgt.where(el).mean(axis=1)
beta = {}
for col in close.columns:
    y = tgt[col]
    x = mkt
    cov = y.rolling(120, min_periods=60).cov(x)
    var = x.rolling(120, min_periods=60).var()
    beta[col] = cov / var
beta = pd.DataFrame(beta)
tgt_bn = tgt - beta.mul(mkt, axis=0)
for hold in (1, 2):
    b = xe.build_book(sig, el, active, hold, 0.10).fillna(0.0)
    g = (b * tgt_bn).sum(axis=1).fillna(0.0)
    turn = b.diff().abs().sum(axis=1).fillna(0.0)
    rec = {"gross": stats(g), "turn_active": round(float(turn.to_numpy()[act].mean()), 3)}
    for cb in (5, 3):
        rec[f"net{cb}"] = stats(g - cb / 1e4 * turn)
    OUT[f"beta_neutral_d10_h{hold}"] = rec
    print("beta-neutral d10 h", hold, json.dumps(rec, ensure_ascii=False), flush=True)

(ROOT / ".tmp/diag6.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False), encoding="utf-8")
print("saved .tmp/diag6.json")
