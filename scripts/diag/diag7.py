"""Диагностика 7: ортогональность late_eve к lowturn и IR объединённой книги (ΣIR²)."""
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
value = xe.wide(panel, "value")
el = (xe.wide(panel, "liquid20").astype(bool) & ~xe.wide(panel, "excluded").astype(bool))
active = pd.Series(el.sum(axis=1) >= xe.MIN_NAMES_PER_DAY, index=el.index)
seg = panel.groupby("day")["segment"].first()
seg.index = pd.to_datetime(seg.index)
seg = seg.reindex(close.index)
act = active.to_numpy()

sig_lt = xe.lowturn_signal(value)
sig_eve = -feat.pivot_table(index="day", columns="secid", values="late_eve").reindex(
    index=close.index, columns=close.columns)

# ортогональность (дневная ранговая корреляция сигналов)
r1 = sig_lt.where(el).rank(axis=1, pct=True, na_option="keep")
r2 = sig_eve.where(el).rank(axis=1, pct=True, na_option="keep")
c = r1.corrwith(r2, axis=1).dropna()
OUT["rank_corr_signals"] = {"mean": round(float(c.mean()), 4), "n_days": int(len(c)),
                            "t": round(float(c.mean() / (c.std(ddof=1) / np.sqrt(len(c)))), 2)}
print("signal rank corr", OUT["rank_corr_signals"], flush=True)

b1 = xe.build_book(sig_lt, el, active, 5, 0.20).fillna(0.0)
b2 = xe.build_book(sig_eve, el, active, 2, 0.20).fillna(0.0)
tgt_lt = xe.next_return(close)
tgt_eve = close.shift(-1) / open_.shift(-1) - 1.0
n1 = (b1 * tgt_lt).sum(axis=1).fillna(0.0) - 3 / 1e4 * b1.diff().abs().sum(axis=1).fillna(0.0)
n2 = (b2 * tgt_eve).sum(axis=1).fillna(0.0) - 3 / 1e4 * b2.diff().abs().sum(axis=1).fillna(0.0)
p1 = (b1 * tgt_lt).sum(axis=1).fillna(0.0)
p2 = (b2 * tgt_eve).sum(axis=1).fillna(0.0)
OUT["pnl_corr"] = round(float(p1.corr(p2)), 4)
print("pnl corr", OUT["pnl_corr"], flush=True)


def rep(x: pd.Series, tag: str) -> dict[str, object]:
    mo = x.resample("ME").sum()
    sd = mo.std(ddof=1)
    a = x.to_numpy()[act]
    rec = {"ir_mo_all": round(float(mo.mean() / sd), 3) if sd and sd > 0 else None,
           "bps_day": round(float(np.nanmean(a)) * 1e4, 2),
           "sigma_day_bps": round(float(np.nanstd(a, ddof=1)) * 1e4, 2),
           "pct_mo": round(float(mo.mean()) * 100, 3),
           "dd_p5_mo": round(float(mo.quantile(0.05)) * 100, 2),
           "worst_mo": round(float(mo.min()) * 100, 2)}
    for s in ("train", "val"):
        m = seg == s
        xm = x[m].resample("ME").sum()
        sd2 = xm.std(ddof=1)
        rec[f"ir_mo_{s}"] = round(float(xm.mean() / sd2), 3) if sd2 and sd2 > 0 else None
        rec[f"pct_mo_{s}"] = round(float(xm.mean()) * 100, 3)
    OUT[tag] = rec
    print(tag, json.dumps(rec, ensure_ascii=False), flush=True)
    return rec


rep(n1, "lowturn_h5_net3")
rep(n2, "late_eve_q20h2_net3")
rep(0.5 * n1 + 0.5 * n2, "combined_5050_net3")
rep(0.7 * n1 + 0.3 * n2, "combined_7030_net3")
ir1, ir2 = OUT["lowturn_h5_net3"]["ir_mo_all"], OUT["late_eve_q20h2_net3"]["ir_mo_all"]
OUT["sigma_ir2"] = round(ir1**2 + ir2**2, 4)
OUT["ir_p_formula_rho0"] = round(float(np.sqrt(ir1**2 + ir2**2)), 3)
print("SigmaIR2", OUT["sigma_ir2"], "IR_p(rho=0)", OUT["ir_p_formula_rho0"])

(ROOT / ".tmp/diag7.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False), encoding="utf-8")
print("saved .tmp/diag7.json")
