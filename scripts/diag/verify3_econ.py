"""Проверка 3: экономика на таргете T1 (только основная сессия), PIT-вселенная,
свои веса/оборот/IR, month-block bootstrap, корреляция с lowturn."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT: dict[str, object] = {}

feat = pd.read_parquet(ROOT / ".tmp/verify2_feat.parquet")
panel = pd.read_parquet(ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet")
panel["day"] = pd.to_datetime(panel["day"])
days = pd.DatetimeIndex(np.sort(panel["day"].unique()))
col = pd.Index(np.sort(panel["secid"].unique()))


def W(colname: str) -> pd.DataFrame:
    return (feat.pivot_table(index="day", columns="secid", values=colname)
            .reindex(index=days, columns=col).astype(float))


late = -W("late_eve")
op, cm, ce = W("open_main"), W("close_main"), W("close_eve")
T1 = cm.shift(-1) / op.shift(-1) - 1.0
el = (panel.pivot_table(index="day", columns="secid", values="liquid20").reindex(index=days, columns=col)
      .fillna(0).astype(bool)
      & ~panel.pivot_table(index="day", columns="secid", values="excluded").reindex(index=days, columns=col)
      .fillna(1).astype(bool))
value = panel.pivot_table(index="day", columns="secid", values="value").reindex(index=days, columns=col)
seg = panel.groupby("day")["segment"].first().reindex(days)
active = el.sum(axis=1) >= 40
seg_arr = seg.to_numpy()


def book(sig: pd.DataFrame, hold: int, elm: pd.DataFrame, act: pd.Series, side: float = 0.2) -> pd.DataFrame:
    r = sig.where(elm).rank(axis=1, pct=True, na_option="keep")
    lw = (r > 1 - side).astype(float)
    sw = (r <= side).astype(float)
    lw = lw.div(lw.sum(axis=1).replace(0, np.nan), axis=0) * 0.5
    sw = sw.div(sw.sum(axis=1).replace(0, np.nan), axis=0) * 0.5
    w = (lw - sw).where(act, 0.0)
    return w.rolling(hold, min_periods=1).mean().fillna(0.0)


def monthly_ir(x: pd.Series, expo: pd.Series, min_days: int = 5) -> dict:
    """IR по месячным суммам; месяцы с <min_days экспозиции отбрасываются (иначе нули завышают IR)."""
    mo = x.resample("ME").sum()
    cnt = expo.resample("ME").sum()
    keep = cnt >= min_days
    mo = mo[keep].dropna()
    sd = mo.std(ddof=1)
    return {"ir": round(float(mo.mean() / sd), 3) if (len(mo) > 2 and sd > 0) else None,
            "mean_pct": round(float(mo.mean()) * 100, 3) if len(mo) else None,
            "n_months": int(len(mo)), "worst_pct": round(float(mo.min()) * 100, 2) if len(mo) else None}


def rep(net: pd.Series, expo: pd.Series, tag: str) -> dict:
    rec = {"all": monthly_ir(net, expo)}
    for s in ("train", "val"):
        rec[s] = monthly_ir(net[seg == s], expo[seg == s])
    OUT[tag] = rec
    print(tag, json.dumps(rec, ensure_ascii=False), flush=True)
    return rec


# --- PIT-вселенная: имена с >=400 валидными днями ТОЛЬКО в train -------------
valid = late.notna().to_numpy() & el.to_numpy()
n_train = valid[(seg == "train").to_numpy()].sum(axis=0)
pit = col[n_train >= 400]
print("PIT names:", len(pit), "| full-period names:", int((valid.sum(axis=0) >= 400).sum()), flush=True)
OUT["universe"] = {"pit_names": int(len(pit)), "full_period_names": int((valid.sum(axis=0) >= 400).sum())}

for scope, cols, min_names in (("pit", pit, 15), ("all", col, 40)):
    sub_el = el.loc[:, cols]
    sub_act = sub_el.sum(axis=1) >= min_names
    for hold in (1, 2):
        b = book(late.loc[:, cols], hold, sub_el, sub_act)
        g = (b * T1.loc[:, cols]).sum(axis=1).fillna(0.0)
        turn = b.diff().abs().sum(axis=1).fillna(0.0)
        expo = turn > 0
        rec = {"n_exposure_days": int(expo.sum()),
               "gross_bps_expoday": round(float(g[expo].mean()) * 1e4, 2),
               "turn_expoday": round(float(turn[expo].mean()), 3),
               "names_per_day_median": int(sub_el[expo].sum(axis=1).median()) if expo.any() else 0}
        OUT[f"diag_{scope}_h{hold}"] = rec
        print(scope, "h", hold, rec, flush=True)
        for cb in (5, 3):
            rep(g - cb / 1e4 * turn, expo, f"book_{scope}_h{hold}_net{cb}")

# --- корреляция с lowturn (своя реализация) ---------------------------------
r = -((value - value.rolling(20, min_periods=12).mean())
      / value.rolling(20, min_periods=12).std().replace(0, np.nan))
act_all = el.sum(axis=1) >= 40
bl = book(r, 5, el, act_all)
pl = (bl * T1).sum(axis=1).fillna(0.0)
b2 = book(late, 2, el, act_all)
p2 = (b2 * T1).sum(axis=1).fillna(0.0)
OUT["corr_pnl_lowturn_late"] = round(float(pl.corr(p2)), 4)
print("P&L corr lowturn vs late_eve:", OUT["corr_pnl_lowturn_late"], flush=True)
n_lt = pl - 3 / 1e4 * bl.diff().abs().sum(axis=1).fillna(0.0)
n_late = p2 - 3 / 1e4 * b2.diff().abs().sum(axis=1).fillna(0.0)
ex_lt = bl.diff().abs().sum(axis=1).fillna(0.0) > 0
ex_late = b2.diff().abs().sum(axis=1).fillna(0.0) > 0
rep(n_lt, ex_lt, "lowturn_h5_net3_T1")
rep(n_late, ex_late, "late_h2_net3_T1")
rep(0.5 * n_lt + 0.5 * n_late, ex_lt | ex_late, "combined_5050_net3_T1")

# --- корректный month-block bootstrap на val (IR пересчитывается на ресэмпле) --
mo = n_late[seg == "val"].resample("ME").sum()
cnt = ex_late[seg == "val"].resample("ME").sum()
mo = mo[cnt >= 5].dropna().to_numpy()
rng = np.random.default_rng(20261210)
irs = []
for _ in range(2000):
    s = rng.choice(mo, size=len(mo), replace=True)
    if s.std(ddof=1) > 0:
        irs.append(float(s.mean() / s.std(ddof=1)))
OUT["bootstrap_val_late_h2_net3"] = {"point_ir": round(float(mo.mean() / mo.std(ddof=1)), 3) if mo.std(ddof=1) > 0 else None,
                                    "boot_mean_ir": round(float(np.mean(irs)), 3),
                                    "lb_5pct": round(float(np.quantile(irs, 0.05)), 3),
                                    "n_months": int(len(mo))}
print("bootstrap", OUT["bootstrap_val_late_h2_net3"], flush=True)

(ROOT / ".tmp/verify3_econ.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False), encoding="utf-8")
print("saved .tmp/verify3_econ.json")
