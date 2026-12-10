"""Placebo «против монетки»: перестановка сигнала внутри дня (сохраняем оборот, убиваем информацию)
+ статистическая мощность IR. Отвечает на вопрос: значимо ли книга лучше случайной."""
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
P = lambda c: panel.pivot_table(index="day", columns="secid", values=c).reindex(index=days, columns=col)
late = -(feat.pivot_table(index="day", columns="secid", values="late_eve").reindex(index=days, columns=col).astype(float))
op = feat.pivot_table(index="day", columns="secid", values="open_main").reindex(index=days, columns=col)
cm = feat.pivot_table(index="day", columns="secid", values="close_main").reindex(index=days, columns=col)
T1 = cm.shift(-1) / op.shift(-1) - 1.0
el = P("liquid20").fillna(0).astype(bool) & ~P("excluded").fillna(1).astype(bool)
seg = panel.groupby("day")["segment"].first().reindex(days)
active = (el.sum(axis=1) >= 40).to_numpy()
S, TG, M = late.to_numpy(float), T1.to_numpy(float), el.to_numpy()
vals = M & np.isfinite(S) & np.isfinite(TG)
names = M.sum(axis=1)


def book_net(sig: np.ndarray, hold: int = 2, cost: float = 3e-4, side: float = 0.2) -> pd.Series:
    """Книга top/bottom side по доступным именам дня (как в судье: ранг внутри доступных),
    hold-транши; net = gross - cost*turn. Активный день = >=40 eligible (конвенция канона)."""
    w = np.zeros_like(sig)
    for i in range(sig.shape[0]):
        if names[i] < 40:
            continue
        k = vals[i]
        if k.sum() < 15:
            continue
        s = sig[i][k]
        r = pd.Series(s).rank(pct=True).to_numpy()
        lw = r > 1 - side
        sw = r <= side
        w[i][k] = (lw / max(lw.sum(), 1)) * 0.5 - (sw / max(sw.sum(), 1)) * 0.5
    W = pd.DataFrame(w, index=days).rolling(hold, min_periods=1).mean().to_numpy()
    g = np.nansum(W * np.nan_to_num(TG), axis=1)
    turn = np.nansum(np.abs(np.diff(W, axis=0, prepend=0.0)), axis=1)
    return pd.Series(g - cost * turn, index=days)


def mean_ic(sig: np.ndarray) -> float:
    """Средний дневной ранговый IC (Спирмен) по активным дням — та же величина, что в судье."""
    from scipy.stats import spearmanr
    ics = []
    for i in range(sig.shape[0]):
        if names[i] < 40:
            continue
        k = vals[i]
        if k.sum() < 15:
            continue
        a, b = sig[i][k], TG[i][k]
        if np.ptp(a) == 0:
            continue
        ics.append(spearmanr(a, b).statistic)
    return float(np.nanmean(ics))


def ir(s: pd.Series) -> float:
    mo = s.resample("ME").sum()
    cnt = (np.abs(s) > 0).resample("ME").sum()
    mo = mo[cnt >= 5].dropna()
    sd = mo.std(ddof=1)
    return float(mo.mean() / sd) if (len(mo) > 2 and sd > 0) else 0.0


real = book_net(S)
OUT["real"] = {"ir_all": round(ir(real), 3),
               "ir_train": round(ir(real[seg == "train"]), 3),
               "ir_val": round(ir(real[seg == "val"]), 3),
               "mean_ic": round(mean_ic(S), 5)}

rng = np.random.default_rng(20261210)
placebo, placebo_ic = [], []
for it in range(200):
    sp = np.full_like(S, np.nan)
    for i in range(S.shape[0]):
        k = vals[i]
        if k.sum() < 15:
            continue
        sp[i][k] = rng.permutation(S[i][k])   # та же кросс-секция значений, но перемешана
    placebo.append(ir(book_net(sp)))
    placebo_ic.append(mean_ic(sp))
    if it % 50 == 0:
        print("placebo", it, flush=True)
placebo = np.array(placebo)
placebo_ic = np.array(placebo_ic)
OUT["placebo"] = {"n": 200, "mean": round(float(placebo.mean()), 3),
                  "sd": round(float(placebo.std(ddof=1)), 3),
                  "q95": round(float(np.quantile(placebo, 0.95)), 3),
                  "max": round(float(placebo.max()), 3),
                  "p_real_ge": round(float((placebo >= OUT["real"]["ir_all"]).mean()), 4)}
OUT["placebo_ic"] = {"n": 200, "mean": round(float(placebo_ic.mean()), 5),
                     "sd": round(float(placebo_ic.std(ddof=1)), 5),
                     "q95": round(float(np.quantile(placebo_ic, 0.95)), 5),
                     "p_real_ge": round(float((placebo_ic >= OUT["real"]["mean_ic"]).mean()), 4)}
print("real", OUT["real"], flush=True)
print("placebo book", OUT["placebo"], flush=True)
print("placebo ic", OUT["placebo_ic"], flush=True)
real_ir = OUT["real"]["ir_all"]

# --- статистическая мощность: t = IR * sqrt(N_months) ------------------------
n_tr = int(((seg == "train")).sum() / 21)
n_all = int(len(days) / 21)
OUT["power"] = {
    "months_train_approx": n_tr,
    "t_real_train": round(real_ir * np.sqrt(max(n_tr, 1)), 2),
    "t_real_all": round(real_ir * np.sqrt(max(n_all, 1)), 2),
    "months_needed_for_t2_at_ir": {f"{x}": int(np.ceil((2 / x) ** 2)) for x in (0.261, 0.45, 0.60, 0.822)},
    "ir_needed_for_t2_in_24_months": round(2 / np.sqrt(24), 3),
    "ir_needed_for_t2_in_36_months": round(2 / np.sqrt(36), 3),
}
print("power", OUT["power"], flush=True)
(ROOT / ".tmp/placebo_lp.json").write_text(json.dumps(OUT, indent=2, ensure_ascii=False), encoding="utf-8")
print("saved .tmp/placebo_lp.json")
