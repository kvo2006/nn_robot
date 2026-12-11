"""EV-бюджет события: качество (dyield-квинтиль) x издержки -> net R, частота, DD, hit.

Назначение: числа для PLAN-20261211i (арифметика бюджета, не новая гипотеза).
Конструкция R как в scripts/diag/verify5c.py: R = -ret/sigma, ret = close(d_ex)/open(d_ex)-1,
sigma = std20 дневных доходностей (PIT: shift(1)). Только seg in {train,val}; test не читается.

Сценарии издержек в единицах sigma (R): c=0.2133 (измерено E1), 0.10, 0.05.
Выход: reports/plan-ev-budget-20261211.json + печать сводки.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DIV = ROOT / "data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet"
PANEL = ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
RISK = 0.004          # 0.4 % equity на сделку (не меняется)
TARGET_MONTH = 2.914  # %/мес = цель 9 %/кв
COSTS = (0.2133, 0.10, 0.05)
MIN_N_MONTH = 8       # цель 6-10 сделок/мес


def build_events() -> pd.DataFrame:
    div = pd.read_parquet(DIV)
    panel = pd.read_parquet(PANEL)
    panel["day"] = pd.to_datetime(panel["day"])
    panel = panel.sort_values(["secid", "day"]).reset_index(drop=True)
    pc = panel.set_index(["secid", "day"]).sort_index()
    cal = {s: g["day"].to_numpy() for s, g in panel.groupby("secid", sort=False)}
    seg = panel.groupby("day")["segment"].first()
    seg.index = pd.to_datetime(seg.index)
    sd20 = (
        panel.pivot_table(index="day", columns="secid", values="close")
        .pct_change(fill_method=None)
        .clip(-0.25, 0.25)
        .rolling(20, min_periods=15)
        .std()
        .shift(1)
    )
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
        rows.append(
            {
                "secid": r.secid,
                "d_ex": d_ex,
                "month": d_ex.to_period("M").strftime("%Y-%m"),
                "dyield": float(r.dividend_net) / pre,
                "seg": seg.get(d_ex, "nan"),
                "sigma": sg,
                "gap": o / pre - 1.0,
                "ret": c / o - 1.0,
            }
        )
    ev = pd.DataFrame(rows)
    ev["R"] = -ev["ret"] / ev["sigma"]
    return ev


def boot_ci(x: np.ndarray, rng: np.random.Generator, b: int = 2000) -> tuple[float, float]:
    idx = rng.integers(0, len(x), size=(b, len(x)))
    m = x[idx].mean(axis=1)


    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def main() -> None:
    rng = np.random.default_rng(20261211)
    ev = build_events()
    tv = ev[
        (ev["dyield"] > 0.003) & (ev["dyield"] < 0.20) & ev["seg"].isin(["train", "val"])
    ].drop_duplicates(subset=["secid", "d_ex"]).copy()
    tv["q"] = pd.qcut(tv["dyield"], 5, labels=False, duplicates="drop")
    n_month = tv["month"].nunique()
    out: dict[str, object] = {
        "n_trainval": int(len(tv)),
        "n_months": int(n_month),
        "rate_per_month": round(len(tv) / n_month, 2),
        "n_test_events_read_but_never_used": int((ev["seg"] == "test").sum()),
        "quintiles": {},
        "cost_scenarios": {},
    }

    # 1) паспорт квинтилей (gross)
    for q, g in tv.groupby("q"):
        lo, hi = boot_ci(g["R"].to_numpy(), rng)
        out["quintiles"][int(q)] = {
            "n": int(len(g)),
            "rate_per_month": round(len(g) / n_month, 2),
            "dyield_mean_pct": round(float(g["dyield"].mean()) * 100, 2),
            "gap_mean_pct": round(float(g["gap"].mean()) * 100, 2),
            "R_gross": round(float(g["R"].mean()), 4),
            "R_ci95": [round(lo, 4), round(hi, 4)],
            "hit": round(float((g["R"] > 0).mean()), 4),
            "sigma_mean_pct": round(float(g["sigma"].mean()) * 100, 2),
        }

    # 2) бюджет при разных издержках + месячная книга top-k по dyield
    for c in COSTS:
        net = tv["R"] - c
        cov = tv["dyield"].rank(pct=True) >= 0.80  # Q5-аналог по доходности
        d: dict[str, object] = {
            "cost_sigma": c,
            "R_net_all": round(float(net.mean()), 4),
            "hit_net_all": round(float((net > 0).mean()), 4),
            "R_net_q5": round(float(net[cov].mean()), 4),
            "hit_net_q5": round(float((net[cov] > 0).mean()), 4),
            "rate_per_month_net_ge_target": round(float((net >= 0.72).sum()) / n_month, 2),
            "rate_per_month_q5_and_net_positive": round(float((net[cov] > 0).sum()) / n_month, 2),
        }
        for k in (8, 10):
            rk = tv.sort_values(["month", "dyield"], ascending=[True, False]).copy()
            rk["rk"] = rk.groupby("month").cumcount()
            sel = rk[rk["rk"] < k]
            mon = (sel["R"] - c).groupby(sel["month"]).sum() * RISK * 100.0
            d[f"book_top{k}"] = {
                "n_months": int(len(mon)),
                "n_trades": int(len(sel)),
                "rate_per_month": round(len(sel) / n_month, 2),
                "mean_pct_month": round(float(mon.mean()), 3),
                "p5_pct_month": round(float(mon.quantile(0.05)), 3),
                "worst_pct_month": round(float(mon.min()), 3),
                "hit_per_trade": round(float((net[sel.index] > 0).mean()), 4),
                "target_met": bool(mon.mean() >= TARGET_MONTH),
            }
        out["cost_scenarios"][f"{c:.4f}"] = d

    # 3) месячный пул событий и общность риска
    per_month = tv.groupby("month")["R"].agg(["size", "mean"])
    out["monthly_pool"] = {
        "events_mean": round(float(per_month["size"].mean()), 2),
        "events_p95": int(per_month["size"].quantile(0.95)),
        "months_ge_8": int((per_month["size"] >= MIN_N_MONTH).sum()),
        "months_ge_10": int((per_month["size"] >= 10).sum()),
        "n_months_total": int(len(per_month)),
        "R_monthly_mean_dispersion": round(float(per_month["mean"].std()), 4),
    }
    day_mean = tv.groupby("d_ex")["R"].transform("mean")
    var_tot = float(tv["R"].var())
    out["common_share_of_variance"] = (
        round(float(day_mean.var()) / var_tot, 4) if var_tot > 0 else None
    )
    out["n_multi_event_days"] = int((tv.groupby("d_ex").size() > 1).sum())

    path = ROOT / "reports" / "plan-ev-budget-20261211.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
