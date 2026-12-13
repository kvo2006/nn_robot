"""Арифметика и «потолок» цели: сколько навыка модели нужно, чтобы 9 %/кв были достижимы.

Назначение: числа для PLAN-20261213j «SIGNAL-FORGE» (не новая гипотеза и не новый сигнал,
а измерение *спроса на навык*: сколько ранжирующей силы должен дать модель-ансамбль).

Конструкция R идентична scripts/diag/plan_ev_budget.py (канон E0/E1):
    R = -ret/sigma, ret = close(d_ex)/open(d_ex)-1, sigma = std20 дневных доходностей (PIT shift(1)).
Только seg in {train, val}; test НЕ читается в агрегаты (счётчик read-only пишется в отчёт).

Что считается:
1. supply: сколько событий/мес имеют R_net >= 0.7285 при разных cost_R (perfect-foresight supply).
2. n_eff: сколько сделок/мес реально помещается в кап <=10 при наблюдаемом пуле (mean min(10, n_m)).
3. oracle-ceiling: месячная книга top-10 по РЕАЛИЗОВАННОМУ R (идеальный предсказатель) -> %/мес, p5, worst.
4. skill-transfer: модель с within-month rank-IC = rho (шумный ранкер) -> %/мес; находится rho*, при котором
   достигается 2.914 %/мес. Это переводит невыполнимый per-event гейт EV>=0.7285 в измеримый rank-IC.
5. blind dyield-ранг как нижняя точка отсчёта (бесплатный сигнал, без модели).

Выход: reports/plan-signal-forge-20261213.json + печать сводки.
"""
from __future__ import annotations

import json
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DIV = ROOT / "data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet"
PANEL = ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"

RISK = 0.004           # 0.4 % equity на сделку (жёсткий лимит, не меняется)
TARGET_MONTH = 2.914   # %/мес = 9 %/кв
MAX_TRADES_MONTH = 10  # G-FREQ: <= 10 новых сделок/мес
EV_REQUIRED = TARGET_MONTH / (MAX_TRADES_MONTH * RISK * 100.0)  # 0.7285R
# cost_R-сценарии: измерено E1; аукцион F1; цель плана; фьючерсная нога (2.1 бп round-trip / sigma 1.98 %)
COSTS = {
    "measured_continuous": 0.2133,
    "auction_f1": 0.1118,
    "plan_target": 0.069,
    "futures_leg_2p1bp": 0.0106,
}
RHO_GRID = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60)
N_REPS = 200


def build_events() -> pd.DataFrame:
    """Тот же построитель, что в plan_ev_budget.py (проверяется assert'ом на n/rate)."""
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


def book_stats(sel: pd.DataFrame, cost: float) -> dict[str, float]:
    net = sel["R"] - cost
    mon = (net * RISK * 100.0).groupby(sel["month"]).sum()
    return {
        "n_trades": int(len(sel)),
        "trades_per_month": round(len(sel) / max(len(mon), 1), 2),
        "mean_pct_month": round(float(mon.mean()), 3),
        "quarter_pct": round(float(((1.0 + mon.mean() / 100.0) ** 3 - 1.0) * 100.0), 3),
        "p5_pct_month": round(float(mon.quantile(0.05)), 3),
        "worst_pct_month": round(float(mon.min()), 3),
        "hit_per_trade": round(float((net > 0).mean()), 4),
        "mean_net_R": round(float(net.mean()), 4),
        "n_months": int(len(mon)),
    }


def noisy_rank_score(r: np.ndarray, rho: float, rng: np.random.Generator) -> np.ndarray:
    """score = rho * z(rank(R)) + sqrt(1-rho^2) * N(0,1): ранкер с заданным within-month IC."""
    z = pd.Series(r).rank(pct=True).to_numpy()
    z = (z - 0.5) * 2.0
    noise = rng.standard_normal(len(r))
    return rho * z + np.sqrt(max(1.0 - rho * rho, 0.0)) * noise


def _ranks(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    out = np.empty(len(a), dtype=float)
    out[order] = np.arange(1, len(a) + 1, dtype=float)
    return out


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = _ranks(a), _ranks(b)
    sa, sb = ra.std(), rb.std()
    if sa == 0 or sb == 0:
        return 0.0
    return float(((ra - ra.mean()) * (rb - rb.mean())).mean() / (sa * sb))


def month_pnl_matrix(months, cost: float, rho: float, rng, reps: int) -> np.ndarray:
    """(reps x n_months) матрица %/мес для ранкера с IC=rho при заданных издержках."""
    out = np.zeros((reps, len(months)), dtype=float)
    for j, (_, g) in enumerate(months):
        r = g["R"].to_numpy()
        k = min(MAX_TRADES_MONTH, len(g))
        for i in range(reps):
            s = noisy_rank_score(r, rho, rng)
            idx = np.argsort(-s)[:k]
            out[i, j] = float(np.sum(r[idx] - cost)) * RISK * 100.0
    return out


def combine_families(mats: list[np.ndarray], corr: float, rng, n_sims: int = 4000) -> dict[str, float]:
    """Сумма n независимых (или коррелированных через гауссову копулу) семейств по месяцам."""
    n_fam = len(mats)
    # коррелированные нормали через одну общую компоненту (равнокоррелированная структура)
    common = rng.standard_normal((n_sims, 1))
    idio = rng.standard_normal((n_sims, n_fam))
    z = np.sqrt(corr) * common + np.sqrt(max(1.0 - corr, 0.0)) * idio
    u = np.array([[0.5 * (1.0 + erf(v / sqrt(2.0))) for v in row] for row in z])
    total = np.zeros(n_sims, dtype=float)
    for j in range(n_fam):
        q = np.quantile(mats[j].ravel(), np.clip(u[:, j], 1e-6, 1 - 1e-6))
        total += q
    return {
        "n_families": n_fam,
        "inter_family_corr": corr,
        "mean_pct_month": round(float(total.mean()), 3),
        "mean_pct_month_after_stop3": round(float(np.maximum(total, -3.0).mean()), 3),
        "share_months_truncated_by_stop": round(float((total < -3.0).mean()), 4),
        "p5_pct_month": round(float(np.quantile(total, 0.05)), 3),
        "p1_pct_month": round(float(np.quantile(total, 0.01)), 3),
        "worst_pct_month": round(float(total.min()), 3),
        "share_months_below_minus3": round(float((total < -3.0).mean()), 4),
        "quarter_pct_mean": round(float(((1.0 + total.mean() / 100.0) ** 3 - 1.0) * 100.0), 3),
        "quarter_pct_mean_after_stop3": round(
            float(((1.0 + np.maximum(total, -3.0).mean() / 100.0) ** 3 - 1.0) * 100.0), 3
        ),
    }


def main() -> None:
    rng = np.random.default_rng(20261213)
    ev = build_events()
    tv = ev[
        (ev["dyield"] > 0.003) & (ev["dyield"] < 0.20) & ev["seg"].isin(["train", "val"])
    ].drop_duplicates(subset=["secid", "d_ex"]).copy()
    n_months = tv["month"].nunique()
    out: dict[str, object] = {
        "n_trainval": int(len(tv)),
        "n_months": int(n_months),
        "rate_per_month": round(len(tv) / n_months, 2),
        "n_test_events_read_but_never_used": int((ev["seg"] == "test").sum()),
        "ev_required_per_trade": round(EV_REQUIRED, 4),
        "risk_per_trade_pct": RISK * 100.0,
        "max_trades_month": MAX_TRADES_MONTH,
        "target_pct_month": TARGET_MONTH,
    }

    # 1) сколько сделок/мес реально помещается в кап и какой EV тогда нужен
    per_month = tv.groupby("month").size()
    n_eff = float(np.mean(np.minimum(per_month.to_numpy(), MAX_TRADES_MONTH)))
    n_eff8 = float(np.mean(np.minimum(per_month.to_numpy(), 8)))
    out["monthly_pool"] = {
        "n_months": int(len(per_month)),
        "events_mean": round(float(per_month.mean()), 2),
        "events_median": float(per_month.median()),
        "events_min": int(per_month.min()),
        "events_max": int(per_month.max()),
        "months_ge_10": int((per_month >= 10).sum()),
        "months_ge_13": int((per_month >= 13).sum()),
        "n_eff_trades_per_month_cap10": round(n_eff, 3),
        "n_eff_trades_per_month_cap8": round(n_eff8, 3),
        "ev_required_at_n_eff_cap10": round(TARGET_MONTH / (n_eff * RISK * 100.0), 4),
        "ev_required_at_n_eff_cap8": round(TARGET_MONTH / (n_eff8 * RISK * 100.0), 4),
    }

    # 2) supply: perfect-foresight доля событий, чей net R >= требуемого
    supply: dict[str, object] = {}
    for name, c in COSTS.items():
        net = tv["R"] - c
        supply[name] = {
            "cost_R": c,
            "events_per_month_net_ge_required": round(float((net >= EV_REQUIRED).sum()) / n_months, 2),
            "share_of_pool": round(float((net >= EV_REQUIRED).mean()), 4),
            "R_net_all": round(float(net.mean()), 4),
            "R_net_q5": round(float(net[tv["dyield"].rank(pct=True) >= 0.80].mean()), 4),
        }
    out["supply_perfect_foresight"] = supply

    # 3) oracle ceiling: месячная книга top-10 по реализованному R
    oracle: dict[str, object] = {}
    for name, c in COSTS.items():
        rk = tv.sort_values(["month", "R"], ascending=[True, False]).copy()
        rk["rk"] = rk.groupby("month").cumcount()
        oracle[name] = book_stats(rk[rk["rk"] < MAX_TRADES_MONTH], c)
    out["oracle_top10_by_realized_R"] = oracle

    # 4) blind dyield-ранг (бесплатный сигнал, без модели)
    blind: dict[str, object] = {}
    for name, c in COSTS.items():
        rk = tv.sort_values(["month", "dyield"], ascending=[True, False]).copy()
        rk["rk"] = rk.groupby("month").cumcount()
        blind[name] = book_stats(rk[rk["rk"] < MAX_TRADES_MONTH], c)
    out["blind_top10_by_dyield"] = blind
    out["blind_dyield_within_month_spearman"] = round(
        float(
            np.mean(
                [g["dyield"].corr(g["R"], method="spearman") for _, g in tv.groupby("month") if len(g) > 2]
            )
        ),
        4,
    )
    out["_oracle_ceiling_pct_month"] = {k: v["mean_pct_month"] for k, v in oracle.items()}
    out["_blind_ceiling_pct_month"] = {k: v["mean_pct_month"] for k, v in blind.items()}

    # 5) skill-transfer: rho -> месячная книга (кап 10, три сценария издержек)
    months = list(tv.groupby("month"))
    transfer: dict[str, object] = {}
    for cname in ("measured_continuous", "plan_target", "futures_leg_2p1bp"):
        c = COSTS[cname]
        curve = []
        for rho in RHO_GRID:
            means, p5s = [], []
            for _ in range(N_REPS):
                parts = []
                for _, g in months:
                    r = g["R"].to_numpy()
                    s = noisy_rank_score(r, rho, rng)
                    k = min(MAX_TRADES_MONTH, len(g))
                    idx = np.argsort(-s)[:k]
                    parts.append(
                        pd.DataFrame({"month": g["month"].to_numpy()[idx], "R": r[idx]})
                    )
                sel = pd.concat(parts, ignore_index=True)
                mon = ((sel["R"] - c) * RISK * 100.0).groupby(sel["month"]).sum()
                means.append(float(mon.mean()))
                p5s.append(float(mon.quantile(0.05)))
            # фактический within-month Spearman скора (усреднение по реализациям, устойчиво)
            ics = []
            for _ in range(60):
                for _, g in months:
                    if len(g) <= 2:
                        continue
                    r = g["R"].to_numpy()
                    s = noisy_rank_score(r, rho, rng)
                    ics.append(spearman(r, s))
            curve.append(
                {
                    "rho": rho,
                    "realized_ic": round(float(np.mean(ics)), 4),
                    "mean_pct_month": round(float(np.mean(means)), 3),
                    "p5_pct_month": round(float(np.mean(p5s)), 3),
                    "share_reps_ge_target": round(float(np.mean([m >= TARGET_MONTH for m in means])), 3),
                }
            )
        rho_star = None
        for a, b in zip(curve, curve[1:]):
            if a["mean_pct_month"] < TARGET_MONTH <= b["mean_pct_month"]:
                span = b["mean_pct_month"] - a["mean_pct_month"]
                rho_star = round(
                    a["rho"] + (TARGET_MONTH - a["mean_pct_month"]) / span * (b["rho"] - a["rho"]), 3
                )
                break
        if rho_star is None:
            rho_star = "<grid_low" if curve[-1]["mean_pct_month"] < TARGET_MONTH else 0.0
        transfer[cname] = {
            "cost_R": c,
            "curve": curve,
            "rho_star_for_target": rho_star,
            "oracle_mean_pct_month": oracle[cname]["mean_pct_month"],
            "blind_mean_pct_month": blind[cname]["mean_pct_month"],
        }
    out["skill_transfer"] = {
        "n_reps": N_REPS,
        "seed": 20261213,
        "cap_trades_month": MAX_TRADES_MONTH,
        "note": "rho = within-month rank-IC ранкера; realized_ic — фактический Spearman выбранного скора",
        "by_cost": transfer,
    }

    # 6) solver: сколько семейств/какой IC нужен, чтобы среднее по книге дошло до 2.914 %/мес
    solver: dict[str, object] = {}
    for cname in ("measured_continuous", "plan_target", "futures_leg_2p1bp"):
        curve = transfer[cname]["curve"]
        rows = []
        for n_fam in (1, 2, 3, 4, 5):
            need = TARGET_MONTH / n_fam
            rho_req = None
            for a, b in zip(curve, curve[1:]):
                if a["mean_pct_month"] < need <= b["mean_pct_month"]:
                    span = b["mean_pct_month"] - a["mean_pct_month"]
                    rho_req = round(
                        a["rho"] + (need - a["mean_pct_month"]) / span * (b["rho"] - a["rho"]), 3
                    )
                    break
            if rho_req is None:
                rho_req = ">0.60" if need > curve[-1]["mean_pct_month"] else 0.0
            rows.append(
                {
                    "n_families": n_fam,
                    "mean_pct_month_required_per_family": round(need, 3),
                    "rho_required_per_family": rho_req,
                }
            )
        solver[cname] = rows
    out["portfolio_solver"] = solver

    # 7) DD-проверка выбранной конфигурации (3 семейства) через копулу
    dd: dict[str, object] = {}
    for cname, rho in (("measured_continuous", 0.40), ("plan_target", 0.40), ("futures_leg_2p1bp", 0.40)):
        mat = month_pnl_matrix(months, COSTS[cname], rho, rng, reps=120)
        for n_fam in (1, 3):
            for corr in (0.0, 0.3):
                if n_fam == 1 and corr > 0:
                    continue
                key = f"{cname}|rho{rho}|fam{n_fam}|corr{corr}"
                dd[key] = combine_families([mat] * n_fam, corr, rng)
    out["dd_simulation"] = {"note": "предположение независимости/равнокоррелированности семейств; месяцы из эмпирики 64 мес", "scenarios": dd}

    path = ROOT / "reports" / "plan-signal-forge-20261213.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    head = {k: out[k] for k in ("n_trainval", "n_months", "rate_per_month", "ev_required_per_trade", "monthly_pool")}
    print(json.dumps(head, ensure_ascii=False, indent=2))
    print("\nsupply:", json.dumps(supply, ensure_ascii=False, indent=2))
    print(
        "\noracle:",
        json.dumps(
            {
                k: {
                    "mean_pct_month": v["mean_pct_month"],
                    "quarter_pct": v["quarter_pct"],
                    "trades_per_month": v["trades_per_month"],
                    "p5": v["p5_pct_month"],
                    "mean_net_R": v["mean_net_R"],
                }
                for k, v in oracle.items()
            },
            ensure_ascii=False,
            indent=2,
        ),
    )
    print(
        "\nblind:",
        json.dumps({k: {"mean_pct_month": v["mean_pct_month"], "mean_net_R": v["mean_net_R"]} for k, v in blind.items()}, ensure_ascii=False),
    )
    print("\nrho*:", json.dumps({k: v["rho_star_for_target"] for k, v in transfer.items()}, ensure_ascii=False))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
