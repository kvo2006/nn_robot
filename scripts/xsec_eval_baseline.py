"""S0 baseline: воспроизведение `lowturn` на frozen xsec-панели (канонический рецепт).

Зачем этот файл: таблица приёмки в docs/research/PLAN-20261208e-ic-first.md была посчитана
в интерактивной сессии, и её конвенции не были закоммичены. ЭТОТ СКРИПТ И ЕСТЬ РЕЦЕПТ.
Числа, которые он печатает, — канонические числа приёмки S0.

Конвенции (все зафиксированы здесь; отклонение фиксируется в отчёте волны):
 1. источник:  data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet (frozen, только чтение)
 2. доходности: r_next = close.pct_change(fill_method=None).shift(-1) на wide-пивоте (day x secid).
                НЕ fwd_ret_*: они цензурированы на днях bad_event.
 3. сигнал:    x = ln(value); z20 = (x - mean_20)/(std_20, ddof=0), rolling(20, min_periods=12)
                по календарю (каждый secid = колонка wide-пивота); lowturn = -z20.
 4. вселенная: el = liquid20 & ~excluded
 5. активный день: el.sum(axis=1) >= 40
 6. книга:     rank(pct=True) внутри дня по el; long rank > 0.8, short rank <= 0.2;
                каждая нога нормируется до 0.5 (gross 1.0) ДО маскирования по активным дням;
                в неактивные дни вес 0; транши = rolling_mean(H) по АКТИВНЫМ дням,
                reindex на календарь с заполнением нулём.
 7. оборот:    turn_t = sum_i |w_t,i - w_(t-1),i| по дню; средний оборот печатается ПО СЕГМЕНТАМ.
 8. издержка:  7 бп за сторону (5 бп комиссия + 1-3 бп полспреда, измерено Roll по 1m).
 9. сегменты:  колонка `segment` панели; `test` не читается (hard mask); train <= 2023-09-11,
                val — остальное (val заканчивается 2025-04-23 по построению).
10. месяц:     сумма дневного net-P&L внутри календарного месяца; Sharpe = mean/std(ddof=1) по месяцам.
11. монотонность: профиль 10 децилей по внутридневному рангу, усреднённый РАВНЫМ ВЕСОМ ПО ДНЯМ
                (nanmean по дням), затем Spearman(профиль, номер дециля).
12. IC:        подневный Spearman(ранг сигнала, ранг r_next) по el & active при n >= 20 имён.

Воспроизведение:  .\\scripts\\run.ps1 scripts\\xsec_eval_baseline.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DEFAULT_PANEL = "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
DEFAULT_OUT = "reports/xsec-s0-baseline.json"
HOLD = 5
COST_ONE_WAY = 0.0007
TRAIN_END = pd.Timestamp("2023-09-11")
MIN_NAMES_PER_DAY = 40
MIN_NAMES_FOR_STAT = 20
VALUE_WINDOW, VALUE_MIN_PERIODS = 20, 12


def load_panel(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["day"] = pd.to_datetime(df["day"]).dt.normalize()
    return df


def wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.pivot(index="day", columns="secid", values=col).sort_index().astype(float)


def lowturn_signal(value: pd.DataFrame) -> pd.DataFrame:
    x = np.log(value.where(value > 0))
    mu = x.rolling(VALUE_WINDOW, min_periods=VALUE_MIN_PERIODS).mean()
    sd = x.rolling(VALUE_WINDOW, min_periods=VALUE_MIN_PERIODS).std(ddof=0)
    return -(x - mu) / sd.replace(0.0, np.nan)


def build_book(signal: pd.DataFrame, el: pd.DataFrame, active: pd.Series,
               hold: int = HOLD, side: float = 0.2) -> pd.DataFrame:
    rank = signal.where(el).rank(axis=1, pct=True, na_option="keep")
    lw = (rank > 1.0 - side).astype(float)
    sw = (rank <= side).astype(float)
    lw = lw.div(lw.sum(axis=1).replace(0.0, np.nan), axis=0) * 0.5
    sw = sw.div(sw.sum(axis=1).replace(0.0, np.nan), axis=0) * 0.5
    keep = np.repeat(active.to_numpy()[:, None], lw.shape[1], axis=1)
    lw = lw.where(keep, 0.0)
    sw = sw.where(keep, 0.0)
    wl = lw[active].rolling(hold, min_periods=1).mean().reindex(lw.index).fillna(0.0)
    ws = sw[active].rolling(hold, min_periods=1).mean().reindex(sw.index).fillna(0.0)
    return wl - ws


def daily_ic(signal: pd.DataFrame, r_next: pd.DataFrame, mask: pd.DataFrame) -> pd.Series:
    a = signal.where(mask).rank(axis=1, pct=True, na_option="keep").to_numpy(float)
    b = r_next.where(mask).rank(axis=1, pct=True, na_option="keep").to_numpy(float)
    m = ~(np.isnan(a) | np.isnan(b))
    n = np.maximum(m.sum(axis=1).astype(float), 1.0)
    a0 = np.where(m, a, 0.0)
    b0 = np.where(m, b, 0.0)
    da = np.where(m, a0 - a0.sum(axis=1)[:, None] / n[:, None], 0.0)
    db = np.where(m, b0 - b0.sum(axis=1)[:, None] / n[:, None], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ic = (da * db).sum(axis=1) / np.sqrt((da ** 2).sum(axis=1) * (db ** 2).sum(axis=1))
    ok = (m.sum(axis=1) >= MIN_NAMES_FOR_STAT) & np.isfinite(ic)
    return pd.Series(np.where(ok, ic, np.nan), index=signal.index)


def decile_profile(signal: pd.DataFrame, r_next: pd.DataFrame, mask: pd.DataFrame) -> np.ndarray:
    rank = signal.where(mask).rank(axis=1, pct=True, na_option="keep").to_numpy(float)
    fwd = r_next.to_numpy(float)
    rows = []
    for i in range(rank.shape[0]):
        rr, ff = rank[i], fwd[i]
        ok = mask.to_numpy()[i] & np.isfinite(rr) & np.isfinite(ff)
        if ok.sum() < MIN_NAMES_FOR_STAT:
            rows.append([np.nan] * 10)
            continue
        rr, ff = rr[ok], ff[ok]
        rows.append([ff[(rr > k / 10) & (rr <= (k + 1) / 10)].mean() for k in range(10)])
    prof = np.nanmean(np.array(rows, dtype=float), axis=0)
    return prof


def segment_stats(net: pd.Series, gross: pd.Series, turn: pd.Series, months: pd.Series,
                  mask: pd.Series) -> dict:
    m = net[mask].groupby(months.reindex(net[mask].index)).sum()
    if len(m) < 2:
        return {}
    sd = float(m.std(ddof=1))
    return {
        "months": int(len(m)),
        "net_mean_pct_mo": round(100 * float(m.mean()), 3),
        "net_sharpe_mo": round(float(m.mean()) / sd, 3) if sd > 0 else None,
        "net_pct_mo_plain": [round(100 * float(v), 3) for v in m.to_numpy()],
        "month_labels": [str(p) for p in m.index],
        "gross_bps_day": round(1e4 * float(gross[mask].mean()), 2),
        "turnover_day": round(float(turn[mask].mean()), 4),
        "cost_drag_pct_mo": round(100 * COST_ONE_WAY * float(turn[mask].mean()) * 21.0, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default=DEFAULT_PANEL)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--hold", type=int, default=HOLD)
    ap.add_argument("--cost", type=float, default=COST_ONE_WAY)
    args = ap.parse_args()

    df = load_panel(args.panel)
    close = wide(df, "close")
    value = wide(df, "value")
    high, low = wide(df, "high"), wide(df, "low")
    liq = wide(df, "liquid20").astype(bool)
    exc = wide(df, "excluded").astype(bool)
    seg = df.groupby("day")["segment"].first()

    el = liq & ~exc
    active = el.sum(axis=1) >= MIN_NAMES_PER_DAY
    r_next = close.pct_change(fill_method=None).shift(-1)
    months = pd.Series(close.index, index=close.index).dt.to_period("M")
    mkt = r_next.where(el).median(axis=1)

    signals = {
        "lowturn": lowturn_signal(value),
        "lowrange": -np.sqrt((np.log(high / low) ** 2)
                             .rolling(21, min_periods=15).mean() / (4 * np.log(2))),
    }
    out: dict = {"panel": args.panel, "hold": args.hold, "cost_one_way": args.cost,
                 "train_end": str(TRAIN_END.date()), "signals": {}}

    for name, sig in signals.items():
        book = build_book(sig, el, active, hold=args.hold)
        turn = (book - book.shift(1)).abs().sum(axis=1)
        gross = (book * r_next).sum(axis=1)
        net = gross - args.cost * turn
        per_seg: dict = {}
        for segment in ("train", "val"):
            m = ((seg == segment) & active) if segment == "train" else ((seg == "val") & active)
            if m.sum() == 0:
                continue
            st = segment_stats(net, gross, turn, months, m)
            ic = daily_ic(sig, r_next, el & m.to_numpy()[:, None]).dropna()
            prof = decile_profile(sig, r_next, el & m.to_numpy()[:, None])
            st["rank_ic"] = round(float(ic.mean()), 4)
            st["rank_ic_t"] = round(float(ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))), 2)
            st["rank_ic_days"] = int(len(ic))
            st["monotonicity"] = round(float(spearmanr(np.arange(10), prof).statistic), 3)
            st["decile_profile_bps"] = [round(1e4 * float(v), 1) for v in prof]
            down = m & (mkt < 0)
            st["pnl_bps_down"] = round(1e4 * float(gross[down].mean()), 2)
            st["pnl_bps_up"] = round(1e4 * float(gross[m & ~(mkt < 0)].mean()), 2)
            per_seg[segment] = st
        out["signals"][name] = per_seg

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"panel={args.panel}  hold={args.hold}  cost_one_way={args.cost}  train_end={TRAIN_END.date()}")
    hdr = ("signal", "seg", "rankIC", "t", "mono", "gross bps/d", "turn/d", "net Sh", "net %/mo", "down/up bps")
    print("%-10s %-6s %8s %6s %6s %12s %7s %7s %8s %13s" % hdr)
    for name, per_seg in out["signals"].items():
        for segment, st in per_seg.items():
            print("%-10s %-6s %+8.4f %+6.2f %+6.3f %+12.2f %7.4f %+7.3f %+8.3f %+6.1f/%+6.1f" % (
                name, segment, st["rank_ic"], st["rank_ic_t"], st["monotonicity"],
                st["gross_bps_day"], st["turnover_day"], st["net_sharpe_mo"],
                st["net_mean_pct_mo"], st["pnl_bps_down"], st["pnl_bps_up"]))
    print(f"report -> {args.out}")


if __name__ == "__main__":
    main()
