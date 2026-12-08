"""Probe (read-only, research): кросс-секционная панель акций TQBR — энергия протокола и скрин.

Зачем: проверить числами (до всякой модели) три вещи, на которых стоит PLAN-20261208d:
  1) ДЕФЕКТ СПЛИТА S0: `ingest_shares.build_split` делит 70/15/15 ВНУТРИ каждого имени
     (file:line src/nn_robot/data/ingest_shares.py:936-940), поэтому train/test перекрываются
     по датам -> кросс-секционная утечка. Скрипт печатает overlap test-дней с train.
  2) ЭНЕРГИЯ ПРОТОКОЛА: sd месячной доходности L/S -> CI полуширина; сравнение с целью 3 %/мес.
  3) СКРИН 17 содержательных сигналов + плацебо (случайные ранги) на TRAIN-сегменте,
     в единицах gross=1.0 net после 0.10 % и 0.07 % one-way. Плацебо = нижняя граница (только издержки).

Инварианты: test не читается (day <= VAL_END); val не читается для вердикта (только train);
frozen-сторы не пишутся; только чтение данных + запись отчёта.

Воспроизведение:
  .\\scripts\\run.ps1 scripts\\probe_xsec_panel.py --out reports\\probe-xsec-panel.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_LAKE = "data/raw/moex_shares/RUN-20261207-224128-ca68936"
MIN_VALUE_20 = 50e6      # медианный рублёвый оборот за 20 дней
MIN_HISTORY = 120        # прогрев истории (дней) — 250 убивало весь 2016 год
SIDE_FRAC = 0.20         # long top-20 % / short bottom-20 % (квинтили)
MIN_ELIGIBLE = 40        # минимум ЛИКВИДНЫХ имён в дне (не выбранных!)
HOLD = 10
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15
COSTS = (0.0010, 0.0007)


def load_panel(lake: Path) -> pd.DataFrame:
    frames = []
    for path in sorted((lake / "daily").glob("*.parquet")):
        if path.stem.endswith("_parts"):
            continue
        df = pd.read_parquet(path)
        if len(df):
            frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    raw = raw[raw["BOARDID"] == "TQBR"].copy()
    raw["day"] = pd.to_datetime(raw["TRADEDATE"]).dt.normalize()
    raw = raw.drop_duplicates(subset=["SECID", "day"]).sort_values(["SECID", "day"])
    raw = raw.dropna(subset=["CLOSE", "OPEN", "HIGH", "LOW"])
    raw = raw[(raw["CLOSE"] > 0) & (raw["OPEN"] > 0) & (raw["HIGH"] > 0) & (raw["LOW"] > 0)]
    return raw


def wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.pivot(index="day", columns="SECID", values=col).sort_index().astype(float)


def split_defect(lake: Path) -> dict:
    """Проверка хронологичности frozen-сплита S0 (материальный дефект)."""
    paths = sorted(Path("data/reference/shares_split").glob("*/split.parquet"))
    if not paths:
        return {"available": False}
    sp = pd.read_parquet(paths[-1])
    sp["day"] = pd.to_datetime(sp["day"])
    sp = sp.sort_values(["secid", "day"], kind="mergesort").reset_index(drop=True)
    codes = sp["segment"].astype("category").cat.codes.to_numpy()
    block_changes = int((codes[1:] != codes[:-1]).sum())
    days = {s: set(sp.loc[sp["segment"] == s, "day"]) for s in sp["segment"].unique()}
    tr, te, va = days.get("train", set()), days.get("test", set()), days.get("val", set())
    return {
        "available": True, "path": str(paths[-1]), "rows": int(len(sp)),
        "segment_block_changes": block_changes,
        "n_test_days": len(te), "n_test_days_also_in_train": len(te & tr),
        "n_val_days_also_in_train": len(va & tr),
        "test_day_min": str(min(te).date()) if te else None,
        "test_day_max": str(max(te).date()) if te else None,
        "train_day_max": str(max(tr).date()) if tr else None,
        "verdict": ("NON-CHRONOLOGICAL: test/train overlap by calendar day"
                    if block_changes > 5 else "chronological"),
    }


def build_weights(feat: pd.DataFrame, eligible: pd.DataFrame, hold: int,
                  n_min: int = MIN_ELIGIBLE) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Long/short квинтили (gross=1.0: 0.5 long + 0.5 short), усреднение HOLD траншей.

    n_min — минимум ЛИКВИДНЫХ имён в дне; вёдра строятся по SIDE_FRAC от числа ликвидных.
    """
    elig_n = eligible.sum(axis=1)
    ok = (elig_n >= n_min).to_numpy()
    rank = feat.where(eligible).rank(axis=1, pct=True, na_option="keep")
    lw = (rank >= 1 - SIDE_FRAC).astype(float)
    sw = (rank <= SIDE_FRAC).astype(float)
    lw = lw.div(lw.sum(axis=1).replace(0, np.nan), axis=0) * 0.5
    sw = sw.div(sw.sum(axis=1).replace(0, np.nan), axis=0) * 0.5
    keep = np.repeat(ok[:, None], lw.shape[1], axis=1)
    lw, sw = lw.where(keep, 0.0), sw.where(keep, 0.0)
    # транши усредняем по АКТИВНЫМ дням (день с достаточной вселенной), иначе нулевые дни
    # разбавляют экспозицию и занижают и доходность, и издержки
    act = eligible.sum(axis=1) >= n_min
    Wl = lw[act].rolling(hold, min_periods=1).mean().reindex(lw.index).fillna(0.0)
    Ws = sw[act].rolling(hold, min_periods=1).mean().reindex(sw.index).fillna(0.0)
    return Wl, Ws, Wl - Ws


def portfolio_stats(W: pd.DataFrame, r_next: pd.DataFrame, months: pd.Series,
                    mask: np.ndarray, cost: float) -> dict:
    turn = (W - W.shift(1)).abs().sum(axis=1)
    net = (W * r_next).sum(axis=1) - cost * turn
    net = net[mask].dropna()
    if not len(net):
        return {}
    m = net.groupby(months.reindex(net.index)).sum()
    sd, mean = float(m.std(ddof=1)), float(m.mean())
    n = len(m)
    return {"n_months": int(n), "mean_mo_pct": round(100 * mean, 3),
            "sd_mo_pct": round(100 * sd, 3),
            "t": round(mean / (sd / np.sqrt(n)), 2) if sd > 0 else None,
            "sharpe_mo": round(mean / sd, 3) if sd > 0 else None,
            "q_pct": round(300 * mean, 2),
            "dd_p5_pct": round(100 * (mean - 1.645 * sd), 2),
            "pos_month_frac": round(float((m > 0).mean()), 3),
            "turnover_daily": round(float(turn[mask].mean()), 4)}



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lake", default=DEFAULT_LAKE)
    ap.add_argument("--out", default="reports/probe-xsec-panel.json")
    args = ap.parse_args()

    lake = Path(args.lake)
    raw = load_panel(lake)
    C, O, H, L, V = (wide(raw, c) for c in ("CLOSE", "OPEN", "HIGH", "LOW", "VALUE"))
    days = C.index
    n = len(days)
    i_tr = int(round(n * TRAIN_FRAC))
    i_va = int(round(n * (TRAIN_FRAC + VAL_FRAC)))
    train_end, val_end = days[i_tr - 1], days[i_va - 1]
    train_mask = days <= train_end
    month_ser = pd.Series(days, index=days).dt.to_period("M")

    ret1 = C.pct_change(fill_method=None)
    bad = ret1.abs() > 0.25
    lr1 = np.log1p(ret1)
    r_next = ret1.shift(-1).where(~bad.shift(-1).fillna(False).astype(bool))
    v20 = V.rolling(20, min_periods=12).median()
    eligible = (v20 >= MIN_VALUE_20) & C.notna()
    eligible &= C.notna().rolling(MIN_HISTORY, min_periods=MIN_HISTORY).sum() >= MIN_HISTORY
    elig_per_day = eligible.sum(axis=1)
    valz = np.log(V.where(V > 0))
    vz20 = valz.rolling(20, min_periods=12)

    def rsum(w: int) -> pd.DataFrame:
        return np.expm1(lr1.rolling(w, min_periods=max(3, w // 2)).sum())

    tz = (valz - vz20.mean()) / vz20.std(ddof=0).replace(0, np.nan)
    sig = {
        "mom_1": ret1, "mom_5": rsum(5), "mom_21": rsum(21),
        "mom_12_1": np.log(C.shift(21) / C.shift(252)).where(C.shift(252) > 0),
        "rev_5": -rsum(5), "rev_1": -ret1,
        "high_max21": ret1.rolling(21, min_periods=15).max(),
        "low_max21": -ret1.rolling(21, min_periods=15).max(),
        "turnover_z": tz, "neg_turnover_z": -tz,
        "amihud": (ret1.abs() / V.where(V > 0)).rolling(21, min_periods=15).mean(),
        "lowvol": -ret1.rolling(21, min_periods=15).std(ddof=0),
        "near_high": C / C.rolling(252, min_periods=200).max(),
        "on_21": -(O / C.shift(1) - 1).rolling(21, min_periods=15).mean(),
        "id_21": -(C / O - 1).rolling(21, min_periods=15).mean(),
        "size_small": -vz20.mean(),
        "range_hi": np.sqrt(((np.log(H / L)) ** 2).rolling(21, min_periods=15).mean()
                            / (4 * np.log(2))),
    }
    sig["placebo_rand"] = pd.DataFrame(
        np.random.default_rng(20261208).normal(size=C.shape), index=C.index, columns=C.columns)

    tm = np.repeat(train_mask[:, None], C.shape[1], axis=1)
    results: dict = {}
    for name, feat in sig.items():
        Wl, Ws, W = build_weights(feat, eligible, HOLD)
        W = W.where(tm, np.nan)
        results[name] = {f"c{c:.4f}": portfolio_stats(W, r_next, month_ser, train_mask, c)
                         for c in COSTS}

    base = results["placebo_rand"][f"c{COSTS[0]:.4f}"]
    n_months = base.get("n_months", 0)
    power = {
        "months_train": n_months,
        "ci95_halfwidth_mo_pct": (round(1.96 * base["sd_mo_pct"] / np.sqrt(n_months), 3)
                                  if n_months else None),
        "cost_drag_mo_pct_at_010": base["mean_mo_pct"],
        "required_monthly_sharpe_for_goal": round(3.0 / 3.65, 3),
        "math": ("mean 3 %/mo and DD p5 >= -3 % => sigma <= 3.65 %/mo "
                 "=> net monthly Sharpe >= 0.822 (invariant to gross)"),
    }
    universe = {
        "eligible_per_day_mean": round(float(elig_per_day.mean()), 1),
        "eligible_per_day_median": int(elig_per_day.median()),
        "days_ge_min_eligible": int((elig_per_day >= MIN_ELIGIBLE).sum()),
        "days_total": int(len(elig_per_day)),
        "by_year_mean_eligible": {int(k): round(float(v), 1) for k, v in
                                  elig_per_day.groupby(elig_per_day.index.year).mean().items()},
    }
    payload = {
        "panel": {"rows": int(len(raw)), "secids": int(raw["SECID"].nunique()),
                  "days": int(n), "date_min": str(days.min().date()),
                  "date_max": str(days.max().date()),
                  "train_end": str(train_end.date()), "val_end": str(val_end.date()),
                  "hold_days": HOLD, "side_frac": SIDE_FRAC,
                  "min_value_20": MIN_VALUE_20, "min_history": MIN_HISTORY,
                  "min_eligible": MIN_ELIGIBLE},
        "universe": universe,
        "split_defect": split_defect(lake),
        "power": power, "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("panel:", payload["panel"])
    print("universe:", json.dumps(universe, ensure_ascii=False))
    print("split_defect:", json.dumps(payload["split_defect"], ensure_ascii=False))
    print("power:", json.dumps(power, ensure_ascii=False))
    for tag, cost in (("0.10%", COSTS[0]), ("0.07%", COSTS[1])):
        print(f"\nTRAIN net one-way {tag}:")
        for name, row in results.items():
            b = row[f"c{cost:.4f}"]
            print(f"  {name:14s} {b['mean_mo_pct']:8.3f} sd={b['sd_mo_pct']:6.3f} "
                  f"t={str(b['t']):>6s} Sh={str(b['sharpe_mo']):>6s} q={b['q_pct']:7.2f} "
                  f"dd={b['dd_p5_pct']:7.2f} +mo={b['pos_month_frac']:5.2f}")
    print("wrote", out)


if __name__ == "__main__":
    main()

