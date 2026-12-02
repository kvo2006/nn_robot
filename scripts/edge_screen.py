r"""Edge screen — разведочный гейт «есть ли сигнал» до обучения моделей.

Назначение (см. docs/research/NOTE-20261202-edge-first.md):
    на frozen F2-наборе, без test, за минуты ответить на два вопроса:
      1) устойчив ли ranking-сигнал (purged WFCV внутри train, within-day IC);
      2) какой EV достижим при целевой частоте (<=10 сделок/мес) на val.

ВАЖНО: это research-скрипт, НЕ артефакт приёмки. test не читается никогда.
Решения по его числам допустимы только после оформления EXP + VER (RULES §2).

Пример:
    .\scripts\run.ps1 scripts\edge_screen.py --target r_multiple
    .\scripts\run.ps1 scripts\edge_screen.py --target y --folds 5
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr

from nn_robot.data.features_v2 import FEATURE_V2_NAMES, FEATURE_V2B_NAMES, FLAG_COLUMNS_V2B

DEFAULT_FEATURES_DIR = "data/processed/features_v2/F2/v1b"
METADATA_COLUMNS = {
    "contract_id", "day", "decision_ts", "side", "y", "r_multiple", "barrier",
    "is_timeout", "is_gap_sl", "segment", "au", "cls_w",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Разведочный edge screen (train/val, без test)")
    p.add_argument("--features-dir", default=DEFAULT_FEATURES_DIR)
    p.add_argument("--target", default="r_multiple", choices=["r_multiple", "y"])
    p.add_argument("--folds", type=int, default=4, help="purged expanding WFCV внутри train")
    p.add_argument("--purge", type=int, default=7, help="purge в торговых днях (=H)")
    p.add_argument("--c-r", type=float, default=0.0624, help="медиана c_R (для EV_net)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--perm", type=int, default=200, help="пермутаций для null на val")
    p.add_argument("--out", default=".tmp/edge_screen.json")
    p.add_argument("--econ", action="store_true",
                   help="режим экономики: EV(p)/lift/квартал/SR по frozen-меткам (NOTE §2)")
    p.add_argument("--labels-dir",
                   default="data/processed/labels_v2/RUN-20261201-112000-b4cbe99/long")
    return p.parse_args(argv)


def load_features(features_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(Path(features_dir) / "*.parquet")))
    if not files:
        raise SystemExit(f"no parquet in {features_dir}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["cluster"] = df["cluster"].astype("category")
    return df


def select_features(df: pd.DataFrame) -> list[str]:
    """Контракт фич: имена F2 + flags + cluster, без метаданных/меток."""
    flags = [c for c in FLAG_COLUMNS_V2B if c in df.columns]
    names = FEATURE_V2B_NAMES if set(FEATURE_V2B_NAMES).issubset(df.columns) else FEATURE_V2_NAMES
    feats = [c for c in [*names, *flags, "cluster"] if c in df.columns]
    return [c for c in feats if c not in METADATA_COLUMNS]


def make_model(args: argparse.Namespace, n_estimators: int = 600) -> xgb.XGBModel:
    common: dict[str, Any] = dict(
        n_estimators=n_estimators,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5.0,
        reg_lambda=1.0,
        tree_method="hist",
        device="cuda",
        enable_categorical=True,
        random_state=args.seed,
    )
    if args.target == "y":
        return xgb.XGBClassifier(objective="binary:logistic", eval_metric="aucpr", **common)
    return xgb.XGBRegressor(objective="reg:squarederror", **common)


def within_day_ic(days: np.ndarray, score: np.ndarray, target: np.ndarray, min_n: int = 5) -> float:
    """Средний по дням Spearman — торгуемая (кросс-секционная) компонента сигнала."""
    vals = []
    for day in np.unique(days):
        m = days == day
        if m.sum() < min_n or np.all(score[m] == score[m][0]) or np.all(target[m] == target[m][0]):
            continue
        vals.append(spearmanr(score[m], target[m]).statistic)
    return float(np.nanmean(vals)) if vals else float("nan")

def frontier(days: np.ndarray, score: np.ndarray, y: np.ndarray, r: np.ndarray,
             c_r: float, policy: str) -> list[dict]:
    """EV/точность на фиксированных уровнях селективности (сортировка по score)."""
    order = np.argsort(-score)
    y, r, days = y[order], r[order], days[order]
    months = len(set(days.tolist())) / 21.0
    out = []
    for frac in (0.005, 0.01, 0.015, 0.02, 0.025, 0.05, 0.10, 0.25):
        k = max(int(round(frac * len(order))), 1)
        out.append({
            "policy": policy,
            "selectivity": frac,
            "n": k,
            "trades_per_month": round(k / months, 2),
            "precision_y": round(float(y[:k].mean()), 4),
            "mean_r_gross": round(float(r[:k].mean()), 4),
            "ev_net": round(float(r[:k].mean()) - c_r, 4),
        })
    return out


def purged_wfcv(df: pd.DataFrame, feats: list[str], args: argparse.Namespace) -> list[dict]:
    tr = df[df["segment"] == "train"].sort_values("day")
    days = np.array(sorted(tr["day"].unique()))
    bounds = np.linspace(len(days) * 0.35, len(days), args.folds + 1).astype(int)
    out = []
    for i in range(args.folds):
        cut = days[max(bounds[i] - args.purge, 0)]
        end = days[bounds[i + 1] - 1]
        fit = tr[tr["day"] < cut]
        ev = tr[(tr["day"] > cut) & (tr["day"] <= end)]
        if len(fit) < 2000 or len(ev) < 200:
            continue
        model = make_model(args, n_estimators=300)
        model.fit(fit[feats], fit[args.target], verbose=False)
        pred = model.predict(ev[feats])
        target = ev[args.target].to_numpy()
        k = max(int(0.10 * len(ev)), 1)
        out.append({
            "fold": i,
            "n_fit": int(len(fit)),
            "n_eval": int(len(ev)),
            "ic": round(float(spearmanr(pred, target).statistic), 4),
            "wd_ic": round(within_day_ic(ev["day"].to_numpy(), pred, target), 4),
            "ev_top10": round(float(ev["r_multiple"].to_numpy()[np.argsort(-pred)][:k].mean()), 4),
            "ev_all": round(float(ev["r_multiple"].mean()), 4),
        })
    return out


def economics(labels_dir: str, c_r: float) -> None:
    """Экономика цели: EV(p) и требуемая точность при заданной частоте (NOTE §2)."""
    files = sorted(glob.glob(str(Path(labels_dir) / "*.parquet")))
    if not files:
        raise SystemExit(f"no parquet in {labels_dir}")
    d = pd.concat([pd.read_parquet(f, columns=["y", "r_multiple", "is_timeout"]) for f in files],
                  ignore_index=True)
    y, r = d["y"].to_numpy(), d["r_multiple"].to_numpy()
    e1, e0 = r[y == 1].mean(), r[y == 0].mean()
    sd = r.std()
    print(f"labels rows {len(d)} y_rate {y.mean():.5f} E1 {e1:+.4f} E0 {e0:+.4f}"
          f" sd_R {sd:.4f} c_R {c_r}")
    print(f"timeout share {d['is_timeout'].mean():.4f}; r|timeout {r[d['is_timeout'].to_numpy()].mean():+.4f};"
          f" r|sl-first {r[~d['is_timeout'].to_numpy()].mean():+.4f}")
    p_be = (abs(e0) + c_r) / (e1 + abs(e0))
    print(f"break-even p = {p_be:.4f}")
    print("\n p     lift   EV_R    quarter   year    SR_ann")
    for p in (p_be, 0.15, 0.20, 0.25, 0.30, 0.40, 0.456, 0.50, 0.60, 0.70):
        ev = p * e1 - (1 - p) * abs(e0) - c_r
        q = 30 * 0.004 * ev
        print(f"{p:5.3f} {p / y.mean():5.2f}x {ev:+7.4f} {q * 100:+7.2f}% "
              f"{((1 + q) ** 4 - 1) * 100:+7.1f}% {q / (np.sqrt(30) * 0.004 * sd) * 2:6.2f}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.econ:
        economics(args.labels_dir, args.c_r)
        return
    df = load_features(args.features_dir)
    feats = select_features(df)
    print(f"rows {len(df)} segments {df['segment'].value_counts().to_dict()}")
    print(f"target={args.target} features={len(feats)}")

    tr = df[df["segment"] == "train"]
    va = df[df["segment"] == "val"]
    model = make_model(args)
    model.fit(tr[feats], tr[args.target], verbose=False)
    pred = model.predict(va[feats])

    target = va[args.target].to_numpy()
    r = va["r_multiple"].to_numpy()
    y = va["y"].to_numpy()
    days = va["day"].to_numpy()

    ic = float(spearmanr(pred, target).statistic)
    wd = within_day_ic(days, pred, target)
    print(f"val: rank IC {ic:+.4f} | within-day IC {wd:+.4f} | rank IC vs y "
          f"{float(spearmanr(pred, y).statistic):+.4f} | n={len(va)}")

    rng = np.random.default_rng(args.seed)
    null = [float(spearmanr(rng.permutation(pred), target).statistic) for _ in range(args.perm)]
    p_val = float((np.sum(np.abs(null) >= abs(ic)) + 1) / (len(null) + 1))
    print(f"val permutation null (global): {np.mean(null):+.4f}±{np.std(null):.4f}"
          f" -> p={p_val:.3f} ({args.perm} перм)")

    rows = frontier(days, pred, y, r, args.c_r, "model")
    for seed in (11, 17, 23, 29, 31):
        rows += frontier(days, np.random.default_rng(seed).random(len(va)), y, r, args.c_r,
                         f"random_{seed}")
    tab = pd.DataFrame(rows)
    print("\nEV_net by selectivity (val):\n"
          + tab.pivot_table(index="selectivity", columns="policy", values="ev_net")
          .round(4).to_string())
    print("\nprecision(y) by selectivity (val):\n"
          + tab.pivot_table(index="selectivity", columns="policy", values="precision_y")
          .round(4).to_string())
    print(f"\nval unconditional: mean r {r.mean():+.4f}R -> ev_net {r.mean() - args.c_r:+.4f}R")

    wf = purged_wfcv(df, feats, args)
    print("\npurged WFCV (train only):")
    for row in wf:
        print(f"  fold {row['fold']}: n_fit={row['n_fit']:5d} n_eval={row['n_eval']:4d}"
              f" IC={row['ic']:+.3f} wdIC={row['wd_ic']:+.3f}"
              f" EV_top10={row['ev_top10']:+.3f} EV_all={row['ev_all']:+.3f}")
    if wf:
        ics = np.array([row["ic"] for row in wf])
        print(f"  IC mean={ics.mean():+.4f} std={ics.std():.4f} min={ics.min():+.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "features_dir": args.features_dir,
        "target": args.target,
        "n_features": len(feats),
        "val_ic": ic,
        "val_within_day_ic": wd,
        "val_perm_p": p_val,
        "val_always_long_r": float(r.mean()),
        "c_r": args.c_r,
        "frontier": rows,
        "wfcv": wf,
    }, indent=1), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
