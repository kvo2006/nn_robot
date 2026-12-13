"""Решающий pre-training тест: добавляют ли path-фичи (1m, E2DS2) ИНКРЕМЕНТ над бесплатным dyield.

Данные: frozen E2DS2 (784 train/val события; path_day=128 баров дня d_lb, path_eve=64).
Метод: two-stage OOF (y ~ dyield_z; остаток ~ tabular+path), expanding 6 фолдов, purge 21 день,
издержки — per-event `cost_R` (не константа). Книга top-10/мес; сравнение с blind(dyield) на ТЕХ ЖЕ месяцах;
Δ проверяется блочным bootstrap по месяцам (B=2000, seed 20261213).
Выход: reports/sf-path-probe-20261213.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "data/processed/events_e2/RUN-20261210-E2DS2/events_e2.parquet"
OUT = ROOT / "reports" / "sf-path-probe-20261213.json"
RISK = 0.004
FOLDS = 6
PURGE_DAYS = 21
CAP = 10

TAB = ["gap", "sigma", "pre_g5", "pre_g20", "dist52", "mn_cal", "mkt_ret_20", "mkt_vol_20",
       "ln_isssize", "amihud_20", "value_20", "numtrades_20", "ex_month", "ex_dow", "regularity_code"]


def path_feats(p: np.ndarray, prefix: str) -> dict[str, float]:
    x = np.asarray(p, dtype=float)
    n = len(x)
    d = np.diff(x)
    q = max(n // 4, 1)
    return {
        f"{prefix}_tot": float(x[-1]),
        f"{prefix}_q1": float(x[q] - x[0]),
        f"{prefix}_q4": float(x[-1] - x[-q]),
        f"{prefix}_vol": float(np.std(d)) if len(d) else np.nan,
        f"{prefix}_max": float(np.max(x)),
        f"{prefix}_min": float(np.min(x)),
        f"{prefix}_end_minus_max": float(x[-1] - np.max(x)),
        f"{prefix}_argmax": float(np.argmax(x) / max(n - 1, 1)),
        f"{prefix}_argmin": float(np.argmin(x) / max(n - 1, 1)),
        f"{prefix}_ac1": float(np.corrcoef(d[:-1], d[1:])[0, 1])
        if (len(d) > 3 and np.std(d) > 0) else np.nan,
    }


def build() -> pd.DataFrame:
    df = pd.read_parquet(DS)
    df = df[df["seg"].isin(["train", "val"])].copy()
    rows = []
    for r in df.itertuples(index=False):
        f = {
            "secid": r.secid,
            "seg": r.seg,
            "day": pd.Timestamp(r.d_ex),
            "month": pd.Timestamp(r.d_ex).to_period("M").strftime("%Y-%m"),
            "dyield": float(r.dyield),
            "R": float(r.R),
            "cost_R": float(r.cost_R) if np.isfinite(r.cost_R) else np.nan,
        }
        for c in TAB:
            v = getattr(r, c)
            f[c] = float(v) if v is not None else np.nan
        f.update(path_feats(np.asarray(r.path_day), "pd"))
        f.update(path_feats(np.asarray(r.path_eve), "pe"))
        rows.append(f)
    out = pd.DataFrame(rows)
    out["net_R"] = out["R"] - out["cost_R"]
    return out


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 4:
        return np.nan
    ra = pd.Series(a[m]).rank().to_numpy()
    rb = pd.Series(b[m]).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def xs_z(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        g = out.groupby("month")[c]
        out[c + "_z"] = (out[c] - g.transform("mean")) / (g.transform("std") + 1e-9)
        out[c + "_na"] = out[c].isna().astype(float)
    return out


def book_from_score(df: pd.DataFrame, score: np.ndarray, cost_mode: str) -> pd.Series:
    d = df.assign(_s=score)
    rows = {}
    for m, g in d.groupby("month"):
        k = min(CAP, len(g))
        idx = g["_s"].to_numpy().argsort()[::-1][:k]
        c = g["cost_R"].to_numpy() if cost_mode == "event" else np.full(len(g), 0.069)
        rows[m] = float(np.nansum(g["R"].to_numpy()[idx] - c[idx])) * RISK * 100.0
    return pd.Series(rows)


def main() -> None:
    rng = np.random.default_rng(20261213)
    d = build()
    tr = d[d["seg"] == "train"].copy()
    feats = TAB + [c for c in d.columns if c.startswith(("pd_", "pe_"))]
    x = xs_z(tr, feats)
    cols = [c + "_z" for c in feats] + [c + "_na" for c in feats]
    x[cols] = x[cols].fillna(0.0)
    x["dy"] = x.groupby("month")["dyield"].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9)).fillna(0.0)
    x["y"] = x.groupby("month")["net_R"].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9))
    x = x[np.isfinite(x["y"]) & np.isfinite(x["net_R"])].copy()
    months = sorted(x["month"].unique())
    blocks = np.array_split(np.array(months), FOLDS)
    pred = pd.Series(np.nan, index=x.index)
    pred_gb = pd.Series(np.nan, index=x.index)
    pred_gb_res = pd.Series(np.nan, index=x.index)
    try:
        import lightgbm as lgb
    except Exception:  # pragma: no cover
        lgb = None
    for b in blocks[1:]:
        start = pd.Timestamp(b[0] + "-01")
        fit = x[x["day"] < start - pd.Timedelta(days=PURGE_DAYS)]
        oof = x[x["month"].isin(list(b))]
        if len(fit) < 40 or len(oof) == 0:
            continue
        y = fit["y"].to_numpy(float)
        dy = fit["dy"].to_numpy(float)
        b1 = float(np.dot(y, dy) / (np.dot(dy, dy) + 1e-9))
        res = y - b1 * dy
        Xf = np.c_[np.ones(len(fit)), fit[cols].to_numpy(float)]
        w = np.linalg.solve(Xf.T @ Xf + 1e-2 * np.eye(Xf.shape[1]), Xf.T @ res)
        Xo = np.c_[np.ones(len(oof)), oof[cols].to_numpy(float)]
        pred.loc[oof.index] = Xo @ w
        if lgb is not None:
            params = dict(
                n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=20,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=20261213,
                verbose=-1, n_jobs=4,
            )
            m_res = lgb.LGBMRegressor(**params).fit(fit[cols], res)
            pred_gb_res.loc[oof.index] = m_res.predict(oof[cols])
            m_y = lgb.LGBMRegressor(**params).fit(fit[cols], y)
            pred_gb.loc[oof.index] = m_y.predict(oof[cols])
    x["pred_resid"] = pred
    x["pred_gb_resid"] = pred_gb_res
    x["pred_gb_y"] = pred_gb
    got = x.dropna(subset=["pred_resid"]).copy()
    ics = [spearman(g["pred_resid"].to_numpy(), g["net_R"].to_numpy()) for _, g in got.groupby("month")]
    ics_gb = [spearman(g["pred_gb_resid"].to_numpy(), g["net_R"].to_numpy()) for _, g in got.dropna(subset=["pred_gb_resid"]).groupby("month")]

    dy_z = got.groupby("month")["dyield"].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9)).fillna(0.0)
    pz = got.groupby("month")["pred_resid"].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9)).fillna(0.0)
    out: dict[str, object] = {
        "n_train_events": int(len(tr)),
        "n_oof": int(len(got)),
        "months_oof": int(got["month"].nunique()),
        "resid_ic_mean": round(float(np.nanmean(ics)), 4) if np.isfinite(ics).any() else None,
        "resid_ic_median": round(float(np.nanmedian(ics)), 4) if np.isfinite(ics).any() else None,
        "resid_ic_share_positive": round(float(np.nanmean(np.array(ics) > 0)), 4),
        "gbdt_resid_ic_mean": round(float(np.nanmean(ics_gb)), 4) if np.isfinite(ics_gb).any() else None,
        "gbdt_resid_ic_median": round(float(np.nanmedian(ics_gb)), 4) if np.isfinite(ics_gb).any() else None,
        "books": {},
        "delta_vs_blind": {},
    }
    for cost_mode, key in (("event", "event_cost"), ("flat", "flat_0.069")):
        bk = {"blind_dyield": book_from_score(got, dy_z.to_numpy(), cost_mode)}
        for w in (0.1, 0.2, 0.3, 0.5):
            bk[f"blend_w{w}"] = book_from_score(got, dy_z.to_numpy() + w * pz.to_numpy(), cost_mode)
        if got["pred_gb_resid"].notna().any():
            gz = got.groupby("month")["pred_gb_resid"].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9)).fillna(0.0)
            for w in (0.1, 0.2, 0.3, 0.5):
                bk[f"gb_resid_w{w}"] = book_from_score(got, dy_z.to_numpy() + w * gz.to_numpy(), cost_mode)
        if got["pred_gb_y"].notna().any():
            gy = got.groupby("month")["pred_gb_y"].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9)).fillna(0.0)
            bk["gb_y_only"] = book_from_score(got, gy.to_numpy(), cost_mode)
        bk["oracle"] = book_from_score(got, got["R"].to_numpy(), cost_mode)
        out["books"][key] = {
            k: {"mean_pct_month": round(float(v.mean()), 3), "p5_pct_month": round(float(v.quantile(0.05)), 3)}
            for k, v in bk.items()
        }
        base = bk["blind_dyield"]
        for name in [k for k in bk if k != "blind_dyield"]:
            diff = bk[name] - base
            boot = np.array(
                [diff.sample(len(diff), replace=True, random_state=int(rng.integers(1_000_000_000))).mean()
                 for _ in range(2000)]
            )
            out["delta_vs_blind"][f"{key}|{name}"] = {
                "delta_pct_month": round(float(diff.mean()), 3),
                "boot_ci95": [round(float(np.quantile(boot, 0.025)), 3), round(float(np.quantile(boot, 0.975)), 3)],
                "share_months_better": round(float((diff > 0).mean()), 3),
            }
    out["n_test_events_read_but_never_used"] = int((pd.read_parquet(DS, columns=["seg"])["seg"] == "test").sum())
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
