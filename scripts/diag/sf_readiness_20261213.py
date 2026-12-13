"""S1-готовность: можно ли ДОЙТИ до обучения (события/фичи/1m/сигнал), а не только до арифметики.

Проверяет 4 вещи, каждая числом (train/val, test не агрегируется):
A. поставка событий по кварталам для M1a (отсечка), M1b (объявление), M1c (record date);
B. покрытие 1m по событиям (сколько событий вообще имеют path-ветвь);
C. есть ли ранжируемый сигнал: per-feature within-month Spearman IC + OOF (expanding, purged) ridge;
D. книга OOF при cost 0.2133 / 0.069: %/мес, p5, EV/сделку.
E. event study M1b (объявление): знак/величина эффекта на next-open -> close.

Выход: reports/sf-readiness-20261213.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
DIV = ROOT / "data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet"
CANDLES = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
OUT = ROOT / "reports" / "sf-readiness-20261213.json"
RISK = 0.004
TARGET = 2.914
FOLDS = 6
PURGE_DAYS = 21


def load_panel() -> pd.DataFrame:
    p = pd.read_parquet(PANEL)
    p["day"] = pd.to_datetime(p["day"])
    return p.sort_values(["secid", "day"]).reset_index(drop=True)


def calendar(panel: pd.DataFrame) -> dict[str, np.ndarray]:
    return {s: g["day"].to_numpy() for s, g in panel.groupby("secid", sort=False)}


def seg_map(panel: pd.DataFrame) -> pd.Series:
    s = panel.groupby("day")["segment"].first()
    s.index = pd.to_datetime(s.index)
    return s


def event_frame(panel: pd.DataFrame, div: pd.DataFrame) -> pd.DataFrame:
    """M1a/M1b/M1c: событие -> индекс дня события в календаре имени."""
    cal = calendar(panel)
    pos = {}
    for s, g in panel.groupby("secid", sort=False):
        d = g["day"].to_numpy()
        pos[s] = {"day": d, "i": np.arange(len(d))}
    rows = []
    for r in div.itertuples(index=False):
        for fam, col in (("M1a", "last_buy_date"), ("M1b", "declared_date"), ("M1c", "record_date")):
            t = getattr(r, col, None)
            if t is None or pd.isna(t):
                continue
            d = cal.get(r.secid)
            if d is None or len(d) < 25:
                continue
            # M1a: отсечка = следующий торговый день после last_buy; M1b/M1c: сам день (если торговый)
            i = int(np.searchsorted(d, np.datetime64(pd.Timestamp(t)), side="left"))
            if fam == "M1a":
                i = i + 1
            if i <= 20 or i + 3 >= len(d):
                continue
            rows.append({"secid": r.secid, "family": fam, "i": i, "day": pd.Timestamp(d[i])})
    ev = pd.DataFrame(rows).drop_duplicates(subset=["secid", "family", "day"])
    return ev


def add_features(ev: pd.DataFrame, panel: pd.DataFrame, div: pd.DataFrame) -> pd.DataFrame:
    """PIT: все признаки — по барам < дня события; gap — open(день события)/close(пред)."""
    out = []
    grp = {s: g for s, g in panel.groupby("secid", sort=False)}
    dy = div.copy()
    for c in ("declared_date", "last_buy_date", "record_date"):
        dy[c] = pd.to_datetime(dy[c], errors="coerce")
    div_key = {}
    for fam, col in (("M1a", "last_buy_date"), ("M1b", "declared_date"), ("M1c", "record_date")):
        d = dy.dropna(subset=[col])
        for r in d.itertuples(index=False):
            div_key[(r.secid, fam, pd.Timestamp(getattr(r, col)))] = float(r.dividend_net)
    for r in ev.itertuples(index=False):
        g = grp.get(r.secid)
        i = int(r.i)
        if g is None:
            continue
        o = g["open"].to_numpy(float)
        h = g["high"].to_numpy(float)
        g_low = g["low"].to_numpy(float)
        c = g["close"].to_numpy(float)
        v = g["value"].to_numpy(float)
        age = g["age_days"].to_numpy(float)
        pre = c[i - 1]
        rets = c[i - 21 : i] / c[i - 22 : i - 1] - 1.0
        sig = float(np.std(rets[:-1], ddof=1)) if len(rets) > 5 else np.nan
        r1 = c[i - 1] / c[i - 2] - 1.0
        r5 = c[i - 1] / c[i - 6] - 1.0
        r21 = c[i - 1] / c[i - 22] - 1.0
        hi252 = float(np.max(h[max(0, i - 252) : i]))
        vol_win = v[max(0, i - 20) : i]
        liq = float(np.log1p(np.median(vol_win))) if len(vol_win) else np.nan
        vz = (
            float((v[i - 1] - np.mean(vol_win[:-1])) / (np.std(vol_win[:-1], ddof=1) + 1e-9))
            if len(vol_win) > 5
            else np.nan
        )
        # дивиденд: для M1b день объявления, для M1a/M1c — ключ по своей дате
        key_day = pd.Timestamp(r.day)
        dv = div_key.get((r.secid, r.family, key_day))
        if dv is None:  # M1a: дата в событии = d_ex, дивиденд привязан к last_buy (i-1)
            dv = div_key.get((r.secid, r.family, pd.Timestamp(grp[r.secid]["day"].to_numpy()[i - 1])))
        dyield = (dv / pre) if (dv is not None and pre > 0) else np.nan
        ret = c[i] / o[i] - 1.0 if o[i] > 0 else np.nan
        ret1 = c[i + 1] / o[i + 1] - 1.0 if (i + 1 < len(c) and o[i + 1] > 0) else np.nan
        ret5 = c[min(i + 5, len(c) - 1)] / o[i] - 1.0 if o[i] > 0 else np.nan
        pv_intra = (c[i - 1] / o[i - 1] - 1.0) / sig if (o[i - 1] > 0 and np.isfinite(sig) and sig > 0) else np.nan
        pv_range = (h[i - 1] - g_low[i - 1]) / c[i - 1] if c[i - 1] > 0 else np.nan
        out.append(
            {
                "secid": r.secid,
                "family": r.family,
                "day": key_day,
                "month": key_day.to_period("M").strftime("%Y-%m"),
                "quarter": key_day.to_period("Q").strftime("%YQ%q"),
                "sigma": sig,
                "gap": o[i] / pre - 1.0 if pre > 0 else np.nan,
                "ret_1": r1,
                "ret_5": r5,
                "ret_21": r21,
                "dist_high": c[i - 1] / hi252 - 1.0 if hi252 > 0 else np.nan,
                "liq_log": liq,
                "vol_z": vz,
                "age_days": age[i - 1],
                "dyield": dyield,
                "ret_d": ret,
                "ret_d1": ret1,
                "ret_d5": ret5,
                "pv_intra": pv_intra,
                "pv_range": pv_range,
            }
        )
    df = pd.DataFrame(out)
    df["R"] = -df["ret_d"] / df["sigma"]
    df["R_d1"] = -df["ret_d1"] / df["sigma"]
    df["R_d5"] = -df["ret_d5"] / df["sigma"]
    return df


# ---------------------------------------------------------------- IC / OOF / book
FEATS = [
    "dyield", "sigma", "gap", "ret_1", "ret_5", "ret_21", "dist_high", "liq_log", "vol_z", "age_days",
    "pv_intra", "pv_range",
]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 4:
        return np.nan
    ra = pd.Series(a[m]).rank().to_numpy()
    rb = pd.Series(b[m]).rank().to_numpy()
    sa, sb = ra.std(), rb.std()
    if sa == 0 or sb == 0:
        return np.nan
    return float(((ra - ra.mean()) * (rb - rb.mean())).mean() / (sa * sb))


def xs_z(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        g = out.groupby("month")[c]
        out[c + "_z"] = (out[c] - g.transform("mean")) / (g.transform("std") + 1e-9)
        out[c + "_na"] = out[c].isna().astype(float)
    return out


def per_feature_ic(tr: pd.DataFrame) -> dict[str, float]:
    x = xs_z(tr, FEATS)
    res = {}
    for c in FEATS:
        ics = [spearman(g[c + "_z"].to_numpy(), g["R"].to_numpy()) for _, g in x.groupby("month")]
        res[c] = round(float(np.nanmean(ics)), 4) if np.isfinite(ics).any() else None
    return res


def oof_ridge(tr: pd.DataFrame, folds: int = FOLDS) -> tuple[pd.Series, dict[str, object]]:
    """Expanding по месяцам, purge PURGE_DAYS календарных дней между fit и OOF-блоком."""
    x = xs_z(tr, FEATS)
    cols = [c + "_z" for c in FEATS] + [c + "_na" for c in FEATS]
    x[cols] = x[cols].fillna(0.0)
    x["y"] = x.groupby("month")["R"].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9))
    x = x[np.isfinite(x["y"]) & np.isfinite(x["R"])].copy()
    months = sorted(x["month"].unique())
    blocks = np.array_split(np.array(months), folds)
    pred = pd.Series(np.nan, index=x.index)
    for b in blocks[1:]:
        start = pd.Timestamp(b[0] + "-01")
        fit = x[x["day"] < start - pd.Timedelta(days=PURGE_DAYS)]
        oof = x[x["month"].isin(list(b))]
        if len(fit) < 40 or len(oof) == 0:
            continue
        Xf = np.c_[np.ones(len(fit)), fit[cols].to_numpy(float)]
        w = np.linalg.solve(Xf.T @ Xf + 1e-2 * np.eye(Xf.shape[1]), Xf.T @ fit["y"].to_numpy(float))
        Xo = np.c_[np.ones(len(oof)), oof[cols].to_numpy(float)]
        pred.loc[oof.index] = Xo @ w
    x["pred"] = pred
    got = x.dropna(subset=["pred"])
    ics = [spearman(g["pred"].to_numpy(), g["R"].to_numpy()) for _, g in got.groupby("month")]
    info = {
        "n_oof": int(len(got)),
        "months_oof": int(got["month"].nunique()),
        "ic_mean": round(float(np.nanmean(ics)), 4) if np.isfinite(ics).any() else None,
        "ic_median": round(float(np.nanmedian(ics)), 4) if np.isfinite(ics).any() else None,
        "ic_share_positive": round(float(np.nanmean(np.array(ics) > 0)), 4),
    }
    return got.copy(), info


def oof_resid(tr: pd.DataFrame, folds: int = FOLDS) -> tuple[pd.DataFrame, dict[str, object]]:
    """Двухступенчатая OOF: y ~ dyield (этап 1), остаток ~ прочие фичи (этап 2).

    Проверяет ИНКРЕМЕНТ над бесплатным правилом dyield: score = dy_z + w * resid_pred.
    """
    x = xs_z(tr, FEATS)
    rest = [c + "_z" for c in FEATS if c != "dyield"] + [c + "_na" for c in FEATS]
    x[rest] = x[rest].fillna(0.0)
    x["dy"] = x["dyield_z"].fillna(0.0)
    x["y"] = x.groupby("month")["R"].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9))
    x = x[np.isfinite(x["y"]) & np.isfinite(x["R"])].copy()
    months = sorted(x["month"].unique())
    blocks = np.array_split(np.array(months), folds)
    pred = pd.Series(np.nan, index=x.index)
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
        Xf = np.c_[np.ones(len(fit)), fit[rest].to_numpy(float)]
        w = np.linalg.solve(Xf.T @ Xf + 1e-2 * np.eye(Xf.shape[1]), Xf.T @ res)
        Xo = np.c_[np.ones(len(oof)), oof[rest].to_numpy(float)]
        pred.loc[oof.index] = Xo @ w
    x["pred_resid"] = pred
    got = x.dropna(subset=["pred_resid"])
    ics = [spearman(g["pred_resid"].to_numpy(), g["R"].to_numpy()) for _, g in got.groupby("month")]
    info = {
        "n_oof": int(len(got)),
        "months_oof": int(got["month"].nunique()),
        "resid_ic_mean": round(float(np.nanmean(ics)), 4) if np.isfinite(ics).any() else None,
        "resid_ic_median": round(float(np.nanmedian(ics)), 4) if np.isfinite(ics).any() else None,
    }
    return got.copy(), info


def blend_book(got: pd.DataFrame, w: float, cost: float = 0.069, cap: int = 10) -> dict[str, float]:
    rows = []
    for _, g in got.groupby("month"):
        dyz = (g["dyield"] - g["dyield"].mean()) / (g["dyield"].std() + 1e-9)
        pz = (g["pred_resid"] - g["pred_resid"].mean()) / (g["pred_resid"].std() + 1e-9)
        score = dyz.fillna(0.0) + w * pz
        k = min(cap, len(g))
        idx = score.to_numpy().argsort()[::-1][:k]
        rows.append(float(np.sum(g["R"].to_numpy()[idx] - cost)) * RISK * 100.0)
    s = pd.Series(rows)
    return {
        "w": w,
        "n_months": int(len(s)),
        "mean_pct_month": round(float(s.mean()), 3),
        "p5_pct_month": round(float(s.quantile(0.05)), 3),
    }


def book(got: pd.DataFrame, cost: float, cap: int = 10) -> dict[str, float]:
    rows = []
    for _, g in got.groupby("month"):
        k = min(cap, len(g))
        idx = g["pred"].to_numpy().argsort()[::-1][:k]
        rows.append(float(np.sum(g["R"].to_numpy()[idx] - cost)) * RISK * 100.0)
    s = pd.Series(rows)
    sizes = got.groupby("month").size()
    return {
        "cost_R": cost,
        "n_months": int(len(s)),
        "trades_per_month": round(float(sizes.clip(upper=cap).mean()), 2),
        "mean_pct_month": round(float(s.mean()), 3),
        "p5_pct_month": round(float(s.quantile(0.05)), 3),
        "mean_net_R": round(float((got["R"] - cost).mean()), 4),
    }


def one_m_coverage(ev: pd.DataFrame) -> dict[str, object]:
    have = {p.name for p in CANDLES.iterdir() if p.is_dir()}
    has_1m = {s for s in have if (CANDLES / s / "1m.parquet").exists()}
    res = {}
    for fam, g in ev.groupby("family"):
        res[fam] = {
            "n_events": int(len(g)),
            "n_secid": int(g["secid"].nunique()),
            "n_secid_with_1m": int(len(set(g["secid"]) & has_1m)),
            "share_events_with_1m": round(float(g["secid"].isin(has_1m).mean()), 4),
        }
    return res


def main() -> None:
    panel = load_panel()
    div = pd.read_parquet(DIV)
    seg = seg_map(panel)
    ev = event_frame(panel, div)
    ev["seg"] = ev["day"].map(seg)
    feats = add_features(ev, panel, div)
    feats["seg"] = feats["day"].map(seg)

    out: dict[str, object] = {
        "n_rows": int(len(feats)),
        "n_test_events_read_but_never_used": int((feats["seg"] == "test").sum()),
        "families": {},
    }
    for fam, g in feats.groupby("family"):
        gq = g["quarter"].value_counts()
        out["families"][fam] = {
            "n_trainval": int(g["seg"].isin(["train", "val"]).sum()),
            "n_train": int((g["seg"] == "train").sum()),
            "n_val": int((g["seg"] == "val").sum()),
            "months": int(g["month"].nunique()),
            "per_month": round(float(g["seg"].isin(["train", "val"]).sum()) / max(g["month"].nunique(), 1), 2),
            "quarters": int(len(gq)),
            "per_quarter_mean": round(float(gq.mean()), 2),
            "per_quarter_min": int(gq.min()),
            "per_quarter_median": float(gq.median()),
            "share_quarters_ge_40": round(float((gq >= 40).mean()), 3),
            "share_quarters_ge_25": round(float((gq >= 25).mean()), 3),
            "share_quarters_ge_15": round(float((gq >= 15).mean()), 3),
        }
    out["one_m_coverage"] = one_m_coverage(ev)

    # M1a: ранжируемый сигнал на train
    m1a = feats[(feats["family"] == "M1a") & (feats["seg"] == "train")].copy()
    m1b = feats[(feats["family"] == "M1b") & (feats["seg"] == "train")].copy()
    out["m1a"] = {
        "n_train": int(len(m1a)),
        "mean_R_gross": round(float(m1a["R"].mean()), 4),
        "hit": round(float((m1a["R"] > 0).mean()), 4),
        "per_feature_ic": per_feature_ic(m1a),
    }
    got, info = oof_ridge(m1a)
    out["m1a"]["oof"] = info
    out["m1a"]["book_oof"] = {f"cost_{c}": book(got, c) for c in (0.2133, 0.1118, 0.069, 0.0106)}

    # те же OOF-месяцы: blind(dyield) и оракул — сравнение «яблоки с яблоками»
    same = m1a[m1a["month"].isin(got["month"].unique())].copy()
    gold = got[["month", "R"]].copy()
    same = same.reset_index(drop=True)
    bench = {}
    for name, col, asc in (("blind_dyield", "dyield", False), ("oracle_realized", "R", False)):
        rows = []
        for m, g in same.groupby("month"):
            k = min(10, len(g))
            idx = g.sort_values(col, ascending=asc).index[:k]
            rows.append(float(np.sum(g.loc[idx, "R"] - 0.069)) * RISK * 100.0)
        s = pd.Series(rows)
        bench[name] = {
            "n_months": int(len(s)),
            "mean_pct_month": round(float(s.mean()), 3),
            "p5_pct_month": round(float(s.quantile(0.05)), 3),
        }
    bench["model_ridge_cost_0.069"] = {
        k: v for k, v in out["m1a"]["book_oof"]["cost_0.069"].items() if k in ("n_months", "mean_pct_month", "p5_pct_month")
    }
    bench["n_events_same_months"] = int(len(same))
    out["m1a"]["benchmarks_same_oof_months"] = bench

    # есть ли ИНКРЕМЕНТ над бесплатным правилом dyield: score = dyield_z + w*pred_z
    blend = {}
    for w in (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0):
        rows = []
        for m, g in got.groupby("month"):
            dyz = (g["dyield"] - g["dyield"].mean()) / (g["dyield"].std() + 1e-9)
            pz = (g["pred"] - g["pred"].mean()) / (g["pred"].std() + 1e-9)
            score = dyz.fillna(0.0) + w * pz
            k = min(10, len(g))
            idx = score.to_numpy().argsort()[::-1][:k]
            rows.append(float(np.sum(g["R"].to_numpy()[idx] - 0.069)) * RISK * 100.0)
        s = pd.Series(rows)
        blend[f"w_{w}"] = {
            "n_months": int(len(s)),
            "mean_pct_month": round(float(s.mean()), 3),
            "p5_pct_month": round(float(s.quantile(0.05)), 3),
        }
    out["m1a"]["blend_dyield_plus_model"] = blend

    # ИНКРЕМЕНТ над dyield: двухступенчатая OOF (y ~ dyield, остаток ~ прочие фичи)
    got_r, info_r = oof_resid(m1a)
    out["m1a"]["resid_oof"] = info_r
    out["m1a"]["resid_blend"] = {
        f"w_{w}": blend_book(got_r, w) for w in (0.0, 0.1, 0.2, 0.3, 0.5, 1.0)
    }

    # M1b: есть ли эффект и есть ли ранг
    ev_b: dict[str, object] = {
        "n_train": int(len(m1b)),
        "short_d_gross": round(float(m1b["R"].mean()), 4),
        "short_d_hit": round(float((m1b["R"] > 0).mean()), 4),
        "long_d_gross": round(float((-m1b["R"]).mean()), 4),
        "short_d1_gross": round(float(m1b["R_d1"].mean()), 4),
        "short_d1_hit": round(float((m1b["R_d1"] > 0).mean()), 4),
        "short_d5_gross": round(float(m1b["R_d5"].mean()), 4),
        "short_d5_hit": round(float((m1b["R_d5"] > 0).mean()), 4),
        "per_feature_ic": per_feature_ic(m1b),
    }
    if len(m1b) > 100:
        got_b, info_b = oof_ridge(m1b)
        ev_b["oof"] = info_b
        ev_b["book_oof_cost_0.069"] = book(got_b, 0.069)
    out["m1b"] = ev_b

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
