"""S1 channel screen (K1–K4) for SIGNAL-FORGE — pre-training falsification of new channels.

Волна S1 (PLAN-20261213j, строки 358-364): четыре дешёвых канала поверх слепого правила dyield.
Метод — наследует path-probe S0b в точности (build → xs_z (month-z + _na) → two-stage OOF:
y=z_month(net_R), dy=z_month(dyield), b1=OLS(y~dy), res=y-b1*dy; expanding 6 месячных блоков,
purge 21д; ridge λ=1e-2 на фичах канала по остатку). Книга помесячно top-10 по скору
score = dy_z + w*pz (w=1.0 канон); Δ к blind(dyield) на тех же месяцах; блочный bootstrap по
месяцам B=2000 seed 20261214; CI95 = [q.025, q.975]; LB>0 ⇔ q.025 > 0.

Каналы (PIT):
  K1  имя/история: per-fold OOF target-encoding по secid + hierarchical EB κ;
      Ridge [1, k1_eb, log1p(k1_n)]; доп. бит доля имён с устойчивым знаком ≥0.6.
  K2  микроструктура дня входа: 1m-лейк, бар дня d_ex, строго begin(MSK)<10:00 (принт 09:59);
      k2_auc_n/vol_log/val_log/ret (принт/last-1m пред. дня − 1). Report-only полоса 10:00-10:30.
  K3  кросс-секция дня: k3_n_ex/k3_sum_dyield/k3_mean_dyield + mkt_ret_20/mkt_vol_20.
  K4  опционная поверхность (O_*): o_atm_iv/o_rr_25d/o_smile_25d/o_iv_rv_ratio/o_iv_mom_21
      на покрытом подмножестве (secid→фьюч-актив: SBER→SR, GAZP→GZ, LKOH→LK, AFLT→AF),
      as-of day < d_ex. n_covered_OOF < 30 ⇒ coverage-limited (Δ отчёт, гейт не финален,
      канал не подаётся).

Гейт волны (event_cost): ≥1 канал Δ ≥ +0.15 %/мес ∧ CI LB > 0.
Подача в S4: K1/K2 Δ ≥ +0.15 ∧ LB>0 (K1 share ≥ 0.6); K3/K4 Δ ≥ +0.10 ∧ LB>0 (K4 — не coverage-limited).
Kill = канал не подаётся (S4 безусловна). IC — только report-only диагностика (не гейт).

Pre-reg: T-20261214-37. Выход: reports/sf-s1-20261214.{json,md} + payload_sha256 (без generated_utc).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "data/processed/events_e2/RUN-20261210-E2DS2/events_e2.parquet"
CANDLES = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
OFILE = ROOT / "data/processed/features_v4/O/v1/o.parquet"
OUT_J = ROOT / "reports" / "sf-s1-20261214.json"
OUT_MD = ROOT / "reports" / "sf-s1-20261214.md"

RISK = 0.004
FOLDS = 6
PURGE_DAYS = 21
CAP = 10
SEED = 20261214
NBOOT = 2000
W = 1.0                      # canonical blend weight for pz
MIN_COVERED = 30             # K4 coverage floor (OOF rows) for a non-limited channel
RIDGE_L2 = 1e-2

# gates per channel (event_cost, %/month) — feed thresholds to S4
GATE_D = {"K1": 0.15, "K2": 0.15, "K3": 0.10, "K4": 0.10}
GATE_WAVE = 0.15              # wave gate: anY channel Δ >= 0.15 ∧ CI LB > 0 (pre-reg / plan S1)
SHARE_MIN = 0.6              # K1 share-of-names sign-consistency floor
SHARE_NAME_MIN_N = 5         # min OOF rows per name to qualify for the share bit

K4_FEATS = ["o_atm_iv", "o_rr_25d", "o_smile_25d", "o_iv_rv_ratio", "o_iv_mom_21"]
SHARE2ASSET = {"SBER": "SR", "GAZP": "GZ", "LKOH": "LK", "AFLT": "AF"}


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def build_base() -> pd.DataFrame:
    """Events train/val with OOF-friendly columns. test rows never read (0 in file)."""
    df = pd.read_parquet(DS)
    df = df[df["seg"].isin(["train", "val"])].copy()
    df["day"] = pd.to_datetime(df["d_ex"])
    df["month"] = df["day"].dt.to_period("M").astype(str)
    df["net_R"] = df["R"].astype(float) - df["cost_R"].astype(float)
    df["cost_R"] = df["cost_R"].astype(float)
    df["R"] = df["R"].astype(float)
    df["dyield"] = df["dyield"].astype(float)
    return df


def z_by_month(s: pd.Series, month: pd.Series) -> pd.Series:
    g = month.copy()
    m = s.groupby(g).transform("mean")
    sd = s.groupby(g).transform("std") + 1e-9
    return (s - m) / sd


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 4:
        return np.nan
    ra = pd.Series(a[m]).rank().to_numpy()
    rb = pd.Series(b[m]).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def book_from_score(df: pd.DataFrame, score: np.ndarray, cost_mode: str) -> pd.Series:
    d = df.assign(_s=score)
    rows = {}
    for m, g in d.groupby("month"):
        k = min(CAP, len(g))
        idx = g["_s"].to_numpy().argsort()[::-1][:k]
        c = g["cost_R"].to_numpy() if cost_mode == "event" else np.full(len(g), 0.069)
        rows[m] = float(np.nansum(g["R"].to_numpy()[idx] - c[idx])) * RISK * 100.0
    return pd.Series(rows)


def delta_bootstrap(book_c: pd.Series, book_b: pd.Series, rng: np.random.Generator) -> dict:
    diff = (book_c - book_b).dropna()
    boot = np.array([
        diff.sample(len(diff), replace=True, random_state=int(rng.integers(1_000_000_000))).mean()
        for _ in range(NBOOT)
    ])
    return {
        "delta_pct_month": round(float(diff.mean()), 3),
        "boot_ci95": [round(float(np.quantile(boot, 0.025)), 3),
                      round(float(np.quantile(boot, 0.975)), 3)],
        "ci_lb_gt_0": bool(float(np.quantile(boot, 0.025)) > 0),
        "share_months_better": round(float((diff > 0).mean()), 3),
        "n_month_pairs": int(len(diff)),
    }


def k2_cook(secid: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """1m cook for K2: per-date auction (09:59) rows, per-date last-1m close, bars>=1000."""
    d = pd.read_parquet(CANDLES / secid / "1m.parquet",
                        columns=["begin", "open", "high", "low", "close", "volume", "value"])
    d["begin"] = pd.to_datetime(d["begin"], utc=True).dt.tz_convert("Europe/Moscow")
    d["day"] = d["begin"].dt.normalize().dt.tz_localize(None)
    d["hhmm"] = d["begin"].dt.hour * 100 + d["begin"].dt.minute
    auc = d[d["hhmm"] == 959].copy()
    last1m = d.sort_values("begin").groupby("day")["close"].last()
    cont = d[d["hhmm"] >= 1000].copy()
    return auc, last1m, cont


def k2_features(events: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """per (secid, d_ex) K2 features + report-only 10:00-10:30 stripe.
    Returns (feats, n_events_without_0959_print) — count of events lacking exactly one 09:59 auction print."""
    rows = []
    skip = 0
    for secid, g in events.groupby("secid", sort=True):
        auc, last1m, cont = k2_cook(str(secid))
        days_sorted = sorted(last1m.index)
        prev_idx = {}
        for i, day in enumerate(days_sorted):
            if i > 0:
                prev_idx[day] = days_sorted[i - 1]
        for _, r in g.iterrows():
            dex = pd.Timestamp(r["day"])
            if dex not in prev_idx or dex not in last1m.index:
                # cannot resolve previous-day last close -> ret-only NaN, others may still exist
                prev = None
            else:
                prev = float(last1m.loc[prev_idx[dex]])
            a = auc[auc["day"] == dex]
            if len(a) != 1:
                skip += 1
                n, vlog, slog, ret = 0, np.nan, np.nan, np.nan
            else:
                n = int(len(a))
                vlog = float(np.log1p(a["volume"].astype(float).iloc[0])) if pd.notna(a["volume"].iloc[0]) else np.nan
                slog = float(np.log1p(a["value"].astype(float).iloc[0])) if pd.notna(a["value"].iloc[0]) else np.nan
                aclose = float(a["close"].iloc[0])
                ret = (aclose / prev - 1.0) if (prev is not None and prev > 0) else np.nan
            # report-only stripe 10:00-10:30
            w = cont[(cont["day"] == dex) & (cont["hhmm"] >= 1000) & (cont["hhmm"] < 1030)].sort_values("begin")
            if len(w) == 0:
                wn, wvlog, wslog, wret = 0, np.nan, np.nan, np.nan
            else:
                wn = int(len(w))
                wvlog = float(np.log1p(w["volume"].astype(float).iloc[-1])) if pd.notna(w["volume"].iloc[-1]) else np.nan
                wslog = float(np.log1p(w["value"].astype(float).iloc[-1])) if pd.notna(w["value"].iloc[-1]) else np.nan
                wclose = float(w["close"].iloc[-1])
                wret = (wclose / aclose - 1.0) if (pd.notna(aclose) and aclose > 0) else np.nan
            rows.append({
                "secid": secid, "day": dex, "month": r["month"],
                "k2_auc_n": float(n),
                "k2_auc_vol_log": vlog, "k2_auc_val_log": slog, "k2_auc_ret": ret,
                "k2_30m_n": float(wn), "k2_30m_vol_log": wvlog, "k2_30m_val_log": wslog,
                "k2_30m_ret": wret,
            })
    out = pd.DataFrame(rows)
    return out, skip


def k3_features(base: pd.DataFrame) -> pd.DataFrame:
    """per (secid, d_ex) K3 cross-sectional day aggregates (PIT at d_ex)."""
    ev = base.copy()
    dg = ev.groupby("day")["dyield"].agg(n="size", s="sum", m="mean")
    ev = ev.merge(dg.rename(columns={"n": "k3_n_ex", "s": "k3_sum_dyield", "m": "k3_mean_dyield"}),
                  left_on="day", right_index=True, how="left")
    ev["k3_mkt_ret_20"] = ev["mkt_ret_20"].astype(float)
    ev["k3_mkt_vol_20"] = ev["mkt_vol_20"].astype(float)
    cols = ["secid", "day", "month", "k3_n_ex", "k3_sum_dyield", "k3_mean_dyield",
            "k3_mkt_ret_20", "k3_mkt_vol_20"]
    return ev[cols].copy()


def k4_features(events: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """per (secid, d_ex) K4 O_* features as-of day < d_ex. Returns (feats, n_covered)."""
    o = pd.read_parquet(OFILE)
    o["day"] = pd.to_datetime(o["day"])
    o["asset"] = o["contract_id"].astype(str).str[:2]
    o = o.sort_values("day")
    of = o[["asset", "day"] + K4_FEATS].dropna(subset=K4_FEATS).copy()
    rows = []
    n_covered = 0
    for _, r in events.iterrows():
        asset = SHARE2ASSET.get(str(r["secid"]))
        dex = pd.Timestamp(r["day"])
        if asset is None:
            rows.append({"secid": r["secid"], "day": dex, "month": r["month"], "k4_present": 0.0})
            continue
        prior = of[(of["asset"] == asset) & (of["day"] < dex)]
        if len(prior) == 0:
            rows.append({"secid": r["secid"], "day": dex, "month": r["month"], "k4_present": 0.0})
            continue
        last = prior.iloc[-1]
        n_covered += 1
        rows.append({"secid": r["secid"], "day": dex, "month": r["month"], "k4_present": 1.0,
                     **{f: float(last[f]) for f in K4_FEATS}})
    return pd.DataFrame(rows), n_covered


def oof_channel(x: pd.DataFrame, feats: list[str], kind: str = "static") -> pd.DataFrame:
    """Two-stage expanding OOF. kind='k1' does per-fold EB target-encoding; else static feats."""
    x = x.copy()
    if kind == "static":
        zcols = [c + "_z" for c in feats] + [c + "_na" for c in feats]
        for c in feats:
            x[c + "_z"] = z_by_month(x[c], x["month"])
            x[c + "_na"] = x[c].isna().astype(float)
        x[zcols] = x[zcols].fillna(0.0)
    else:
        x["k1_eb"] = np.nan
        x["k1_n_log"] = np.nan
    x["dy"] = z_by_month(x["dyield"], x["month"]).fillna(0.0)
    x["y"] = z_by_month(x["net_R"], x["month"])
    x = x[np.isfinite(x["y"]) & np.isfinite(x["net_R"])].copy()
    months = sorted(x["month"].unique())
    blocks = np.array_split(np.array(months), FOLDS)
    pred = pd.Series(np.nan, index=x.index)

    for bi, b in enumerate(blocks[1:]):
        start = pd.Timestamp(b[0] + "-01")
        fit = x[x["day"] < start - pd.Timedelta(days=PURGE_DAYS)]
        oof = x[x["month"].isin(list(b))]
        if len(fit) < 40 or len(oof) == 0:
            continue
        y = fit["y"].to_numpy(float)
        dy = fit["dy"].to_numpy(float)
        b1 = float(np.dot(y, dy) / (np.dot(dy, dy) + 1e-9))
        res = y - b1 * dy
        if kind == "k1":
            Xf, Xo, oof_n = k1_eb_block(fit, oof, res)
        else:
            Xf = np.c_[np.ones(len(fit)), fit[zcols].to_numpy(float)]
            Xo = np.c_[np.ones(len(oof)), oof[zcols].to_numpy(float)]
        w_ridge = np.linalg.solve(Xf.T @ Xf + RIDGE_L2 * np.eye(Xf.shape[1]), Xf.T @ res)
        pred.loc[oof.index] = Xo @ w_ridge
        if kind == "k1":
            x.loc[oof.index, ["k1_eb", "k1_n_log"]] = oof_n
    x["pred_resid"] = pred
    return x


def k1_eb_block(fit: pd.DataFrame, oof: pd.DataFrame, res: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Per-fold hierarchical empirical-Bayes target-encoding on the residual.

    - fit rows: leave-one-out shrunken mean (no self-lookahead).
    - oof rows: pooled shrunken mean from the expanding fit (no outcome leakage).
    kappa = tau2 / (tau2 + sig2/n); sig2 = pooled within-name variance,
    tau2 = between-name variance (ddof=1). Degenerate cases -> kappa = 0 (shrink to global 0).
    """
    f = fit.copy()
    f["_res"] = res
    ag = f.groupby("secid")["_res"].agg(n="count", s="sum", m="mean", v="var")
    ag["v"] = ag["v"].where(ag["n"] >= 2, np.nan)
    n = ag["n"].astype(float)
    m = ag["m"].astype(float)
    v = ag["v"].astype(float)
    finite_v = np.isfinite(v.to_numpy())
    if finite_v.any():
        sig2 = float((v.to_numpy() * n.to_numpy())[finite_v].sum() / n.to_numpy()[finite_v].sum())
    else:
        sig2 = 0.0
    if not np.isfinite(sig2) or sig2 < 0:
        sig2 = 0.0
    tau2 = float(m.to_numpy().var(ddof=1)) if len(m) > 1 else 0.0
    if not np.isfinite(tau2) or tau2 < 0:
        tau2 = 0.0
    cnt = ag["n"].to_dict()
    sums = ag["s"].astype(float).to_dict()
    eb_of: dict[str, float] = {}
    for s, c in cnt.items():
        eb_of[s] = kappa_for(s, cnt, tau2, sig2) * float(ag.loc[s, "m"])
    # leave-one-out on fit rows: kappa * (sum_{-i} / (n-1))
    loo = np.array([
        (kappa_for(s, cnt, tau2, sig2) * (float(sums[s]) - float(r)) / (cnt[s] - 1))
        if cnt.get(s, 0) >= 2 else 0.0
        for s, r in zip(f["secid"], f["_res"])
    ])
    f["k1_eb"] = loo
    f["k1_n_log"] = np.log1p([cnt.get(s, 0) for s in f["secid"]])
    Xf = np.c_[np.ones(len(f)), f["k1_eb"].to_numpy(float),
               f["k1_n_log"].to_numpy(float)]
    # OOF rows: pooled shrunken mean (no leave-one-out on the target)
    oeb = np.array([eb_of.get(s, 0.0) for s in oof["secid"]])
    onc = np.array([cnt.get(s, 0) for s in oof["secid"]])
    Xo = np.c_[np.ones(len(oof)), oeb, np.log1p(onc)]
    oofn = pd.DataFrame({"k1_eb": oeb, "k1_n_log": np.log1p(onc)}, index=oof.index)
    return Xf, Xo, oofn


def kappa_for(s: str, cnt: dict, tau2: float, sig2: float) -> float:
    denom = tau2 + sig2 / max(cnt.get(s, 1), 1)
    if denom == 0:
        return 0.0
    k = tau2 / denom
    return k if np.isfinite(k) else 0.0


def k1_share_bit(got: pd.DataFrame) -> dict:
    """Share of names (>=5 OOF rows, |mean|>0) with sign-consistent blocks >= 0.6."""
    rows = []
    for secid, g in got.groupby("secid"):
        if len(g) < SHARE_NAME_MIN_N:
            continue
        overall = np.sign(g["pred_resid"].mean())
        if abs(overall) < 1e-12:
            continue
        blk = g.groupby("_block")["pred_resid"].mean()
        cons = float((np.sign(blk.to_numpy()) == overall).mean())
        rows.append({"secid": secid, "n": int(len(g)), "sign_consistent": cons})
    if not rows:
        return {"n_qualifying": 0, "share_sign_consistent": np.nan, "pass": False}
    dd = pd.DataFrame(rows)
    return {
        "n_qualifying": int(len(dd)),
        "share_sign_consistent": round(float((dd["sign_consistent"] >= SHARE_MIN).mean()), 3),
        "n_sign_consistent": int((dd["sign_consistent"] >= SHARE_MIN).sum()),
        "pass": bool((dd["sign_consistent"] >= SHARE_MIN).mean() >= SHARE_MIN),
    }


def channel_report(got: pd.DataFrame, rng: np.random.Generator, channel: str,
                   share_bit: dict | None = None) -> dict:
    dy_z = z_by_month(got["dyield"], got["month"]).fillna(0.0).to_numpy()
    pz = z_by_month(got["pred_resid"], got["month"]).fillna(0.0).to_numpy()
    score = dy_z + W * pz
    ics = [spearman(g["pred_resid"].to_numpy(), g["net_R"].to_numpy())
           for _, g in got.groupby("month")]
    out: dict = {
        "n_oof": int(len(got)),
        "months_oof": int(got["month"].nunique()),
        "n_secid_oof": int(got["secid"].nunique()),
        "resid_ic_mean": round(float(np.nanmean(ics)), 4),
        "resid_ic_median": round(float(np.nanmedian(ics)), 4),
        "books": {"event_cost": {}, "flat_0.069": {}},
        "delta_vs_blind": {"event_cost": {}, "flat_0.069": {}},
        "report_only": {},
    }
    if share_bit is not None:
        out["k1_share"] = share_bit
    for mode, key in (("event", "event_cost"), ("flat", "flat_0.069")):
        bk_blind = book_from_score(got, dy_z, mode)
        bk_ch = book_from_score(got, score, mode)
        out["books"][key]["blind_dyield"] = {
            "mean_pct_month": round(float(bk_blind.mean()), 3),
            "p5_pct_month": round(float(bk_blind.quantile(0.05)), 3),
        }
        out["books"][key]["channel"] = {
            "mean_pct_month": round(float(bk_ch.mean()), 3),
            "p5_pct_month": round(float(bk_ch.quantile(0.05)), 3),
        }
        db = delta_bootstrap(bk_ch, bk_blind, rng)
        out["delta_vs_blind"][key] = db
        # report-only w-ladder on event_cost (not gate, not best-of-N)
        if key == "event_cost":
            ladder = {}
            for w in (0.1, 0.2, 0.3, 0.5):
                bkw = book_from_score(got, dy_z + w * pz, mode)
                ladder[f"w{w}"] = round(float((bkw - bk_blind).mean()), 3)
            out["report_only"]["w_ladder_delta"] = ladder
    # LGBM report-only on event_cost
    gb = lgbm_resid(got)
    out["report_only"]["lgbm_resid_delta"] = gb
    return out


def lgbm_resid(got: pd.DataFrame) -> dict | None:
    try:
        import lightgbm as lgb
    except Exception:
        return None
    dy_z = z_by_month(got["dyield"], got["month"]).fillna(0.0)
    feats = [c for c in got.columns if c.endswith("_z") or c.endswith("_na")]
    si = got["secid"].astype("category").cat.codes.to_numpy()
    got2 = got.copy()
    got2["_si"] = si
    X = got2[feats].to_numpy(float)
    y = got2["pred_resid"].to_numpy(float)
    m = np.isfinite(y)
    if m.sum() < 80 or X.shape[1] == 0:
        return None
    X = np.nan_to_num(X)
    params = dict(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=20,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED,
                  verbose=-1, n_jobs=4)
    mod = lgb.LGBMRegressor(**params)
    mod.fit(X[m], y[m])
    p = mod.predict(X)
    pz = z_by_month(pd.Series(p, index=got.index), got["month"]).fillna(0.0)
    bk_ch = book_from_score(got, dy_z.to_numpy() + pz.to_numpy(), "event")
    bk_blind = book_from_score(got, dy_z.to_numpy(), "event")
    return {"delta_pct_month": round(float((bk_ch - bk_blind).mean()), 3),
            "n_used": int(m.sum())}


def run_channel(base: pd.DataFrame, ch: str, cache: dict) -> dict:
    rng = np.random.default_rng(int(f"{SEED}{sum(ord(c) for c in ch)}") % (2**32))
    if ch == "K1":
        x = base[["secid", "seg", "day", "month", "dyield", "net_R", "R", "cost_R"]].copy()
        x = oof_channel(x, [], kind="k1")
        feats_exp = ["k1_eb"]
    elif ch == "K2":
        f2 = cache["k2"]
        x = base[["secid", "seg", "day", "month", "dyield", "net_R", "R", "cost_R"]].merge(
            f2[["secid", "day", "k2_auc_n", "k2_auc_vol_log", "k2_auc_val_log", "k2_auc_ret",
                "k2_30m_n", "k2_30m_vol_log", "k2_30m_val_log", "k2_30m_ret"]],
            on=["secid", "day"], how="left")
        x = oof_channel(x, ["k2_auc_n", "k2_auc_vol_log", "k2_auc_val_log", "k2_auc_ret"])
        feats_exp = ["k2_auc_n", "k2_auc_vol_log", "k2_auc_val_log", "k2_auc_ret"]
    elif ch == "K3":
        f3 = cache["k3"]
        x = base[["secid", "seg", "day", "month", "dyield", "net_R", "R", "cost_R"]].merge(
            f3[["secid", "day", "k3_n_ex", "k3_sum_dyield", "k3_mean_dyield",
                "k3_mkt_ret_20", "k3_mkt_vol_20"]],
            on=["secid", "day"], how="left")
        x = oof_channel(x, ["k3_n_ex", "k3_sum_dyield", "k3_mean_dyield",
                            "k3_mkt_ret_20", "k3_mkt_vol_20"])
        feats_exp = ["k3_n_ex", "k3_sum_dyield", "k3_mean_dyield", "k3_mkt_ret_20", "k3_mkt_vol_20"]
    elif ch == "K4":
        f4, n_covered = cache["k4"]
        x = base[["secid", "seg", "day", "month", "dyield", "net_R", "R", "cost_R"]].merge(
            f4[["secid", "day", "k4_present"] + K4_FEATS],
            on=["secid", "day"], how="left")
        x = oof_channel(x, K4_FEATS)
        feats_exp = K4_FEATS
    else:
        raise ValueError(ch)

    # record block id for K1 share bit (set on got rows)
    got = x.dropna(subset=["pred_resid"]).copy()
    if len(got) == 0:
        return {"feats": feats_exp, "n_oof": 0, "months_oof": 0,
                "coverage_limited": ch == "K4", "gate": "no_oof", "delta_vs_blind": None}

    # assign block index to got rows (expanding blocks, first block has no OOF)
    months = sorted(got["month"].unique())
    blk_of_month = {}
    blocks = np.array_split(np.array(sorted(x["month"].unique())), FOLDS)
    for bi, b in enumerate(blocks):
        for mm in b:
            blk_of_month[mm] = bi
    got["_block"] = got["month"].map(blk_of_month)

    share_bit = k1_share_bit(got) if ch == "K1" else None

    # coverage for K4: OOF rows where all 5 O_* features present
    coverage_limited = False
    n_covered_oof = int(got["k4_present"].sum()) if ch == "K4" else None
    if ch == "K4":
        coverage_limited = (n_covered_oof < MIN_COVERED)

    rep = channel_report(got, rng, ch, share_bit=share_bit)
    rep["feats"] = feats_exp
    rep["coverage_limited"] = coverage_limited
    if ch == "K4":
        rep["n_covered_oof"] = n_covered_oof
        rep["n_covered_all_trainval"] = int(cache["k4_covered_all"])

    # gate on event_cost
    db = rep["delta_vs_blind"]["event_cost"]
    delta_ok = db["delta_pct_month"] >= GATE_D[ch]
    wave_delta_ok = db["delta_pct_month"] >= GATE_WAVE
    lb_ok = db["ci_lb_gt_0"]
    share_ok = (rep.get("k1_share", {}).get("pass", False)) if ch == "K1" else True
    rep["gate"] = {
        "required_delta": GATE_D[ch],
        "required_delta_wave": GATE_WAVE,
        "delta_pass": bool(delta_ok),
        "wave_delta_pass": bool(wave_delta_ok),
        "ci_lb_gt_0": bool(lb_ok),
        "share_pass": bool(share_ok),
        "coverage_limited": bool(coverage_limited),
        "wave_pass": bool(wave_delta_ok and lb_ok),
        "fed_to_s4": bool(not coverage_limited and delta_ok and lb_ok and share_ok),
    }
    return rep


def main() -> None:
    rng_canon = np.random.default_rng(SEED)  # baseline wallet (not used for channel rng seeds)
    base_all = build_base()
    base = base_all[base_all["seg"] == "train"].copy()

    # ---- channel feature caches (computed once, deterministic) ----
    k2, k2_skipped = k2_features(base_all[["secid", "day", "month"]])
    k3 = k3_features(base_all)  # day context from train+val schedule (public ex-date info)
    k4, k4_covered_all = k4_features(base_all)  # coverage from all train/val events
    cache = {"k2": k2, "k3": k3, "k4": (k4, k4_covered_all), "k4_covered_all": k4_covered_all}

    channels = {}
    for ch in ["K1", "K2", "K3", "K4"]:
        rep = run_channel(base, ch, cache)
        channels[ch] = rep

    wave = {
        "passed_any_channel": bool(any(v.get("gate", {}).get("wave_pass", False)
                                       for v in channels.values())),
        "fed_to_s4": [ch for ch, v in channels.items() if v["gate"]["fed_to_s4"]],
    }

    out = {
        "wave": "S1",
        "pre_reg": "T-20261214-37",
        "git_sha": git_sha(),
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "params": {
            "risk": RISK, "cap": CAP, "folds": FOLDS, "purge_days": PURGE_DAYS,
            "ridge_l2": RIDGE_L2, "w_canon": W, "nboot": NBOOT, "seed": SEED,
            "min_covered": MIN_COVERED, "share_min": SHARE_MIN, "share_name_min_n": SHARE_NAME_MIN_N,
            "cost_flat": 0.069,
            "gate_delta": GATE_D,
        },
        "audit": {
            "n_train_events": int((base_all["seg"] == "train").sum()),
            "n_val_events": int((base_all["seg"] == "val").sum()),
            "n_test_events_read_but_never_used": int((pd.read_parquet(DS, columns=["seg"])["seg"] == "test").sum()),
            "n_co_clearing_dup_trainval": int(base_all.duplicated(subset=["secid", "day"]).sum()),
            "n_secid": int(base_all["secid"].nunique()),
            "n_month_train": int(base["month"].nunique()),
            "n_skipped_no_0959": int(k2_skipped),
        },
        "channels": channels,
        "wave_gate": wave,
    }
    _hashme = {k: v for k, v in out.items() if k != "generated_utc"}
    payload = json.dumps(_hashme, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    OUT_J.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    OUT_MD.write_text(render_md(out), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ["params", "audit", "channels", "wave_gate", "payload_sha256"]},
                     ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {OUT_J}\nwrote {OUT_MD}")


def render_md(out: dict) -> str:
    L = []
    L.append("# S1 — channel screen (K1–K4, SIGNAL-FORGE)\n")
    L.append(f"- pre-reg: **{out['pre_reg']}**, git `{out['git_sha']}`, payload `{out['payload_sha256']}`")
    pr = out["params"]
    L.append(f"- метод: two-stage OOF (6 expanding month-блоков, purge {pr['purge_days']}д), ridge "
             f"λ={pr['ridge_l2']}, скор = dy_z + w·pz (w={pr['w_canon']}), книга топ-{pr['cap']}/мес, "
             f"риск {pr['risk']:.2%}; Δ к blind(dyield), блочный bootstrap B={pr['nboot']}, "
             f"seed {pr['seed']}, CI95." )
    au = out["audit"]
    L.append(f"- события: train {au['n_train_events']}/val {au['n_val_events']}, co-clearing дублей "
             f"{au['n_co_clearing_dup_trainval']}, secid {au['n_secid']}, месяцы train {au['n_month_train']}; "
             f"test-строк в файле {au['n_test_events_read_but_never_used']} (не читались).\n")
    L.append("\n## Гейты каналов (event_cost, %/мес)\n")
    L.append("| канал | фичи | n_oof | Δ vs blind | CI LB | LB>0 | гейт волны Δ≥ | coverage | волна | S4 | вердикт |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for ch, v in out["channels"].items():
        g = v["gate"]
        db = v["delta_vs_blind"]["event_cost"]
        cov = f"limited({v['n_covered_oof']})" if ch == "K4" else "—"
        verdt = ("PASS" if (g.get("wave_pass") and g.get("fed_to_s4")) else
                 ("wave-PASS" if g.get("wave_pass") else ("coverage-limited" if v.get("coverage_limited") else "FAIL")))
        L.append(f"| {ch} | {','.join(v['feats'][:4])}{'…' if len(v['feats'])>4 else ''} | {v['n_oof']} | "
                 f"{db['delta_pct_month']} | {db['boot_ci95'][0]} | {'да' if db['ci_lb_gt_0'] else 'нет'} | "
                 f"{g['required_delta_wave']} | {cov} | {'да' if g['wave_pass'] else 'нет'} | "
                 f"{'да' if g['fed_to_s4'] else 'нет'} | {verdt} |")
    L.append(f"\n**Гейт волны:** ≥1 канал Δ≥+0.15 ∧ CI LB>0 → "
             f"{'**PASS**' if out['wave_gate']['passed_any_channel'] else 'FAIL'}; "
             f"подано в S4: {out['wave_gate']['fed_to_s4'] or '—'} (S4 безусловна).")
    L.append("\n## Детали каналов\n")
    for ch, v in out["channels"].items():
        g = v["gate"]
        L.append(f"### {ch} (n_oof {v['n_oof']}, месяцев {v['months_oof']}, secid {v['n_secid_oof']})")
        L.append(f"- фичи: `{','.join(v['feats'])}`; resid-IC mean {v['resid_ic_mean']} "
                 f"(median {v['resid_ic_median']}) — report-only (IC не гейт).")
        if "k1_share" in v:
            ks = v["k1_share"]
            L.append(f"- K1 share-of-names: qualifying {ks['n_qualifying']}, "
                     f"sign-consistent {ks['n_sign_consistent']}, "
                     f"share {ks['share_sign_consistent']} (гейт ≥{pr['share_min']}, "
                     f"{'PASS' if ks['pass'] else 'FAIL'})")
        L.append(f"- подача в S4: Δ ≥ {g['required_delta']} ∧ LB>0"
                 f"{', share ≥ 0.6' if ch == 'K1' else ''}{', не coverage-limited' if ch == 'K4' else ''} "
                 f"— fed={g['fed_to_s4']}, wave_pass={g['wave_pass']}")
        for mode in ["event_cost", "flat_0.069"]:
            b = v["books"][mode]["blind_dyield"]
            c = v["books"][mode]["channel"]
            d = v["delta_vs_blind"][mode]
            L.append(f"- {mode}: blind {b['mean_pct_month']} (p5 {b['p5_pct_month']}) → канал "
                     f"{c['mean_pct_month']} (p5 {c['p5_pct_month']}); Δ {d['delta_pct_month']} "
                     f"CI95 {d['boot_ci95']}, LB>0 {d['ci_lb_gt_0']}, months-better {d['share_months_better']}")
        if v.get("report_only"):
            L.append(f"- report-only: w-ladder {v['report_only'].get('w_ladder_delta')}, "
                     f"LGBM-res Δ {v['report_only'].get('lgbm_resid_delta')}")
    wg = out["wave_gate"]
    L.append(f"\n## Итог\nS1 поставляет в S4 каналы: {wg['fed_to_s4'] or 'нет'}. "
             f"Волна S1: {'PASS (есть канал)' if wg['passed_any_channel'] else 'FAIL (каналы не дают Δ)'}. "
             f"S4 безусловна; продукт-минимум = правило dyield + издержки + широта.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
