"""E1 — channel screen C1–C8 (EVENT-FOUNDRY, PLAN-20261215k §3/§5; pre-reg T-20261215-44).

Каждый канал = дешёвый ridge на остатке `dyield` (наследует протокол S1
`sf_s1_20261214.py` 1-в-1: two-stage expanding 6-месячных блоков, purge 21д,
y=z(net_R), dy=z(dyield), b1=OLS(y~dy), res=y−b1·dy, ridge λ=1e-2,
скор = dy_z + w·pz, w=1.0 канон; z — внутри (family, month), канонная группировка
судьи). Судья — канон E0 `nn_robot.signal.ef_metrics`:

  * **SK** (primary, навык): частичный rank-IC(score | dyield) к net_R, среднее
    по (family×month) клеткам; month-block bootstrap B=2000 seed 20261214 (CI95);
    placebo — перестановка score внутри (family,month) B=200 seed 20261213.
    Гейт канала (пре-рег T-20261215-44): `SK ≥ 0.10 ∧ CI LB > 0` + BH FDR q ≤ 0.10
    по каналам. p-значение канала — эмпирическое из placebo-нуля:
    `p = (1 + #{perm: perm_SK >= real_SK}) / (B_p + 1)`, B_p=2000 seed 20261213.
  * **BK** (secondary, деньги): Δ книги X5 (event cost, капы 8/5) к blind
    `zfam(dyield)`; month-block bootstrap CI95. BK не гейт («деньги впереди
    мощности», план §4) — только отчёт.
  * **Placebo-гейт плана §4** (real ≥ q99 судьи) — отчёт; fed требует и его.

Каналы (все фичи PIT к моменту решения; интрадей — 1m store с 2019):
  C1 первый час 10:00–11:00 MSK дня события + замер `cost_R` входа 11:00.
  C2 дивидендная история (стор 2014+).
  C3 кросс-секция/пиры (не K3 1-в-1: sum/gap excl-self, peer momentum ret5/21).
  C4 опционы как состояние рынка: IV/skew RTS (RI) + Si (SR), as-of < d_ex.
  C5 M2 auction imbalance — предыдущий торговый день (последний M2-day < дня).
  C6 path-signature (features_signature, decision 08:00 UTC), 23 фичи.
  C7 twin-дистанция от типичной 5-мин формы имени за трал 20 торговых дней.
  C8 режим/календарь + IMOEX-фон; ставка — файла нет, N/A.

Интрадей-каналы (C1/C6/C7) — 2019+ → coverage-limited, если < MIN_COVERED OOF.
Для C1/C6/C7 — **leak-check**: SK на том же скоре против post-window таргета
`net_R_post11` (таргет БЕЗ сегмента 10:00–11:00): для M1a R=−(close/open−1)/σ
(весь день события — в таргете!) → base P_11; для M1b R=(c[i+5]/o[i]−1)/σ →
base P_11. Если pre-reg SK держится только на overlap-е, leak-SK ≈ 0 — помечаем.

Детерминизм: фикс. seeds, порядок draw-ов, без RNG в фичах → канон == RERUN
(payload_sha256 совпадает; из хеша исключён `generated_utc`). CPU-only.
`test`-сегмента в sf_ds2 нет (train-only, 1524) — не читается.

Выход: `reports/ef-e1-20261216.{json,md}`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nn_robot.data.features_signature import (  # noqa: E402
    SignatureConfig, per_day_signature_frame)
from nn_robot.signal import ef_metrics as m  # noqa: E402

DS2 = ROOT / "data/processed/sf_ds2/RUN-20261216-182959-sfds2/sf_ds2.parquet"
CANDLES = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
DIV = ROOT / "data/raw/dividends/RUN-20261215-075954-4f86c04/dividends.parquet"
M2P = ROOT / "data/processed/ff_f6/RUN-20261211-165442-d665eef/m2_events.parquet"
OSURF = ROOT / "data/processed/features_v4/O/v1/o.parquet"
IMX = ROOT / "data/raw/imoex/RUN-20261208-imoex-full/imoex_daily.parquet"
OUT_J = ROOT / "reports" / "ef-e1-20261216.json"
OUT_MD = ROOT / "reports" / "ef-e1-20261216.md"

# ---- frozen E1 parameters (pre-reg T-20261215-44 + E0 judge defaults) --------
FOLDS = 6
PURGE_DAYS = 21
RIDGE_L2 = 1e-2
W = 1.0
SK_GATE = 0.10
BK_GATE = 0.30
FDR_Q = 0.10
MIN_COVERED = 30
BOOT_B = 2000
BOOT_SEED = 20261214
PLACEBO_B = 200
PLACEBO_SEED = 20261213
FDR_PLACEBO_B = 2000                     # длина p-value null (формула в докстринге)
FDR_PLACEBO_SEED = 20261213
INTRA_DAY0 = pd.Timestamp("2019-01-01")  # 1m store starts 2019
TWIN_WIN = 20                            # C7 трал (торговых дней)
SIG_DECISION_UTC = "08:00"               # 11:00 MSK = 08:00 UTC
MSK = "Europe/Moscow"
MIN_VOLRATIO_PRIOR = 5                   # C1 vol_ratio: мин. пред. дней
SESSION_B0 = 120                         # 10:00 MSK, 5-мин бакет от полуночи
SESSION_B1 = 225                         # 18:45 MSK exclusive
SESSION_LEN = SESSION_B1 - SESSION_B0

C4_ASSETS = ("RI", "SR")
C4_FEATS = ["o_atm_iv", "o_rr_25d", "o_smile_25d",
            "o_iv_rv_ratio", "o_iv_mom_21", "o_atm_iv_rank_252"]
C1_FEATS = ["c1_sv_frac", "c1_sv_frac_015", "c1_sv_frac_030", "c1_sv_frac_045",
            "c1_vwap_dev", "c1_range_h", "c1_auc_share", "c1_vol_ratio",
            "c1_open_ret", "c1_n_bars"]
SIG_DROP = ["sig_corr_m", "sig_corr_mlead", "sig_corr_mlag", "sig_ll_asym", "sg_na"]
C2_FEATS = ["c2_days_dec_ex", "c2_dyield_med_rel", "c2_d_prev", "c2_n_pay_365",
            "c2_gap_dec", "c2_reg_annual", "c2_reg_quarter", "c2_reg_irreg"]
C3_FEATS = ["c3_n_ex", "c3_sum_dyield_excl", "c3_mean_gap_excl",
            "c3_peers_ret5", "c3_peers_ret21"]
C5_FEATS = ["c5_signed_share", "c5_v_sig", "c5_sigma20", "c5_ret"]
C8_FEATS = ["c8_dow", "c8_month_sin", "c8_month_cos", "c8_season",
            "c8_sigma_rc", "c8_vol_z", "c8_imoex_ret1", "c8_m2_sigma20"]
M1A, M1B = "M1a", "M1b"


def git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()[:12]
    except Exception:  # noqa: BLE001
        return "unknown"


# ---------------------------------------------------------------------------
# pure helpers (in-memory testable)
# ---------------------------------------------------------------------------
def z_group(s: pd.Series, fam: pd.Series, month: pd.Series) -> pd.Series:
    """z-score within (family, month) — canonical grouping of the E0 judge."""
    g = fam.astype(str) + "|" + month.astype(str)
    mean = s.groupby(g).transform("mean")
    sd = s.groupby(g).transform("std") + 1e-9
    return (s - mean) / sd


def bh_fdr(pvals: list[float]) -> list[float]:
    """Benjamini-Hochberg q-values (monotone), input order.

    q_(k) = min_{j>=k} m·p_(j)/j (по упорядоченным p), монотонизация от
    наибольшего p к наименьшему.
    """
    n = len(pvals)
    order = np.argsort(pvals, kind="stable")
    raw = np.empty(n, dtype=float)
    for rank, i in enumerate(order, start=1):
        raw[i] = float(pvals[i]) * n / rank
    q = np.empty(n, dtype=float)
    running = np.inf
    for i in reversed(order):
        running = min(running, raw[i])
        q[i] = running
    return [min(1.0, float(v)) for v in q]


def placebo_pvalue(got: pd.DataFrame, score: np.ndarray, rng: np.random.RandomState,
                   b: int) -> dict:
    """Односторонний эмпирический p из placebo-нуля (перестановка score внутри
    (family, month), как канон судьи): p = (1 + #{perm: perm_SK >= real})/(b+1)."""
    x = got.assign(_s=np.asarray(score, dtype=float))
    real = m.partial_rank_ic(x, x["_s"].to_numpy())
    null = []
    for _ in range(int(b)):
        perm = x.groupby(["family", "month"])["_s"].transform(
            lambda s: rng.permutation(s.to_numpy()))
        null.append(m.partial_rank_ic(x, perm.to_numpy()))
    null = np.array(null)
    n_ge = int((null >= real).sum())
    return {"sk_real": float(real), "p": float((n_ge + 1) / (b + 1)),
            "n_ge": n_ge, "b": int(b), "q99": float(np.quantile(null, 0.99)),
            "pass_q99": bool(real >= float(np.quantile(null, 0.99)))}


def first_hour_features(bars_day: pd.DataFrame) -> dict:
    """C1: фичи первого часа (бары, начатые в [10:00, 11:00) MSK) + vol1h.
    Pure/deterministic; окно 10:00–11:00 отсутствует -> все NaN."""
    nan = float("nan")
    out = {f"c1_{c}": nan for c in
           ["sv_frac", "sv_frac_015", "sv_frac_030", "sv_frac_045",
            "vwap_dev", "range_h", "auc_share", "vol1h", "open_ret", "n_bars"]}
    if bars_day is None or len(bars_day) == 0:
        return out
    b = bars_day.sort_values("begin")
    b["_hhmm"] = b["msk"].dt.hour * 100 + b["msk"].dt.minute
    win = b[(b["_hhmm"] >= 1000) & (b["_hhmm"] < 1100)]
    if len(win) == 0:
        return out
    o = float(b.iloc[0]["open"])
    auc_vol = float(b[b["_hhmm"] == 959]["volume"].sum())

    def _sv_frac(ww: pd.DataFrame) -> float:
        vol = float(ww["volume"].sum())
        if vol <= 0:
            return nan
        sv = float((np.sign(ww["close"].to_numpy() - ww["open"].to_numpy())
                    * ww["volume"].to_numpy()).sum())
        return sv / vol

    vol1h = float(win["volume"].sum())
    out["c1_vol1h"] = vol1h
    out["c1_n_bars"] = float(len(win))
    if vol1h <= 0:
        return out
    out["c1_sv_frac"] = _sv_frac(win)
    out["c1_sv_frac_015"] = _sv_frac(win[win["_hhmm"] < 1015])
    out["c1_sv_frac_030"] = _sv_frac(win[win["_hhmm"] < 1030])
    out["c1_sv_frac_045"] = _sv_frac(win[win["_hhmm"] < 1045])
    typ = (win["high"] + win["low"] + win["close"]) / 3.0
    vw = float((typ * win["volume"]).sum() / vol1h)
    p11 = float(win["close"].iloc[-1])
    out["c1_vwap_dev"] = p11 / vw - 1.0 if vw > 0 else nan
    out["c1_range_h"] = (float(win["high"].max()) - float(win["low"].min())) / p11
    out["c1_auc_share"] = auc_vol / vol1h
    out["c1_open_ret"] = p11 / o - 1.0 if o > 0 else nan
    return out


def five_min_path(bars_day: pd.DataFrame) -> np.ndarray | None:
    """Нормализованный 5-мин путь дня (close-to-close лог-доходности на сессии
    10:00–18:45 MSK, divided by day realized-σ), массив длины SESSION_LEN
    (NaN где возврата нет). None, если день тонкий."""
    if bars_day is None or len(bars_day) < 30:
        return None
    b = bars_day.sort_values("begin")
    tod = b["msk"].dt.hour * 60 + b["msk"].dt.minute
    b5 = (tod // 5).to_numpy(dtype=np.int64) - SESSION_B0
    cl = b["close"].to_numpy(float)
    order = np.arange(len(b5))
    mask = (b5 >= 0) & (b5 < SESSION_LEN) & np.isfinite(cl) & (cl > 0)
    out = np.full(SESSION_LEN, np.nan)
    if mask.sum() == 0:
        return None
    best = np.full(SESSION_LEN, -1, dtype=int)
    np.maximum.at(best, b5[mask], order[mask])
    sel = best >= 0
    out[sel] = cl[best[sel]]
    pos = np.where(sel)[0]
    if len(pos) < 30:
        return None
    closes = out[pos]
    rets = np.diff(np.log(closes))
    x = np.full(SESSION_LEN, np.nan)
    x[pos[1:]] = rets
    m_ = np.isfinite(x)
    if m_.sum() < 30:
        return None
    sd = float(np.std(x[m_], ddof=1))
    if not np.isfinite(sd) or sd <= 0:
        return None
    v = x.copy()
    v[m_] = (x[m_] - x[m_].mean()) / sd
    return v


def twin_stats(prev: deque, v: np.ndarray) -> dict:
    """c7_dist = mean((v−m)^2), c7_corr = pearson(v,m) против трал-среднего m
    (по ≤ TWIN_WIN пред. дням; позиции с ≥ 8 непустыми пред. днями)."""
    nan = float("nan")
    if len(prev) == 0:
        return {"c7_dist": nan, "c7_corr": nan, "c7_n_prev": 0.0}
    V = np.stack([p["v"] for p in prev])                 # (k, L)
    cnt = np.isfinite(V).sum(axis=0)
    Vf = np.where(np.isfinite(V), V, 0.0)
    mean = Vf.sum(axis=0) / np.maximum(cnt, 1)
    ok = cnt >= 8
    if ok.sum() == 0:
        return {"c7_dist": nan, "c7_corr": nan, "c7_n_prev": float(len(prev))}
    mvec = np.where(ok, mean, np.nan)
    both = np.isfinite(v) & ok
    if both.sum() < 8:
        return {"c7_dist": nan, "c7_corr": nan, "c7_n_prev": float(len(prev))}
    dist = float(np.nanmean((v - mvec) ** 2))
    va, ma = v[both], mvec[both]
    corr = float(np.corrcoef(va, ma)[0, 1]) if va.std() > 0 and ma.std() > 0 else nan
    return {"c7_dist": dist, "c7_corr": corr, "c7_n_prev": float(len(prev))}


def oof_channel_static(x: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Two-stage expanding OOF (S1 verbatim, kind='static'): feature z (family×month)
    + _na flags, y/dy канон, expanding месячные блоки по day_oof, purge 21д,
    ridge λ=1e-2 на остатке. → pred_resid (OOF)."""
    x = x.copy()
    zcols = [c + "_z" for c in feats] + [c + "_na" for c in feats]
    for c in feats:
        x[c + "_z"] = z_group(x[c], x["family"], x["month"])
        x[c + "_na"] = x[c].isna().astype(float)
    x[zcols] = x[zcols].fillna(0.0)
    x["dy"] = m.zfam(x, "dyield").fillna(0.0)
    x["y"] = z_group(x["net_R"], x["family"], x["month"])
    x = x[np.isfinite(x["y"]) & np.isfinite(x["net_R"])].copy()
    months = sorted(x["month"].unique())
    blocks = np.array_split(np.array(months), FOLDS)
    pred = pd.Series(np.nan, index=x.index)
    for bi, b in enumerate(blocks[1:]):
        start = pd.Timestamp(b[0] + "-01")
        fit = x[x["day_oof"] < start - pd.Timedelta(days=PURGE_DAYS)]
        oof = x[x["month"].isin(list(b))]
        if len(fit) < 40 or len(oof) == 0:
            continue
        y = fit["y"].to_numpy(float)
        dy = fit["dy"].to_numpy(float)
        b1 = float(np.dot(y, dy) / (np.dot(dy, dy) + 1e-9))
        res = y - b1 * dy
        Xf = np.c_[np.ones(len(fit)), fit[zcols].to_numpy(float)]
        Xo = np.c_[np.ones(len(oof)), oof[zcols].to_numpy(float)]
        w_ridge = np.linalg.solve(Xf.T @ Xf + RIDGE_L2 * np.eye(Xf.shape[1]),
                                  Xf.T @ res)
        pred.loc[oof.index] = Xo @ w_ridge
    x["pred_resid"] = pred
    return x


def _load_bars(secid: str, cache: dict) -> pd.DataFrame | None:
    if secid in cache:
        return cache[secid]
    try:
        raw = pd.read_parquet(CANDLES / secid / "1m.parquet",
                              columns=["begin", "open", "high", "low", "close", "volume"])
    except Exception:  # noqa: BLE001
        cache[secid] = None
        return None
    raw["begin"] = pd.to_datetime(raw["begin"], utc=True)
    raw["msk"] = raw["begin"].dt.tz_convert(MSK)
    raw["date"] = raw["msk"].dt.normalize().dt.tz_localize(None)
    cache[secid] = raw
    return raw


# ---------------------------------------------------------------------------
# channel feature builders
# ---------------------------------------------------------------------------
def intraday_feats(events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Общий 1m-кук: C1 (первый час + vol_ratio PIT) + C6 (сигнатуры, decision
    08:00 UTC) + C7 (twin) per (secid, day)."""
    sig_cfg = SignatureConfig(decision_utc_time=SIG_DECISION_UTC)
    need = sorted(set(events["secid"]) & set(x.name for x in CANDLES.iterdir()))
    cache: dict = {}
    c1_all, sig_all, tw_all = [], [], []
    for secid in need:
        bars = _load_bars(secid, cache)
        if bars is None or len(bars) == 0:
            continue
        # C1 + prices
        c1d: list[dict] = []
        for day, g in bars.groupby("date", sort=True):
            f = first_hour_features(g)
            if not np.isfinite(f["c1_vol1h"]):
                continue
            win = g[(g["msk"].dt.hour * 100 + g["msk"].dt.minute >= 1000)
                    & (g["msk"].dt.hour * 100 + g["msk"].dt.minute < 1100)]
            if len(win) == 0:
                continue
            gs = g.sort_values("begin")
            rec = {"secid": secid, "day": pd.Timestamp(day), **f}
            rec["c1_p11"] = float(win["close"].iloc[-1])
            rec["c1_open"] = float(gs.iloc[0]["open"])
            rec["c1_close"] = float(gs["close"].iloc[-1])
            c1d.append(rec)
        if not c1d:
            continue
        c1 = pd.DataFrame(c1d)
        # c1_vol_ratio: PIT trailing-mean (≤ TWIN_WIN пред. дней) первого часа
        vol = c1.set_index("day")["c1_vol1h"].astype(float)
        cs = vol.cumsum().fillna(0.0)
        n_prev = np.minimum(np.arange(len(vol)), TWIN_WIN).astype(float)
        sum_prev = cs.shift(1).fillna(0.0) - cs.shift(TWIN_WIN + 1).fillna(0.0)
        mean_prev = sum_prev / np.maximum(n_prev, 1.0)
        has_prior = (n_prev >= MIN_VOLRATIO_PRIOR)
        c1["c1_vol_ratio"] = c1["c1_vol1h"].astype(float) / mean_prev.to_numpy()
        c1.loc[~has_prior, "c1_vol_ratio"] = np.nan
        c1_all.append(c1)
        # C6 signatures
        sf = per_day_signature_frame(bars, {}, sig_cfg)
        sf = sf.drop(columns=[c for c in SIG_DROP if c in sf.columns])
        sf.insert(0, "secid", secid)
        sig_all.append(sf)
        # C7 twin
        prev: deque = deque()
        tw_rows: list[dict] = []
        for day, g in bars.groupby("date", sort=True):
            v = five_min_path(g)
            day_ts = pd.Timestamp(day)
            if v is None:
                tw_rows.append({"secid": secid, "day": day_ts,
                                "c7_dist": np.nan, "c7_corr": np.nan,
                                "c7_n_prev": np.nan})
                continue
            st = twin_stats(prev, v)
            tw_rows.append({"secid": secid, "day": day_ts,
                            "c7_dist": st["c7_dist"], "c7_corr": st["c7_corr"],
                            "c7_n_prev": st["c7_n_prev"]})
            prev.append({"day": day_ts, "v": v})
            while len(prev) > TWIN_WIN:
                prev.popleft()
        tw_all.append(pd.DataFrame(tw_rows))
    c1 = pd.concat(c1_all, ignore_index=True) if c1_all else \
        pd.DataFrame(columns=["secid", "day"])
    sig = pd.concat(sig_all, ignore_index=True) if sig_all else \
        pd.DataFrame(columns=["secid", "day"])
    tw = pd.concat(tw_all, ignore_index=True) if tw_all else \
        pd.DataFrame(columns=["secid", "day"])
    return c1, sig, tw


def close_plus5() -> pd.DataFrame:
    """(secid, day) -> close через 5 торговых дней (для M1b post-window таргета).
    Из 1m-баров (close последнего бара дня, +5 торговых дней)."""
    rows = []
    for secid in sorted(x.name for x in CANDLES.iterdir()):
        try:
            b = pd.read_parquet(CANDLES / secid / "1m.parquet", columns=["begin", "close"])
        except Exception:  # noqa: BLE001
            continue
        b["begin"] = pd.to_datetime(b["begin"], utc=True)
        b["date"] = b["begin"].dt.tz_convert(MSK).dt.normalize().dt.tz_localize(None)
        close_by_day = b.groupby("date")["close"].last()
        days = close_by_day.index.to_numpy()
        closes = close_by_day.to_numpy(float)
        idx = {d: i for i, d in enumerate(days)}
        for d, i in idx.items():
            if i + 5 < len(days):
                rows.append({"secid": secid, "day": d, "c1_close_p5": float(closes[i + 5])})
    return pd.DataFrame(rows)


def c2_feats(events: pd.DataFrame, div: pd.DataFrame) -> pd.DataFrame:
    """Дивидендная история (PIT: история — только прошлые выплаты, declared_date
    < дня события; текущий дивиденд matching 100% по (secid, declared_date))."""
    d = events[["secid", "day", "d_ex", "declared_date", "dividend_net"]].copy()
    d["day"] = pd.to_datetime(d["day"])
    d["declared_date"] = pd.to_datetime(d["declared_date"])
    dv = div.copy()
    dv["declared_date"] = pd.to_datetime(dv["declared_date"])
    pays = {"Annual": 1.0, "Semi-Anl": 2.0, "Quarter": 4.0, "Irreg": np.nan}
    dv["_payyr"] = dv["regularity"].astype(str).map(pays)
    rows = []
    for _, r in d.iterrows():
        day = pd.Timestamp(r["day"])
        prior = dv[(dv["secid"] == r["secid"]) & (dv["declared_date"] < day)]
        prior = prior.sort_values("declared_date")
        dvals = prior["dividend_net"].astype(float).to_numpy()
        pdays = prior["declared_date"].to_numpy()
        cur = float(r["dividend_net"]) if pd.notna(r["dividend_net"]) else np.nan
        row = {"secid": r["secid"], "day": day,
               "c2_days_dec_ex": float((pd.Timestamp(r["d_ex"]) - pd.Timestamp(r["declared_date"])).days)}
        if len(prior):
            pys = prior["_payyr"].to_numpy(dtype=float)
            pys = pys[np.isfinite(pys)]
            reg_r = float(np.median(pys)) if len(pys) else np.nan
            med = float(np.median(dvals))
            row["c2_reg_annual"] = 1.0 if reg_r == 1.0 else 0.0
            row["c2_reg_quarter"] = 1.0 if reg_r == 4.0 else 0.0
            row["c2_reg_irreg"] = 1.0 if np.isnan(reg_r) else 0.0
            row["c2_n_pay_365"] = float(((day - pd.to_datetime(pdays)) < pd.Timedelta(days=365)).sum())
            row["c2_n_pay_total"] = float(len(dvals))
            row["c2_d_prev"] = (cur / float(dvals[-1]) - 1.0) if (pd.notna(cur) and dvals[-1] > 0) else np.nan
            row["c2_dyield_med_rel"] = (cur / med - 1.0) if (pd.notna(cur) and med > 0) else np.nan
            row["c2_gap_dec"] = float((day - pd.Timestamp(pdays[-1])).days)
        else:
            row.update({"c2_reg_annual": np.nan, "c2_reg_quarter": np.nan,
                        "c2_reg_irreg": np.nan, "c2_n_pay_365": np.nan,
                        "c2_n_pay_total": 0.0, "c2_d_prev": np.nan,
                        "c2_dyield_med_rel": np.nan, "c2_gap_dec": np.nan})
        rows.append(row)
    out = pd.DataFrame(rows)
    out["c2_n_pay_365"] = pd.to_numeric(out["c2_n_pay_365"], errors="coerce")
    return out


def c3_feats(base: pd.DataFrame) -> pd.DataFrame:
    """Кросс-секция дня по d_ex (PIT: со-события объявлены ≤ дня решения события).
    Не K3-в-1-в-1: sum/gap — excl.self, peer momentum ret_5/ret_21 (новое)."""
    d = base[["secid", "d_ex", "day", "declared_date", "dyield", "gap", "ret_5", "ret_21"]].copy()
    d["day"] = pd.to_datetime(d["day"])
    d["d_ex"] = pd.to_datetime(d["d_ex"])
    d["declared_date"] = pd.to_datetime(d["declared_date"])
    by_ex = {dex: g for dex, g in d.groupby("d_ex")}
    rows = []
    for _, r in d.iterrows():
        coop = by_ex.get(pd.Timestamp(r["d_ex"]))
        if coop is None:
            rows.append({"secid": r["secid"], "day": r["day"],
                         "c3_n_ex": 1.0, "c3_sum_dyield_excl": np.nan,
                         "c3_mean_gap_excl": np.nan, "c3_peers_ret5": np.nan,
                         "c3_peers_ret21": np.nan})
            continue
        coop = coop[coop["declared_date"] <= r["day"]]
        n_ex = len(coop)
        excl = coop[coop["secid"] != r["secid"]]
        rows.append({"secid": r["secid"], "day": pd.Timestamp(r["day"]),
                     "c3_n_ex": float(n_ex),
                     "c3_sum_dyield_excl": float(excl["dyield"].astype(float).sum()) if len(excl) else np.nan,
                     "c3_mean_gap_excl": float(excl["gap"].astype(float).mean()) if len(excl) else np.nan,
                     "c3_peers_ret5": float(excl["ret_5"].astype(float).mean()) if len(excl) else np.nan,
                     "c3_peers_ret21": float(excl["ret_21"].astype(float).mean()) if len(excl) else np.nan})
    return pd.DataFrame(rows)


def c4_feats(events: pd.DataFrame, osurf: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Опционы как состояние рынка: IV/skew RTS (RI) + Si (SR) из O_* поверхности,
    as-of последняя строка (day < d_ex), медиана по контрактам дня. Возвращает
    (feats по (secid, day), n_events_covered)."""
    o = osurf.copy()
    o["day"] = pd.to_datetime(o["day"])
    o["asset"] = o["contract_id"].astype(str).str[:2]
    per_asset = {}
    for asset in C4_ASSETS:
        sub = o[(o["asset"] == asset) & o[C4_FEATS].notna().all(axis=1)]
        if len(sub):
            g = sub.groupby("day")[C4_FEATS].median()
            g = g.sort_index()
            per_asset[asset] = (g.index.to_numpy(), g.to_numpy(float))
    ev = events[["secid", "day", "d_ex"]].copy()
    ev["day"] = pd.to_datetime(ev["day"])
    rows = []
    for _, r in ev.iterrows():
        dex = np.datetime64(pd.Timestamp(r["d_ex"]))
        row = {"secid": r["secid"], "day": r["day"]}
        for asset, (days, arr) in per_asset.items():
            j = int(np.searchsorted(days, dex, side="left")) - 1
            if j >= 0:
                for k, f in enumerate(C4_FEATS):
                    row.setdefault(f"c4_{asset}_{f[2:]}", float(arr[j, k]))
            else:
                for f in C4_FEATS:
                    row.setdefault(f"c4_{asset}_{f[2:]}", np.nan)
        rows.append(row)
    out = pd.DataFrame(rows)
    if f"c4_RI_atm_iv" in out.columns:
        out["c4_ri_sr_atm_diff"] = out["c4_RI_atm_iv"] - out.get("c4_SR_atm_iv",
                                                                 pd.Series(np.nan, index=out.index))
    n_cov = int(out.get("c4_RI_atm_iv", pd.Series(np.nan, index=out.index)).notna().sum())
    return out, n_cov


def join_prev_day(sources: pd.DataFrame, targets: pd.DataFrame,
                  key: tuple[str, str], value_cols: list[str]) -> tuple[pd.DataFrame, int]:
    """PIT as-of join: для каждой строки targets взять последнюю строку sources
    с тем же key[0] и day < day targets (строго прошлое). Чистая функция —
    детерминированна, тестируется in-memory. Возвращает (фрейм по (k0, day)
    с value_cols, n_covered)."""
    src = sources.copy()
    src["day"] = pd.to_datetime(src["day"])
    tgt = targets.copy()
    tgt["day"] = pd.to_datetime(tgt["day"])
    k0 = key[0]
    rows = []
    n_covered = 0
    for s, g in tgt.groupby(k0, sort=True):
        sub = src[src[k0] == s]
        arr = sub[value_cols].to_numpy(float)
        sdays = sub["day"].to_numpy()
        for _, r in g.iterrows():
            d = np.datetime64(pd.Timestamp(r["day"]))
            j = int(np.searchsorted(sdays, d, side="left")) - 1
            row = {k0: s, "day": r["day"]}
            if j >= 0:
                n_covered += 1
                for k, name in enumerate(value_cols):
                    row[name] = float(arr[j, k])
            else:
                for name in value_cols:
                    row[name] = np.nan
            rows.append(row)
    return pd.DataFrame(rows), n_covered


def c5_feats(events: pd.DataFrame, m2: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """M2 auction imbalance предыдущего торгового дня (последний M2-day < дня события)."""
    agg = m2[["name", "day", "signed_share", "v_sig", "sigma20", "ret"]].copy()
    agg = agg.rename(columns={"name": "secid"})
    agg = agg.sort_values(["secid", "day"]).drop_duplicates(["secid", "day"], keep="last")
    ev = events[["secid", "day"]].copy()
    out, n_covered = join_prev_day(
        agg, ev, ("secid", "day"),
        ["signed_share", "v_sig", "sigma20", "ret"])
    out = out.rename(columns={"signed_share": "c5_signed_share", "v_sig": "c5_v_sig",
                              "sigma20": "c5_sigma20", "ret": "c5_ret"})
    return out, n_covered


def c8_feats(base: pd.DataFrame, imoex: pd.DataFrame, c5f: pd.DataFrame) -> pd.DataFrame:
    """Режим/календарь: dow ex-date, месяц (цикл.) + сила сезона, vol-режим
    (sigma_rc, vol_z, sigma20 M2-пред. день), IMOEX prior-day return."""
    d = base[["secid", "day", "d_ex", "sigma_rc", "vol_z"]].copy()
    d["day"] = pd.to_datetime(d["day"])
    d["d_ex"] = pd.to_datetime(d["d_ex"])
    d["c8_dow"] = d["d_ex"].dt.dayofweek.astype(float)
    mo = d["d_ex"].dt.month
    d["c8_month_sin"] = np.sin(2 * np.pi * mo / 12)
    d["c8_month_cos"] = np.cos(2 * np.pi * mo / 12)
    season = base.groupby(base["d_ex"].dt.month)["secid"].size()
    season = season / season.sum()
    d["c8_season"] = mo.map(season)
    d["c8_sigma_rc"] = d["sigma_rc"].astype(float)
    d["c8_vol_z"] = d["vol_z"].astype(float)
    im = imoex.copy()
    im["TRADEDATE"] = pd.to_datetime(im["TRADEDATE"])
    im = im.sort_values("TRADEDATE")
    ret1 = im["CLOSE"].astype(float).pct_change().to_numpy()
    imx_days = im["TRADEDATE"].to_numpy()
    prev = np.full(len(d), np.nan)
    for i, dex in enumerate(d["d_ex"].to_numpy()):
        j = int(np.searchsorted(imx_days, np.datetime64(dex), side="left")) - 1
        if j >= 0:
            prev[i] = ret1[j]
    d["c8_imoex_ret1"] = prev
    c5 = c5f.rename(columns={"c5_sigma20": "c8_m2_sigma20"})[["secid", "day", "c8_m2_sigma20"]]
    d = d.merge(c5, on=["secid", "day"], how="left")
    return d[["secid", "day"] + C8_FEATS]


def net_R_post_from_bars(base: pd.DataFrame, c1: pd.DataFrame,
                         c5close: pd.DataFrame) -> pd.Series:
    """Post-window target net_R_post = R_post11 − cost_R (таргет БЕЗ сегмента
    10:00–11:00): M1a — base P_11 (весь день события был в R); M1b — base P_11
    объявления, c[i+5]. Индекс == base.index."""
    d = base[["secid", "day", "family", "cost_R", "sigma"]].copy()
    d["day"] = pd.to_datetime(d["day"])
    d["_pos"] = np.arange(len(d))          # позиция в base (RangeIndex канона)
    d = d.reset_index(drop=True)
    d = d.merge(c1[["secid", "day", "c1_p11", "c1_close"]], on=["secid", "day"], how="left")
    d = d.merge(c5close, on=["secid", "day"], how="left")
    # защита от (secid,day)-дублей в base: один ряд на позицию, в исходном порядке
    d = (d.drop_duplicates("_pos", keep="first").sort_values("_pos")
         .reset_index(drop=True))
    p11 = d["c1_p11"].astype(float)
    cl = d["c1_close"].astype(float)
    cl5 = d["c1_close_p5"].astype(float)
    sig = d["sigma"].astype(float).replace(0, np.nan)
    isa = (d["family"] == M1A).to_numpy()
    p11n = p11.to_numpy()
    cln = cl.to_numpy()
    cl5n = cl5.to_numpy()
    sign = sig.to_numpy()
    r_post = np.where(isa,
                      np.where((p11n > 0) & np.isfinite(sign), -(cln / p11n - 1.0) / sign, np.nan),
                      np.where((p11n > 0) & np.isfinite(cl5n) & np.isfinite(sign),
                               (cl5n / p11n - 1.0) / sign, np.nan))
    net = r_post - d["cost_R"].astype(float).to_numpy()
    return pd.Series(net, index=base.index, dtype=float)


def c1_cost_report(base: pd.DataFrame, c1: pd.DataFrame,
                   post_net: pd.Series) -> dict:
    """C1-cost замер (пре-рег T-20261215-44: «C1 также cost_R входа 11:00»).

    Транзакционная часть — frozen per-event ``cost_R`` (2.1 бп/σ, не меняется).
    Дрейф-цена входа 11:00 — потери/выигрыш за счёт пропуска сегмента
    [10:00, 11:00): ``drift = R − R_post11 = R − (net_R_post + cost_R)``.
    Статистики по cover-событиям (есть первый час) + по семьям."""
    x = _merge_feats(base, c1[["secid", "day", "c1_vol1h"]])
    cov = np.isfinite(x["c1_vol1h"].astype(float).to_numpy())
    fam = base["family"].astype(str).to_numpy()
    r = base["R"].astype(float).to_numpy()
    cr = base["cost_R"].astype(float).to_numpy()
    npv = post_net.reindex(base.index).to_numpy() if len(post_net) == len(base) \
        else np.full(len(base), np.nan)
    drift = r - (npv + cr)
    rows: dict = {}
    for key, sel in (("overall", cov),
                     ("M1a", cov & (fam == "M1a")),
                     ("M1b", cov & (fam == "M1b"))):
        v = drift[sel]
        if not len(v):
            rows[key] = {"n": 0}
            continue
        rows[key] = {
            "n": int(len(v)),
            "drift_r_mean": round(float(np.nanmean(v)), 4),
            "drift_r_median": round(float(np.nanmedian(v)), 4),
            "drift_r_p90": round(float(np.nanpercentile(v, 90)), 4),
            "cost_R_mean_sigma": round(float(np.nanmean(cr[sel])), 4),
            "share_positive": round(float((v > 0).mean()), 3),
        }
    return {
        "unit": "R = доходность/σ (фьючерсный span), месяц = ex-date",
        "entry": "11:00 MSK (решение), таргет с 11:00 до закрытия (M1a) / c[i+5] (M1b)",
        "transactional": "frozen cost_R (2.1 бп/σ), не меняется",
        "drift_formula": "drift = R − R_post11 (пропущен сегмент 10:00–11:00)",
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# channel runner
# ---------------------------------------------------------------------------
def _merge_feats(base: pd.DataFrame, feat: pd.DataFrame,
                 keys: tuple[str, str] = ("secid", "day")) -> pd.DataFrame:
    """Left-merge base с кэшем фич, гарантируя 1 ряд на событие base.

    Кэши фич построены по (secid, day); в base бывают `(secid, day)`-дубли
    (несколько дивидендов одной бумаги в день). Дубли в кэше и base дали бы
    декартово расширение -> здесь кэш схлопывается до уникальных ключей, а
    обе строки base с тем же ключом получают одинаковые фичи дня (это события
    рынка, их нельзя выкидывать). Результат: ровно len(base) строк, порядок base
    сохранён (RangeIndex канона) — детерминизм и паритет n_oof по каналам.
    """
    right = feat.drop_duplicates(subset=list(keys), keep="last")
    return base.copy().merge(right, on=list(keys), how="left")


def run_channel(base: pd.DataFrame, ch: str, cache: dict, boot_b: int,
                place_b: int, fdr_b: int) -> dict:
    if ch == "C1":
        feats = C1_FEATS
        # c1_vol1h не фича, но маркер покрытия первого часа 10:00-11:00
        x = _merge_feats(base, cache["c1"][["secid", "day"] + C1_FEATS +
                                           ["c1_vol1h"]])
        cover = pd.Series(np.isfinite(x["c1_vol1h"].astype(float).to_numpy()), index=x.index)
    elif ch == "C2":
        feats = C2_FEATS
        x = _merge_feats(base, cache["c2"])
        cover = pd.Series(np.isfinite(x["c2_days_dec_ex"].astype(float).to_numpy()), index=x.index)
    elif ch == "C3":
        feats = C3_FEATS
        x = _merge_feats(base, cache["c3"])
        cover = pd.Series(np.ones(len(x), bool), index=x.index)
    elif ch == "C4":
        feats = C4_FEAT_COLS
        x = _merge_feats(base, cache["c4"])
        cover = pd.Series(np.isfinite(x["c4_RI_atm_iv"].astype(float).to_numpy()), index=x.index)
    elif ch == "C5":
        feats = C5_FEATS
        x = _merge_feats(base, cache["c5"])
        cover = pd.Series(np.isfinite(x["c5_signed_share"].astype(float).to_numpy()), index=x.index)
    elif ch == "C6":
        feats = SIG_FEATS
        x = _merge_feats(base, cache["sig"])
        cover = pd.Series(np.isfinite(x["sig_L1_1"].astype(float).to_numpy()), index=x.index)
    elif ch == "C7":
        feats = ["c7_dist", "c7_corr"]
        x = _merge_feats(base, cache["c7"][["secid", "day", "c7_dist", "c7_corr"]])
        cover = pd.Series(np.isfinite(x["c7_dist"].astype(float).to_numpy()), index=x.index)
    elif ch == "C8":
        feats = C8_FEATS
        x = _merge_feats(base, cache["c8"])
        cover = pd.Series(np.ones(len(x), bool), index=x.index)
    else:
        raise ValueError(ch)

    x = oof_channel_static(x, feats)
    got = x.dropna(subset=["pred_resid"]).copy()
    if len(got) == 0:
        return {"feats": feats, "n_oof": 0, "months_oof": 0,
                "coverage_limited": True, "gate": {"label": "no_oof", "fed": False}}

    score = (m.zfam(got, "dyield") + W * z_group(got["pred_resid"], got["family"],
                                                 got["month"])).to_numpy()
    sk = m.sk_stats(got, score, boot_b=boot_b, placebo_b=place_b)
    bk = m.bk_stats(got, score, boot_b=boot_b)
    pv = placebo_pvalue(got, score, np.random.RandomState(FDR_PLACEBO_SEED), fdr_b)
    n_covered_oof = int(cover.loc[got.index].sum())
    coverage_limited = bool((len(got) < MIN_COVERED) or (n_covered_oof < MIN_COVERED))

    rep = {
        "feats": feats,
        "n_oof": len(got),
        "months_oof": int(got["month"].nunique()),
        "n_secid_oof": int(got["secid"].nunique()),
        "n_covered_oof": int(n_covered_oof),
        "coverage_limited": coverage_limited,
        "sk": sk,
        "bk": bk,
        "p_value": {"emp_p": round(pv["p"], 5), "n_ge": pv["n_ge"], "b": fdr_b,
                    "q99_placebo": round(pv["q99"], 4), "pass_q99": pv["pass_q99"],
                    "formula": "p=(1+#{perm_SK>=real})/(B+1)"},
    }
    if ch in ("C1", "C6", "C7"):
        post = cache["post_net"].reindex(got.index)
        gotp = got.assign(net_R=post.to_numpy())
        gotp = gotp[np.isfinite(gotp["net_R"])].copy()
        if len(gotp) >= MIN_COVERED:
            pos = got.index.get_indexer(gotp.index)
            sk_post = m.sk_stats(gotp, np.asarray(score)[pos], boot_b=boot_b,
                                 placebo_b=place_b)
            rep["leak_check"] = {
                "n_oof_post": len(gotp), "sk_point": sk_post["point"],
                "ci95": sk_post["ci95"], "ci_lb_gt_0": sk_post["ci_lb_gt_0"],
                "pass": bool(sk_post["point"] >= SK_GATE and sk_post["ci_lb_gt_0"]),
                "target": "net_R_post11 (без сегмента 10:00–11:00)"}
    return rep


C4_FEAT_COLS: list[str] = []
SIG_FEATS: list[str] = []


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    global C4_FEAT_COLS, SIG_FEATS
    ap = argparse.ArgumentParser(description="E1 channel screen C1-C8 (T-20261215-44)")
    ap.add_argument("--smoke", action="store_true",
                    help="reduced B (plumbing only) -> .tmp/, not reports/")
    args = ap.parse_args(argv)
    smoke = args.smoke
    boot_b = 60 if smoke else BOOT_B
    place_b = 20 if smoke else PLACEBO_B
    fdr_b = 100 if smoke else FDR_PLACEBO_B

    base = m.load_events(DS2)
    base["day"] = pd.to_datetime(base["day"])
    base["d_ex"] = pd.to_datetime(base["d_ex"])
    base["declared_date"] = pd.to_datetime(base["declared_date"])
    base["day_oof"] = base["d_ex"]   # E0/S1 canonical OOF axis (d_ex)
    print(f"base: {len(base)} events, fam {base['family'].value_counts().to_dict()}, "
          f"months {base['month'].nunique()}, secids {base['secid'].nunique()}")

    cache: dict = {}
    print("c1/c6/c7 intraday cooking ...", flush=True)
    c1, sig, twin = intraday_feats(base)
    cache["c1"] = c1
    cache["sig"] = sig
    cache["c7"] = twin
    SIG_FEATS = [c for c in sig.columns if c.startswith("sig_")]

    print("c2 dividend history ...", flush=True)
    div = pd.read_parquet(DIV)
    cache["c2"] = c2_feats(base, div)
    print("c3 cross-section ...", flush=True)
    cache["c3"] = c3_feats(base)
    print("c4 options state ...", flush=True)
    osurf = pd.read_parquet(OSURF)
    c4f, _ = c4_feats(base, osurf)
    cache["c4"] = c4f
    C4_FEAT_COLS = [c for c in c4f.columns
                    if (c.startswith("c4_") and c != "c4_ri_sr_atm_diff") and c not in ("secid", "day")]
    print("c5 M2 prev day ...", flush=True)
    m2 = pd.read_parquet(M2P)
    c5f, _ = c5_feats(base, m2)
    cache["c5"] = c5f
    print("c8 regime ...", flush=True)
    imoex = pd.read_parquet(IMX)
    cache["c8"] = c8_feats(base, imoex, c5f)
    print("post-window target ...", flush=True)
    c5close = close_plus5()
    cache["post_net"] = net_R_post_from_bars(base, c1, c5close)
    print("c1 cost report ...", flush=True)
    cache["c1_cost"] = c1_cost_report(base, c1, cache["post_net"])

    channels = {}
    for ch in ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"]:
        print(f"  channel {ch} ...", flush=True)
        channels[ch] = run_channel(base, ch, cache, boot_b, place_b, fdr_b)

    # ---- BH FDR (по каналам с OOF) ----
    pvals = {ch: v["p_value"]["emp_p"] for ch, v in channels.items() if v["n_oof"] > 0}
    qvals = bh_fdr([pvals[c] for c in pvals]) if pvals else []
    for ch, q in zip(pvals, qvals):
        channels[ch]["fdr_q"] = round(float(q), 4)

    # ---- гейты ----
    fed: list[str] = []
    for ch, v in channels.items():
        if v["n_oof"] == 0:
            continue
        sk = v["sk"]
        basic = bool(sk["point"] >= SK_GATE and sk["ci_lb_gt_0"])
        fdr_ok = bool(v.get("fdr_q", 1.0) <= FDR_Q)
        plac_ok = bool(sk["placebo"]["pass_q99"])
        leak_ok = not v.get("leak_check") or bool(v["leak_check"]["pass"])
        fed_this = bool(basic and fdr_ok and plac_ok and leak_ok and not v["coverage_limited"])
        v["gate"] = {"label": "PASS" if fed_this else ("basic" if basic else "FAIL"),
                     "basic_pass": basic, "fdr_pass": fdr_ok, "placebo_pass": plac_ok,
                     "leak_pass": leak_ok, "fed": fed_this}
        if fed_this:
            fed.append(ch)
    passed_any = bool(fed)

    out = {
        "wave": "E1", "pre_reg": "T-20261215-44", "git_sha": git_sha(),
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "params": {
            "folds": FOLDS, "purge_days": PURGE_DAYS, "ridge_l2": RIDGE_L2,
            "w": W, "sk_gate": SK_GATE, "bk_gate": BK_GATE, "fdr_q": FDR_Q,
            "min_covered": MIN_COVERED, "boot_b": boot_b, "boot_seed": BOOT_SEED,
            "placebo_b": place_b, "placebo_seed": PLACEBO_SEED,
            "fdr_pvalue_b": fdr_b, "fdr_pvalue_seed": FDR_PLACEBO_SEED,
            "twin_win": TWIN_WIN, "sig_decision_utc": SIG_DECISION_UTC,
            "intra_day0": str(INTRA_DAY0.date()),
            "month_semantics": "d_ex.to_period('M')",
            "cost": "event cost_R (futures 2.1 bp) / post-leak target (net_R_post11)",
            "c1_cost_component": "frozen cost_R + drift R−R_post11 (вход 11:00)",
            "smoke": smoke,
        },
        "dataset": {
            "n_train": int(len(base)),
            "n_test_in_file": 0,
            "events_family": base["family"].value_counts().to_dict(),
            "months_train": int(base["month"].nunique()),
            "secids": int(base["secid"].nunique()),
        },
        "channels": channels,
        "c1_cost": cache["c1_cost"],
        "wave_gate": {"passed_any_channel": passed_any, "fed": fed,
                      "fdr_q_table": {c: channels[c].get("fdr_q") for c in channels}},
    }
    _hashme = {k: v for k, v in out.items() if k != "generated_utc"}
    payload = json.dumps(_hashme, ensure_ascii=False, sort_keys=True,
                         default=str).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()

    out_dir = ROOT / ".tmp" if smoke else ROOT / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    oj = out_dir / ("ef-e1-20261216-smoke.json" if smoke else "ef-e1-20261216.json")
    om = out_dir / ("ef-e1-20261216-smoke.md" if smoke else "ef-e1-20261216.md")
    oj.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                  encoding="utf-8")
    om.write_text(render_md(out), encoding="utf-8")

    print("\n" + json.dumps({
        "channels": {c: ({"n_oof": v["n_oof"], "sk": v["sk"]["point"],
                          "ci_lb": v["sk"]["ci95"][0], "fdr_q": v.get("fdr_q"),
                          "gate": v["gate"]["label"], "leak": v.get("leak_check", {}).get("sk_point")}
                         if v["n_oof"] else {"n_oof": 0})
                     for c, v in channels.items()},
        "wave_gate": out["wave_gate"],
        "payload_sha256": out["payload_sha256"], "smoke": smoke,
    }, ensure_ascii=False, indent=2, default=str))
    print(f"\nwrote {oj}\nwrote {om}")
    return 0


def render_md(out: dict) -> str:
    L = ["# E1 — каналы C1–C8 (EVENT-FOUNDRY), pre-reg T-20261215-44\n"]
    L.append(f"- git `{out['git_sha']}`, payload `{out['payload_sha256']}`")
    p = out["params"]
    L.append(f"- метод: two-stage OOF ({p['folds']} expanding month-блоков, purge "
             f"{p['purge_days']}д), ridge λ={p['ridge_l2']}, скор = dy_z + {p['w']}·pz; "
             f"судья E0 `ef_metrics` (bootstrap B={p['boot_b']} seed {p['boot_seed']}, "
             f"placebo B={p['placebo_b']} seed {p['placebo_seed']}, FDR-p B={p['fdr_pvalue_b']} "
             f"seed {p['fdr_pvalue_seed']}); гейт SK≥{p['sk_gate']}∧CI LB>0 + BH FDR q≤{p['fdr_q']}")
    d = out["dataset"]
    L.append(f"- данные: sf_ds2 train-only {d['n_train']} (M1a {d['events_family'].get('M1a')}/"
             f"M1b {d['events_family'].get('M1b')}), месяцев {d['months_train']}, secid {d['secids']}; "
             f"test-строк в файле {d['n_test_in_file']} (не читаются)")
    L.append("\n## Таблица каналов\n")
    L.append("| канал | фичи | n_oof | SK point | CI95 | CI LB>0 | placebo≥q99 | p (FDR) | FDR q | BK Δ (CI) | coverage | гейт | leak |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for ch, v in out["channels"].items():
        if v["n_oof"] == 0:
            L.append(f"| {ch} | — | 0 | — | — | — | — | — | — | — | no_oof | FAIL | — |")
            continue
        g = v["gate"]
        sk = v["sk"]
        bk = v["bk"]
        cov = "ok" if not v["coverage_limited"] else f"limited({v['n_covered_oof']})"
        leak = ("—" if "leak_check" not in v else
                f"{v['leak_check']['sk_point']:.3f}")
        verdt = "PASS" if g["fed"] else ("basic" if g["label"] == "basic" else "FAIL")
        L.append(f"| {ch} | {','.join(v['feats'][:5])}{'…' if len(v['feats'])>5 else ''} | "
                 f"{v['n_oof']} | {sk['point']:.3f} | {sk['ci95'][0]:.3f}..{sk['ci95'][1]:.3f} | "
                 f"{'да' if sk['ci_lb_gt_0'] else 'нет'} | {'да' if sk['placebo']['pass_q99'] else 'нет'} | "
                 f"{v['p_value']['emp_p']:.4f} | {v.get('fdr_q','—')} | {bk['delta']} ({bk['ci95'][0]}..{bk['ci95'][1]}) | "
                 f"{cov} | {verdt} | {leak} |")
    wg = out["wave_gate"]
    L.append(f"\n**Гейт волны:** ≥1 канал fed → "
             f"{'**PASS**' if wg['passed_any_channel'] else 'FAIL'} — fed: {wg['fed'] or '—'}")
    L.append("\n## Детали\n")
    for ch, v in out["channels"].items():
        if v["n_oof"] == 0:
            L.append(f"### {ch} — no OOF\n")
            continue
        g = v["gate"]
        sk = v["sk"]
        bk = v["bk"]
        L.append(f"### {ch} (n_oof {v['n_oof']}, месяцев {v['months_oof']}, "
                 f"secid {v['n_secid_oof']}, покрыто {v['n_covered_oof']})")
        L.append(f"- фичи: `{','.join(v['feats'])}`; coverage_limited={v['coverage_limited']}")
        L.append(f"- SK point **{sk['point']:.4f}** CI95 {sk['ci95']} LB>0 "
                 f"{sk['ci_lb_gt_0']}; placebo real {sk['placebo']['real']:.4f} ≥ q99 "
                 f"{sk['placebo']['q99']:.4f} ({sk['placebo']['pass_q99']}); "
                 f"клеток {sk['n_cells']}/мес {sk['n_months']}")
        L.append(f"- p-value placebo (формула p=(1+#{{perm_SK>=real}})/(B+1)): "
                 f"{v['p_value']['emp_p']} (n_ge {v['p_value']['n_ge']}, B {v['p_value']['b']}, "
                 f"q99 {v['p_value']['q99_placebo']}); BH FDR q = {v.get('fdr_q','—')}")
        L.append(f"- BK: Δ **{bk['delta']}** CI95 {bk['ci95']} LB>0 {bk['ci_lb_gt_0']}; "
                 f"blind {bk['blind_mean']} → model {bk['model_mean']} (p5 {bk['model_p5']}), мес {bk['n_months']}")
        if "leak_check" in v:
            lk = v["leak_check"]
            L.append(f"- **leak-check** ({lk['target']}, n {lk['n_oof_post']}): SK {lk['sk_point']:.4f} "
                     f"CI {lk['ci95']} LB>0 {lk['ci_lb_gt_0']} — «переживает» исключение окна 10:00–11:00 "
                     f"{'да' if lk['pass'] else 'нет'}")
        L.append(f"- гейт: {g['label']} (basic {g['basic_pass']}, FDR {g['fdr_pass']}, "
                 f"placebo {g['placebo_pass']}, leak {g['leak_pass']}, fed {g['fed']})\n")
    L.append("\n## C1-cost: цена входа 11:00 (пре-рег T-20261215-44)\n")
    cc = out.get("c1_cost")
    if cc:
        L.append(f"- единицы: {cc['unit']}")
        L.append(f"- вход: {cc['entry']}")
        L.append(f"- транзакция: {cc['transactional']}")
        L.append(f"- дрейф: {cc['drift_formula']}")
        L.append("| scope | n | drift mean (R) | drift median | drift p90 | cost_R (σ) | share>0 |")
        L.append("|---|---|---|---|---|---|---|")
        for scope, rr in cc["rows"].items():
            if not rr.get("n"):
                L.append(f"| {scope} | 0 | — | — | — | — | — |")
                continue
            L.append(f"| {scope} | {rr['n']} | {rr['drift_r_mean']} | "
                     f"{rr['drift_r_median']} | {rr['drift_r_p90']} | "
                     f"{rr['cost_R_mean_sigma']} | {rr['share_positive']} |")
    L.append("\n## Итог\n")
    verdict = ('PASS — fed-каналы: ' + ', '.join(wg['fed'])
               if wg['passed_any_channel']
               else 'FAIL — каналы не дают навыка (SK) по канон-судье')
    L.append(f"Волна E1: {verdict}. "
             f"`test` не читался/не сжигался; sf_ds2 frozen; интрадей-каналы 2019+ "
             f"(coverage-limited при < {out['params']['min_covered']} OOF); "
             f"z-нормализация фич — внутри (family, month) (как S1/E0).")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
