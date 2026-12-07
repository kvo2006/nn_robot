"""Screen (read-only, research): do VOLUME / OI-FLOW features condition the
first-passage event (T') and the side (U') beyond the fair/martingale null?

Population: touch-grid pool, adm_30 rows, both sides.  Outcomes from the pool:
    T  = min(tp_1.00, sl_1.00) <= 30      (a 1-ATR barrier is hit)
    U  = y_control                         (TP 1.65 before SL 1.00, in T)
Features from the frozen v3 daily lake, strictly <= D-1 (PIT): relative volume,
OI change, turnover, average trade size, WAPRICE deviation, OI x price quadrant.
Quintile cut points fitted on TRAIN rows only, applied to val.  No test rows;
only a report json is written.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

V3 = Path("data/raw/moex_iss_v3/RUN-20261202-114407-209a008/daily")
CANDLES = Path("data/raw/moex_iss_v2/RUN-20261130-214437-b199927/candles")
POOL = Path("data/processed/touch_grid/v1/RUN-20261205-touchgrid1/pool.parquet")
OUT = Path("reports/probe-volume-flow-screen.json")
W20, W60 = 20, 60
FEATS = ["rvol20", "doi", "turnover", "ats_rel", "vwap_dev"]
M1_FEATS = ["cdelta", "vol_to_close", "vz20"]
PIT_UTC_MIN = 16 * 60 + 5          # decision 16:05 UTC (main session closed)
LAST_HOUR_MIN = 15 * 60 + 5        # 15:05 UTC (last hour of the main session)


def m1_features(sec: str) -> pd.DataFrame | None:
    """Per decision day: signed-volume imbalance up to 16:05 UTC (PIT) and
    volume concentration in the last main-session hour."""
    fp = CANDLES / sec / "1m.parquet"
    if not fp.exists():
        return None
    d = pd.read_parquet(fp, columns=["begin", "open", "close", "volume"])
    if not len(d):
        return None
    t = pd.to_datetime(d["begin"], utc=True)
    mins = t.dt.hour.to_numpy() * 60 + t.dt.minute.to_numpy()
    day = t.dt.tz_convert("Europe/Moscow").dt.normalize().dt.tz_localize(None)
    o = d["open"].to_numpy(float)
    c = d["close"].to_numpy(float)
    v = d["volume"].to_numpy(float)
    sgn = np.sign(np.where(np.isfinite(c - o), c - o, 0.0))
    keep = mins < PIT_UTC_MIN
    df = pd.DataFrame({"day": day[keep], "sv": (sgn * v)[keep], "v": v[keep],
                       "late": (mins >= LAST_HOUR_MIN)[keep]})
    g = df.groupby("day")
    out = pd.DataFrame({
        "cdelta": g["sv"].sum() / g["v"].sum().replace(0, np.nan),
        "vol_to_close": g["v"].sum(),
        "late_share": g.apply(lambda x: x.loc[x["late"], "v"].sum()
                              / max(x["v"].sum(), 1.0), include_groups=False),
    })
    out["vz20"] = out["vol_to_close"] / out["vol_to_close"].rolling(
        W20, min_periods=10).median()
    out = out.reset_index()
    out["contract_id"] = sec
    return out[["contract_id", "day", "cdelta", "late_share", "vz20"]]



def norm_daily(d: pd.DataFrame) -> pd.DataFrame:
    if not len(d):
        return d
    x = d.copy()
    x["TRADEDATE"] = pd.to_datetime(x["TRADEDATE"], errors="coerce").dt.normalize()
    x = x.dropna(subset=["TRADEDATE"]).sort_values("TRADEDATE")
    x = x.drop_duplicates("TRADEDATE", keep="first")
    for c in ["OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "OPENPOSITION",
              "SETTLEPRICE", "WAPRICE", "NUMTRADES"]:
        if c in x:
            x[c] = pd.to_numeric(x[c], errors="coerce")
    x = x[~x[["OPEN", "HIGH", "LOW", "CLOSE"]].isna().all(axis=1)]
    close = x["CLOSE"].where(x["CLOSE"] > 0)
    open_ = x["OPEN"].where(x["OPEN"] > 0)
    if "SETTLEPRICE" in x:
        close = close.fillna(x["SETTLEPRICE"].where(x["SETTLEPRICE"] > 0))
        open_ = open_.fillna(x["SETTLEPRICE"].where(x["SETTLEPRICE"] > 0))
    x["CLOSE"], x["OPEN"] = close, open_
    return x


def features_for(x: pd.DataFrame) -> dict[str, np.ndarray]:
    v = x["VOLUME"].to_numpy(float)
    oi = x["OPENPOSITION"].to_numpy(float)
    cl = x["CLOSE"].to_numpy(float)
    wp = x["WAPRICE"].to_numpy(float) if "WAPRICE" in x else np.full(len(x), np.nan)
    nt = x["NUMTRADES"].to_numpy(float) if "NUMTRADES" in x else np.full(len(x), np.nan)
    ret = np.concatenate([[np.nan], cl[1:] / cl[:-1] - 1.0])
    s = pd.Series(v)
    rvol = (s / s.rolling(W20, min_periods=10).median()).to_numpy()
    doi = np.concatenate([[np.nan], oi[1:] / np.where(oi[:-1] > 0, oi[:-1], np.nan) - 1.0])
    turn = v / np.where(oi > 0, oi, np.nan)
    ats = v / np.where(nt > 0, nt, np.nan)
    ats_rel = (pd.Series(ats) / pd.Series(ats).rolling(W60, min_periods=20).median()).to_numpy()
    vwap_dev = wp / np.where(cl > 0, cl, np.nan) - 1.0
    return {"rvol20": rvol, "doi": doi, "turnover": turn, "ats_rel": ats_rel,
            "vwap_dev": vwap_dev, "ret1": ret}


def main() -> int:
    pool_raw = pd.read_parquet(POOL)
    pool_raw = pool_raw[pool_raw["adm_30"] == 1][
        ["contract_id", "day", "side", "asset", "segment", "tp_1.00", "tp_1.65",
         "sl_1.00", "y_control"]].copy()
    pool = pool_raw[["contract_id", "day", "side", "asset", "segment",
                     "y_control"]].copy()


    pool["day"] = pd.to_datetime(pool["day"]).dt.normalize()
    t165 = pool_raw["tp_1.65"].to_numpy(int)
    t1 = pool_raw["tp_1.00"].to_numpy(int)
    s1 = pool_raw["sl_1.00"].to_numpy(int)
    # canonical decomposition population: T = either control barrier touched
    pool["T"] = (np.minimum(t165, s1) <= 30).astype(int)
    pool["T5"] = (np.minimum(t165, s1) <= 5).astype(int)
    pool["T10"] = (np.minimum(t165, s1) <= 10).astype(int)
    pool["U"] = np.where(pool["T"] == 1, pool["y_control"].astype(int), np.nan)


    print(f"pool rows (adm_30, both sides): {len(pool)}  "
          f"segments {pool.segment.value_counts().to_dict()}")
    print(f"base T' = {pool['T'].mean():.4f}   base U' | T = {pool['U'].mean():.4f}")
    print(f"base T5 = {pool['T5'].mean():.4f}   base T10 = {pool['T10'].mean():.4f}")


    files = {Path(p).stem: p for p in glob.glob(str(V3 / "*.parquet"))}
    frames = []
    for sec in sorted(pool["contract_id"].unique()):
        fp = files.get(sec)
        if fp is None:
            continue
        x = norm_daily(pd.read_parquet(fp))
        if len(x) < W60 + 2:
            continue
        f = features_for(x)
        fr = pd.DataFrame({"contract_id": sec, "day": x["TRADEDATE"].to_numpy()})
        for c in FEATS + ["ret1"]:
            fr[c] = pd.Series(f[c]).shift(1).to_numpy()   # PIT: <= D-1
        frames.append(fr)
    feat = pd.concat(frames, ignore_index=True)
    m = pool.merge(feat, on=["contract_id", "day"], how="left")
    m1 = []
    for sec in sorted(pool["contract_id"].unique()):
        f1 = m1_features(sec)
        if f1 is not None:
            m1.append(f1)
    if m1:
        m = m.merge(pd.concat(m1, ignore_index=True), on=["contract_id", "day"],
                    how="left")
    print(f"merged rows: {len(m)}   rvol20 coverage {m['rvol20'].notna().mean():.3f}"
          f"   cdelta coverage {m['cdelta'].notna().mean():.3f}")

    tr, va = m["segment"] == "train", m["segment"] == "val"
    out: dict = {"_meta": {"rows": int(len(m)), "base_T": float(pool["T"].mean()),
                           "base_U": float(pool["U"].mean())}}
    for c in FEATS + [x for x in M1_FEATS if x in m.columns]:

        x = m[c]
        edges = np.nanquantile(x[tr & x.notna()], [0.2, 0.4, 0.6, 0.8])
        q = np.digitize(x.fillna(np.inf).to_numpy(), edges)
        q = np.where(x.notna(), q, -1)
        print(f"\n--- {c}  train thresholds {np.round(edges, 5).tolist()} ---")
        rows = []
        for k in range(5):
            cell = q == k
            r = {}
            for seg, mask in (("train", tr & cell), ("val", va & cell)):
                if mask.sum() < 30:
                    continue
                T = float(m.loc[mask, "T"].mean())
                t5 = float(m.loc[mask, "T5"].mean())
                t10 = float(m.loc[mask, "T10"].mean())
                uu = m.loc[mask, "U"]
                U = float(uu.mean())
                nU = int(uu.notna().sum())
                se = float(np.sqrt(U * (1 - U) / max(nU, 1)))
                r[seg] = dict(n=int(mask.sum()), T=round(T, 4), T5=round(t5, 4),
                              T10=round(t10, 4), U=round(U, 4),
                              nU=nU, U_ci=[round(U - 1.96 * se, 4),
                                           round(U + 1.96 * se, 4)])
                print(f"  q{k} {seg:5s} n={int(mask.sum()):6d}  T5={t5:.4f} "
                      f"T10={t10:.4f}  T30={T:.4f}  U'={U:.4f} "
                      f"(nU={nU}, +-{1.96*se:.4f})")

            rows.append(r)
        out[c] = rows
    qd = m[m["ret1"].notna() & m["doi"].notna()].copy()
    qd["cell"] = (np.sign(qd["ret1"]).astype(int).astype(str) + "x"
                  + np.sign(qd["doi"]).astype(int).astype(str))
    print("\n--- OI x price quadrant (report) ---")
    for cell, g in qd.groupby("cell"):
        v = g[g.segment == "val"]
        if len(g) < 200 or len(v) < 50:
            continue
        print(f"  {cell:>6s} n={len(g):6d} T'={g['T'].mean():.4f} U'={g['U'].mean():.4f}"
              f" | val n={len(v)} T'={v['T'].mean():.4f} U'={v['U'].mean():.4f}")
        out.setdefault("quad", {})[cell] = dict(
            n=int(len(g)), T=float(g["T"].mean()), U=float(g["U"].mean()),
            val_n=int(len(v)), val_T=float(v["T"].mean()),
            val_U=float(v["U"].mean()))
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

