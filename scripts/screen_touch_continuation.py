"""Probe 2 (read-only, research): touch-triggered entry screen on the daily lake.

For every front (secid, day) row and side: the market moves 1.0 ATR in `side`
direction (a touch).  We ENTER at that touch and race, measured FROM the touch
day a with a roll-free window [a, a+HOLD]:

  * continuation: TP at offset +k ATR, SL at offset 0 (the original entry).
        risk 1.0 ATR, reward (k-1) ATR, martingale null p0 = 1/k.
  * fade: position OPPOSITE the move, TP at offset 0, SL at +2 ATR.
        risk 1.0 ATR, reward 1.0 ATR, null p0 = 0.5.

Conservative: the race starts at a+1 (touch bar resolution needs 1m -> next
wave); same-day TP/SL resolves to SL.  Screen only: no model, no test rows,
no store writes.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path


import numpy as np
import pandas as pd

from nn_robot.data.front_v2 import load_daily_lake
from nn_robot.data.labels import atr_wilder
from nn_robot.data.labels_v2 import (
    LabelsV2Config, _build_front_index, _is_front_day,
    _normalize_daily, _span_reason,
)

FRONT = Path("data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet")
DAILY = [Path("data/raw/moex_iss/daily/RUN-20261128-211210-3fe426b"),
         Path("data/raw/moex_iss_v2/RUN-20261130-214437-b199927/daily")]
POOL = Path("data/processed/touch_grid/v1/RUN-20261205-touchgrid1/pool.parquet")
TRAIN_END = pd.Timestamp("2024-07-26")
VAL_END = pd.Timestamp("2025-09-26")
HOLD = 30
HMAX = 60
K_TP = (1.65, 2.0, 2.5, 3.0, 3.5, 4.0)
V3 = Path("data/raw/moex_iss_v3/RUN-20261202-114407-209a008/daily")


def vol_series(files: dict[str, Path], sec: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Per-bar (VOLUME z-score vs 20d median, turnover VOLUME/OI) from v3."""
    fp = files.get(sec)
    if fp is None:
        return None
    x = pd.read_parquet(fp)
    x["TRADEDATE"] = pd.to_datetime(x["TRADEDATE"], errors="coerce").dt.normalize()
    x = x.dropna(subset=["TRADEDATE"]).sort_values("TRADEDATE")
    x = x.drop_duplicates("TRADEDATE", keep="first")
    v = pd.to_numeric(x["VOLUME"], errors="coerce")
    oi = pd.to_numeric(x.get("OPENPOSITION"), errors="coerce")
    vz = (v / v.rolling(20, min_periods=10).median()).to_numpy(float)
    turn = (v / oi.where(oi > 0)).to_numpy(float)
    return vz, turn



def seg_of(d: pd.Timestamp) -> str:
    if d <= TRAIN_END:
        return "train"
    if d <= VAL_END:
        return "val"
    return "test"


def main() -> int:
    cfg = LabelsV2Config.from_yaml("configs/labels_v2.yaml")
    front = pd.read_parquet(FRONT)
    front["day"] = pd.to_datetime(front["day"]).dt.normalize()
    front = front.dropna(subset=["secid"]).drop_duplicates(["secid", "day"])
    lake = load_daily_lake(DAILY)
    slip = float(cfg.entry_slippage_bps) / 1e4
    pool = pd.read_parquet(POOL)[["contract_id", "day", "side", "cR_1.00",
                                  "cOk_1.00"]]
    pool["day"] = pd.to_datetime(pool["day"]).dt.normalize()
    cost = pool.set_index(["contract_id", "day", "side"])
    vfiles = {Path(p).stem: p for p in glob.glob(str(V3 / "*.parquet"))}


    recs: list[dict] = []
    for cid, g in front.groupby("secid", sort=True):
        if cid not in lake:
            continue
        bars = _normalize_daily(lake[cid]).reset_index(drop=True)
        if len(bars) < 3:
            continue
        dayv = bars["TRADEDATE"].astype("datetime64[ns]").to_numpy()
        o = bars["OPEN"].to_numpy(float)
        hi = bars["HIGH"].to_numpy(float)
        lo = bars["LOW"].to_numpy(float)
        atr = atr_wilder(bars, cfg.atr_period)
        amap = dict(zip(atr.index.to_numpy("datetime64[ns]"),
                        atr["atr_pct"].to_numpy(float)))
        fam = front[front["asset"] == g["asset"].iloc[0]]
        fidx = _build_front_index(fam, cid, cfg.roll_days_before_expiry)
        pos_of = {pd.Timestamp(t).normalize(): i for i, t in enumerate(dayv)}
        vs = vol_series(vfiles, cid)

        for row in g.itertuples():
            d = pd.Timestamp(row.day).normalize()
            p = pos_of.get(d)
            if p is None or p < 1 or p + 1 >= len(bars):
                continue
            if not _is_front_day(fidx, d):
                continue
            a0 = amap.get(dayv[p - 1])
            if a0 is None or not np.isfinite(a0):
                continue
            e = min(HMAX, len(bars) - p - 1)          # bars available ahead
            hw = hi[p + 1:p + 1 + e]
            lw = lo[p + 1:p + 1 + e]
            for side in (1, -1):
                rec = _row(cid, row.asset, d, side, o[p + 1], a0, hw, lw, e,
                           fidx, dayv, p, slip)
                if rec is not None:
                    if vs is not None:
                        j = p + rec["a"] - 1        # touch day minus one (PIT)
                        if 0 <= j < len(vs[0]):
                            rec["vz_prev"] = float(vs[0][j])
                            rec["turn_prev"] = float(vs[1][j])
                    recs.append(rec)

    df = pd.DataFrame(recs)
    df.to_parquet(".tmp/probe_ttm2_rows.parquet", index=False)
    print(f"rows: {len(df)}  contracts: {df.contract_id.nunique()}  "
          f"days: {df.day.nunique()}")
    print("segment:", df.segment.value_counts().to_dict())
    months = max(df.day.nunique() / 21.0, 1.0)
    print(f"touch supply: {len(df)/months:.1f}/mo")
    return report(df, months)


def _row(cid, asset, d, side, o1, a0, hw, lw, e, fidx, dayv, p, slip):
    entry = o1 * (1.0 + side * slip)
    up = hw if side == 1 else -lw              # trade-direction move
    dn = lw if side == 1 else -hw              # adverse move (price)
    lvl1 = entry * (1.0 + side * 1.0 * a0)
    ja = first_after(up >= lvl1, 0)
    if ja > HOLD or ja >= e:
        return None
    da = pd.Timestamp(dayv[p + 1 + ja]).normalize()
    if _span_reason(fidx, None, d, da) is not None:
        return None
    endi = p + 1 + min(ja + HOLD, e - 1)
    if _span_reason(fidx, None, da,
                    pd.Timestamp(dayv[endi]).normalize()) is not None:
        return None
    rec = {"contract_id": cid, "day": d, "side": int(side), "asset": asset,
           "segment": seg_of(d), "a": int(ja) + 1, "year": int(d.year)}
    js = first_after(dn <= entry, ja + 1)       # back to entry
    for k in K_TP:
        lvlk = entry * (1.0 + side * k * a0)
        jk = first_after(up >= lvlk, ja + 1)
        rec[f"c{k}"] = int(jk <= ja + HOLD and jk < js and jk < e)
        rec[f"c{k}_to"] = int(not rec[f"c{k}"] and js > ja + HOLD)
    j2 = first_after(up >= entry * (1.0 + side * 2.0 * a0), ja + 1)
    rec["f_win"] = int(js <= ja + HOLD and js < j2)
    return rec


def first_after(mask: np.ndarray, start: int) -> int:
    """first j >= start with mask[j] True within the window, else 10**6."""
    if start >= len(mask):
        return 10**6
    sub = np.flatnonzero(mask[start:])
    return int(start + sub[0]) if len(sub) else 10**6


def report(df: pd.DataFrame, months: float) -> int:
    out: dict = {}
    for k in K_TP:
        p0 = 1.0 / k
        for s in ("train", "val"):
            m = df.segment == s
            pv = float(df.loc[m, f"c{k}"].mean())
            n = int(m.sum())
            print(f"cont k={k:4.2f} b={k-1:4.2f} p0={p0:.4f} {s:5s} n={n:5d} "
                  f"p={pv:.4f} lift={pv/p0:.3f} "
                  f"to={df.loc[m, f'c{k}_to'].mean():.3f}")
            out[f"cont{k}_{s}"] = dict(n=n, p=pv, lift=pv / p0, p0=p0)
    for s in ("train", "val"):
        m = df.segment == s
        share = float(df.loc[m, "f_win"].mean())
        print(f"fade p0=0.5 {s:5s} n={int(m.sum()):5d} p={share:.4f} "
              f"lift={share/0.5:.3f}")
        out[f"fade_{s}"] = dict(n=int(m.sum()), p=share)
    print("\nby year (k=2.5, p0=0.4):")
    for yr, gg in df.groupby("year"):
        if len(gg) >= 60:
            print(f"  {yr}: n={len(gg):5d} p={gg['c2.5'].mean():.4f} "
                  f"lift={gg['c2.5'].mean()/0.4:.3f}")
    print("\nby asset (val, k=2.5, n>=25):")

    for a, gg in df[df.segment == "val"].groupby("asset"):
        if len(gg) >= 25:
            print(f"  {a:4s} n={len(gg):4d} p={gg['c2.5'].mean():.4f} "
                  f"lift={gg['c2.5'].mean()/0.4:.3f}")
    for feat in ("vz_prev", "turn_prev"):
        if feat not in df.columns:
            continue
        for k in (2.5, 3.0):
            x = df[feat]
            tr = (df.segment == "train") & x.notna()
            if int(tr.sum()) < 300:
                continue
            edges = np.nanquantile(x[tr], [1.0 / 3.0, 2.0 / 3.0])
            q = np.digitize(x.fillna(np.inf).to_numpy(), edges)
            q = np.where(x.notna(), q, -1)
            print(f"\n--- {feat} terciles x k={k} (p0={1.0/k:.4f}) "
                  f"train edges {np.round(edges, 3).tolist()} ---")
            for j in range(3):
                for seg in ("train", "val"):
                    mm = (df.segment == seg).to_numpy() & (q == j)
                    if int(mm.sum()) < 50:
                        continue
                    pp = float(df.loc[mm, f"c{k}"].mean())
                    print(f"  q{j} {seg:5s} n={int(mm.sum()):5d} p={pp:.4f} "
                          f"lift={pp*k:.3f}")
    print("\nempty-window rows:", int((df["e"] <= 0).sum()) if "e" in df else "-")

    out["_meta"] = dict(rows=int(len(df)), days=int(df.day.nunique()),
                        supply_per_mo=float(len(df) / months))
    Path("reports/probe-ttm2-screen.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print("wrote reports/probe-ttm2-screen.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
