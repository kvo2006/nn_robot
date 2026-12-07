"""Probe 3 (read-only, research): session-clock screen on the 1m lake.

Hypotheses (all measured on FRONT contract-days only, 1m bars -> session
aggregates; UTC, MSK = UTC+3):
  S1  opening-hour momentum : sign(10:00-11:00) -> sign(rest of main session)
  S2  overnight gap continuation : sign(gap) -> sign(main session)
  S3  overnight gap reversal     : sign(gap) -> -sign(main session)
  S4  main -> evening continuation
  S5  evening -> next-morning gap continuation

Null for every sign rule is 0.5 (symmetric intraday returns).  Screen only:
no test rows, no stores, no model.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

FRONT = Path("data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet")
CANDLES = "data/raw/moex_iss_v2/RUN-20261130-214437-b199927/candles"
TRAIN_END = pd.Timestamp("2024-07-26")
VAL_END = pd.Timestamp("2025-09-26")
MAIN_OPEN, MAIN_CLOSE = (7, 15.85)      # UTC hours
EVE_OPEN, EVE_CLOSE = (16, 20.85)
H1_END = 8.0                            # 11:00 MSK = 08:00 UTC


def seg(d: pd.Timestamp) -> str:
    return "train" if d <= TRAIN_END else ("val" if d <= VAL_END else "test")


def main() -> int:
    front = pd.read_parquet(FRONT)
    front["day"] = pd.to_datetime(front["day"]).dt.normalize()
    front = front.dropna(subset=["secid"]).drop_duplicates(["secid", "day"])
    by_sec = {s: g["day"].to_numpy() for s, g in front.groupby("secid")}
    recs = []
    for sec in sorted(by_sec):
        fp = Path(CANDLES) / sec / "1m.parquet"
        if not fp.exists():
            continue
        d = pd.read_parquet(fp, columns=["begin", "open", "high", "low", "close"])
        if not len(d):
            continue
        t = pd.to_datetime(d["begin"], utc=True)
        mins = t.dt.hour.to_numpy() * 60 + t.dt.minute.to_numpy()
        day = t.dt.tz_convert("Europe/Moscow").dt.normalize().dt.tz_localize(None)
        h = mins / 60.0
        is_main = (h >= MAIN_OPEN) & (h < MAIN_CLOSE)
        is_eve = (h >= EVE_OPEN) & (h < EVE_CLOSE)
        is_h1 = is_main & (h < H1_END)
        keep = is_main | is_eve
        df = pd.DataFrame({"day": day[keep], "o": d["open"].to_numpy()[keep],
                           "h": d["high"].to_numpy()[keep],
                           "l": d["low"].to_numpy()[keep],
                           "c": d["close"].to_numpy()[keep],
                           "main": is_main[keep], "h1": is_h1[keep],
                           "eve": is_eve[keep], "t": mins[keep]})
        for dd, g in df.groupby("day", sort=True):
            if dd not in by_sec[sec]:
                continue
            m = g[g["main"]].sort_values("t")
            if len(m) < 120:
                continue
            o_main = float(m["o"].iloc[0])
            c_main = float(m["c"].iloc[-1])
            h1 = m[m["h1"]]
            if len(h1) < 20:
                continue
            c_h1 = float(h1["c"].iloc[-1])
            e = g[g["eve"]].sort_values("t")
            o_eve = float(e["o"].iloc[0]) if len(e) >= 60 else np.nan
            c_eve = float(e["c"].iloc[-1]) if len(e) >= 60 else np.nan
            recs.append(dict(secid=sec, day=dd, seg=seg(dd),
                             o_main=o_main, c_main=c_main, c_h1=c_h1,
                             o_eve=o_eve, c_eve=c_eve,
                             rng=float(m["h"].max() - m["l"].min())))
    df = pd.DataFrame(recs).sort_values(["secid", "day"]).reset_index(drop=True)
    g = df.groupby("secid", sort=False)
    df["prev_c"] = df["c_eve"].fillna(df["c_main"]).groupby(df["secid"]).shift(1)
    df["next_o"] = g["o_main"].shift(-1)
    df["r_h1"] = df["c_h1"] / df["o_main"] - 1.0
    df["r_rest"] = df["c_main"] / df["c_h1"] - 1.0
    df["r_main"] = df["c_main"] / df["o_main"] - 1.0
    df["r_eve"] = df["c_eve"] / df["o_eve"] - 1.0
    df["r_gap"] = df["o_main"] / df["prev_c"] - 1.0
    df["r_ngap"] = df["next_o"] / df["c_eve"] - 1.0
    df["sigma"] = df["rng"] / df["o_main"]       # daily range as vol proxy
    df.to_parquet(".tmp/probe_sessions.parquet", index=False)
    print(f"front contract-days with sessions: {len(df)}  "
          f"contracts {df.secid.nunique()}  days {df.day.nunique()}")
    print("segment:", df.seg.value_counts().to_dict())

    tests = {
        "S1 open-hour -> rest": ("r_h1", "r_rest", +1),
        "S2 gap -> main": ("r_gap", "r_main", +1),
        "S3 gap -> -main (reversal)": ("r_gap", "r_main", -1),
        "S4 main -> evening": ("r_main", "r_eve", +1),
        "S5 evening -> next gap": ("r_eve", "r_ngap", +1),
    }
    out = {}
    for name, (src, dst, sgn) in tests.items():
        sub = df.dropna(subset=[src, dst])
        hit = (np.sign(sub[src]) == sgn * np.sign(sub[dst])) & (sub[src] != 0)
        sub = sub[hit.notna()]
        hit = hit[hit.notna()].astype(bool)
        row = {}
        for s in ("train", "val"):
            m = (sub["seg"] == s).to_numpy()
            if m.sum() < 100:
                continue
            p = hit[m].mean()
            se = np.sqrt(p * (1 - p) / m.sum())
            row[s] = dict(n=int(m.sum()), p=round(float(p), 4),
                          ci=[round(p - 1.96 * se, 4), round(p + 1.96 * se, 4)],
                          lift=round(float(p) / 0.5, 4))
            print(f"{name:28s} {s:5s} n={m.sum():6d} p={p:.4f} "
                  f"+-{1.96*se:.4f} lift={p/0.5:.3f}")
        out[name] = row
    Path("reports/probe-sessions-screen.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print("wrote reports/probe-sessions-screen.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
