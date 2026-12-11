"""Pre-registered tests for F6 forced-flow passports M2/M3 (T-20261211-26).

Protocol contract (TRIALS T-20261211-26, pre-registered before any run):

- R units = daily sigma; sigma20 PIT (trailing ``window`` sessions,
  min ``min_periods``, shift 1 -> through D-1);
- primary z is day-clustered (t-stat of per-day mean-R series);
- CI = day-block bootstrap B=2000, seeded (deterministic);
- segmentation only on train/val (test = exclusion mask), ``segment_events``
  enforces ``n_test_events_in_aggregates=0``;
- gate: ``z >= 0.4`` AND ``|corr(Mx, M1)| <= 0.3``, fail-closed on None;
- M2 event = (name, day) with window minutes in [win_min, win_max], exactly
  one auction print (high == low at the 18:45 bar; see ``require_hl_equal``),
  next-day open; signal = tick-rule-signed volume;
  reversal ``pos = -sign(V_sig)``;
- M3 event = family front-switch day: basis old/new; ``pos = -sign(b)``;
  convergence = old close at expiry_last / old close at switch - 1.

These tests fix the *protocol arithmetic* (no tuning, no signal claims).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.ff_mechanisms import (
    FF6Config,
    M2Config,
    M3Config,
    FF6Shared,
    build_m2_events,
    build_m3_events,
    corr_with_m1,
    day_block_ci,
    day_cluster_z,
    day_segment_map,
    daily_mean_series,
    load_shares_day,
    naive_report,
    segment_events,
    sigma20_pit,
)


# ---------------------------------------------------------------------------
# shared operators
# ---------------------------------------------------------------------------
def test_sigma20_pit_shift1_convention():
    close = pd.Series([100.0, 101.0, 102.0, 104.0, 100.0])
    s = sigma20_pit(close, window=3, min_periods=2)
    # ret = [NaN, .01, .00990099, .01960784, -.03846154]; rolling(3, minp=2):
    #   idx2 -> std([.01,.00990099]) (NaN ret ignored), idx3 -> 3 valid, ...
    # shift(1) moves each rolling value one position to the right, so the
    # first 3 positions are NaN and idx3 carries the idx2 rolling value.
    assert np.isnan(s.iloc[0]) and np.isnan(s.iloc[1]) and np.isnan(s.iloc[2])
    got = s.iloc[3]
    exp = float(np.std([0.01, 0.009900990099], ddof=1))
    assert got == pytest.approx(exp, rel=1e-6)
    assert not np.isnan(s.iloc[4])               # shift of rolling@idx3 (3 valid)


def test_day_cluster_z_known_value():
    # two days, each 2 observations, day means -0.1/0.1 -> mean 0
    df = pd.DataFrame({
        "day": pd.to_datetime(["2023-01-09"] * 2 + ["2023-01-10"] * 2),
        "R": [-0.1, -0.1, 0.1, 0.1],
    })
    z = day_cluster_z(df, "R")
    assert z["n"] == 4 and z["n_days"] == 2
    assert z["z"] == pytest.approx(0.0, abs=1e-6)


def test_day_cluster_z_none_on_single_day():
    df = pd.DataFrame({"day": pd.to_datetime(["2023-01-09"] * 3), "R": [1.0, 2.0, 3.0]})
    z = day_cluster_z(df, "R")
    assert z["z"] is None and z["n"] == 3


def test_day_block_ci_deterministic():
    rng = np.random.default_rng(7)
    df = pd.DataFrame({
        "day": pd.to_datetime(["2023-01-01"] * 10 + ["2023-01-02"] * 10),
        "R": rng.normal(0.01, 0.1, 20),
    })
    a = day_block_ci(df, "R", seed=20261211, b=200)
    b = day_block_ci(df, "R", seed=20261211, b=200)
    assert a["lb"] == b["lb"] and a["ci95"] == b["ci95"] and a["mean"] == b["mean"]
    assert a["mean"] is not None
    assert a["ci95"][0] == a["lb"]
    assert a["lb"] <= a["ci95"][1]


def test_naive_report():
    df = pd.DataFrame({"R": [1.0, -1.0, 2.0, -2.0]})
    r = naive_report(df, "R")
    assert r["n"] == 4 and r["hit"] == 0.5 and r["mean"] == 0.0


def test_daily_mean_series_and_corr():
    df = pd.DataFrame({
        "day": pd.to_datetime(["2023-01-09", "2023-01-09", "2023-01-10"]),
        "R": [1.0, 3.0, 2.0],
    })
    s = daily_mean_series(df, "R")
    assert len(s) == 2
    assert float(s.set_index("day").loc[pd.Timestamp("2023-01-09"), "value"]) == 2.0
    # perfect correlation
    m1 = pd.DataFrame({"day": s["day"], "value": s["value"]})
    c = corr_with_m1(s, m1)
    assert c["n_common_days"] == 2 and c["corr"] is None  # <3 -> None
    m1b = pd.DataFrame({"day": [pd.Timestamp("2023-01-09"),
                                pd.Timestamp("2023-01-10"),
                                pd.Timestamp("2023-01-11")],
                        "value": [2.0, 2.0, 5.0]})
    s3 = pd.DataFrame({"day": m1b["day"], "value": [2.0, 2.0, 5.0]})
    c3 = corr_with_m1(s3, m1b)
    assert c3["n_common_days"] == 3 and c3["corr"] == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------------------
# segmentation
# ---------------------------------------------------------------------------
def test_segment_events_masks():
    seg_map = {
        pd.Timestamp("2023-01-09"): "train",
        pd.Timestamp("2023-01-10"): "val",
        pd.Timestamp("2023-01-11"): "test",
    }
    ev = pd.DataFrame({
        "name": ["A", "A", "A", "A"],
        "day": pd.to_datetime(["2023-01-09", "2023-01-10",
                               "2023-01-11", "2023-01-12"]),
        "R": [1.0, 2.0, 3.0, 4.0],
    })
    e, audit = segment_events(ev, seg_map)
    assert audit["n_events"] == 4
    assert audit["n_trainval"] == 2
    assert audit["n_test_read"] == 1
    assert audit["n_other"] == 1
    assert audit["n_test_events_in_aggregates"] == 0
    assert list(e["segment"]) == ["train", "val", "test", "other"]


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
def test_ff6_config_yaml_defaults(tmp_path):
    cfg = FF6Config()
    assert cfg.m2.print_m == 1125
    assert cfg.m2.open_m_primary == 599
    assert cfg.shared.z_gate == 0.4
    assert cfg.shared.corr_gate == 0.3
    assert cfg.shared.rng_seed == 20261211
    assert cfg.m2.require_hl_equal is True          # pre-reg: pure auction
    # from the committed yaml (project-root relative: tests run from root)
    cfg2 = FF6Config.from_yaml("configs/ff_mechanisms.yaml")
    assert cfg2.m2.win_min == 1115 and cfg2.m3.min_window_days == 2
    assert cfg2.m2.require_hl_equal is True
    assert cfg2.shared.panel.endswith("panel.parquet")


# ---------------------------------------------------------------------------
# M2
# ---------------------------------------------------------------------------
def _msk_day(date: str, minutes: list[int] | None = None,
             closes: list[float] | None = None, vols: list[float] | None = None,
             opens: list[float] | None = None,
             highs: list[float] | None = None,
             lows: list[float] | None = None) -> pd.DataFrame:
    """Build a single MSK-day bar frame at given minutes (auction-like:
    high == low == close by default; pass ``highs``/``lows`` to break it)."""
    minutes = minutes or []
    n = len(minutes)
    closes = closes or []
    if n == 0:
        return pd.DataFrame(columns=["begin", "open", "close", "volume"])
    c = np.asarray(closes, dtype=float) if len(closes) == n else np.full(n, np.nan)
    o = np.asarray(opens, dtype=float) if opens else c.copy()
    v = np.asarray(vols, dtype=float) if vols else np.full(n, 1.0)
    h = np.asarray(highs, dtype=float) if highs else c.copy()
    lo = np.asarray(lows, dtype=float) if lows else c.copy()
    tz = pd.Timestamp(date, tz="Europe/Moscow")
    begins = [tz + pd.Timedelta(minutes=int(m)) for m in minutes]
    return pd.DataFrame({
        "begin": [b.to_pydatetime() for b in begins],
        "open": o, "high": h, "low": lo, "close": c, "volume": v,
    })


def _to_utc(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["begin"] = pd.to_datetime(d["begin"], utc=True)
    return d


def test_load_shares_day_minute_mapping():
    # 15:45 UTC = 18:45 MSK
    df = pd.DataFrame({
        "begin": pd.to_datetime(["2023-01-09 15:45:00"], utc=True),
        "open": [100.0], "high": [101.0], "low": [99.0],
        "close": [101.0], "volume": [10.0],
    })
    d = load_shares_day(df)
    assert int(d["m"].iloc[0]) == 1125
    assert d["day"].iloc[0] == pd.Timestamp("2023-01-09 00:00:00")
    assert d["high"].iloc[0] == 101.0 and d["low"].iloc[0] == 99.0


def _m2_synthetic(tmp_path, auction_event: bool = True):
    """Two-name synthetic 1m lake with a hand-built event day."""
    root = tmp_path / "candles"
    # Name A: 5 full days; only D3 has a window; D3 print + D4 open.
    days = ["2023-01-09", "2023-01-10", "2023-01-11",
            "2023-01-12", "2023-01-13"]  # Mon..Fri
    print_close = {"2023-01-09": 100.0, "2023-01-10": 102.0,
                   "2023-01-11": 104.0, "2023-01-12": 100.0,
                   "2023-01-13": 100.0}
    frames = []
    for i, day in enumerate(days):
        # per-day: print bar at 1125 (close=print_close), open bar at 599
        event_day = day == "2023-01-12"
        if event_day and not auction_event:
            # non-auction print: high > low at the 18:45 bar
            pr = _msk_day(day, minutes=[1125], closes=[print_close[day]],
                          highs=[print_close[day] + 0.2],
                          lows=[print_close[day] - 0.2])
        else:
            pr = _msk_day(day, minutes=[1125], closes=[print_close[day]])
        op = _msk_day(day, minutes=[599], closes=[print_close[day]],
                      opens=[print_close[day]])
        win = pd.DataFrame()
        if event_day:
            # window 1115..1119 ascending + prior bar 1114=98.8, volume 100
            win = _msk_day(day,
                           minutes=[1114, 1115, 1116, 1117, 1118, 1119],
                           closes=[98.8, 99.0, 99.2, 99.4, 99.6, 99.8],
                           vols=[100.0] * 6)
            # next-day open at 599
        frames.append(pd.concat([op, win, pr], ignore_index=True))
    # modify D4 open bar to 101.0 (open of D+1 for event day D3)
    # easiest: rebuild op bar of 2023-01-13 with open 101.0 close 101.0
    d4 = _msk_day("2023-01-13", minutes=[599], closes=[101.0], opens=[101.0])
    d4p = _msk_day("2023-01-13", minutes=[1125], closes=[100.0])
    frames[4] = pd.concat([d4, d4p], ignore_index=True)
    all_df = pd.concat(frames, ignore_index=True)
    (root / "TSTA").mkdir(parents=True, exist_ok=True)
    _to_utc(all_df).to_parquet(root / "TSTA" / "1m.parquet", index=False)
    return root


def test_build_m2_events_synthetic(tmp_path):
    root = _m2_synthetic(tmp_path)
    shared = FF6Shared(sigma_window=3, sigma_min_periods=2, bootstrap_b=200)
    cfg = M2Config(shares_candles_root=str(root), min_day_bars=3,
                   win_min=1115, win_max=1124, print_m=1125,
                   open_m_primary=599, open_m_fallback=600,
                   min_window_bars=1)
    ev, stats = build_m2_events(cfg, shared)
    assert stats["n_files"] == 1
    # only the event day survives (5 window bars + print + next open)
    assert len(ev) == 1
    r = ev.iloc[0]
    assert str(r["name"]) == "TSTA"
    assert r["day"] == pd.Timestamp("2023-01-12")
    assert int(r["window_bars"]) == 5
    assert r["v_sig"] == pytest.approx(500.0, abs=1e-9)  # all 5 signs +1*100
    assert r["signed_share"] == pytest.approx(1.0, abs=1e-9)
    assert r["pos"] == -1.0                                # reversal
    assert r["ret"] == pytest.approx(101.0 / 100.0 - 1.0, abs=1e-9)
    # sigma20(D3): PIT through D2 (shift-1); builder's `_name_sigma20` uses the
    # date-indexed daily print-close series and looks up by event day.
    pidx = pd.to_datetime(["2023-01-09", "2023-01-10", "2023-01-11",
                           "2023-01-12", "2023-01-13"])
    prints = pd.Series([100.0, 102.0, 104.0, 100.0, 100.0], index=pidx)
    s = sigma20_pit(prints, window=3, min_periods=2)
    exp_sigma = float(s.loc[pd.Timestamp("2023-01-12")])  # PIT through 01-11
    assert r["sigma20"] == pytest.approx(exp_sigma, rel=1e-6)
    assert r["R"] == pytest.approx(r["pos"] * r["ret"] / exp_sigma, rel=1e-6)


def test_build_m2_events_excludes_non_auction_print(tmp_path):
    # A non-auction 18:45 bar (high > low) must NOT produce an M2 event.
    root = _m2_synthetic(tmp_path, auction_event=False)
    shared = FF6Shared(sigma_window=3, sigma_min_periods=2, bootstrap_b=200)
    cfg = M2Config(shares_candles_root=str(root), min_day_bars=3,
                   win_min=1115, win_max=1124, print_m=1125,
                   open_m_primary=599, open_m_fallback=600,
                   min_window_bars=1)
    ev, stats = build_m2_events(cfg, shared)
    assert len(ev) == 0


def test_build_m2_events_require_hl_equal_flag(tmp_path):
    # require_hl_equal=False restores the wider (pre-fix) definition: the
    # same lake now yields the single event day again.
    root = _m2_synthetic(tmp_path, auction_event=False)
    shared = FF6Shared(sigma_window=3, sigma_min_periods=2, bootstrap_b=200)
    cfg = M2Config(shares_candles_root=str(root), min_day_bars=3,
                   win_min=1115, win_max=1124, print_m=1125,
                   open_m_primary=599, open_m_fallback=600,
                   min_window_bars=1, require_hl_equal=False)
    ev, stats = build_m2_events(cfg, shared)
    assert len(ev) == 1
    assert ev.iloc[0]["day"] == pd.Timestamp("2023-01-12")


# ---------------------------------------------------------------------------
# M3
# ---------------------------------------------------------------------------
def _m3_synthetic(tmp_path):
    v3 = tmp_path / "daily"
    v3.mkdir(parents=True, exist_ok=True)

    def df_daily(days: list[str], closes: list[float]) -> pd.DataFrame:
        return pd.DataFrame({
            "TRADEDATE": days,
            "OPEN": list(map(str, closes)),
            "CLOSE": list(map(str, closes)),
        })

    # old front A present d0..d5; new front B present d3..d5
    a = df_daily(["2023-01-02", "2023-01-03", "2023-01-04",
                  "2023-01-05", "2023-01-06", "2023-01-09"],
                 [99.0, 100.0, 101.0, 105.0, 104.0, 103.0])
    b = df_daily(["2023-01-05", "2023-01-06", "2023-01-09"],
                 [100.0, 101.0, 102.0])
    a.to_parquet(v3 / "A.parquet", index=False)
    b.to_parquet(v3 / "B.parquet", index=False)

    fc = pd.DataFrame({
        "day": pd.to_datetime(["2023-01-02", "2023-01-03", "2023-01-04",
                               "2023-01-05"]),
        "asset": ["SIM"] * 4,
        "secid": ["A", "A", "A", "B"],
        "front_switch": [False, False, False, True],
        "days_to_expiry": [3.0, 3.0, 3.0, 5.0],
    })
    fc.to_parquet(tmp_path / "front_calendar.parquet", index=False)
    return tmp_path


def test_build_m3_events_synthetic(tmp_path):
    root = _m3_synthetic(tmp_path)
    shared = FF6Shared(sigma_window=2, sigma_min_periods=2)
    cfg = M3Config(front_calendar=str(root / "front_calendar.parquet"),
                   v3_daily_root=str(root / "daily"), min_window_days=2)
    ev, stats = build_m3_events(cfg, shared)
    assert stats["n_switch_events_total"] == 1
    assert len(ev) == 1
    r = ev.iloc[0]
    assert str(r["asset"]) == "SIM"
    assert r["day"] == pd.Timestamp("2023-01-05")
    assert str(r["old"]) == "A" and str(r["new"]) == "B"
    # basis A/B = 105/100 - 1 = 0.05
    assert r["b"] == pytest.approx(0.05, abs=1e-9)
    assert r["pos"] == -1.0                       # old rich -> converge down
    assert r["expiry_last"] == pd.Timestamp("2023-01-09")
    assert int(r["window_days"]) == 2             # 01-06, 01-09
    assert r["ret_conv"] == pytest.approx(103.0 / 105.0 - 1.0, abs=1e-9)
    # sigma20_old(D_s): builder computes sigma on the date-indexed close series
    # of the old contract and looks up by the switch day (shift-1 -> PIT
    # through 2023-01-04: std of 01-03 and 01-04 returns).
    ad = pd.Series([99.0, 100.0, 101.0, 105.0, 104.0, 103.0],
                   index=pd.to_datetime(["2023-01-02", "2023-01-03",
                                         "2023-01-04", "2023-01-05",
                                         "2023-01-06", "2023-01-09"]))
    s = sigma20_pit(ad, window=2, min_periods=2)
    exp_sigma = float(s.loc[pd.Timestamp("2023-01-05")])  # shift(1): rolling@01-04
    assert r["sigma20"] == pytest.approx(exp_sigma, rel=1e-6)
    assert r["R"] == pytest.approx(r["pos"] * r["ret_conv"] / exp_sigma,
                                   rel=1e-6)


# ---------------------------------------------------------------------------
# fail-closed gate arithmetic (no signal)
# ---------------------------------------------------------------------------
def test_mechanism_gate_fail_closed():
    from nn_robot.data.ff_mechanisms import mechanism_gate
    # None on either side -> FAIL (closed by number)
    g = mechanism_gate(None, 0.1, z_gate=0.4, corr_gate=0.3)
    assert g["pass"] is False and g["z_ge_gate"] is False
    g2 = mechanism_gate(0.5, None, z_gate=0.4, corr_gate=0.3)
    assert g2["pass"] is False and g2["corr_le_gate"] is False
    # both satisfied / both violated
    assert mechanism_gate(0.45, 0.2, z_gate=0.4, corr_gate=0.3)["pass"] is True
    assert mechanism_gate(0.3, 0.0, z_gate=0.4, corr_gate=0.3)["pass"] is False
    assert mechanism_gate(0.5, 0.5, z_gate=0.4, corr_gate=0.3)["pass"] is False
