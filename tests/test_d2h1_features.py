"""D2H1 features/targets tests — PLAN-20261220t pre-reg T-20261220-69 (H2).

Covers the frozen :mod:`nn_robot.data.hg_d2h1_features` contract:

* exact :data:`FEATURE_NAMES` (62: 34-base parity with df-d2, 5 cross-asset,
  8 1m-micro, 12 own-bar lags, 3 PIT dividends) and :data:`TARGET_NAMES` (12);
* frame shape / dtype / sorted MultiIndex(same as df-d2);
* **byte parity** of the 34 shared base columns with df-d2
  (``hg_d2_features.build_feature_frame``) on identical inputs;
* determinism (canon == RERUN at the unit level);
* 1m PIT per-hour cutoff (a bar in hour 11 never changes hour 10, incl. the
  new BVC/VPIN/auction columns);
* BVC/VPIN/opening-auction hand-computed values;
* lag group backward-only;
* cross-asset PIT (EW market ret / breadth / dispersion formulas,
  overnight-gap z is day-constant and backward-only);
* dividend PIT by ``declared_date`` (not visible before declaration);
* barrier outcomes {0=SL,1=TP,2=timeout} and ret_net formulas + a symmetric
  no-forward scan (targets of earlier slots are invariant to a change in a
  later bar).

Tier 1 poly-synthetic fixtures (always run); no 153u data needed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.hg_d0_stats import SECTOR_GROUPS, SECTOR_MAP_40
from nn_robot.data.hg_d2_features import (
    FEATURE_NAMES as D2_FEATURE_NAMES,
    build_feature_frame as d2_build_feature_frame,
)
from nn_robot.data.hg_d2h1_features import (
    FEATURE_NAMES,
    TARGET_NAMES,
    _KEEP_BASE,
    build_feature_frame,
    build_targets,
)
from nn_robot.signal.hg_hourly_judge import build_hourly_panels

MSK_H10_UTC = "07:00:00"          # MSK hour 10 == UTC 07:00 (MSK = UTC+3)
MSK_H11_UTC = "08:00:00"
ROW_COLS = ["secid", "day", "hour", "open", "high", "low", "close",
            "value", "volume", "h_bp"]


# ---------------------------------------------------------------------------
# synthetic fixtures (deterministic; module under test has no RNG)
# ---------------------------------------------------------------------------


def _syn_hourly(n_days: int = 26, secids=("SBER", "VTBR", "GAZP", "XYZ1"),
                hours=(10, 11), start="2023-02-01") -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=n_days)
    base = {"SBER": 100.0, "VTBR": 110.0, "GAZP": 120.0, "XYZ1": 50.0}
    rows = []
    for sid in secids:
        px = base.get(sid, 100.0)
        for dnum, d in enumerate(dates):
            for h in hours:
                px += 1.0
                close = px
                op = px - 0.5
                hi = px + 0.25
                lo = px - 0.75                 # range = 1.0 per bar
                vol = 1000 + dnum * 10 + h * 100
                value = close * vol + 5000.0
                rows.append((sid, d, h, op, hi, lo, close, value, vol, 2.26))
    return pd.DataFrame(rows, columns=ROW_COLS)


def _write_1m(root: Path, secid: str, bars: list[tuple]) -> None:
    """bars: (UTC begin, open, close, volume) or [] for an empty file."""
    if not bars:
        df = pd.DataFrame(columns=["begin", "open", "close", "volume"])
    else:
        df = pd.DataFrame(bars, columns=["begin", "open", "close", "volume"])
        df["begin"] = pd.to_datetime(df["begin"], utc=True)
    p = root / secid
    p.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p / "1m.parquet", index=False)


def _small_1m_fixture(root: Path):
    """SBER only gets real 1m bars; other names get empty files."""
    bars = [
        (f"2023-02-01 {MSK_H10_UTC}", 100.0, 101.0, 10),   # 10:00 auction bar
        ("2023-02-01 07:20:00", 101.0, 98.0, 20),          # hour 10 (UTC 07)
        ("2023-02-01 07:40:00", 98.0, 103.0, 30),
        (f"2023-02-01 {MSK_H11_UTC}", 103.0, 102.0, 5),    # hour 11 (UTC 08)
        ("2023-02-01 08:30:00", 102.0, 105.0, 5),
        ("2023-02-01 08:50:00", 105.0, 104.0, 5),
    ]
    _write_1m(root, "SBER", bars)
    for sid in ("VTBR", "GAZP", "XYZ1"):
        _write_1m(root, sid, [])


def _build(root: Path, hourly: pd.DataFrame, imx=None, div=None) -> pd.DataFrame:
    panel = build_hourly_panels(hourly)
    return build_feature_frame(hourly, panel, root, imx, div)


def _entry_for(hourly: pd.DataFrame, entry_open: float = 100.0) -> pd.DataFrame:
    """Delay-7/15/60 entry table, all rows has=True at the given fill price."""
    rows = []
    for sid in hourly["secid"].astype(str).unique():
        for (d, h) in hourly[hourly["secid"] == sid][["day", "hour"]]\
                .itertuples(index=False):
            for dly in (7, 15, 60):
                rows.append({"secid": sid, "day": d, "hour": h,
                             "delay_min": dly, "entry_open": entry_open,
                             "entry_begin_min": 0.0, "has": True})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. frozen feature names (62)
# ---------------------------------------------------------------------------


def test_feature_names_frozen():
    assert len(FEATURE_NAMES) == 62
    assert len(set(FEATURE_NAMES)) == 62
    base_prefix = [c for c in _KEEP_BASE
                   if c not in {"days_to_exp", "exp_window", "sector_id",
                                "sector_cov", "opts_cov"}]
    assert len(_KEEP_BASE) == 34 and len(base_prefix) == 29
    assert FEATURE_NAMES == [
        # 29 df-d2 base (canonical, div lookahead and end-block deferred)
        *base_prefix,
        # cross-asset (5)
        "ew_mkt_ret_1h", "ew_mkt_vol_z", "breadth", "dispersion",
        "overnight_gap_z",
        # 1m microstructure (8)
        "bvc_signed_vol", "vpin_proxy", "amihud", "auc_open_vol_share",
        "auc_open_ret", "auc_close_vol_share", "auc_close_ret", "ret_tod_z",
        # own-bar lags (12)
        "ret_1h_l1", "ret_1h_l2", "ret_1h_l3",
        "rv_1m_l1", "rv_1m_l2", "rv_1m_l3",
        "vwap_dev_l1", "vwap_dev_l2", "vwap_dev_l3",
        "vol_z_l1", "vol_z_l2", "vol_z_l3",
        # PIT dividends (3)
        "div_days_since_decl", "div_decl_yield", "div_decl_yield_z",
        # events / coverage (5)
        "days_to_exp", "exp_window", "sector_id", "sector_cov", "opts_cov",
    ]
    # the 3 df-d2 lookahead dividend columns are gone
    assert "days_to_div" not in FEATURE_NAMES
    assert "div_pre_window" not in FEATURE_NAMES
    assert "div_ex_day" not in FEATURE_NAMES


# ---------------------------------------------------------------------------
# 2. frozen target names (12)
# ---------------------------------------------------------------------------


def test_target_names_frozen():
    assert TARGET_NAMES == [
        "ret_net_h1", "ret_net_h4", "ret_net_h8", "ret_net_h24",
        "rank_pct_h4", "rank_pct_h8", "rank_pct_h24",
        "barrier_outcome_8", "barrier_outcome_24", "tp_before_sl_8",
        "magnitude_8", "meta_8",
    ]


# ---------------------------------------------------------------------------
# 3. contract shape / dtype / sorted index
# ---------------------------------------------------------------------------


def test_contract_shape_and_dtypes(tmp_path):
    hourly = _syn_hourly()
    root = tmp_path / "candles"
    _small_1m_fixture(root)
    f = _build(root, hourly, imx=pd.DataFrame(
        {"TRADEDATE": pd.bdate_range("2022-12-01", "2023-03-15"),
         "CLOSE": 1000.0}), div=None)
    assert f.shape == (len(hourly), len(FEATURE_NAMES))
    assert list(f.columns) == FEATURE_NAMES
    assert f.index.names == ["secid", "day", "hour"]
    assert f.index.is_monotonic_increasing
    assert (f.dtypes == np.float64).all()
    # coverage markers survive from the base
    assert set(f["opts_cov"].unique()) <= {0.0, 1.0}
    assert f.loc[("SBER", pd.Timestamp("2023-02-01"), 10), "sector_id"] == \
        pytest.approx(SECTOR_GROUPS.index(SECTOR_MAP_40["SBER"]) + 1,
                      abs=1e-9)
    # names without 1m data: the true 1m-lake columns are fully NaN; the
    # hourly-cache columns (amihud, ret_tod_z) stay alive
    for col in ("bvc_signed_vol", "vpin_proxy", "auc_open_ret",
                "auc_close_ret"):
        assert f.loc["XYZ1", col].isna().all()
    assert f.loc["XYZ1", "amihud"].notna().any()
    assert f.loc["XYZ1", "ret_tod_z"].notna().any()
    assert f.loc["XYZ1", "ret_1h"].notna().any()   # non-1m base features alive


# ---------------------------------------------------------------------------
# 4. base parity with df-d2 (the 34 shared columns, byte-for-byte)
# ---------------------------------------------------------------------------


def test_base_parity_with_d2(tmp_path):
    hourly = _syn_hourly(n_days=10)
    root = tmp_path / "candles"
    _small_1m_fixture(root)
    imx = pd.DataFrame({"TRADEDATE": pd.bdate_range("2022-12-01", "2023-03-15"),
                        "CLOSE": 1000.0})
    panel = build_hourly_panels(hourly)
    f_d2 = d2_build_feature_frame(hourly, panel, root, imx, None)
    f_h1 = build_feature_frame(hourly, panel, root, imx, None)
    assert list(f_d2.columns) == D2_FEATURE_NAMES
    shared = list(_KEEP_BASE)
    assert len(shared) == 34
    pd.testing.assert_frame_equal(f_h1[shared], f_d2[shared])


# ---------------------------------------------------------------------------
# 5. determinism (canon == RERUN at unit level)
# ---------------------------------------------------------------------------


def test_determinism(tmp_path):
    hourly = _syn_hourly(n_days=10)
    root = tmp_path / "candles"
    _small_1m_fixture(root)
    imx = pd.DataFrame({"TRADEDATE": pd.bdate_range("2022-12-01", "2023-03-15"),
                        "CLOSE": 1000.0})
    div = pd.DataFrame({"secid": ["SBER"],
                        "declared_date": [pd.Timestamp("2023-02-06")],
                        "dividend_net": [2.0]})
    f1 = _build(root, hourly, imx=imx, div=div)
    f2 = _build(root, hourly, imx=imx, div=div)
    pd.testing.assert_frame_equal(f1, f2, check_dtype=True)


# ---------------------------------------------------------------------------
# 6. 1m PIT: a 1m bar in hour 11 must not change the hour-10 slot
# ---------------------------------------------------------------------------


def test_1m_pit_hour_cutoff(tmp_path):
    hourly = _syn_hourly(n_days=3)
    root = tmp_path / "candles"
    _small_1m_fixture(root)
    f1 = _build(root, hourly, imx=None, div=None)
    # append an extreme 1m bar in MSK hour 11 (slot s+1); hour-10 bars intact
    _write_1m(root, "SBER", [
        (f"2023-02-01 {MSK_H10_UTC}", 100.0, 101.0, 10),
        ("2023-02-01 07:20:00", 101.0, 98.0, 20),
        ("2023-02-01 07:40:00", 98.0, 103.0, 30),
        (f"2023-02-01 {MSK_H11_UTC}", 103.0, 102.0, 5),
        ("2023-02-01 08:30:00", 102.0, 105.0, 5),
        ("2023-02-01 08:55:00", 10_000.0, 5000.0, 1),   # shock in hour 11
    ])
    f2 = _build(root, hourly, imx=None, div=None)
    micro = ["bvc_signed_vol", "vpin_proxy", "auc_open_vol_share",
             "auc_open_ret"]
    key10 = ("SBER", pd.Timestamp("2023-02-01"), 10)
    pd.testing.assert_frame_equal(f2.loc[[key10], micro],
                                  f1.loc[[key10], micro])
    key11 = ("SBER", pd.Timestamp("2023-02-01"), 11)
    assert f2.loc[key11, "bvc_signed_vol"] != f1.loc[key11, "bvc_signed_vol"]


# ---------------------------------------------------------------------------
# 7. BVC / VPIN / opening-auction hand-computed
# ---------------------------------------------------------------------------


def test_bvc_vpin_auction_values(tmp_path):
    hourly = _syn_hourly(n_days=5)
    root = tmp_path / "candles"
    _small_1m_fixture(root)
    f = _build(root, hourly, imx=None, div=None)
    key10 = ("SBER", pd.Timestamp("2023-02-01"), 10)
    # hour-10 volumes {10, 20, 30}, signed {+10, -20, +30} -> sum 20
    assert f.loc[key10, "bvc_signed_vol"] == pytest.approx(20 / 60, abs=1e-12)
    assert f.loc[key10, "vpin_proxy"] == pytest.approx(20 / 60, abs=1e-12)
    # opening auction = the 10:00 bar: intrabar ret + volume share of hour 10
    assert f.loc[key10, "auc_open_ret"] == pytest.approx(101 / 100 - 1.0,
                                                         abs=1e-12)
    assert f.loc[key10, "auc_open_vol_share"] == pytest.approx(10 / 60,
                                                               abs=1e-12)
    key11 = ("SBER", pd.Timestamp("2023-02-01"), 11)
    # hour-11 volumes {5, 5, 5}, signed {-5, +5, -5} -> sum -5
    assert f.loc[key11, "bvc_signed_vol"] == pytest.approx(-5 / 15, abs=1e-12)
    assert f.loc[key11, "vpin_proxy"] == pytest.approx(5 / 15, abs=1e-12)
    # no 10:00 auction bar in hour 11 -> opening-auction cols NaN there
    assert np.isnan(f.loc[key11, "auc_open_ret"])
    assert np.isnan(f.loc[key11, "auc_open_vol_share"])


# ---------------------------------------------------------------------------
# 8. lag group is backward-only (own-bar)
# ---------------------------------------------------------------------------


def test_lags_backward_only(tmp_path):
    hourly = _syn_hourly(n_days=6)
    root = tmp_path / "candles"
    _small_1m_fixture(root)
    f1 = _build(root, hourly, imx=None, div=None)
    h2 = hourly.sort_values(["secid", "day", "hour"]).reset_index(drop=True)
    last = h2.iloc[-1]                                # last own bar: SBER
    h2.loc[h2.index[-1], "close"] *= 2.0
    f2 = _build(root, h2, imx=None, div=None)
    lag_cols = [c for c in FEATURE_NAMES if c.endswith("_l1")
                or c.endswith("_l2") or c.endswith("_l3")]
    chg = (last["day"], last["hour"])
    for sid in f1.index.get_level_values("secid").unique():
        for (d, h) in f1.index.droplevel("secid").unique():
            if (d, h) == chg:                     # same slot -> EW/lag move
                continue
            for c in lag_cols + ["ret_1h", "rv_1m", "vwap_dev", "vol_z"]:
                a = f1.loc[(sid, d, h), c]
                b = f2.loc[(sid, d, h), c]
                assert a == b or (np.isnan(a) and np.isnan(b)), \
                    f"forward leak at {(sid, d, h)} col {c}"
    # the changed own bar's base features reacted and its next lag is shifted
    assert f2.loc[(last["secid"], *chg), "ret_1h"] != \
        f1.loc[(last["secid"], *chg), "ret_1h"]
    # l1 of a bar equals the previous own bar's value on the base feature
    sl = f2.loc["SBER"].sort_index()
    r = f2.loc["SBER", "ret_1h_l1"].to_numpy()
    b = f2.loc["SBER", "ret_1h"].to_numpy()
    np.testing.assert_allclose(r[1:], b[:-1], equal_nan=True, atol=1e-12)


# ---------------------------------------------------------------------------
# 9. cross-asset features: formulas + PIT (overnight-gap z day-constant)
# ---------------------------------------------------------------------------


def test_cross_market_features_and_overnight(tmp_path):
    hourly = _syn_hourly(n_days=8)
    root = tmp_path / "candles"
    f = _build(root, hourly, imx=None, div=None)
    # per-slot EW ret / breadth / dispersion independently
    h = hourly.sort_values(["secid", "day", "hour"])
    h["ret_1h"] = h.groupby("secid")["close"].transform(
        lambda x: x / x.shift(1) - 1.0)
    er = h.groupby(["day", "hour"])["ret_1h"].mean()
    for (d, hh) in er.index:
        exp = er[(d, hh)]
        if not np.isfinite(exp):
            continue                       # first own bar of the panel: no ret
        got = f.loc[(slice(None), d, hh), "ew_mkt_ret_1h"].iloc[0]
        assert got == pytest.approx(exp, abs=1e-9)
    # breadth/dispersion on a mid slot
    for (d, hh), g in h.groupby(["day", "hour"]):
        r = g["ret_1h"].dropna()
        if len(r) == 0:
            continue
        eb = float((r > 0).mean())
        ed = float(np.std(r, ddof=1)) if len(r) >= 2 else np.nan
        got_b = f.loc[(slice(None), d, hh), "breadth"].iloc[0]
        got_d = f.loc[(slice(None), d, hh), "dispersion"].iloc[0]
        assert got_b == pytest.approx(eb, abs=1e-9)
        if np.isfinite(ed):
            assert got_d == pytest.approx(ed, abs=1e-9)
    # overnight_gap_z is day-constant: every (name, day) has one shared value
    for sid in f.index.get_level_values("secid").unique():
        sub = f.loc[sid, "overnight_gap_z"].dropna()
        grouped = sub.groupby(level="day").nunique()
        assert (grouped == 1.0).all() if len(grouped) else True
    # PIT: changing only the open of day d must not change days < d
    o = f["overnight_gap_z"]
    h2 = hourly.copy()
    h2.loc[(h2["secid"] == "SBER") & (h2["day"] == "2023-02-20"), "open"] *= 1.2
    f2 = _build(root, h2, imx=None, div=None)
    day_d = pd.Timestamp("2023-02-20")
    for sid in f.index.get_level_values("secid").unique():
        before = f.loc[sid][f.loc[sid].index.get_level_values("day") < day_d]
        before2 = f2.loc[sid][f2.loc[sid].index.get_level_values("day") < day_d]
        np.testing.assert_allclose(before2["overnight_gap_z"].to_numpy(),
                                   before["overnight_gap_z"].to_numpy(),
                                   equal_nan=True, atol=1e-12)


# ---------------------------------------------------------------------------
# 10. dividend PIT: declared_date gate + yield convention
# ---------------------------------------------------------------------------


def test_div_pit_declared_date(tmp_path):
    dates = list(pd.bdate_range("2023-01-02", "2023-01-13"))   # 10 days
    hourly = _syn_hourly(n_days=len(dates), secids=("SBER", "XYZ1"),
                         hours=(10,), start="2023-01-02")
    dec = pd.Timestamp("2023-01-06")          # trading day 5 of the 10
    net = 2.0
    div = pd.DataFrame({"secid": ["SBER"], "declared_date": [dec],
                        "dividend_net": [net]})
    f = _build(tmp_path / "candles", hourly, imx=None, div=div)

    def day_vec(name, col):
        return np.array([f.loc[(name, d, 10), col] for d in dates])

    # not visible before the declaration day
    assert np.isnan(day_vec("SBER", "div_days_since_decl")[:4]).all()
    # visible from the declaration day on: days-since = trading-day offset
    np.testing.assert_allclose(day_vec("SBER", "div_days_since_decl")[4:],
                               [0., 1., 2., 3., 4., 5.])
    # yield = net / last close on the last panel trading day <= declared_date
    sub = hourly[(hourly["secid"] == "SBER") & (hourly["day"] <= dec)]
    close_ref = sub["close"].max()            # synthetic closes grow daily
    np.testing.assert_allclose(day_vec("SBER", "div_decl_yield")[4:],
                               np.full(6, net / close_ref), atol=1e-9)
    z = day_vec("SBER", "div_decl_yield_z")[4:]
    assert ((z >= 0.0) & (z <= 1.0)).all()
    # unrelated name: all NaN forever
    assert np.isnan(day_vec("XYZ1", "div_days_since_decl")).all()
    assert np.isnan(day_vec("XYZ1", "div_decl_yield")).all()
    # days_since uses trading days, not calendar days
    # (2023-01-07/08 weekend => consecutive Wednesday ranks stay adjacent)
    assert day_vec("SBER", "div_days_since_decl")[4] == 0.0
    assert day_vec("SBER", "div_days_since_decl")[5] == 1.0


# ---------------------------------------------------------------------------
# 11. barrier outcomes on a hand-built panel: SL / TP / timeout
# ---------------------------------------------------------------------------


def _barrier_panel_hourly(n_days: int = 40):
    dates = list(pd.bdate_range("2023-01-02", periods=n_days))
    rows = []
    # A declines -> SL (98) on bar ~4; B rises -> TP (104) on bar ~6;
    # C flat in (98, 104) -> timeout.  Both A/B plateau after the ramp so the
    # 40-bar panel has early slots whose h24/barrier_24 windows end << last bar.
    def plateau_ramp(head: list[float], tail: float, total: int) -> list[float]:
        return head + [tail] * (total - len(head))

    spec = {
        "A": plateau_ramp([101.0, 100.0, 99.0, 98.0, 97.0, 96.0], 90.0,
                          n_days),
        "B": plateau_ramp([100.5, 101.2, 101.9, 102.6, 103.3, 104.0], 105.0,
                          n_days),
        "C": plateau_ramp([100.5], 100.5, n_days),
    }
    for sid, closes in spec.items():
        for k, (d, c) in enumerate(zip(dates, closes)):
            rows.append((sid, d, 10, c - 0.2, c + 0.2, c - 0.2, c,
                         c * 1000, 1000, 2.26))
    return pd.DataFrame(rows, columns=ROW_COLS)


def test_barrier_outcomes_hand_built(tmp_path):
    hourly = _barrier_panel_hourly()
    panel = build_hourly_panels(hourly)
    t = build_targets(panel, _entry_for(hourly, entry_open=100.0))
    for hh in (8, 24):
        oc = t[f"barrier_outcome_{hh}"]
        # A: monthly converging below entry*0.98=98 -> SL (class 0)
        assert oc[0, panel.secids.index("A")] == 0.0
        # B: converging above entry*1.04=104 -> TP (class 1)
        assert oc[0, panel.secids.index("B")] == 1.0
        # C: flat within [98, 104] every bar -> timeout (class 2)
        assert oc[0, panel.secids.index("C")] == 2.0
    # tp_before_sl_8 and meta_8 are exactly the outcome==1 indicator
    for j, sid in enumerate(panel.secids):
        o8 = t["barrier_outcome_8"][0, j]
        exp = 1.0 if o8 == 1.0 else 0.0
        assert t["tp_before_sl_8"][0, j] == exp
        assert t["meta_8"][0, j] == exp
    # no fill -> NaN outcome (an empty entry table)
    t_nofill = build_targets(panel, _entry_for(hourly).iloc[0:0])
    assert np.isnan(t_nofill["barrier_outcome_8"]).all()


# ---------------------------------------------------------------------------
# 12. targets no-forward + ret_net formula (independent reference)
# ---------------------------------------------------------------------------


def test_targets_no_forward_and_returns(tmp_path):
    hourly = _barrier_panel_hourly()
    panel = build_hourly_panels(hourly)
    t = build_targets(panel, _entry_for(hourly, entry_open=100.0))
    # ret_net_h1 of the first SBER-like slot A: next close / own close -1 - cost
    jA = panel.secids.index("A")
    s0 = 0
    own = np.flatnonzero(np.isfinite(panel.close[:, jA]))
    assert own[0] == s0 and len(own) >= 2
    exp = panel.close[own[1], jA] / panel.close[own[0], jA] - 1.0 - 14.5 / 1e4
    assert t["ret_net_h1"][s0, jA] == pytest.approx(exp, abs=1e-12)
    # rank_pct within [0, 1] on a full cross-section slot
    rp = t["rank_pct_h8"][s0]
    assert ((rp >= 0.0) & (rp <= 1.0)).all()
    assert np.isfinite(rp).all()
    # no-forward scan: a change confined to days 3..N must not change the
    # targets of the first day's slots (h1/h4/h8/h24 read only strictly-after
    # own bars; barriers only the next 8/24 bars).
    h2 = hourly.copy()
    # perturb ONLY the very last bar of A (index 39) — outside every forward
    # window (h1/h4/h8/h24, barrier_8/24) of the checked early slots.
    last_day = h2["day"].max()
    mask = (h2["secid"] == "A") & (h2["day"] == last_day)
    h2.loc[mask, "close"] *= 1.5
    h2.loc[mask, ["high", "low"]] *= 1.5
    panel2 = build_hourly_panels(h2)
    t2 = build_targets(panel2, _entry_for(h2, entry_open=100.0))
    # first-day slots (day == 2023-01-02) are before any perturbed bar
    for j in range(panel.m):
        for s in np.flatnonzero(
                np.array(panel.slot_day) == pd.Timestamp("2023-01-02")):
            if not np.isfinite(panel.close[s, j]):
                continue
            for name in TARGET_NAMES:
                np.testing.assert_allclose(t[name][s, j], t2[name][s, j],
                                           atol=1e-12, equal_nan=True)
