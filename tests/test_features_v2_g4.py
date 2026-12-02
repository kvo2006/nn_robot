"""Tests for the F2/v1b G4 (1m intraday) features (f2-v1b-intraday.md section 2).

Synthetic only -- no network, no tokens, no data lake. Covers: PIT boundary
(bars < decision_ts of day D, 16:04 included / 16:05 excluded), the 7 G4
formulas, coverage-gate / minute-threshold / no-bars NaN policy (population is
preserved, never dropped), the MED-2 ``OPEN==0 -> gap_d0=NaN`` guard, schema
selectors (v1 set when ``include_intraday=false`` -> byte-identical v1; v1b set
at true), the v1b dataset schema, G4 determinism, ``feature_cols`` 53 vs 45 and
the ``gap_d0`` winsor helper.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.dataset_v2 import DATASET_V2_SCHEMA_V2B, dataset_schema_v2
from nn_robot.data.features_v2 import (
    FEATURE_V2_NAMES,
    FEATURES_V2_SCHEMA,
    FEATURES_V2B_SCHEMA,
    FLAG_COLUMNS_V2,
    FLAG_COLUMNS_V2B,
    G4_COLUMNS,
    FeatureV2Config,
    build_features_for_contract,
    feature_names,
    features_schema,
    flag_columns,
)
from nn_robot.models.gbdt_v2 import feature_cols, winsorize_gap_d0

from nn_robot.data.labels import atr_wilder

CAL_START = "2024-11-01"
DECISION = "16:05"  # UTC


def _trading_days(n: int, start: str = CAL_START) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.bdate_range(start=start, periods=n)).normalize()


def make_daily(n_days: int = 70, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = _trading_days(n_days)
    close = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.008, n_days))
    open_ = close * (1.0 + rng.normal(0.0, 0.003, n_days))
    spread = rng.uniform(0.003, 0.012, n_days)
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread)
    vol = rng.uniform(50, 300, n_days)
    return pd.DataFrame({"TRADEDATE": days, "OPEN": open_, "HIGH": high,
                         "LOW": low, "CLOSE": close, "VOLUME": vol,
                         "OPENPOSITION": 100_000 + np.cumsum(rng.integers(-500, 600, n_days))})


def _atr_pct_at(daily: pd.DataFrame, day: pd.Timestamp) -> float:
    """Labeler-style atr_pct at day D (must match the lake's vol_atr QC)."""
    d = daily.copy()
    d["TRADEDATE"] = pd.to_datetime(d["TRADEDATE"]).dt.normalize()
    d = d.dropna(subset=["TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE"])
    d = d[d["CLOSE"] != 0].sort_values("TRADEDATE").reset_index(drop=True)
    atr = atr_wilder(d, 14)
    dates = d["TRADEDATE"].to_numpy(dtype="datetime64[ns]")
    pos = int(np.searchsorted(dates, np.datetime64(day, "ns"), side="left")) - 1
    return float(atr["atr_pct"].iloc[pos])


def make_labels(daily: pd.DataFrame, label_days: list[pd.Timestamp]) -> pd.DataFrame:
    rows = []
    for day in label_days:
        rows.append({
            "day": pd.Timestamp(day).normalize(),
            "decision_ts": pd.Timestamp(day).tz_localize("UTC") + pd.Timedelta(hours=16, minutes=5),
            "contract_id": "SiZ6",
            "side": np.int8(1),
            "entry": 100.0, "sl": 98.0, "tp": 104.0,
            "y": np.int8(0),
            "barrier": "time", "is_timeout": True, "is_gap_sl": False,
            "fill_price": 100.0, "r_multiple": 2.0,
            "atr_pct": _atr_pct_at(daily, day),
            "t1_ts": pd.Timestamp(day).tz_localize("UTC"),
            "k_sl": 1.5, "k_tp": 3.0, "h": 7,
        })
    return pd.DataFrame(rows)


def make_intraday(
    days: list[pd.Timestamp], *,
    n_minutes: int = 600, start_min: int = 6 * 60, end_min: int = 20 * 60 + 50,
    base: float = 100.0, vol_per_bar: float = 1000.0,
) -> pd.DataFrame:
    """1m bars 06:00..16:04 UTC for each decision day (+ optionally to 20:49).

    ``begin`` is tz-aware UTC; midnight UTC of day D is the left PIT boundary.
    """
    rows: list[dict] = []
    for day in days:
        d0 = pd.Timestamp(day).normalize().tz_localize("UTC")
        mins = range(start_min, min(start_min + n_minutes, end_min + 1))
        price = base
        for m in mins:
            begin = d0 + pd.Timedelta(minutes=m)
            o = price
            c = price * (1.0 + 0.0002 * np.cos(m))
            h = max(o, c) * 1.0002
            lo = min(o, c) * 0.9998
            rows.append({"begin": begin, "open": o, "high": h, "low": lo,
                         "close": c, "volume": vol_per_bar})
            price = c
    return pd.DataFrame(rows)


_FAMILY_SI = {"asset": "Si", "cluster": "currency", "mpp": 1.0, "fee": 3.88}


def _front_slice(daily: pd.DataFrame) -> pd.DataFrame:
    idx = pd.DatetimeIndex(pd.to_datetime(daily["TRADEDATE"])).normalize()
    n = len(idx)
    return pd.DataFrame({
        "days_to_expiry": np.linspace(60, 0, n),
        "is_roll_window": np.zeros(n, dtype=bool),
        "front_switch": np.zeros(n, dtype=bool),
    }, index=idx)


def _base_build(daily, labels, cfg, intraday, coverage_ok):
    return build_features_for_contract(
        daily, labels, _front_slice(daily), _FAMILY_SI, None, cfg=cfg,
        intraday=intraday, coverage_ok=coverage_ok)


# ---------------------------------------------------------------------------
# schema selectors (v1 vs v1b)
# ---------------------------------------------------------------------------


def test_schema_selectors_v1_vs_v1b():
    assert features_schema(FeatureV2Config(include_intraday=False)) == FEATURES_V2_SCHEMA
    assert features_schema(FeatureV2Config(include_intraday=True)) == FEATURES_V2B_SCHEMA
    assert feature_names(FeatureV2Config(include_intraday=False)) == list(FEATURE_V2_NAMES)
    assert feature_names(FeatureV2Config(include_intraday=True)) == list(FEATURE_V2_NAMES) + G4_COLUMNS
    assert flag_columns(FeatureV2Config(include_intraday=False)) == list(FLAG_COLUMNS_V2)
    assert flag_columns(FeatureV2Config(include_intraday=True)) == list(FLAG_COLUMNS_V2B)
    # G4 sits between G1..G3 and cluster; intraday_na inside the flag block
    assert FEATURES_V2B_SCHEMA[9 + len(FEATURE_V2_NAMES):9 + len(FEATURE_V2_NAMES) + 7] == G4_COLUMNS
    assert "intraday_na" in FEATURES_V2B_SCHEMA
    assert FEATURES_V2B_SCHEMA[-6:] == [*FLAG_COLUMNS_V2, "intraday_na", "n_daily_closed"]
    assert DATASET_V2_SCHEMA_V2B[12:12 + len(FEATURE_V2_NAMES)] == list(FEATURE_V2_NAMES)
    assert DATASET_V2_SCHEMA_V2B[-6:] == ["cluster", *FLAG_COLUMNS_V2, "intraday_na"]


def test_v1_regression_no_g4_columns_when_off():
    daily = make_daily()
    day_D = _trading_days(70)[50]
    labels = make_labels(daily, [day_D])
    out = build_features_for_contract(daily, labels, _front_slice(daily),
                                      _FAMILY_SI, None)  # include_intraday=False
    assert out.columns.tolist() == FEATURES_V2_SCHEMA
    assert not set(G4_COLUMNS) & set(out.columns)
    assert "intraday_na" not in out.columns
    assert dataset_schema_v2(config=FeatureV2Config(include_intraday=False),
                             columns=out.columns)  # v1 schema
    assert dataset_schema_v2(columns=out.columns) == list(
        __import__("nn_robot.data.dataset_v2", fromlist=["x"]).DATASET_V2_SCHEMA)


def test_feature_cols_53_vs_45():
    v1 = pd.DataFrame({c: [0.0] for c in
                       [*FEATURE_V2_NAMES, "cluster", *FLAG_COLUMNS_V2]})
    assert len(feature_cols(v1)) == 45
    assert feature_cols(v1) == [*FEATURE_V2_NAMES, "cluster", *FLAG_COLUMNS_V2]
    v1b = v1.assign(intraday_na=False, **{c: 0.0 for c in G4_COLUMNS})
    assert len(feature_cols(v1b)) == 53
    assert feature_cols(v1b) == [*FEATURE_V2_NAMES, *G4_COLUMNS, "cluster",
                                 *FLAG_COLUMNS_V2, "intraday_na"]


# ---------------------------------------------------------------------------
# PIT boundary 16:04 vs 16:05
# ---------------------------------------------------------------------------


def test_pit_boundary_excludes_begin_at_decision_ts():
    daily = make_daily()
    day_D = _trading_days(70)[50]
    labels = make_labels(daily, [day_D])
    cfg = FeatureV2Config(include_intraday=True, min_intraday_minutes=30)
    # bars 06:00..20:49; the 16:05+ bar gets an extreme close that would shift
    # intraday_ret/vol if read. Verify it is excluded.
    bars = make_intraday([day_D], n_minutes=20 * 60 + 50 - 6 * 60 + 1,
                         start_min=6 * 60, end_min=20 * 60 + 50)
    extra = bars.copy()
    extra.loc[extra["begin"].dt.minute == 5, "close"] *= 1.5  # at 16:05 and 17:05...
    out = _base_build(daily, labels, cfg, extra, [True])
    row = out.iloc[0]
    # intraday_ret = ln(close at 16:04 / OPEN[D]); close at 16:05 must not matter.
    d0 = pd.Timestamp(day_D).tz_localize("UTC")
    b_1604 = bars[bars["begin"] == d0 + pd.Timedelta(hours=16, minutes=4)]
    b_1605 = bars[bars["begin"] == d0 + pd.Timedelta(hours=16, minutes=5)]
    assert not b_1604.empty and not b_1605.empty
    open_d = float(daily.loc[pd.to_datetime(daily["TRADEDATE"]).dt.normalize() == day_D, "OPEN"].iloc[0])
    assert row["intraday_ret"] == pytest.approx(np.log(float(b_1604["close"].iloc[0]) / open_d), rel=1e-9)
    # count == number of bars strictly before 16:05 UTC on day D
    expect_n = int(((bars["begin"] >= d0) & (bars["begin"] < d0 + pd.Timedelta(hours=16, minutes=5))).sum())
    assert row["intraday_count"] == expect_n
    assert bool(row["intraday_na"]) is False


# ---------------------------------------------------------------------------
# G4 formulas on a single clean day
# ---------------------------------------------------------------------------


def test_g4_formulas_single_day():
    daily = make_daily()
    day_D = _trading_days(70)[45]
    labels = make_labels(daily, [day_D])
    cfg = FeatureV2Config(include_intraday=True, min_intraday_minutes=30)
    n_min = 600  # 06:00..15:59 -> 600 bars < 16:05
    bars = make_intraday([day_D], n_minutes=n_min, start_min=6 * 60, end_min=15 * 60 + 59)
    out = _base_build(daily, labels, cfg, bars, [True])
    row = out.iloc[0]
    assert bool(row["intraday_na"]) is False
    assert row["intraday_count"] == n_min
    d0 = pd.Timestamp(day_D).tz_localize("UTC")
    win = bars[(bars["begin"] >= d0) & (bars["begin"] < d0 + pd.Timedelta(hours=16, minutes=5))]
    open_d = float(daily.loc[pd.to_datetime(daily["TRADEDATE"]).dt.normalize() == day_D, "OPEN"].iloc[0])
    c = win["close"].to_numpy(dtype=float)
    h = win["high"].to_numpy(dtype=float)
    lo = win["low"].to_numpy(dtype=float)
    v = win["volume"].to_numpy(dtype=float)
    t = (h + lo + c) / 3.0
    last = c[-1]
    assert row["intraday_ret"] == pytest.approx(np.log(last / open_d), rel=1e-9)
    rv = np.sqrt(np.sum(np.diff(np.log(c)) ** 2))
    assert row["intraday_realized_vol"] == pytest.approx(float(rv), rel=1e-9)
    assert row["intraday_range"] == pytest.approx((h.max() - lo.min()) / open_d, rel=1e-9)
    assert row["intraday_vol_sum"] == pytest.approx(float(v.sum()), rel=1e-9)
    assert row["intraday_close_loc"] == pytest.approx(
        float(np.clip((last - lo.min()) / (h.max() - lo.min()), 0.0, 1.0)), rel=1e-9)
    assert row["intraday_vwap_dev"] == pytest.approx(
        float(last / (t @ v / v.sum()) - 1.0), rel=1e-9)


# ---------------------------------------------------------------------------
# NaN policy: coverage-gate / minute-threshold / no bars
# ---------------------------------------------------------------------------


def test_coverage_gate_fail_keeps_row_with_count_then_nan():
    daily = make_daily()
    day_D = _trading_days(70)[45]
    labels = make_labels(daily, [day_D])
    cfg = FeatureV2Config(include_intraday=True, min_intraday_minutes=30)
    bars = make_intraday([day_D], n_minutes=600, start_min=6 * 60, end_min=15 * 60 + 59)
    out = _base_build(daily, labels, cfg, bars, [False])  # coverage gate FAIL
    row = out.iloc[0]
    assert bool(row["intraday_na"]) is True
    assert row["intraday_count"] == 600          # raw count preserved
    for col in G4_COLUMNS:
        if col != "intraday_count":
            assert np.isnan(row[col]), col


def test_minute_threshold_fail():
    daily = make_daily()
    day_D = _trading_days(70)[45]
    labels = make_labels(daily, [day_D])
    cfg = FeatureV2Config(include_intraday=True, min_intraday_minutes=100)
    bars = make_intraday([day_D], n_minutes=50, start_min=6 * 60, end_min=6 * 60 + 49)
    out = _base_build(daily, labels, cfg, bars, [True])
    row = out.iloc[0]
    assert bool(row["intraday_na"]) is True
    assert row["intraday_count"] == 50
    for col in G4_COLUMNS:
        if col != "intraday_count":
            assert np.isnan(row[col]), col


def test_no_bars_all_nan_incl_count():
    daily = make_daily()
    day_D = _trading_days(70)[45]
    labels = make_labels(daily, [day_D])
    cfg = FeatureV2Config(include_intraday=True, min_intraday_minutes=30)
    out = _base_build(daily, labels, cfg, None, [True])  # no bars at all
    row = out.iloc[0]
    assert bool(row["intraday_na"]) is True
    assert row["intraday_count"] != row["intraday_count"]  # NaN


def test_g4_determinism():
    daily = make_daily()
    days = list(_trading_days(70)[45:50])
    labels = make_labels(daily, days)
    cfg = FeatureV2Config(include_intraday=True, min_intraday_minutes=30)
    bars = make_intraday(days, n_minutes=400, start_min=6 * 60, end_min=6 * 60 + 399)
    cov_ok = [True] * len(days)
    a = _base_build(daily, labels, cfg, bars, cov_ok)
    b = _base_build(daily, labels, cfg, bars, cov_ok)
    for col in G4_COLUMNS + ["intraday_na"]:
        pd.testing.assert_series_equal(a[col], b[col], check_names=False)


# ---------------------------------------------------------------------------
# MED-2: OPEN==0 -> gap_d0 NaN (dirty-feed guard)
# ---------------------------------------------------------------------------


def test_med2_open_zero_gives_gap_nan():
    from nn_robot.data.features_v2 import build_features_for_contract as bfc
    daily = make_daily()
    day_D = _trading_days(70)[50]
    labels = make_labels(daily, [day_D])
    dirty = daily.copy()
    m = pd.to_datetime(dirty["TRADEDATE"]).dt.normalize() == day_D
    dirty.loc[m, "OPEN"] = 0.0
    out = bfc(dirty, labels, _front_slice(dirty), _FAMILY_SI, None)  # v1 path
    assert np.isnan(out["gap_d0"].iloc[0])


# ---------------------------------------------------------------------------
# gap_d0 winsor (MED-4, gbdt_v2)
# ---------------------------------------------------------------------------


def test_winsorize_gap_d0():
    df = pd.DataFrame({"gap_d0": [-0.15, 0.05, np.nan, 0.20], "x": [1, 2, 3, 4]})
    got, st = winsorize_gap_d0(df, 0.10)
    assert np.allclose(got["gap_d0"].to_numpy(), [-0.10, 0.05, np.nan, 0.10], equal_nan=True)
    assert st["n_clipped"] == 2
    assert st["enabled"] is True
    # off / None -> unchanged copy
    got2, st2 = winsorize_gap_d0(df, None)
    assert np.allclose(got2["gap_d0"].to_numpy(), df["gap_d0"].to_numpy(), equal_nan=True)
    assert st2["enabled"] is False
