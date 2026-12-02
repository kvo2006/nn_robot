"""Tests for the F3/v1 microstructure M-block (features_v3.py) -- synthetic
fixtures only (PLAN-20261202 section 8 T-B2).

Covers:
- golden formulas: independent recomputation of all 12 raw metrics, plus
  hand-computed anchors on a single-jump price path;
- PIT: replacing/substituting bars at/after the decision time (16:05 UTC) or on
  future days never changes the row at day D; shifting the window (adding a bar
  before the decision) changes it;
- PIT of the moving averages: MA at day D uses only days < D (future-day shocks
  do not change it; a shock inside the MA window does);
- no label row is dropped (rows == len(labels)) and alignment is 1:1;
- thin / no-bars day -> raw NaN + micro_na=True (still no drop);
- determinism: same input -> byte-identical parquet;
- coverage_report totals.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from nn_robot.data.features_v3 import (
    M_V3_SCHEMA,
    MICRO_RAW_COLUMNS,
    MicrostructureV3Config,
    _rolling_prev_mean,
    attach_micro_to_labels,
    micro_coverage_report,
    micro_features_from_window,
    per_day_micro_frame,
)

_RAW = [c for c in M_V3_SCHEMA
        if c in MICRO_RAW_COLUMNS]


def _day_bars(day: pd.Timestamp | str, n_minutes: int = 40, seed: int = 0,
              start_hour: int = 5, price_base: float = 100.0,
              vol: float = 1000.0) -> pd.DataFrame:
    """Deterministic 1m bars of one UTC day: 1m steps from ``start_hour``.

    Default 40 bars (>= the 30-bar min) from 05:00 UTC -- all strictly before
    the 16:05 decision. Random-walk closes with a fixed seed (deterministic).
    """
    day = pd.Timestamp(day).normalize()
    begin = pd.date_range(start=day + pd.Timedelta(hours=start_hour),
                          periods=n_minutes, freq="min", tz="UTC")
    rng = np.random.default_rng(seed)
    closes = price_base * np.exp(np.cumsum(rng.normal(0.0, 0.001, n_minutes)))
    opens = np.concatenate([[price_base], closes[:-1]])
    high = np.maximum(opens, closes) * (1.0 + 0.0005)
    low = np.minimum(opens, closes) * (1.0 - 0.0005)
    volume = np.full(n_minutes, float(vol), dtype=float)
    return pd.DataFrame({
        "begin": begin, "open": opens, "high": high, "low": low,
        "close": closes, "volume": volume,
    })


def _multi_day_bars(days: list[pd.Timestamp | str], seed: int = 7,
                    n_minutes: int = 40) -> pd.DataFrame:
    return pd.concat([_day_bars(d, n_minutes=n_minutes, seed=seed + i)
                      for i, d in enumerate(days)], ignore_index=True)


def _labels(days: list[pd.Timestamp | str], contract_id: str = "ZZ0") -> pd.DataFrame:
    return pd.DataFrame({
        "day": pd.DatetimeIndex(pd.to_datetime(days)).normalize(),
        "contract_id": [contract_id] * len(days),
    })


def _shock_late_session(bars: pd.DataFrame, day: pd.Timestamp | str,
                        factor: float, fraction: float = 0.5) -> pd.DataFrame:
    """Multiply the late-session OHLCV of one day by ``factor``.

    "Late session" = the last ``fraction`` of the day's bars (by count, in
    begin order) -- scaling only part of the day creates a real intraday move
    (changes the log returns at the boundary) unlike scaling the whole day
    which would leave the within-day returns identical.
    """
    b = bars.copy()
    day_mask = (pd.to_datetime(b["begin"], errors="coerce", utc=True)
                .dt.tz_convert(None).dt.normalize()
                .eq(pd.Timestamp(day).normalize()))
    day_pos = np.flatnonzero(day_mask.to_numpy())
    k = int(round(len(day_pos) * fraction))
    if k <= 0:
        return b
    idx = day_pos[-k:]
    for col in ("open", "high", "low", "close", "volume"):
        arr = b[col].to_numpy(dtype=float).copy()
        arr[idx] = arr[idx] * factor
        b[col] = arr
    return b


# ---------------------------------------------------------------------------
# Golden formulas (independent recomputation)
# ---------------------------------------------------------------------------


def test_golden_metrics_flat_with_single_jump():
    """Flat prices 100...100 then one jump to 110 at the last minute."""
    n = 40
    closes = np.full(n, 100.0)
    closes[-1] = 110.0
    begin = pd.date_range("2019-02-05 05:00", periods=n, freq="min", tz="UTC")
    vol = np.full(n, 100.0)
    vol[-1] = 50.0
    bars = pd.DataFrame({
        "begin": begin,
        "open": np.concatenate([[100.0], closes[:-1]]),
        "high": closes.copy(), "low": closes.copy(),
        "close": closes.copy(), "volume": vol,
    })
    boff = (pd.to_datetime(bars["begin"], errors="coerce", utc=True)
            .dt.tz_convert(None).astype("int64").to_numpy()
            - pd.to_datetime(begin[0]).tz_convert(None).value)
    got = micro_features_from_window(
        bars["open"], bars["high"], bars["low"], bars["close"],
        bars["volume"], boff, MicrostructureV3Config())

    logc = np.log(closes)
    r = np.diff(logc)
    rv = float(np.sum(r ** 2))
    # jump_share = (rv - bv)/rv with bv = 0 (no adjacent nonzero returns)
    assert got["rv_1m"] == pytest.approx(rv, abs=1e-12)
    assert got["bv_1m"] == pytest.approx(0.0, abs=1e-12)
    assert got["jump_share"] == pytest.approx(1.0, abs=1e-12)
    assert got["close_loc"] == pytest.approx(1.0, abs=1e-12)
    # tick rule: only the last bar carries a nonzero sign
    assert got["signed_volume_imbalance"] == pytest.approx(vol[-1] / float(vol[1:].sum()),
                                                           abs=1e-12)
    # time to first 1% move: last bar at minute index n-1
    assert got["time_to_first_1pct_move"] == pytest.approx(float(n - 1), abs=1e-12)
    # amihud = mean of |r|/vol over volume>0 bars (returns include zeros)
    expected_amihud = float(np.divide(np.abs(r), vol[1:]).sum()) / float(n - 1)
    assert got["amihud_intraday"] == pytest.approx(expected_amihud, abs=1e-12)
    assert 0.0 <= got["close_loc"] <= 1.0
    assert math.isfinite(got["vwap_dev"])
    assert 0.0 <= got["bars_above_vwap_share"] <= 1.0
    # open range over the first 30 flat bars is zero -> NaN
    assert math.isnan(got["open_range_break"])


def test_golden_all_metrics_recomputed_on_random_day():
    bars = _day_bars("2019-02-05", seed=11)
    boff = (pd.to_datetime(bars["begin"], errors="coerce", utc=True)
            .dt.tz_convert(None).astype("int64").to_numpy()
            - pd.to_datetime(bars["begin"].iloc[0]).tz_convert(None).value)
    got = micro_features_from_window(
        bars["open"], bars["high"], bars["low"], bars["close"],
        bars["volume"], boff, MicrostructureV3Config())
    o = bars["open"].to_numpy(float)
    h = bars["high"].to_numpy(float)
    l = bars["low"].to_numpy(float)
    c = bars["close"].to_numpy(float)
    v = bars["volume"].to_numpy(float)
    logc = np.log(c)
    r = np.diff(logc)
    rf = np.isfinite(r)
    # rv / bv / jump_share
    rv = float(np.sum(r[rf] ** 2))
    assert got["rv_1m"] == pytest.approx(rv, abs=1e-15)
    pair = np.abs(r[:-1]) * np.abs(r[1:])
    bv = float((math.pi / 2.0) * np.sum(pair[rf[:-1] & rf[1:]]))
    assert got["bv_1m"] == pytest.approx(bv, abs=1e-15)
    assert got["jump_share"] == pytest.approx((rv - bv) / rv, abs=1e-12)
    # vwap_dev / bars_above_vwap_share
    typ = (h + l + c) / 3.0
    vwap = float(np.sum(typ * v) / np.sum(v))
    assert got["vwap_dev"] == pytest.approx(c[-1] / vwap - 1.0, abs=1e-12)
    assert got["bars_above_vwap_share"] == pytest.approx(
        float(np.mean(c > vwap)), abs=1e-12)
    # close_loc
    rng = h.max() - l.min()
    assert got["close_loc"] == pytest.approx(
        float(np.clip((c[-1] - l.min()) / rng, 0.0, 1.0)), abs=1e-12)
    # amihud
    with np.errstate(divide="ignore", invalid="ignore"):
        ami = np.abs(r) / np.where(v[1:] > 0, v[1:], np.nan)
    fin = rf & (v[1:] > 0) & np.isfinite(ami)
    assert got["amihud_intraday"] == pytest.approx(float(np.mean(ami[fin])),
                                                   abs=1e-15)
    # max_abs_ret_z
    r_fin = r[rf]
    sd = float(np.std(r_fin, ddof=1))
    assert got["max_abs_ret_z"] == pytest.approx(
        float(np.mean(np.abs(r_fin) > 3.0 * sd)), abs=1e-12)
    # volume_share_last_hour (bars with begin >= 15:05; none here -> 0)
    assert got["volume_share_last_hour"] == pytest.approx(0.0, abs=1e-12)
    assert math.isfinite(got["open_range_break"])
    # a 1% intraday move is not guaranteed in a 40-minute random walk -> NaN ok
    assert (math.isnan(got["time_to_first_1pct_move"])
            or 0 <= got["time_to_first_1pct_move"] < len(bars))


# ---------------------------------------------------------------------------
# PIT -- bars at/after decision and future days never change day D
# ---------------------------------------------------------------------------


def test_pit_bars_after_decision_do_not_change_row_d():
    cfg = MicrostructureV3Config()
    day_d = "2019-02-05"
    base_bars = _day_bars(day_d, seed=5)

    def build(with_future: bool) -> pd.DataFrame:
        bars = base_bars.copy()
        if with_future:
            # same-day bars AFTER the 16:05 decision with extreme prices
            future = pd.DataFrame({
                "begin": pd.date_range("2019-02-05 16:06", periods=5, freq="min",
                                       tz="UTC"),
                "open": 1e6, "high": 1e6, "low": 1e6, "close": 1e6, "volume": 1e6,
            })
            bars = pd.concat([bars, future], ignore_index=True)
            # a whole future day
            bars = pd.concat([bars, _day_bars("2019-02-06", seed=6)],
                             ignore_index=True)
        return bars

    f_ref = per_day_micro_frame(build(False), cfg)
    f_alt = per_day_micro_frame(build(True), cfg)

    def row_of(fr):
        m = pd.to_datetime(fr["day"]).dt.normalize() == pd.Timestamp(day_d).normalize()
        return fr.loc[m].iloc[0]

    r_ref, r_alt = row_of(f_ref), row_of(f_alt)
    assert r_ref["day"] == r_alt["day"]
    for col in MICRO_RAW_COLUMNS:
        assert np.allclose(r_ref[col], r_alt[col], equal_nan=True), \
            f"future bars changed {col} at day D"


def test_pit_window_shift_changes_row_d():
    cfg = MicrostructureV3Config()
    f_short = per_day_micro_frame(_day_bars("2019-02-05", n_minutes=40, seed=1), cfg)
    # an extra bar before the decision (still within the window) changes values
    f_long = per_day_micro_frame(_day_bars("2019-02-05", n_minutes=41, seed=1), cfg)
    assert len(f_short) == 1 and len(f_long) == 1
    changed = [col for col in MICRO_RAW_COLUMNS
               if not np.allclose(f_short[col].iloc[0], f_long[col].iloc[0],
                                  equal_nan=True)]
    assert changed, "expanding the intraday window changed nothing"


# ---------------------------------------------------------------------------
# PIT -- moving averages use only days < D
# ---------------------------------------------------------------------------


def test_pit_ma_substituting_future_days_does_not_change_day_d():
    cfg = MicrostructureV3Config(ma_windows=[5, 10, 21])
    days = pd.bdate_range("2019-01-02", periods=25)
    labels = _labels(list(days[8:22]))  # several decision days incl. mid-frame
    base = _multi_day_bars(days, seed=3)
    f_ref = per_day_micro_frame(base, cfg)
    t_ref = attach_micro_to_labels(labels, f_ref, cfg)

    future = base.copy()
    mask = pd.to_datetime(future["begin"], errors="coerce").dt.tz_convert(None) \
        .dt.normalize() >= days[20]
    future.loc[mask, ["open", "high", "low", "close", "volume"]] *= 1.7
    f_alt = per_day_micro_frame(future, cfg)
    t_alt = attach_micro_to_labels(labels, f_alt, cfg)

    # for decision days < day[20] nothing changes at all
    early = pd.to_datetime(t_ref["day"]) < days[20]
    for col in _RAW:
        assert np.allclose(t_ref.loc[early, col].to_numpy(dtype=float),
                           t_alt.loc[early, col].to_numpy(dtype=float),
                           equal_nan=True), f"future substitution changed {col}"
    # for the day[20..21] decision rows: raw changes (their own day is shocked)
    # but the day[21] MA must still equal the (unchanged) ref MA except when the
    # raw of day[20] feeds the day[21] MA window.
    assert t_ref["day"].equals(t_alt["day"])
    assert (t_ref["micro_na"] == t_alt["micro_na"]).all()


def test_pit_ma_uses_strictly_prior_days():
    cfg = MicrostructureV3Config(ma_windows=[5])
    days = pd.bdate_range("2019-01-02", periods=12)
    base = _multi_day_bars(days, seed=9)
    f_ref = per_day_micro_frame(base, cfg)

    def attach(fr):
        lab = _labels([days[9]])
        return attach_micro_to_labels(lab, fr, cfg)

    t_ref = attach(f_ref)
    raw_col = "rv_1m"
    # shock the OWN day (day[9]) bars -> raw at D changes, MA5 at D does not
    f_own = per_day_micro_frame(_shock_late_session(base, days[9], 1.3), cfg)
    t_own = attach(f_own)
    assert not np.allclose(t_ref[raw_col].iloc[0], t_own[raw_col].iloc[0],
                           equal_nan=True), "own-day shock should move raw"
    assert np.allclose(t_ref[f"{raw_col}_ma5"].iloc[0],
                       t_own[f"{raw_col}_ma5"].iloc[0], equal_nan=True), \
        "own-day shock should NOT move MA at D"

    # shock a day INSIDE the MA5 window (day[8..4]) -> MA5 at D changes
    f_in = per_day_micro_frame(_shock_late_session(base, days[7], 1.3), cfg)
    t_in = attach(f_in)
    assert not np.allclose(t_ref[f"{raw_col}_ma5"].iloc[0],
                           t_in[f"{raw_col}_ma5"].iloc[0], equal_nan=True), \
        "in-window shock should move MA at D"


# ---------------------------------------------------------------------------
# Alignment: no drops, thin/no-bars -> NaN + flag
# ---------------------------------------------------------------------------


def test_no_label_rows_dropped_and_full_frame():
    cfg = MicrostructureV3Config()
    days = pd.bdate_range("2019-01-02", periods=8)
    bars = _multi_day_bars(days, seed=2)
    frame = per_day_micro_frame(bars, cfg)
    assert len(frame) == len(set(days))
    labels = _labels(list(days))
    out = attach_micro_to_labels(labels, frame, cfg)
    assert len(out) == len(labels)
    assert out["day"].astype("datetime64[ns]").reset_index(drop=True).equals(
        labels["day"].astype("datetime64[ns]").reset_index(drop=True))
    assert (out["contract_id"] == "ZZ0").all()
    assert not out["micro_na"].any()
    assert list(out.columns) == M_V3_SCHEMA


def test_thin_day_micro_na_true_and_raw_nan():
    cfg = MicrostructureV3Config(min_bars_for_features=30)
    # 8 normal days + one day with only 5 bars (< min) + one label on a missing day
    days = pd.bdate_range("2019-01-02", periods=8)
    bars = _multi_day_bars(days, seed=4)
    thin = _day_bars("2019-02-06", n_minutes=5, seed=4)
    bars = pd.concat([bars, thin], ignore_index=True)
    frame = per_day_micro_frame(bars, cfg)
    # the thin day is not a frame row
    thin_day = pd.Timestamp("2019-02-06").normalize()
    assert not (pd.to_datetime(frame["day"]).dt.normalize() == thin_day).any()
    # a label on the thin day + a label on a day with no bars at all
    labels = _labels(list(days[:3]), contract_id="ZZ0")
    labels = pd.concat([
        labels,
        pd.DataFrame({"day": pd.DatetimeIndex([thin_day]),
                      "contract_id": ["ZZ0"]}),
        pd.DataFrame({"day": pd.DatetimeIndex([pd.Timestamp("2019-02-07")]),
                      "contract_id": ["ZZ0"]}),
    ], ignore_index=True)
    out = attach_micro_to_labels(labels, frame, cfg)
    assert len(out) == len(labels)  # no drops
    assert out["micro_na"].tolist() == [False, False, False, True, True]
    for i in (3, 4):
        for col in _RAW:
            assert math.isnan(out[col].iloc[i]), f"{col} should be NaN (micro_na)"
    # the thin day still has MAs from the prior normal days (min_periods=5)
    assert math.isfinite(out["rv_1m_ma5"].iloc[3])


def test_no_bars_at_all_all_micro_na():
    cfg = MicrostructureV3Config()
    labels = _labels(["2019-02-05", "2019-02-06"])
    out = attach_micro_to_labels(labels, per_day_micro_frame(None, cfg), cfg)
    assert len(out) == len(labels)
    assert out["micro_na"].all()
    for col in _RAW:
        assert out[col].isna().all()
    for w in (5, 10, 21):
        assert out[f"rv_1m_ma{w}"].isna().all()


# ---------------------------------------------------------------------------
# Determinism (byte-identical parquet on rerun)
# ---------------------------------------------------------------------------


def test_determinism_repeat_is_byte_identical():
    cfg = MicrostructureV3Config()
    days = pd.bdate_range("2019-01-02", periods=12)
    bars = _multi_day_bars(days, seed=8)
    f1 = per_day_micro_frame(bars, cfg)
    f2 = per_day_micro_frame(bars, cfg)
    assert_frame_equal(f1, f2)
    labels = _labels(list(days))
    t1 = attach_micro_to_labels(labels, f1, cfg)
    t2 = attach_micro_to_labels(labels, f2, cfg)
    assert t1[M_V3_SCHEMA].to_parquet() == t2[M_V3_SCHEMA].to_parquet()


# ---------------------------------------------------------------------------
# Helpers: rolling MA + coverage report
# ---------------------------------------------------------------------------


def test_rolling_prev_mean_golden():
    v = np.array([1.0, 2.0, np.nan, 4.0, 5.0, 6.0])
    out = _rolling_prev_mean(v, 3)
    assert len(out) == len(v) + 1
    # k=3: window v[0:3] = [1,2,nan] -> 2 observables < 3 -> NaN
    assert math.isnan(out[3])
    # k=4: window v[1:4] = [2,nan,4] -> 2 observables -> NaN
    assert math.isnan(out[4])
    # k=5: window v[2:5] = [nan,4,5] -> 2 -> NaN
    assert math.isnan(out[5])
    # k=6: window v[3:6] = [4,5,6] -> 3 observables -> mean 5
    assert out[6] == pytest.approx(5.0, abs=1e-12)
    # k=0..2: not enough rows -> NaN
    assert all(math.isnan(x) for x in out[:3])
    # k=2 with w=2: window v[0:2] = [1,2] -> 2 -> 1.5
    out2 = _rolling_prev_mean(v, 2)
    assert out2[2] == pytest.approx(1.5, abs=1e-12)
    # k=3: window v[1:3] = [2, nan] -> 1 observable < 2 -> NaN
    assert math.isnan(out2[3])


def test_coverage_report_totals():
    mtable = pd.DataFrame({
        "contract_id": ["AA0", "AA0", "BB0", "BB0", "BB0"],
        "day": pd.to_datetime(["2019-01-02"] * 5),
        "micro_na": [False, False, True, True, True],
    })
    cov = micro_coverage_report(mtable, {"AA0": "AA", "BB0": "BB"})
    by = {r["asset"]: r for r in cov.to_dict("records")}
    assert by["AA"]["n_rows"] == 2 and by["AA"]["n_covered"] == 2
    assert by["AA"]["coverage"] == pytest.approx(1.0)
    assert by["BB"]["n_rows"] == 3 and by["BB"]["n_covered"] == 0
    assert by["BB"]["coverage"] == pytest.approx(0.0)
    total = by["TOTAL"]
    assert total["n_rows"] == 5 and total["n_covered"] == 2
    assert total["coverage"] == pytest.approx(2.0 / 5.0)
