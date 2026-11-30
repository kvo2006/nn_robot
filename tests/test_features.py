"""Tests for ``nn_robot.data.features`` (features.md §3, §4, §11).

Synthetic fixtures only -- no network, no tokens. Golden tests re-implement the
formulas by hand on the fixture arrays; the no-lookahead tests shock the
decision bar / decision-day daily bar and assert that *no* feature changes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from pandas.testing import assert_frame_equal

from nn_robot.data.features import (
    DATASET_COLUMNS,
    FEATURE_NAMES,
    FeatureConfig,
    build_features_for_contract,
)

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Shared synthetic fixtures (also imported by test_dataset.py)
# ---------------------------------------------------------------------------


def make_daily(
    n_days: int = 30,
    base_close: float = 100.0,
    step: float = 1.0,
    volume_base: float = 1000.0,
    volume_step: float = 25.0,
    oi_base: float = 100.0,
) -> tuple[pd.DataFrame, list[pd.Timestamp]]:
    """Deterministic ISS-style daily bars; returns (daily_df, day timestamps)."""
    days = list(pd.bdate_range("2026-01-01", periods=n_days, tz="UTC"))
    rows = []
    for k, d in enumerate(days):
        close = base_close + step * k
        rows.append({
            "TRADEDATE": d.normalize().tz_localize(None),
            "OPEN": close - 0.5,
            "HIGH": close + 1.0,
            "LOW": close - 1.0,
            "CLOSE": close,
            "VOLUME": volume_base + volume_step * k,
            "OPENPOSITION": oi_base + k,
        })
    return pd.DataFrame(rows), days


def session_candles(day: pd.Timestamp) -> pd.DataFrame:
    """Six 1m bars on ``day`` (09:00..09:05); the last one is the decision bar."""
    bars = [
        {"begin": day + pd.Timedelta(hours=9, minutes=0), "open": 130.0, "high": 131.0,
         "low": 129.0, "close": 130.0, "volume": 10.0, "value": 1300.0},
        {"begin": day + pd.Timedelta(hours=9, minutes=1), "open": 130.0, "high": 132.0,
         "low": 129.5, "close": 131.0, "volume": 20.0, "value": 2620.0},
        {"begin": day + pd.Timedelta(hours=9, minutes=2), "open": 131.0, "high": 133.0,
         "low": 130.0, "close": 132.0, "volume": 30.0, "value": 3960.0},
        {"begin": day + pd.Timedelta(hours=9, minutes=3), "open": 132.0, "high": 134.0,
         "low": 131.0, "close": 133.0, "volume": 40.0, "value": 5320.0},
        {"begin": day + pd.Timedelta(hours=9, minutes=4), "open": 133.0, "high": 135.0,
         "low": 132.0, "close": 134.0, "volume": 50.0, "value": 6700.0},
        {"begin": day + pd.Timedelta(hours=9, minutes=5), "open": 134.0, "high": 136.0,
         "low": 133.0, "close": 135.0, "volume": 60.0, "value": 8100.0},
    ]
    return pd.DataFrame(bars)


def make_label(t0: pd.Timestamp, secid: str = "TEST", y: int = 0,
               atr_pct: float = 0.02, atr_na: bool = False) -> pd.DataFrame:
    """One label row (labeling schema §7 + secid/atr_na)."""
    return pd.DataFrame([{
        "secid": secid, "t0": t0, "t1": t0 + pd.Timedelta(days=1),
        "side": 1, "y": y, "barrier": "time", "is_timeout": True, "gap_sl": False,
        "atr_pct": atr_pct, "atr_na": atr_na,
    }])


META = {"secid": "TEST", "cluster": "currency", "money_per_point": 1.0,
        "go": 1000.0, "buy_sell_fee": 1.5}

TWO_CONTRACTS_META = {
    "A": dict(META, secid="A", cluster="currency"),
    "B": dict(META, secid="B", cluster="stock"),
}


def decision_day(n_days: int = 30) -> pd.Timestamp:
    return list(pd.bdate_range("2026-01-01", periods=n_days, tz="UTC"))[-1]


def build_golden_cfg() -> FeatureConfig:
    return FeatureConfig()


# ---------------------------------------------------------------------------
# Golden values (spec §11)
# ---------------------------------------------------------------------------


def test_golden_manual_recalculation() -> None:
    daily, days = make_daily(30)
    day_d = days[-1]
    candles = session_candles(day_d)
    label = make_label(day_d + pd.Timedelta(hours=9, minutes=5))  # decision bar 09:05
    out = build_features_for_contract(label, candles, daily, META, config=build_golden_cfg())
    assert len(out) == 1
    row = out.iloc[0]

    closes = [100.0 + k for k in range(30)]
    # ret_1 = close[28]/close[27]-1, ret_5 = close[28]/close[23]-1
    assert row["ret_1"] == pytest.approx(closes[28] / closes[27] - 1.0)
    assert row["ret_5"] == pytest.approx(closes[28] / closes[23] - 1.0)
    # gap_d0 = OPEN[D]/close[D-1]-1
    open_d = float(daily.loc[daily["TRADEDATE"] == days[-1].normalize().tz_localize(None), "OPEN"].iloc[0])
    assert row["gap_d0"] == pytest.approx(open_d / closes[28] - 1.0)
    # intra_ret_d0 = close[L]/open[B0]-1  (L=09:04/bar4, B0=09:00/bar0)
    assert row["intra_ret_d0"] == pytest.approx(134.0 / 130.0 - 1.0)
    # vwap_dev_d0 = close[L]/VWAP - 1, VWAP = Σvalue/Σvolume over bars 0..4
    vwap = (1300.0 + 2620.0 + 3960.0 + 5320.0 + 6700.0) / (10 + 20 + 30 + 40 + 50)
    assert row["vwap_dev_d0"] == pytest.approx(134.0 / vwap - 1.0)
    # auxiliary PIT-completeness fields
    assert int(row["n_daily_closed"]) == 29
    assert int(row["n_bars_d0"]) == 5
    assert row["time_since_open_min"] == pytest.approx(4.0)
    # long windows without enough history are NaN, not errors
    assert np.isnan(row["ret_60"])
    assert np.isnan(row["vol_1m_5d"])


def test_column_order_is_exact_schema() -> None:
    daily, days = make_daily(30)
    day_d = days[-1]
    out = build_features_for_contract(
        make_label(day_d + pd.Timedelta(hours=9, minutes=5)),
        session_candles(day_d), daily, META, config=build_golden_cfg(),
    )
    assert out.columns.tolist() == DATASET_COLUMNS


# ---------------------------------------------------------------------------
# No-lookahead (spec §4, §11)
# ---------------------------------------------------------------------------


def _build(n_days: int = 70, **kwargs) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp,
                                                 pd.DataFrame, pd.DataFrame]:
    """Standard 70-day fixture with decision bar on the last day at 09:05.

    Returns ``(label, day_d, day_prev, candles, daily)`` where ``day_prev`` is
    the last completed trading day before ``day_d`` (daily index ``D-1``).
    """
    daily, days = make_daily(n_days)
    day_d = days[-1]
    day_prev = days[-2]
    candles = session_candles(day_d)
    label = make_label(day_d + pd.Timedelta(hours=9, minutes=5))
    return label, day_d, day_prev, candles, daily


def _features(label, candles, daily, cfg=None) -> pd.DataFrame:
    return build_features_for_contract(label, candles, daily, META,
                                       config=cfg or build_golden_cfg())


def _changed_feature_set(base: pd.DataFrame, shocked: pd.DataFrame) -> set[str]:
    changed = set()
    for col in FEATURE_NAMES:
        a = base[col].to_numpy(dtype=float)
        b = shocked[col].to_numpy(dtype=float)
        same = np.all((np.isnan(a) & np.isnan(b)) | (a == b))
        if not same:
            changed.add(col)
    return changed


def test_no_lookahead_shock_decision_bar_close() -> None:
    """Changing the decision bar's close must change zero features (spec §4)."""
    label, day_d, _prev, candles, daily = _build()
    base = _features(label, candles, daily)

    shocked = candles.copy()
    shocked.loc[shocked["begin"] == label["t0"].iloc[0], "close"] = 999.0
    rebuilt = _features(label, shocked, daily)

    assert _changed_feature_set(base, rebuilt) == set()
    assert_frame_equal(base, rebuilt)


def test_no_lookahead_shock_decision_day_daily_close() -> None:
    """Changing daily CLOSE of day D must change zero features (spec §4).

    Only OPEN[D] is legitimately known at t0; CLOSE[D] is never read.
    """
    label, day_d, _prev, candles, daily = _build()
    base = _features(label, candles, daily)

    shocked = daily.copy()
    row = shocked["TRADEDATE"] == day_d.normalize().tz_localize(None)
    shocked.loc[row, "CLOSE"] = 999.0
    rebuilt = _features(label, candles, shocked)

    assert _changed_feature_set(base, rebuilt) == set()
    assert_frame_equal(base, rebuilt)


def test_no_lookahead_close_prev_day_changes_exactly_daily_features() -> None:
    """Changing close[D-1] moves exactly the daily features that use it.

    Expected set (hand-derived): the return ratios, the daily-return vol
    windows, Garman-Klass, range and gap_d0. Parkinson (H/L only), volume/oi
    z-scores, atr_pct and all intraday features must stay put.
    """
    label, day_d, day_prev, candles, daily = _build(n_days=70)
    base = _features(label, candles, daily)

    shocked = daily.copy()
    row = shocked["TRADEDATE"] == day_prev.normalize().tz_localize(None)
    idx = np.flatnonzero(row.to_numpy())[0]
    shocked.loc[row, "CLOSE"] = float(daily["CLOSE"].iloc[idx]) * 1.5
    rebuilt = _features(label, candles, shocked)

    expected = {"ret_1", "ret_5", "ret_20", "ret_60",
                "vol_daily_5", "vol_daily_20",
                "garman_klass_5", "range_5", "gap_d0"}
    changed = _changed_feature_set(base, rebuilt)
    assert changed == expected, f"unexpected changed set: {changed}"


def test_no_lookahead_gap_depends_on_open_d_not_close_d() -> None:
    """gap_d0 uses OPEN[D] (known at t0); changing it moves only gap_d0."""
    label, day_d, _prev, candles, daily = _build(n_days=70)
    base = _features(label, candles, daily)

    shocked = daily.copy()
    row = shocked["TRADEDATE"] == day_d.normalize().tz_localize(None)
    idx = np.flatnonzero(row.to_numpy())[0]
    shocked.loc[row, "OPEN"] = float(daily["OPEN"].iloc[idx]) * 1.25
    rebuilt = _features(label, candles, shocked)

    assert _changed_feature_set(base, rebuilt) == {"gap_d0"}


# ---------------------------------------------------------------------------
# Missingness flags (§3.4) and incomplete windows
# ---------------------------------------------------------------------------

def test_vwap_degraded_to_zero_value_flags_na() -> None:
    """Σvalue==0 (ISS value column is all-zero in this RUN) -> NaN + flag."""
    daily, days = make_daily(30)
    day_d = days[-1]
    candles = session_candles(day_d)
    candles["value"] = 0.0  # the actual state of the frozen lake
    out = _features(make_label(day_d + pd.Timedelta(hours=9, minutes=5)), candles, daily)
    assert np.isnan(out["vwap_dev_d0"].iloc[0])
    assert bool(out["vwap_dev_na"].iloc[0])


def test_constant_volume_flags_vol_z() -> None:
    """Zero std of volume over 20 days -> standard score is undefined -> NaN+flag."""
    daily, days = make_daily(30, volume_base=1000.0, volume_step=0.0)  # constant volume
    day_d = days[-1]
    out = _features(make_label(day_d + pd.Timedelta(hours=9, minutes=5)),
                    session_candles(day_d), daily)
    assert np.isnan(out["vol_z_5"].iloc[0])
    assert bool(out["vol_z_na"].iloc[0])
    # oi still varies -> finite z, no flag
    assert not np.isnan(out["oi_z_5"].iloc[0])
    assert not bool(out["oi_z_na"].iloc[0])


def test_sufficient_history_gives_finite_vol_oi_z() -> None:
    daily, days = make_daily(70)  # volume_base 1000, step 25 --> finite std
    day_d = days[-1]
    out = _features(make_label(day_d + pd.Timedelta(hours=9, minutes=5)),
                    session_candles(day_d), daily)
    assert not np.isnan(out["vol_z_5"].iloc[0])
    assert not bool(out["vol_z_na"].iloc[0])


def test_no_daily_history_all_daily_features_nan() -> None:
    """A decision on the very first daily day has no completed prior day."""
    daily, days = make_daily(30)
    day0 = days[0]
    out = _features(make_label(day0 + pd.Timedelta(hours=9, minutes=5)),
                    session_candles(day0), daily)
    assert int(out["n_daily_closed"].iloc[0]) == 0
    for col in ("ret_1", "ret_5", "gap_d0", "vol_z_5", "oi_z_5", "cum_vol_ratio_d0"):
        assert np.isnan(out[col].iloc[0]), col


def test_first_bar_of_day_has_no_intraday_state() -> None:
    """Decision on the first bar of a session -> n_bars_d0==0 + NaN intraday."""
    daily, days = make_daily(30)
    day_d = days[-1]
    candles = session_candles(day_d)
    t0 = day_d + pd.Timedelta(hours=9, minutes=0)  # first bar of the day
    out = _features(make_label(t0), candles, daily)
    assert int(out["n_bars_d0"].iloc[0]) == 0
    for col in ("intra_ret_d0", "intra_vol_d0", "intra_range_d0", "vwap_dev_d0",
                "time_since_open_min", "cum_vol_ratio_d0"):
        assert np.isnan(out[col].iloc[0]), col


def test_missing_label_t0_raises() -> None:
    daily, days = make_daily(30)
    day_d = days[-1]
    label = make_label(day_d + pd.Timedelta(hours=9, minutes=5))
    label["t0"] = day_d + pd.Timedelta(hours=12, minutes=0)  # not a candle begin
    with pytest.raises(ValueError, match="t0 not found"):
        _features(label, session_candles(day_d), daily)


# ---------------------------------------------------------------------------
# Determinism and config consistency
# ---------------------------------------------------------------------------


def test_build_deterministic_byte_identical() -> None:
    daily, days = make_daily(70)
    day_d = days[-1]
    a = _features(make_label(day_d + pd.Timedelta(hours=9, minutes=5)), session_candles(day_d), daily)
    b = _features(make_label(day_d + pd.Timedelta(hours=9, minutes=5)), session_candles(day_d), daily)
    assert_frame_equal(a, b)


def test_config_defaults_match_yaml() -> None:
    cfg = FeatureConfig()
    raw = yaml.safe_load((ROOT / "configs" / "features.yaml").read_text(encoding="utf-8"))
    from_yaml = FeatureConfig.model_validate(raw)
    # structural sections of the module defaults must agree with the YAML;
    # ``inputs`` is deployment-specific and only populated by from_yaml.
    assert from_yaml.feature_windows.model_dump() == cfg.feature_windows.model_dump()
    assert from_yaml.liquidity_gate.model_dump() == cfg.liquidity_gate.model_dump()
    assert from_yaml.split.model_dump() == cfg.split.model_dump()
    assert from_yaml.weights.model_dump() == cfg.weights.model_dump()
    assert from_yaml.feature_set == cfg.feature_set == "F1"
    assert from_yaml.version == cfg.version == "v1"
    assert from_yaml.decision_time_utc == cfg.decision_time_utc == "15:55"
    assert from_yaml.liquidity_gate.min_bars_day_before_decision == 5
    assert from_yaml.liquidity_gate.min_daily_days == 1
    assert from_yaml.feature_windows.daily_returns == [1, 5, 20, 60]
    assert from_yaml.split.embargo_trading_days == 5
    # inputs read from the frozen run
    assert from_yaml.inputs.run_id == "RUN-20261128-211210-3fe426b"
    assert from_yaml.inputs.secids == [
        "SiZ6", "SRZ6", "GZZ6", "IMOEXF", "CNYRUBF", "USDRUBF",
    ]
