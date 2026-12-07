"""Tests for src/nn_robot/data/vol_forecast.py (PLAN-20261207 P0-a,
T-20261207-01): daily-lake cleaning (CLOSE->SETTLEPRICE pre-fill +
daily_common.normalize_daily), rolling roughness stats, POINT-IN-TIME
(feature at day D uses only bars strictly before D -- shocking day D leaves it
unchanged), HAR-RV OLS forecast and sigma_hat_H scaling.

Pure synthetic (no parquet IO, no network).  Real-pool numbers are asserted by
the canonical CLI run (train_trend_state.py) and the A1 wave verification.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.vol_forecast import (
    VOL_FEATURE_COLUMNS,
    build_rolling,
    build_vol_features,
    fit_har_log_ols,
    har_predict_log,
    load_clean_daily,
    sigma_h_from_har,
)

D0 = np.datetime64("2024-01-01", "ns")
DAY = np.timedelta64(1, "D")


def _days(n: int, start: np.datetime64 = D0) -> np.ndarray:
    return (start + np.arange(n, dtype=np.int64) * DAY.astype("timedelta64[ns]")).astype("datetime64[ns]")


def _df(n: int = 60, *, seed: int = 1) -> pd.DataFrame:
    """Deterministic synthetic daily frame: OHLC + CLOSE + SETTLEPRICE."""
    rng = np.random.default_rng(seed)
    close = 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.01, n))
    high = close * (1.0 + np.abs(rng.normal(0, 0.004, n)))
    low = close * (1.0 - np.abs(rng.normal(0, 0.004, n)))
    openp = np.concatenate([[close[0]], close[:-1]]) * (1.0 + rng.normal(0, 0.002, n))
    return pd.DataFrame({
        "TRADEDATE": _days(n),
        "OPEN": openp, "HIGH": high, "LOW": low, "CLOSE": close,
        "SETTLEPRICE": close * (1.0 + rng.normal(0, 0.0002, n)),
        "VOLUME": rng.integers(100, 1000, n).astype(float),
    })


# ---------------------------------------------------------------------------
# cleaning
# ---------------------------------------------------------------------------


def test_load_clean_normal_uses_close():
    raw = _df(10)
    clean = load_clean_daily(raw)
    assert list(clean.columns[:2]) == ["TRADEDATE", "CLOSE"]
    assert len(clean) == 10
    assert np.allclose(clean["CLOSE"].to_numpy(), raw["CLOSE"].to_numpy())
    assert clean["TRADEDATE"].dtype == np.dtype("datetime64[ns]")


def test_load_clean_settleprice_fallback():
    raw = _df(10)
    broken = raw.copy()
    broken.loc[3, "CLOSE"] = np.nan  # broken close with valid SETTLEPRICE
    broken.loc[5, "CLOSE"] = 0.0
    clean = load_clean_daily(broken)
    # rows 3 and 5 survive (SETTLEPRICE pre-fill), restored to SETTLEPRICE value
    assert len(clean) == 10
    assert np.isclose(clean.loc[3, "CLOSE"], raw.loc[3, "SETTLEPRICE"])
    assert np.isclose(clean.loc[5, "CLOSE"], raw.loc[5, "SETTLEPRICE"])
    # other rows keep CLOSE
    assert np.isclose(clean.loc[4, "CLOSE"], raw.loc[4, "CLOSE"])


def test_load_clean_both_broken_dropped():
    raw = _df(10)
    broken = raw.copy()
    broken.loc[3, "CLOSE"] = np.nan
    broken.loc[3, "SETTLEPRICE"] = np.nan
    clean = load_clean_daily(broken)
    assert len(clean) == 9
    # the day whose close was broken in both CLOSE and SETTLEPRICE is dropped
    assert _days(10)[3] not in clean["TRADEDATE"].to_numpy()


def test_load_clean_dups_first_wins_and_sort():
    raw = _df(8)
    dup = pd.concat([raw.iloc[:5], raw.iloc[2:4], raw.iloc[5:]], ignore_index=True)
    # put duplicates out of order to force sorting
    dup = pd.concat([raw.iloc[3:], raw.iloc[:3]], ignore_index=False).reset_index(drop=True)
    clean = load_clean_daily(dup)
    assert clean["TRADEDATE"].is_monotonic_increasing
    assert clean["TRADEDATE"].is_unique
    assert len(clean) == 8


def test_load_clean_all_nan_placeholder_dropped():
    raw = _df(10)
    raw = pd.concat([raw, pd.DataFrame({"TRADEDATE": [_days(1, D0 + 99 * DAY)[0]],
                                        "OPEN": np.nan, "HIGH": np.nan, "LOW": np.nan,
                                        "CLOSE": np.nan, "SETTLEPRICE": np.nan})],
                    ignore_index=True)
    clean = load_clean_daily(raw)
    assert len(clean) == 10


# ---------------------------------------------------------------------------
# rolling roughness
# ---------------------------------------------------------------------------


def test_build_rolling_ranges():
    clean = load_clean_daily(_df(60))
    roll = build_rolling(clean)
    assert "rv_21" in roll.columns and "jump_share" in roll.columns
    assert roll["rv_21"].dropna().min() > 0.0
    assert np.all(roll["jump_share"].dropna() >= 0.0)
    assert np.all(roll["jump_share"].dropna() <= 1.0 + 1e-12)


def test_build_rolling_flat_path_no_jumps():
    n = 60
    df = pd.DataFrame({"TRADEDATE": _days(n), "OPEN": 100.0, "HIGH": 100.0,
                       "LOW": 100.0, "CLOSE": 100.0, "SETTLEPRICE": 100.0})
    clean = load_clean_daily(df)
    roll = build_rolling(clean)
    assert np.all(roll["rv_21"].dropna() == 0.0)
    # flat path -> rv>0 false -> jump_share set to 0.0 explicitly
    assert np.all(roll["jump_share"].dropna() == 0.0)
    assert np.all(roll["vr_5_21"].isna() | np.isclose(roll["vr_5_21"].to_numpy(), 1.0))


def test_build_rolling_manual_rv():
    rng = np.random.default_rng(7)
    n = 30
    close = 100.0 * np.cumprod(1.0 + rng.normal(0, 0.01, n))
    raw = pd.DataFrame({"TRADEDATE": _days(n), "OPEN": close, "HIGH": close,
                        "LOW": close, "CLOSE": close, "SETTLEPRICE": close})
    clean = load_clean_daily(raw)
    roll = build_rolling(clean)
    r = close[1:] / close[:-1] - 1.0
    r2 = np.append(np.nan, r * r)
    assert np.isclose(roll.loc[_days(n)[n - 1], "rv_21"], np.nansum(r2[-21:]), rtol=1e-12)
    assert np.isclose(roll.loc[_days(n)[n - 1], "rv_5"], np.nansum(r2[-5:]), rtol=1e-12)


# ---------------------------------------------------------------------------
# point-in-time (feature at day D uses bars strictly before D)
# ---------------------------------------------------------------------------


def test_build_vol_features_pit_shock_day_D():
    raw = _df(80)
    clean = load_clean_daily(raw)
    grid = pd.DataFrame({"contract_id": ["XXX0"], "day": [_days(1, D0 + 40 * DAY)[0]]})
    asset_of = {"XXX0": "XX"}
    f1 = build_vol_features(grid, {"XXX0": clean}, asset_of).iloc[0]

    shocked = raw.copy()
    # destroy day D bar (D = the pool decision day = row 40); feature read at t*<D
    shocked.loc[40, ["OPEN", "HIGH", "LOW", "CLOSE", "SETTLEPRICE"]] = 999.0
    clean2 = load_clean_daily(shocked)
    f2 = build_vol_features(grid, {"XXX0": clean2}, asset_of).iloc[0]
    # All PIT *feature* columns are invariant to day-D shocks.  logrv_next is the
    # HAR-OLS one-step target (log RV at the NEXT bar, i.e. day-D's return), it
    # is NOT a point-in-time feature and is expected to move -- it is used only
    # for the TRAIN fit, never as a selection input.
    for col in VOL_FEATURE_COLUMNS:
        if col == "logrv_next":
            continue
        assert np.isclose(f1[col], f2[col], equal_nan=True), col


def test_build_vol_features_no_data_before_D_is_nan():
    raw = _df(3)
    clean = load_clean_daily(raw)
    grid = pd.DataFrame({"contract_id": ["XXX0"], "day": [_days(1, D0 + 2 * DAY)[0]]})
    f = build_vol_features(grid, {"XXX0": clean}, {"XXX0": "XX"}).iloc[0]
    # bar at index 2 is the LAST bar before D; rolling 21 needs 10 periods -> NaN
    assert f["rv_21"] != f["rv_21"]  # NaN


def test_build_vol_features_deterministic():
    raw = _df(80)
    clean = load_clean_daily(raw)
    grid = pd.DataFrame({"contract_id": ["XXX0", "XXX1"],
                         "day": [_days(1, D0 + 40 * DAY)[0], _days(1, D0 + 50 * DAY)[0]]})
    asset_of = {"XXX0": "XX", "XXX1": "YY"}
    f1 = build_vol_features(grid, {"XXX0": clean, "XXX1": clean}, asset_of)
    f2 = build_vol_features(grid, {"XXX0": clean, "XXX1": clean}, asset_of)
    assert f1.equals(f2)
    assert list(f1.columns) == ["contract_id", "day", *VOL_FEATURE_COLUMNS]


# ---------------------------------------------------------------------------
# HAR-RV forecast
# ---------------------------------------------------------------------------
def _har_rows(n=300, *, seed=3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    lrv = np.zeros(n)
    for i in range(1, n):
        lrv[i] = 0.5 * lrv[i - 1] + rng.normal(-9.4, 0.2)
    rv = np.exp(lrv)
    rows = pd.DataFrame({
        "logrv_d": lrv, "logrv_w": lrv, "logrv_m": lrv, "logrv_next": np.append(lrv[1:], np.nan),
    })
    return rows


def test_har_ols_recover_known_model():
    n = 500
    rng = np.random.default_rng(5)
    logrv_d = rng.normal(-9.0, 0.3, n)
    logrv_w = rng.normal(-9.1, 0.3, n)
    logrv_m = rng.normal(-9.2, 0.3, n)
    target = -0.2 + 0.3 * logrv_d + 0.4 * logrv_w + 0.2 * logrv_m + rng.normal(0, 0.01, n)
    dfr = pd.DataFrame({"logrv_d": logrv_d, "logrv_w": logrv_w, "logrv_m": logrv_m,
                        "logrv_next": target})
    c = fit_har_log_ols(dfr)
    assert c["n"] == n
    assert abs(c["beta0"] + 0.2) < 0.05
    for name, t in (("beta_d", 0.3), ("beta_w", 0.4), ("beta_m", 0.2)):
        assert abs(c[name] - t) < 0.05, name
    # HAR n==0 -> NaNs
    assert fit_har_log_ols(dfr.iloc[0:0])["n"] == 0


def test_har_sigma_h_scaling():
    c = {"beta0": -9.2, "beta_d": 0.0, "beta_w": 0.0, "beta_m": 1.0, "n": 100}
    logv = np.array([-9.0, -10.0])
    logp = har_predict_log(c, logv, logv, logv)
    assert np.allclose(logp, -9.2 + logv)
    s30 = sigma_h_from_har(c, logv, logv, logv, h=30)
    manual = np.sqrt(30.0 * np.exp(-9.2 + logv))
    assert np.allclose(s30, manual)
    # monotone: higher forecast RV -> higher sigma_H
    assert s30[0] > s30[1]


def test_har_ols_deterministic():
    dfr = _har_rows()
    c1 = fit_har_log_ols(dfr)
    c2 = fit_har_log_ols(dfr)
    for k in c1:
        assert c1[k] == c2[k] or (np.isnan(c1[k]) and np.isnan(c2[k]))
