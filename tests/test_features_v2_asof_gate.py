"""A1 (MED-2 A3 fix, VER-20261201-011): as-of trailing 1m-coverage gate.

Tests ``as_of_trailing_coverage_ok`` -- the PIT `coverage_mode="as_of_trailing"`
gate that replaces the full-year ``(secid, year)`` coverage gate. The gate must:
- use ONLY bars with ``begin < decision_utc_time`` of days ``<= D-1`` (a bar of
  day ``D`` or later, or at/after the cutoff of ``D-1``, is never counted);
- use the contract's own completed front days ``(D-window, D)`` as denominator;
- pass an empty window (the contract's first front day) -- no evidence penalty;
- keep ``coverage_mode="legacy"`` as default (byte-identical F2/v1b repeat).

Also one integration check through ``build_features_for_contract``: an as-of
gate FAIL keeps the row with ``intraday_na=True`` and G4-NaN (population kept).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.features_v2 import (
    FeatureV2Config,
    as_of_trailing_coverage_ok,
    build_features_for_contract,
)

DECISION = "16:05"  # UTC, matches labels_v2 decision_ts

_FAMILY_SI = {"asset": "Si", "cluster": "currency", "mpp": 1.0, "fee": 3.88}


def _front_days(n: int = 12, start: str = "2026-01-02") -> np.ndarray:
    return pd.bdate_range(start=start, periods=n).normalize().to_numpy(
        dtype="datetime64[ns]")


def _bars_for(present_bfr: dict, after_cutoff: dict | None = None,
              base: float = 100.0) -> pd.DataFrame:
    """1m bars: one <16:05 bar per day in ``present_bfr``, plus one
    ``after_cutoff`` (>=16:05) bar per day in ``after_cutoff``."""
    rows: list[dict] = []
    for day, price in (present_bfr or {}).items():
        begin = pd.Timestamp(day).normalize().tz_localize("UTC") + pd.Timedelta(hours=10)
        rows.append({"begin": begin, "open": price, "high": price, "low": price,
                     "close": price, "volume": 10.0})
    for day, price in (after_cutoff or {}).items():
        begin = pd.Timestamp(day).normalize().tz_localize("UTC") + pd.Timedelta(hours=17)
        rows.append({"begin": begin, "open": price, "high": price, "low": price,
                     "close": price, "volume": 10.0})
    return pd.DataFrame(rows, columns=["begin", "open", "high", "low", "close", "volume"])


def _day(ts: str) -> str:
    return str(pd.Timestamp(ts).normalize().date())


# ---------------------------------------------------------------------------
# config defaults
# ---------------------------------------------------------------------------


def test_config_defaults_legacy_mode():
    cfg = FeatureV2Config()
    assert cfg.coverage_mode == "legacy"
    assert cfg.coverage_trailing_days == 168
    assert 0.95 == cfg.coverage_min


# ---------------------------------------------------------------------------
# PIT usage
# ---------------------------------------------------------------------------


def test_no_future_or_cutoff_inflation():
    front = _front_days(10)  # 2026-01-02..2026-01-15 (10 business days)
    d_str = [_day(x) for x in front]
    # Decision day = d8. Window (window=3) = d5, d6, d7. All 3 have a <16:05 bar
    # EXCEPT d7 which has ONLY an evening (17:00) bar -- it must NOT count.
    present = {d_str[5]: 101.0, d_str[6]: 102.0, d_str[4]: 100.0}
    after = {d_str[7]: 103.0}  # evening-only on the last window day
    bars = _bars_for(present, after)
    ok = as_of_trailing_coverage_ok([front[8]], front, bars, window=3,
                                    coverage_min=0.95, decision_utc_time=DECISION)
    assert bool(ok[0]) is False  # 2/3 = 0.666 < 0.95 (evening bar not counted)

    # Adding a <16:05 bar on a FUTURE day (d9, > decision) and an on-day (d8)
    # 16:10 bar must NOT inflate the decision for d8 either.
    bars2 = _bars_for({**present, d_str[9]: 104.0}, {**after, d_str[8]: 104.0})
    ok2 = as_of_trailing_coverage_ok([front[8]], front, bars2, window=3,
                                     coverage_min=0.95, decision_utc_time=DECISION)
    assert bool(ok2[0]) is False


def test_full_window_passes():
    front = _front_days(10)
    d_str = [_day(x) for x in front]
    present = {d_str[i]: 100.0 + i for i in range(9)}  # d0..d8 all present
    ok = as_of_trailing_coverage_ok([front[8]], front, _bars_for(present),
                                    window=3, coverage_min=0.95,
                                    decision_utc_time=DECISION)
    assert bool(ok[0]) is True


def test_first_front_day_empty_window_passes():
    front = _front_days(5)
    # no bars at all -> coverage 0, but the empty window (first front day) must
    # pass (no evidence penalty at contract tenure start).
    ok = as_of_trailing_coverage_ok([front[0]], front, None, window=168,
                                    coverage_min=0.95, decision_utc_time=DECISION)
    assert bool(ok[0]) is True


def test_no_bars_fails_after_first_day():
    front = _front_days(5)
    ok = as_of_trailing_coverage_ok([front[2]], front, None, window=168,
                                    coverage_min=0.95, decision_utc_time=DECISION)
    assert bool(ok[0]) is False


def test_window_larger_than_history_uses_available():
    front = _front_days(6)
    d_str = [_day(x) for x in front]
    present = {d_str[i]: 100.0 for i in range(5)}  # d0..d4 present
    ok = as_of_trailing_coverage_ok([front[5]], front, _bars_for(present),
                                    window=168, coverage_min=0.95,
                                    decision_utc_time=DECISION)
    assert bool(ok[0]) is True  # 5/5 available front days present


def test_alignment_and_type():
    front = _front_days(6)
    d_str = [_day(x) for x in front]
    days = np.array([front[3], front[4]], dtype="datetime64[ns]")
    present = {d_str[i]: 100.0 for i in range(5)}
    ok = as_of_trailing_coverage_ok(days, front, _bars_for(present), window=2,
                                    coverage_min=0.95, decision_utc_time=DECISION)
    assert ok.dtype == bool and ok.shape == (2,)
    assert bool(ok[0]) is True and bool(ok[1]) is True


def test_front_days_required():
    with pytest.raises(ValueError):
        as_of_trailing_coverage_ok([pd.Timestamp("2026-01-03")], np.array([]),
                                   None, window=3)


# ---------------------------------------------------------------------------
# integration through build_features_for_contract
# ---------------------------------------------------------------------------


def _make_integration_inputs():
    daily_days = pd.bdate_range(start="2025-12-01", periods=80).normalize()
    rng = np.random.default_rng(7)
    close = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.006, len(daily_days)))
    op = close * (1.0 + rng.normal(0.0, 0.002, len(daily_days)))
    hi = np.maximum(op, close) * 1.005
    lo = np.minimum(op, close) * 0.995
    daily = pd.DataFrame({"TRADEDATE": daily_days, "OPEN": op, "HIGH": hi,
                          "LOW": lo, "CLOSE": close,
                          "VOLUME": rng.uniform(50, 300, len(daily_days))})
    from nn_robot.data.labels import atr_wilder
    d = daily.copy()
    d["TRADEDATE"] = pd.to_datetime(d["TRADEDATE"]).dt.normalize()
    d = d.dropna(subset=["TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE"])
    d = d[d["CLOSE"] != 0].sort_values("TRADEDATE").reset_index(drop=True)
    atr = atr_wilder(d, 14)
    day_D = daily_days[55]
    labels = pd.DataFrame({
        "day": [day_D],
        "decision_ts": [pd.Timestamp(day_D).tz_localize("UTC") + pd.Timedelta(hours=16, minutes=5)],
        "contract_id": ["SiZ6"],
        "side": [np.int8(1)],
        "entry": [100.0], "sl": [98.0], "tp": [104.0],
        "y": [np.int8(0)],
        "barrier": ["time"], "is_timeout": [True], "is_gap_sl": [False],
        "fill_price": [100.0], "r_multiple": [2.0],
        "atr_pct": [float(atr["atr_pct"].iloc[pos]) for pos in [54]],
        "t1_ts": [pd.Timestamp(day_D).tz_localize("UTC")],
        "k_sl": [1.5], "k_tp": [3.0], "h": [7],
    })
    front_days = daily_days.to_numpy(dtype="datetime64[ns]")
    return daily, labels, front_days


def test_integration_asof_gate_fail_nans_g4_and_keeps_row():
    daily, labels, front_days = _make_integration_inputs()
    day_D = pd.Timestamp(labels["day"].iloc[0])
    pos = int(np.flatnonzero(front_days == day_D)[0])  # D within front_days
    # only 2 of the trailing-3 front days have a <16:05 bar -> gate FAIL
    present = {str(front_days[pos - 3].astype("datetime64[D]")): 101.0,
               str(front_days[pos - 2].astype("datetime64[D]")): 102.0}
    after = {str(front_days[pos - 1].astype("datetime64[D]")): 103.0}
    bars = _bars_for(present, after)
    cov_ok = as_of_trailing_coverage_ok(labels["day"], front_days, bars,
                                        window=3, coverage_min=0.95,
                                        decision_utc_time=DECISION)
    assert bool(cov_ok[0]) is False
    front_slice = pd.DataFrame({
        "days_to_expiry": [30.0],
        "is_roll_window": [False],
        "front_switch": [False],
    }, index=pd.DatetimeIndex([day_D]))
    cfg = FeatureV2Config(include_intraday=True, min_intraday_minutes=30)
    out = build_features_for_contract(daily, labels, front_slice, _FAMILY_SI,
                                      None, cfg=cfg, intraday=bars,
                                      coverage_ok=cov_ok)
    assert len(out) == 1                     # row kept (never dropped by gate)
    assert bool(out["intraday_na"].iloc[0]) is True
    for col in ("intraday_ret", "intraday_range", "intraday_vwap_dev"):
        assert np.isnan(out[col].iloc[0]), col


def test_integration_asof_gate_pass_computes_g4():
    daily, labels, front_days = _make_integration_inputs()
    day_D = pd.Timestamp(labels["day"].iloc[0])
    pos = int(np.flatnonzero(front_days == day_D)[0])  # D within front_days
    # all trailing-3 front days have a <16:05 bar -> gate PASS
    present = {str(front_days[i].astype("datetime64[D]")): 101.0 + i
               for i in range(pos - 3, pos)}
    present[str(day_D.date())] = 104.0  # day D's own <16:05 bar (G4 intraday)
    bars = _bars_for(present)
    cov_ok = as_of_trailing_coverage_ok(labels["day"], front_days, bars,
                                        window=3, coverage_min=0.95,
                                        decision_utc_time=DECISION)
    assert bool(cov_ok[0]) is True
    front_slice = pd.DataFrame({
        "days_to_expiry": [30.0],
        "is_roll_window": [False],
        "front_switch": [False],
    }, index=pd.DatetimeIndex([day_D]))
    cfg = FeatureV2Config(include_intraday=True, min_intraday_minutes=1)
    out = build_features_for_contract(daily, labels, front_slice, _FAMILY_SI,
                                      None, cfg=cfg, intraday=bars,
                                      coverage_ok=cov_ok)
    assert bool(out["intraday_na"].iloc[0]) is False
    assert out["intraday_count"].iloc[0] == 1  # 1 bar <16:05 on the decision day
