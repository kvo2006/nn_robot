"""Tests for the I1 Q_* 1m structural feature block (ADR-0024).

Pure-function coverage: windowing/PIT, determinism, thin-day NaN, and the
directional sanity of a representative subset of the 17 formulas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.features_q import (
    QConfig,
    Q_FEATURES,
    attach_q_to_grid,
    per_day_q_frame,
    q_features_from_window,
)

N_FEATURES = len(Q_FEATURES)


def _bars(rows: list[tuple[str, float, float]]) -> pd.DataFrame:
    """Build a 1m bars frame: (begin_utc_iso, open=close, volume)."""
    recs = []
    for iso, px, vol in rows:
        recs.append({"begin": pd.Timestamp(iso, tz="UTC"),
                     "open": px, "high": px * 1.002, "low": px * 0.998,
                     "close": px, "volume": vol})
    return pd.DataFrame(recs)


def _rising_series(n_bars: int = 80) -> pd.DataFrame:
    """n_bars consecutive 1m bars starting 06:00 UTC; price +0.1% per bar."""
    base = pd.Timestamp("2026-11-30 06:00", tz="UTC")
    rows = [((base + pd.Timedelta(minutes=i)).isoformat(),
             1.0 * (1.001 ** i), 100 + (i % 7)) for i in range(n_bars)]
    return _bars(rows)


def test_q_config_defaults():
    cfg = QConfig()
    assert cfg.decision_utc_time == "16:05"
    assert cfg.min_bars_for_features == 30
    assert cfg.window_bars == 30
    assert len(Q_FEATURES) == 17
    assert len(set(Q_FEATURES)) == 17


def test_q_features_thin_day_all_nan():
    cfg = QConfig()
    bars = _rising_series(29)  # 29 bars < min_bars=30
    feats = q_features_from_window(
        bars["open"], bars["high"], bars["low"], bars["close"],
        bars["volume"], np.arange(29, dtype=np.int64) * 60 * 10**9, cfg)
    assert set(feats) == set(Q_FEATURES)
    assert all(np.isnan(v) for v in feats.values())


def test_q_features_determinism():
    cfg = QConfig()
    bars = _rising_series(80)
    boff = np.arange(80, dtype=np.int64) * 60 * 10**9
    a = q_features_from_window(
        bars["open"], bars["high"], bars["low"], bars["close"],
        bars["volume"], boff, cfg)
    b = q_features_from_window(
        bars["open"], bars["high"], bars["low"], bars["close"],
        bars["volume"], boff, cfg)
    for k in Q_FEATURES:
        # equal including the NaN positions (deterministic byte-level)
        assert a[k] == b[k] or (np.isnan(a[k]) and np.isnan(b[k])), k


def test_q_features_trend_structure():
    """A persistent upward drift => positive normalized drift and max-run-up,
    small drawdown; skew must be finite."""
    cfg = QConfig()
    bars = _rising_series(80)
    boff = np.arange(80, dtype=np.int64) * 60 * 10**9
    f = q_features_from_window(
        bars["open"], bars["high"], bars["low"], bars["close"],
        bars["volume"], boff, cfg)
    assert f["q_drift_z"] > 0.0
    assert f["q_max_run_up"] > 0.0
    assert f["q_max_run_dn"] < f["q_max_run_up"]
    assert np.isfinite(f["q_ret_skew"])
    assert np.isfinite(f["q_ret_kurtosis"])
    assert 0.0 <= f["q_up_vol_share"] <= 1.0
    assert 0.0 <= f["q_rv_first30_share"] <= 1.0
    assert 0.0 <= f["q_rv_last30_share"] <= 1.0


def test_q_features_volume_concentration():
    """90% of volume in the first bars -> high Herfindahl + first30 share ~ 0.9."""
    cfg = QConfig()
    rows = []
    base = pd.Timestamp("2026-11-30 06:00", tz="UTC")
    for i in range(80):
        px = 100.0 + i * 0.05
        vol = 900.0 if i < 8 else 100.0 / 72.0 + 0.001
        rows.append(((base + pd.Timedelta(minutes=i)).isoformat(), px, vol))
    bars = _bars(rows)
    boff = np.arange(80, dtype=np.int64) * 60 * 10**9
    f = q_features_from_window(
        bars["open"], bars["high"], bars["low"], bars["close"],
        bars["volume"], boff, cfg)
    assert f["q_vol_hhi"] > 0.10, f["q_vol_hhi"]
    assert f["q_vol_first30_share"] >= 0.8, f["q_vol_first30_share"]


def test_q_wick_top_share():
    """Symmetric-wick bars (0.998/1.002 around open) => top wick ~ 0.5."""
    cfg = QConfig()
    base = pd.Timestamp("2026-11-30 06:00", tz="UTC")
    rows = [((base + pd.Timedelta(minutes=i)).isoformat(),
             100.0 + i * 0.01, 100.0) for i in range(80)]
    bars = _bars(rows)
    boff = np.arange(80, dtype=np.int64) * 60 * 10**9
    f = q_features_from_window(
        bars["open"], bars["high"], bars["low"], bars["close"],
        bars["volume"], boff, cfg)
    assert 0.4 < f["q_wick_top_share"] < 0.6, f["q_wick_top_share"]


def test_per_day_q_frame_pit_window():
    """Bars are grouped by UTC civil day; a bar with begin exactly at 16:05 UTC
    is NOT in the day-D window (strict PIT < decision)."""
    cfg = QConfig()
    base = pd.Timestamp("2026-11-30 06:00", tz="UTC")
    rows = [((base + pd.Timedelta(minutes=i)).isoformat(),
             100.0 + i * 0.01, 10.0) for i in range(60)]
    rows.append(("2026-11-30 16:05:00", 999.0, 10.0))  # excluded sentinel
    bars = _bars(rows)
    frame = per_day_q_frame(bars, cfg)
    assert len(frame) == 1
    assert int(frame.iloc[0]["n_bars"]) == 60
    # thin day (2 bars only) produces no row
    thin = _bars([("2026-11-30 15:05:00", 100.0, 10.0),
                  ("2026-11-30 16:04:00", 101.0, 10.0)])
    assert len(per_day_q_frame(thin, cfg)) == 0


def test_attach_q_to_grid_alignment():
    cfg = QConfig()
    bars = _rising_series(80)
    base = pd.Timestamp("2026-11-30 06:00", tz="UTC")
    d1 = base.normalize()
    frame = per_day_q_frame(bars, cfg)  # one day row at d1
    keys = pd.DataFrame({
        "contract_id": ["SiZ6", "SiZ6", "SFZ6"],
        "day": [d1 - pd.Timedelta(days=1), d1, d1],
    })
    out = attach_q_to_grid(keys, frame, cfg)
    assert len(out) == 3
    # absent day -> all-NaN features
    assert out.loc[0, Q_FEATURES].isna().all()
    # present day -> the trend feature is finite and equals the frame value
    assert out.loc[1, "q_drift_z"] == frame.iloc[0]["q_drift_z"]
    assert pd.notna(out.loc[1, "q_drift_z"])
    # same day for SFZ6 (different contract) still aligns on the day row
    assert out.loc[2, "q_drift_z"] == frame.iloc[0]["q_drift_z"]
    assert out["contract_id"].tolist() == ["SiZ6", "SiZ6", "SFZ6"]
