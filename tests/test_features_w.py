"""Tests for the W3 ``W_*`` global-macro block (PLAN-20261205 §W3, T-20261205-14).

Pure-function coverage: schema/config sanity, PIT (as-of strictly before D --
the day-D US close must never be used), return/z-score/rate-change formulas,
the VIX term slope, and byte-level determinism of the table builder.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.features_w import (
    W1MacroConfig,
    W_FEATURES,
    W_SCHEMA,
    build_w_table,
    day_macro_frame,
)

N_FEATURES = len(W_FEATURES)


def _macro(trading: list[tuple[str, float]]) -> pd.DataFrame:
    """Normalized macro frame: (TRADEDATE, CLOSE) on a trading-day calendar."""
    return pd.DataFrame({
        "TRADEDATE": pd.to_datetime([t[0] for t in trading]).normalize(),
        "CLOSE": [float(t[1]) for t in trading],
    })


def _grid(days: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "contract_id": ["SiZ6"] * len(days),
        "day": pd.to_datetime(days).normalize(),
    })


def test_w_config_defaults():
    cfg = W1MacroConfig()
    assert cfg.decision_utc_time == "15:45"
    assert tuple(cfg.ret_windows) == (21, 63)
    assert cfg.z_window == 252
    assert len(W_FEATURES) == 12
    assert len(set(W_FEATURES)) == 12
    assert W_SCHEMA == ["contract_id", "day", *W_FEATURES]


def test_build_w_table_alignment_and_pit_asof():
    """Rows == grid; a feature at decision D equals the value at the LAST macro
    day strictly before D (a day-D macro close is never consumed)."""
    cfg = W1MacroConfig()
    # 30 macro days rising ~1%/day ending before the decision day D
    mac_days = pd.date_range("2026-11-01", periods=30, freq="B")
    closes = [100.0 * (1.01 ** i) for i in range(30)]
    mac = pd.DataFrame({"TRADEDATE": mac_days, "CLOSE": closes})
    frames = {k: mac.copy() for k in
              ("spx", "brn", "wti", "dxy", "ust10", "gld", "hg", "vix")}
    # decision D = 2026-12-05: as-of macro day must be the last day < D
    grid = _grid(["2026-12-05"])
    out = build_w_table(grid, frames, cfg)
    assert len(out) == 1
    assert out.loc[0, "contract_id"] == "SiZ6"
    # r_21 at as-of day = ln(c[asof]/c[asof-21])
    assert np.isclose(out.loc[0, "w_spx_ret_21"], np.log(closes[-1] / closes[-22]))

    # No leak: append a macro bar *dated D* at a huge price -- features must not
    # change (day-D US close is complete only after decision time -> never used).
    spiked = mac.copy()
    spiked = pd.concat([
        spiked,
        pd.DataFrame({"TRADEDATE": [pd.Timestamp("2026-12-05")],
                      "CLOSE": [9999.0]}),
    ], ignore_index=True)
    frames2 = dict(frames, spx=spiked)
    out2 = build_w_table(grid, frames2, cfg)
    pd.testing.assert_series_equal(
        out.loc[0, W_FEATURES],
        out2.loc[0, W_FEATURES], check_exact=False)
    # and the as-of value is still the pre-D close, not the 9999 spike
    assert np.isclose(out2.loc[0, "w_spx_ret_21"], np.log(closes[-1] / closes[-22]))


def test_build_w_table_zero_drops_and_nan():
    """Missing keys -> NaN columns, still one row per grid row (no drops)."""
    cfg = W1MacroConfig()
    mac = _macro([("2026-11-02", 100.0), ("2026-11-03", 101.0)])
    frames = {"spx": mac}  # all others missing
    grid = _grid(["2026-11-02", "2026-11-03", "2026-11-04"])
    out = build_w_table(grid, frames, cfg)
    assert len(out) == 3
    assert out[["w_brn_ret_21", "w_dxy_z252", "w_vix_term_21"]].isna().all().all()
    # spx r_21 is NaN too (needs >= 22 macro days); the point is the row survives
    assert out["w_spx_ret_21"].isna().all()


def test_zscore_and_rate_change_formulas():
    cfg = W1MacroConfig()
    # 300 macro days, deterministic-ish rising series with a clear level
    rng = np.random.default_rng(7)
    close = 100.0 * np.cumprod(1 + rng.normal(0.0003, 0.005, 300))
    days = pd.date_range("2025-01-01", periods=300, freq="B")
    f = day_macro_frame(close, days.to_numpy("datetime64[ns]"), cfg)
    assert len(f) == 300
    # r_21 values are finite after warmup and positive-magnitude ~ trend
    r21 = f["r_21"].iloc[-1]
    assert np.isfinite(r21) and abs(r21) < 0.2
    # z252 of the final level vs its own trailing window (strict window)
    z = f["z252"].iloc[-1]
    assert np.isfinite(z)
    # d21 = close[t] - close[t-21]
    assert np.isclose(f["d21"].iloc[-1],
                      close[-1] - close[-22])


def test_vix_term_ratio_and_missing_vix9d():
    cfg = W1MacroConfig()
    base = _macro([("2026-11-02", 100.0), ("2026-11-03", 101.0),
                   ("2026-11-04", 102.0)])
    vix = _macro([("2026-11-02", 20.0), ("2026-11-03", 20.0),
                  ("2026-11-04", 22.0)])
    v9 = _macro([("2026-11-02", 15.0), ("2026-11-03", 15.0),
                 ("2026-11-04", 16.0)])
    grid = _grid(["2026-11-05"])
    frames = {k: base.copy() for k
              in ("spx", "brn", "wti", "dxy", "ust10", "gld", "hg")}
    frames["vix"] = vix
    frames["vix9d"] = v9
    out = build_w_table(grid, frames, cfg)
    v = out.loc[0, "w_vix_term_21"]
    assert np.isclose(v, 16.0 / 22.0 - 1.0)  # as-of 2026-11-04 ratio - 1
    # drop vix9d -> NaN column, row still present
    del frames["vix9d"]
    out2 = build_w_table(grid, frames, cfg)
    assert len(out2) == 1
    assert np.isnan(out2.loc[0, "w_vix_term_21"])


def test_build_w_table_determinism():
    """Same inputs -> byte-identical frame (incl. NaN positions)."""
    cfg = W1MacroConfig()
    frames = {}
    for k in ("spx", "brn", "wti", "dxy", "ust10", "gld", "hg", "vix",
              "vix9d"):
        rng = np.random.default_rng(hash(k) % 2**31)
        close = 100.0 * np.cumprod(1 + rng.normal(0.0, 0.004, 400))
        days = pd.date_range("2024-01-01", periods=400, freq="B")
        frames[k] = pd.DataFrame({
            "TRADEDATE": days, "CLOSE": close})
    grid = _grid([d.strftime("%Y-%m-%d") for d in
                  pd.date_range("2024-08-01", periods=20, freq="B")])
    a = build_w_table(grid, frames, cfg)
    b = build_w_table(grid, frames, cfg)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
