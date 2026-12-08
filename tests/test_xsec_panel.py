"""Tests for the frozen xsec panel builder (PLAN-20261208d W0).

Covers: TQBR normalization, the global day-axis chronological split (the S0
per-secid defect fix), forward-return + bad-event masking, IMOEX market
adjustment, age/liquid20 flags, panel_summary gates and byte-determinism.
"""
from __future__ import annotations

import hashlib
import io

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.xsec_panel import (PANEL_COLUMNS, build_feature_rows,
                                      build_panel, normalize_daily,
                                      panel_summary)

# ---------------------------------------------------------------------------
# synthetic fixtures
# ---------------------------------------------------------------------------


def _daily_frame(n_days: int = 30, seed: int = 7) -> pd.DataFrame:
    """TQBR daily rows for two names covering ``n_days`` of 2016 trading days."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2016-03-01", periods=n_days).to_pydatetime()
    rows: list[dict] = []
    for secid in ("AAA", "BBB"):
        price = 100.0
        for i, d in enumerate(days):
            price *= 1.0 + float(rng.normal(0, 0.01))
            rows.append({
                "SECID": secid, "TRADEDATE": d, "BOARDID": "TQBR",
                "CLOSE": price, "OPEN": price * 0.99, "HIGH": price * 1.01,
                "LOW": price * 0.98, "VOLUME": 1_000_000.0,
                "VALUE": 100_000_000.0, "NUMTRADES": 1_000.0,
                "WAPRICE": price,
            })
    return pd.DataFrame(rows)


def _imoex_frame(days: pd.Series) -> pd.DataFrame:
    """Constant IMOEX close over ``days`` -> market-adj == raw return."""
    return pd.DataFrame({
        "TRADEDATE": pd.unique(days),
        "CLOSE": 2_500.0,
    })


# ---------------------------------------------------------------------------
# normalize_daily
# ---------------------------------------------------------------------------


def test_normalize_daily_tqbr_filter_and_dedup() -> None:
    df = _daily_frame(n_days=10)
    df = pd.concat([
        df, df,  # duplicate rows must collapse to one per (secid, day)
        df.assign(BOARDID="SMAL").iloc[0:3],  # non-TQBR rows dropped
    ], ignore_index=True)
    norm = normalize_daily(df)
    assert len(norm) == 2 * 10
    assert set(norm["secid"]) == {"AAA", "BBB"}
    assert norm.groupby("secid")["day"].apply(
        lambda s: s.is_monotonic_increasing).all()
    assert norm["close"].dtype == np.float64
    assert norm["open"].dtype == np.float64


def test_normalize_daily_requires_columns() -> None:
    with pytest.raises(ValueError, match="missing columns"):
        normalize_daily(_daily_frame(n_days=5).drop(columns=["CLOSE"]))


# ---------------------------------------------------------------------------
# forward returns, bad events, market adjustment
# ---------------------------------------------------------------------------


def test_forward_returns_are_close_aligned() -> None:
    close = pd.Series([100.0, 102.0, 104.0, 99.0, 110.0], dtype="float64")
    res = build_feature_rows(
        pd.DataFrame({
            "secid": "AAA", "day": pd.date_range("2016-03-01", periods=5),
            "open": 100.0, "high": 105.0, "low": 98.0, "close": close,
            "value": 1e8, "volume": 1e6, "numtrades": 1e3, "waprice": 100.0,
            "segment": "train", "excluded": False,
        }),
        _imoex_frame(pd.date_range("2016-03-01", periods=5)),
    )
    assert len(res) == 5
    f1 = res["fwd_ret_1"].to_numpy()
    assert np.isclose(f1[0], 102.0 / 100.0 - 1.0)
    assert np.isclose(f1[1], 104.0 / 102.0 - 1.0)
    assert np.isnan(f1[-1])  # no h-day ahead -> NaN
    assert np.isclose(res["fwd_ret_3"].iloc[0], 99.0 / 100.0 - 1.0)
    # constant IMOEX -> market-adj == raw return
    assert np.allclose(res["fwd_ret_mkt_1"], res["fwd_ret_1"], equal_nan=True)


def test_bad_event_masks_reference_and_window() -> None:
    close = pd.Series([100.0, 130.0, 105.0, 110.0, 120.0], dtype="float64")
    res = build_feature_rows(
        pd.DataFrame({
            "secid": "AAA", "day": pd.date_range("2016-03-01", periods=5),
            "open": 100.0, "high": 135.0, "low": 90.0, "close": close,
            "value": 1e8, "volume": 1e6, "numtrades": 1e3, "waprice": 100.0,
            "segment": "train", "excluded": False,
        }),
        _imoex_frame(pd.date_range("2016-03-01", periods=5)),
    )
    # row 1 has |r| = 30% > 25% -> bad_event True; its own and the previous
    # row's forward returns must be NaN (no compound through the jump).
    assert res["bad_event"].tolist() == [False, True, False, False, False]
    assert np.isnan(res["fwd_ret_1"].iloc[1])
    assert np.isnan(res["fwd_ret_1"].iloc[0])
    same = res["fwd_ret_mkt_1"].copy()
    assert np.all(np.isnan(same.iloc[0]) and np.isnan(same.iloc[1]))
    assert np.isclose(res["fwd_ret_1"].iloc[3], 120.0 / 110.0 - 1.0)


# ---------------------------------------------------------------------------
# age and liquidity flags
# ---------------------------------------------------------------------------


def test_age_and_liquid20_flags() -> None:
    close = pd.Series([100.0] * 200, dtype="float64")
    days = pd.bdate_range("2016-03-01", periods=200)
    norm = pd.DataFrame({
        "secid": "AAA", "day": days,
        "open": 100.0, "high": 100.0, "low": 100.0, "close": close,
        "value": 1e8, "volume": 1e6, "numtrades": 1e3, "waprice": 100.0,
        "segment": "train", "excluded": False,
    })
    res = build_feature_rows(norm, pd.DataFrame(
        {"TRADEDATE": days, "CLOSE": 2500.0}))
    assert res["age_days"].iloc[0] == 1
    assert res["age_days"].iloc[-1] == 200
    assert res["age_days"].is_monotonic_increasing
    # median 20-day VALUE of 100M >= 50M and age >= 120 -> liquid20 flips at 120
    assert not res.loc[res["age_days"] < 120, "liquid20"].any()
    assert res.loc[res["age_days"] >= 120, "liquid20"].all()
    assert bool(res["liquid20"].to_numpy()[119]) is True
    assert bool(res["liquid20"].iloc[118]) is False


def test_liquid20_requires_age_cap() -> None:
    close = pd.Series([100.0] * 200, dtype="float64")
    days = pd.bdate_range("2016-03-01", periods=200)
    res = build_feature_rows(
        pd.DataFrame({
            "secid": "AAA", "day": days,
            "open": 100.0, "high": 100.0, "low": 100.0, "close": close,
            "value": 10_000.0, "volume": 1e6, "numtrades": 1e3, "waprice": 100.0,
            "segment": "train", "excluded": False,
        }),
        pd.DataFrame({"TRADEDATE": days, "CLOSE": 2500.0}),
    )
    # median 20-day VALUE of 10k << 50M -> never liquid regardless of age
    assert not res["liquid20"].any()


# ---------------------------------------------------------------------------
# chronology (the S0 defect fix) and summary gates
# ---------------------------------------------------------------------------


def test_split_is_chronological_on_day_axis() -> None:
    df = _daily_frame(n_days=200)
    imoex = _imoex_frame(df["TRADEDATE"])
    panel = build_panel(df, imoex, purge=2, embargo=1)
    summary = panel_summary(panel, purge=2, embargo=1)
    assert summary["n_test_days_overlap_train"] == 0
    assert summary["chronology_ok"] is True
    assert pd.Timestamp(summary["train_day_max"]) < pd.Timestamp(
        summary["val_day_min"])
    assert summary["val_ok"] and summary["test_ok"]
    # every name's segment sequence is monotone (<= 2 transitions)
    assert summary["block_changes_max_per_name"] <= 2
    n_days = panel["day"].nunique()
    n_test = int(round(0.15 * n_days))
    assert summary["n_test_days"] == n_test


def test_short_history_name_never_contaminates_train() -> None:
    # AAA has the full history; BBB starts late -> its early rows are absent
    # and its segment must never share a train day with a later val/test name.
    full = _daily_frame(n_days=200)
    df = full[(full["SECID"] == "AAA")
              | (full["TRADEDATE"] >= full["TRADEDATE"].max()
                 - pd.Timedelta(days=4))]
    panel = build_panel(df, _imoex_frame(df["TRADEDATE"]), purge=2, embargo=1)
    bbb = panel[panel["secid"] == "BBB"]
    assert len(bbb) > 0
    assert set(bbb["segment"]) == {"test"}  # BBB lives entirely in test
    n_train_overlap = len(
        set(panel.loc[panel["segment"] == "train", "day"])
        & set(panel.loc[panel["segment"] == "test", "day"]))
    assert n_train_overlap == 0


# ---------------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------------


def test_panel_byte_deterministic() -> None:
    df = _daily_frame(n_days=120)
    imoex = _imoex_frame(df["TRADEDATE"])
    p1 = build_panel(df, imoex, purge=2, embargo=1)
    p2 = build_panel(df, imoex, purge=2, embargo=1)
    assert p1.columns.tolist() == PANEL_COLUMNS
    b1 = p1.to_parquet(index=False)
    b2 = p2.to_parquet(index=False)
    assert hashlib.sha256(b1).hexdigest() == hashlib.sha256(b2).hexdigest()
