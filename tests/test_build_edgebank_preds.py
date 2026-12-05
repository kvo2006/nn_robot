"""Tests for scripts/build_edgebank_preds.py (PLAN-20261205 W0.3).

Pure-helper coverage only (within-day percentile rank + judge schema frame);
the heavy real-data sanity gate lives inside the CLI and is exercised by the
E2E acceptance run (not a unit test -- it needs the full processed lake).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.build_edgebank_preds import _within_day_pct, build_preds

SCHEMA = ["contract_id", "day", "segment", "p_calibrated", "p_raw",
          "y", "r_multiple", "c_R", "cluster"]


def _small_frame() -> pd.DataFrame:
    days = pd.to_datetime(["2026-01-05", "2026-01-05", "2026-01-05",
                           "2026-01-06", "2026-01-06"])
    return pd.DataFrame({
        "day": days,
        "contract_id": ["SiH0", "SiH0", "SiM0", "SiH0", "SiM0"],
        "segment": ["train", "train", "train", "val", "val"],
        "side": [1, 1, 1, 1, 1],
        "y": [0, 1, 0, 1, 0],
        "r_multiple": [-1.0, 1.5, -0.2, 1.0, -0.5],
        "entry": [80e3, 80e3, 80e3, 80e3, 80e3],
        "sl": [79e3, 79e3, 79e3, 79e3, 79e3],
        "tp": [81e3, 81e3, 81e3, 81e3, 81e3],
        "c_R": [0.03, 0.03, 0.03, 0.03, 0.03],
        "t1_ts": pd.to_datetime(["2026-01-12", "2026-01-12", "2026-01-12",
                                 "2026-01-13", "2026-01-13"]),
    })


def test_within_day_pct_rank_and_nan_zero():
    df = _small_frame()
    df["fv"] = pd.to_numeric([10.0, np.nan, 20.0, 5.0, 15.0], errors="coerce")
    pct = _within_day_pct(df, "fv")
    # day 2026-01-05: values 10, NaN, 20 -> ranks 2,3,1 -> pct 2/3,0,1/3
    # day 2026-01-06: values 5, 15 -> ranks 2,1 -> pct 1/1, 1/2
    assert pct.iloc[0] == pytest.approx(2 / 3)
    assert pct.iloc[1] == 0.0          # NaN -> 0
    assert pct.iloc[2] == pytest.approx(1 / 3)
    assert pct.iloc[3] == pytest.approx(1.0)
    assert pct.iloc[4] == pytest.approx(0.5)


def test_within_day_pct_deterministic_order():
    """Ties (equal values) break by row order -- first row gets better rank."""
    df = _small_frame()
    df["fv"] = [5.0, 5.0, 5.0, 5.0, 5.0]
    pct = _within_day_pct(df, "fv")
    # two equal 5.0 per day -> ranks 1 and 2 (method='first')
    assert pct.iloc[0] == pytest.approx(1 / 3)
    assert pct.iloc[1] == pytest.approx(2 / 3)
    assert pct.iloc[3] == pytest.approx(0.5)
    assert pct.iloc[4] == pytest.approx(1.0)


def test_build_preds_schema_and_values():
    df = _small_frame()
    p_raw = pd.Series([0.9, 0.1, 0.8, 0.7, 0.6])
    preds = build_preds(df, p_raw)
    assert list(preds.columns) == SCHEMA + ["t1_ts"]
    assert len(preds) == len(df)
    assert (preds["cluster"] == "F4").all()
    assert (preds["p_calibrated"].to_numpy() == p_raw.to_numpy()).all()
    assert (preds["p_raw"].to_numpy() == p_raw.to_numpy()).all()
    assert (preds["y"].to_numpy() == df["y"].to_numpy(dtype=int)).all()
    assert (preds["c_R"].to_numpy() == df["c_R"].to_numpy()).all()
    assert (preds["t1_ts"].to_numpy(dtype="datetime64[ns]")
            == df["t1_ts"].to_numpy(dtype="datetime64[ns]")).all()


def test_build_preds_requires_schema_inputs():
    df = _small_frame().drop(columns=["r_multiple"])
    with pytest.raises(KeyError):
        build_preds(df, pd.Series([0.5] * len(df)))
