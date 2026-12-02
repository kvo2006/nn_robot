"""Tests for the F3/v1 calendar R-block (features_v3.py) -- synthetic
fixtures only (PLAN-20261202 section 3 B4, section 8 P3).

Covers:
- trading-day calendar (union, sorted, unique) and contract expiry
  (last TRADEDATE of the lake -- a calendar fact known in advance);
- golden values: days-to-expiry (calendar & trading days), roll week,
  month/quarter ends, days-to-month-end, month, dividend-season flag;
- CBR meetings: empty config -> NaN + ``r_calendar_na``; a frozen public
  calendar fills days-to-meeting / meeting-day flag;
- no label row is dropped (rows == len(labels)) and schema == R_V3_SCHEMA;
- determinism: same input -> byte-identical parquet;
- r_coverage_report totals.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from nn_robot.data.features_v3 import (
    R_V3_SCHEMA,
    CalendarV3Config,
    acceptance_stats,
    attach_r_to_labels,
    contract_expiry_day,
    model_columns_from_acceptance,
    r_coverage_report,
    trading_days_calendar,
)


def _lake_df(days) -> pd.DataFrame:
    d = pd.DatetimeIndex(pd.to_datetime(days)).normalize()
    n = len(d)
    return pd.DataFrame({
        "TRADEDATE": d,
        "OPEN": np.ones(n, dtype=float),
        "HIGH": np.ones(n, dtype=float),
        "LOW": np.ones(n, dtype=float) * 0.99,
        "CLOSE": np.ones(n, dtype=float),
        "OPENPOSITION": np.full(n, 1000.0),
    })


def _lake() -> dict[str, pd.DataFrame]:
    """AA0 traded all H1-2019 business days, BB0 a shorter spring contract."""
    aa = pd.bdate_range("2019-01-02", "2019-06-28")
    bb = pd.bdate_range("2019-03-01", "2019-04-30")
    return {"AA0": _lake_df(aa), "BB0": _lake_df(bb)}


def _labels():
    return pd.DataFrame({
        "day": pd.DatetimeIndex(pd.to_datetime([
            "2019-01-30", "2019-03-29", "2019-05-15", "2019-05-16",
            "2019-06-28", "2019-04-10"])).normalize(),
        "contract_id": ["AA0", "AA0", "AA0", "AA0", "AA0", "BB0"],
    })


_FAM = {"AA0": "RI", "BB0": "PT"}


def test_trading_days_calendar_union_sorted_unique():
    cal = pd.DatetimeIndex(trading_days_calendar(_lake()))
    assert cal.is_monotonic_increasing
    assert len(cal) == len(np.unique(cal))
    # union spans the full H1-2019 business range
    assert pd.Timestamp(cal[0]).normalize() == pd.Timestamp("2019-01-02").normalize()
    assert pd.Timestamp(cal[-1]).normalize() == pd.Timestamp("2019-06-28").normalize()


def test_contract_expiry_day_is_last_tradedate():
    assert contract_expiry_day(_lake()["AA0"]) == pd.Timestamp("2019-06-28").normalize()
    assert contract_expiry_day(_lake()["BB0"]) == pd.Timestamp("2019-04-30").normalize()


def test_attach_r_golden_calendar_features():
    cfg = CalendarV3Config()
    out = attach_r_to_labels(_labels(), _lake(), trading_days_calendar(_lake()),
                             _FAM, cfg)
    assert len(out) == len(_labels())  # no drops
    assert list(out.columns) == R_V3_SCHEMA
    by = {row["day"]: row for row in out.to_dict("records")}

    # --- AA0 at expiry (2019-06-28) ---
    r = by[pd.Timestamp("2019-06-28")]
    assert r["r_days_to_expiry"] == 0
    assert r["r_days_to_expiry_trading"] == 0
    assert r["r_is_roll_week"] == 1
    assert r["r_is_month_end"] == 1
    assert r["r_is_quarter_end"] == 1  # June is a quarter-end month

    # --- AA0 at 2019-03-29: quarter end, 91 calendar days before expiry ---
    r = by[pd.Timestamp("2019-03-29")]
    assert r["r_days_to_expiry"] == 91
    assert r["r_is_quarter_end"] == 1
    assert r["r_is_month_end"] == 1
    assert r["r_is_roll_week"] == 0

    # --- AA0 at 2019-05-15: dividend season for the RI family ---
    r = by[pd.Timestamp("2019-05-15")]
    assert r["r_index_div_season"] == 1
    assert r["r_month"] == 5

    # --- AA0 at 2019-01-30: no dividend season, days-to-month-end 1 ---
    r = by[pd.Timestamp("2019-01-30")]
    assert r["r_index_div_season"] == 0
    assert r["r_is_month_end"] == 0
    assert r["r_days_to_month_end"] == 1

    # --- BB0 (PT, not an index/stock family): div season stays 0 even in April ---
    r = by[pd.Timestamp("2019-04-10")]
    assert r["r_month"] == 4
    assert r["r_index_div_season"] == 0

    # trading-days-to-expiry of AA0 at 2019-05-15 == business days
    # strictly between 2019-05-15 and 2019-06-28 (inclusive end)
    r = by[pd.Timestamp("2019-05-15")]
    dte = r["r_days_to_expiry_trading"]
    cal = pd.bdate_range("2019-05-16", "2019-06-28")
    assert dte == len(cal)


def test_cbr_empty_is_na_and_flag():
    cfg = CalendarV3Config()
    out = attach_r_to_labels(_labels(), _lake(), trading_days_calendar(_lake()),
                             _FAM, cfg)
    assert out["r_calendar_na"].all()
    assert out["r_cbr_meeting_days_to"].isna().all()
    assert (~out["r_cbr_meeting"]).all()


def test_acceptance_r_no_data_constant_and_raw_kept():
    cfg = CalendarV3Config()
    out = attach_r_to_labels(_labels(), _lake(), trading_days_calendar(_lake()),
                             _FAM, cfg)
    acc = acceptance_stats(out, R_V3_SCHEMA)
    by = {r["column"]: r for r in acc.to_dict("records")}
    assert by["r_cbr_meeting_days_to"]["n_finite"] == 0
    assert by["r_cbr_meeting_days_to"]["gate"] == "fail"
    assert by["r_cbr_meeting_days_to"]["reason"] == "no_data"
    assert by["r_cbr_meeting"]["gate"] == "fail"
    assert by["r_cbr_meeting"]["reason"] == "constant"
    model_cols = model_columns_from_acceptance(acc)
    assert "r_cbr_meeting" not in model_cols
    assert "r_cbr_meeting_days_to" not in model_cols
    assert model_columns_from_acceptance(acc) == model_columns_from_acceptance(
        acceptance_stats(out, R_V3_SCHEMA))
    # raw P1/constant columns keep living in the artifact
    assert {"r_cbr_meeting", "r_cbr_meeting_days_to"} <= set(out.columns)


def test_cbr_frozen_calendar_golden():
    cfg = CalendarV3Config(cbr_meeting_dates=["2019-05-16", "2019-06-14"])
    out = attach_r_to_labels(_labels(), _lake(), trading_days_calendar(_lake()),
                             _FAM, cfg)
    assert (~out["r_calendar_na"]).all()
    by = {row["day"]: row for row in out.to_dict("records")}

    # 2019-05-15: 1 day to the next meeting, no meeting on this day
    r = by[pd.Timestamp("2019-05-15")]
    assert r["r_cbr_meeting"] == 0
    assert r["r_cbr_meeting_days_to"] == pytest.approx(1.0)

    # 2019-05-16: meeting day; 29 days to the next one (06-14)
    r = by[pd.Timestamp("2019-05-16")]
    assert r["r_cbr_meeting"] == 1
    assert r["r_cbr_meeting_days_to"] == pytest.approx(29.0)

    # 2019-06-28: past the last meeting -> NaN
    r = by[pd.Timestamp("2019-06-28")]
    assert r["r_cbr_meeting"] == 0
    assert math.isnan(r["r_cbr_meeting_days_to"])


def test_attach_r_no_drop_and_schema_order():
    out = attach_r_to_labels(_labels(), _lake(), trading_days_calendar(_lake()),
                             _FAM, CalendarV3Config())
    assert list(out.columns) == R_V3_SCHEMA
    assert len(out) == 6
    assert out["contract_id"].tolist() == ["AA0", "AA0", "AA0", "AA0", "AA0", "BB0"]


def test_determinism_repeat_is_byte_identical():
    cal = trading_days_calendar(_lake())
    t1 = attach_r_to_labels(_labels(), _lake(), cal, _FAM, CalendarV3Config())
    t2 = attach_r_to_labels(_labels(), _lake(), cal, _FAM, CalendarV3Config())
    assert_frame_equal(t1, t2)
    assert t1[R_V3_SCHEMA].to_parquet() == t2[R_V3_SCHEMA].to_parquet()


def test_r_coverage_report_totals():
    rtable = pd.DataFrame({
        "contract_id": ["AA0", "AA0", "BB0", "BB0", "BB0"],
        "day": pd.to_datetime(["2019-01-02"] * 5),
        "r_days_to_expiry": [10.0, 11.0, np.nan, np.nan, np.nan],
    })
    cov = r_coverage_report(rtable, _FAM)
    by = {r["asset"]: r for r in cov.to_dict("records")}
    assert by["RI"]["n_rows"] == 2 and by["RI"]["n_covered"] == 2
    assert by["RI"]["coverage"] == pytest.approx(1.0)
    assert by["PT"]["n_rows"] == 3 and by["PT"]["n_covered"] == 0
    total = by["TOTAL"]
    assert total["n_rows"] == 5 and total["n_covered"] == 2
    assert total["coverage"] == pytest.approx(2.0 / 5.0)
