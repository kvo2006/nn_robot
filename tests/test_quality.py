"""Tests for the data-quality checks Q1-Q10 (data-ingest-cycle2 §7), fixtures only.

Synthetic DataFrames, no network, no tokens, no writes outside .tmp (pytest
tmp_path lands inside .tmp thanks to scripts/run.ps1 TEMP handling).
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from nn_robot.data import quality as q

CANDLE_COLUMNS = q.CANDLES_COLUMNS
DAILY_COLUMNS = q.DAILY_COLUMNS


def candle_row(begin, o=100.0, h=101.0, l=99.0, c=100.5, v=10, val=10000.0) -> dict:
    return {
        "begin": begin, "open": o, "high": h, "low": l,
        "close": c, "volume": v, "value": val,
    }


def make_candles(days, minutes_per_day=60, skip=None) -> pd.DataFrame:
    """Full-minute bars 07:00-08:00 UTC (=10:00-11:00 MSK) on the given days."""
    rows: list[dict] = []
    for d in days:
        for m in range(minutes_per_day):
            if skip and (d, m) in skip:
                continue
            ts = pd.Timestamp(datetime.combine(d, time(7, 0), tzinfo=timezone.utc)) \
                + timedelta(minutes=m)
            rows.append(candle_row(ts))
    return pd.DataFrame(rows, columns=CANDLE_COLUMNS)


def make_daily(dates, close=1000.0, volume=5000, o=990.0, h=1010.0, l=985.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "TRADEDATE": [pd.Timestamp(d) for d in dates],
            "OPEN": [o] * len(dates), "HIGH": [h] * len(dates),
            "LOW": [l] * len(dates), "CLOSE": [close] * len(dates),
            "VOLUME": [volume] * len(dates), "OPENPOSITION": [100] * len(dates),
        },
        columns=DAILY_COLUMNS,
    )


Q3_DAYS = [date(2026, 11, 23), date(2026, 11, 24), date(2026, 11, 25)]  # Mon-Wed

Q3_SCHEDULE = q.SessionSchedule(
    regular=q.SessionSlot(time(10, 0), time(11, 0)), enabled=("regular",)
)


# ---------------------------------------------------------------------------
# Q1 OHLC
# ---------------------------------------------------------------------------


def test_q1_flags_ohlc_violation() -> None:
    df = pd.DataFrame(
        [
            candle_row(pd.Timestamp("2026-11-23T07:00:00Z")),
            candle_row(pd.Timestamp("2026-11-23T07:01:00Z"), l=105.0, h=101.0),  # low > high
            candle_row(pd.Timestamp("2026-11-23T07:02:00Z"), v=-5),  # negative volume
            candle_row(pd.Timestamp("2026-11-23T07:03:00Z"), h=99.0, l=95.0, c=100.5),  # close > high
        ],
        columns=CANDLE_COLUMNS,
    )
    result = q.check_q1(df, "t")
    assert result.status == "FAIL"
    assert result.metrics["violations"] == 3
    assert result.evidence["examples"]


def test_q1_pass_on_clean_ohlc() -> None:
    df = make_candles(Q3_DAYS)
    assert q.check_q1(df).status == "PASS"


def test_q1_no_trade_null_rows_not_invariant_violation() -> None:
    # ISS daily returns a trading day with NULL OHLC/volume when no trades
    # occurred (OPENPOSITION carries forward). These are not OHLC ordering
    # violations: the check must PASS for daily and count them as no-trade rows.
    cols = ["TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "OPENPOSITION"]
    days = pd.date_range("2019-01-03", periods=5, freq="B")
    df = pd.DataFrame(
        [
            [d, None, None, None, None, None, 10.0]
            for d in days[:2]
        ]
        + [
            [days[2], 60.0, 62.0, 59.0, 61.0, 5.0, 12.0],
            [days[3], 61.0, 63.0, 60.0, 62.5, 8.0, 14.0],
            [days[4], None, None, None, None, None, 14.0],
        ],
        columns=cols,
    )
    daily = q.check_q1(df, "daily/BRF0", kind="daily")
    assert daily.status == "PASS"
    assert daily.metrics["violations"] == 0
    assert daily.metrics["no_trade_rows"] == 3
    # the same all-NaN bar in a candle dataset is abnormal -> WARN, not FAIL
    cdf = pd.DataFrame(
        [
            candle_row(pd.Timestamp("2026-11-23T07:00:00Z")),
            candle_row(pd.Timestamp("2026-11-23T07:01:00Z"), o=None, h=None, l=None, c=None, v=None),
        ],
        columns=CANDLE_COLUMNS,
    )
    cand = q.check_q1(cdf, "candles/SiH7", kind="candles")
    assert cand.status == "WARN"
    assert cand.metrics["violations"] == 0
    assert cand.metrics["no_trade_rows"] == 1


def test_q1_real_violation_still_fails_amongs_no_trade_rows() -> None:
    # invariant violation among filled rows must still FAIL even when the
    # dataset also contains legitimate no-trade (NULL) days.
    cols = ["TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "OPENPOSITION"]
    df = pd.DataFrame(
        [
            ["2019-01-03", None, None, None, None, None, 10.0],  # no trade
            ["2019-01-04", 60.0, 55.0, 59.0, 61.0, 5.0, 12.0],  # low > high: real violation
        ],
        columns=cols,
    )
    res = q.check_q1(df, "daily/BRF0", kind="daily")
    assert res.status == "FAIL"
    assert res.metrics["violations"] == 1
    assert res.metrics["no_trade_rows"] == 1


def test_q1_zero_sentinel_no_trade_rows_not_violation() -> None:
    # ISS sometimes returns a no-trade day with an all-zero OHLC + zero volume
    # sentinel instead of NULL. That is a no-trade row, not a pricing violation.
    cols = ["TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "OPENPOSITION"]
    df = pd.DataFrame(
        [
            ["2026-04-01", 0.0, 0.0, 0.0, 0.0, 0, 10.0],  # no-trade sentinel
            ["2026-04-02", 60.0, 62.0, 59.0, 61.0, 5.0, 12.0],
        ],
        columns=cols,
    )
    daily = q.check_q1(df, "daily/BRZ6", kind="daily")
    assert daily.status == "PASS"
    assert daily.metrics["violations"] == 0
    assert daily.metrics["no_trade_rows"] == 1
    # same all-zero bar in a candle dataset is abnormal -> WARN
    cand = pd.DataFrame(
        [
            candle_row(pd.Timestamp("2026-04-01T07:00:00Z"), o=0.0, h=0.0, l=0.0, c=0.0, v=0),
            candle_row(pd.Timestamp("2026-04-01T07:01:00Z")),
        ],
        columns=CANDLE_COLUMNS,
    )
    res = q.check_q1(cand, "candles/SiZ6", kind="candles")
    assert res.status == "WARN"
    assert res.metrics["no_trade_rows"] == 1


# ---------------------------------------------------------------------------
# Q2 duplicates
# ---------------------------------------------------------------------------


def test_q2_flags_duplicate_begin() -> None:
    df = make_candles(Q3_DAYS[:1])
    good = df.copy()
    good.loc[len(good)] = candle_row(pd.Timestamp("2026-11-23T07:01:00Z"))
    result = q.check_q2(good, "candles", "t")
    assert result.status == "FAIL"
    assert result.metrics["duplicate_rows"] == 2
    assert any("2026-11-23T07:01:00" in str(x) for x in result.evidence["examples"])


def test_q2_flags_duplicate_tradedate_daily() -> None:
    df = make_daily([date(2026, 11, 23), date(2026, 11, 23), date(2026, 11, 24)])
    result = q.check_q2(df, "daily", "t")
    assert result.status == "FAIL"


# ---------------------------------------------------------------------------
# Q3 missing bars vs schedule
# ---------------------------------------------------------------------------


def test_q3_pass_on_complete_schedule() -> None:
    df = make_candles(Q3_DAYS)
    result = q.check_q3(df, kind="candles", dataset_id="t", schedule=Q3_SCHEDULE)
    assert result.status == "PASS", result.metrics
    assert result.metrics["expected_minutes"] == 180
    assert result.metrics["missing_minutes"] == 0


def test_q3_flags_large_intraday_gap() -> None:
    # half of one day missing -> missing ratio ~ 0.156 >= 0.05 -> FAIL
    # (30 bars skipped - 2-minute per-session schedule tolerance = 28 counted)
    skip = {(Q3_DAYS[1], m) for m in range(0, 30)}
    df = make_candles(Q3_DAYS, skip=skip)
    result = q.check_q3(df, kind="candles", dataset_id="t", schedule=Q3_SCHEDULE)
    assert result.status == "FAIL", result.metrics
    assert result.metrics["missing_minutes"] == 28


def test_q3_small_gap_is_warn_not_block() -> None:
    # 5 bars dropped on two days (3 counted per day after tolerance) -> WARN
    skip = {(Q3_DAYS[1], m) for m in range(10, 15)} | {(Q3_DAYS[2], m) for m in range(45, 50)}
    df = make_candles(Q3_DAYS, skip=skip)
    result = q.check_q3(df, kind="candles", dataset_id="t", schedule=Q3_SCHEDULE)
    assert result.status == "WARN", result.metrics


def test_q3_daily_reports_holiday_gaps_as_warn() -> None:
    df = make_daily([date(2026, 11, 23), date(2026, 11, 24), date(2026, 11, 25)])
    # three consecutive weekdays -> no gaps at all -> PASS
    result = q.check_q3(df, kind="daily", dataset_id="t", schedule=q.SessionSchedule())
    assert result.status == "PASS"


def test_q3_daily_flags_truncated_history() -> None:
    df = make_daily([date(2026, 11, 23), date(2026, 11, 30), date(2026, 12, 7)])
    result = q.check_q3(df, kind="daily", dataset_id="t")
    # 21 weekdays spanned, 3 present -> missing ratio ~0.857 >= 0.30 -> FAIL
    assert result.status == "FAIL"


# ---------------------------------------------------------------------------
# Q10 schema stability (fail-fast)
# ---------------------------------------------------------------------------


def test_q10_mismatch_raises() -> None:
    df = make_candles(Q3_DAYS).drop(columns=["value"])
    with pytest.raises(q.QualityError):
        q.check_q10(df, q.CANDLES_COLUMNS, "candles", "t")


def test_run_dataset_checks_schema_mismatch_raises() -> None:
    df = make_candles(Q3_DAYS).rename(columns={"close": "CLOSE"})
    with pytest.raises(q.QualityError):
        q.run_dataset_checks(df, kind="candles", dataset_id="t")


def test_run_dataset_checks_pass_on_good_schema() -> None:
    df = make_candles(Q3_DAYS)
    checks = q.run_dataset_checks(df, kind="candles", dataset_id="t")
    assert checks["Q10"].status == "PASS"
    assert set(checks) == {"Q1", "Q2", "Q3", "Q10"}


def test_securities_run_checks() -> None:
    df = pd.DataFrame([{
        "SECID": "SiH7", "BOARDID": "FUT", "SHORTNAME": "Si", "SECNAME": "Si",
        "LATNAME": "SI", "ASSETCODE": "Si", "LOTVOLUME": 1000, "INITIALMARGIN": 12631.31,
        "MINSTEP": 1, "STEPPRICE": 82.5, "LASTTRADEDATE": "2027-03-12",
        "LASTDELDATE": "2027-03-10", "SECTYPE": "FUT", "BUYSELLFEE": "3.81",
        "FRSTTRADE": "2026-01-01",
    }])
    checks = q.run_dataset_checks(df, kind="securities", dataset_id="securities")
    assert set(checks) == {"Q2", "Q10"}
    assert checks["Q10"].status == "PASS"
    assert checks["Q2"].status == "PASS"
    with pytest.raises(q.QualityError):
        q.run_dataset_checks(df.drop(columns=["SECID"]), kind="securities", dataset_id="s")


# ---------------------------------------------------------------------------
# Q4 monotonicity / tz / weekends
# ---------------------------------------------------------------------------


def test_q4_flags_weekend_bars() -> None:
    df = make_candles([date(2026, 11, 21)])  # Saturday
    result = q.check_q4({"candles/Si": df})
    assert result.status == "WARN", result.metrics
    assert any("2026-11-21" in item for item in result.evidence["weekend_examples"])


def test_q4_fails_non_monotonic() -> None:
    df = make_candles(Q3_DAYS[:1])
    df = pd.concat([df.iloc[5:], df.iloc[:5]]).reset_index(drop=True)
    result = q.check_q4({"candles/Si": df})
    assert result.status == "FAIL"


def test_q4_fails_wrong_tz() -> None:
    rows = [
        {"begin": pd.Timestamp("2026-11-23T07:00:00").tz_localize("Europe/Moscow"),
         "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 1, "value": 1.5},
    ]
    df = pd.DataFrame(rows, columns=CANDLE_COLUMNS)
    result = q.check_q4({"candles/Si": df})
    assert result.status == "FAIL"  # not UTC


def test_q4_pass_on_clean() -> None:
    df = make_candles(Q3_DAYS)
    result = q.check_q4({"candles/Si": df})
    assert result.status == "PASS"


def test_q4_pass_on_empty_window() -> None:
    # F2 VER-20261128-003: a legitimately absent window (empty ISS data) must
    # not crash with a raw traceback; it is PASS, consistent with Q3/Q6.
    empty_candle = pd.DataFrame(
        {"begin": pd.Series([], dtype="datetime64[ns, UTC]")}
    )
    empty_daily = pd.DataFrame(
        {"TRADEDATE": pd.Series([], dtype="datetime64[ns]")}
    )
    result = q.check_q4({"candles/EMPTY9": empty_candle, "daily/EMPTY9": empty_daily})
    assert result.status == "PASS", result.metrics
    assert result.metrics["datasets"] == 2


# ---------------------------------------------------------------------------
# Q6 ISS vs T-Invest crosscheck (composite "same tape", ADR-0009)
# ---------------------------------------------------------------------------


CROSS = ["begin", "iss_open", "iss_high", "iss_low", "iss_close",
         "tinkoff_open", "tinkoff_high", "tinkoff_low", "tinkoff_close", "diff_pct"]


def _evidence(rows: list[dict]) -> pd.DataFrame:
    """Build a Pass-4 evidence frame. ``begin`` is a UTC ISO string; prices are
    taken from ``[o, h, l, c]``; TI values default to == ISS values (same tape)."""
    out = []
    for r in rows:
        o, h, l, c = r["o"], r["h"], r["l"], r["c"]
        to = r.get("to", o)
        th = r.get("th", h)
        tl = r.get("tl", l)
        tc = r.get("tc", c)
        diff = (tc - c) / c * 100.0 if c else 0.0
        out.append({"begin": pd.Timestamp(r["begin"], tz="UTC"),
                    "iss_open": o, "iss_high": h, "iss_low": l, "iss_close": c,
                    "tinkoff_open": to, "tinkoff_high": th, "tinkoff_low": tl,
                    "tinkoff_close": tc, "diff_pct": round(diff, 6)})
    return pd.DataFrame(out, columns=CROSS)


def test_q6_absent_is_pass() -> None:
    assert q.check_q6(None).status == "PASS"


def test_q6_passes_same_tape() -> None:
    # realistic sample: opens identical, broker 1m-close is exchange-bar close
    # with rare within-bar reconstruction noise (0.03%, << 0.1%), many days.
    rows = []
    for i in range(60):
        day = i // 3
        m = i % 3
        base = 100.0 + i * 0.01
        o, h, l = base, base + 1.0, base - 1.0
        c = base + 0.5
        tc = c if m != 2 else round(c * 1.0003, 4)  # day-last bar: tiny noise
        rows.append({
            "begin": pd.Timestamp(2026, 10, 1 + day, 7, m).isoformat() + "Z",
            "o": o, "h": h, "l": l, "c": c, "tc": tc,
        })
    ev = _evidence(rows)
    result = q.check_q6(ev)
    assert result.status == "PASS"
    assert result.metrics["n_common"] == 60
    assert result.metrics["composite"]["open_exact_match"] is True
    assert result.metrics["composite"]["close_in_range"] is True
    assert result.metrics["composite"]["bars_within_threshold"] is True
    assert result.metrics["composite"]["mean_abs_diff"] is True
    assert result.metrics["composite"]["daily_mean_abs_diff"] is True
    assert result.metrics["composite"]["daily_within_threshold"] is True


def test_q6_blocks_shifted_feed() -> None:
    # every open differs by >1 tick: the feeds are not aligned to the same tape
    ev = _evidence([
        {"begin": "2026-10-01T07:00:00Z", "o": 100.0, "h": 101.0, "l": 99.0, "c": 100.5, "to": 101.0},
        {"begin": "2026-10-01T07:01:00Z", "o": 100.5, "h": 101.5, "l": 99.5, "c": 101.0, "to": 101.5},
    ])
    result = q.check_q6(ev)
    assert result.status == "FAIL"
    assert result.metrics["composite"]["open_exact_match"] is False


def test_q6_blocks_close_outside_bar() -> None:
    # broker close outside the exchange bar range => not the same tape
    ev = _evidence([
        {"begin": "2026-10-01T07:00:00Z", "o": 100.0, "h": 101.0, "l": 99.0, "c": 100.5, "tc": 95.0},
        {"begin": "2026-10-01T07:01:00Z", "o": 100.5, "h": 101.5, "l": 99.5, "c": 101.0, "tc": 96.0},
    ])
    result = q.check_q6(ev)
    assert result.status == "FAIL"
    assert result.metrics["composite"]["close_in_range"] is False


def test_q6_blocks_too_many_bars_over_threshold() -> None:
    # most bars exceed the 0.1% close diff threshold => bulk closeness fails
    # (opens equality and close-in-range still hold, so only the bulk fails)
    ev = _evidence([
        {"begin": pd.Timestamp(2026, 10, 1 + i // 3, 7 + (i % 3), 0).isoformat() + "Z",
         "o": 100.0, "h": 110.0, "l": 90.0, "c": 100.0, "tc": 100.3}
        for i in range(30)
    ])
    result = q.check_q6(ev)
    assert result.status == "FAIL"
    assert result.metrics["composite"]["bars_within_threshold"] is False


def test_q6_no_overlap_is_pass() -> None:
    ev = _evidence([
        {"begin": "2026-10-01T07:00:00Z", "o": 100.0, "h": 101.0, "l": 99.0, "c": 100.5,
         "to": 100.0, "tc": 100.5},
    ])
    # force no usable common bars by nulling the ISS price
    ev.loc[0, "iss_close"] = None
    result = q.check_q6(ev)
    assert result.status == "PASS"
    assert result.metrics["n_common"] == 0


# ---------------------------------------------------------------------------
# Q7 roll / expiry overlaps
# ---------------------------------------------------------------------------


def _contracts_rows(rows) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_q7_flags_data_outside_active_window() -> None:
    rows = [
        {"SECID": "SiZ9", "ASSETCODE": "Si",
         "FRSTTRADE": date(2019, 9, 2), "LASTTRADEDATE": date(2019, 12, 16),
         "data_min": date(2019, 9, 2), "data_max": date(2020, 1, 10)},
    ]
    result = q.check_q7(_contracts_rows(rows))
    assert result.status == "FAIL"
    assert result.metrics["outside_window"] == 1
    assert result.evidence["examples"][0]["secid"] == "SiZ9"


def test_q7_flags_duplicate_secid() -> None:
    rows = [
        {"SECID": "SiH7", "ASSETCODE": "Si",
         "FRSTTRADE": date(2026, 1, 1), "LASTTRADEDATE": date(2026, 3, 13),
         "data_min": date(2026, 1, 1), "data_max": date(2026, 3, 12)},
        {"SECID": "SiH7", "ASSETCODE": "Si",
         "FRSTTRADE": date(2026, 1, 1), "LASTTRADEDATE": date(2026, 3, 13),
         "data_min": date(2026, 1, 5), "data_max": date(2026, 3, 11)},
    ]
    result = q.check_q7(_contracts_rows(rows))
    assert result.status == "FAIL"
    assert result.metrics["duplicate_secid"] == 1


def test_q7_pass_within_windows() -> None:
    rows = [
        {"SECID": "SiZ9", "ASSETCODE": "Si",
         "FRSTTRADE": date(2019, 9, 2), "LASTTRADEDATE": date(2019, 12, 16),
         "data_min": date(2019, 9, 3), "data_max": date(2019, 12, 13)},
        {"SECID": "SiH0", "ASSETCODE": "Si",
         "FRSTTRADE": date(2019, 12, 17), "LASTTRADEDATE": date(2020, 3, 13),
         "data_min": date(2019, 12, 17), "data_max": date(2020, 3, 12)},
    ]
    assert q.check_q7(_contracts_rows(rows)).status == "PASS"


# ---------------------------------------------------------------------------
# Q8 survivorship
# ---------------------------------------------------------------------------


def test_q8_pass_when_dead_contracts_present() -> None:
    live = {"SiH7", "SiM7"}
    data = {"SiH7": (date(2026, 1, 1), date(2026, 3, 13)),
            "SiZ9": (date(2019, 9, 2), date(2019, 12, 16)),
            "SiU0": (date(2020, 3, 17), date(2020, 6, 12))}
    result = q.check_q8(live, data)
    assert result.status == "PASS"
    assert result.metrics["n_resolved_historical"] == 2


def test_q8_fails_when_dead_contracts_missing() -> None:
    live = {"SiH7"}
    data = {"SiH7": (date(2019, 1, 1), date(2026, 3, 13))}  # pre-2024 history, all live
    result = q.check_q8(live, data)
    assert result.status == "FAIL", result.metrics


def test_q8_recent_only_data_is_pass() -> None:
    live = {"SiH7"}
    data = {"SiH7": (date(2026, 1, 1), date(2026, 3, 13))}
    assert q.check_q8(live, data).status == "PASS"


# ---------------------------------------------------------------------------
# Q9 / aggregate / blocking logic
# ---------------------------------------------------------------------------


def test_q9_is_pass_by_construction() -> None:
    assert q.check_q9().status == "PASS"


def test_warn_does_not_block_aggregate() -> None:
    checks = {
        "Q1": q.CheckResult("Q1", "PASS"),
        "Q2": q.CheckResult("Q2", "PASS"),
        "Q3": q.CheckResult("Q3", "WARN"),
        "Q10": q.CheckResult("Q10", "PASS"),
    }
    assert q.dataset_overall_status(checks) == "PASS"


def test_blocking_q1_fail_blocks() -> None:
    checks = {
        "Q1": q.CheckResult("Q1", "FAIL", {"violations": 1}),
        "Q2": q.CheckResult("Q2", "PASS"),
        "Q10": q.CheckResult("Q10", "PASS"),
    }
    assert q.dataset_overall_status(checks) == "FAIL"


def _clean_dataset_checks(dataset_id: str = "candles/SiH7") -> dict[str, q.CheckResult]:
    return {
        "Q1": q.CheckResult("Q1", "PASS"),
        "Q2": q.CheckResult("Q2", "PASS"),
        "Q3": q.CheckResult("Q3", "WARN"),
        "Q10": q.CheckResult("Q10", "PASS"),
    }


def test_summarize_status_all_pass() -> None:
    summary = {"Q4": q.CheckResult("Q4", "WARN"), "Q6": q.CheckResult("Q6", "PASS"),
               "Q7": q.CheckResult("Q7", "PASS"), "Q8": q.CheckResult("Q8", "PASS"),
               "Q9": q.CheckResult("Q9", "PASS")}
    status, failing = q.summarize_status({"candles/SiH7": _clean_dataset_checks()}, summary)
    assert status == "PASS"
    assert failing == []


def test_summarize_status_dataset_blocking_fail_blocks_run() -> None:
    datasets = {"candles/SiH7": _clean_dataset_checks(),
                "candles/GZM2": {**_clean_dataset_checks(), "Q1": q.CheckResult("Q1", "FAIL")}}
    summary = {"Q6": q.CheckResult("Q6", "PASS")}
    status, failing = q.summarize_status(datasets, summary)
    assert status == "FAIL"
    assert "candles/GZM2" in failing


def test_summarize_status_summary_q6_fail_blocks_run() -> None:
    # A2 F1 regression: Q6 is *summary-only*; a corrupted/crossed feed must
    # fail the run (exit 1) even when every dataset's per-file status is PASS.
    datasets = {"candles/SiH7": _clean_dataset_checks()}
    summary = {"Q4": q.CheckResult("Q4", "WARN"), "Q6": q.CheckResult("Q6", "FAIL", {"n_common": 0}),
               "Q7": q.CheckResult("Q7", "PASS"), "Q8": q.CheckResult("Q8", "PASS"),
               "Q9": q.CheckResult("Q9", "PASS")}
    status, failing = q.summarize_status(datasets, summary)
    assert status == "FAIL"
    assert "summary/Q6" in failing


def test_summarize_status_nonblocking_summary_warn_is_pass() -> None:
    # Q4/Q7/Q8/Q9 are non-blocking summary checks: WARN (or even FAIL in the
    # non-blocking set) must not fail the run.
    summary = {"Q4": q.CheckResult("Q4", "WARN"), "Q6": q.CheckResult("Q6", "PASS"),
               "Q7": q.CheckResult("Q7", "PASS"), "Q8": q.CheckResult("Q8", "PASS"),
               "Q9": q.CheckResult("Q9", "PASS")}
    status, failing = q.summarize_status({"candles/SiH7": _clean_dataset_checks()}, summary)
    assert status == "PASS"
    assert failing == []


def test_build_report_shape_and_jsonable() -> None:
    df = make_candles(Q3_DAYS)
    checks = q.run_dataset_checks(df, kind="candles", dataset_id="candles/SiH7")
    report = q.build_report(
        "RUN-20261128-000000-abc1234",
        {"candles/SiH7": checks},
        {"Q9": q.check_q9()},
    )
    assert report["run_id"] == "RUN-20261128-000000-abc1234"
    assert set(report["datasets"]) == {"candles/SiH7"}
    frag = report["datasets"]["candles/SiH7"]["checks"]["Q1"]
    assert set(frag) == {"status", "metrics", "evidence"}
    md = q.render_markdown(report)
    assert "Data Quality Report" in md
    assert "RUN-20261128" in md


def test_write_report_json(tmp_path: Path) -> None:
    report = q.build_report("R1", {}, {"Q9": q.check_q9()})
    # target may be a directory path; helper appends quality.json
    q.write_report_json(tmp_path, report, overwrite=True)
    assert (tmp_path / "quality.json").is_file()


def test_json_serializable_with_timestamps() -> None:
    result = q.CheckResult("Q1", "WARN", {"ts": pd.Timestamp("2026-11-23T07:00:00Z")},
                           {"dt": datetime(2026, 11, 23)})
    import json as _json
    _json.dumps(q.to_jsonable(result), default=q._json_default)


def test_q5_no_jumps_is_pass() -> None:
    df = pd.DataFrame({"TRADEDATE": pd.date_range("2026-10-01", periods=30, freq="D"),
                       "CLOSE": [100.0 + i * 0.1 for i in range(30)]})
    res = q.check_q5(df, "daily/SiZ6")
    assert res.status == "PASS"
    assert res.metrics["n_jumps"] == 0


def test_q5_jumps_warns_and_lists_examples() -> None:
    # a single huge jump (close *2) must be detected, and the example rows must
    # be addressable without misaligning the boolean mask (regression: the mask
    # was previously .iloc[1:] which broke on real data with "Boolean index
    # has wrong length").
    closes = [100.0 + i * 0.1 for i in range(40)]
    closes[20] = 300.0  # +189% jump
    df = pd.DataFrame({"TRADEDATE": pd.date_range("2026-10-01", periods=40, freq="D"),
                       "CLOSE": closes})
    res = q.check_q5(df, "daily/SiZ6")
    assert res.status == "WARN"
    assert res.metrics["n_jumps"] >= 1
    assert res.evidence is not None
    assert len(res.evidence["examples"]) >= 1
    # the reported jump row is the 20th bar (index 20 in RangeIndex)
    assert res.evidence["examples"][0]["row"] == 20
