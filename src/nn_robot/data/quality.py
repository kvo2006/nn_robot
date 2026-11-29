"""Data quality checks Q1-Q10 (data-ingest-cycle2, §7 / PROJECT_PLAN §4.5).

Two groups of checks:

- **per-dataset** (Q1 OHLC invariants, Q2 duplicate keys, Q3 gaps vs the
  trading schedule, Q5 close jumps, Q10 fixed parquet schema);
- **summary** across all datasets of one run (Q4 time monotonicity/tz/
  weekends-holidays, Q6 ISS-vs-T-Invest close crosscheck, Q7 roll/expiry
  overlaps, Q8 survivorship, Q9 point-in-time by construction).

This module is pure: it never touches the network and never writes anything.
Writers (CLI tools) read the data lake and persist ``quality.json`` + report.

Statuses are ``PASS`` / ``WARN`` / ``FAIL``. A ``FAIL`` on a **blocking**
check (Q1 OHLC, Q2 duplicates, Q6 crosscheck, Q10 schema) marks the whole
dataset/run as failed; ``WARN`` never blocks (spec §7). ``Q10`` is
fail-fast and *raises* :class:`QualityError` on a schema mismatch instead of
returning a FAIL - a changed schema must break the pipeline loudly, not be
quietly noted (PROJECT_PLAN §4.5.10).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Exceptions, schema constants
# ---------------------------------------------------------------------------

BLOCKING_CHECKS: frozenset[str] = frozenset({"Q1", "Q2", "Q6", "Q10"})

SECURITIES_COLUMNS: list[str] = [
    "SECID", "BOARDID", "SHORTNAME", "SECNAME", "LATNAME", "ASSETCODE",
    "LOTVOLUME", "INITIALMARGIN", "MINSTEP", "STEPPRICE", "LASTTRADEDATE",
    "LASTDELDATE", "SECTYPE", "BUYSELLFEE", "FRSTTRADE",
]
DAILY_COLUMNS: list[str] = [
    "TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "OPENPOSITION",
]
CANDLES_COLUMNS: list[str] = [
    "begin", "open", "high", "low", "close", "volume", "value",
]

EXPECTED_SCHEMAS: dict[str, list[str]] = {
    "securities": SECURITIES_COLUMNS,
    "daily": DAILY_COLUMNS,
    "candles": CANDLES_COLUMNS,
}

DEFAULT_SESSION_TZ = "Europe/Moscow"

# Q5: absolute lower bound for jump detection on daily closes (10% of a
# normally-quiet instrument must not be auto-flagged, but clear data errors
# still are). Below this the robust (MAD-based) 10-sigma threshold applies.
Q5_ABS_FLOOR = 0.02

# Q6 composite "same tape" crosscheck thresholds (ADR-0009).
# The two feeds are the same MOEX tape: opens match to the tick and a
# broker-reconstructed 1m close always lies within the exchange bar range, so a
# per-bar 0.1% close test is unachievable by construction. Instead Q6 verifies,
# on the common bars of the Pass-4 sample, that the feeds are the same tape.
Q6_OPEN_MATCH_MIN = 0.995        # share of bars with identical ISS/T-Invest open
Q6_CLOSE_IN_RANGE_MIN = 0.99     # share of T-Invest closes inside ISS [low,high]
Q6_BARS_OVER_MAX = 0.10          # max share of bars with |close diff| > 0.1%
Q6_MEAN_ABS_MAX = 0.05           # max mean |close diff| (%) at bar level
Q6_DAILY_MEAN_MAX = 0.05         # max mean |daily close diff| (%)
Q6_DAILY_OVER_MAX = 0.10         # max share of days with |daily diff| > 0.1%


class QualityError(ValueError):
    """Raised on a hard data-quality failure (schema mismatch / broken dataset).

    Subclasses ``ValueError`` so callers can rely on the standard hierarchy.
    """


# ---------------------------------------------------------------------------
# CheckResult / sessions
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    """One check verdict: ``status`` in {PASS, WARN, FAIL}."""

    id: str
    status: str  # PASS | WARN | FAIL
    metrics: dict[str, Any] = field(default_factory=dict)
    evidence: Any = None

    def __post_init__(self) -> None:
        if self.status not in ("PASS", "WARN", "FAIL"):
            raise ValueError(f"invalid status {self.status!r}")


@dataclass(frozen=True)
class SessionSlot:
    """A trading-window inside one calendar day, MSK wall-clock."""

    start: time
    end: time  # exclusive

    def __post_init__(self) -> None:
        if self.start >= self.end:
            raise ValueError(f"session slot start {self.start} >= end {self.end}")


@dataclass(frozen=True)
class SessionSchedule:
    """Configurable futures trading schedule (MSK wall-clock), spec §7 Q3.

    Regular (~07:00-14:00), day (~14:05-18:50) and evening (~18:55-23:50).
    Historical minute-level shifts are absorbed by ``minute_tolerance_per_session``;
    sessions absent for the *whole* dataset are excluded from the expected count
    (adapts to eras without an evening session) - see :meth:`active_session_minutes`.
    """

    timezone: str = DEFAULT_SESSION_TZ
    regular: SessionSlot = SessionSlot(time(7, 0), time(14, 0))
    day: SessionSlot = SessionSlot(time(14, 5), time(18, 50))
    evening: SessionSlot = SessionSlot(time(18, 55), time(23, 50))
    enabled: tuple[str, ...] = ("regular", "day", "evening")
    minute_tolerance_per_session: int = 2
    # Q3: gap metrics block when the missing fraction of the (detected)
    # schedule reaches this threshold.
    fail_missing_ratio: float = 0.05
    # Daily-dataset analogue (holidays are normal WARN): block only when > 30%
    # of the weekdays in [min,max] are absent.
    daily_fail_missing_ratio: float = 0.30

    def _slots(self) -> dict[str, SessionSlot]:
        return {
            "regular": self.regular,
            "day": self.day,
            "evening": self.evening,
        }

    def nominal_minutes(self, sessions: Iterable[str] | None = None) -> int:
        """Total scheduled minutes for the given sessions (default: all)."""
        names = self.enabled if sessions is None else tuple(sessions)
        total = 0
        for name in names:
            slot = self._slots()[name]
            minutes = (slot.end.hour * 60 + slot.end.minute) - (
                slot.start.hour * 60 + slot.start.minute
            )
            total += max(0, minutes)
        return total

    def slot_minutes(self, name: str) -> int:
        slot = self._slots()[name]
        return (slot.end.hour * 60 + slot.end.minute) - (
            slot.start.hour * 60 + slot.start.minute
        )


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def _json_default(value: Any) -> Any:
    """JSON-safe conversion for evidence/metrics (Timestamps, dates, np scalars)."""
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, Mapping):
        return {str(k): _json_default(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_default(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def to_jsonable(result: CheckResult) -> dict[str, Any]:
    """Render a CheckResult into the ``quality.json`` fragment (spec §7)."""
    return {
        "status": result.status,
        "metrics": _json_default(result.metrics),
        "evidence": _json_default(result.evidence),
    }


def dataset_overall_status(checks: Mapping[str, CheckResult]) -> str:
    """Aggregate status: FAIL iff a *blocking* check FAILs; WARN never blocks (§7)."""
    for check_id, result in checks.items():
        if check_id in BLOCKING_CHECKS and result.status == "FAIL":
            return "FAIL"
    return "PASS"


def summarize_status(
    per_dataset: Mapping[str, Mapping[str, CheckResult]],
    summary: Mapping[str, CheckResult],
) -> tuple[str, list[str]]:
    """Aggregate run status (spec §7, ADR-0009).

    FAIL iff any per-dataset *blocking* check (Q1/Q2/Q10) OR any summary-level
    *blocking* check (Q6 same-tape composite) FAILs; WARN never blocks. Q6 is a
    summary-only check, so without this a corrupted/crossed feed would pass the
    run with exit 0. Returns ``(status, failing_labels)`` where labels are
    dataset ids or ``summary/<QID>``.
    """
    failures: list[str] = []
    for ds, checks in per_dataset.items():
        if dataset_overall_status(checks) == "FAIL":
            failures.append(ds)
    failures += [
        f"summary/{qid}" for qid, result in summary.items()
        if qid in BLOCKING_CHECKS and result.status == "FAIL"
    ]
    return ("FAIL" if failures else "PASS"), failures


# ---------------------------------------------------------------------------
# Per-dataset checks
# ---------------------------------------------------------------------------


def _locale_time(df: pd.DataFrame, schedule: SessionSchedule) -> pd.Series:
    """Localize a tz-aware ``begin`` column to the session timezone (MSK)."""
    begin = df["begin"]
    if begin.dt.tz is None:
        raise QualityError(
            "Q3/Q4: candle 'begin' must be tz-aware (storage UTC); got naive"
        )
    return begin.dt.tz_convert(schedule.timezone)


def check_q1(
    df: pd.DataFrame,
    dataset_id: str = "dataset",
    kind: str = "candles",
) -> CheckResult:
    """Q1 OHLC invariants: low<=open,close<=high, volume>=0, prices>0.

    Accepts lower-case candle columns and upper-case daily columns.

    Rows with NaN prices or an all-zero OHLC + zero volume are NOT invariant
    violations: for ``daily`` they are legitimate no-trade days (ISS returns the
    trading day with NULL (or 0.0 sentinel) OHLC/volume and a carried-forward
    OPENPOSITION); for ``candles`` an empty/zero bar is suspicious -> WARN but
    still not an ordering violation. They are reported as a separate
    ``no_trade_rows`` metric.
    """
    low = df.columns[df.columns.str.lower() == "low"][0]
    high = df.columns[df.columns.str.lower() == "high"][0]
    open_c = df.columns[df.columns.str.lower() == "open"][0]
    close_c = df.columns[df.columns.str.lower() == "close"][0]
    volume = df.columns[df.columns.str.lower() == "volume"][0]

    prices = df[[open_c, high, low, close_c]]
    nan_any = prices.isna().any(axis=1)
    zero_all = (prices.fillna(0.0) == 0.0).all(axis=1) & (
        df[volume].fillna(0.0) == 0.0
    )
    no_trade = nan_any | zero_all
    no_trade_rows = int(no_trade.sum()) if len(df) else 0

    filled = df[~no_trade]
    non_pos = (
        (filled[open_c] <= 0) | (filled[high] <= 0)
        | (filled[low] <= 0) | (filled[close_c] <= 0)
    )
    order_ok = (
        (filled[low] <= filled[open_c])
        & (filled[low] <= filled[close_c])
        & (filled[high] >= filled[open_c])
        & (filled[high] >= filled[close_c])
    )
    vol_ok = filled[volume] >= 0
    bad = (~order_ok) | (~vol_ok) | non_pos
    count = int(bad.fillna(False).sum()) if len(filled) else 0

    mask = bad.fillna(False)
    examples: list[dict[str, Any]] = []
    for _, row in filled[mask].head(5).iterrows():
        examples.append(
            {
                "row": int(row.name),
                "open": _json_default(row[open_c]),
                "high": _json_default(row[high]),
                "low": _json_default(row[low]),
                "close": _json_default(row[close_c]),
                "volume": _json_default(row[volume]),
            }
        )
    if count:
        status = "FAIL"
    elif no_trade_rows and kind == "candles":
        status = "WARN"  # an empty/zero candle bar is abnormal
    else:
        status = "PASS"
    metrics: dict[str, Any] = {
        "violations": count,
        "no_trade_rows": no_trade_rows,
        "rows": int(len(df)),
    }
    evidence = {"examples": examples[:5]} if count else ({"note": "NaN/zero OHLC rows are no-trade days"} if no_trade_rows else None)
    return CheckResult("Q1", status, metrics, evidence)


def check_q2(df: pd.DataFrame, kind: str = "candles", dataset_id: str = "dataset") -> CheckResult:
    """Q2 duplicate keys: (begin) for candles, (TRADEDATE) for daily,
    (SECID) for the securities listing."""
    key = {"candles": "begin", "daily": "TRADEDATE", "securities": "SECID"}[kind]
    if key not in df.columns:
        raise QualityError(f"Q2[{kind}]: missing key column {key!r} in {dataset_id}")
    dup_rows = int(df.duplicated(subset=[key], keep=False).sum())
    n_groups = int(df.duplicated(subset=[key]).sum())  # rows after the first occurrence
    status = "FAIL" if dup_rows else "PASS"
    examples: list[str] = []
    if dup_rows:
        dup_vals = df.loc[df.duplicated(subset=[key], keep=False), key].drop_duplicates()
        examples = _json_default(dup_vals.head(5).tolist())
    metrics = {"duplicate_rows": dup_rows, "duplicate_groups": n_groups, "rows": int(len(df))}
    return CheckResult("Q2", status, metrics, {"key": key, "examples": examples} if dup_rows else None)


def _active_sessions_count(
    ms_local: pd.Series, schedule: SessionSchedule
) -> tuple[list[str], int]:
    """Sessions observed at least once in the data + their total minutes."""
    minutes = ms_local.dt.hour * 60 + ms_local.dt.minute
    active: list[str] = []
    for name in schedule.enabled:
        slot = schedule._slots()[name]
        lo = slot.start.hour * 60 + slot.start.minute
        hi = slot.end.hour * 60 + slot.end.minute
        if ((minutes >= lo) & (minutes < hi)).any():
            active.append(name)
    if not active:
        # Degenerate: no bar falls into any session window -> cannot infer a
        # schedule; treat every observed minute as expected (gap check is no-op).
        active = list(schedule.enabled)
    total = sum(schedule.slot_minutes(name) for name in active)
    return active, total


def check_q3(
    df: pd.DataFrame,
    *,
    kind: str = "candles",
    dataset_id: str = "dataset",
    schedule: SessionSchedule | None = None,
) -> CheckResult:
    """Q3 missing bars vs the trading schedule.

    - ``candles``: per present day, expected minutes = active sessions that are
      observed anywhere in the dataset (adapts to eras without an evening
      session); missing = max(0, expected - actual - tolerance). Blocks when
      the missing fraction reaches ``fail_missing_ratio``.
    - ``daily``: expects weekdays over [min,max]; absent weekdays are holiday
      candidates (WARN); blocks only above ``daily_fail_missing_ratio``.
    """
    sched = schedule or SessionSchedule()
    if kind == "daily":
        tcol = "TRADEDATE"
        if tcol not in df.columns:
            raise QualityError(f"Q3[daily]: missing {tcol} in {dataset_id}")
        days = pd.to_datetime(df[tcol]).dt.normalize().drop_duplicates()
        if len(days) == 0:
            return CheckResult("Q3", "PASS", {"expected_days": 0, "present_days": 0, "missing_days": 0})
        dmin, dmax = days.min(), days.max()
        all_weekdays = pd.bdate_range(dmin, dmax)
        present = set(days.dt.date)
        missing_days = [d for d in all_weekdays.date if d not in present]
        expected = len(all_weekdays)
        actual = len(present)
        ratio = (len(missing_days) / expected) if expected else 0.0
        status = "FAIL" if ratio >= sched.daily_fail_missing_ratio else ("WARN" if missing_days else "PASS")
        metrics = {"expected_weekdays": expected, "present_days": actual,
                   "missing_days": len(missing_days), "missing_ratio": round(ratio, 4)}
        cand_holidays = [d.isoformat() for d in missing_days[:20]]
        evidence = {"candidate_holidays": cand_holidays}
        return CheckResult("Q3", status, metrics, evidence)

    if kind != "candles":
        raise ValueError(f"Q3: unknown kind {kind!r}")
    if "begin" not in df.columns:
        raise QualityError(f"Q3[candles]: missing 'begin' in {dataset_id}")
    if len(df) == 0:
        return CheckResult("Q3", "PASS", {"expected_minutes": 0, "actual_minutes": 0, "missing_minutes": 0})
    local = _locale_time(df, sched)
    day = local.dt.date
    minute_of_day = local.dt.hour * 60 + local.dt.minute
    frame = pd.DataFrame({"day": day, "min": minute_of_day})
    counts = frame.groupby("day")["min"].count()

    active, active_minutes = _active_sessions_count(local, sched)
    slack = sched.minute_tolerance_per_session * len(active)

    expected_total = int(active_minutes * len(counts))
    actual_total = int(counts.sum())
    short = (active_minutes - counts - slack).clip(lower=0)
    missing = int(short.sum())
    gap_days = int((short > 0).sum())
    ratio = (missing / expected_total) if expected_total else 0.0
    status = (
        "FAIL" if ratio >= sched.fail_missing_ratio
        else ("WARN" if missing or gap_days else "PASS")
    )
    worst = counts.idxmax() if len(counts) else None
    metrics = {
        "active_sessions": active,
        "expected_minutes": expected_total,
        "actual_minutes": actual_total,
        "missing_minutes": missing,
        "missing_ratio": round(ratio, 4),
        "gap_days": gap_days,
        "trading_days": int(len(counts)),
    }
    evidence: dict[str, Any] = {"weekday_used": str(worst)}
    if gap_days:
        evidence["sample_gap_days"] = _json_default(
            [str(d) for d in short[short > 0].index[:5]]
        )
    return CheckResult("Q3", status, metrics, evidence if gap_days else None)


def check_q5(df: pd.DataFrame, dataset_id: str = "dataset") -> CheckResult:
    """Q5 daily close jumps (WARN only, manual review list).

    Robust jump detection: a bar is flagged when ``|pct_change|`` exceeds
    ``max(Q5_ABS_FLOOR, 10 * MAD_sigma)`` where ``MAD_sigma = 1.4826 * MAD``.

    A plain ``10 * std`` version fails on real data in two ways, so we use the
    robust scale instead:
    - a smooth/drifting series has near-zero std, collapsing the threshold and
      flagging every ordinary bar (false WARN storm);
    - a single large outlier inflates std and thus masks itself (self-masking).
    MAD is not sensitive to either effect.
    """
    close_c = df.columns[df.columns.str.lower() == "close"][0]
    date_c = next((c for c in df.columns if c.lower() == "tradedate"), None)
    values = pd.to_numeric(df[close_c], errors="coerce")
    pct = values.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    pct_nz = pct.dropna()
    if len(pct_nz) > 2:
        med = pct_nz.median()
        mad = float((pct_nz - med).abs().median())
        robust_sigma = 1.4826 * mad
        threshold = max(Q5_ABS_FLOOR, 10.0 * robust_sigma)
    else:
        threshold = Q5_ABS_FLOOR
    jump = pct.abs() > threshold
    n_jumps = int(jump.sum()) if len(df) else 0
    status = "WARN" if n_jumps else "PASS"
    rows: list[dict[str, Any]] = []
    if n_jumps:
        # ``jump`` already has False for the NaT/NaN leading row (NaN.abs() > t
        # is False), so it is aligned to the frame index; no shift needed.
        idx = jump.fillna(False)
        for pos in df.index[idx][:5]:
            rows.append({
                "date": _json_default(df.at[pos, date_c]) if date_c else str(pos),
                "row": int(pos),
                "delta_pct": round(float(pct.at[pos]) * 100.0, 4),
            })
    metrics = {"n_jumps": n_jumps, "threshold_pct": round(threshold * 100.0, 6),
               "rows": int(len(df))}
    return CheckResult("Q5", status, metrics, {"examples": rows} if n_jumps else None)


def check_q10(df: pd.DataFrame, expected: Iterable[str], kind: str, dataset_id: str) -> CheckResult:
    """Q10 parquet-schema stability (fail-fast).

    Any mismatch (new or removed column) raises :class:`QualityError`; the
    pipeline must break loudly on a schema change, not silently ignore it.
    """
    expected_set = set(expected)
    actual_set = set(df.columns)
    if actual_set != expected_set:
        missing = sorted(expected_set - actual_set)
        added = sorted(actual_set - expected_set)
        raise QualityError(
            f"Q10[{kind}] {dataset_id}: schema mismatch "
            f"(missing={missing}, added={added}, expected={sorted(expected_set)})"
        )
    return CheckResult(
        "Q10", "PASS", {"n_columns": len(expected_set), "expected": sorted(expected_set)},
        {"match": True},
    )


# ---------------------------------------------------------------------------
# Summary checks (across all datasets of a run)
# ---------------------------------------------------------------------------


def check_q4(
    time_series: Mapping[str, pd.DataFrame],
    *,
    schedule: SessionSchedule | None = None,
    holiday_candidates_limit: int = 20,
) -> CheckResult:
    """Q4 time monotonicity, tz (UTC storage) and weekend/holiday candidates.

    Summary across all candle/daily datasets. ``weekend_days_present`` and
    ``candidate_holidays`` are WARN-level evidence (futures do trade on some
    weekends on FORTS); broken monotonicity or non-UTC candle timestamps FAIL.
    """
    sched = schedule or SessionSchedule()
    if not time_series:
        return CheckResult("Q4", "PASS", {"datasets": 0}, {"note": "no time-series datasets"})
    problems: list[dict[str, Any]] = []
    weekend_days: list[str] = []
    holiday_candidates: list[str] = []
    metrics: dict[str, Any] = {"datasets": int(len(time_series))}
    first_last: dict[str, Any] = {}
    for ds, df in time_series.items():
        if len(df) == 0:
            # Empty (legitimately absent) window: nothing to check; consistent
            # with Q3/Q6 which treat 0-row datasets as PASS (F2 VER-20261128-003).
            first_last[ds] = {"first": None, "last": None}
            continue
        if "begin" in df.columns:
            tcol = "begin"
            if df[tcol].dt.tz is None:
                problems.append({"dataset": ds, "issue": "begin not tz-aware"})
                continue
            if str(df[tcol].dt.tz) != "UTC":
                problems.append({"dataset": ds, "issue": f"begin tz {df[tcol].dt.tz} != UTC"})
            local = df[tcol].dt.tz_convert(sched.timezone)
            is_candle = True
        elif "TRADEDATE" in df.columns:
            local = pd.to_datetime(df["TRADEDATE"]).dt.normalize()
            tcol = "TRADEDATE"
            is_candle = False
        else:
            continue
        values = df[tcol]
        if not values.is_monotonic_increasing:
            problems.append({"dataset": ds, "issue": "timestamp column not monotonic increasing", "column": tcol})
        # weekend rows present
        wd = local.dt.dayofweek >= 5
        if wd.any():
            for d in local[wd].dt.date.drop_duplicates().sort_values(ascending=True)[:5]:
                weekend_days.append(f"{ds}:{d.isoformat()}")
        # weekday dates entirely absent within the span -> candidate holidays
        if is_candle:
            days_present = set(local.dt.normalize().dt.date)
            if len(days_present) > 2:
                dmin, dmax = min(days_present), max(days_present)
                for d in pd.bdate_range(dmin, dmax).date:
                    if d not in days_present:
                        holiday_candidates.append(f"{ds}:{d.isoformat()}")
        first_last[ds] = {
            "first": _json_default(values.iloc[0]),
            "last": _json_default(values.iloc[-1]),
        }
    metrics["weekend_days_present"] = len(weekend_days)
    metrics["holiday_candidates"] = len(holiday_candidates)
    metrics["first_last"] = first_last
    if problems:
        return CheckResult("Q4", "FAIL", metrics, {"problems": problems})
    if weekend_days or holiday_candidates:
        return CheckResult(
            "Q4", "WARN", metrics,
            {
                "weekend_examples": weekend_days[:10],
                "candidate_holidays": holiday_candidates[:holiday_candidates_limit],
            },
        )
    return CheckResult("Q4", "PASS", metrics, {"note": "monotonic UTC, no weekend/holiday candidates"})


def check_q6(
    evidence: pd.DataFrame | None,
    *,
    diff_threshold_pct: float = 0.1,
) -> CheckResult:
    """Q6 ISS-vs-T-Invest crosscheck on the Pass-4 intersection (composite, ADR-0009).

    ``evidence`` is the merged sample written by ingest pass 4 with columns
    ``[begin (UTC), iss_open, iss_high, iss_low, iss_close, tinkoff_open,
    tinkoff_high, tinkoff_low, tinkoff_close, diff_pct]`` (or ``None`` when the
    optional crosscheck was not run).

    The two feeds are the same MOEX tape: opens match to the tick and a
    broker-reconstructed 1m close always lies inside the exchange bar, so "every
    bar within 0.1%" is unachievable by construction. Q6 therefore PASSes when
    all of the composite "same tape" criteria hold (thresholds Q6_*):
      - open exact-match share >= ``Q6_OPEN_MATCH_MIN``;
      - T-Invest close inside ISS [low, high] share >= ``Q6_CLOSE_IN_RANGE_MIN``;
      - share of bars with |close diff| > threshold <= ``Q6_BARS_OVER_MAX``;
      - mean |close diff| <= ``Q6_MEAN_ABS_MAX`` (%);
      - on MSK days: mean |daily close diff| <= ``Q6_DAILY_MEAN_MAX`` and
        share of days above threshold <= ``Q6_DAILY_OVER_MAX``.
    A closed merge with no common bars is PASS (nothing to disagree on).
    """
    if evidence is None or len(evidence) == 0:
        return CheckResult("Q6", "PASS", {"n_common": 0},
                           {"note": "crosscheck data absent (Pass 4 optional)"})
    needed = ["begin", "iss_open", "iss_high", "iss_low", "iss_close",
              "tinkoff_open", "tinkoff_high", "tinkoff_low", "tinkoff_close"]
    if not set(needed).issubset(evidence.columns):
        return CheckResult(
            "Q6", "WARN", {"n_common": int(len(evidence))},
            {"note": "evidence lacks OHLC columns - rerun pass 4 to regenerate"},
        )
    frame = evidence.copy()
    frame["begin"] = pd.to_datetime(frame["begin"], utc=True)
    for c in needed[1:]:
        frame[c] = pd.to_numeric(frame[c], errors="coerce")
    # drop rows without a usable ISS price (no-trade / zero sentinel)
    frame = frame[frame["iss_close"].notna() & frame["iss_close"].ne(0)]
    n_common = int(len(frame))
    if n_common == 0:
        return CheckResult("Q6", "PASS", {"n_common": 0, "max_diff_pct": None},
                           {"note": "no usable overlapping bars between sources"})

    open_exact = float((frame["iss_open"] == frame["tinkoff_open"]).mean())
    close_in_range = float(
        ((frame["tinkoff_close"] >= frame["iss_low"]) &
         (frame["tinkoff_close"] <= frame["iss_high"])).mean()
    )
    abs_diff = frame["diff_pct"].abs() if "diff_pct" in frame else (
        (frame["tinkoff_close"] - frame["iss_close"]).abs() / frame["iss_close"] * 100.0
    )
    bars_over = float((abs_diff > diff_threshold_pct).mean())
    mean_abs = float(abs_diff.mean())

    frame["msk_day"] = frame["begin"].dt.tz_convert(DEFAULT_SESSION_TZ).dt.date
    last = frame.sort_values("begin").groupby("msk_day").tail(1)
    daily_diff = (
        (last["tinkoff_close"] - last["iss_close"]).abs() / last["iss_close"] * 100.0
    ).dropna()
    daily_mean_abs = float(daily_diff.mean()) if len(daily_diff) else 0.0
    daily_over = float((daily_diff > diff_threshold_pct).mean()) if len(daily_diff) else 0.0

    checks = {
        "open_exact_match": open_exact >= Q6_OPEN_MATCH_MIN,
        "close_in_range": close_in_range >= Q6_CLOSE_IN_RANGE_MIN,
        "bars_within_threshold": bars_over <= Q6_BARS_OVER_MAX,
        "mean_abs_diff": mean_abs <= Q6_MEAN_ABS_MAX,
        "daily_mean_abs_diff": daily_mean_abs <= Q6_DAILY_MEAN_MAX,
        "daily_within_threshold": daily_over <= Q6_DAILY_OVER_MAX,
    }
    ok = all(checks.values())
    metrics = {
        "n_common": n_common,
        "max_diff_pct": round(float(abs_diff.max()), 4),
        "mean_abs_diff_pct": round(mean_abs, 5),
        "bars_over_threshold_pct": round(bars_over * 100.0, 3),
        "open_exact_share": round(open_exact, 5),
        "close_in_range_share": round(close_in_range, 5),
        "daily_mean_abs_diff_pct": round(daily_mean_abs, 5),
        "daily_over_threshold_pct": round(daily_over * 100.0, 3),
        "threshold_pct": diff_threshold_pct,
        "composite": {k: bool(v) for k, v in checks.items()},
    }
    status = "PASS" if ok else "FAIL"
    evidence_notes = None if ok else {"composite": {k: bool(v) for k, v in checks.items()}}
    return CheckResult("Q6", status, metrics, evidence_notes)


def check_q7(
    contracts: pd.DataFrame,
    *,
    tolerance_days: int = 1,
) -> CheckResult:
    """Q7 roll/expiry: no data outside the contract's active window and no
    duplicate SECIDs (overlaps across expiry are only allowed inside
    [FRSTTRADE, LASTTRADEDATE]).

    ``contracts`` columns: SECID, ASSETCODE, FRSTTRADE, LASTTRADEDATE,
    data_min, data_max (dates or None).
    """
    if contracts is None or len(contracts) == 0:
        return CheckResult("Q7", "PASS", {"contracts": 0}, {"note": "no contracts in index"})
    df = contracts.copy()
    dup = int(df.duplicated(subset=["SECID"]).sum())
    outside_n = 0
    examples: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        fr = pd.to_datetime(row.get("FRSTTRADE"), errors="coerce")
        la = pd.to_datetime(row.get("LASTTRADEDATE"), errors="coerce")
        dmin = pd.to_datetime(row.get("data_min"), errors="coerce")
        dmax = pd.to_datetime(row.get("data_max"), errors="coerce")
        if pd.isna(fr) or pd.isna(la) or pd.isna(dmin) or pd.isna(dmax):
            continue
        toler = pd.Timedelta(days=tolerance_days)
        if dmin < fr - toler or dmax > la + toler:
            outside_n += 1
            if len(examples) < 5:
                examples.append({
                    "secid": row["SECID"], "data_min": dmin.date().isoformat(),
                    "data_max": dmax.date().isoformat(),
                    "FRSTTRADE": fr.date().isoformat(), "LASTTRADEDATE": la.date().isoformat(),
                })
    status = "FAIL" if (dup or outside_n) else "PASS"
    metrics = {"contracts": int(len(df)), "duplicate_secid": dup,
               "outside_window": outside_n, "tolerance_days": tolerance_days}
    return CheckResult("Q7", status, metrics, {"examples": examples} if (dup or outside_n) else None)


HISTORY_CUTOFF_YEAR = 2023


def check_q8(
    live_secids: Iterable[str],
    data_contracts: Mapping[str, tuple[date, date]],
    *,
    history_cutoff_year: int = HISTORY_CUTOFF_YEAR,
) -> CheckResult:
    """Q8 survivorship: historical (expired) contracts must be present.

    ``live_secids`` - current FORTS listing; ``data_contracts`` maps SECID to
    (min_date, max_date). If the data contains a period that predates
    ``history_cutoff_year`` (2019-2023 history) yet every SECID is live, the
    resolution in §3 failed - FAIL. Otherwise PASS.
    """
    live = set(live_secids)
    data = dict(data_contracts)
    n_data = len(data)
    n_live = len(live | set(data))
    dead = sorted(set(data) - live)
    has_history = any(
        pd.to_datetime(lo, errors="coerce").year <= history_cutoff_year
        for lo, _ in data.values() if lo is not None
    )
    status = "FAIL" if (n_data and has_history and not dead) else "PASS"
    metrics = {
        "n_live_in_index": len(live & set(data)),
        "n_resolved_historical": len(dead),
        "n_with_data": n_data,
        "has_pre_2024_history": bool(has_history),
        "history_cutoff_year": int(history_cutoff_year),
    }
    evidence = {
        "dead_secids": dead[:20],
        "live_sample": sorted(live & set(data))[:10],
    }
    return CheckResult("Q8", status, metrics, evidence)


def check_q9() -> CheckResult:
    """Q9 point-in-time by construction: raw rows describe an instant ``t`` and
    carry no future information; the feature/label layer (Phase 2) is where
    strict point-in-time contracts are enforced."""
    return CheckResult(
        "Q9", "PASS",
        {"by_construction": True},
        {"note": "raw data is point-in-time; feature/label point-in-time is enforced in Phase 2"},
    )


# ---------------------------------------------------------------------------
# Coordination
# ---------------------------------------------------------------------------


def run_dataset_checks(
    df: pd.DataFrame,
    *,
    kind: str,
    dataset_id: str,
    schedule: SessionSchedule | None = None,
) -> dict[str, CheckResult]:
    """Run the applicable per-dataset checks for one dataset.

    ``kind`` in {securities, daily, candles}. Q10 (schema) is checked FIRST and
    raises :class:`QualityError` on mismatch, before any other check so a broken
    schema cannot trigger confusing KeyErrors downstream.
    """
    expected = EXPECTED_SCHEMAS[kind]
    default_sched = schedule or SessionSchedule()
    checks: dict[str, CheckResult] = {
        "Q10": check_q10(df, expected, kind, dataset_id),
    }
    if kind in ("candles", "daily"):
        checks["Q1"] = check_q1(df, dataset_id, kind=kind)
        checks["Q2"] = check_q2(df, kind, dataset_id)
        checks["Q3"] = check_q3(df, kind=kind, dataset_id=dataset_id, schedule=default_sched)
        if kind == "daily":
            checks["Q5"] = check_q5(df, dataset_id)
    elif kind == "securities":
        checks["Q2"] = check_q2(df, "securities", dataset_id)
    else:
        raise ValueError(f"unknown dataset kind {kind!r}")
    return checks


def build_report(
    run_id: str,
    per_dataset: Mapping[str, Mapping[str, CheckResult]],
    summary: Mapping[str, CheckResult],
) -> dict[str, Any]:
    """Aggregate into the ``quality.json`` document (spec §7)."""
    return {
        "run_id": run_id,
        "datasets": {
            ds: {
                "status": dataset_overall_status(checks),
                "checks": {qid: to_jsonable(result) for qid, result in checks.items()},
            }
            for ds, checks in per_dataset.items()
        },
        "summary": {"checks": {qid: to_jsonable(result) for qid, result in summary.items()}},
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render the aggregate report as a Markdown status table."""
    lines: list[str] = [
        f"# Data Quality Report — `{report['run_id']}`",
        "",
        "## Datasets",
        "",
        "| dataset | status | checks |",
        "|---|---|---|",
    ]
    for ds, info in report["datasets"].items():
        cells = ", ".join(f"{qid}:{chk['status']}" for qid, chk in info["checks"].items())
        lines.append(f"| `{ds}` | {info['status']} | {cells} |")
    lines += ["", "### Check details", ""]
    for ds, info in report["datasets"].items():
        lines.append(f"#### `{ds}` ({info['status']})")
        lines.append("")
        lines.append("| check | status | metrics | evidence |")
        lines.append("|---|---|---|---|")
        for qid, chk in info["checks"].items():
            metrics = json.dumps(chk["metrics"], ensure_ascii=False, default=_json_default)
            evidence = json.dumps(chk.get("evidence"), ensure_ascii=False, default=_json_default)
            lines.append(f"| {qid} | {chk['status']} | `{metrics}` | `{evidence}` |")
        lines.append("")
    lines += ["## Summary checks", "", "| check | status | metrics |", "|---|---|---|"]
    for qid, chk in report["summary"]["checks"].items():
        metrics = json.dumps(chk["metrics"], ensure_ascii=False, default=_json_default)
        lines.append(f"| {qid} | {chk['status']} | `{metrics}` |")
    return "\n".join(lines)


def write_report_json(
    target: Any,
    report: Mapping[str, Any],
    *,
    overwrite: bool = False,
) -> None:
    """Write the aggregate quality report as JSON (data-ingest-cycle2 §4).

    ``target`` may be a directory (a ``quality.json`` is created inside it) or
    a full file path.
    """
    target = Path(target)
    if target.suffix == "" or target.is_dir():
        target = target / "quality.json"
    if target.exists() and not overwrite:
        raise FileExistsError(f"quality.json already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )


__all__ = [
    "BLOCKING_CHECKS",
    "SECURITIES_COLUMNS",
    "DAILY_COLUMNS",
    "CANDLES_COLUMNS",
    "EXPECTED_SCHEMAS",
    "DEFAULT_SESSION_TZ",
    "HISTORY_CUTOFF_YEAR",
    "QualityError",
    "CheckResult",
    "SessionSlot",
    "SessionSchedule",
    "to_jsonable",
    "dataset_overall_status",
    "summarize_status",
    "check_q1",
    "check_q2",
    "check_q3",
    "check_q5",
    "check_q6",
    "check_q7",
    "check_q8",
    "check_q9",
    "check_q10",
    "check_q4",
    "run_dataset_checks",
    "build_report",
    "render_markdown",
    "write_report_json",
]
