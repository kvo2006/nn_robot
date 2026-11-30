"""Tests for ``nn_robot.backtest.baselines`` (backtest-engine.md section 4).

Pure-function tests on synthetic label tables: daily-candidate selection,
always-long / momentum / random-entries masks. No network, tokens or data
lake; time is UTC (18:55 MSK == 15:55 UTC decision).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.backtest import baselines as bl

TZ = "UTC"
DAY1 = pd.Timestamp("2026-01-01", tz=TZ)
DAY2 = pd.Timestamp("2026-01-02", tz=TZ)
DAY3 = pd.Timestamp("2026-01-03", tz=TZ)


def bar(day: pd.Timestamp, hh_mm: str, secid: str = "A") -> dict:
    return {"secid": secid, "t0": day.replace(minute=0, second=0, microsecond=0)
            .replace(hour=int(hh_mm.split(":")[0]), minute=int(hh_mm.split(":")[1]))}


def candidate_df() -> pd.DataFrame:
    """Two contracts, several bars per day; some days outside the decision window."""
    rows = [
        # --- contract A, day 1: in-window cluster around 15:55 + one outlier
        bar(DAY1, "15:44"), bar(DAY1, "15:45"), bar(DAY1, "15:50"),
        bar(DAY1, "15:55:01"), bar(DAY1, "16:00"), bar(DAY1, "16:05"),
        bar(DAY1, "16:06"),            # outside the window -> excluded
        bar(DAY1, "10:10", secid="B"),  # B day1 has one out-of-window bar only
        # --- contract A, day 2: no bar inside the window -> the day is skipped
        bar(DAY2, "10:00"), bar(DAY2, "11:00"),
        bar(DAY2, "15:55", secid="B"),  # B day2 has a bar exactly at target
        # --- contract A, day 3: tie 15:45 vs 16:05 (both 10min off) -> earlier
        bar(DAY3, "15:45"), bar(DAY3, "16:05"),
    ]
    df = pd.DataFrame(rows).sort_values("t0").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# select_daily_candidates
# ---------------------------------------------------------------------------


def test_daily_selection_one_per_contract_day() -> None:
    df = candidate_df()
    sel = bl.select_daily_candidates(df)
    # Picked rows must all lie inside the window.
    picked_times = pd.to_datetime(sel["t0"], utc=True)
    secs = picked_times.dt.hour * 3600 + picked_times.dt.minute * 60 + picked_times.dt.second
    assert bool((secs >= 15 * 3600 + 45 * 60).all())
    assert bool((secs <= 16 * 3600 + 5 * 60).all())
    # Exactly one candidate per (secid, calendar day).
    keys = list(zip(sel["secid"], sel["t0"].dt.date))
    assert len(keys) == len(set(keys))
    # Contract A day 1 -> 15:55:01 (1 s from target, closest among the window);
    # A day 2 absent (no in-window bar); B day 2 -> 15:55; A day 3 -> 15:45 (tie-break earlier).
    expected = {
        ("A", DAY1.date()): "15:55",
        ("B", DAY2.date()): "15:55",
        ("A", DAY3.date()): "15:45",
    }
    by = {(r["secid"], r["t0"].date()): r["t0"].strftime("%H:%M")
          for _, r in sel.iterrows()}
    assert by == expected
    # B day 1 and A day 2 are skipped entirely.
    assert ("B", DAY1.date()) not in by
    assert ("A", DAY2.date()) not in by


def test_daily_selection_deterministic() -> None:
    df = candidate_df()
    a = bl.select_daily_candidates(df)
    b = bl.select_daily_candidates(df)
    assert list(a["t0"]) == list(b["t0"])
    assert list(a.index) == list(b.index)


def test_daily_selection_empty_and_guards() -> None:
    df = candidate_df()
    assert len(bl.select_daily_candidates(df.iloc[0:0])) == 0
    with pytest.raises(ValueError):
        bl.select_daily_candidates(df.drop(columns=["secid"]))
    with pytest.raises(ValueError):
        bl.select_daily_candidates(df, window_utc_min=("16:05", "15:45"))
    with pytest.raises(ValueError):
        bl.select_daily_candidates(df, time_utc="25:00")
    with pytest.raises(TypeError):
        bl.select_daily_candidates("nope")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# always_long mask + apply_mask
# ---------------------------------------------------------------------------


def test_always_long_all_true() -> None:
    df = candidate_df()
    sel = bl.select_daily_candidates(df)
    mask = bl.always_long_mask(sel)
    assert isinstance(mask, np.ndarray) and mask.dtype == bool
    assert mask.shape == (len(sel),)
    assert mask.all()


def test_apply_mask() -> None:
    df = candidate_df()
    sel = bl.select_daily_candidates(df)
    out = bl.apply_mask(sel, np.array([True, False, True]))
    assert len(out) == 2
    with pytest.raises(ValueError):
        bl.apply_mask(sel, np.array([True, False]))
    with pytest.raises(TypeError):
        bl.apply_mask(sel, np.array([1, 0, 1]))


# ---------------------------------------------------------------------------
# momentum_mask -- point-in-time, no current-day close
# ---------------------------------------------------------------------------


def momentum_fixture() -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """10 monotonically rising daily closes; candidates at days 5..9."""
    dates = pd.date_range("2026-01-01", periods=10, freq="D", tz=TZ)
    closes = pd.Series([100.0 + i for i in range(10)], index=dates)
    rows = [{"secid": "A", "t0": dates[d]} for d in range(5, 10)]
    cands = pd.DataFrame(rows)
    return cands, {"A": closes}


def test_momentum_baseline_and_threshold() -> None:
    cands, closes_map = momentum_fixture()
    mask = bl.momentum_mask(cands, closes_map, lookback=5, threshold=0.0)
    # Candidates are days 5..9 in a 0..9 series: prev = d-1, base = d-6 (local).
    expected = []
    for d in range(5, 10):
        prev, base = d - 1, d - 6
        if base < 0:
            expected.append(False)
        else:
            mom = (100.0 + prev) / (100.0 + base) - 1.0
            expected.append(mom >= 0.0)
    assert list(mask) == expected
    # Day D=5 has no history (base index -1) -> False; D>=6 -> mom>0 -> True.
    assert not bool(mask[0])
    assert mask[1:].all()


def test_momentum_point_in_time_ignores_current_day_close() -> None:
    """Changing close(D) must NOT change the mask (no lookahead); close(D-1) must."""
    cands, closes_map = momentum_fixture()
    lookback, thr = 5, 0.04
    base = bl.momentum_mask(cands, closes_map, lookback=lookback, threshold=thr)
    # Shock the CURRENT decision-day close (day index 7 = 2026-01-08) -> unmoved.
    shocked = closes_map["A"].copy()
    shocked.iloc[7] = 999.0
    after_shock = bl.momentum_mask(cands, {"A": shocked}, lookback=lookback, threshold=thr)
    assert list(after_shock) == list(base)
    # Shock the PREVIOUS day's close (day index 6) -> the D=7 candidate flips.
    prev_shock = closes_map["A"].copy()
    prev_shock.iloc[6] = 103.0    # 103/101 - 1 = 0.0198 < 0.04
    after_prev = bl.momentum_mask(cands, {"A": prev_shock}, lookback=lookback, threshold=thr)
    assert after_prev[2] != base[2]     # D=7 (index 2 of candidates)
    # Adding a value on a brand-new day AFTER all candidates (2026-01-11, not
    # present before) cannot shift any prev/base index -> unchanged mask.
    extended = closes_map["A"].copy()
    extended.loc[pd.Timestamp("2026-01-11", tz=TZ)] = 1.0
    assert list(bl.momentum_mask(cands, {"A": extended}, lookback=5, threshold=0.0)) == list(
        bl.momentum_mask(cands, closes_map, lookback=5, threshold=0.0)
    )


def test_momentum_missing_history_and_secid() -> None:
    cands, closes_map = momentum_fixture()
    # Candidate too early for the lookback -> False (no signal, deterministic).
    early = pd.DataFrame({"secid": ["A"], "t0": [pd.Timestamp("2026-01-02", tz=TZ)]})
    assert not bl.momentum_mask(early, closes_map, lookback=5, threshold=0.0)[0]
    # Unknown secid -> False.
    unknown = pd.DataFrame({"secid": ["ZZZ"], "t0": [pd.Timestamp("2026-01-06", tz=TZ)]})
    assert not bl.momentum_mask(unknown, closes_map, lookback=5, threshold=0.0)[0]
    # Degenerate denominator (zero close at the base position) -> False, never NaN.
    # D = 2026-01-06: prev = Jan 5 (idx 4), base = Jan 4 (idx 3).
    zero = closes_map["A"].copy()
    zero.iloc[3] = 0.0
    r = bl.momentum_mask(cands.head(1), {"A": zero}, lookback=1, threshold=0.0)
    assert not bool(r[0])


def test_momentum_guards() -> None:
    cands, closes_map = momentum_fixture()
    with pytest.raises(ValueError):
        bl.momentum_mask(cands, closes_map, lookback=0)
    with pytest.raises(ValueError):
        bl.momentum_mask(cands, closes_map, lookback=-1)
    with pytest.raises(TypeError):
        bl.momentum_mask(cands, closes_map, lookback=5.5)  # non-int lookback
    with pytest.raises(TypeError):
        bl.momentum_mask(cands, 42, lookback=5)  # daily_closes must be a mapping
    with pytest.raises(ValueError):
        bl.momentum_mask(cands, closes_map, lookback=5, threshold=float("nan"))


# ---------------------------------------------------------------------------
# random_entries_mask -- deterministic by seed
# ---------------------------------------------------------------------------


def test_random_entries_seed_reproducible() -> None:
    df = candidate_df()
    sel = bl.select_daily_candidates(df)
    m1 = bl.random_entries_mask(sel, fraction=0.5, seed=42)
    m2 = bl.random_entries_mask(sel, fraction=0.5, seed=42)
    other = bl.random_entries_mask(sel, fraction=0.5, seed=43)
    assert list(m1) == list(m2)
    assert list(m1) != list(other)
    for m in (m1, m2, other):
        assert len(m) == len(sel)
    # Fraction bounds are exact.
    assert not bl.random_entries_mask(sel, fraction=0.0, seed=1).any()
    assert bl.random_entries_mask(sel, fraction=1.0, seed=1).all()


def test_random_entries_guards() -> None:
    df = candidate_df()
    sel = bl.select_daily_candidates(df)
    with pytest.raises(ValueError):
        bl.random_entries_mask(sel, fraction=1.5, seed=0)
    with pytest.raises(ValueError):
        bl.random_entries_mask(sel, fraction=-0.1, seed=0)
    with pytest.raises(TypeError):
        bl.random_entries_mask(sel, fraction=0.5, seed="abc")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        bl.random_entries_mask(sel, fraction=True, seed=0)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# model_probability_mask -- step-8 serving policy (features.md section 9)
# ---------------------------------------------------------------------------


def test_model_probability_mask_selects_and_reports_missing() -> None:
    df = bl.select_daily_candidates(candidate_df())
    t0 = pd.to_datetime(df["t0"], utc=True)
    table = pd.DataFrame({
        "secid": [df["secid"].iloc[0], df["secid"].iloc[2]],
        "t0": [t0.iloc[0], t0.iloc[2]],
        "prob": [0.90, 0.40],
    })
    mask = bl.model_probability_mask(df, table, 0.50)
    assert mask.tolist() == [True, False, False]
    assert bl.missing_probability_mask(df, table).tolist() == [False, True, False]
    # mapping form (the spec's (secid, t0) index) is equivalent
    mapping = {(r.secid, pd.Timestamp(r.t0)): float(r.prob)
               for r in table.itertuples(index=False)}
    assert bl.model_probability_mask(df, mapping, 0.50).tolist() == mask.tolist()


def test_model_probability_mask_guards() -> None:
    df = bl.select_daily_candidates(candidate_df())
    with pytest.raises(ValueError):
        bl.model_probability_mask(df, {}, threshold=1.5)
    with pytest.raises(ValueError):
        bl.model_probability_mask(df, {}, threshold=float("nan"))
    with pytest.raises(TypeError):
        bl.model_probability_mask(df, {}, threshold=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        bl.probability_lookup(pd.DataFrame({"secid": ["A"], "t0": ["2026-01-05"],
                                            "prob": [float("nan")]}))
    with pytest.raises(ValueError):
        bl.probability_lookup(pd.DataFrame({"secid": ["A"], "t0": ["2026-01-05"],
                                            "prob": [0.5], "p": [0.5]}))
