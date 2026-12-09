"""F3/R4 passive-fill measurement tests (PLAN-20261209f, wave F3, pre-reg T-20261209-03).

Covers (pure, no real data):
  * chronological 70/15/15 day split + assertions;
  * QA coverage rule (mirror of ``ingest_shares.qa_candles_coverage``) and the
    deterministic universe selection from files;
  * Roll PIT half-spread (same-day covariance, h = sqrt(max(0, -cov))) and its
    PIT lookback (strictly prior days of the same name, min_valid);
  * the conservative fill model: fills only when ``low_{t+1} < P``, cross-day
    bars excluded, edge = saved - adverse_selection, segmentation train/val;
  * tercile tiering by train-median PIT h (narrow/mid/wide/none);
  * day-block bootstrap determinism (seeded) and the passive-sleeve monthly IR;
  * the §4.4/§5 F3 gate (PASS / PARTIAL / FAIL) and the ir_equiv_lowturn anchor;
  * config ``from_yaml`` parsing with top-level key.
"""
from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.passive_fill import (DaySplit, PassiveFillConfig,
                                        TierStats, _bootstrap_ci, _sleeve_ir,
                                        assign_tiers, coverage_of,
                                        day_roll_half_spread, evaluate_gate,
                                        ir_equiv_lowturn, pit_h_per_bar,
                                        simulate_name, split_on_days,
                                        tier_stats, universe_names)

CFG = PassiveFillConfig()


def _cfg(**kw) -> PassiveFillConfig:
    return PassiveFillConfig(**kw)


# ---------------------------------------------------------------------------
# split
# ---------------------------------------------------------------------------
def test_split_on_days_chronological_701515():
    start = date(2020, 1, 1)
    days = [start + pd.Timedelta(days=i) for i in range(200)]
    s = split_on_days(days, 0.15, 0.15)
    assert s.total == 200
    assert s.n_train == 200 - 30 - 30
    assert s.n_val == 30 and s.n_test == 30
    assert s.chronology_ok()
    assert s.val_start == days[140]
    assert s.test_start == days[170]
    assert s.segment_of(days[0]) == "train"
    assert s.segment_of(days[150]) == "val"
    assert s.segment_of(days[190]) == "test"
    assert s.as_payload()["val_frac"] == pytest.approx(0.15, abs=1e-6)
    assert s.as_payload()["test_frac"] == pytest.approx(0.15, abs=1e-6)


def test_split_on_days_rejects_too_small():
    with pytest.raises(ValueError):
        split_on_days([date(2020, 1, i) for i in range(1, 20)], 0.15, 0.15)


# ---------------------------------------------------------------------------
# coverage + universe
# ---------------------------------------------------------------------------
def _write_name(root: Path, name: str, days: dict, bars_per_day: int,
                tz: str | None = "UTC"):
    """days: mapping date->n_bars; NaN bars for missing volume are allowed."""
    rows = []
    for d, n_bars in days.items():
        base = pd.Timestamp(d)
        begin = pd.date_range(base.replace(hour=9, minute=30, second=0),
                              periods=n_bars, freq="min")
        if tz:
            begin = begin.tz_localize(tz)
        for i, b in enumerate(begin):
            p = 100.0 + i
            rows.append((b, p - 1, p, p + 1, p, 1 if i < bars_per_day else 0))
    df = pd.DataFrame(rows, columns=["begin", "open", "high", "low",
                                     "close", "volume"])
    p = root / name
    p.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p / "1m.parquet")


def test_coverage_and_universe(tmp_path):
    root = tmp_path / "candles"
    days_a = {"2020-01-02": 60, "2020-01-03": 60, "2020-01-06": 60}
    days_b = {"2020-01-02": 60, "2020-01-03": 4, "2020-01-06": 60}
    _write_name(root, "A", days_a, bars_per_day=60)
    _write_name(root, "B", days_b, bars_per_day=60)
    ca = coverage_of("A", str(root), 50)
    cb = coverage_of("B", str(root), 50)
    assert math.isclose(ca, 1.0)
    assert math.isclose(cb, 2 / 3)
    assert coverage_of("NOPE", str(root), 50) == 0.0
    univ = universe_names(str(root), 0.95, 50)
    assert univ == ["A"]


# ---------------------------------------------------------------------------
# Roll PIT half-spread
# ---------------------------------------------------------------------------
def test_day_roll_half_spread_sawtooth():
    # closes [10,9,10,9,10,9] -> deltas [-1,+1,-1,+1,-1]; cov=-4/3 => h=sqrt(4/3)
    close = np.array([10.0, 9.0, 10.0, 9.0, 10.0, 9.0])
    day = np.array([7, 7, 7, 7, 7, 7])
    roll = day_roll_half_spread(close, day)
    assert roll == {7: math.sqrt(4.0 / 3.0)}


def test_day_roll_half_spread_positive_cov_clamped_zero():
    # monotonic closes -> cov>0 -> h = 0 (conservative floor)
    close = np.array([10.0, 11.0, 12.0, 13.0])
    day = np.array([7, 7, 7, 7])
    roll = day_roll_half_spread(close, day)
    assert roll == {7: 0.0}


def test_day_roll_half_spread_excludes_cross_day():
    # two days with opposite covariance; the joined delta (last bar of day1 ->
    # first bar of day2) must NOT enter any pair
    close = np.array([10.0, 9.0, 10.0, 9.0, 10.0, 9.0,     # day1 sawtooth
                      5.0, 6.0, 7.0, 8.0, 9.0, 10.0])     # day2 monotonic
    day = np.array([1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2])
    roll = day_roll_half_spread(close, day)
    # day1: cov -4/3 -> h sqrt(4/3); day2: cov 0 -> h 0
    assert roll == {1: math.sqrt(4.0 / 3.0), 2: 0.0}


def test_day_roll_half_spread_min_pairs():
    close = np.array([10.0, 9.0, 10.0, 9.0])
    day = np.array([7, 7, 7, 7])
    roll = day_roll_half_spread(close, day, min_pairs=3)
    # only 2 pairs -> skipped
    assert 7 not in roll


def test_pit_h_per_bar_strictly_prior_and_min_valid():
    days = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    roll = {2: 0.1, 3: 0.2, 4: 0.05, 5: 0.3}
    h = pit_h_per_bar(days, roll, window=20, min_valid=1)
    assert np.isnan(h[0])                  # day 1: no prior days
    assert np.isnan(h[1])                  # day 2: strictly prior days = {1} -> NaN
    assert math.isclose(h[2], 0.1)         # day 3: prior {2} -> 0.1
    # day 5: prior {2,3,4} -> median([0.1,0.2,0.05]) = 0.1
    assert math.isclose(h[4], 0.1)
    # min_valid=2 -> day 3 (prior {2} only) is NaN
    h2 = pit_h_per_bar(days, roll, window=20, min_valid=2)
    assert math.isnan(h2[2])
    assert math.isclose(h2[3], 0.15)       # prior {2,3} -> median 0.15


def test_pit_h_windowed():
    days = np.arange(1, 30, dtype=np.int64)
    roll = {d: float(d) for d in range(1, 30)}
    h = pit_h_per_bar(days, roll, window=3, min_valid=1)
    # day 20: prior 3 days {17,18,19} -> median 18.0
    assert math.isclose(h[19], 18.0)


# ---------------------------------------------------------------------------
# fill simulation
# ---------------------------------------------------------------------------
def _rising_mid_frame(n_day1, n_day2):
    """Two days; mid rises 1/tick; low=mid-2, high=mid+2, close=high, vol=1."""
    n = n_day1 + n_day2
    mid = 100.0 + np.arange(n, dtype=float)
    high = mid + 2.0
    low = mid - 2.0
    close = high.copy()
    volume = np.ones(n, dtype=float)
    day_ord = np.concatenate([np.full(n_day1, 1000, dtype=np.int64),
                              np.full(n_day2, 2000, dtype=np.int64)])
    start = pd.Timestamp("2020-01-02")
    days = (start + pd.to_timedelta(day_ord - 1000, unit="D")
            ).to_numpy().astype("datetime64[ns]")
    split = DaySplit(train_start=date.fromordinal(1000),
                     val_start=date.fromordinal(1300),
                     test_start=date.fromordinal(2000),
                     n_train=n_day1, n_val=n_day2, n_test=0, total=n)
    return high, low, close, volume, day_ord, days, split


def test_simulate_name_fills_and_edge_telescope():
    high, low, close, volume, day_ord, days, split = _rising_mid_frame(12, 12)
    h = np.full(len(close), 0.5)            # h<1 -> every candidate fills
    res = simulate_name(high, low, close, volume, h, days, day_ord, CFG, split,
                        "share")
    # residual window is +6 bars: bars within 6 of a day boundary and of the
    # frame end are excluded -> day1 candidate bars {0..5}, day2 {12..17}
    assert res["n_fills_train"] == 6
    assert res["n_fills_val"] == 6
    assert res["n_fills_train"] + res["n_fills_val"] == len(res["fills_day"])
    # edge = mean(mid t+2..t+6) - P ; P = mid_t - 0.5 ; drift +1/tick
    # -> edge 4.5 (price units) -> edge_bp = 4.5/P*1e4 ~ 450 shrinking with mid
    assert np.all(res["fills_edge_bp"] > 380)
    # telescope: edge == saved - as in bps
    saved = res["fills_saved_bp"]
    asv = res["fills_as_bp"]
    edge = res["fills_edge_bp"]
    assert np.allclose(edge, saved - asv, rtol=1e-6, atol=1e-5)
    # first filled bar (t=0): edge = 4.5 / 99.5 * 1e4
    assert math.isclose(res["fills_edge_bp"][0],
                        4.5 / 99.5 * 1e4, rel_tol=1e-9)
    # segmentation: day1 ord 1000 -> train, day2 ord 2000 -> val
    assert np.all(res["fills_seg"] == np.concatenate(
        [np.zeros(6), np.ones(6)]).astype(np.int64))


def test_simulate_name_no_fill_when_limit_never_traded_through():
    high, low, close, volume, day_ord, days, split = _rising_mid_frame(12, 12)
    h = np.full(len(close), 2.0)            # h=2 -> low_{t+1} never < P (drift +1)
    res = simulate_name(high, low, close, volume, h, days, day_ord, CFG, split,
                        "share")
    assert res["n_fills_train"] == 0 and res["n_fills_val"] == 0
    assert res["n_attempts_train"] == 6 and res["n_attempts_val"] == 6


def test_simulate_name_nan_h_never_candidate():
    high, low, close, volume, day_ord, days, split = _rising_mid_frame(12, 12)
    h = np.full(len(close), np.nan)
    res = simulate_name(high, low, close, volume, h, days, day_ord, CFG, split,
                        "share")
    assert res["n_fills_train"] == 0 and res["n_attempts_train"] == 0


def test_simulate_name_too_short_frame_empty():
    high = np.array([100.0, 100.0])
    low = np.array([99.0, 99.0])
    close = np.array([101.0, 101.0])
    volume = np.ones(2)
    h = np.full(2, 0.1)
    split = DaySplit(date.fromordinal(1000), date.fromordinal(1300),
                     date.fromordinal(2000), 0, 0, 0, 0)
    res = simulate_name(high, low, close, volume, h,
                        np.array(["2020-01-02"], dtype="datetime64[ns]"),
                        np.array([1000, 1000]), CFG, split, "share")
    assert res["n_fills_train"] == 0 and res["n_attempts_train"] == 0


# ---------------------------------------------------------------------------
# tiers
# ---------------------------------------------------------------------------
def test_assign_tiers_terciles():
    meds = {"a": 0.01, "b": 0.02, "c": 0.03, "d": 0.04, "e": None}
    t = assign_tiers(meds)
    assert t["a"] == "narrow" and t["b"] == "narrow"
    assert t["c"] == "mid"
    assert t["d"] == "wide"
    assert t["e"] == "none"


def test_assign_tiers_all_nan():
    t = assign_tiers({"a": None, "b": None})
    assert t == {"a": "none", "b": "none"}


# ---------------------------------------------------------------------------
# aggregation: bootstrap + sleeve IR
# ---------------------------------------------------------------------------
def test_bootstrap_ci_deterministic():
    day = np.array([1, 1, 1, 2, 2, 3, 4, 5], dtype=np.int64)
    edge = np.array([10.0, 11.0, 9.0, 12.0, 8.0, 11.0, 10.0, 9.0])
    a = _bootstrap_ci(day, edge, b=200, seed=20261209)
    b = _bootstrap_ci(day, edge, b=200, seed=20261209)
    assert a == b
    assert a[0] < a[1]
    # point estimate inside
    assert a[0] <= np.mean(edge) <= a[1]


def test_bootstrap_ci_too_few():
    assert _bootstrap_ci(np.array([1]), np.array([5.0]), b=200, seed=1) is None


def test_sleeve_ir_monthly():
    months = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    edge = np.array([100.0, 100.0, -50.0, -50.0, 200.0, 200.0])
    ir, n = _sleeve_ir(months, edge)
    assert n == 3
    # monthly sums (bps) [200,-100,400] -> pct [2.0,-1.0,4.0]
    m = np.array([2.0, -1.0, 4.0])
    assert math.isclose(ir, m.mean() / m.std(ddof=1), rel_tol=1e-9)
    # too few months
    assert _sleeve_ir(np.array([0, 1]), np.array([1.0, 2.0]))[0] is None


def test_ir_equiv_lowturn_anchor():
    # (1.65 bp * 5.538 units / 100) / 1.6529 -> ~0.0553 -> grossIR 0.3451+~0.055 = ~0.40
    d = ir_equiv_lowturn(1.65, CFG)
    assert math.isclose(d, (1.65 * 5.538 / 100.0) / 1.6529, rel_tol=1e-9)
    assert 0.05 < d < 0.06


# ---------------------------------------------------------------------------
# gate
# ---------------------------------------------------------------------------
def _ts(n, edge, saved=1.0, asv=1.0, hh=1.0, ci=(0.0, 1.0),
        rate=0.5, days=10, names=3, ir=0.1, months=36):
    return TierStats("wide", "train", n, int(n / rate) if rate else 0, rate,
                     edge, edge, ci, saved, asv, hh, days, names, ir, months)


def test_gate_pass():
    g = evaluate_gate(_ts(6000, 1.70, ci=(1.0, 2.5)),
                      _ts(500, 0.60, ci=(0.1, 1.1)), CFG)
    assert g.verdict == "PASS"
    assert g.bits["train_edge_ge_165"] and g.bits["val_edge_ge_05"]


def test_gate_partial():
    g = evaluate_gate(_ts(100, 1.20, ci=(0.0, 2.0)),
                      _ts(50, 0.10, ci=(0.0, 0.5)), CFG)
    assert g.verdict == "PARTIAL"
    assert not g.bits["train_edge_ge_165"]
    assert g.bits["train_edge_ge_10"] and g.bits["val_edge_gt_0"]


def test_gate_fail_below_one():
    g = evaluate_gate(_ts(6000, 0.90, ci=(-0.5, 2.0)),
                      _ts(500, 0.6, ci=(0.1, 1.0)), CFG)
    assert g.verdict == "FAIL"


def test_gate_requires_n_and_val():
    # high train edge but too few fills -> not PASS
    g = evaluate_gate(_ts(10, 1.70), _ts(5, 0.6), CFG)
    assert g.verdict == "FAIL"
    # high train edge+n but val non-positive -> not PASS
    g = evaluate_gate(_ts(6000, 1.70), _ts(500, -0.2), CFG)
    assert g.verdict == "FAIL"


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
def test_config_from_yaml_with_key(tmp_path):
    p = tmp_path / "cfg.yaml"
    p.write_text("passive_fill:\n  val_frac: 0.12\n", encoding="utf-8")
    cfg = PassiveFillConfig.from_yaml(str(p))
    assert math.isclose(cfg.val_frac, 0.12)
    assert math.isclose(cfg.coverage_min, 0.95)   # defaults survive


def test_config_from_yaml_missing_key(tmp_path):
    p = tmp_path / "cfg.yaml"
    p.write_text("other:\n  x: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        PassiveFillConfig.from_yaml(str(p))
