"""Tests for scripts/dd_envelope.py (PLAN-20261205 W0.4, S2 frequency-cap).

Pure-helper coverage only (sequential portfolio walk, outcome sampling,
per-month PnL/DD aggregations, union-day ranking, month coding). The heavy
real-data envelope (pool build across the frozen long+short labels) is
exercised by the CLI acceptance run, not a unit test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.dd_envelope import (
    _month_codes,
    _monthly_arrays,
    entry_union_rank,
    net_outcomes,
    portfolio_walk,
    sample_outcomes,
)


def test_month_codes_contiguous():
    days = pd.to_datetime(["2020-01-05", "2020-01-20", "2020-03-10", "2020-04-01"])
    codes = _month_codes(pd.Series(days))
    assert codes.dtype == np.int64
    # Jan=0, Mar=2 (Feb missing), Apr=3 -> contiguous index array
    assert codes.tolist() == [0, 0, 2, 3]
    assert int(codes.max()) + 1 == 4


def test_entry_union_rank_alignment():
    day = np.array(["2020-01-01", "2020-01-02", "2020-01-05"],
                   dtype="datetime64[ns]")
    t1 = np.array(["2020-01-02", "2020-01-06", "2020-01-06"],
                  dtype="datetime64[ns]")
    day_seq, t1_rank = entry_union_rank(day, t1)
    # union = {1,2,5,6} -> dense ranks 0..3
    assert day_seq.tolist() == [0, 1, 2]
    assert t1_rank.tolist() == [1, 3, 3]


def test_portfolio_walk_concurrent_cap():
    # 5 rows, all same day/month, distinct clusters, costs fine.
    # max_positions=3 -> only the first 3 enter despite trades_per_month=10.
    day_rank = np.zeros(5, dtype=np.int64)
    release = np.arange(5, dtype=np.int64) + 10      # all held past the day
    cluster = np.array(["A", "B", "C", "D", "E"], dtype=object)
    c_r = np.full(5, 0.02)
    month = np.zeros(5, dtype=np.int64)
    ent, n_per_month = portfolio_walk(
        day_rank, release, cluster, c_r, month,
        trades_per_month=10, max_positions=3)
    assert int(ent.sum()) == 3
    assert n_per_month.tolist() == [3]


def test_portfolio_walk_one_per_cluster():
    # same day, 4 rows but only 2 clusters -> second of each same-cluster blocked.
    day_rank = np.zeros(4, dtype=np.int64)
    release = np.arange(4, dtype=np.int64) + 10
    cluster = np.array(["A", "B", "A", "B"], dtype=object)
    c_r = np.full(4, 0.02)
    month = np.zeros(4, dtype=np.int64)
    ent, _ = portfolio_walk(day_rank, release, cluster, c_r, month,
                            trades_per_month=10, max_positions=3)
    assert ent.tolist() == [True, True, False, False]


def test_portfolio_walk_monthly_cap_and_cost_filter():
    day_rank = np.zeros(5, dtype=np.int64)
    release = np.arange(5, dtype=np.int64) + 10
    cluster = np.array(["A", "B", "C", "D", "E"], dtype=object)
    c_r = np.array([0.02, 0.02, 0.20, 0.02, 0.02])   # row 2 above cost_r_max
    month = np.zeros(5, dtype=np.int64)
    ent, n_per_month = portfolio_walk(
        day_rank, release, cluster, c_r, month,
        trades_per_month=2, max_positions=3, cost_r_max=0.10)
    assert ent.tolist() == [True, True, False, False, False]
    assert n_per_month.tolist() == [2]


def test_portfolio_walk_release_frees_slot():
    # row0 releases on day 1 (rank 1), row1 wants day 1 -> allowed (slot freed)
    day_rank = np.array([0, 1, 1], dtype=np.int64)
    release = np.array([1, 9, 9], dtype=np.int64)
    cluster = np.array(["A", "B", "C"], dtype=object)
    c_r = np.full(3, 0.02)
    month = np.zeros(3, dtype=np.int64)
    ent, _ = portfolio_walk(day_rank, release, cluster, c_r, month,
                            trades_per_month=10, max_positions=1)
    assert ent.tolist() == [True, True, False]   # row2 sees 1 still held


def test_sample_outcomes_matches_prob():
    rng = np.random.default_rng(42)
    loss = np.array([-1.0, -0.5, -0.9])
    k_tp = 1.65
    out = sample_outcomes(rng, 200_000, 0.5, k_tp, loss)
    assert out.shape == (200_000,)
    frac_win = float(np.mean(out == k_tp))
    assert abs(frac_win - 0.5) < 0.01
    # all draws come from {k_tp} U loss_pool
    allowed = set([float(k_tp)]) | set(map(float, loss))
    assert set(np.round(out, 6)) <= allowed


def test_net_outcomes_subtracts_cr():
    gross = np.array([1.65, -1.0, 0.3])
    c = np.array([0.05, 0.07, 0.02])
    net = net_outcomes(gross, c)
    np.testing.assert_allclose(net, [1.60, -1.07, 0.28])


def test_monthly_arrays_sums_and_dd():
    # 3 entered rows in month 0, r = [+1.65, -2.0, +0.3]; cumulative path
    # [1.65, -0.35, -0.05] -> intra-month DD = -0.35R; pnl = 0.4*sum(r)
    entered = np.array([True, True, True], dtype=bool)
    r_sim = np.array([1.65, -2.0, 0.3])
    month_idx = np.zeros(3, dtype=np.int64)
    pnl, dds = _monthly_arrays(entered, r_sim, month_idx, 1)
    assert abs(pnl[0] - 0.4 * (-0.05)) < 1e-9
    assert abs(dds[0] - 0.4 * (-0.35)) < 1e-9


def test_monthly_arrays_windowed_dd():
    # two months: month0 [+1.65, -2.0] -> cum min -0.35R; month1 [-0.5] -> -0.5R
    entered = np.array([True, True, True], dtype=bool)
    r_sim = np.array([1.65, -2.0, -0.5])
    month_idx = np.array([0, 0, 1], dtype=np.int64)
    pnl, dds = _monthly_arrays(entered, r_sim, month_idx, 2)
    assert abs(dds[0] - 0.4 * (-0.35)) < 1e-9
    assert abs(dds[1] - 0.4 * (-0.5)) < 1e-9
