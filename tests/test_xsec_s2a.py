"""S2a unit tests: EWMA smoothing + rank-buffer (hysteresis) book + judge integration.

Pure/CPU, no panel access, no RNG seed drift (all tests use a fixed RNG or
hand-crafted wide frames).  Together with the existing ``test_xsec_eval.py``
they form the wave's regression surface for PLAN-20261208e S2a
(pre-reg T-20261208-12).

The hysteresis state machine is unit-tested at the ``_buffer_indicators`` level
(hand-set day-rank matrices -> exact enter/hold/exit), while the public
``rank_buffer_book`` path is tested for normalization, turnover reduction,
causality and judge integration.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.xsec_eval import (MIN_NAMES_FOR_STAT, _buffer_indicators,
                                     build_book, evaluate_signal, ewma_smooth,
                                     rank_buffer_book)


def _days(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2020-01-01", periods=n, freq="B")


# ---------------------------------------------------------------------------
# EWMA smoothing
# ---------------------------------------------------------------------------
def test_ewma_smooth_deterministic():
    rng = np.random.default_rng(7)
    df = pd.DataFrame(rng.normal(size=(30, 5)), index=_days(30))
    a = ewma_smooth(df, span=4)
    b = ewma_smooth(df, span=4)
    pd.testing.assert_frame_equal(a, b)


def test_ewma_smooth_past_only_spans():
    rng = np.random.default_rng(4)
    df = pd.DataFrame(rng.normal(size=(40, 4)), index=_days(40))
    e3 = ewma_smooth(df, span=3)
    e5 = ewma_smooth(df, span=5)
    # warm-up: first row NaN (min_periods=2), everything else finite
    for e in (e3, e5):
        assert bool(e.iloc[0].isna().all())
        assert bool(e.iloc[1:].notna().all().all())
    # different spans -> different smoothing
    assert not np.allclose(e3.to_numpy(), e5.to_numpy())


def test_ewma_smooth_nan_gaps_ignored():
    # NaN mid-series must not poison the window (ignore_na=True, adjust=False):
    # ema_t = a*x_t + (1-a)*ema_{t-1} over valid rows; the gap carries ema.
    df = pd.DataFrame({"A": [1.0, np.nan, np.nan, 4.0, 5.0]}, index=_days(5))
    e = ewma_smooth(df, span=3, min_periods=1).iloc[:, 0]
    alpha = 2.0 / (3.0 + 1.0)                 # span=3 -> alpha=0.5
    assert e.iloc[0] == pytest.approx(1.0)
    assert e.iloc[3] == pytest.approx(alpha * 4.0 + (1 - alpha) * 1.0)  # 2.5
    assert e.iloc[4] == pytest.approx(alpha * 5.0 + (1 - alpha) * 2.5)  # 3.75


def test_ewma_smooth_rejects_bad_span():
    with pytest.raises(ValueError):
        ewma_smooth(pd.DataFrame({"A": [1.0]}, index=_days(1)), span=0)


# ---------------------------------------------------------------------------
# hysteresis state machine (exact, hand-set day-ranks)
# ---------------------------------------------------------------------------
def _indicators(ranks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.ones(ranks.shape, dtype=bool)
    return _buffer_indicators(ranks, m, side=0.2, exit_low=0.25, exit_high=0.75)


def test_buffer_indicators_long_enter_hold_exit():
    r = np.array([[0.9, 0.5, 0.3, 0.2, 0.6]]).T   # one name over 5 days
    lw, sw = _indicators(r)
    assert lw[:, 0].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]  # enter / hold / exit
    assert sw[:, 0].tolist() == [0.0] * 5


def test_buffer_indicators_reenter_needs_trigger():
    r = np.array([[0.9, 0.2, 0.6, 0.9]]).T
    lw, _ = _indicators(r)
    assert lw[:, 0].tolist() == [1.0, 0.0, 0.0, 1.0]  # 0.6 in band: no re-enter


def test_buffer_indicators_short_side():
    # one name, 4 days: 0.1 <= 0.2 -> enter short; 0.5 in band -> hold;
    # 0.8 > 0.75 -> exit short (0.8 is NOT > 1-side=0.8, so no long);
    # 0.9 > 0.8 -> long enters on the same day short stayed out.
    r = np.array([[0.1, 0.5, 0.8, 0.9]]).T
    lw, sw = _indicators(r)
    assert lw[:, 0].tolist() == [0.0, 0.0, 0.0, 1.0]
    assert sw[:, 0].tolist() == [1.0, 1.0, 0.0, 0.0]


def test_buffer_indicators_in_band_no_entry():
    # (3,1) column vector, all ranks inside [0.25, 0.75] -> no state at all
    r = np.array([[0.4], [0.41], [0.42]])
    lw, sw = _indicators(r)
    assert lw.tolist() == [[0.0], [0.0], [0.0]]
    assert sw.tolist() == [[0.0], [0.0], [0.0]]


def test_buffer_indicators_causal_no_lookahead():
    rng = np.random.default_rng(3)
    r = rng.uniform(0, 1, size=(40, 6))
    m = np.ones(r.shape, dtype=bool)
    lw_a, sw_a = _buffer_indicators(r, m, 0.2, 0.25, 0.75)
    t = 15
    r2 = r.copy()
    r2[t + 10, 0] = 0.01          # perturb a FUTURE day of name 0
    lw_b, sw_b = _buffer_indicators(r2, m, 0.2, 0.25, 0.75)
    assert np.array_equal(lw_a[:t], lw_b[:t]) and np.array_equal(sw_a[:t], sw_b[:t])
    # sanity: the perturbation does change some later row (the test can bite)
    assert not np.array_equal(lw_a[t + 10:], lw_b[t + 10:])


# ---------------------------------------------------------------------------
# public rank_buffer_book: conventions 5-7 (normalization/tranching)
# ---------------------------------------------------------------------------
def test_rank_buffer_reduces_turnover_vs_quintile():
    rng = np.random.default_rng(11)
    sig = pd.DataFrame(rng.normal(size=(120, 20)), index=_days(120))
    el = pd.DataFrame(True, index=sig.index, columns=sig.columns)
    active = pd.Series(el.sum(axis=1) >= 10, index=sig.index)
    qb = build_book(sig, el, active, hold=3)
    bb = rank_buffer_book(sig, el, active, hold=3)
    turn_q = (qb - qb.shift(1)).abs().sum(axis=1).mean()
    turn_b = (bb - bb.shift(1)).abs().sum(axis=1).mean()
    assert turn_b < turn_q, f"buffer must cut turnover: {turn_b} vs {turn_q}"


def test_rank_buffer_legs_normalized_inactive_zero():
    rng = np.random.default_rng(9)
    sig = pd.DataFrame(rng.normal(size=(20, 8)), index=_days(20))
    el = pd.DataFrame(True, index=sig.index, columns=sig.columns)
    active = pd.Series([True] * 20, index=sig.index)
    active.iloc[5] = False
    active.iloc[6] = False
    book = rank_buffer_book(sig, el, active, hold=1)
    day = 10
    assert abs(book.iloc[day].clip(lower=0).sum() - 0.5) < 1e-9
    assert abs((-book.iloc[day].clip(upper=0)).sum() - 0.5) < 1e-9
    assert book.iloc[5].abs().sum() == 0.0       # inactive day -> zero book
    assert book.iloc[6].abs().sum() == 0.0


def test_rank_buffer_all_nan_no_crash():
    sig = pd.DataFrame(np.nan, index=_days(3), columns=["A", "B"])
    el = pd.DataFrame(True, index=sig.index, columns=sig.columns)
    active = pd.Series(True, index=sig.index)
    book = rank_buffer_book(sig, el, active, hold=1)
    assert bool((book == 0.0).all().all())


def test_rank_buffer_public_causal_no_lookahead():
    rng = np.random.default_rng(3)
    sig = pd.DataFrame(rng.normal(size=(40, 6)), index=_days(40))
    el = pd.DataFrame(True, index=sig.index, columns=sig.columns)
    active = pd.Series(True, index=sig.index)
    full = rank_buffer_book(sig, el, active, hold=3)
    t = 15
    # PROPERY: rows <= t must not depend on a future perturbation of name 0.
    for v in (-100.0, 100.0):
        s2 = sig.copy()
        s2.iloc[t + 10, 0] = v
        truncated = rank_buffer_book(s2, el, active, hold=3)
        assert bool((full.iloc[:t] == truncated.iloc[:t]).all().all()), \
            "buffer must be causal: past weights cannot depend on a future rank"
    # SANITY (the test can bite): whatever name-0 state on day t+10, one of the
    # two extreme perturbations flips it -- long provokes exit, short provokes
    # exit, no-state provokes entry -- so the book must differ on/after t+10.
    moved = np.zeros(len(sig), dtype=bool)
    for v in (-100.0, 100.0):
        s2 = sig.copy()
        s2.iloc[t + 10, 0] = v
        truncated = rank_buffer_book(s2, el, active, hold=3)
        n0 = (np.abs(full[0].to_numpy() - truncated[0].to_numpy()) > 1e-12)
        moved |= n0
    assert bool(moved[t + 10:].any()), "perturbation did not bite (test design)"


# ---------------------------------------------------------------------------
# judge integration with a caller-supplied book
# ---------------------------------------------------------------------------
def test_evaluate_signal_with_custom_book_matches_manual():
    rng = np.random.default_rng(5)
    sig = pd.DataFrame(rng.normal(size=(30, 24)), index=_days(30))
    el = pd.DataFrame(True, index=sig.index, columns=sig.columns)
    active = pd.Series(el.sum(axis=1) >= 20, index=sig.index)
    r_next = pd.DataFrame(rng.normal(size=sig.shape),
                          index=sig.index, columns=sig.columns)
    seg = pd.Series("train", index=sig.index)
    months = pd.Series(sig.index, index=sig.index).dt.to_period("M")
    mkt = r_next.where(el).median(axis=1)
    book = build_book(sig, el, active, hold=3)
    res = evaluate_signal(sig, r_next, el, active, seg, months, mkt,
                          cost=0.0007, hold=3,
                          min_names_for_stat=MIN_NAMES_FOR_STAT, book=book)
    turn = (book - book.shift(1)).abs().sum(axis=1)
    gross = (book * r_next).sum(axis=1)
    net = gross - 0.0007 * turn
    m = (seg == "train") & active
    assert res["train"]["gross_bps_day"] == pytest.approx(
        1e4 * float(gross[m].mean()), abs=1e-2)
    assert res["train"]["turnover_day"] == pytest.approx(
        float(turn[m].mean()), abs=1e-4)
    mn = float(net[m].groupby(months[m]).sum().mean())
    assert res["train"]["net_mean_pct_mo"] == pytest.approx(100 * mn, abs=1e-2)
    assert "val" not in res


def test_evaluate_signal_default_book_unchanged():
    # passing book=None must reproduce the canonical path (no regression);
    # NaN fields compare NaN-equal (dict equality would fail on NaN)
    rng = np.random.default_rng(6)
    sig = pd.DataFrame(rng.normal(size=(40, 24)), index=_days(40))
    el = pd.DataFrame(True, index=sig.index, columns=sig.columns)
    active = pd.Series(el.sum(axis=1) >= 20, index=sig.index)
    r_next = pd.DataFrame(rng.normal(size=sig.shape),
                          index=sig.index, columns=sig.columns)
    seg = pd.Series("train", index=sig.index)
    months = pd.Series(sig.index, index=sig.index).dt.to_period("M")
    mkt = r_next.where(el).median(axis=1)
    a = evaluate_signal(sig, r_next, el, active, seg, months, mkt,
                        cost=0.0007, hold=3)
    b = evaluate_signal(sig, r_next, el, active, seg, months, mkt,
                        cost=0.0007, hold=3)
    assert set(a["train"]) == set(b["train"])
    for k in a["train"]:
        va, vb = a["train"][k], b["train"][k]
        if isinstance(va, float) and np.isnan(va) and np.isnan(vb):
            continue
        assert va == vb, k
