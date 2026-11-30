"""Tests for ``nn_robot.data.split`` (labeling spec §9/§10, plan §3.3).

Synthetic fixtures only -- no network, no tokens, no data lake. Config files
are read read-only to pin the module defaults to ``validation.yaml`` /
``labels.yaml`` (spec §9: "assert сходимость с configs").
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from nn_robot.data import split as sp

ROOT = Path(__file__).resolve().parents[1]
_DAY_NS = 86_400 * 1_000_000_000


def _ns(x) -> np.ndarray:
    """UTC epoch nanoseconds (int64) for arbitrary datetime-like input."""
    idx = pd.DatetimeIndex(pd.to_datetime(x, utc=True))
    return idx.to_numpy(dtype="datetime64[ns]").astype(np.int64)


def bdays(n: int, start: str = "2025-01-01", hour: int = 10):
    """``n`` consecutive MOEX-style trading days (business days), at ``hour``."""
    return pd.bdate_range(start, periods=n, tz="UTC") + pd.Timedelta(hours=hour)


def labels(n: int, start: str = "2025-01-01", window_days: int = 2, hour: int = 10):
    """Synthetic §7 label times: one label per trading day, window ``t0..t1``."""
    t0 = bdays(n, start=start, hour=hour)
    t1 = t0 + pd.Timedelta(days=window_days)
    return t0, t1


# ---------------------------------------------------------------------------
# chrono_split
# ---------------------------------------------------------------------------


def test_chrono_split_default_domains() -> None:
    """70/15/15 by sample count; val/test <= 15%, train >= 70%."""
    t0 = bdays(100)
    tr, va, te = sp.chrono_split(t0)
    n = len(t0)
    assert tr.sum() + va.sum() + te.sum() == n
    assert tr.sum() == 70 and va.sum() == 15 and te.sum() == 15
    assert va.sum() / n <= sp.MAX_VALIDATION_FRACTION
    assert te.sum() / n <= sp.MAX_TEST_FRACTION
    assert tr.sum() / n >= sp.DEFAULT_TRAIN_FRACTION


def test_chrono_split_test_is_continuous_tail() -> None:
    """With ascending input the masks are exact index slices (tail = test)."""
    t0 = bdays(100)
    tr, va, te = sp.chrono_split(t0)
    n = len(t0)
    expected_tr = np.zeros(n, dtype=bool); expected_tr[:70] = True
    expected_va = np.zeros(n, dtype=bool); expected_va[70:85] = True
    expected_te = np.zeros(n, dtype=bool); expected_te[85:] = True
    np.testing.assert_array_equal(tr, expected_tr)
    np.testing.assert_array_equal(va, expected_va)
    np.testing.assert_array_equal(te, expected_te)
    # chronology on the time axis
    assert _ns(t0[tr]).max() <= _ns(t0[va]).min() <= _ns(t0[te]).min()


def test_chrono_split_fractions_at_most_15_percent_for_many_sizes() -> None:
    for n in (10, 37, 101, 500):
        t0 = bdays(n)
        tr, va, te = sp.chrono_split(t0)
        assert va.sum() / n <= 0.15 + 1e-12
        assert te.sum() / n <= 0.15 + 1e-12
        assert tr.sum() / n >= 0.70 - 1e-12


def test_chrono_split_rejects_invalid_fractions() -> None:
    t0 = bdays(100)
    with pytest.raises(ValueError):
        sp.chrono_split(t0, validation_fraction=0.2)  # > 0.15 hard limit
    with pytest.raises(ValueError):
        sp.chrono_split(t0, test_fraction=0.5)
    with pytest.raises(ValueError):
        sp.chrono_split(t0, train_fraction=2.0)
    with pytest.raises(ValueError):
        sp.chrono_split(t0, train_fraction=0.80, validation_fraction=0.15,
                        test_fraction=0.10)  # sums > 1


def test_chrono_split_deterministic() -> None:
    """§10: same input -> identical masks, regardless of input order (with t1)."""
    t0, t1 = labels(100)
    a1 = sp.chrono_split(t0, t1=t1)
    a2 = sp.chrono_split(t0, t1=t1)
    for m1, m2 in zip(a1, a2):
        np.testing.assert_array_equal(m1, m2)
    # reversed input order (t0/t1 reversed together) -> same 70 earliest samples
    a3 = sp.chrono_split(t0[::-1], t1=t1[::-1])
    s1 = set(pd.Index(t0)[a1[0]])
    s3 = set(pd.Index(t0[::-1])[a3[0]])
    assert s1 == s3
    assert len(s1) == 70


# ---------------------------------------------------------------------------
# purge_embargo
# ---------------------------------------------------------------------------


def expected_adjusted_masks(t0, t1, boundaries, trade_days, embargo):
    """Independent re-implementation of §9 rules (purge + embargo)."""
    a, b = _ns(t0), _ns(t1)
    base_tr, base_va, base_te = sp.chrono_split(a, t1=b)
    b1n, b2n = _ns([boundaries["train_val"]])[0], _ns([boundaries["val_test"]])[0]
    tr = base_tr & (b <= b1n)
    va = base_va & (b <= b2n)
    te = base_te.copy()

    cal = np.unique((_ns(trade_days) // _DAY_NS * _DAY_NS).astype(np.int64))
    t0d = (a // _DAY_NS * _DAY_NS).astype(np.int64)

    def embargoed(bnd_ns):
        bday = bnd_ns // _DAY_NS * _DAY_NS
        return cal[cal > bday][:embargo]

    va = va & ~np.isin(t0d, embargoed(b1n))
    te = te & ~np.isin(t0d, embargoed(b2n))
    return tr, va, te


def test_purge_and_embargo_match_spec_rules() -> None:
    # window_days=4 guarantees the last train/val samples cross their segment
    # boundary regardless of weekend alignment (purge is exercised for real).
    t0, t1 = labels(40, window_days=4)
    base_tr, base_va, base_te = sp.chrono_split(t0, t1=t1)
    boundaries = {
        "train_val": _ns(t0[base_va]).min(),   # start of the validation segment
        "val_test": _ns(t0[base_te]).min(),    # start of the test segment
    }
    trade_days = pd.DatetimeIndex(t0.normalize())
    embargo = 3

    tr, va, te = sp.purge_embargo(
        t0, t1, boundaries, trade_days=trade_days, embargo_trading_days=embargo
    )
    exp_tr, exp_va, exp_te = expected_adjusted_masks(
        t0, t1, boundaries, trade_days, embargo
    )

    np.testing.assert_array_equal(tr, exp_tr)
    np.testing.assert_array_equal(va, exp_va)
    np.testing.assert_array_equal(te, exp_te)

    # purge really removes train/val samples whose window crosses a boundary
    assert tr.sum() < base_tr.sum()
    assert va.sum() < base_va.sum()
    # embargo really removes the first E trading days of each segment head
    assert te.sum() < base_te.sum()


def test_purge_removes_labels_crossing_boundary() -> None:
    """A sample with t0 < B but t1 > B (window crosses B) must leave train."""
    t0 = _ns(["2025-01-05 10:00", "2025-01-08 10:00", "2025-01-09 10:00"])
    t1 = _ns(["2025-01-06 10:00", "2025-01-12 10:00", "2025-01-10 10:00"])
    boundary_b = _ns(["2025-01-10 12:00"])[0]  # strictly after t1[0], before t1[1]
    boundary = {"train_val": boundary_b, "val_test": boundary_b}
    trade_days = pd.DatetimeIndex(["2025-01-06", "2025-01-13"])

    tr, va, te = sp.purge_embargo(
        t0, t1, boundary, trade_days=trade_days, embargo_trading_days=0
    )
    # n=3 -> base split is all-train; purge drops only the crossing sample #1
    assert tr.sum() == 2
    assert bool(tr[0]) and bool(tr[2])   # fully-before / closes exactly at B
    assert not tr[1]                     # t0 < B < t1 -> removed


def test_purge_embargo_requires_boundaries() -> None:
    t0, t1 = labels(20)
    with pytest.raises(ValueError):
        sp.purge_embargo(t0, t1, {"train_val": _ns([t0[0]])[0]},
                         trade_days=t0.normalize(), embargo_trading_days=0)


# ---------------------------------------------------------------------------
# walk_forward_folds
# ---------------------------------------------------------------------------


def test_walk_forward_expanding_partition() -> None:
    """6 x 1M expanding folds: monotone train, disjoint contiguous evals."""
    n = 260
    t0 = bdays(n)
    t1 = t0 + pd.Timedelta(days=10)
    trade_days = pd.DatetimeIndex(t0.normalize())

    folds = sp.walk_forward_folds(
        t0, t1, trade_days,
        folds=6, step="1M", min_train_fraction=0.40, embargo_trading_days=5,
    )
    assert len(folds) == 6

    for prev, cur in zip(folds, folds[1:]):
        # expanding: fold k's train is a superset of fold k-1's train
        assert np.all(prev[0] <= cur[0])
        assert int(prev[0].sum()) <= int(cur[0].sum())
        # eval of a fold never overlaps the eval of the next
        assert not np.any(prev[1] & cur[1])

    a = _ns(t0)
    for trm, evm in folds:
        assert bool(trm.any())
        assert bool(evm.any())
        # train strictly precedes eval on the time axis
        assert a[trm].max() <= a[evm].min()

    # min_train_fraction respected for the first fold
    assert folds[0][0].sum() >= int(np.floor(0.40 * n))


def test_walk_forward_embargo_and_purge_hand_check() -> None:
    """5-day steps make every fold boundary hand-computable (no month math).

    Folds = 3 windows of width 5 days laid out at the tail, ending at the
    latest sample. The expected masks are computed independently here from the
    spec rules (train = t0 < boundary, purged at t1 <= boundary; eval = the
    next 5 days, embargoed for the first 2 trading days after the boundary).
    """
    t0, t1 = labels(60)  # 2025-01-01 .. ~2025-03-25, one label per trading day
    t1 = t0 + pd.Timedelta(days=2)
    trade_days = pd.DatetimeIndex(t0.normalize())
    day_ns = 86_400 * 1_000_000_000

    a, b = _ns(t0), _ns(t1)
    t0d = (a // _DAY_NS * _DAY_NS).astype(np.int64)
    cal = np.unique(t0d)  # the actual trading-day calendar

    folds = sp.walk_forward_folds(
        t0, t1, trade_days,
        folds=3, step="5D", min_train_fraction=0.0, embargo_trading_days=2,
    )
    assert len(folds) == 3

    end = int(a.max())
    terminal = end + 1  # module's right-closed terminal edge
    step_ns = 5 * day_ns                 # step='5D' -- one window width
    b0 = end - 3 * step_ns               # B_0 = anchor - folds*step (15 days)
    b1 = b0 + step_ns
    b2 = b1 + step_ns

    def embargo_mask(boundary_ns: int) -> np.ndarray:
        bday = boundary_ns // _DAY_NS * _DAY_NS
        keep = np.isin(t0d, cal[cal > bday][:2], invert=True)
        return keep

    for k, (lo, hi) in enumerate(((b0, b1), (b1, b2), (b2, terminal))):
        tr, ev = folds[k]
        tr_exp = (a < lo) & (b <= lo)              # train: < boundary, purged
        ev_exp = (a >= lo) & (a < hi) & embargo_mask(lo)  # eval: window, embargoed
        np.testing.assert_array_equal(tr, tr_exp)
        np.testing.assert_array_equal(ev, ev_exp)

    # evals are disjoint and the train strictly precedes the eval on time
    assert not np.any(folds[0][1] & folds[1][1])
    assert not np.any(folds[1][1] & folds[2][1])
    assert a[folds[0][0]].max() <= a[folds[0][1]].min()


def test_walk_forward_deterministic() -> None:
    t0, t1 = labels(60)
    trade_days = pd.DatetimeIndex(t0.normalize())
    f1 = sp.walk_forward_folds(t0, t1, trade_days, folds=3, step="5D",
                               min_train_fraction=0.0, embargo_trading_days=2)
    f2 = sp.walk_forward_folds(t0, t1, trade_days, folds=3, step="5D",
                               min_train_fraction=0.0, embargo_trading_days=2)
    for (tr1, ev1), (tr2, ev2) in zip(f1, f2):
        np.testing.assert_array_equal(tr1, tr2)
        np.testing.assert_array_equal(ev1, ev2)


def test_walk_forward_too_short_raises() -> None:
    """§9: fail fast instead of silently degrading when data is too short."""
    t0 = bdays(10)
    trade_days = pd.DatetimeIndex(t0.normalize())
    with pytest.raises(ValueError):
        sp.walk_forward_folds(t0, t0 + pd.Timedelta(days=2), trade_days,
                              folds=6, step="1M", min_train_fraction=0.40)


# ---------------------------------------------------------------------------
# config consistency (spec §9 / plan §3.3)
# ---------------------------------------------------------------------------


def _load(name: str, key: str) -> dict:
    data = yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))
    return data[key]


def _labels_section(data: dict, name: str) -> dict:
    """Resolve a ``labels.yaml`` section whether nested under ``labeling`` or
    at the top level (both layouts are accepted by the spec/consumers)."""
    labels_cfg = data.get("labeling") or {}
    section = data.get(name) or labels_cfg.get(name)
    assert isinstance(section, dict), f"labels.yaml must contain '{name}:'"
    return section


def test_defaults_match_validation_yaml() -> None:
    split = _load("validation.yaml", "split")
    assert sp.DEFAULT_TRAIN_FRACTION == pytest.approx(float(split["train_fraction"]))
    assert sp.DEFAULT_VALIDATION_FRACTION == pytest.approx(float(split["validation_fraction"]))
    assert sp.DEFAULT_TEST_FRACTION == pytest.approx(float(split["test_fraction"]))
    assert sp.MAX_VALIDATION_FRACTION == pytest.approx(float(split["max_validation_fraction"]))
    assert sp.MAX_TEST_FRACTION == pytest.approx(float(split["max_test_fraction"]))
    wf = split["walk_forward"]
    assert sp.DEFAULT_WF_FOLDS == int(wf["folds"])
    assert sp.DEFAULT_WF_STEP == wf["step"]  # config still writes 1M
    assert sp.DEFAULT_WF_MIN_TRAIN_FRACTION == pytest.approx(float(wf["min_train_fraction"]))
    assert wf["mode"] == "expanding"


def test_defaults_match_labels_yaml() -> None:
    split = _labels_section(
        yaml.safe_load((ROOT / "configs" / "labels.yaml").read_text(encoding="utf-8")),
        "split",
    )
    assert sp.DEFAULT_TRAIN_FRACTION == pytest.approx(float(split["train_fraction"]))
    assert sp.DEFAULT_VALIDATION_FRACTION == pytest.approx(float(split["validation_fraction"]))
    assert sp.DEFAULT_TEST_FRACTION == pytest.approx(float(split["test_fraction"]))
    assert sp.DEFAULT_EMBARGO_TRADING_DAYS == int(split["embargo_trading_days"])
    assert split["purge"] == "horizon"  # t1 <= boundary, no look-ahead
