"""Tests for ``nn_robot.data.weights`` (labeling spec §8/§10). Fixtures only.

Pure functions over the §7 ``t0``/``t1`` contract columns -- synthetic
DataFrames, no network, no tokens, no config files.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from nn_robot.data import weights as wt

ROOT = Path(__file__).resolve().parents[1]


def make_window(t0s: list[str], t1s: list[str]) -> pd.DataFrame:
    """Synthetic §7 labels DataFrame (t0/t1 only -- weights must not care)."""
    return pd.DataFrame(
        {
            "t0": pd.to_datetime(t0s, utc=True),
            "t1": pd.to_datetime(t1s, utc=True),
        }
    )


# ---------------------------------------------------------------------------
# average_uniqueness
# ---------------------------------------------------------------------------


def test_average_uniqueness_identical_windows_is_half() -> None:
    """§10 example: two fully overlapping (identical) windows -> AU = 0.5."""
    df = make_window(
        ["2025-01-01 10:00", "2025-01-01 10:00"],
        ["2025-01-01 10:10", "2025-01-01 10:10"],
    )
    au = wt.average_uniqueness(df)
    np.testing.assert_allclose(au, [0.5, 0.5])
    assert float(au.mean()) == pytest.approx(0.5)


def test_average_uniqueness_partial_overlap() -> None:
    """Half-and-half overlap (both spans shared for exactly half) -> 0.75."""
    df = make_window(
        ["2025-01-01 10:00", "2025-01-01 10:05"],
        ["2025-01-01 10:10", "2025-01-01 10:15"],
    )
    np.testing.assert_allclose(wt.average_uniqueness(df), [0.75, 0.75])


def test_average_uniqueness_disjoint_is_one() -> None:
    df = make_window(
        ["2025-01-01 10:00", "2025-01-02 10:00"],
        ["2025-01-01 10:10", "2025-01-02 10:10"],
    )
    np.testing.assert_allclose(wt.average_uniqueness(df), [1.0, 1.0])


def test_average_uniqueness_values_bounded() -> None:
    """Range invariant on a larger mixed population."""
    t0 = pd.to_datetime(
        ["2025-01-01 09:00", "2025-01-01 09:05", "2025-01-01 09:10",
         "2025-01-01 09:15", "2025-01-02 09:00"],
        utc=True,
    )
    t1 = pd.to_datetime(
        ["2025-01-01 09:30", "2025-01-01 09:20", "2025-01-01 09:35",
         "2025-01-01 09:40", "2025-01-02 09:30"],
        utc=True,
    )
    au = wt.average_uniqueness(pd.DataFrame({"t0": t0, "t1": t1}))
    assert np.all(au >= 0.0)
    assert np.all(au <= 1.0 + 1e-9)


def test_average_uniqueness_not_quadratic() -> None:
    """§10: no O(N^2) -- a boundary-size input must finish in bounded time.

    ``N=20_000`` heavily overlapping windows; an indicator-matrix O(N^2)
    implementation cannot finish within the (very generous) wall-clock guard.
    """
    n = 20_000
    rng = np.random.default_rng(20261130)
    start_ns = np.datetime64("2025-01-01", "ns").astype(np.int64)
    offsets = rng.integers(0, 30 * 86_400 * 1_000_000_000, size=n)
    t0 = pd.to_datetime(start_ns + offsets, unit="ns", utc=True)
    t1 = t0 + pd.Timedelta(days=1)
    df = pd.DataFrame({"t0": t0, "t1": t1})

    started = time.perf_counter()
    au = wt.average_uniqueness(df)
    elapsed = time.perf_counter() - started

    assert len(au) == n
    assert np.all(au >= 0.0)
    assert np.all(au <= 1.0 + 1e-9)
    assert elapsed < 3.0, f"average_uniqueness took {elapsed:.2f}s (looks O(N^2))"


def test_average_uniqueness_empty_input() -> None:
    au = wt.average_uniqueness(pd.DataFrame(columns=["t0", "t1"]))
    assert au.size == 0


def test_average_uniqueness_rejects_bad_windows() -> None:
    df = make_window(["2025-01-02 10:00"], ["2025-01-01 10:00"])
    with pytest.raises(ValueError):
        wt.average_uniqueness(df)


# ---------------------------------------------------------------------------
# time_decay_weights
# ---------------------------------------------------------------------------


def test_time_decay_weights_monotonic() -> None:
    """§10: weights are monotonically non-increasing in bar time."""
    t1 = pd.date_range("2025-01-01", periods=9, freq="D", tz="UTC")
    w = wt.time_decay_weights(t1, half_life_bars=3)
    assert np.all(np.diff(w) <= 0)          # non-increasing with time
    assert float(w[0]) == pytest.approx(1.0)  # earliest bar has weight 1
    # exactly half after ``half_life_bars`` steps
    assert float(w[3]) == pytest.approx(0.5 * w[0])
    assert float(w[6]) == pytest.approx(0.25 * w[0])


def test_time_decay_weights_alignment_and_determinism() -> None:
    """Weights align to input order; same input -> byte-identical result."""
    t1 = pd.date_range("2025-01-01", periods=6, freq="D", tz="UTC")
    w = wt.time_decay_weights(t1, half_life_bars=2)
    w_rev = wt.time_decay_weights(t1[::-1], half_life_bars=2)
    np.testing.assert_allclose(w_rev[::-1], w)  # reversed in, reversed weights
    np.testing.assert_array_equal(w, wt.time_decay_weights(t1, half_life_bars=2))


def test_time_decay_weights_requires_positive_half_life() -> None:
    with pytest.raises(ValueError):
        wt.time_decay_weights(["2025-01-01"], half_life_bars=0)


# ---------------------------------------------------------------------------
# class_weights
# ---------------------------------------------------------------------------


def test_class_weights_inverse_frequency() -> None:
    y = np.array([0] * 9 + [1], dtype=int)  # rare class = 1
    w = wt.class_weights(y)
    assert float(w[y == 1].mean()) > float(w[y == 0].mean())
    # balanced: sum over classes of (n_c / n) * w_c == 1
    classes, counts = np.unique(y, return_counts=True)
    total = len(y)
    balanced_sum = sum(
        (cnt / total) * float(w[y == cls].mean())
        for cls, cnt in zip(classes.tolist(), counts.tolist())
    )
    assert balanced_sum == pytest.approx(1.0)


def test_class_weights_used_only_on_passed_sample() -> None:
    """§8/§10: weights depend ONLY on the array that is passed (train).

    The routine is a pure function of its argument, so external class
    frequencies (validation/test) cannot leak into the weights.
    """
    y_train = np.array([0] * 8 + [1] * 2, dtype=int)
    y_merged = np.array([0] * 8 + [1] * 2 + [1, 1, 1, 0], dtype=int)  # same classes, other balance
    w_train = wt.class_weights(y_train)
    w_train_again = wt.class_weights(y_train)
    np.testing.assert_array_equal(w_train, w_train_again)  # deterministic
    # the returned weights reflect the passed (train) balance exactly
    assert float(w_train[0]) != float(w_train[y_train == 1][0])
    # a different (merged) balance yields different weights -> caller must pass train only
    assert not np.allclose(w_train, wt.class_weights(y_merged)[: len(y_train)])


def test_class_weights_requires_bool_flag() -> None:
    with pytest.raises(TypeError):
        wt.class_weights(np.array([0, 1]), within_train_only="yes")


def test_class_weights_empty() -> None:
    assert wt.class_weights(np.array([])).size == 0


# ---------------------------------------------------------------------------
# config consistency (labeling spec §3 / §8)
# ---------------------------------------------------------------------------


def test_weights_defaults_match_labels_yaml() -> None:
    data = yaml.safe_load((ROOT / "configs" / "labels.yaml").read_text(encoding="utf-8"))
    # ``weights`` may be nested under ``labeling`` or top-level -- accept both.
    labels_cfg = data.get("labeling") or {}
    weights = data.get("weights") or labels_cfg.get("weights")
    assert isinstance(weights, dict), "labels.yaml must contain 'weights:'"
    assert wt.HALF_LIFE_BARS_DEFAULT == int(weights["decay_half_life_bars"])
    assert weights["use_average_uniqueness"] is True
    assert weights["class_weights_within_train_only"] is True
