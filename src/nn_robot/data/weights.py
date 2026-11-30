"""Sample-weight helpers for triple-barrier labels (labeling spec §8).

Pure, deterministic functions. They operate on any DataFrame / 1D array that
carries the ``t0``/``t1`` contract columns from the labels schema (labeling.md
§7): the label window is ``[t0, t1]`` (both inclusive, ``datetime64[us, UTC]``).

No I/O, no config reads and no dependency on ``labels.py`` (it may not exist
yet while tests run in parallel).

Implemented here:
- :func:`average_uniqueness` -- per-sample average uniqueness over the label
  window (unique-concurrency form of Lopez de Prado's average uniqueness),
  computed with a discrete event timeline + prefix sums in O(N log N), never
  with an O(N^2) indicator matrix.
- :func:`time_decay_weights` -- exponential decay by chronological bar order.
- :func:`class_weights` -- balanced inverse-frequency sample weights.

All functions return plain float ``numpy`` arrays aligned to the input order.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# configs/labels.yaml ``weights.decay_half_life_bars`` (mirrors the config so
# the module stays dependency-free; a consistency test pins the two together).
HALF_LIFE_BARS_DEFAULT = 30


def _to_ns(values: Any) -> np.ndarray:
    """Coerce ``t0``/``t1``-like input to int64 UTC epoch nanoseconds.

    Naive input is interpreted as UTC (the labels contract is UTC). Timezone
    aware input is normalized to UTC. Returns plain int64 nanoseconds so that
    all downstream arithmetic is dtype-agostic and deterministic.
    """
    idx = pd.DatetimeIndex(pd.to_datetime(values, errors="raise", utc=True))
    return idx.to_numpy(dtype="datetime64[ns]").view(np.int64)


def average_uniqueness(df: pd.DataFrame) -> np.ndarray:
    """Per-sample average uniqueness over each label's ``[t0, t1]`` window.

    >>> au = average_uniqueness(df)   # float64 array, len(df) entries

    For sample ``i``:

    .. math:: AU_i = \\frac{1}{t1_i - t0_i} \\int_{t0_i}^{t1_i} \\frac{1}{c(t)} dt

    where ``c(t)`` is the concurrency, i.e. the number of label windows that
    are "alive" at instant ``t`` (windows counted on ``[t0, t1)`` to avoid
    double counting at shared endpoints; single points have zero measure).

    Implementation (vectorized, O(N log N) -- no O(N^2) indicator matrix):

    1. build the ordered timeline of all window endpoints;
    2. concurrency on each elementary segment via prefix counts of starts/ends;
    3. per-segment weight ``dt / concurrency`` and a prefix sum of them;
    4. window integral = prefix at ``t1`` minus prefix at ``t0``.

    Two non-overlapping windows get ``AU = 1``; two identical windows get
    ``AU = 0.5`` each; a partially overlapping pair gets ``0.5 < AU < 1``
    (e.g. two windows sharing exactly half of both spans give ``0.75``).
    """
    if len(df) == 0:
        return np.empty(0, dtype=np.float64)

    t0 = _to_ns(df["t0"])
    t1 = _to_ns(df["t1"])
    if len(t0) != len(t1):
        raise ValueError("t0/t1 must have equal length")
    if np.any(t1 < t0):
        raise ValueError("window endpoints violated: t1 < t0")

    # Ordered timeline of all endpoints (each window start/end is a boundary).
    boundaries = np.unique(np.concatenate([t0, t1]))
    nb = len(boundaries)

    # activity deltas at each boundary (half-open windows ``[t0, t1)``):
    # starts count an interval as alive immediately at its t0 position, ends
    # at its t1 position (so an interval ending exactly at a boundary is no
    # longer alive on the segment after it).
    starts = np.zeros(nb, dtype=np.int64)
    ends = np.zeros(nb, dtype=np.int64)
    np.add.at(starts, np.searchsorted(boundaries, t0, side="left"), 1)
    np.add.at(ends, np.searchsorted(boundaries, t1, side="left"), 1)
    alive = np.cumsum(starts) - np.cumsum(ends)  # concurrency per boundary

    # Segment ``k`` = [boundaries[k], boundaries[k+1]); its concurrency is
    # ``alive[k]``. Time-weight ``dt / concurrency`` per segment.
    seg_len = np.diff(boundaries).astype(np.float64)  # segment duration (ns)
    with np.errstate(divide="ignore", invalid="ignore"):
        seg_weight = np.where(alive[:-1] > 0, seg_len / alive[:-1], 0.0)
    prefix = np.concatenate([[0.0], np.cumsum(seg_weight)])  # prefix[j]=seg 0..j-1

    start_pos = np.searchsorted(boundaries, t0, side="left")
    end_pos = np.searchsorted(boundaries, t1, side="left")
    integ = prefix[end_pos] - prefix[start_pos]  # \int 1/c(t) dt over the window

    length = (t1 - t0).astype(np.float64)  # window duration (ns)
    au = np.divide(integ, length, out=np.zeros_like(integ),
                   where=length > 0)
    # Degenerate instant ``t0 == t1``: uniqueness equals ``1/concurrency`` at
    # that instant (falls back to the segment the instant sits on).
    degenerate = length == 0
    if np.any(degenerate):
        denom = alive[start_pos[degenerate]].astype(np.float64)
        au[degenerate] = np.divide(
            1.0, denom, out=np.zeros_like(denom), where=denom > 0
        )
    return au


def time_decay_weights(
    t1: Any, half_life_bars: int = HALF_LIFE_BARS_DEFAULT
) -> np.ndarray:
    """Exponentially decaying sample weights by chronological bar order.

    Samples are ranked by ``t1`` ascending (ties broken by a stable sort).
    Position ``r`` (0-based) receives weight ``0.5 ** (r / half_life_bars)``,
    i.e. the weight halves every ``half_life_bars`` bars. The sequence is
    monotonically non-increasing in bar time.

    Returns weights aligned to the caller's input order (``t1`` is not
    modified; the most recent bar gets the largest weight).
    """
    if half_life_bars <= 0:
        raise ValueError(f"half_life_bars must be > 0, got {half_life_bars}")
    vals = _to_ns(t1)
    n = len(vals)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    order = np.argsort(vals, kind="stable")  # chronological positions
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n)  # input position -> chronological rank
    return np.power(0.5, rank / float(half_life_bars))


def class_weights(
    y: Any, *, within_train_only: bool = True
) -> np.ndarray:
    """Balanced inverse-frequency sample weights derived from ``y`` alone.

    Per-class weight ``w_c = n / (K * n_c)`` where ``n`` is the sample size
    and ``K`` the number of distinct classes observed in ``y`` (so rarer
    classes get larger weights and ``sum_c (n_c / n) * w_c == 1``). Returns a
    per-sample weight array of the same length as ``y``.

    ``within_train_only`` documents the calling convention (labeling.md §8):
    this routine must only be called on the *training* sample. It is a pure
    function of the passed array, so validation/test class frequencies can
    never leak into the weights through this module.
    """
    if not isinstance(within_train_only, bool):
        raise TypeError("within_train_only must be a bool")
    y_arr = np.asarray(y)
    n = len(y_arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    classes, counts = np.unique(y_arr, return_counts=True)
    k = len(classes)
    weights = np.empty(n, dtype=np.float64)
    for cls, cnt in zip(classes.tolist(), counts.tolist()):
        weights[y_arr == cls] = n / (k * cnt)
    return weights


__all__ = [
    "HALF_LIFE_BARS_DEFAULT",
    "average_uniqueness",
    "time_decay_weights",
    "class_weights",
]
