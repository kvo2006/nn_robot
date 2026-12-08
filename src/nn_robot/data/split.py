"""Chronological split with purge/embargo and expanding walk-forward CV.

Spec: docs/architecture/labeling.md §9, PROJECT_PLAN.md §3.3 (purge/embargo),
configs/validation.yaml (70/15/15, walk_forward 6 x expanding 1M @ 0.40),
configs/labels.yaml (embargo_trading_days: 5).

Every function is deterministic and pure: it takes the label times ``t0``/``t1``
(any DataFrame-like input carrying the labeling.md §7 contract columns, or
plain 1D array-likes), a trading-day calendar and boundary/embargo parameters.
Nothing reads a config file at runtime -- defaults mirror the YAML and a test
pins the two together so they cannot silently drift apart. Time is handled in
UTC epoch nanoseconds internally.

:func:`chrono_split`      -- strict chronological 70/15/15 split (masks).
:func:`purge_embargo`     -- split + purged labels crossing a boundary and
                             embargoed (E-first-trading-days) segment heads.
:func:`walk_forward_folds` -- expanding walk-forward folds (purge/embargo per
                             boundary), API for the training CV (step 8).

All mask-returning functions return boolean arrays aligned to the *input*
positions (numpy bool vectors of the same length as ``t0``).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# Defaults mirror configs/validation.yaml + configs/labels.yaml; the
# consistency tests in tests/test_split.py assert equality with the YAML.
DEFAULT_TRAIN_FRACTION = 0.70
DEFAULT_VALIDATION_FRACTION = 0.15
DEFAULT_TEST_FRACTION = 0.15
MAX_VALIDATION_FRACTION = 0.15
MAX_TEST_FRACTION = 0.15

DEFAULT_EMBARGO_TRADING_DAYS = 5  # configs/labels.yaml split.embargo_trading_days

# PLAN-20261208d W0 (xsec-alpha-factory): purge = H + 1 trading days, where
# H = 10 is the panel forward-return / hold horizon -> 11. Mirrors
# configs/ingest_shares.yaml (pin test enforces equality).
DEFAULT_PURGE_TRADING_DAYS = 11

DEFAULT_WF_FOLDS = 6              # configs/validation.yaml walk_forward.folds
DEFAULT_WF_STEP = "1M"            # walk_forward.step  (month-end window)
DEFAULT_WF_MIN_TRAIN_FRACTION = 0.40  # walk_forward.min_train_fraction

_DAY_NS = 86_400 * 1_000_000_000


def _to_ns(values: Any) -> np.ndarray:
    """Coerce ``t0``/``t1``-like input to int64 UTC epoch nanoseconds."""
    idx = pd.DatetimeIndex(pd.to_datetime(values, errors="raise", utc=True))
    return idx.to_numpy(dtype="datetime64[ns]").view(np.int64)


def _trade_days_ns(trade_days: Any) -> np.ndarray:
    """Sorted unique calendar of trading days as int64 ns at UTC midnight."""
    days = _to_ns(trade_days)
    # normalize to midnight of each day (UTC); floor via integer division.
    day_midnights = (days // _DAY_NS * _DAY_NS).astype(np.int64)
    return np.unique(day_midnights)


def _embargo_midnights(
    trade_days_ns: np.ndarray, boundary_ns: int, embargo_trading_days: int
) -> np.ndarray:
    """First ``embargo_trading_days`` trading days strictly after ``boundary_ns``.

    The boundary is treated on the day axis: trading days whose midnight is
    strictly greater than the boundary's own day. The embargoed set for a
    segment head is exactly these days (the segment is first evaluated on the
    ``(E+1)``-th trading day after the boundary, labeling.md §9).
    """
    bday = boundary_ns // _DAY_NS * _DAY_NS
    after = trade_days_ns[trade_days_ns > bday]
    return after[: embargo_trading_days]


def _validate_fractions(
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
) -> None:
    if not (0.0 < train_fraction < 1.0
            and 0.0 < validation_fraction < 1.0
            and 0.0 < test_fraction < 1.0):
        raise ValueError(
            "fractions must each be in (0, 1): "
            f"train={train_fraction}, val={validation_fraction}, "
            f"test={test_fraction}"
        )
    if validation_fraction > MAX_VALIDATION_FRACTION:
        raise ValueError(
            f"validation_fraction {validation_fraction} > "
            f"{MAX_VALIDATION_FRACTION} (hard limit)"
        )
    if test_fraction > MAX_TEST_FRACTION:
        raise ValueError(
            f"test_fraction {test_fraction} > {MAX_TEST_FRACTION} (hard limit)"
        )
    if train_fraction + validation_fraction + test_fraction > 1.0 + 1e-12:
        raise ValueError("fractions sum to more than 1.0")


def chrono_split(
    t0: Any,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    *,
    t1: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly chronological ``train/validation/test`` split (default 70/15/15).

    Samples are ordered by ``t0`` (ties: by ``t1`` when given, otherwise by
    stable input order); ``test`` is the *last continuous* slice of the sample
    (the tail, so live trading can start right after a PASS). No shuffle, no
    stratification. Validation and test are each guaranteed ``<= 15%`` of the
    sample count.

    Returns ``(train_mask, val_mask, test_mask)`` -- boolean arrays aligned to
    the input positions.
    """
    _validate_fractions(train_fraction, validation_fraction, test_fraction)
    a = _to_ns(t0)
    n = len(a)
    if n < 3:
        raise ValueError(f"chrono_split needs >= 3 samples, got {n}")

    if t1 is None:
        order = np.argsort(a, kind="stable")
    else:
        b = _to_ns(t1)
        if len(b) != n:
            raise ValueError("t1 must have the same length as t0")
        order = np.lexsort((b, a))  # primary: t0, secondary: t1

    n_val = int(np.floor(n * validation_fraction))
    n_test = int(np.floor(n * test_fraction))
    n_train = n - n_val - n_test

    # Hard invariants (spec §9 / RULES §3.1): val/test <= 15% by sample count.
    assert n_val / n <= MAX_VALIDATION_FRACTION + 1e-12
    assert n_test / n <= MAX_TEST_FRACTION + 1e-12
    assert n_train >= 0

    train_mask = np.zeros(n, dtype=bool)
    val_mask = np.zeros(n, dtype=bool)
    test_mask = np.zeros(n, dtype=bool)
    train_mask[order[:n_train]] = True
    val_mask[order[n_train: n_train + n_val]] = True
    test_mask[order[n_train + n_val:]] = True

    # Chronology invariant: everything in train precedes everything in test,
    # and train precedes validation (masks come from contiguous slices of the
    # same chronological ordering; re-assert on the time axis).
    if np.any(train_mask) and np.any(test_mask):
        assert a[train_mask].max() <= a[test_mask].min()
    if np.any(train_mask) and np.any(val_mask):
        assert a[train_mask].max() <= a[val_mask].min()
    return train_mask, val_mask, test_mask


def split_day_grid(
    grid: Any,
    *,
    purge: int = DEFAULT_PURGE_TRADING_DAYS,
    embargo: int = DEFAULT_EMBARGO_TRADING_DAYS,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    test_fraction: float = DEFAULT_TEST_FRACTION,
) -> pd.DataFrame:
    """Global trading-day 70/15/15 split with purge/embargo *day windows*.

    Lays the chronological split (:func:`chrono_split`) on the union of
    trading days across every ``secid`` row -- the *global* calendar -- then
    tags each ``(secid, day)`` row with its day's ``segment`` and
    ``excluded`` flag (PLAN-20261208d W0; fixes the S0 defect where the share
    split was computed 70/15/15 *per secid* and train/test shared calendar
    days -> cross-sectional leakage).

    Parameters
    ----------
    grid : data with columns ``secid`` (per-name key) and ``day`` (normalized
        trading days, any datetime-like, one row per ``(secid, day)`` --
        the caller dedupes; extra feature columns are carried through).
    purge : number of trading days withheld from the train (resp. train+val)
        tail *before* the val (resp. test) boundary. Day window on the global
        calendar (purge = H + 1 where H is the forward-return / label
        horizon) -- deliberately NOT the ``t1 > boundary`` label-window purge
        of :func:`purge_embargo`, which is row/calendar-based.
    embargo : number of trading days withheld from the head of val/test after
        the respective boundary.

    Returns a copy of ``grid`` plus ``segment`` (``train|val|test``) and
    ``excluded`` (bool) columns -- the frozen ``split.parquet`` schema. By
    construction the split is chronological on the day axis:
    ``max(train_day) < min(val_day)``, ``train``/``val``/``test`` never share
    a calendar day, and each name's day-sorted segment sequence is monotone
    (at most 2 transitions, so ``block_changes <= 2``).
    """
    _validate_fractions(train_fraction, validation_fraction, test_fraction)
    if purge < 0:
        raise ValueError(f"purge must be >= 0, got {purge}")
    if embargo < 0:
        raise ValueError(f"embargo must be >= 0, got {embargo}")
    g = pd.DataFrame(grid)
    if not {"secid", "day"}.issubset(g.columns):
        raise ValueError("grid must carry 'secid' and 'day' columns")
    day = pd.to_datetime(g["day"], errors="raise").dt.normalize()
    if day.isna().any():
        raise ValueError("grid['day'] contains NaT -- normalize days first")
    cal = pd.DatetimeIndex(pd.unique(day)).sort_values().to_numpy(
        dtype="datetime64[ns]")
    if len(cal) < 3:
        raise ValueError(
            f"split_day_grid needs >= 3 unique trading days, got {len(cal)}")
    train_mask, val_mask, test_mask = chrono_split(
        cal, train_fraction, validation_fraction, test_fraction)
    idx = np.searchsorted(cal, day.to_numpy(dtype="datetime64[ns]"))
    seg = np.where(train_mask[idx], "train",
                   np.where(val_mask[idx], "val", "test"))
    val_start = int(train_mask.sum())
    test_start = int(train_mask.sum() + val_mask.sum())
    excluded = (
        ((seg == "train") & (idx >= val_start - purge))
        | ((seg != "test") & (idx >= test_start - purge))
        | ((seg == "val") & (idx < val_start + embargo))
        | ((seg == "test") & (idx < test_start + embargo))
    )
    out = g.copy()
    out["day"] = day  # normalized datetime64[ns] (stable schema)
    out["segment"] = seg
    out["excluded"] = excluded.astype(bool)
    return out


def purge_embargo(
    t0: Any,
    t1: Any,
    boundaries: dict[str, Any],
    trade_days: Any,
    embargo_trading_days: int = DEFAULT_EMBARGO_TRADING_DAYS,
    *,
    train_fraction: float = DEFAULT_TRAIN_FRACTION,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    test_fraction: float = DEFAULT_TEST_FRACTION,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chronological split adjusted by purge + embargo (labeling.md §9).

    Parameters
    ----------
    t0, t1 : decision / barrier times (label window ``[t0, t1]``).
    boundaries : mapping ``{'train_val': B1, 'val_test': B2}`` -- split points
        on the time axis (datetime-like). Both keys are required.
    trade_days : sorted trading-day calendar (datetime-like).
    embargo_trading_days : ``E`` -- the first ``E`` trading days of each
        datased segment head are withheld (evaluated from the (E+1)-th day).

    Adjustments applied on top of :func:`chrono_split`:

    - **Purge**: a train/validation sample is removed if its label window
      crosses the respective boundary, i.e. ``t1 > boundary``.
    - **Embargo**: validation/test samples whose ``t0`` falls inside the first
      ``embargo_trading_days`` trading days after their segment boundary are
      removed.

    Returns ``(train_mask, val_mask, test_mask)`` aligned to the input.
    """
    _validate_fractions(train_fraction, validation_fraction, test_fraction)
    if embargo_trading_days < 0:
        raise ValueError("embargo_trading_days must be >= 0")
    missing = {"train_val", "val_test"} - set(boundaries)
    if missing:
        raise ValueError(f"boundaries missing required keys: {sorted(missing)}")

    b1_ns = _to_ns([boundaries["train_val"]])[0]
    b2_ns = _to_ns([boundaries["val_test"]])[0]

    a = _to_ns(t0)
    b = _to_ns(t1)
    if len(a) != len(b):
        raise ValueError("t0/t1 must have equal length")

    train_mask, val_mask, test_mask = chrono_split(
        a,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        t1=b,
    )

    # --- purge: label window [t0, t1] must not cross the segment boundary ---
    train_mask = train_mask & (b <= b1_ns)
    val_mask = val_mask & (b <= b2_ns)

    # --- embargo: drop the first E trading days of each segment head ---------
    trade_cal = _trade_days_ns(trade_days)
    day_of_t0 = (a // _DAY_NS * _DAY_NS).astype(np.int64)

    emb1 = _embargo_midnights(trade_cal, b1_ns, embargo_trading_days)
    if len(emb1):
        val_mask = val_mask & ~np.isin(day_of_t0, emb1)

    emb2 = _embargo_midnights(trade_cal, b2_ns, embargo_trading_days)
    if len(emb2):
        test_mask = test_mask & ~np.isin(day_of_t0, emb2)

    return train_mask, val_mask, test_mask


def _resolve_step(step: str | pd.offsets.BaseOffset) -> pd.offsets.BaseOffset:
    """Coerce a pandas frequency string into a DateOffset.

    pandas >= 3.0 removed the ``'M'`` (alias of month-end) frequency in favour
    of ``'ME'``; the project config still writes ``1M``, so a trailing ``M`` is
    remapped to ``ME`` before parsing.
    """
    if isinstance(step, pd.offsets.BaseOffset):
        return step
    s = str(step).strip()
    if s.endswith("M") and not s.endswith("ME"):
        s = s[:-1] + "ME"
    return pd.tseries.frequencies.to_offset(s)


def walk_forward_folds(
    t0: Any,
    t1: Any,
    trade_days: Any,
    *,
    folds: int = DEFAULT_WF_FOLDS,
    step: str | pd.offsets.BaseOffset = DEFAULT_WF_STEP,
    min_train_fraction: float = DEFAULT_WF_MIN_TRAIN_FRACTION,
    embargo_trading_days: int = DEFAULT_EMBARGO_TRADING_DAYS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding walk-forward folds (purged, embargoed) -- API for the train CV.

    ``folds`` eval windows of width ``step`` (default 1 month) are laid out at
    the *tail* of the sample, ending at the latest ``t0``. For fold ``k``:

    - ``train`` = every sample whose decision time is strictly before the
      fold's eval-window start, with **purge** (label crosses the boundary,
      ``t1 > boundary`` -> removed);
    - ``eval``  = samples with ``t0`` strictly inside the next ``step``
      window, with **embargo** (``t0`` within the first ``embargo_trading_days``
      trading days after the boundary -> removed).

    Windows are half-open ``[start, end)`` in ``t0`` (the final window ends one
    nanosecond past the latest sample so the newest bar is always evaluated);
    they therefore never overlap and are contiguous.

    Returns a list of ``(train_mask, eval_mask)`` boolean pairs aligned to the
    input. Raises :class:`ValueError` if the data is too short to satisfy
    ``folds`` / ``step`` / ``min_train_fraction`` without a descending to a
    degenerate fold.
    """
    if folds < 1:
        raise ValueError(f"folds must be >= 1, got {folds}")
    if not (0.0 <= min_train_fraction < 1.0):
        raise ValueError("min_train_fraction must be in [0, 1)")
    if embargo_trading_days < 0:
        raise ValueError("embargo_trading_days must be >= 0")

    a = _to_ns(t0)
    b = _to_ns(t1)
    if len(a) != len(b):
        raise ValueError("t0/t1 must have equal length")
    if len(a) == 0:
        return []

    offset = _resolve_step(step)
    end = int(a.max())
    terminal = end + 1  # right-closed terminal so the max-t0 bar is evaluated

    # ``folds`` eval windows of width ``step`` laid out at the tail of the
    # sample. Boundary B_k = left edge of eval window k+1 (0-based), obtained
    # by walking ``(folds - k)`` steps back from the latest sample; the final
    # right edge is ``terminal`` (one ns past the latest t0).
    anchor = pd.Timestamp(end)
    bounds = np.array(
        [int((anchor - (folds - k) * offset).value) for k in range(folds)],
        dtype=np.int64,
    )  # ascending: B_0 < B_1 < ... < B_{folds-1}
    if np.any(np.diff(bounds) <= 0):
        raise ValueError(
            "step/fold geometry collapsed "
            "(incompatible step/folds for the available span)"
        )

    n = len(a)
    min_train = int(np.floor(min_train_fraction * n))
    n_first_train = int((a < bounds[0]).sum())
    if n_first_train < min_train:
        raise ValueError(
            "data too short for folds/step/min_train_fraction: first fold "
            f"train has {n_first_train} samples, need >= {min_train}; "
            "reduce folds, reduce step, or lower min_train_fraction"
        )

    trade_cal = _trade_days_ns(trade_days)
    day_of_t0 = (a // _DAY_NS * _DAY_NS).astype(np.int64)

    result: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(folds):
        boundary = bounds[k]
        # --- train: everything before the boundary, purged --------------------
        train_mask = (a < boundary) & (b <= boundary)
        # --- eval: the next ``step`` after the boundary, embargoed ------------
        right_edge = terminal if k == folds - 1 else int(bounds[k + 1])
        eval_mask = (a >= boundary) & (a < right_edge)
        emb = _embargo_midnights(trade_cal, boundary, embargo_trading_days)
        if len(emb):
            eval_mask = eval_mask & ~np.isin(day_of_t0, emb)
        result.append((train_mask, eval_mask))
    return result


__all__ = [
    "DEFAULT_TRAIN_FRACTION",
    "DEFAULT_VALIDATION_FRACTION",
    "DEFAULT_TEST_FRACTION",
    "MAX_VALIDATION_FRACTION",
    "MAX_TEST_FRACTION",
    "DEFAULT_EMBARGO_TRADING_DAYS",
    "DEFAULT_PURGE_TRADING_DAYS",
    "DEFAULT_WF_FOLDS",
    "DEFAULT_WF_STEP",
    "DEFAULT_WF_MIN_TRAIN_FRACTION",
    "chrono_split",
    "split_day_grid",
    "purge_embargo",
    "walk_forward_folds",
]
