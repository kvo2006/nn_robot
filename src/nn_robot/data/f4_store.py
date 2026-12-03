"""F4/v1 feature store (PLAN-20261203-goal-recovery §W2, trials T-12).

The single model-facing table the W2 TCN trains on: every feature block of the
goal-recovery cycle re-aligned 1:1 to the **canonical ADR-0020 label population**
(long ``RUN-20261203-W02lab-1`` + short ``RUN-20261203-W03lab-short``, 12 940 rows
each), one row per ``(contract_id, day, side)`` -- **no drop** (25 880 rows).

Features served (``f4_schema`` order):
- G     -- F3 store's G block: ``FEATURE_V2B_NAMES`` (47) **only** -- no
          ``cluster`` / ``*_na`` flags / ``g_na`` (task scope);
- C     -- carry/term-structure block, all columns incl. ``carry_na`` (7);
- X / R / E -- only the block's **model_columns** (X 12, R 7, E 6) as pinned in
          each ``manifest.json`` ``acceptance.model_columns`` (P3 gate);
- S / K / B / V -- every feature column of the W1 blocks (14/11/28/28).

The ``M_*`` microstructure block (+49) and *all label metadata* (y/r_multiple/
barrier are *targets*, not features; entry/sl/tp/fill_price/k_sl/k_tp/h/t1_ts/
segment/au/cls_w are carried nowhere) are excluded. ``side`` is an **input
channel**: 0 = long, 1 = short (the frozen labels use +/-1 internally; this
store re-maps).

``split`` is derived from the **front-calendar day axis** (1998 days, exactly like
``labels_v2.day_axis_split`` used at labeling time -- the H=30 label grid itself
only spans 1211 days): each row maps to ``train``/``val``/``test`` by its day
against the day split boundaries; ``purge=30``/``embargo=5`` are *recorded* (from
``labels_v2.yaml``), not applied -- the store keeps the full population.

``hazard`` is the discrete-time time-to-barrier target (``dur_bin =
min(ttb - 1, hazard_bins - 1)``, 8 bins) mirroring
``nn_robot.models.tcn_v3.time_to_barrier_targets`` exactly (calendar-day ordinal
lag over the store's own sorted trading-day calendar, ``t1`` from ``t1_ts``).

This module is pure/deterministic (no RNG, no network, no GPU, no absolute
paths): all I/O lives in ``scripts/build_f4.py``; every function here is unit-
tested on synthetic fixtures.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from nn_robot.data.features_v2 import FEATURE_V2B_NAMES
from nn_robot.data.features_v3 import C_V3_SCHEMA

# ---------------------------------------------------------------------------
# Schema pieces
# ---------------------------------------------------------------------------

# Order of the W1 blocks appended after the F3-derived blocks (task contract).
F4_BLOCK_ORDER: tuple[str, ...] = ("S", "K", "B", "V")

# Label columns consumed by the store (targets / hazard inputs). ``t1_ts`` is
# used only to compute ``hazard`` and is *not* stored.
F4_LABEL_COLUMNS: list[str] = [
    "contract_id", "day", "t1_ts", "y", "r_multiple", "barrier",
]

# Non-feature columns at the head of the table (identity + side channel +
# targets). ``hazard`` is a label-derived target, not a feature.
F4_CORE_COLUMNS: list[str] = [
    "contract_id", "day", "side", "split", "y", "r_multiple", "barrier",
    "hazard",
]

# Fragments that are forbidden among features (label-meta is target metadata;
# the F3 G block's cluster/`*_na` flags are categorical/missingness markers).
# NOTE: ``atr_pct`` is NOT here -- it is a PIT G feature, not label metadata.
F4_FORBIDDEN_FRAGMENTS: tuple[str, ...] = (
    "fill_price", "k_sl", "k_tp", "t1_ts", "t1_day", "decision_ts",
    "segme", "au", "cls_w", "entry",
)


def c_block_columns() -> list[str]:
    """All C feature columns (incl. ``carry_na``), schema order, w/o identity."""
    return [c for c in C_V3_SCHEMA if c not in ("contract_id", "day")]


def block_feature_columns(frame: pd.DataFrame) -> list[str]:
    """Feature columns of a W1 block = all columns except the identity pair."""
    if "contract_id" not in frame.columns or "day" not in frame.columns:
        raise ValueError("block frame missing contract_id/day identity")
    return [c for c in frame.columns if c not in ("contract_id", "day")]


def f4_feature_columns(
    x_model: Sequence[str],
    r_model: Sequence[str],
    e_model: Sequence[str],
    block_columns: Mapping[str, Sequence[str]],
) -> list[str]:
    """The full ordered F4 feature list (G + C + X/R/E + S/K/B/V)."""
    if any(len(cols) != len(set(cols)) for cols in (x_model, r_model, e_model)):
        raise ValueError("X/R/E model columns must be unique")
    missing = [b for b in F4_BLOCK_ORDER if b not in block_columns]
    if missing:
        raise ValueError(f"block_columns missing {missing}")
    return [
        *FEATURE_V2B_NAMES,
        *c_block_columns(),
        *x_model,
        *r_model,
        *e_model,
        *[c for b in F4_BLOCK_ORDER for c in block_columns[b]],
    ]


def f4_schema(
    x_model: Sequence[str],
    r_model: Sequence[str],
    e_model: Sequence[str],
    block_columns: Mapping[str, Sequence[str]],
) -> list[str]:
    """The full fixed F4 column order (determinism)."""
    features = f4_feature_columns(x_model, r_model, e_model, block_columns)
    if any(c in F4_CORE_COLUMNS for c in features):
        raise ValueError("feature column collides with a core column")
    return [*F4_CORE_COLUMNS, *features]


# ---------------------------------------------------------------------------
# Grid / alignment helpers
# ---------------------------------------------------------------------------


def _day_ns(series: Any) -> np.ndarray:
    """Normalized UTC-midnight epoch-ns int64 for a day column."""
    idx = pd.DatetimeIndex(pd.to_datetime(series, errors="coerce")).normalize()
    return idx.to_numpy(dtype="datetime64[ns]").astype("int64")


def key_set(frame: pd.DataFrame) -> set[tuple[str, int]]:
    """Unique ``(contract_id, day)`` keys of a frame (day in epoch-ns int)."""
    if not {"contract_id", "day"}.issubset(frame.columns):
        raise ValueError("frame missing contract_id/day for key_set")
    ids = frame["contract_id"].astype(str).to_numpy()
    days = _day_ns(frame["day"])
    return set(zip(ids, days.tolist()))


def assert_grid_covered(
    source_keys: set[tuple[str, int]],
    grid_keys: set[tuple[str, int]],
    what: str,
    *,
    tolerance: float = 0.001,
) -> None:
    """Fail when more than ``tolerance`` (default 0.1%) of the label grid is
    missing from ``source`` (the F3 store must cover the H=30 grid)."""
    if not grid_keys:
        raise ValueError(f"{what}: empty label grid")
    missing = grid_keys - source_keys
    ratio = float(len(missing)) / len(grid_keys)
    if ratio > tolerance:
        sample = sorted(missing)[:5]
        raise ValueError(
            f"{what}: {len(missing)}/{len(grid_keys)} label-grid rows missing "
            f"({ratio:.4%} > {tolerance:.4%}); sample {sample}"
        )


def assert_exact_alignment(
    source_keys: set[tuple[str, int]],
    grid_keys: set[tuple[str, int]],
    what: str,
) -> None:
    """Fail when ``source`` differs from the label grid in either direction.

    The W1 blocks S/K/B/V are built on the *exact* union (long ∪ short) grid:
    no extra rows (left_only) and no missing grid rows (right_only). Any
    mismatch is a data bug -- never filled by the store.
    """
    left = source_keys - grid_keys
    right = grid_keys - source_keys
    if left:
        raise ValueError(
            f"{what}: {len(left)} rows outside the label grid (left_only); "
            f"sample {sorted(left)[:5]}")
    if right:
        raise ValueError(
            f"{what}: {len(right)} label-grid rows missing (right_only); "
            f"sample {sorted(right)[:5]}")


# ---------------------------------------------------------------------------
# Label plumbing (pure)
# ---------------------------------------------------------------------------


def set_side(labels: pd.DataFrame, side: int) -> pd.DataFrame:
    """Overwrite the label-side channel with the F4 convention (0=long, 1=short)."""
    if side not in (0, 1):
        raise ValueError(f"side must be 0 (long) or 1 (short), got {side}")
    out = labels.copy()
    out["side"] = int(side)
    return out


def assign_split(
    frame: pd.DataFrame, split: Any, fraction_flag: bool = False,
) -> pd.DataFrame:
    """Map each row's day to ``train``/``val``/``test`` against a DaySplit.

    ``split`` is the day-axis split (``labels_v2.day_axis_split``); the first
    validation day is ``split.boundary_train_val``, the first test day is
    ``split.boundary_val_test``. Pure, deterministic.
    """
    days = pd.DatetimeIndex(pd.to_datetime(frame["day"], errors="coerce")).normalize()
    b1 = pd.Timestamp(split.boundary_train_val)
    b2 = pd.Timestamp(split.boundary_val_test)
    seg = np.where(days < b1, "train", np.where(days < b2, "val", "test"))
    out = frame.copy()
    out["split"] = seg
    return out


def compute_hazard(frame: pd.DataFrame, hazard_bins: int = 8) -> np.ndarray:
    """Discrete time-to-barrier target ``dur_bin`` for every row.

    Mirrors ``nn_robot.models.tcn_v3.time_to_barrier_targets`` exactly: trading-
    day ordinal lag ``ttb = ordinal(t1_day) - ordinal(day)`` over the frame's own
    sorted day calendar, clipped to ``[1, +inf)``, binned
    ``dur_bin = min(ttb - 1, hazard_bins - 1)``. ``t1_day`` derives from the
    frozen ``t1_ts`` (the label outcome -- never a feature).
    """
    if hazard_bins < 2:
        raise ValueError(f"hazard_bins must be >= 2, got {hazard_bins}")
    if "day" not in frame.columns or "t1_ts" not in frame.columns:
        raise ValueError("compute_hazard needs 'day' and 't1_ts' columns")
    days = pd.DatetimeIndex(pd.to_datetime(frame["day"], errors="coerce")).normalize()
    t1 = pd.DatetimeIndex(
        pd.to_datetime(frame["t1_ts"], errors="coerce")
    ).tz_localize(None).normalize()
    cal = np.sort(np.unique(days.to_numpy(dtype="datetime64[ns]")))
    o_d = np.searchsorted(cal, days.to_numpy(dtype="datetime64[ns]"))
    o_t = np.searchsorted(cal, t1.to_numpy(dtype="datetime64[ns]"))
    ttb = np.clip(o_t - o_d, 1, int(2**31 - 1)).astype(np.int64)
    return np.minimum(ttb - 1, int(hazard_bins) - 1).astype(np.int64)


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def _normalize_day(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["day"] = pd.to_datetime(out["day"], errors="coerce").dt.normalize()
    return out


def assemble_f4(
    long_df: pd.DataFrame,
    short_df: pd.DataFrame,
    blocks: Mapping[str, pd.DataFrame],
    *,
    x_model: Sequence[str],
    r_model: Sequence[str],
    e_model: Sequence[str],
    split: Any,
    f3_tolerance: float = 0.001,
    hazard_bins: int = 8,
    sort: bool = True,
) -> pd.DataFrame:
    """Assemble the F4 frame from the canonical long/short labels + blocks.

    ``blocks`` keys: ``F3`` (the F3/v1 store, served for G/C/X/R/E), ``S``,
    ``K``, ``B``, ``V``. Every block is verified against the combined
    (long ∪ short) grid -- F3 must cover it (default tolerance 0.1%), S/K/B/V
    must match exactly -- then merged by ``(contract_id, day)`` onto the ordered
    grid. Returns the final frame in ``f4_schema`` order, sorted by
    ``(contract_id, day, side)`` (``kind='mergesort'``, deterministic).
    """
    if "F3" not in blocks:
        raise ValueError("blocks missing the 'F3' store")
    if any(b not in blocks for b in F4_BLOCK_ORDER):
        raise ValueError(f"blocks missing {[b for b in F4_BLOCK_ORDER if b not in blocks]}")

    def _pick(labels: pd.DataFrame, side: int) -> pd.DataFrame:
        have = [c for c in F4_LABEL_COLUMNS if c in labels.columns]
        need = set(F4_LABEL_COLUMNS) - set(have)
        if need:
            raise ValueError(f"labels missing columns {sorted(need)}")
        return set_side(_normalize_day(labels[F4_LABEL_COLUMNS].copy()), side)

    long = _pick(long_df, 0)
    short = _pick(short_df, 1)
    if len(long) != len(short):
        raise ValueError(
            f"long ({len(long)}) and short ({len(short)}) row counts differ")
    full = pd.concat([long, short], ignore_index=True)
    grid_keys = key_set(full)
    if not grid_keys:
        raise ValueError("empty label grid")

    # split + hazard (uses t1_ts before it is dropped by the schema reindex)
    full = assign_split(full, split)
    full["hazard"] = compute_hazard(full, hazard_bins=hazard_bins)

    # F3-derived features: G/C + X/R/E model columns (M_* and label-meta never
    # selected; cluster/`*_na`/g_na are not part of the 47 G features either).
    f3 = blocks["F3"]
    f3_feats = [
        *FEATURE_V2B_NAMES,
        *c_block_columns(),
        *x_model,
        *r_model,
        *e_model,
    ]
    absent = [c for c in f3_feats if c not in f3.columns]
    if absent:
        raise ValueError(f"F3 block missing served feature columns {absent}")
    f3_src = _normalize_day(f3[["contract_id", "day", *f3_feats]].copy())
    assert_grid_covered(
        key_set(f3), grid_keys, "F3 store", tolerance=f3_tolerance)
    full = full.merge(f3_src, on=["contract_id", "day"], how="left", sort=False)
    if len(full) != 2 * len(long):
        raise ValueError(f"F3 merge changed row count: {len(full)}")

    # W1 blocks S/K/B/V: exact alignment, all feature columns served.
    block_columns: dict[str, list[str]] = {}
    for blk in F4_BLOCK_ORDER:
        fr = _normalize_day(blocks[blk])
        feats = block_feature_columns(fr)
        assert_exact_alignment(key_set(fr), grid_keys, f"block {blk}")
        absent = [c for c in feats if c not in fr.columns]
        if absent:
            raise ValueError(f"block {blk} missing feature columns {absent}")
        full = full.merge(
            fr[["contract_id", "day", *feats]], on=["contract_id", "day"],
            how="left", sort=False)
        if len(full) != 2 * len(long):
            raise ValueError(f"block {blk} merge changed row count: {len(full)}")
        block_columns[blk] = feats

    schema = f4_schema(x_model, r_model, e_model, block_columns)
    missing = [c for c in schema if c not in full.columns]
    if missing:
        raise ValueError(f"assembled frame missing schema columns {missing}")
    out = full[schema].reset_index(drop=True)
    if sort:
        out = out.sort_values(
            ["contract_id", "day", "side"], kind="mergesort").reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# Coverage / metadata
# ---------------------------------------------------------------------------


def _summary(
    out: pd.DataFrame, cols: Sequence[str], sha: str | None,
) -> dict[str, Any]:
    served = [c for c in cols if c in out.columns]
    n = len(out)
    if served:
        sub = out[served]
        rows_any = int(sub.isna().any(axis=1).sum())
        rows_all = int(sub.isna().all(axis=1).sum())
        # row is "covered" when NOT every served column is NaN on it (the W1
        # block-manifest convention: B/V keep all-NaN rows for families without
        # a spot reference, and those rows are the "uncovered" ones).
        coverage = float((~sub.isna().all(axis=1)).mean()) if n else 0.0
    else:
        rows_any, rows_all, coverage = n, n, 0.0
    return {
        "n_columns": int(len(cols)),
        "n_served_columns": len(served),
        "rows_any_nan": rows_any,
        "rows_all_nan": rows_all,
        "coverage": coverage,
        "source_sha256": sha,
    }


def block_ablation_f4(
    out: pd.DataFrame,
    blocks_meta: Mapping[str, Mapping[str, Any]],
    *,
    x_model: Sequence[str],
    r_model: Sequence[str],
    e_model: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Per-block model-ready summary for the manifest/report.

    Coverage is feature-level (share of rows where every served column of the
    block is finite), computed from the final F4 frame itself.
    """
    return {
        "G": _summary(out, FEATURE_V2B_NAMES,
                      blocks_meta.get("G", {}).get("sha256")),
        "C": _summary(out, c_block_columns(),
                      blocks_meta.get("C", {}).get("sha256")),
        "X": _summary(out, list(x_model), blocks_meta.get("X", {}).get("sha256")),
        "R": _summary(out, list(r_model), blocks_meta.get("R", {}).get("sha256")),
        "E": _summary(out, list(e_model), blocks_meta.get("E", {}).get("sha256")),
        **{
            blk: _summary(
                out,
                [c for c in out.columns if c.startswith(blk.lower() + "_")],
                blocks_meta.get(blk, {}).get("sha256"),
            )
            for blk in F4_BLOCK_ORDER
        },
    }


__all__ = [
    "F4_BLOCK_ORDER",
    "F4_LABEL_COLUMNS",
    "F4_CORE_COLUMNS",
    "F4_FORBIDDEN_FRAGMENTS",
    "c_block_columns",
    "block_feature_columns",
    "f4_feature_columns",
    "f4_schema",
    "key_set",
    "assert_grid_covered",
    "assert_exact_alignment",
    "set_side",
    "assign_split",
    "compute_hazard",
    "assemble_f4",
    "block_ablation_f4",
]
