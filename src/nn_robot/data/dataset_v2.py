"""Dataset assembly for the F2/v1 daily-decision store (features-v2.md §3-§5).

Pure, deterministic functions -- no I/O, no RNG, no config-file reads at
runtime. The only loaders live in ``scripts/features_v2.py``.

Pipeline (called per run by the CLI):

1. :func:`assemble_dataset` -- concatenates the per-contract feature frames,
   assigns ``segment`` (train/val/test) via the frozen :class:`DaySplit`
   masks ``purge = cfg.purge_days`` (H=7) / ``embargo = cfg.embargo_days`` (5)
   -- exactly the numbers frozen in the labels ``run.json`` split -- and adds
   the training weights: ``au`` (average uniqueness over the ``[decision_ts,
   t1_ts]`` windows of the train subset) and ``cls_w`` (balanced class
   weights, train only, 0 elsewhere). Segment boundaries are fixed on the full
   population *before* the liquidity gate (spec §3).
2. :func:`apply_liquidity_gate` -- PIT drop, independent of segment: rows with
   fewer than ``min_daily_days`` completed daily bars (``n_daily_closed``)
   **or** purged/embargoed by the split (``segment == "excluded"``) are
   removed, with a drop-statistics dict the CLI writes into the manifest
   (never a silent drop, spec §3).

``DATASET_V2_SCHEMA`` is the final fixed column order (spec §5):
identity/labels + segment/au/cls_w + G1/G2/G3 features (G4 absent in F2/v1) +
``cluster`` (categorical) + ``*_na`` flags. The PIT gate column
``n_daily_closed`` stays out of the served frame.

Alignment contract: ``labels_full`` rows correspond 1:1 (same contract order)
to the concatenated feature rows; :func:`assemble_dataset` verifies this and
fails fast otherwise, because ``au`` is derived from the labels'
``decision_ts``/``t1_ts`` windows, which the feature schema does not carry.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from nn_robot.data.features_v2 import (
    FEATURE_V2_NAMES,
    FLAG_COLUMNS_V2,
    G4_COLUMNS,
    GATE_COLUMNS_V2,
    FeatureV2Config,
)
from nn_robot.data.weights import average_uniqueness, class_weights

# Final fixed column order (spec §5) of the *served* dataset frame (post-gate,
# ``n_daily_closed`` stays internal to apply_liquidity_gate):
# identity/labels + segment/au/cls_w + G1/G2/G3 features (G4 absent in F2/v1)
# + ``cluster`` (categorical) + ``*_na`` flags.
DATASET_V2_SCHEMA: list[str] = [
    "contract_id", "day", "decision_ts", "side", "y", "r_multiple", "barrier",
    "is_timeout", "is_gap_sl",
    "segment", "au", "cls_w",
    *FEATURE_V2_NAMES,
    "cluster",
    *FLAG_COLUMNS_V2,
]

# F2/v1b dataset schema (ADR-0016): same identity/labels/first features, G4
# inserted before ``cluster``, ``intraday_na`` inside the flag block. Used only
# when the input carries G4 columns (or ``config.include_intraday``).
DATASET_V2_SCHEMA_V2B: list[str] = [
    "contract_id", "day", "decision_ts", "side", "y", "r_multiple", "barrier",
    "is_timeout", "is_gap_sl",
    "segment", "au", "cls_w",
    *FEATURE_V2_NAMES,
    *G4_COLUMNS,
    "cluster",
    *FLAG_COLUMNS_V2,
    "intraday_na",
]


def dataset_schema_v2(
    config: FeatureV2Config | None = None,
    columns: Sequence[str] | None = None,
) -> list[str]:
    """The served dataset schema for this run (v1 vs v1b).

    Resolved from ``config.include_intraday`` first, then from the presence of
    G4 columns in ``columns``. v1 stays byte-identical when intraday is off.
    """
    if config is not None and bool(getattr(config, "include_intraday", False)):
        return list(DATASET_V2_SCHEMA_V2B)
    if columns is not None and any(c in columns for c in G4_COLUMNS):
        return list(DATASET_V2_SCHEMA_V2B)
    return list(DATASET_V2_SCHEMA)


# Network-free re-export used by scripts/tests.
__all__ = [
    "DATASET_V2_SCHEMA",
    "DATASET_V2_SCHEMA_V2B",
    "FEATURE_V2_NAMES",
    "FLAG_COLUMNS_V2",
    "dataset_schema_v2",
    "assemble_dataset",
    "apply_liquidity_gate",
    "segment_stats",
]


def assemble_dataset(
    features_by_contract: Mapping[str, pd.DataFrame] | Sequence[pd.DataFrame],
    labels_full: pd.DataFrame,
    split: Any,
    *,
    config: FeatureV2Config | None = None,
    expected_split: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Concatenate the feature frames and add ``segment``/``au``/``cls_w``.

    - ``segment``: ``train``/``val``/``test`` from ``split.masks`` (the frozen
      :class:`DaySplit` from labels_v2, purge=cfg.purge_days/embargo=
      cfg.embargo_days); rows dropped by purge/embargo are marked ``excluded``
      and never leak into a segment (they are removed by the gate).
    - ``au``: average uniqueness of the train subset's ``[decision_ts, t1_ts]``
      windows (cross-contract overlap down-weighted), 0 outside train.
    - ``cls_w``: balanced inverse-frequency class weights on train, 0 outside.

    ``expected_split`` (the labels ``run.json["split"]`` row/y counts) is
    verified when provided -- this pins the dataset to exactly the frozen split
    boundaries (features-v2.md §4).
    """
    cfg = config if config is not None else FeatureV2Config()
    if isinstance(features_by_contract, Mapping):
        keys = sorted(features_by_contract)
        pop = pd.concat([features_by_contract[k] for k in keys], ignore_index=True)
    else:
        pop = pd.concat(list(features_by_contract), ignore_index=True)
    n = len(pop)

    if not isinstance(labels_full, pd.DataFrame) or len(labels_full) != n:
        raise ValueError(
            f"labels_full must be a DataFrame with {n} rows (1:1 with the "
            f"concatenated features), got {len(labels_full) if isinstance(labels_full, pd.DataFrame) else type(labels_full)!r}"
        )
    _check_alignment(pop, labels_full)

    tr, va, te = split.masks(
        pop["day"], purge_days=cfg.purge_days, embargo_days=cfg.embargo_days)
    tr = np.asarray(tr, dtype=bool)
    va = np.asarray(va, dtype=bool)
    te = np.asarray(te, dtype=bool)
    segment = np.where(tr, "train", np.where(va, "val", np.where(te, "test", "excluded")))

    if expected_split is not None:
        # row counts by segment must equal the frozen labels run.json split
        got = {"rows_train": int(tr.sum()), "rows_val": int(va.sum()),
               "rows_test": int(te.sum())}
        for key in ("rows_train", "rows_val", "rows_test"):
            if key in expected_split and int(expected_split[key]) != got[key]:
                raise ValueError(
                    f"split assert failed: {key} expected={expected_split[key]} "
                    f"got={got[key]} -- dataset does not reproduce the frozen "
                    f"labels run.json split"
                )
        # y counts are derived from labels_full (aligned 1:1 with pop)
        for seg, key in (("train", "y_train"), ("val", "y_val"), ("test", "y_test")):
            if key in expected_split:
                m = np.asarray(segment) == seg
                got_y = int(labels_full.loc[m, "y"].sum())
                if got_y != int(expected_split[key]):
                    raise ValueError(
                        f"split assert failed: {key} expected={expected_split[key]} "
                        f"got={got_y}"
                    )

    out = pop.copy()
    out["segment"] = pd.Series(segment, index=out.index, dtype=object)
    out["au"] = np.zeros(n, dtype=np.float64)
    out["cls_w"] = np.zeros(n, dtype=np.float64)
    if np.any(tr):
        au_src = labels_full.loc[tr, ["decision_ts", "t1_ts"]].rename(
            columns={"decision_ts": "t0", "t1_ts": "t1"})
        out.loc[tr, "au"] = average_uniqueness(au_src)
        out.loc[tr, "cls_w"] = class_weights(labels_full.loc[tr, "y"])

    schema = dataset_schema_v2(config=cfg, columns=out.columns)
    missing = [c for c in schema if c not in out.columns]
    if missing:
        raise ValueError(f"assembled frame missing schema columns {missing}")
    # keep the PIT gate column (n_daily_closed) available to the gate; it is
    # dropped from the served frame by apply_liquidity_gate.
    kept_order = [c for c in schema if c in out.columns] + \
                 [c for c in GATE_COLUMNS_V2 if c in out.columns]
    return out[kept_order].reset_index(drop=True)


def _check_alignment(pop: pd.DataFrame, labels_full: pd.DataFrame) -> None:
    """Verify the 1:1 (contract_id, day) alignment features<->labels."""
    if not {"contract_id", "day"}.issubset(pop.columns):
        raise ValueError("features frame missing contract_id/day (build features first)")
    if "contract_id" not in labels_full.columns or "day" not in labels_full.columns:
        raise ValueError("labels_full missing contract_id/day")
    pa = pop[["contract_id", "day"]].to_numpy(dtype=object)
    la = labels_full[["contract_id", "day"]].to_numpy(dtype=object)
    if len(pa) != len(la):
        raise ValueError("features/labels row count mismatch")
    # compare day as normalized ns values to be dtype-safe
    pop_day = pd.to_datetime(pop["day"], errors="coerce").dt.normalize().to_numpy(
        dtype="datetime64[ns]")
    lab_day = pd.to_datetime(labels_full["day"], errors="coerce").dt.normalize().to_numpy(
        dtype="datetime64[ns]")
    same = (pop["contract_id"].astype(str).to_numpy() == labels_full["contract_id"].astype(str).to_numpy()) \
        & (pop_day == lab_day)
    if not bool(same.all()):
        bad = int(np.flatnonzero(~same)[0]) if len(same) else 0
        raise ValueError(
            f"features/labels misaligned at row {bad}: "
            f"features ({pop['contract_id'].iloc[bad]}, {pop['day'].iloc[bad]}) "
            f"labels ({labels_full['contract_id'].iloc[bad]}, {labels_full['day'].iloc[bad]})"
        )


def apply_liquidity_gate(
    df: pd.DataFrame,
    min_daily_days: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """PIT liquidity gate (features-v2.md §3); returns (kept, drop_stats).

    A row is dropped when its completed daily history is shorter than
    ``min_daily_days`` (``n_daily_closed < min_daily_days``) **or** it was
    purged/embargoed by the split (``segment == "excluded"``). Both conditions
    are PIT and independent of the segment. Far-from-history NaN is NOT a drop
    reason (XGBoost handles it; logit imputes on train later).

    ``drop_stats`` is JSON-serializable and reports counts by reason and by
    segment so the manifest never hides a silent drop.
    """
    if "n_daily_closed" not in df.columns:
        raise ValueError("df missing gate column 'n_daily_closed' "
                         "(call build_features_for_contract first)")
    if int(min_daily_days) < 0:
        raise ValueError(f"min_daily_days must be >= 0, got {min_daily_days}")
    n_daily = df["n_daily_closed"].to_numpy(dtype=np.int64)
    cond_daily = n_daily < int(min_daily_days)

    stats: dict[str, Any] = {
        "min_daily_days": int(min_daily_days),
        "by_reason": {"insufficient_daily_days": int(cond_daily.sum())},
    }
    drop = np.asarray(cond_daily, dtype=bool)
    seg = None
    if "segment" in df.columns:
        seg = df["segment"].astype(str).to_numpy()
        purged = seg == "excluded"
        drop = drop | purged
        stats["by_reason"]["purged_by_split"] = int(purged.sum())
        seg_stats: dict[str, Any] = {}
        for s in ("train", "val", "test"):
            if seg is not None:
                m = seg == s
                seg_stats[s] = {
                    "input": int(m.sum()),
                    "kept": int((m & ~drop).sum()),
                    "dropped": int((m & drop).sum()),
                }
        stats["by_segment"] = seg_stats

    n_in = len(df)
    n_drop = int(drop.sum())
    stats["n_input"] = n_in
    stats["n_kept"] = int(n_in - n_drop)
    stats["n_dropped"] = n_drop
    stats["drop_fraction"] = float(n_drop / n_in) if n_in else 0.0

    kept_all = df.loc[~drop].copy()
    schema = dataset_schema_v2(columns=kept_all.columns)
    missing = [c for c in schema if c not in kept_all.columns]
    if missing:
        raise ValueError(f"kept frame missing schema columns {missing}")
    kept = kept_all[[c for c in schema if c in kept_all.columns] +
                    [c for c in kept_all.columns
                     if c not in schema and c not in GATE_COLUMNS_V2]]
    kept = kept.reset_index(drop=True)
    if seg is not None:
        stats["by_reason"]["purged_by_gate_overlap"] = int(
            (cond_daily & (seg == "excluded")).sum())
    return kept, stats


def segment_stats(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Per-segment row/positive counts (manifest evidence, features-v2.md §6)."""
    out: dict[str, dict[str, int]] = {}
    if "segment" not in df.columns or "y" not in df.columns:
        return out
    for seg in ("train", "val", "test", "excluded"):
        m = (df["segment"] == seg).to_numpy()
        if not m.any():
            continue
        out[seg] = {
            "n": int(m.sum()),
            "n_pos": int(pd.to_numeric(df.loc[m, "y"], errors="coerce").fillna(0).sum()),
        }
    return out
