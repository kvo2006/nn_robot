"""F4/F5 -> D5 tail-first TCN training frame adapter (PLAN-20261204 step 3, ADR-0023).

The D5 harness consumes **either** the frozen F4 store
(``data/processed/features_v4/F4/v1/f4.parquet``, 8 core columns + 160 features)
**or** the F5 store built by step 2 (``data/processed/features_v5/F5/v1/f5.parquet``,
``F4 (=8 core + 160 features) + O_* (22 features)``, one row per
``(contract_id, day, side)``, 0 drop).  The two stores share the F4 core schema,
so the adapter is **schema-driven**: presence of ``o_*`` columns selects the F5
mode (``160 + 22 = 182`` features), their absence selects the F4 mode (``160``).

This module mirrors ``dataset_v4`` (the read-only W2 adapter) and **reuses** its
public helpers -- ``load_labels`` / ``assert_side_bijection`` /
``add_sample_weights`` / ``guard_no_label_leak`` / ``SIDE_F4_TO_LABEL`` /
``LABEL_JOIN_COLUMNS`` -- so there is exactly one implementation of the label
re-join / side-bijection / weight semantics (RULES: single code). It adds:

- ``feature_columns``/``store_mode``: the exact D5 feature list = the store
  columns minus the 8 F4 core columns (``contract_id``, ``day``, ``side``,
  ``split``, ``y``, ``r_multiple``, ``barrier``, ``hazard``), asserted to be
  ``160`` (F4) or ``160 + 22`` (F5).  Label/meta columns are **never**
  features (``guard_no_label_leak`` covers the P5D1 CORRIGENDUM set:
  ``tp``/``fill_price``/``k_sl``/``k_tp``/``h`` and everything in
  ``META_EXCLUDED_V2`` / ``F4_FORBIDDEN_FRAGMENTS``).
- ``cast_missing_channels``: **NaN-cast to mask channel** -- every feature is
  numeric-cast and non-finite values become NaN.  The TCN's
  ``fit_sequence_preprocessor``/``build_sequences`` then substitutes NaN with
  the train median (`0` after standardization), i.e. a missing channel is
  **masked to zero** (the ``O_*``-NaN handling for MMI/PT/PD and pre-listing
  days is exactly this path; proven by ``test_dataset_v5``).
- ``build_dataset5``: builds the D5 training frame (segment rename,
  deterministic ``(contract_id, day, side)`` order, labels re-join, constant
  ``cluster`` channel, ``t1_day``, ``au``/``cls_w`` train-only) with an
  ``info`` dict reporting the store mode, O_* presence and per-channel
  missingness.

The ``cluster`` channel is a constant non-null value (``F5`` / ``F4``); the
model's categorical embedding channel is ``side`` (0=long / 1=short), exactly
the W2/D2 convention -- the judge re-clusters by family via ``--cluster-calendar``
anyway (VER-20261204-001 MED fix).

Pure data module: no GPU, no network, no tokens; deterministic (stable sort, no
RNG); read-only on the store and label parquets.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from nn_robot.data.dataset_v4 import (
    F4_CORE_COLUMNS,
    F4_FEATURE_COUNT,
    LABEL_JOIN_COLUMNS,
    SIDE_F4_TO_LABEL,
    add_sample_weights,
    assert_side_bijection,
    guard_no_label_leak,
    load_labels,
)

#: Prefix of the option block ``O_*`` (docs/architecture/options-o-block.md §4).
O_BLOCK_PREFIX: str = "o_"

#: Contract size of the option block (options-o-block.md §4, order fixed).
F5_O_FEATURE_COUNT: int = 22

#: F4 + O_* = total D5 feature count (asserted in F5 mode).
F5_FEATURE_COUNT: int = F4_FEATURE_COUNT + F5_O_FEATURE_COUNT

#: Sentinel cluster channel value (mirrors dataset_v4::DEFAULT_CLUSTER_VALUE).
DEFAULT_CLUSTER_VALUE_F5: str = "F5"
DEFAULT_CLUSTER_VALUE_F4: str = "F4"


def o_feature_columns(frame: pd.DataFrame) -> list[str]:
    """The ordered ``O_*`` feature columns of the store (schema order).

    Returns ``[]`` for an F4 store. When present, the count must be exactly
    :data:`F5_O_FEATURE_COUNT` (contract, fail-fast).
    """
    feats = [str(c) for c in frame.columns if str(c).startswith(O_BLOCK_PREFIX)]
    if feats and len(feats) != F5_O_FEATURE_COUNT:
        raise ValueError(
            f"F5 store O_* feature count {len(feats)} != expected "
            f"{F5_O_FEATURE_COUNT} (options-o-block.md §4)")
    if len(set(feats)) != len(feats):
        raise ValueError("F5 store O_* feature list must be unique")
    return feats


def store_mode(frame: pd.DataFrame) -> str:
    """``F4`` when the frame carries no ``O_*`` columns, else ``F5``."""
    return "F5" if o_feature_columns(frame) else "F4"


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """The exact D5 feature list = store columns minus the 8 F4 core columns.

    Schema-driven: ``F4`` mode asserts exactly :data:`F4_FEATURE_COUNT` (160);
    ``F5`` mode asserts exactly :data:`F5_FEATURE_COUNT` (182) with the ``O_*``
    block included.  Count/core presence and the label-meta leak guard are all
    asserted (mirror of ``dataset_v4.f4_feature_columns`` + ``guard_no_label_leak``).
    """
    missing = [c for c in F4_CORE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"store frame missing core columns {missing}")
    feats = [str(c) for c in frame.columns if c not in F4_CORE_COLUMNS]
    mode = store_mode(frame)
    expected = F5_FEATURE_COUNT if mode == "F5" else F4_FEATURE_COUNT
    if len(feats) != expected:
        raise ValueError(
            f"{mode} store feature count {len(feats)} != expected {expected} "
            f"({F5_FEATURE_COUNT} for F5 = F4 {F4_FEATURE_COUNT} + O_* "
            f"{F5_O_FEATURE_COUNT}; {F4_FEATURE_COUNT} for F4)")
    if len(set(feats)) != len(feats):
        raise ValueError("store feature list must be unique")
    guard_no_label_leak(feats)
    return feats


def cast_missing_channels(
    frame: pd.DataFrame,
    feat_cols: Sequence[str],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """NaN-cast to mask channel: non-finite feature values become NaN.

    Mirrors the W2/F4 NaN contract (the B-basis EUR tail stays all-NaN and is
    *never* dropped): a feature value that is not finite is invalid and must not
    look like a real ``0`` -- it becomes NaN and is later masked to the train
    median (`0` after standardization) inside ``tcn_v3.build_sequences``.  This
    is the ``O_*``-NaN handling for MMI/PT/PD and pre-listing days.

    Returns ``(copy, missing_by_feature)`` with a per-channel NaN count
    (deterministic column order of ``feat_cols``).  Read-only on ``frame``.
    """
    out = frame.copy()
    missing: dict[str, int] = {}
    for c in feat_cols:
        if c not in out.columns:
            continue
        v = pd.to_numeric(out[c], errors="coerce")
        arr = v.to_numpy(dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        out[c] = arr
        missing[c] = int(np.isnan(arr).sum())
    return out, missing


def _normalize_day(series: Any) -> np.ndarray:
    """Normalized UTC-midnight ``datetime64[ns]`` values (position-safe)."""
    return pd.DatetimeIndex(pd.to_datetime(series, errors="coerce")
                            ).normalize().to_numpy(dtype="datetime64[ns]")


def build_dataset5(
    store_path: Path,
    labels_long_dir: Path,
    labels_short_dir: Path,
    *,
    cluster_default: str | None = None,
    require_mode: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the D5 training frame from the frozen F4 or F5 store + labels.

    Read-only: the store parquet and label parquets are only read.  Returns
    ``(frame, info)`` where ``frame`` carries the feature columns + the F4 core
    (``split`` renamed to ``segment``) + re-attached labels join
    (``t1_ts``/``entry``/``sl``/``decision_ts``/``t1_day``) + a constant
    ``cluster`` channel + ``au``/``cls_w``.  ``info`` reports the store mode,
    the O_* columns, feature count, side bijection, split counts and the
    per-channel missingness (adapter acceptance).
    """
    store_path = Path(store_path)
    if not store_path.is_file():
        raise FileNotFoundError(f"store not found: {store_path}")
    store = pd.read_parquet(store_path)

    mode = store_mode(store)
    if require_mode is not None and mode != require_mode:
        raise ValueError(
            f"store mode {mode} != required {require_mode} (store {store_path})")
    o_cols = o_feature_columns(store)
    feats = feature_columns(store)

    labels = load_labels(Path(labels_long_dir), Path(labels_short_dir))

    step1 = None
    if "split" in store.columns:
        store = store.rename(columns={"split": "segment"})
        step1 = "renamed split->segment"

    counts = assert_side_bijection(store, labels)

    joined = store.merge(
        labels[["contract_id", "day", "side"] + list(LABEL_JOIN_COLUMNS)],
        on=["contract_id", "day", "side"],
        how="left",
        validate="one_to_one",
    )
    if int(joined[list(LABEL_JOIN_COLUMNS)].isna().any(axis=1).sum()):
        raise ValueError("labels join produced NaN t1_ts/entry/sl/decision_ts rows")

    joined = joined.sort_values(
        ["contract_id", "day", "side"], kind="mergesort").reset_index(drop=True)

    joined["t1_day"] = (
        pd.to_datetime(joined["t1_ts"], errors="coerce")
        .dt.tz_localize(None).dt.normalize())

    if cluster_default is None:
        cluster_default = DEFAULT_CLUSTER_VALUE_F5 if mode == "F5" \
            else DEFAULT_CLUSTER_VALUE_F4
    joined["cluster"] = cluster_default

    seg = joined["segment"].astype(str).to_numpy()
    if not set(seg).issubset({"train", "val", "test"}):
        raise ValueError(
            f"store segment values not in {{train,val,test}}: {sorted(set(seg))}")
    add_sample_weights(joined, seg == "train")

    # NaN-cast to mask channel (O_* NaN for MMI/PT/PD + pre-listing days).
    joined, missing = cast_missing_channels(joined, feats)

    split = {s: int((seg == s).sum()) for s in ("train", "val", "test")}
    info = {
        "n_rows": int(len(joined)),
        "n_columns": int(joined.shape[1]),
        "n_features": int(len(feats)),
        "store_mode": mode,
        "o_feature_count": int(len(o_cols)),
        "o_features": list(o_cols),
        "n_contracts": int(joined["contract_id"].nunique()),
        "n_sides": int(joined["side"].nunique()),
        "split": split,
        "bijection": counts,
        "features": list(feats),
        "feature_columns_sha256": _sha256(json.dumps(feats, ensure_ascii=False)),
        "missing_by_feature": missing,
        "step1": step1,
    }
    return joined, info


def _sha256(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


__all__ = [
    "DEFAULT_CLUSTER_VALUE_F4",
    "DEFAULT_CLUSTER_VALUE_F5",
    "F5_FEATURE_COUNT",
    "F5_O_FEATURE_COUNT",
    "O_BLOCK_PREFIX",
    "build_dataset5",
    "cast_missing_channels",
    "feature_columns",
    "o_feature_columns",
    "store_mode",
]
