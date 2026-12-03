"""F4/v1 -> W2 TCN training frame adapter (PLAN-20261203-goal-recovery section W2).

The frozen F4 store (``data/processed/features_v4/F4/v1/f4.parquet``) is the
single model-facing table for the W2 TCN: 25 880 rows x 168 columns (8 core +
160 features), one row per ``(contract_id, day, side)``, no ``cluster`` and no
``M_*`` block; ``side`` 0 = long, 1 = short.

The TCN pipeline (``nn_robot.models.tcn_v3`` / ``scripts.train_d2``) is written
for the F3 store, whose frame already carries the labels join (``t1_ts``/
``t1_day``/``entry``/``sl``/``decision_ts``), ``au``/``cls_w`` and a categorical
``cluster`` column -- none of which F4 serves. This module is the **read-only**
adapter that re-attaches them deterministically without touching F4 or the
labels (RULES: PIT strict, no mutation, one source of truth):

- re-join ``t1_ts`` / ``entry`` / ``sl`` / ``decision_ts`` from the frozen
  canonical ADR-0020 labels (long ``RUN-20261203-W02lab-1`` + short
  ``RUN-20261203-W03lab-short``) on ``(day, contract_id, side)`` and **assert
  the side bijection** (F4 0/1 <-> labels +1/-1) with 0 unmatched / conflicts;
- rename ``split`` -> ``segment`` and add ``t1_day`` (WFCV purge/embargo),
  a constant ``cluster`` channel (F4 has none; also what the judge reads), and
  ``au``/``cls_w`` recomputed on the *train* segment only (identical
  ``average_uniqueness`` x ``class_weights`` semantics as ``gbdt_v2._au_cls_w``);
- the B-basis EUR tail (``b_eur_ret_*`` after 2024-06-11) is **never dropped**:
  it stays all-NaN on the val/test tail by design and the TCN normalises NaN to
  the train median inside ``fit_sequence_preprocessor``/``build_sequences``.

Features are exactly ``[c for c in F4 columns if c not in F4_CORE_COLUMNS]``
(160, schema order G47 + C7 + X12 + R7 + E6 + S14 + K11 + B28 + V28). The
manifest ``model_columns`` (X/R/E gate selector, 25 columns) is NOT the W2
feature set. No label metadata is ever exposed as a feature (guarded).

Pure data module: no GPU, no network, no tokens; deterministic (stable sort,
no RNG); the CLI/tests consume this adapter.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from nn_robot.data.f4_store import (
    F4_CORE_COLUMNS,
    F4_FORBIDDEN_FRAGMENTS,
)
from nn_robot.data.weights import average_uniqueness, class_weights
from nn_robot.models.gbdt_v2 import META_EXCLUDED_V2

#: F4 ``side`` channel -> frozen-label ``side`` sign.
#: F4 serves 0 = long, 1 = short (f4_store docstring); labels use +1 / -1.
SIDE_F4_TO_LABEL: dict[int, int] = {0: 1, 1: -1}

#: Expected size of the W2 feature set (schema G47+C7+X12+R7+E6+S14+K11+B28+V28).
F4_FEATURE_COUNT: int = 160

#: Label columns that must be re-attached for the TCN pipeline + judge.
LABEL_JOIN_COLUMNS: tuple[str, ...] = (
    "t1_ts", "entry", "sl", "decision_ts",
)

#: Sentinel cluster value for the constant cluster channel (F4 has none).
DEFAULT_CLUSTER_VALUE: str = "F4"


def f4_feature_columns(frame: pd.DataFrame) -> list[str]:
    """The exact W2 feature list: F4 columns minus the 8 core columns.

    Order is the frozen F4 schema order (``f4_schema``); count is asserted to be
    exactly :data:`F4_FEATURE_COUNT`. The manifest ``model_columns`` (X/R/E
    gate selector) is deliberately **not** used here.
    """
    missing = [c for c in F4_CORE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"F4 frame missing core columns {missing}")
    feats = [c for c in frame.columns if c not in F4_CORE_COLUMNS]
    if len(feats) != F4_FEATURE_COUNT:
        raise ValueError(
            f"F4 feature count {len(feats)} != expected {F4_FEATURE_COUNT}")
    if len(set(feats)) != len(feats):
        raise ValueError("F4 feature list must be unique")
    return feats


def guard_no_label_leak(features: Sequence[str]) -> None:
    """Reject any label/meta/cost column inside the W2 feature list (M4)."""
    bad = {
        c for c in features
        if c in META_EXCLUDED_V2
        or any(frag in c for frag in F4_FORBIDDEN_FRAGMENTS)
        or c in F4_CORE_COLUMNS
    }
    if bad:
        raise ValueError(
            f"M4: W2 feature list leaks label/meta columns: {sorted(bad)}")


def _normalize_day(series: Any) -> np.ndarray:
    """Normalized UTC-midnight ``datetime64[ns]`` values (position-safe)."""
    return pd.DatetimeIndex(pd.to_datetime(series, errors="coerce")
                            ).normalize().to_numpy(dtype="datetime64[ns]")


def load_label_side(labels_dir: Path, f4_side: int) -> pd.DataFrame:
    """All frozen-label rows of one side (0=long, 1=short) -> join columns.

    Reads every ``*.parquet`` under ``labels_dir`` (the side directory), keeps
    the label rows whose ``side`` matches the frozen sign for ``f4_side``
    (:data:`SIDE_F4_TO_LABEL`), normalises ``day`` and returns a frame of
    ``(day, contract_id, side=f4_side, t1_ts, entry, sl, decision_ts)``.
    """
    if f4_side not in SIDE_F4_TO_LABEL:
        raise ValueError(f"f4_side must be in {sorted(SIDE_F4_TO_LABEL)}, got {f4_side}")
    label_side = SIDE_F4_TO_LABEL[int(f4_side)]
    files = sorted(labels_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no label parquets under {labels_dir}")
    parts: list[pd.DataFrame] = []
    for p in files:
        df = pd.read_parquet(
            p,
            columns=["day", "contract_id", "side", "t1_ts", "entry", "sl",
                     "decision_ts", "y", "r_multiple", "barrier"],
        )
        df = df[df["side"].astype(int) == label_side]
        if df.empty:
            continue
        parts.append(df)
    if not parts:
        raise ValueError(
            f"label dir {labels_dir} has 0 rows for label side {label_side}")
    out = pd.concat(parts, ignore_index=True)
    out["side"] = int(f4_side)
    out["day"] = _normalize_day(out["day"])
    out["contract_id"] = out["contract_id"].astype(str)
    return out


def load_labels(
    labels_long_dir: Path,
    labels_short_dir: Path,
) -> pd.DataFrame:
    """Concatenated (long + short) label join columns with the F4 side encoding."""
    return pd.concat(
        [load_label_side(labels_long_dir, 0),
         load_label_side(labels_short_dir, 1)],
        ignore_index=True,
    )


def assert_side_bijection(f4: pd.DataFrame, labels: pd.DataFrame) -> dict[str, int]:
    """F4 (day, contract_id, side) <-> label rows bijection; raise on any leak.

    Checks: every F4 row has exactly one label row on the same key, every label
    row has exactly one F4 row, and no key duplicates (0 unmatched each way /
    0 conflicts); plus the target columns (``y``/``r_multiple``/``barrier``)
    carried by both F4 and labels are identical (0 mismatches).
    """
    need = {"contract_id", "day", "side", "y", "r_multiple", "barrier"}
    if not need.issubset(f4.columns):
        raise ValueError(f"F4 missing columns for bijection: {sorted(need - set(f4.columns))}")
    lab_need = {"contract_id", "day", "side", "y", "r_multiple", "barrier", "t1_ts",
                "entry", "sl", "decision_ts"}
    if not lab_need.issubset(labels.columns):
        raise ValueError(
            f"labels missing columns for bijection: {sorted(lab_need - set(labels.columns))}")

    need_cols = ["contract_id", "day", "side", "y", "r_multiple", "barrier"]

    f4_keys = f4[["contract_id", "day", "side"]].copy()
    lab_keys = labels[["contract_id", "day", "side"]].copy()
    if int(f4_keys.duplicated().sum()) or int(lab_keys.duplicated().sum()):
        raise ValueError("duplicate (contract_id, day, side) keys in F4/labels")

    merged = f4[need_cols].merge(
        labels[list(lab_need)],
        on=["contract_id", "day", "side"],
        how="left",
        indicator=True,
        validate="one_to_one",
    )
    left_only = int((merged["_merge"] == "left_only").sum())
    if left_only:
        raise ValueError(f"{left_only} F4 rows have no label row (bijection broken)")
    if int(merged["_merge"].ne("both").sum()) != 0:
        raise ValueError("F4<->labels join leaked rows beyond both")
    # label rows with no F4 row -> right-only via a reversed join
    lab_join = lab_keys.merge(
        f4[["contract_id", "day", "side"]],
        on=["contract_id", "day", "side"],
        how="left",
        indicator=True,
    )
    right_only = int((lab_join["_merge"] == "left_only").sum())
    if right_only:
        raise ValueError(f"{right_only} label rows have no F4 row (bijection broken)")

    n_y = int(((merged["y_x"] != merged["y_y"]) &
               merged["y_x"].notna() & merged["y_y"].notna()).sum())
    n_r = int((merged["r_multiple_x"] - merged["r_multiple_y"]).abs().gt(0.0).sum())
    n_b = int((merged["barrier_x"] != merged["barrier_y"]).sum())
    if n_y or n_r or n_b:
        raise ValueError(
            f"F4/labels target mismatch: y {n_y}, r_multiple {n_r}, barrier {n_b}")
    return {
        "n_f4_rows": int(len(f4)),
        "n_label_rows": int(len(labels)),
        "unmatched_f4": 0,
        "unmatched_labels": 0,
        "multi_match": 0,
        "target_mismatches": 0,
    }


def add_sample_weights(frame: pd.DataFrame, train_mask: np.ndarray) -> pd.DataFrame:
    """``au``/``cls_w`` on train rows (identically to ``gbdt_v2._au_cls_w``).

    Values are non-zero on the train segment only (0 elsewhere), so WFCV weight
    never touches val/test rows. ``decision_ts``/``t1_ts`` must be present
    (labels join); uses ``average_uniqueness`` over ``[decision_ts, t1_ts]``
    windows and ``class_weights`` over ``y``. Fills the frame in place.
    """
    mask = np.asarray(train_mask, dtype=bool)
    if len(mask) != len(frame):
        raise ValueError("train_mask must align with frame rows")
    missing = {"decision_ts", "t1_ts", "y"} - set(frame.columns)
    if missing:
        raise ValueError(f"weight recompute needs label columns {sorted(missing)}")
    n = len(frame)
    au = np.zeros(n, dtype=np.float64)
    cw = np.zeros(n, dtype=np.float64)
    if not mask.any():
        frame["au"] = au
        frame["cls_w"] = cw
        return frame
    tr = frame.loc[mask]
    src = tr[["decision_ts", "t1_ts"]].rename(
        columns={"decision_ts": "t0", "t1_ts": "t1"})
    tr_au = average_uniqueness(src)
    tr_cw = class_weights(tr["y"].astype(int).to_numpy())
    if len(tr_au) != int(mask.sum()) or len(tr_cw) != int(mask.sum()):
        raise ValueError("weight recompute row-count mismatch")
    au[mask] = tr_au
    cw[mask] = tr_cw
    frame["au"] = au
    frame["cls_w"] = cw
    return frame


def build_dataset4(
    f4_path: Path,
    labels_long_dir: Path,
    labels_short_dir: Path,
    *,
    cluster_value: str = DEFAULT_CLUSTER_VALUE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the W2 training frame from the frozen F4 store + labels.

    Read-only: F4 parquet and label parquets are only read. Returns
    ``(frame, info)`` where ``frame`` carries the 160 features + the F4 core
    (``split`` renamed to ``segment``) + the re-attached labels join
    (``t1_ts``/``entry``/``sl``/``decision_ts``/``t1_day``) + the constant
    ``cluster`` channel + ``au``/``cls_w``. ``info`` reports the side
    bijection + split counts + feature count (adapter acceptance).
    """
    f4_path = Path(f4_path)
    if not f4_path.is_file():
        raise FileNotFoundError(f"F4 store not found: {f4_path}")
    f4 = pd.read_parquet(f4_path)
    labels = load_labels(Path(labels_long_dir), Path(labels_short_dir))

    # features from the ORIGINAL untouched F4 frame (still carries ``split``).
    # Must be derived before the rename: f4_feature_columns checks the frozen
    # F4_CORE_COLUMNS list which names ``split``, not ``segment``.
    features = f4_feature_columns(f4)
    guard_no_label_leak(features)

    step1 = None
    if "split" in f4.columns:
        f4 = f4.rename(columns={"split": "segment"})
        step1 = "renamed split->segment"

    counts = assert_side_bijection(f4, labels)

    # re-attach the labels join columns (t1_ts/entry/sl/decision_ts)
    joined = f4.merge(
        labels[["contract_id", "day", "side"] + list(LABEL_JOIN_COLUMNS)],
        on=["contract_id", "day", "side"],
        how="left",
        validate="one_to_one",
    )
    if int(joined[list(LABEL_JOIN_COLUMNS)].isna().any(axis=1).sum()):
        raise ValueError("labels join produced NaN t1_ts/entry/sl/decision_ts rows")

    # deterministic (contract_id, day, side) order (stable, no RNG)
    joined = joined.sort_values(
        ["contract_id", "day", "side"], kind="mergesort").reset_index(drop=True)

    # t1_day for WFCV purge/embargo (normalized, tz-naive -> labels_v2 convention)
    joined["t1_day"] = (
        pd.to_datetime(joined["t1_ts"], errors="coerce")
        .dt.tz_localize(None).dt.normalize())

    # constant cluster channel (F4 has none; judge reads a non-null cluster)
    joined["cluster"] = cluster_value

    seg = joined["segment"].astype(str).to_numpy()
    if not set(seg).issubset({"train", "val", "test"}):
        raise ValueError(f"F4 segment values not in {{train,val,test}}: {sorted(set(seg))}")
    add_sample_weights(joined, seg == "train")

    split = {s: int((seg == s).sum()) for s in ("train", "val", "test")}
    info = {
        "n_rows": int(len(joined)),
        "n_columns": int(joined.shape[1]),
        "n_features": len(features),
        "n_contracts": int(joined["contract_id"].nunique()),
        "n_sides": int(joined["side"].nunique()),
        "split": split,
        "bijection": counts,
        "features": features,
        "step1": step1,
    }
    return joined, info


__all__ = [
    "DEFAULT_CLUSTER_VALUE",
    "F4_FEATURE_COUNT",
    "F4_CORE_COLUMNS",
    "LABEL_JOIN_COLUMNS",
    "SIDE_F4_TO_LABEL",
    "add_sample_weights",
    "assert_side_bijection",
    "build_dataset4",
    "f4_feature_columns",
    "guard_no_label_leak",
    "load_label_side",
    "load_labels",
]
