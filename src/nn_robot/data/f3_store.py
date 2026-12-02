"""F3/v1 feature store (PLAN-20261202 section 7 P4).

The single model-facing table that D1 (and later heads) train on: every frozen
V2 input block re-aligned 1:1 to the *full* frozen label population (23 890
rows, **no drop**). Pure, deterministic helpers only -- all I/O lives in
``scripts/build_f3.py``.

Blocks served (``F3_SCHEMA`` order):
- identity        ``contract_id, day``;
- target          the label path columns (y, r_multiple, barrier, SL/TP, ATR,
                   horizons ...) -- ``atr_pct`` comes from the G block (identical
                   per ATR-QC; labels and daily share the same normalization);
- split/weights   ``segment`` (train/val/test/excluded, purge=7/embargo=5 via the
                   frozen DaySplit), ``au``, ``cls_w`` (train only);
- G               the F2/v1b-asof PIT feature set recomputed in *align-to-labels*
                   mode (no liquidity-gate drop): FEATURE_V2B_NAMES + ``cluster``
                   + FLAG_COLUMNS_V2B + the composite ``g_na`` (any G feature
                   NaN on the row). Rows the gate would have dropped keep their
                   (mostly NaN) features + flags -- segment masks still mark them;
- C               carry/term-structure block (all columns incl. ``carry_na``);
- M               microstructure 1m block (all columns incl. ``micro_na``);
- X / R / E       only the block's **model_columns** (X 12, R 7, E 6 as pinned in
                   each ``manifest.json`` ``acceptance.model_columns``).

The task forbids touching the frozen source modules, so none of
``features_v2.py``/``dataset_v2.py``/``features_v3.py`` files are modified here;
F3 only composes their already-verified artifacts and the pure builders they
expose.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from nn_robot.data.features_v2 import (
    FEATURE_V2_NAMES,
    FEATURE_V2B_NAMES,
    FLAG_COLUMNS_V2,
    FLAG_COLUMNS_V2B,
    G4_COLUMNS,
    GATE_COLUMNS_V2,
)
from nn_robot.data.features_v3 import (
    C_V3_SCHEMA,
    M_V3_SCHEMA,
    R_V3_SCHEMA,
    E_V3_SCHEMA,
    X_V3_SCHEMA,
)

# ---------------------------------------------------------------------------
# Frozen model column lists (P3 acceptance, VER tracker): read at runtime from
# each block's manifest (``acceptance.model_columns``) -- the constants here are
# the *expected* values and are asserted by ``assert_expected_model_columns``.
# ---------------------------------------------------------------------------

EXPECTED_X_MODEL_COLUMNS: list[str] = [
    "mkt_ret_21", "mkt_trend_60",
    "x_ret_21_raw", "x_vol_21_raw", "x_vol_percentile_252", "x_beta_21",
    "x_ll_fam_lag_1", "x_ll_mkt_lag_1", "x_ll_fam_lag_5", "x_ll_mkt_lag_5",
    "x_rank_ret_21", "x_jack_ret_21",
]

EXPECTED_R_MODEL_COLUMNS: list[str] = [
    "r_days_to_expiry", "r_days_to_expiry_trading", "r_is_month_end",
    "r_is_quarter_end", "r_days_to_month_end", "r_month", "r_index_div_season",
]

EXPECTED_E_MODEL_COLUMNS: list[str] = [
    "e_sigma_ref_park", "e_sigma_ref_rv", "e_expected_park", "e_expected_rv",
    "e_tp_over_exp_park", "e_sl_over_exp_park",
]

# Column counts pinned by the P3 gate (X 12/20, R 7/10, E 6/11).
EXPECTED_MODEL_COUNTS: dict[str, int] = {"X": 12, "R": 7, "E": 6}

# ---------------------------------------------------------------------------
# F3 schema pieces
# ---------------------------------------------------------------------------

# Target/path columns carried from the frozen labels into the store. ``atr_pct``
# is intentionally *not* here: the G block already serves it (identical value).
F3_LABEL_TARGET_COLUMNS: list[str] = [
    "decision_ts", "side", "entry", "sl", "tp", "y", "barrier",
    "is_timeout", "is_gap_sl", "fill_price", "r_multiple", "t1_ts",
    "k_sl", "k_tp", "h",
]

F3_SPLIT_COLUMNS: list[str] = ["segment", "au", "cls_w"]

# Columns the label frame adds to the assembled F2 frame (the rest are already
# carried through ``build_features_for_contract``: decision_ts/side/y/r_multiple/
# barrier/is_timeout/is_gap_sl).
F3_TARGET_FROM_LABELS: list[str] = [
    "entry", "sl", "tp", "fill_price", "t1_ts", "k_sl", "k_tp", "h",
]


# Block feature column groups (identity/`*_na` handling mirrors each block
# schema; X/R/E serve only ``model_columns``).
def c_block_columns() -> list[str]:
    """All C feature columns (incl. ``carry_na``), schema order, w/o identity."""
    return [c for c in C_V3_SCHEMA if c not in ("contract_id", "day")]


def m_block_columns() -> list[str]:
    """All M feature columns (incl. ``micro_na``), schema order, w/o identity."""
    return [c for c in M_V3_SCHEMA if c not in ("contract_id", "day")]


def g_block_flag_columns() -> list[str]:
    return list(FLAG_COLUMNS_V2B)


def model_columns_from_manifest(manifest: Mapping[str, Any], block: str) -> list[str]:
    """Block model columns straight from the artifact manifest (source of truth).

    Raises :class:`ValueError` when the manifest has no ``acceptance`` section or
    the ``model_columns`` list is empty (the P3 gate did not run for the block).
    """
    acc = manifest.get("acceptance")
    if not isinstance(acc, dict) or not isinstance(acc.get("model_columns"), list):
        raise ValueError(
            f"{block}: manifest has no acceptance.model_columns "
            "(P3 gate missing for this block)"
        )
    cols = [str(c) for c in acc["model_columns"]]
    if not cols:
        raise ValueError(f"{block}: acceptance.model_columns is empty")
    return cols


def assert_expected_model_columns(block: str, cols: Sequence[str]) -> None:
    """Fail fast when the frozen gate output differs from the P3-pinned list."""
    expected = {
        "X": EXPECTED_X_MODEL_COLUMNS,
        "R": EXPECTED_R_MODEL_COLUMNS,
        "E": EXPECTED_E_MODEL_COLUMNS,
    }[block]
    if list(cols) != list(expected):
        raise ValueError(
            f"{block}: model_columns changed vs the frozen P3 gate\n"
            f"  got      {list(cols)}\n  expected {list(expected)}"
        )
    if int(len(cols)) != int(EXPECTED_MODEL_COUNTS[block]):
        raise ValueError(
            f"{block}: expected {EXPECTED_MODEL_COUNTS[block]} model columns, "
            f"got {len(cols)}"
        )


def f3_schema(
    x_model: Sequence[str],
    r_model: Sequence[str],
    e_model: Sequence[str],
) -> list[str]:
    """The full fixed F3 column order (determinism)."""
    return [
        "contract_id", "day",
        *F3_LABEL_TARGET_COLUMNS,
        *F3_SPLIT_COLUMNS,
        *FEATURE_V2B_NAMES,
        "cluster",
        *g_block_flag_columns(),
        "g_na",
        *c_block_columns(),
        *m_block_columns(),
        *x_model,
        *r_model,
        *e_model,
    ]


# ---------------------------------------------------------------------------
# Alignment + assembly helpers
# ---------------------------------------------------------------------------


def _day_ns(series: Any) -> np.ndarray:
    """Normalized UTC-midnight epoch-ns int64 for a day column."""
    idx = pd.DatetimeIndex(pd.to_datetime(series, errors="coerce")).normalize()
    return idx.to_numpy(dtype="datetime64[ns]").astype("int64")


def check_label_alignment(frame: pd.DataFrame, labels: pd.DataFrame, what: str) -> None:
    """Verify a frame is 1:1 same-order with ``labels`` on (contract_id, day).

    Like ``dataset_v2._check_alignment`` but standalone (F3 must not import a
    private helper). Raises :class:`ValueError` naming the first bad row.
    """
    if len(frame) != len(labels):
        raise ValueError(
            f"{what}: row count {len(frame)} != labels {len(labels)}")
    if not {"contract_id", "day"}.issubset(frame.columns):
        raise ValueError(f"{what}: missing contract_id/day")
    same = (
        frame["contract_id"].astype(str).to_numpy()
        == labels["contract_id"].astype(str).to_numpy()
    ) & (_day_ns(frame["day"]) == _day_ns(labels["day"]))
    if not bool(same.all()):
        bad = int(np.flatnonzero(~same)[0])
        raise ValueError(
            f"{what}: misaligned at row {bad}: "
            f"({frame['contract_id'].iloc[bad]}, {frame['day'].iloc[bad]}) vs "
            f"labels ({labels['contract_id'].iloc[bad]}, {labels['day'].iloc[bad]})"
        )


def g_na_mask(features: pd.DataFrame, feature_columns: Sequence[str]) -> pd.Series:
    """Composite G missingness: True when *any* numeric G feature is NaN.

    ``cluster``/``*_na`` flags are excluded (they are categorical/missingness
    markers, not model inputs). NaN is only counted on float columns.
    """
    cols = [c for c in feature_columns if c in features.columns]
    if not cols:
        raise ValueError("g_na_mask: no G feature columns present")
    sub = features[cols]
    return pd.Series(sub.isna().any(axis=1), index=features.index, dtype=bool)


def attach_label_targets(assembled: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Add the label path columns missing from the assembled F2 frame (aligned).

    ``assembled`` already carries contract_id/day/decision_ts/side/y/r_multiple/
    barrier/is_timeout/is_gap_sl (through the F2 builder); the *remaining* target
    columns (entry/sl/tp/fill_price/t1_ts/k_sl/k_tp/h) are added 1:1 from the
    labels frame (alignment verified first).
    """
    check_label_alignment(assembled, labels, "labels")
    missing = [c for c in F3_TARGET_FROM_LABELS if c not in assembled.columns]
    absent = [c for c in missing if c not in labels.columns]
    if absent:
        raise ValueError(f"labels frame missing target columns {absent}")
    out = assembled.copy()
    for c in missing:
        out[c] = labels[c].to_numpy()
    return out


def attach_blocks(
    assembled: pd.DataFrame,
    blocks: Mapping[str, pd.DataFrame],
    labels: pd.DataFrame,
    *,
    x_model: Sequence[str],
    r_model: Sequence[str],
    e_model: Sequence[str],
) -> pd.DataFrame:
    """Build the final F3 frame from the assembled G frame + the block tables.

    ``assembled`` is the output of :func:`assemble_dataset` (align mode, *before*
    the liquidity gate) -- it already carries identity, segment/au/cls_w and the
    full G block. Each block is verified 1:1 same-order with the labels, then
    only its served columns are appended (C/M all, X/R/E model columns only).
    """
    out = attach_label_targets(assembled, labels)
    served: dict[str, list[str]] = {
        "C": c_block_columns(),
        "M": m_block_columns(),
        "X": list(x_model),
        "R": list(r_model),
        "E": list(e_model),
    }
    for block, cols in served.items():
        frame = blocks.get(block)
        if frame is None or not isinstance(frame, pd.DataFrame):
            raise ValueError(f"missing block table '{block}'")
        check_label_alignment(frame, labels, f"block {block}")
        absent = [c for c in cols if c not in frame.columns]
        if absent:
            raise ValueError(f"block {block} missing served columns {absent}")
        for c in cols:
            out[c] = frame[c].to_numpy()
    return out


def finalize_f3(
    out: pd.DataFrame,
    *,
    x_model: Sequence[str],
    r_model: Sequence[str],
    e_model: Sequence[str],
    drop_gate_column: bool = True,
) -> pd.DataFrame:
    """Reindex to the fixed F3 schema (fail on missing), drop the gate column."""
    schema = f3_schema(x_model, r_model, e_model)
    missing = [c for c in schema if c not in out.columns]
    if missing:
        raise ValueError(f"F3 frame missing schema columns {missing}")
    if drop_gate_column and GATE_COLUMNS_V2[0] in out.columns:
        out = out.drop(columns=[GATE_COLUMNS_V2[0]])
    return out[schema].reset_index(drop=True)


def block_ablation(
    out: pd.DataFrame,
    blocks_meta: Mapping[str, Mapping[str, Any]],
    *,
    x_model: Sequence[str],
    r_model: Sequence[str],
    e_model: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Per-block model-readiness summary for the manifest/report.

    ``out`` is the final F3 frame; ``blocks_meta`` carries per-block row coverage
    pulled from the source artifacts (e.g. ``carry_na``/``micro_na`` rates and the
    block parquet sha256) -- the F3 frame itself only serves model columns for
    X/R/E, so per-row coverage for those blocks is reported from their flags.
    """
    n = len(out)
    g_cols = [c for c in FEATURE_V2B_NAMES if c in out.columns]
    g_any = out[g_cols].isna().any(axis=1) if g_cols else pd.Series(False, index=out.index)
    g_all = out[g_cols].isna().all(axis=1) if g_cols else pd.Series(False, index=out.index)

    return {
        "G": {
            "n_columns": len(FEATURE_V2B_NAMES),
            "n_served_columns": len(g_cols),
            "rows_any_nan": int(g_any.sum()),
            "rows_all_nan": int(g_all.sum()),
            "coverage": float((~g_all).mean()) if n else 0.0,
            "source_sha256": blocks_meta.get("G", {}).get("sha256"),
        },
        "C": _block_row_summary(out, "C", "carry_na", blocks_meta),
        "M": _block_row_summary(out, "M", "micro_na", blocks_meta),
        "X": _model_block_summary(out, "X", list(x_model), blocks_meta),
        "R": _model_block_summary(out, "R", list(r_model), blocks_meta),
        "E": _model_block_summary(out, "E", list(e_model), blocks_meta),
    }


def _block_row_summary(
    out: pd.DataFrame,
    block: str,
    flag_col: str,
    blocks_meta: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    cols = {
        "C": c_block_columns(),
        "M": m_block_columns(),
    }[block]
    served = [c for c in cols if c in out.columns]
    n = len(out)
    meta = blocks_meta.get(block, {})
    out_meta = {
        "n_columns": len(cols),
        "n_served_columns": len(served),
        "source_sha256": meta.get("sha256"),
    }
    if flag_col in out.columns:
        f = out[flag_col].fillna(True).astype(bool).to_numpy()
        out_meta["rows_flagged"] = int(f.sum())
        out_meta["coverage"] = float((~f).mean()) if n else 0.0
    else:
        # fall back to all-finite over the served numeric columns
        num = [c for c in served if c != flag_col]
        fin = out[num].notna().all(axis=1)
        out_meta["coverage"] = float(fin.mean()) if n else 0.0
    return out_meta


def _model_block_summary(
    out: pd.DataFrame,
    block: str,
    cols: Sequence[str],
    blocks_meta: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """X/R/E coverage from the *served* model columns inside the F3 frame.

    The block's own missingness flags (``x_na``/``r_calendar_na``/``e_na``) are
    not served into F3, and their semantics differ per block (e.g. ``r_calendar_na``
    flags an empty macro calendar, orthogonal to the always-computed trading-day
    features). Coverage here is therefore always a *feature-level* measure: share
    of rows where every served model column is finite.
    """
    served = [c for c in cols if c in out.columns]
    n = len(out)
    any_nan = out[served].isna().any(axis=1) if served else pd.Series(
        np.ones(n, dtype=bool), index=out.index)
    return {
        "n_columns": len(cols),
        "n_served_columns": len(served),
        "rows_any_nan": int(any_nan.sum()),
        "coverage": float((~any_nan).mean()) if n else 0.0,
        "source_sha256": blocks_meta.get(block, {}).get("sha256"),
    }


def segment_counts(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Per-segment row/positive counts (like dataset_v2.segment_stats)."""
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


__all__ = [
    "F3_LABEL_TARGET_COLUMNS",
    "F3_SPLIT_COLUMNS",
    "F3_TARGET_FROM_LABELS",
    "EXPECTED_X_MODEL_COLUMNS",
    "EXPECTED_R_MODEL_COLUMNS",
    "EXPECTED_E_MODEL_COLUMNS",
    "EXPECTED_MODEL_COUNTS",
    "c_block_columns", "m_block_columns", "g_block_flag_columns",
    "model_columns_from_manifest", "assert_expected_model_columns",
    "f3_schema", "check_label_alignment", "g_na_mask",
    "attach_label_targets", "attach_blocks", "finalize_f3",
    "block_ablation", "segment_counts",
]
