"""Tests for the F3/v1 feature store assembly (PLAN-20261202 section 7 P4).

Synthetic fixtures only (offline): column composition, model-column pinning,
1:1 label alignment checks, composite ``g_na``, block merging (X/R/E -- model
columns only; C/M -- all columns), schema finalization and ablation metadata.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.features_v2 import (
    FEATURE_V2B_NAMES,
    FLAG_COLUMNS_V2B,
    G4_COLUMNS,
    GATE_COLUMNS_V2,
)
from nn_robot.data.features_v3 import C_V3_SCHEMA, M_V3_SCHEMA
from nn_robot.data.f3_store import (
    EXPECTED_E_MODEL_COLUMNS,
    EXPECTED_R_MODEL_COLUMNS,
    EXPECTED_X_MODEL_COLUMNS,
    F3_LABEL_TARGET_COLUMNS,
    F3_SPLIT_COLUMNS,
    F3_TARGET_FROM_LABELS,
    assert_expected_model_columns,
    attach_blocks,
    attach_label_targets,
    block_ablation,
    c_block_columns,
    check_label_alignment,
    finalize_f3,
    f3_schema,
    g_na_mask,
    m_block_columns,
    model_columns_from_manifest,
)

_DAYS = pd.DatetimeIndex(
    ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-08"]
).normalize()


def _labels(n: int = 5) -> pd.DataFrame:
    """Synthetic label frame mimicking the frozen V2 label schema (subset)."""
    side = np.where(np.arange(n) % 2 == 0, 1, -1).astype(np.int8)
    y = np.array([1, 0, 1, 0, 0], dtype=np.int8)[:n]
    return pd.DataFrame({
        "contract_id": [f"C{i % 2}" for i in range(n)],
        "day": _DAYS[:n],
        "decision_ts": pd.to_datetime(_DAYS[:n]) + pd.Timedelta(hours=16, minutes=5),
        "t1_ts": pd.to_datetime(_DAYS[:n]) + pd.Timedelta(days=3, hours=16, minutes=5),
        "side": side,
        "entry": np.linspace(100.0, 108.0, n),
        "sl": np.linspace(101.0, 109.0, n),
        "tp": np.linspace(99.0, 107.0, n),
        "fill_price": np.linspace(100.1, 108.1, n),
        "y": y,
        "barrier": ["tp", "sl", "timeout", "tp", "sl"][:n],
        "is_timeout": y == 0,
        "is_gap_sl": np.zeros(n, dtype=bool),
        "r_multiple": np.linspace(1.0, -0.5, n),
        "atr_pct": np.full(n, 0.02),
        "k_sl": np.full(n, 1.5),
        "k_tp": np.full(n, 3.0),
        "h": np.full(n, 7, dtype=np.int64),
    })


def _assembled(n: int = 5, seed: int = 0) -> pd.DataFrame:
    """Synthetic assemble_dataset-style frame (identity + F2 features + flags)."""
    rng = np.random.default_rng(seed)
    lab = _labels(n)
    df = pd.DataFrame({
        "contract_id": lab["contract_id"].to_numpy(),
        "day": lab["day"].to_numpy(),
        "decision_ts": lab["decision_ts"].to_numpy(),
        "side": lab["side"].to_numpy(),
        "y": lab["y"].to_numpy(),
        "r_multiple": lab["r_multiple"].to_numpy(),
        "barrier": lab["barrier"].to_numpy(),
        "is_timeout": lab["is_timeout"].to_numpy(),
        "is_gap_sl": lab["is_gap_sl"].to_numpy(),
        "segment": ["train", "train", "val", "test", "excluded"][:n],
        "au": rng.uniform(0.0, 1.0, n),
        "cls_w": np.where(np.arange(n) % 3 == 0, 1.4, 0.9),
        GATE_COLUMNS_V2[0]: np.array([40, 40, 10, 40, 40]),
    })
    for col in FEATURE_V2B_NAMES:
        if col in G4_COLUMNS and n >= 3:
            # simulate a G4 gap on row 2
            vals = rng.normal(0.0, 1.0, n)
            vals[2] = np.nan
            df[col] = vals
        else:
            df[col] = rng.normal(0.0, 1.0, n)
    df["cluster"] = ["cluster0", "cluster0", "cluster1", "cluster1", "cluster0"][:n]
    for col in FLAG_COLUMNS_V2B:
        df[col] = np.zeros(n, dtype=bool)
    return df


def _block(block: str, n: int = 5, seed: int = 1) -> pd.DataFrame:
    lab = _labels(n)
    if block == "C":
        df = pd.DataFrame({"contract_id": lab["contract_id"], "day": lab["day"]})
        for col in c_block_columns():
            df[col] = [False] * n if col == "carry_na" else np.linspace(1.0, 2.0, n)
        return df
    if block == "M":
        df = pd.DataFrame({"contract_id": lab["contract_id"], "day": lab["day"]})
        for col in m_block_columns():
            df[col] = [False] * n if col == "micro_na" else np.linspace(0.5, 1.5, n)
        return df
    cols = {"X": EXPECTED_X_MODEL_COLUMNS, "R": EXPECTED_R_MODEL_COLUMNS,
            "E": EXPECTED_E_MODEL_COLUMNS}[block]
    df = pd.DataFrame({"contract_id": lab["contract_id"], "day": lab["day"]})
    for col in cols:
        df[col] = np.linspace(-1.0, 1.0, n)
    return df


def _model_cols(block: str) -> list[str]:
    return {"X": list(EXPECTED_X_MODEL_COLUMNS),
            "R": list(EXPECTED_R_MODEL_COLUMNS),
            "E": list(EXPECTED_E_MODEL_COLUMNS)}[block]


# ---------------------------------------------------------------------------
# schema composition
# ---------------------------------------------------------------------------


def test_f3_schema_composition_no_duplicates():
    schema = f3_schema(_model_cols("X"), _model_cols("R"), _model_cols("E"))
    assert len(schema) == len(set(schema)), "F3 schema must have no duplicate columns"
    assert schema[:2] == ["contract_id", "day"]
    # target block present (atr_pct intentionally absent -> comes from G)
    for c in F3_LABEL_TARGET_COLUMNS:
        assert c in schema
    assert "atr_pct" in schema  # served by the G block
    for c in F3_SPLIT_COLUMNS:
        assert c in schema
    for c in FEATURE_V2B_NAMES:
        assert c in schema
    assert "cluster" in schema
    for c in FLAG_COLUMNS_V2B:
        assert c in schema
    assert schema.count("g_na") == 1
    for c in c_block_columns():
        assert c in schema
    for c in m_block_columns():
        assert c in schema
    for c in (*_model_cols("X"), *_model_cols("R"), *_model_cols("E")):
        assert c in schema
    # X/R/E count pinned by the P3 gate
    assert len(_model_cols("X")) == 12
    assert len(_model_cols("R")) == 7
    assert len(_model_cols("E")) == 6


def test_block_column_groups():
    assert "carry_na" in c_block_columns() and "contract_id" not in c_block_columns()
    assert "micro_na" in m_block_columns() and "day" not in m_block_columns()
    assert len(c_block_columns()) == len(C_V3_SCHEMA) - 2
    assert len(m_block_columns()) == len(M_V3_SCHEMA) - 2


def test_expected_model_lists_match_gate_counts():
    assert list(EXPECTED_X_MODEL_COLUMNS) == sorted(
        EXPECTED_X_MODEL_COLUMNS, key=EXPECTED_X_MODEL_COLUMNS.index)
    assert len(EXPECTED_X_MODEL_COLUMNS) == 12
    assert len(EXPECTED_R_MODEL_COLUMNS) == 7
    assert len(EXPECTED_E_MODEL_COLUMNS) == 6
    assert len(set(EXPECTED_X_MODEL_COLUMNS)) == 12


def test_model_columns_from_manifest():
    man = {"acceptance": {"model_columns": EXPECTED_X_MODEL_COLUMNS[:3]}}
    assert model_columns_from_manifest(man, "X") == EXPECTED_X_MODEL_COLUMNS[:3]
    with pytest.raises(ValueError):
        model_columns_from_manifest({"acceptance": {}}, "X")
    with pytest.raises(ValueError):
        model_columns_from_manifest({}, "X")
    with pytest.raises(ValueError):
        model_columns_from_manifest({"acceptance": {"model_columns": []}}, "X")


def test_assert_expected_model_columns():
    assert_expected_model_columns("X", EXPECTED_X_MODEL_COLUMNS)
    assert_expected_model_columns("R", EXPECTED_R_MODEL_COLUMNS)
    assert_expected_model_columns("E", EXPECTED_E_MODEL_COLUMNS)
    with pytest.raises(ValueError):
        assert_expected_model_columns("X", EXPECTED_X_MODEL_COLUMNS[:-1])
    with pytest.raises(ValueError):
        assert_expected_model_columns(
            "X", EXPECTED_X_MODEL_COLUMNS[:11] + ["x_extra"])


# ---------------------------------------------------------------------------
# alignment
# ---------------------------------------------------------------------------


def test_check_label_alignment_ok_and_mismatch():
    lab = _labels(5)
    ok = pd.DataFrame({"contract_id": lab["contract_id"], "day": lab["day"]})
    check_label_alignment(ok, lab, "ok")
    bad = ok.copy()
    bad["day"] = pd.DatetimeIndex(bad["day"]).shift(1, freq="D")
    with pytest.raises(ValueError):
        check_label_alignment(bad, lab, "bad")
    short = ok.iloc[:-1]
    with pytest.raises(ValueError):
        check_label_alignment(short, lab, "short")


def test_attach_label_targets_alignment():
    lab = _labels(5)
    ass = _assembled(5)
    out = attach_label_targets(ass, lab)
    for c in F3_TARGET_FROM_LABELS:
        assert c in out.columns
        np.testing.assert_array_equal(out[c].to_numpy(), lab[c].to_numpy())
    # misaligned labels raise
    bad = lab.copy()
    bad["day"] = bad["day"] + pd.Timedelta(days=1)
    with pytest.raises(ValueError):
        attach_label_targets(ass, bad)


# ---------------------------------------------------------------------------
# g_na
# ---------------------------------------------------------------------------


def test_g_na_semantics():
    n = 5
    ass = _assembled(n)
    # force row 3 to have a NaN in a daily feature but keep G4 flags untouched
    ass.loc[3, "ret_1"] = np.nan
    mask = g_na_mask(ass, FEATURE_V2B_NAMES)
    assert mask.dtype == bool
    # row 2 has a NaN G4 column (see _assembled) -> any-NaN -> True
    assert bool(mask.iloc[2])
    assert bool(mask.iloc[3])
    # row 0/1/4 have no NaN
    assert not bool(mask.iloc[0])
    assert not bool(mask.iloc[1])
    assert not bool(mask.iloc[4])
    # cluster / flags are not considered features
    with pytest.raises(ValueError):
        g_na_mask(ass, ["no_such_column"])
    subset = g_na_mask(ass, [c for c in FEATURE_V2B_NAMES if c in G4_COLUMNS])
    assert bool(subset.iloc[2]) and not bool(subset.iloc[0])


# ---------------------------------------------------------------------------
# attach_blocks + finalize
# ---------------------------------------------------------------------------


def test_attach_blocks_and_finalize():
    n = 5
    lab = _labels(n)
    ass = _assembled(n)
    blocks = {"C": _block("C", n), "M": _block("M", n),
              "X": _block("X", n), "R": _block("R", n), "E": _block("E", n)}
    out = attach_blocks(ass, blocks, lab,
                        x_model=_model_cols("X"),
                        r_model=_model_cols("R"),
                        e_model=_model_cols("E"))
    out["g_na"] = g_na_mask(out, FEATURE_V2B_NAMES)
    frame = finalize_f3(out, x_model=_model_cols("X"),
                        r_model=_model_cols("R"), e_model=_model_cols("E"))
    assert len(frame) == n
    assert list(frame.columns) == f3_schema(
        _model_cols("X"), _model_cols("R"), _model_cols("E"))
    assert GATE_COLUMNS_V2[0] not in frame.columns
    # X/R/E: model columns only (no x_na/x_macro_na/r_calendar_na/e_na)
    assert "x_na" not in frame.columns
    assert "e_na" not in frame.columns
    # C/M: all columns incl. flags
    assert "carry_na" in frame.columns
    assert "micro_na" in frame.columns
    # extra block rows -> attach raises on missing (block shorter than labels)
    blocks_bad = dict(blocks)
    blocks_bad["C"] = blocks["C"].iloc[:-1]
    with pytest.raises(ValueError):
        attach_blocks(ass, blocks_bad, lab, x_model=_model_cols("X"),
                      r_model=_model_cols("R"), e_model=_model_cols("E"))
    # missing block table raises
    with pytest.raises(ValueError):
        attach_blocks(ass, {"C": blocks["C"]}, lab, x_model=_model_cols("X"),
                      r_model=_model_cols("R"), e_model=_model_cols("E"))
    # finalize raises when a schema column is absent (e.g. block dropped)
    stripped = frame.drop(columns=["mkt_ret_21"])
    with pytest.raises(ValueError):
        finalize_f3(stripped, x_model=_model_cols("X"),
                    r_model=_model_cols("R"), e_model=_model_cols("E"))


def test_attach_blocks_only_model_columns_for_x_re():
    n = 5
    lab = _labels(n)
    ass = _assembled(n)
    # give X block an extra non-model raw column + flag (as in the real artifact)
    xb = _block("X", n)
    xb["dispersion16"] = np.arange(n)  # raw (time-trend) -> must NOT be served
    xb["x_na"] = np.zeros(n, dtype=bool)
    rb = _block("R", n)
    rb["r_cbr_meeting_days_to"] = np.arange(n)
    blocks = {"C": _block("C", n), "M": _block("M", n),
              "X": xb, "R": rb, "E": _block("E", n)}
    out = attach_blocks(ass, blocks, lab,
                        x_model=_model_cols("X"),
                        r_model=_model_cols("R"),
                        e_model=_model_cols("E"))
    for c in ("dispersion16", "x_na", "r_cbr_meeting_days_to"):
        assert c not in out.columns
    for c in _model_cols("X"):
        assert c in out.columns


def test_block_ablation_metadata():
    n = 5
    lab = _labels(n)
    ass = _assembled(n)
    blocks = {"C": _block("C", n), "M": _block("M", n),
              "X": _block("X", n), "R": _block("R", n), "E": _block("E", n)}
    out = attach_blocks(ass, blocks, lab,
                        x_model=_model_cols("X"),
                        r_model=_model_cols("R"),
                        e_model=_model_cols("E"))
    out["g_na"] = g_na_mask(out, FEATURE_V2B_NAMES)
    frame = finalize_f3(out, x_model=_model_cols("X"),
                        r_model=_model_cols("R"), e_model=_model_cols("E"))
    meta = {
        "G": {"sha256": "g0"},
        "C": {"sha256": "c0"},
        "M": {"sha256": "m0"},
        "X": {"sha256": "x0"},
        "R": {"sha256": "r0"},
        "E": {"sha256": "e0"},
    }
    ab = block_ablation(frame, meta, x_model=_model_cols("X"),
                        r_model=_model_cols("R"), e_model=_model_cols("E"))
    assert set(ab) == {"G", "C", "M", "X", "R", "E"}
    assert ab["X"]["n_columns"] == 12 and ab["X"]["coverage"] == 1.0
    assert ab["R"]["n_columns"] == 7 and ab["E"]["n_columns"] == 6
    assert ab["C"]["source_sha256"] == "c0"
    assert ab["M"]["source_sha256"] == "m0"
    assert ab["G"]["rows_all_nan"] <= ab["G"]["rows_any_nan"]
    # feature-level coverage: a NaN in one served model column lowers it
    frame2 = frame.copy()
    frame2.loc[0, "mkt_ret_21"] = np.nan
    ab2 = block_ablation(frame2, meta, x_model=_model_cols("X"),
                         r_model=_model_cols("R"), e_model=_model_cols("E"))
    assert ab2["X"]["rows_any_nan"] == 1
    assert ab2["X"]["coverage"] == 1.0 - 1.0 / len(frame2)
