"""Tests for the F4/v1 feature store assembly (PLAN-20261203-goal-recovery W2).

Synthetic fixtures only (offline, no network/GPU): schema composition (G/C +
X/R/E model columns + S/K/B/V, no M_*/label-meta/cluster/flags), day-axis split
mapping, discrete-time hazard computation, grid coverage/alignment guards
(F3 > 0.1% gap -> BLOCKED; S/K/B/V 0 left_only/right_only), end-to-end assembly
in (contract_id, day, side) order and per-block ablation metadata.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.f3_store import (
    EXPECTED_E_MODEL_COLUMNS,
    EXPECTED_R_MODEL_COLUMNS,
    EXPECTED_X_MODEL_COLUMNS,
)
from nn_robot.data.features_v2 import FEATURE_V2B_NAMES
from nn_robot.data.f4_store import (
    F4_BLOCK_ORDER,
    F4_CORE_COLUMNS,
    F4_FORBIDDEN_FRAGMENTS,
    assign_split,
    assert_exact_alignment,
    assert_grid_covered,
    assemble_f4,
    block_ablation_f4,
    block_feature_columns,
    c_block_columns,
    compute_hazard,
    f4_feature_columns,
    f4_schema,
    key_set,
    set_side,
)
from nn_robot.data.labels_v2 import day_axis_split


def _days(n: int = 8, start: str = "2025-01-02") -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.date_range(start, periods=n, freq="D")).normalize()


def _labels(n: int = 8) -> pd.DataFrame:
    d = _days(n)
    i = np.arange(n, dtype=np.int64)
    return pd.DataFrame({
        "contract_id": [f"C{i0 % 2}" for i0 in range(n)],
        "day": d,
        "t1_ts": pd.DatetimeIndex(d) + pd.Timedelta(days=3, hours=16, minutes=5),
        "side": np.where(i % 2 == 0, 1, -1).astype(np.int8),
        "y": (i % 3 == 0).astype(np.int8),
        "barrier": np.where(i % 3 == 0, "tp",
                            np.where(i % 3 == 1, "sl", "time")),
        "r_multiple": np.linspace(1.2, -0.6, n),
    })


def _sv_block(blk: str, n: int = 8, seed: int = 0) -> pd.DataFrame:
    lab = _labels(n)
    df = pd.DataFrame({"contract_id": lab["contract_id"], "day": lab["day"]})
    rng = np.random.default_rng(seed)
    for c in (f"{blk.lower()}_f1", f"{blk.lower()}_f2"):
        df[c] = rng.normal(0.0, 1.0, n)
    return df


def _f3_block(n: int = 8, seed: int = 0,
              x_cols=None, r_cols=None, e_cols=None) -> pd.DataFrame:
    lab = _labels(n)
    x_cols = list(x_cols if x_cols is not None else EXPECTED_X_MODEL_COLUMNS)
    r_cols = list(r_cols if r_cols is not None else EXPECTED_R_MODEL_COLUMNS)
    e_cols = list(e_cols if e_cols is not None else EXPECTED_E_MODEL_COLUMNS)
    df = pd.DataFrame({"contract_id": lab["contract_id"], "day": lab["day"]})
    rng = np.random.default_rng(seed)
    for c in [*FEATURE_V2B_NAMES, *c_block_columns(), *x_cols, *r_cols, *e_cols]:
        df[c] = rng.normal(0.0, 1.0, n)
    df["carry_na"] = np.zeros(n, dtype=bool)
    return df


def _split_for(n: int = 8) -> object:
    return day_axis_split(_days(n), train_fraction=0.70,
                          validation_fraction=0.15, test_fraction=0.15)


def _blocks(n: int = 8) -> dict:
    return {
        "F3": _f3_block(n),
        "S": _sv_block("S", n),
        "K": _sv_block("K", n),
        "B": _sv_block("B", n),
        "V": _sv_block("V", n),
    }


def _xre() -> tuple[list, list, list]:
    return (list(EXPECTED_X_MODEL_COLUMNS), list(EXPECTED_R_MODEL_COLUMNS),
            list(EXPECTED_E_MODEL_COLUMNS))


def _block_cols(blocks) -> dict[str, list[str]]:
    return {blk: block_feature_columns(blocks[blk]) for blk in F4_BLOCK_ORDER}


# ---------------------------------------------------------------------------
# schema composition
# ---------------------------------------------------------------------------


def test_f4_schema_composition_no_duplicates():
    x, r, e = _xre()
    cols = _block_cols(_blocks())
    schema = f4_schema(x, r, e, cols)
    assert len(schema) == len(set(schema)), "F4 schema must have no duplicates"
    assert schema[:8] == F4_CORE_COLUMNS
    # fixed block order: G -> C -> X -> R -> E -> S -> K -> B -> V
    p0 = len(F4_CORE_COLUMNS)
    assert schema[p0:p0 + len(FEATURE_V2B_NAMES)] == FEATURE_V2B_NAMES
    tail = schema[p0 + len(FEATURE_V2B_NAMES) + len(c_block_columns())
                  + len(x) + len(r) + len(e):]
    assert tail == [*cols["S"], *cols["K"], *cols["B"], *cols["V"]]


def test_f4_feature_columns_counts_and_exclusions():
    x, r, e = _xre()
    cols = _block_cols(_blocks())
    feats = f4_feature_columns(x, r, e, cols)
    assert len(FEATURE_V2B_NAMES) == 47
    assert len(c_block_columns()) == 7
    assert (len(x), len(r), len(e)) == (12, 7, 6)  # P3 gate pins
    assert len(cols["S"]) == len(cols["K"]) == len(cols["B"]) == len(cols["V"]) == 2
    assert len(feats) == 47 + 7 + 12 + 7 + 6 + 8
    assert not (set(F4_CORE_COLUMNS) & set(feats))
    # no M_*, no cluster / missingness flags / label metadata as features
    assert not any(c.startswith("m_") or c.startswith("micro") for c in feats)
    for frag in ("cluster", "g_na", "x_na", "x_macro_na", "e_na",
                 "r_calendar_na", "micro_na"):
        assert frag not in feats
    assert "carry_na" in feats  # C block's own flag is a C feature column
    for frag in F4_FORBIDDEN_FRAGMENTS:
        assert not any(frag in c for c in feats)


def test_block_feature_columns_identity_excluded():
    df = pd.DataFrame({"contract_id": ["a"], "day": [_days(1)[0]],
                       "f_x": [1.0], "f_y": [2.0]})
    assert block_feature_columns(df) == ["f_x", "f_y"]
    with pytest.raises(ValueError):
        block_feature_columns(pd.DataFrame({"contract_id": ["a"]}))


# ---------------------------------------------------------------------------
# labels plumbing
# ---------------------------------------------------------------------------


def test_set_side_mapping():
    lab = _labels(4)
    assert set(set_side(lab, 0)["side"].unique()) == {0}
    assert set(set_side(lab, 1)["side"].unique()) == {1}
    with pytest.raises(ValueError):
        set_side(lab, 2)


def test_assign_split_day_axis():
    n = 10
    split = _split_for(n)  # 10 days -> 8 train / 1 val / 1 test
    assert (split.n_train, split.n_val, split.n_test) == (8, 1, 1)
    d = _days(n)
    lab = _labels(n)
    lab["day"] = d
    out = assign_split(lab, split)
    assert list(out["split"]) == ["train"] * 8 + ["val"] + ["test"]
    # a day before the first calendar day maps by raw boundary comparison
    lab2 = lab.copy()
    lab2.loc[0, "day"] = pd.Timestamp("2024-01-02")
    assert list(assign_split(lab2, split)["split"].iloc[:1]) == ["train"]


def test_compute_hazard_semantics_and_clip():
    n = 8
    lab = _labels(n)
    # consecutive-day calendar => t1 = day+3d => ttb=3 => dur_bin=2
    haz = compute_hazard(lab, hazard_bins=8)
    np.testing.assert_array_equal(haz[:5], np.full(5, 2, dtype=np.int64))
    # same-day t1 => ttb clipped to 1 => dur_bin 0
    lab0 = lab.copy()
    lab0["t1_ts"] = pd.to_datetime(lab0["day"]) + pd.Timedelta(hours=16, minutes=5)
    assert int(compute_hazard(lab0, hazard_bins=8)[0]) == 0
    # far-future t1 => clipped to hazard_bins-1
    lab1 = lab.copy()
    lab1["t1_ts"] = pd.to_datetime(lab1["day"]) + pd.Timedelta(days=365)
    haz1 = compute_hazard(lab1, hazard_bins=8)
    assert int(haz1[0]) == 7
    with pytest.raises(ValueError):
        compute_hazard(lab.drop(columns=["t1_ts"]), hazard_bins=8)
    with pytest.raises(ValueError):
        compute_hazard(lab, hazard_bins=1)


# ---------------------------------------------------------------------------
# grid coverage / alignment
# ---------------------------------------------------------------------------


def test_key_set_and_assert_grid_covered_ok():
    lab = _labels(6)
    keys = key_set(lab)
    assert len(keys) == 6
    assert_grid_covered(keys, keys, "F3 store")  # full coverage -> no-op
    gr = set(zip(["c1"] * 1000, range(1000)))
    src_full = set(gr)
    assert_grid_covered(src_full, gr, "F3 store", tolerance=0.001)
    src_tol = set(gr) - {("c1", 999)}       # 0.1% missing == tolerance -> ok
    assert_grid_covered(src_tol, gr, "F3 store", tolerance=0.001)


def test_assert_grid_covered_tolerance_fails():
    gr = set(zip(["c1"] * 1000, range(1000)))
    src = set(gr) - {("c1", 999), ("c1", 998)}   # 0.2% missing > 0.1% -> BLOCKED
    with pytest.raises(ValueError, match="missing"):
        assert_grid_covered(src, gr, "F3 store", tolerance=0.001)


def test_assert_exact_alignment_left_and_right():
    gr = set(zip(["c1", "c2", "c3"], [0, 1, 2]))
    with pytest.raises(ValueError, match="left_only"):
        assert_exact_alignment(gr | {("c9", 9)}, gr, "block S")
    with pytest.raises(ValueError, match="right_only"):
        assert_exact_alignment({("c1", 0), ("c2", 1)}, gr, "block S")
    assert_exact_alignment(gr, gr, "block S")


# ---------------------------------------------------------------------------
# assembly
# ---------------------------------------------------------------------------


def test_assemble_f4_synthetic_end_to_end():
    n = 8
    long_df = _labels(n)
    short_df = _labels(n)
    blocks = _blocks(n)
    x, r, e = _xre()
    split = _split_for(n)
    out = assemble_f4(long_df, short_df, blocks, x_model=x, r_model=r,
                      e_model=e, split=split)
    schema = f4_schema(x, r, e, _block_cols(blocks))
    assert len(out) == 2 * n
    assert list(out.columns) == schema
    assert set(out["side"].unique()) == {0, 1}          # 0=long, 1=short
    assert set(out["split"].unique()) <= {"train", "val", "test"}
    assert out["hazard"].between(0, 7).all()
    # per (contract_id, day) the two sides are adjacent with side order 0,1
    pair = out.groupby(["contract_id", "day"])["side"].apply(list)
    assert all(v == [0, 1] for v in pair)
    # label targets join 1:1 by (contract_id, day, side)
    def _idx(df):
        return df.sort_values(["contract_id", "day"]).set_index(
            ["contract_id", "day"])
    lo = _idx(out[out["side"] == 0])
    so = _idx(out[out["side"] == 1])
    pd.testing.assert_series_equal(lo["y"], _idx(long_df)["y"])
    pd.testing.assert_series_equal(lo["r_multiple"], _idx(long_df)["r_multiple"])
    pd.testing.assert_series_equal(so["barrier"], _idx(short_df)["barrier"])


def test_assemble_f4_blocked_when_f3_uncovered():
    n = 8  # F3 missing 7/8 grid rows (87.5%) -> BLOCKED at 0.1% tolerance
    long_df = _labels(n)
    short_df = _labels(n)
    blocks = _blocks(n)
    # F3 missing the first grid key entirely
    blocks["F3"] = blocks["F3"].iloc[1:].reset_index(drop=True)
    x, r, e = _xre()
    with pytest.raises(ValueError, match="F3 store"):
        assemble_f4(long_df, short_df, blocks, x_model=x, r_model=r,
                    e_model=e, split=_split_for(n))
    # S/K/B/V misalignment (a row outside the grid) also blocks
    blocks2 = _blocks(n)
    blocks2["S"] = pd.concat([blocks2["S"], blocks2["S"].iloc[:1]],
                             ignore_index=True)
    with pytest.raises(ValueError, match="block S"):
        assemble_f4(long_df, short_df, blocks2, x_model=x, r_model=r,
                    e_model=e, split=_split_for(n))


def test_block_ablation_f4():
    n = 8
    long_df = _labels(n)
    short_df = _labels(n)
    blocks = _blocks(n)
    x, r, e = _xre()
    meta = {blk: {"sha256": f"sha-{blk}"} for blk in
            ["G", "C", "X", "R", "E", "S", "K", "B", "V"]}
    out = assemble_f4(long_df, short_df, blocks, x_model=x, r_model=r,
                      e_model=e, split=_split_for(n))
    ab = block_ablation_f4(out, meta, x_model=x, r_model=r, e_model=e)
    assert set(ab) == {"G", "C", "X", "R", "E", "S", "K", "B", "V"}
    assert ab["G"]["n_columns"] == 47 and ab["G"]["coverage"] == 1.0
    assert ab["X"]["n_columns"] == 12 and ab["R"]["n_columns"] == 7
    assert ab["E"]["n_columns"] == 6
    for blk in F4_BLOCK_ORDER:
        assert ab[blk]["n_columns"] == 2
        assert ab[blk]["source_sha256"] == f"sha-{blk}"
    # a row where EVERY X model column is NaN lowers X coverage (all-NaN rule)
    out2 = out.copy()
    out2.loc[0, list(x)] = np.nan
    ab2 = block_ablation_f4(out2, meta, x_model=x, r_model=r, e_model=e)
    assert ab2["X"]["rows_any_nan"] == 1
    assert ab2["X"]["rows_all_nan"] == 1
    assert ab2["X"]["coverage"] == 1.0 - 1.0 / len(out2)
