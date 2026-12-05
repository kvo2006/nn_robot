"""Tests for the D5 data adapter ``nn_robot.data.dataset_v5`` (T-20261204-03).

Schema-driven F4/F5 adapter: the frozen F4 store (8 core + 160 features) and
the F5 store (F4 + the 22-feature O_* option block) share the F4 core schema,
so the adapter decides the mode by the presence of ``o_*`` columns.  It reuses
the ``dataset_v4`` label re-join / side-bijection / weight helpers (RULES:
single code) and adds the **NaN-cast-to-mask** channel handling: any non-finite
feature value becomes NaN (the TCN preprocessor then substitutes the train
median, i.e. a missing channel is masked to zero -- the ``O_*``-NaN handling
for MMI/PT/PD and pre-listing days).

All fixtures are synthetic (fixed seeds) written under ``tmp_path``; no real
data, no GPU, no network (RULES: CI = fixtures only).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from nn_robot.data.dataset_v4 import (
    DEFAULT_CLUSTER_VALUE,
    F4_CORE_COLUMNS,
    F4_FEATURE_COUNT,
    LABEL_JOIN_COLUMNS,
    SIDE_F4_TO_LABEL,
    guard_no_label_leak,
    load_labels,
)
from nn_robot.data.dataset_v5 import (
    DEFAULT_CLUSTER_VALUE_F4,
    DEFAULT_CLUSTER_VALUE_F5,
    F5_FEATURE_COUNT,
    F5_O_FEATURE_COUNT,
    O_BLOCK_PREFIX,
    build_dataset5,
    cast_missing_channels,
    feature_columns,
    o_feature_columns,
    store_mode,
)

N_CONTRACTS = 3
N_DAYS = 40
O_DEFAULT_NAMES = [f"o_{f}" for f in (
    "atm_iv", "atm_iv_rank_252", "iv_rv_ratio", "iv_rv_ratio_z", "iv_mom_5",
    "iv_mom_21", "put_iv_25d", "call_iv_25d", "rr_25d", "smile_25d",
    "term_spread_12", "term_spread_13", "next_iv", "oi_total_log",
    "oi_total_z", "oi_put_call_ratio", "oi_atm_share", "vol_total_log",
    "vol_oi_ratio", "vol_put_call_ratio", "straddle_ratio", "iv_max_min")]


def _feature_names_160() -> list[str]:
    """160 F4-like feature names (G47/C7/X12/R7/E6/S14/K11/B28/V28 = 160)."""
    blocks = [("G", 47), ("C", 7), ("X", 12), ("R", 7), ("E", 6),
              ("S", 14), ("K", 11), ("B", 28), ("V", 28)]
    names: list[str] = []
    for prefix, n in blocks:
        names.extend(f"{prefix}_{i:02d}" for i in range(n))
    assert len(names) == F4_FEATURE_COUNT
    return names


def make_f4(n_contracts: int = N_CONTRACTS, n_days: int = N_DAYS,
            seed: int = 7, split=True) -> pd.DataFrame:
    """Deterministic synthetic F4-shaped frame (8 core + 160 features)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2020-01-02", periods=n_days)
    contracts = [f"C{chr(65 + i)}H0" for i in range(n_contracts)]
    rows = [(cid, d.to_datetime64(), side)
            for cid in contracts for d in days for side in (0, 1)]
    df = pd.DataFrame(rows, columns=["contract_id", "day", "side"])
    df["day"] = pd.to_datetime(df["day"]).dt.normalize()
    n = len(df)
    feats = _feature_names_160()
    block = pd.DataFrame({c: rng.normal(size=n).round(5) for c in feats})
    df = pd.concat([df, block], axis=1)
    if split:
        rows_per_day = n_contracts * 2
        rk = (np.arange(n) // rows_per_day).astype(float)
        df["split"] = np.select(
            [rk < np.floor(n_days * 0.70), rk < np.floor(n_days * 0.85)],
            ["train", "val"], default="test")
    else:
        df["split"] = "train"
    p = rng.uniform(size=n)
    df["y"] = (p < 0.37).astype(np.int64)
    df["r_multiple"] = np.where(
        df["y"] == 1, rng.uniform(0.5, 3.0, size=n),
        rng.uniform(-1.0, 0.0, size=n)).round(5)
    barrier = np.where(df["y"] == 1, "tp", "sl").astype("<U4")
    zero = np.flatnonzero(df["y"] == 0)
    barrier[zero[rng.uniform(size=len(zero)) < 0.3]] = "time"
    df["barrier"] = barrier
    df["hazard"] = rng.integers(0, 8, size=n).astype(np.int64)
    core = ["contract_id", "day", "side", "split", "y", "r_multiple",
            "barrier", "hazard"]
    return df[core + _feature_names_160()]


def make_f5(n_contracts: int = N_CONTRACTS, n_days: int = N_DAYS,
            seed: int = 7, mmi_contract: str = "CAH0") -> pd.DataFrame:
    """F4 + the 22 ``O_*`` columns; one contract is MMI-like (all O_* NaN),
    and one NaN tail gap (pre-listing) sits in the last features."""
    rng = np.random.default_rng(seed + 101)
    f4 = make_f4(n_contracts=n_contracts, n_days=n_days, seed=seed)
    n = len(f4)
    o = pd.DataFrame({c: rng.normal(size=n).round(5) for c in O_DEFAULT_NAMES})
    # MMI-like: one contract has NO options ever -> all O_* NaN
    o.loc[f4["contract_id"].astype(str) == mmi_contract, :] = np.nan
    # pre-listing: a NaN tail on one channel (absent data before listing)
    rows_per_day = len(f4) // N_DAYS
    rank = np.arange(len(f4)) // rows_per_day
    o.loc[rank < np.floor(N_DAYS * 0.30), "o_oi_total_log"] = np.nan
    return pd.concat([f4, o], axis=1)


def write_labels(df: pd.DataFrame, long_dir: Path, short_dir: Path,
                 seed: int = 11) -> None:
    """Per-contract label parquets (side +1 long / -1 short), t1_ts tz-aware."""
    rng = np.random.default_rng(seed)
    for cid, g in df.groupby("contract_id"):
        for f4_side in (0, 1):
            rows = g[g["side"] == f4_side].copy()
            if rows.empty:
                continue
            rows = rows.reset_index(drop=True)
            decision = (pd.to_datetime(rows["day"]).dt.tz_localize("UTC")
                        + pd.Timedelta(hours=16, minutes=5))
            entry = 100.0 + rng.uniform(0, 10, size=len(rows)).round(4)
            out = pd.DataFrame({
                "day": pd.to_datetime(rows["day"]).dt.normalize(),
                "decision_ts": decision,
                "contract_id": rows["contract_id"].astype(str),
                "side": int(SIDE_F4_TO_LABEL[f4_side]),
                "entry": entry,
                "sl": (entry * 0.99).round(4),
                "tp": (entry * 1.03).round(4),
                "y": rows["y"].astype(np.int64),
                "barrier": rows["barrier"].astype(str),
                "is_timeout": (rows["barrier"] == "time").astype(np.int64),
                "is_gap_sl": 0,
                "fill_price": entry,
                "r_multiple": rows["r_multiple"].astype(float),
                "atr_pct": 0.01,
                "t1_ts": (decision + pd.to_timedelta(
                    rng.integers(1, 8, size=len(rows)), unit="D")),
                "k_sl": 1.0, "k_tp": 1.65, "h": 30,
            })
            dir_ = long_dir if f4_side == 0 else short_dir
            dir_.mkdir(parents=True, exist_ok=True)
            out.to_parquet(dir_ / f"{cid}.parquet", index=False)


def _write_store(tmp_path: Path, frame: pd.DataFrame,
                 name: str = "store") -> tuple[Path, Path, Path]:
    store_path = tmp_path / f"{name}.parquet"
    frame.to_parquet(store_path, index=False)
    long_dir = tmp_path / f"labels_long_{name}"
    short_dir = tmp_path / f"labels_short_{name}"
    write_labels(frame, long_dir, short_dir)
    return store_path, long_dir, short_dir


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture()
def store_f4(tmp_path: Path):
    return _write_store(tmp_path, make_f4(), name="f4store")


@pytest.fixture()
def store_f5(tmp_path: Path):
    return _write_store(tmp_path, make_f5(), name="f5store")


# ---------------------------------------------------------------------------
# Mode / feature-list contract
# ---------------------------------------------------------------------------


def test_o_feature_columns_and_mode(store_f4, store_f5):
    _, _, _, = store_f4
    f4 = pd.read_parquet(store_f4[0])
    f5 = pd.read_parquet(store_f5[0])
    assert o_feature_columns(f4) == []
    assert store_mode(f4) == "F4"
    o_cols = o_feature_columns(f5)
    assert len(o_cols) == F5_O_FEATURE_COUNT == 22
    assert o_cols == O_DEFAULT_NAMES  # exact pinned order (options-o-block.md §4)
    assert store_mode(f5) == "F5"


def test_o_feature_count_guard():
    f4 = make_f4()
    bad = pd.concat([f4, pd.DataFrame({"o_a": 1.0, "o_b": 2.0},
                                      index=f4.index)], axis=1)
    with pytest.raises(ValueError, match="O_\\* feature count"):
        o_feature_columns(bad)


def test_f4_feature_columns_exact_160_no_meta(store_f4):
    f4 = pd.read_parquet(store_f4[0])
    feats = feature_columns(f4)
    assert len(feats) == F4_FEATURE_COUNT == 160
    assert set(feats) == set(f4.columns) - set(F4_CORE_COLUMNS)
    guard_no_label_leak(feats)


def test_f5_feature_columns_exact_182_include_full_o_block(store_f5):
    f5 = pd.read_parquet(store_f5[0])
    feats = feature_columns(f5)
    assert len(feats) == F5_FEATURE_COUNT == F4_FEATURE_COUNT + F5_O_FEATURE_COUNT
    assert len(set(feats)) == len(feats)
    assert set(O_DEFAULT_NAMES).issubset(set(feats))
    # no label/meta leakage (M4 / P5D1 CORRIGENDUM set)
    guard_no_label_leak(feats)
    assert not {"tp", "fill_price", "k_sl", "k_tp", "h", "t1_ts",
                "decision_ts"} & set(feats)


def test_feature_count_and_core_guards(store_f5):
    f5 = pd.read_parquet(store_f5[0])
    with pytest.raises(ValueError, match="missing core columns"):
        feature_columns(f5.drop(columns=["hazard"]))
    # duplicate feature names detected in-memory (parquet round-trip mangles dups);
    # keep the count == 182 by dropping one G-feature, then the unique check fires
    dup = pd.concat([f5.drop(columns=["K_00"]), f5[["G_00"]]], axis=1)
    assert dup.columns.duplicated().any()
    assert (len(dup.columns) - 8) == F5_FEATURE_COUNT
    with pytest.raises(ValueError, match="unique"):
        feature_columns(dup)
    # a single bogus feature in F4 mode -> wrong count
    bad = make_f4().drop(columns=["B_00"])
    with pytest.raises(ValueError, match="feature count"):
        feature_columns(bad)


# ---------------------------------------------------------------------------
# build_dataset5: F4 mode (fallback) behaves exactly like dataset_v4
# ---------------------------------------------------------------------------


def test_build_f4_bijection_splits_weights(store_f4):
    store_path, long_dir, short_dir = store_f4
    df, info = build_dataset5(store_path, long_dir, short_dir)
    b = info["bijection"]
    assert b["unmatched_f4"] == 0 and b["unmatched_labels"] == 0
    assert b["multi_match"] == 0 and b["target_mismatches"] == 0
    assert info["store_mode"] == "F4"
    assert info["o_feature_count"] == 0
    assert info["n_features"] == 160
    assert info["n_sides"] == 2
    assert set(df["cluster"].astype(str).unique()) == {DEFAULT_CLUSTER_VALUE_F4}
    tr = df["segment"].astype(str) == "train"
    assert int((df["au"] > 0).sum()) == int(tr.sum())
    assert int(df[list(LABEL_JOIN_COLUMNS)].isna().any(axis=1).sum()) == 0
    assert int(df["t1_day"].isna().sum()) == 0
    assert bool((df["t1_day"] >= df["day"]).all())


def test_build_f5_zero_drop_and_nan_mask_channel(store_f5):
    store_path, long_dir, short_dir = store_f5
    f5 = pd.read_parquet(store_path)
    n_before = len(f5)
    df, info = build_dataset5(store_path, long_dir, short_dir)
    assert len(df) == n_before                  # 0 drop (contract)
    assert info["n_rows"] == n_before
    assert info["store_mode"] == "F5"
    assert info["o_feature_count"] == 22
    assert info["n_features"] == F5_FEATURE_COUNT
    assert set(df["cluster"].astype(str).unique()) == {DEFAULT_CLUSTER_VALUE_F5}
    # MMI-like contract: all O_* stay NaN (masked to zero in the sequence layer)
    mmi_rows = df["contract_id"].astype(str) == "CAH0"
    assert int(mmi_rows.sum()) > 0
    assert int(df.loc[mmi_rows, "o_atm_iv"].isna().sum()) == int(mmi_rows.sum())
    # no channel is ever dropped from the dataset
    assert set(O_DEFAULT_NAMES).issubset(df.columns)
    # missingness is reported per feature
    assert info["missing_by_feature"]["o_atm_iv"] == int(mmi_rows.sum())
    assert info["missing_by_feature"]["o_oi_total_log"] > 0


def test_build_requires_existing_store(tmp_path):
    store_path = tmp_path / "nope.parquet"
    with pytest.raises(FileNotFoundError, match="store not found"):
        build_dataset5(store_path, tmp_path, tmp_path)


def test_build_f4_deterministic_read_only(store_f4):
    store_path, long_dir, short_dir = store_f4
    sha_before = _sha(store_path)
    df1, info1 = build_dataset5(store_path, long_dir, short_dir)
    df2, info2 = build_dataset5(store_path, long_dir, short_dir)
    pdt.assert_frame_equal(df1, df2, check_exact=True)
    assert info1["split"] == info2["split"]
    assert info1["features"] == info2["features"]
    assert info1["feature_columns_sha256"] == info2["feature_columns_sha256"]
    assert _sha(store_path) == sha_before


def test_build_f5_deterministic_on_nan_channels(store_f5):
    store_path, long_dir, short_dir = store_f5
    df1, info1 = build_dataset5(store_path, long_dir, short_dir)
    df2, info2 = build_dataset5(store_path, long_dir, short_dir)
    pdt.assert_frame_equal(df1, df2, check_exact=True)
    assert info1["missing_by_feature"] == info2["missing_by_feature"]


# ---------------------------------------------------------------------------
# cast_missing_channels (NaN-cast to mask)
# ---------------------------------------------------------------------------


def test_cast_missing_channels_masks_nonfinite():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({
        "a": rng.normal(size=10).round(4),
        "b": np.r_[1.0, np.inf, -np.inf, np.nan, 5.0, np.nan, 7.0, 8.0, 9.0, 10.0],
        "c": ["x"] * 10,   # non-numeric -> coerced NaN (must not raise)
    })
    out, missing = cast_missing_channels(df, ["a", "b", "c"])
    assert int(np.isnan(out["a"]).sum()) == 0
    assert int(np.isnan(out["b"]).sum()) == 4   # inf/-inf/nan/nan
    assert int(np.isnan(out["c"]).sum()) == 10
    assert missing["b"] == 4
    assert missing["c"] == 10
    # finite values are preserved exactly
    np.testing.assert_allclose(out.loc[4, "b"], 5.0)


def test_cast_missing_channels_no_mutation(store_f5):
    f5 = pd.read_parquet(store_f5[0])
    before = f5[["o_atm_iv", "G_00"]].copy()
    cast_missing_channels(f5, O_DEFAULT_NAMES)
    pdt.assert_frame_equal(f5[["o_atm_iv", "G_00"]], before)


def test_bijection_rejects_dropped_label(store_f5, tmp_path):
    store_path, long_dir, short_dir = store_f5
    victim = sorted(long_dir.glob("*.parquet"))[0]
    lab = pd.read_parquet(victim).iloc[:-1]
    lab.to_parquet(victim, index=False)
    with pytest.raises(ValueError, match="no label row"):
        build_dataset5(store_path, long_dir, short_dir)
