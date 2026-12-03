"""Tests for the W2 TCN data adapter ``nn_robot.data.dataset_v4`` (T-12).

The adapter turns the frozen F4 store (8 core columns + 160 features, ``side``
0 = long / 1 = short, no labels join / cluster / weights) + the frozen ADR-0020
long/short label parquets into the exact frame the TCN pipeline needs:
``segment`` (renamed from ``split``), ``t1_ts``/``entry``/``sl``/``decision_ts``
rejoined on the asserted side bijection, ``t1_day`` for purge/embargo, a
constant non-null ``cluster``, and ``au``/``cls_w`` on train only.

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
    F4_FEATURE_COUNT,
    LABEL_JOIN_COLUMNS,
    SIDE_F4_TO_LABEL,
    add_sample_weights,
    assert_side_bijection,
    build_dataset4,
    f4_feature_columns,
    guard_no_label_leak,
    load_labels,
)
from nn_robot.data.weights import average_uniqueness, class_weights
from nn_robot.models.gbdt_v2 import (
    WfCvV2Config,
    sample_weight_v2,
    wf_cv_folds_v2,
)

N_CONTRACTS = 3
N_DAYS = 40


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
    # build the 160-column block at once (avoids fragmented-frame warnings)
    block = pd.DataFrame({c: rng.normal(size=n).round(5) for c in feats})
    df = pd.concat([df, block], axis=1)
    if split:
        # rows are (contract, day, side)-ordered -> day rank = row // rows/day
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


def _write_f4(tmp_path: Path, **kw) -> tuple[Path, Path, Path, pd.DataFrame]:
    f4 = make_f4(**kw)
    f4_path = tmp_path / "f4.parquet"
    f4.to_parquet(f4_path, index=False)
    long_dir = tmp_path / "labels_long"
    short_dir = tmp_path / "labels_short"
    write_labels(f4, long_dir, short_dir)
    return f4_path, long_dir, short_dir, f4


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def store(tmp_path: Path):
    return _write_f4(tmp_path)


@pytest.fixture()
def dataset(tmp_path: Path):
    f4_path, long_dir, short_dir, f4 = _write_f4(tmp_path)
    df, info = build_dataset4(f4_path, long_dir, short_dir)
    return df, info, f4


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_feature_columns_exact_160_and_no_meta(store):
    f4_path, _, _, f4 = store
    feats = f4_feature_columns(f4)
    assert len(feats) == F4_FEATURE_COUNT == 160
    assert len(set(feats)) == len(feats)
    # the feature list equals the F4 columns minus the 8 frozen core columns
    assert set(feats) == set(f4.columns) - {
        "contract_id", "day", "side", "split", "y", "r_multiple", "barrier",
        "hazard"}
    guard_no_label_leak(feats)  # no label/meta leakage (M4)


def test_feature_count_and_core_guards():
    bad_core = pd.DataFrame({c: [1] for c in
                             ["contract_id", "day", "side", "split", "y",
                              "r_multiple", "barrier", "hazard"]})
    bad_core["G_00"] = 0.5
    with pytest.raises(ValueError, match="feature count"):
        f4_feature_columns(bad_core)  # 1 feature != 160
    with pytest.raises(ValueError, match="missing core columns"):
        f4_feature_columns(bad_core.drop(columns=["split"]))  # split absent
    with pytest.raises(ValueError, match="M4"):
        guard_no_label_leak(["entry", "t1_ts", "decision_ts", "G_00"])
    # allowed: pure feature names do not raise
    guard_no_label_leak(_feature_names_160())


def test_side_bijection_ok_and_splits(dataset):
    df, info, _ = dataset
    b = info["bijection"]
    assert b["unmatched_f4"] == 0
    assert b["unmatched_labels"] == 0
    assert b["multi_match"] == 0
    assert b["target_mismatches"] == 0
    assert info["n_rows"] == len(df)
    assert info["n_features"] == 160
    assert info["n_sides"] == 2
    n_train = int((df["segment"] == "train").sum())
    n_val = int((df["segment"] == "val").sum())
    n_test = int((df["segment"] == "test").sum())
    assert (n_train, n_val, n_test) == (info["split"]["train"],
                                        info["split"]["val"],
                                        info["split"]["test"])
    assert n_train + n_val + n_test == info["n_rows"]
    # both label sides present with the correct F4 encoding
    assert sorted(df["side"].astype(int).unique().tolist()) == [0, 1]


def test_bijection_rejects_dropped_label_row(store, tmp_path):
    f4_path, long_dir, short_dir, f4 = store
    # remove one row from one long label parquet -> label side now has an
    # unmatched row that must be caught by the right-only join
    victim = sorted(long_dir.glob("*.parquet"))[0]
    lab = pd.read_parquet(victim)
    lab = lab.iloc[:-1]
    lab.to_parquet(victim, index=False)
    with pytest.raises(ValueError, match="no label row"):
        build_dataset4(f4_path, long_dir, short_dir)


def test_bijection_rejects_target_mismatch(store):
    f4_path, long_dir, short_dir, f4 = store
    victim = sorted(long_dir.glob("*.parquet"))[0]
    lab = pd.read_parquet(victim)
    lab.loc[lab.index[0], "y"] = 1 - lab.loc[lab.index[0], "y"]
    lab.to_parquet(victim, index=False)
    with pytest.raises(ValueError, match="target mismatch"):
        build_dataset4(f4_path, long_dir, short_dir)


def test_segment_rename_and_labels_rejoin(dataset):
    df, info, _ = dataset
    assert "segment" in df.columns
    assert "split" not in df.columns
    assert info["step1"] == "renamed split->segment"
    for c in LABEL_JOIN_COLUMNS:
        assert c in df.columns
        assert int(df[c].isna().sum()) == 0
    # t1_day derived from t1_ts: present, non-null, never before the decision day
    assert "t1_day" in df.columns
    assert int(df["t1_day"].isna().sum()) == 0
    assert bool((df["t1_day"] >= df["day"]).all())


def test_constant_nonnull_cluster(dataset):
    df, info, _ = dataset
    assert set(df["cluster"].astype(str).unique()) == {DEFAULT_CLUSTER_VALUE}
    assert int(df["cluster"].isna().sum()) == 0


def test_sample_weights_train_only_and_finite(dataset):
    df, info, _ = dataset
    tr = np.asarray(df["segment"].astype(str) == "train", dtype=bool)
    assert int((df["au"] > 0).sum()) == int(tr.sum())
    assert int((df["cls_w"] > 0).sum()) == int(tr.sum())
    assert float((df.loc[~tr, "au"] ** 2).sum() + (df.loc[~tr, "cls_w"] ** 2).sum()) == 0.0
    w = sample_weight_v2(df, tr)
    assert bool(np.isfinite(w[tr]).all())
    assert float(w[~tr].sum()) == 0.0
    # weights equal average_uniqueness * class_weights recomputed on train
    sub = df.loc[tr]
    src = sub[["decision_ts", "t1_ts"]].rename(
        columns={"decision_ts": "t0", "t1_ts": "t1"})
    exp_au = average_uniqueness(src)
    exp_cw = class_weights(sub["y"].to_numpy(dtype=np.int64))
    np.testing.assert_allclose(df.loc[tr, "au"].to_numpy(), exp_au, rtol=1e-9)
    np.testing.assert_allclose(df.loc[tr, "cls_w"].to_numpy(), exp_cw, rtol=1e-9)


def test_never_drops_basis_nan_tail(store, tmp_path):
    f4_path, long_dir, short_dir, f4 = store
    n_before = len(f4)
    # b-eur style: all-NaN on the val/test tail; must never drop rows
    rows_per_day = len(f4) // N_DAYS
    rank = np.arange(len(f4)) // rows_per_day
    tail = rank >= np.floor(N_DAYS * 0.70)
    f4.loc[tail, "B_00"] = np.nan
    f4.to_parquet(f4_path, index=False)
    df, info = build_dataset4(f4_path, long_dir, short_dir)
    assert len(df) == n_before
    assert info["n_rows"] == n_before
    assert int(df["B_00"].isna().sum()) == int(tail.sum())
    # the NaN tail maps exactly to the non-train rows (val/test) by design
    tr = df["segment"].astype(str) == "train"
    assert int(df.loc[~tr, "B_00"].isna().sum()) == int((~tr).sum())
    assert int(df.loc[tr, "B_00"].isna().sum()) == 0


def test_deterministic_and_read_only(store):
    f4_path, long_dir, short_dir, f4 = store
    sha_before = _sha(f4_path)
    df1, info1 = build_dataset4(f4_path, long_dir, short_dir)
    df2, info2 = build_dataset4(f4_path, long_dir, short_dir)
    pdt.assert_frame_equal(df1, df2, check_exact=True)
    assert info1["split"] == info2["split"]
    assert info1["bijection"] == info2["bijection"]
    assert info1["features"] == info2["features"]
    # read-only: the F4 source parquet bytes are untouched
    assert _sha(f4_path) == sha_before


def test_wfcv_day_boundaries_on_adapter_frame(dataset):
    df, info, _ = dataset
    cfg = WfCvV2Config(folds=3, purge_trading_days=2, embargo_trading_days=1,
                       min_train_fraction=0.05, require_used_folds=0)
    folds = wf_cv_folds_v2(df, cfg)
    assert len(folds) == 3
    used = [finfo for _, _, finfo in folds if finfo["used"]]
    assert used
    for trm, evm, finfo in folds:
        if not finfo["used"]:
            continue
        trd = pd.DatetimeIndex(pd.to_datetime(df.loc[trm, "day"])).normalize()
        evd = pd.DatetimeIndex(pd.to_datetime(df.loc[evm, "day"])).normalize()
        # purge/embargo: no label window of a train row may cross the boundary
        assert trd.max() < evd.min()
        assert len(trd) == int(trm.sum())  # every row has a valid day


def test_train_val_test_present_and_y_rates(dataset):
    df, info, _ = dataset
    for s in ("train", "val", "test"):
        assert int((df["segment"] == s).sum()) == info["split"][s]
        assert 0.0 < float(df.loc[df["segment"] == s, "y"].mean()) < 1.0
