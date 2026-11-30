"""Tests for ``nn_robot.data.dataset`` (features.md §5-§7).

Synthetic fixtures only -- no network, no tokens. Gate/split/weights are
verified against independent re-implementations of the spec rules.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from nn_robot.data import split as sp
from nn_robot.data.dataset import (
    DATASET_SCHEMA,
    FLAG_COLUMNS,
    FEATURE_NAMES,
    apply_liquidity_gate,
    assemble_dataset,
    build_manifest,
    trade_day_calendar,
)
from nn_robot.data.features import FeatureConfig, build_features_for_contract
from test_features import META, TWO_CONTRACTS_META, make_daily, make_label, session_candles

CFG = FeatureConfig()


# ---------------------------------------------------------------------------
# Full-population fixture (all dataset columns, deterministic)
# ---------------------------------------------------------------------------


def make_population(n_contracts: int = 3, n_days: int = 90,
                    window_days: int = 2, hour: int = 10) -> pd.DataFrame:
    """Full feature-population frame: DATASET_SCHEMA + GATE columns."""
    ids = ["A", "B", "C"][:n_contracts]
    days = pd.bdate_range("2025-01-01", periods=n_days, tz="UTC")
    rows = []
    for c, secid in enumerate(ids):
        for k, d in enumerate(days):
            t0 = pd.Timestamp(d) + pd.Timedelta(hours=hour)
            row = {
                "secid": secid,
                "t0": t0,
                "t1": t0 + pd.Timedelta(days=window_days),
                "y": int((k + c) % 4 == 0),
                "side": 1,
                "n_daily_closed": 40,
                "n_bars_d0": 6,
            }
            for j, col in enumerate(FEATURE_NAMES):
                row[col] = float(k) * 0.01 + float(c) + float(j) * 0.0001
            row["cluster"] = (META["cluster"] if c % 2 == 0 else "stock")
            for col in FLAG_COLUMNS:
                row[col] = False
            rows.append(row)
    return pd.DataFrame(rows)


def test_trade_day_calendar_unique_utc_days() -> None:
    df = make_population(n_contracts=2, n_days=20)
    cal = trade_day_calendar(df)
    assert len(cal) == 20
    assert np.all(np.diff(cal.astype("datetime64[D]")) >= np.timedelta64(1, "D"))
    assert cal.dtype == np.dtype("datetime64[ns]")  # naive UTC midnights


# ---------------------------------------------------------------------------
# Split (spec §7)
# ---------------------------------------------------------------------------


def test_split_chrono_70_15_15_on_full_population() -> None:
    df = make_population(n_contracts=3, n_days=100)  # 300 rows -> exact 70/15/15
    t0 = pd.to_datetime(df["t0"], utc=True)
    tr0, va0, te0 = sp.chrono_split(
        t0, t1=pd.to_datetime(df["t1"], utc=True),
        train_fraction=CFG.split.train_fraction,
        validation_fraction=CFG.split.validation_fraction,
        test_fraction=CFG.split.test_fraction,
    )
    n = len(df)
    assert tr0.sum() / n == pytest.approx(0.70)
    assert va0.sum() / n == pytest.approx(0.15)
    assert te0.sum() / n == pytest.approx(0.15)
    # chronology on the time axis
    assert t0[tr0].max() < t0[va0].min() < t0[te0].min()


def _independent_purge_embargo(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independent re-derivation of split_population's segment masks."""
    t0 = pd.to_datetime(df["t0"], utc=True)
    t1 = pd.to_datetime(df["t1"], utc=True)
    tr0, va0, te0 = sp.chrono_split(
        t0, t1=t1,
        train_fraction=CFG.split.train_fraction,
        validation_fraction=CFG.split.validation_fraction,
        test_fraction=CFG.split.test_fraction,
    )
    b1 = t0[tr0].max()
    b2 = t0[tr0 | va0].max()
    return sp.purge_embargo(
        t0, t1, {"train_val": b1, "val_test": b2},
        trade_days=trade_day_calendar(df),
        embargo_trading_days=CFG.split.embargo_trading_days,
        train_fraction=CFG.split.train_fraction,
        validation_fraction=CFG.split.validation_fraction,
        test_fraction=CFG.split.test_fraction,
    )


def test_assemble_segment_matches_purge_embargo() -> None:
    df = make_population(n_days=90, window_days=2)
    out = assemble_dataset(df, CFG)
    tr, va, te = _independent_purge_embargo(df)
    expected = np.select([tr, va, te], ["train", "val", "test"], "excluded")
    assert (out["segment"].to_numpy() == expected).all()
    assert out["segment"].notna().all()
    # purged/embargoed rows are marked excluded, never leaked into a segment
    assert set(out["segment"].unique()) <= {"train", "val", "test", "excluded"}


def test_purge_embargo_reduces_segments_on_long_windows() -> None:
    """Labels whose window crosses a boundary are purged/excluded (spec §7)."""
    df = make_population(n_days=90, window_days=10)  # long windows cross boundaries
    out = assemble_dataset(df, CFG)
    t0 = pd.to_datetime(df["t0"], utc=True)
    tr0, va0, te0 = sp.chrono_split(
        t0, t1=pd.to_datetime(df["t1"], utc=True),
        train_fraction=CFG.split.train_fraction,
        validation_fraction=CFG.split.validation_fraction,
        test_fraction=CFG.split.test_fraction,
    )
    # purge removes some train/val rows vs the raw chronological split
    assert int((out["segment"].to_numpy() == "train").sum()) < int(tr0.sum())
    assert int((out["segment"].to_numpy() == "train").sum()) > 0
    # excluded rows exist and are not in any real segment
    n_excluded = int((out["segment"].to_numpy() == "excluded").sum())
    assert n_excluded > 0
    counts = out["segment"].value_counts().to_dict()
    assert counts.get("train", 0) + counts.get("val", 0) + counts.get("test", 0) \
        + n_excluded == len(df)


def test_test_segment_never_above_15pct_and_contamination_free() -> None:
    """Regression: purged rows must not be dumped into test (split bug)."""
    df = make_population(n_days=100, window_days=5)
    out = assemble_dataset(df, CFG)
    n = len(df)
    n_test = int((out["segment"].to_numpy() == "test").sum())
    assert n_test <= n * (CFG.split.test_fraction + 1e-9) + 1  # <= 15%
    # every test row is strictly after the raw chrono boundary for test, i.e.
    # it was genuinely in the tail slice (not a boundary-crossing label)
    t0 = pd.to_datetime(df["t0"], utc=True)
    tr0, va0, te0 = sp.chrono_split(
        t0, t1=pd.to_datetime(df["t1"], utc=True),
        train_fraction=CFG.split.train_fraction,
        validation_fraction=CFG.split.validation_fraction,
        test_fraction=CFG.split.test_fraction,
    )
    test_mask = out["segment"].to_numpy() == "test"
    assert (test_mask & ~te0).sum() == 0  # every test row came from the raw test slice


# ---------------------------------------------------------------------------
# Weights (spec §7)
# ---------------------------------------------------------------------------


def test_weights_au_in_range_and_zero_outside_train() -> None:
    df = make_population(n_days=90)
    out = assemble_dataset(df, CFG)
    tr = out["segment"].to_numpy() == "train"
    au = out["au"].to_numpy()
    assert np.nanmin(au) >= 0.0 - 1e-12
    assert np.nanmax(au) <= 1.0 + 1e-12
    assert np.all(np.isfinite(au))
    assert np.all(au[~tr] == 0.0)
    assert np.all(au[tr] > 0.0)


def test_class_weights_balance_train_classes_and_zero_elsewhere() -> None:
    df = make_population(n_days=90)
    out = assemble_dataset(df, CFG)
    tr = out["segment"].to_numpy() == "train"
    cls = out["cls_w"].to_numpy()
    assert np.all(cls[~tr] == 0.0)
    train_y = out.loc[tr, "y"].to_numpy()
    assert set(np.unique(train_y)) == {0, 1}  # both classes present in train
    w0 = cls[tr & (out["y"].to_numpy() == 0)].sum()
    w1 = cls[tr & (out["y"].to_numpy() == 1)].sum()
    assert w0 == pytest.approx(w1)  # balanced per class


# ---------------------------------------------------------------------------
# Liquidity gate (spec §5)
# ---------------------------------------------------------------------------


def test_liquidity_gate_drops_and_stats() -> None:
    df = make_population(n_days=90)
    # inject failures deterministically
    idx = np.arange(len(df))
    row_indices = {int(i) for i in range(0, len(df), 37)}
    few_bars = {int(i) for i in range(7, len(df), 53)}
    df.loc[sorted(row_indices), "n_daily_closed"] = 0          # no completed daily history
    df.loc[sorted(few_bars), "n_bars_d0"] = 1                  # degraded intraday
    both = {int(i) for i in range(11, len(df), 101)}
    df.loc[sorted(both), ["n_daily_closed", "n_bars_d0"]] = (0, 1)

    # the gate runs on the assembled frame (segment/au/cls_w present) in prod
    assembled = assemble_dataset(df, CFG)
    kept, stats = apply_liquidity_gate(assembled, CFG)

    expected_drop = (df["n_daily_closed"] < 1) | (df["n_bars_d0"] < 5)
    n_purged = int((assembled["segment"].to_numpy() == "excluded").sum())
    assert stats["by_reason"]["purged_by_split"] == n_purged
    union_drop = expected_drop | (assembled["segment"].to_numpy() == "excluded")
    assert stats["n_input"] == len(df)
    assert stats["n_kept"] == int(len(df) - union_drop.sum())
    assert stats["n_dropped"] == int(union_drop.sum())
    assert stats["by_reason"]["insufficient_daily_days"] == int(
        (df["n_daily_closed"] < 1).sum())
    assert stats["by_reason"]["insufficient_bars_day_decision"] == int(
        (df["n_bars_d0"] < 5).sum())
    # exact row-level check: every kept row (keyed on secid+t0) is a non-drop row
    key = list(zip(df["secid"].to_numpy(), pd.to_datetime(df["t0"], utc=True)))
    dropped_by_key = {
        k for k, is_drop in zip(key, expected_drop) if bool(is_drop)
    }
    kept_keys = set(zip(kept["secid"].to_numpy(), pd.to_datetime(kept["t0"], utc=True)))
    assert kept_keys.isdisjoint(dropped_by_key)
    # by-segment decomposition sums to the non-excluded rows (excluded are the
    # split's purge/embargo drops, reported separately)
    per_seg = stats["by_segment"]
    assert sum(s["input"] for s in per_seg.values() if isinstance(s, dict)) == (
        stats["n_input"] - stats["by_reason"]["purged_by_split"])
    assert sum(s["dropped"] for s in per_seg.values() if isinstance(s, dict)) == (
        stats["n_dropped"] - stats["by_reason"]["purged_by_split"])


def test_gate_dropped_rows_absent_from_segments() -> None:
    df = make_population(n_days=90)
    df.loc[::50, "n_bars_d0"] = 0  # every 50th row fails the gate
    assembled = assemble_dataset(df, CFG)
    kept, stats = apply_liquidity_gate(assembled, CFG)
    assert set(kept["segment"].unique()) <= {"train", "val", "test"}
    assert set(kept.columns) == set(DATASET_SCHEMA)          # gate columns dropped
    assert list(kept.columns) == DATASET_SCHEMA              # schema order preserved
    assert stats["n_kept"] == len(kept)


def test_gate_requires_gate_columns() -> None:
    df = make_population(n_days=20).drop(columns=["n_bars_d0"])
    with pytest.raises(ValueError, match="n_bars_d0"):
        apply_liquidity_gate(df, CFG)


# ---------------------------------------------------------------------------
# Determinism (spec §10 / §11)
# ---------------------------------------------------------------------------


def test_assemble_gate_deterministic() -> None:
    df = make_population(n_days=90)
    o1, s1 = apply_liquidity_gate(assemble_dataset(df, CFG), CFG)
    o2, s2 = apply_liquidity_gate(assemble_dataset(df, CFG), CFG)
    assert_frame_equal(o1, o2)
    assert s1 == s2


def test_feature_layer_reproducible_on_real_builder() -> None:
    """End-to-end (builder -> assemble -> gate) twice is identical."""
    frames = []
    for secid, meta in TWO_CONTRACTS_META.items():
        daily, days = make_daily(40)
        parts = [session_candles(d) for d in days[:20]]
        candles = pd.concat(parts, ignore_index=True)
        labels = pd.concat(
            [make_label(days[k] + pd.Timedelta(hours=9, minutes=5), secid=secid)
             for k in range(20)],
            ignore_index=True,
        )
        frames.append(build_features_for_contract(labels, candles, daily, meta, config=CFG))
    population = pd.concat(frames, ignore_index=True)
    assert len(population) == 40  # 2 contracts x 20 decisions

    def run():
        a = assemble_dataset(population, CFG)
        k, _ = apply_liquidity_gate(a, CFG)
        return k

    assert_frame_equal(run(), run())


# ---------------------------------------------------------------------------
# Manifest (spec §6)
# ---------------------------------------------------------------------------


def test_manifest_json_serializable_and_complete() -> None:
    df = make_population(n_days=60)
    assembled = assemble_dataset(df, CFG)
    _, drop_stats = apply_liquidity_gate(assembled, CFG)
    manifest = build_manifest(
        run_id="RUN-20261128-211210-3fe426b",
        side="long",
        feature_set="F1",
        version="v1",
        config=CFG,
        git_sha="deadbeef",
        config_sha256="c" * 64,
        code_sha256={"features.py": "a" * 64, "dataset.py": "b" * 64},
        per_contract=[{"secid": "A", "n_input": 60, "n_dropped": 5, "n_kept": 55,
                       "sha256": "d" * 64}],
        drop_stats=drop_stats,
        split_boundaries={"train_val": "2025-03-20T10:00:00+00:00",
                          "val_test": "2025-04-07T10:00:00+00:00"},
        feature_list=FEATURE_NAMES + FLAG_COLUMNS,
    )
    # JSON round-trip (no NaN / non-primitive leaks, no secrets)
    dumped = json.dumps(manifest, ensure_ascii=False, indent=2)
    loaded = json.loads(dumped)
    assert loaded["run_id"] == "RUN-20261128-211210-3fe426b"
    assert loaded["feature_list"][:3] == FEATURE_NAMES[:3]
    assert "totals" in loaded and loaded["totals"]["input"] == 60
    assert "drop_stats" in loaded and "by_reason" in loaded["drop_stats"]
    assert loaded["split_boundaries"]["train_val"].endswith("+00:00")
    assert set(loaded["per_contract"][0]) == {"secid", "n_input", "n_dropped", "n_kept", "sha256"}
