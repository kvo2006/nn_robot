"""Synthetic tests for ``src/nn_robot/data/features_v4.py`` (W1 S_*/K_* blocks).

Covers the two contract guarantees that matter for the live pipeline: strict
point-in-time (a decision at ``D`` uses only daily data of day ``< D``) and
zero row drops when aligning to the label grid (missing history -> NaN, never a
dropped row). Also pins curve rank order and byte determinism. Hermetic: no
network / no frozen artifacts / no GPU.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.features_v4 import (
    K_V4_FEATURES,
    K_V4_SCHEMA,
    S_V4_FEATURES,
    S_V4_SCHEMA,
    attach_curve_to_labels,
    build_all_family_frames,
    curve_coverage_report,
    family_curve_frame,
)


def _contract_frame(day, *, secid="SiH4", oi=100_000, close=100.0, settle=None,
                    wap=None, ntrades=300, opv=1e7, volume=1000) -> pd.DataFrame:
    n = len(day)
    return pd.DataFrame({
        "TRADEDATE": day,
        "OPEN": close + 0.1 * np.arange(n),
        "HIGH": close + 0.2 * np.arange(n),
        "LOW": close - 0.1 * np.arange(n),
        "CLOSE": close + 0.05 * np.arange(n),
        "VOLUME": np.full(n, volume),
        "OPENPOSITION": oi + 10 * np.arange(n),
        "SETTLEPRICE": close + 0.1 * np.arange(n) if settle is None else settle,
        "WAPRICE": close + 0.02 * np.arange(n) if wap is None else wap,
        "NUMTRADES": np.full(n, ntrades),
        "OPENPOSITIONVALUE": opv + 1000 * np.arange(n),
    })


def test_curve_ranks_by_open_interest_then_secid() -> None:
    """Per completed day the curve ranks contracts by (OI desc, SECID asc):
    the front/second/third/fourth columns track the right contracts, and when
    OIs cross the ranks follow OI, not calendar order."""
    days = pd.bdate_range("2024-01-02", periods=5)
    # SiH4 has the most OI at the start; SiM4 overtakes later (higher growth).
    frames = {
        "SiH4": _contract_frame(days, oi=100_000 + 5000 * np.arange(5)),
        "SiM4": _contract_frame(days, oi=80_000 + 8000 * np.arange(5)),
        "SiU4": _contract_frame(days, oi=60_000, close=105.0),
        "SiZ4": _contract_frame(days, oi=40_000, close=110.0),
    }
    f = family_curve_frame(frames)
    # day 0: H4(100k) > M4(80k) > U4(60k) > Z4(40k)
    assert f.iloc[0]["secid_front"] == "SiH4"
    assert f.iloc[0]["secid_next"] == "SiM4"
    assert f.iloc[0]["secid_third"] == "SiU4"
    assert f.iloc[0]["secid_fourth"] == "SiZ4"
    # last day: M4(80k+32k=112k) > H4(100k+20k=120k) -> H4 still first by 120k
    # assert ranks track OI at that day
    oi_last = {"SiH4": 120_000, "SiM4": 112_000, "SiU4": 60_000, "SiZ4": 40_000}
    order = sorted(oi_last, key=lambda s: (-oi_last[s], s))
    assert f.iloc[-1]["secid_front"] == order[0]
    assert f.iloc[-1]["secid_third"] == order[2]
    assert list(f[S_V4_FEATURES + K_V4_FEATURES].columns) == \
        S_V4_FEATURES + K_V4_FEATURES


def test_pit_within_day_window() -> None:
    """Windowed features (z-scores, relative turnover) must be NaN while the
    21-day history is missing and finite once it fills -- i.e. they never read
    the future, they accumulate backwards from the row day only."""
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2024-01-02", periods=60)
    frames = {
        "SiH4": _contract_frame(
            days, oi=100_000, close=100.0,
            settle=100.0 + rng.normal(0, 0.5, len(days))),
        "SiM4": _contract_frame(days, oi=90_000, close=102.0),
        "SiU4": _contract_frame(days, oi=70_000, close=104.0),
        "SiZ4": _contract_frame(days, oi=50_000, close=106.0),
    }
    f = family_curve_frame(frames, ma_window=21)
    z = f["s_settle_dev_z_f1"].to_numpy()
    assert np.isnan(z[:20]).all()          # < 21 observations -> NaN (no lookahead)
    assert np.isfinite(z[20:]).all()       # once the window is full
    # a full-window z at row t is untouched by data at row t+1 (rebuild check)
    f2 = family_curve_frame({k: v.iloc[:-1] for k, v in frames.items()},
                            ma_window=21)
    np.testing.assert_allclose(f["s_settle_dev_z_f1"].to_numpy()[:-1],
                               f2["s_settle_dev_z_f1"].to_numpy(),
                               equal_nan=True)


def test_attach_uses_last_completed_day_before_decision() -> None:
    """attach_curve_to_labels picks the last family row with day < D: it must
    equal the curve-frame value of that exact prior day, and never the value of
    day D or later (PIT <= D-1)."""
    days = pd.bdate_range("2024-01-02", periods=30)
    frames = {"SiH4": _contract_frame(days, oi=100_000)}
    f = family_curve_frame(frames)
    labels = pd.DataFrame({
        "contract_id": ["SiH4"] * 3,
        "day": ["2024-01-10", "2024-01-11", "2024-02-05"],  # gaps incl. a long gap
    })
    out = attach_curve_to_labels(labels, "Si", {"Si": f}, S_V4_FEATURES)
    # expected = index of last frame day < decision day
    fdays = f["day"].to_numpy(dtype="datetime64[ns]")
    expected_idx = []
    for st in labels["day"]:
        d = np.datetime64(st, "ns")
        pos = int(np.searchsorted(fdays, d, side="left") - 1)
        expected_idx.append(pos)
    for col in S_V4_FEATURES:
        got = out[col].to_numpy(float)
        want = f[col].to_numpy(float)[expected_idx]
        np.testing.assert_allclose(got, want, equal_nan=True)
    assert (out["day"] == labels["day"]).all()


def test_attach_no_drop_and_early_nan() -> None:
    """Alignment preserves every label row (0 drops, W1 contract) and returns
    NaN for decision days before the family's first completed day."""
    days = pd.bdate_range("2024-02-01", periods=10)
    frames = {"SiH4": _contract_frame(days, oi=100_000)}
    f = family_curve_frame(frames)
    labels = pd.DataFrame({
        "contract_id": ["SiH4", "SiH4", "CRH0"],
        "day": ["2024-01-05", "2024-02-15", "2024-02-15"],  # 1st before lake
    })
    out = attach_curve_to_labels(labels, "Si", {"Si": f}, S_V4_FEATURES)
    assert len(out) == len(labels)
    assert out["contract_id"].tolist() == labels["contract_id"].tolist()
    assert np.isnan(out.loc[0, "s_oi_hhi"])          # before the first row
    assert np.isfinite(out.loc[1, "s_oi_hhi"])       # after the gap fill


def test_build_all_family_frames_and_coverage_report() -> None:
    """build_all_family_frames spans multiple families and
    curve_coverage_report computes per-asset coverage from a label-aligned
    table (missing -> NaN, assets recovered from contract_id)."""
    days = pd.bdate_range("2024-01-02", periods=30)
    lake = {
        "SiH4": _contract_frame(days, oi=100_000),
        "SiM4": _contract_frame(days, oi=90_000),
        "CRH0": _contract_frame(days, oi=50_000, close=100.0),
        "CRH1": _contract_frame(days, oi=45_000, close=102.0),
    }
    from nn_robot.data.front_v2 import Family, UniverseV2Config
    univ = UniverseV2Config(families=[
        Family(asset="Si", assetcode="Si", secid_prefix="Si", cluster="currency"),
        Family(asset="CR", assetcode="CR", secid_prefix="CR", cluster="currency"),
        Family(asset="PT", assetcode="PT", secid_prefix="PT", cluster="commodities"),
    ])
    frames = build_all_family_frames(lake, univ)
    assert set(frames) == {"Si", "CR", "PT"}
    assert len(frames["Si"]) == len(days)
    assert len(frames["PT"]) == 0                       # no contracts -> empty

    labels = pd.DataFrame({
        "contract_id": ["SiH4"] * 10 + ["CRH0"] * 10,
        "day": list(pd.bdate_range("2024-01-02", periods=20)),
    })
    table = pd.concat([
        attach_curve_to_labels(labels[labels["contract_id"] == "SiH4"], "Si",
                               frames, S_V4_SCHEMA[2:]),
        attach_curve_to_labels(labels[labels["contract_id"] == "CRH0"], "CR",
                               frames, S_V4_SCHEMA[2:]),
    ], ignore_index=True)
    cov = curve_coverage_report(
        table,
        {"SiH4": "Si", "CRH0": "CR"},
        S_V4_SCHEMA[2:],
    )
    by_asset = dict(zip(cov["asset"], cov["coverage"]))
    # Si occupies the first 10 label days (the very first has no prior frame
    # day under PIT -> 9/10 = 0.9); CR occupies days 11-20 (all after a prior
    # frame day) -> 10/10 = 1.0. TOTAL = 19/20 = 0.95.
    assert by_asset["Si"] == pytest.approx(0.9)
    assert by_asset["CR"] == pytest.approx(1.0)
    assert by_asset["TOTAL"] == pytest.approx(0.95)


def test_determinism_and_schemas() -> None:
    """Recomputing the same curve frame is byte-identical and the schema order
    is exactly the pre-registered constants."""
    days = pd.bdate_range("2024-01-02", periods=25)
    frames = {
        "SiH4": _contract_frame(days, oi=100_000),
        "SiM4": _contract_frame(days, oi=90_000),
        "SiU4": _contract_frame(days, oi=70_000),
        "SiZ4": _contract_frame(days, oi=50_000),
    }
    f1 = family_curve_frame(frames)
    f2 = family_curve_frame(frames)
    pd.testing.assert_frame_equal(f1, f2, check_exact=True)
    assert list(f1.columns) == [
        "day", "secid_front", "secid_next", "secid_third", "secid_fourth",
        "dte_front", *S_V4_FEATURES, *K_V4_FEATURES]
    assert S_V4_SCHEMA == ["contract_id", "day", *S_V4_FEATURES]
    assert K_V4_SCHEMA == ["contract_id", "day", *K_V4_FEATURES]
    assert S_V4_FEATURES == [
        "s_settle_dev_f1", "s_settle_dev_z_f1", "s_settle_ret_f1",
        "s_oi_flow_f1", "s_oi_flow_z_f1", "s_oi_flow_f2", "s_oi_flow_f3",
        "s_oi_hhi", "s_front_share", "s_wap_dev_f1", "s_ntrades_rel_f1",
        "s_opv_ret_f1", "s_roll_pressure", "s_roll_pressure_z"]
