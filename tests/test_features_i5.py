"""Tests for ``src/nn_robot/data/features_i5.py`` (I5 full-curve block).

Covers the guarantees that matter for the W1 pipeline: strict point-in-time
(a decision at ``D`` uses only daily data of day ``< D``), zero row drops when
aligned to the label grid, the far-rank semantics (rank 4 = 5th contract,
missing far ranks -> NaN) and the cross-curve formulas (basis, OI-far share,
dispersion, correlations). Hermetic: no network / no frozen artifacts / no GPU.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.features_i5 import (
    I5Config,
    I5_FEATURES,
    I5_SCHEMA,
    family_curve_frame_i5,
)
from nn_robot.data.features_v4 import attach_curve_to_labels

N_FEATURES = len(I5_FEATURES)


def _contract_frame(day, *, secid="SiH4", oi=100_000, close=100.0):
    n = len(day)
    return pd.DataFrame({
        "TRADEDATE": day,
        "OPEN": close + 0.1 * np.arange(n),
        "HIGH": close + 0.2 * np.arange(n),
        "LOW": close - 0.1 * np.arange(n),
        "CLOSE": close + 0.05 * np.arange(n),
        "VOLUME": np.full(n, 1000),
        "OPENPOSITION": oi + 10 * np.arange(n),
        "SETTLEPRICE": close + 0.1 * np.arange(n),
        "WAPRICE": close + 0.02 * np.arange(n),
        "NUMTRADES": np.full(n, 300),
        "OPENPOSITIONVALUE": 1e7 + 1000 * np.arange(n),
    })


def _family(days, n_contracts=6, base_oi=90_000, base_close=100.0,
            oi_step=12_000, close_step=1.5):
    """A family of ``n_contracts`` contracts with OI descending by contract."""
    frames = {}
    for i in range(n_contracts):
        sid = f"Si{('HMUZQ'[i] if i < 5 else 'V')}{4 if i < 5 else 5}"
        frames[sid] = _contract_frame(
            days, secid=sid, oi=base_oi - i * oi_step,
            close=base_close + i * close_step)
    return frames


def test_config_and_schema():
    cfg = I5Config()
    assert cfg.n_contracts == 12
    assert cfg.far_start == 4
    assert cfg.far_ref == 9
    assert 2 <= cfg.far_start < cfg.far_ref < cfg.n_contracts
    assert cfg.ma_window == 21
    assert len(I5_FEATURES) == 24
    assert len(set(I5_FEATURES)) == 24
    assert all(c.startswith("i5_") for c in I5_FEATURES)
    assert I5_SCHEMA == ["contract_id", "day", *I5_FEATURES]
    with pytest.raises(ValueError):
        I5Config(n_contracts=4)          # too shallow for far ranks
    with pytest.raises(ValueError):
        I5Config(far_start=0)            # far tail must start beyond the front


def test_far_rank_semantics_and_nan_masking():
    """The 5th contract is rank index 4; a family with < far ranks yields NaN
    on far features, and the frame keeps one row per day (no drop)."""
    days = pd.bdate_range("2024-01-02", periods=30)
    # only 3 contracts -> no 5th/6th/10th rank and no far tail at all
    fam3 = _family(days, n_contracts=3)
    f3 = family_curve_frame_i5(fam3)
    assert len(f3) == len(days)
    assert f3["i5_basis_5"].isna().all()      # no 5th contract at all
    assert f3["i5_basis_6"].isna().all()
    assert f3["i5_basis_10"].isna().all()
    # no rank >= 4 -> no far tail: end-of-curve basis and OI-far features NaN
    assert f3["i5_basis_far"].isna().all()
    assert f3["i5_oi_far_share"].isna().all()
    # oi_depth_share = finite-OI ranks / n_contracts (3/12)
    np.testing.assert_allclose(f3["i5_oi_depth_share"].to_numpy(),
                               3.0 / 12.0, rtol=1e-9)


def test_far_features_with_six_contracts():
    """With 6 ranks: basis_5 = F_4/F_0 - 1 (5th contract), oi_far_share =
    sum_{r>=4} OI_r / oi_tot (ranks 4,5), basis_far = F_5/F_0 - 1 (last rank),
    and dte_span > 0 when the far contracts expire later than the front."""
    days = pd.bdate_range("2024-01-02", periods=20)
    # far contracts live longer (expire later) than the front -> dte_span > 0
    frames = {}
    for i in range(6):
        sid = f"Si{('HMUZQ'[i] if i < 5 else 'V')}{4 if i < 5 else 5}"
        n_end = 15 + i                      # front (i=0) ends earliest
        frames[sid] = _contract_frame(
            days[:n_end], secid=sid, oi=90_000 - i * 12_000,
            close=100.0 + i * 1.5)
    f = family_curve_frame_i5(frames)
    # The front (i=0) has data only for days[:15], so all six ranks are live
    # only on the first 15 rows; after that the curve is truncated and PIT
    # basis/oi-share become NaN (F0 missing). Check the fully-live prefix.
    live = 15
    t = np.arange(live, dtype=float)
    # _contract_frame adds +0.05*t to CLOSE for *every* contract: rank r's
    # price is (100 + r*1.5) + 0.05*t (so the common drift cancels).
    f0 = 100.0 + 0.05 * t
    want_basis5 = (100.0 + 4 * 1.5 + 0.05 * t) / f0 - 1.0
    np.testing.assert_allclose(f["i5_basis_5"].to_numpy()[:live], want_basis5,
                               rtol=1e-6)
    # last finite rank = 5 (6th contract) -> basis_far = F_5/F_0 - 1
    want_basis_far = (100.0 + 5 * 1.5 + 0.05 * t) / f0 - 1.0
    np.testing.assert_allclose(f["i5_basis_far"].to_numpy()[:live],
                               want_basis_far, rtol=1e-6)
    # once the front is gone the curve re-ranks among the still-live contracts
    # (rolling-rank law, same as S/K) -- basis is not forced NaN; but with
    # only 5 live ranks there is no 6th/10th contract:
    assert np.isnan(f["i5_basis_6"].to_numpy()[live:]).all()
    assert np.isnan(f["i5_basis_10"].to_numpy()[live:]).all()
    # OI_r(t) = (90_000 - r*12_000) + 10*t for the fully-live prefix
    oi = (90_000 - np.arange(6) * 12_000)[None, :] + 10.0 * t[:, None]
    oi_tot = oi.sum(axis=1)
    want_far_share = (oi[:, 4] + oi[:, 5]) / oi_tot
    np.testing.assert_allclose(f["i5_oi_far_share"].to_numpy()[:live],
                               want_far_share, rtol=1e-6)
    assert (f["i5_dte_span"].to_numpy()[:live] > 0).all()
    # corr_1_far needs >= 21 rows of history -> all NaN on a 20-day frame
    assert f["i5_corr_1_far"].isna().all()


def test_pit_windowed_features():
    """Windowed features (z-scores, correlations) are NaN while history is
    short and finite once it fills -- i.e. they accumulate backwards from the
    row day only; a later day never changes an earlier row."""
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2024-01-02", periods=60)
    frames = _family(days, n_contracts=6)
    # give the front a noisy OI to make the returns of rank-1 vary
    f = family_curve_frame_i5(frames)
    z = f["i5_far_basis_z"].to_numpy()
    assert np.isnan(z[:20]).all()          # < 21 observations -> NaN
    assert np.isfinite(z[20:]).any()       # once the window fills
    corr_14 = f["i5_corr_1_4"].to_numpy()
    assert np.isnan(corr_14[:21]).all()    # needs 21 prior returns
    # rebuild with one fewer trailing day: earlier rows are untouched
    f2 = family_curve_frame_i5(
        {k: v.iloc[:-1] for k, v in frames.items()})
    np.testing.assert_allclose(f["i5_far_basis_z"].to_numpy()[:-1],
                               f2["i5_far_basis_z"].to_numpy(),
                               equal_nan=True)


def test_attach_last_completed_day_before_decision():
    """attach (reused from features_v4) picks the last family row with day < D:
    PIT <= D-1; label rows are never dropped (early-only NaN)."""
    days = pd.bdate_range("2024-01-02", periods=30)
    fam = _family(days, n_contracts=6)
    f = family_curve_frame_i5(fam)
    labels = pd.DataFrame({
        "contract_id": ["SiZ4"] * 3,
        "day": ["2024-01-10", "2024-01-11", "2024-02-05"],
    })
    out = attach_curve_to_labels(labels, "Si", {"Si": f},
                                 ["i5_basis_5", "i5_basis_far"])
    assert len(out) == 3
    fdays = f["day"].to_numpy(dtype="datetime64[ns]")
    for i, st in enumerate(labels["day"]):
        d = np.datetime64(st, "ns")
        pos = int(np.searchsorted(fdays, d, side="left") - 1)
        assert out.loc[i, "i5_basis_5"] == f.loc[pos, "i5_basis_5"]
    # an early before-lake day -> NaN (not a drop)
    labels2 = pd.DataFrame({"contract_id": ["SiZ4", "CRH0"],
                            "day": ["2023-12-01", "2024-02-15"]})
    out2 = attach_curve_to_labels(labels2, "Si", {"Si": f},
                                  ["i5_basis_5"])
    assert len(out2) == 2
    assert np.isnan(out2.loc[0, "i5_basis_5"])


def test_determinism():
    days = pd.bdate_range("2024-01-02", periods=40)
    fam = _family(days, n_contracts=6)
    a = family_curve_frame_i5(fam)
    b = family_curve_frame_i5(fam)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert list(a.columns) == ["day", *I5_FEATURES]
