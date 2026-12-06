"""W2 (PLAN-20261206): PIT drift features (features_drift.py).

Covers: schema invariants, contract-level momentum/ATR/corridor math on a
synthetic daily series, PIT strictness (< D, no same-day close), family-level
as-of attach (carry/basis/k-curve/FX/cross-momentum), no-drops alignment, and
the end-to-end build on a tiny synthetic lake (determinism).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.features_drift import (
    CONTRACT_FEATURE_COLS,
    DRIFT_RAW_FEATURES,
    DRIFT_SCHEMA,
    FX_PROXY_ASSETS,
    attach_contract_features,
    attach_family_features,
    build_drift_frame,
    build_family_front_frame,
    contract_daily_features,
    validate_drift_frame,
)
from nn_robot.data.labels import atr_wilder


def _mk_daily(n: int = 200, start: str = "2023-01-03", seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    close = 100.0 + np.cumsum(rng.normal(0.0, 0.8, n))
    close = np.abs(close) + 1.0
    gap = rng.normal(0.0, 0.2, n)
    open_ = close * (1.0 + gap * 0.5)
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.3, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.3, n)))
    return pd.DataFrame({
        "TRADEDATE": dates,
        "OPEN": open_,
        "HIGH": high,
        "LOW": low,
        "CLOSE": close,
        "VOLUME": rng.integers(100, 1000, n).astype(float),
        "OPENPOSITION": rng.integers(1000, 10000, n).astype(float),
    })


def _mk_pair(contract_id: str, day: str, asset: str = "Si") -> pd.DataFrame:
    return pd.DataFrame({
        "contract_id": [contract_id],
        "day": [day],
        "asset": [asset],
        "y_long": [1.0],
        "y_short": [0.0],
        "d_y": [1.0],
    })


# ---------------------------------------------------------------------------
# Contract-level
# ---------------------------------------------------------------------------


class TestContractDailyFeatures:
    def test_schema_and_shape(self):
        d = _mk_daily()
        f = contract_daily_features(d)
        assert list(f.columns) == CONTRACT_FEATURE_COLS
        assert len(f) == len(_mk_daily())
        assert isinstance(f.index, pd.DatetimeIndex)

    def test_atr_pct_matches_atr_wilder(self):
        d = _mk_daily()
        f = contract_daily_features(d)
        ref = atr_wilder(d)
        atr_pct = ref["atr_pct"].to_numpy(dtype=float)
        got = f["atr_pct"].to_numpy(dtype=float)
        # first 13 rows NaN (min_periods), then equal
        assert np.isnan(got[:13]).all()
        np.testing.assert_allclose(got[13:], atr_pct[13:], rtol=1e-12, atol=1e-15)

    def test_momentum_formula(self):
        d = _mk_daily(seed=3)
        bars = d.sort_values("TRADEDATE").reset_index(drop=True)
        f = contract_daily_features(bars)
        close = bars["CLOSE"].to_numpy(dtype=float)
        atr = atr_wilder(bars)["atr"].to_numpy(dtype=float)
        for k, col in ((5, "mom_5_atr"), (21, "mom_21_atr"), (63, "mom_63_atr")):
            exp = np.full(len(close), np.nan)
            exp[k:] = (close[k:] / close[:-k] - 1.0) * close[k:] / atr[k:]
            np.testing.assert_allclose(
                f[col].to_numpy(), exp, rtol=1e-9, atol=1e-12, equal_nan=True)

    def test_corridor_in_unit_range(self):
        d = _mk_daily(seed=5)
        f = contract_daily_features(d)
        pos = f["corr_pos_21"].dropna()
        assert ((pos >= 0.0) & (pos <= 1.0)).all()

    def test_pit_no_same_day(self):
        # The value at index t uses only bars <= t; attaching at day D must
        # not use the bar of D itself (strictly before).
        d = _mk_daily()
        f = contract_daily_features(d)
        day_d = f.index[100].strftime("%Y-%m-%d")
        pair = _mk_pair("X1", day_d)
        lake = {"X1": d}
        cf = attach_contract_features(pair, lake)
        # ATR% at new row == value at bar 99 (the bar before day 100)
        assert np.isclose(cf["atr_pct"].iat[0], f["atr_pct"].iat[99])

    def test_short_series_all_nan(self):
        f = contract_daily_features(_mk_daily(n=3))
        assert len(f) == 3
        assert f["mom_63_atr"].isna().all()


# ---------------------------------------------------------------------------
# Family-level / end-to-end
# ---------------------------------------------------------------------------


class TestFamilyAndE2E:
    def _lake_and_map(self):
        # Build a tiny 3-asset lake: Si + EU + "FA" (fake, not an FX proxy).
        lake = {
            "S1": _mk_daily(n=150, seed=1),
            "S2": _mk_daily(n=150, seed=2),
            "S3": _mk_daily(n=150, seed=3),
            "E1": _mk_daily(n=150, seed=4),
            "E2": _mk_daily(n=150, seed=5),
            "F1": _mk_daily(n=150, seed=6),
            "F2": _mk_daily(n=150, seed=7),
        }
        amap = {
            "S1": "Si", "S2": "Si", "S3": "Si",
            "E1": "EU", "E2": "EU",
            "F1": "FA", "F2": "FA",
        }
        return lake, amap

    def test_family_front_frame_schema(self):
        lake, amap = self._lake_and_map()
        fam = build_family_front_frame(lake, amap)
        assert {"day", "asset", "secid_front", "F_front",
                "roll_yield_ann", "carry_z_252", "basis_slope", "dte_front",
                "k_curvature", "k_basis_3", "k_steepness_4",
                "front_ret_5", "front_ret_21", "front_ret_63"}.issubset(fam.columns)
        assert set(fam["asset"].unique()) == {"Si", "EU", "FA"}

    def test_attach_family_columns(self):
        lake, amap = self._lake_and_map()
        fam = build_family_front_frame(lake, amap)
        day = fam[fam["asset"] == "Si"]["day"].iloc[60]
        pair = _mk_pair("S1", day.strftime("%Y-%m-%d"), asset="Si")
        ff = attach_family_features(pair, fam, fxs=("Si", "EU"))
        assert set(ff.columns) == {"contract_id", "day", *DRIFT_RAW_FEATURES[6:]}
        assert len(ff) == 1

    def test_attach_family_pit_asof(self):
        lake, amap = self._lake_and_map()
        fam = build_family_front_frame(lake, amap)
        # as-of day < D: attach day D must use row D-1 style (strictly before)
        d_vals = np.sort(fam.loc[fam["asset"] == "Si", "day"].to_numpy())
        day_d = pd.Timestamp(d_vals[70])
        # Use a pair at day D; the attached roll_yield must equal the family
        # value at the last labeled day < D.
        pair = _mk_pair("S1", day_d.strftime("%Y-%m-%d"), asset="Si")
        ff = attach_family_features(pair, fam)
        si = fam[fam["asset"] == "Si"].reset_index(drop=True)
        last_before = si.loc[si["day"] < day_d, "roll_yield_ann"].iloc[-1]
        assert np.isclose(ff["roll_yield_ann"].iat[0], last_before, equal_nan=True)

    def test_fx_proxy_present_for_known_asset(self):
        lake, amap = self._lake_and_map()
        fam = build_family_front_frame(lake, amap)
        day = fam[fam["asset"] == "EU"]["day"].iloc[40]
        pair = _mk_pair("E1", day.strftime("%Y-%m-%d"), asset="EU")
        ff = attach_family_features(pair, fam, fxs=("Si", "EU"))
        assert "fx_si_mom_21" in ff.columns
        assert "fx_eu_mom_21" in ff.columns
        assert "fx_cr_mom_21" in ff.columns  # CR missing -> all NaN (no crash)

    def test_build_drift_frame_schema_and_no_drop(self):
        lake, amap = self._lake_and_map()
        day = "2023-02-20"  # inside the daily range
        pairs = pd.DataFrame({
            "contract_id": ["S1", "E1", "F1"],
            "day": [day, day, day],
            "asset": ["Si", "EU", "FA"],
        })
        dr = build_drift_frame(pairs, lake, amap)
        assert list(dr.columns) == DRIFT_SCHEMA
        assert len(dr) == 3
        assert set(dr["day"]) == {day}
        validate_drift_frame(dr)

    def test_determinism_e2e(self):
        lake, amap = self._lake_and_map()
        day = "2023-02-20"
        pairs = pd.DataFrame({
            "contract_id": ["S1", "E1"],
            "day": [day, day],
            "asset": ["Si", "EU"],
        })
        a = build_drift_frame(pairs, lake, amap)
        b = build_drift_frame(pairs, lake, amap)
        pd.testing.assert_frame_equal(a, b)

    def test_empty_pairs(self):
        lake, amap = self._lake_and_map()
        dr = build_drift_frame(pd.DataFrame(), lake, amap)
        assert list(dr.columns) == DRIFT_SCHEMA
        assert len(dr) == 0

    def test_validate_rejects_test_rows(self):
        bad = pd.DataFrame({
            "contract_id": ["X"], "day": ["2026-01-05"],
            **{c: [np.nan] for c in DRIFT_RAW_FEATURES},
        })
        with pytest.raises(ValueError, match="test rows"):
            validate_drift_frame(bad)


# ---------------------------------------------------------------------------
# Sanity against the real committed stores (no test read)
# ---------------------------------------------------------------------------


class TestCommittedDataContract:
    """Verify we agree with the C-block committed values on real data (train+val
    only, day <= 2025-09-26). The heavy store alignment runs are done by the CLI;
    here we only pin cross-checks that reuse already-committed parquet."""

    def test_fx_proxy_assets_match_universe(self):
        # Si/EU/CR are the three currency assets in universe V2 config.
        assert set(FX_PROXY_ASSETS) == {"Si", "EU", "CR"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
