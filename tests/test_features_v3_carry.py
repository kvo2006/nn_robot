"""Tests for the F3/v1 carry/term-structure block (features_v3.py) -- synthetic
fixtures only (PLAN-20261202 section 8 T2).

Covers: PIT (substituting future days never changes the value at day D),
window shift changes the value, determinism (same input -> identical output),
no-label-row-drop alignment, missing next -> carry_na, and golden formula
values (cal_spread / basis_slope / roll_yield_ann / carry_rank).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from nn_robot.data.features_v3 import (
    C_V3_SCHEMA,
    CarryV3Config,
    attach_carry_to_labels,
    build_rank_frame,
    cross_sectional_rank,
    family_carry_frame,
)

_NUMERIC = [c for c in C_V3_SCHEMA
            if c not in ("contract_id", "day", "carry_na")]


def _trading_days(n: int, start: str = "2019-01-02") -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.bdate_range(start=start, periods=n)).normalize()


def _family(prefix: str = "ZZ", n_contracts: int = 3, n_days: int = 520,
            contango: float = 0.01, oi_levels: list[float] | None = None,
            seed: int = 0) -> dict[str, pd.DataFrame]:
    """Deterministic back-month family: contract j (0=front) trades at close
    ``base * (1 + contango*j)``, OI strictly decreasing with j -> ranking by
    OPENPOSITION picks 0,1,2 every day. All contracts share the day axis."""
    days = _trading_days(n_days)
    base = 100.0 * np.cumprod(1 + 0.0002 * np.ones(n_days))
    levels = oi_levels or [3000.0 - 1000.0 * i for i in range(n_contracts)]
    contracts: dict[str, pd.DataFrame] = {}
    for j in range(n_contracts):
        mult = 1.0 + contango * j
        contracts[f"{prefix}{j}"] = pd.DataFrame({
            "TRADEDATE": days,
            "OPEN": base * mult,
            "HIGH": base * mult,
            "LOW": base * mult,
            "CLOSE": base * mult,
            "VOLUME": 1000.0 + j,
            "OPENPOSITION": float(levels[j]),
        })
    return contracts


def _labels(days: list[pd.Timestamp], contract_id: str = "ZZ0") -> pd.DataFrame:
    return pd.DataFrame({
        "day": pd.DatetimeIndex(pd.to_datetime(days)).normalize().as_unit("ns"),
        "contract_id": [contract_id] * len(days),
    })


def _pipe(contracts: dict[str, pd.DataFrame], labels: pd.DataFrame, cfg,
          asset: str = "ZZ") -> pd.DataFrame:
    """family frame + rank + attach for the default config path."""
    frames = {asset: family_carry_frame(contracts, cfg)}
    wide, rank = build_rank_frame(frames, cfg)
    return attach_carry_to_labels(labels, asset, frames, rank, cfg)


def _days(n_days: int) -> pd.DatetimeIndex:
    return _trading_days(n_days)


# ---------------------------------------------------------------------------
# Golden formula values
# ---------------------------------------------------------------------------


def test_golden_formulas_contango_front_next_third():
    n_days = 300
    contracts = _family(n_contracts=3, n_days=n_days, contango=0.01)
    cfg = CarryV3Config()
    ff = family_carry_frame(contracts, cfg)
    days = ff["day"].to_numpy(dtype="datetime64[ns]")
    close_f = ff["F_front"].to_numpy(dtype=float)
    close_n = ff["F_next"].to_numpy(dtype=float)
    close_t = ff["F_third"].to_numpy(dtype=float)
    dte = ff["dte_front"].to_numpy(dtype=float)
    # pick a mid-series row with a positive dte and a complete lookback-free point
    i = 150
    d = pd.Timestamp(days[i])
    expiry = pd.Timestamp(pd.to_datetime(_days(n_days)[-1])).date()
    exp_dte = float((pd.Timestamp(expiry) - d).days)
    assert dte[i] == pytest.approx(exp_dte, abs=1e-9)
    assert close_f[i] > 0 and close_n[i] > 0 and close_t[i] > 0
    assert ff["secid_front"].iloc[i] == "ZZ0"
    assert ff["secid_next"].iloc[i] == "ZZ1"
    assert ff["secid_third"].iloc[i] == "ZZ2"
    assert ff["cal_spread"].iloc[i] == pytest.approx(close_n[i] / close_f[i] - 1.0,
                                                     abs=1e-12)
    assert ff["cal_spread"].iloc[i] == pytest.approx(0.01, abs=1e-12)
    assert ff["basis_slope"].iloc[i] == pytest.approx(
        (close_t[i] - close_f[i]) / (close_n[i] - close_f[i]), abs=1e-9)
    assert ff["basis_slope"].iloc[i] == pytest.approx(2.0, abs=1e-9)
    assert ff["roll_yield_ann"].iloc[i] == pytest.approx(
        np.log(close_n[i] / close_f[i]) * cfg.days_per_year / dte[i], abs=1e-9)
    assert ff["dte_norm_spread"].iloc[i] == pytest.approx(
        (close_n[i] / close_f[i] - 1.0) / dte[i], abs=1e-12)
    assert not ff["carry_na"].iloc[i]


def test_cross_sectional_rank_two_families():
    fam0 = {"F0": family_carry_frame(_family("A", n_contracts=3, contango=0.01))}
    fam1 = {"F1": family_carry_frame(_family("B", n_contracts=3, contango=0.02))}
    wide, rank = build_rank_frame({**fam0, **fam1}, CarryV3Config())
    assert list(rank.columns) == ["F0", "F1"]
    # higher contango -> higher cross-sectional rank (1.0 vs 0.0)
    row = rank.dropna(how="all").iloc[100]
    assert row["F0"] == pytest.approx(0.0, abs=1e-12)
    assert row["F1"] == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# PIT: substituting future days never changes the value at day D
# ---------------------------------------------------------------------------


def test_pit_future_substitution_does_not_change_value_at_d():
    n_days = 520
    cfg = CarryV3Config(z_window=252, z_min_periods=252)
    fam0 = _family("A", n_contracts=3, contango=0.01, n_days=n_days)
    fam1 = _family("B", n_contracts=3, contango=0.02, n_days=n_days)
    days = _days(n_days)
    day_d = days[400]
    labels = _labels([day_d], contract_id="A0")

    def attach(con0, con1):
        frames = {"F0": family_carry_frame(con0, cfg),
                  "F1": family_carry_frame(con1, cfg)}
        wide, rank = build_rank_frame(frames, cfg)
        return attach_carry_to_labels(labels, "F0", frames, rank, cfg)

    base = attach(fam0, fam1)
    # the base row at D must have a complete 252-day window (non-trivial PIT)
    assert np.isfinite(base["carry_z_252"].iloc[0])

    def substitute_future(contracts: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        out = {}
        for sid, df in contracts.items():
            d = df.copy()
            mask = pd.to_datetime(d["TRADEDATE"]).dt.normalize() >= pd.Timestamp(day_d)
            d.loc[mask, "CLOSE"] = d.loc[mask, "CLOSE"] * 1.5
            d.loc[mask, "OPENPOSITION"] = np.nan  # would break ranking if read
            out[sid] = d
        return out

    got = attach(substitute_future(fam0), substitute_future(fam1))
    for c in _NUMERIC:
        assert np.allclose(base[c].to_numpy(), got[c].to_numpy(), equal_nan=True), \
            f"future substitution changed {c}"
    assert base["carry_na"].iloc[0] == got["carry_na"].iloc[0]
    assert base["day"].equals(got["day"])


def test_pit_earlier_days_change_only_their_own_value():
    """A shock strictly before D must affect values at/after D but not rows that
    do not read it -- here we assert the family frame value at the shocked day
    changes while the one on the previous day does not (as-of semantics)."""
    n_days = 260
    cfg = CarryV3Config(z_window=252, z_min_periods=252)
    ff = family_carry_frame(_family(n_days=n_days), cfg)
    shock = 50  # shock day index (in the family's own frame)

    # rebuild with only the NEXT contract's CLOSE perturbed at frame-day `shock`
    c2 = {sid: df.copy() for sid, df in _family(n_days=n_days).items()}
    cand = _days(n_days)
    mask = pd.to_datetime(c2["ZZ1"]["TRADEDATE"]).dt.normalize() == cand[shock]
    c2["ZZ1"].loc[mask, "CLOSE"] *= 1.2
    ff2 = family_carry_frame(c2, cfg)

    # the shocked day's own cal_spread (F2/F1 - 1) changes ...
    assert not np.allclose(ff["cal_spread"].iloc[shock],
                           ff2["cal_spread"].iloc[shock], equal_nan=True)
    # ... and the row one day before it does not
    assert np.allclose(ff["cal_spread"].iloc[shock - 1],
                       ff2["cal_spread"].iloc[shock - 1], equal_nan=True)


# ---------------------------------------------------------------------------
# Window shift changes the value
# ---------------------------------------------------------------------------


def test_window_shift_changes_carry_z_but_not_pointwise_roll():
    n_days = 520
    contracts = _family(n_days=n_days)
    days = _days(n_days)
    labels = _labels([days[470]])
    cfg252 = CarryV3Config(z_window=252, z_min_periods=252)
    cfg60 = CarryV3Config(z_window=60, z_min_periods=60)
    a = _pipe(contracts, labels, cfg252)
    b = _pipe(contracts, labels, cfg60)
    # pointwise roll yield is window-independent ...
    assert np.allclose(a["roll_yield_ann"].to_numpy(), b["roll_yield_ann"].to_numpy(),
                       equal_nan=True)
    assert np.isfinite(a["carry_z_252"].iloc[0])
    assert np.isfinite(b["carry_z_252"].iloc[0])
    # ... but the z-score from a different window differs
    assert not np.allclose(a["carry_z_252"].to_numpy(), b["carry_z_252"].to_numpy(),
                           equal_nan=True)


# ---------------------------------------------------------------------------
# Determinism (same input -> identical output)
# ---------------------------------------------------------------------------


def test_determinism_repeat_is_byte_identical():
    contracts = _family(n_days=400)
    cfg = CarryV3Config(z_window=252, z_min_periods=252)
    f1 = family_carry_frame(contracts, cfg)
    f2 = family_carry_frame(contracts, cfg)
    assert_frame_equal(f1, f2)
    days = _days(400)
    labels = _labels(list(days[100:160]))
    t1 = _pipe(contracts, labels, cfg)
    t2 = _pipe(contracts, labels, cfg)
    assert_frame_equal(t1, t2, check_dtype=True, check_categorical=False)
    # parquet bytes are deterministic for the same frame
    assert t1[C_V3_SCHEMA].to_parquet() == t2[C_V3_SCHEMA].to_parquet()


# ---------------------------------------------------------------------------
# No label row is dropped; missing next -> carry_na
# ---------------------------------------------------------------------------


def test_no_label_rows_dropped_alignment_preserved():
    n_days = 300
    contracts = _family(n_days=n_days)
    cfg = CarryV3Config()
    days = _days(n_days)
    labels = _labels(list(days[40:80]), contract_id="ZZ0")
    out = _pipe(contracts, labels, cfg)
    assert len(out) == len(labels)
    assert out["day"].reset_index(drop=True).equals(
        labels["day"].reset_index(drop=True))
    assert (out["contract_id"] == "ZZ0").all()
    # every row has a next here -> carry_na is False and day is valid
    assert not out["carry_na"].any()
    assert out["day"].notna().all()


def test_missing_next_carry_na_true_and_nan():
    # a single-contract family has no "next" -> every C feature NaN + carry_na
    contracts = _family(n_contracts=1, n_days=100)
    cfg = CarryV3Config()
    days = _days(100)
    labels = _labels(list(days[20:40]), contract_id="ZZ0")
    out = _pipe(contracts, labels, cfg)
    assert len(out) == len(labels)  # still no drops
    assert out["carry_na"].all()
    for c in _NUMERIC:
        assert out[c].isna().all(), f"{c} should be NaN without a next"


def test_attach_missing_family_raises():
    contracts = _family(n_contracts=3)
    cfg = CarryV3Config()
    days = _days(200)
    labels = _labels([days[50]])
    with pytest.raises(ValueError, match="no carry frame"):
        attach_carry_to_labels(labels, "NOPE", {"OK": family_carry_frame(contracts, cfg)},
                               pd.DataFrame(), cfg)
