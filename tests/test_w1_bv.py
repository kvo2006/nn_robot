"""Synthetic tests for the W1 B_*/V_* pure feature module (T-20261203-09/10).

Covers: raw normalisation, PIT as-of (strictly before D), 0-drop alignment on
the grid, contract basis (exact same-day ref), no-ref families -> NaN basis,
V regime columns, byte-determinism of the parquet artefacts, coverage report.
No network, no RNG.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.w1_bv import (
    B_BASIS_COLUMNS,
    B_SCHEMA,
    V_SCHEMA,
    W1BasisConfig,
    alignment_stats,
    asof_pos,
    build_b_table,
    build_v_table,
    coverage_by_family,
    normalize_spot,
    spot_returns_frame,
)

BDAY = pd.bdate_range("2024-01-02", "2024-02-29")  # ~43 weekdays


def _spot(seed_close: float, step: float = 0.1, days=None) -> pd.DataFrame:
    days = BDAY if days is None else pd.DatetimeIndex(days)
    return pd.DataFrame({
        "TRADEDATE": days,
        "CLOSE": [seed_close + step * i for i in range(len(days))],
    })


def _grid(days=None) -> pd.DataFrame:
    days = BDAY if days is None else pd.DatetimeIndex(days)
    si = pd.DataFrame({"contract_id": "SiZ6", "day": days})
    br = pd.DataFrame({"contract_id": "BRZ7", "day": days})
    return pd.concat([si, br], ignore_index=True).sort_values(
        ["contract_id", "day"], kind="stable").reset_index(drop=True)


def _contracts(usd: pd.DataFrame) -> dict[str, pd.DataFrame]:
    # SiZ6 tracks USD at a constant 1000.0 ratio -> basis_log = ln(1000).
    return {
        "SiZ6": pd.DataFrame({
            "TRADEDATE": usd["TRADEDATE"],
            "CLOSE": (usd["CLOSE"].to_numpy() * 1000.0),
        }),
        "BRZ7": pd.DataFrame({
            "TRADEDATE": usd["TRADEDATE"],
            "CLOSE": (usd["CLOSE"].to_numpy() * 7.5),
        }),
    }


FAMILY = {"SiZ6": "Si", "BRZ7": "BR"}


# ---------------------------------------------------------------------------


def test_normalize_spot_deterministic_and_filtering():
    raw = pd.DataFrame({
        "TRADEDATE": ["2024-01-03", "2024-01-01", "2024-01-01", "2024-01-02",
                      "bad"],
        "CLOSE": [3.0, 1.0, 9.999, 0.0, np.nan],
    })
    out = normalize_spot(raw)
    assert out["TRADEDATE"].tolist() == [
        pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-03")]
    assert out["CLOSE"].tolist() == [1.0, 3.0]  # zero/NaN dropped, dup kept-first
    again = normalize_spot(raw)
    pd.testing.assert_frame_equal(out, again)


def test_asof_pos_strictly_before():
    frame = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-05"]).values
    grid = pd.to_datetime(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-06"]).values
    f = np.array(frame, dtype="datetime64[ns]").astype("int64")
    g = np.array(grid, dtype="datetime64[ns]").astype("int64")
    assert asof_pos(f, g).tolist() == [-1, 0, 1, 1, 2]


def test_spot_returns_window_pit():
    s = _spot(100.0, step=1.0)
    rf = spot_returns_frame(s, [1, 5])
    assert rf["r_1"].iloc[1] == pytest.approx(np.log(101.0 / 100.0))
    assert np.isnan(rf["r_5"].iloc[4]) and np.isfinite(rf["r_5"].iloc[5])
    s2 = s.iloc[:-2].copy()
    rf2 = spot_returns_frame(s2, [1, 5])
    pd.testing.assert_series_equal(rf["r_1"].iloc[:len(s2) - 2],
                                   rf2["r_1"].iloc[:len(s2) - 2])


def test_b_table_alignment_and_pit():
    usd = _spot(90.0)
    grid = _grid()
    spot = {"usd": usd, "sber": _spot(250.0, step=0.5)}
    b = build_b_table(grid, spot, _contracts(usd), FAMILY, W1BasisConfig())

    assert len(b) == len(grid)
    assert list(b.columns) == B_SCHEMA
    st = alignment_stats(b, grid)
    assert st["left_only"] == 0 and st["right_only"] == 0

    # day-level spot column is PIT as-of: for D=2024-01-04 the last completed
    # spot day is 2024-01-03; r_1 there = ln(c[1]/c[0]).
    d = pd.Timestamp("2024-01-04")
    row = b[(b["day"] == d) & (b["contract_id"] == "SiZ6")].iloc[0]
    usd_c = usd["CLOSE"].to_numpy(dtype=float)
    sber_c = _spot(250.0, step=0.5)["CLOSE"].to_numpy(dtype=float)
    assert row["b_usd_ret_1"] == pytest.approx(np.log(usd_c[1] / usd_c[0]))
    assert row["b_sber_ret_1"] == pytest.approx(np.log(sber_c[1] / sber_c[0]))

    # first grid day has no prior bar -> NaN
    first = b[(b["day"] == BDAY[0]) & (b["contract_id"] == "SiZ6")].iloc[0]
    assert np.isnan(first["b_usd_ret_1"])

    # basis: exact same completed day, front/reference at t < D
    assert row["b_basis_log"] == pytest.approx(np.log(1000.0))
    # return-diff with constant ratio -> front ret == ref ret -> 0
    assert row["b_basis_rd_1"] == pytest.approx(0.0, abs=1e-12)


def test_b_no_ref_family_gets_nan_basis_but_full_spot():
    usd = _spot(90.0)
    grid = _grid()
    b = build_b_table(grid, {"usd": usd}, _contracts(usd), FAMILY, W1BasisConfig())
    br = b[b["contract_id"] == "BRZ7"]
    for col in B_BASIS_COLUMNS:
        assert br[col].isna().all(), col
    # spot columns are still computed for every family (r_1 finite from day 3)
    assert br.iloc[2:]["b_usd_ret_1"].notna().all()


def test_b_missing_ref_key_is_nan_column():
    usd = _spot(90.0)
    grid = _grid()
    b = build_b_table(grid, {"usd": usd}, _contracts(usd), FAMILY, W1BasisConfig())
    assert b["b_sber_ret_1"].isna().all()
    assert len(b) == len(grid)
    assert b["b_rgbitr_ret_21"].isna().all()


def test_v_pit_alignment_and_regime():
    brn = _spot(60.0, step=0.2)
    spx = _spot(4000.0, step=5.0)
    ndx = _spot(15000.0, step=20.0)
    grid = _grid()
    v = build_v_table(grid, {"brn": brn, "spx": spx, "ndx": ndx})

    assert len(v) == len(grid)
    assert list(v.columns) == V_SCHEMA
    st = alignment_stats(v, grid)
    assert st["left_only"] == 0 and st["right_only"] == 0

    # deep day so every 21d return is finite; as-of bar idx 29 (< D idx 30)
    i = 30
    row = v[v["day"] == BDAY[i]].iloc[0]
    brn_c = brn["CLOSE"].to_numpy(dtype=float)
    spx_c = spx["CLOSE"].to_numpy(dtype=float)
    ndx_c = ndx["CLOSE"].to_numpy(dtype=float)
    assert row["v_brn_ret_1"] == pytest.approx(np.log(brn_c[29] / brn_c[28]))
    # regime: commodity = mean over available commodities (= brn only here)
    assert row["v_commodity_21"] == pytest.approx(np.log(brn_c[29] / brn_c[8]))
    eq = 0.5 * (np.log(spx_c[29] / spx_c[8]) + np.log(ndx_c[29] / ndx_c[8]))
    assert row["v_equity_21"] == pytest.approx(eq)
    assert row["v_risk_off_21"] == \
        pytest.approx(row["v_commodity_21"] - row["v_equity_21"])
    assert row["v_growth_21"] == \
        pytest.approx(np.log(ndx_c[29] / ndx_c[8]) - np.log(spx_c[29] / spx_c[8]))

    # missing symbols -> NaN columns, no drop
    v2 = build_v_table(grid, {"brn": brn})
    assert v2["v_gld_ret_1"].isna().all()
    assert len(v2) == len(grid)


def test_determinism_byte_identical():
    usd = _spot(90.0)
    grid = _grid()
    spot = {"usd": usd, "sber": _spot(250.0, step=0.5)}
    cf = _contracts(usd)
    vf = {"brn": _spot(60.0), "spx": _spot(4000.0, step=1.0)}

    def _pq(df: pd.DataFrame, schema) -> bytes:
        df = df.sort_values(["contract_id", "day"], kind="stable").reset_index(drop=True)
        buf = io.BytesIO()
        df[schema].to_parquet(buf, index=False)
        return buf.getvalue()

    b1 = _pq(build_b_table(grid, spot, cf, FAMILY, W1BasisConfig()), B_SCHEMA)
    v1 = _pq(build_v_table(grid, vf), V_SCHEMA)
    assert b1 == _pq(build_b_table(grid, spot, cf, FAMILY, W1BasisConfig()), B_SCHEMA)
    assert v1 == _pq(build_v_table(grid, vf), V_SCHEMA)


def test_coverage_report():
    usd = _spot(90.0)
    grid = _grid()
    b = build_b_table(grid, {"usd": usd}, _contracts(usd), FAMILY, W1BasisConfig())
    covered = b[B_BASIS_COLUMNS].notna().any(axis=1).to_numpy()
    cov = coverage_by_family(b, FAMILY, covered=covered)
    br = cov[cov["asset"] == "BR"].iloc[0]
    si = cov[cov["asset"] == "Si"].iloc[0]
    assert br["n_covered"] == 0          # no-reference family
    assert si["n_covered"] >= 1          # basis available after the first day
    total = cov[cov["asset"] == "TOTAL"].iloc[0]
    assert int(total["n_rows"]) == len(b)
