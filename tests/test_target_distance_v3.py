"""Tests for the F3/v1 target-distance E-block (features_v3.py) -- synthetic
fixtures only (PLAN-20261202 section 3 B5, section 12 re-check: distances in
units of sigma_ref*sqrt(H), NOT constants k/sqrt(H)).

Covers:
- golden formulas: Parkinson sigma (trailing window, strictly < the decision
  day), cost ``c_R`` on the margin (ГО) commission basis, expected move and
  TP/SL distances in units of expected move, edge_room/cost_share;
- PIT: shocks on the decision day D or after it never change the row at D; a
  shock on a completed day < D does;
- ``e_na`` semantics (missing sigma/atr/c_R -> flag, row never dropped);
- no label row is dropped and schema == E_V3_SCHEMA;
- determinism: same input -> byte-identical parquet;
- acceptance_stats mechanics (variance > 0, |corr(feature, day)| < 0.1).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from nn_robot.backtest.costs import CostModel, CostsConfig
from nn_robot.data.features_v3 import (
    E_V3_SCHEMA,
    TargetDistanceV3Config,
    acceptance_stats,
    attach_e_to_labels,
    cost_c_R,
    e_coverage_report,
    model_columns_from_acceptance,
    parkinson_sigma,
)


def _daily(highs, lows, days=None):
    n = len(highs)
    d = (pd.bdate_range("2019-01-02", periods=n) if days is None
         else pd.DatetimeIndex(pd.to_datetime(days)).normalize())
    return pd.DataFrame({
        "TRADEDATE": d,
        "OPEN": np.asarray(lows, dtype=float),
        "HIGH": np.asarray(highs, dtype=float),
        "LOW": np.asarray(lows, dtype=float),
        "CLOSE": np.asarray(highs, dtype=float) * 0.99,
        "OPENPOSITION": np.full(n, 1000.0),
    })


def _labels(day, contract="SI0", entry=100.0, sl=70.0, atr=0.02,
            k_sl=1.5, k_tp=3.0, h=7):
    return pd.DataFrame({
        "day": pd.DatetimeIndex([pd.Timestamp(day)]).normalize(),
        "contract_id": [contract],
        "entry": [entry], "sl": [sl], "atr_pct": [atr],
        "k_sl": [k_sl], "k_tp": [k_tp], "h": [h],
    })


def _base_ctx():
    """The shared synthetic inputs: D = 2019-01-08, daily rows strictly < D
    are d1(01-03)..d3(01-07) for the window=3 Parkinson estimate."""
    highs = [110.0, 115.0, 120.0, 125.0, 130.0, 135.0]
    lows = [100.0, 104.0, 108.0, 110.0, 112.0, 114.0]
    days = ["2019-01-02", "2019-01-03", "2019-01-04",
            "2019-01-07", "2019-01-08", "2019-01-09"]
    lake = {"SI0": _daily(highs, lows, days)}
    micro_rv_ma = {("SI0", pd.Timestamp("2019-01-08").normalize()): 0.0045}
    family_params = {"Si": (1.0, 3.88, 0.1507)}
    family_of = {"SI0": "Si"}
    cost_model = CostModel(CostsConfig(commission_basis="margin"))
    cfg = TargetDistanceV3Config(parkinson_window=3)
    return (lake, micro_rv_ma, family_params, family_of, cost_model, cfg)


def _ref_parkinson(highs, lows, window=3):
    """Independent Parkinson recomputation over the last ``window`` rows."""
    hl = np.log(np.asarray(highs, dtype=float) / np.asarray(lows, dtype=float))
    return float(np.sqrt(np.mean(hl[-window:] ** 2) / (4.0 * math.log(2.0))))


def test_parkinson_sigma_golden_and_pit():
    lake, _, _, _, _, cfg = _base_ctx()
    d = pd.Timestamp("2019-01-08").normalize()
    highs = [110.0, 115.0, 120.0, 125.0, 130.0, 135.0]
    lows = [100.0, 104.0, 108.0, 110.0, 112.0, 114.0]
    # rows strictly < D are the first 4; window=3 keeps d1..d3
    expected = _ref_parkinson(highs[1:4], lows[1:4])
    sig = parkinson_sigma(lake["SI0"], d, cfg.parkinson_window)
    assert sig == pytest.approx(expected, abs=1e-12)

    # PIT: a shock on D itself or after D must not change the estimate
    dfD = lake["SI0"].copy()
    h = dfD["HIGH"].to_numpy(dtype=float).copy()
    h[4] = 999.0  # day-D high
    dfD["HIGH"] = h
    assert parkinson_sigma(dfD, d, 3) == pytest.approx(expected, abs=1e-12)
    dfF = lake["SI0"].copy()
    dfF = pd.concat([dfF, _daily([200.0], [50.0], ["2019-01-10"])],
                    ignore_index=True)
    assert parkinson_sigma(dfF, d, 3) == pytest.approx(expected, abs=1e-12)

    # a shock on a completed day < D DOES change the estimate
    df2 = lake["SI0"].copy()
    h2 = df2["HIGH"].to_numpy(dtype=float).copy()
    h2[2] = 999.0  # day d2 < D
    df2["HIGH"] = h2
    assert parkinson_sigma(df2, d, 3) != pytest.approx(expected)


def test_cost_c_R_golden_on_margin_basis():
    cm = CostModel(CostsConfig(commission_basis="margin"))
    c = cost_c_R(cm, mpp=1.0, buy_sell_fee=3.88, go_ratio=0.1507,
                 entry=100.0, sl=70.0, daily_turnover=5_000_000.0)
    # independently: notional=100, margin=15.07, commission/side=15.07*0.04%,
    # exchange/side=3.88, slippage round=100*12bps; risk=sl_dist*1=30
    comm_side = 15.07 * 0.04 / 100.0
    cash_round = 2.0 * (comm_side + 3.88)
    full_round = cash_round + 100.0 * (2.0 + 10.0) / 10000.0
    assert c == pytest.approx(full_round / 30.0, abs=1e-12)
    # margin basis is NOT the notional basis (higher turnover would miss the point):
    # re-run under margin is strictly smaller than the notional-based c_R
    cm_n = CostModel(CostsConfig(commission_basis="notional"))
    c_n = cost_c_R(cm_n, 1.0, 3.88, 0.1507, 100.0, 70.0, 5_000_000.0)
    assert c < c_n


def test_attach_e_golden_distances():
    lake, micro_rv_ma, family_params, family_of, cost_model, cfg = _base_ctx()
    labels = _labels("2019-01-08")
    out = attach_e_to_labels(labels, lake, micro_rv_ma, family_params,
                             family_of, cost_model, cfg)
    assert len(out) == 1  # no drop
    assert list(out.columns) == E_V3_SCHEMA
    r = out.iloc[0]

    highs = [110.0, 115.0, 120.0, 125.0, 130.0, 135.0]
    lows = [100.0, 104.0, 108.0, 110.0, 112.0, 114.0]
    sig_park = _ref_parkinson(highs[1:4], lows[1:4])
    sig_rv = math.sqrt(0.0045)
    assert r["e_sigma_ref_park"] == pytest.approx(sig_park, abs=1e-12)
    assert r["e_sigma_ref_rv"] == pytest.approx(sig_rv, abs=1e-12)

    exp_park = sig_park * math.sqrt(7.0)
    exp_rv = sig_rv * math.sqrt(7.0)
    assert r["e_expected_park"] == pytest.approx(exp_park, abs=1e-12)
    assert r["e_expected_rv"] == pytest.approx(exp_rv, abs=1e-12)
    assert r["e_tp_over_exp_park"] == pytest.approx(3.0 * 0.02 / exp_park, abs=1e-9)
    assert r["e_sl_over_exp_park"] == pytest.approx(1.5 * 0.02 / exp_park, abs=1e-9)
    assert r["e_tp_over_exp_rv"] == pytest.approx(3.0 * 0.02 / exp_rv, abs=1e-9)
    assert r["e_sl_over_exp_rv"] == pytest.approx(1.5 * 0.02 / exp_rv, abs=1e-9)

    # costs: entry=100, sl=70 -> risk 30 RUB; k_tp/k_sl = 2.0
    cm = CostModel(CostsConfig(commission_basis="margin"))
    c_R = cost_c_R(cm, 1.0, 3.88, 0.1507, 100.0, 70.0, 5_000_000.0)
    assert r["e_c_R"] == pytest.approx(c_R, abs=1e-12)
    assert r["e_edge_room_R"] == pytest.approx(2.0 - 1.0 - c_R, abs=1e-12)
    assert r["e_cost_share"] == pytest.approx(c_R / 2.0, abs=1e-12)
    assert r["e_na"] == False  # noqa: E712


def test_attach_e_pit_future_shock_does_not_change():
    lake, micro_rv_ma, family_params, family_of, cost_model, cfg = _base_ctx()
    labels = _labels("2019-01-08")
    base = attach_e_to_labels(labels, lake, micro_rv_ma, family_params,
                              family_of, cost_model, cfg)

    # shock the day-D bar (row index 4) -> sigma unchanged (strictly < D)
    lake2 = {"SI0": _daily([110.0, 115.0, 120.0, 125.0, 500.0, 135.0],
                           [100.0, 104.0, 108.0, 110.0, 112.0, 114.0],
                           ["2019-01-02", "2019-01-03", "2019-01-04",
                            "2019-01-07", "2019-01-08", "2019-01-09"])}
    out2 = attach_e_to_labels(labels, lake2, micro_rv_ma, family_params,
                              family_of, cost_model, cfg)
    assert out2["e_sigma_ref_park"].iloc[0] == base["e_sigma_ref_park"].iloc[0]

    # unknown (missing) micro key -> rv sigma NaN but park sigma still present
    out3 = attach_e_to_labels(labels, lake, {}, family_params,
                              family_of, cost_model, cfg)
    assert math.isnan(out3["e_sigma_ref_rv"].iloc[0])
    assert not math.isnan(out3["e_sigma_ref_park"].iloc[0])


def test_attach_e_na_flag_never_drops():
    lake, micro_rv_ma, family_params, family_of, cost_model, cfg = _base_ctx()
    # a label on a day with no prior daily rows + a label with NaN atr_pct
    labels = pd.DataFrame({
        "day": pd.DatetimeIndex([
            pd.Timestamp("2019-01-08"),  # normal
            pd.Timestamp("2019-01-02"),  # no prior rows -> park NaN
            pd.Timestamp("2019-01-08"),  # NaN atr
        ]).normalize(),
        "contract_id": ["SI0", "SI0", "SI0"],
        "entry": [100.0, 100.0, 100.0], "sl": [70.0, 70.0, 70.0],
        "atr_pct": [0.02, 0.02, np.nan],
        "k_sl": [1.5, 1.5, 1.5], "k_tp": [3.0, 3.0, 3.0], "h": [7.0, 7.0, 7.0],
    })
    out = attach_e_to_labels(labels, lake, micro_rv_ma, family_params,
                             family_of, cost_model, cfg)
    assert len(out) == 3  # no drops
    assert out["e_na"].tolist() == [False, True, True]
    assert math.isnan(out["e_expected_park"].iloc[1])
    assert math.isnan(out["e_tp_over_exp_park"].iloc[2])


def test_determinism_repeat_is_byte_identical():
    lake, micro_rv_ma, family_params, family_of, cost_model, cfg = _base_ctx()
    labels = _labels("2019-01-08")
    t1 = attach_e_to_labels(labels, lake, micro_rv_ma, family_params,
                            family_of, cost_model, cfg)
    t2 = attach_e_to_labels(labels, lake, micro_rv_ma, family_params,
                            family_of, cost_model, cfg)
    assert_frame_equal(t1, t2)
    assert t1[E_V3_SCHEMA].to_parquet() == t2[E_V3_SCHEMA].to_parquet()


def test_acceptance_stats_gate_and_reasons():
    n = 120
    t = pd.date_range("2019-01-02", periods=n, freq="B")
    table = pd.DataFrame({
        "contract_id": ["SI0"] * n,
        "day": t,
        "e_varying": np.arange(n, dtype=float) % 7,
        "e_constant": np.ones(n, dtype=float),
        "e_allnan": np.full(n, np.nan),
        "e_na": np.zeros(n, dtype=bool),
    })
    acc = acceptance_stats(table, ["e_varying", "e_constant", "e_allnan"])
    by = {r["column"]: r for r in acc.to_dict("records")}
    # varying feature: variance > 0 and |corr(day)| < 0.1 (staircase, no trend)
    assert by["e_varying"]["variance"] > 0
    assert abs(by["e_varying"]["corr_day"]) < 0.1
    assert by["e_varying"]["gate"] == "pass" and by["e_varying"]["reason"] == ""
    # constant / all-NaN fail with the documented screen reasons
    assert by["e_constant"]["variance"] == pytest.approx(0.0)
    assert by["e_constant"]["gate"] == "fail" and by["e_constant"]["reason"] == "constant"
    assert math.isnan(by["e_allnan"]["variance"])
    assert by["e_allnan"]["gate"] == "fail" and by["e_allnan"]["reason"] == "no_data"
    # model subset is exactly the passing column(s), deterministic in schema order
    assert model_columns_from_acceptance(acc) == ["e_varying"]
    assert model_columns_from_acceptance(acc) == model_columns_from_acceptance(
        acceptance_stats(table, ["e_varying", "e_constant", "e_allnan"]))
    # raw columns keep living in the frame (acceptance never drops)
    assert {"e_varying", "e_constant", "e_allnan"} <= set(table.columns)


def test_acceptance_stats_time_trend_and_collinear():
    n = 120
    t = pd.date_range("2019-01-02", periods=n, freq="B")
    idx = np.arange(n, dtype=float)
    table = pd.DataFrame({
        "contract_id": ["SI0"] * n,
        "day": t,
        "e_sig": idx % 7,           # stationary staircase -> pass
        "e_trend": idx,             # monotone in day -> time_trend
        "e_cr": idx.copy(),         # collinear cost transform of e_trend
    })
    acc = acceptance_stats(table, ["e_sig", "e_trend", "e_cr"],
                           collinear_columns=("e_cr",))
    by = {r["column"]: r for r in acc.to_dict("records")}
    assert by["e_sig"]["gate"] == "pass" and by["e_sig"]["reason"] == ""
    assert by["e_trend"]["gate"] == "fail" and by["e_trend"]["reason"] == "time_trend"
    assert abs(by["e_trend"]["corr_day"]) > 0.9
    assert by["e_cr"]["collinear_with_c_R"]  # flagged, excluded from model set
    acc2 = acceptance_stats(table, ["e_sig", "e_trend", "e_cr"],
                            collinear_columns=("e_cr",))
    assert model_columns_from_acceptance(acc2) == ["e_sig"]
    assert model_columns_from_acceptance(acc) == ["e_sig"]


def test_e_model_columns_excludes_c_r_collinear_and_keeps_raw():
    lake, micro_rv_ma, family_params, family_of, cost_model, cfg = _base_ctx()
    labels = pd.DataFrame({
        "day": pd.DatetimeIndex([
            pd.Timestamp("2019-01-02"), pd.Timestamp("2019-01-03"),
            pd.Timestamp("2019-01-04"), pd.Timestamp("2019-01-07"),
            pd.Timestamp("2019-01-08")]).normalize(),
        "contract_id": ["SI0"] * 5,
        "entry": [100.0] * 5, "sl": [70.0] * 5, "atr_pct": [0.02] * 5,
        "k_sl": [1.5] * 5, "k_tp": [3.0] * 5, "h": [7.0] * 5,
    })
    out = attach_e_to_labels(labels, lake, micro_rv_ma, family_params,
                             family_of, cost_model, cfg)
    # raw columns are preserved in the artifact (even the collinear cost ones)
    assert {"e_c_R", "e_edge_room_R", "e_cost_share"} <= set(out.columns)
    coll = ("e_c_R", "e_edge_room_R", "e_cost_share")
    acc = acceptance_stats(out, E_V3_SCHEMA, collinear_columns=coll)
    by = {r["column"]: r for r in acc.to_dict("records")}
    for c in coll:
        assert by[c]["collinear_with_c_R"]
    model_cols = model_columns_from_acceptance(acc)
    assert set(coll).isdisjoint(model_cols)
    # model subset is deterministic across identical calls
    assert model_cols == model_columns_from_acceptance(
        acceptance_stats(out, E_V3_SCHEMA, collinear_columns=coll))


def test_e_coverage_report_totals():
    etable = pd.DataFrame({
        "contract_id": ["SI0", "SI0", "CR0", "CR0", "CR0"],
        "day": pd.to_datetime(["2019-01-02"] * 5),
        "e_na": [False, False, True, True, True],
    })
    cov = e_coverage_report(etable, {"SI0": "Si", "CR0": "CR"})
    by = {r["asset"]: r for r in cov.to_dict("records")}
    assert by["Si"]["n_rows"] == 2 and by["Si"]["n_covered"] == 2
    assert by["CR"]["n_rows"] == 3 and by["CR"]["n_covered"] == 0
    total = by["TOTAL"]
    assert total["n_rows"] == 5 and total["n_covered"] == 2
    assert total["coverage"] == pytest.approx(2.0 / 5.0)
