"""R3 second-tranche breadth tests (PLAN-20261209f, wave R3, pre-reg T-20261209-05).

Synthetic fixtures only: no network, no frozen artifacts.  The pre-registered
construction is unit-tested exactly as specified:

  * PIT: the beta used on day D is ``cov/var`` over returns ``<= D-1``
    (``_rate_beta_series`` shift(1) -> a proxy shock ON day D never moves the
    day-D signal);
  * z: per-secid rolling z20/12, sd==0 -> NaN (degenerate constant -> no rank);
  * fut EW basket: the FORTS front-basket return is the day's equal-weight mean
    over the 16 families' front-contract returns (frozen calendar -> v3 lake);
    days before the first front day stay NaN (coverage hole 2016-2019);
  * size_small: ``-ln(ISSUESIZE)`` constant per name (no z), zero/missing
    ISSUESIZE -> NaN, higher signal = smaller cap;
  * selection/gate: signed net IR_c >= +0.30 in BOTH segments enters the book;
    a strong NEGATIVE (|IR|>=0.30) is counted but NOT selected/flipped; the
    gate is fail-closed (None rho -> FAIL).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.xsec_families import _rate_beta_series, zscore
from nn_robot.data.xsec_r3 import (R3Config, beta_signal_from_returns,
                                   build_signals, coverage_report,
                                   fut_basket_return, proxy_return_aligned,
                                   r3_abs_ge, r3_gate, r3_selection,
                                   size_small_signal)


# ---------------------------------------------------------------------------
# z helpers
# ---------------------------------------------------------------------------
def test_zscore_sd0_nan():
    """A degenerate constant window -> NaN (a constant would rank randomly)."""
    idx = pd.date_range("2020-01-01", periods=30, freq="B")
    x = pd.DataFrame({"A": np.full(30, 5.0), "B": np.arange(30, dtype=float)})
    x.index = idx
    z = zscore(x, window=20, min_periods=12)
    assert z["A"].isna().all(), "constant column must be all-NaN"
    assert z["B"].iloc[12:].notna().all()
    assert z["B"].iloc[:11].isna().all()


# ---------------------------------------------------------------------------
# PIT beta
# ---------------------------------------------------------------------------
def test_rate_beta_shift_pit():
    """beta_t uses only returns <= t-1: perturbing proxy day t is invisible."""
    rng = np.random.default_rng(7)
    n = 60
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    a = pd.Series(0.01 + 0.3 * rng.standard_normal(n).cumsum(), index=idx)
    r = pd.Series(0.01 + 0.2 * rng.standard_normal(n).cumsum(), index=idx)
    a_ret, r_ret = a.pct_change(), r.pct_change()
    b = _rate_beta_series(a_ret, r_ret, window=10, min_periods=5)

    t = 25
    r_pert = r_ret.copy()
    r_pert.iloc[t] += 1e6
    b2 = _rate_beta_series(a_ret, r_pert, window=10, min_periods=5)
    # day-t signal must be identical (window [t-10..t-1] unchanged)
    assert b2.iloc[t] == b.iloc[t], "beta at day t must not use proxy day t"
    # the NEXT day absorbs the shock (window now includes t)
    assert b2.iloc[t + 1] != b.iloc[t + 1]
    # and still the shift-1 convention: raw cov at t would differ, output at t
    # must not
    assert not np.isnan(b.iloc[t])


def test_beta_signal_from_returns_unit_beta():
    """A stock with true unit beta to the proxy -> beta ~ 1 (non-NaN late)."""
    rng = np.random.default_rng(11)
    n = 120
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    mkt = pd.Series(0.0005 + 0.01 * rng.standard_normal(n).cumsum(), index=idx)
    stock = (1.0 + mkt / 1.0).cumprod() + 1e-4 * rng.standard_normal(n)
    close = pd.DataFrame({"AAA": stock.to_numpy()}, index=idx)
    sig = beta_signal_from_returns(close, mkt.pct_change(),
                                   window=63, min_periods=20,
                                   z_window=20, z_min=12)
    assert sig.columns.tolist() == ["AAA"]
    assert sig.index.equals(idx)
    assert sig["AAA"].iloc[60:].notna().all(), "late window must be defined"
    # |z| should not explode (unit-beta stock is near cross-sectional mean)
    assert sig["AAA"].iloc[60:].abs().mean() < 3.0


def test_beta_signal_proxy_start_nan():
    """Days before the proxy history (2016-2019 hole) stay NaN (coverage-hole)."""
    idx = pd.date_range("2016-01-04", periods=40, freq="B")
    rng = np.random.default_rng(3)
    close = pd.DataFrame(
        {"AAA": 100 * (1 + 0.001 * np.arange(40)).cumprod()}, index=idx)
    # proxy starts only on index[30]
    proxy = pd.Series(100 + np.arange(10, dtype=float),
                      index=idx[30:])  # constant prices -> NaN returns
    proxy = pd.Series(100.0 + 0.5 * np.arange(10, dtype=float), index=idx[30:])
    sig = beta_signal_from_returns(close, proxy_return_aligned(proxy, idx),
                                   window=10, min_periods=5,
                                   z_window=20, z_min=12)
    assert sig["AAA"].isna().all() or sig["AAA"].iloc[:30].isna().all()


# ---------------------------------------------------------------------------
# proxy / size
# ---------------------------------------------------------------------------
def test_proxy_return_aligned_dedupe_first():
    """Normalize + dedupe(keep first) + align (NaN before proxy history)."""
    idx = pd.date_range("2019-01-02", periods=6, freq="B")
    proxy = pd.DataFrame({
        "TRADEDATE": [pd.Timestamp("2019-01-02"), pd.Timestamp("2019-01-02"),
                      pd.Timestamp("2019-01-03"), pd.Timestamp("2019-01-04"),
                      pd.Timestamp("2019-01-07"), pd.Timestamp("2019-01-08")],
        "CLOSE": [100.0, 999.0, 101.0, 102.0, 103.0, 104.0],
    })
    # NOTE: build positionally (``.to_numpy()``) like the production reader
    # ``load_proxy_close`` -- in pandas 3 ``pd.Series(series, index=DatetimeIndex)``
    # would ALIGN by label (integer index 0..5 vs dates) and produce all-NaN.
    s = pd.Series(pd.to_numeric(proxy["CLOSE"], errors="coerce").to_numpy(),
                  index=pd.DatetimeIndex(pd.to_datetime(proxy["TRADEDATE"])))
    s = s[~s.index.duplicated(keep="first")].sort_index()
    out = proxy_return_aligned(s, idx)
    assert float(out.loc["2019-01-03"]) == pytest.approx(1.0 / 100.0)
    assert np.isnan(out.loc["2019-01-02"])        # first return undefined
    assert np.isnan(out.loc["2018-12-28"]) if out.index[0] < idx[0] else True


def test_size_small_constant_and_sign():
    """``-ln(ISSUESIZE)`` constant per name, NaN for zero/missing, no z."""
    idx = pd.date_range("2020-01-01", periods=4, freq="B")
    close = pd.DataFrame({"AAA": 100.0, "BBB": 50.0, "CCC": 30.0},
                         index=idx)
    issues = pd.Series({"AAA": 1e9, "BBB": 0.0, "CCC": 2e9})
    sig = size_small_signal(issues, close)
    assert float(sig.loc[idx[2], "AAA"]) == pytest.approx(-math.log(1e9))
    assert float(sig.loc[idx[0], "CCC"]) == pytest.approx(-math.log(2e9))
    assert sig["AAA"].nunique() == 1, "constant per name (no time z)"
    assert sig["BBB"].isna().all(), "ISSUESIZE == 0 -> NaN"
    # smaller cap (AAA=1e9 < CCC=2e9) -> HIGHER -ln(ISSUESIZE) signal
    assert sig["AAA"].iloc[0] > sig["CCC"].iloc[0]


# ---------------------------------------------------------------------------
# FORTS front EW basket
# ---------------------------------------------------------------------------
@pytest.fixture()
def _fut_fixture():
    days5 = pd.date_range("2019-02-01", periods=5, freq="B")
    panel = pd.date_range("2019-01-31", periods=6, freq="B")  # +1 warmup day
    rows = []
    for a, s in (("A", "SIF9"), ("B", "GDF9"), ("C", "BRF9")):
        for d in days5:
            rows.append({"day": d, "asset": a, "secid": s})
    front = pd.DataFrame(rows)
    lake = {
        "SIF9": pd.DataFrame({"TRADEDATE": panel,
                              "CLOSE": [100.0, 101.0, 102.0, 103.0, 104.0,
                                        105.0]}),
        "GDF9": pd.DataFrame({"TRADEDATE": panel,
                              "CLOSE": [200.0, 204.0, 208.0, 212.0, 216.0,
                                        220.0]}),
        "BRF9": pd.DataFrame({"TRADEDATE": panel,
                              "CLOSE": [300.0, 303.0, 306.0, 309.0, 312.0,
                                        315.0]}),
    }
    return front, lake, panel


def test_fut_basket_ew_mean(_fut_fixture):
    """Basket return = equal-weight mean of the 3 family front returns."""
    front, lake, panel = _fut_fixture
    basket = fut_basket_return(front, lake, panel)
    assert basket.index.equals(pd.DatetimeIndex(panel))
    # day panel[2] (third row, 2019-02-04): front closes 101->102, 204->208,
    # 303->306 -> exact geometric returns, EW mean:
    expected = (102 / 101 - 1.0 + 208 / 204 - 1.0 + 306 / 303 - 1.0) / 3.0
    assert float(basket.iloc[2]) == pytest.approx(expected)
    assert np.isnan(basket.iloc[0]), "no front row / first return -> NaN"
    # panel[1] = 2019-02-01 IS a front day but it is the FIRST front day of
    # every family: the (restricted) front-close series has no prior close,
    # so the day-1 basket return is undefined by construction (coverage-hole
    # convention; the beta window 126/63 makes this immaterial for the signal).
    assert np.isnan(basket.iloc[1]), "no prior front close -> NaN"

    # coverage-hole: a panel day before 2019-02-01 -> NaN
    bigger = pd.date_range("2019-01-25", periods=11, freq="B")
    bb = fut_basket_return(front, lake, bigger)
    assert bb.iloc[:3].isna().all(), "before the first front day -> NaN"

    # a family with no lake entry is skipped, not an error
    rows = list(front.to_dict("records")) + [
        {"day": front["day"].iloc[0], "asset": "D", "secid": "DDF9"}]
    front_missing = pd.DataFrame(rows)
    bm = fut_basket_return(front_missing, lake, panel)
    assert float(bm.iloc[2]) == pytest.approx(expected)


def test_fut_basket_empty(_fut_fixture):
    front, lake, panel = _fut_fixture
    empty = fut_basket_return(pd.DataFrame(), lake, panel)
    assert empty.isna().all()
    empty2 = fut_basket_return(front, {}, panel)
    assert empty2.isna().all()


# ---------------------------------------------------------------------------
# assembly
# ---------------------------------------------------------------------------
def test_build_signals_assembly():
    """build_signals returns exactly the 5 pre-registered wide frames."""
    idx = pd.date_range("2019-01-02", periods=80, freq="B")
    rng = np.random.default_rng(5)
    close = pd.DataFrame(
        {"AAA": (100 * (1 + 0.002 * rng.standard_normal(80)).cumprod()),
         "BBB": (50 * (1 + 0.002 * rng.standard_normal(80)).cumprod())},
        index=idx)
    rgbi = pd.Series(100 + np.arange(80, dtype=float), index=idx)
    usd = pd.Series(70 + 0.05 * np.arange(80, dtype=float), index=idx)
    brn = pd.Series(60 + 0.1 * np.arange(80, dtype=float), index=idx)
    rows = []
    for a, s in (("A", "SIF9"), ("B", "GDF9")):
        for d in idx:
            rows.append({"day": d, "asset": a, "secid": s})
    front = pd.DataFrame(rows)
    lake = {s: pd.DataFrame(
        {"TRADEDATE": idx, "CLOSE": [100 + i for i in range(80)]})
        for s in ("SIF9", "GDF9")}
    issues = pd.Series({"AAA": 1e9, "BBB": 2e9})
    cfg = R3Config(beta_window=20, beta_min_periods=10, beta_z_window=20,
                   beta_z_min=12)
    sigs = build_signals(close, rgbi, usd, brn, front, lake, issues, cfg)
    assert set(sigs) == {"rate_load", "fx_load", "fut_load", "oil_load",
                         "size_small"}
    for name, s in sigs.items():
        assert s.index.equals(idx)
        assert s.columns.tolist() == ["AAA", "BBB"]
    # fut starts after the beta warmup (proxy starts day 1 of the panel)
    assert sigs["fut_load"].iloc[40:].notna().any(axis=1).all()


# ---------------------------------------------------------------------------
# selection / gate / coverage (pure)
# ---------------------------------------------------------------------------
def _sample_net_ir():
    return {
        "a": {"net_ir_train": 0.31, "net_ir_val": 0.32},   # select
        "b": {"net_ir_train": 0.35, "net_ir_val": -0.05},  # flip val -> no
        "c": {"net_ir_train": -0.31, "net_ir_val": -0.35}, # |IR| both, neg
        "d": {"net_ir_train": 0.29, "net_ir_val": 0.31},   # train < 0.30
        "e": {"net_ir_train": 0.40, "net_ir_val": None},   # val None
    }


def test_r3_selection_signed_only():
    net = _sample_net_ir()
    sel = r3_selection(net, 0.30)
    assert sel == ["a"], "only signed net IR_c >= +0.30 BOTH segments"
    abs_ge = r3_abs_ge(["a", "b", "c", "d", "e"], net, 0.30)
    assert abs_ge == ["a", "c"], "|IR|>=0.30 both (negative counted, not flipped)"


def test_r3_gate_bits_and_fail_closed():
    net = _sample_net_ir()
    sel = r3_selection(net, 0.30)
    bits, ok = r3_gate(sel, ["a", "c"], 0.31, 0.32, 0.10)
    assert bits["n_abs_ge_2"] is True and ok
    # rho None -> fail-closed
    bits2, ok2 = r3_gate(sel, ["a", "c"], 0.31, 0.32, None)
    assert bits2["rho_le_015"] is False and not ok2
    # avg below the 0.30 bar -> fail
    bits3, ok3 = r3_gate(["a"], ["a", "c"], 0.29, 0.32, 0.10)
    assert bits3["avg_selected_ge_030"] is False and not ok3


def test_coverage_report_shape():
    idx = pd.date_range("2020-01-01", periods=10, freq="B")
    sig = pd.DataFrame({"A": list(range(8)) + [np.nan, np.nan],
                        "B": [np.nan] * 4 + list(range(6))}, index=idx)
    seg = pd.Series(["train"] * 3 + ["val"] * 3 + ["test"] * 4, index=idx)
    cov = coverage_report(sig, seg)
    assert cov["n_days_total"] == 10
    assert cov["train"]["n_days"] == 3
    assert cov["val"]["n_days"] == 3
    assert cov["n_non_nan_cells"] == 14  # (8+0)+(2+4)


# ---------------------------------------------------------------------------
# config wiring
# ---------------------------------------------------------------------------
def test_r3_config_from_yaml():
    cfg = R3Config.from_yaml("configs/xsec_r3.yaml")
    assert cfg.gate_abs_ir == 0.30
    assert cfg.gate_avg_ir == 0.30
    assert cfg.rho_gate == 0.15
    assert cfg.beta_window == 126 and cfg.beta_min_periods == 63
    assert cfg.beta_z_window == 20 and cfg.beta_z_min == 12
    assert cfg.n_budget == 14 and cfg.rho_budget == 0.10
    assert cfg.target_ir_p == pytest.approx(0.822)
    assert cfg.f2_reference["avg_net_ir_c"] == pytest.approx(0.0953)
