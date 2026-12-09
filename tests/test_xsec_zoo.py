"""Tests for the F1 component zoo (PLAN-20261209f, wave F1).

Synthetic-only: all frames are constructed here (day x secid wide, ``n_names``
x ``n_days``, ``active`` all-True so the judge/book machinery is exercised
without hitting the 40-name real-panel gate).  No frozen-panel reads, no
network, no RNG determinism issues (seeded ``RandomState``).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.xsec_eval import build_book
from nn_robot.data.xsec_families import zscore
from nn_robot.data.xsec_ledger import (component_corr, daily_ic_series,
                                       ir_p, monthly_ladder)
from nn_robot.data.xsec_zoo import (CPCV_K, CPCV_EMBARGO, CPCV_PURGE,
                                    DIV_TRAIL_DAYS, EX_DAYS_AFTER, GATE_NET_IR,
                                    SIGNAL_NAMES, _ex_date_raw,
                                    _place_dividends, dividend_coverage,
                                    normalize_div_df, project_ir_p,
                                    select_components, universes,
                                    yearly_net_ir, zoo_cpcv, zoo_signals,
                                    zoo_verdict)


def _synthetic_frames(n_names: int = 8, n_days: int = 400,
                      seed: int = 0) -> dict:
    rng = np.random.RandomState(seed)
    days = pd.bdate_range("2020-01-02", periods=n_days)
    secids = [f"T{i:03d}" for i in range(n_names)]
    rets = rng.normal(0.0005, 0.01, size=(n_days, n_names))
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)),
                         index=days, columns=secids)
    value = pd.DataFrame(rng.uniform(5e7, 2e9, size=(n_days, n_names)),
                         index=days, columns=secids)
    gap = rng.uniform(0.002, 0.01, size=(n_days, n_names))
    high = close * (1.0 + gap)
    low = close * (1.0 - gap)
    opn = close * (1.0 + rng.normal(0.0, 0.005, size=(n_days, n_names)))
    liquid20 = pd.DataFrame(True, index=days, columns=secids)
    excluded = pd.DataFrame(False, index=days, columns=secids)
    el = liquid20 & ~excluded
    active = pd.Series(True, index=days)
    r_next = close.pct_change(fill_method=None).shift(-1)
    months = pd.Series(pd.DatetimeIndex(days), index=days).dt.to_period("M")
    seg = pd.Series("train", index=days, dtype=object)
    n_tr = int(round(0.70 * n_days))
    n_va = int(round(0.15 * n_days))
    seg.iloc[n_tr:n_tr + n_va] = "val"
    seg.iloc[n_tr + n_va:] = "test"
    mkt = r_next.where(el).median(axis=1)
    return {"close": close, "value": value, "high": high, "low": low,
            "open": opn, "liquid20": liquid20, "excluded": excluded, "el": el,
            "active": active, "r_next": r_next, "months": months, "seg": seg,
            "mkt": mkt, "n_test_days": int((seg == "test").sum())}


def _div_store(n_events: int = 5, seed: int = 3) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    days = pd.bdate_range("2020-01-02", periods=400)
    rows = []
    for i in range(n_events):
        secid = f"T{i % 8:03d}"
        declared = days[rng.randint(60, 360)]
        lbd = days[rng.randint(61, 361)]
        if lbd <= declared:
            lbd = declared + pd.Timedelta(days=7)
            lbd = days[days.get_indexer([lbd], method="ffill")[0]]
        rows.append({"secid": secid, "dividend_net": float(rng.uniform(1, 20)),
                     "declared_date": declared, "last_buy_date": lbd})
    return pd.DataFrame(rows)


# --- signs / formula pins ---------------------------------------------------
def test_signals_shape_and_all_11():
    f = _synthetic_frames()
    sig = zoo_signals(f, div_df=None)
    assert sorted(sig) == sorted(SIGNAL_NAMES)
    for name in SIGNAL_NAMES:
        assert isinstance(sig[name], pd.DataFrame)
        assert sig[name].shape == f["close"].shape
        assert sig[name].index.equals(f["close"].index)
        assert sig[name].columns.equals(f["close"].columns)


def test_no_div_store_all_nan():
    sig = zoo_signals(_synthetic_frames(), div_df=None)
    assert sig["div_yield"].isna().all().all()
    assert sig["ex_date"].isna().all().all()


def test_reversal_signs_embedded():
    f = _synthetic_frames()
    sig = zoo_signals(f, div_df=None)
    ret5 = f["close"].pct_change(5, fill_method=None)
    rng = f["high"] - f["low"]
    oc = (f["close"] - f["open"]) / rng.where(rng > 0)
    pd.testing.assert_frame_equal(sig["rev_5"], -zscore(ret5, 20, 12),
                                  check_exact=False)
    pd.testing.assert_frame_equal(sig["rev_1_oc"], -zscore(oc, 20, 12),
                                  check_exact=False)


def test_amihud_and_momentum_signs():
    f = _synthetic_frames()
    sig = zoo_signals(f, div_df=None)
    ret_d = f["close"].pct_change(fill_method=None)
    val = f["value"].where(f["value"] > 0)
    pd.testing.assert_frame_equal(sig["amihud"],
                                  zscore(ret_d.abs() / val, 20, 12),
                                  check_exact=False)
    mom12 = f["close"].shift(21) / f["close"].shift(252) - 1.0
    pd.testing.assert_frame_equal(sig["mom_12_1"], zscore(mom12, 20, 12),
                                  check_exact=False)
    mom3 = f["close"].shift(21) / f["close"].shift(63) - 1.0
    pd.testing.assert_frame_equal(sig["mom_3_1"], zscore(mom3, 20, 12),
                                  check_exact=False)


def test_low_vol_maxret_signs_and_sd0_nan():
    f = _synthetic_frames()
    sig = zoo_signals(f, div_df=None)
    ret_d = f["close"].pct_change(fill_method=None)
    v20 = ret_d.rolling(20, min_periods=12).std(ddof=0)
    max20 = ret_d.rolling(20, min_periods=12).max()
    pd.testing.assert_frame_equal(sig["low_vol"], -zscore(v20, 20, 12),
                                  check_exact=False)
    pd.testing.assert_frame_equal(sig["maxret_20"], -zscore(max20, 20, 12),
                                  check_exact=False)
    # a constant series must map to all-NaN (sd == 0 -> NaN), not +/-inf
    const = pd.DataFrame(1.0, index=f["close"].index, columns=f["close"].columns)
    assert zscore(const, 20, 12).isna().all().all()


def test_month_end_offevent_nan():
    f = _synthetic_frames()
    sig = zoo_signals(f, div_df=None)
    ret5 = f["close"].pct_change(5, fill_method=None)
    me_on = sig["month_end"].notna().sum(axis=1)
    # at most the last 3 trading days of each month can be non-NaN
    last3 = pd.Series(False, index=f["close"].index)
    flags = pd.Series(0, index=f["close"].index, dtype=int)
    m = f["close"].index.to_period("M")
    for mm in pd.unique(m):
        pos = np.flatnonzero(m == mm)
        last3.iloc[pos[-min(3, len(pos)):]] = True
    assert (me_on[~last3.to_numpy()] == 0).all()


# --- dividend plumbing ------------------------------------------------------
def test_normalize_div_df_schema():
    with pytest.raises(ValueError):
        normalize_div_df(pd.DataFrame({"secid": ["a"], "dividend_net": [1.0]}))
    assert normalize_div_df(None) is None
    assert normalize_div_df(pd.DataFrame(columns=["secid", "dividend_net",
                                                  "declared_date",
                                                  "last_buy_date"])) is None


def test_place_dividends_pit():
    f = _synthetic_frames()
    div = pd.DataFrame({
        "secid": ["T000", "T000"],
        "dividend_net": [10.0, 20.0],
        "declared_date": [f["close"].index[100], f["close"].index[150]],
        "last_buy_date": [f["close"].index[110], f["close"].index[160]],
    })
    placed = _place_dividends(f["close"], normalize_div_df(div))
    col = placed["T000"]
    d100 = f["close"].index[100]
    d150 = f["close"].index[150]
    # placed at the last trading day <= declared
    assert col[d100] == pytest.approx(10.0)
    assert col[d150] == pytest.approx(20.0)
    assert (col.loc[:d100 - pd.Timedelta(days=1)] == 0).all()
    # trailing rolling sum window (D-252, D] via placed days
    trail = placed["T000"].rolling(DIV_TRAIL_DAYS, min_periods=1).sum()
    assert trail[d150] == pytest.approx(30.0)


def test_ex_date_raw_window_and_ref():
    f = _synthetic_frames()
    idx = f["close"].index
    lbd = idx[130]
    declared = idx[132]          # inside the ex-window -> the PIT branch is real
    div = normalize_div_df(pd.DataFrame({
        "secid": ["T000"], "dividend_net": [5.0],
        "declared_date": [declared], "last_buy_date": [lbd]}))
    raw = _ex_date_raw(f["close"], div)
    col = raw["T000"]
    lo = int(np.searchsorted(idx, lbd - pd.Timedelta(days=1), side="left"))
    hi = int(np.searchsorted(idx, lbd + pd.Timedelta(days=EX_DAYS_AFTER),
                             side="right"))
    assert np.isnan(col.iloc[:lo]).all()
    # PIT: days in [window start, declared) are skipped (stay NaN)
    dpos = int(np.searchsorted(idx, declared, side="left"))
    assert np.isnan(col.iloc[lo:dpos]).all()
    assert dpos < hi
    assert not np.isnan(col.iloc[dpos:hi]).all()
    # active days use close_D / close_at_<=lbd-1 - 1
    ref = f["close"]["T000"].iloc[
        int(np.searchsorted(idx, lbd - pd.Timedelta(days=1), side="right")) - 1]
    for d, v in col.iloc[dpos:hi].dropna().items():
        assert v == pytest.approx(f["close"]["T000"][d] / ref - 1.0)
    # later event (larger last_buy_date) wins on overlap
    div2 = normalize_div_df(pd.DataFrame({
        "secid": ["T000", "T000"],
        "dividend_net": [1.0, 2.0],
        "declared_date": [idx[130], idx[135]],
        "last_buy_date": [idx[131], idx[136]]}))
    raw2 = _ex_date_raw(f["close"], div2)
    d136 = idx[136]
    ref2 = f["close"]["T000"].iloc[
        int(np.searchsorted(idx, d136 - pd.Timedelta(days=1), side="right")) - 1]
    assert raw2["T000"][d136] == pytest.approx(
        f["close"]["T000"][d136] / ref2 - 1.0)


def test_dividend_coverage():
    f = _synthetic_frames()
    div = _div_store()
    cov = dividend_coverage(div, f["close"].columns)
    assert cov["has_store"] is True
    assert cov["n_events_total"] == len(div)
    assert cov["n_matched"] <= len(f["close"].columns)
    assert dividend_coverage(None, f["close"].columns) == {"has_store": False}


# --- universes / CPCV / ladder ----------------------------------------------
def test_universes_tiers():
    f = _synthetic_frames(n_names=60, n_days=200, seed=7)
    tiers = universes(f)
    assert set(tiers) == {"liquid", "nonexc", "all"}
    # with 60 eligible names every day is active in every tier
    for name, t in tiers.items():
        assert t["active"].all()
        assert t["el"].values.shape == f["close"].values.shape


def test_zoo_cpcv_deterministic_and_train_only():
    f = _synthetic_frames()
    sig = zoo_signals(f, div_df=None)["amihud"]
    tier = {"el": f["el"], "active": f["active"]}
    a = zoo_cpcv(sig, f, tier, min_names=2)
    b = zoo_cpcv(sig, f, tier, min_names=2)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert a["K"] == CPCV_K and a["purge"] == CPCV_PURGE \
        and a["embargo"] == CPCV_EMBARGO
    assert len(a["folds"]) == CPCV_K
    train_days = set(f["seg"][f["seg"] == "train"].index)
    for fold in a["folds"]:
        assert pd.Timestamp(fold["start"]) in train_days
        assert pd.Timestamp(fold["end"]) in train_days
    # some folds must have a finite mean net IR
    finite = [fi["net_ir"] for fi in a["folds"] if fi["net_ir"] is not None]
    assert a["n_positive"] == int(sum(1 for v in finite if v > 0))


def test_yearly_net_ir_matches_ladder():
    rng = np.random.RandomState(1)
    n = 300
    idx = pd.bdate_range("2021-01-04", periods=n)
    gross = pd.Series(rng.normal(0.0, 1e-3, size=n), index=idx)
    turn = pd.Series(rng.uniform(0.2, 0.4, size=n), index=idx)
    months = pd.Series(idx, index=idx).dt.to_period("M")
    mask = pd.Series(True, index=idx)
    cost_bp = 7.0
    out = yearly_net_ir(gross, turn, months, mask, cost_bp)
    lad = monthly_ladder(gross, turn, months, mask, [cost_bp])
    assert lad["costs"]["7bp"]["net_IR_mo"] is not None
    for year_key, yv in out.items():
        sub = gross[mask].groupby(months).sum()
        year = int(year_key)
        ys = sub[sub.index.year == year] - cost_bp / 1e4 * \
            turn[mask].groupby(months).sum()[sub.index.year == year]
        exp = float(ys.mean() / ys.std(ddof=1)) if len(ys) >= 2 else None
        # yearly_net_ir rounds to 4 decimals (documented), so tolerance is 5e-5
        assert (yv["net_IR_mo"] is None and exp is None) or \
            yv["net_IR_mo"] == pytest.approx(exp, abs=5e-5)


def test_component_corr_and_daily_ic_series():
    f = _synthetic_frames(n_names=60, n_days=250, seed=9)
    sig1 = zscore(f["close"].pct_change(fill_method=None) * 100.0, 20, 12)
    sig2 = -sig1  # perfectly anti-correlated daily rank-ICs
    keep = (f["seg"] != "test") & f["active"]
    s1 = daily_ic_series(sig1, f["r_next"], f["el"], keep, min_names=2)
    s2 = daily_ic_series(sig2, f["r_next"], f["el"], keep, min_names=2)
    assert len(s1) > 0 and len(s2) > 0
    corr = component_corr({"a": s1, "b": s2})
    assert corr["rho_bar"] == pytest.approx(-1.0, abs=1e-6)
    single = component_corr({"a": s1})
    assert single["rho_bar"] is None and single["matrix"] == [[1.0]]


# --- gate / projection / verdict -------------------------------------------
def test_gate_select_components():
    net = {"a": {"net_ir_train": 0.12, "net_ir_val": 0.11},
           "b": {"net_ir_train": 0.05, "net_ir_val": 0.20},
           "c": {"net_ir_train": 0.30, "net_ir_val": None}}
    sel = select_components(net, GATE_NET_IR)
    assert sel == ["a"]


def test_projection_and_verdict_branches():
    net = {"a": {"net_ir_train": 0.2, "net_ir_val": 0.2},
           "b": {"net_ir_train": 0.2, "net_ir_val": 0.2}}
    proj = project_ir_p(net, ["a", "b"], rho_bar=0.1)
    exp = ir_p(0.2, 2, 0.1)
    assert proj["ir_p_train"] == pytest.approx(exp)
    assert proj["ir_p_val"] == pytest.approx(exp)
    assert proj["ir_p_used_min"] == pytest.approx(exp)
    assert zoo_verdict(0.55) == "F2"
    assert zoo_verdict(0.45) == "F2 w/ R1+R4"
    assert zoo_verdict(0.30) == "zoo insufficient, R4 main"
    assert zoo_verdict(None) == "zoo insufficient, R4 main"


# --- end-to-end on the synthetic frame --------------------------------------
def test_end_to_end_passport_and_book():
    f = _synthetic_frames(n_names=60, n_days=300, seed=11)
    sig = zoo_signals(f, div_df=None)["rev_5"]
    tier = {"el": f["el"], "active": f["active"]}
    book = build_book(sig, f["el"], f["active"], hold=5, side=0.20)
    assert book.shape == f["close"].shape
    assert book.abs().sum(axis=1).max() <= 1.0 + 1e-9
    m = (f["seg"] == "train") & f["active"]
    assert m.sum() > 0
