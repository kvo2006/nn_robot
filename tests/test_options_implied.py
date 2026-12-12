"""Tests for F2 implied-prior leg (T-20261211-22, PLAN-20261211i §6-F2).

Protocol contract (pre-registered before any run):

- implied dividend D̂ from CPS parity on the front expiry *straddling* d_ex
  (LASTDELDATE > d_ex), measured as-of d_lb (PIT): F = K + exp(rT)(C-P) and
  D̂ = S - F·exp(-rT) = S - K·exp(-rT) - (C-P) (median across both-side strikes);
- consensus FILTER: trade <=> sign(impl_yield)==sign(fund_yield) AND
  |impl_yield - fund_yield| <= q75 threshold (train-subset OOF);
- gate: ΔEV >= +0.10R AND R²(implied -> gap) >= 0.20 on the options subset;
  kill: ΔEV < +0.05R -> leg off (fail-closed);
- determinants: pure functions, no network, the only RNG the seeded day-block
  bootstrap (byte-identical on rerun).

These tests fix the *protocol arithmetic* (no tuning, no signal claims).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from nn_robot.backtest.implied_prior import (  # noqa: F401 (orchestration guard)
    Ff2Config,
    attach_implied,
    f2_verdict,
    load_asset_rows,
    load_options_inputs,
)
from nn_robot.data.options_implied import (
    ASSETCODE_TO_SHARE,
    SHARE_TO_ASSETCODE,
    d_hat,
    event_implied,
    fwd_discount,
    gate_metrics,
    last_of,
    mixture_tail_probs,
    select_straddle_expiry,
    strike_pairs,
    as_of_day_rows,
    consensus_mask,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _row(day: str, k: float, otype: str, prem: float, expiry: str,
         secid: str = "OP") -> dict:
    return {"TRADEDATE": pd.Timestamp(day), "SECID": secid,
            "STRIKE": float(k), "OPTIONTYPE": otype,
            "SETTLEPRICE": float(prem), "LASTDELDATE": pd.Timestamp(expiry)}


def _asset_rows(obs_day: str = "2023-05-15", expiry: str = "2023-06-16",
                d_hat_val: float = 5.0, spot: float = 100.0, r: float = 0.10,
                acc_days=None) -> pd.DataFrame:
    """3 both-side strikes on one expiry whose implied dividend == d_hat_val.

    ``acc_days``: extra (day, d_hat-dummy) rows used to catch lookahead (PIT).
    """
    T_years = (pd.Timestamp(expiry) - pd.Timestamp(obs_day)) / pd.Timedelta(days=365.25)
    rows: list[dict] = []
    for k in (90.0, 100.0, 110.0):
        cp = spot - k * math.exp(-r * float(T_years)) - d_hat_val
        p = max(5.0, -cp + 5.0)          # both premiums stay > 0 for any cp
        c = p + cp
        rows.append(_row(obs_day, k, "C", c, expiry))
        rows.append(_row(obs_day, k, "P", p, expiry))
    for acc_day, _acc_dhat in (acc_days or []):
        rows.append(_row(acc_day, 100.0, "C", 50.0, expiry))
        rows.append(_row(acc_day, 100.0, "P", 50.0, expiry))
    return pd.DataFrame(rows)


def _event_like(n: int = 10, seed: int = 7) -> pd.DataFrame:
    """Footprint-shaped frame for gate_metrics with a known q75 threshold 0."""
    rng = np.random.default_rng(seed)
    seg = ["train"] * 6 + ["val"] * 4
    net = [0.2] * 6 + [0.9, 0.9, -0.5, -0.5]
    impl = [0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11]
    diff = [0, 0, 0, 0, 0, 10, 0, 0, 10, 10]          # |diff| q75(train) = 0
    fund = [i + d for i, d in zip(impl, diff)]
    impl_d = [i + 0.5 for i in impl]                  # gap = 2*impl_D (slope 2.0)
    days = pd.date_range("2023-01-01", periods=n, freq="D")
    return pd.DataFrame({
        "secid": [f"S{i % 3}" for i in range(n)],
        "d_ex": days,
        "net_R": net,
        "seg": seg,
        "impl_ok": [True] * n,
        "impl_yield": impl,
        "fund_yield": fund,
        "impl_D": impl_d,
        "dividend_net": [1.0] * n,
        "gap": [2.0 * i + 1.0 for i in impl],
        "pre": [100.0] * n,
    })


def _cfg(**kw) -> Ff2Config:
    base = dict(gate_delta_ev=0.10, gate_r2_dhat_gap=0.20, kill_delta_ev=0.05,
                bootstrap_seed=20261211, bootstrap_B=500)
    base.update(kw)
    return Ff2Config(**base)


# ---------------------------------------------------------------------------
# CPS parity arithmetic
# ---------------------------------------------------------------------------
def test_fwd_discount_and_d_hat_identity():
    s, c, p, k, r, T = 100.0, 15.785, 10.0, 90.0, 0.10, 32.0 / 365.25
    assert fwd_discount(c, p, k, r, T) == pytest.approx(
        c - p + k * math.exp(-r * T), rel=1e-12)
    assert d_hat(s, c, p, k, r, T) == pytest.approx(
        s - k * math.exp(-r * T) - (c - p), rel=1e-12)
    assert d_hat(s, c, p, k, r, T) == pytest.approx(
        s - fwd_discount(c, p, k, r, T), rel=1e-12)


def test_d_hat_forward_identity():
    """F = (S - D̂)·exp(rT) (event-F units) and D̂ = S - F·exp(-rT).

    ``fwd_discount`` is the *discounted* forward C-P+K·e^(-rT); the undiscounted
    F used by event_implied is (S-D̂)·e^(rT) == fwd_discount·e^(rT) == K+e^(rT)(C-P).
    """
    s, c, p, k, r, T = 100.0, 20.0, 24.128, 100.0, 0.10, 32.0 / 365.25
    d = d_hat(s, c, p, k, r, T)
    f = fwd_discount(c, p, k, r, T)           # discounted forward
    assert f == pytest.approx(s - d, rel=1e-12)              # D̂ = S - fwd
    fwd = (s - d) * math.exp(r * T)           # undiscounted event-F
    assert fwd == pytest.approx(f * math.exp(r * T), rel=1e-12)
    assert fwd == pytest.approx(k + math.exp(r * T) * (c - p), rel=1e-9)
    assert d == pytest.approx(s - fwd * math.exp(-r * T), rel=1e-9)


# ---------------------------------------------------------------------------
# strike_pairs / expiry / as-of
# ---------------------------------------------------------------------------
def test_strike_pairs_only_both_sides_and_averaged():
    df = pd.DataFrame([
        _row("2023-05-15", 100.0, "C", 10.0, "2023-06-16"),
        _row("2023-05-15", 100.0, "C", 20.0, "2023-06-16"),
        _row("2023-05-15", 100.0, "P", 5.0, "2023-06-16"),
        _row("2023-05-15", 110.0, "C", 3.0, "2023-06-16"),   # no P -> dropped
        _row("2023-05-15", 120.0, "C", 1.0, "2023-06-16"),   # no P -> dropped
        _row("2023-05-15", 90.0, "P", 4.0, "2023-06-16"),    # no C -> dropped
    ])
    pairs = strike_pairs(df)
    assert set(pairs) == {100.0}
    cm, pm = pairs[100.0]
    assert cm == pytest.approx(15.0)     # mean of 10 and 20
    assert pm == pytest.approx(5.0)


def test_select_straddle_expiry_nearest_with_both_sides():
    base = pd.DataFrame(_asset_rows())
    later = pd.DataFrame([
        _row("2023-05-15", 100.0, "C", 30.0, "2023-12-15"),
        _row("2023-05-15", 100.0, "P", 20.0, "2023-12-15"),
    ])   # < 3 both-side strikes -> not selected
    df = pd.concat([base, later], ignore_index=True)
    exp = select_straddle_expiry(df, pd.Timestamp("2023-05-17"))
    assert exp == pd.Timestamp("2023-06-16")
    # an expiry NOT after d_ex is never chosen
    assert select_straddle_expiry(base, pd.Timestamp("2023-06-16")) is None


def test_select_straddle_expiry_none_when_no_both_sides():
    df = pd.DataFrame([
        _row("2023-05-15", 100.0, "C", 10.0, "2023-06-16"),
        _row("2023-05-15", 100.0, "C", 11.0, "2023-06-16"),
    ])   # calls only
    assert select_straddle_expiry(df, pd.Timestamp("2023-05-17")) is None
    assert select_straddle_expiry(pd.DataFrame(), pd.Timestamp("2023-05-17")) is None


def test_as_of_day_rows_pit_and_newest():
    df = pd.concat([
        pd.DataFrame(_asset_rows(obs_day="2023-05-12")),
        pd.DataFrame(_asset_rows(obs_day="2023-05-15")),
        pd.DataFrame(_asset_rows(obs_day="2023-05-18")),
    ], ignore_index=True)
    day = as_of_day_rows(df, pd.Timestamp("2023-05-15"), max_scan_back=12)
    assert len(day) > 0
    assert pd.to_datetime(day["TRADEDATE"]).max().normalize() == pd.Timestamp("2023-05-15")
    assert not (day["TRADEDATE"] > pd.Timestamp("2023-05-15")).any()  # PIT
    # beyond max_scan_back -> empty
    assert len(as_of_day_rows(df, pd.Timestamp("2023-05-01"), max_scan_back=3)) == 0
    assert len(as_of_day_rows(pd.DataFrame(), pd.Timestamp("2023-05-15"))) == 0


# ---------------------------------------------------------------------------
# event_implied end-to-end + PIT
# ---------------------------------------------------------------------------
def test_event_implied_median_dhat_and_forward():
    rows = _asset_rows(d_hat_val=5.0)
    res = event_implied(rows, "2023-05-15", "2023-05-17", 100.0,
                        r=0.10, min_strikes=3)
    assert res.ok
    assert res.n_both == 3
    assert res.D_hat == pytest.approx(5.0, abs=1e-9)
    assert res.F == pytest.approx((100.0 - 5.0) * math.exp(0.10 * res.T),
                                  rel=1e-6)
    assert res.obs_day == pd.Timestamp("2023-05-15")
    assert res.expiry == pd.Timestamp("2023-06-16")


def test_event_implied_pit_no_lookahead():
    rows = _asset_rows(acc_days=[("2023-05-18", -99.0)])
    res = event_implied(rows, "2023-05-15", "2023-05-17", 100.0,
                        r=0.10, min_strikes=3)
    assert res.ok and res.D_hat == pytest.approx(5.0, abs=1e-9)
    # dropping the future rows changes nothing (they were never consumed)
    res2 = event_implied(_asset_rows(), "2023-05-15", "2023-05-17", 100.0,
                         r=0.10, min_strikes=3)
    assert res.D_hat == res2.D_hat and res.obs_day == res2.obs_day


def test_event_implied_fail_cases():
    rows = _asset_rows()
    assert not event_implied(rows, "2023-05-15", "2023-05-17", 0.0).ok     # bad spot
    assert not event_implied(rows, "2023-05-15", "2023-05-17", -1.0).ok
    assert not event_implied(pd.DataFrame(), "2023-05-15", "2023-05-17",
                             100.0).ok                                    # no data
    calls_only = pd.DataFrame([
        _row("2023-05-15", 100.0, "C", 10.0, "2023-06-16"),
        _row("2023-05-15", 110.0, "C", 5.0, "2023-06-16"),
        _row("2023-05-15", 90.0, "C", 20.0, "2023-06-16"),
    ])
    assert not event_implied(calls_only, "2023-05-15", "2023-05-17",
                             100.0).ok                                   # no P side


def test_event_implied_stale_day_rejected():
    """A day with a different D̂ before obs must not win over obs day."""
    rows = pd.concat([
        pd.DataFrame(_asset_rows(obs_day="2023-05-12", d_hat_val=4.0)),
        pd.DataFrame(_asset_rows(obs_day="2023-05-15", d_hat_val=5.0)),
    ], ignore_index=True)
    res = event_implied(rows, "2023-05-15", "2023-05-17", 100.0,
                        r=0.10, min_strikes=3)
    assert res.ok and res.D_hat == pytest.approx(5.0, abs=1e-9)
    assert res.obs_day == pd.Timestamp("2023-05-15")


def _dual_scale_frame() -> pd.DataFrame:
    """SBER-2024-shaped frame: the SAME expiry carries both the genuine
    per-share series (strikes ~0.25-1.15 x spot, implied dividend ~33.0) and a
    legacy pre-split x100-scale series (strikes ~24250-34750 vs spot 316.68,
    premiums in the legacy scale).  With the spot-moneyness band only the
    per-share series participates in the CPS parity; without it the median D̂
    is contaminated to an absurd ~ -24e3 value (the historical -29123 bug)."""
    spot, d_hat, r = 316.68, 33.0, 0.10
    day, d_ex, expiry = "2024-07-15", "2024-07-17", "2024-07-19"
    t_years = (pd.Timestamp(expiry) - pd.Timestamp(day)) / pd.Timedelta(days=365.25)
    rows: list[dict] = []
    for k in (280.0, 320.0, 360.0):                 # per-share moneyness 0.88-1.14
        cp = spot - k * math.exp(-r * t_years) - d_hat
        p = max(5.0, -cp + 5.0)
        c = p + cp
        rows.append(_row(day, k, "C", c, expiry, secid=f"PS{k:.0f}"))
        rows.append(_row(day, k, "P", p, expiry, secid=f"PS{k:.0f}"))
    legacy = {24250.0: (155.0, 655.0), 26000.0: (60.0, 1200.0),
              28000.0: (9.0, 2200.0), 30000.0: (155.0, 655.0),
              32000.0: (9.0, 4509.0), 34750.0: (500.0, 4200.0)}
    for k, (c, p) in legacy.items():
        rows.append(_row(day, k, "C", c, expiry, secid=f"LG{k:.0f}"))
        rows.append(_row(day, k, "P", p, expiry, secid=f"LG{k:.0f}"))
    return pd.DataFrame(rows)


def test_dual_scale_contamination_band_recovers_dhat():
    """Regression (measurement-integrity fix, pre-canon): the lake mixes, on
    ONE expiry, per-share and legacy ×100-scale series.  Without the band the
    CPS median collapses to an absurd D̂; with the default [0.25·S, 4·S] band
    only the per-share series is used and the real dividend is recovered.
    The dividend-yield ceiling is a *second, independent* guard: it recovers
    the per-share median even when the moneyness band is crippled (wide) and,
    when disabled (huge ceiling), the garbage returns."""
    df = _dual_scale_frame()
    pairs_wide = strike_pairs(df)                    # no spot -> both scales
    assert any(k > 20000 for k in pairs_wide)
    pairs_band = strike_pairs(df, spot=316.68)
    assert len(pairs_band) == 3
    assert all(0.25 * 316.68 <= k <= 4.0 * 316.68 for k in pairs_band)

    res = event_implied(df, "2024-07-15", "2024-07-17", 316.68,
                        r=0.10, min_strikes=3)
    assert res.ok and res.n_both == 3
    assert res.D_hat == pytest.approx(33.0, abs=1e-6)   # real dividend

    # Wide band re-introduces the legacy scale, but the DEFAULT yield ceiling
    # (|D̂/S| <= 1.0) alone drops the legacy strikes -> per-share median survives.
    res_wide = event_implied(df, "2024-07-15", "2024-07-17", 316.68,
                             r=0.10, min_strikes=3,
                             spot_moneyness_lo=0.01, spot_moneyness_hi=200.0)
    assert res_wide.ok and res_wide.n_both == 3
    assert res_wide.D_hat == pytest.approx(33.0, abs=1e-6)

    # With BOTH guards disabled the ×100-scale garbage dominates the median.
    res_wide_nocap = event_implied(df, "2024-07-15", "2024-07-17", 316.68,
                                   r=0.10, min_strikes=3,
                                   spot_moneyness_lo=0.01,
                                   spot_moneyness_hi=200.0,
                                   max_abs_yield=1000.0)
    assert res_wide_nocap.ok
    assert abs(res_wide_nocap.D_hat) > 1000.0


def _lkoh_scale_frame() -> pd.DataFrame:
    """LKOH 2023-12-shaped frame: the legacy pre-multiplier ×10 contract-premium
    scale lives INSIDE the same spot-moneyness band as the genuine per-share
    series (strikes overlap: 5600/6200/7000 genuine vs 6000/7000/8000 legacy on
    S = 6200; band = [1550, 24800]).  The band alone therefore CANNOT separate
    them -- only the per-strike dividend-yield ceiling can: legacy parity gives
    D̂ ≈ -8.5·S (|D̂/S| = 8.5 > 1.0), genuine gives D̂ = +400 (a ~6.5% yield)."""
    spot, d_hat, r = 6200.0, 400.0, 0.10
    day, d_ex, expiry = "2023-12-04", "2023-12-06", "2023-12-15"
    t_years = (pd.Timestamp(expiry) - pd.Timestamp(day)) / pd.Timedelta(days=365.25)
    rows: list[dict] = []
    for k in (5600.0, 6200.0, 6800.0):                  # genuine per-share
        cp = spot - k * math.exp(-r * t_years) - d_hat
        p = max(5.0, -cp + 5.0)
        c = p + cp
        rows.append(_row(day, k, "C", c, expiry, secid=f"PS{k:.0f}"))
        rows.append(_row(day, k, "P", p, expiry, secid=f"PS{k:.0f}"))
    for k in (6000.0, 7000.0, 8000.0):                  # ×10 premium-scale legacy
        cp = 9.5 * spot - k * math.exp(-r * t_years)    # -> D̂ = -8.5·S exactly
        p = 5.0
        c = p + cp
        rows.append(_row(day, k, "C", c, expiry, secid=f"LG{k:.0f}"))
        rows.append(_row(day, k, "P", p, expiry, secid=f"LG{k:.0f}"))
    return pd.DataFrame(rows)


def test_max_abs_yield_filters_overlapping_scale_garbage():
    """Measurement-integrity guard: a contract-multiplier (×10) premium scale
    that shares the moneyness band with the genuine per-share series cannot be
    separated by the band (the band is a strike-scale guard, not a premium-scale
    guard).  The per-strike dividend-yield ceiling |D̂/S| <= max_abs_yield (a
    per-share dividend cannot exceed the share price) is the scale-separating
    rule: legacy parity implies |D̂/S| ~ 8.5 >> 1 and is dropped; the genuine
    per-share series (|D̂/S| ~ 0.06) survives.  With the ceiling disabled the
    median collapses to the historical -46k..-62k garbage."""
    df = _lkoh_scale_frame()
    pairs_band = strike_pairs(df, spot=6200.0)
    assert len(pairs_band) == 6                # genuine + legacy overlap in moneyness
    assert all(1550.0 <= k <= 24800.0 for k in pairs_band)

    # Both guards off -> garbage (the -46k..-62k bug) dominates the median.
    res_garbage = event_implied(df, "2023-12-04", "2023-12-06", 6200.0,
                                r=0.10, min_strikes=3,
                                spot_moneyness_lo=0.01, spot_moneyness_hi=100.0,
                                max_abs_yield=1e9)
    assert res_garbage.ok
    assert res_garbage.D_hat < -1000.0

    # Default band + default cap -> per-share dividend is recovered, legacy
    # strikes dropped by the yield ceiling (n_both == 3).
    res = event_implied(df, "2023-12-04", "2023-12-06", 6200.0,
                        r=0.10, min_strikes=3)
    assert res.ok and res.n_both == 3
    assert res.D_hat == pytest.approx(400.0, abs=1e-6)
    assert res.details["max_abs_yield"] == 1.0
    assert res.details["n_dropped_yield"] == 3


# ---------------------------------------------------------------------------
# consensus mask
# ---------------------------------------------------------------------------
def test_consensus_mask_sign_and_threshold():
    df = pd.DataFrame({
        "impl_yield": [0.05, 0.05, -0.05, 0.05, np.nan, 0.05],
        "fund_yield": [0.05, 0.02, -0.05, -0.05, 0.05, 0.05],
        "impl_D":     [1.0, 1.0, 1.0, 1.0, 1.0, np.nan],
        "dividend_net": [1.0, 1.0, -1.0, 1.0, 1.0, 1.0],
    })
    # threshold 0.04 (not 0.03) on purpose: 0.05-0.02 = 0.0300..02 > 0.03 in
    # float, so the <= boundary in the implementation is a float artifact trap.
    m = consensus_mask(df, threshold=0.04)
    # 0: equal sign+diff0 -> T; 1: sign ok, |diff|=0.03 <= 0.04 -> T;
    # 2: sign agree (both -) diff0 -> T; 3: sign disagree -> F;
    # 4,5: NaN -> F
    assert m.tolist() == [True, True, True, False, False, False]


# ---------------------------------------------------------------------------
# gate_metrics + verdict
# ---------------------------------------------------------------------------
def test_gate_metrics_known_arithmetic():
    df = _event_like()
    gm = gate_metrics(df, seed=20261211, B=500, q_train_threshold=0.75)
    assert gm["n_subset"] == 10
    assert gm["n_impl_ok"] == 10
    assert gm["q_diff_threshold"] == 0.0
    assert gm["ev_base"] == pytest.approx(0.2)
    assert gm["n_traded"] == 7          # 5 train (diff 0) + 2 val (diff 0)
    assert gm["n_abstain"] == 3
    assert gm["ev_leg"] == pytest.approx(0.4)
    assert gm["delta_ev"] == pytest.approx(0.2)
    assert gm["r2_dhat_gap"] == pytest.approx(1.0)       # gap = 2*impl + 1
    assert gm["r2_gap_slope"] == pytest.approx(2.0)
    assert gm["n_r2"] == 10
    assert gm["bootstrap"]["seed"] == 20261211


def test_gate_metrics_threshold_oof_train_only():
    """q75 threshold must NOT be contaminated by val rows."""
    df = _event_like()
    df.loc[4, "fund_yield"] = 100.0   # big |diff| in train
    gm = gate_metrics(df, seed=20261211, B=500, q_train_threshold=0.75)
    # train diffs = [0,0,0,0, 100-0.07, 10] -> np.quantile(...,0.75) = 7.5
    # (linear interpolation; val diffs [0,0,10,10] do NOT move it)
    assert gm["delta_ev"] is not None
    thr = gm["q_diff_threshold"]
    assert thr is not None and thr == pytest.approx(7.5, abs=1e-6)
    # inflating a VAL diff to 1000 must leave the threshold untouched
    df2 = _event_like()
    df2.loc[9, "fund_yield"] = 1000.0
    gm2 = gate_metrics(df2, seed=20261211, B=500, q_train_threshold=0.75)
    assert gm2["q_diff_threshold"] == pytest.approx(0.0, abs=1e-9)


def test_gate_metrics_deterministic_seed():
    a = gate_metrics(_event_like(), seed=20261211, B=2000)
    b = gate_metrics(_event_like(), seed=20261211, B=2000)
    assert a["delta_ev_ci95"] == b["delta_ev_ci95"]
    assert a["delta_ev"] == b["delta_ev"] and a["r2_dhat_gap"] == b["r2_dhat_gap"]


def test_verdict_pass_kill_no_pass():
    c = _cfg()
    # PASS: both gates met
    mid = {"delta_ev": 0.15, "r2_dhat_gap": 0.5}
    v = f2_verdict(mid, c)
    assert v["verdict"] == "PASS" and v["pass_bit"] and not v["kill_bit"]
    # KILL: ΔEV below kill even with strong R² (kill-wins)
    v = f2_verdict({"delta_ev": -0.04, "r2_dhat_gap": 0.9}, c)
    assert v["verdict"] == "KILL" and not v["pass_bit"] and v["kill_bit"]
    # NO_PASS: ΔEV in [kill, gate)
    v = f2_verdict({"delta_ev": 0.07, "r2_dhat_gap": 0.5}, c)
    assert v["verdict"] == "NO_PASS" and not v["pass_bit"] and not v["kill_bit"]
    # fail-closed: uncomputable -> KILL
    v = f2_verdict({"delta_ev": None, "r2_dhat_gap": None}, c)
    assert v["verdict"] == "KILL" and v["kill_bit"]


# ---------------------------------------------------------------------------
# mapping / config sanity
# ---------------------------------------------------------------------------
def test_share_asset_mapping_bijective():
    assert ASSETCODE_TO_SHARE == {v: k for k, v in SHARE_TO_ASSETCODE.items()}
    assert set(SHARE_TO_ASSETCODE) == {"SBER", "GAZP", "LKOH", "AFLT"}


def test_config_defaults_valid():
    c = Ff2Config()
    assert c.gate_delta_ev >= c.kill_delta_ev
    assert 0.0 < c.q_diff_quantile < 1.0
    assert c.min_both_strikes >= 2


def test_load_asset_rows_empty_missing_dir(tmp_path):
    df = load_asset_rows(tmp_path, pd.DataFrame(), "NOPE")
    assert isinstance(df, pd.DataFrame) and len(df) == 0


def test_load_asset_rows_reads_and_joins_identity(tmp_path):
    lake = tmp_path / "SBRF"
    lake.mkdir(parents=True)
    pd.DataFrame([
        _row("2023-05-15", 100.0, "C", 10.0, "2023-06-16"),
        _row("2023-05-15", 100.0, "P", 5.0, "2023-06-16"),
    ]).to_parquet(lake / "2023.parquet", index=False)
    identity = pd.DataFrame([
        {"SECID": "OP", "STRIKE": 100.0, "OPTIONTYPE": "C",
         "LASTDELDATE": pd.Timestamp("2023-06-16")},
    ])
    out = load_asset_rows(tmp_path, identity, "SBRF")
    assert len(out) == 2
    assert set(out.columns) >= {"TRADEDATE", "SECID", "SETTLEPRICE",
                                "STRIKE", "OPTIONTYPE", "LASTDELDATE"}
    assert out["STRIKE"].notna().all() and out["OPTIONTYPE"].notna().all()


def test_last_of():
    df = pd.DataFrame({"t": [pd.Timestamp("2023-05-15"), pd.Timestamp("2023-05-18")]})
    assert last_of(df, "t") == pd.Timestamp("2023-05-18")
    assert last_of(pd.DataFrame(), "t") is None
    assert last_of(df, "nope") is None
