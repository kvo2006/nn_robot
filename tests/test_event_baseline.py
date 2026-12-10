"""E1 event-baseline tests (PLAN-20261210h, wave E1).

Tiers:
  * fast pure-function units (cost arithmetic, Roll/PIT window, short
    availability, DD, day-ordinal unit regression) -- no real data;
  * one synthetic end-to-end: temp panel + temp 1m candles + injected shares
    snapshot, with ``compute_events`` faked, exercising the full E1 chain
    (prices -> PIT Roll -> costs -> short filter -> monthly DD) and its
    determinism contract (persisted snapshot sha).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.event_baseline import (
    EventBaselineConfig, COMMISSION_PCT_SIDE,
    _monthly_return_pct, attach_costs, attach_halves, attach_prices,
    bar_days_msk, baseline_vs_canonical, compute_baseline, dd_stats,
    day_ordinals, fetch_shares_from_client, read_pit_h_by_day,
    short_availability,
)

# ---------------------------------------------------------------------------
# synthetic building blocks
# ---------------------------------------------------------------------------


def _weekdays(start="2024-01-08", n=6) -> list[pd.Timestamp]:
    d = pd.Timestamp(start)
    out: list[pd.Timestamp] = []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += pd.Timedelta(days=1)
    return out


def _epoch_day(ts) -> int:
    """Days since 1970-01-01 == the ``datetime64[D]`` int64 convention."""
    return int((pd.Timestamp(ts).normalize()
                - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1))


def _mk_1m_bars(days: list[pd.Timestamp], base: float) -> pd.DataFrame:
    """5 closing prices per MSK day with alternating deltas (+-0.01).

    Alternating same-day deltas -> negative serial covariance -> positive Roll h.
    Bars carry UTC ``begin`` (10:30 MSK = 07:30 UTC).
    """
    rows: list[dict] = []
    for k, d in enumerate(days):
        start = base + k * 0.5
        deltas = [0.01, -0.01, 0.01, -0.01]
        price = start
        for j in range(5):
            rows.append({
                "begin": pd.Timestamp(d, tz="UTC")
                         + pd.Timedelta(hours=7, minutes=30 + j),
                "close": float(round(price, 4)),
            })
            if j < 4:
                price += deltas[j]
    df = pd.DataFrame(rows)
    df["begin"] = pd.to_datetime(df["begin"], utc=True)
    return df


def _mk_tv() -> pd.DataFrame:
    """Synthetic train/val event frame (faked compute_events output)."""
    d_lb = pd.Timestamp("2024-01-10")
    d_ex = pd.Timestamp("2024-01-11")
    rows = [
        {"secid": "A", "d_lb": d_lb, "d_ex": d_ex, "ret": -0.010,
         "sigma": 0.02, "R": 0.5, "seg": "train", "dyield": 0.06, "q": 4.0},
        {"secid": "B", "d_lb": d_lb, "d_ex": d_ex, "ret": -0.020,
         "sigma": 0.04, "R": 0.5, "seg": "val", "dyield": 0.05, "q": 3.0},
        {"secid": "C", "d_lb": d_lb, "d_ex": pd.Timestamp("2024-01-15"),
         "ret": 0.01, "sigma": 0.02, "R": -0.5, "seg": "val",
         "dyield": 0.07, "q": 4.0},
    ]
    return pd.DataFrame(rows)


def _fake_compute_events(_cfg=None):
    report = {
        "all": {"R": 0.362, "hit": 0.607,
                "R_train": 0.322, "hit_train": 0.624,
                "R_val": 0.469, "hit_val": 0.562},
        "audit_bits": {
            "n_test_events_read_but_never_used": 293,
            "test_events_in_report_aggregates": 0,
        },
    }
    events = pd.DataFrame()
    return report, events, _mk_tv()


# ---------------------------------------------------------------------------
# day-ordinal units (regression for the ns-vs-D bug)
# ---------------------------------------------------------------------------

def test_bar_days_msk_offset():
    begin = pd.Series([
        pd.Timestamp("2024-01-11 19:30:00Z"),       # 22:30 MSK same day
        pd.Timestamp("2024-01-11 20:30:00Z"),       # 23:30 MSK same day
        pd.Timestamp("2024-01-11 21:00:00Z"),       # 00:00 MSK next day
    ])
    days = bar_days_msk(begin)
    assert isinstance(days, np.ndarray) and days.dtype == np.int64
    e = _epoch_day("2024-01-11")  # days-since-epoch, the datetime64[D] int64
    assert days[0] == e and days[1] == e and days[2] == e + 1


def test_day_ordinals_are_days_not_ns():
    d_ex = pd.Series([pd.Timestamp("2024-01-11"), pd.Timestamp("2019-01-09")])
    ords = day_ordinals(d_ex)
    d = _epoch_day("2024-01-11")
    y = _epoch_day("2019-01-09")
    assert ords.tolist() == [int(d), int(y)]
    # this is the bug regression: raw ns would be ~1.7e18, orders of magnitude off
    assert all(0 < int(o) < 50000 for o in ords)


# ---------------------------------------------------------------------------
# costs
# ---------------------------------------------------------------------------

def test_attach_costs_arithmetic():
    tv = _mk_tv().copy()
    tv["pre"] = [100.0, 200.0, 150.0]
    tv["h_frac"] = [1e-4, 2e-4, np.nan]
    out = attach_costs(tv, commission_pct_side=COMMISSION_PCT_SIDE)
    assert np.isclose(out.loc[0, "cost_frac"], 2 * 0.0005 + 2 * 1e-4)
    assert np.isclose(out.loc[1, "cost_frac"], 2 * 0.0005 + 2 * 2e-4)
    # net_R = R - cost_frac/sigma
    assert np.isclose(out.loc[0, "cost_R"], out.loc[0, "cost_frac"] / 0.02)
    assert np.isclose(out.loc[0, "net_R"], 0.5 - out.loc[0, "cost_R"])
    # NaN propagates when h is NaN
    assert pd.isna(out.loc[2, "cost_frac"])
    assert pd.isna(out.loc[2, "cost_R"])
    assert pd.isna(out.loc[2, "net_R"])
    assert pd.isna(out.loc[2, "net_hit"])


def test_net_hit_semantics():
    # short net profit > 0  <=>  (ret + cost_frac) < 0
    tv = _mk_tv().copy()
    tv["pre"] = 100.0
    tv["h_frac"] = 0.0
    tv["ret"] = [0.0001, -0.001, -0.002]  # 1st: wins but costs eat it
    out = attach_costs(tv, commission_pct_side=0.0005)
    cf = 2 * 0.0005  # 0.001
    assert bool(out.loc[0, "net_hit"]) is False  # 0.0001 + 0.001 > 0
    assert bool(out.loc[1, "net_hit"]) is False  # -0.001 + 0.001 == 0 (not < 0)
    assert bool(out.loc[2, "net_hit"]) is True   # -0.002 + 0.001 < 0


def test_baseline_vs_canonical():
    g = baseline_vs_canonical({"R": 0.362, "hit": 0.607},
                              canon_R=0.362, canon_hit=0.607,
                              tol_R=0.02, tol_hit=0.02)
    assert g["pass"] is True
    g2 = baseline_vs_canonical({"R": 0.400, "hit": 0.607},
                               canon_R=0.362, canon_hit=0.607,
                               tol_R=0.02, tol_hit=0.02)
    assert g2["pass"] is False
    assert g2["within_tolerance"]["R"] is False


# ---------------------------------------------------------------------------
# DD
# ---------------------------------------------------------------------------

def test_monthly_return_pct_and_dd():
    months = pd.Series(pd.period_range("2024-01", periods=2, freq="M").repeat(3))
    net_r = pd.Series([1.0, 2.0, -0.5, 0.5, 0.5, 1.0])
    m = _monthly_return_pct(net_r, months, risk_fraction=0.004)
    # jan: sum 2.5 -> 0.4%*2.5 = 1.0 %; feb: sum 2.0 -> 0.8 %
    assert np.isclose(m.loc[0, "ret_pct"], 0.4 * 2.5)
    assert np.isclose(m.loc[1, "ret_pct"], 0.4 * 2.0)
    d = dd_stats(m)
    assert d["n_months"] == 2
    assert d["n_events"] == 6
    assert d["mean_pct"] == round(0.9, 3)
    # pandas linear-interpolated quantile(0.05) of [0.8, 1.0] = 0.81, worst = 0.8
    assert d["p5_pct"] == round(0.81, 3)
    assert d["worst_pct"] == round(0.8, 3)


# ---------------------------------------------------------------------------
# short availability
# ---------------------------------------------------------------------------

def _mk_shares() -> pd.DataFrame:
    return pd.DataFrame([
        {"ticker": "A", "classCode": "TQBR", "shortEnabledFlag": True,
         "apiTradeAvailableFlag": True, "forQualInvestorFlag": False,
         "requiredTests_n": 0},
        {"ticker": "B", "classCode": "TQBR", "shortEnabledFlag": True,
         "apiTradeAvailableFlag": True, "forQualInvestorFlag": True,
         "requiredTests_n": 0},            # qual-only -> NOT nonqual
        {"ticker": "C", "classCode": "TQBR", "shortEnabledFlag": True,
         "apiTradeAvailableFlag": True, "forQualInvestorFlag": False,
         "requiredTests_n": 1},            # test gate -> NOT nonqual
        {"ticker": "D", "classCode": "TQBR", "shortEnabledFlag": False,
         "apiTradeAvailableFlag": True, "forQualInvestorFlag": False,
         "requiredTests_n": 0},            # not shortable
        {"ticker": "ZZZ", "classCode": "TQBR", "shortEnabledFlag": True,
         "apiTradeAvailableFlag": True, "forQualInvestorFlag": False,
         "requiredTests_n": 0},
    ])


def test_short_availability_mask_alignment():
    tv = _mk_tv()  # secids A, B, C
    sa = short_availability(tv, _mk_shares())
    mask = sa.pop("mask")
    assert isinstance(mask, np.ndarray) and len(mask) == len(tv)
    assert mask.tolist() == [True, True, True]
    # shortable (shortEnabled & apiTradeAvailable): A,B,C,ZZZ = 4
    assert sa["n_shortable_tqbr_smal"] == 4
    # nonqual additionally: ~forQual & requiredTests==0 -> only A and ZZZ
    assert sa["n_shortable_nonqual"] == 2
    assert sa["n_shortable_covered_secids"] == 3          # A,B,C all shortable
    assert sa["n_shortable_nonqual_covered_secids"] == 1  # only A
    assert sa["n_matched_secids"] == 3
    assert sa["n_unmatched_secids"] == 0
    assert sa["n_events_on_shortable"] == 3
    assert sa["pct_events_on_shortable"] == 1.0


class _FakeClient:
    """Minimal fake of TinkoffRestClient._request for Shares."""

    def __init__(self, instruments):
        self._instruments = instruments

    def _request(self, method: str, path: str, *, body: dict | None = None):
        assert method == "POST" and path == "InstrumentsService/Shares"
        return {"instruments": self._instruments}


def test_fetch_shares_from_client_filter_dedup():
    cl = _FakeClient([
        {"ticker": "A", "classCode": "TQBR", "shortEnabledFlag": True,
         "apiTradeAvailableFlag": True, "forQualInvestorFlag": False,
         "requiredTests": []},
        {"ticker": "A", "classCode": "SMAL", "shortEnabledFlag": False,
         "apiTradeAvailableFlag": False, "forQualInvestorFlag": False,
         "requiredTests": []},           # duplicate ticker -> TQBR wins
        {"ticker": "SBER", "classCode": "TQBR", "shortEnabledFlag": True,
         "apiTradeAvailableFlag": True, "forQualInvestorFlag": False,
         "requiredTests": [{"id": 1}]},
        {"ticker": "YNDX", "classCode": "TQBR", "shortEnabledFlag": True,
         "apiTradeAvailableFlag": True, "forQualInvestorFlag": False,
         "requiredTests": None},
        {"ticker": "USDT", "classCode": "CURR", "shortEnabledFlag": True,
         "apiTradeAvailableFlag": True, "forQualInvestorFlag": False,
         "requiredTests": []},           # non-TQBR/SMAL -> dropped
    ])
    df = fetch_shares_from_client(cl)
    assert sorted(df["ticker"]) == ["A", "SBER", "YNDX"]
    assert (df.loc[df["ticker"] == "A", "classCode"] == "TQBR").all()
    assert (df.loc[df["ticker"] == "A", "shortEnabledFlag"] == True).all()  # noqa: E712
    assert df.loc[df["ticker"] == "SBER", "requiredTests_n"].iloc[0] == 1
    assert df.loc[df["ticker"] == "YNDX", "requiredTests_n"].iloc[0] == 0
    assert set(df.columns) >= {"shortEnabledFlag", "apiTradeAvailableFlag",
                               "forQualInvestorFlag", "requiredTests_n"}


# ---------------------------------------------------------------------------
# PIT Roll window (1m lake) -- no-lookahead on a tiny temp lake
# ---------------------------------------------------------------------------

def test_read_pit_h_by_day_pit_window_and_coverage(tmp_path: Path):
    lake = tmp_path / "candles"
    days = _weekdays()
    # name A: 6 full trading days -> PIT at day index 5 uses days 0..4
    (lake / "A").mkdir(parents=True)
    _mk_1m_bars(days, base=100.0).to_parquet(lake / "A" / "1m.parquet", index=False)
    # name B: series starts exactly at the last day -> no prior days -> empty map
    (lake / "B").mkdir(parents=True)
    _mk_1m_bars([days[-1]], base=50.0).to_parquet(
        lake / "B" / "1m.parquet", index=False)
    # name C: file missing entirely -> None
    hA = read_pit_h_by_day(lake, "A", window_days=20, min_valid=5)
    hB = read_pit_h_by_day(lake, "B", window_days=20, min_valid=5)
    hC = read_pit_h_by_day(lake, "C", window_days=20, min_valid=5)
    assert hC is None
    assert hB == {}  # file exists but no day has >= min_valid prior days
    assert hA is not None
    last_day = _epoch_day(days[-1])
    # PIT value for the last day uses only prior days -> ~0.01 sqrt(-cov) > 0
    assert np.isfinite(hA[last_day]) and hA[last_day] > 0
    # the first day has no prior days -> absent
    first_day = _epoch_day(days[0])
    assert first_day not in hA


def test_attach_halves_flags(tmp_path: Path):
    lake = tmp_path / "candles"
    days = _weekdays()
    for sid in ("A", "B"):
        (lake / sid).mkdir(parents=True)
        _mk_1m_bars(days, base=100.0).to_parquet(lake / sid / "1m.parquet",
                                                 index=False)
    tv = _mk_tv().copy()
    tv["pre"] = [100.0, 200.0, 150.0]
    out, gaps = attach_halves(tv, lake, window_days=20, min_valid=2)
    # A and B events resolve (both have d_ex day within their full series)
    assert np.isfinite(out.loc[0, "h_frac"])
    assert np.isfinite(out.loc[1, "h_frac"])
    # C's 1m file is missing -> h NaN and it is listed among the gaps
    assert out.loc[2, "h_na"] is True or bool(out.loc[2, "h_na"])
    assert "C" in set(gaps)


# ---------------------------------------------------------------------------
# attach_prices
# ---------------------------------------------------------------------------

def test_attach_prices_pre_from_panel():
    days = _weekdays(n=3)
    panel = pd.DataFrame([
        {"secid": "A", "day": days[1], "close": 123.0},
        {"secid": "A", "day": days[2], "close": 124.0},
        {"secid": "B", "day": days[1], "close": 55.0},
    ])
    tv = pd.DataFrame([{"secid": "A", "d_lb": days[1], "d_ex": days[2],
                        "ret": -0.01, "sigma": 0.02, "R": 0.5,
                        "seg": "train", "dyield": 0.06, "q": 4.0}])
    out = attach_prices(tv, panel)
    assert out.loc[0, "pre"] == pytest.approx(123.0)


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

def test_config_defaults_and_invalid(tmp_path: Path):
    c = EventBaselineConfig()
    assert c.commission_pct_side == COMMISSION_PCT_SIDE
    assert c.risk_fraction == 0.004
    assert c.ndfl_rate == 0.13
    bad = tmp_path / "bad.yaml"
    bad.write_text("other: 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        EventBaselineConfig.from_yaml(bad)


# ---------------------------------------------------------------------------
# synthetic end-to-end (no network, no real lake)
# ---------------------------------------------------------------------------

@pytest.fixture
def synth_workspace(tmp_path: Path):
    """Temp panel + candles + cfg pointing at them; injected shares."""
    days = _weekdays()
    panel_rows = []
    for sid in ("A", "B"):
        for d in days:
            panel_rows.append({"secid": sid, "day": d,
                               "close": 100.0 + float(d.day)})
    panel = pd.DataFrame(panel_rows)
    panel["day"] = pd.to_datetime(panel["day"])
    panelf = tmp_path / "panel.parquet"
    panel.to_parquet(panelf, index=False)

    lake = tmp_path / "candles"
    for sid in ("A", "B"):
        (lake / sid).mkdir(parents=True)
        _mk_1m_bars(days, base=100.0).to_parquet(lake / sid / "1m.parquet",
                                                 index=False)
    snap = tmp_path / "snap.parquet"

    cfg = EventBaselineConfig(
        events_config="configs/events.yaml",   # real, read-only (compute faked)
        panel=str(panelf),
        shares_candles_root=str(lake),
        shares_snapshot=str(snap),
        roll_min_valid=2,                       # synthetic: each day has 3 pairs
    )
    return days, cfg


def test_compute_baseline_end_to_end(monkeypatch, synth_workspace, tmp_path):
    days, cfg = synth_workspace
    monkeypatch.setattr(
        "nn_robot.data.event_baseline.compute_events", _fake_compute_events)
    shares = _mk_shares()  # has A, B, C, D, ZZZ
    r1 = compute_baseline(cfg, shares=shares, shares_as_of="2026-12-10T00:00Z")

    # verdict requires >=12 DD months (real data has ~75), so assert structure:
    assert r1["baseline"]["pass"] is True
    assert r1["n_trainval"] == 3
    assert r1["audit_bits"]["n_test_events_read_but_never_used"] == 293
    # A and B costed (both have 1m coverage for their d_ex); C has a missing
    # lake file (only A,B written) -> h_na
    assert r1["costs"]["n_costed"] == 2
    assert "C" in set(r1["costs"]["gaps"])
    assert r1["costs"]["q5"]["n_costed"] >= 1
    assert r1["dd"]["net_costed"]["n_months"] >= 1
    assert "ndfl" in r1["costs"] and r1["costs"]["ndfl"]["rate"] == 0.13

    # second run with the same injected snapshot -> byte-stable snapshot sha
    r2 = compute_baseline(cfg, shares=shares,
                          shares_as_of="2026-12-10T00:00Z")
    assert r2["short_availability"]["snapshot_sha256"] == \
        r1["short_availability"]["snapshot_sha256"]
    # net economics equal
    assert r1["costs"]["net_costed"] == r2["costs"]["net_costed"]
