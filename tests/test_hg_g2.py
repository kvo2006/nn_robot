"""G2 tests — dividend-event track on the hourly judge (PLAN-20261218p, pre-reg T-20261218-57).

Tier 1 (pure synthetic, always run):
* ``usable_events`` mapping (M1a = d_ex / M1b = declared_date basis, bounds,
  (secid, entry_day) dedupe by |dyield| with M1b tie-break);
* ``build_event_scores`` PIT (finite ONLY on the entry day; sides +/-1 by family);
* ``event_placebo`` determinism (seeded) + month-rate preservation;
* the G2 **short mirror** of the judge geometry: ``_stop_review_short`` /
  ``_gap_fill_exit_short`` unit invariants (SL above entry, trailing only down,
  ``px - tp >= 2*(level - px)``), and a full short-vs-long book on a monotone
  falling price (short profits, long loses);
* ``sparse_ic_audit`` honesty for the sparse event track (IC gate fails by
  construction when < MIN_IC_NAMES events co-occur per slot).

Tier 2 (frozen-cache parity, skipped without the G0 hourly caches / sf_ds1,
e.g. CI without data): frozen ``sf_ds1`` usable events on the real 40-name
panel, PIT + sides audit, and one full event book (finite metrics, audit bits,
n_test == 0, missed <= 1 %, ``sides=None`` byte-identical determinism).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.signal import hg_portfolio_metrics as jm
from nn_robot.signal import hg_hourly_judge as hj
from nn_robot.signal import hg_hourly_event as hge

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".tmp/probe_hourly40.parquet"
ENTRY = ROOT / ".tmp/hg_hourly_entry_40.parquet"
SF_DS1 = ROOT / "data/processed/sf_ds1/RUN-20261214-170742-sfds1/sf_ds1.parquet"
HAVE_DATA = all(p.is_file() for p in (CACHE, ENTRY, SF_DS1))

needs_data = pytest.mark.skipif(not HAVE_DATA, reason="G2 hourly caches / sf_ds1 absent")

SESSION_HOURS = (10, 11, 12, 13, 14, 15, 16, 17, 18)


def _syn_hourly(n_days: int = 20, n_names: int = 4, seed: int = 3,
                hours=SESSION_HOURS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    secids = [f"S{i}" for i in range(n_names)]
    rows = []
    for sid in secids:
        px = 100.0
        for d in dates:
            for hour in hours:
                ret = rng.normal(0, 0.002)
                px = px * (1 + ret)
                rows.append((sid, d, hour, round(px * 0.997, 4),
                             round(px * 1.003, 4), round(px * 0.994, 4),
                             round(px, 4), round(px * 1000.0, 1), 2.26))
    return pd.DataFrame(rows, columns=["secid", "day", "hour", "open", "high",
                                       "low", "close", "value", "h_bp"])


def _trend_panel(prices: np.ndarray):
    """Single-name panel with an arbitrary close path (open/high/low around it)."""
    n = len(prices)
    slots = pd.date_range("2025-01-01 10:00", periods=n, freq="1h")
    day = slots.normalize()
    h = pd.DataFrame({
        "secid": ["A"] * n, "day": day, "hour": slots.hour,
        "open": prices, "high": prices * 1.002, "low": prices * 0.998,
        "close": prices, "value": 1e6, "h_bp": 5.0,
    })
    panel = hj.build_hourly_panels(h)
    ent = pd.DataFrame({
        "secid": ["A"] * n, "day": day, "hour": slots.hour,
        "delay_min": [7] * n, "entry_open": prices,
        "entry_begin_min": slots.hour * 60 + 7, "has": [True] * n,
    })
    ent["day"] = pd.to_datetime(ent["day"])
    return panel, ent


def _event_df(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for c in ("declared_date", "d_ex"):
        df[c] = pd.to_datetime(df[c])
    if "seg" not in df:
        df["seg"] = "train"
    return df


# ---------------------------------------------------------------------------
# Tier 1: synthetic invariants
# ---------------------------------------------------------------------------


def test_load_events_rejects_test_rows():
    df = _event_df([
        {"secid": "S0", "family": "M1b", "declared_date": "2023-01-02",
         "d_ex": "2023-01-05", "dyield": 0.01, "seg": "test"},
    ])
    path = ROOT / ".tmp/g2_fake_events_test.parquet"
    df.to_parquet(path)
    try:
        with pytest.raises(AssertionError):
            hge.load_events(path)
    finally:
        path.unlink(missing_ok=True)


def test_usable_events_basis_bounds_and_dedupe():
    h = _syn_hourly(n_days=30, n_names=3)
    panel = hj.build_hourly_panels(h)
    days = hge.panel_trading_days(panel)
    assert days[0] == pd.Timestamp("2023-01-02")

    def _d(i: int) -> str:
        return days[i].date().isoformat()

    ev = _event_df([
        # M1b basis = declared_date -> first panel day >= declared
        {"secid": "S0", "family": "M1b", "declared_date": _d(0),
         "d_ex": _d(5), "dyield": 0.010},
        # M1a basis = d_ex
        {"secid": "S1", "family": "M1a", "declared_date": _d(1),
         "d_ex": _d(2), "dyield": 0.020},
        # out-of-secid -> dropped
        {"secid": "NOPE", "family": "M1b", "declared_date": _d(0),
         "d_ex": _d(1), "dyield": 0.02},
        # after val_end -> dropped (val_end set mid-panel; d(26) > val_end)
        {"secid": "S2", "family": "M1b", "declared_date": _d(26),
         "d_ex": _d(26), "dyield": 0.03},
        # collision on (S0, day0) with bigger |dyield| -> wins
        {"secid": "S0", "family": "M1b", "declared_date": _d(0),
         "d_ex": _d(5), "dyield": 0.025},
        # M1a vs M1b collision on (S1, day2), EQUAL |dyield| -> M1b tie-break
        {"secid": "S1", "family": "M1b", "declared_date": _d(2),
         "d_ex": _d(3), "dyield": 0.020},
    ])
    v_end = days[20]                              # mid-panel; d(26) > v_end
    out, audit = hge.usable_events(ev, panel, val_end=v_end)
    assert audit["out_of_secid"] == 1
    assert audit["after_val_end"] == 1
    assert audit["out_of_calendar"] == 0
    assert audit["n_usable"] == 2                # after dedupe of the 4 kept rows
    e0 = out[(out["secid"] == "S0") & (out["entry_day"] == days[0])]
    assert len(e0) == 1 and e0["dyield"].iloc[0] == pytest.approx(0.025)  # max |dy|
    e1 = out[(out["secid"] == "S1") & (out["entry_day"] == days[2])]
    assert len(e1) == 1 and e1["family"].iloc[0] == "M1b"                 # tie -> M1b
    assert set(out["family"]) == {"M1b"}                                  # M1a collided away
    assert out["direction"].tolist() == [hge.M1B_DIR] * 2


def test_usable_events_last_panel_day():
    h = _syn_hourly(n_days=20, n_names=1)
    panel = hj.build_hourly_panels(h)
    days = hge.panel_trading_days(panel)
    ev = _event_df([{"secid": "S0", "family": "M1a",
                     "declared_date": days[-1].date().isoformat(),
                     "d_ex": days[-1].date().isoformat(), "dyield": 0.01}])
    out, audit = hge.usable_events(ev, panel)      # default val_end = VAL_END >> panel
    assert audit["n_usable"] == 1
    assert out["entry_day"].iloc[0] == days[-1]    # d_ex = last panel day -> kept
    # basis beyond the calendar -> dropped
    ev2 = _event_df([{"secid": "S0", "family": "M1a",
                      "declared_date": "2099-01-01", "d_ex": "2099-01-01",
                      "dyield": 0.01}])
    _, a2 = hge.usable_events(ev2, panel)
    assert a2["n_usable"] == 0 and a2["out_of_calendar"] == 1


def test_build_event_scores_pit_and_sides():
    h = _syn_hourly(n_days=10, n_names=3, seed=5)
    panel = hj.build_hourly_panels(h)
    days = hge.panel_trading_days(panel)
    ev = _event_df([
        {"secid": "S0", "family": "M1b", "declared_date": days[3].isoformat(),
         "d_ex": days[3].isoformat(), "dyield": 0.02},
        {"secid": "S1", "family": "M1a", "declared_date": days[3].isoformat(),
         "d_ex": days[3].isoformat(), "dyield": 0.03},
    ])
    ev, _ = hge.usable_events(ev, panel)
    sdf, sides = hge.build_event_scores(panel, ev, "presence")
    assert sdf.shape == (panel.n, panel.m)
    assert sides.shape == (panel.n, panel.m)
    col_of = {s: i for i, s in enumerate(panel.secids)}
    day_slots = [s for s in range(panel.n) if panel.slot_day[s] == days[3]]
    for s in day_slots:
        assert sides[s, col_of["S0"]] == hge.M1B_DIR and np.isfinite(sdf.iloc[s, col_of["S0"]])
        assert sides[s, col_of["S1"]] == hge.M1A_DIR and np.isfinite(sdf.iloc[s, col_of["S1"]])
    # scores finite ONLY on the entry day (PIT — no lingering signal)
    for s in range(panel.n):
        if panel.slot_day[s] != days[3]:
            assert not np.isfinite(sdf.iloc[s, col_of["S0"]])
            assert not np.isfinite(sdf.iloc[s, col_of["S1"]])
            assert sides[s, col_of["S0"]] == 0 and sides[s, col_of["S1"]] == 0
    # dyield mode ranks same-day candidates by the raw PIT yield
    sdf_dy, _ = hge.build_event_scores(panel, ev, "dyield")
    s = day_slots[0]
    assert sdf_dy.iloc[s, col_of["S1"]] == pytest.approx(0.03)
    assert sdf_dy.iloc[s, col_of["S0"]] == pytest.approx(0.02)


def test_event_placebo_preserves_rate_and_is_seeded():
    h = _syn_hourly(n_days=60, n_names=6, seed=9)
    panel = hj.build_hourly_panels(h)
    days = hge.panel_trading_days(panel)
    ev = _event_df([
        {"secid": f"S{i % 6}", "family": ("M1b" if i % 2 else "M1a"),
         "declared_date": days[i].isoformat(), "d_ex": days[i].isoformat(),
         "dyield": 0.01 + i * 1e-4}
        for i in range(len(days))
    ])
    ev, _ = hge.usable_events(ev, panel)
    p1 = hge.event_placebo(ev, panel, seed=20261218)
    p2 = hge.event_placebo(ev, panel, seed=20261218)
    p3 = hge.event_placebo(ev, panel, seed=1)
    pd.testing.assert_frame_equal(p1, p2)
    # same secid / direction multiset per month (rate preserved), assignments changed
    assert sorted(p1["secid"].tolist()) == sorted(ev["secid"].tolist())
    assert sorted(p1["direction"].tolist()) == sorted(ev["direction"].tolist())
    assert set(p1["family"]) == set(ev["family"])
    diff = (p1["secid"].to_numpy() != ev["secid"].to_numpy()) | \
        (p1["direction"].to_numpy() != ev["direction"].to_numpy())
    assert diff.any(), "placebo identical to real assignment"
    diff2 = (p1[["secid", "direction"]].to_numpy()
             != p3[["secid", "direction"]].to_numpy())
    assert diff2.any(), "placebo not seeded"


def test_short_mirror_unit_invariants():
    entry = peak = 100.0
    level = entry * 1.10                       # SL above entry (mirror)
    tp = entry * 0.80                          # TP below entry (mirror)
    # falling price -> trailing only down, level only down, invariant holds
    close = 98.0
    peak, level, tp = hj._stop_review_short(entry, level, tp, close, peak,
                                            trail=0.08, tp_dist=0.20)
    assert level <= 100.0 * 1.10 + 1e-9        # level never up
    assert close - tp >= 2.0 * (level - close) - 1e-9   # px - tp >= 2*(level - px)
    # rising price from the peak -> level does NOT move up (no trail up for shorts)
    _, level2, _ = hj._stop_review_short(entry, level, tp, 99.0, peak,
                                         trail=0.08, tp_dist=0.20)
    assert level2 == level
    # gap-fill short: open above the stop -> real fill is the open
    assert hj._gap_fill_exit_short("trail", 90.0, 92.0, 91.0, 80.0) == 92.0
    assert hj._gap_fill_exit_short("tp", 80.0, 79.0, 91.0, 80.0) == 79.0
    assert hj._gap_fill_exit_short("trail", 90.0, np.nan, 91.0, 80.0) == 90.0


def test_judge_short_book_profits_on_falling_price():
    # dip-and-recover path: short enters at ~100, falls to 78 (profit), the
    # bounce crosses the (trailed-down) stop -> realized gain; the long of the
    # same name is stopped early on the way down -> loss.
    prices = np.concatenate([np.linspace(100.0, 78.0, 14, endpoint=False),
                             np.linspace(78.0, 96.0, 12)])
    panel, ent = _trend_panel(prices)
    # event semantics: score finite ONLY at the entry slot (PIT), side fixed
    score = pd.DataFrame(np.full((panel.n, panel.m), np.nan),
                         index=panel.hidx, columns=panel.secids)
    score.iloc[0, 0] = 1.0
    common = dict(k=1, trail=0.08, tp=0.20, delay_min=7, warmup_days=0,
                  guards=False, allow=np.ones(panel.n, dtype=bool))
    sides = np.zeros((panel.n, panel.m), dtype=int)
    sides[0, 0] = -1
    short = hj.judge_rollout_hourly(panel, score, ent, sides=sides, **common)
    sides[0, 0] = 1
    long_ = hj.judge_rollout_hourly(panel, score, ent, sides=sides, **common)
    none = hj.judge_rollout_hourly(panel, score, ent, **common)      # sides=None
    # sides=None == explicit long-only (byte-identical)
    assert np.array_equal(np.nan_to_num(none.eq), np.nan_to_num(long_.eq))
    assert none.audit["lookahead_ok"] is True
    assert none.audit["n_test_in_aggregates"] == 0
    s_end = float(short.eq[np.isfinite(short.eq)][-1])
    l_end = float(long_.eq[np.isfinite(long_.eq)][-1])
    assert s_end > 1.0                      # short of a falling name profits
    assert l_end < 1.0                      # long of it loses
    assert s_end > l_end
    assert short.trades, "short book should realize the bounce via the trail"
    assert all(r >= 0.0 for r, _h, _reason in short.trades)
    assert any(reason == "trail" for _r, _h, reason in short.trades)


def test_sparse_ic_audit_honest_fail():
    h = _syn_hourly(n_days=30, n_names=4, seed=11)
    panel = hj.build_hourly_panels(h)
    # sparse event score: <= 2 finite cells per slot -> IC undefined -> gate FAIL
    score = pd.DataFrame(np.full((panel.n, panel.m), np.nan),
                         index=panel.hidx, columns=panel.secids)
    score.iloc[5, 0] = 1.0
    score.iloc[6, 1] = 1.0
    ic = hge.sparse_ic_audit(panel, score, min_names=20)
    assert ic["max_finite_per_slot"] <= 2
    assert ic["n_slots_with_ge_min_names"] == 0
    assert ic["mean_ic"] is None
    assert ic["meets_ic_bar"] is False
    # dense full-rank score (cross-sectional variation) -> IC computed
    dense = pd.DataFrame(
        np.tile(np.arange(panel.m) * 0.1, (panel.n, 1)),
        index=panel.hidx, columns=panel.secids)
    ic2 = hge.sparse_ic_audit(panel, dense, min_names=2)
    assert ic2["mean_ic"] is not None and np.isfinite(ic2["mean_ic"])
    assert ic2["n_ic_slots"] > 0


def test_apply_monthly_stop_floor():
    s = pd.Series([1.0, -0.031, -2.0, 0.5, -4.1])
    out = hge.apply_monthly_stop(s, floor=-3.0)
    assert out["worst_raw_pct"] == pytest.approx(-4.1)
    assert out["worst_stopped_pct"] == pytest.approx(-3.0)
    assert out["worst_stopped_ge_floor"] is True
    out2 = hge.apply_monthly_stop(pd.Series([-0.5, -2.5]), floor=-3.0)
    assert out2["worst_stopped_ge_floor"] is True


# ---------------------------------------------------------------------------
# Tier 2: frozen-cache / frozen-events parity (skipped without data)
# ---------------------------------------------------------------------------


@needs_data
def test_real_sf_ds1_usable_pit_and_audit():
    h = jm.load_hourly(CACHE)
    panel = hj.build_hourly_panels(h)
    events = hge.load_events(SF_DS1)               # asserts zero test rows
    assert "test" not in set(events["seg"])
    ev, audit = hge.usable_events(events, panel)
    assert audit["n_usable"] > 0
    assert set(ev["family"]).issubset({"M1a", "M1b"})
    # every usable event maps onto a panel trading day <= VAL_END
    days = set(hge.panel_trading_days(panel))
    assert set(ev["entry_day"]) <= days
    assert max(pd.Timestamp(d) for d in set(ev["entry_day"])) <= pd.Timestamp(jm.VAL_END)
    # no (secid, entry_day) duplicates after dedupe
    assert not ev.duplicated(["secid", "entry_day"]).any()
    # directions consistent with family
    assert set(ev.loc[ev["family"] == "M1a", "direction"]) == {hge.M1A_DIR}
    assert set(ev.loc[ev["family"] == "M1b", "direction"]) == {hge.M1B_DIR}


@needs_data
def test_real_event_book_and_sides_none_byte_identical():
    h = jm.load_hourly(CACHE)
    ent = pd.read_parquet(ENTRY)
    panel = hj.build_hourly_panels(h)
    events = hge.load_events(SF_DS1)
    ev, _ = hge.usable_events(events, panel)
    sdf, sides = hge.build_event_scores(panel, ev, "presence")
    assert int((sides != 0).sum()) == int(np.isfinite(sdf.to_numpy()).sum())
    book = hj.judge_rollout_hourly(panel, sdf, ent, k=5, trail=0.08, tp=0.20,
                                   delay_min=7, allow=None, sizing="plan",
                                   guards=True, sides=sides)
    assert np.isfinite(book.metrics["monthly_mean_pct"])
    assert np.isfinite(book.metrics["max_drawdown_pct"])
    assert book.audit["lookahead_ok"] is True
    assert book.audit["n_test_in_aggregates"] == 0
    assert book.latency["missed_share"] <= 0.01
    # byte-identical sides=None:
    book_lo = hj.judge_rollout_hourly(panel, sdf, ent, k=5, trail=0.08, tp=0.20,
                                      delay_min=7, allow=None, sizing="plan",
                                      guards=True, sides=np.full_like(sides,
                                                                      1, dtype=int))
    assert np.array_equal(np.nan_to_num(book_lo.eq), np.nan_to_num(
        hj.judge_rollout_hourly(panel, sdf, ent, k=5, trail=0.08, tp=0.20,
                                delay_min=7, allow=None, sizing="plan",
                                guards=True, sides=None).eq))
