"""Tests for nn_robot.data.labels_v2 (PROJECT_PLAN_V2 §3-§4, T3).

Deterministic little fixtures only -- no network, no tokens, no data lake.
Covers: daily triple-barrier (TP/SL-first/timeout/gap), PIT ATR (no lookahead),
roll/expiry/gap exclusion via the front calendar, time-based 70/15/15 split on
the trading-day axis with purge + embargo, and the train+val-only sweep with the
event-rate target logic (test never consulted).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.labels_v2 import (
    LABELS_V2_COLUMNS,
    DaySplit,
    LabelsV2Config,
    SweepConfig,
    day_axis_split,
    event_rate_table,
    label_daily_contract,
    linear_b_net,
    run_sweep,
    split_summary,
    sweep_grid,
)

# Canonical daily bar: O=100/H=101/L=99/C=100 -> TR=2 -> with atr_period=3 the
# Wilder ATR is 2.0 (atr_pct = 0.02) from the 3rd trading day onward. Decision
# bars anchored at index 15 use d_ref=14 -> atr_pct = 0.02 exactly.
CANON = (100.0, 101.0, 99.0, 100.0)

# Default-label-like config but with a *3-day* ATR period so fixtures reach a
# usable ATR fast and its value is hand-computable (2.0 / 2%).
def cfg(**kw) -> LabelsV2Config:
    data = dict(
        k_sl=2.0, k_tp=3.4, h_trading_days=3, atr_period=3,
        entry_slippage_bps=2.0, gap_slippage_bps=10.0,
        window_utc_min=["15:45", "16:05"],
        split_fractions=[0.70, 0.15, 0.15],
        purge_horizon="H", embargo_days=5,
    )
    data.update(kw)
    return LabelsV2Config.model_validate(data)


_CS = 1e4  # bps per unit (mirrors labels_v2._BPS)


def fdays(n: int, start: str = "2026-01-01") -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.bdate_range(start, periods=n))


def make_daily(n: int = 20, ohlc: dict[int, tuple[float, float, float, float]] | None = None,
               days: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """Daily bars; ``ohlc`` overrides absolute index -> (OPEN, HIGH, LOW, CLOSE)."""
    days = days if days is not None else fdays(n)
    rows = []
    for idx, d in enumerate(days):
        o, h, l, c = (CANON if ohlc is None else ohlc.get(idx, CANON))
        rows.append((pd.Timestamp(d).normalize(), o, h, l, c, 1000, 1))
    return pd.DataFrame(
        rows, columns=["TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE",
                       "VOLUME", "OPENPOSITION"])


def expected_levels(entry_open: float) -> dict[str, float]:
    entry = entry_open * (1.0 + 2.0 / _CS)  # entry slippage 2 bps, long
    return {"entry": entry,
            "sl": entry * (1.0 - 2.0 * 0.02),
            "tp": entry * (1.0 + 3.4 * 0.02)}


DECISION_IDX = 15  # decision at index 15 -> entry at 16, scan 16..18 (H=3)


def label_scene(ohlc: dict[int, tuple[float, float, float, float]],
                *, side: int = 1, n: int = 22, **kw) -> pd.DataFrame:
    daily = make_daily(n=n, ohlc=ohlc)
    out, _ = label_daily_contract(daily, config=cfg(**kw), side=side,
                                  contract_id="SiA9")
    return out


def scene_row(ohlc: dict[int, tuple[float, float, float, float]],
              *, side: int = 1, n: int = 22, **kw) -> pd.Series:
    """The labeled row for the DECISION_IDX decision day in the scene."""
    target = pd.Timestamp(fdays(n)[DECISION_IDX]).normalize()
    out = label_scene(ohlc, side=side, n=n, **kw)
    rows = out[out["day"] == target]
    assert len(rows) == 1, f"expected exactly one decision row for {target}"
    return rows.iloc[0]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_config_defaults_match_yaml() -> None:
    c = LabelsV2Config.from_yaml()
    # ADR-0020 refreeze: k_sl=1.0 / k_tp=1.65 / H=30 (was 1.5/3.0/7, ADR-0015).
    assert c.k_sl == 1.0 and c.k_tp == 1.65 and c.h_trading_days == 30
    assert c.entry_slippage_bps == 2.0 and c.gap_slippage_bps == 10.0
    assert c.atr_period == 14
    assert c.window_utc_min == ["15:45", "16:05"]
    assert c.split_fractions == [0.70, 0.15, 0.15]
    assert c.embargo_days == 5 and c.purge_horizon == "H"
    assert c.purge_trading_days() == 30  # purge = H (frozen 1.0/1.65/H30)


def test_config_rejects_bad_values() -> None:
    with pytest.raises(ValueError):
        cfg(split_fractions=[0.80, 0.15, 0.15])  # sum > 1
    with pytest.raises(ValueError):
        cfg(split_fractions=[0.70, 0.20, 0.10])  # val > 15%
    with pytest.raises(ValueError):
        cfg(split_fractions=[0.70, 0.10, 0.20])  # test > 15%
    with pytest.raises(ValueError):
        cfg(k_sl=0.0)
    with pytest.raises(ValueError):
        cfg(purge_horizon="lookback")  # only 'H' or int
    with pytest.raises(ValueError):
        cfg(window_utc_min=["15:45"])  # must be a pair


def test_sweep_config_defaults_match_yaml() -> None:
    s = SweepConfig.from_yaml()
    assert s.k_sl_min == 1.5 and s.k_sl_max == 1.75
    assert s.k_tp_min == 2.75 and s.k_tp_max == 3.25
    assert s.h_min == 6 and s.h_max == 7
    assert s.target_event_min == 0.09 and s.target_event_max == 0.15
    assert s.min_b_net == 1.9 and s.cost_r_estimate == 0.05
    assert s.min_cost_ok_share == 0.70


def test_sweep_grid_within_ranges() -> None:
    s = SweepConfig()
    grid = sweep_grid(s)
    assert len(grid) > 0
    for k_sl, k_tp, h in grid:
        assert s.k_sl_min <= k_sl <= s.k_sl_max
        assert s.k_tp_min <= k_tp <= s.k_tp_max
        assert s.h_min <= h <= s.h_max
    # deterministic
    assert sweep_grid(s) == grid


# ---------------------------------------------------------------------------
# Daily triple-barrier scenarios (ATR=0.02 from index 2)
# ---------------------------------------------------------------------------


def test_tp_first() -> None:
    ohlc = {DECISION_IDX: (100.0, 100.0, 100.0, 100.0),
            DECISION_IDX + 1: (100.0, 107.5, 96.2, 106.0)}  # high>=tp, low>sl
    row = scene_row(ohlc)
    lev = expected_levels(100.0)
    assert row["y"] == 1 and row["barrier"] == "tp"
    assert not row["is_timeout"] and not row["is_gap_sl"]
    assert row["side"] == 1
    assert row["entry"] == pytest.approx(lev["entry"])
    assert row["sl"] == pytest.approx(lev["sl"])
    assert row["tp"] == pytest.approx(lev["tp"])
    assert row["fill_price"] == pytest.approx(lev["tp"])
    assert row["day"] == pd.Timestamp(fdays(22)[DECISION_IDX]).normalize()
    assert "UTC" in str(row["decision_ts"].tz)


def test_sl_first_yields_negative1_r() -> None:
    ohlc = {DECISION_IDX: (100.0,) * 4,
            DECISION_IDX + 1: (100.0, 100.5, 95.5, 97.0)}  # low <= sl
    row = scene_row(ohlc)
    assert row["y"] == 0 and row["barrier"] == "sl"
    assert not row["is_timeout"] and not row["is_gap_sl"]
    assert row["fill_price"] == pytest.approx(expected_levels(100.0)["sl"])
    assert row["r_multiple"] == pytest.approx(-1.0, rel=1e-9)


def test_both_barriers_in_one_bar_is_sl() -> None:
    ohlc = {DECISION_IDX: (100.0,) * 4,
            DECISION_IDX + 1: (100.0, 107.5, 95.0, 100.0)}  # high>=tp AND low<=sl
    row = scene_row(ohlc)
    assert row["y"] == 0 and row["barrier"] == "sl"


def test_timeout_at_H_th_day() -> None:
    ohlc = {DECISION_IDX: (100.0,) * 4,
            DECISION_IDX + 1: (100.0, 100.5, 99.0, 100.0),
            DECISION_IDX + 2: (100.0, 100.5, 99.0, 100.0),
            DECISION_IDX + 3: (100.0, 100.5, 99.0, 100.0),
            DECISION_IDX + 4: (100.0, 90.0, 89.0, 89.0)}  # outside window (missed)
    row = scene_row(ohlc)
    assert row["y"] == 0 and row["barrier"] == "time"
    assert row["is_timeout"]
    # late SL outside the H window must not be scanned (t1 = D+H-th day)
    assert row["t1_ts"].date() == fdays(22)[DECISION_IDX + 3].date()
    assert row["fill_price"] == pytest.approx(100.0)


def test_gap_through_sl_fills_at_open_shifted() -> None:
    ohlc = {DECISION_IDX: (100.0,) * 4,
            DECISION_IDX + 1: (100.0, 100.5, 99.0, 100.0),   # no touch
            DECISION_IDX + 2: (95.0, 95.0, 90.0, 91.0)}      # opens <= sl -> gap
    row = scene_row(ohlc)
    assert row["y"] == 0 and row["barrier"] == "sl"
    assert row["is_gap_sl"]
    expected_fill = 95.0 * (1.0 - 10.0 / _CS)
    assert row["fill_price"] == pytest.approx(expected_fill)
    assert row["r_multiple"] < -1.0


def test_short_is_mirrored() -> None:
    ohlc = {DECISION_IDX: (100.0,) * 4,
            DECISION_IDX + 1: (100.0, 103.0, 93.0, 94.0)}  # low<=tp, high<sl
    row = scene_row(ohlc, side=-1)
    entry = 100.0 * (1.0 - 2.0 / _CS)
    sl = entry * (1.0 + 2.0 * 0.02)
    tp = entry * (1.0 - 3.4 * 0.02)
    assert row["y"] == 1 and row["barrier"] == "tp"
    assert row["entry"] == pytest.approx(entry)
    assert row["sl"] == pytest.approx(sl) and row["tp"] == pytest.approx(tp)
    assert sl > entry > tp


def test_short_gap_through_sl() -> None:
    ohlc = {DECISION_IDX: (100.0,) * 4,
            DECISION_IDX + 1: (100.0, 100.0, 99.0, 100.0),   # no touch
            DECISION_IDX + 2: (105.0, 105.5, 100.0, 102.0)}  # opens >= sl -> gap
    row = scene_row(ohlc, side=-1)
    assert row["y"] == 0 and row["barrier"] == "sl" and row["is_gap_sl"]
    expected_fill = 105.0 * (1.0 + 10.0 / _CS)
    assert row["fill_price"] == pytest.approx(expected_fill)


def test_pit_atr_no_lookahead() -> None:
    """Decision day's own OHLC must never affect its label (ATR <= D-1, entry
    from D+1, barriers from D+1..D+H)."""
    base = {DECISION_IDX: (100.0,) * 4,
            DECISION_IDX + 1: (100.0, 107.5, 96.2, 106.0)}
    out_a = scene_row(base)
    shocked = dict(base)
    shocked[DECISION_IDX] = (999.0, 999.0, 1.0, 999.0)  # absurd D OHLC
    out_b = scene_row(shocked)
    pd.testing.assert_series_equal(out_a, out_b)  # type: ignore[call-arg]


def test_schema_and_dtypes() -> None:
    ohlc = {DECISION_IDX: (100.0,) * 4,
            DECISION_IDX + 1: (100.0, 107.5, 96.2, 106.0)}
    out = label_scene(ohlc)
    assert out.columns.tolist() == LABELS_V2_COLUMNS
    assert out["y"].dtype == np.int8
    assert out["side"].dtype == np.int8
    assert out["is_timeout"].dtype == bool
    assert out["is_gap_sl"].dtype == bool
    assert out["h"].dtype == np.int64
    assert out["k_sl"].iloc[0] == 2.0 and out["k_tp"].iloc[0] == 3.4


def test_deterministic_labeling() -> None:
    ohlc = {DECISION_IDX: (100.0,) * 4,
            DECISION_IDX + 1: (100.0, 107.5, 96.2, 106.0)}
    a, _ = label_daily_contract(make_daily(n=22, ohlc=ohlc), config=cfg(),
                                side=1, contract_id="SiA9")
    b, _ = label_daily_contract(make_daily(n=22, ohlc=ohlc), config=cfg(),
                                side=1, contract_id="SiA9")
    pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------------------
# Front calendar: roll / expiry / gap exclusion
# ---------------------------------------------------------------------------


def make_front(days: pd.DatetimeIndex, contract: str = "SiA9",
               other: str = "SiB9", dbe: int = 5, switch_from: int | None = None,
               gap_idx: set[int] | None = None,
               roll_from: int | None = None) -> pd.DataFrame:
    """Family front calendar mirroring front_v2 rows for the given days."""
    gap_idx = gap_idx or set()
    rows = []
    prev: str | None = None
    for idx, d in enumerate(days):
        secid = other if (switch_from is not None and idx >= switch_from) else contract
        dte = 60 - idx
        is_gap = idx in gap_idx
        is_roll = (dte <= dbe) or (roll_from is not None and idx >= roll_from)
        rows.append({
            "asset": "Si", "cluster": "currency", "secid": secid,
            "day": pd.Timestamp(d).normalize(), "days_to_expiry": float(dte),
            "is_roll_window": bool(is_roll), "front_switch": bool(prev and secid != prev),
            "oi": 1.0, "volume": 1.0, "n_candidates": 1, "is_gap": is_gap,
        })
        prev = secid
    return pd.DataFrame(rows)


def _label_with_front(n: int = 25, contract: str = "SiA9", **front_kw) -> pd.DataFrame:
    days = fdays(n)
    daily = make_daily(n=n)
    front = make_front(days, contract=contract, **front_kw)
    out, meta = label_daily_contract(daily, config=cfg(), side=1,
                                     contract_id=contract, front_family=front)
    return out, meta


def test_front_gate_only_labels_front_days() -> None:
    out, meta = _label_with_front()
    # Without any switch/roll the contract is front every day: labels exist.
    assert meta["n_labeled"] > 0
    assert meta["n_excluded_not_front"] == 0
    assert meta["n_excluded_roll"] == 0
    assert len(out) == meta["n_labeled"]


def test_decision_day_not_front_is_skipped() -> None:
    switch_from = 16  # from day idx 16 contract A is no longer front
    out, meta = _label_with_front(switch_from=switch_from)
    # All decisions whose window touches day 16+ are excluded.
    assert meta["n_excluded_not_front"] >= 1
    # No labeled decision lies on or after the switch day.
    switch_day = fdays(25)[switch_from]
    assert (out["day"] >= switch_day).sum() == 0


def test_roll_within_window_excluded() -> None:
    # Front switches at day idx 17 (inside the decision-15 window 15..18).
    switch_from = 17
    out, meta = _label_with_front(switch_from=switch_from)
    assert meta["n_excluded_roll"] >= 1
    later = fdays(25)
    # every decision whose vertical window spans the switch is gone
    for _, row in out.iterrows():
        idx = int(np.searchsorted(later, row["day"]))
        assert not (14 <= idx <= 17)


def test_expiry_week_within_window_excluded() -> None:
    # Contract stays front, but enters its expiry week (dte <= dbe) at idx 17.
    roll_from = 17
    out, meta = _label_with_front(roll_from=roll_from)
    assert meta["n_excluded_roll"] >= 1
    later = fdays(25)
    # Windows starting far enough before idx 17 that span it are gone.
    for _, row in out.iterrows():
        idx = int(np.searchsorted(later, row["day"]))
        assert idx + 3 < 17  # no surviving label spans the expiry-week start


def test_front_gap_day_within_window_excluded() -> None:
    gap_idx = {18}  # a gap day inside the decision-16 window 16..19
    out, meta = _label_with_front(gap_idx=gap_idx)
    assert meta["n_excluded_roll"] >= 1
    later = fdays(25)
    # every decision whose vertical window (idx..idx+3) covers the gap day is gone
    for _, row in out.iterrows():
        idx = int(np.searchsorted(later, row["day"]))
        assert not (15 <= idx <= 18)


def test_expiry_fallback_without_front() -> None:
    # No front calendar, but an explicit expiry: labels whose window reaches the
    # expiry date must be dropped.
    days = fdays(25)
    daily = make_daily(n=25)
    expiry = pd.Timestamp(days[18]).date()  # window (15..18) touches it
    out, meta = label_daily_contract(daily, config=cfg(), side=1,
                                     contract_id="SiA9", expiry=expiry)
    assert meta["n_excluded_roll"] >= 1
    assert len(out) == 0 or (out["day"] < pd.Timestamp(days[15])).all()


# ---------------------------------------------------------------------------
# Time-based split (day axis)
# ---------------------------------------------------------------------------


def test_day_axis_split_703015_tail() -> None:
    days = fdays(400, "2025-01-01")
    s = day_axis_split(days)
    n = 400
    assert s.n_train + s.n_val + s.n_test == n
    assert s.n_val / n <= 0.15 + 1e-12
    assert s.n_test / n <= 0.15 + 1e-12
    assert s.n_test == int(np.floor(n * 0.15))  # 60 = last contiguous tail
    np.testing.assert_array_equal(s.test_idx, np.arange(n - s.n_test, n))
    assert s.boundary_train_val == pd.Timestamp(days[s.n_train]).normalize()
    assert s.boundary_val_test == pd.Timestamp(days[s.n_train + s.n_val]).normalize()


def test_day_axis_split_rejects_bad_fractions() -> None:
    days = fdays(100)
    with pytest.raises(ValueError):
        day_axis_split(days, validation_fraction=0.20)
    with pytest.raises(ValueError):
        day_axis_split(days, test_fraction=0.20)
    with pytest.raises(ValueError):
        day_axis_split(days, train_fraction=0.8, validation_fraction=0.15,
                       test_fraction=0.10)


def test_masks_purge_and_embargo_exact() -> None:
    days = fdays(100, "2025-01-01")
    s = day_axis_split(days)
    n_train, n_val = s.n_train, s.n_val  # 70, 15  -> test 15
    tr, va, te = s.masks(days, purge_days=3, embargo_days=5)

    exp_tr = np.zeros(100, dtype=bool); exp_tr[0:67] = True  # ord+3 < 70
    # base val [70,85), purge removes ord+3>=85 (>=82), embargo removes 70..74
    exp_va = np.zeros(100, dtype=bool); exp_va[75:82] = True
    # test [85,100), embargo removes 85..89
    exp_te = np.zeros(100, dtype=bool); exp_te[90:100] = True

    np.testing.assert_array_equal(tr, exp_tr)
    np.testing.assert_array_equal(va, exp_va)
    np.testing.assert_array_equal(te, exp_te)
    assert int(tr.sum()) + int(va.sum()) + int(te.sum()) < 100  # purged+embargoed


def test_no_labels_within_embargo() -> None:
    days = fdays(120, "2025-01-01")
    s = day_axis_split(days)
    n_train, n_val = s.n_train, s.n_val
    emb = 5
    tr, va, te = s.masks(days, purge_days=0, embargo_days=emb)
    ords = np.arange(len(days))
    # nothing val/test owns a decision day inside its segment's embargo window
    assert not ((ords >= n_train) & (ords < n_train + emb) & va).any()
    assert not ((ords >= n_train + n_val) & (ords < n_train + n_val + emb) & te).any()


def test_no_y1_within_embargo() -> None:
    """Even a frame where every day is y=1 has zero positives inside embargo
    after masks (the sweep/feature consumers see no test/val leakage)."""
    days = fdays(120, "2025-01-01")
    s = day_axis_split(days)
    lab = pd.DataFrame({"day": days, "y": 1, "r_multiple": 1.0,
                        "contract_id": "SiA9"})
    tr, va, te = s.masks(lab["day"], purge_days=3, embargo_days=5)
    n_train, n_val = s.n_train, s.n_val
    ords = np.arange(len(days))
    assert not ((ords >= n_train) & (ords < n_train + 5) & va).any()
    assert not ((ords >= n_train + n_val) & (ords < n_train + n_val + 5) & te).any()


def test_masks_reject_dates_outside_calendar() -> None:
    days = fdays(50)
    s = day_axis_split(days)
    with pytest.raises(ValueError, match="not present"):
        s.masks(pd.DatetimeIndex(["2021-01-01"]))


def test_split_summary_matches_masks_and_reports() -> None:
    """run.json split summary: totals and fractions match the masks, boundaries
    are the split's own, purge = H, embargo = 5 (acceptance, A6)."""
    days = fdays(200, "2024-01-01")
    daily = make_daily(n=200, days=days)
    out, _ = label_daily_contract(daily, config=cfg(), side=1,
                                  contract_id="SiA9")
    s = split_summary(cfg(), days, out)

    split = day_axis_split(days)  # default 70/15/15, same fractions as cfg()
    assert s["n_days_total"] == 200
    assert (s["n_days_train"], s["n_days_val"], s["n_days_test"]) == \
        (split.n_train, split.n_val, split.n_test)
    assert s["boundary_train_val"] == str(split.boundary_train_val.date())
    assert s["boundary_val_test"] == str(split.boundary_val_test.date())
    assert s["purge_days"] == cfg().h_trading_days   # "H" -> vertical
    assert s["embargo_days"] == cfg().embargo_days

    trm, vam, tem = split.masks(out["day"], purge_days=cfg().h_trading_days,
                                embargo_days=cfg().embargo_days)
    assert s["rows_train"] == int(trm.sum())
    assert s["rows_val"] == int(vam.sum())
    assert s["rows_test"] == int(tem.sum())
    assert s["y_train"] == int(out.loc[trm, "y"].sum())
    assert s["y_val"] == int(out.loc[vam, "y"].sum())
    assert s["y_test"] == int(out.loc[tem, "y"].sum())
    # never more rows than labeled, and a non-empty test tail
    assert s["rows_train"] + s["rows_val"] + s["rows_test"] <= len(out)
    assert s["y_test"] >= 0


# ---------------------------------------------------------------------------
# Sweep (train+val only)
# ---------------------------------------------------------------------------


def _synthetic_labels(days: pd.DatetimeIndex, event_step: int = 8,
                      test_only_events: bool = False) -> pd.DataFrame:
    """Deterministic daily decisions: y=1 every ``event_step``-th day unless
    ``test_only_events`` (then only the test tail carries events)."""
    n = len(days)
    split = day_axis_split(days)
    n_train = split.n_train
    y = np.zeros(n, dtype=int)
    for i in range(n):
        if test_only_events and i < n_train + split.n_val:
            continue
        if not test_only_events and i % event_step == 0:
            y[i] = 1
    return pd.DataFrame({
        "day": days.to_numpy(dtype="datetime64[ns]"),
        "y": y.astype(np.int8),
        "contract_id": "SiA9",
    })


def _label_fn(days: pd.DatetimeIndex, event_step: int = 8,
              test_only_events: bool = False):
    base = _synthetic_labels(days, event_step=event_step,
                             test_only_events=test_only_events)

    def fn(k_sl: float, k_tp: float, h: int) -> pd.DataFrame:
        df = base.copy()
        # r_multiple = b on TP, -1 on SL/timeout (slippage-net fill proxies)
        b = k_tp / k_sl
        df["r_multiple"] = np.where(df["y"] == 1, b, -1.0)
        df["h"] = h
        return df

    return fn


def test_sweep_selects_in_range_with_event_rate_logic() -> None:
    days = fdays(400, "2025-01-01")
    s = SweepConfig()
    report = run_sweep(
        _label_fn(days, event_step=8),
        s, trade_days=days, embargo_days=5, purge_days=None,
    )
    assert report.best is not None
    best = report.best
    assert s.k_sl_min <= best.k_sl <= s.k_sl_max
    assert s.k_tp_min <= best.k_tp <= s.k_tp_max
    assert s.h_min <= best.h <= s.h_max
    assert best.eligible
    # event-rate target logic: the chosen combo lands in [8%, 15%]
    assert s.target_event_min <= best.event_rate <= s.target_event_max
    # b net of costs >= 1.7 kept (linear branch)
    assert best.b_net >= s.min_b_net
    assert best.b_net == pytest.approx(linear_b_net(
        best.k_sl, best.k_tp, s.cost_r_estimate))


def test_sweep_cost_filter_uses_only_cost_ok_rows() -> None:
    """Cost-aware sweep: rate/EV on c_R-ok rows; low cost share is ineligible."""
    days = fdays(400, "2025-01-01")
    base = _label_fn(days, event_step=8)

    def fn(k_sl: float, k_tp: float, h: int) -> pd.DataFrame:
        df = base(k_sl, k_tp, h)
        # Half the rows fail the engine c_R filter; all positives are in the
        # failing half -> cost-aware event rate must be 0, not 8%.
        n = len(df)
        fail = np.arange(n) % 2 == 0
        df["c_R"] = np.where(fail, 0.20, 0.05)
        df["c_R_cash"] = np.where(fail, 0.08, 0.02)
        df["cost_ok"] = ~fail
        df.loc[fail, "y"] = 1
        return df

    s = SweepConfig(k_sl_min=1.5, k_sl_max=1.5, k_tp_min=2.5, k_tp_max=2.5,
                    h_min=5, h_max=5, min_cost_ok_share=0.70,
                    min_coverage=10)
    report = run_sweep(fn, s, trade_days=days, embargo_days=5)
    rec = report.records[0]
    assert rec.cost_ok_share == pytest.approx(0.5, abs=0.01)
    assert abs(rec.n_cost_ok - rec.coverage // 2) <= 1
    assert rec.event_rate == 0.0          # positives are all cost-rejected
    assert rec.eligible is False          # cost share < min_cost_ok_share
    # b_net uses the actual median c_R of cost-ok rows, not the 0.05 estimate
    assert rec.c_R_median == pytest.approx(0.05)
    assert rec.b_net == pytest.approx(2.5 / 1.5 - 0.05)


def test_sweep_never_uses_test() -> None:
    days = fdays(400, "2025-01-01")
    s = SweepConfig()
    # Events only on the test tail: a test-peeping sweep would report ~30%+
    # event rate. The honest sweep reads only train+val -> ~0 events.
    report = run_sweep(
        _label_fn(days, event_step=4, test_only_events=True),
        s, trade_days=days, embargo_days=5, purge_days=None,
    )
    assert report.best is None  # no eligible combo on train+val-only rates
    for rec in report.records:
        if rec.coverage:
            assert rec.event_rate == 0.0  # test never contributed


def test_sweep_metrics_agree_with_manual_train_val() -> None:
    days = fdays(400, "2025-01-01")
    s = SweepConfig(min_coverage=10)
    report = run_sweep(
        _label_fn(days, event_step=8),
        s, trade_days=days, embargo_days=5, purge_days=None,
    )
    split = day_axis_split(days)
    # recompute best's event rate manually on train|val with its own H
    df = _label_fn(days, event_step=8)(report.best.k_sl, report.best.k_tp, report.best.h)
    tr, va, _ = split.masks(df["day"], purge_days=report.best.h, embargo_days=5)
    manual = float(df[tr | va]["y"].mean())
    assert report.best.event_rate == pytest.approx(manual)


def test_sweep_deterministic() -> None:
    days = fdays(400, "2025-01-01")
    s = SweepConfig()
    r1 = run_sweep(_label_fn(days, event_step=8), s, trade_days=days)
    r2 = run_sweep(_label_fn(days, event_step=8), s, trade_days=days)
    assert r1.best == r2.best
    for a, b in zip(r1.records, r2.records):
        assert a == b


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def test_event_rate_table_monthly() -> None:
    days = fdays(40, "2026-11-02")
    lab = pd.DataFrame({
        "day": days, "y": [1, 1, 0, 1][: len(days)] * 10,
        "contract_id": ["SiA9"] * len(days),
    })
    tbl = event_rate_table(lab)
    assert {"contract_id", "month", "n", "n_tp", "event_rate"}.issubset(tbl.columns)
    assert tbl["n"].sum() == len(lab)
    assert tbl["n_tp"].sum() == int(lab["y"].sum())
    # rate in [0, 1]
    assert (tbl["event_rate"] >= 0).all() and (tbl["event_rate"] <= 1).all()


def test_event_rate_table_tolerates_object_day_from_concat() -> None:
    """Empty (len-0) frames leave ``day`` as object; concat of object+datetime
    degenerates the column. event_rate_table must coerce instead of crashing."""
    days = fdays(30, "2026-11-02")
    lab = pd.DataFrame({
        "day": [pd.Timestamp(d).normalize() for d in days],
        "y": [1, 0] * 15,
        "contract_id": ["SiA9"] * len(days),
    })
    lab["day"] = lab["day"].astype(object)  # emulate the pandas-3.0 concat bug
    tbl = event_rate_table(lab)
    assert tbl["n"].sum() == len(lab)
    assert tbl["n_tp"].sum() == 15
    # NaT rows (errors) are dropped, not counted
    lab2 = lab.copy()
    lab2["day"] = lab2["day"].astype("object")
    lab2.loc[0, "day"] = None
    tbl2 = event_rate_table(lab2)
    assert tbl2["n"].sum() == len(lab2) - 1
