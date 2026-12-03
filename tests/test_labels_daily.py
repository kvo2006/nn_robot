"""Synthetic tests for ``scripts/labels_daily.py`` W0.2 recheck-report stats.

No network / no tokens / no data lake. ``report_stats`` is loaded straight from
the script file (``scripts/`` is not a package) and exercised on tiny synthetic
front/label frames so the recheck-protocol arithmetic (segmentation on the
day axis without purge/embargo, cost-ok filtering with the margin basis, t1_k
holding via the front calendar, per-year base with the >=50-row bar, capacity
and throughput) is pinned without touching real artifacts.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.backtest.costs import CostModel, CostsConfig
from nn_robot.data.labels_v2 import LABELS_V2_COLUMNS, LabelsV2Config

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "labels_daily.py"

_ld = None  # module cache


def ld() -> "module":
    global _ld
    if _ld is None:
        spec = importlib.util.spec_from_file_location("labels_daily_under_test", SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _ld = mod
    return _ld


def _cfg(**kw) -> LabelsV2Config:
    data = dict(
        k_sl=1.0, k_tp=1.65, h_trading_days=30, atr_period=14,
        entry_slippage_bps=2.0, gap_slippage_bps=10.0,
        window_utc_min=["15:45", "16:05"],
        split_fractions=[0.70, 0.15, 0.15],
        purge_horizon="H", embargo_days=5,
    )
    data.update(kw)
    return LabelsV2Config.model_validate(data)


def _non_cost_ok() -> CostModel:
    # Defaults: commission_basis=notional -> go_ratios unused (hermetic unit test).
    return CostModel(CostsConfig())


def _front(trade_days: pd.DatetimeIndex, secid: str = "SiH9",
           asset: str = "Si") -> pd.DataFrame:
    return pd.DataFrame({"day": trade_days, "secid": secid, "asset": asset})


def _labels(rows: list[dict], trade_days: pd.DatetimeIndex,
            far_sl: float = 90.0) -> pd.DataFrame:
    """Rows are (day_idx, t1_idx, y, is_timeout, near_sl?) on the trade axis."""
    out = []
    for day_idx, t1_idx, y, is_timeout, near_sl in rows:
        out.append({
            "day": trade_days[day_idx], "decision_ts": trade_days[day_idx],
            "contract_id": "SiH9", "side": 1,
            "entry": 100.0, "sl": 99.0 if near_sl else far_sl, "tp": 120.0,
            "y": int(y), "barrier": "sl" if is_timeout else "tp",
            "is_timeout": bool(is_timeout), "is_gap_sl": False,
            "fill_price": 100.0, "r_multiple": 0.4, "atr_pct": 0.02,
            "t1_ts": trade_days[t1_idx],
            "k_sl": 1.0, "k_tp": 1.65, "h": 30,
        })
        for col in LABELS_V2_COLUMNS:
            _ = col  # keep schema import exercised
    df = pd.DataFrame(out)
    # subselect + reorder to the canonical schema; all required cols present.
    return df[LABELS_V2_COLUMNS]


def test_report_stats_basic_hand_computed() -> None:
    """Small frame with all-cost-ok rows: base/timeout/hold/cost share computable
    by hand; test rows are excluded from tv; per-year base is empty (<50 rows)."""
    days = pd.bdate_range("2026-01-01", periods=110)
    labels = _labels([
        (5, 7, 1, False, False),   # train, t1_k=2
        (6, 8, 1, False, False),   # train, t1_k=2
        (7, 9, 0, True, False),    # train timeout, t1_k=2
        (80, 83, 1, False, False),  # val, t1_k=3
        (85, 88, 0, True, False),   # val timeout, t1_k=3
        (100, 101, 1, False, False),  # test -> excluded from tv
    ], days)
    stats = ld().report_stats(
        labels, front=_front(days), config=_cfg(),
        families={"Si": (1.0, 0.0)}, go_ratios={}, cost_model=_non_cost_ok())
    # segmentation on the day axis: n=110 -> train 78 / val 16 / test 16;
    # tv = first 94 days, so the day-100 row is excluded.
    assert stats["n_tv"] == 5
    assert stats["n_cost_ok"] == 5
    assert stats["base_all"] == pytest.approx(3 / 5)     # (1+1+0+1+0)/5
    assert stats["base_cost_ok"] == pytest.approx(3 / 5)
    assert stats["cost_ok_share"] == pytest.approx(1.0)
    assert stats["timeout_share"] == pytest.approx(2 / 5)
    assert stats["avg_holding_days"] == pytest.approx(2.4, abs=1e-3)  # mean(2,2,2,3,3)
    # c_R with fee=0, tier1 0.04%: cash=2*(100*0.0004)=0.08, slip=0.12, dist=10
    # -> c_R=0.02 <= 0.10 (all cost-ok); b_net = 1.65 - 0.02.
    assert stats["c_R_median"] == pytest.approx(0.02, abs=1e-9)
    assert stats["b_net"] == pytest.approx(1.65 - 0.02, abs=1e-6)
    assert stats["ev_at_p070"] == pytest.approx(0.70 * (1.65 - 0.02) - 0.30,
                                                abs=1e-6)
    # capacity = n_cost_ok / (span_days / 30.44); throughput = 3 / (hold / 21).
    span = (days[85] - days[5]).days / ld().DAYS_PER_MONTH
    assert stats["capacity_per_month"] == pytest.approx(5 / span, abs=0.05)
    assert stats["throughput_cap_per_month"] == pytest.approx(3 / (2.4 / 21.0), abs=1e-3)
    # <50 rows -> no per-year base rows at all.
    assert stats["base_by_year"] == {}
    assert stats["year_base_min"] is None and stats["year_base_max"] is None


def test_report_stats_cost_ok_exclusion() -> None:
    """A near-SL row (c_R > max_cost_r) is filtered out of the ok subset: it
    stays in base_all but not in base_cost_ok / timeout / capacity."""
    days = pd.bdate_range("2026-01-01", periods=110)
    labels = _labels([
        (5, 7, 1, False, False),   # far sl 30 -> dist 70, cost-ok
        (6, 8, 1, False, True),    # near sl 99 -> dist 1 -> NOT cost-ok
        (7, 9, 0, True, False),    # far sl 30, cost-ok, timeout
    ], days, far_sl=30.0)
    stats = ld().report_stats(
        labels, front=_front(days), config=_cfg(),
        families={"Si": (1.0, 3.0)}, go_ratios={}, cost_model=_non_cost_ok())
    assert stats["n_tv"] == 3
    assert stats["n_cost_ok"] == 2
    assert stats["base_all"] == pytest.approx(2 / 3)   # y = 1,1,0
    assert stats["base_cost_ok"] == pytest.approx(1 / 2)  # only rows 0 and 2
    assert stats["cost_ok_share"] == pytest.approx(2 / 3)
    assert stats["timeout_share"] == pytest.approx(1 / 2)  # timeout only row 2
    # fee=3.0, notional basis: cash=2*(100*0.0004+3)=6.08, slip=100*12/1e4=0.12,
    # dist=70 -> c_R = 6.20/70 = 0.088571... (<= max_cost_r 0.10, cost-ok);
    # the report rounds the median to 6 dp.
    assert stats["c_R_median"] == pytest.approx(6.2 / 70, abs=1e-4)
    assert stats["year_base_min"] is None


def test_report_stats_year_base_and_empty() -> None:
    """Per-year base table: years with <50 cost-ok rows are dropped; min/max over
    the shown years; fully empty labels -> empty report dict."""
    # 760 trading days spanning 2024..2026: day_axis_split gives n_train=532,
    # n_val=114, so tv = day-index <= 645. Years are selected by actual calendar
    # year (robust to business-day counts per year).
    days = pd.bdate_range("2024-01-01", periods=760)
    n_val = int(np.floor(len(days) * 0.15))
    n_test = int(np.floor(len(days) * 0.15))
    tv_max_idx = len(days) - n_test - 1  # last val day index
    assert n_val == int(np.floor(760 * 0.15))

    def _pick(year: int, n: int, only_tv: bool = False) -> list[int]:
        idxs = [i for i in range(len(days)) if days[i].year == year
                and (not only_tv or i <= tv_max_idx)]
        step = max(1, len(idxs) // n)
        return [idxs[i] for i in range(0, len(idxs), step)][:n]

    rows = []
    # 2024: 10 rows -> below the *50-row per-year bar -> must be dropped.
    for i in _pick(2024, 10):
        rows.append((i, min(i + 3, len(days) - 1), int(i % 3 == 0), False, False))
    for i in _pick(2025, 55):
        rows.append((i, min(i + 3, len(days) - 1), int(i % 3 == 0), False, False))
    for i in _pick(2026, 55, only_tv=True):  # stays in train+val
        rows.append((i, min(i + 3, len(days) - 1), int(i % 3 == 0), False, False))
    labels = _labels(rows, days)
    stats = ld().report_stats(
        labels, front=_front(days), config=_cfg(),
        families={"Si": (1.0, 0.0)}, go_ratios={}, cost_model=_non_cost_ok())
    assert stats["n_tv"] == len(labels)  # every row is in train+val by construction
    assert stats["n_cost_ok"] == len(labels)
    years = pd.DatetimeIndex(labels["day"]).year
    counts = years.value_counts(sort=False)
    expect_show = {int(y): c for y, c in counts.items() if c >= 50}
    assert 2024 not in expect_show  # the small 2024 sample must be dropped
    assert set(expect_show) >= {2025, 2026}  # both big years kept (>=50 each)
    group = labels.assign(_yr=years).groupby("_yr")["y"].mean()
    for y in expect_show:
        assert stats["base_by_year"][str(y)] == pytest.approx(float(group[y]), abs=1e-6)
    assert set(stats["base_by_year"]) == {str(y) for y in expect_show}
    assert stats["year_base_min"] == pytest.approx(min(stats["base_by_year"].values()),
                                                   abs=1e-6)
    assert stats["year_base_max"] == pytest.approx(max(stats["base_by_year"].values()),
                                                   abs=1e-6)
    # capacity and throughput are finite and positive
    assert stats["capacity_per_month"] is not None and stats["capacity_per_month"] > 0
    assert stats["throughput_cap_per_month"] is not None
    assert stats["throughput_cap_per_month"] > 0

    empty = ld().report_stats(
        pd.DataFrame(columns=LABELS_V2_COLUMNS), front=_front(days), config=_cfg(),
        families={"Si": (1.0, 0.0)}, go_ratios={}, cost_model=_non_cost_ok())
    for key, value in empty.items():
        if key == "base_by_year":
            assert value == {}
        else:
            assert value is None or value == 0


def test_report_stats_margin_basis_real_yaml() -> None:
    """Production path: commission_basis=margin (ADR-0018) with real families /
    go_ratios from the project YAMLs; the report must run and yield finite c_R."""
    from nn_robot.backtest.costs import CostsConfig as CC

    days = pd.bdate_range("2026-01-01", periods=110)
    labels = _labels([(5, 7, 1, False, False), (6, 8, 1, False, False),
                      (7, 9, 0, True, False), (80, 83, 1, False, False),
                      (85, 88, 0, True, False)], days, far_sl=20.0)
    families = ld()._load_families(ld().DEFAULT_FAMILIES)
    go_ratios = ld()._load_go_ratios(ld().DEFAULT_FAMILIES)
    cm = CostModel(CC.from_yaml())
    assert cm.config.commission_basis == "margin"  # pin production basis
    stats = ld().report_stats(
        labels, front=_front(days), config=_cfg(),
        families=families, go_ratios=go_ratios, cost_model=cm)
    assert stats["n_tv"] == 5
    assert stats["n_cost_ok"] == 5  # far sl 20 -> dist 80 -> c_R 0.0987 <= 0.10
    assert np.isfinite(stats["c_R_median"])
    assert stats["year_base_min"] is None


def test_run_timestamp_deterministic() -> None:
    """Explicit (non-timestamp) run ids -> fixed created_utc for A1 byte parity;
    auto-formatted ids parse their embedded wall clock back."""
    fixed = ld()._run_timestamp("RUN-20261203-W02lab-1")
    assert fixed == ld().FIXED_RUN_UTC.isoformat()
    assert ld()._run_timestamp("RUN-20261203-W02lab-2") == fixed
    auto = ld()._run_timestamp("RUN-20261201-112000-b4cbe99")
    assert auto == "2026-12-01T11:20:00+00:00"
