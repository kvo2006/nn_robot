"""Tests for ``nn_robot.backtest.metrics`` (backtest-engine.md §6/§9).

Pure numeric fixtures only -- no network, no tokens, no data lake. Golden
values are taken from backtest-engine.md section 9 (Si golden: n=3, hit 1/3,
PF_net ~= 1.3668, expectancy_R ~= 0.1441) and the Wilson(100, 70) ~= 0.6041
golden. The module defaults are pinned to configs/validation.yaml ``split:``
(read-only YAML read here, never inside the module).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from nn_robot.backtest import metrics as mt

ROOT = Path(__file__).resolve().parents[1]
VALIDATION_YAML = ROOT / "configs" / "validation.yaml"

# --- Si golden constants (backtest-engine.md §9) -----------------------------
SL_DIST = 825.25      # sl_distance_rub for 1 contract, Si 1% SL
CASH = 73.64          # total_cash_round_rub (golden ACU base)
CONTRACTS = 1
C_R_CASH = CASH / (SL_DIST * CONTRACTS)   # 0.089233564...

# Segment test calendar: 30 candidate days starting 2026-01-05.
START = datetime(2026, 1, 5, tzinfo=timezone.utc)


@dataclass
class Tr:
    """Minimal TradeRecord stand-in (engine's dataclass, duck-typed).

    Only fields used by the metrics layer are populated; the rest default.
    """

    secid: str = "SiZ6"
    cluster: str = "currency"
    t0: datetime = field(default_factory=lambda: START)
    t1: datetime = field(default_factory=lambda: START)
    side: int = 1
    y: int = 0
    barrier: str = "time"
    is_timeout: bool = False
    gap_sl: bool = False
    entry: float = 82_525.0
    sl: float = 0.0
    tp: float = 0.0
    fill_price: float = 0.0
    r_multiple: float = 0.0
    money_per_point: float = 1.0
    notional_rub: float = 0.0
    sl_distance_rub: float = SL_DIST
    contracts: int = CONTRACTS
    c_R_cash: float = C_R_CASH
    c_R: float = C_R_CASH
    total_cash_round_rub: float = CASH
    net_R: float = 0.0
    net_rub: float = 0.0
    segment: str | None = None


def golden_trades() -> list[Tr]:
    """The three backtest-engine.md §9 trades (Si golden)."""
    a = Tr(
        y=1,
        r_multiple=1.70,
        barrier="tp",
        net_R=1.70 - C_R_CASH,
        net_rub=(1.70 - C_R_CASH) * SL_DIST * CONTRACTS,
    )
    b = Tr(
        y=0,
        r_multiple=-1.00,
        barrier="sl",
        net_R=-1.00 - C_R_CASH,
        net_rub=(-1.00 - C_R_CASH) * SL_DIST * CONTRACTS,
    )
    c = Tr(
        y=0,
        r_multiple=0.00,
        barrier="time",
        is_timeout=True,
        net_R=0.00 - C_R_CASH,
        net_rub=(0.00 - C_R_CASH) * SL_DIST * CONTRACTS,
    )
    return [a, b, c]


# ---------------------------------------------------------------------------
# wilson_lower_bound
# ---------------------------------------------------------------------------


def test_wilson_golden() -> None:
    """Wilson(100, 70) == 0.6041 (validation.yaml acceptance, abs 1e-4)."""
    assert mt.wilson_lower_bound(70, 100) == pytest.approx(0.6041, abs=1e-4)


def test_wilson_zero_n_is_none() -> None:
    """n == 0 has no CI -> None (never a division by zero)."""
    assert mt.wilson_lower_bound(0, 0) is None
    assert mt.wilson_lower_bound(5, 0) is None


def test_wilson_edge_fractions() -> None:
    """k == n -> LB < 1; k == 0 -> LB == 0 exactly (Wilson identity), both finite."""
    lb_all = mt.wilson_lower_bound(100, 100)
    lb_none = mt.wilson_lower_bound(0, 100)
    assert lb_all is not None and 0.0 < lb_all < 1.0
    assert lb_none is not None and 0.0 <= lb_none < 0.5
    assert lb_none == pytest.approx(0.0)


def test_wilson_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        mt.wilson_lower_bound(-1, 10)
    with pytest.raises(ValueError):
        mt.wilson_lower_bound(11, 10)
    with pytest.raises(ValueError):
        mt.wilson_lower_bound(-10, -5)
    with pytest.raises(ValueError):
        mt.wilson_lower_bound(5, 10, z=-1.0)
    with pytest.raises(ValueError):
        mt.wilson_lower_bound(5, 10, z=float("nan"))
    with pytest.raises(TypeError):
        mt.wilson_lower_bound("a", 10)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# compute_metrics -- golden Si arithmetic (backtest-engine.md §9)
# ---------------------------------------------------------------------------


def test_golden_si_metrics() -> None:
    """n=3, hit 1/3, PF_net ~= 1.3668, expectancy_R ~= 0.1441 (abs 1e-4)."""
    trades = golden_trades()
    m = mt.compute_metrics(trades, equity=250_000.0)
    assert m["n_trades"] == 3
    assert m["hit_rate"] == pytest.approx(1.0 / 3.0)
    assert m["profit_factor_net"] == pytest.approx(1.3668, abs=1e-4)
    assert m["expectancy_r"] == pytest.approx(0.1441, abs=1e-4)
    # raw (pre-cost) values: mean r_multiple and PF over raw R values.
    assert m["expectancy_r_raw"] == pytest.approx((1.70 - 1.00 + 0.00) / 3.0)
    assert m["pf_raw"] == pytest.approx(1.70 / 1.00)
    # hit rate equals the empirical fraction of winning labels (y == 1) --
    # costs never change the label property, only the money.
    assert m["hit_rate"] == pytest.approx(
        sum(1 for t in trades if int(t.y) > 0) / len(trades),
        abs=1e-15,
    )
    # wilson small-sample bound exists and is below the point estimate.
    assert m["wilson_lb_95"] is not None and 0.0 < m["wilson_lb_95"] < (1.0 / 3.0) + 1e-12


def test_golden_si_net_r_matches_engine_economy() -> None:
    """net_rub = (r_multiple - c_R_cash) * sl_distance_rub * contracts."""
    tr = golden_trades()[0]
    assert tr.net_R == pytest.approx(1.70 - C_R_CASH)
    assert tr.net_rub == pytest.approx((1.70 - C_R_CASH) * SL_DIST * CONTRACTS, abs=1e-9)


def test_monthly_dd_pct() -> None:
    """Losing Jan / winning Feb -> dd = min cumulative monthly / equity * 100."""
    t0_jan = datetime(2026, 1, 5, tzinfo=timezone.utc)
    t0_feb = datetime(2026, 2, 5, tzinfo=timezone.utc)
    trades = [
        Tr(y=0, t0=t0_jan, t1=t0_jan + timedelta(days=1), net_rub=-100.0),
        Tr(y=1, t0=t0_feb, t1=t0_feb + timedelta(days=1), net_rub=+50.0),
    ]
    m = mt.compute_metrics(trades, equity=1000.0)
    # monthly: Jan -100, Feb +50 -> cum [0, -100, -50] -> min -100 -> -10%.
    assert m["max_monthly_dd_pct"] == pytest.approx(-10.0)
    # Without equity the metric is not computed (stays None).
    assert mt.compute_metrics(trades, equity=None)["max_monthly_dd_pct"] is None


def test_trades_per_month_span() -> None:
    """n / calendar months covered by [min t0, max t1] (min 1 month)."""
    t0 = datetime(2026, 1, 10, tzinfo=timezone.utc)
    # t1 = t0 + 20 days crosses Jan -> Feb; span = 2 months.
    trades = [Tr(y=1 if i % 2 else 0, t0=t0 + timedelta(days=i),
                 t1=t0 + timedelta(days=i + 20), net_rub=10.0) for i in range(4)]
    assert mt.compute_metrics(trades, equity=250000.0)["trades_per_month"] == pytest.approx(2.0)
    # Single-month span clamps to 1 month (no division by zero).
    one = [Tr(y=1, t0=t0, t1=t0 + timedelta(hours=1), net_rub=5.0)]
    assert mt.compute_metrics(one, equity=250000.0)["trades_per_month"] == pytest.approx(1.0)


def test_empty_trades_no_division_by_zero() -> None:
    """Zero trades -> n_trades 0, every metric None (no div-by-zero)."""
    m = mt.compute_metrics([], equity=250_000.0)
    assert m["n_trades"] == 0
    for key, value in m.items():
        if key != "n_trades":
            assert value is None


def test_profit_factor_zero_loss_is_inf() -> None:
    """gross_loss == 0 -> profit factor +inf (spec §6)."""
    trades = [Tr(y=1, net_R=1.0, net_rub=100.0), Tr(y=1, net_R=0.5, net_rub=50.0)]
    assert mt.compute_metrics(trades)["profit_factor_net"] == float("inf")
    # all-loosers -> PF == 0.0 (no division by zero).
    loosers = [Tr(y=0, net_R=-1.0, net_rub=-50.0), Tr(y=0, net_R=-2.0, net_rub=-60.0)]
    assert mt.compute_metrics(loosers)["profit_factor_net"] == pytest.approx(0.0)


def test_pf_raw_zero_loss_is_inf() -> None:
    tr = [Tr(y=1, r_multiple=2.0, net_R=1.0, net_rub=10.0)]
    assert mt.compute_metrics(tr)["pf_raw"] == float("inf")


def test_sharpe_sortino_present_on_two_days() -> None:
    """Two distinct daily P&L days -> finite (or None-denominator) values."""
    t0 = START
    trades = [
        Tr(y=1, t0=t0, t1=t0 + timedelta(days=1), net_rub=100.0),
        Tr(y=0, t0=t0 + timedelta(days=2), t1=t0 + timedelta(days=3), net_rub=-50.0),
        Tr(y=1, t0=t0 + timedelta(days=4), t1=t0 + timedelta(days=5), net_rub=50.0),
    ]
    m = mt.compute_metrics(trades)
    # daily P&L = [100, -50, 50]: mean 33.33, std>0, downside>0 -> both finite.
    assert m["sharpe_annual"] is not None
    assert m["sortino_annual"] is not None


def test_non_finite_money_raises() -> None:
    trades = [Tr(y=1, net_R=1.0, net_rub=float("nan"))]
    with pytest.raises(ValueError):
        mt.compute_metrics(trades)
    with pytest.raises(ValueError):
        mt.compute_metrics([Tr(y=1, net_R=float("inf"), net_rub=1.0)])


# ---------------------------------------------------------------------------
# segment_metrics -- split masks on candidates + purge at attribution
# ---------------------------------------------------------------------------


def candidates(n: int = 30) -> list[datetime]:
    return [START + timedelta(days=i) for i in range(n)]


def segment_fixture(n: int = 30) -> tuple[list[Tr], list[datetime]]:
    """One trade per candidate; window = 1 hour (crosses only at boundary)."""
    cands = candidates(n)
    trades = [
        Tr(
            y=1 if i % 2 == 0 else 0,
            t0=c,
            t1=c + timedelta(hours=1),
            net_rub=100.0 if i % 2 == 0 else -80.0,
            net_R=1.0 if i % 2 == 0 else -0.8,
            r_multiple=1.0 if i % 2 == 0 else -0.8,
        )
        for i, c in enumerate(cands)
    ]
    return trades, cands


def test_segment_fractions_and_tail() -> None:
    """Chronological 70/15/15 on 30 candidates: val/test <= 15%, test is tail."""
    trades, cands = segment_fixture()
    overall, by_seg, _ = mt.segment_metrics(trades, cands)
    n_all = len(cands)
    # Hard fractions by sample count (chrono_split: 22/4/4 of 30).
    assert by_seg["val"]["n_trades"] / n_all <= 0.15 + 1e-12
    assert by_seg["test"]["n_trades"] / n_all <= 0.15 + 1e-12
    # Chronology: every test trade starts strictly after the val boundary
    # (val_end is the 26th candidate, cands[25]).
    val_end = cands[25]
    for t in trades:
        if t.segment == "test":
            assert t.t0 >= val_end
    # The overall count equals the sum of the segment counts (invariant).
    assert overall["n_trades"] == sum(
        by_seg[s]["n_trades"] for s in ("train", "val", "test")
    )


def test_segment_purge_at_boundary() -> None:
    """Trades whose window crosses their segment boundary are purged/not counted."""
    trades, cands = segment_fixture()
    n = len(cands)
    # Candidate indices: train 0..21, val 22..25, test 26..29 (chrono_split 70/15/15).
    assert n == 30
    assert len(trades) == 30
    tr_end_i = 21          # candidate whose t0 == train_end
    val_end_i = 25         # candidate whose t0 == val_end
    overall, by_seg, purged = mt.segment_metrics(trades, cands)
    # Exactly the two boundary candidates have a window that crosses it
    # (t1 = t0 + 1h > boundary) -> purged out of every attribution.
    assert purged == 2
    assert trades[tr_end_i].segment is None
    assert trades[val_end_i].segment is None
    # Segment counts exclude the purged boundary trade only.
    assert by_seg["train"]["n_trades"] == tr_end_i                      # 21
    assert by_seg["val"]["n_trades"] == val_end_i - tr_end_i - 1        # 3
    assert by_seg["test"]["n_trades"] == n - 1 - val_end_i              # 4
    # No interior candidate is purged.
    for i in (0, 10, tr_end_i - 1, val_end_i - 1, n - 1):
        assert trades[i].segment in ("train", "val", "test")


def test_segment_masks_use_all_candidates_not_trades() -> None:
    """Masks are derived from all candidate t0, not from executed trades only."""
    cands = candidates(30)
    # A sparse subset of the candidates is executed (every 3rd: 10 trades).
    trades = segment_fixture()[0][::3]
    executed_idx = set(range(0, 30, 3))
    assert len(trades) == 10
    overall, by_seg, purged = mt.segment_metrics(trades, cands)
    # Purges happen only on executed boundary-crossing candidates: index 21
    # (21 % 3 == 0), not 25 (25 % 3 != 0).
    assert purged == 1
    # Attribution uses the 30-candidate boundaries, so executed trades land in:
    #   train: {0,3,...,18}, val: {24}, test: {27}  (21 purged, 25 not executed).
    assert by_seg["train"]["n_trades"] == len({i for i in executed_idx if i < 21})
    assert by_seg["val"]["n_trades"] == 1
    assert by_seg["test"]["n_trades"] == 1
    # Invariant: overall watches only the counted (non-purged) trades.
    assert overall["n_trades"] == len(trades) - purged
    assert overall["n_trades"] == sum(
        by_seg[s]["n_trades"] for s in ("train", "val", "test")
    )
    # Purged trade is excluded from every segment and its .segment is None.
    assert trades[7].segment is None  # index 21 in the executed list -> 7th (0-based)
    assert trades[7].t0 == cands[21]


def test_segment_defaults_match_validation_yaml() -> None:
    """Module defaults must equal configs/validation.yaml split fractions."""
    split = yaml.safe_load(VALIDATION_YAML.read_text(encoding="utf-8"))["split"]
    assert mt.DEFAULT_TRAIN_FRACTION == pytest.approx(float(split["train_fraction"]))
    assert mt.DEFAULT_VALIDATION_FRACTION == pytest.approx(float(split["validation_fraction"]))
    assert mt.DEFAULT_TEST_FRACTION == pytest.approx(float(split["test_fraction"]))


def test_segment_requires_candidates() -> None:
    with pytest.raises(ValueError):
        mt.segment_metrics([], candidates(2))
    with pytest.raises(ValueError):
        mt.segment_metrics([Tr()], candidates(30), val=0.20)
