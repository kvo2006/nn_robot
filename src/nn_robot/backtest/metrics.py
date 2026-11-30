"""Backtest metrics (phase 2, step 7) -- pure functions, no I/O.

Spec: docs/architecture/backtest-engine.md sections 6 and 9, PROJECT_PLAN
section 8.3, configs/validation.yaml (acceptance: hit >= 0.70, Wilson LB >=
0.60 for n >= 100). Every function is deterministic and reads nothing from a
config file at call time; module-level defaults mirror configs/validation.yaml
``split:`` (a consistency test pins the two together).

:func:`wilson_lower_bound`  -- 95% Wilson lower bound for a hit rate.
:func:`profit_loss_pf`       -- (gross_profit, gross_loss, profit_factor) from
                               a sequence of net P&L values (no division by
                               zero: zero loss -> +inf, matching the spec).
:func:`compute_metrics`      -- the metrics table (backtest-engine.md section
                               6) for a list of TradeRecord-like objects.
:func:`segment_metrics`      -- overall + train/val/test segment metrics with
                               boundary purge at attribution.

Input contract for :func:`compute_metrics` / :func:`segment_metrics` is the
``TradeRecord`` schema (created by the engine): objects with attributes
``t0``/``t1`` (datetime-like), ``y`` (int), ``net_R``, ``net_rub``,
``r_multiple`` (float) and (for segment attribution) a writable ``segment``
slot. Duck-typed so the engine's dataclass is used as-is.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

from nn_robot.data.split import chrono_split

# Defaults mirror configs/validation.yaml ``split:`` (70/15/15); the test
# tests/test_metrics.py pins the two together so they cannot drift apart.
DEFAULT_TRAIN_FRACTION = 0.70
DEFAULT_VALIDATION_FRACTION = 0.15
DEFAULT_TEST_FRACTION = 0.15

TRADING_DAYS_PER_YEAR = 252          # daily-P&L annualisation factor
_Z95 = 1.96                          # two-sided 95% normal quantile (Wilson)


def wilson_lower_bound(k: int, n: int, z: float = _Z95) -> float | None:
    """95% Wilson lower bound for ``k`` successes out of ``n`` trials.

    ``p_hat = k/n``; ``LB = (p_hat + z^2/2n - z*sqrt(p_hat(1-p_hat)/n +
    z^2/4n^2)) / (1 + z^2/n)`` (backtest-engine.md section 6).

    Golden: ``wilson_lower_bound(70, 100) == 0.6041`` (abs tol 1e-4).

    ``n == 0`` has no CI -> returns ``None`` (never a division by zero).
    ``k`` must be an integer in ``[0, n]``; ``z`` must be finite and positive.
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise TypeError(f"k must be an int, got {k!r}")
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise TypeError(f"n must be an int, got {n!r}")
    if n == 0:
        return None
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"k must be in [0, n], got k={k}, n={n}")
    if isinstance(z, bool) or not isinstance(z, (int, float)):
        raise TypeError(f"z must be a number, got {z!r}")
    if not math.isfinite(z) or z <= 0:
        raise ValueError(f"z must be finite and > 0, got {z!r}")

    p_hat = int(k) / int(n)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p_hat + z2 / (2.0 * n)
    margin = z * math.sqrt(p_hat * (1.0 - p_hat) / n + z2 / (4.0 * n * n))
    return (center - margin) / denom


def profit_factor_from_loss(gross_profit: float, gross_loss: float) -> float:
    """``gross_profit / gross_loss``; zero loss -> ``+inf`` (backtest-engine.md §6)."""
    if not (isinstance(gross_profit, (int, float)) and math.isfinite(gross_profit)):
        raise ValueError(f"gross_profit must be finite, got {gross_profit!r}")
    if not (isinstance(gross_loss, (int, float)) and math.isfinite(gross_loss)):
        raise ValueError(f"gross_loss must be finite, got {gross_loss!r}")
    if gross_profit < 0.0 or gross_loss < 0.0:
        raise ValueError("gross profit/loss must be non-negative (loss is abs)")
    if gross_loss == 0.0:
        return float("inf")
    return gross_profit / gross_loss


def profit_loss_pf(values: Sequence[float]) -> tuple[float, float, float]:
    """(gross_profit, gross_loss, PF) from a sequence of P&L values.

    ``gross_profit = sum(v for v > 0)``, ``gross_loss = -sum(v for v < 0)``.
    Reused by ``stress.cost_sensitivity`` for the cost-multiplied P&L so the
    profit-factor definition is defined exactly once.
    """
    v = np.asarray(list(values), dtype=float)
    if v.ndim != 1:
        raise ValueError("values must be 1-D")
    if np.any(~np.isfinite(v)):
        raise ValueError("P&L values must all be finite")
    gross_profit = float(v[v > 0.0].sum())
    gross_loss = float(-v[v < 0.0].sum())
    return gross_profit, gross_loss, profit_factor_from_loss(gross_profit, gross_loss)


def _empty_metrics() -> dict[str, Any]:
    """Metric dict for a zero-trade batch: no metric defined (all None)."""
    return {
        "n_trades": 0,
        "hit_rate": None,
        "wilson_lb_95": None,
        "gross_profit_net": None,
        "gross_loss_net": None,
        "profit_factor_net": None,
        "expectancy_r": None,
        "expectancy_r_raw": None,
        "pf_raw": None,
        "trades_per_month": None,
        "max_monthly_dd_pct": None,
        "sharpe_annual": None,
        "sortino_annual": None,
    }


def _daily_pnl_risk(trades: Sequence[Any]) -> tuple[float | None, float | None]:
    """Annualised sharpe/sortino on daily P&L marked by ``t1`` date (UTC).

    Daily P&L = sum of ``net_rub`` per calendar day of ``t1``, sorted
    chronologically. Annualised with ``sqrt(252)`` (fixed equity -- the metric
    is scale-dependent and therefore informational only, backtest-engine.md
    section 6). ``None`` when fewer than two trading days or when the
    denominator is zero. Population std (ddof=0).
    """
    if len(trades) < 2:
        return None, None
    series = pd.Series(
        [float(t.net_rub) for t in trades],
        index=pd.to_datetime([t.t1 for t in trades], utc=True),
    )
    daily = series.groupby(series.index.normalize()).sum().to_numpy(dtype=float)
    daily = np.sort(daily)
    if len(daily) < 2:
        return None, None
    mean = float(daily.mean())
    std = float(daily.std(ddof=0))
    downside = float(np.sqrt(np.mean(np.minimum(daily, 0.0) ** 2)))
    sharpe = mean / std * math.sqrt(TRADING_DAYS_PER_YEAR) if std > 0.0 else None
    sortino = (
        mean / downside * math.sqrt(TRADING_DAYS_PER_YEAR)
        if downside > 0.0
        else None
    )
    return sharpe, sortino


def compute_metrics(trades: Sequence[Any], equity: float | None = None) -> dict[str, Any]:
    """Full metrics table (backtest-engine.md section 6) for ``trades``.

    ``equity`` (plan capital, RUB) enables ``max_monthly_dd_pct``; when it is
    ``None`` the metric is reported as ``None`` (not computed). Never divides
    by zero: empty trades and degenerate denominators are ``None``, zero gross
    loss yields ``profit_factor == +inf`` (per spec).
    """
    n = len(trades)
    if n == 0:
        return _empty_metrics()

    y = np.asarray([int(t.y) for t in trades], dtype=float)
    net_rub = np.asarray([float(t.net_rub) for t in trades], dtype=float)
    net_R = np.asarray([float(t.net_R) for t in trades], dtype=float)
    r_raw = np.asarray([float(t.r_multiple) for t in trades], dtype=float)
    if np.any(~np.isfinite(net_rub)) or np.any(~np.isfinite(net_R)) or np.any(~np.isfinite(r_raw)):
        raise ValueError("trades carry non-finite money/R values")

    k_hits = int((y > 0).sum())
    hit_rate = float(y.mean())
    wilson = wilson_lower_bound(k_hits, n)

    gross_profit_net, gross_loss_net, pf_net = profit_loss_pf(net_rub)
    # Raw (pre-cost) profit factor in R units -- profitability before costs.
    gross_profit_raw = float(r_raw[r_raw > 0.0].sum())
    gross_loss_raw = float(-r_raw[r_raw < 0.0].sum())
    pf_raw = profit_factor_from_loss(gross_profit_raw, gross_loss_raw)

    # --- trades per month: calendar months covered by [min t0, max t1] --------
    t0_min = pd.Timestamp(min(pd.to_datetime(t.t0, utc=True) for t in trades))
    t1_max = pd.Timestamp(max(pd.to_datetime(t.t1, utc=True) for t in trades))
    months_span = (t1_max.year - t0_min.year) * 12 + (t1_max.month - t0_min.month) + 1
    trades_per_month = n / float(max(1, months_span))

    # --- max monthly drawdown (% of equity): cumulative monthly net_rub ------
    max_monthly_dd_pct: float | None = None
    if equity is not None:
        if isinstance(equity, bool) or not isinstance(equity, (int, float)):
            raise TypeError(f"equity must be a number, got {equity!r}")
        if not math.isfinite(equity) or equity <= 0:
            raise ValueError(f"equity must be finite and > 0, got {equity!r}")
        monthly = pd.Series(
            [float(t.net_rub) for t in trades],
            index=pd.to_datetime([t.t1 for t in trades], utc=True),
        )
        # Calendar-month buckets via (year, month) keys -- keeps chronology and
        # avoids a tz-dropping Period conversion warning.
        per_month = monthly.groupby(
            monthly.index.map(lambda ts: (ts.year, ts.month))
        ).sum()
        if len(per_month):
            cum = np.concatenate(([0.0], np.cumsum(per_month.to_numpy(dtype=float))))
            max_monthly_dd_pct = float(cum.min() / equity * 100.0)

    sharpe, sortino = _daily_pnl_risk(trades)

    return {
        "n_trades": n,
        "hit_rate": hit_rate,
        "wilson_lb_95": wilson,
        "gross_profit_net": gross_profit_net,
        "gross_loss_net": gross_loss_net,
        "profit_factor_net": pf_net,
        "expectancy_r": float(net_R.mean()),
        "expectancy_r_raw": float(r_raw.mean()),
        "pf_raw": pf_raw,
        "trades_per_month": trades_per_month,
        "max_monthly_dd_pct": max_monthly_dd_pct,
        "sharpe_annual": sharpe,
        "sortino_annual": sortino,
    }


def _assign_segment(trade: Any, seg: str | None) -> None:
    """Write ``segment`` onto the TradeRecord (duck-typed write slot)."""
    try:
        setattr(trade, "segment", seg)
    except AttributeError:  # frozen/slots class -- make the leak loud, not silent
        object.__setattr__(trade, "segment", seg)


def _validate_fractions(
    train: float, val: float, test: float
) -> tuple[float, float, float]:
    """Guard the split fractions (mirror nn_robot.data.split semantics)."""
    vals = {"train": train, "val": val, "test": test}
    for name, v in vals.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"{name} fraction must be a number, got {v!r}")
        if not math.isfinite(v) or not (0.0 < v < 1.0):
            raise ValueError(f"{name} fraction must be in (0, 1), got {v!r}")
    if val > 0.15 + 1e-12:
        raise ValueError(f"validation fraction {val} > 0.15 (hard limit)")
    if test > 0.15 + 1e-12:
        raise ValueError(f"test fraction {test} > 0.15 (hard limit)")
    if train + val + test > 1.0 + 1e-12:
        raise ValueError("train + val + test must not exceed 1.0")
    return float(train), float(val), float(test)


def segment_metrics(
    trades: Sequence[Any],
    all_candidates_t0: Sequence[Any],
    *,
    train: float = DEFAULT_TRAIN_FRACTION,
    val: float = DEFAULT_VALIDATION_FRACTION,
    test: float = DEFAULT_TEST_FRACTION,
    equity: float | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], int]:
    """Overall + train/val/test segment metrics (backtest-engine.md section 6).

    Split masks are computed **on all candidates** (``all_candidates_t0``,
    not just the executed trades) via ``nn_robot.data.split.chrono_split``
    (70/15/15, chronological, no purge/embargo at this attribution level).
    Boundary timestamps are derived from the candidate masks: ``train_end`` =
    max candidate ``t0`` in train, ``val_end`` = max candidate ``t0`` in val.
    Each executed trade is attributed by its own ``t0``:

    * ``t0 <= train_end`` -> train; ``t0 <= val_end`` -> val; else test.
    * **Purge at attribution**: a trade whose label window crosses the right
      boundary of its own segment (``t1 > boundary`` for train/val) is NOT
      counted anywhere and its ``.segment`` is set to ``None`` (purged).

    Returns ``(overall, by_segment, purged_count)`` where ``overall`` is
    computed on the non-purged trades (invariant: n_trades(overall) == sum of
    the three segment n_trades) and ``by_segment`` maps ``'train'``/``'val'``/
    ``'test'`` to their own :func:`compute_metrics` dicts. The writable
    ``segment`` attribute is set on every input TradeRecord.

    ``equity`` (plan capital, RUB) is forwarded to :func:`compute_metrics`
    to enable ``max_monthly_dd_pct``; ``None`` keeps it ``None``.
    """
    train, val, test = _validate_fractions(train, val, test)
    t0s = pd.to_datetime(np.asarray(list(all_candidates_t0)), utc=True)
    if len(t0s) < 3:
        raise ValueError(
            f"segment split needs >= 3 candidate t0 timestamps, got {len(t0s)}"
        )
    tr_mask, val_mask, _ = chrono_split(
        t0s,
        train_fraction=train,
        validation_fraction=val,
        test_fraction=test,
    )
    train_end = pd.Timestamp(t0s[tr_mask].max())
    val_end = pd.Timestamp(t0s[val_mask].max())

    buckets: dict[str, list[Any]] = {"train": [], "val": [], "test": []}
    purged = 0
    for trade in trades:
        a = pd.Timestamp(pd.to_datetime(trade.t0, utc=True))
        b = pd.Timestamp(pd.to_datetime(trade.t1, utc=True))
        if a <= train_end:
            seg, boundary = "train", train_end
        elif a <= val_end:
            seg, boundary = "val", val_end
        else:
            seg, boundary = "test", None
        if boundary is not None and b > boundary:
            purged += 1
            _assign_segment(trade, None)
            continue
        _assign_segment(trade, seg)
        buckets[seg].append(trade)

    overall_trades = [
        t for seg in ("train", "val", "test") for t in buckets[seg]
    ]
    overall = compute_metrics(overall_trades, equity=equity)
    by_segment = {
        seg: compute_metrics(buckets[seg], equity=equity)
        for seg in ("train", "val", "test")
    }
    return overall, by_segment, purged


__all__ = [
    "DEFAULT_TRAIN_FRACTION",
    "DEFAULT_VALIDATION_FRACTION",
    "DEFAULT_TEST_FRACTION",
    "wilson_lower_bound",
    "profit_factor_from_loss",
    "profit_loss_pf",
    "compute_metrics",
    "segment_metrics",
]
