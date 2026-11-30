"""Cost stress sensitivity (phase 2, step 7) -- pure, deterministic.

Spec: docs/architecture/backtest-engine.md section 7 (cost sensitivity),
configs/backtest.yaml ``stress.cost_multipliers``.

The outcome (barrier, r_multiple, fill) is fixed by the label; the stress
changes only the economy (cash). For a multiplier ``m`` the cash deducted per
trade becomes ``total_cash_round_rub * m``, i.e. the P&L recomputed as

    net_rub(m) = r_multiple * sl_distance_rub * contracts
                 - total_cash_round_rub * m

which collapses to the original ``net_rub`` for ``m == 1``. Hit rate never
changes (it is a label property). The profit-factor definition is exactly the
one from :mod:`nn_robot.backtest.metrics` (``profit_loss_pf``) -- no duplicate
math.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

from nn_robot.backtest.metrics import profit_loss_pf

# Mirrors configs/backtest.yaml ``stress.cost_multipliers`` (checked by a test).
DEFAULT_COST_MULTIPLIERS = (1.0, 1.5, 2.0)


def _validate_multipliers(
    cost_multipliers: Sequence[float],
) -> list[float]:
    """Each multiplier must be a finite positive number; return a unique list."""
    result: list[float] = []
    for m in cost_multipliers:
        if isinstance(m, bool) or not isinstance(m, (int, float)):
            raise TypeError(f"cost multiplier must be a number, got {m!r}")
        if not math.isfinite(m) or m <= 0:
            raise ValueError(f"cost multiplier must be finite and > 0, got {m!r}")
        if m not in result:
            result.append(float(m))
    if not result:
        raise ValueError("cost_multipliers must not be empty")
    return result


def _stressed_net(t: Any, m: float) -> float:
    """P&L in RUB under a cash multiplier ``m`` (backtest-engine.md §7/§3)."""
    r = float(t.r_multiple)
    sl_dist = float(t.sl_distance_rub)
    contracts = int(t.contracts)
    cash = float(t.total_cash_round_rub)
    if not (
        math.isfinite(r) and math.isfinite(sl_dist)
        and math.isfinite(cash) and contracts >= 1
    ):
        raise ValueError(
            "trade carries non-finite/malformed money fields "
            f"(r_multiple={t.r_multiple!r}, sl_distance_rub={t.sl_distance_rub!r}, "
            f"contracts={t.contracts!r}, total_cash_round_rub={t.total_cash_round_rub!r})"
        )
    return r * sl_dist * float(contracts) - cash * m


def cost_sensitivity(
    trades: Sequence[Any],
    cost_multipliers: Sequence[float] = DEFAULT_COST_MULTIPLIERS,
) -> dict[float, dict[str, Any]]:
    """PF_net / gross profit / gross loss under ``{1.0, 1.5, 2.0}`` cash costs.

    For each multiplier ``m`` every trade's cash is scaled by ``m`` (outcome
    untouched) and the stressed net P&L drives the aggregate:

    * ``pf_net``   -- profit factor over ``net_rub(m)``;
    * ``gross_profit`` / ``gross_loss`` -- RUB aggregates (loss as positive);
    * ``n_negative`` -- number of trades with ``net_rub(m) < 0`` (how many
      trades turn losing as costs rise).

    Returns a ``{multiplier: {...}}`` dict in input order (deduplicated).
    Deterministic and I/O-free; the tf/vt trades list is unchanged.
    """
    ms = _validate_multipliers(cost_multipliers)
    out: dict[float, dict[str, Any]] = {}
    for m in ms:
        nets = [_stressed_net(t, m) for t in trades]
        gross_profit, gross_loss, pf = profit_loss_pf(nets)
        out[m] = {
            "pf_net": pf,
            "gross_profit": gross_profit,
            "gross_loss": gross_loss,
            "n_negative": int(sum(1 for x in nets if x < 0.0)),
        }
    return out


__all__ = [
    "DEFAULT_COST_MULTIPLIERS",
    "cost_sensitivity",
]
