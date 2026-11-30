"""Position-sizing primitives (0.4% risk, margin/GO, floor).

Spec: ``docs/architecture/cost-model.md`` section 6 (sizing-примитивы),
``configs/risk.yaml`` (``risk_per_trade_pct: 0.40``,
``margin_utilization_max_pct: 35``, ``min_go_buffer_x: 2.5``), RULES section
7.2 (``sizing``) and section 8.2 (risk limits).

Every function is pure and deterministic -- money is ``float`` and nothing
reads a config file or touches I/O at call time. Module-level defaults mirror
``configs/risk.yaml``; a consistency test in ``tests/test_sizing.py`` pins the
two together so they cannot silently drift apart (same pattern as
``nn_robot.data.split``).

:func:`risk_rub`               -- capital at risk for one R in rubles.
:func:`contracts_for_risk`     -- whole-contract count for a risk budget with
                                  optional margin (GO) / free-buffer checks.
                                  Strict: returns ``(0, reason)``, never a
                                  silent zero.
:func:`equity_min_for_contract` -- minimum equity that fits one contract for a
                                  given 1R distance at the risk budget.
:func:`go_check`               -- margin utilization + free-buffer checks.
:func:`size_position`          -- structured wrapper returning a
                                  :class:`SizingResult`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from pydantic import BaseModel, Field

# Defaults mirror configs/risk.yaml (`risk:` block). They are the single
# source of the sizing assumptions; see the consistency test in test_sizing.py.
DEFAULT_RISK_PER_TRADE_PCT = 0.40          # % of equity for 1R (distance to SL)
DEFAULT_MARGIN_UTILIZATION_MAX_PCT = 35.0  # margin (GO) / equity cap, %
DEFAULT_MIN_GO_BUFFER_X = 2.5              # free funds >= 2.5 * GO


class SizingConfig(BaseModel):
    """Risk-budget parameters (configs/risk.yaml ``risk:``, cost-model.md §6).

    Defaults are exactly the YAML values so config and code cannot drift apart.
    """

    risk_per_trade_pct: float = Field(
        default=DEFAULT_RISK_PER_TRADE_PCT, gt=0.0
    )
    margin_utilization_max_pct: float = Field(
        default=DEFAULT_MARGIN_UTILIZATION_MAX_PCT, gt=0.0
    )
    min_go_buffer_x: float = Field(default=DEFAULT_MIN_GO_BUFFER_X, ge=0.0)


@dataclass(frozen=True)
class SizingResult:
    """Structured outcome of one sizing call (cost-model.md §4/§6 contract).

    ``go_usage_rub`` is ``None`` when no margin check was requested
    (``go_per_contract`` was not provided).
    """

    contracts: int
    risk_rub: float
    sl_distance_rub: float
    go_usage_rub: float | None
    equity: float
    ok: bool
    reason: str | None


def _validate_positive(name: str, value: float) -> None:
    """Reject non-numeric / non-finite / non-positive inputs loudly."""
    if not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")


def risk_rub(
    equity: float,
    risk_per_trade_pct: float = DEFAULT_RISK_PER_TRADE_PCT,
) -> float:
    """Capital at risk for one R (0.4% default) in rubles.

    ``risk_rub = equity * risk_per_trade_pct / 100``  (cost-model.md §6).
    Golden: ``risk_rub(250_000) == 1000.0``.
    """
    _validate_positive("equity", equity)
    _validate_positive("risk_per_trade_pct", risk_per_trade_pct)
    return equity * risk_per_trade_pct / 100.0


def equity_min_for_contract(
    sl_distance_rub: float,
    risk_per_trade_pct: float = DEFAULT_RISK_PER_TRADE_PCT,
) -> float:
    """Minimum equity at which one contract fits the risk budget.

    ``equity_min = sl_distance_rub / (risk_per_trade_pct / 100)`` (§6).
    Golden Si: ``equity_min_for_contract(825.25, 0.40) == 206312.5``
    (plan "~206 000 ₽").
    """
    _validate_positive("sl_distance_rub", sl_distance_rub)
    _validate_positive("risk_per_trade_pct", risk_per_trade_pct)
    return sl_distance_rub / (risk_per_trade_pct / 100.0)


def go_check(
    n: int,
    go_per_contract: float,
    equity: float,
    margin_utilization_max_pct: float = DEFAULT_MARGIN_UTILIZATION_MAX_PCT,
    min_go_buffer_x: float = DEFAULT_MIN_GO_BUFFER_X,
) -> tuple[bool, str | None]:
    """Margin (GO) utilization and free-buffer checks for ``n`` contracts.

    Checks (all satisfied -> ``(True, None)``, first failure -> ``(False,
    reason)``):

    - **utilization**: ``n * GO <= margin_utilization_max_pct * equity``
      (i.e. ``n * GO / equity <= margin_utilization_max_pct / 100``);
    - **buffer**: ``equity - n * GO >= min_go_buffer_x * n * GO`` (free funds
      at least the required multiple of the margin, default 2.5x).

    ``reason`` is a non-empty string carrying the actual numbers on failure.
    Golden Si: ``go_check(1, 12631.31, 250_000) == (True, None)``
    (12 631.31 <= 87 500; 237 368.69 >= 31 578.275).
    """
    if not isinstance(n, int):
        raise TypeError(f"n (contracts) must be an int, got {n!r}")
    if n < 0:
        raise ValueError(f"n (contracts) must be >= 0, got {n}")
    _validate_positive("go_per_contract", go_per_contract)
    _validate_positive("equity", equity)
    _validate_positive("margin_utilization_max_pct", margin_utilization_max_pct)
    if min_go_buffer_x < 0:
        raise ValueError(f"min_go_buffer_x must be >= 0, got {min_go_buffer_x}")

    go_usage = n * go_per_contract
    util_limit_rub = equity * (margin_utilization_max_pct / 100.0)
    utilization_pct = (go_usage / equity) * 100.0
    if go_usage > util_limit_rub:
        return (
            False,
            f"go_utilization: go_usage_rub={go_usage:.4f} "
            f"({utilization_pct:.4f}% of equity) > "
            f"margin_utilization_max_pct={margin_utilization_max_pct}% "
            f"(util_limit_rub={util_limit_rub:.4f}), equity={equity:.2f}",
        )

    free = equity - go_usage
    required = min_go_buffer_x * go_usage
    if free < required:
        return (
            False,
            f"go_buffer: free_rub={free:.4f} < "
            f"min_go_buffer_x * go_usage_rub "
            f"(required_rub={required:.4f}), go_usage_rub={go_usage:.4f}, "
            f"equity={equity:.2f}",
        )
    return True, None


def contracts_for_risk(
    equity: float,
    sl_distance_rub: float,
    risk_per_trade_pct: float = DEFAULT_RISK_PER_TRADE_PCT,
    go_per_contract: float | None = None,
    margin_utilization_max_pct: float = DEFAULT_MARGIN_UTILIZATION_MAX_PCT,
    min_go_buffer_x: float = DEFAULT_MIN_GO_BUFFER_X,
) -> tuple[int, str | None]:
    """Whole-contract count that fits ``risk_rub`` at a given SL distance.

    ``n = floor(risk_rub / sl_distance_rub)``; ``n < 1`` (one contract does not
    fit the 1R budget) returns ``(0, reason)`` -- a strict zero with an
    explanation, never a silent one. When ``go_per_contract`` is provided, the
    margin/free-buffer checks of :func:`go_check` are applied and any failure
    also returns ``(0, reason)``.

    Returns ``(contracts, None)`` on success. Golden Si:
    ``contracts_for_risk(250_000, 825.25) == (1, None)``.
    """
    _validate_positive("equity", equity)
    _validate_positive("sl_distance_rub", sl_distance_rub)
    _validate_positive("risk_per_trade_pct", risk_per_trade_pct)

    risk = risk_rub(equity, risk_per_trade_pct)
    n = math.floor(risk / sl_distance_rub)
    if n < 1:
        return (
            0,
            f"risk_budget_below_one_contract: risk_rub={risk:.4f} < "
            f"sl_distance_rub={sl_distance_rub:.4f}",
        )

    if go_per_contract is not None:
        ok, reason = go_check(
            n,
            go_per_contract,
            equity,
            margin_utilization_max_pct=margin_utilization_max_pct,
            min_go_buffer_x=min_go_buffer_x,
        )
        if not ok:
            return 0, reason

    return n, None


def size_position(
    equity: float,
    sl_distance_rub: float,
    risk_per_trade_pct: float = DEFAULT_RISK_PER_TRADE_PCT,
    go_per_contract: float | None = None,
    margin_utilization_max_pct: float = DEFAULT_MARGIN_UTILIZATION_MAX_PCT,
    min_go_buffer_x: float = DEFAULT_MIN_GO_BUFFER_X,
) -> SizingResult:
    """Structured wrapper over :func:`contracts_for_risk` (SizingResult).

    Convenience for orchestrators that want one self-describing result object
    instead of the ``(contracts, reason)`` tuple.
    """
    contracts, reason = contracts_for_risk(
        equity,
        sl_distance_rub,
        risk_per_trade_pct=risk_per_trade_pct,
        go_per_contract=go_per_contract,
        margin_utilization_max_pct=margin_utilization_max_pct,
        min_go_buffer_x=min_go_buffer_x,
    )
    risk = risk_rub(equity, risk_per_trade_pct)
    go_usage = contracts * go_per_contract if go_per_contract is not None else None
    return SizingResult(
        contracts=contracts,
        risk_rub=risk,
        sl_distance_rub=sl_distance_rub,
        go_usage_rub=go_usage,
        equity=equity,
        ok=contracts >= 1 and reason is None,
        reason=reason,
    )


__all__ = [
    "DEFAULT_RISK_PER_TRADE_PCT",
    "DEFAULT_MARGIN_UTILIZATION_MAX_PCT",
    "DEFAULT_MIN_GO_BUFFER_X",
    "SizingConfig",
    "SizingResult",
    "risk_rub",
    "equity_min_for_contract",
    "go_check",
    "contracts_for_risk",
    "size_position",
]
