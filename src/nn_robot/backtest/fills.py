"""Pure trade-level math (money, P&L, R-relativity) for the backtest engine.

Spec: ``docs/architecture/backtest-engine.md`` section 3 ("Model of money and
a trade") + section 9 (golden arithmetic), ADR-0010/ADR-0011.

These functions are the circuit layer of the engine: they convert points to
rubles with a contract's ``money_per_point``, subtract the *cash* cost in
R-relative terms (``net_R = r_multiple - c_R_cash``) and translate a net R
result back into rubles. Slippage is deliberately *not* added here -- it is
already inside the labels' ``fill_price``/``r_multiple`` (ADR-0010), and
counting it again would be a double-counting bug.

The module is pure and deterministic: no I/O, no config reads, no state.
Input guards mirror ``costs._require_*`` / ``sizing._validate_positive``
(fail-fast on garbage so junk never silently becomes a "profitable" trade).
"""
from __future__ import annotations

import math

__all__ = [
    "money_to_rub",
    "trade_pnl",
    "net_r_from_raw",
    "_require_number",
    "_require_positive",
    "_require_nonnegative",
    "_require_contracts",
]


def _require_number(name: str, value: float) -> None:
    """A finite number (int/float) is required; sign is caller's business."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")


def _require_positive(name: str, value: float) -> None:
    """Reject non-numeric / non-finite / non-positive inputs loudly."""
    _require_number(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")


def _require_nonnegative(name: str, value: float) -> None:
    """Zero is a legal (fee-free) value; negative numbers are garbage."""
    _require_number(name, value)
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")


def _require_contracts(value: int) -> int:
    """Whole contracts >= 1; bool/float/0/negative are rejected."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"contracts must be an int, got {value!r}")
    if value < 1:
        raise ValueError(f"contracts must be >= 1, got {value}")
    return value


def money_to_rub(
    entry_points: float, sl_points: float, money_per_point: float
) -> tuple[float, float]:
    """Convert entry/SL from points to rubles for one contract.

    ``notional_rub = entry_points * money_per_point``
    ``sl_distance_rub = |entry_points - sl_points| * money_per_point``
    (backtest-engine.md section 3; plan section 2.3).

    ``sl_distance_rub`` is the 1R distance for one contract, i.e. the per-R
    risk in rubles. ``money_per_point`` = STEPPRICE / MINSTEP from
    ``configs/contracts.yaml`` (Si/SR/GZ = 1.0, IMOEXF = 10.0,
    CNYRUBF/USDRUBF = 1000.0).
    """
    _require_positive("entry_points", entry_points)
    _require_positive("sl_points", sl_points)
    _require_positive("money_per_point", money_per_point)
    notional_rub = entry_points * money_per_point
    sl_distance_rub = abs(entry_points - sl_points) * money_per_point
    return notional_rub, sl_distance_rub


def net_r_from_raw(r_multiple: float, c_R_cash: float) -> float:
    """Net R-result: gross R minus the cash cost in R-share terms.

    ``net_R = r_multiple - c_R_cash`` (ADR-0010/0011, backtest-engine.md s3),
    where ``c_R_cash = cash_round_rub / (sl_distance_rub * contracts)``.
    ``r_multiple`` may be negative (loss); ``c_R_cash`` is never negative.
    """
    _require_number("r_multiple", r_multiple)
    _require_nonnegative("c_R_cash", c_R_cash)
    return r_multiple - c_R_cash


def trade_pnl(net_R: float, sl_distance_rub: float, contracts: int) -> float:
    """Net P&L of an executed trade in rubles.

    ``net_rub = net_R * sl_distance_rub * contracts`` for ``contracts``
    contracts (backtest-engine.md sections 3/9). Because ``net_R`` already
    subtracts the proportional cash cost, ``net_rub`` also equals
    ``gross_rub - cash_rub`` without ever double-counting slippage.
    """
    _require_number("net_R", net_R)
    _require_positive("sl_distance_rub", sl_distance_rub)
    contracts = _require_contracts(contracts)
    return net_R * sl_distance_rub * contracts
