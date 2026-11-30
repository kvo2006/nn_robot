"""Backtest package (phase 2, step 6).

Structure per PROJECT_PLAN.md section 9 / cost-model.md section 8:
``engine, broker_sim, costs, fills, stress, reports``. Currently implements
``costs`` (cost/slippage model); the remaining modules arrive with the
event-driven backtest engine (step 7).
"""
from __future__ import annotations

from nn_robot.backtest.costs import (
    CostBreakdown,
    CostModel,
    CostsConfig,
)

__version__ = "0.1.0"

__all__ = [
    "CostsConfig",
    "CostModel",
    "CostBreakdown",
]
