"""Backtest package (phase 2, steps 6--7).

Structure per PROJECT_PLAN.md section 9 / cost-model.md section 8:
``engine, broker_sim, costs, fills, stress, reports`` (+``metrics``,
``baselines``). Step 6 provided ``costs``/``sizing`` (cost/slippage model);
step 7 adds the event-driven engine (``engine``/``broker_sim``/``fills``),
``metrics``, ``stress``, ``baselines`` and ``reports`` (backtest-engine.md).
"""
from __future__ import annotations

from nn_robot.backtest.baselines import (
    always_long_mask,
    missing_probability_mask,
    model_probability_mask,
    momentum_mask,
    probability_lookup,
    random_entries_mask,
    select_daily_candidates,
)
from nn_robot.backtest.costs import (
    CostBreakdown,
    CostModel,
    CostsConfig,
)
from nn_robot.backtest.engine import (
    BacktestConfig,
    BacktestEngine,
    BacktestResult,
    TradeRecord,
)
from nn_robot.backtest.fills import money_to_rub, net_r_from_raw, trade_pnl
from nn_robot.backtest.metrics import (
    compute_metrics,
    segment_metrics,
    wilson_lower_bound,
)
from nn_robot.backtest.reports import build_report_json, render_markdown
from nn_robot.backtest.selection_bias import (
    deflated_aupr,
    deflated_sharpe,
    normal_cdf,
    normal_ppf,
    pboc_cscv,
    selection_lift_audit,
    zbar,
)
from nn_robot.backtest.stress import cost_sensitivity

__version__ = "0.2.0"

__all__ = [
    # step 6 - costs / sizing
    "CostsConfig",
    "CostModel",
    "CostBreakdown",
    # step 7 - engine
    "BacktestConfig",
    "BacktestEngine",
    "BacktestResult",
    "TradeRecord",
    "money_to_rub",
    "net_r_from_raw",
    "trade_pnl",
    # step 7 - metrics / stress / baselines / reports
    "compute_metrics",
    "segment_metrics",
    "wilson_lower_bound",
    "cost_sensitivity",
    # W4 - selection-bias / multiple-comparison audit
    "normal_cdf",
    "normal_ppf",
    "zbar",
    "pboc_cscv",
    "deflated_sharpe",
    "deflated_aupr",
    "selection_lift_audit",
    "select_daily_candidates",
    "always_long_mask",
    "momentum_mask",
    "random_entries_mask",
    "probability_lookup",
    "missing_probability_mask",
    "model_probability_mask",
    "build_report_json",
    "render_markdown",
]
