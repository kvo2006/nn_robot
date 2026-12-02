"""Event-driven backtest engine -- circuit / broker / sizing layer.

Spec: ``docs/architecture/backtest-engine.md`` (sections 3, 5), ADR-0010/0011,
``configs/backtest.yaml`` + ``configs/risk.yaml`` + ``configs/contracts.yaml``.

The engine consumes the **frozen labels as ground-truth fills** (ADR-0011):
each candidate row already carries the full trade outcome
``(entry, sl, tp, y, barrier, fill_price, r_multiple, ...)``. The engine does
not recompute barriers or fills -- it applies a deterministic policy of
sizing / costs / portfolio constraints and records the resulting trades, so no
train/serve skew is possible and the engine never touches the future beyond a
candidate's own label row.

Decision order for one candidate (spec section 5 / ADR-0011):

1. book conflicts (position_on_contract / cluster_occupied / max_concurrent)
   -> skip with reason;
2. sizing ``contracts_for_risk`` returns 0 (risk budget, GO/buffer) -> skip;
3. ``CostModel.breakdown`` ``rule_ok`` False (c_R > max_cost_r) -> skip;
4. otherwise executed: ``net_R = r_multiple - c_R_cash``,
   ``net_rub = net_R * sl_distance_rub * contracts`` and the position is
   added to the book for the window ``[t0, t1)``.

``cash_multiplier`` implements the *cost-only* stress (spec section 7): the
label outcome (y, r_multiple, barrier, fill) is frozen and decision filters
are *not* recomputed under stress; only the cash economics scale:
``effective_cash = total_cash_round_rub * cash_multiplier`` flows into
``c_R_cash`` and ``net_rub``. For ``cash_multiplier == 1.0`` (default) the
result equals the unstressed golden arithmetic.

Deterministic: candidates are processed in a stable global ``t0`` sort, no
RNG anywhere in the loop. Equity modes: ``constant`` (default, each decision
uses ``equity_rub``) and ``compound`` (research: equity = initial + realized
net_rub so far, documented as research-only in the config).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, field_validator

from nn_robot.backtest.broker_sim import (
    OpenBook,
    add_position,
    block_reasons,
    purge_closed,
)
from nn_robot.backtest.costs import CostModel
from nn_robot.backtest.fills import money_to_rub, net_r_from_raw, trade_pnl
from nn_robot.backtest.sizing import SizingConfig, contracts_for_risk

# Project root, computed from this file (src/nn_robot/backtest/engine.py):
# parents[0]=backtest, [1]=nn_robot, [2]=src, [3]=<project root>.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BACKTEST_YAML = PROJECT_ROOT / "configs" / "backtest.yaml"
DEFAULT_RISK_YAML = PROJECT_ROOT / "configs" / "risk.yaml"

# Canonical skip reasons (shared with broker_sim).
REASON_SKIP_COST_RULE_OK = "cost_rule_ok"
REASON_SKIP_RISK_BUDGET = "risk_budget_below_one_contract"

# Label columns the engine consumes (labeling.md section 7 + secid).
REQUIRED_CANDIDATE_COLUMNS = frozenset(
    {
        "secid",
        "t0",
        "t1",
        "side",
        "entry",
        "sl",
        "tp",
        "y",
        "barrier",
        "is_timeout",
        "gap_sl",
        "fill_price",
        "r_multiple",
    }
)

__all__ = [
    "BacktestConfig",
    "TradeRecord",
    "BacktestResult",
    "BacktestEngine",
    "REASON_SKIP_COST_RULE_OK",
    "REASON_SKIP_RISK_BUDGET",
    "REQUIRED_CANDIDATE_COLUMNS",
]


def _require_fill_number(name: str, value: float) -> float:
    """Fail-fast on non-finite label floats (frozen labels are clean; if they
    are not, garbage must never silently become a P&L number)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


class BacktestConfig(BaseModel):
    """Engine parameters; defaults mirror ``configs/backtest.yaml`` and the
    money/risk fields are asserted equal to ``configs/risk.yaml`` in
    ``from_yaml`` (cannot silently drift apart, spec section 11 / RULES)."""

    equity_rub: float = Field(default=250_000.0, gt=0.0)
    equity_mode: Literal["constant", "compound"] = "constant"
    risk_per_trade_pct: float = Field(default=0.40, gt=0.0)
    daily_turnover_rub: float = Field(default=5_000_000.0, ge=0.0)

    decision_time_utc: str = "15:55"
    window_utc_min: list[str] = Field(
        default_factory=lambda: ["15:45", "16:05"],
        min_length=2,
        max_length=2,
    )

    one_position_per_contract: bool = True
    one_per_cluster: bool = True
    max_concurrent_positions: int = Field(default=3, ge=1)

    cash_multiplier: float = Field(default=1.0, ge=0.0)

    @field_validator("risk_per_trade_pct")
    @classmethod
    def _risk_pct_lt_100(cls, v: float) -> float:
        if v >= 100.0:
            raise ValueError(f"risk_per_trade_pct must be < 100, got {v}")
        return v

    @classmethod
    def from_yaml(
        cls, path: Path | str | None = None
    ) -> "BacktestConfig":
        """Load backtest.yaml and assert the money/risk fields match risk.yaml.

        Only the loader reads files (the model itself stays I/O-free). The
        asserts are the "== risk.yaml" guarantee the spec asks for.
        """
        import yaml

        cfg_path = Path(path) if path is not None else DEFAULT_BACKTEST_YAML
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["backtest"]
        risk = yaml.safe_load(DEFAULT_RISK_YAML.read_text(encoding="utf-8"))["risk"]

        equity = float(raw["equity_rub"])
        risk_pct = float(raw["risk_per_trade_pct"])
        max_concurrent = int(raw["constraints"]["max_concurrent_positions"])
        # Hard asserts: config cannot drift from the risk budget (spec 11).
        if equity != float(risk["account_equity_rub"]):
            raise ValueError(
                f"backtest.yaml equity_rub={equity} != "
                f"risk.yaml account_equity_rub={risk['account_equity_rub']}"
            )
        if risk_pct != float(risk["risk_per_trade_pct"]):
            raise ValueError(
                f"backtest.yaml risk_per_trade_pct={risk_pct} != "
                f"risk.yaml risk_per_trade_pct={risk['risk_per_trade_pct']}"
            )
        if max_concurrent != int(risk["max_concurrent_positions"]):
            raise ValueError(
                f"backtest.yaml max_concurrent_positions={max_concurrent} != "
                f"risk.yaml max_concurrent_positions={risk['max_concurrent_positions']}"
            )

        decision = raw["decision"]
        constraints = raw["constraints"]
        return cls(
            equity_rub=equity,
            equity_mode=raw["equity_mode"],
            risk_per_trade_pct=risk_pct,
            daily_turnover_rub=float(raw["daily_turnover_rub"]),
            decision_time_utc=decision["time_utc"],
            window_utc_min=list(decision["window_utc_min"]),
            one_position_per_contract=bool(
                constraints["one_position_per_contract"]
            ),
            one_per_cluster=bool(constraints["one_per_cluster"]),
            max_concurrent_positions=max_concurrent,
        )


@dataclass(frozen=True)
class TradeRecord:
    """One executed trade (service schema; ``segment`` filled by metrics layer).

    ``c_R_cash`` / ``total_cash_round_rub`` / ``net_R`` / ``net_rub`` carry the
    *effective* (possibly stress-scaled) cash economics; ``c_R`` is the full
    tradability figure from the (unstressed) CostBreakdown decision.
    """

    secid: str
    cluster: str
    t0: pd.Timestamp
    t1: pd.Timestamp
    side: int
    y: int
    barrier: str
    is_timeout: bool
    gap_sl: bool
    entry: float
    sl: float
    tp: float
    fill_price: float
    r_multiple: float
    money_per_point: float
    notional_rub: float
    sl_distance_rub: float
    contracts: int
    c_R_cash: float
    c_R: float
    total_cash_round_rub: float
    net_R: float
    net_rub: float
    segment: str | None = None


@dataclass(frozen=True)
class BacktestResult:
    """Machine-readable output of one engine run.

    ``skips`` is a list of ``(t0, secid, reason)`` tuples -- no trade is ever
    silently dropped (spec section 8: reason counts are mandatory).
    """

    trades: list[TradeRecord]
    skips: list[tuple]
    config: BacktestConfig
    n_candidates: int
    git_sha: str | None = None


class BacktestEngine:
    """Deterministic, stateless (reentrant) event-driven backtest runner.

    ``cost_model`` / ``sizing`` are injected so tests can substitute cheap
    fixtures; defaults read nothing (they use module/config defaults).
    """

    def __init__(
        self,
        config: BacktestConfig | None = None,
        cost_model: CostModel | None = None,
        sizing: SizingConfig | None = None,
    ) -> None:
        self.config = config if config is not None else BacktestConfig()
        self.cost_model = cost_model if cost_model is not None else CostModel()
        self.sizing = sizing if sizing is not None else SizingConfig()

    # -- helpers -------------------------------------------------------------

    def _equity_for_decision(self, realized_pnl: float) -> float:
        """Equity used for sizing: constant mode -> config equity; compound
        (research) mode -> initial + realized net_rub so far."""
        if self.config.equity_mode == "compound":
            return self.config.equity_rub + realized_pnl
        return self.config.equity_rub

    def _contract_meta(self, contracts_meta: dict, secid: str) -> dict:
        try:
            return contracts_meta[secid]
        except KeyError:
            raise ValueError(
                f"missing contracts_meta for secid={secid!r}; every candidate "
                f"secid must have {{money_per_point, cluster, additional_list, "
                f"buy_sell_fee, go}}"
            ) from None

    def _size_contracts(
        self, equity: float, sl_distance_rub: float, meta: dict
    ) -> tuple[int, str | None]:
        """Whole-contract count via sizing.contracts_for_risk (0 -> skip).

        The verbose sizing reason (``risk_rub=... < sl_distance_rub=...``) is
        collapsed to its stable category ``<code>`` (before ``:``) so skip
        counting stays bounded and deterministic (spec section 8: the
        ``{reason: count}`` table must not explode with per-trade numbers).
        """
        go = meta.get("go")
        contracts, reason = contracts_for_risk(
            equity,
            sl_distance_rub,
            risk_per_trade_pct=self.config.risk_per_trade_pct,
            go_per_contract=float(go) if go is not None else None,
            margin_utilization_max_pct=self.sizing.margin_utilization_max_pct,
            min_go_buffer_x=self.sizing.min_go_buffer_x,
        )
        if contracts == 0 and reason:
            reason = reason.split(":")[0].strip()
        return contracts, reason

    # -- main loop -----------------------------------------------------------

    def run(
        self,
        candidates: pd.DataFrame,
        contracts_meta: dict[str, dict],
        *,
        side_col: str = "side",
    ) -> BacktestResult:
        """Run the event loop over ``candidates`` (label rows, secid included).

        ``contracts_meta`` maps each secid to ``{money_per_point, cluster,
        additional_list, buy_sell_fee, go}`` (form of configs/contracts.yaml).
        No-lookahead by construction: each decision reads only its own label
        row plus the book of earlier decisions; nothing after ``t0``.
        """
        if not isinstance(candidates, pd.DataFrame):
            raise TypeError(
                f"candidates must be a pandas DataFrame, got {type(candidates)!r}"
            )
        if len(candidates) == 0:
            # Empty input (even with no columns) is a valid no-trade run.
            return BacktestResult([], [], self.config, 0)
        missing = REQUIRED_CANDIDATE_COLUMNS - set(candidates.columns)
        if missing:
            raise ValueError(
                f"candidates missing required columns: {sorted(missing)}"
            )
        if side_col not in candidates.columns:
            raise ValueError(f"side_col={side_col!r} not in candidates columns")

        # Stable global t0 sort: equal keys keep input order -> deterministic.
        ordered = candidates.sort_values("t0", kind="stable")
        book = OpenBook()
        trades: list[TradeRecord] = []
        skips: list[tuple] = []
        realized_pnl = 0.0
        cfg = self.config

        for row in ordered.to_dict(orient="records"):
            t0 = row["t0"]
            t1 = row["t1"]
            secid = row["secid"]
            meta = self._contract_meta(contracts_meta, secid)

            equity = self._equity_for_decision(realized_pnl)
            purge_closed(book, t0)

            reasons = block_reasons(
                t0,
                t1,
                secid,
                meta["cluster"],
                book,
                cfg.max_concurrent_positions,
                one_per_cluster=cfg.one_per_cluster,
                one_per_contract=cfg.one_position_per_contract,
            )
            if reasons:
                skips.append((t0, secid, reasons[0]))
                continue

            entry = _require_fill_number("entry", row["entry"])
            sl = _require_fill_number("sl", row["sl"])
            money_per_point = float(meta["money_per_point"])
            notional_rub, sl_distance_rub = money_to_rub(
                entry, sl, money_per_point
            )

            contracts, size_reason = self._size_contracts(
                equity, sl_distance_rub, meta
            )
            if contracts == 0:
                skips.append(
                    (t0, secid, size_reason or REASON_SKIP_RISK_BUDGET)
                )
                continue

            breakdown = self.cost_model.breakdown(
                notional=notional_rub,
                daily_turnover=cfg.daily_turnover_rub,
                buy_sell_fee=float(meta["buy_sell_fee"]),
                sl_distance_rub=sl_distance_rub,
                contracts=contracts,
                additional_list=bool(meta["additional_list"]),
                # ADR-0018: commission base = ГО when commission_basis="margin".
                margin_per_contract=float(meta.get("go") or 0.0) or None,
            )
            if not breakdown.rule_ok:
                skips.append((t0, secid, REASON_SKIP_COST_RULE_OK))
                continue

            r_multiple = _require_fill_number("r_multiple", row["r_multiple"])
            # Cost-only stress (spec section 7): scale cash, keep the frozen
            # outcome; default cash_multiplier=1.0 leaves economics untouched.
            effective_cash = breakdown.total_cash_round_rub * cfg.cash_multiplier
            c_R_cash_eff = effective_cash / (sl_distance_rub * contracts)
            net_R = net_r_from_raw(r_multiple, c_R_cash_eff)
            net_rub = trade_pnl(net_R, sl_distance_rub, contracts)

            add_position(book, secid, meta["cluster"], t0, t1, contracts)
            realized_pnl += net_rub
            trades.append(
                TradeRecord(
                    secid=secid,
                    cluster=meta["cluster"],
                    t0=t0,
                    t1=t1,
                    side=int(row[side_col]),
                    y=int(row["y"]),
                    barrier=str(row["barrier"]),
                    is_timeout=bool(row["is_timeout"]),
                    gap_sl=bool(row["gap_sl"]),
                    entry=entry,
                    sl=sl,
                    tp=_require_fill_number("tp", row["tp"]),
                    fill_price=_require_fill_number("fill_price", row["fill_price"]),
                    r_multiple=r_multiple,
                    money_per_point=money_per_point,
                    notional_rub=notional_rub,
                    sl_distance_rub=sl_distance_rub,
                    contracts=contracts,
                    c_R_cash=c_R_cash_eff,
                    c_R=breakdown.c_R,
                    total_cash_round_rub=effective_cash,
                    net_R=net_R,
                    net_rub=net_rub,
                )
            )

        return BacktestResult(
            trades=trades,
            skips=skips,
            config=cfg,
            n_candidates=len(candidates),
        )
