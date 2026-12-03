"""Cost / slippage model (phase 2, step 6).

Spec: docs/architecture/cost-model.md (section 1--10), configs/costs.yaml,
configs/risk.yaml, ADR-0010. Pure and deterministic: every value is computed
from explicit inputs (notional, daily turnover, BUYSELLFEE, SL distance), the
module never opens files, never touches the network and never reads the label
tick tape.

Two cost levels (ADR-0010):
  * ``c_R_cash`` -- commission + exchange fee only (reproduces the plan's
    golden numbers, cost-model.md section 5);
  * ``c_R``      -- full round-trip (cash + slippage), prospective tradability
    filter (``rule_ok``: ``c_R <= max_cost_r == 0.10``).

The backtest engine adds only the cash commission + exchange fee to
``fill_price``; slippage is already embedded in the labels' ``r_multiple`` --
slippage is never double counted.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator

# Project root, computed from this file (src/nn_robot/backtest/costs.py):
# parents[0]=backtest, [1]=nn_robot, [2]=src, [3]=<project root>.
# Never hard-code absolute paths (e.g. Windows drive letters) anywhere.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_COSTS_YAML = PROJECT_ROOT / "configs" / "costs.yaml"
DEFAULT_RISK_YAML = PROJECT_ROOT / "configs" / "risk.yaml"


def _require_positive(name: str, value: float) -> None:
    """Fail fast on non-numeric / non-finite / non-positive inputs.

    Mirrors ``_validate_positive`` in sizing.py. Without this, a garbage
    (e.g. negative) notional/SL distance would silently produce a *negative
    c_R* with ``rule_ok=True`` -- the tradability filter would approve junk
    (non-conservative, A4 VER-20261130-005).
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")


def _require_nonnegative(name: str, value: float) -> None:
    """Zero is a legal fee/SL edge; negative values are garbage -> loud."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")


def _require_contracts(value: int) -> int:
    """Whole contracts -- bool/float/0/negative rejected, int normalized."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"contracts must be an int, got {value!r}")
    if value < 1:
        raise ValueError(f"contracts must be >= 1, got {value}")
    return value


class CostsConfig(BaseModel):
    """Cost parameters (configs/costs.yaml + configs/risk.yaml, cost-model.md section 2).

    Defaults mirror the YAMLs exactly; tests pin the two together so they
    cannot silently drift apart. All monetary/percentage fields are ``ge=0``;
    tier percentages are validated to be non-increasing.
    """

    # Broker service fee -- net-report level only, never part of per-trade c_R.
    monthly_fee_rub: float = Field(default=390.0, ge=0.0)
    monthly_fee_waived_if_no_trades: bool = True

    # Broker futures commission, per side (configs/costs.yaml broker.futures_commission).
    charge_per_side: bool = True
    tier_1_up_to_rub: float = Field(default=5_000_000, gt=0.0)
    tier_1_pct: float = Field(default=0.040, ge=0.0)   # daily turnover <= 5M
    tier_2_up_to_rub: float = Field(default=10_000_000, gt=0.0)
    tier_2_pct: float = Field(default=0.030, ge=0.0)   # 5M < turnover <= 10M
    tier_3_pct: float = Field(default=0.025, ge=0.0)   # turnover > 10M
    additional_list_pct: float = Field(default=0.080, ge=0.0)  # additional list, any turnover

    # Commission basis (ADR-0018): T-Invest charges the futures commission from
    # the **initial margin (ГО)**, not from the contract notional. Verified on
    # real operations: 6.03/6.50/6.66/6.71 RUB per BR contract per side =
    # 0.0400% of ГО at 0.0087% of notional. ``notional`` is kept as the legacy
    # default so frozen artifacts (labels V2, E1 reports) stay reproducible;
    # production/swops must enable ``margin`` explicitly.
    commission_basis: Literal["notional", "margin"] = "notional"

    # Exchange fee: MOEX ISS ``BUYSELLFEE`` (RUB/contract/side). The actual
    # per-contract value is a per-instrument input passed explicitly to
    # CostModel (SiZ6 = 3.81); the model does not ingest the lake.
    exchange_fee_source: str = "moex_iss"
    exchange_fee_column: str = "BUYSELLFEE"
    include_exchange_in_backtest: bool = True

    # Slippage in bps (configs/costs.yaml slippage).
    entry_bps: float = Field(default=2.0, ge=0.0)      # fill at entry
    stop_market_bps: float = Field(default=10.0, ge=0.0)  # market SL on trigger (gap model)
    tp_limit_bps: float = Field(default=0.0, ge=0.0)   # TP limit: fill at price or better
    gap_model: bool = True
    stress_multiplier: float = Field(default=2.0, ge=1.0)  # stress applies 2x to slippage only

    # risk.yaml ``max_cost_r`` -- tradability filter threshold ``c_R <= max_cost_r``.
    max_cost_r: float = Field(default=0.10, ge=0.0)

    @model_validator(mode="after")
    def _tiers_consistent(self) -> "CostsConfig":
        if self.tier_1_up_to_rub >= self.tier_2_up_to_rub:
            raise ValueError("tier_1_up_to_rub must be strictly below tier_2_up_to_rub")
        if not (self.tier_1_pct >= self.tier_2_pct >= self.tier_3_pct):
            raise ValueError("broker turnover tier pct must be non-increasing")
        return self

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "CostsConfig":
        """Load costs.yaml (root resolved from ``__file__``).

        ``path`` is only overridden in tests; production always uses the
        project-local config. Kept separate from CostModel so the model itself
        stays I/O-free.
        """
        import yaml

        cfg_path = Path(path) if path is not None else DEFAULT_COSTS_YAML
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        # max_cost_r is a RISK parameter (configs/risk.yaml), used here as the
        # tradability threshold. Read it from the live risk.yaml so a change of
        # the risk budget cannot silently drift from the cost filter.
        risk_raw = yaml.safe_load(DEFAULT_RISK_YAML.read_text(encoding="utf-8"))
        max_cost_r = float(risk_raw["risk"]["max_cost_r"])
        broker = raw["broker"]
        fut = broker["futures_commission"]
        tiers = fut["tiers_daily_turnover_rub"]
        return cls(
            monthly_fee_rub=broker["monthly_fee_rub"],
            monthly_fee_waived_if_no_trades=broker["monthly_fee_waived_if_no_trades"],
            charge_per_side=fut["charge_per_side"],
            tier_1_up_to_rub=tiers[0]["up_to"],
            tier_1_pct=tiers[0]["pct"],
            tier_2_up_to_rub=tiers[1]["up_to"],
            tier_2_pct=tiers[1]["pct"],
            tier_3_pct=tiers[2]["pct"],
            additional_list_pct=fut["additional_list_pct"],
            commission_basis=str(fut.get("commission_basis", "notional")),
            exchange_fee_source=raw["exchange"]["fee_source"],
            exchange_fee_column=raw["exchange"]["column"],
            include_exchange_in_backtest=raw["exchange"]["include_in_backtest"],
            entry_bps=raw["slippage"]["entry_bps"],
            stop_market_bps=raw["slippage"]["stop_market_bps"],
            tp_limit_bps=raw["slippage"]["tp_limit_bps"],
            gap_model=raw["slippage"]["gap_model"],
            stress_multiplier=raw["slippage"]["stress_multiplier"],
            max_cost_r=max_cost_r,
        )


class CostBreakdown(BaseModel):
    """Output schema (cost-model.md section 4). Money values in RUB."""

    commission_round_rub: float   # 2 * broker_commission * contracts
    exchange_round_rub: float     # 2 * BUYSELLFEE * contracts
    slippage_round_rub: float     # round-trip slippage (entry + stop)
    total_cash_round_rub: float   # cash = commission + exchange (golden base)
    total_full_round_rub: float   # cash + slippage
    sl_distance_rub: float        # input: SL distance, RUB per contract
    c_R_cash: float               # cash / (sl_distance * contracts)
    c_R: float                    # full / (sl_distance * contracts)
    stress_c_R: float             # (cash + 2*slippage) / (sl_distance * contracts)
    rule_ok: bool                 # c_R <= max_cost_r
    contracts: int


class CostModel:
    """Pure cost math (cost-model.md sections 3--4); deterministic, no I/O.

    The :class:`CostsConfig` is injected at construction; every method derives
    its output only from its arguments, so repeated calls are bit-identical and
    the object keeps no mutable state.
    """

    def __init__(self, config: CostsConfig | None = None) -> None:
        self.config = config if config is not None else CostsConfig()

    def tier_pct(self, daily_turnover_rub: float) -> float:
        """Broker commission tier in percent per side, by daily turnover.

        ``<= 5M`` -> 0.040%, ``<= 10M`` -> 0.030%, ``> 10M`` -> 0.025%.
        """
        cfg = self.config
        if not isinstance(daily_turnover_rub, (int, float)):
            raise TypeError(
                f"daily_turnover_rub must be a number, got {daily_turnover_rub!r}"
            )
        if not math.isfinite(daily_turnover_rub) or daily_turnover_rub < 0.0:
            # Fail fast instead of silently picking a tier: NaN previously
            # fell through to the cheapest 0.025% tier (understating costs in
            # the tradability filter -- non-conservative). Negative turnover is
            # non-sensical input; both must be loud (ADR-0010 conservatism).
            raise ValueError(
                f"daily_turnover_rub must be finite and >= 0, got {daily_turnover_rub!r}"
            )
        if daily_turnover_rub <= cfg.tier_1_up_to_rub:
            return cfg.tier_1_pct
        if daily_turnover_rub <= cfg.tier_2_up_to_rub:
            return cfg.tier_2_pct
        return cfg.tier_3_pct

    def commission_side_rub(
        self,
        notional_per_contract: float,
        daily_turnover_rub: float,
        additional_list: bool = False,
        margin_per_contract: float | None = None,
    ) -> float:
        """Broker commission, RUB per contract per side (cost-model.md section 3).

        Additional-list instruments always pay ``additional_list_pct`` (0.080%)
        regardless of the daily-turnover tier.

        Base (ADR-0018): ``commission_basis="margin"`` charges the percentage
        from the initial margin (ГО) — that is what T-Invest actually deducts;
        ``"notional"`` keeps the legacy behaviour for reproducible artifacts.
        """
        pct = self.config.additional_list_pct if additional_list else self.tier_pct(daily_turnover_rub)
        if self.config.commission_basis == "margin":
            if margin_per_contract is None:
                raise ValueError(
                    "commission_basis='margin' requires margin_per_contract (ГО, RUB)"
                )
            _require_positive("margin_per_contract", margin_per_contract)
            base = float(margin_per_contract)
        else:
            _require_positive("notional_per_contract", notional_per_contract)
            base = float(notional_per_contract)
        return base * pct / 100.0

    def exchange_side_rub(self, buy_sell_fee: float, contracts: int) -> float:
        """Exchange fee, RUB per side for ``contracts`` contracts (BUYSELLFEE)."""
        _require_nonnegative("buy_sell_fee", buy_sell_fee)
        return buy_sell_fee * _require_contracts(contracts)

    def slippage_round_rub(self, notional: float, contracts: int) -> float:
        """Round-trip slippage in RUB: entry + stop-market (TP limit -> 0 bps)."""
        cfg = self.config
        _require_positive("notional", notional)
        _require_contracts(contracts)
        bps = cfg.entry_bps + cfg.stop_market_bps
        return notional * contracts * bps / 10000.0

    def breakdown(
        self,
        notional: float,
        daily_turnover: float,
        buy_sell_fee: float,
        sl_distance_rub: float,
        contracts: int = 1,
        additional_list: bool = False,
        margin_per_contract: float | None = None,
    ) -> CostBreakdown:
        """Full cost breakdown per cost-model.md sections 3--4.

        ``notional``       -- notional RUB per contract;
        ``daily_turnover`` -- account daily turnover RUB (broker tier);
        ``buy_sell_fee``   -- BUYSELLFEE RUB per contract per side;
        ``sl_distance_rub``-- SL distance, RUB per contract;
        ``margin_per_contract`` -- ГО (initial margin) RUB per contract; required
                           when ``commission_basis="margin"`` (ADR-0018).
        """
        cfg = self.config
        _require_positive("notional", notional)
        _require_positive("sl_distance_rub", sl_distance_rub)
        _require_nonnegative("buy_sell_fee", buy_sell_fee)
        _require_contracts(contracts)
        commission_round = 2.0 * self.commission_side_rub(
            notional, daily_turnover, additional_list, margin_per_contract
        ) * contracts
        exchange_round = 2.0 * self.exchange_side_rub(buy_sell_fee, contracts)
        cash_round = commission_round + exchange_round
        slippage_round = self.slippage_round_rub(notional, contracts)
        full_round = cash_round + slippage_round

        risk_total = sl_distance_rub * contracts
        c_R_cash = cash_round / risk_total
        c_R = full_round / risk_total
        stress_c_R = (cash_round + cfg.stress_multiplier * slippage_round) / risk_total
        rule_ok = c_R <= cfg.max_cost_r

        return CostBreakdown(
            commission_round_rub=commission_round,
            exchange_round_rub=exchange_round,
            slippage_round_rub=slippage_round,
            total_cash_round_rub=cash_round,
            total_full_round_rub=full_round,
            sl_distance_rub=sl_distance_rub,
            c_R_cash=c_R_cash,
            c_R=c_R,
            stress_c_R=stress_c_R,
            rule_ok=rule_ok,
            contracts=int(contracts),
        )


# ---------------------------------------------------------------------------
# Vectorised per-row cost attachment on label frames (single source, W0.2)
# ---------------------------------------------------------------------------

# Tier-1 daily turnover base for the per-row filter (costs.yaml tier 1 upper
# bound); matches ``scripts/label_sweep.DEFAULT_DAILY_TURNOVER`` so the shared
# function is byte-identical to the legacy sweep mirror (ADR-0010/ADR-0015).
DEFAULT_DAILY_TURNOVER = 5_000_000.0


def attach_costs_to_labels(
    df: pd.DataFrame,
    sec2asset: dict[str, str],
    families: dict[str, tuple[float, float]],
    go_ratios: dict[str, float] | None,
    cost_model: CostModel | None = None,
) -> pd.DataFrame:
    """Attach ``c_R``/``c_R_cash``/``cost_ok`` (engine tradability filter) to
    label rows (single source for labels_daily/sweep/train pipelines, W0.2).

    ``sec2asset`` maps ``contract_id`` -> asset (from the front calendar);
    ``families`` maps asset -> ``(money_per_point, buy_sell_fee)``
    (configs/contract_families.yaml); ``go_ratios`` asset -> ГО/notional, needed
    when ``commission_basis='margin'`` (ADR-0018). ``max_cost_r`` comes from the
    injectable ``CostModel`` (``CostsConfig.from_yaml`` reads it from
    ``configs/risk.yaml``, default 0.10); a ``None`` model defaults to the
    project YAML so the function is I/O-free only when a model is passed.

    This is the exact vectorised mirror of ``CostModel.breakdown`` for
    ``contracts=1``, ``additional_list=False``, tier-1 turnover: commission from
    ``notional`` or ``notional*go_ratio`` (margin), BUYSELLFEE ``fee``, entry +
    stop-market slippage on notional; ``c_R = (cash + slippage)/sl_distance``.
    Legacy ``scripts/label_sweep._attach_costs`` delegates here with the same
    signature/behaviour (byte-identical); ``gbdt_v2.attach_costs_v2`` mirrors it.
    """
    if not len(df):
        return df
    cm = cost_model if cost_model is not None else CostModel(CostsConfig.from_yaml())
    out = df.copy()
    assets = out["contract_id"].astype(str).map(sec2asset)
    mpp = assets.map(lambda a: families.get(a, (float("nan"), float("nan")))[0]
                     ).astype(float)
    fee = assets.map(lambda a: families.get(a, (float("nan"), float("nan")))[1]
                     ).astype(float)
    entry = out["entry"].astype(float)
    sl = out["sl"].astype(float)
    notional = entry * mpp
    sl_dist = (entry - sl).abs() * mpp

    cfg = cm.config
    tier = cm.tier_pct(DEFAULT_DAILY_TURNOVER) / 100.0
    slip_bps = cfg.entry_bps + cfg.stop_market_bps
    base = notional
    if cfg.commission_basis == "margin":
        if not go_ratios:
            raise ValueError(
                "commission_basis='margin' needs go_ratios (family -> ГО/notional)")
        gr = assets.map(lambda a: go_ratios.get(a, float("nan"))).astype(float)
        base = notional * gr
    cash = 2.0 * (base * tier + fee)
    c_r = (cash + notional * slip_bps / 10000.0) / sl_dist
    c_cash = cash / sl_dist
    valid = np.isfinite(mpp) & np.isfinite(fee) & np.isfinite(c_r) & (sl_dist > 0)
    if cfg.commission_basis == "margin":
        valid = valid & np.isfinite(base)
    c_r = np.where(valid, c_r, np.nan)
    c_cash = np.where(valid, c_cash, np.nan)
    ok = valid & (c_r <= float(cfg.max_cost_r))
    out["c_R"] = c_r
    out["c_R_cash"] = c_cash
    out["cost_ok"] = ok
    return out
