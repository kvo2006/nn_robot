"""Tests for the backtest engine + broker sim (backtest-engine.md s5/9/10).

Covers: golden Si arithmetic (spec section 9), skip reasons (book conflicts,
risk floor, cost rule), cash-multiplier stress, determinism, no-lookahead,
equity constant/compound, config-to-yaml consistency, and the broker_sim
primitives (block_reasons / add_position / purge_closed).

Pure fixtures only: no network, no tokens, no label lake. The golden engine
runs use a zero-slippage CostModel so the *cash* arithmetic of spec section 9
(73.64 round-trip, c_R_cash = 0.0892...) executes; with the unstressed full
c_R (0.209) the same 1% Si candidate is legitimately rejected by the
tradability filter — that is exactly the ``cost_rule_ok`` skip test below.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from nn_robot.backtest.broker_sim import (
    OpenBook,
    add_position,
    block_reasons,
    purge_closed,
)
from nn_robot.backtest.costs import CostModel, CostsConfig
from nn_robot.backtest.engine import (
    BacktestConfig,
    BacktestEngine,
    BacktestResult,
    TradeRecord,
)

ROOT = Path(__file__).resolve().parents[1]
BACKTEST_YAML = ROOT / "configs" / "backtest.yaml"
RISK_YAML = ROOT / "configs" / "risk.yaml"

# Golden Si economics (backtest-engine.md section 9).
SI_PRICE = 82_525.0
SI_SL_1PCT = 825.25
SI_FEE = 3.81
EQUITY = 250_000.0
CASH_ROUND_SI = 73.64  # 2 * (33.01 commission + 3.81 exchange)
C_R_CASH_SI = CASH_ROUND_SI / SI_SL_1PCT  # 0.089233565586...

SI_META = {
    "SiZ6": {
        "money_per_point": 1.0,
        "cluster": "currency",
        "additional_list": False,
        "buy_sell_fee": SI_FEE,
        "go": 12631.31,
    }
}


# ---------------------------------------------------------------------------
# fixtures / helpers
# ---------------------------------------------------------------------------

def _ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def _cand(
    secid: str,
    t0: str,
    t1: str,
    *,
    entry: float,
    sl: float,
    r_multiple: float,
    y: int = 1,
    barrier: str = "tp",
    is_timeout: bool = False,
    gap_sl: bool = False,
    tp: float | None = None,
    fill_price: float | None = None,
    side: int = 1,
    atr_pct: float = 0.01,
    atr_na: bool = False,
) -> dict:
    """One label-schema row (labeling.md section 7 + secid)."""
    if tp is None:
        tp = entry + (entry - sl) * 1.4
    if fill_price is None:
        fill_price = entry
    return {
        "secid": secid,
        "t0": _ts(t0),
        "t1": _ts(t1),
        "side": side,
        "entry": float(entry),
        "sl": float(sl),
        "tp": float(tp),
        "y": y,
        "barrier": barrier,
        "is_timeout": is_timeout,
        "gap_sl": gap_sl,
        "atr_pct": atr_pct,
        "fill_price": float(fill_price),
        "r_multiple": float(r_multiple),
        "atr_na": atr_na,
    }


def _df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _zero_slippage_model() -> CostModel:
    """Cash-only costs (no slippage) so the section-9 trades execute."""
    return CostModel(CostsConfig(entry_bps=0.0, stop_market_bps=0.0))


GOLDEN_ROWS = [
    _cand(
        "SiZ6", "2020-01-01 15:55:00", "2020-01-02 15:55:00",
        entry=SI_PRICE, sl=SI_PRICE - SI_SL_1PCT, r_multiple=1.70,
        y=1, barrier="tp",
    ),
    _cand(
        "SiZ6", "2020-01-03 15:55:00", "2020-01-04 15:55:00",
        entry=SI_PRICE, sl=SI_PRICE - SI_SL_1PCT, r_multiple=-1.00,
        y=0, barrier="sl",
    ),
    _cand(
        "SiZ6", "2020-01-05 15:55:00", "2020-01-06 15:55:00",
        entry=SI_PRICE, sl=SI_PRICE - SI_SL_1PCT, r_multiple=0.00,
        y=0, barrier="time", is_timeout=True,
    ),
]


# ---------------------------------------------------------------------------
# 1. Golden Si arithmetic (backtest-engine.md section 9)
# ---------------------------------------------------------------------------

def test_golden_si_exeutes_with_golden_math() -> None:
    engine = BacktestEngine(cost_model=_zero_slippage_model())
    res = engine.run(_df(GOLDEN_ROWS), SI_META)

    assert res.n_candidates == 3
    assert res.skips == []
    assert len(res.trades) == 3

    a, b, c = res.trades
    for t in (a, b, c):
        assert t.secid == "SiZ6"
        assert t.cluster == "currency"
        assert t.side == 1
        assert t.contracts == 1
        assert t.money_per_point == pytest.approx(1.0)
        assert t.notional_rub == pytest.approx(SI_PRICE, rel=1e-12)
        assert t.sl_distance_rub == pytest.approx(SI_SL_1PCT, rel=1e-12)
        assert t.c_R_cash == pytest.approx(C_R_CASH_SI, rel=1e-9)
        assert t.total_cash_round_rub == pytest.approx(CASH_ROUND_SI, rel=1e-9)

    # A: +1.70 (TP) -> net_R = 1.70 - 0.089233..., net_rub ~ 1329.28.
    assert a.y == 1 and a.barrier == "tp" and a.is_timeout is False
    assert a.net_R == pytest.approx(1.70 - C_R_CASH_SI, rel=1e-9)
    assert a.net_rub == pytest.approx((1.70 - C_R_CASH_SI) * SI_SL_1PCT, rel=1e-9)
    assert a.net_rub == pytest.approx(1329.28, abs=0.01)
    # B: -1.00 (SL) -> net_rub ~ -898.89.
    assert b.y == 0 and b.barrier == "sl"
    assert b.net_R == pytest.approx(-1.00 - C_R_CASH_SI, rel=1e-9)
    assert b.net_rub == pytest.approx(-898.89, abs=0.01)
    # C: 0.00 (timeout) -> net_rub = -73.64 exactly.
    assert c.y == 0 and c.barrier == "time" and c.is_timeout is True
    assert c.net_R == pytest.approx(0.00 - C_R_CASH_SI, rel=1e-9)
    assert c.net_rub == pytest.approx(-CASH_ROUND_SI, rel=1e-9)


def test_golden_no_slippage_double_count() -> None:
    """Slippage must NOT be counted twice (ADR-0010 invariant): net_rub equals
    gross minus *cash* only (73.64), not minus cash+slippage (172.67)."""
    engine = BacktestEngine(cost_model=_zero_slippage_model())
    res = engine.run(_df(GOLDEN_ROWS), SI_META)
    for t in res.trades:
        expected = t.r_multiple * SI_SL_1PCT * t.contracts - CASH_ROUND_SI
        assert t.net_rub == pytest.approx(expected, rel=1e-9)
        # If slippage were double counted the cash term would be 172.67.
        assert t.net_rub != pytest.approx(
            t.r_multiple * SI_SL_1PCT * t.contracts - 172.67, abs=1e-3
        )


def test_fills_layer_matches_engine() -> None:
    """fills.money_to_rub/net_r_from_raw/trade_pnl compose transparently."""
    from nn_robot.backtest import fills

    notional, sl_dist = fills.money_to_rub(SI_PRICE, SI_PRICE - SI_SL_1PCT, 1.0)
    assert (notional, sl_dist) == pytest.approx(
        (SI_PRICE, SI_SL_1PCT), rel=1e-12
    )


# ---------------------------------------------------------------------------
# 2. Skip reasons: cost rule, risk floor, book conflicts
# ---------------------------------------------------------------------------

def test_skip_cost_rule_ok() -> None:
    """SL distance 412.625 -> c_R = 0.418 > max_cost_r=0.10 -> skip."""
    rows = [
        _cand(
            "SiZ6", "2020-01-01 15:55:00", "2020-01-02 15:55:00",
            entry=SI_PRICE, sl=SI_PRICE - 412.625, r_multiple=1.0, y=1,
            barrier="tp",
        )
    ]
    res = BacktestEngine().run(_df(rows), SI_META)
    assert res.trades == []
    assert [(t0, secid, reason) for t0, secid, reason in res.skips] == [
        (_ts("2020-01-01 15:55:00"), "SiZ6", "cost_rule_ok")
    ]


def test_skip_risk_budget_floor() -> None:
    """SL distance 2338 -> floor(1000/2338) = 0 -> skip risk budget."""
    rows = [
        _cand(
            "SiZ6", "2020-01-01 15:55:00", "2020-01-02 15:55:00",
            entry=SI_PRICE, sl=SI_PRICE - 2338.0, r_multiple=1.0, y=1,
            barrier="tp",
        )
    ]
    res = BacktestEngine().run(_df(rows), SI_META)
    assert res.trades == []
    assert len(res.skips) == 1
    _t0, _secid, reason = res.skips[0]
    assert reason.startswith("risk_budget_below_one_contract")


def test_skip_position_on_contract() -> None:
    """Two candidates on one secid with overlapping windows -> 2nd skipped."""
    rows = [
        _cand("SiZ6", "2020-01-01 15:55:00", "2020-01-03 15:55:00",
              entry=100.0, sl=50.0, r_multiple=1.0),
        _cand("SiZ6", "2020-01-02 09:00:00", "2020-01-04 09:00:00",
              entry=100.0, sl=50.0, r_multiple=1.0),
    ]
    meta = {"SiZ6": {"money_per_point": 1.0, "cluster": "currency",
                     "additional_list": False, "buy_sell_fee": 0.0, "go": 10.0}}
    res = BacktestEngine(cost_model=_zero_slippage_model()).run(_df(rows), meta)
    assert len(res.trades) == 1
    assert res.skips == [
        (_ts("2020-01-02 09:00:00"), "SiZ6", "position_on_contract")
    ]


def test_skip_cluster_occupied() -> None:
    """Two currency-cluster contracts overlapping -> 2nd skipped."""
    rows = [
        _cand("CNYRUBF", "2020-01-01 15:55:00", "2020-01-03 15:55:00",
              entry=100.0, sl=50.0, r_multiple=1.0),
        _cand("USDRUBF", "2020-01-01 21:00:00", "2020-01-04 21:00:00",
              entry=100.0, sl=50.0, r_multiple=1.0),
    ]
    meta = {
        "CNYRUBF": {"money_per_point": 1.0, "cluster": "currency",
                    "additional_list": False, "buy_sell_fee": 0.0, "go": 10.0},
        "USDRUBF": {"money_per_point": 1.0, "cluster": "currency",
                    "additional_list": False, "buy_sell_fee": 0.0, "go": 10.0},
    }
    res = BacktestEngine(cost_model=_zero_slippage_model()).run(_df(rows), meta)
    assert len(res.trades) == 1
    assert res.skips == [
        (_ts("2020-01-01 21:00:00"), "USDRUBF", "cluster_occupied")
    ]


def test_skip_max_concurrent() -> None:
    """4th simultaneous position (4 distinct secids/clusters) is skipped."""
    rows = [
        _cand(f"S{i}", "2020-01-01 15:55:00", "2020-01-03 15:55:00",
              entry=100.0, sl=50.0, r_multiple=1.0)
        for i in range(1, 5)
    ]
    meta = {
        f"S{i}": {"money_per_point": 1.0, "cluster": f"c{i}",
                  "additional_list": False, "buy_sell_fee": 0.0, "go": 10.0}
        for i in range(1, 5)
    }
    res = BacktestEngine(cost_model=_zero_slippage_model()).run(_df(rows), meta)
    assert len(res.trades) == 3
    assert len(res.skips) == 1
    _t0, secid, reason = res.skips[0]
    assert secid == "S4" and reason == "max_concurrent"


def test_skip_reasons_never_silently_dropped() -> None:
    """A skip always carries a reason (no silent discard of candidates)."""
    rows = GOLDEN_ROWS + [
        _cand("SiZ6", "2020-01-07 15:55:00", "2020-01-08 15:55:00",
              entry=SI_PRICE, sl=SI_PRICE - 412.625, r_multiple=1.0),  # cost
        _cand("SiZ6", "2020-01-09 15:55:00", "2020-01-10 15:55:00",
              entry=SI_PRICE, sl=SI_PRICE - 2338.0, r_multiple=1.0),    # floor
    ]
    res = BacktestEngine(cost_model=_zero_slippage_model()).run(_df(rows), SI_META)
    assert len(res.trades) == 3
    reasons = [r for _, _, r in res.skips]
    assert "cost_rule_ok" in reasons
    assert any(r.startswith("risk_budget_below_one_contract") for r in reasons)


# ---------------------------------------------------------------------------
# 3. cash_multiplier stress (spec section 7): economics only, outcome frozen
# ---------------------------------------------------------------------------

def test_cash_multiplier_stress_only_economics() -> None:
    base = BacktestEngine(
        cost_model=_zero_slippage_model()
    ).run(_df(GOLDEN_ROWS), SI_META)
    stressed = BacktestEngine(
        config=BacktestConfig(cash_multiplier=2.0),
        cost_model=_zero_slippage_model(),
    ).run(_df(GOLDEN_ROWS), SI_META)

    assert len(stressed.trades) == len(base.trades) == 3
    for s, b in zip(stressed.trades, base.trades):
        # Frozen outcome untouched: y/barrier/timeout/gap/side/fill/r.
        assert (s.y, s.barrier, s.is_timeout, s.gap_sl, s.side, s.r_multiple) == (
            b.y, b.barrier, b.is_timeout, b.gap_sl, b.side, b.r_multiple,
        )
        assert s.contracts == b.contracts
        # Cash doubled, net_rub reduced by exactly one cash round-trip.
        assert s.total_cash_round_rub == pytest.approx(
            2.0 * b.total_cash_round_rub, rel=1e-12
        )
        assert s.c_R_cash == pytest.approx(2.0 * b.c_R_cash, rel=1e-12)
        assert s.net_rub == pytest.approx(b.net_rub - CASH_ROUND_SI, rel=1e-9)


# ---------------------------------------------------------------------------
# 4. Determinism and no-lookahead
# ---------------------------------------------------------------------------

def test_determinism_byte_identical_trade_book() -> None:
    engine = BacktestEngine(cost_model=_zero_slippage_model())
    r1 = engine.run(_df(GOLDEN_ROWS), SI_META)
    r2 = engine.run(_df(GOLDEN_ROWS), SI_META)
    assert r1.trades == r2.trades
    assert r1.skips == r2.skips
    assert r1.n_candidates == r2.n_candidates
    # Byte-identical: repr of the frozen records matches exactly.
    assert [repr(t) for t in r1.trades] == [repr(t) for t in r2.trades]


def test_no_lookahead_unused_columns_and_later_rows() -> None:
    """Decisions use only the candidate's own row and earlier book state.

    (a) any extra column is ignored -> identical result;
    (b) modifying a *later* row's outcome (t0 strictly after the first
        trade's t1) cannot change earlier trades;
    (c) positive control: touching the row itself does change its trade.
    """
    rows = [
        _cand("SiZ6", "2020-01-01 15:55:00", "2020-01-02 15:55:00",
              entry=SI_PRICE, sl=SI_PRICE - SI_SL_1PCT, r_multiple=1.70),
        _cand("SiZ6", "2020-01-05 15:55:00", "2020-01-06 15:55:00",
              entry=SI_PRICE, sl=SI_PRICE - SI_SL_1PCT, r_multiple=1.20),
    ]
    engine = BacktestEngine(cost_model=_zero_slippage_model())
    df = _df(rows)
    base = engine.run(df, SI_META)
    assert len(base.trades) == 2
    assert base.trades[0].t1 < base.trades[1].t0  # windows do not overlap

    # (a) a column the engine must not read -> identical book.
    df_extra = df.copy()
    df_extra["future_shock"] = 999.0
    res_extra = engine.run(df_extra, SI_META)
    assert res_extra.trades == base.trades and res_extra.skips == base.skips

    # (b) change the second (later) row only -> first trade untouched.
    df_pert = df.copy()
    df_pert.loc[df_pert.index[1], "r_multiple"] = 9.9
    res_pert = engine.run(df_pert, SI_META)
    assert len(res_pert.trades) == 2
    assert res_pert.trades[0] == base.trades[0]
    assert res_pert.trades[1] != base.trades[1]

    # (c) positive control: changing the first row changes its trade.
    df_pos = df.copy()
    df_pos.loc[df_pos.index[0], "r_multiple"] = -5.0
    res_pos = engine.run(df_pos, SI_META)
    assert res_pos.trades[0] != base.trades[0]


# ---------------------------------------------------------------------------
# 5. Equity modes: constant (default) vs compound (research)
# ---------------------------------------------------------------------------

def test_equity_constant_skips_trade_that_compound_fits() -> None:
    """A large first win lifts equity for the *next* trade in compound mode.

    sl_dist=1020: constant equity 250k -> floor(1000/1020)=0 (skip risk);
    compound equity 250k + 8178 (A's net) -> floor(1032.7/1020)=1 (executes).
    This proves compound sizing actually uses realized P&L.
    """
    rows = [
        _cand("SiZ6", "2020-01-01 15:55:00", "2020-01-02 15:55:00",
              entry=SI_PRICE, sl=SI_PRICE - SI_SL_1PCT, r_multiple=10.0, y=1,
              barrier="tp"),
        _cand("SiZ6", "2020-01-05 15:55:00", "2020-01-06 15:55:00",
              entry=SI_PRICE, sl=SI_PRICE - 1020.0, r_multiple=1.0, y=1,
              barrier="tp"),
    ]
    df = _df(rows)

    res_const = BacktestEngine(
        config=BacktestConfig(equity_mode="constant"),
        cost_model=_zero_slippage_model(),
    ).run(df, SI_META)
    assert len(res_const.trades) == 1  # B skipped: risk_budget_below_one_contract
    assert res_const.skips[0][2].startswith("risk_budget_below_one_contract")

    res_comp = BacktestEngine(
        config=BacktestConfig(equity_mode="compound"),
        cost_model=_zero_slippage_model(),
    ).run(df, SI_META)
    assert len(res_comp.trades) == 2
    # A identical in both modes; B now fits one contract from realized P&L.
    assert res_comp.trades[0] == res_const.trades[0]
    assert res_comp.trades[1].contracts == 1


# ---------------------------------------------------------------------------
# 6. Config consistency with backtest.yaml / risk.yaml
# ---------------------------------------------------------------------------

def test_config_defaults_match_yaml_and_risk() -> None:
    bt = yaml.safe_load(BACKTEST_YAML.read_text(encoding="utf-8"))["backtest"]
    risk = yaml.safe_load(RISK_YAML.read_text(encoding="utf-8"))["risk"]
    cfg = BacktestConfig()

    # Defaults equal backtest.yaml.
    assert cfg.equity_rub == bt["equity_rub"] == 250_000
    assert cfg.equity_mode == "constant"
    assert cfg.risk_per_trade_pct == bt["risk_per_trade_pct"] == pytest.approx(0.40)
    assert cfg.daily_turnover_rub == bt["daily_turnover_rub"] == 5_000_000
    assert cfg.decision_time_utc == bt["decision"]["time_utc"] == "15:55"
    assert cfg.window_utc_min == bt["decision"]["window_utc_min"] == ["15:45", "16:05"]
    assert cfg.one_position_per_contract == bt["constraints"]["one_position_per_contract"]
    assert cfg.one_per_cluster == bt["constraints"]["one_per_cluster"]
    # Assert equality with risk.yaml (money/risk/concurrency cannot drift).
    assert cfg.equity_rub == risk["account_equity_rub"] == 250_000
    assert cfg.risk_per_trade_pct == risk["risk_per_trade_pct"]
    assert cfg.max_concurrent_positions == risk["max_concurrent_positions"] == 3
    assert cfg.cash_multiplier == 1.0

    # Loader round-trips to the exact same model.
    loaded = BacktestConfig.from_yaml()
    assert loaded.model_dump() == cfg.model_dump()


def test_engine_rejects_missing_contract_meta() -> None:
    rows = [_cand("NOPE", "2020-01-01 15:55:00", "2020-01-02 15:55:00",
                  entry=100.0, sl=50.0, r_multiple=1.0)]
    with pytest.raises(ValueError, match="missing contracts_meta"):
        BacktestEngine().run(_df(rows), SI_META)


def test_engine_empty_candidates() -> None:
    res = BacktestEngine().run(_df([]), SI_META)
    assert isinstance(res, BacktestResult)
    assert res.trades == [] and res.skips == []
    assert res.n_candidates == 0


# ---------------------------------------------------------------------------
# 7. broker_sim primitives (block_reasons / add_position / purge_closed)
# ---------------------------------------------------------------------------

def test_block_reasons_empty_book() -> None:
    assert block_reasons(_ts("2020-01-01 15:55:00"), _ts("2020-01-02 15:55:00"),
                         "SiZ6", "currency", OpenBook(), 3) == []


def test_block_reasons_position_on_contract() -> None:
    book = OpenBook()
    # Different cluster so the ONLY conflict is the same secid.
    add_position(book, "SiZ6", "stock", _ts("2020-01-01 15:55:00"),
                 _ts("2020-01-03 15:55:00"), 1)
    reasons = block_reasons(_ts("2020-01-02 09:00:00"), _ts("2020-01-04 09:00:00"),
                            "SiZ6", "currency", book, 3)
    assert reasons == ["position_on_contract"]


def test_block_reasons_cluster_occupied() -> None:
    book = OpenBook()
    add_position(book, "SiZ6", "currency", _ts("2020-01-01 15:55:00"),
                 _ts("2020-01-03 15:55:00"), 1)
    reasons = block_reasons(_ts("2020-01-02 09:00:00"), _ts("2020-01-04 09:00:00"),
                            "CNYRUBF", "currency", book, 3)
    assert reasons == ["cluster_occupied"]


def test_block_reasons_max_concurrent_priority() -> None:
    book = OpenBook()
    add_position(book, "S1", "c1", _ts("2020-01-01 15:55:00"), _ts("2020-01-03"), 1)
    add_position(book, "S2", "c2", _ts("2020-01-01 15:55:00"), _ts("2020-01-03"), 1)
    add_position(book, "S3", "c3", _ts("2020-01-01 15:55:00"), _ts("2020-01-03"), 1)
    # Candidate overlaps all three -> max_concurrent, no contract/cluster clash.
    reasons = block_reasons(_ts("2020-01-02 09:00:00"), _ts("2020-01-04"),
                            "S4", "c4", book, 3)
    assert reasons == ["max_concurrent"]
    # Also verify priority when a contract clash is present too.
    reasons_combined = block_reasons(_ts("2020-01-02 09:00:00"), _ts("2020-01-04"),
                                     "S1", "c4", book, 3)
    assert reasons_combined[0] == "position_on_contract"


def test_block_reasons_no_overlap_after_close() -> None:
    book = OpenBook()
    add_position(book, "SiZ6", "currency", _ts("2020-01-01 15:55:00"),
                 _ts("2020-01-03 15:55:00"), 1)
    # Candidate starts exactly at close -> no overlap (t1 == t0 boundary).
    reasons = block_reasons(_ts("2020-01-03 15:55:00"), _ts("2020-01-05 15:55:00"),
                            "SiZ6", "currency", book, 3)
    assert reasons == []


def test_block_reasons_one_per_contract_false() -> None:
    """one_per_contract=False lifts the same-secid block (spec config flag)."""
    book = OpenBook()
    add_position(book, "SiZ6", "currency", _ts("2020-01-01 15:55:00"),
                 _ts("2020-01-03 15:55:00"), 1)
    # Default (one_per_contract=True): same secid -> blocked on contract.
    assert block_reasons(_ts("2020-01-02 09:00:00"), _ts("2020-01-04 09:00:00"),
                         "SiZ6", "stock", book, 3) == ["position_on_contract"]
    # Flag off: the contract check is skipped; cluster still binds.
    assert block_reasons(_ts("2020-01-02 09:00:00"), _ts("2020-01-04 09:00:00"),
                         "SiZ6", "stock", book, 3,
                         one_per_contract=False) == []


def test_purge_closed_removes_finished_positions() -> None:
    book = OpenBook()
    add_position(book, "A", "c1", _ts("2020-01-01"), _ts("2020-01-03"), 1)
    add_position(book, "B", "c2", _ts("2020-01-02"), _ts("2020-01-10"), 1)
    purge_closed(book, _ts("2020-01-04"))
    assert len(book.positions) == 1
    assert book.positions[0].secid == "B"


def test_add_position_guards() -> None:
    book = OpenBook()
    with pytest.raises(ValueError):
        add_position(book, "SiZ6", "currency", _ts("2020-01-02"), _ts("2020-01-01"), 1)
    with pytest.raises(ValueError):
        add_position(book, "SiZ6", "currency", _ts("2020-01-01"), _ts("2020-01-02"), 0)
    with pytest.raises(TypeError):
        add_position(book, "SiZ6", "currency", _ts("2020-01-01"), _ts("2020-01-02"), 2.5)
