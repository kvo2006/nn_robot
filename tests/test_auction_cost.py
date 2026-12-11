"""Tests for F1 auction cost-model (T-20261211-21, PLAN-20261211i §6-F1).

Protocol contract (pre-registered before any run):

- entry/exit = auction single prints 09:59 MSK (m=599) / 18:45 MSK (m=1125),
  valid <=> high == low AND value > 0 (price = close);
- R_print = -ret_print / sigma20  (short M1 on d_ex);
- costs E1-identical per-event: cost_frac = 2*0.05% + 2*Roll-PIT h_frac,
  cost_R = cost_frac / sigma20 (NOT a single 0.2133σ constant);
- capacity: notional = 0.228·E = 57 000 ₽; participation <= 5% ->
  min auction value >= 4.56·E = 1 140 000 ₽; pass_capacity = auc_ok AND
  min(value_599, value_1125) >= threshold;
- gate: cost_bit (median & p90 cost_R <= 0.08σ on Q5∧capacity∧cost-valid)
  AND rate_bit (pass_capacity >= 6/мес over participation months); fail-closed;
- kill: kill_1 (mean cost_R > 0.10σ), kill_2 (pass_capacity < 3/мес);
- audit: test rows read as exclusion mask only;
- determinism: no RNG in any stat; two passes are byte-identical.

These tests fix the *protocol arithmetic* (no tuning, no signal claims).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.backtest.auction_cost import (
    AuctionCostConfig,
    apply_capacity,
    attach_auctions,
    attach_cost_fields,
    audit_bits_f1,
    capacity_threshold,
    compute_auction_cost,  # noqa: F401 (import-guard of the orchestration entry)
    dedup_events,
    f1_gate_and_report,
    months_of,
    print_is_valid,
    read_auction_prints,
    trade_notional,
)
from nn_robot.data.event_baseline import day_ordinals


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _epoch(day: str) -> int:
    return int(day_ordinals(pd.Series([pd.Timestamp(day)]))[0])


def _cfg(**kw) -> AuctionCostConfig:
    base = dict(entry_m=599, exit_m=1125, equity_e=250_000.0,
                notional_factor=0.228, participation_max=0.05,
                cost_gate_sigma=0.08, rate_gate_per_month=6.0,
                kill_1_sigma=0.10, kill_2_per_month=3.0, budget_sigma=0.069)
    base.update(kw)
    return AuctionCostConfig(**base)


def _begin_utc(day: str, minute: int) -> pd.Timestamp:
    """UTC ``begin`` for a bar that reads back at MSK minute ``minute``."""
    return (pd.Timestamp(day).tz_localize("Europe/Moscow")
            + pd.Timedelta(minutes=int(minute))).tz_convert("UTC")


def _bar(day: str, minute: int, close: float, value: float,
         high: float | None = None, low: float | None = None) -> dict:
    h = close if high is None else high
    l = close if low is None else low
    return {"begin": _begin_utc(day, minute), "open": close, "high": h,
            "low": l, "close": close, "volume": value, "value": value}


def _mk_lake(root: Path, name: str, rows: list[dict], *,
             with_value: bool = True) -> Path:
    df = pd.DataFrame(rows)
    if not with_value:
        df = df.drop(columns=["value"], errors="ignore")
    df["begin"] = pd.to_datetime(df["begin"], utc=True)
    p = root / name
    p.mkdir(parents=True, exist_ok=True)
    out = p / "1m.parquet"
    df.to_parquet(out, index=False)
    return out


def _gate_frame(n: int = 12, cost: float = 0.05, n_months: int = 2,
                q: float = 4.0, pass_capacity: bool = True) -> pd.DataFrame:
    """Footprint-shaped frame: n events distributed over n_months months."""
    dates: list[pd.Timestamp] = []
    for m in range(n_months):
        base = pd.Timestamp(f"2023-{m+1:02d}-02") + pd.Timedelta(days=1)
        dates += [base + pd.Timedelta(days=i) for i in range(n // n_months)]
    rows = []
    for i in range(n):
        rows.append({
            "secid": f"S{i % 3}", "d_ex": dates[i], "sigma": 0.02,
            "dyield": 0.10, "q": q, "h_na": False, "cost_R": cost,
            "net_R": 0.40, "R_print": 0.50, "ret_print": -0.01,
            "entry_ok": True, "exit_ok": True, "auc_ok": True,
            "pass_capacity": pass_capacity, "min_auction_value": 2_000_000.0,
            "participation": 0.0285,
        })
    return pd.DataFrame(rows)


def _sha(d: dict) -> str:
    blob = json.dumps(d, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# config / arithmetic
# ---------------------------------------------------------------------------
def test_config_defaults():
    cfg = AuctionCostConfig()
    assert cfg.entry_m == 599 and cfg.exit_m == 1125
    assert cfg.n_quintiles == 5
    assert cfg.cost_gate_sigma == 0.08
    assert cfg.rate_gate_per_month == 6.0
    assert cfg.kill_1_sigma == 0.10 and cfg.kill_2_per_month == 3.0
    assert cfg.budget_sigma == 0.069
    assert cfg.ladder_bp == (3, 5, 7, 10)
    assert cfg.ladder_sigma_pct == (1.5, 2.0, 3.0)


def test_config_yaml_roundtrip(tmp_path):
    y = tmp_path / "auction_cost.yaml"
    y.write_text("""
auction_cost:
  events_config: configs/events.yaml
  panel: data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet
  shares_candles_root: data/raw/moex_shares/RUN-20261207-224128-ca68936/candles
  entry_m: 599
  exit_m: 1125
  commission_pct_side: 0.0005
  roll_window_days: 20
  roll_min_valid: 5
  equity_e: 250000.0
  notional_factor: 0.228
  participation_max: 0.05
  n_quintiles: 5
  cost_gate_sigma: 0.08
  rate_gate_per_month: 6.0
  kill_1_sigma: 0.10
  kill_2_per_month: 3.0
  budget_sigma: 0.069
  ladder_bp: [3, 5, 7, 10]
  ladder_sigma_pct: [1.5, 2.0, 3.0]
""", encoding="utf-8")
    cfg = AuctionCostConfig.from_yaml(y)
    assert cfg.entry_m == 599 and cfg.exit_m == 1125
    assert cfg.notional_factor == pytest.approx(0.228)
    assert cfg.participation_max == pytest.approx(0.05)
    assert cfg.roll_window_days == 20 and cfg.roll_min_valid == 5


def test_capacity_threshold_arithmetic():
    cfg = _cfg()
    assert trade_notional(cfg) == pytest.approx(57_000.0)   # 0.228·250 000
    assert capacity_threshold(cfg) == pytest.approx(1_140_000.0)  # 4.56·E


def test_print_is_valid_auction_only():
    assert print_is_valid({"close": 100.0, "high": 100.0, "low": 100.0,
                           "value": 50.0}) is True
    assert print_is_valid({"close": 100.0, "high": 101.0, "low": 99.0,
                           "value": 50.0}) is False   # high > low
    assert print_is_valid({"close": 100.0, "high": 100.0, "low": 100.0,
                           "value": 0.0}) is False    # value == 0
    assert print_is_valid(None) is False
    assert print_is_valid({"close": np.nan, "high": 100.0, "low": 100.0,
                           "value": 50.0}) is False


# ---------------------------------------------------------------------------
# footprint dedup
# ---------------------------------------------------------------------------
def test_dedup_events_sums_dyield_keeps_order():
    tv = pd.DataFrame({
        "secid": ["A", "A", "B", "C", "D", "E", "F"],
        "d_ex": [pd.Timestamp("2023-01-09"), pd.Timestamp("2023-01-09"),
                 pd.Timestamp("2023-01-10"), pd.Timestamp("2023-01-11"),
                 pd.Timestamp("2023-01-12"), pd.Timestamp("2023-01-13"),
                 pd.Timestamp("2023-01-15")],
        "dyield": [0.02, 0.03, 0.10, 0.15, 0.20, 0.25, 0.30],
        "sigma": [0.02] * 7,
        "foo": [1, 2, 3, 4, 5, 6, 7],
    })
    out = dedup_events(tv, 5)
    assert len(out) == 6
    assert list(out["secid"]) == ["A", "B", "C", "D", "E", "F"]  # first-appearance order
    a = out[out["secid"] == "A"].iloc[0]
    assert a["dyield"] == pytest.approx(0.05)   # co-clearing summed
    assert a["foo"] == 1                        # scalar from the first row
    qs = out.sort_values("dyield")["q"].to_numpy(dtype=float)
    assert np.all(np.diff(qs) >= 0)             # q monotone in dyield
    assert float(out.loc[out["secid"] == "F", "q"].iloc[0]) \
        == float(5 - 1)                          # top dyield = Q5


# ---------------------------------------------------------------------------
# auction prints / attach
# ---------------------------------------------------------------------------
def test_read_auction_prints_later_wins(tmp_path):
    root = tmp_path / "candles"
    rows = [
        _bar("2023-01-09", 599, 100.0, 1_000_000),
        _bar("2023-01-09", 599, 102.0, 800_000),   # later duplicate, wins
        _bar("2023-01-09", 1125, 101.0, 1_000_000),
    ]
    _mk_lake(root, "TSTA", rows)
    prints = read_auction_prints(root, "TSTA", entry_m=599, exit_m=1125)
    d = prints[_epoch("2023-01-09")]
    assert d["entry"]["close"] == 102.0              # later-wins
    assert d["entry"]["value"] == pytest.approx(800_000.0)
    assert d["exit"]["close"] == 101.0


def test_attach_auctions_synthetic(tmp_path):
    root = tmp_path / "candles"
    rows = [
        _bar("2023-01-09", 599, 100.0, 1_000_000),          # valid entry
        _bar("2023-01-09", 1125, 101.0, 900_000),           # valid exit
        _bar("2023-01-10", 599, 100.0, 2_000_000),          # valid entry
        _bar("2023-01-10", 1125, 101.0, 500_000,
             high=102.0, low=99.0),                        # NON-auction exit
        _bar("2023-01-11", 1125, 101.0, 1_000_000),         # no entry bar
    ]
    _mk_lake(root, "TSTA", rows)
    ev = pd.DataFrame({
        "secid": ["TSTA", "TSTA", "TSTA"],
        "d_ex": [pd.Timestamp("2023-01-09"), pd.Timestamp("2023-01-10"),
                 pd.Timestamp("2023-01-11")],
        "sigma": [0.02, 0.02, 0.02],
    })
    out = attach_auctions(ev, root, _cfg())
    r0 = out.iloc[0]
    assert bool(r0["auc_ok"]) is True
    assert r0["entry_close"] == pytest.approx(100.0)
    assert r0["exit_close"] == pytest.approx(101.0)
    assert r0["ret_print"] == pytest.approx(101.0 / 100.0 - 1.0)
    assert r0["R_print"] == pytest.approx(-(101.0 / 100.0 - 1.0) / 0.02)
    assert bool(out.iloc[1]["auc_ok"]) is False    # non-auction exit
    assert bool(out.iloc[2]["auc_ok"]) is False    # missing entry bar


def test_attach_auctions_missing_value_column_fails(tmp_path):
    # lake without the ``value`` column -> value 0 -> print invalid (not a
    # position), regardless of high == low.
    root = tmp_path / "candles"
    rows = [
        _bar("2023-01-09", 599, 100.0, 1_000_000),
        _bar("2023-01-09", 1125, 101.0, 1_000_000),
    ]
    _mk_lake(root, "TSTA", rows, with_value=False)
    ev = pd.DataFrame({
        "secid": ["TSTA"],
        "d_ex": [pd.Timestamp("2023-01-09")],
        "sigma": [0.02],
    })
    out = attach_auctions(ev, root, _cfg())
    assert bool(out.iloc[0]["auc_ok"]) is False
    assert np.isnan(out.iloc[0]["entry_close"])


# ---------------------------------------------------------------------------
# costs / capacity math
# ---------------------------------------------------------------------------
def test_attach_cost_fields_math():
    ev = pd.DataFrame({
        "h_frac": [0.001, np.nan],
        "sigma": [0.02, 0.02],
        "R_print": [0.5, 0.5],
        "ret_print": [-0.01, -0.01],
    })
    out = attach_cost_fields(ev, 0.0005)
    r = out.iloc[0]
    assert r["cost_frac"] == pytest.approx(0.003)      # 2*0.0005 + 2*0.001
    assert r["cost_R"] == pytest.approx(0.003 / 0.02)  # 0.15
    assert r["net_R"] == pytest.approx(0.5 - 0.15)
    assert bool(r["net_hit"]) is True                  # ret + cost_frac < 0
    assert np.isnan(out.iloc[1]["cost_R"])             # h_na -> cost_na
    assert np.isnan(out.iloc[1]["net_hit"])


def test_apply_capacity_threshold():
    ev = pd.DataFrame({
        "auc_ok": [True, True, False],
        "entry_value": [2_000_000.0, 500_000.0, 2_000_000.0],
        "exit_value": [1_500_000.0, 600_000.0, 1_500_000.0],
    })
    out = apply_capacity(ev, _cfg())
    assert list(out["pass_capacity"]) == [True, False, False]
    assert out["min_auction_value"].iloc[0] == pytest.approx(1_500_000.0)
    assert out["participation"].iloc[0] == pytest.approx(57_000.0 / 1_500_000.0)
    assert np.isnan(out["participation"].iloc[2])      # auc_ok False


# ---------------------------------------------------------------------------
# gate / kill / report-only
# ---------------------------------------------------------------------------
def test_gate_pass_when_both_bits():
    fr = _gate_frame(n=12, cost=0.05, n_months=2)     # 6/мес, cost 0.05
    rep = f1_gate_and_report(fr, _cfg())
    g = rep["gate"]
    assert g["cost_bit"] is True and g["rate_bit"] is True
    assert g["pass"] is True and rep["verdict"] == "PASS"
    assert g["cost_stats"]["n"] == 12
    assert g["cost_stats"]["median"] == pytest.approx(0.05)
    assert g["cost_stats"]["p90"] == pytest.approx(0.05)
    assert g["n_pass_capacity"] == 12
    assert g["n_months_participation"] == 2
    assert g["rate_per_month"] == pytest.approx(6.0)
    assert rep["kill"]["kill_1"] is False and rep["kill"]["kill_2"] is False


def test_gate_cost_bit_fails_on_high_cost_kill_1():
    fr = _gate_frame(n=12, cost=0.15, n_months=2)
    rep = f1_gate_and_report(fr, _cfg())
    assert rep["gate"]["cost_bit"] is False
    assert rep["gate"]["pass"] is False
    assert rep["kill"]["kill_1"] is True              # mean 0.15 > 0.10
    assert rep["verdict"] == "KILL"


def test_gate_rate_bit_fails_no_kill_measured_partially():
    fr = _gate_frame(n=10, cost=0.05, n_months=2)     # 5/мес -> rate FAIL
    rep = f1_gate_and_report(fr, _cfg())
    assert rep["gate"]["cost_bit"] is True
    assert rep["gate"]["rate_bit"] is False           # 5 < 6
    assert rep["gate"]["pass"] is False
    assert rep["kill"]["kill_1"] is False and rep["kill"]["kill_2"] is False
    assert rep["verdict"] == "MEASURED-PARTIALLY"


def test_gate_fail_closed_on_empty():
    fr = _gate_frame(n=0)
    rep = f1_gate_and_report(fr, _cfg())
    g = rep["gate"]
    assert g["cost_bit"] is False and g["rate_bit"] is False
    assert g["pass"] is False
    assert g["cost_stats"]["n"] == 0
    assert g["cost_stats"]["median"] is None and g["cost_stats"]["p90"] is None
    assert g["rate_per_month"] in (0.0, None)
    assert rep["kill"]["kill_2"] is True              # 0/мес < 3
    assert rep["verdict"] == "KILL"


def test_gate_kill_wins_over_nominal_pass_heavy_tail():
    # Fail-closed precedence (spec-audit M5): mean cost_R > 0.10σ (heavy upper
    # tail) overrides a nominal median&p90 <= 0.08σ PASS -> KILL.
    vals = [0.02] * 11 + [1.08]                        # median 0.02, p90 0.02,
    rows = []
    for i, v in enumerate(vals):
        rows.append({
            "secid": f"S{i % 3}",
            "d_ex": pd.Timestamp("2023-01-08") + pd.Timedelta(days=i),
            "sigma": 0.02, "dyield": 0.10, "q": 4.0, "h_na": False,
            "cost_R": v, "net_R": 0.3, "R_print": 0.5, "ret_print": -0.01,
            "entry_ok": True, "exit_ok": True, "auc_ok": True,
            "pass_capacity": True, "min_auction_value": 2_000_000.0,
            "participation": 0.0285,
        })
    rep = f1_gate_and_report(pd.DataFrame(rows), _cfg())
    # 12 events all in one calendar month spread -> rate 12/мес (>=6), Q5 sample
    # median 0.02 and p90 0.02 pass the cost gate...
    assert rep["gate"]["cost_bit"] is True
    assert rep["gate"]["rate_bit"] is True
    # ... but the heavy upper tail pushes the mean > 0.10σ:
    # (11*0.02 + 1.08)/12 = 0.1083 > 0.10 -> kill_1 fires and wins over PASS.
    assert rep["kill"]["kill_1"] is True
    assert rep["verdict"] == "KILL"                   # kill wins over PASS


def test_report_only_calendar_month_denominator():
    # M3 (spec-audit): calendar-month denominator is report-only, never a gate
    # input.  The gate rate divides by *participation* months (unique months of
    # pass_capacity events); the calendar denominator spans min..max d_ex
    # inclusive (here 2022-01..2022-04, with Feb/Mar empty).
    fr = _gate_frame(n=12, cost=0.05, n_months=2)
    fr["d_ex"] = ([pd.Timestamp("2022-01-02") + pd.Timedelta(days=i)
                   for i in range(6)]
                  + [pd.Timestamp("2022-04-05") + pd.Timedelta(days=i)
                     for i in range(6)])
    rep = f1_gate_and_report(fr, _cfg())
    g = rep["gate"]
    assert g["n_months_calendar"] == 4                # 2022-01..2022-04
    assert g["rate_per_calendar_month"] == pytest.approx(12.0 / 4.0)  # 3.0
    assert g["n_months_participation"] == 2           # only Jan + Apr
    assert g["rate_per_month"] == pytest.approx(6.0)
    assert g["rate_bit"] is True                      # gate uses participation
    # months (6/мес >= 6), NOT the wider calendar span (which would give 3/мес)
    assert g["pass"] is True


def test_gate_rate_counts_whole_footprint_cost_sample_only_q5():
    # non-Q5 pass_capacity events count toward rate but NOT the cost sample.
    fr = _gate_frame(n=6, cost=0.05, n_months=1)      # 6 events, 1 month
    extra = _gate_frame(n=1, cost=0.01, n_months=1).iloc[[0]].copy()
    extra["q"] = 3.0                                   # below Q5
    fr = pd.concat([fr, extra], ignore_index=True)
    rep = f1_gate_and_report(fr, _cfg())
    assert rep["gate"]["n_pass_capacity"] == 7        # whole footprint
    assert rep["gate"]["cost_stats"]["n"] == 6        # Q5 only
    assert rep["gate"]["rate_per_month"] == pytest.approx(7.0)


def test_report_only_blocks_shape():
    fr = _gate_frame(n=12, cost=0.06, n_months=2)
    rep = f1_gate_and_report(fr, _cfg())
    e = rep["economy_q5cap"]
    assert e["n"] == 12 and e["n_months"] == 2
    assert e["gross_R"] == pytest.approx(0.5)
    assert e["net_R"] == pytest.approx(0.4)
    assert e["rate_cost_le_budget"] is not None
    tab = rep["ladder"]["bp_x_sigma_pct"]
    assert set(tab) == {"3", "5", "7", "10"}
    for bp in tab.values():
        assert set(bp) == {"1.5", "2.0", "3.0"}
        for sp in bp.values():
            assert sp["threshold_sigma"] > 0 and sp["n"] >= 0
    assert set(rep["ladder"]["fixed_thresholds"]) == {"budget_0.069", "gate_0.08"}
    tiers = rep["sigma20_q5_tiers"]
    assert tiers["n"] == 12 and tiers["median"] == pytest.approx(2.0)
    lb = rep["loss_breakdown"]
    assert lb["n_total_footprint"] == 12 and lb["n_low_capacity"] == 0
    c = rep["capacity"]
    assert c["n_events"] == 12 and c["n_names"] == 3
    assert c["threshold_value"] == pytest.approx(1_140_000.0)


def test_audit_bits_test_rows_never_in_aggregates():
    events_df = pd.DataFrame({
        "secid": ["A", "B", "C", "D"],
        "seg": ["train", "val", "test", "test"],
        "dyield": [0.05, 0.06, 0.07, 0.15],
    })
    tv_df = events_df[events_df["seg"].isin(["train", "val"])].reset_index()
    ab = audit_bits_f1(events_df, tv_df, 0.003, 0.20)
    assert ab["n_test_events_read_but_never_used"] == 2
    assert ab["n_test_events_in_aggregates"] == 0
    assert ab["tv_seg_counts"] == {"train": 1, "val": 1}


def test_billable_months():
    s = pd.Series([pd.Timestamp("2023-01-09"), pd.Timestamp("2023-01-10"),
                   pd.Timestamp("2023-02-01")])
    m = months_of(s)
    assert m.nunique() == 2
    assert set(m.astype(str).unique()) == {"2023-01", "2023-02"}


# ---------------------------------------------------------------------------
# determinism (no RNG in stats)
# ---------------------------------------------------------------------------
def test_report_blocks_deterministic_repeat():
    fr = _gate_frame(n=12, cost=0.06, n_months=2)
    r1 = f1_gate_and_report(fr, _cfg())
    r2 = f1_gate_and_report(fr, _cfg())
    assert _sha(r1) == _sha(r2)
    assert _sha(r1) == _sha(r1)                      # byte-identical payload
