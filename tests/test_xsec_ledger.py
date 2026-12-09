"""F0 ΣIR²-ledger tests (PLAN-20261209f, wave F0).

Covers:
  * IR_p formula vs the published PLAN §1 table, required average IR and the
    §10 Appendix-A budget audit (0.2236 avg -> 0.551 IR_p -> 6.2 %/quarter);
  * the *corrected* direct monthly-sum cost ladder -- provably not the ``turn*21``
    formula (17.5/19.8 active days, not 21);
  * corr-matrix machinery (Pearson of daily rank-IC, rho-bar);
  * integration on the frozen panel: plan numbers within <=2%, passport IC in
    the S0 tolerances, no ``test`` key, audit bit, verdict PASS, determinism.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.xsec_eval import ACCEPTANCE_LOWTURN
from nn_robot.data.xsec_ledger import (APPENDIX_A_NET_IR, LedgerConfig,
                                       budget_audit, check_ladder_reference,
                                       component_corr, compute_ledger, ir_p,
                                       ir_p_table, load_ledger_frames,
                                       monthly_ladder, required_avg_ir)

PANEL = "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
BASELINE = "reports/xsec-s0-baseline.json"


# ---------------------------------------------------------------------------
# IR_p projection + budget audit (PLAN §1 / §10)
# ---------------------------------------------------------------------------
def test_ir_p_matches_plan_table():
    """Published PLAN §1 rows (n x IR_c x rho -> IR_p) must reproduce exactly."""
    cases = [
        (0.345, 1, 0.0, 0.345),   # single component = itself
        (0.385, 1, 0.0, 0.385),
        (0.40, 10, 0.15, 0.825),
        (0.35, 12, 0.10, 0.837),
        (0.35, 16, 0.10, 0.885),
        (0.30, 20, 0.10, 0.788),
        (0.30, 20, 0.15, 0.684),
        (0.28, 24, 0.10, 0.755),
    ]
    for ir_c, n, rho, expected in cases:
        got = ir_p(ir_c, n, rho)
        assert math.isclose(got, expected, abs_tol=0.002), (ir_c, n, rho, got)


def test_ir_p_table_invariant_diversification():
    """rho=0 -> IR_p grows with n; rho=1 -> IR_p == ir_c (no diversification)."""
    t = ir_p_table(0.30, (4, 9, 16), (0.0, 1.0))
    assert t["n=4"]["rho=0"] < t["n=9"]["rho=0"] < t["n=16"]["rho=0"]
    for n_row in ("n=4", "n=9", "n=16"):
        assert math.isclose(t[n_row]["rho=1"], 0.30, abs_tol=1e-9)


def test_required_avg_ir_and_budget_audit_matches_plan_10():
    """PLAN §10 audit: avg 0.2236 -> IR_p(14,0.10)=0.551 -> 6.2%/q, gap +49%."""
    avg = float(np.mean(APPENDIX_A_NET_IR))
    assert math.isclose(avg, 0.2236, abs_tol=0.001)
    assert math.isclose(required_avg_ir(14, 0.10), 0.333, abs_tol=0.001)
    audit = budget_audit(APPENDIX_A_NET_IR, 14, 0.10)
    assert math.isclose(audit["ir_p_projected"], 0.551, abs_tol=0.002)
    assert math.isclose(audit["pct_mo"], 2.01, abs_tol=0.02)
    assert math.isclose(audit["pct_quarter_pct"], 6.2, abs_tol=0.1)
    assert math.isclose(audit["gap_pct"], 49.0, abs_tol=1.5)
    assert audit["target_met"] is False      # first tranche alone misses
    # Appendix A has exactly 14 positions (PLAN §10)
    assert len(APPENDIX_A_NET_IR) == 14


def test_budget_audit_required_table_rows():
    """§10 required average IR per (n, rho) -- published numbers."""
    expected = {(14, 0.10): 0.333, (16, 0.10): 0.325,
                (20, 0.10): 0.313, (20, 0.15): 0.361}
    for (n, rho), exp in expected.items():
        assert math.isclose(required_avg_ir(n, rho), exp, abs_tol=0.001), (n, rho)


# ---------------------------------------------------------------------------
# direct monthly-sum cost ladder (the corrected measure)
# ---------------------------------------------------------------------------
def _monthly_fixture():
    idx = pd.to_datetime(["2022-01-03", "2022-01-04", "2022-01-05",
                          "2022-02-01", "2022-02-02",
                          "2022-03-01", "2022-03-02", "2022-03-03"])
    gross = pd.Series([1.0, 2.0, 3.0, 4.0, 6.0, 10.0, 10.0, 10.0], index=idx)
    turn = pd.Series([0.1] * 8, index=idx)
    mask = pd.Series([True, False, True, True, True, True, True, True],
                     index=idx)  # 7 active days: Jan 2, Feb 2, Mar 3
    months = pd.Series(idx, index=idx).dt.to_period("M")
    return gross, turn, months, mask


def test_monthly_ladder_direct_sums_not_21_formula():
    """Ladder cost must use monthly sums over actually-active days, not *21."""
    gross, turn, months, mask = _monthly_fixture()
    lad = monthly_ladder(gross, turn, months, mask, costs_bp=(2.0, 7.0))
    assert lad["months"] == 3
    assert lad["active_days_per_month"] == 2.33       # (2+2+3)/3
    # monthly gross sums (masked): Jan {1,3}=4, Feb {4,6}=10, Mar {10,10,10}=30
    sums = np.array([4.0, 10.0, 30.0])
    tol = 0.0001   # ladder rounds pct values to 4 decimals
    assert math.isclose(lad["gross_pct_mo"], 100 * sums.mean(), abs_tol=tol)
    assert math.isclose(lad["sigma_pct_mo"], 100 * sums.std(ddof=1), abs_tol=tol)
    assert math.isclose(lad["gross_IR_mo"],
                        sums.mean() / sums.std(ddof=1), abs_tol=tol)
    # cost @2bp = 100 * 2e-4 * mean(monthly turn sums); turn sums (masked):
    # Jan 0.1+0.1=0.2, Feb 0.2, Mar 0.3 -> mean 0.7/3
    turn_sums = np.array([0.2, 0.2, 0.3])
    assert math.isclose(lad["costs"]["2bp"]["cost_pct_mo"],
                        100 * 2e-4 * turn_sums.mean(), abs_tol=tol)
    # the old formula (turn*21) would give 0.042 -- 9x bigger; ladder != it
    formula_drag = 100 * 0.0002 * float(turn[mask].mean()) * 21.0
    assert abs(lad["costs"]["2bp"]["cost_pct_mo"] - formula_drag) > 0.02


def test_monthly_ladder_net_ir_and_ratio():
    gross, turn, months, mask = _monthly_fixture()
    lad = monthly_ladder(gross, turn, months, mask, costs_bp=(0.0,))
    sums = np.array([4.0, 10.0, 30.0])
    # net @0bp == gross, so net/gross ratio is exactly 1
    assert math.isclose(lad["costs"]["0bp"]["net_gross_ratio"], 1.0, abs_tol=1e-6)
    assert math.isclose(lad["costs"]["0bp"]["net_pct_mo"], 100 * sums.mean(),
                        abs_tol=0.0001)


def test_check_ladder_reference_gate():
    lad = {"gross_pct_mo": 0.5704, "sigma_pct_mo": 1.6529}
    ref = {"gross_pct_mo": 0.5704, "sigma_pct_mo": 1.6529}
    res = check_ladder_reference(lad, ref, 0.02)
    assert res["pass"] is True
    # a 3% deviation fails the <=2% gate
    lad_bad = {"gross_pct_mo": 0.5704 * 1.03, "sigma_pct_mo": 1.6529}
    res_bad = check_ladder_reference(lad_bad, ref, 0.02)
    assert res_bad["pass"] is False
    assert res_bad["checks"]["gross_pct_mo"]["ok"] is False


# ---------------------------------------------------------------------------
# corr machinery (daily rank-IC Pearson, rho-bar)
# ---------------------------------------------------------------------------
def test_component_corr_two_signals_rho_bar():
    rng = np.random.default_rng(5)
    days = pd.bdate_range("2022-01-03", periods=40)
    a = pd.Series(rng.normal(size=40), index=days)
    b = 2.0 * a + rng.normal(scale=1e-9, size=40)    # ~ +1
    c = -a + rng.normal(scale=1e-9, size=40)          # ~ -1
    res = component_corr({"a": a, "b": b, "c": c})
    assert res["names"] == ["a", "b", "c"]
    assert res["n_common_days"] == 40
    # off-diagonals: corr(a,b)=+1, corr(a,c)=-1, corr(b,c)=-1 -> mean -1/3
    assert math.isclose(res["rho_bar"], -1.0 / 3.0, abs_tol=0.01)
    assert len(res["matrix"]) == 3


def test_component_corr_single_component_placeholder():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2022-06-01", periods=25)
    a = pd.Series(rng.normal(size=25), index=days)
    res = component_corr({"a": a})
    assert res["matrix"] == [[1.0]]
    assert res["rho_bar"] is None            # undefined until F1 has >=2 comps


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
def test_ledger_config_from_yaml():
    cfg = LedgerConfig.from_yaml("configs/xsec_ledger.yaml")
    assert cfg.costs_bp == (7.0, 5.0, 3.0, 2.0, 1.0, 0.0)
    assert cfg.appendix_a_n == 14
    assert cfg.appendix_a_rho == 0.10
    assert len(cfg.appendix_a_net_ir) == 14
    assert cfg.ladder_tol_rel == 0.02
    assert cfg.target_ir_p == 0.822
    j = cfg.to_judge()
    assert j.hold == cfg.hold and j.min_names_per_day == 40


# ---------------------------------------------------------------------------
# integration on the frozen panel (skipped if not present)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(__import__("pathlib").Path(PANEL).exists() is False,
                    reason="frozen panel not present")
@pytest.mark.skipif(__import__("pathlib").Path(BASELINE).exists() is False,
                    reason="baseline report not present")
def test_ledger_reproduces_plan_and_verdict_pass():
    cfg = LedgerConfig.from_yaml("configs/xsec_ledger.yaml")
    baseline = json.loads(__import__("pathlib").Path(BASELINE)
                          .read_text(encoding="utf-8"))
    frames = load_ledger_frames(cfg)
    data = compute_ledger(cfg, frames, baseline=baseline)

    # verdict: direct-count reproduced AND S0 baseline ok (fail-closed)
    assert data["verdict"] == "PASS"
    rep = data["ladder_reproduced"]
    assert rep["pass"] is True
    for k, v in rep["checks"].items():
        assert v["ok"] is True, (k, v)

    lad = data["components"]["lowturn"]["cost_ladder"]
    assert math.isclose(lad["train"]["gross_pct_mo"], 0.5704,
                        rel_tol=0.02)     # PLAN §2.2 direct count
    assert math.isclose(lad["train"]["sigma_pct_mo"], 1.6529, rel_tol=0.02)
    assert math.isclose(lad["train"]["gross_IR_mo"], 0.3451, abs_tol=0.01)
    assert math.isclose(lad["val"]["gross_pct_mo"], 0.6688, rel_tol=0.02)
    assert math.isclose(lad["val"]["sigma_pct_mo"], 1.7370, rel_tol=0.02)
    assert math.isclose(lad["val"]["gross_IR_mo"], 0.3850, abs_tol=0.01)

    # cost-ladder @7bp net IR matches PLAN §2.2 (0.1104 / 0.1438)
    assert math.isclose(lad["train"]["costs"]["7bp"]["net_IR_mo"], 0.1104,
                        abs_tol=0.001)
    assert math.isclose(lad["val"]["costs"]["7bp"]["net_IR_mo"], 0.1438,
                        abs_tol=0.001)
    # @2bp -> 0.2781 / 0.3171
    assert math.isclose(lad["train"]["costs"]["2bp"]["net_IR_mo"], 0.2781,
                        abs_tol=0.001)

    # passport within S0 canonical tolerances
    st = data["components"]["lowturn"]["passport"]
    for seg, acc in ACCEPTANCE_LOWTURN.items():
        atol = 0.0005 if "rank_ic" in acc else 0.05
        for k, v in acc.items():
            assert math.isclose(st[seg][k], v, abs_tol=atol), (seg, k, st[seg][k], v)
        # ladder gross IR == passenger-independent number, both train and val
        assert set(st[seg]) <= {"name"} or "test" not in st[seg]

    # judge/passport never carries a test key
    assert set(st) == {"train", "val"}
    # audit bit: 412 test days read from disk but never used
    assert data["audit_bits"]["n_test_days_read_but_never_used"] == 412

    # club table: registered as component #1
    assert data["components"]["lowturn"]["id"] == 1


@pytest.mark.skipif(__import__("pathlib").Path(PANEL).exists() is False,
                    reason="frozen panel not present")
@pytest.mark.skipif(__import__("pathlib").Path(BASELINE).exists() is False,
                    reason="baseline report not present")
def test_ledger_byte_deterministic():
    """Pure compute_ledger is deterministic: two calls -> identical payload."""
    cfg = LedgerConfig.from_yaml("configs/xsec_ledger.yaml")
    baseline = json.loads(__import__("pathlib").Path(BASELINE)
                          .read_text(encoding="utf-8"))
    frames = load_ledger_frames(cfg)
    a = compute_ledger(cfg, frames, baseline=baseline)
    b = compute_ledger(cfg, frames, baseline=baseline)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


@pytest.mark.skipif(__import__("pathlib").Path(PANEL).exists() is False,
                    reason="frozen panel not present")
def test_ledger_fail_closed_without_baseline():
    """Missing canonical baseline -> verdict FAIL (never a silent PASS)."""
    cfg = LedgerConfig.from_yaml("configs/xsec_ledger.yaml")
    frames = load_ledger_frames(cfg)
    data = compute_ledger(cfg, frames, baseline=None)
    assert data["verdict"] == "FAIL"
    assert data["s0_baseline_ok"] is None
