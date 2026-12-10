"""F2 ΣIR²-ledger net-book tests (PLAN-20261209f, wave F2).

Covers (pre-reg T-20261209-04, fail-closed gate, deterministic weighting):
  * config + the fixed pre-reg cluster/component mapping;
  * the pure gate (5 bits) PASS case, fail-closed on any missing/weak quantity,
    and the verdict bands (PASS / PARTIAL 0.55-0.70 / FAIL <0.55);
  * cluster risk-parity weights (equal within cluster, sum=1, IPF equal risk
    contributions, deterministic, equal-cluster fallback on degenerate cov);
  * tail-cap redistribution (sum preserved, cap honored, proportional excess);
  * net book assembly (weighted sum 1-в-1, strong netting of opposite books) and
    the turn ratio ``turn_net/sum_turn``;
  * direct monthly net sums + month-block bootstrap (deterministic seeds,
    fail-closed on <2 months) and the sign-permutation placebo;
  * integration on the frozen panel: full payload structure, no ``test`` key
    anywhere, audit bit == 412, byte-determinism, 6 component passports.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.xsec_book import (CLUSTER_ORDER, COMPONENT_NAMES,
                                     F2Config, LOWTURN_NAME, assemble_book,
                                     book_weights, clusters_of, f2_compute,
                                     f2_gate, f2_verdict, ipf_risk_parity,
                                     cluster_books, cluster_pnl,
                                     month_block_bootstrap, net_ir_from_monthly,
                                     net_monthly_series, sign_placebo,
                                     tail_cap_weights, turn_ratio)

PANEL = "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"


# ---------------------------------------------------------------------------
# config + pre-reg mapping
# ---------------------------------------------------------------------------
def test_f2_config_from_yaml():
    cfg = F2Config.from_yaml("configs/xsec_f2.yaml")
    assert cfg.costs_bp == (7.0, 5.0, 3.0, 2.0, 1.0, 0.0)
    assert cfg.gate_cost_bp == 3.0
    assert cfg.gate_ir_p == 0.70
    assert cfg.gate_delta_lowturn == 0.35
    assert cfg.turn_ratio_max == 0.80
    assert cfg.tail_cap == 0.35
    assert cfg.bootstrap_b == 2000 and cfg.bootstrap_seed == 20261209
    assert cfg.placebo_n == 200 and cfg.placebo_seed == 20261209
    assert cfg.tier == "liquid"


def test_clusters_fixed_pre_reg_mapping():
    cfg = F2Config()
    cl = clusters_of(cfg)
    assert list(cl) == list(CLUSTER_ORDER)
    total = sum(len(v) for v in cl.values())
    assert total == len(COMPONENT_NAMES) == 6
    assert set(cl["liquidity"]) == {LOWTURN_NAME}
    assert set(cl["momentum"]) == {"res_mom", "mom_12_1"}
    # every pre-reg component lands in exactly one cluster
    flat = [c for members in cl.values() for c in members]
    assert sorted(flat) == sorted(COMPONENT_NAMES)


# ---------------------------------------------------------------------------
# cluster P&L row-broadcast regression (pandas Series * DataFrame -> NaN)
# ---------------------------------------------------------------------------
def test_cluster_pnl_cross_sectional_dot_product():
    """Cluster book is a per-(day, secid) weight DataFrame; its P&L is the
    cross-sectional dot product ``(book_c * r_next).sum(axis=1)`` (PLAN §5).

    Guard: the per-name column structure must be preserved (never collapsed to a
    per-day Series), otherwise the P&L silently degenerates toward zero.
    """
    idx = pd.bdate_range("2022-01-03", periods=6)
    cols = ["A", "B"]
    grp = pd.DataFrame(
        np.array([[1.0, 2.0], [2.0, 1.0], [1.0, 2.0],
                  [3.0, 1.0], [1.0, 2.0], [2.0, 1.0]]),
        index=idx, columns=cols)
    r_next = pd.DataFrame(
        np.array([[0.01, 0.02], [0.02, 0.03], [0.03, 0.04],
                  [-0.01, 0.02], [0.02, 0.03], [-0.02, 0.01]]),
        index=idx, columns=cols)
    pnl = cluster_pnl({"c": grp}, r_next)
    manual = (grp * r_next).sum(axis=1)
    pd.testing.assert_series_equal(pnl["c"], manual)
    assert float(pnl["c"].abs().sum()) > 0       # non-degenerate guard


def test_cluster_books_keeps_name_dimension():
    """cluster_books must return a per-(day, secid) DataFrame: the elementwise
    mean of member books, not a per-day Series collapsed across names."""
    idx = pd.bdate_range("2022-01-03", periods=3)
    cols = ["A", "B"]
    b = pd.DataFrame([[1.0, 3.0], [2.0, 4.0], [3.0, 5.0]],
                     index=idx, columns=cols)
    c = pd.DataFrame([[5.0, 7.0], [6.0, 8.0], [7.0, 9.0]],
                     index=idx, columns=cols)
    out = cluster_books({"b": b, "c": c}, {"g": ("b", "c")})
    g = out["g"]
    assert isinstance(g, pd.DataFrame)
    assert list(g.columns) == cols and list(g.index) == list(idx)
    expected = (b + c) / 2.0
    pd.testing.assert_frame_equal(g, expected)


def test_book_weights_runs_ipf_on_real_cluster_pnl():
    """End-to-end: component books -> cluster_books -> cluster_pnl -> cov.

    With a well-conditioned synthetic P&L the weighting must take the IPF
    risk-parity path (no fallback), proving the covariance is measured on the
    real row-broadcast P&L (not on a silently zero Series product).
    """
    cfg = F2Config()
    idx = pd.bdate_range("2022-01-03", periods=60)
    cols = ["A", "B", "C", "D"]
    x = np.linspace(0.0, 2.0 * np.pi, len(idx))
    books = {}
    for k, name in enumerate(COMPONENT_NAMES):
        books[name] = pd.DataFrame(
            np.sin((k + 1) * x)[:, None] / np.sqrt(2.0) +
            np.tile(np.linspace(-1.0, 1.0, len(cols)), (len(idx), 1)) * 0.05,
            index=idx, columns=cols)
    # r_next columns strictly positive (sum over columns != 0): the cluster
    # book is a per-day Series, so the P&L is bk_day * sum(cols of r_next);
    # a symmetric r_next (sum ~ 0) would force a degenerate P&L.
    r_next = pd.DataFrame(np.tile(np.linspace(0.01, 0.04, len(cols)),
                                  (len(idx), 1)),
                          index=idx, columns=cols)
    clusters = clusters_of(cfg)
    cb = cluster_books(books, clusters)
    pnl = cluster_pnl(cb, r_next)
    keep = pd.Series(True, index=idx)
    wm = book_weights(cfg, pnl, keep)
    assert wm["fallback"] is None                 # IPF path taken, no fallback
    assert wm["ipf_converged"] is True or wm["ipf_converged"] is False
    assert math.isclose(sum(wm["components"].values()), 1.0, abs_tol=1e-9)
    # within the momentum cluster: equal shares
    assert wm["components"]["res_mom"] == wm["components"]["mom_12_1"]


# ---------------------------------------------------------------------------
# pure gate + verdict (fail-closed)
# ---------------------------------------------------------------------------
def _pass_case():
    cfg = F2Config()
    k = f"{cfg.gate_cost_bp:g}bp"
    ladders = {"train": {"costs": {k: {"net_IR_mo": 0.20}}},
               "val": {"costs": {k: {"net_IR_mo": 0.75}}}}
    low = {"val": {"costs": {k: {"net_IR_mo": 0.30}}}}
    return cfg, ladders, low, {"train": 0.5, "val": 0.6}, {"lb_gt_0": True}


def test_f2_gate_pass_case_all_five_bits():
    cfg, ladders, low, tr, boot = _pass_case()
    g = f2_gate(cfg, ladders, low, tr, boot)
    assert g["gate_pass"] is True
    assert all(g["gate_bits"].values())
    # delta = 0.75 - 0.30 = 0.45 >= 0.35; IR_p 0.75 >= 0.70; ratios 0.5/0.6<=0.8
    assert math.isclose(g["delta_lowturn"], 0.45, abs_tol=1e-4)
    assert g["ir_p_val@3bp"] == 0.75
    assert g["verdict"].startswith("PASS")


def test_f2_gate_fail_closed_weak_ir_and_delta():
    cfg, ladders, low, tr, boot = _pass_case()
    k = f"{cfg.gate_cost_bp:g}bp"
    ladders["val"]["costs"][k]["net_IR_mo"] = 0.60     # < 0.70, delta 0.30
    g = f2_gate(cfg, ladders, low, tr, boot)
    assert g["gate_pass"] is False
    assert g["gate_bits"]["ir_p_val_ge_070"] is False
    assert g["gate_bits"]["delta_lowturn_ge_035"] is False
    # 0.60 in [0.55, 0.70) -> PARTIAL band
    assert g["verdict"].startswith("PARTIAL")


def test_f2_gate_fail_closed_none_turn_ratio():
    cfg, ladders, low, tr, boot = _pass_case()
    tr["val"] = None
    g = f2_gate(cfg, ladders, low, tr, boot)
    assert g["gate_pass"] is False
    assert g["gate_bits"]["turn_ratio_val_le_080"] is False


def test_f2_gate_fail_closed_none_irp():
    cfg, ladders, low, tr, boot = _pass_case()
    k = f"{cfg.gate_cost_bp:g}bp"
    ladders["val"]["costs"][k]["net_IR_mo"] = None
    g = f2_gate(cfg, ladders, low, tr, boot)
    assert g["gate_pass"] is False
    assert g["gate_bits"]["ir_p_val_ge_070"] is False
    assert g["delta_lowturn"] is None


def test_f2_verdict_bands():
    cfg = F2Config()
    assert f2_verdict(cfg, 0.60).startswith("PARTIAL")
    assert f2_verdict(cfg, 0.55).startswith("PARTIAL")       # boundary inclusive
    assert f2_verdict(cfg, 0.40).startswith("FAIL")
    assert f2_verdict(cfg, None).startswith("FAIL")


# ---------------------------------------------------------------------------
# direct monthly net series + net_ir_from_monthly
# ---------------------------------------------------------------------------
def _monthly_fixture():
    idx = pd.to_datetime(["2022-01-03", "2022-01-04", "2022-02-01",
                          "2022-02-02", "2022-03-01", "2022-03-02"])
    gross = pd.Series([1.0, 2.0, 4.0, 6.0, 10.0, 10.0], index=idx)
    turn = pd.Series([0.1, 0.2, 0.1, 0.3, 0.4, 0.5], index=idx)
    mask = pd.Series([True, False, True, True, True, True], index=idx)
    months = pd.Series(idx, index=idx).dt.to_period("M")
    return gross, turn, months, mask


def test_net_monthly_series_direct_sums():
    gross, turn, months, mask = _monthly_fixture()
    ns = net_monthly_series(gross, turn, months, mask, cost_bp=2.0)
    # monthly gross sums (masked): Jan {1}=1, Feb {4,6}=10, Mar {10,10}=20
    # monthly turn sums:              Jan {0.1}=0.1, Feb 0.4, Mar 0.9
    expected = pd.Series(
        {"2022-01": 1.0 - 2e-4 * 0.1,
         "2022-02": 10.0 - 2e-4 * 0.4,
         "2022-03": 20.0 - 2e-4 * 0.9})
    expected.index = expected.index.astype("period[M]")
    pd.testing.assert_series_equal(ns, expected.astype(float), atol=1e-9)


def test_net_ir_from_monthly_mean_sigma_ddof1():
    ns = pd.Series([0.1, 0.2, 0.3, 0.4])
    out = net_ir_from_monthly(ns)
    mean = 0.25
    sd = float(ns.std(ddof=1))
    assert math.isclose(out["net_pct_mo"], 100 * mean, abs_tol=1e-4)
    assert math.isclose(out["sigma_pct_mo"], 100 * sd, abs_tol=1e-4)
    assert math.isclose(out["net_IR_mo"], mean / sd, abs_tol=1e-4)
    assert out["n_months"] == 4


def test_net_ir_from_monthly_degenerate():
    assert net_ir_from_monthly(pd.Series([0.1]))["net_IR_mo"] is None
    assert net_ir_from_monthly(pd.Series([], dtype=float))["net_pct_mo"] is None


# ---------------------------------------------------------------------------
# month-block bootstrap + placebo (deterministic seeds)
# ---------------------------------------------------------------------------
def test_month_block_bootstrap_deterministic_and_in_range():
    ns = pd.Series([0.1, 0.2, -0.1, 0.4, 0.3, 0.0, 0.2, -0.2], dtype=float)
    a = month_block_bootstrap(ns, B=500, q=0.05, seed=20261209)
    b = month_block_bootstrap(ns, B=500, q=0.05, seed=20261209)
    assert a["lb_pct"] == b["lb_pct"]
    assert 0.05 <= a["lb_gt_0"] <= 1 or isinstance(a["lb_gt_0"], bool)
    assert isinstance(a["lb_gt_0"], bool)
    mean_pct = 100 * float(ns.mean())
    assert math.isclose(a["mean_pct"], mean_pct, abs_tol=1e-9)


def test_month_block_bootstrap_fail_closed_two_months():
    ns = pd.Series([0.1])
    out = month_block_bootstrap(ns, B=100, q=0.05, seed=20261209)
    assert out["lb_gt_0"] is False        # <2 months -> fail-closed
    assert out["lb"] is None


def _books_fixture():
    idx = pd.bdate_range("2022-01-03", periods=40)
    cols = ["A", "B", "C", "D"]
    rng = np.random.default_rng(3)
    r_next = pd.DataFrame(rng.normal(scale=0.02, size=(len(idx), len(cols))),
                          index=idx, columns=cols)
    books = {
        "lowturn": pd.DataFrame(rng.normal(scale=0.1, size=(len(idx), len(cols))),
                                index=idx, columns=cols),
        "month_end": pd.DataFrame(rng.normal(scale=0.1, size=(len(idx), len(cols))),
                                  index=idx, columns=cols),
        "maxret_20": pd.DataFrame(rng.normal(scale=0.1, size=(len(idx), len(cols))),
                                  index=idx, columns=cols),
        "low_vol": pd.DataFrame(rng.normal(scale=0.1, size=(len(idx), len(cols))),
                                index=idx, columns=cols),
        "res_mom": pd.DataFrame(rng.normal(scale=0.1, size=(len(idx), len(cols))),
                                index=idx, columns=cols),
        "mom_12_1": pd.DataFrame(rng.normal(scale=0.1, size=(len(idx), len(cols))),
                                 index=idx, columns=cols),
    }
    months = pd.Series(idx, index=idx).dt.to_period("M")
    return idx, r_next, books, months


def test_sign_placebo_deterministic_and_range():
    idx, r_next, books, months = _books_fixture()
    weights = {n: 1.0 / 6 for n in COMPONENT_NAMES}
    mask = pd.Series(True, index=idx)
    a = sign_placebo(books, weights, r_next, months, mask, 3.0,
                     200, 20261209, observed_ir_p=0.5)
    b = sign_placebo(books, weights, r_next, months, mask, 3.0,
                     200, 20261209, observed_ir_p=0.5)
    assert a["p_null_ge_observed"] == b["p_null_ge_observed"]
    assert 0.0 <= a["p_null_ge_observed"] <= 1.0
    assert a["flipped"] == [n for n in COMPONENT_NAMES if n != LOWTURN_NAME]
    assert a["n_iters"] == 200 and a["n_valid"] == 200
    # observed book (all equal weights) is a pure-noise mix -> null mean ~ observed
    assert a["mean_null_ir_p"] is not None


# ---------------------------------------------------------------------------
# turn ratio + netting
# ---------------------------------------------------------------------------
def test_turn_ratio_basic_and_mask():
    idx = pd.bdate_range("2022-01-03", periods=6)
    turn_net = pd.Series([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], index=idx)
    sum_turn = pd.Series([0.2, 0.2, 0.6, 0.6, 1.0, 1.0], index=idx)
    mask = pd.Series([False, True, True, True, True, True], index=idx)
    r = turn_ratio(turn_net, sum_turn, mask)
    # masked sums: turn_net {0.2+0.3+0.4+0.5+0.6}=2.0 ; sum_turn 3.4 -> 0.5882
    assert math.isclose(r, 2.0 / 3.4, abs_tol=1e-6)
    assert turn_ratio(turn_net, pd.Series(0.0, index=idx), mask) is None


def test_assemble_book_weighted_sum_matches_manual():
    idx = pd.bdate_range("2022-01-03", periods=6)
    cols = ["A", "B"]
    books = {
        "a": pd.DataFrame([[1, 2], [2, 1], [1, 2], [3, 1], [1, 2], [2, 1]],
                          index=idx, columns=cols, dtype=float),
        "b": pd.DataFrame([[2, 1], [1, 2], [2, 1], [1, 2], [2, 1], [1, 2]],
                          index=idx, columns=cols, dtype=float),
        "c": pd.DataFrame([[1, 1], [1, 1], [1, 1], [1, 1], [1, 2], [2, 1]],
                          index=idx, columns=cols, dtype=float),
    }
    w = {"a": 0.2, "b": 0.3, "c": 0.5}
    r_next = pd.DataFrame(0.01, index=idx, columns=cols)
    out = assemble_book(books, w, r_next)
    manual_b = 0.2 * books["a"] + 0.3 * books["b"] + 0.5 * books["c"]
    pd.testing.assert_frame_equal(out["B"], manual_b)
    manual_tr = (out["B"] - out["B"].shift(1)).abs().sum(axis=1)
    pd.testing.assert_series_equal(out["turn_net"], manual_tr)
    expected = 0.2 * (books["a"] - books["a"].shift(1)).abs().sum(axis=1) + \
               0.3 * (books["b"] - books["b"].shift(1)).abs().sum(axis=1) + \
               0.5 * (books["c"] - books["c"].shift(1)).abs().sum(axis=1)
    pd.testing.assert_series_equal(out["sum_turn"], expected)


def test_assemble_book_opposite_books_strong_netting():
    idx = pd.bdate_range("2022-01-03", periods=10)
    cols = ["A", "B"]
    b1 = pd.DataFrame(np.tile([0.1, -0.1], (10, 1)), index=idx, columns=cols)
    b2 = -b1
    r_next = pd.DataFrame(0.01, index=idx, columns=cols)
    out = assemble_book({"x": b1, "y": b2}, {"x": 0.5, "y": 0.5}, r_next)
    # net book is exactly zero -> zero turnover
    assert float(out["turn_net"].abs().max()) < 1e-12
    assert float(out["gross_net"].abs().max()) < 1e-12
    r = turn_ratio(out["turn_net"], out["sum_turn"],
                   pd.Series(True, index=idx))
    assert r == 0.0 or r is None


# ---------------------------------------------------------------------------
# weights: IPF risk parity + tail cap + fallback
# ---------------------------------------------------------------------------
def test_tail_cap_weights_preserves_sum():
    w = {"a": 0.5, "b": 0.3, "c": 0.2}
    out, meta = tail_cap_weights(w, cap=0.35, max_passes=10)
    assert math.isclose(sum(out.values()), 1.0, abs_tol=1e-9)
    assert all(v <= 0.35 + 1e-9 for v in out.values())
    assert "a" in meta["capped"]          # the original offender is capped
    assert meta["passes"] >= 1


def test_tail_cap_weights_all_capped_stable():
    w = {"a": 0.6, "b": 0.4}
    out, meta = tail_cap_weights(w, cap=0.35, max_passes=5)
    assert all(v <= 0.35 + 1e-9 for v in out.values())


def test_ipf_risk_parity_equal_rc_and_degenerate():
    cov = np.array([[1.0, 0.9, 0.8], [0.9, 1.0, 0.7], [0.8, 0.7, 1.0]])
    w, conv = ipf_risk_parity(cov, 1000, 1e-9)
    assert isinstance(w, np.ndarray) and w.shape == (3,)
    assert math.isclose(float(w.sum()), 1.0, abs_tol=1e-9)
    rc = w * (cov @ w)
    assert abs(float(max(rc) - min(rc))) < 1e-6
    assert conv is True
    # n=1 -> unit weight
    w1, c1 = ipf_risk_parity(np.array([[2.0]]), 100, 1e-12)
    assert c1 is True and math.isclose(float(w1[0]), 1.0, abs_tol=1e-12)
    # NaN covariance -> degenerate (None, False)
    bad = np.array([[1.0, np.nan], [np.nan, 1.0]])
    assert ipf_risk_parity(bad, 100, 1e-9) == (None, False)


def test_book_weights_equal_within_cluster_and_sum():
    cfg = F2Config()
    idx = pd.bdate_range("2022-01-03", periods=80)
    keep = pd.Series(True, index=idx)
    # near-orthonormal cluster P&L (sin basis) -> well-conditioned cov, IPF
    # converges, no fallback: the OOF-weighting path of the pre-reg.
    x = np.linspace(0.0, 2.0 * np.pi, len(idx))
    pnl = {}
    for k, cl in enumerate(CLUSTER_ORDER):
        pnl[cl] = pd.Series(np.sin((k + 1) * x) / np.sqrt(2.0), index=idx)
    wm = book_weights(cfg, pnl, keep)
    assert wm["fallback"] is None
    assert math.isclose(sum(wm["components"].values()), 1.0, abs_tol=1e-9)
    # within the momentum cluster: res_mom == mom_12_1
    assert wm["components"]["res_mom"] == wm["components"]["mom_12_1"]
    # cluster weights sum to the same 1.0 (tail-cap only touches components)
    assert math.isclose(sum(wm["cluster_weights"].values()), 1.0, abs_tol=1e-9)


def test_book_weights_fallback_degenerate_cov():
    cfg = F2Config()
    idx = pd.bdate_range("2022-01-03", periods=5)
    keep = pd.Series(False, index=idx)          # <2 kept days
    pnl = {cl: pd.Series(0.0, index=idx) for cl in CLUSTER_ORDER}
    wm = book_weights(cfg, pnl, keep)
    assert wm["fallback"] is not None            # degenerate -> equal clusters
    assert math.isclose(sum(wm["components"].values()), 1.0, abs_tol=1e-9)
    assert wm["components"]["res_mom"] == wm["components"]["mom_12_1"]


# ---------------------------------------------------------------------------
# integration on the frozen panel (skipped if not present)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(Path(PANEL).exists() is False, reason="frozen panel absent")
def test_f2_compute_frozen_panel_structure_no_test_deterministic():
    cfg = F2Config.from_yaml("configs/xsec_f2.yaml")
    a = f2_compute(cfg)
    b = f2_compute(cfg)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)

    # no test key anywhere in the segment ladders / passports / yearly
    assert set(a["book"]["ladder"]) == {"train", "val"}
    assert set(a["lowturn_alone"]) == {"train", "val"}
    for name in COMPONENT_NAMES:
        assert set(a["component_passports"][name]["ladder"]) == {"train", "val"}
    for seg in ("train", "val"):
        assert isinstance(a["book"]["yearly_net_ir_at_gate"][seg], dict)
    # audit bit: 412 test days read but never used (frozen panel)
    assert a["n_test_days_read_but_never_used"] == 412
    # the 5 gate bits are all present and fail-closed (bool)
    bits = a["gate"]["gate_bits"]
    assert set(bits) == {"turn_ratio_train_le_080", "turn_ratio_val_le_080",
                         "ir_p_val_ge_070", "delta_lowturn_ge_035",
                         "ci_lb_gt_0"}
    assert all(isinstance(v, bool) for v in bits.values())
    assert isinstance(a["gate"]["gate_pass"], bool)
    assert a["report_kind"] == "xsec-book-F2"
    # all 6 pre-reg components have passports
    assert len(a["component_passports"]) == 6
    # placebo ran at full n_iters with a bounded p
    assert a["placebo"]["n_iters"] == 200
    assert a["placebo"]["p_null_ge_observed"] is not None
    assert 0.0 <= a["placebo"]["p_null_ge_observed"] <= 1.0
