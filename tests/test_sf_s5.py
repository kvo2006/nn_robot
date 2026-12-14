"""Unit tests for wave S5 breadth-book acceptance (pre-reg T-20261214-41) — CPU.

Covers: verbatim parity of the pure functions against sf_s4 (book_from_score /
z_by_month / delta_bootstrap / permute_within_month / base_transform), S5 family
book (top-10 by within-family z(dyield), direction embedded in R), combined
(union, NaN->0), monthly stop semantics, corr between family books, month-block
mean CI, within-(family, month) breadth placebo determinism, and gate-bit logic.

Import style mirrors tests/test_sf_s4.py. No file reads, no GPU, no torch
(deliberately: S5 is the rule product, not the NN — it must stay torch-free).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import scripts.diag.sf_s4_20261214 as s4
import scripts.diag.sf_s5_20261214 as s5


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """Synthetic DS-like frame: 12 months x 48 rows (both families, train only)."""
    rng = np.random.default_rng(20261214)
    rows: list[dict] = []
    for im in range(12):
        d_ex = pd.Timestamp(f"2020-{im + 1:02d}-15")
        for k in range(48):
            rows.append({
                "secid": f"S{k % 7:03d}",
                "seg": "train",
                "family": "M1a" if k % 2 == 0 else "M1b",
                "d_ex": d_ex,
                "dyield": float(rng.uniform(0.003, 0.20)),
                "R": float(rng.normal(0.0, 1.0)) + float(rng.uniform(0, 1)),
                "cost_R": float(rng.uniform(0.002, 0.005)),
            })
    return pd.DataFrame(rows)


@pytest.fixture
def base(raw_df: pd.DataFrame) -> pd.DataFrame:
    return s5.base_transform(raw_df)


# ---------------------------------------------------------------------------
# 1. verbatim parity vs sf_s4 (pure functions must be byte-identical logic)
# ---------------------------------------------------------------------------
def test_base_transform_parity_s4(raw_df: pd.DataFrame):
    b5 = s5.base_transform(raw_df)
    b4 = s4.base_transform(raw_df)
    assert (b5["day"] == b4["day"]).all()
    assert (b5["month"] == b4["month"]).all()
    np.testing.assert_allclose(b5["net_R"], b4["net_R"])
    assert len(b5) == len(b4) == 576


def test_z_by_month_parity_s4(base):
    s5z = s5.z_by_month(base["dyield"], base["month"])
    s4z = s4.z_by_month(base["dyield"], base["month"])
    np.testing.assert_array_equal(s5z.to_numpy(), s4z.to_numpy())


def test_book_from_score_parity_s4(base):
    score = s5.z_by_month(base["dyield"], base["month"]).fillna(0.0).to_numpy()
    for mode in ("event", "flat"):
        b5 = s5.book_from_score(base, score, mode)
        b4 = s4.book_from_score(base, score, mode)
        pd.testing.assert_series_equal(b5, b4)


def test_delta_bootstrap_parity_s4():
    idx = [f"2020-{m:02d}" for m in range(1, 7)]
    a = pd.Series([1.0] * 6, index=idx)
    b = pd.Series([1.5, 1.4, 1.3, 1.2, 1.1, 1.0], index=idx)
    r5 = s5.delta_bootstrap(b, a, np.random.default_rng(7))
    r4 = s4.delta_bootstrap(b, a, np.random.default_rng(7))
    assert r5 == r4


def test_permute_within_month_parity_s4():
    rng5 = np.random.default_rng(20261213)
    rng4 = np.random.default_rng(20261213)
    pcol = np.linspace(0.5, 9.5, 48)
    months = np.repeat(np.arange(6)[::-1], 8)
    np.testing.assert_array_equal(
        s5.permute_within_month(pcol, months, rng5),
        s4.permute_within_month(pcol, months, rng4))


# ---------------------------------------------------------------------------
# 2. family book semantics
# ---------------------------------------------------------------------------
def test_family_book_picks_top_dyield_and_uses_event_costs(base):
    fam = "M1a"
    g = base[base["family"] == fam]
    bk = s5.family_book(g, "event")
    assert isinstance(bk, pd.Series) and len(bk) == g["month"].nunique()
    # rebuild manually: z per family-month, top-10 by z -> sum(R - cost_R)*RISK*100
    dy_z = s5.z_by_month(g["dyield"], g["month"]).fillna(0.0).to_numpy()
    manual = s5.book_from_score(g, dy_z, "event")
    pd.testing.assert_series_equal(bk, manual)
    # deterministic
    pd.testing.assert_series_equal(bk, s5.family_book(g, "event"))
    # high-dyield rows dominate the picks within a month (rule direction is in R)
    m = g["month"].iloc[0]
    g0 = g[g["month"] == m].sort_values("dyield", ascending=False)
    picked = g0.iloc[:min(s5.CAP, len(g0))]
    assert (bk.index[0] == m)
    # top score rows == top dyield rows (monotone z) -> book = sum of their R-cost
    exp = float((picked["R"] - picked["cost_R"]).sum()) * s5.RISK * 100.0
    assert bk.loc[m] == pytest.approx(exp, abs=1e-6)


def test_family_book_flat_mode(base):
    fam = "M1b"
    g = base[base["family"] == fam]
    bk = s5.family_book(g, "flat")
    manual = s5.book_from_score(
        g, s5.z_by_month(g["dyield"], g["month"]).fillna(0.0).to_numpy(), "flat")
    pd.testing.assert_series_equal(bk, manual)


# ---------------------------------------------------------------------------
# 3. combined = sum over family books (union, NaN -> 0)
# ---------------------------------------------------------------------------
def test_combined_series_union_nan0():
    a = pd.Series({"2020-01": 1.0, "2020-02": 2.0})
    b = pd.Series({"2020-02": 3.0, "2020-03": 4.0})
    c = s5.combined_series(a, b)
    assert list(c.index) == ["2020-01", "2020-02", "2020-03"]
    np.testing.assert_allclose(c.to_numpy(), [1.0, 5.0, 4.0])
    # missing family month contributes 0 (breadth is additive)
    assert c.loc["2020-01"] == pytest.approx(1.0)
    assert c.loc["2020-03"] == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# 4. monthly stop semantics
# ---------------------------------------------------------------------------
def test_apply_monthly_stop():
    s = pd.Series([3.0, -4.0, 1.5, -2.9])
    st = s5.apply_monthly_stop(s, floor=-3.0)
    assert st["raw_worst"] == pytest.approx(-4.0)
    assert st["n_months_below_floor"] == 1
    assert st["stopped_worst"] == pytest.approx(-3.0)
    assert st["worst_ge_minus_3_with_stop"] is True
    # no month below floor -> bit True, n_capped 0, stopped == raw
    st2 = s5.apply_monthly_stop(pd.Series([2.0, -2.9, 1.0]), floor=-3.0)
    assert st2["n_months_below_floor"] == 0
    assert st2["worst_ge_minus_3_with_stop"] is True
    assert st2["stopped_worst"] == pytest.approx(-2.9)


# ---------------------------------------------------------------------------
# 5. corr between family books
# ---------------------------------------------------------------------------
def test_corr_books():
    idx = [f"2020-{m:02d}" for m in range(1, 8)]
    up = pd.Series(np.arange(1.0, 8.0), index=idx)
    down = pd.Series(np.arange(7.0, 0.0, -1.0), index=idx)
    assert s5.corr_books(up, down) == pytest.approx(-1.0, abs=1e-9)
    assert s5.corr_books(up, up) == pytest.approx(1.0, abs=1e-9)
    # disjoint months -> filled 0, both have variance -> finite, |corr| <= 1
    d = pd.Series({"2021-01": 1.0, "2021-02": 2.0, "2021-03": 3.0})
    c = s5.corr_books(up, d)
    assert np.isfinite(c)


# ---------------------------------------------------------------------------
# 6. month-block mean CI
# ---------------------------------------------------------------------------
def test_mean_ci_lb_deterministic_and_sign():
    idx = [f"2020-{m:02d}" for m in range(1, 13)]
    pos = pd.Series(np.full(12, 1.0), index=idx)
    c1 = s5.mean_ci_lb(pos, B=200, seed=20261214)
    c2 = s5.mean_ci_lb(pos, B=200, seed=20261214)
    assert c1 == c2
    assert c1["ci_lb_gt_0"] is True          # all-positive months -> LB > 0
    assert c1["boot_ci95"][0] > 0
    # consistency: lb == (lb > 0)
    assert c1["ci_lb_gt_0"] == (c1["boot_ci95"][0] > 0)


# ---------------------------------------------------------------------------
# 7. breadth placebo: perm dyield within (family, month)
# ---------------------------------------------------------------------------
def test_breadth_placebo_determinism(base):
    p1 = s5.breadth_placebo(base, B=30, seed=20261213)
    p2 = s5.breadth_placebo(base, B=30, seed=20261213)
    assert p1 == p2
    for k in ("real_combined_mean", "q99", "pass_real_ge_q99", "B", "seed",
              "null_min", "null_max"):
        assert k in p1, k
    assert isinstance(p1["pass_real_ge_q99"], bool)


def test_breadth_placebo_respects_family_boundaries(base):
    """Permutation must stay inside (family, month): swapping dyield across
    families/months would leak the cross-sectional rule — guard by construction
    (separate per-family loop). Check null has spread (not degenerate)."""
    p = s5.breadth_placebo(base, B=200, seed=20261213)
    assert p["null_min"] < p["null_max"]
    assert p["q99"] > p["null_min"]


# ---------------------------------------------------------------------------
# 8. gate bits / verdict
# ---------------------------------------------------------------------------
def _res_from_combined(co: dict, placebo_ok: bool = True) -> dict:
    return {
        "combined": co,
        "placebo": {"pass_real_ge_q99": placebo_ok},
    }


def test_gate_bits_pass():
    co = {
        "mean_pct_month": 3.100,
        "p5_pct_month": -2.400,
        "stop": {"worst_ge_minus_3_with_stop": True},
        "corr_le_0_3": True,
        "both_families_positive": True,
        "mean_ci": {"ci_lb_gt_0": True},
    }
    g = s5.gate_bits(_res_from_combined(co))
    assert g["mean_ge_2_914"] is True
    assert g["p5_ge_minus_3"] is True
    assert g["worst_ge_minus_3_with_stop"] is True
    assert g["n_primary_true"] == 3
    assert g["verdict"] == "PASS"


def test_gate_bits_reduce_when_mean_below():
    co = {
        "mean_pct_month": 1.900,
        "p5_pct_month": -2.400,
        "stop": {"worst_ge_minus_3_with_stop": True},
        "corr_le_0_3": True,
        "both_families_positive": True,
        "mean_ci": {"ci_lb_gt_0": True},
    }
    g = s5.gate_bits(_res_from_combined(co))
    assert g["mean_ge_2_914"] is False
    assert g["n_primary_true"] == 2
    assert g["verdict"] == "REDUCE"


def test_scope_report_plumbing(base):
    r = s5.scope_report(base, smoke=True, seed=20261214)
    for fam in ("M1a", "M1b"):
        assert fam in r["families"]
        for k in ("n_events", "n_months", "mean_pct_month", "p5_pct_month", "raw_worst"):
            assert k in r["families"][fam], (fam, k)
    assert set(r["combined"]) >= {
        "mean_pct_month", "p5_pct_month", "n_months", "stop",
        "corr_families", "corr_le_0_3", "both_families_positive", "mean_ci"}
    assert set(r["combined"]["stop"]) >= {
        "raw_worst", "n_months_below_floor", "stopped_worst", "worst_ge_minus_3_with_stop"}
    assert set(r["placebo"]) >= {
        "real_combined_mean", "q99", "pass_real_ge_q99", "B", "seed"}
    assert r["n_events"] == len(base)
    assert r["combined"]["mean_ci"]["B"] == s5.SMOKE_NBOOT
    assert r["placebo"]["B"] == s5.SMOKE_B
