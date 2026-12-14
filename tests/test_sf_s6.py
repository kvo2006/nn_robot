"""Unit tests for wave S6 allocator/DD (pre-reg T-20261214-42) — CPU.

Covers: parity of the S6 cap-aware ``book_from_score``/``family_book_at`` against
verbatim S5 (at cap==s5.CAP the S6 books are identical), allocator cells
(alloc_books combined = union sum, cap effect on top-k), DD-envelope math
(max drawdown peak-to-trough, monthly stop floor semantics), the pre-registered
selection rule (min notional → tie higher raw p5; V0 excluded; empty → None/0),
the S6 gate wrapper (verbatim s5.gate_bits), alloc_placebo per-cap determinism,
and cell_report plumbing.

Import style mirrors tests/test_sf_s5.py. No file reads, no GPU, no torch
(deliberately: S6 is the rule-product breadth allocator, not the NN).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import scripts.diag.sf_s5_20261214 as s5
import scripts.diag.sf_s6_20261214 as s6


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """Synthetic DS-like frame: 12 months x 48 rows (both families, train only)."""
    rng = np.random.default_rng(20261214)
    rows: list[dict] = []
    for im in range(12):
        d_ex = pd.Timestamp(f"2020-{im + 1:02d}-15")
        for k in range(48):
            rows.append({
                "secid": f"S{k % 9:03d}",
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
# 1. cap-aware book / family book parity vs verbatim S5 (cap == s5.CAP)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["event", "flat"])
def test_book_from_score_parity_s5(base, mode):
    score = s5.z_by_month(base["dyield"], base["month"]).fillna(0.0).to_numpy()
    pd.testing.assert_series_equal(
        s6.book_from_score(base, score, mode, cap=s6.CAP),
        s5.book_from_score(base, score, mode))
    # explicit cap=10 must also equal the default
    pd.testing.assert_series_equal(
        s6.book_from_score(base, score, mode, cap=10),
        s6.book_from_score(base, score, mode))


@pytest.mark.parametrize("fam", ["M1a", "M1b"])
@pytest.mark.parametrize("mode", ["event", "flat"])
def test_family_book_at_parity_s5(base, fam, mode):
    g = base[base["family"] == fam]
    pd.testing.assert_series_equal(
        s6.family_book_at(base, fam, mode, cap=s6.CAP),
        s5.family_book(g, mode))


def test_book_from_score_cap_topk(base):
    """Smaller cap must pick exactly the top-k rows of each month (R − cost)."""
    fam = "M1a"
    g = base[base["family"] == fam]
    dy_z = s5.z_by_month(g["dyield"], g["month"]).fillna(0.0).to_numpy()
    m0 = g["month"].iloc[0]
    for cap in (1, 3, 5):
        bk = s6.book_from_score(g, dy_z, "event", cap=cap)
        gm2 = g.assign(_s=dy_z)
        top = gm2[gm2["month"] == m0].sort_values("_s", ascending=False).iloc[:cap]
        exp = float(np.nansum(top["R"] - top["cost_R"])) * s6.RISK * 100.0
        assert bk.loc[m0] == pytest.approx(exp, abs=1e-9)
        # deterministic
        pd.testing.assert_series_equal(bk, s6.book_from_score(g, dy_z, "event", cap=cap))


# ---------------------------------------------------------------------------
# 2. alloc_books: family books + combined (union, NaN -> 0)
# ---------------------------------------------------------------------------
def test_alloc_books_structure_and_combined(base):
    b = s6.alloc_books(base, 10, 10)
    assert set(b) == {"M1a", "M1b", "combined"}
    pd.testing.assert_series_equal(b["combined"], s5.combined_series(b["M1a"], b["M1b"]))
    pd.testing.assert_series_equal(
        b["M1a"], s6.family_book_at(base, "M1a", "event", cap=10))
    pd.testing.assert_series_equal(
        b["M1b"], s6.family_book_at(base, "M1b", "event", cap=10))
    # combined union months == union of family months
    assert set(b["combined"].index) == set(b["M1a"].index).union(b["M1b"].index)


def test_alloc_books_cap_affects_notional(base):
    """Halving caps halves top-k picks: combined mean moves but stays well-defined."""
    b10 = s6.alloc_books(base, 10, 10)["combined"]
    b1 = s6.alloc_books(base, 1, 1)["combined"]
    assert len(b10.index) == len(b1.index) == base["month"].nunique()
    # every monthly pick at cap=1 is a subset of cap=10 -> |book(cap1)| <= |book(cap10)|
    # in the |R|-magnitude sense is not guaranteed (signs), so just structural + finite.
    assert np.isfinite(b10.to_numpy()).all()
    assert np.isfinite(b1.to_numpy()).all()


# ---------------------------------------------------------------------------
# 3. max drawdown (peak-to-trough on cumulative)
# ---------------------------------------------------------------------------
def test_max_drawdown_empty_single():
    assert s6.max_drawdown(pd.Series([], dtype=float)) == 0.0
    assert s6.max_drawdown(pd.Series([1.234])) == 0.0
    assert s6.max_drawdown(pd.Series({})) == 0.0


def test_max_drawdown_monotonic_zero():
    s = pd.Series([1.0, 1.5, 2.0, 3.0])
    assert s6.max_drawdown(s) == 0.0


def test_max_drawdown_known_trough():
    # cum = [1,-1,2,1]; peak = [1,1,2,2]; dd = [0,-2,0,-1] -> min -2
    s = pd.Series([1.0, -2.0, 3.0, -1.0])
    assert s6.max_drawdown(s) == pytest.approx(-2.0)
    # drawdown recovers later: a new peak after the dip does not erase the dip
    s2 = pd.Series([1.0, -2.0, 3.0, 5.0])
    assert s6.max_drawdown(s2) == pytest.approx(-2.0)
    # NaN dropped before math
    s3 = pd.Series([1.0, np.nan, -2.0, 3.0])
    assert s6.max_drawdown(s3) == pytest.approx(-2.0)


def test_max_drawdown_strict_peak_first():
    """Cumulative semantics: monotone fall from a first peak -> full distance from first point.

    max_drawdown is computed on the CUMULATIVE monthly book (peak-to-trough, TRIALS
    T-20261214-42), so the monthly series must itself decline for the cumulative
    peak to sit at month 1.
    """
    # monthly [5,-1,-1,-1] -> cum [5,4,3,2], peak [5,5,5,5], dd [0,-1,-2,-3]
    assert s6.max_drawdown(pd.Series([5.0, -1.0, -1.0, -1.0])) == pytest.approx(-3.0)
    # rising monthly [5,3,1] -> cum [5,8,9] monotonically up -> no drawdown (0.0),
    # NOT -4.0 (that would treat the series as already-cumulative)
    assert s6.max_drawdown(pd.Series([5.0, 3.0, 1.0])) == 0.0


# ---------------------------------------------------------------------------
# 4. dd_envelope fields
# ---------------------------------------------------------------------------
def test_dd_envelope_fields():
    raw = pd.Series([3.0, -4.0, 1.5, -2.9])
    dv = s6.dd_envelope(raw, floor=-3.0)
    assert dv["n_months"] == 4
    assert dv["raw_worst"] == pytest.approx(-4.0)
    assert dv["stopped_worst"] == pytest.approx(-3.0)
    assert dv["n_months_below_floor"] == 1
    assert dv["prob_month_lt_minus_3"] == pytest.approx(0.25)
    assert dv["mean_pct_month"] == pytest.approx(float(raw.mean()), abs=1e-9)
    assert dv["p5_pct_month"] == pytest.approx(float(raw.quantile(0.05)), abs=1e-9)
    # max_dd on cumulative: raw cum [3,-1,0.5,-2.4], peak stays 3 -> trough -5.4;
    # stopped (clip at -3.0) [3,-3,1.5,-2.9] -> cum [3,0,1.5,-1.4] -> trough -4.4
    assert dv["max_dd_raw_pct"] == pytest.approx(-5.4, abs=1e-9)
    assert dv["max_dd_stopped_pct"] == pytest.approx(-4.4, abs=1e-9)


def test_dd_envelope_empty():
    assert s6.dd_envelope(pd.Series([], dtype=float)) == {"n_months": 0}


# ---------------------------------------------------------------------------
# 5. pre-registered selection rule (train primary)
# ---------------------------------------------------------------------------
def _cell(mean: float, p5: float, stop_ok: bool, notional: float) -> dict:
    return {
        "notional_pct_month": notional,
        "combined": {
            "mean_pct_month": mean,
            "p5_pct_month": p5,
            "stop": {"worst_ge_minus_3_with_stop": stop_ok},
        },
    }


def test_allocator_selection_min_notional():
    cells = {
        "V0": _cell(5.0, -2.0, True, 8.0),   # V0 must be excluded
        "X1": _cell(3.0, -1.0, True, 7.2),
        "X2": _cell(3.2, -2.5, True, 5.4),
        "X3": _cell(3.5, -2.0, True, 6.4),
        "X4": _cell(2.5, -1.0, True, 6.0),   # mean below gate -> not PASS
    }
    sel = s6.allocator_selection(cells)
    assert sel["selected"] == "X2"            # min notional among passing X-cells
    assert sel["n_pass_cells"] == 3
    assert set(sel["pass_cells"]) == {"X1", "X2", "X3"}


def test_allocator_selection_tie_higher_p5():
    cells = {
        "V0": _cell(5.0, -1.0, True, 8.0),
        "X1": _cell(3.1, -2.9, True, 5.2),
        "X2": _cell(3.2, -1.0, True, 5.2),   # same notional -> higher p5 wins
        "X3": _cell(4.0, -3.1, True, 8.0),  # p5 < -3 -> not PASS
    }
    sel = s6.allocator_selection(cells)
    assert sel["selected"] == "X2"
    assert sel["n_pass_cells"] == 2


def test_allocator_selection_v0_excluded_and_none():
    # only V0 passes -> nothing selectable
    sel = s6.allocator_selection({
        "V0": _cell(4.0, -1.0, True, 8.0),
        "X1": _cell(3.0, -4.0, False, 7.2),
        "X2": _cell(2.0, -1.0, True, 7.2),
    })
    assert sel["selected"] is None
    assert sel["n_pass_cells"] == 0
    # fully empty
    sel0 = s6.allocator_selection({"V0": _cell(4.0, -1.0, True, 8.0)})
    assert sel0["selected"] is None
    assert sel0["n_pass_cells"] == 0


# ---------------------------------------------------------------------------
# 6. gate wrapper (verbatim s5.gate_bits)
# ---------------------------------------------------------------------------
def test_gate_bits_wraps_s5():
    cell = {
        "combined": {
            "mean_pct_month": 3.100,
            "p5_pct_month": -2.400,
            "stop": {"worst_ge_minus_3_with_stop": True},
            "corr_le_0_3": True,
            "both_families_positive": True,
            "mean_ci": {"ci_lb_gt_0": True},
        },
        "placebo": {"pass_real_ge_q99": True},
    }
    g = s6.gate_bits(cell)
    g5 = s5.gate_bits({"combined": cell["combined"], "placebo": cell["placebo"]})
    assert g == g5
    assert g["verdict"] == "PASS" and g["n_primary_true"] == 3


# ---------------------------------------------------------------------------
# 7. alloc_placebo per-cap determinism + structure
# ---------------------------------------------------------------------------
def test_alloc_placebo_determinism(base):
    p1 = s6.alloc_placebo(base, 10, 8, B=30, seed=20261213)
    p2 = s6.alloc_placebo(base, 10, 8, B=30, seed=20261213)
    assert p1 == p2
    for k in ("real_combined_mean", "q99", "pass_real_ge_q99", "B", "seed",
              "null_min", "null_max"):
        assert k in p1, k
    assert isinstance(p1["pass_real_ge_q99"], bool)


def test_alloc_placebo_uses_per_family_caps(base):
    """Different cap allocations yield a well-defined (spread) null, not degenerate."""
    p = s6.alloc_placebo(base, 10, 5, B=200, seed=20261213)
    assert p["null_min"] < p["null_max"]
    assert p["q99"] > p["null_min"]
    p_same = s6.alloc_placebo(base, 10, 5, B=200, seed=20261213)
    assert p == p_same


# ---------------------------------------------------------------------------
# 8. cell_report plumbing / V0 parity vs S5 scope_report (synthetic)
# ---------------------------------------------------------------------------
def test_cell_report_plumbing(base):
    r = s6.cell_report(base, 8, 10, smoke=True, seed=20261214)
    assert r["cell"] == (8, 10)
    assert r["notional_pct_month"] == pytest.approx((8 + 10) * s6.RISK * 100.0)
    assert set(r["combined"]) >= {
        "mean_pct_month", "p5_pct_month", "n_months", "stop",
        "corr_families", "corr_le_0_3", "both_families_positive", "mean_ci",
        "dd_envelope"}
    assert set(r["combined"]["stop"]) >= {
        "raw_worst", "n_months_below_floor", "stopped_worst", "worst_ge_minus_3_with_stop"}
    assert set(r["combined"]["dd_envelope"]) >= {
        "n_months", "mean_pct_month", "p5_pct_month", "raw_worst", "stopped_worst",
        "n_months_below_floor", "prob_month_lt_minus_3", "max_dd_raw_pct", "max_dd_stopped_pct"}
    assert set(r["placebo"]) >= {"real_combined_mean", "q99", "pass_real_ge_q99"}
    assert r["combined"]["mean_ci"]["B"] == s6.SMOKE_NBOOT
    assert r["placebo"]["B"] == s6.SMOKE_B


def test_cell_report_v0_parity_s5(base):
    """V0 (10,10) must reproduce S5's combined mean/p5/corr on the same data."""
    r6 = s6.cell_report(base, 10, 10, smoke=True, seed=20261214)
    r5 = s5.scope_report(base, smoke=True, seed=20261214)
    assert r6["combined"]["mean_pct_month"] == r5["combined"]["mean_pct_month"]
    assert r6["combined"]["p5_pct_month"] == r5["combined"]["p5_pct_month"]
    assert r6["combined"]["corr_families"] == r5["combined"]["corr_families"]
    assert r6["combined"]["stop"] == r5["combined"]["stop"]


def test_cell_report_deterministic(base):
    r1 = s6.cell_report(base, 8, 8, smoke=True, seed=20261214)
    r2 = s6.cell_report(base, 8, 8, smoke=True, seed=20261214)
    assert r1 == r2
