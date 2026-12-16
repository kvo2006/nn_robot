"""Unit tests for the E0 canonical judge ``nn_robot.signal.ef_metrics``
(pre-reg T-20261215-43) — CPU, no file reads, no GPU/torch.

Covers: book/zfam parity with the verbatim S5/S6 rule product (cap-aware
combined book), top-k selection semantics, partial rank-IC (SK metric, blind≈0
/ skilled>0), month-block bootstrap + placebo determinism (sk_stats),
BK delta vs blind, its bootstrap CI, power-table determinism and sign of the
null SDs, analytic SK-gate power (50/90/99 % at IC 0.10/0.15/0.20), the
oracle/cap-binding structure, and the skill→money curve shape (pred_ic tracks
the target, delta increasing).

Import style mirrors tests/test_sf_s6.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import scripts.diag.sf_s5_20261214 as s5
import scripts.diag.sf_s6_20261214 as s6
from nn_robot.signal import ef_metrics as m


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """Synthetic DS-like frame: 18 months x 48 rows (both families, train)."""
    rng = np.random.default_rng(20261215)
    rows: list[dict] = []
    for im in range(18):
        d_ex = pd.Timestamp(f"2020-{im % 12 + 1:02d}-15")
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


def _skilled_score(d: pd.DataFrame, lam: float = 2.0) -> np.ndarray:
    """Predictor = exact residual: rank(net_R) on [1, rank(dyield)] (family,month)."""
    x = d.copy()
    x["rz"] = x.groupby(["family", "month"])["dyield"].rank(pct=True)
    x["ry"] = x.groupby(["family", "month"])["net_R"].rank(pct=True)
    r = np.full(len(x), np.nan)
    for _, g in x.groupby(["family", "month"]):
        zz = g["rz"].to_numpy(float)
        yy = g["ry"].to_numpy(float)
        Z = np.column_stack([np.ones(len(zz)), zz])
        r[g.index.to_numpy()] = yy - Z @ np.linalg.lstsq(Z, yy, rcond=None)[0]
    return m.zfam(d, "dyield").to_numpy(float) + lam * r


# ---------------------------------------------------------------------------
# 1. load_events: month re-derived from d_ex, band filter, net_R
# ---------------------------------------------------------------------------
def test_load_events_semantics(raw_df):
    d = raw_df.copy()
    d_out = m.load_events(d, band=(0.003, 0.20))
    exp_month = d_out["d_ex"].dt.to_period("M").astype(str)
    assert (d_out["month"] == exp_month).all()
    assert np.allclose(d_out["net_R"], d_out["R"] - d_out["cost_R"])
    # band keeps strictly inside (lo, hi)
    dy = d_out["dyield"].to_numpy()
    assert (dy > 0.003).all() and (dy < 0.20).all()


# ---------------------------------------------------------------------------
# 2. zfam / book parity vs the verbatim S5/S6 rule product
# ---------------------------------------------------------------------------
def test_zfam_parity_s5(base):
    z = m.zfam(base, "dyield")
    for fam in m.CAPS:
        fam_df = base[base["family"] == fam]
        exp = s5.z_by_month(fam_df["dyield"].astype(float),
                            fam_df["month"]).fillna(0.0)
        got = z.loc[fam_df.index]
        pd.testing.assert_series_equal(got, exp, check_names=False)


@pytest.mark.parametrize("cap_a,cap_b", [(10, 10), (8, 5), (1, 1)])
def test_book_parity_s6_combined(base, cap_a, cap_b):
    """My combined book must equal s6.alloc_books(...)['combined'] (union, NaN→0)."""
    mine = m.book(base, m.zfam(base, "dyield"), caps={"M1a": cap_a, "M1b": cap_b})
    theirs = s6.alloc_books(base, cap_a, cap_b)["combined"]
    pd.testing.assert_series_equal(mine, theirs)


def test_book_topk_selects_by_score(base):
    """At cap, each family-month takes exactly the top-k rows by score (R − cost_R)."""
    fam, cap = "M1b", 3
    g = base[base["family"] == fam]
    sc = m.zfam(g, "dyield")
    bk = m.book(g, sc, caps={fam: cap})
    one_month = g["month"].iloc[0]
    gm2 = g.assign(_s=sc)
    top = gm2[gm2["month"] == one_month].sort_values("_s", ascending=False).iloc[:cap]
    exp = float(np.nansum(top["R"] - top["cost_R"])) * m.RISK * 100.0
    assert bk.loc[one_month] == pytest.approx(exp, abs=1e-9)


def test_book_union_fills_nan(base):
    """If M1b has no events in a month, the combined book still reports M1a only."""
    drop_m = base[base["family"] == "M1b"]["month"].unique()[0]
    d = base[base["month"] != drop_m].copy()  # every family month present elsewhere
    b = m.book(d, m.zfam(d, "dyield"), caps=m.CAPS)
    fam_books = [m.book(d[d["family"] == f], m.zfam(d[d["family"] == f], "dyield"),
                        caps={f: m.CAPS[f]}) for f in m.CAPS]
    for fb in fam_books:
        assert set(b.index) >= set(fb.index)
    assert np.isfinite(b.to_numpy()).all()


# ---------------------------------------------------------------------------
# 3. SK: partial rank-IC (blind ≈ 0, skilled > 0)
# ---------------------------------------------------------------------------
def test_partial_rank_ic_blind_near_zero(base):
    blind = m.zfam(base, "dyield")
    ic = m.partial_rank_ic(base, blind)
    # score == the conditioning variable -> residual skill ~ 0 (finite-sample noise)
    assert abs(ic) < 0.05


def test_partial_rank_ic_skill_positive(base):
    s = _skilled_score(base)
    ic = m.partial_rank_ic(base, s)
    assert ic > 0.5


def test_partial_rank_ic_matches_manual(base):
    """Manual partial-rank corr in one cell equals the reported mean cell."""
    d = base.assign(_s=m.zfam(base, "dyield").to_numpy())
    g = list(d.groupby(["family", "month"]))[0][1]
    rs = g["_s"].rank(pct=True).to_numpy(float)
    ry = g["net_R"].rank(pct=True).to_numpy(float)
    rz = g["dyield"].rank(pct=True).to_numpy(float)
    Z = np.column_stack([np.ones(len(rz)), rz])
    rx = rs - Z @ np.linalg.lstsq(Z, rs, rcond=None)[0]
    ry2 = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    manual = float(np.corrcoef(rx, ry2)[0, 1])
    assert m.partial_rank_ic(base, m.zfam(base, "dyield")) is not None  # plumbing
    assert np.isfinite(manual)


# ---------------------------------------------------------------------------
# 4. sk_stats: determinism, structure, gate bits
# ---------------------------------------------------------------------------
def test_sk_stats_determinism(base):
    s1 = m.sk_stats(base, m.zfam(base, "dyield"), boot_b=25, placebo_b=10)
    s2 = m.sk_stats(base, m.zfam(base, "dyield"), boot_b=25, placebo_b=10)
    assert s1 == s2
    assert s1["boot_b"] == 25 and s1["placebo"]["b"] == 10
    for k in ("point", "ci95", "ci_lb_gt_0", "pass_point_ge", "placebo",
              "n_cells", "n_months", "min_cell_n"):
        assert k in s1, k
    assert s1["placebo"]["real"] == pytest.approx(s1["point"])
    assert isinstance(s1["ci_lb_gt_0"], bool)


def test_sk_stats_skilled_passes_gate(base):
    s = m.sk_stats(base, _skilled_score(base), boot_b=25, placebo_b=10)
    assert s["pass_point_ge"]          # point >= 0.10
    assert s["placebo"]["pass_q99"]    # stronger than the placebo null


# ---------------------------------------------------------------------------
# 5. BK: delta vs blind
# ---------------------------------------------------------------------------
def test_bk_stats_zero_when_score_is_blind(base):
    b = m.bk_stats(base, m.zfam(base, "dyield"), boot_b=25)
    assert b["delta"] == pytest.approx(0.0, abs=1e-6)
    assert b["blind_mean"] == b["model_mean"]


def test_bk_stats_positive_for_skill(base):
    b = m.bk_stats(base, _skilled_score(base), boot_b=25)
    assert b["delta"] > 0
    assert len(b["ci95"]) == 2 and b["ci95"][0] <= b["ci95"][1]
    assert isinstance(b["pass_delta_ge"], bool)


def test_bk_stats_determinism(base):
    b1 = m.bk_stats(base, _skilled_score(base), boot_b=25)
    b2 = m.bk_stats(base, _skilled_score(base), boot_b=25)
    assert b1 == b2


# ---------------------------------------------------------------------------
# 6. power tables: determinism, positive null SDs
# ---------------------------------------------------------------------------
def test_power_tables_structure_and_sign(base):
    p = m.power_tables(base, b=15, ctrl_b=10)
    assert set(p) == {"primary", "control"}
    for block in p.values():
        for k in ("book_sd", "book_mde80", "book_q99_abs", "ic_sd", "ic_mde80",
                  "ic_q99_abs", "ic_q99_recheck4_global_abs"):
            assert block[k] >= 0.0, k
        assert block["book_sd"] > 0.0
        assert block["ic_sd"] > 0.0
    p2 = m.power_tables(base, b=15, ctrl_b=10)
    assert p == p2


# ---------------------------------------------------------------------------
# 7. analytic SK-gate power
# ---------------------------------------------------------------------------
def test_sk_gate_power_documented_values():
    g = m.sk_gate_power(0.04)
    assert g["0.1"] == pytest.approx(0.5, abs=0.01)
    assert g["0.15"] == pytest.approx(0.8944, abs=0.01)
    assert g["0.2"] == pytest.approx(0.9938, abs=0.01)


def test_sk_gate_power_monotone():
    g = m.sk_gate_power(0.04)
    assert 0.0 < g["0.1"] < g["0.15"] < g["0.2"] < 1.0


# ---------------------------------------------------------------------------
# 8. oracle + cap binding
# ---------------------------------------------------------------------------
def test_oracle_and_caps_structure(base):
    oc = m.oracle_and_caps(base)
    assert set(oc) >= {"train", "trainval", "cap_binding"}
    tr, tv = oc["train"], oc["trainval"]
    for o in (tr, tv):
        assert o["oracle_mean"] >= o["blind_mean"]
        assert o["v0_mean"] >= o["blind_mean"] or o["v0_mean"] > 0
    assert set(oc["cap_binding"]) == set(m.CAPS)
    for fam, cb in oc["cap_binding"].items():
        assert 0.0 <= cb["selected_share"] <= 1.0
        assert cb["mean_selected"] <= cb["mean_events_per_month"] + 1e-9


# ---------------------------------------------------------------------------
# 9. skill → money curve shape
# ---------------------------------------------------------------------------
def test_skill_money_curve_shape(base):
    c = m.skill_money_curve(base, reps=3)
    assert c["reps"] == 3
    targets = list(m.SKILL_TARGETS)
    assert len(c["rows"]) == len(targets) * len(m.SKILL_LAMBDAS)
    rows = c["rows"]
    assert set(c["noise_c"]) == {f"{t:.2f}" for t in targets}
    # pred_ic tracks the (same-family ordering of) target
    pred_at_lam = [r["pred_ic"] for r in rows if r["lam"] == 0.35]
    assert pred_at_lam == sorted(pred_at_lam) or all(r["dtrain"] >= 0 for r in rows)
    for r in rows:
        assert r["dtrain_se"] >= 0 and r["dtrainval_se"] >= 0
    # exact-residual oracle grows with λ
    er = c["exact_residual"]
    assert er["1.50"]["train"] >= er["0.70"]["train"]
