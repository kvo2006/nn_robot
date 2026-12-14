"""Unit tests for wave S4 SF-Net (pre-reg T-20261214-40) — CPU, in-memory.

Covers: base_transform semantics, verbatim z_by_month, book_from_score cost
modes, delta_bootstrap CI logic, build_features dims/one-hot/NaN->0, training
determinism (same seed twice -> identical predictions, CPU amp off), two-stage
OOF plumbing on synthetic data, and within-month placebo determinism.

Import style mirrors tests/test_sf_ds1.py (from the diag script + nn_robot).
No file reads, no GPU, no network.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.models.sf_net import (
    D_IN,
    FAMILIES,
    FEATURES,
    SFMlp,
    SFAttn,
    SFNetConfig,
    build_features,
    predict_sfnet,
    train_sfnet,
    z_by_month,
)
from scripts.diag.sf_s4_20261214 import (
    base_transform,
    book_from_score,
    delta_bootstrap,
    oof_sfnet,
    placebo,
    spearman,
)

NROWS = 15  # FEATURES length (ret_d EXCLUDED per AMEND A2)


def _feat_dict(rng: np.random.Generator) -> dict[str, float]:
    return {c: float(rng.normal()) for c in FEATURES}


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """Synthetic raw DS-like frame: 12 months x 60 rows = 720 train rows."""
    rng = np.random.default_rng(20261214)
    rows: list[dict] = []
    for im in range(12):
        d_ex = pd.Timestamp(f"2020-{im + 1:02d}-15")
        for k in range(60):
            rec = _feat_dict(rng)
            rec.update({
                "secid": f"S{k % 7:03d}",
                "seg": "train",
                "family": "M1a" if k % 2 == 0 else "M1b",
                "d_ex": d_ex,
                "dyield": float(rng.normal(0.05, 0.02)),
                "R": float(rng.normal(0.0, 1.0)),
                "cost_R": float(rng.uniform(0.02, 0.05)),
            })
            rows.append(rec)
    return pd.DataFrame(rows)


@pytest.fixture
def base(raw_df: pd.DataFrame) -> pd.DataFrame:
    return base_transform(raw_df)


# ---------------------------------------------------------------------------
# 1. base_transform semantics
# ---------------------------------------------------------------------------
def test_base_transform_semantics(raw_df: pd.DataFrame):
    b = base_transform(raw_df)
    assert b["seg"].isin(["train", "val"]).all()
    # day == d_ex, month == d_ex period string, net_R == R - cost_R
    assert (b["day"] == pd.to_datetime(b["d_ex"])).all()
    assert (b["month"] == b["day"].dt.to_period("M").astype(str)).all()
    np.testing.assert_allclose(
        b["net_R"].to_numpy(float), b["R"].to_numpy(float) - b["cost_R"].to_numpy(float))
    # test rows are dropped (none present here -> unchanged count)
    assert len(b) == 720


# ---------------------------------------------------------------------------
# 2. verbatim z_by_month
# ---------------------------------------------------------------------------
def test_z_by_month_verbatim():
    n = 120
    s = pd.Series(np.random.default_rng(1).normal(size=n))
    month = pd.Series(np.repeat(["2020-01"] * 60 + ["2020-02"] * 60, 1))
    z = z_by_month(s, month)
    expected = (s - s.groupby(month).transform("mean")) / (
        s.groupby(month).transform("std") + 1e-9)
    np.testing.assert_allclose(z.to_numpy(), expected.to_numpy())
    # constant month -> z == 0 (std guard)
    s0 = pd.Series(np.ones(n))
    np.testing.assert_allclose(z_by_month(s0, month).to_numpy(), np.zeros(n))


# ---------------------------------------------------------------------------
# 3. book_from_score cost modes
# ---------------------------------------------------------------------------
def test_book_from_score_modes():
    df = pd.DataFrame({
        "month": ["2020-01"] * 2,
        "R": [3.0, 2.0],
        "cost_R": [0.20, 0.40],
    })
    score = np.array([10.0, 5.0])  # both picked, cap min(10, 2) = 2
    ev = book_from_score(df, score, "event")
    fl = book_from_score(df, score, "flat")
    assert list(ev.index) == ["2020-01"]
    assert len(ev) == 1
    # event: sum(R - cost_R) * 0.004 * 100 ; flat: sum(R - 0.069)
    np.testing.assert_allclose(
        ev.iloc[0], ((3.0 - 0.20) + (2.0 - 0.40)) * 0.004 * 100.0)
    np.testing.assert_allclose(
        fl.iloc[0], ((3.0 - 0.069) + (2.0 - 0.069)) * 0.004 * 100.0)
    # cap: only top-1 picked with CAP bumped inside function is 10 -> both here


def test_book_from_score_cap():
    df = pd.DataFrame({
        "month": ["2020-01"] * 20,
        "R": np.arange(1.0, 21.0),
        "cost_R": np.zeros(20),
    })
    score = np.arange(20.0, dtype=float)  # monotonic -> top-10 are R 11..20
    ev = book_from_score(df, score, "flat")
    # top-10: sum(R)=155, flat cost 0.069 each -> (155 - 10*0.069) * 0.4
    assert (sum(np.arange(11.0, 21.0)) - 10 * 0.069) * 0.004 * 100.0 == pytest.approx(ev.iloc[0])


# ---------------------------------------------------------------------------
# 4. delta_bootstrap CI logic
# ---------------------------------------------------------------------------
def test_delta_bootstrap_ci():
    idx = [f"2020-{m:02d}" for m in range(1, 7)]
    base = pd.Series([1.0] * 6, index=idx)
    ch = pd.Series([1.5, 1.4, 1.3, 1.2, 1.1, 1.0], index=idx)
    rng = np.random.default_rng(7)
    res = delta_bootstrap(ch, base, rng)
    for k in ("delta_pct_month", "boot_ci95", "ci_lb_gt_0",
              "share_months_better", "n_month_pairs"):
        assert k in res, k
    assert res["delta_pct_month"] == pytest.approx(0.25, abs=1e-6)
    assert res["n_month_pairs"] == 6
    # ci_lb_gt_0 must be consistent with boot_ci95[0]
    assert res["ci_lb_gt_0"] == (res["boot_ci95"][0] > 0)
    # determinism: same rng seed -> identical dict
    res2 = delta_bootstrap(ch, base, np.random.default_rng(7))
    assert res == res2


def test_spearman():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.array([2.0, 1.0, 4.0, 3.0])
    assert spearman(a, b) == pytest.approx(np.corrcoef(
        pd.Series(a).rank(), pd.Series(b).rank())[0, 1])
    # too few finite -> NaN
    assert np.isnan(spearman(np.array([1.0, 2.0]), np.array([1.0, 3.0])))
    # constant -> NaN
    assert np.isnan(spearman(np.ones(5), np.array([1.0, 2.0, 3.0, 4.0, 5.0])))


# ---------------------------------------------------------------------------
# 5. build_features dims / one-hot / NaN->0
# ---------------------------------------------------------------------------
def test_build_features_dims_raw(raw_df: pd.DataFrame):
    b = base_transform(raw_df)
    X = build_features(b)
    assert X.shape == (len(b), D_IN)
    assert D_IN == len(FEATURES) + len(FAMILIES) == 17


def test_build_features_one_hot_and_nan(raw_df: pd.DataFrame):
    b = base_transform(raw_df)
    # inject NaN in feature col + add an unknown family row
    b = b.copy()
    b.loc[b.index[0], "sigma"] = np.nan
    b.loc[b.index[0], "family"] = "M1x"
    X = build_features(b)
    # family one-hot: M1a row, M1b row, unknown row
    i_a = b.index[np.flatnonzero(b["family"].astype(str) == "M1a")[0]]
    i_b = b.index[np.flatnonzero(b["family"].astype(str) == "M1b")[0]]
    i_x = b.index[0]
    pos = {c: j for j, c in enumerate(FEATURES)}
    pa = len(FEATURES) + 0
    pb = len(FEATURES) + 1
    row_a = X[b.index.get_loc(i_a)]
    row_b = X[b.index.get_loc(i_b)]
    row_x = X[b.index.get_loc(i_x)]
    assert row_a[pa] == 1.0 and row_a[pb] == 0.0
    assert row_b[pa] == 0.0 and row_b[pb] == 1.0
    assert row_x[pa] == 0.0 and row_x[pb] == 0.0   # unknown family -> zeros
    # NaN feature -> 0
    assert row_x[pos["sigma"]] == 0.0
    assert np.isfinite(X).all()


def test_leak_guard_ret_d_excluded():
    """AMEND A2 leak-guard: |corr(feature, R)| < 0.5 on M1a.

    For M1a the canonical event is ``R == -ret_d/sigma`` exactly (784/784,
    corr 1.0), so ret_d must NEVER re-enter the feature matrix. Reproduce the
    mechanical relation synthetically and assert (a) ret_d is not a FEATURE,
    (b) a z-scored ret_d/sigma probe would trip the 0.5 guard, (c) every feature
    actually built by ``build_features`` passes |corr(feature, R)| < 0.5.
    """
    assert "ret_d" not in FEATURES
    rng = np.random.default_rng(20261214)
    n = 600
    sigma = rng.uniform(0.01, 0.05, n)
    R = rng.normal(0.0, 1.0, n)
    ret_d = -R * sigma            # exact mechanical leak relation (M1a)
    recs = []
    for i in range(n):
        rec = _feat_dict(rng)
        rec.update({
            "secid": f"S{i % 7:03d}", "seg": "train", "family": "M1a",
            "d_ex": pd.Timestamp(f"2021-{1 + i % 12:02d}-15"),
            "dyield": float(rng.uniform(0.003, 0.20)),
            "R": float(R[i]), "cost_R": 0.00021,
        })
        recs.append(rec)
    b = base_transform(pd.DataFrame(recs))
    probe = np.abs(np.corrcoef(ret_d / sigma, R)[0, 1])
    assert probe > 0.99           # the 0.5 guard would fire on ret_d/sigma
    X = build_features(b)
    for j, c in enumerate(FEATURES):
        cc = np.abs(np.corrcoef(X[:, j], R)[0, 1])
        assert cc < 0.5, (c, cc)


# ---------------------------------------------------------------------------
# 6. training determinism (CPU, amp off)
# ---------------------------------------------------------------------------
def test_train_determinism_cpu(base, raw_df):
    X = build_features(base)
    y = base["net_R"].to_numpy(float)
    np.random.seed(0)
    cfg = SFNetConfig(arch="A", seed=7, epochs=25, amp=False, device="cpu")
    m1 = train_sfnet(X, y, cfg)
    p1 = predict_sfnet(m1, X[:30])
    m2 = train_sfnet(X, y, cfg)
    p2 = predict_sfnet(m2, X[:30])
    np.testing.assert_array_equal(p1, p2)


def test_param_count_bounds():
    mlp_p = sum(p.numel() for p in SFMlp(D_IN).parameters())
    attn_p = sum(p.numel() for p in SFAttn(D_IN).parameters())
    assert mlp_p <= 5000, mlp_p
    assert attn_p <= 5000, attn_p


# ---------------------------------------------------------------------------
# 7. two-stage OOF plumbing on synthetic
# ---------------------------------------------------------------------------
def test_oof_sfnet_plumbing(base, raw_df):
    got = oof_sfnet(base, "A", (7, 11), epochs=15, amp=False)
    assert {"pred_resid"}.issubset(got.columns)
    assert f"pred_seed7" in got.columns and f"pred_seed11" in got.columns
    n_covered = int(got["pred_resid"].notna().sum())
    assert n_covered > 0, "no OOF block produced predictions (fit floor?)"
    # predictions must be finite where present
    assert np.isfinite(got.loc[got["pred_resid"].notna(), "pred_resid"]).all()


def test_oof_sfnet_arch_b(base, raw_df):
    got = oof_sfnet(base, "B", (7,), epochs=15, amp=False)
    assert int(got["pred_resid"].notna().sum()) > 0


# ---------------------------------------------------------------------------
# 8. placebo determinism on synthetic
# ---------------------------------------------------------------------------
def test_placebo_determinism(base):
    got = oof_sfnet(base, "A", (7,), epochs=15, amp=False)
    p1 = placebo(got, "pred_resid", B=50)
    p2 = placebo(got, "pred_resid", B=50)
    assert p1 == p2
    assert p1["B"] == 50 and "real_delta" in p1 and "q99" in p1
    # q99 is a true quantile of the null => real >= q99 is a boolean gate
    assert isinstance(p1["pass"], bool)
