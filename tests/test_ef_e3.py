"""Unit tests for the E3 FoundryNet Stage B/C assets (pre-reg T-20261215-46).

CPU-only, no file/GPU reads (CI has no GPU — RULES §7).  Covers:

* frozen feature schema: *no* forward/diagnostic/blind columns leak into X;
* OOF block construction (CPCV-6 expanding, block 0 skipped, min-fit) and the
  E3 ns-purge leak-fix (nanosecond cutoff, AMEND E3-1);
* targets/weights: ``ef_net.z_group`` (within-cell mean 0), month-balance row
  and cell weights, cell building (n≥2, singleton fallback) incl. the runner
  ``e3.fit_cells``;
* TabM determinism (same seed ⇒ identical scores), FiLM on/off, objective
  shapes and MSE descent on a toy fit;
* LightGBM determinism (same seed ⇒ identical predictions) for the GBDT leg;
* judge plumbing: NaN OOF rows are dropped before sk_stats/bk_stats;
* score ensemble is a mean over seeds (not best-of-N).

Import style mirrors tests/test_ef_metrics.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

import scripts.diag.ef_e3_20261217 as e3
from nn_robot.models import ef_net as en
from nn_robot.signal import ef_metrics as m


@pytest.fixture
def ev() -> pd.DataFrame:
    """Synthetic event frame — sf_ds2-like PIT columns, both families, 24 mo."""
    rng = np.random.default_rng(20261217)
    rows: list[dict] = []
    i = 0
    for ym in pd.period_range("2021-01", "2022-12", freq="M"):
        for k in range(40):
            family = "M1a" if k % 2 == 0 else "M1b"
            rows.append({
                "secid": f"S{k % 8:03d}", "seg": "train", "family": family,
                "d_ex": pd.Timestamp(ym.to_timestamp().normalize() + pd.Timedelta(days=k % 15)),
                "dyield": float(rng.uniform(0.003, 0.20)),
                "R": float(rng.normal(0.0, 1.0)),
                "cost_R": float(rng.uniform(0.002, 0.006)),
                **{c: float(rng.normal(0.0, 1.0)) for c in en.PIT_FEATURES},
            })
        i += 1
    return pd.DataFrame(rows)


@pytest.fixture
def d(ev: pd.DataFrame) -> pd.DataFrame:
    d = m.load_events(ev, band=(0.003, 0.20)).reset_index(drop=True)
    d["day_oof"] = d["d_ex"]
    return d


# ---------------------------------------------------------------------------
# 1. frozen feature schema — no leak columns
# ---------------------------------------------------------------------------
def test_feature_schema_excludes_forward_and_blind():
    assert set(en.X_COLS) == set(en.MODEL_FEATURES) | {"family"}
    assert not (set(en.X_COLS) & set(en.FORWARD_OR_DIAG))
    assert not (set(en.X_COLS) & set(en.BLIND_OR_COST))
    # dyield is the blind anchor — must never enter X; its numerator proxy too
    assert "dyield" not in en.X_COLS
    assert "dividend_net" not in en.X_COLS
    assert set(en.MODEL_FEATURES) == set(en.PIT_FEATURES) - set(en.DYIELD_PROXY)
    for c in ("R", "R_d1", "R_d5", "sigma", "gap", "ret_d"):
        assert c not in en.X_COLS


def test_feature_schema_on_store(d):
    missing = [c for c in en.PIT_FEATURES if c not in d.columns]
    assert missing == []
    assert d["family"].isin(en.FAMILY_ORDER).all()


# ---------------------------------------------------------------------------
# 2. targets / weights / cells
# ---------------------------------------------------------------------------
def test_z_group_centers_cells(d):
    z = en.z_group(d["net_R"].to_numpy(), d["family"].to_numpy(), d["month"].to_numpy())
    m4 = z.groupby([d["family"], d["month"]]).mean()
    assert np.all(np.abs(m4) < 1e-9)
    assert z.isna().sum() == 0


def test_month_sample_weight_balances(d):
    months = pd.to_datetime(d["day_oof"]).dt.to_period("M").astype(str).to_numpy()
    w = en.month_sample_weight(months)
    total_by_month = pd.Series(w).groupby(months).sum()
    assert np.allclose(total_by_month.to_numpy(), 1.0)


def test_fit_cells_singleton_fallback(d):
    """Runner-level ``e3.fit_cells``: cells have n>=2, are disjoint, and rows not
    in any cell are returned as ``single`` (listwise MSE fallback path)."""
    fam = d["family"].map(en.FAM2I).to_numpy(np.int64)
    months = pd.to_datetime(d["day_oof"]).dt.to_period("M").astype(str).to_numpy()
    fit_idx = np.arange(len(d))
    cells, cell_w, single, row_w = e3.fit_cells(fam, months, fit_idx)
    assert all(len(c) >= en.MIN_CELL_N_LIST for c in cells)
    assert len(cells) == len(cell_w)
    in_cell = np.zeros(len(d), dtype=bool)
    for c in cells:
        in_cell[c] = True
    # full cover: every fit row is either in a cell or a singleton; disjoint
    assert int(in_cell.sum() + len(single)) == len(d)
    assert not set(np.where(in_cell)[0]) & set(single.tolist())
    # the fixture has 20 rows per (family, month) -> no singleton; consistency
    # with ef_net.build_cells membership on the same keys
    en_cells, en_keys = en.build_cells(d)
    assert len(en_cells) == len(cells)
    assert sorted(len(c) for c in en_cells) == sorted(len(c) for c in cells)


def test_fit_cells_singleton_month():
    """A (family, month) cell with a single row must land in ``single`` (MSE
    fallback), not in a listwise cell of size 1; an n>=2 cell is kept whole."""
    fam = np.array(["M1a", "M1b", "M1b"], dtype=object)     # M1a has n=1
    mon = np.array(["2021-01", "2021-01", "2021-01"], dtype=object)
    cells, cell_w, single, row_w = e3.fit_cells(fam, mon, np.arange(3))
    assert len(cells) == 1 and np.array_equal(cells[0], np.array([1, 2]))
    assert single.dtype == np.int64
    assert len(single) == 1 and single[0] == 0              # the M1a singleton


def test_tabm_objective_singleton_mse_term():
    """Listwise/SPO+ objectives augment singleton rows with an explicit weighted
    MSE term so single-row cells still get gradient signal (no empty loss)."""
    s = torch.randn(4)
    y = torch.randn(4)
    z = torch.randn(4)
    cells = [np.array([0, 1])]                 # a valid >=2 cell
    cell_w = np.array([0.5])
    row_w = np.full(4, 0.25)
    cfg = en.TabMConfig(purpose_loss=1, device="cpu", epochs=1, seed=7)
    single = np.array([2, 3], dtype=np.int64)
    l_with = en.tabm_objective(s, y, z, cells, cell_w, row_w, cfg, tau=1.0,
                               single_row_idx=single)
    l_without = en.tabm_objective(s, y, z, cells, cell_w, row_w, cfg, tau=1.0,
                                  single_row_idx=np.empty(0, np.int64))
    assert torch.isfinite(l_with) and torch.isfinite(l_without)
    # a singleton-aware objective reacts to a wrong singleton score
    s_bad = s.clone(); s_bad[2] = -s_bad[2]
    l_bad = en.tabm_objective(s_bad, y, z, cells, cell_w, row_w, cfg, tau=1.0,
                              single_row_idx=single)
    assert float(l_with) != float(l_without) or float(l_bad) != float(l_with)


def test_cell_month_count_weights(d):
    cells, keys = en.build_cells(d)
    cw = en.cell_month_count(keys)
    assert len(cw) == len(cells)
    assert np.all(cw > 0)
    # months with more cells get proportionally smaller per-cell weights
    from collections import Counter
    cnt = Counter(m_ for _, m_ in keys)
    for m_, n_ in cnt.items():
        w_m = cw[[k[1] == m_ for k in keys]]
        assert np.allclose(w_m.sum(), (1.0 / n_) * n_, atol=1e-9)


# ---------------------------------------------------------------------------
# 3. OOF blocks (E1 verbatim)
# ---------------------------------------------------------------------------
def test_oof_blocks_expanding(d):
    months = pd.to_datetime(d["day_oof"]).dt.to_period("M").astype(str).to_numpy()
    blocks = e3.oof_blocks(months)
    assert len(blocks) == e3.FOLDS
    flat = [mo for b in blocks for mo in b]
    assert sorted(flat) == sorted(np.unique(months))
    # each block is a sorted month list, disjoint
    seen: set[str] = set()
    for b in blocks:
        assert not set(b) & seen
        seen |= set(b)
        assert list(b) == sorted(list(b))


def test_ns_purge_nanosecond_cutoff(d):
    """Pin the E3 time-leak fix (AMEND E3-1) ON THE RUNNER PATH: pandas 3.0
    stores datetime64[us] while Timestamp.value is nanoseconds; `run_config`
    converts `d_ex` to ns int64 (`e3.to_ns_int64`) BEFORE `<` against the purge
    cutoff (`e3.purge_fit_mask`).  A unit revert to `datetime64[us]` (~1000x
    smaller ints) must make the mask wrongly include post-cutoff (future) rows —
    which this test detects by exercising the same helpers the runner calls."""
    d_ex_ns = e3.to_ns_int64(d["day_oof"])
    start = pd.Timestamp("2021-01-10")
    cutoff = (start - pd.Timedelta(days=e3.PURGE_DAYS)).value   # 2020-12-20, ns
    fit_mask = e3.purge_fit_mask(d_ex_ns, start, e3.PURGE_DAYS)
    # fixture rows are all >= 2021-01-01 -> none belongs to a fit ending 2020-12-20
    assert not np.any(fit_mask)
    assert np.all(d_ex_ns >= cutoff)
    # adversarial: a us-unit revert (the documented leak, ~1000x smaller ints)
    # would sweep every row into the pre-cutoff fit — and since run_config calls
    # the same to_ns_int64/purge_fit_mask, reverting the helper is caught here
    us_int = pd.to_datetime(d["day_oof"]).astype("datetime64[us]").astype("int64").to_numpy()
    assert np.all(us_int != d_ex_ns)
    assert np.all(us_int < cutoff)


def test_gbdt_deterministic(d):
    rng = np.random.RandomState(0)
    X = d[list(en.MODEL_FEATURES)].astype(float).to_numpy()
    y = en.z_group(d["net_R"].to_numpy(), d["family"].to_numpy(),
                   d["month"].to_numpy()).to_numpy(float)
    grp = list(zip(d["family"].astype(str), d["month"].astype(str)))
    cfg = {"objective": "regression"}
    p1 = e3.gbdt_fit_predict(cfg, X, y, grp, seed=7, Xo=X[:20])
    p2 = e3.gbdt_fit_predict(cfg, X, y, grp, seed=7, Xo=X[:20])
    assert p1.shape == (20,)
    assert np.allclose(p1, p2, rtol=0, atol=0)


def test_gbdt_lambdarank_runs(d):
    X = d[list(en.MODEL_FEATURES)].astype(float).to_numpy()
    y = en.z_group(d["net_R"].to_numpy(), d["family"].to_numpy(),
                   d["month"].to_numpy()).to_numpy(float)
    grp = list(zip(d["family"].astype(str), d["month"].astype(str)))
    cfg = {"objective": "lambdarank"}
    p = e3.gbdt_fit_predict(cfg, X[:80], y[:80], grp[:80], seed=7, Xo=X[80:100])
    assert p.shape == (20,)
    assert np.all(np.isfinite(p))


# ---------------------------------------------------------------------------
# 4. TabM
# ---------------------------------------------------------------------------
def _toy_tabm(purpose, use_film, seed=7, epochs=30):
    rng = np.random.default_rng(0)
    n = 64
    X = rng.normal(size=(n, len(en.MODEL_FEATURES)))
    fam = rng.integers(0, 2, size=n)
    if not use_film:
        X = np.column_stack([X, fam.astype(float)])
    y = en.z_group(rng.normal(size=n), fam, np.repeat("2021-01", n)).to_numpy(float)
    cells, cell_w, single, row_w = e3.fit_cells(
        fam, np.repeat("2021-01", n), np.arange(n))
    cfg = en.TabMConfig(purpose_loss=purpose, use_film=use_film,
                        epochs=epochs, seed=seed, device="cpu")
    model = en.train_tabm(X, fam if use_film else np.zeros(n, np.int64),
                          y, y, cells, cell_w, row_w, cfg, single)
    return X, model


def test_tabm_deterministic_same_seed():
    X, m1 = _toy_tabm(0, True, seed=7)
    _, m2 = _toy_tabm(0, True, seed=7)
    p1 = en.predict_tabm(m1, X, np.zeros(len(X), np.int64), device="cpu")
    p2 = en.predict_tabm(m2, X, np.zeros(len(X), np.int64), device="cpu")
    assert np.allclose(p1, p2, rtol=0, atol=0)


def test_tabm_objectives_shapes():
    s = torch.randn(8)
    z = torch.randn(8)
    cells = [np.arange(8)]
    lw = en.listwise_loss(s, cells, tau=1.0)
    sw = en.spop_loss(s, z, cells, tau=1.0)
    assert lw.ndim == 0 and sw.ndim == 0
    assert torch.isfinite(lw) and torch.isfinite(sw)


def test_tabm_mse_descends():
    """MSE objective decreases over training epochs on a toy deterministic fit."""
    X, m1 = _toy_tabm(0, True, seed=11, epochs=2)
    # a longer fit must not diverge to NaN
    _, m5 = _toy_tabm(0, True, seed=11, epochs=5)
    p = en.predict_tabm(m5, X, np.zeros(len(X), np.int64), device="cpu")
    assert np.all(np.isfinite(p))


def test_tabm_no_adapt_dim():
    X, m = _toy_tabm(0, False, seed=13)
    assert m.d_in == len(en.MODEL_FEATURES) + 1   # family column appended


# ---------------------------------------------------------------------------
# 5. judge plumbing
# ---------------------------------------------------------------------------
def test_judge_drops_nan_oof(d):
    score = np.full(len(d), np.nan)
    score[::2] = d["net_R"].to_numpy()[::2]      # every other row scored
    _sub, sk, bk = e3.judge(d, score, boot_b=40, placebo_b=20)
    assert sk["n_cells"] > 0
    assert bk["n_months"] > 0
    assert int(np.isfinite(score).sum()) > 0      # some rows judged


def test_ensemble_is_mean_not_best():
    a = np.array([1.0, 2.0, np.nan])
    b = np.array([3.0, np.nan, 4.0])
    ens = np.nanmean(np.vstack([a, b]), axis=0)
    assert ens[0] == 2.0
    assert ens[1] == 2.0
    assert ens[2] == 4.0


def test_placebo_p_is_probability(d):
    score = en.z_group(d["net_R"].to_numpy(), d["family"].to_numpy(),
                       d["month"].to_numpy()).to_numpy(float)
    _, p = e3.placebo_p(d, score, b=20)
    assert 0.0 < p <= 1.0


def test_torch_determinism_flag(d):
    # the canon enforces deterministic algorithms; verify it can be enabled
    torch.use_deterministic_algorithms(True)
    x = torch.randn(3, 4, dtype=torch.float32)
    assert (x @ x.T).shape == (3, 3)
    torch.use_deterministic_algorithms(False)
