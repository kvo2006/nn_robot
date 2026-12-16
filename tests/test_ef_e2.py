"""Unit tests for the E2 wave artifacts (pre-reg T-20261215-45) — CPU, in-memory,
no file reads, no GPU.

Covers: ``nn_robot.models.ef_panel`` (feature encodings, rank-gauss, ListNet /
reconstruction losses incl. NaN safety, PanelSetEncoder + M2FlowEncoder forward
shapes and padding masking, train-time determinism on tiny CPU examples, CUDA
fail-fast), and the pure helper functions of the diag script
(``scripts.diag.ef_e2_20261216``: ridge readout, within-day Spearman, PIT
event→panel matching).

Heavy GPU/data pipelines are exercised by the canon ``scripts/diag/ef_e2_20261216.py``
(Stage A + M2, 5 seeds, determinism ×2) — not by the unit tests.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest
import torch

import scripts.diag.ef_e2_20261216 as e2
from nn_robot.models import ef_panel as ep


def _tiny_days(n_days: int = 4, names: int = 6) -> list[dict]:
    rng = np.random.default_rng(7)
    days = []
    for d in range(n_days):
        feat = rng.normal(size=(names, ep.N_FEAT)).astype(np.float32)
        secid = np.tile(np.arange(3), names // 3 + 1)[:names]
        f5 = rng.normal(size=names)
        days.append({
            "day": pd.Timestamp(2020, 1, 6) + pd.Timedelta(days=d),
            "feat": np.ascontiguousarray(feat),
            "secid": secid.astype(np.int64),
            "day_ctx": np.ones(ep.N_CTX, dtype=np.float64) * d,
            "t5": ep.rank_gauss(f5).astype(np.float32),
            "v5": np.isfinite(f5),
            "t21": ep.rank_gauss(f5 * 2.0).astype(np.float32),
            "v21": np.isfinite(f5),
            "fwd5": f5,
            "secid_str": np.array([f"S{i}" for i in secid], dtype=object),
        })
    return days


def _params_hash(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(np.ascontiguousarray(p.detach().cpu().numpy()).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------
def test_constants():
    assert ep.N_FEAT == 12 and ep.N_CTX == 8
    assert ep.M2_FEATURES == ("v_sig_rl", "signed_share", "pos", "ret_vol", "sigma20_rl")
    assert ep.D_EMB == 32 and ep.D_FLOW == 16
    assert tuple(ep.SEEDS) == (7, 11, 15, 19, 23)


# ---------------------------------------------------------------------------
# data prep / encodings
# ---------------------------------------------------------------------------
def test_rank_gauss_monotone_and_nan():
    x = np.array([3.0, 1.0, 4.0, np.nan, 2.0])
    out = ep.rank_gauss(x)
    assert np.isnan(out[3])
    finite = np.isfinite(x)
    outs = out[finite]
    assert len(outs) == 4
    # strictly increasing in the value order
    order = np.argsort(x[finite])
    assert np.all(np.diff(outs[order]) > 0)
    # deterministic
    assert np.array_equal(out, ep.rank_gauss(x), equal_nan=True)


def test_rank_gauss_all_nan():
    out = ep.rank_gauss(np.full(5, np.nan))
    assert np.all(np.isnan(out))


def test_encode_m2_features_signlog():
    df = pd.DataFrame({
        "v_sig": [1e9, -1e9, 0.0],
        "signed_share": [0.5, -0.5, 0.0],
        "pos": [1.0, -1.0, 1.0],
        "ret": [0.02, -0.01, 0.0],
        "sigma20": [0.1, 0.2, 0.05],
    })
    X = ep.encode_m2_features(df)
    assert X.shape == (3, 5)
    # sign-log: positive huge stays positive finite; sign matches input sign
    assert X[0, 0] > 0 and X[1, 0] < 0 and X[2, 0] == 0.0
    assert X[0, 0] < X[2, 1] * 0 + 1e4   # bounded (log1p)
    assert np.all(X[:, 2] == df["pos"].to_numpy())
    # ret/sigma20
    np.testing.assert_allclose(X[0, 3], 0.02 / 0.1)


def test_m2_direction_target():
    R = np.array([-6.0, 0.0, 2.0, 4.0])
    y = ep.m2_direction_target(pd.DataFrame({"R": R}))
    np.testing.assert_allclose(y, np.tanh(R / 2.0))
    assert np.all(np.sign(y[np.abs(R) > 1e-9]) == np.sign(R[np.abs(R) > 1e-9]))


# ---------------------------------------------------------------------------
# losses (NaN-safety)
# ---------------------------------------------------------------------------
def test_listnet_loss_finite_and_nan_safe():
    B, N = 3, 5
    rng = np.random.default_rng(0)
    score = torch.tensor(rng.normal(size=(B, N)))
    target = torch.tensor(rng.normal(size=(B, N)))
    valid_all = torch.ones(B, N, dtype=torch.bool)
    l = ep.listnet_loss(score, target, valid_all)
    assert torch.isfinite(l).item()
    # a fully-invalid day (all-NaN fwd target) must NOT poison the loss
    valid = valid_all.clone()
    valid[1] = False
    l2 = ep.listnet_loss(score, target, valid)
    assert torch.isfinite(l2).item()
    # recon loss with zero mask -> 0
    z = ep.recon_loss(score, target, torch.zeros(B, N, dtype=torch.bool))
    assert z.item() == 0.0
    z2 = ep.recon_loss(score, target, torch.ones(B, N, dtype=torch.bool))
    assert torch.isfinite(z2).item() and z2.item() > 0


# ---------------------------------------------------------------------------
# model forward (CPU)
# ---------------------------------------------------------------------------
def test_panel_encoder_forward_shapes_and_mask():
    m = ep.PanelSetEncoder(n_secids=10, cfg=ep.PanelConfig(device="cpu"))
    m.eval()
    B, N, F, C = 3, 7, ep.N_FEAT, ep.N_CTX
    feat = torch.randn(B, N, F)
    secid = torch.randint(0, 10, (B, N))
    ctx = torch.randn(B, C)
    mask = torch.ones(B, N, dtype=torch.bool)
    mask[:, N - 2:] = False          # 2 padding rows per day
    out = m(feat, secid, ctx, mask)
    assert out["emb"].shape == (B, N, ep.D_EMB)
    assert out["score5"].shape == (B, N)
    assert out["score21"].shape == (B, N)
    assert out["recon"].shape == (B, N, F)
    # padding rows are zeroed in the embedding
    assert torch.all(out["emb"][:, N - 2:] == 0).item()


def test_panel_encoder_forward_deterministic():
    m = ep.PanelSetEncoder(n_secids=4, cfg=ep.PanelConfig(device="cpu"))
    m.eval()
    B, N = 2, 5
    feat = torch.randn(B, N, ep.N_FEAT)
    secid = torch.randint(0, 4, (B, N))
    ctx = torch.randn(B, ep.N_CTX)
    mask = torch.ones(B, N, dtype=torch.bool)
    with torch.no_grad():
        e1 = m(feat, secid, ctx, mask)["emb"]
        e2 = m(feat, secid, ctx, mask)["emb"]
    assert torch.equal(e1, e2), "eval forward must be deterministic"


def test_m2_encoder_forward_shapes():
    m = ep.M2FlowEncoder(ep.M2Config(device="cpu"))
    m.eval()
    x = torch.randn(8, ep.N_M2_FEAT)
    out = m(x)
    assert out["rep"].shape == (8, ep.D_FLOW)
    assert out["logit"].shape == (8,)


# ---------------------------------------------------------------------------
# training determinism (tiny CPU runs) + CUDA fail-fast
# ---------------------------------------------------------------------------
def test_panel_train_deterministic_cpu():
    days = _tiny_days(n_days=4, names=6)
    m1 = ep.train_panel_encoder(days, n_secids=6, cfg=ep.PanelConfig(seed=7, epochs=2, device="cpu"))
    m2 = ep.train_panel_encoder(days, n_secids=6, cfg=ep.PanelConfig(seed=7, epochs=2, device="cpu"))
    assert _params_hash(m1) == _params_hash(m2)


def test_m2_train_deterministic_cpu():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(256, ep.N_M2_FEAT))
    y = np.tanh(rng.normal(size=256) / 2.0)
    m1 = ep.train_m2_encoder(X, y, ep.M2Config(seed=7, epochs=2, device="cpu", batch=64))
    m2 = ep.train_m2_encoder(X, y, ep.M2Config(seed=7, epochs=2, device="cpu", batch=64))
    assert _params_hash(m1) == _params_hash(m2)


def test_cuda_fail_fast_when_unavailable():
    if ep.cuda_available():
        pytest.skip("CUDA present — fail-fast path needs a GPU-less environment")
    with pytest.raises(RuntimeError):
        ep.resolve_device("cuda")
    # bare auto-resolve on GPU-less host must not silently fall back inside training
    with pytest.raises(RuntimeError):
        ep.train_panel_encoder(_tiny_days(), n_secids=3, cfg=ep.PanelConfig(epochs=1))


# ---------------------------------------------------------------------------
# diag helpers
# ---------------------------------------------------------------------------
def test_ridge_readout_recovers_linear_target():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 5))
    y = 2.0 + X @ np.array([1.0, -0.5, 0.25, 0.1, -0.05]) + rng.normal(scale=1e-6, size=300)
    # near-zero alpha => ridge solve must recover the exact linear form
    w = e2.ridge_fit(X, y, alpha=1e-9)
    pred = e2.ridge_predict(X, w)
    assert float(np.abs(pred - y).max()) < 1e-3
    # NaN handling: NaN target rows are dropped, no NaN weights
    X2 = X.copy(); y2 = y.copy(); y2[0] = np.nan; X2[1, 2] = np.nan
    w2 = e2.ridge_fit(X2, y2, alpha=1e-9)
    assert np.all(np.isfinite(w2))


def test_within_day_spearman_perfect_and_anti():
    rng = np.random.default_rng(2)
    days = np.repeat(["2020-01-01", "2020-01-02", "2020-01-03"], 10)
    actual = rng.normal(size=30)
    assert e2.within_day_spearman(actual, days, actual) > 0.999
    assert e2.within_day_spearman(-actual, days, actual) < -0.999
    assert np.isnan(e2.within_day_spearman(actual, days, actual, min_n=1000))


def test_event_matcher_pit_semantics():
    days = _tiny_days(n_days=4, names=6)
    mat = e2.EventMatcher(days)
    # secid_str rows: each day has S0..S5 (tiled)
    sec = days[0]["secid_str"]
    # exact-day lookup for S0 in day0
    pos, exact = mat.lookup("S0", pd.Timestamp(2020, 1, 6))
    assert exact and pos >= 0
    # future-day lookup returns the latest strictly-earlier (PIT) row
    pos_f, exact_f = mat.lookup("S0", pd.Timestamp(2030, 1, 1))
    assert pos_f >= 0 and not exact_f
    assert pos_f == mat.lookup("S0", pd.Timestamp(2020, 1, 9))[0]
    # a strict-prior lookup (day < d_ex) for the very first day -> -1 for new name
    assert mat.lookup_prev("NOPE", pd.Timestamp(2020, 1, 6)) == -1
    # missing secid -> fail-closed -1
    assert mat.lookup("MISSING", pd.Timestamp(2020, 1, 6))[0] == -1
