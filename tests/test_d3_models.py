"""D3 — model ladder unit tests (T-20261219-64).

CPU-only by default (no cache, no network).  GPU determinism is a dedicated
test gated on CUDA presence (RULES §7.5 — heavy data/GPU tests are skipped in
the fast gate; they run in the full pytest before merge).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from nn_robot.models import d3_ladder as d3


def _tiny(max_rows=600, seed=5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(max_rows, 6)).astype(np.float32)
    y = np.full(max_rows, np.nan)
    y[:400] = X[:400, 0] * 0.7 + rng.normal(size=400) * 0.1
    a = rng.random(max_rows) > 0.7
    a[:400] = np.where(X[:400, 1] > 0, True, False)
    va = np.arange(400, 450)
    pr = np.arange(450, 500)
    tr = np.arange(0, 400)
    return X, y, a.astype(np.float32), tr, va, pr


# ---------------------------------------------------------------------------
# fail-fast / determinism (CPU)
# ---------------------------------------------------------------------------


def test_cuda_guard_refuses_cpu(monkeypatch):
    monkeypatch.setattr(d3, "cuda_available_torch", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        d3.cuda_guard()


def test_ridge_deterministic_with_aux():
    X, y, a, tr, va, pr = _tiny()
    p1, _ = d3.fit_predict_ridge(X[tr], y[tr], X[pr], alpha=10.0)
    p2, _ = d3.fit_predict_ridge(X[tr], y[tr], X[pr], alpha=10.0)
    assert np.array_equal(p1, p2)
    assert np.isfinite(p1).all()


def test_gbdt_rank_group_contract():
    X, y, a, tr, va, pr = _tiny()
    slots = np.concatenate([np.full(100, 0), np.full(100, 1),
                            np.full(100, 2), np.full(100, 3)])
    tr_s = slots[:400]
    p, meta = d3.fit_predict_gbdt_rank(X[tr], y[tr], tr_s, X[pr], seed=0)
    assert np.isfinite(p).all()
    assert meta["groups"] == 4


def test_perm_batches_partition_and_determinism():
    b1 = d3._perm_batches(100, 32, seed=7, epoch=0)
    b2 = d3._perm_batches(100, 32, seed=7, epoch=0)
    assert [x.tolist() for x in b1] == [x.tolist() for x in b2]
    flat = np.concatenate(b1)
    assert sorted(flat.tolist()) == list(range(100))
    # different epoch -> different order (but same partition of indices)
    b3 = d3._perm_batches(100, 32, seed=7, epoch=1)
    assert not np.array_equal(flat, np.concatenate(b3))


def test_fixed_batches_cover_everything():
    bs = d3._fixed_batches(105, 64)
    assert [int(x[0]) for x in bs] == [0, 64]
    assert np.array_equal(np.concatenate(bs), np.arange(105))


# ---------------------------------------------------------------------------
# architectures (CPU forward shapes)
# ---------------------------------------------------------------------------


def test_mlp_forward_shapes():
    net = d3.MlpNet(n_feat=6, aux=True)
    x = torch.randn(8, 6)
    r, al = net(x)
    assert r.shape == (8,) and al.shape == (8,)


def test_tcn_forward_shapes():
    net = d3.TcnNet(n_feat=6, c=4, blocks=(1, 2), aux=True)
    x = torch.randn(8, 12, 6)
    r, al = net(x)
    assert r.shape == (8,) and al.shape == (8,)
    assert torch.isfinite(r).all()


def test_cross_slot_attention_single_name_no_nan():
    """A slot with one name must produce a zero (not NaN) context."""
    net = d3.CrossSlotAttn(c=4)
    E = torch.randn(1, 4)
    starts, ends = np.array([0, 1], dtype=np.int64), np.array([1], dtype=np.int64)
    ctx = net(E, starts, ends)
    assert ctx.shape == (1, 4)
    assert torch.isfinite(ctx).all()
    assert torch.allclose(ctx, torch.zeros_like(ctx))


def test_cross_slot_attention_multi():
    rng = np.random.default_rng(0)
    net = d3.CrossSlotAttn(c=4)
    E = torch.tensor(rng.normal(size=(5, 4)), dtype=torch.float32)
    starts = np.array([0, 3, 5], dtype=np.int64)     # two slots: rows 0..2, 3..4
    ends = np.array([3, 5], dtype=np.int64)
    ctx = net(E, starts, ends)
    assert torch.isfinite(ctx).all()


def test_cross_slot_attention_requires_slot():
    net = d3.CrossSlotAttn(c=4)
    with pytest.raises(ValueError, match=">= 1 slot"):
        net(torch.randn(4, 4), np.array([0]), np.array([4]))


# ---------------------------------------------------------------------------
# calibration / ECE
# ---------------------------------------------------------------------------


def test_platt_ece_perfect_calibration():
    rng = np.random.default_rng(3)
    logits = rng.normal(size=2000)
    p = 1 / (1 + np.exp(-logits))
    labels = (rng.random(2000) < p).astype(int)
    a, b = d3.platt_fit(logits, labels)
    prob = d3.platt_apply(logits, a, b)
    assert 0.0 <= prob.min() <= prob.max() <= 1.0
    e = d3.ece(prob, labels)
    assert e <= 0.05            # well-calibrated by construction


def test_ece_miscalibrated_is_high():
    rng = np.random.default_rng(4)
    logits = rng.normal(size=1000)
    # wrong direction (flipped scaling) -> calibration error is large
    prob = 1 / (1 + np.exp(-(-2.0 * logits - 1.0)))
    labels = (rng.random(1000) < 1 / (1 + np.exp(-logits))).astype(int)
    assert d3.ece(prob, labels) > 0.05


@pytest.mark.skipif(not d3.cuda_available_torch(), reason="requires CUDA")
def test_nn_byte_determinism_gpu():
    """Same seed -> byte-identical predictions (RULES reproducibility)."""
    X, y, a, tr, va, pr = _tiny()
    kwargs = dict(tr=tr, va=va, pr=pr, y=y, a=a, seed=7, device="cuda",
                  tmean=float(np.nanmean(y[tr])), tstd=float(np.nanstd(y[tr])),
                  windowed=False, max_epochs=3, patience=5, batch=128)
    p1, meta1 = d3.fit_predict_nn(lambda: d3.MlpNet(n_feat=6, aux=True),
                                  X, None, **kwargs)
    p2, meta2 = d3.fit_predict_nn(lambda: d3.MlpNet(n_feat=6, aux=True),
                                  X, None, **kwargs)
    assert np.array_equal(p1, p2)
    assert meta1[3] == meta2[3]          # state sha256 identical


@pytest.mark.skipif(not d3.cuda_available_torch(), reason="requires CUDA")
def test_nn_two_sides_mirror_shapes():
    """fit_predict_l5 returns slot pred + slot aux (smoke of the return contract)."""
    import numpy as _np
    rng = _np.random.default_rng(9)
    X = rng.normal(size=(200, 4)).astype(_np.float32)
    y = rng.normal(size=200)
    a = (rng.random(200) > 0.5).astype(_np.float32)
    WI = _np.repeat(_np.arange(200)[:, None], 8, axis=1).astype(_np.int32)
    tr = _np.arange(0, 120)
    va = _np.arange(120, 160)
    pr = _np.arange(160, 200)
    perm = _np.arange(200)
    # one slot covering all 200 rows: starts len G+1, ends len G (model contract)
    starts = _np.array([0, 200], dtype=_np.int64)
    ends = _np.array([200], dtype=_np.int64)
    p, pa, metas = d3.fit_predict_l5(
        lambda: d3.TcnAttnNet(n_feat=4, c=4, blocks=(1,), aux=True),
        X, WI, tr=tr, va=va, pr=pr, y=y, a=a, perm=perm,
        inv_perm=_np.arange(200), starts=starts, ends=ends,
        seeds=(7,), device="cuda", max_epochs=2, patience=5)
    assert p.shape == (40,) and pa.shape == (40,)
    assert _np.isfinite(p).all()
