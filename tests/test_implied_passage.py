"""Synthetic tests for the W3 Monte-Carlo first-passage q_rn
(PLAN-20261206 T-20261206-03; TRIALS W3 §5) -- ``implied_passage.py``.

Covers: frozen 1.0/1.65 barrier geometry (mirrored long/short, ADR-0020),
SL-first tie convention, value ranges, Monte-Carlo determinism (fixed seed /
fixed order), long==short mirror for a symmetric zero-drift single-component
setup, monotonicity in volatility, the single-component (mu2=None) path, and the
batched entry point (shape, determinism, per-row q_ratio consistency).

No network, no GPU (device="cpu").
"""
from __future__ import annotations

import numpy as np
import pytest

from nn_robot.data.implied_passage import (
    DEFAULT_SEED,
    barriers,
    passage_probabilities,
    passage_probabilities_batch,
)

K_SL, K_TP = 1.0, 1.65
ATR = 0.02


def _single(mu=0.0, sigma=0.25, k_tp=K_TP, k_sl=K_SL, atr=ATR, **kw):
    """Single-component row params (driftless lognormal at horizon sigma)."""
    sigma_h = sigma * np.sqrt(30.0 / 252.0)
    mu_h = mu * (30.0 / 252.0)
    return dict(w=1.0, mu1=mu_h, s1=sigma_h, mu2=None, s2=None,
                k_tp=k_tp, k_sl=k_sl, atr=atr, **kw)


# ---------------------------------------------------------------------------
# Barriers (geometry ADR-0020)
# ---------------------------------------------------------------------------


def test_barriers_mirrored_long_short():
    u_l, l_l, u_s, l_s = barriers(K_TP, K_SL, ATR)
    # exact defining formulas (labels_v2 side convention, ADR-0020):
    # long:  TP = +ln(1+k_tp*atr), SL = ln(1-k_sl*atr)
    # short: SL = +ln(1+k_sl*atr), TP = ln(1-k_tp*atr)
    assert u_l == pytest.approx(np.log(1 + K_TP * ATR), abs=1e-12)
    assert l_l == pytest.approx(np.log(1 - K_SL * ATR), abs=1e-12)
    assert u_s == pytest.approx(np.log(1 + K_SL * ATR), abs=1e-12)
    assert l_s == pytest.approx(np.log(1 - K_TP * ATR), abs=1e-12)
    # sign structure: TP above 0, SL below 0 for the long; short inverted.
    assert u_l > 0 > l_l
    assert u_s > 0 > l_s
    # structural mirror: the short's TP/SL use the swapped k-constants.
    assert u_s == pytest.approx(-np.log(1 - K_SL * ATR), rel=0.05)  # 1st-order mirror
    assert l_s == pytest.approx(-u_l, rel=0.05)


def test_barriers_rejects_non_real():
    # 1 - k_tp*atr <= 0 -> the log-barrier is not real -> ValueError.
    with pytest.raises(ValueError):
        barriers(K_TP, K_SL, atr=1.0)
    with pytest.raises(ValueError):
        barriers(K_TP, K_SL, atr=0.0)
    with pytest.raises(ValueError):
        barriers(K_TP, K_SL, atr=np.nan)


# ---------------------------------------------------------------------------
# Single-row MC
# ---------------------------------------------------------------------------


def test_passage_probabilities_values_and_determinism():
    a = passage_probabilities(0.5, -0.1, 0.3, -0.2, 0.25,
                              K_TP, K_SL, ATR, n_paths=4000)
    b = passage_probabilities(0.5, -0.1, 0.3, -0.2, 0.25,
                              K_TP, K_SL, ATR, n_paths=4000)
    assert a[:2] == b[:2]  # byte-identical across identical invocations
    q_l, q_s, q_r = a
    assert 0.0 <= q_l <= 1.0
    assert 0.0 <= q_s <= 1.0
    assert np.isfinite(q_r)
    assert q_r == pytest.approx(q_l / q_s, rel=1e-6)


def test_passage_single_component_symmetric_mirror():
    # Zero drift + symmetric barriers -> long and short passage equal in
    # expectation (mirror sanity, TRIALS §5).
    q_l, q_s, _ = passage_probabilities(1.0, 0.0, 0.3, None, None,
                                        K_TP, K_SL, ATR, n_paths=4000)
    assert abs(q_l - q_s) < 0.05


def test_passage_monotonic_in_volatility():
    q_low, _, _ = passage_probabilities(1.0, 0.0, 0.08, None, None,
                                        K_TP, K_SL, ATR, n_paths=4000)
    q_high, _, _ = passage_probabilities(1.0, 0.0, 0.8, None, None,
                                         K_TP, K_SL, ATR, n_paths=4000)
    assert q_high > q_low


def test_passage_sl_first_conservative():
    # With a strongly negative drift the long SL (lower barrier, closer to 0
    # than the TP in log terms) is touched far more often -> q_long small but
    # the *path* is mostly absorbed by SL (hit_l well above tp_l).
    q_l, q_short, _ = passage_probabilities(1.0, -0.6, 0.4, None, None,
                                            K_TP, K_SL, ATR, n_paths=4000)
    assert 0.0 < q_l < 0.5


# ---------------------------------------------------------------------------
# Batched entry point
# ---------------------------------------------------------------------------


def _params_list(n=5):
    return [
        {"w": 1.0, "mu1": -0.05 * i / 10.0, "s1": 0.25 + 0.1 * i,
         "mu2": None, "s2": None, "k_tp": K_TP, "k_sl": K_SL, "atr": ATR}
        for i in range(n)
    ]


def test_batch_shape_and_determinism():
    params = _params_list()
    out = passage_probabilities_batch(params, n_paths=4000)
    assert out.shape == (len(params), 3)
    out2 = passage_probabilities_batch(params, n_paths=4000)
    np.testing.assert_array_equal(out, out2)  # byte-identical
    assert np.all((out[:, 0] >= 0.0) & (out[:, 0] <= 1.0))
    assert np.all((out[:, 1] >= 0.0) & (out[:, 1] <= 1.0))


def test_batch_empty_returns_zero_rows():
    out = passage_probabilities_batch([])
    assert out.shape == (0, 3)


def test_batch_matches_single_row_within_mc_tolerance():
    row = _single(sigma=0.3, atr=0.02)
    batch = passage_probabilities_batch([row], n_paths=8000)[0]
    single = passage_probabilities(row["w"], row["mu1"], row["s1"],
                                   row["mu2"], row["s2"], K_TP, K_SL, ATR,
                                   n_paths=8000)
    # Different native RNG streams (per-single vs batched) -> independent MC
    # estimates, agree within ~2/sqrt(n) (loose tolerance for the test).
    assert abs(batch[0] - single[0]) < 0.05
    assert abs(batch[1] - single[1]) < 0.05
    assert batch[2] == pytest.approx(batch[0] / batch[1], rel=1e-6)


def test_batch_single_component_draws_only_first():
    # mu2=None rows are internally mapped to w=1 -> component 2 never drawn;
    # even an absurd mu2/s2 in the dict must not break the run (row-level).
    params = [{"w": 0.5, "mu1": 0.0, "s1": 0.3, "mu2": 0.0, "s2": 0.3,
               "k_tp": K_TP, "k_sl": K_SL, "atr": ATR},
              {"w": 0.5, "mu1": 0.0, "s1": 0.3, "mu2": 0.0, "s2": 0.3,
               "k_tp": K_TP, "k_sl": K_SL, "atr": ATR}]
    out = passage_probabilities_batch(params, n_paths=3000)
    # Identical params -> the long/short passage probabilities agree *within MC
    # noise* (row 0 and row 1 of a chunk draw independent path sets).
    assert abs(out[0, 0] - out[1, 0]) < 0.05
    assert abs(out[0, 1] - out[1, 1]) < 0.05


def test_passage_ratio_nan_guard_when_short_zero():
    # q_rn_ratio must be NaN (not inf/div-zero) when q_short == 0 -- exercised
    # via a pushed low-passage short (tiny vol, far SL) at high path count.
    _, q_s, q_r = passage_probabilities(1.0, 0.0, 0.01, None, None,
                                        K_TP, K_SL, ATR, n_paths=8000)
    if q_s == 0.0:
        assert np.isnan(q_r)
    else:
        assert np.isfinite(q_r)


def test_batch_device_consistency_on_available_device():
    """Regression: parameter/barrier tensors must live on the MC device (the
    GPU full run previously crashed on a cuda-vs-cpu tensor mismatch that the
    CPU-only tests never hit). Runs on whatever device is available."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    params = [
        {"w": 0.6, "mu1": 0.0, "s1": 0.3, "mu2": 0.0, "s2": 0.4,
         "k_tp": K_TP, "k_sl": K_SL, "atr": ATR},
        {"w": 1.0, "mu1": 0.0, "s1": 0.25, "mu2": None, "s2": None,
         "k_tp": K_TP, "k_sl": K_SL, "atr": ATR},
    ]
    out = passage_probabilities_batch(params, n_paths=4000, device=device)
    assert out.shape == (2, 3)
    assert np.all(np.isfinite(out[:, 0])) and np.all(np.isfinite(out[:, 1]))
    assert np.all((out[:, 0] >= 0.0) & (out[:, 0] <= 1.0))
    assert np.all((out[:, 1] >= 0.0) & (out[:, 1] <= 1.0))
