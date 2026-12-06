"""Implied first-passage probabilities under the fitted RND -- W3 ``q_rn``
(PLAN-20261206 T-20261206-03, method pre-registered in
``docs/experiments/TRIALS.md``).

Monte-Carlo (torch; GPU in the full CLI run, CPU in tests) of the probability
that the log-price touches the take-profit barrier before the stop-loss barrier
within ``horizon_days`` trading days, under the fitted 2-lognormal RND:

- per-step log-return = component mixture: component ``i`` day-drift
  ``mu_i*delta`` and day-vol ``sigma_i*sqrt(delta)`` with ``delta=1/252``;
  each trading day is split into ``substeps_per_day`` substeps (drift and
  variance scale linearly in tick time), ``horizon_days=30``;
- barriers from the frozen geometry 1.0/1.65 (ADR-0020) and F4 ``atr_pct``
  (PIT <= D-1):

  * long    TP ``u=ln(1+k_tp*atr)``  SL ``l=ln(1-k_sl*atr)``
  * short   SL ``u=ln(1+k_sl*atr)``  TP ``l=ln(1-k_tp*atr)``  (mirrored, the
    same convention as ``labels_v2`` short geometry)

- SL-first on a simultaneous touch within a substep (ADR-0002, conservative):
  for long the lower (SL) barrier wins a tie, for short the upper (SL) barrier
  wins a tie.

Determinism: ``torch.Generator(seed=DEFAULT_SEED)``; for every path the same
fixed draw order (per step: component uniform then standard normal); fixed
chunk ordering in the batched entry point -> repeat runs on the same device
produce byte-identical passage estimates.

``passage_probabilities`` evaluates long and short obstacles on the SAME path
ensemble (one underlying price process), so ``q_rn_long`` and ``q_rn_short``
are consistent for ``q_rn_ratio``.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover - torch is a hard dep; keep import-safe
    torch = None  # type: ignore[assignment]

# TRIALS T-20261206-03 fixed MC parameters.
DEFAULT_SEED = 20261206
DAY_FRACTION = 1.0 / 252.0
DEFAULT_HORIZON = 30
DEFAULT_SUBSTEPS = 4
DEFAULT_N_PATHS = 20000
SMOKE_N_PATHS = 2000

# Default frozen geometry (ADR-0020): k_sl=1.00, k_tp=1.65, H=30.
K_SL_DEFAULT = 1.0
K_TP_DEFAULT = 1.65

# Batch chunk size for the CLI full run (bounded GPU memory, fixed at build
# time so the RNG stream is reproducible across identical invocations).
BATCH_CHUNK = 512


def barriers(k_tp: float, k_sl: float, atr: float) -> tuple[float, float, float, float]:
    """Return ``(u_long, l_long, u_short, l_short)`` log barriers.

    Raises ValueError when the barriers are not real (``1 - k*atr <= 0``).
    """
    if not (math.isfinite(atr) and atr > 0.0 and math.isfinite(k_tp)
            and math.isfinite(k_sl) and k_tp > 0 and k_sl > 0):
        raise ValueError(f"invalid barrier inputs k_tp={k_tp} k_sl={k_sl} atr={atr}")
    if k_sl * atr >= 1.0 or k_tp * atr >= 1.0:
        raise ValueError(
            f"barrier not real: k_sl*atr={k_sl * atr:.4f} k_tp*atr={k_tp * atr:.4f}")
    u_long = math.log(1.0 + k_tp * atr)
    l_long = math.log(1.0 - k_sl * atr)
    u_short = math.log(1.0 + k_sl * atr)     # short SL (price up)
    l_short = math.log(1.0 - k_tp * atr)     # short TP (price down)
    return u_long, l_long, u_short, l_short


def passage_probabilities(
    w: float,
    mu1: float,
    s1: float,
    mu2: float | None,
    s2: float | None,
    k_tp: float,
    k_sl: float,
    atr: float,
    *,
    n_paths: int = DEFAULT_N_PATHS,
    horizon_days: int = DEFAULT_HORIZON,
    substeps_per_day: int = DEFAULT_SUBSTEPS,
    device: str = "cpu",
    seed: int = DEFAULT_SEED,
    generator: Any | None = None,
) -> tuple[float, float, float]:
    """Passage probabilities for one (asset, obs-day) surface.

    ``w/mu1/s1`` define the first component and ``mu2/s2`` the second
    (``mu2=None`` -> single-component, w=1). Single-component rows pass a
    ``SurfaceResult`` with ``mode='single_lognormal'`` (w=1, mu2/s2 unused).
    Returns ``(q_long, q_short, q_ratio)``; ``q_ratio`` is NaN when
    ``q_short == 0``.
    """
    if torch is None or generator is None:
        gen = None
    else:
        gen = generator
    if gen is None:
        gen = torch.Generator(device=device).manual_seed(int(seed))
    n_steps = int(horizon_days) * int(substeps_per_day)
    drift = DAY_FRACTION / float(substeps_per_day)
    sd = math.sqrt(drift)

    u_l, l_l, u_s, l_s = barriers(k_tp, k_sl, atr)
    x = torch.zeros(int(n_paths), dtype=torch.float32, device=device)
    hit_l = torch.zeros(int(n_paths), dtype=torch.bool, device=device)
    hit_s = torch.zeros(int(n_paths), dtype=torch.bool, device=device)
    tp_l = torch.zeros(int(n_paths), dtype=torch.bool, device=device)
    tp_s = torch.zeros(int(n_paths), dtype=torch.bool, device=device)

    w1 = float(w) if mu2 is not None else 1.0
    if mu2 is None or s2 is None:
        mu1b, s1b = float(mu1), float(s1)
        mu2b, s2b = 0.0, 0.0
    else:
        mu1b, s1b = float(mu1), float(s1)
        mu2b, s2b = float(mu2), float(s2)

    for _ in range(n_steps):
        c = torch.rand(int(n_paths), generator=gen, device=device)
        e = torch.randn(int(n_paths), generator=gen, device=device)
        first = mu1b * drift + s1b * sd * e
        z = torch.where(c < w1, first, mu2b * drift + s2b * sd * e)
        x = x + z

        active_l = ~hit_l
        tp_hit = active_l & (x >= u_l)
        sl_hit = active_l & (x <= l_l)
        # SL-first on a simultaneous touch (long: lower barrier).
        tp_l |= tp_hit & ~sl_hit
        hit_l |= tp_hit | sl_hit

        active_s = ~hit_s
        sl_hit_s = active_s & (x >= u_s)
        tp_hit_s = active_s & (x <= l_s)
        # short SL is the upper barrier -> SL wins the tie.
        tp_s |= tp_hit_s & ~sl_hit_s
        hit_s |= sl_hit_s | tp_hit_s

    q_long = float(tp_l.float().mean())
    q_short = float(tp_s.float().mean())
    q_ratio = q_long / q_short if q_short > 0.0 else math.nan
    return q_long, q_short, q_ratio


def _torch_float64(x: Any, device: str = "cpu") -> "torch.Tensor":
    if torch is None:
        raise RuntimeError("torch is not importable")
    return torch.as_tensor(x, dtype=torch.float32, device=device)


def passage_probabilities_batch(
    params: Sequence[dict[str, Any]],
    *,
    n_paths: int = DEFAULT_N_PATHS,
    horizon_days: int = DEFAULT_HORIZON,
    substeps_per_day: int = DEFAULT_SUBSTEPS,
    device: str = "cpu",
    seed: int = DEFAULT_SEED,
    chunk: int = BATCH_CHUNK,
) -> np.ndarray:
    """Vectorized batch passage for many (asset, day) surfaces.

    ``params`` : list of dicts with keys ``w, mu1, s1, mu2, s2, k_tp, k_sl,
    atr`` (``mu2=None``/``s2=None`` -> single-component rows, internally mapped
    to ``w=1, mu2=0, s2=0`` so only the first component is drawn). Rows are
    processed in the given order in fixed-size chunks with one shared,
    seed-fixed Generator -> deterministic across identical invocations on the
    same device.

    Returns float64 numpy array ``(n, 3)``: ``[q_long, q_short, q_ratio]``.
    """
    if torch is None:
        raise RuntimeError("torch is not importable")
    if not params:
        return np.zeros((0, 3), dtype=np.float64)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    n_steps = int(horizon_days) * int(substeps_per_day)
    drift = DAY_FRACTION / float(substeps_per_day)
    sd = math.sqrt(drift)

    w = [float(p["w"]) for p in params]
    mu1 = [float(p["mu1"]) for p in params]
    s1 = [float(p["s1"]) for p in params]
    mu2 = [0.0 if p.get("mu2") is None else float(p["mu2"]) for p in params]
    s2 = [0.0 if p.get("s2") is None else float(p["s2"]) for p in params]
    # single-component rows never draw component 2: force w=1 where mu2 is None.
    single = [p.get("mu2") is None for p in params]
    w = [1.0 if sv else wv for sv, wv in zip(single, w)]

    w_t = _torch_float64(w, device)
    mu1_t = _torch_float64(mu1, device)
    s1_t = _torch_float64(s1, device)
    mu2_t = _torch_float64(mu2, device)
    s2_t = _torch_float64(s2, device)

    brs = [barriers(float(p["k_tp"]), float(p["k_sl"]), float(p["atr"]))
           for p in params]
    u_l = _torch_float64([b[0] for b in brs], device)
    l_l = _torch_float64([b[1] for b in brs], device)
    u_s = _torch_float64([b[2] for b in brs], device)
    l_s = _torch_float64([b[3] for b in brs], device)

    n = len(params)
    out = np.empty((n, 3), dtype=np.float64)
    for start in range(0, n, max(1, int(chunk))):
        sl = slice(start, min(start + int(chunk), n))
        n_slice = sl.stop - sl.start
        x = torch.zeros((n_slice, int(n_paths)), dtype=torch.float32, device=device)
        hit_l = torch.zeros((n_slice, int(n_paths)), dtype=torch.bool, device=device)
        hit_s = torch.zeros((n_slice, int(n_paths)), dtype=torch.bool, device=device)
        tp_l = torch.zeros((n_slice, int(n_paths)), dtype=torch.bool, device=device)
        tp_s = torch.zeros((n_slice, int(n_paths)), dtype=torch.bool, device=device)

        wc = w_t[sl].unsqueeze(1)
        mu1c = mu1_t[sl].unsqueeze(1)
        s1c = s1_t[sl].unsqueeze(1)
        mu2c = mu2_t[sl].unsqueeze(1)
        s2c = s2_t[sl].unsqueeze(1)
        ul = u_l[sl].unsqueeze(1)
        ll = l_l[sl].unsqueeze(1)
        us = u_s[sl].unsqueeze(1)
        ls = l_s[sl].unsqueeze(1)

        for _ in range(n_steps):
            c = torch.rand((n_slice, int(n_paths)), generator=gen, device=device)
            e = torch.randn((n_slice, int(n_paths)), generator=gen, device=device)
            first = mu1c * drift + s1c * sd * e
            z = torch.where(c < wc, first, mu2c * drift + s2c * sd * e)
            x = x + z

            active_l = ~hit_l
            tp_hit = active_l & (x >= ul)
            sl_hit = active_l & (x <= ll)
            tp_l |= tp_hit & ~sl_hit
            hit_l |= tp_hit | sl_hit

            active_s = ~hit_s
            sl_hit_s = active_s & (x >= us)
            tp_hit_s = active_s & (x <= ls)
            tp_s |= tp_hit_s & ~sl_hit_s
            hit_s |= sl_hit_s | tp_hit_s

        ql = tp_l.float().mean(dim=1).cpu().numpy()
        qs = tp_s.float().mean(dim=1).cpu().numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            qr = np.where(qs > 0.0, ql / qs, np.nan)
        out[sl, 0] = ql
        out[sl, 1] = qs
        out[sl, 2] = qr
    return out


__all__ = [
    "DEFAULT_SEED", "DAY_FRACTION", "DEFAULT_HORIZON", "DEFAULT_SUBSTEPS",
    "DEFAULT_N_PATHS", "SMOKE_N_PATHS", "K_SL_DEFAULT", "K_TP_DEFAULT",
    "BATCH_CHUNK", "barriers", "passage_probabilities",
    "passage_probabilities_batch",
]
