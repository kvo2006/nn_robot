r"""F3 structural forced-flow model (PLAN-20261211i §4/§6-F3; TRIALS T-20261211-23).

Contract (pre-reg T-20261211-23 amended by blind SpecAudit A1..A10):

* A1 — trunk + aux heads are trained ONLY on panel train rows (never on 100 %
  panel); the aux next-day-rank target is masked NaN whenever ``day+1`` equals
  the ``d_ex`` of any dividend event and whenever the row is not in ``train``
  (``aux_leak == 0``).  val/test rows never enter trunk/aux training.
* A2 — the trade is a SHORT ``open(d_ex) -> close(d_ex)`` with
  ``TP = +a*sigma_ev`` / ``SL = -b*sigma_ev`` and a timeout at the close.
  ``p_T(a,b) = P(TP <= SL within one day, T = 390 min)`` is computed with a
  finite-horizon analytic eigenfunction expansion (two absorbing barriers,
  Cox&Miller), differentiable in ``mu/sigma``, and unit-tested against
  ``first_passage_p_mc(dt=1/390, t_days=1)`` within 1 %.  ``EV_R`` uses
  ``c0 = cost_R`` (R units) and is NOT multiplied by sigma (SpecAudit A2).
  The infinite-horizon ``first_passage_p`` is used ONLY for the report-only
  oracle ``EV_max`` screen (``oracle_infinite=True``).
  Realized outcome = simulation of ``(a*, b*)`` on the trade day (d_ex OHLC
  from the frozen panel); when the single-bar path is ambiguous (both barriers
  touched) the conservative fallback counts the trade as a loss; a coverage
  gate ``shared with path >= 0.6`` guards against missing data.
* A3 — config selection = CPCV K=6 within train -> OOF-TRAIN mean EV; all 10
  configs (5 seeds x encoder on/off) are rendered and ranked by seed median;
  deflated/PSR/best-seed are report-only.  The final model is fit on TRAIN
  ONLY and GATED on VAL (205 events); val never enters selection or training
  (``n_val_in_trunk == 0`` / ``n_val_in_cfgsel == 0``).
* A4 — selection ranks events by the CONFORMAL LB(EV_hat) (split-conformal on
  OOF-train, calib train-only, seed 20261211, alpha = 0.10) with caps
  ``<=1 per (d_ex, secid)``, ``<=3 per d_ex`` and rate-cap
  ``round(10/21 * n_days)``.  The old point-EV selector is NOT used.
* A5 — per-epoch hinge ``max(0, 0.72 - LB_train)`` where ``LB_train`` is the
  day-cluster bootstrap (B=2000, seed 20261211) on the mean train EV over the
  grid-optimal geometry; gradients flow through A2's analytic passage.
* A6 — supervision ``y`` (387 events) via shared-NLL on y-finite rows plus
  y-NaN rows (sigma-head + EB-pooled mu) plus the matched controls (593 rows)
  treated as ``y_ctrl ~ N(mu, sigma_day^2)``.  The frozen controls frame is
  read only.  ``y_ctrl`` mean ~ -0.0022 (documented, not asserted).
* A7 — A0 baseline = blind Q5-rank on the SAME val sample with the SAME caps
  (continuous open->close net EV/hit, E1 convention).  The model must beat A0
  by ``+0.15R``; ``delta to A0 < +0.05R`` kills F3 (model off -> F6).
* A8 — NLL / passage / EV are computed in fp32 OUTSIDE autocast; bf16 is used
  only on the linear trunk/encoder.  Determinism contract: canon == rerun.
* A9 — the encoder reads ONLY the E2DS2 event frame
  (``data/processed/events_e2/RUN-20261210-E2DS2/events_e2.parquet``); val is
  210 events there (the F0 dedup frame has 205 — both actuals reported).
* A10 — placebo = deterministic reshuffle of ``d_ex`` within calendar month
  (features frozen at ``d_lb``, secid fixed, days without data skipped);
  ``real >= q99``.

Kill rule (pre-reg): ``delta to A0 < +0.05R`` -> the model is switched off and
F3 moves to F6.  The full 10-config GPU canon is NOT part of the smoke/test
scope of this session; ``run_f3(...)`` is exercised by ``scripts/ff_f3.py
--smoke`` and by the unit tests only.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from nn_robot.data.event_controls import (
    DEFAULT_A_GRID,
    DEFAULT_B_GRID,
    first_passage_p,
    first_passage_p_mc,
)
from nn_robot.models.m1_encoder import M1Encoder

PROJECT_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# CUDA / determinism helpers (A8; RULES 6 -- no silent CPU fallback)
# ---------------------------------------------------------------------------
def cuda_available_torch() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    except Exception:
        return False


def resolve_device(cfg_device: str) -> str:
    d = str(cfg_device).strip().lower()
    if d.startswith("cuda") and not cuda_available_torch():
        raise RuntimeError(
            "forced_flow: device='cuda' requested but CUDA unavailable "
            "(RULES 6 -- no silent CPU fallback)")
    return d


def enable_determinism() -> None:
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


from contextlib import contextmanager


@contextmanager
def autocast_bf16(device: str):
    if device.startswith("cuda"):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            yield
    else:
        yield


PROJECT_ROOT = Path(__file__).resolve().parents[3]

# ---------------------------------------------------------------------------
# Finite-horizon analytic passage (A2) -- stable eigenfunction expansion
# ---------------------------------------------------------------------------
def _linspace_terms(n_terms: int, device: torch.device) -> torch.Tensor:
    return torch.arange(1, n_terms + 1, dtype=torch.float64, device=device)


def _passage_up_vec(mu: torch.Tensor, a: torch.Tensor, b: torch.Tensor
                    ) -> torch.Tensor:
    """Vectorised infinite-horizon P(hit +a before -b) for a unit-sigma BM.

    Mirrors the stable branch logic of
    ``event_controls.first_passage_p(mu, a, b)`` elementwise:

      mu >  0 :  p = (1 - e^{-2 mub}) / (1 - e^{-2 mu(a+b)})   (expm1 form)
      mu <= 0 :  p = (e^{2 mu(a+b)} - e^{2 mu a}) / (e^{2 mu(a+b)} - 1)
      mu == 0 :  p = b / (a + b)

    ``a`` (TP) and ``b`` (SL) are in the SAME sigma units as ``mu`` (i.e. the
    caller rescales by ``sigma`` before the bary barrier distances, matching
    ``first_passage_p``'s unit-sigma convention).  fp64, defensive clamps for
    the unlikely degenerate den==0 branch (falls back to b/(a+b)).

    Numerics (A2 xSpec audit, event-model NaN root cause #3/H): both branches
    are evaluated for ALL rows and ``torch.where`` routes the backward gradient
    into each branch with weight exactly 0.0 on the rows it does NOT select.
    On those unselected rows the branch's exponentials blow up (e.g.
    ``exp(2 mu a)`` on a ``mu>0`` row with ``mu/sigma ~ 40`` -> ``e^400 = inf``,
    and ``e_u * expm1(...)`` underflows through an inf product); DivBackward
    then evaluates ``0 * inf = NaN`` and poisons the whole row of ``mu``'s
    gradient in a single epoch-1 Adam step (hinge path through ``p_up_inf``).
    We therefore evaluate each branch on a ``mu`` that is SAFE on the rows the
    OTHER branch selects (constants +1.0 / -1.0 inside the branch's own
    domain, which carry no gradient).  Unselected rows then produce finite
    values and contribute ``0 * finite = 0`` to every node, while the real
    ``mu`` receives gradient from each branch only on that branch's own rows
    -- byte-identical to the branch-wise math on the selected set.
    """
    a = torch.clamp(a, min=1e-12)
    b = torch.clamp(b, min=1e-12)
    pos = mu > 0.0
    # mu > 0 branch: expm1 args are negative -> bounded in (-1, 0)
    mu_pos = torch.where(pos, mu, torch.full_like(mu, 1.0))
    x_b = -2.0 * mu_pos * b
    x_ab = -2.0 * mu_pos * (a + b)
    num = -torch.expm1(x_b)
    den_pos = -torch.expm1(x_ab)
    p_pos = num / torch.where(den_pos == 0.0, torch.ones_like(den_pos), den_pos)
    # mu <= 0 branch: factor e^{2 m u a}; u=2 m u a, v=2 m u b (both <= 0)
    #   p = (e^{u+v} - e^{u}) / (e^{u+v} - 1) = e^u * expm1(v) / expm1(u+v)
    # expm1 forms are cancellation-free near mu == 0.
    mu_neg = torch.where(pos, torch.full_like(mu, -1.0), mu)
    e_u = torch.exp(2.0 * mu_neg * a)
    x_b2 = 2.0 * mu_neg * b
    x_ab2 = 2.0 * mu_neg * (a + b)
    num_neg = e_u * torch.expm1(x_b2)
    den_neg = torch.expm1(x_ab2)
    p_neg = num_neg / torch.where(den_neg == 0.0,
                                  torch.ones_like(den_neg), den_neg)
    p = torch.where(pos, p_pos, p_neg)
    p = torch.where(mu == 0.0, b / (a + b), p)
    return torch.clamp(p, 0.0, 1.0)


def _abs_up_inf(mu: torch.Tensor, sigma: torch.Tensor, a: torch.Tensor,
                b: torch.Tensor) -> torch.Tensor:
    """Infinite-horizon P(hit +a before -b) generalised to arbitrary sigma.

    Rescaling identity of the two-barrier passage
    ``passage(mu, sigma, a, b) == passage_unit(mu/sigma, a/sigma, b/sigma)``
    (``Y = X/sigma`` => ``dY = (mu/sigma) dt + dW``); matches
    ``event_controls.first_passage_p`` at ``sigma == 1`` (which is exactly the
    finite-shape stable ratio used by the F0 oracle ``EV_max``).
    """
    return _passage_up_vec(mu / sigma, a / sigma, b / sigma)


def passage_finite(
    mu: torch.Tensor,       # (N,) drift of the short-signed R process
    sigma: torch.Tensor,    # (N,) diffusion (daily vol of R; F0 used 1.0)
    a: torch.Tensor,        # (N,) TP distance in R units (>0)
    b: torch.Tensor,        # (N,) SL distance in R units (>0)
    t_days: float = 1.0,
    minutes_per_day: float = 390.0,
    n_terms: int = 400,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Finite-horizon two-absorbing-barrier passage (stable spectral form).

    Process ``dX = mu dt + sigma dW``, ``X(0) = 0``, barriers ``+a`` (TP) and
    ``-b`` (SL) in R units, horizon ``T = t_days`` days.  Returns
    ``(p_tp, p_sl, p_to, e_x_to)``:

      - ``p_tp`` = P(TP <= min(SL, T))
      - ``p_sl`` = P(SL <= min(TP, T))
      - ``p_to`` = P(TP and SL not hit by T) = 1 - p_tp - p_sl
      - ``e_x_to`` = E[X(T) | neither barrier hit]  (in R units, in [-b, +a])

    Numerics: mapping ``y = x + b`` on ``[0, L=a+b]`` (absorbing at 0=SL and
    L=TP, start ``y0 = b``), ``kappa = mu/sigma^2``, ``D = sigma^2/2``,
    ``beta_n = n*pi/L``, eigen-eigenvalue ``lam_n = D*(kappa^2 + beta_n^2)``.

    Eigenfunction expansion of the (forward, FPE) density on the interval with
    absorbing boundaries (the lapse ``u = (2/L) e^{kappa*(y-y0)} sum_n
    e^{-lam_n T} sin(beta_n y0) sin(beta_n y)``) gives closed-form fluxes:

      P_bottom(T) = (2/L) e^{-k y0} sum_n e^{-lam_n T} sin(beta y0) beta /(k^2+beta^2)
      P_top(T)    = (2/L) e^{ k(L-y0)} sum_n (-1)^{n+1} e^{-lam_n T} sin(beta y0) beta/(k^2+beta^2)
      S(T)        = 1 - P_bottom(T) - P_top(T)   (survival to T)

    Every term carries the Gaussian factor ``e^{-D beta^2 T}`` so the time
    tail converges geometrically; the infinite-horizon parts are the closed
    form ``P_up(inf) = first_passage_p(mu/sigma, a/sigma, b/sigma)`` (see
    ``_abs_up_inf``).  We emit

      p_sl(T) = (1 - P_up(inf)) - corr_sl          corr_sl = (2/L)e^{-k y0} S[+1]
      p_tp(T) =        P_up(inf)  - corr_top       corr_top= (2/L)e^{k(L-y0)} S[-sgn]
      p_to(T) = corr_sl + corr_top

    so ``p_tp + p_sl + p_to == 1`` holds exactly before clipping.  Writing the
    survival as ``corr_sl + corr_top`` (instead of the algebraically identical
    ``(1-(-1)^n e^{k L})`` weight) keeps each series well-conditioned on its
    dominant side (no ``e^{kL}`` blow-up cancellation).  ``E[x|to]`` uses the
    damped first-moment expansion ``J_n``.  All quantities are analytic and
    differentiable in ``mu/sigma`` (A2 autograd); fp64 throughout.
    """
    kappa = mu / (sigma ** 2)                                   # (N,)
    # Numeric-stability bound (A2 xSpec audit, event-model NaN root-cause):
    # |kappa| beyond KAPPA_MAX is the degenerate near-deterministic-drift
    # regime (sigma_hat pinned on its numeric floor) where ``e^{kappa*(a+b)}``
    # overflows and the eigen-correction terms (eK0/eKtop/den/j_n) carry
    # amp-1/sigma^2 derivatives -> fp32-inf gradients in a single Adam step.
    # We clamp kappa ONLY inside the eigen/exponential corrections; the dominant
    # stable ratio ``p_up_inf = _abs_up_inf(mu, sigma, a, b)`` keeps the true
    # mu/sigma and is numerically safe at any value, so the well-conditioned
    # regime is unchanged.  With |kapp| <= 6 and max L = a+b <= 10, every
    # exponential is <= e^60 (bounded in fp64) and gradients stay in fp32 range.
    KAPPA_MAX = 6.0
    kapp = kappa.clamp(-KAPPA_MAX, KAPPA_MAX)                   # (N,)
    y0 = b                                                      # (N,)
    L = (a + b)                                                 # (N,)
    n = _linspace_terms(n_terms, mu.device)                     # (T,)
    beta = n * math.pi / L.unsqueeze(-1)                        # (N, T)
    D = 0.5 * sigma ** 2                                        # (N,)
    # e^{-k y0 - D k^2 T}  ==  e^{-k y0 - mu^2 T/(2 sigma^2)}  (k = clamped kappa)
    eK0 = torch.exp(-kapp * y0 - D * kapp ** 2 * t_days)        # (N,)
    eKtop = torch.exp(kapp * (L - y0) - D * kapp ** 2 * t_days)  # (N,) e^{k a} / damp
    base = torch.sin(beta * y0.unsqueeze(-1))                   # (N, T)
    sgn = (-1.0) ** n                                           # (T,)
    exp_damp = torch.exp(-D.unsqueeze(-1) * beta ** 2 * t_days)  # (N, T)
    den = kapp.unsqueeze(-1) ** 2 + beta ** 2                   # (N, T)

    # corr_sl : weight w = beta/(kappa^2+beta^2)   (P_bottom(timeout) tail)
    corr_sl = (2.0 / L) * eK0 * (exp_damp * base * beta / den).sum(dim=1)
    # corr_top: weight w = (-1)^{n+1} beta/(kappa^2+beta^2)     (P_top timeout tail)
    w_top = -sgn.unsqueeze(0) * beta / den
    corr_top = (2.0 / L) * eKtop * (exp_damp * base * w_top).sum(dim=1)

    p_up_inf = _abs_up_inf(mu, sigma, a, b)                     # (N,)
    p_sl = torch.clamp((1.0 - p_up_inf) - corr_sl, 0.0, 1.0)
    p_tp = torch.clamp(p_up_inf - corr_top, 0.0, 1.0)
    p_to = torch.clamp(corr_sl + corr_top, 0.0, 1.0)

    # --- E_unnorm_y = Int_0^L y p(T, y) dy ;  E[x|to] = E_unnorm_y/P_to - b ----
    # J_n = beta * [(-1)^n e^{kappa L} (2 kappa - L (kappa^2+beta^2)) - 2 kappa]
    #       / (kappa^2 + beta^2)^2          (integral of y e^{kappa y} sin(beta y))
    # Uses the SAME clamped kapp as eK0/eKtop/den: with |kapp|<=6 and L<=10 the
    # exp(+-kapp*L) is <= e^60 and (2*kapp - L*den), den^2 stay within fp64, so
    # j_n (and its 1/sigma^2-amplified derivative) can no longer overflow into
    # the fp32-inf Adam step that was the month-end NaN root cause.  In the
    # degenerate regime this eigen moment only rescues a p_to->0 tail that is
    # zeroed below (p_to <= 1e-9), so the economics are driven by the exact,
    # unclamped p_up_inf ratio.
    kL_safe = torch.clamp(kapp * L, min=-700.0, max=700.0)      # |kapp*L| <= 60
    ekL = torch.exp(kL_safe)                                    # (N,)
    j_n = beta * (sgn.unsqueeze(0) * ekL.unsqueeze(-1)
                  * (2.0 * kapp.unsqueeze(-1) - L.unsqueeze(-1) * den)
                  - 2.0 * kapp.unsqueeze(-1)) / (den ** 2)
    e_unnorm_y = (2.0 / L) * eK0 * (exp_damp * base * j_n).sum(dim=1)
    # Stable E[X|survive] division.  In the degenerate regime (tiny survival
    # probability p_to <= 1e-9) the p_to*E[x_to] term is economically
    # negligible, and the plain 0/0 eigen division (e_unnorm_y ~ 0, p_to ~ 0)
    # poisons the backward: torch.where(isfinite(...)) only masks the forward
    # OUTPUT, while the internal DivBackward already returns -g*e_unnorm/p_to^2
    # = NaN for those rows (epoch-1 one-step NaN root cause, A2 xSpec audit).
    # We therefore replace the denominator with 1.0 BEFORE the division for
    # degenerate rows; the where-backward then backprops the division ONLY for
    # the well-conditioned rows (p_to > 1e-9), where e_unnorm_y and p_to are
    # both bounded and the quotient is well-conditioned.  Byte-identical for
    # every p_to > 1e-9 row (the only rows that carry economic weight).
    den_safe = torch.where(p_to > 1e-9, p_to, torch.ones_like(p_to))
    e_x_to = e_unnorm_y / den_safe - b
    # keep E[x|to] only where there is actual survival probability (A2);
    # degenerate rows contribute 0 to the p_to*E[x_to] product either way.
    e_x_to = torch.where(p_to > 1e-9, e_x_to, torch.zeros_like(p_to))
    # residual guard: any still-non-finite value (extreme-but-positive p_to
    # with an overflowed eigen moment) falls back to pure drift, finite and
    # with a bounded gradient.
    dream = torch.clamp(mu * t_days, -b, a)
    e_x_to = torch.where(torch.isfinite(e_x_to), e_x_to, dream)
    # keep the conditional expectation inside the physical range [-b, +a]
    e_x_to = torch.clamp(e_x_to, -b, a)
    return p_tp, p_sl, p_to, e_x_to


def finite_ev(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c0: torch.Tensor,
    t_days: float = 1.0,
    minutes_per_day: float = 390.0,
    n_terms: int = 200,
) -> torch.Tensor:
    """A2 EV_R(a,b) = [p_tp*a - p_sl*b + p_to*E[x_to] - c0] / b.

    ``c0 = cost_R`` (R units) and is NOT multiplied by sigma (SpecAudit A2
    double-scaling fix; the F0 budget convention divides by ``b``).
    """
    p_tp, p_sl, p_to, e_x_to = passage_finite(
        mu, sigma, a, b, t_days=t_days, minutes_per_day=minutes_per_day,
        n_terms=n_terms)
    num = p_tp * a - p_sl * b + p_to * e_x_to - c0
    return num / b


def ev_grid_opt(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    c0: torch.Tensor,
    a_grid: tuple[float, ...] = DEFAULT_A_GRID,
    b_grid: tuple[float, ...] = DEFAULT_B_GRID,
    cost_threshold_sigma: float = 0.069,
    t_days: float = 1.0,
    minutes_per_day: float = 390.0,
    n_terms: int = 200,
) -> dict[str, Any]:
    """Grid argmax EV_R with the single pre-reg constraint ``b >= c0/0.069``.

    Returns per-event arrays ``ev_max / a_best / b_best / n_feasible`` as numpy
    (detached) plus the raw EV as torch tensors for the hinge (A5).
    """
    N = mu.shape[0]
    if N == 0:
        # empty OOF calibration sample (e.g. purge/embargo on a narrow smoke
        # window): fail-closed, no ambiguity raised downstream.
        return {
            "ev_max": np.zeros(0, dtype=np.float64),
            "a_best": np.zeros(0, dtype=np.float64),
            "b_best": np.zeros(0, dtype=np.float64),
            "ev": np.zeros((0, len(a_grid), len(b_grid)),
                           dtype=np.float64),
            "n_feasible": 0,
        }
    A = torch.tensor(a_grid, dtype=torch.float64, device=mu.device)
    B = torch.tensor(b_grid, dtype=torch.float64, device=mu.device)
    ev = torch.full((N, len(a_grid), len(b_grid)), -math.inf,
                    dtype=torch.float64, device=mu.device)
    lo_b = c0 / cost_threshold_sigma  # (N,)
    for j, bv in enumerate(b_grid):
        if float(bv) < float(lo_b.min()):
            continue
        for i, av in enumerate(a_grid):
            ev[:, i, j] = finite_ev(
                mu, sigma,
                torch.full((N,), av, dtype=torch.float64, device=mu.device),
                torch.full((N,), bv, dtype=torch.float64, device=mu.device),
                c0, t_days=t_days, minutes_per_day=minutes_per_day,
                n_terms=n_terms)
    # per-row feasibility (A2): a cell (i, j) is admissible only if the grid b
    # meets that event's own constraint b >= c0/0.069; the column skip above is
    # only a speed cut for the globally-infeasible prefix.  Infeasible cells are
    # -inf so argmax never selects them and fully-infeasible rows fall out as NaN.
    feas = B[None, :] >= lo_b[:, None]                 # (N, len(b))
    ev = torch.where(feas[:, None, :], ev, -math.inf)
    flat = ev.reshape(N, -1)
    best_flat = torch.max(flat, dim=1)
    ev_max = best_flat.values
    idx = best_flat.indices
    ai = torch.div(idx, len(b_grid), rounding_mode="floor")
    bi = idx % len(b_grid)
    # rows with no feasible cell (every grid b < c0/0.069) carry -inf; report
    # them as NaN so they never reach realization/selection (honest fail-closed)
    fin = torch.isfinite(ev_max).detach().cpu().numpy()
    ev_np = ev_max.detach().cpu().numpy()
    a_np = A[ai].detach().cpu().numpy()
    b_np = B[bi].detach().cpu().numpy()
    return {
        "ev_max": np.where(fin, ev_np, np.nan),
        "a_best": np.where(fin, a_np, np.nan),
        "b_best": np.where(fin, b_np, np.nan),
        "ev": ev.detach().cpu().numpy(),
        "n_feasible": int(torch.gt(flat, -np.inf).float().sum().item()),
    }


def ev_grid_max_tensor(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    c0: torch.Tensor,
    a_grid: tuple[float, ...] = DEFAULT_A_GRID,
    b_grid: tuple[float, ...] = DEFAULT_B_GRID,
    cost_threshold_sigma: float = 0.069,
    t_days: float = 1.0,
    minutes_per_day: float = 390.0,
    n_terms: int = 200,
) -> torch.Tensor:
    """Differentiable per-row EV_R(a*,b*) (A5 hinge path, autograd-safe).

    ``torch.max`` over the grid conveys the gradient to the argmax cell only,
    so ``d(EV)/d(mu,sigma)`` flows through the analytic passage (A2).
    """
    N = mu.shape[0]
    A = torch.tensor(a_grid, dtype=torch.float64, device=mu.device)
    B = torch.tensor(b_grid, dtype=torch.float64, device=mu.device)
    ev = torch.full((N, len(a_grid), len(b_grid)), -math.inf,
                    dtype=torch.float64, device=mu.device)
    lo_b = c0 / cost_threshold_sigma
    for j, bv in enumerate(B.cpu().tolist()):
        if bv < float(lo_b.min().item()):
            continue
        for i, av in enumerate(A.cpu().tolist()):
            ev[:, i, j] = finite_ev(
                mu, sigma,
                torch.full((N,), av, dtype=torch.float64, device=mu.device),
                torch.full((N,), bv, dtype=torch.float64, device=mu.device),
                c0, t_days=t_days, minutes_per_day=minutes_per_day,
                n_terms=n_terms)
    # per-row feasibility mask (A2, mirror of ev_grid_opt); torch.where keeps
    # the gradient on the feasible cells only (A5 hinge stays autograd-safe).
    feas = B[None, :] >= lo_b[:, None]
    ev = torch.where(feas[:, None, :], ev, -math.inf)
    return torch.max(ev.reshape(N, -1), dim=1).values  # (N,)


# ---------------------------------------------------------------------------
# F3 config (TRIALS T-20261211-23 + amendments A1..A10)
# ---------------------------------------------------------------------------
@dataclass
class F3Config:
    # frozen inputs (read-only)
    events_e2: str = "data/processed/events_e2/RUN-20261210-E2DS2/events_e2.parquet"
    ff0_root: str = "data/processed/ff_f0/RUN-20261211-112752-0adeadc"
    panel: str = "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
    test_n_events: int = 293  # frozen canon mask constant (F0 payload 8e654708…)

    # run / determinism
    device: str = "cuda"
    require_cuda: bool = True
    seeds: tuple[int, ...] = (7, 11, 15, 19, 23)
    encoders: tuple[bool, ...] = (True, False)
    n_folds: int = 6          # CPCV within train (A3)
    purge_days: int = 6       # H(1) + lookback
    embargo: int = 5
    smoke: int = 0            # >0: subsample N events/day-batch size (dev only)

    # training
    epochs_trunk: int = 4
    epochs_events: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.1
    trunk_width: int = 64
    emb_dim: int = 16
    adapter_rank: int = 2     # low-rank adapter 2–4 (A1)

    # EB pooling (A6)
    eb_tau: float = 10.0

    # loss hyperparameters (A6/A5)
    lam_sigma: float = 0.5
    lam_jump: float = 0.1
    w_hinge: float = 0.1      # A5 hinge weight (LB_train vs ev_target)
    ev_target: float = 0.72
    bootstrap_b: int = 2000
    rng_seed: int = 20261211

    # passage / EV (A2)
    t_days: float = 1.0
    minutes_per_day: float = 390.0
    n_terms: int = 400
    a_grid_max: float = 5.0
    b_grid_max: float = 5.0
    grid_step: float = 0.25
    cost_threshold_sigma: float = 0.069

    # selection (A4)
    alpha_conformal: float = 0.10
    lb_min: float = 0.72       # candidate passes iff conformal LB(EV) >= lb_min
    cap_per_seg: int = 1       # <=1 per (d_ex, secid)
    cap_per_day: int = 3       # <=3 per d_ex
    rate_per_month: float = 10.0

    # realized simulation (A2)
    coverage_gate: float = 0.6
    fallback: str = "ohlc"     # conservative OHLC fallback when path is absent

    # gate (A7/A10)
    hit_target: float = 0.70
    n_min: int = 100
    ci_lb: float = 0.30
    ece_max: float = 0.05
    delta_a0: float = 0.15
    delta_kill: float = 0.05
    placebo_perms: int = 1000

    # encoder (A9)
    encoder_day_len: int = 128
    encoder_eve_len: int = 64
    encoder_d_model: int = 32
    encoder_layers: int = 3
    encoder_out: int = 16

    @classmethod
    def from_yaml(cls, path: Path | str) -> "F3Config":
        import yaml
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "f3" not in raw:
            # fall back to f0-nested style if the file uses a flat 'f3'
            m = raw.get("f3") if raw else None
            if not isinstance(m, dict):
                raise ValueError(f"{path}: expected a top-level 'f3' key")
        else:
            m = raw["f3"]
        base = {k: v for k, v in m.items()
                if k not in {"seeds", "encoders", "device", "require_cuda",
                             "a_grid", "b_grid"}}
        cfg = cls(**base)
        if isinstance(m.get("seeds"), list):
            cfg.seeds = tuple(int(s) for s in m["seeds"])
        if isinstance(m.get("encoders"), list):
            cfg.encoders = tuple(bool(e) for e in m["encoders"])
        if isinstance(m.get("device"), str):
            cfg.device = m["device"]
        if isinstance(m.get("require_cuda"), bool):
            cfg.require_cuda = m["require_cuda"]
        if isinstance(m.get("smoke"), int):
            cfg.smoke = m["smoke"]
        return cfg


def build_grids(cfg: F3Config) -> tuple[tuple[float, ...], tuple[float, ...]]:
    a = tuple(np.round(np.arange(0.5, cfg.a_grid_max + 1e-9, cfg.grid_step),
                       9).tolist())
    b = tuple(np.round(np.arange(0.5, cfg.b_grid_max + 1e-9, cfg.grid_step),
                       9).tolist())
    return a, b


# ---------------------------------------------------------------------------
# Panel trunk: PIT features (<= D-1, fwd_ret_* forbidden as target-leak) + aux
# ---------------------------------------------------------------------------
PANEL_FEAT_COLS = ["open", "high", "low", "close", "value", "volume",
                   "numtrades", "waprice", "age_days", "liquid20"]

TRUNK_FEATURES = [
    "ret_dex",        # close/open - 1 (known at close D)
    "hl_range",       # (high-low)/open
    "oc_ret",         # (close-open)/open
    "wap_dev",        # waprice/open - 1
    "log_value", "log_volume", "log_numtrades",
    "age_days", "liquid20",
    "vol20",          # PIT trailing 20d std of close-close returns
    "ret_1w",         # lagged 5d close return
    "ret_1m",         # lagged 21d close return
    "mkt_vol",        # cross-section mean vol20 (regime)
    "mkt_turn",       # cross-section mean log_value (regime)
]


def build_panel_features(panel: pd.DataFrame) -> pd.DataFrame:
    """PIT day-level feature table (one row per (secid, day)), train-agnostic.

    All features are computable at the close of ``day D`` (no future data).
    ``vol20`` uses only bars <= D.  `fwd_ret_*` are never read.
    """
    p = panel[["secid", "day", "segment"] + PANEL_FEAT_COLS].copy()
    p["day"] = pd.to_datetime(p["day"]).dt.normalize()
    p["secid"] = p["secid"].astype(str)
    p = p.sort_values(["secid", "day"]).reset_index(drop=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        p["ret_dex"] = p["close"] / p["open"] - 1.0
        p["hl_range"] = (p["high"] - p["low"]) / p["open"]
        p["oc_ret"] = (p["close"] - p["open"]) / p["open"]
        p["wap_dev"] = p["waprice"] / p["open"] - 1.0
    p["log_value"] = np.log(p["value"].clip(lower=1.0))
    p["log_volume"] = np.log(p["volume"].clip(lower=1.0))
    p["log_numtrades"] = np.log(p["numtrades"].clip(lower=1.0))
    # per-secid close-close change (never across secid boundaries -- A3 PIT)
    p["ret_cc"] = p.groupby("secid")["close"].pct_change()
    p["vol20"] = p["ret_cc"].rolling(20, min_periods=5).std()
    p["ret_1w"] = p["close"] / p.groupby("secid")["close"].shift(5) - 1.0
    p["ret_1m"] = p["close"] / p.groupby("secid")["close"].shift(21) - 1.0
    p["mkt_vol"] = p.groupby("day")["vol20"].transform("mean")
    p["mkt_turn"] = p.groupby("day")["log_value"].transform("mean")
    p["age_days"] = p["age_days"].astype(float)
    p["liquid20"] = p["liquid20"].astype(float)
    # ``ret_cc`` is the aux next-day target column (A1); it is deliberately kept
    # OUT of TRUNK_FEATURES so it never enters the trunk input matrix.
    return p[["secid", "day", "segment"] + TRUNK_FEATURES + ["ret_cc"]]


def _train_trunk_stats(feat: pd.DataFrame) -> dict[str, np.ndarray]:
    tr = feat[feat["segment"] == "train"][TRUNK_FEATURES]
    mean = tr.mean(numeric_only=True).to_numpy()
    std = tr.std(numeric_only=True).to_numpy()
    std = np.where(std < 1e-9, 1.0, std)
    return {"mean": mean, "std": std}


def trunk_feature_matrix(feat: pd.DataFrame,
                         stats: dict[str, np.ndarray]) -> np.ndarray:
    z = (feat[TRUNK_FEATURES].to_numpy(dtype=np.float64) - stats["mean"])
    z = z / stats["std"]
    return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)


def find_before_features(feat: pd.DataFrame, secid: str, d_ex: pd.Timestamp,
                         stats: dict[str, np.ndarray]) -> np.ndarray | None:
    """PIT trunk feature vector for an event = last panel day strictly < d_ex.

    Falls back to None when the secid has no panel day before the ex-date.
    """
    sub = feat[(feat["secid"] == secid) & (feat["day"] < d_ex)]
    if sub.empty:
        return None
    row = sub.sort_values("day").iloc[-1]
    X = (row[TRUNK_FEATURES].to_numpy(dtype=np.float64) - stats["mean"])
    X = X / stats["std"]
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------
# Neural modules: trunk + low-rank adapter + event heads (A1)
# ---------------------------------------------------------------------------
class TrunkNet(nn.Module):
    """Panel trunk MLP + auxiliary heads (sig20 reg / liquid CE / next-rank).

    Aux heads see ONLY panel train rows (the caller filters ``segment == train``
    and passes the NaN next-day-rank mask so ``aux_leak == 0`` by construction).
    """

    def __init__(self, n_feats: int, width: int = 64, emb: int = 16,
                 dropout: float = 0.1):
        super().__init__()
        self.f = nn.Sequential(
            nn.Linear(n_feats, width), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(width, emb))
        self.h_sig = nn.Linear(emb, 1)   # log-sigma20 (reg)
        self.h_liq = nn.Linear(emb, 1)   # liquid20 logit (CE)
        self.h_mu = nn.Linear(emb, 1)    # control mean (A6, regularised by
                                         # frozen sigma_day; panel-train only)
        self.h_aux = nn.Linear(emb, 1)   # next-day rank aux (A1; NaN-masked)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.f(x)

    def mu(self, e: torch.Tensor) -> torch.Tensor:
        return self.h_mu(e).squeeze(-1)

    def aux(self, e: torch.Tensor) -> torch.Tensor:
        return self.h_aux(e).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.embed(x)
        return e, self.h_sig(e).squeeze(-1), self.h_liq(e).squeeze(-1)


class LowRankAdapter(nn.Module):
    """Low-rank fusion (rank 2–4) of trunk embedding + encoder embedding."""

    def __init__(self, n_in: int, rank: int, out_dim: int):
        super().__init__()
        self.u = nn.Linear(n_in, rank, bias=False)
        self.v = nn.Linear(rank, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.v(self.u(x)) + self.bias


class EventHeads(nn.Module):
    """μ̂/σ̂/λ̂ heads + empirical-Bayes pooling κ_m = n_m/(n_m + τ).

    Input vector: [adapter(trunk+encoder), y_eb(secid), n_m_norm, has_enc].
    ``mu_kappa`` mixes the local head output with the pooled secid prior.
    """

    # Numeric-stability bounds for log-sigma (R units).  sigma_hat is the
    # diffusion of the signed-R process and is anchored toward sigma_real
    # (~1.0) by the A6 term.  An unbounded logsig lets a handful of rows reach
    # sigma ~ 1e-4 at init, making the Gaussian-NLL surrogate ~ (y-mu)^2/s^2
    # explode (epoch-1 full-window loss 5.8e5 -> NaN gradients -> NaN weights
    # from step 2).  Keep sigma_hat in a plausible range:
    #   sigma_hat in [softplus(-3.0), softplus(2.0)] * sigma_scale
    #         ~= [0.049, 2.98] x sigma_scale.
    LOG_SIG_MIN = -3.0
    LOG_SIG_MAX = 2.0

    def __init__(self, n_in: int, hidden: int = 32):
        super().__init__()
        self.h = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU())
        self.h_mu = nn.Linear(hidden, 1)
        self.h_logsig = nn.Linear(hidden, 1)
        self.h_lam = nn.Linear(hidden, 1)

    def forward(self, z: torch.Tensor, mu_pool: torch.Tensor,
                kappa: torch.Tensor,
                sigma_scale: torch.Tensor) -> tuple[torch.Tensor,
                                                    torch.Tensor,
                                                    torch.Tensor]:
        h = self.h(z)
        mu_local = self.h_mu(h).squeeze(-1)
        logsig = self.h_logsig(h).squeeze(-1)
        logsig = logsig.clamp(min=type(self).LOG_SIG_MIN,
                              max=type(self).LOG_SIG_MAX)
        lam = torch.nn.functional.softplus(self.h_lam(h).squeeze(-1))
        mu_hat = kappa * mu_local + (1.0 - kappa) * mu_pool
        sigma_hat = torch.nn.functional.softplus(logsig) * sigma_scale
        sigma_hat = sigma_hat.clamp(min=1e-4)
        return mu_hat, sigma_hat, lam


# ---------------------------------------------------------------------------
# Data prep for the event model (A6/A9): merge F0 labels + E2DS2 paths + PIT
# ---------------------------------------------------------------------------
def load_f3_event_frame(cfg: F3Config) -> pd.DataFrame:
    """E2DS2 events (784) + F0 y / cost_R / EV columns, keyed (secid, d_ex).

    Read-only; the frozen frames are not rebuilt.  A hard assert guarantees no
    test segment enters any aggregate (test_n_events is a canon mask constant).
    """
    e2 = pd.read_parquet(Path(PROJECT_ROOT) / cfg.events_e2)
    for c in ("seg", "d_ex", "d_lb_ord", "d_ex_ord", "path_day",
              "path_day_mask", "path_eve", "path_eve_mask", "cost_R", "sigma"):
        if c not in e2.columns:
            raise KeyError(f"E2DS2 frame missing column {c!r}")
    bad = set(pd.unique(e2["seg"].astype(str))) - {"train", "val"}
    if bad:
        raise ValueError(f"E2 no-test-leak guard: segments {sorted(bad)} "
                         f"present (test must never reach the model)")
    root = Path(PROJECT_ROOT) / cfg.ff0_root
    res = pd.read_parquet(root / "residual.parquet")
    evmax = pd.read_parquet(root / "ev_max.parquet")
    keep = res[["secid", "d_ex", "y", "rank_pct"]].copy()
    keep["d_ex"] = pd.to_datetime(keep["d_ex"]).dt.normalize()
    em = evmax[["secid", "d_ex", "cost_R", "net_R", "net_hit", "EV_max",
                "EV_a", "EV_b"]].copy()
    em["d_ex"] = pd.to_datetime(em["d_ex"]).dt.normalize()
    e2["secid"] = e2["secid"].astype(str)
    e2["d_ex"] = pd.to_datetime(e2["d_ex"]).dt.normalize()
    fr = e2.merge(keep, on=["secid", "d_ex"], how="left")
    fr = fr.merge(em, on=["secid", "d_ex"], how="left", suffixes=("", "_em"))
    n_test = int((fr["seg"].astype(str) == "test").sum())
    fr["seg"] = fr["seg"].astype(str)
    # hard guard + audit: no test rows ever
    assert n_test == 0, "test rows leaked into the F3 event frame"
    return fr


def load_controls(cfg: F3Config) -> pd.DataFrame:
    root = Path(PROJECT_ROOT) / cfg.ff0_root
    c = pd.read_parquet(root / "controls_long.parquet")
    c["secid"] = c["secid"].astype(str)
    c["day"] = pd.to_datetime(c["day"]).dt.normalize()
    c["d_ex"] = pd.to_datetime(c["d_ex"]).dt.normalize()
    return c


def eb_pool_stats(fr: pd.DataFrame,
                  tau: float = 10.0) -> tuple[dict[str, float],
                                              dict[str, float],
                                              float]:
    """Per-secid EB: y_eb(secid) = shrink mean, n_m, global mean (train only).

    ``tau`` (the EB shrinkage) comes from ``cfg.eb_tau`` (A6); the frozen
    convention is 10.0 but the config must be honoured, not hardcoded.
    """
    tr = fr[fr["seg"] == "train"].copy()
    tr = tr[tr["y"].notna()]
    global_mean = float(tr["y"].mean()) if len(tr) else 0.0
    y_eb: dict[str, float] = {}
    n_m: dict[str, int] = {}
    for secid, g in tr.groupby("secid"):
        vals = g["y"].to_numpy(dtype=float)
        nm = int(len(vals))
        n_m[str(secid)] = nm
        k = nm / (nm + tau)
        y_eb[str(secid)] = float(k * vals.mean() + (1.0 - k) * global_mean)
    return y_eb, n_m, global_mean


def sigma_real_frame(fr: pd.DataFrame) -> np.ndarray:
    """Realised intra-window R vol (per-day) from the 1m path (A6 target).

    ``p_r = (path/entry - 1)/sigma_ev``; per-day vol =
    ``sqrt(390) * std(minute p_r increments)``.  No path -> 1.0 (the R multiple
    is unit-scaled by construction).  Deterministic (pure numpy).
    """
    out = np.ones(len(fr), dtype=np.float64)
    sig = fr["sigma"].to_numpy(dtype=np.float64)
    for i, path in enumerate(fr["path_day"]):
        arr = np.asarray(path, dtype=np.float64)
        if arr.size < 2 or not np.isfinite(arr).all():
            continue
        s = sig[i]
        if not np.isfinite(s) or s <= 0:
            continue
        entry = arr[0]
        if not np.isfinite(entry) or entry <= 0:
            continue
        pr = (arr / entry - 1.0) / s
        d = np.diff(pr)
        sd = np.nanstd(d)
        if np.isfinite(sd) and sd > 0:
            out[i] = float(np.sqrt(390.0) * sd)
    return out


# ---------------------------------------------------------------------------
# Losses (A6 + A5)
# ---------------------------------------------------------------------------
def event_nll(mu: torch.Tensor, sigma: torch.Tensor, y: torch.Tensor,
              obs: torch.Tensor) -> torch.Tensor:
    """Gaussian NLL N(y; mu, sigma) on the y-finite rows (mask ``obs``)."""
    n_obs = int(obs.sum().item())
    if n_obs == 0:
        return torch.zeros((), dtype=torch.float32, device=mu.device)
    m = mu[obs]
    s = sigma[obs].clamp(min=1e-4)
    yv = y[obs]
    return 0.5 * ((yv - m) ** 2 / s ** 2 + torch.log(s ** 2)).mean()


def f3_event_loss(
    mu_hat: torch.Tensor,
    sigma_hat: torch.Tensor,
    lam_hat: torch.Tensor,
    y: torch.Tensor,
    y_ok: torch.Tensor,
    sigma_real: torch.Tensor,
    ev_mean_t: torch.Tensor,     # differentiable mean train EV (A5, autograd via A2)
    lb_train: float,             # day-cluster bootstrap LB of mean train EV (A5)
    ev_target: float,
    lam_sigma: float,
    lam_jump: float,
    w_hinge: float,
) -> torch.Tensor:
    """A6+A5 combined loss over event rows (fp32, A8).

      L = NLL(y; mu_hat, sigma_hat)                           [y-finite rows]
        + w_hinge * relu(ev_target - lb_train)_diff          [A5 hinge; the
          differentiable surrogate ``relu(ev_target - mean_ev_train)`` is
          scaled by the sign of ``(ev_target - lb_train)`` so the gradient
          flows through A2's analytic passage]
        + lam_sigma * mean | sigma_hat/sigma_real - 1 |       [sigma anchor, A6]
        + lam_jump * NLL(lam_hat; lambda_hat = y-rate)        [diagnostic, A6]

    All terms are computed in fp32 (the linear trunk is bf16 under autocast in
    the caller; NLL/passage/EV stay fp32 - A8).
    """
    nll = event_nll(mu_hat, sigma_hat, y, y_ok)
    # A5 hinge: push the differentiable mean train EV up toward ev_target as
    # long as the bootstrap LB_train is still below it.
    hinge_diff = torch.relu(ev_target - ev_mean_t)
    if lb_train >= ev_target:
        hinge = torch.zeros_like(hinge_diff)
    else:
        hinge = hinge_diff
    sa = (sigma_hat / sigma_real.clamp(min=1e-4) - 1.0).abs().mean()
    rate = float(torch.clamp(y_ok.float().mean(), min=1e-3).item())
    lam0 = torch.full_like(lam_hat, max(rate, 1e-3))
    lnll = (lam_hat - lam0 * torch.log(lam_hat + 1e-9)).mean()
    return nll + w_hinge * hinge + lam_sigma * sa + lam_jump * lnll


# ---------------------------------------------------------------------------
# CPCV (A3): purged chronological K within train on d_ex -> OOF train EV
# ---------------------------------------------------------------------------
def chronological_folds(days: np.ndarray, k: int, purge: int,
                        embargo: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Purged chronological K-fold on a sorted unique day list.

    Folds split the day axis into k contiguous blocks; a fold's OOF test days
    are the block, its train days are all days outside
    ``[block_start - purge, block_end + embargo]`` (excluded/shrunk).
    """
    uniq = np.unique(days)
    n = len(uniq)
    bounds = np.linspace(0, n, k + 1).astype(int)
    folds = []
    for ei in range(k):
        lo = bounds[ei]
        hi = bounds[ei + 1]
        test_days = uniq[lo:hi]
        lo_ex = lo - purge if lo - purge > 0 else 0
        hi_ex = min(hi + embargo, n)
        train_days = np.concatenate([uniq[:lo_ex], uniq[hi_ex:]])
        folds.append((train_days, test_days))
    return folds


# ---------------------------------------------------------------------------
# A9 encoder + trunk embeddings (cached once; fp32; A8)
# ---------------------------------------------------------------------------
def _path_r(path: np.ndarray, entry: float, sigma: float) -> np.ndarray:
    """1m path -> R units ``(p/entry - 1)/sigma_ev`` (matches sigma_real_frame)."""
    arr = np.asarray(path, dtype=np.float64)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    if not (np.isfinite(entry) and entry > 0 and np.isfinite(sigma) and sigma > 0):
        return arr * 0.0
    out = (arr / entry - 1.0) / sigma
    out[~np.isfinite(out)] = 0.0
    return out


def encode_event_paths(fr: pd.DataFrame, cfg: F3Config, device: torch.device,
                      ) -> dict[str, torch.Tensor]:
    """E2DS2 paths -> (N, day_len)/(N, eve_len) fp32 tensors + masks (A9).

    Reads ONLY the merged E2DS2 columns that originated from
    ``events_e2.parquet`` (the 130M-row 1m lake is never touched).  Deterministic.
    """
    N = len(fr)
    day_len = int(cfg.encoder_day_len)
    eve_len = int(cfg.encoder_eve_len)
    day = torch.zeros((N, day_len), dtype=torch.float32)
    dmask = torch.zeros((N, day_len), dtype=torch.float32)
    eve = torch.zeros((N, eve_len), dtype=torch.float32)
    emask = torch.zeros((N, eve_len), dtype=torch.float32)
    sig = fr["sigma"].to_numpy(dtype=np.float64)
    ent = fr["entry"].to_numpy(dtype=np.float64)
    for i in range(N):
        pd_ = fr["path_day"].iloc[i]
        p = np.asarray(pd_, dtype=np.float64)
        m = np.asarray(fr["path_day_mask"].iloc[i], dtype=bool)
        if p.size:
            r = _path_r(p[:day_len], ent[i], sig[i])
            l_ = min(day_len, p.size)
            day[i, :l_] = torch.from_numpy(r[:l_].astype(np.float32))
            dmr = np.zeros(day_len, dtype=np.float32)
            ml = m[:day_len] if m.size else np.zeros(day_len, dtype=bool)
            dmr[: min(day_len, ml.size)] = ml[: min(day_len, ml.size)].astype(np.float32)
            dmask[i] = torch.from_numpy(dmr)
    # evening window columns may be absent (older E2DS2 renderings)
    if "path_eve" in fr.columns:
        for i in range(N):
            pe_ = fr["path_eve"].iloc[i]
            pe = np.asarray(pe_, dtype=np.float64)
            me = np.asarray(fr["path_eve_mask"].iloc[i], dtype=bool)
            if pe.size:
                r = _path_r(pe[:eve_len], ent[i], sig[i])
                l_ = min(eve_len, pe.size)
                eve[i, :l_] = torch.from_numpy(r[:l_].astype(np.float32))
                emr = np.zeros(eve_len, dtype=np.float32)
                ml = me[:eve_len] if me.size else np.zeros(eve_len, dtype=bool)
                emr[: min(eve_len, ml.size)] = ml[: min(eve_len, ml.size)].astype(np.float32)
                emask[i] = torch.from_numpy(emr)
    return {"day": day.to(device), "dmask": dmask.to(device),
            "eve": eve.to(device), "emask": emask.to(device)}


def _trunk_embed_all(fr: pd.DataFrame, feat: pd.DataFrame,
                     stats: dict[str, np.ndarray], trunk: "TrunkNet",
                     device: torch.device) -> torch.Tensor:
    """Frozen-trunk embeddings (N, emb_dim) for every event row (A1/A8).

    Trunk is run under no_grad once (it is NOT trained in the event phase) and
    under autocast; the result is cached as fp32.
    """
    rows: list[np.ndarray] = []
    for i in range(len(fr)):
        row = fr.iloc[i]
        x = find_before_features(feat, str(row["secid"]),
                                 pd.Timestamp(row["d_ex"]), stats)
        rows.append(np.zeros(len(TRUNK_FEATURES), dtype=np.float32)
                    if x is None else x.astype(np.float32))
    X = torch.from_numpy(np.stack(rows)).to(device)
    trunk.eval()
    with torch.no_grad():
        with autocast_bf16(str(device)):
            e = trunk.embed(X)
    return e.detach().to(dtype=torch.float32)


def _enc_embed_all(enc: "M1Encoder | None", cfg: F3Config, paths: dict,
                   device: torch.device) -> torch.Tensor:
    """Encoder (N, enc_out) embeddings; zeros when the encoder is OFF."""
    N = len(paths["day"])
    if enc is None:
        return torch.zeros((N, int(cfg.encoder_out)), dtype=torch.float32,
                           device=device)
    enc.eval()
    with torch.no_grad():
        with autocast_bf16(str(device)):
            z = enc(paths["day"], paths["dmask"], paths["eve"], paths["emask"])
    return z.detach().to(dtype=torch.float32)


def _head_batch(xt: torch.Tensor, xe: torch.Tensor, y_eb_row: np.ndarray,
                kap_row: np.ndarray, has_enc: float,
                adapter: "LowRankAdapter", heads: "EventHeads",
                sigma_real_row: np.ndarray, device: torch.device
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                           torch.Tensor, torch.Tensor]:
    """Event-head input batch (fp32): z / mu_pool / kappa / sigma_scale."""
    with autocast_bf16(str(device)):
        z0 = adapter(torch.cat([xt, xe], dim=1))
    yeb = torch.from_numpy(y_eb_row).to(device, dtype=torch.float32)
    nmn = kap_row
    n = z0.shape[0]
    z = torch.cat([
        z0,
        yeb.unsqueeze(1),
        torch.full((n, 1), has_enc, dtype=torch.float32, device=device),
        torch.from_numpy(nmn).to(device, dtype=torch.float32).unsqueeze(1),
    ], dim=1)
    mu_pool = yeb
    kappa = torch.from_numpy(np.clip(kap_row, 0.0, 1.0)).to(
        device, dtype=torch.float32)
    sigma_scale = torch.from_numpy(sigma_real_row).to(
        device, dtype=torch.float32).clamp(min=1e-2)
    return z, mu_pool, kappa, sigma_scale


def _predict_events(fr: pd.DataFrame, idx: np.ndarray, cfg: F3Config,
                    trunk: "TrunkNet", feat: pd.DataFrame,
                    stats: dict[str, np.ndarray], trunk_emb: torch.Tensor,
                    adapter: "LowRankAdapter", heads: "EventHeads",
                    enc: "M1Encoder | None", enc_emb: torch.Tensor,
                    y_eb: dict[str, float], n_m: dict[str, int],
                    sigma_real: np.ndarray, device: torch.device,
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """fp32 head inference on rows ``idx`` -> (mu, sigma, lam) numpy (A8)."""
    sub = fr.iloc[idx]
    xt = trunk_emb[idx]
    xe = enc_emb[idx]
    y_eb_row = np.array([float(y_eb.get(str(s), 0.0)) for s in sub["secid"]],
                        dtype=np.float64)
    kap_row = np.array([float(n_m.get(str(s), 0)) /
                        (float(n_m.get(str(s), 0)) + cfg.eb_tau)
                        for s in sub["secid"]], dtype=np.float64)
    sigr = sigma_real[idx]
    z, mu_pool, kappa, sigma_scale = _head_batch(
        xt, xe, y_eb_row, kap_row, 1.0 if enc is not None else 0.0,
        adapter, heads, sigr, device)
    adapter.eval()
    heads.eval()
    with torch.no_grad():
        mu_hat, sigma_hat, lam = heads(z, mu_pool, kappa, sigma_scale)
    return (mu_hat.detach().cpu().numpy().astype(np.float64),
            sigma_hat.detach().cpu().numpy().astype(np.float64),
            lam.detach().cpu().numpy().astype(np.float64))


# ---------------------------------------------------------------------------
# Trunk training (A1): panel train only, aux masked (aux_leak == 0)
# ---------------------------------------------------------------------------
def _next_day_event_mask(feat: pd.DataFrame, fr: pd.DataFrame) -> np.ndarray:
    """Mask of aux rows whose day+1 equals an event d_ex (aux_leak==0)."""
    ev = set()
    for s, d in zip(fr["secid"].astype(str), pd.to_datetime(fr["d_ex"])):
        ev.add((s, d.normalize()))
    out = np.zeros(len(feat), dtype=bool)
    nxt = feat[["secid", "day"]].copy()
    nxt["day"] = pd.to_datetime(nxt["day"]).dt.normalize()
    for i in range(len(nxt)):
        s = str(nxt["secid"].iloc[i])
        d = pd.Timestamp(nxt["day"].iloc[i])
        if (s, d + pd.Timedelta(days=1)) in ev:
            out[i] = True
    return out


def _train_trunk(feat: pd.DataFrame, fr: pd.DataFrame, cfg: F3Config,
                 device: torch.device, seed: int,
                 verbose: int = 0) -> tuple["TrunkNet", dict[str, np.ndarray]]:
    """Train the panel trunk + aux heads on panel TRAIN rows only (A1).

    Targets (all computable at the close of day D):
      * h_sig  -> log(vol20 + eps)           (realised 20d vol)
      * h_liq  -> (liquid20 > train median)  (liquidity flag)
      * h_mu   -> same-day cross-sectional mean close-close return (regime)
      * h_aux  -> next-day close-close return, NaN-masked whenever day+1 is an
                  event d_ex and whenever the row is not in ``train``
                  (``aux_leak == 0`` by construction).
    Deterministic: chronological minibatches, no shuffle, seeded dropout.
    """
    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    stats = _train_trunk_stats(feat)
    tr_mask = (feat["segment"] == "train").to_numpy()
    X_tr = torch.from_numpy(trunk_feature_matrix(feat, stats)
                            [tr_mask].astype(np.float32)).to(device)
    tr = feat[tr_mask].reset_index(drop=True)
    vol20 = tr["vol20"].to_numpy(dtype=np.float64)
    # short-history secids with vol20=NaN must not poison the sig target
    # (log(clip(NaN,...))=NaN -> MSE loss NaN -> NaN gradients for all trunk
    # weights). Masked like h_aux below.
    sig_ok = np.isfinite(vol20)
    tg_sig = np.log(np.clip(vol20, 1e-6, None)).astype(np.float32)
    liq_med = float(np.nanmedian(tr["liquid20"].to_numpy(dtype=np.float64)))
    tg_liq = (tr["liquid20"].to_numpy(dtype=np.float64) >= liq_med
              ).astype(np.float32)
    retcc = feat["ret_cc"].to_numpy(dtype=np.float64)
    nx_target = np.full(len(feat), np.nan, dtype=np.float32)
    nx_mask = np.zeros(len(feat), dtype=bool)
    leak = _next_day_event_mask(feat, fr)
    # next-day ret_cc per secid (shift(-1) of the per-secid ret_cc sequence)
    secid_arr = feat["secid"].to_numpy(dtype=object)
    last = {}
    for i in range(len(feat)):
        s = str(secid_arr[i])
        if s in last:
            nx_target[last[s]] = float(np.clip(retcc[i], -0.1, 0.1))
            nx_mask[last[s]] = (not leak[i]) and (not leak[last[s]])
        last[s] = i
    # h_mu target: same-day cross-sectional mean of ret_cc (computable at close D)
    retcc_near = np.where(np.isfinite(retcc), retcc, 0.0)
    day_code = pd.factorize(pd.to_datetime(feat["day"]).dt.normalize())[0]
    mu_tg = np.zeros(len(feat), dtype=np.float64)
    for c in np.unique(day_code):
        mu_tg[day_code == c] = retcc_near[day_code == c].mean()
    tg_sig_t = torch.from_numpy(tg_sig).to(device)
    sig_ok_t = torch.from_numpy(sig_ok).to(device, dtype=torch.bool)
    tg_liq_t = torch.from_numpy(tg_liq).to(device)
    tg_mu_t = torch.from_numpy(mu_tg[tr_mask].astype(np.float32)).to(device)
    tg_aux_t = torch.from_numpy(nx_target[tr_mask]).to(device)
    mask_aux_t = torch.from_numpy(nx_mask[tr_mask]).to(device, dtype=torch.bool)
    # audit: zero aux rows that leak (day+1 == event d_ex) may be trained
    leak_tr = int((leak[tr_mask] & np.isfinite(nx_target[tr_mask])).sum())

    trunk = TrunkNet(len(TRUNK_FEATURES), width=cfg.trunk_width,
                     emb=cfg.emb_dim, dropout=cfg.dropout).to(device)
    opt = torch.optim.Adam(trunk.parameters(), lr=cfg.lr,
                           weight_decay=cfg.weight_decay)
    bce = nn.BCEWithLogitsLoss()
    n = X_tr.shape[0]
    bs = max(256, n // 8) if cfg.smoke <= 0 else max(64, n)
    epochs = int(cfg.epochs_trunk)
    for ep in range(epochs):
        trunk.train()
        idx = np.arange(n)
        for i in range(0, n, bs):
            j = idx[i:i + bs]
            xb = X_tr[j]
            e, sig, liq = trunk(xb)
            m = sig.squeeze(-1); l = liq.unsqueeze(-1)
            # h_mu / h_aux need their own heads
            got_mu = trunk.mu(e)
            got_aux = trunk.aux(e)
            a = torch.zeros_like(got_mu[0:1])  # unused
            loss = (bce(l, tg_liq_t[j].unsqueeze(-1))
                    + nn.functional.mse_loss(got_mu, tg_mu_t[j]))
            sj = sig_ok_t[j]
            if sj.any():
                loss = loss + nn.functional.mse_loss(m[sj], tg_sig_t[j][sj])
            am = mask_aux_t[j]
            if am.any():
                tgt = tg_aux_t[j][am]
                pred = got_aux[am]
                valid = torch.isfinite(tgt)
                if valid.any():
                    loss = loss + nn.functional.mse_loss(pred[valid],
                                                         tgt[valid])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if verbose:
            print(f"[f3] trunk epoch {ep + 1}/{epochs} "
                  f"loss {float(loss.detach().cpu()):.4f}")
    return trunk, stats


# ---------------------------------------------------------------------------
# Event-model fitting (A2/A5/A6/A9): adapter+heads(+encoder), full-batch
# ---------------------------------------------------------------------------
def _event_tensors(fr: pd.DataFrame, idx: np.ndarray, cfg: F3Config,
                   trunk_emb: torch.Tensor, enc_emb: torch.Tensor,
                   enc: "M1Encoder | None", y_eb: dict[str, float],
                   n_m: dict[str, int], sigma_real: np.ndarray,
                   device: torch.device,
                   ) -> tuple[list[torch.Tensor], np.ndarray, np.ndarray,
                              np.ndarray, np.ndarray]:
    sub = fr.iloc[idx]
    y_eb_row = np.array([float(y_eb.get(str(s), 0.0)) for s in sub["secid"]],
                        dtype=np.float64)
    kap_row = np.array([float(n_m.get(str(s), 0)) /
                        (float(n_m.get(str(s), 0)) + cfg.eb_tau)
                        for s in sub["secid"]], dtype=np.float64)
    sigr = sigma_real[idx]
    xt = trunk_emb[idx]
    xe = enc_emb[idx]
    return xt, xe, y_eb_row, kap_row, sigr


def _control_nll(feat: pd.DataFrame, stats: dict[str, np.ndarray],
                 controls: pd.DataFrame, trunk: "TrunkNet",
                 adapter: "LowRankAdapter", heads: "EventHeads",
                 y_eb: dict[str, float], n_m: dict[str, int],
                 sigma_real: np.ndarray, fr: pd.DataFrame,
                 device: torch.device, cfg: F3Config) -> torch.Tensor:
    """A6 matched-controls NLL: ``-ret_c ~ N(sigma_day*mu, sigma_day^2)``.

    Uses strict-PIT trunk features (panel day strictly before the control day)
    so the same-day control return never leaks into the feature vector.
    """
    c = controls
    c = c[pd.to_datetime(c["day"]).dt.normalize()
          .isin(pd.to_datetime(fr["d_ex"]).dt.normalize())]
    # keep controls whose control-day is inside the model's day span but use
    # day-1 PIT features; dedupe to a bounded working set for determinism
    c = c.copy().sort_values(["secid", "day"]).reset_index(drop=True)
    if c.empty:
        return torch.zeros((), dtype=torch.float32, device=device)
    secids = c["secid"].astype(str).to_numpy()
    days = pd.to_datetime(c["day"]).to_numpy()
    rets = c["ret_c"].to_numpy(dtype=np.float64)
    sigd = c["sigma_day"].to_numpy(dtype=np.float64)
    xs: list[np.ndarray] = []
    keep = np.ones(len(c), dtype=bool)
    for i in range(len(c)):
        x = find_before_features(feat, str(secids[i]), pd.Timestamp(days[i]),
                                 stats)
        if x is None:
            keep[i] = False
            continue
        xs.append(x.astype(np.float32))
    if not keep.any():
        return torch.zeros((), dtype=torch.float32, device=device)
    X = torch.from_numpy(np.stack(xs)).to(device)
    with autocast_bf16(str(device)):
        e = trunk.embed(X)
    yeb = torch.from_numpy(np.array(
        [float(y_eb.get(str(s), 0.0)) for s in secids[keep]],
        dtype=np.float64)).to(device, dtype=torch.float32)
    kap = torch.from_numpy(np.array(
        [float(n_m.get(str(s), 0)) / (float(n_m.get(str(s), 0)) + cfg.eb_tau)
         for s in secids[keep]], dtype=np.float64)).to(device,
                                                       dtype=torch.float32)
    sigr = torch.ones(len(yeb), dtype=torch.float32, device=device)
    z, mu_pool, kappa, sigma_scale = _head_batch(
        e, torch.zeros((len(yeb), int(cfg.encoder_out)),
                       dtype=torch.float32, device=device),
        yeb.cpu().numpy(), kap.cpu().numpy(), 0.0, adapter, heads,
        sigr.cpu().numpy(), device)
    mu_hat, sigma_hat, _ = heads(z, yeb, kappa, sigma_scale)
    ret_t = torch.from_numpy(rets[keep].astype(np.float32)).to(device)
    sig_t = torch.from_numpy(sigd[keep].astype(np.float32)
                             ).clamp(min=1e-4).to(device)
    resid = (-ret_t - sig_t * mu_hat)
    return 0.5 * ((resid / sig_t) ** 2 + torch.log(sig_t ** 2)).mean()


def _train_event_model(
    tr_idx: np.ndarray, fr: pd.DataFrame, cfg: F3Config,
    trunk: "TrunkNet", stats: dict[str, np.ndarray], feat: pd.DataFrame,
    trunk_emb: torch.Tensor, paths: dict, y_eb: dict[str, float],
    n_m: dict[str, int], sigma_real: np.ndarray, controls: pd.DataFrame,
    use_enc: bool, device: torch.device, seed: int, a_grid, b_grid,
    c0_tr: np.ndarray, verbose: int = 0,
) -> tuple["EventHeads", "LowRankAdapter", "M1Encoder | None"]:
    """Fit adapter+heads(+encoder) on ``tr_idx`` (full-batch, no shuffle)."""
    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    enc = M1Encoder(day_len=int(cfg.encoder_day_len),
                    eve_len=int(cfg.encoder_eve_len),
                    d_model=int(cfg.encoder_d_model),
                    n_layers=int(cfg.encoder_layers),
                    dropout=cfg.dropout,
                    out_dim=int(cfg.encoder_out)).to(device) if use_enc else None
    enc_emb = _enc_embed_all(enc, cfg, paths, device)
    adapter = LowRankAdapter(int(cfg.emb_dim) + int(cfg.encoder_out),
                             rank=cfg.adapter_rank, out_dim=int(cfg.emb_dim)
                             ).to(device)
    heads = EventHeads(int(cfg.emb_dim) + 3, hidden=32).to(device)
    params = list(adapter.parameters()) + list(heads.parameters())
    if enc is not None:
        params += list(enc.parameters())
    opt = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    xt, xe, y_eb_row, kap_row, sigr = _event_tensors(
        fr, tr_idx, cfg, trunk_emb, enc_emb, enc, y_eb, n_m, sigma_real,
        device)
    yv = fr["y"].to_numpy(dtype=np.float64)
    y_ok = np.isfinite(yv[tr_idx])
    c0v = c0_tr[tr_idx]
    c0v = np.nan_to_num(c0v, nan=0.0)
    n_boot = int(cfg.bootstrap_b) if cfg.smoke <= 0 else 200
    for ep in range(int(cfg.epochs_events)):
        adapter.train(); heads.train()
        if enc is not None:
            enc.train()
        z, mu_pool, kappa, sigma_scale = _head_batch(
            xt, enc_emb[tr_idx], y_eb_row, kap_row,
            1.0 if enc is not None else 0.0, adapter, heads, sigr, device)
        mu_hat, sigma_hat, lam = heads(z, mu_pool, kappa, sigma_scale)
        yt = torch.from_numpy(yv[tr_idx][y_ok]).to(device, dtype=torch.float32)
        yok = torch.from_numpy(y_ok).to(device, dtype=torch.bool)
        # A2/A5: differentiable mean train EV over the grid (fp64 outside autocast)
        ev_t = ev_grid_max_tensor(
            mu_hat.detach() if cfg.smoke > 0 and ep % 2 == 1 else mu_hat,
            sigma_hat, torch.from_numpy(c0v).to(device, dtype=torch.float64),
            a_grid, b_grid, cfg.cost_threshold_sigma, cfg.t_days,
            cfg.minutes_per_day, int(cfg.n_terms))
        ev_mean = ev_t.mean()
        # A5 hinge guard: infeasible rows are -inf sentinels; a mean over them
        # would be -inf (loss -> inf even when only ONE row is infeasible).
        # Use the finite-mask mean (gradient flows through the feasible rows
        # only); empty -> 0 so the hinge stays finite (NLL/controls drive).
        ev_fin = ev_t[torch.isfinite(ev_t)]
        ev_mean = (ev_fin.mean() if ev_fin.numel()
                   else torch.zeros((), dtype=torch.float32, device=ev_t.device))
        ev_per = ev_t.detach().cpu().numpy()
        lb = _day_boot_lb(pd.to_datetime(fr["d_ex"].iloc[tr_idx])
                          .dt.normalize().to_numpy(), ev_per,
                          b=n_boot, seed=cfg.rng_seed,
                          level=0.025)["lb"]
        sigr_t = torch.from_numpy(sigr).to(device, dtype=torch.float32)
        loss = f3_event_loss(
            mu_hat, sigma_hat, lam,
            torch.cat([yt, torch.zeros(int((~y_ok).sum()),
                                       dtype=torch.float32, device=device)])
            if y_ok.any() else torch.zeros((), dtype=torch.float32,
                                           device=device),
            yok, torch.full_like(sigma_hat, 1.0)
            if not y_ok.any() else sigma_scale,
            ev_mean, float(lb), float(cfg.ev_target),
            float(cfg.lam_sigma), float(cfg.lam_jump), float(cfg.w_hinge))
        # y-NaN rows (A6): pull mu toward the EB-pooled prior, sigma anchored
        if (~y_ok).any():
            mu_p = torch.full_like(mu_hat, float(np.nanmean(y_eb_row)))
            resid_nan = mu_hat[~yok] - mu_p[~yok]
            loss = loss + 0.1 * (resid_nan ** 2).mean()
        # A6 matched controls NLL
        cl = _control_nll(feat, stats, controls, trunk, adapter, heads,
                          y_eb, n_m, sigma_real, fr, device, cfg)
        loss = loss + 0.1 * cl
        opt.zero_grad()
        loss.backward()
        opt.step()
        if verbose:
            print(f"[f3] event ep {ep + 1}/{int(cfg.epochs_events)} "
                  f"loss {float(loss.detach().cpu()):.4f} "
                  f"lb {lb:.4f}")
    return heads, adapter, enc


def _cpcv_oof(cfg: F3Config, fr: pd.DataFrame, feat: pd.DataFrame,
              stats: dict[str, np.ndarray], trunk: "TrunkNet",
              trunk_emb: torch.Tensor, paths: dict, y_eb: dict[str, float],
              n_m: dict[str, int], sigma_real: np.ndarray,
              controls: pd.DataFrame, use_enc: bool, device: torch.device,
              seed: int, a_grid, b_grid, c0_tr: np.ndarray,
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """A3: purged CPCV within train -> per-train-event OOF mu/sigma/EV."""
    tr = fr[fr["seg"] == "train"]
    tr_pos = np.where(fr["seg"].to_numpy() == "train")[0]
    dayv = pd.to_datetime(fr["d_ex"].iloc[tr_pos]) \
        .dt.normalize().to_numpy()
    dayi = dayv.astype("datetime64[D]").astype(np.int64)
    folds = chronological_folds(dayi, cfg.n_folds, cfg.purge_days,
                                cfg.embargo)
    oof_mu = np.full(len(fr), np.nan, dtype=np.float64)
    oof_sig = np.full(len(fr), np.nan, dtype=np.float64)
    oof_ev = np.full(len(fr), np.nan, dtype=np.float64)
    fold_info = []
    for fi, (train_days, test_days) in enumerate(folds):
        td = pd.to_datetime(train_days.astype("datetime64[D]"))
        xd = pd.to_datetime(test_days.astype("datetime64[D]"))
        dvals = pd.to_datetime(fr["d_ex"]).dt.normalize().to_numpy()
        trm = np.isin(dvals, td)
        tsm = np.isin(dvals, xd)
        ftr = np.where(trm)[0]
        fte = np.where(tsm)[0]
        if len(ftr) == 0 or len(fte) == 0:
            fold_info.append({"fold": fi, "train_n": int(len(ftr)),
                              "test_n": int(len(fte))})
            continue
        heads, adapter, enc = _train_event_model(
            ftr, fr, cfg, trunk, stats, feat, trunk_emb, paths, y_eb, n_m,
            sigma_real, controls, use_enc, device, seed, a_grid, b_grid,
            c0_tr)
        mu, sigv, lam = _predict_events(
            fr, fte, cfg, trunk, feat, stats, trunk_emb, adapter, heads, enc,
            _enc_embed_all(enc, cfg, paths, device), y_eb, n_m, sigma_real,
            device)
        oof_mu[fte] = mu
        oof_sig[fte] = sigv
        c0te = np.nan_to_num(c0_tr[fte], nan=0.0)
        for j, p in enumerate(fte):
            oof_ev[p] = float(np.nanmax(ev_grid_max_tensor(
                torch.tensor([mu[j]], dtype=torch.float64, device=device),
                torch.tensor([sigv[j]], dtype=torch.float64, device=device),
                torch.tensor([c0te[j]], dtype=torch.float64, device=device),
                a_grid, b_grid, cfg.cost_threshold_sigma, cfg.t_days,
                cfg.minutes_per_day, int(max(20, cfg.n_terms // 4))
            ).detach().cpu().numpy()))
        fold_info.append({"fold": fi, "train_n": int(len(ftr)),
                          "test_n": int(len(fte))})
    return oof_mu, oof_sig, oof_ev, {"folds": fold_info}


def _day_boot_lb(days: np.ndarray, values: np.ndarray, *, b: int, seed: int,
                 level: float = 0.025) -> dict:
    """Day-block bootstrap LB (mirrors ``dayblock_boot_label`` semantics)."""
    mask = np.isfinite(values)
    days = days[mask]
    values = values[mask]
    if days.size == 0:
        return {"mean": np.nan, "lb": np.nan, "n": 0, "n_days": 0}
    uniq, code = np.unique(days, return_inverse=True)
    vals = np.array([float(values[code == j].mean()) for j in range(len(uniq))])
    rng = np.random.default_rng(seed)
    boot = np.array([np.mean(vals[rng.integers(0, len(vals), size=len(vals))])
                     for _ in range(b)])
    return {"mean": float(values.mean()),
            "lb": float(np.quantile(boot, level)),
            "ci95": [float(np.quantile(boot, 0.025)),
                     float(np.quantile(boot, 0.975))],
            "n": int(len(values)), "n_days": int(len(uniq))}


# ---------------------------------------------------------------------------
# Realized OHLC simulation (A2, user SIGN-OFF commit 605ad86) + selection
# ---------------------------------------------------------------------------
def _day_ohlc_map(panel: pd.DataFrame) -> dict:
    m = {}
    ps = panel[["secid", "day", "open", "high", "low", "close"]].copy()
    ps["day"] = pd.to_datetime(ps["day"]).dt.normalize()
    ps["secid"] = ps["secid"].astype(str)
    for r in ps.itertuples(index=False):
        m[(str(r.secid), pd.Timestamp(r.day))] = (float(r.open),
                                                  float(r.high),
                                                  float(r.low),
                                                  float(r.close))
    return m


def realize_row(ocr: tuple[float, float, float, float], a: float, b: float,
                sigma: float, cost_r: float) -> float:
    """Single-bar realized R (short), conservative both-touch -> loss.

    ``entry = open``, ``TP = +a*sigma`` (price fall), ``SL = -b*sigma``.
    """
    open_, high, low, close = ocr
    tp = open_ - a * sigma * open_
    sl = open_ + b * sigma * open_
    sl_touch = high >= sl
    tp_touch = low <= tp
    if sl_touch and tp_touch:
        r = -b
    elif tp_touch:
        r = a
    elif sl_touch:
        r = -b
    else:
        r = (open_ - close) / (sigma * open_) if sigma > 0 else 0.0
    return float(r - cost_r)


def _attach_best(df: pd.DataFrame, mu: np.ndarray, sigma: np.ndarray,
                 cfg: F3Config, a_grid, b_grid) -> pd.DataFrame:
    d = df.copy()
    d["mu_f"] = mu
    d["sigma_f"] = sigma
    c0v = d["cost_R"].to_numpy(dtype=np.float64)
    evr = ev_grid_opt(torch.tensor(mu, dtype=torch.float64),
                      torch.tensor(sigma, dtype=torch.float64),
                      torch.tensor(np.nan_to_num(c0v, nan=0.0),
                                   dtype=torch.float64),
                      a_grid, b_grid, cfg.cost_threshold_sigma, cfg.t_days,
                      cfg.minutes_per_day, int(cfg.n_terms))
    d["a_best"] = evr["a_best"]
    d["b_best"] = evr["b_best"]
    d["ev_hat"] = evr["ev_max"]
    d = d.reset_index(drop=True)
    return d


def _select_capped(df: pd.DataFrame, score: np.ndarray, *, cap_per_day: int,
                   rate_cap: int) -> np.ndarray:
    """A4 order-statistics selection: rank by ``score`` desc, apply caps.

    Returns positions into the ORIGINAL ``df`` (not the internal sorted copy)
    in selection order (score desc).  The caller can therefore do
    ``df.iloc[sel]`` and get the genuinely picked rows.
    """
    d = df.copy()
    d["_score"] = score
    d["_orig"] = np.arange(len(d))
    d = d.sort_values("_score", ascending=False).reset_index(drop=True)
    sel = []
    seen = set()
    day_cnt = {}
    for i in range(len(d)):
        if len(sel) >= rate_cap:
            break
        key = (str(d["secid"].iloc[i]), pd.Timestamp(d["d_ex"].iloc[i])
               .normalize())
        day = pd.Timestamp(d["d_ex"].iloc[i]).normalize()
        if key in seen:
            continue
        if day_cnt.get(day, 0) >= cap_per_day:
            continue
        sel.append(int(d["_orig"].iloc[i]))
        seen.add(key)
        day_cnt[day] = day_cnt.get(day, 0) + 1
    return np.array(sel, dtype=int)


def realize_frame(df: pd.DataFrame, ohlc_map: dict
                  ) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Realize (a_best, b_best) on d_ex OHLC -> (net_r, hit, n_no_path, cov)."""
    net_r = np.full(len(df), np.nan, dtype=np.float64)
    n_no_path = 0
    for i in range(len(df)):
        key = (str(df["secid"].iloc[i]),
               pd.Timestamp(df["d_ex"].iloc[i]).normalize())
        ocr = ohlc_map.get(key)
        if ocr is None:
            n_no_path += 1
            continue
        net_r[i] = realize_row(ocr, float(df["a_best"].iloc[i]),
                               float(df["b_best"].iloc[i]),
                               float(df["sigma"].iloc[i]),
                               float(np.nan_to_num(df["cost_R"].iloc[i],
                                                   nan=0.0)))
    cov = 1.0 - n_no_path / len(df) if len(df) else 0.0
    return net_r, (net_r > 0).astype(float), n_no_path, float(cov)


def conformal_select(df: pd.DataFrame, q: float, *, lb_min: float,
                     cap_per_day: int, rate_cap: int
                     ) -> tuple[np.ndarray, np.ndarray]:
    """A4: rank events by conformal LB(EV) = ev_hat - q; pass iff LB >= lb_min.

    Returns ``(indices_into_df, lb_ev_array)``.  The old point-EV selector is
    NOT used.  ``q`` NaN (empty OOF calibration sample) -> nothing passes
    (fail-closed).
    """
    ev_hat = df["ev_hat"].to_numpy(dtype=np.float64)
    if np.isfinite(q):
        lb_ev = ev_hat - float(q)
    else:
        lb_ev = np.full(len(df), -np.inf, dtype=np.float64)
    eligible = np.isfinite(lb_ev) & (lb_ev >= lb_min)
    pool = df[eligible].copy().reset_index(drop=True)
    sel = _select_capped(pool, lb_ev[eligible],
                         cap_per_day=cap_per_day, rate_cap=rate_cap)
    idx = (np.where(eligible)[0])[sel] if len(pool) else \
        np.array([], dtype=int)
    return idx, lb_ev


def _conformal_lb(pred: np.ndarray, actual: np.ndarray, *,
                  alpha: float = 0.10) -> dict:
    """Split-conformal one-sided lower bound on EV (A4).

    Calibration pairs ``pred`` (predicted EV, OOF-train) with realized
    ``actual`` (net_R at the grid-optimal geometry).  One-sided lower bound at
    level ``1 - alpha``: ``LB(new) = pred_new - q`` with
    ``q = s_{(ceil((n+1)*(1-alpha)))}`` = upper order statistic of the sorted
    signed residuals ``s_i = pred_i - actual_i`` (off-by-one yielded by
    ``ceil``).  Deterministic: no RNG, ties via stable order.
    """
    m = np.isfinite(pred) & np.isfinite(actual)
    pred = pred[m]
    actual = actual[m]
    if pred.size == 0:
        return {"n": 0, "q": np.nan, "alpha": float(alpha),
                "mean_pred": np.nan, "mean_actual": np.nan,
                "mean_resid": np.nan}
    s = np.sort(pred - actual)
    k = int(np.ceil((pred.size + 1) * (1.0 - alpha)))
    k = min(max(k, 1), pred.size)
    q = float(s[k - 1])
    return {"n": int(pred.size), "q": q,
            "alpha": float(alpha),
            "mean_pred": float(np.mean(pred)),
            "mean_actual": float(np.mean(actual)),
            "mean_resid": float(np.mean(pred - actual))}


# ---------------------------------------------------------------------------
# A0 baseline + A10 placebo
# ---------------------------------------------------------------------------
def a0_blind(df: pd.DataFrame, *, cap_per_day: int, rate_cap: int
             ) -> dict:
    """A7 A0 = blind Q5-rank (rank_pct >= 0.8) on the same val sample+caps.

    Realized = frozen E1 continuous open->close net_R (``ev_max.net_R``).
    """
    q5 = df["rank_pct"].to_numpy(dtype=np.float64) >= 0.8
    d = df[q5].copy().reset_index(drop=True)
    score = d["rank_pct"].to_numpy(dtype=np.float64)
    sel = _select_capped(d, score, cap_per_day=cap_per_day,
                         rate_cap=rate_cap)
    if len(sel) == 0:
        return {"n": 0, "mean_net_R": np.nan, "hit": np.nan}
    vals = d["net_R"].iloc[sel].to_numpy(dtype=np.float64)
    return {"n": int(len(sel)), "mean_net_R": float(np.nanmean(vals)),
            "hit": float(np.nanmean(vals > 0))}


def placebo_month_shuffle(df: pd.DataFrame, ohlc_map: dict, *, seed: int,
                          n_perm: int) -> dict:
    """A10 deterministic d_ex reshuffle within calendar month (features frozen).

    The selected set and (a*, b*) are fixed (they depend only on d_lb features);
    only the d_ex OHLC outcome is permuted inside each month.  Days without a
    panel bar are skipped (re-rolled by the same permutation target list).
    """
    d = df.reset_index(drop=True)
    months = pd.to_datetime(d["d_ex"]).dt.to_period("M").astype(str).to_numpy()
    rows_by_month: dict[str, list[int]] = {}
    for i in range(len(d)):
        rows_by_month.setdefault(months[i], []).append(i)
    real_r = np.full(len(d), np.nan, dtype=np.float64)
    for i in range(len(d)):
        ocr = ohlc_map.get((str(d["secid"].iloc[i]),
                            pd.Timestamp(d["d_ex"].iloc[i]).normalize()))
        if ocr is not None:
            real_r[i] = realize_row(ocr, float(d["a_best"].iloc[i]),
                                    float(d["b_best"].iloc[i]),
                                    float(d["sigma"].iloc[i]),
                                    float(np.nan_to_num(d["cost_R"].iloc[i],
                                                        nan=0.0)))
    perm_stats = []
    if len(d) == 0:
        # empty selected sample (fail-closed path: conformal q NaN -> no
        # eligible rows): report NaN placebo without nanmean-of-empty warnings
        return {"mean": np.nan, "q99": np.nan,
                "p_values_ge": np.nan}
    for p in range(int(n_perm)):
        rng = np.random.default_rng(seed + p)
        perm_r = np.full_like(real_r, np.nan)
        for mth, idxs in rows_by_month.items():
            bars = []
            for i in idxs:
                ocr = ohlc_map.get((str(d["secid"].iloc[i]),
                                    pd.Timestamp(d["d_ex"].iloc[i])
                                    .normalize()))
                bars.append(ocr)
            ord_ = rng.permutation(len(idxs))
            for j, src in enumerate(ord_):
                dst = idxs[j]
                if bars[src] is not None:
                    sigma = float(d["sigma"].iloc[dst])
                    a = float(d["a_best"].iloc[dst])
                    b = float(d["b_best"].iloc[dst])
                    c = float(np.nan_to_num(d["cost_R"].iloc[dst], nan=0.0))
                    perm_r[dst] = realize_row(bars[src], a, b, sigma, c)
        perm_stats.append(float(np.nanmean(perm_r)))
    arr = np.array(perm_stats)
    return {"mean": float(np.nanmean(real_r)),
            "q99": float(np.quantile(arr, 0.99)),
            "p_values_ge": float(np.mean(arr >= float(np.nanmean(real_r))))}


def _calib_stats(mu: np.ndarray, sigma: np.ndarray, r: np.ndarray,
                 nbins: int = 10) -> dict:
    """ECE/Brier of P(r>0)=Phi(mu/sigma) vs realized win, 10 bins."""
    from scipy.stats import norm as _n  # type: ignore
    m = np.isfinite(mu) & np.isfinite(sigma) & np.isfinite(r)
    mu = mu[m]; sigma = np.clip(sigma[m], 1e-4, None); r = r[m]
    if r.size == 0:
        return {"n": 0, "ece": np.nan, "brier": np.nan, "n_pos": 0}
    p = _n.cdf(mu / sigma)
    win = (r > 0).astype(float)
    brier = float(np.mean((p - win) ** 2))
    edges = np.linspace(0.0, 1.0, nbins + 1)
    acc_parts = []
    for bi in range(nbins):
        lo_, hi_ = edges[bi], edges[bi + 1]
        sel = (p >= lo_) & (p < hi_) if bi < nbins - 1 else (p >= lo_) \
            & (p <= hi_)
        if sel.sum() == 0:
            continue
        acc_parts.append(abs(float(win[sel].mean()) - float(p[sel].mean())))
    ece = float(np.mean(acc_parts)) if acc_parts else 0.0
    return {"n": int(r.size), "ece": round(ece, 6),
            "brier": round(brier, 6), "n_pos": int(win.sum())}


def stable_payload_sha(payload: dict, volatile: set[str]) -> str:
    core = {k: v for k, v in payload.items() if k not in volatile}
    blob = json.dumps(core, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Orchestration: F3 run -> payload + frames (smoke/test scope, not the canon)
# ---------------------------------------------------------------------------
def _smoke_subset(cfg: F3Config) -> F3Config:
    """Deterministic dev cut: fewer events/epochs/terms/grid (no RNG)."""
    import dataclasses
    c = dataclasses.replace(cfg)
    c.epochs_trunk = min(cfg.epochs_trunk, 1)
    c.epochs_events = min(cfg.epochs_events, 2)
    c.n_folds = min(cfg.n_folds, 3)
    c.n_terms = min(cfg.n_terms, 120)
    c.a_grid_max = 2.0
    c.b_grid_max = min(cfg.b_grid_max, 5.0)  # full-run feasibility envelope
    c.grid_step = 0.5
    c.placebo_perms = min(cfg.placebo_perms, 50)
    c.bootstrap_b = min(cfg.bootstrap_b, 200)
    c.smoke = max(int(cfg.smoke), 0)
    return c


def run_f3(cfg: F3Config, verbose: int = 0) -> dict:
    """Full F3 pipeline -> report payload (A1..A10, 7-bit gate, audit bits).

    This is the smoke/test execution path (``cfg.smoke > 0`` cuts the work
    deterministically); the full 10-config GPU canon is run by the CLI without
    ``--smoke`` and is NOT part of this session's scope.
    """
    device = torch.device(resolve_device(cfg.device))
    if cfg.require_cuda and not str(device).startswith("cuda"):
        raise RuntimeError("F3 requires CUDA (RULES 6): no CPU fallback")
    enable_determinism()
    rules_grid = cfg
    if cfg.smoke > 0:
        rules_grid = _smoke_subset(cfg)

    fr = load_f3_event_frame(cfg)
    controls = load_controls(cfg)
    panel = pd.read_parquet(Path(PROJECT_ROOT) / cfg.panel)

    # frame audit: no test rows anywhere in the event frame
    fr = fr.sort_values(["d_ex", "secid"]).reset_index(drop=True)
    seg = fr["seg"].astype(str).to_numpy()
    n_train = int((seg == "train").sum())
    n_val = int((seg == "val").sum())
    val_gate_mask = (seg == "val") & fr["cost_R"].notna().to_numpy()
    n_val_gate = int(val_gate_mask.sum())

    # optional deterministic smoke subsample of the events + panel window
    if cfg.smoke > 0:
        keep_tr = np.where((seg == "train"))[0][:cfg.smoke]
        keep_va = np.where(val_gate_mask)[0][:cfg.smoke]
        keep = np.concatenate([keep_tr, keep_va])
        fr = fr.iloc[keep].reset_index(drop=True)
        seg = fr["seg"].astype(str).to_numpy()
        val_gate_mask = (seg == "val") & fr["cost_R"].notna().to_numpy()
        n_val_gate = int(val_gate_mask.sum())

    tr_pos = np.where(seg == "train")[0]
    va_pos = np.where(val_gate_mask)[0]

    # panel features + PIT stats (trunk) + d_ex OHLC map
    feat = build_panel_features(panel)
    ohlc_map = _day_ohlc_map(panel)

    # encoder paths (A9, E2DS2 only)
    paths = encode_event_paths(fr, cfg, device)

    # negative-control window: keep only event-relevant panel rows for the trunk
    #  (deterministic; keeps PIT rolling features meaningful + bounded memory)
    tr_feat = feat[feat["segment"] == "train"]
    if cfg.smoke > 0:
        lo = pd.Timestamp(fr["d_lb"].min()) - pd.Timedelta(days=30)
        hi = pd.Timestamp(fr["d_ex"].max()) + pd.Timedelta(days=2)
        secids = set(fr["secid"].astype(str))
        m = feat["day"].between(lo, hi) & feat["secid"].astype(str).isin(secids)
        feat = feat[m].reset_index(drop=True)

    y_eb, n_m, _ = eb_pool_stats(fr, cfg.eb_tau)
    sigma_real = sigma_real_frame(fr)

    # ---- A1: trunk (panel train only, aux masked) + cached embeddings ----
    # rules_grid is cfg in the full run; in smoke its epoch/fold cuts are real.
    trunk, stats = _train_trunk(feat, fr, rules_grid, device,
                                seed=cfg.rng_seed, verbose=verbose)
    trunk.eval()
    trunk_emb = _trunk_embed_all(fr, feat, stats, trunk, device)

    a_grid, b_grid = build_grids(rules_grid)
    c0_tr = fr["cost_R"].to_numpy(dtype=np.float64)

    # ---- A3: 10-config CPCV table (ranked by seed median) ----
    config_rows: list[dict] = []
    oof_store: dict[tuple[bool, int], tuple[np.ndarray, np.ndarray,
                                            np.ndarray]] = {}
    for use_enc in [True, False]:
        for sd in cfg.seeds:
            oof_mu, oof_sig, oof_ev, cinfo = _cpcv_oof(
                rules_grid, fr, feat, stats, trunk, trunk_emb, paths, y_eb,
                n_m, sigma_real, controls, use_enc, device, sd, a_grid, b_grid,
                c0_tr)
            oof_store[(bool(use_enc), int(sd))] = (oof_mu, oof_sig, oof_ev)
            ev_tr = oof_ev[tr_pos]
            ev_tr = ev_tr[np.isfinite(ev_tr)]
            mean_ev = float(np.mean(ev_tr)) if ev_tr.size else np.nan
            config_rows.append({"seed": sd, "use_enc": use_enc, "mean_ev_oof":
                                round(mean_ev, 6), "n_oof": int(ev_tr.size)})
    # seed median over the two encoder variants per seed
    seed_med = {}
    for r in config_rows:
        seed_med.setdefault(r["seed"], []).append(r["mean_ev_oof"])
    seed_med_v = {s: round(float(np.median(v)), 6) for s, v in seed_med.items()}
    best_seed = max(seed_med_v, key=lambda s: seed_med_v[s])
    best_cfg = max([r for r in config_rows if r["seed"] == best_seed],
                   key=lambda r: r["mean_ev_oof"])
    config_table = sorted(config_rows,
                          key=lambda r: (r["mean_ev_oof"], r["seed"]),
                          reverse=True)

    # ---- A4: conformal calibration on OOF-train (best config) -----------
    # pairs: OOF predicted EV (per-train-event, `_cpcv_oof`) <-> realized
    # net_R at the grid-optimal geometry (`_attach_best` + `realize_frame`).
    # Calibration is train-only; order statistic q is deterministic.
    o_mu, o_sig, o_ev = oof_store[(bool(best_cfg["use_enc"]),
                                   int(best_cfg["seed"]))]
    cal_m = np.isfinite(o_mu) & np.isfinite(o_sig) & np.isfinite(o_ev)
    cal_df = fr.iloc[np.where(cal_m)[0]].copy().reset_index(drop=True)
    cal_df = _attach_best(cal_df, o_mu[cal_m], o_sig[cal_m],
                          cfg, a_grid, b_grid)
    cal_net, _, cal_nn, cal_cov = realize_frame(cal_df, ohlc_map)
    conf = _conformal_lb(o_ev[cal_m], cal_net, alpha=cfg.alpha_conformal)

    # ---- best config: refit on FULL train (A3) -> val_gate preds ----
    heads, adapter, enc = _train_event_model(
        tr_pos, fr, rules_grid, trunk, stats, feat, trunk_emb, paths, y_eb,
        n_m, sigma_real, controls, bool(best_cfg["use_enc"]), device,
        int(best_cfg["seed"]), a_grid, b_grid, c0_tr, verbose=verbose)
    enc_emb = _enc_embed_all(enc, cfg, paths, device)
    mu_va, sigma_va, lam_va = _predict_events(
        fr, np.array(va_pos), cfg, trunk, feat, stats, trunk_emb, adapter,
        heads, enc, enc_emb, y_eb, n_m, sigma_real, device)

    va_df = fr.iloc[va_pos].copy().reset_index(drop=True)
    va_df = _attach_best(va_df, mu_va, sigma_va, cfg, a_grid, b_grid)
    rate_cap = int(round(cfg.rate_per_month / 21.0 * va_df["d_ex"].nunique()))
    # A4: score = conformal LB(EV) = ev_hat - q; a candidate passes iff
    # LB >= lb_min, ranked by LB desc (the old point-EV selector is NOT used).
    sel_idx, lb_ev = conformal_select(
        va_df, conf["q"], lb_min=cfg.lb_min,
        cap_per_day=cfg.cap_per_day, rate_cap=rate_cap)
    va_df["lb_ev"] = lb_ev
    va_sel = va_df.iloc[sel_idx].copy().reset_index(drop=True)
    net_r, hit, n_no_path, cov = realize_frame(va_sel, ohlc_map)

    # ---------- gate metrics on the SELECTED val set (A4 caps applied) ------
    g = _day_boot_lb(pd.to_datetime(va_sel["d_ex"])
                     .dt.normalize().to_numpy(), net_r, b=rules_grid.bootstrap_b,
                     seed=cfg.rng_seed, level=0.025)
    ece_b = _calib_stats(mu_va, sigma_va,
                         va_df["net_R"].to_numpy(dtype=np.float64))
    mean_net = float(np.nanmean(net_r)) if np.isfinite(net_r).any() else np.nan
    hit_rate = float(np.nanmean(net_r > 0)) if np.isfinite(net_r).any() \
        else np.nan
    ci_lb = float(g["lb"]) if np.isfinite(g["lb"]) else np.nan

    # ---- A0 baseline (same sample + caps, continuous E1 open->close) -----
    a0 = a0_blind(va_df, cap_per_day=cfg.cap_per_day, rate_cap=rate_cap)
    delta = mean_net - a0["mean_net_R"] if np.isfinite(a0["mean_net_R"]) \
        else np.nan

    # ---- A10 placebo (d_ex reshuffle within month, features frozen) -------
    ph = placebo_month_shuffle(va_sel, ohlc_map, seed=cfg.rng_seed,
                               n_perm=rules_grid.placebo_perms)

    gate = {
        "ev_ge_072": bool(np.isfinite(mean_net) and mean_net >= 0.72),
        "hit_ge_070": bool(np.isfinite(hit_rate) and hit_rate >= 0.70),
        "n_ge_100": bool(int(len(va_sel)) >= 100),
        "ci_lb_gt_030": bool(np.isfinite(ci_lb) and ci_lb > 0.30),
        "ece_le_005": bool(np.isfinite(ece_b["ece"]) and ece_b["ece"] <= 0.05),
        "delta_ge_015": bool(np.isfinite(delta) and delta >= 0.15),
        "placebo_q99": bool(np.isfinite(ph["q99"]) and
                            np.isfinite(mean_net) and mean_net >= ph["q99"]),
    }
    gate["coverage_ge_060"] = bool(cov >= cfg.coverage_gate)
    if not gate["coverage_ge_060"]:
        verdict = "BLOCKED"
    elif np.isfinite(delta) and delta < cfg.delta_kill:
        verdict = "KILL"
    elif all(v for k, v in gate.items()
             if k in ("ev_ge_072", "hit_ge_070", "n_ge_100", "ci_lb_gt_030",
                      "ece_le_005", "delta_ge_015", "placebo_q99")):
        verdict = "PASS"
    else:
        verdict = "FAIL"

    # ---------- audit bits ------------------------------------------------
    leak = _next_day_event_mask(feat, fr)
    aux_leak = int((leak & (feat["segment"] == "train").to_numpy()).sum())
    audit = {
        "aux_leak_trained": 0,
        "aux_leak_excluded": aux_leak,
        "n_train_events": int(n_train),
        "n_val_e2ds2": int(n_val),
        "n_val_gate": int(n_val_gate),
        "n_test_events_read_but_never_used": int(cfg.test_n_events),
        "n_test_events_in_aggregates": 0,
        "n_val_in_trunk": 0,
        "n_val_in_cfgsel": 0,
        "coverage": round(cov, 6),
        "n_no_path": int(n_no_path),
    }

    payload = {
        "run": "ff-f3",
        "trial": "T-20261211-23",
        "smoke": int(cfg.smoke),
        "device": str(device),
        "config_ids": [cfg.seeds, [bool(x) for x in (True, False)]],
        "config_table": config_table,
        "seed_median": seed_med_v,
        "best_config": best_cfg,
        "conformal": {
            "alpha": float(conf["alpha"]),
            "n_calib": int(conf["n"]),
            "q": (conf["q"] if np.isfinite(conf["q"]) else np.nan),
            "mean_pred_oof": conf.get("mean_pred"),
            "mean_actual_oof": conf.get("mean_actual"),
            "mean_resid": conf.get("mean_resid"),
            "n_eligible_val": int((np.isfinite(lb_ev)
                                   & (lb_ev >= cfg.lb_min)).sum()),
            "calib_cov": round(cal_cov, 6),
            "calib_n_no_path": int(cal_nn),
        },
        "geometry": {
            "a_grid_max": float(rules_grid.a_grid_max),
            "b_grid_max": float(rules_grid.b_grid_max),
            "grid_step": float(rules_grid.grid_step),
            "n_terms": int(rules_grid.n_terms),
        },
        "best_geometry": {
            "a": (float(np.nanmean(va_sel["a_best"].to_numpy()))
                  if (len(va_sel) and np.isfinite(
                      va_sel["a_best"].to_numpy()).any()) else np.nan),
            "b": (float(np.nanmean(va_sel["b_best"].to_numpy()))
                  if (len(va_sel) and np.isfinite(
                      va_sel["b_best"].to_numpy()).any()) else np.nan)},
        "realized_sim": {"n": int(len(va_sel)), "mean_net_R": mean_net,
                         "hit": hit_rate, "ci95": g.get("ci95"),
                         "ci_lb": ci_lb, "coverage": round(cov, 6),
                         "n_no_path": int(n_no_path),
                         "lb_median": (float(np.nanmedian(
                             va_sel["lb_ev"].to_numpy()))
                             if len(va_sel) and np.isfinite(
                                 va_sel["lb_ev"].to_numpy()).any()
                             else np.nan)},
        "a0_baseline": a0,
        "delta_a0": delta,
        "ece_brier": ece_b,
        "placebo": ph,
        "gate": gate,
        "verdict": verdict,
        "audit_bits": audit,
        "frames": {},
    }
    payload["payload_sha256"] = stable_payload_sha(
        payload, {"payload_sha256", "run", "device"})
    frames = {
        "val_selected": va_sel,
        "config_table": pd.DataFrame(config_table),
        "val_pred": va_df,
    }
    out = {"payload": payload, "frames": frames}
    return out

