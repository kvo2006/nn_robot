"""Selection-bias / multiple-comparison audit for the W4 acceptance step.

Pure, deterministic, CPU-only. Dependencies: stdlib (math, itertools, typing)
+ numpy + ``nn_robot.backtest.metrics.wilson_lower_bound``. No network, no GPU,
no model loads, no reading of frozen artifacts -- everything works on synthetic
fixtures and generic inputs, so the harness can be built and tested *before* the
W2 model lands.

Protocol mirrored from P9-B (``reports/pbo-P9.md`` section *Method* and its
script ``.tmp/pbo_cpcv.py``; NOTE-20261203-P9-NO-GO.md section 4):

* `pboc_cscv` -- **CSCV / PBO** (Bailey, Borwein & Lopez de Prado, *The
  Probability of Backtest Overfitting*, 2015). Input ``M[S x T]`` is a matrix of
  per-fold OOS strategy metrics (e.g. AUC-PR), exactly the P9-B ``M12``/``M4``
  layout. For each complementary pair ``(C, Cbar)``, ``|C| = floor(T/2)``:
  ``n* = argmax_s mean(M[s, C])``; relative OOS rank
  ``omega = (1/S) * sum_s I(M[s, Cbar] <= M[n*, Cbar])``; **PBO = fraction of
  pairs with omega <= 0.5**. P9-B enumerated **all** ``C(7,3)=35`` pairs -- pass
  ``n_splits_cv=0`` to reproduce exactly; a positive ``n_splits_cv`` bounds the
  CSCV work by sampling that many distinct pairs (deterministic, seeded) when
  the pair space is larger (divergence from P9-B documented here).
  **Enumeration safeguard:** full enumeration is only allowed while
  ``C(t, floor(t/2)) <= _MAX_FULL_ENUM_PAIRS``; otherwise ``n_splits_cv=0``
  raises instead of materializing an astronomical list (regression: 2026-12-04
  ``_complementary_pairs`` built ``list(combinations(range(299),149))`` ~ 4e88
  tuples -> 150+ GiB -> machine hang). Large pair spaces must always be sampled.
  *Deflated PBO* -- the same CSCV statistic under a permutation null that
  permutes strategy labels within each fold (P9-B ``perm_null_emax``): we report
  the null mean/std, a z-score and ``p = P(PBO_null <= PBO_obs)``.
  *Maximum Sharpe ratio under repetition* -- the expected max of ``N`` iid
  standard normals ``zbar(N)``; scaled to a Sharpe estimate ``zbar(N)/sqrt(n-1)``
  when ``n_obs`` is supplied (this is exactly the deflated threshold
  ``SR* = sigma_SR * zbar(N)`` used by :func:`deflated_sharpe`).

* `deflated_sharpe` -- Bailey & Lopez de Prado, *The Deflated Sharpe Ratio*
  (2014): ``sigma_SR = 1/sqrt(n_obs-1)`` (null, zero skew, kurtosis 3);
  ``SR* = sigma_SR * zbar(N)``;
  ``PSR = Phi( (SR_obs-SR*) * sqrt(n_obs-1) / sqrt(1 + 0.5*SR_obs^2) )``.

* `deflated_aupr` -- order-statistic analogue used in P9-B section 3.2:
  ``E[max|N] = mu0 + sigma*zbar(N)``,
  ``P(max_N >= x) = 1 - Phi((x-mu0)/sigma)^N`` (P9-B: mu0 = leave-one-out family
  mean, honest fold-noise scale ``sigma = 0.031``).

* `selection_lift_audit` -- reporting helper comparing a final candidate's val
  metrics against the recorded controls (``random@20`` + ``always_long``) and
  flagging the pre-registered W2 acceptance (hit >= 0.70, EV >= 0.75R;
  TRIALS.md section W2). Pure reporting -- it never takes a decision.

Pre-registered deflation tally for the W4 cycle: **N = 91 trials**
(TRIALS.md *Itogo*: 74 sweep combos + 12 W1 units + 5 seeds of one
architecture), used as the conservative ``N`` for deflation unless overridden.
"""
from __future__ import annotations

import math
from collections import Counter
from itertools import combinations
from typing import Any, Sequence

import numpy as np

from nn_robot.backtest.metrics import wilson_lower_bound

# --- protocol constants (documented, no magic numbers) -----------------------
GAMMA = 0.5772156649015329  # Euler-Mascheroni constant (Bailey & Lopez de Prado)
PBO_MEDIAN = 0.5            # omega threshold defining "backtest overfitting"
PBO_ACCEPT_MAX = 0.30       # W4 pre-registration (TRIALS.md T-20261203-13): PBO <= 0.30
W2_ACCEPT_HIT = 0.70        # W2 acceptance: hit rate @ 8-10 trades/month (TRIALS.md W2)
W2_ACCEPT_EV = 0.75         # W2 acceptance: EV >= +0.75R per decision
W2_ACCEPT_WILSON = 0.60     # diagnostic 95% Wilson LB (RULES.md 3.1, not a W2 gate)
W2_TRIGGER_MIN = 7.5        # trigger band, trades/month (TRIALS.md W2)
W2_TRIGGER_MAX = 10.0
AUPR_NULL_MU0 = 0.10        # default noise AUC-PR location (caller passes family LOO)
AUPR_NULL_SIGMA = 0.031     # P9-B "honest per-fold noise" scale (pbo-P9.md section 3.2)
DEFAULT_SD_R = 1.033        # P9-B value (raw frozen labels, NOTE-20261202)
_Z_CI_LOW, _Z_CI_HIGH = 2.5, 97.5  # percentile CI for the omega distribution


# ---------------------------------------------------------------------------
# Normal CDF / PPF (no scipy; stdlib math + Acklam's rational approximation)
# ---------------------------------------------------------------------------

def normal_cdf(x: float) -> float:
    """CDF of the standard normal via ``erfc`` (exact to machine precision)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise TypeError(f"x must be a number, got {x!r}")
    if not math.isfinite(float(x)):
        raise ValueError(f"x must be finite, got {x!r}")
    return 0.5 * math.erfc(-float(x) / math.sqrt(2.0))


def _normal_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


_NORMAL_PPF_RANGE_STEP = 1.0          # initial half-width before doubling
_NORMAL_PPF_BISECTS = 64              # ~ 6.7e-11 absolute bracket width from +/-38
_NORMAL_PPF_NEWTON = 3                # polish to machine precision


def normal_ppf(p: float) -> float:
    """Inverse standard-normal CDF.

    Self-contained: bracket ``[lo, hi]`` by doubling the half-width until it
    encloses the quantile, then bisect (``_NORMAL_PPF_BISECTS`` steps) and
    polish with ``_NORMAL_PPF_NEWTON`` Newton steps on ``erfc``. Deterministic
    and accurate to ~1e-11 absolute (no external coefficients to get wrong).
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise TypeError(f"p must be a number, got {p!r}")
    p = float(p)
    if not (0.0 < p < 1.0):
        raise ValueError(f"p must be strictly inside (0, 1), got {p!r}")

    if p == 0.5:
        return 0.0
    hi = _NORMAL_PPF_RANGE_STEP
    while not (normal_cdf(hi) >= p and normal_cdf(-hi) <= p):
        hi *= 2.0
    lo = -hi
    for _ in range(_NORMAL_PPF_BISECTS):
        mid = 0.5 * (lo + hi)
        if normal_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    x = 0.5 * (lo + hi)
    for _ in range(_NORMAL_PPF_NEWTON):
        err = normal_cdf(x) - p
        if err == 0.0:
            break
        x -= err / _normal_pdf(x)
    return x


def zbar(n_trials: int) -> float:
    """Expected maximum of ``n_trials`` iid standard normals
    (Bailey & Lopez de Prado 2014, eq. for zbar with gamma = EM constant;
    P9-B ``.tmp/pbo_cpcv.py`` `zbar` verbatim). ``n_trials == 1`` -> 0 (the
    max of a single draw is the draw itself; the gamma formula diverges at 1)."""
    if isinstance(n_trials, bool) or not isinstance(n_trials, (int, np.integer)):
        raise TypeError(f"n_trials must be an int, got {n_trials!r}")
    n = int(n_trials)
    if n < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials!r}")
    if n == 1:
        return 0.0
    return (
        (1.0 - GAMMA) * normal_ppf(1.0 - 1.0 / n)
        + GAMMA * normal_ppf(1.0 - 1.0 / (n * math.e))
    )


# ---------------------------------------------------------------------------
# CSCV / PBO (P9-B protocol)
# ---------------------------------------------------------------------------

def _pair_indicator(pairs: Sequence[tuple[int, ...]], t: int) -> np.ndarray:
    """``len(pairs) x T`` boolean indicator of which columns are IN the IS part."""
    U = np.zeros((len(pairs), t), dtype=np.float64)
    for i, cols in enumerate(pairs):
        U[i, list(cols)] = 1.0
    return U


def _cscv_from_U(M: np.ndarray, U: np.ndarray, k: int) -> dict[str, Any]:
    """CSCV statistics from a pre-built pair-indicator matrix (vectorised).

    ``M``: S x T; ``U``: P x T (1 = IS column); ``k = floor(T/2)``. Returns
    PBO (<= and < 0.5), the omega distribution, rank-reversal fraction and
    IS-best strategy counts per pair.
    """
    s, t = M.shape
    n_pairs = U.shape[0]
    mC = (U @ M.T) / k                        # P x S  (IS means)
    mCbar = ((1.0 - U) @ M.T) / (t - k)       # P x S  (OOS means)
    rows = np.arange(n_pairs)
    nstar = np.argmax(mC, axis=1)             # IS-best strategy per pair
    best_oos = mCbar[rows, nstar][:, None]
    w_le = np.mean(mCbar <= best_oos, axis=1)  # relative OOS rank (ties counted)
    w_lt = np.mean(mCbar < best_oos, axis=1)
    ci_low, ci_high = tuple(np.percentile(w_le, [_Z_CI_LOW, _Z_CI_HIGH]))
    counts = Counter(int(i) for i in nstar)
    return {
        "S": int(s),
        "T": int(t),
        "n_pairs": n_pairs,
        "PBO_le_0.5": float(np.mean(w_le <= PBO_MEDIAN + 1e-15)),
        "PBO_lt_0.5": float(np.mean(w_lt < PBO_MEDIAN)),
        "rel_rank_mean": float(w_le.mean()),
        "rel_rank_std": float(w_le.std(ddof=1) if n_pairs > 1 else w_le.std()),
        "rel_rank_ci_low": float(ci_low),
        "rel_rank_ci_high": float(ci_high),
        "frac_rank_reversal": float(np.mean(nstar != np.argmax(mCbar, axis=1))),
        "is_best_counts": dict(counts),
    }


#: Hard cap for full (exhaustive) enumeration of complementary pairs. Above it
#: we refuse to materialize ``C(t, floor(t/2))`` tuples -- passing
#: ``n_splits_cv=0`` (or ``>= total``) would otherwise blow up combinatorially
#: (incident 2026-12-04: t=299 -> C(299,149) ~ 4e88 tuples, >150 GiB, machine
#: hang). Large pair spaces are always *sampled*, never enumerated.
_MAX_FULL_ENUM_PAIRS = 1_000_000


def _combination_at_rank(n: int, k: int, rank: int) -> tuple[int, ...]:
    """The ``rank``-th ``k``-combination of ``range(n)`` in lexicographic order.

    O(k) memory, no enumeration. ``rank`` in ``[0, C(n, k))``; produces exactly
    the ordering of ``itertools.combinations(range(n), k)``, so sampled pairs
    are identical to indexing a full (small) enumeration list -- deterministic
    and comparable.
    """
    if not 0 <= rank < math.comb(n, k):
        raise ValueError(f"rank {rank} out of [0, C({n},{k}))")
    result: list[int] = []
    prev = -1
    for i in range(k):
        c = prev + 1
        while True:
            cnt = math.comb(n - c - 1, k - i - 1)
            if rank < cnt:
                break
            rank -= cnt
            c += 1
        result.append(c)
        prev = c
    return tuple(result)


def _sample_ranks(total: int, n: int, rng: np.random.Generator) -> list[int]:
    """Sample ``n`` distinct integer ranks in ``[0, total)`` deterministically.

    Never materializes ``total`` (which may be astronomically large): draws
    uniform doubles in ``[0, 1)`` and maps them onto the rank axis. For any
    realistic ``total`` (>= C(1e6, 2)) sampled ranks are distinct with
    probability ~1; a bounded guard handles a residual collision instead of
    looping unboundedly.
    """
    if n <= 0:
        return []
    ranks: set[int] = set()
    need = int(n)
    guard = 0
    while need > 0:
        guard += 1
        if guard > 10_000:
            raise RuntimeError(
                f"could not sample {n} distinct ranks in [0, {total})")
        u = rng.random(need)
        ranks.update(int(u[i] * total) for i in range(need))
        need = int(n) - len(ranks)
    return sorted(ranks)


def _complementary_pairs(
    t: int, n_splits_cv: int, rng: np.random.Generator
) -> tuple[list[tuple[int, ...]], bool]:
    """Complementary pair list ``C( t, floor(t/2) )``.

    ``n_splits_cv <= 0`` or ``>= total`` -> full enumeration (P9-B exact) when
    the pair space is enumerable (``<= _MAX_FULL_ENUM_PAIRS``); otherwise
    *raises* (fail-fast) rather than materializing an astronomical list. A
    positive ``n_splits_cv < total`` samples that many distinct pairs
    deterministically using the same (lexicographic) ordering as full
    enumeration, so numbers stay comparable.
    """
    k = t // 2
    total = math.comb(t, k)                 # cheap big-int; no materialization
    if n_splits_cv <= 0 or n_splits_cv >= total:
        if total > _MAX_FULL_ENUM_PAIRS:
            raise ValueError(
                f"full enumeration of C({t}, {k}) = {total} complementary "
                f"pairs is not feasible (cap {_MAX_FULL_ENUM_PAIRS}); pass a "
                f"positive n_splits_cv < {total} to sample deterministically")
        return list(combinations(range(t), k)), True
    idx = _sample_ranks(int(total), int(n_splits_cv), rng)
    return [_combination_at_rank(t, k, int(r)) for r in idx], False


def pboc_cscv(
    M: np.ndarray,
    n_splits_cv: int = 16,
    n_trials: int = 1000,
    seed: int = 42,
    *,
    n_obs: int | None = None,
    names: Sequence[str] | None = None,
    n_deflation: int | None = None,
) -> dict[str, Any]:
    """CSCV/PBO + deflated PBO + maximum-Sharpe-under-repetition audit.

    ``M`` is the ``S x T`` per-fold OOS metric matrix (strategies x folds) --
    the P9-B layout (e.g. per-seed rows of AUC-PR). ``n_splits_cv`` bounds the
    complementary pairs (default 16; ``0`` -> full enumeration, P9-B exact).
    ``n_trials`` is the permutation-null sample size for the *deflated* PBO.

    Returns a dict with ``PBO_le_0.5`` / ``PBO_lt_0.5``, the omega distribution
    + percentile CI, rank-reversal fraction, IS-best counts, the permutation
    null of the PBO (``null`` block + ``deflated_pbo``) and the maximum Sharpe
    under repetition (``expected_max_normal`` and, when ``n_obs`` is given,
    ``max_sharpe_repetition``). Deterministic for a fixed ``seed``.
    """
    M = np.asarray(M, dtype=np.float64)
    if M.ndim != 2:
        raise ValueError(
            f"paths must be a 2-D strategy x fold matrix, got ndim={M.ndim}")
    if M.shape[0] < 2:
        raise ValueError(f"need >= 2 strategies, got {M.shape[0]}")
    if M.shape[1] < 4:
        raise ValueError(f"need >= 4 folds/columns, got {M.shape[1]}")
    if not np.all(np.isfinite(M)):
        raise ValueError("paths contains NaN or inf")
    if isinstance(n_splits_cv, bool) or not isinstance(
            n_splits_cv, (int, np.integer)):
        raise TypeError(f"n_splits_cv must be an int, got {n_splits_cv!r}")
    if int(n_splits_cv) < 0:
        raise ValueError(f"n_splits_cv must be >= 0, got {n_splits_cv!r}")
    if isinstance(n_trials, bool) or not isinstance(
            n_trials, (int, np.integer)):
        raise TypeError(f"n_trials must be an int, got {n_trials!r}")
    if int(n_trials) < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials!r}")

    t = M.shape[1]
    rng = np.random.default_rng(seed)
    pairs, full_enum = _complementary_pairs(t, int(n_splits_cv), rng)
    U = _pair_indicator(pairs, t)
    obs = _cscv_from_U(M, U, t // 2)

    # deflated PBO: hold the pair structure fixed, permute strategy labels
    # within each fold (P9-B perm_null_emax), recompute the CSCV statistic.
    nulls = np.empty(int(n_trials), dtype=np.float64)
    for b in range(int(n_trials)):
        Mp = M.copy()
        for col in range(t):
            Mp[:, col] = rng.permutation(M[:, col])
        nulls[b] = _cscv_from_U(Mp, U, t // 2)["PBO_le_0.5"]
    pbo_obs = obs["PBO_le_0.5"]
    null_mean = float(nulls.mean())
    null_std = float(nulls.std(ddof=1)) if int(n_trials) > 1 else float(nulls.std())
    z_pbo = float((pbo_obs - null_mean) / null_std) if null_std > 0.0 else None
    pbo_null_p = float((nulls <= pbo_obs + 1e-15).mean())

    n_def = int(n_deflation if n_deflation is not None else int(n_trials))
    emax_z = zbar(n_def)
    ret: dict[str, Any] = {
        "S": obs["S"],
        "T": obs["T"],
        "n_pairs": obs["n_pairs"],
        "n_splits_cv_requested": int(n_splits_cv),
        "full_enumeration": bool(full_enum),
        "PBO_le_0.5": pbo_obs,
        "PBO_lt_0.5": obs["PBO_lt_0.5"],
        "pbo_accept_max": PBO_ACCEPT_MAX,
        "rel_rank_mean": obs["rel_rank_mean"],
        "rel_rank_std": obs["rel_rank_std"],
        "rel_rank_ci_low": obs["rel_rank_ci_low"],
        "rel_rank_ci_high": obs["rel_rank_ci_high"],
        "frac_rank_reversal": obs["frac_rank_reversal"],
        "is_best_counts": obs["is_best_counts"],
        "deflated_pbo": {
            "n_trials": int(n_trials),
            "null_mean": null_mean,
            "null_std": null_std,
            "z": z_pbo,
            "p_null_le_obs": pbo_null_p,
            "obs_minus_null_mean": float(pbo_obs - null_mean),
        },
        "expected_max_normal": float(emax_z),
        "max_sharpe_repetition": None,
        "n_deflation": int(n_def),
        "seed": int(seed),
    }
    if n_obs is not None:
        n = int(n_obs)
        if n < 2:
            raise ValueError(f"n_obs must be >= 2, got {n_obs}")
        ret["max_sharpe_repetition"] = float(emax_z / math.sqrt(max(n - 1, 1)))
    if names is not None:
        if len(names) != M.shape[0]:
            raise ValueError(
                f"names ({len(names)}) must match n strategies ({M.shape[0]})")
        ret["is_best_names"] = {
            str(names[k]): v for k, v in obs["is_best_counts"].items()}
    return ret


# ---------------------------------------------------------------------------
# Deflated Sharpe / AUC-PR (P9-B section 3)
# ---------------------------------------------------------------------------

def deflated_sharpe(
    sharpe_obs: float, n_obs: int, n_trials: int
) -> dict[str, Any]:
    """Deflated Sharpe ratio (Bailey & Lopez de Prado 2014; P9-B section 3.1).

    ``sharpe_obs`` is the **per-observation** (per-trade/per-decision) Sharpe;
    ``n_obs`` the number of observations the SR estimate is based on; ``n_trials``
    the number of trials N used for deflation (W4 cycle: 91, TRIALS.md).

    ``sigma_SR = 1/sqrt(n_obs-1)`` (null), ``SR* = sigma_SR * zbar(N)`` and
    ``PSR = Phi( (SR_obs-SR*) * sqrt(n_obs-1) / sqrt(1 + 0.5*SR_obs^2) )`` with
    gamma3 = 0, gamma4 = 3 (conservative). A single trial (``n_trials == 1``)
    yields ``SR* = 0``, so the deflated threshold is ~0 (no multiplicity).
    """
    if isinstance(sharpe_obs, bool) or not isinstance(
            sharpe_obs, (int, float, np.floating)):
        raise TypeError(f"sharpe_obs must be a number, got {sharpe_obs!r}")
    sharpe_obs = float(sharpe_obs)
    if not math.isfinite(sharpe_obs):
        raise ValueError(f"sharpe_obs must be finite, got {sharpe_obs!r}")
    if isinstance(n_obs, bool) or not isinstance(n_obs, (int, np.integer)):
        raise TypeError(f"n_obs must be an int, got {n_obs!r}")
    n = int(n_obs)
    if n < 2:
        raise ValueError(f"n_obs must be >= 2, got {n_obs}")
    if isinstance(n_trials, bool) or not isinstance(
            n_trials, (int, np.integer)):
        raise TypeError(f"n_trials must be an int, got {n_trials!r}")
    nt = int(n_trials)
    if nt < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials!r}")

    sigma_sr = 1.0 / math.sqrt(max(n - 1, 1))
    sr_star = sigma_sr * zbar(nt)
    z = (sharpe_obs - sr_star) * math.sqrt(n - 1) / math.sqrt(
        1.0 + 0.5 * sharpe_obs * sharpe_obs
    )
    psr = normal_cdf(z)
    return {
        "sharpe_obs": sharpe_obs,
        "n_obs": n,
        "n_trials": nt,
        "sigma_sharpe": sigma_sr,
        "sr_star": sr_star,
        "psr": psr,
        "psr_95_gate": bool(psr >= 0.95),
    }


def deflated_aupr(
    auc_obs: float,
    n_trials: int,
    *,
    mu0: float = AUPR_NULL_MU0,
    sigma: float = AUPR_NULL_SIGMA,
) -> dict[str, Any]:
    """Deflated AUC-PR (order-statistic analogue, P9-B section 3.2).

    ``E[max|N] = mu0 + sigma*zbar(N)`` and
    ``P(max_N >= x) = 1 - Phi((x-mu0)/sigma)^N`` where ``mu0`` is the
    leave-one-out family mean and ``sigma`` an honest fold-noise scale
    (P9-B used ``sigma = 0.031``). Both are *inputs*: the caller passes the
    family LOO mean and fold-noise sigma computed from the actual candidate
    family; their defaults only make the pure function callable standalone.

    ``p_beat_max`` is the multiplicity-adjusted p-value (P9-B's
    ``P(max|N) >= observed``): **small** means the observed AUC-PR is unlikely
    under the noise max (significant); **large** (~1, P9-B D2 -> 0.98) means the
    observed is unremarkable. Computed without float saturation via ``expm1`` so
    extreme outliers report a tiny (``> 0``) value instead of an artefactual 0.
    """
    if isinstance(auc_obs, bool) or not isinstance(
            auc_obs, (int, float, np.floating)):
        raise TypeError(f"auc_obs must be a number, got {auc_obs!r}")
    auc_obs = float(auc_obs)
    if not math.isfinite(auc_obs):
        raise ValueError(f"auc_obs must be finite, got {auc_obs!r}")
    if isinstance(n_trials, bool) or not isinstance(
            n_trials, (int, np.integer)):
        raise TypeError(f"n_trials must be an int, got {n_trials!r}")
    nt = int(n_trials)
    if nt < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials!r}")
    if not math.isfinite(float(mu0)) or not math.isfinite(float(sigma)):
        raise ValueError("mu0/sigma must be finite")

    e_max = float(mu0) + float(sigma) * zbar(nt)
    if float(sigma) <= 0.0:
        # degenerate null width (P9-B p_max_ge behaviour): no spread to explain
        p_beat = 1.0
    else:
        z = (auc_obs - float(mu0)) / float(sigma)
        # tail P(Z > z) via erfc; P(max_N >= z) = 1 - (1 - tail)^N computed
        # through expm1 so extreme outliers report a tiny (> 0) value instead
        # of an artefactual 0.0 / 1.0 from float saturation of phi**N.
        phi_bar = min(max(0.5 * math.erfc(z / math.sqrt(2.0)), 0.0), 1.0)
        p_beat = -math.expm1(nt * math.log1p(-phi_bar))
        p_beat = min(max(p_beat, 0.0), 1.0)
    return {
        "auc_obs": auc_obs,
        "n_trials": nt,
        "mu0": float(mu0),
        "sigma": float(sigma),
        "e_max_null": e_max,
        "p_beat_max": p_beat,
        "beats_emax": bool(auc_obs >= e_max),
    }


# ---------------------------------------------------------------------------
# Candidate lift audit (report-only; no decision-making)
# ---------------------------------------------------------------------------

def _as_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be numeric or None, got {value!r}")
    v = float(value)
    if math.isnan(v):
        return None
    return v


def selection_lift_audit(
    candidate: dict[str, Any], protocol: str = "threshold"
) -> dict[str, Any]:
    """Compare a final candidate's val metrics against the recorded nulls.

    ``candidate`` schema (flexible, documented; all keys optional except
    ``precision``/``ev_net`` sensible defaults):

    * ``precision``, ``ev_net``, ``auc_pr``, ``n_selected``, ``n_hits``,
      ``rate_per_month``, ``wilson_lb_95`` (reported, optional),
      ``ev_basis``, ``protocol``.
    * ``random``: ``{"mean", "std", "n_pick", "seeds": [...]}`` -- the judge's
      random@rate control (eval_harness ``random`` block).
    * ``random_auc``: ``{"mean", "std"}`` optional null for ``auc_pr``.
    * ``always_long``: ``{"precision", "n", "n_hits"}`` optional.
    * ``per_seed``: list of ``{"seed", "precision", "n_hits", "auc_pr"}``
      (MED-3 per-seed predictions, optional).

    Returns a report dict with control z/p values, Wilson LB (recomputed via
    ``metrics.wilson_lower_bound`` when ``n_hits``/``n_selected`` are known), the
    pre-registered W2 acceptance flags (hit >= 0.70 & EV >= 0.75R,
    trigger 7.5-10/month, Wilson LB == 0.60 diagnostic) and the combined
    ``clears_w2_acceptance`` flag. Reporting only -- the orchestrator decides.
    """
    if not isinstance(candidate, dict):
        raise TypeError("candidate must be a dict")
    protocol = str(protocol)
    assert protocol in ("threshold", "forced_k"), protocol

    precision = _as_float(candidate.get("precision"), "precision")
    ev_net = _as_float(candidate.get("ev_net"), "ev_net")
    auc_pr = _as_float(candidate.get("auc_pr"), "auc_pr")
    n_selected = candidate.get("n_selected")
    if isinstance(n_selected, bool) or not isinstance(
            n_selected, (int, np.integer)) or int(n_selected) < 0:
        raise ValueError(f"n_selected must be a non-negative int, got {n_selected!r}")
    n_selected = int(n_selected)
    n_hits = candidate.get("n_hits")
    if n_hits is None and precision is not None and n_selected:
        n_hits = int(round(precision * n_selected))
    if n_hits is None:
        wilson = None
        wilson_source = None
    else:
        if isinstance(n_hits, bool) or not isinstance(
                n_hits, (int, np.integer)):
            raise TypeError(f"n_hits must be an int, got {n_hits!r}")
        n_hits = int(n_hits)
        wilson = wilson_lower_bound(n_hits, n_selected) if n_selected else None
        wilson_source = "recomputed"
    wilson_reported = _as_float(candidate.get("wilson_lb_95"), "wilson_lb_95")

    rand = candidate.get("random") or {}
    r_mean = _as_float(rand.get("mean"), "random.mean")
    r_std = _as_float(rand.get("std"), "random.std")
    rand_pick = rand.get("n_pick")
    always_long = candidate.get("always_long") or {}
    al_prec = _as_float(always_long.get("precision"), "always_long.precision")
    rand_auc = candidate.get("random_auc") or {}
    ra_mean = _as_float(rand_auc.get("mean"), "random_auc.mean")
    ra_std = _as_float(rand_auc.get("std"), "random_auc.std")

    def _z_p(prec: float | None, mu: float | None, sd: float | None):
        if prec is None or mu is None or sd is None or sd <= 0.0:
            return None, None
        z = (prec - mu) / sd
        return z, 1.0 - normal_cdf(z)

    z_prec, p_prec = _z_p(precision, r_mean, r_std)
    z_auc, p_auc = _z_p(auc_pr, ra_mean, ra_std)

    rate = _as_float(candidate.get("rate_per_month"), "rate_per_month")
    hit_ok = precision is not None and precision >= W2_ACCEPT_HIT
    ev_ok = ev_net is not None and ev_net >= W2_ACCEPT_EV
    wl_ok = (wilson if wilson is not None else wilson_reported) is not None and (
        (wilson if wilson is not None else wilson_reported) >= W2_ACCEPT_WILSON
    )
    trigger_ok = (
        rate is not None and W2_TRIGGER_MIN <= rate <= W2_TRIGGER_MAX
    )

    # per-seed multiplicity report (MED-3): is the best seed an outlier?
    per_seed_stats: dict[str, Any] = {"n_seeds": 0}
    seeds = candidate.get("per_seed") or []
    if isinstance(seeds, list) and seeds:
        precs = [s.get("precision") for s in seeds]
        precs = [float(p) for p in precs if isinstance(p, (int, float))]
        if precs:
            per_seed_stats = {
                "n_seeds": len(precs),
                "best_precision": float(max(precs)),
                "worst_precision": float(min(precs)),
                "best_is_outlier": (
                    r_mean is not None and r_std is not None and r_std > 0.0
                    and (float(max(precs)) - r_mean) / r_std >= 2.0
                ),
            }

    report: dict[str, Any] = {
        "protocol": protocol,
        "candidate": {
            "precision": precision,
            "n_hits": n_hits,
            "n_selected": n_selected,
            "wilson_lb_recomputed": wilson,
            "wilson_lb_reported": wilson_reported,
            "wilson_source": wilson_source,
            "ev_net": ev_net,
            "ev_basis": candidate.get("ev_basis"),
            "auc_pr": auc_pr,
            "rate_per_month": rate,
        },
        "controls": {
            "random": {"mean": r_mean, "std": r_std, "n_pick": rand_pick},
            "always_long_precision": al_prec,
            "random_auc": {"mean": ra_mean, "std": ra_std},
            "precision_z": z_prec,
            "precision_p_one_sided": p_prec,
            "auc_z": z_auc,
            "auc_p_one_sided": p_auc,
        },
        "w2_gates": {
            "hit_ok_ge_0.70": hit_ok,
            "ev_ok_ge_0.75": ev_ok,
            "wilson_lb_ok_ge_0.60": wl_ok,
            "trigger_ok_7.5_10": trigger_ok,
            "accept_hit": W2_ACCEPT_HIT,
            "accept_ev": W2_ACCEPT_EV,
            "accept_wilson": W2_ACCEPT_WILSON,
        },
        "per_seed": per_seed_stats,
        "clears_w2_acceptance": bool(hit_ok and ev_ok),
        "note": "report-only; decision is the orchestrator's",
    }
    return report


__all__ = [
    "GAMMA",
    "PBO_ACCEPT_MAX",
    "W2_ACCEPT_HIT",
    "W2_ACCEPT_EV",
    "W2_ACCEPT_WILSON",
    "W2_TRIGGER_MIN",
    "W2_TRIGGER_MAX",
    "AUPR_NULL_MU0",
    "AUPR_NULL_SIGMA",
    "normal_cdf",
    "normal_ppf",
    "zbar",
    "pboc_cscv",
    "deflated_sharpe",
    "deflated_aupr",
    "selection_lift_audit",
]
