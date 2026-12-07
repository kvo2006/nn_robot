"""Structural P(T) model for P0-a (T-20261207-01, PLAN-20261207 goal-path).

``T`` = exactly one side reaches its barrier in the H=30 window (the "clean
trend / not chop" label, frozen control 1.0/1.65/H30).  The model is a
**structural logistic** over:

    5 continuous: log(width), jump_share, VR(5,21), vol_of_vol, xcorr_21
    + 15 family dummies (16-1, reference dropped) + intercept

==> 21 free parameters (TRIALS amendment 1: family dummies + FIXED tau
replace the base pre-reg's 2-param hierarchical pooling).

TRIALS amendment is the law and is followed exactly:

1. **Estimator**: sklearn ``LogisticRegression`` (``penalty='l2'``, LBFGS,
   ``random_state=0``, ``n_jobs=1``, small L2 ridge ``C=1000``) is the ONLY
   allowed estimator; HAR-OLS goes through ``np.linalg.lstsq``
   (``data/vol_forecast.py``).  Fit once on ALL train rows with complete
   features; the fixed model is applied to val as-is (no per-fold refit).
2. **Monotonicity in ``width``** is PRE-REGISTERED as ``beta_width >= 0``
   (wider barrier in sigma-units => break more likely => T higher; theory, not
   empirics).  The fitted train sign is recorded in the report
   (``width_direction_ok``) and NEVER re-estimated or flipped on val.  sklearn
   LBFGS has no constraints, so the model is fit unconstrained and the pre-reg
   guards against post-hoc direction flips -- documented in TRIALS.
3. **Selection** = exactly the top-``floor(frac * n_pop)`` val rows by
   ``p_hat(T)`` rank descending, tie-break ``(contract_id, day)`` ascending
   (NOT a train-quantile threshold -- TRIALS amendment 3).  Rows with non-finite
   ``p_hat`` cannot be selected.  The SAME operator is used inside WFCV folds
   (per-fold ``floor(frac * n_i)``) and the within-day null (permuted labels,
   fixed selected rows).
4. **WFCV guard** (amendment 4): fold PASS ``<=> k_i >= 13 and n_i >= 100 and
   mean(T | sel_i) >= 0.80``; bit = ``>= 4/5`` folds.
5. **Brier / gate / verdict** (amendments 5-6): skill on ALL val-adm rows
   pairwise-finite (intersection with ATR-only); ATR-only = logistic on
   ``atr_pct`` fit on train (free sign); PASS = all 5 bits; PARTIAL =
   ``0.84 <= T' < 0.87 and LB >= 0.80``; FAIL = ``T' < 0.84 or LB < 0.80``.

Family block (TRIALS amendment 1): the base pre-reg's hierarchical pooling
(``mu_family ~ N(mu, tau**2)``, 2 estimated hyperparameters) is implemented as
a **fixed-tau 2-way dummy expansion**: full-rank ``16-1 = 15`` family dummies
(one per family except the reference, drop-first-sorted) + a FIXED, never
estimated scale ``tau`` (no shrinkage hyperparameter enters the sklearn fit;
the L2 ridge ``C=1000`` is the sole regularization).  Design = 5 continuous
features + 15 family dummies + intercept = 21 linear coefficients.

Determinism: sklearn LBFGS with ``random_state=0`` + fixed row order, fixed
day-block/null seeds and fixed byte order of json -> two runs are byte-identical
(modulo ``run_id``).
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

FEATURES: tuple[str, ...] = (
    "log_width", "jump_share", "vr_5_21", "vol_of_vol", "xcorr_21",
)
BANNED_SUBSTRINGS: tuple[str, ...] = (
    "tp_", "sl_", "adm_", "t1_control", "barrier_control", "y_control", "entry",
)

# Defaults mirror configs/train_trend_state.yaml (bare instance = valid test cfg)
FRAC_MAIN = 0.13
N_BOOT = 2000
SEED = 20261206
N_NULL = 999
N_PERM_MAXCELL = 199
WFCV_FOLDS = 5
WFCV_N_PASS_MIN = 4
WFCV_K_MIN = 13
WFCV_N_MIN = 100
WFCV_FOLD_T_MIN = 0.80
GATE_T_PASS = 0.87
GATE_T_PARTIAL_LO = 0.84
GATE_LB_OK = 0.80
GATE_NULL_ALPHA = 0.05
T_SAW = 0.8421          # saw-channel control (EXP-20261207-001), static anchor
ALWAYS_T_VAL = 0.7365   # always-T base (val adm), static anchor
LR_C = 1000.0           # "small L2 ridge"
LR_MAX_ITER = 5000
FAMILY_REFERENCE_DROP: bool = True   # 16-1 = 15 dummies (drop first sorted family)
TAU_FIXED: float = 1.0               # fixed, NOT estimated (TRIALS amendment 1)


# ---------------------------------------------------------------------------
# sklearn logistic helpers
# ---------------------------------------------------------------------------


def fit_main_logistic(X: np.ndarray, y: np.ndarray, *,
                      c: float = LR_C, random_state: int = 0) -> LogisticRegression:
    """Structural P(T) logistic (unconstrained LBFGS; pre-reg beta_width >= 0)."""
    yv = np.asarray(y, dtype=float)
    Xv = np.asarray(X, dtype=float)
    ok = np.isfinite(Xv).all(axis=1) & np.isfinite(yv)
    Xf, yf = Xv[ok], np.nan_to_num(yv[ok], nan=0.0)
    if len(Xf) < 3 or len(np.unique(np.round(yf))) < 2:
        raise ValueError("fit_main_logistic needs >= 3 rows with both classes")
    mdl = LogisticRegression(
        penalty="l2", C=float(c), solver="lbfgs", max_iter=int(LR_MAX_ITER),
        random_state=int(random_state), n_jobs=1)
    mdl.fit(Xf, yf)
    if list(mdl.classes_) != [0, 1]:
        raise RuntimeError(f"unexpected classes {list(mdl.classes_)}")
    return mdl


def fit_atr_only_logistic(x: np.ndarray, y: np.ndarray, *,
                          c: float = LR_C, random_state: int = 0) -> LogisticRegression:
    """One-parameter logistic on ``atr_pct`` (free sign) -- Brier baseline."""
    return fit_main_logistic(np.asarray(x, dtype=float).reshape(-1, 1), y, c=c,
                             random_state=random_state)


def predict_p(mdl: LogisticRegression, X: np.ndarray) -> np.ndarray:
    """``P(T | X)``.  NaN-propagating rows (any NaN column -> NaN P)."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    out = np.full(len(X), np.nan, dtype=np.float64)
    fin = np.isfinite(X).all(axis=1)
    if fin.any():
        out[fin] = mdl.predict_proba(X[fin])[:, 1]
    return out


def model_params(mdl: LogisticRegression, feature_names: Sequence[str] = FEATURES,
                 ) -> dict[str, float]:
    """{feature: coefficient} + ``intercept`` (coef[width] sign recorded)."""
    coef = np.asarray(mdl.coef_).ravel()
    out = {str(n): float(b) for n, b in zip(feature_names, coef)}
    out["intercept"] = float(mdl.intercept_[0])
    return out


def width_direction_ok(params: Mapping[str, float], *, width: str = "log_width") -> tuple[bool, float]:
    """Pre-registered direction ``beta_width >= 0`` vs the fitted train sign."""
    b = float(params[width])
    return bool(b >= 0.0), b


def build_family_dummies(codes: np.ndarray, *,
                         families: Sequence[str] | None = None) -> tuple[np.ndarray, list[str]]:
    """2-way family dummy expansion (TRIALS amendment 1).

    Full-rank ``(n_families - 1)`` dummies: one column per family except the
    reference (first in sorted order).  Deterministic (sorted unique names).
    The FIXED scale ``tau`` is documented in the config and never estimated.

    Returns ``(dummy_matrix float64 (n, n_dummies), column names ["fam_<FAM>", ...])``.
    """
    arr = np.asarray([str(x) for x in codes])
    fam = sorted({str(x) for x in (arr if families is None else families)})
    if not fam:  # pragma: no cover - guards degenerate input
        return np.zeros((len(arr), 0), dtype=np.float64), []
    non_ref = fam[1:] if FAMILY_REFERENCE_DROP else fam
    n = len(arr)
    out = np.zeros((n, len(non_ref)), dtype=np.float64)
    for j, f in enumerate(non_ref):
        out[:, j] = (arr == f).astype(np.float64)
    return out, [f"fam_{f}" for f in non_ref]


# ---------------------------------------------------------------------------
# Selection (rank top-frac by p_hat, TRIALS amendment 3)
# ---------------------------------------------------------------------------


def select_top_k(p: np.ndarray, keys: tuple[np.ndarray, np.ndarray], k: int) -> np.ndarray:
    """Boolean mask of the top-k val rows by ``p_hat(T)`` desc.

    Tie-break ``(contract_id, day)`` ascending (lexsort primary = ``-p``).
    Non-finite ``p_hat`` ranks last and is never selected.  If fewer than ``k``
    finite rows exist, all finite rows are selected.
    """
    p = np.asarray(p, dtype=float)
    k = int(k)
    n = len(p)
    mask = np.zeros(n, dtype=bool)
    fin = np.isfinite(p)
    idx = np.flatnonzero(fin)
    if len(idx) == 0 or k <= 0:
        return mask
    ckey = np.asarray(keys[0])[idx]
    dkey = np.asarray(keys[1])[idx]
    npk = -p[idx]
    order = np.lexsort((dkey, ckey, npk))
    take = idx[order[: min(k, len(idx))]]
    mask[take] = True
    return mask


def selection_stats(T: np.ndarray, sel: np.ndarray, day: np.ndarray,
                    n_days_all: int, *, days_per_month: float = 21.0) -> dict[str, float]:
    """T' and rate for a fixed selection mask (reporting helper)."""
    n = int(sel.sum())
    t = float(T[sel].mean()) if n else float("nan")
    rate = float(n / max(n_days_all / days_per_month, 1e-9)) if n else float("nan")
    return {"n": n, "rate_per_month": rate, "T_prime": t}


# ---------------------------------------------------------------------------
# Day-block bootstrap LB (reuses kill_chop_channel.day_block_levels in the CLI)
# ---------------------------------------------------------------------------


def day_strings(days: np.ndarray) -> np.ndarray:
    return pd.DatetimeIndex(days).as_unit("ns").to_numpy()


# ---------------------------------------------------------------------------
# WFCV stability (amendment 4: per-fold re-selection + min-n guards)
# ---------------------------------------------------------------------------


def wfcv_stability(p: np.ndarray, T: np.ndarray, day: np.ndarray,
                   keys: tuple[np.ndarray, np.ndarray], *,
                   frac: float = FRAC_MAIN, folds: int = WFCV_FOLDS,
                   t_min: float = WFCV_FOLD_T_MIN, k_min: int = WFCV_K_MIN,
                   n_min: int = WFCV_N_MIN, n_pass_min: int = WFCV_N_PASS_MIN,
                   seed: int = SEED) -> dict[str, object]:
    """5 chronological val-day folds, FIXED trained model (no per-fold refit).

    Fold PASS ``<=> k_i >= k_min and n_i >= n_min and mean(T|sel_i) >= t_min``
    where ``k_i = floor(frac * n_i)``, ``n_i`` = finite-p rows in the fold and
    ``sel_i`` = top-k_i selection within the fold.  Bit = ``>= 4/5`` folds.
    """
    days = pd.DatetimeIndex(day).as_unit("ns").to_numpy()
    uniq = np.array(sorted({int(d) for d in days}))
    rng = np.random.default_rng(int(seed))
    chunks = np.array_split(uniq, int(folds))
    per: list[dict[str, object]] = []
    for ci, ch in enumerate(chunks):
        fold = np.isin(days.astype(np.int64), ch)
        pf = p[fold]
        n_i = int(np.isfinite(pf).sum())
        k_i = int(np.floor(float(frac) * n_i))
        if n_i == 0 or k_i <= 0:
            per.append({"fold": ci, "n_days": int(len(ch)), "n_pop": n_i, "k": k_i,
                        "n_sel": 0, "T_prime": float("nan"), "pass": False})
            continue
        keysf = (keys[0][fold], keys[1][fold])
        sel_i = select_top_k(pf, keysf, k_i)
        t_i = float(np.mean(T[fold][sel_i]))
        per.append({"fold": ci, "n_days": int(len(ch)), "n_pop": n_i, "k": k_i,
                    "n_sel": int(sel_i.sum()), "T_prime": t_i,
                    "pass": bool(k_i >= k_min and n_i >= n_min and t_i >= t_min)})
    n_pass = int(sum(1 for r in per if r["pass"]))
    return {"folds_n": int(folds), "n_pass": n_pass,
            "gate_ok": bool(n_pass >= int(n_pass_min)),
            "k_min": int(k_min), "n_min": int(n_min),
            "fold_rows": per}


# ---------------------------------------------------------------------------
# Within-day null (amendment: fixed selected rows, permuted T within day)
# ---------------------------------------------------------------------------


def within_day_null(T: np.ndarray, sel: np.ndarray, day: np.ndarray, *,
                    n_null: int = N_NULL, seed: int = SEED,
                    k_min: int = WFCV_K_MIN) -> dict[str, object]:
    """Permute T within each val day, measure T' over the SAME selected rows.

    ``p`` (the report p-value) = P(perm T' >= obs T').  ``p_plus1`` is the
    (1+ge)/(1+n) pseudo-count variant (reported).  Guard: if ``len(sel) < k_min``
    the bit fails (``p = 1.0``, ``guard_fail=True``).
    """
    t = np.asarray(T, dtype=float)
    s = np.asarray(sel, dtype=bool)
    days = pd.DatetimeIndex(day).as_unit("ns").to_numpy()
    codes = _as_day_codes(days)
    k = int(s.sum())
    obs = float(t[s].mean()) if k else float("nan")
    if k < int(k_min):
        return {"obs_T_prime": obs, "n_sel": k, "p": 1.0, "p_plus1": 1.0,
                "random_mean": float("nan"), "random_sd": float("nan"),
                "guard_fail": True, "levels_sha": ""}
    groups = [np.flatnonzero(codes == c) for c in np.unique(codes)]
    rng = np.random.default_rng(int(seed))
    levels = np.empty(int(n_null), dtype=float)
    ge = 0
    for i in range(int(n_null)):
        pv = t.copy()
        for g in groups:
            pv[g] = t[g][rng.permutation(g.size)]
        lvl = float(pv[s].mean())
        levels[i] = lvl
        if lvl >= obs:
            ge += 1
    return {
        "obs_T_prime": obs,
        "n_sel": k,
        "p": float(ge / max(int(n_null), 1)),
        "p_plus1": float((1 + ge) / (1 + int(n_null))),
        "random_mean": float(np.nanmean(levels)),
        "random_sd": float(np.nanstd(levels)),
        "guard_fail": False,
        "levels_sha": _levels_sha(levels),
    }


def _as_day_codes(days: np.ndarray) -> np.ndarray:
    return np.unique(pd.DatetimeIndex(days).as_unit("ns").to_numpy().astype("datetime64[D]"),
                     return_inverse=True)[1].astype(np.int64)


def _levels_sha(levels: np.ndarray) -> str:
    import hashlib
    return hashlib.sha256(np.asarray(levels, dtype="<f8").tobytes()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Brier skill (amendment 6: ALL val-adm rows, pairwise-finite)
# ---------------------------------------------------------------------------


def brier_skill(p_main: np.ndarray, p_atr: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """``skill = 1 - Brier(main) / Brier(atr_only)`` on pairwise-finite rows."""
    pm = np.asarray(p_main, dtype=float)
    pa = np.asarray(p_atr, dtype=float)
    yv = np.asarray(y, dtype=float)
    fin = np.isfinite(pm) & np.isfinite(pa) & np.isfinite(yv)
    n = int(fin.sum())
    if n == 0:
        return {"n": 0, "brier_main": float("nan"), "brier_atr": float("nan"),
                "skill": float("nan")}
    bm = float(np.mean((pm[fin] - yv[fin]) ** 2))
    ba = float(np.mean((pa[fin] - yv[fin]) ** 2))
    skill = 1.0 - bm / ba if ba > 0.0 else float("nan")
    return {"n": n, "brier_main": bm, "brier_atr": ba, "skill": skill}


# ---------------------------------------------------------------------------
# Report-only auxiliaries
# ---------------------------------------------------------------------------


def max_cell_null(features: dict[str, np.ndarray], T: np.ndarray, day: np.ndarray,
                  *, frac: float = FRAC_MAIN, n_perm: int = N_PERM_MAXCELL,
                  seed: int = SEED) -> dict[str, object]:
    """Report-only max-cell null over 5 features x {low, high} 13% cells.

    Cell = single-feature threshold at the val 13%-quantile per direction
    (feature-sorted, no train fit); the null permutes ``T`` within each val day
    and recomputes the max cell T' (199 perms, fixed seed).  Never gating.
    """
    t = np.asarray(T, dtype=float)
    days = pd.DatetimeIndex(day).as_unit("ns").to_numpy()
    codes = _as_day_codes(days)
    cells: list[tuple[str, str, np.ndarray]] = []
    for name, arr in features.items():
        v = np.asarray(arr, dtype=float)
        if not np.isfinite(v).any():
            continue
        hi = float(np.nanquantile(v, 1.0 - frac))
        lo = float(np.nanquantile(v, frac))
        cells.append((name, "hi", np.isfinite(v) & (v >= hi)))
        cells.append((name, "lo", np.isfinite(v) & (v <= lo)))
    if not cells:
        return {"n_cells": 0, "obs_max": float("nan"), "p": float("nan")}

    def _max_cell(labels: np.ndarray) -> float:
        best = float("-inf")
        for _n, _d, c in cells:
            m = c & np.isfinite(labels)
            if m.any():
                val = float(np.mean(labels[m]))
                if val > best:
                    best = val
        return best if np.isfinite(best) else float("nan")

    obs_max = _max_cell(t)
    best = ("", "", np.zeros_like(t, dtype=bool))
    best_t = -1.0
    for name, d, c in cells:
        m = c & np.isfinite(t)
        if m.any() and float(np.mean(t[m])) > best_t:
            best = (name, d, m)
            best_t = float(np.mean(t[m]))
    rng = np.random.default_rng(int(seed))
    groups = [np.flatnonzero(codes == c) for c in np.unique(codes)]
    ge = 0
    for _ in range(int(n_perm)):
        pv = t.copy()
        for g in groups:
            pv[g] = t[g][rng.permutation(g.size)]
        if _max_cell(pv) >= obs_max:
            ge += 1
    return {
        "n_cells": len(cells),
        "obs_max": obs_max,
        "best_cell": f"{best[0]}_{best[1]}",
        "p": float((1 + ge) / (1 + int(n_perm))),
    }


def by_year_prime(T_val: np.ndarray, sel: np.ndarray, day: np.ndarray) -> dict[str, object]:
    """Report-only ``T'`` per calendar year among the selected rows."""
    days = pd.DatetimeIndex(day).as_unit("ns").to_numpy()
    years = pd.DatetimeIndex(days).year
    rows = []
    n_ok = 0
    for y in sorted({int(x) for x in years}):
        m = (years == y) & sel
        n = int(m.sum())
        Tp = float(np.mean(T_val[m])) if n else float("nan")
        ok = bool(n > 0 and np.isfinite(Tp) and Tp >= 0.80)
        n_ok += int(ok)
        rows.append({"year": int(y), "n": n, "T_prime": Tp, "ge_0_80": ok})
    return {"years": rows, "n_years_ge_0_80": n_ok, "n_years": len(rows),
            "rule_5_of_7": bool(n_ok >= 5 and len(rows) >= 7)}


def verdict(t13: float, lb: float, wfcv_ok: bool, null_p: float, skill: float,
            *, t_pass: float = GATE_T_PASS, t_partial_lo: float = GATE_T_PARTIAL_LO,
            lb_ok: float = GATE_LB_OK, null_alpha: float = GATE_NULL_ALPHA) -> str:
    """Pre-registered verdict (TRIALS amendment 5).

    PASS = all 5 bits; PARTIAL = ``0.84 <= T' < 0.87 and LB >= 0.80``;
    otherwise FAIL (a T' >= 0.87 with a failing non-LB bit is conservatively
    FAIL -- not all bits, not PARTIAL's T' range).
    """
    t13 = float(t13)
    if (t13 >= t_pass and lb >= lb_ok and wfcv_ok and null_p <= null_alpha
            and skill > 0.0):
        return "PASS"
    if t_partial_lo <= t13 < t_pass and lb >= lb_ok:
        return "PARTIAL"
    return "FAIL"


__all__ = [
    "FEATURES", "BANNED_SUBSTRINGS",
    "FRAC_MAIN", "N_BOOT", "SEED", "N_NULL", "N_PERM_MAXCELL", "WFCV_FOLDS",
    "WFCV_N_PASS_MIN", "WFCV_K_MIN", "WFCV_N_MIN", "WFCV_FOLD_T_MIN",
    "GATE_T_PASS", "GATE_T_PARTIAL_LO", "GATE_LB_OK", "GATE_NULL_ALPHA",
    "T_SAW", "ALWAYS_T_VAL", "LR_C", "FAMILY_REFERENCE_DROP", "TAU_FIXED",
    "fit_main_logistic", "fit_atr_only_logistic", "predict_p", "model_params",
    "width_direction_ok", "build_family_dummies", "select_top_k", "selection_stats",
    "wfcv_stability", "within_day_null", "brier_skill", "max_cell_null",
    "by_year_prime", "verdict",
]
