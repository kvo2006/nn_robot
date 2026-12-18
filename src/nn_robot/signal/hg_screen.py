"""H1 quality/restructuring screens — HOURGLASS-PORTFOLIO rev3 (pre-reg T-20261217-51).

Cheap CPU screens (ridge / histogram-gradient-boosting) that predict the forward-20d
``quality_H`` label (``q5_8``: ret20 >= +5 % AND maxDD20 >= -8 %; strong ``q10_10``)
from PIT daily cross-sectional features, then feed the ADR-0040 portfolio judge
(:func:`nn_robot.signal.hg_portfolio_metrics.judge_rollout`) so the OOF book can be
compared with the H0 base (composite score, plan+guards 7').

Determinism / no-lookahead contract
------------------------------------
* Expanding-window OOF: block ``k`` predicts days ``[b_k, b_{k+1})`` from a model
  trained **only** on rows whose label horizon ends **before** ``b_k`` (embargo = 20
  trading days), so no training row's forward-20d window overlaps the predicted block.
* Every feature of day ``i`` uses only data through the close of day ``i``; cross-
  sectional ranks are computed within day ``i`` (available at day ``i`` close).
* All RNG is fixed-seed -> canon and RERUN are byte-identical (payload determinism).

CPU-only. ``test`` (>= VAL_END = 2025-04-23 in the panels) is never read.
Reference: ``docs/research/PLAN-20261217n-portfolio-hourglass.md`` H1 row;
``docs/experiments/TRIALS.md`` T-20261217-51.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from nn_robot.signal.hg_portfolio_metrics import Panels

# ---------------------------------------------------------------------------
# frozen screen knobs (pre-registered T-20261217-51; do not tune)
# ---------------------------------------------------------------------------

SCREEN_SEED = 20261218          # OOF model + placebo shuffle seed
BOOT_SEED_H1 = 20261218         # paired month-block bootstrap seed
WARMUP_DAYS = 250               # first predicted day (>= all feature horizons)
EMBARGO_DAYS = 20               # forward-label horizon (quality label is fwd-20d)
N_BLOCKS = 8                    # expanding-window OOF blocks
PRECISION_K = 5                 # top-k for precision@k (judge k)
QUALITY_BASE_RET = 0.05         # q5_8: fwd-20d return >= +5 %
QUALITY_BASE_DD = -0.08         # q5_8: fwd-20d drawdown >= -8 %
QUALITY_STRONG_RET = 0.10
QUALITY_STRONG_DD = -0.10
BASE_RATE_CANON = 0.2343    # H0 frozen base q5_8 (all cells; missing-as-False; probe parity)

# feature families (F1..F8) over the raw feature columns (pre-reg)
FAMILIES: dict[str, list[str]] = {
    "F1_momentum": ["mom20", "ret1", "ret5", "ret10", "rev5"],
    "F2_quality": ["composite", "sharpe20", "lowvol", "dd20"],
    "F3_lowvol": ["lowvol", "vol5", "vol10", "vol20"],
    "F4_reversal": ["rev5", "ret1"],
    "F5_trend": ["ma_ratio20", "ma_ratio50", "ma_ratio100"],
    "F6_rsi": ["rsi14"],
    "F7_all_raw": None,          # expanded by caller on the raw feature frame
    "F8_all_rank": None,         # expanded by caller on the rank feature frame
}


@dataclass
class ScreenResult:
    """OOF score matrix + ML metadata for one screen."""

    name: str
    score: pd.DataFrame                  # day x secid, PIT predicted P(quality)
    model_label: str                     # comp | ridge_raw | ridge_rank | gbdt_raw | gbdt_rank
    n_fits: int = 0
    dropped_blocks: list[int] = field(default_factory=list)
    feature_importance: dict[str, float] = field(default_factory=dict)   # fed:[...]

    @property
    def is_ml(self) -> bool:
        return self.model_label != "comp"


# ---------------------------------------------------------------------------
# features (PIT, daily)
# ---------------------------------------------------------------------------


def build_feature_dict(panels: Panels, *, use_ranks: bool = False,
                       families: bool = True) -> dict[str, pd.DataFrame]:
    """PIT daily cross-sectional features as ``name -> day x secid`` matrices.

    Only data through the close of each day is used (returns, volatile, drawdown,
    RSI, MA-ratios, value-z are all backward-looking).  Cross-sectional ranks
    (``use_ranks=True``) are computed within each day.
    """
    close, lo, val = panels.close, panels.lo, panels.val
    ret1 = close.pct_change(fill_method=None)
    feats: dict[str, pd.DataFrame] = {}
    for nm, s in panels.signals.items():            # mom20, sharpe20, lowvol, composite
        feats[nm] = s
    feats["rev5"] = -(close.pct_change(5, fill_method=None))
    feats["ret1"] = ret1
    feats["ret5"] = close / close.shift(5) - 1.0
    feats["ret10"] = close / close.shift(10) - 1.0
    for w in (5, 10, 20):
        feats[f"vol{w}"] = ret1.rolling(w, min_periods=5).std()
    for w in (10, 20):
        roll_max = close.rolling(w, min_periods=5).max()
        feats[f"dd{w}"] = lo / roll_max - 1.0
    delta = (close - close.shift(1)) / close.shift(1)
    up = delta.clip(lower=0.0).rolling(14, min_periods=7).mean()
    dn = (-delta.clip(upper=0.0)).rolling(14, min_periods=7).mean()
    feats["rsi14"] = 100.0 - 100.0 / (1.0 + up / (dn + 1e-12))
    for w in (20, 50, 100):
        feats[f"ma_ratio{w}"] = close / close.rolling(w, min_periods=w // 2).mean()
    lval = np.log(val.clip(lower=1.0))
    m20 = lval.rolling(20, min_periods=5).mean()
    s20 = lval.rolling(20, min_periods=5).std()
    feats["value_z20"] = (lval - m20) / (s20 + 1e-12)
    if use_ranks:
        feats = {f"{nm}_r": s.rank(axis=1, pct=True) for nm, s in feats.items()}
    return feats


def feature_long(feats: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack the day x secid matrices into a long ``(day, secid)`` frame."""
    stacked = {nm: s.stack() for nm, s in feats.items()}
    X = pd.DataFrame(stacked)
    X.index.names = ["day", "secid"]
    return X


# ---------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------


def quality_labels(panels: Panels, *, ret_min: float = QUALITY_BASE_RET,
                   dd_min: float = QUALITY_BASE_DD) -> pd.DataFrame:
    """Realized forward-20d quality label ``1[ret20>=ret_min and dd20>=dd_min]``.

    Mirrors :func:`nn_robot.signal.hg_portfolio_metrics.fwd_quality_ranks` math
    (entry = close[i]; fwd ret = close[i+20]/close[i]-1; fwd dd = min(lo[i+1..i+20])).
    NaN for the last 20 days (horizon not yet realized) and for rows without data.
    """
    c = panels.close.to_numpy(float)
    l = panels.lo.to_numpy(float)
    n, m = c.shape
    Q = np.full((n, m), np.nan)
    for i in range(n - 20):
        entry = c[i]
        fc = c[i + 20] / entry - 1.0
        fd = l[i + 1:i + 21].min(axis=0) / entry - 1.0
        Q[i] = np.where(np.isfinite(fc) & np.isfinite(fd),
                        (fc >= ret_min) & (fd >= dd_min), np.nan)
    return pd.DataFrame(Q, index=panels.idx, columns=panels.close.columns)


# ---------------------------------------------------------------------------
# OOF ML
# ---------------------------------------------------------------------------


def _make_pipeline(model: str, seed: int):
    """scikit-learn pipelines with hard-coded hyper-parameters (pre-reg; no tuning)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if model in ("ridge_raw", "ridge_rank"):
        return Pipeline([
            ("sc", StandardScaler()),
            # sklearn >= 1.8: leave penalty at its default (l2 for lbfgs) — no
            # deprecated 'penalty=' kwarg; l1_ratio=0 pins the L2 form explicitly.
            ("clf", LogisticRegression(C=1.0, l1_ratio=0.0, solver="lbfgs",
                                       max_iter=4000)),
        ])
    if model in ("gbdt_raw", "gbdt_rank"):
        from sklearn.ensemble import HistGradientBoostingClassifier
        return Pipeline([
            ("clf", HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05, max_depth=3,
                min_samples_leaf=40, l2_regularization=1.0,
                early_stopping=False, random_state=seed)),
        ])
    raise ValueError(f"unknown model: {model}")


def _permutation_importance(pipe, Xv: np.ndarray, lab: np.ndarray, mask: np.ndarray,
                            names: list[str], *, seed: int,
                            n_repeats: int = 8, max_rows: int = 3000) -> dict[str, float]:
    """Deterministic permutation-importance ``fed`` for tree screens w/o native attr.

    Evaluated on the **last OOF block** prediction rows (never used to fit that model)
    that already have a realized label, so it is a genuine out-of-sample attribution.
    Rows are subsampled with a fixed seed (determinism ×2), n_jobs=1.
    """
    from sklearn.inspection import permutation_importance
    idxs = np.flatnonzero(mask & np.isfinite(lab))
    if len(idxs) > max_rows:
        rng = np.random.default_rng(seed)
        idxs = rng.choice(idxs, max_rows, replace=False)
    y = lab[idxs].astype(int)
    if len(np.unique(y)) < 2:
        return {}
    pi = permutation_importance(pipe, Xv[idxs], y, n_repeats=n_repeats,
                                scoring="neg_log_loss", random_state=seed, n_jobs=1)
    mean = np.asarray(pi.importances_mean)
    return {f"{names[j]}": round(float(mean[j]), 5)
            for j in np.argsort(-mean)[:12]}


def oos_scores(panels: Panels, X: pd.DataFrame, Q: pd.DataFrame, *,
               model: str, n_blocks: int = N_BLOCKS, warmup_days: int = WARMUP_DAYS,
               embargo_days: int = EMBARGO_DAYS, seed: int = SCREEN_SEED,
               min_samples: int = 80) -> ScreenResult:
    """Expanding-window OOF P(quality) with a label-horizon embargo.

    ``X`` — long feature frame (index ``(day, secid)``); ``Q`` — day x secid label
    matrix (0/1/NaN).  Returns ``ScreenResult`` with the day x secid PIT score matrix
    and the model that is also used to derive feature importance for the ``fed:[...]``
    field.  Deterministic (fixed seed) and free of lookahead (see module contract).
    """
    if model not in ("ridge_raw", "ridge_rank", "gbdt_raw", "gbdt_rank"):
        raise ValueError(f"model must be an ML screen, got {model}")
    n, m = panels.n, panels.m
    Xv = X.to_numpy(float)
    feats_ok = np.isfinite(Xv).all(axis=1)
    lab = Q.to_numpy(float).ravel()
    day_pos = np.repeat(np.arange(n), m)
    ml = feats_ok & np.isfinite(lab)

    S = np.full((n, m), np.nan)
    edges = np.linspace(int(warmup_days), n, n_blocks + 1).astype(int)

    last_model = None
    last_pred_mask = np.zeros(n * m, dtype=bool)
    dropped: list[int] = []
    n_fits = 0
    for bi in range(n_blocks):
        b0, b1 = int(edges[bi]), int(edges[bi + 1])
        if b1 <= b0:
            continue
        train_mask = ml & (day_pos + embargo_days < b0)
        idx_tr = np.flatnonzero(train_mask)
        if len(idx_tr) < min_samples:
            dropped.append(bi)
            continue
        y = lab[idx_tr]
        n_pos = int(y.sum()); n_neg = int(y.shape[0] - n_pos)
        if n_pos < 5 or n_neg < 5:
            dropped.append(bi)
            continue
        pipe = _make_pipeline(model, seed)
        pipe.fit(Xv[idx_tr], y)
        n_fits += 1
        last_model = pipe
        pred_mask = feats_ok & (day_pos >= b0) & (day_pos < b1)
        if pred_mask.any():
            last_pred_mask = pred_mask
            S.ravel()[pred_mask] = pipe.predict_proba(Xv[pred_mask])[:, 1]

    imp: dict[str, float] = {}
    if last_model is not None:
        try:
            est = last_model.named_steps.get("clf", last_model)
            names = list(X.columns)
            impm = None
            if hasattr(est, "feature_importances_"):
                impm = getattr(est, "feature_importances_", None)
            elif hasattr(est, "coef_"):          # linear screens: |beta| as importance
                coeffs = np.asarray(est.coef_)
                impm = np.abs(coeffs[0] if coeffs.ndim > 1 else coeffs)
            if impm is not None:
                imp = {f"{names[j]}": round(float(impm[j]), 5)
                       for j in np.argsort(-impm)[:12]}
            else:
                # HistGradientBoosting exposes no native importance -> deterministic
                # permutation importance on the last OOF block (rows the model never
                # saw in training), seeded so canon == RERUN.
                imp = _permutation_importance(
                    last_model, Xv, lab, last_pred_mask, names, seed=seed)
        except Exception:
            imp = {}
    score = pd.DataFrame(S, index=panels.idx, columns=panels.close.columns)
    return ScreenResult(name=model, score=score, model_label=model,
                        n_fits=n_fits, dropped_blocks=dropped,
                        feature_importance=imp)


def screen_quality_report(panels: Panels, result: ScreenResult, *,
                          qlabel: pd.DataFrame,
                          k: int = PRECISION_K) -> dict:
    """OOF precision@k on ``quality_H`` + IC against fwd-20d ret / the label.

    ``precision@k`` — over days with >= k finite scores, the mean fraction of the
    top-k-by-score names that realize ``q5_8``; reported against the unconditional
    base rate (``+base``).  IC is the time-averaged cross-sectional Spearman rho of
    the screen score with forward-20d return and with the realized label.
    """
    S = result.score.to_numpy(float)
    c = panels.close.to_numpy(float)
    Qv = qlabel.to_numpy(float)
    n, m = c.shape
    fwd_ret = np.full((n, m), np.nan)
    for i in range(n - 20):
        fwd_ret[i] = c[i + 20] / c[i] - 1.0
    precs, ics_r, ics_q = [], [], []
    base_num, base_den = 0.0, 0
    for i in range(60, n - 20):
        srow = S[i]
        qfin = np.isfinite(Qv[i])
        if qfin.sum() >= k:                       # base: screen-independent universe
            base_num += float(np.nansum(Qv[i]))
            base_den += int(qfin.sum())
        fin = np.isfinite(srow) & qfin
        if fin.sum() < k:
            continue
        top = np.argsort(-srow[fin], kind="stable")[:k]
        precs.append(float(Qv[i][fin][top].mean()))
        ics_r.append(spearmanr(srow, fwd_ret[i], nan_policy="omit").statistic)
        if np.nanstd(qfin.astype(float)) > 0:
            ics_q.append(spearmanr(srow, Qv[i], nan_policy="omit").statistic)
    base = base_num / base_den if base_den else float("nan")
    return {
        "screen": result.name,
        "model_label": result.model_label,
        "precision_at_k": round(float(np.mean(precs)), 4) if precs else None,
        "base_rate": round(base, 4),          # own-universe (finite cells, report window)
        "base_rate_canon": BASE_RATE_CANON,   # H0 frozen 0.2343 (all cells, missing as False)
        "precision_lift": round(float(np.mean(precs) / base), 3) if precs and base else None,
        "ic_fwd_ret20": round(float(np.nanmean(ics_r)), 4) if ics_r else None,
        "ic_quality": round(float(np.nanmean(ics_q)), 4) if ics_q else None,
        "days": len(precs),
        "coverage_last": _coverage_last(result.score, panels),
    }


def _coverage_last(score: pd.DataFrame, panels: Panels) -> float | None:
    row = score.to_numpy(float)[-1]
    if not np.isfinite(row).any():
        return None
    return round(float(np.isfinite(row).mean()), 4)


# ---------------------------------------------------------------------------
# paired bootstrap (screen vs base) + FDR
# ---------------------------------------------------------------------------


def monthify(eq, idx: pd.DatetimeIndex | None = None) -> pd.Series:
    """Month-end monthly returns from an equity path (probe semantics).

    ``eq`` may be a ``pd.Series`` (its own index is used when ``idx`` is None) or a
    flat array paired with ``idx``.
    """
    if isinstance(eq, pd.Series):
        s = eq
        if idx is not None and len(idx) == len(s):
            s = pd.Series(s.to_numpy(float), index=idx)
    else:
        s = pd.Series(np.asarray(eq, dtype=float), index=idx)
    return s.dropna().resample("ME").last().pct_change().dropna()


def paired_bootstrap(lhs_eq, rhs_eq, idx: pd.DatetimeIndex | None = None, *,
                     b: int = 2000, seed: int = BOOT_SEED_H1) -> dict:
    """Paired month-block bootstrap of ``lhs - rhs`` monthly mean and maxDD.

    ``lhs``/``rhs`` are equity paths (Series or array+``idx``, same day axis).
    Returns point estimates of ``d_mean = mean(lhs) - mean(rhs)`` (in %/мес) and
    ``d_maxdd = maxDD(lhs) - maxDD(rhs)`` (in pp, **negative-number convention**:
    maxDD is stored negative, so a *shallower* drawdown means ``d_maxdd > 0``),
    each with a one-sided 95 % lower bound (5th percentile) and a one-sided p-value
    (fraction of resamples against the tested hypothesis).  Improvement hypotheses
    tested downstream: ``d_mean > 0`` (mean up) and ``d_maxdd > 0`` (drawdown less
    negative = smaller magnitude; the pre-reg's ``ΔmaxDD < 0`` refers to the
    magnitude reduction under a positive-number convention).
    """
    lm = monthify(lhs_eq, idx)
    rm = monthify(rhs_eq, idx)
    common = lm.index.intersection(rm.index)
    lm, rm = lm.loc[common], rm.loc[common]
    n = len(lm)
    rng = np.random.default_rng(seed)
    d_mean = float(lm.mean() - rm.mean())
    d_maxdd = float(_maxdd_pct(lm) - _maxdd_pct(rm))
    nb = max(int(np.ceil(n / 1)), 2)
    dms = np.empty(b)
    dds = np.empty(b)
    for j in range(b):
        s = rng.integers(0, n, size=nb)
        lsub, rsub = lm.iloc[s], rm.iloc[s]
        dms[j] = lsub.mean() - rsub.mean()
        dds[j] = _maxdd_pct(lsub) - _maxdd_pct(rsub)
    return {
        "d_mean_pct_month": round(d_mean * 100, 3),
        "d_mean_ci_lb": round(float(np.percentile(dms, 5)) * 100, 3),
        "d_mean_ci_ub": round(float(np.percentile(dms, 95)) * 100, 3),
        "p_mean": round(float((dms <= 0.0).mean()), 4),       # P(Δmean<=0): against improvement d>0
        "d_maxdd_pp": round(d_maxdd * 100, 2),
        "d_maxdd_ci_lb": round(float(np.percentile(dds, 5)) * 100, 2),
        "d_maxdd_ci_ub": round(float(np.percentile(dds, 95)) * 100, 2),
        "p_maxdd": round(float((dds <= 0.0).mean()), 4),       # P(ΔmaxDD<=0): against improvement d>0
        "n_months": int(n),
        "b": int(b), "seed": int(seed),
    }


def _maxdd_pct(mret: pd.Series) -> float:
    eq = (1.0 + mret.to_numpy(float)).cumprod()
    return float(np.nanmin(eq / np.maximum.accumulate(eq) - 1.0))


def bh_fdr(pvals: dict[str, float], q: float = 0.10) -> dict:
    """Benjamini-Hochberg FDR control across the tested screens (one-sided p)."""
    names = list(pvals)
    ps = np.array([pvals[nm] for nm in names], dtype=float)
    n = len(ps)
    order = np.argsort(ps)                 # ascending p
    rank = np.empty(n, dtype=int)          # 0-based rank of each test
    rank[order] = np.arange(n)
    ps_sorted = ps[order]
    thresh = (np.arange(1, n + 1) / n) * q
    cond = ps_sorted <= thresh
    sig_sorted = np.zeros(n, dtype=bool)
    if cond.any():
        m = int(np.max(np.flatnonzero(cond))) + 1
        sig_sorted[:m] = True              # reject the m smallest p's
    significant = sig_sorted[rank]
    tests: dict[str, dict] = {}
    for j, nm in enumerate(names):
        r = int(rank[j])                   # 0-based rank
        qv = min(1.0, ps[j] * n / (r + 1))  # BH local FDR estimate
        tests[nm] = {"p": round(float(ps[j]), 4),
                     "fdr_q_value": round(float(qv), 4),
                     "significant": bool(significant[j])}
    return {"q": q, "n_tests": n, "tests": tests}


def shuffle_placebo(score: pd.DataFrame, seed: int = SCREEN_SEED) -> pd.DataFrame:
    """Destroy cross-sectional signal per day (column permutation within each day)."""
    S = score.to_numpy(float)
    rng = np.random.default_rng(seed)
    Sh = S.copy()
    for i in range(S.shape[0]):
        row = S[i]
        fin = np.isfinite(row)
        idxs = np.flatnonzero(fin)
        if len(idxs) > 1:
            perm = rng.permutation(idxs)
            Sh[i, idxs] = row[perm]
    return pd.DataFrame(Sh, index=score.index, columns=score.columns)


def feature_groups(panels: Panels) -> dict[str, list[str]]:
    """Resolve F1..F8 to concrete feature column names."""
    raw = build_feature_dict(panels, use_ranks=False)
    rank = build_feature_dict(panels, use_ranks=True)
    out: dict[str, list[str]] = {}
    for fam, cols in FAMILIES.items():
        if fam == "F7_all_raw":
            out[fam] = list(raw.keys())
        elif fam == "F8_all_rank":
            out[fam] = list(rank.keys())
        elif cols is not None:
            out[fam] = [c for c in cols if c in raw]
    return out


__all__ = [
    "ScreenResult", "build_feature_dict", "feature_long", "quality_labels",
    "oos_scores", "screen_quality_report", "monthify", "paired_bootstrap",
    "bh_fdr", "shuffle_placebo", "feature_groups", "FAMILIES",
    "SCREEN_SEED", "BOOT_SEED_H1", "WARMUP_DAYS", "EMBARGO_DAYS", "N_BLOCKS",
]
