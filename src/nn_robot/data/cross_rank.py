"""P1-a -- cross-sectional relative U' (PLAN-20261207, T-20261207-03).

Question (pre-registered before measurement): on the frozen control T-pairs
(1.0/1.65/H30, adm_30 on both sides, exactly one side wins within H=30 from
the entry open) does the **cross-sectional relative rank** of futures by
carry + momentum (within the day = the tradable cross-section of the front
calendar) carry information about the winner in the form-factor
"long strong half / short weak half" -- a DIFFERENT estimator than the
absolute per-asset sign (which is dead: W2-race 0.4978, P0-b artifact)?

Signal (PIT <= D-1, from the F4 store
``data/processed/features_v4/F4/v1/f4.parquet``, long row; features are
side-identical -- verified): per-day cross-sectional percentile ranks
(average-rank, ties -> average, normalized to [0,1]) of ``carry_z_252``
(carry, higher = stronger) and ``x_ret_21_raw`` (21-d momentum, higher =
stronger); composite = mean of the two ranks in [0,1]; side =
LONG if composite >= 0.5 (strong half of the day), SHORT if < 0.5 (weak
half).  Median split is the primary split (the plan's decile is degenerate
at ~6.5 pairs/day); tercile split (top/bottom third, n/day >= 4) is
report-only.

Population: ALL val T-pairs (``d_y != 0 & adm_30 & val & day <= VAL_END`` &
both features finite), WITHOUT the ``rd > k`` filter (unlike P0-b): the
signal is PIT <= D-1, there is no intra-window 1m move, the mechanical
"entry move against a barrier" asymmetry does not arise; the geo-null
accounts for barrier geometry itself.  Abstention: a pair is dropped if
either feature is NaN, or the day holds < 2 eligible pairs, or ``d_y == 0``.

Null (PRIMARY -- the P0-b lesson, a PROCESS model, not a coin): analytic
barrier geometry at the assigned side and entry position ``x = 0`` (entry =
open(D+1), no intraday-move adjustment): ``p_i = sl/(sl+tp) = 1.0/2.65 =
0.37736`` for LONG, ``tp/(sl+tp) = 0.62264`` for SHORT; ``U0(geo) =
mean_i p_i``; ``SE = sqrt(mean(p(1-p))/n)``; day-block 95% CI of the
residual ``correct_i - p_i`` (B=2000, seed=20261206);
``excess = U' - U0(geo)``.

Gate (fixed before val, all bits on the same eligible val population):

* PRIMARY: day-block 95% CI of ``excess`` does not contain 0 (LB > 0);
* WFCV >= 4/5: 5 chronological day-folds, per-fold ``excess > 0`` in >= 4/5
  (the plan's per-fold ``U' >= 0.52`` bit is invalid under a geo-null and is
  replaced by ``excess > 0``);
* Economics (report + gate bit): ``p_comp = T'_saw * U'``, the goal law
  ``F * ((1 + b_net) * p_comp - 1) >= 7.5`` at honest fill ``F = 17.62``
  => for PASS ``p_comp >= 0.5548 <=> U' >= 0.6589`` at ``T'_saw = 0.8421``
  (an intentionally high bar, fixed in advance -- a data point for the
  owner fork, not a fit);
* PASS (path alive): excess CI LB > 0 AND WFCV >= 4/5 AND law >= 7.5 ->
  proceed P0-a/P1-fill;
* PARTIAL (info present, no path): excess CI LB > 0 AND (WFCV < 4/5 OR
  law < 7.5) -> ledger "info present but not a path", next U-test P1-b;
* FAIL: excess CI contains 0 (or LB <= 0) -> the cross-section of
  carry+momentum adds no information -> next U-test P1-b.  FAIL is
  committed (ADR-0024).

All functions are pure (RNG only in the day-block bootstrap with a fixed
seed); the CLI in ``scripts/train_cross_rank.py`` adds IO/manifests/
determinism.  Inputs are ONLY the pool + F4 store (no 1m lake is read).
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from nn_robot.data.intraday_confirm import (
    geometric_null_summary,
    geometric_null_u,
)
from nn_robot.models.side_selector import (
    SIDE_ABSTAIN,
    SIDE_LONG,
    SIDE_SHORT,
    side_correct,
)

# --- frozen control constants (ADR-0020, touch-grid control cell) ----------
H_CONTROL = 30                 # control horizon
K_SL_CONTROL = 1.0             # control cell sl distance
K_TP_CONTROL = 1.65            # control cell tp distance
DENOM = K_SL_CONTROL + K_TP_CONTROL
P_LONG_GEO = K_SL_CONTROL / DENOM      # 0.37736 (x = 0)
P_SHORT_GEO = K_TP_CONTROL / DENOM     # 0.62264 (x = 0)

# signal (PIT <= D-1, F4 store, side-identical)
SIGNAL_FEATURES: tuple[str, ...] = ("carry_z_252", "x_ret_21_raw")

N_BOOT = 2000                  # day-block bootstrap replications
BOOT_SEED = 20261206           # fixed bootstrap seed (race_gate convention)
WFCV_FOLDS = 5                 # chronological day-folds
WFCV_N_PASS_MIN = 4            # >= 4/5 folds with per-fold excess > 0

# economics anchors (cycle, frozen at PLAN-20261207 start)
T_SAW = 0.8421                 # saw-channel T' (W0.5), PIT, pinned
B_NET = 1.569043               # frozen b_net (control cell)
FILL8 = 17.62                  # honest greedy fill @ 8 slots (dd_envelope)
GOAL_LAW = 7.5                 # F * ((1+b_net)*p - 1) >= 7.5
# p_comp required for PASS: F*( (1+b_net)*p - 1 ) >= 7.5  =>  p >= (1+7.5/F)/(1+b_net)
P_COMP_PASS = (1.0 + GOAL_LAW / FILL8) / (1.0 + B_NET)   # 0.5548...

# sanity anchors (verified diagnostics; fail-fast in the CLI)
PAIRS_ADM = 10883              # pair_frame adm_30 pairs (train+val)
VAL_T_ADM = 1557               # val T adm_30 pairs
DY_BALANCE_VAL_T = 0.5042      # long-wins share on val T


def within_day_composite(
    features: pd.DataFrame,
    day: Sequence[Any],
    signal_cols: Sequence[str] = SIGNAL_FEATURES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row composite rank in [0,1] + per-day pair count + eligibility.

    ``features`` carries the two signal columns (rows of ONE day cross-section
    at a time or many days -- grouping is by the row-aligned ``day``);
    ``day`` is row-aligned to ``features``.  For each day with ``n >= 2``
    finite rows: average-rank normalized to [0,1] of each signal column
    within the day; ``composite = mean(two ranks)``.  Days with ``n < 2``
    yield ``composite = NaN`` (abstention -- no viable cross-section).
    Returns ``(composite, n_pairs_per_day, eligible)``, all row-aligned.
    Deterministic (no RNG).
    """
    cols = [str(c) for c in signal_cols]
    for c in cols:
        if c not in features.columns:
            raise ValueError(f"signal column {c!r} missing from features")
    f = features
    if isinstance(f.index, pd.MultiIndex):
        f = f.reset_index()
    df = pd.DataFrame({
        "day": pd.to_datetime(pd.Series(day), errors="coerce", utc=True)
        .dt.tz_convert(None).dt.normalize().to_numpy(),
    })
    for c in cols:
        df[c] = pd.to_numeric(f[c], errors="coerce").to_numpy(dtype=float)
    fin = np.isfinite(df[cols[0]].to_numpy()) & np.isfinite(df[cols[1]].to_numpy())
    df["_fin"] = fin.astype(np.int64)
    # The cross-section of a day is its BOTH-finite subset (pre-reg: "a pair is
    # dropped if either feature is NaN"): rank over that subset only, so the
    # denominator matches the eligible population.  Index-preserving (row order
    # never changes); NaN rows keep composite = NaN.
    sub = df[df["_fin"] == 1].copy()
    comp = np.full(len(df), np.nan, dtype=float)
    n_pd = np.zeros(len(df), dtype=np.int64)
    if len(sub):
        n_sub = sub.groupby("day")["_fin"].transform("sum").to_numpy(dtype=float)
        r1 = sub.groupby("day")[cols[0]].rank(method="average").to_numpy(dtype=float)
        r2 = sub.groupby("day")[cols[1]].rank(method="average").to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            comp_sub = 0.5 * ((r1 - 1.0) / (n_sub - 1.0)
                              + (r2 - 1.0) / (n_sub - 1.0))
        # day with < 2 both-finite pairs -> abstention (no viable cross-section)
        comp_sub = np.where(n_sub >= 2.0, comp_sub, np.nan)
        pos = np.flatnonzero(df["_fin"].to_numpy() == 1)  # ascending, = sub order
        comp[pos] = comp_sub
        n_pd[pos] = n_sub.astype(np.int64)
    eligible = np.isfinite(comp) & (n_pd >= 2)
    return comp, n_pd, eligible


def assign_sides(composite: Sequence[Any]) -> np.ndarray:
    """LONG when composite >= 0.5 (strong half), SHORT when < 0.5, abstain NaN."""
    c = pd.to_numeric(pd.Series(composite), errors="coerce").to_numpy(dtype=float)
    out = np.full(len(c), SIDE_ABSTAIN, dtype=np.int64)
    fin = np.isfinite(c)
    out[fin & (c >= 0.5)] = SIDE_LONG
    out[fin & (c < 0.5)] = SIDE_SHORT
    return out


def _fold_id(day: Sequence[Any], n_folds: int = WFCV_FOLDS) -> np.ndarray:
    """Chronological day-fold id (same bucket rule as intraday_confirm)."""
    days = pd.to_datetime(pd.Series(day), errors="coerce", utc=True) \
        .dt.tz_convert(None).dt.normalize().to_numpy()
    uniq = np.unique(days)
    n_day = len(uniq)
    nf = int(min(max(n_folds, 1), n_day))
    fold_of_day = np.clip((np.arange(n_day) * nf) // n_day, 0, nf - 1)
    return fold_of_day[np.searchsorted(uniq, days)]


def cross_sectional_gate(
    *,
    day: Sequence[Any],
    features: pd.DataFrame,
    dy: Sequence[float],
    signal_cols: Sequence[str] = SIGNAL_FEATURES,
    sl_distance: float = K_SL_CONTROL,
    tp_distance: float = K_TP_CONTROL,
    n_boot: int = N_BOOT,
    boot_seed: int = BOOT_SEED,
    wfcv_folds: int = WFCV_FOLDS,
    wfcv_n_pass_min: int = WFCV_N_PASS_MIN,
    t_saw: float = T_SAW,
    b_net: float = B_NET,
    fill8: float = FILL8,
    goal_law: float = GOAL_LAW,
    p_comp_pass: float | None = None,
) -> dict[str, Any]:
    """Full P1-a gate report on the eligible val population.

    ``day`` / ``dy`` row-aligned; ``features`` must carry the signal columns.
    Internal eligibility: both features finite AND day >= 2 eligible pairs AND
    ``dy != 0`` (the caller already restricts to val T; here ``dy == 0`` rows
    are dropped defensively).  Returns the absolute ``U'`` (reference only),
    the geo-null ``U0(geo)``, ``excess``/SE/z, the day-block 95% CI of the
    residual, WFCV per-fold excess, the economics bit and the verdict.
    Deterministic (RNG only in the bootstrap, fixed seed).
    """
    cols = [str(c) for c in signal_cols]
    days = pd.to_datetime(pd.Series(day), errors="coerce", utc=True) \
        .dt.tz_convert(None).dt.normalize().to_numpy()
    dy_a = pd.to_numeric(pd.Series(dy), errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(days).any():
        raise ValueError("cross_sectional_gate needs at least one finite day")
    comp, n_pd, eligible = within_day_composite(features, days, signal_cols)
    feats = features
    if isinstance(feats.index, pd.MultiIndex):
        feats = feats.reset_index()
    both_fin = (np.isfinite(pd.to_numeric(feats[cols[0]], errors="coerce").to_numpy())
                & np.isfinite(pd.to_numeric(feats[cols[1]], errors="coerce").to_numpy()))
    pop = (dy_a != 0.0) & eligible
    if not bool(pop.any()):
        return {"n_pop": 0, "n_days": 0, "u_prime": None, "u0_geo": None,
                "excess": None, "se": None, "z": None, "ci_lb": None,
                "ci_ub": None, "contains_zero": None, "primary_ok": False,
                "wfcv": {"folds_n": 0, "n_pass": 0, "fold_excess": [],
                         "gate_ok": False}, "p_comp": None,
                "law": None, "econ_ok": False, "verdict": "FAIL",
                "n_abstain_nan_feat": 0, "n_abstain_single_pair_day": 0,
                "n_abstain_dy0": 0}

    d_pop = days[pop]
    dec_pop = assign_sides(comp[pop])
    dy_pop = dy_a[pop]
    correct = side_correct(dec_pop, dy_pop)
    u = float(correct.mean())
    # geo-null at entry position x = 0 (no intraday move): P(win|geometry)
    p_i = geometric_null_u(dec_pop, np.zeros(len(dec_pop)),
                           sl_distance, tp_distance)
    geo = geometric_null_summary(
        day=d_pop, decision=dec_pop,
        x_atr=np.zeros(len(dec_pop), dtype=float), correct=correct,
        sl_distance=sl_distance, tp_distance=tp_distance,
        n_boot=n_boot, seed=boot_seed)
    # WFCV: per-fold excess > 0
    fold_id = _fold_id(d_pop, wfcv_folds)
    fold_excess: list[float] = []
    n_pass = 0
    for f in range(wfcv_folds):
        m = fold_id == f
        if not bool(m.any()):
            continue
        e = float(correct[m].mean() - p_i[m].mean())
        fold_excess.append(e)
        if e > 0.0:
            n_pass += 1
    wfcv_ok = bool(n_pass >= wfcv_n_pass_min)

    # economics (report + gate bit)
    p_comp = float(t_saw) * u
    pp = p_comp_pass if p_comp_pass is not None else P_COMP_PASS
    lhs = float(fill8 * ((1.0 + b_net) * p_comp - 1.0))
    econ_ok = bool(lhs >= goal_law)
    law = {"t_saw": float(t_saw), "u_prime": u, "p_comp": p_comp,
           "p_comp_pass": float(pp), "fill": float(fill8),
           "lhs": lhs, "need": float(goal_law), "ok": econ_ok,
           "u_required": float((1.0 + goal_law / fill8) / (1.0 + b_net) / t_saw)}

    primary_ok = bool(geo["ci_lb"] > 0.0)
    if primary_ok and wfcv_ok and econ_ok:
        verdict = "PASS"
    elif primary_ok:
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"

    return {
        "n_pop": int(pop.sum()),
        "n_days": int(len(np.unique(d_pop))),
        "u_prime": u,
        "n_correct": int(correct.sum()),
        "u0_geo": float(p_i.mean()),
        "excess": float(u - float(p_i.mean())),
        "se": geo["se"], "z": geo["z"],
        "ci_lb": geo["ci_lb"], "ci_ub": geo["ci_ub"],
        "contains_zero": geo["contains_zero"],
        "p_long_geo": P_LONG_GEO, "p_short_geo": P_SHORT_GEO,
        "primary_ok": primary_ok,
        "wfcv": {"folds_n": int(len(fold_excess)), "n_pass": n_pass,
                 "fold_excess": [round(float(x), 6) for x in fold_excess],
                 "gate_ok": wfcv_ok},
        "p_comp": p_comp,
        "law": law, "econ_ok": econ_ok,
        "verdict": verdict,
        "n_abstain_nan_feat": int((~both_fin & (dy_a != 0.0)).sum()),
        "n_abstain_single_pair_day": int((both_fin & ~eligible & (dy_a != 0.0)).sum()),
        "n_abstain_dy0": int((dy_a == 0.0).sum()),
    }


def tercile_split(
    *,
    day: Sequence[Any],
    features: pd.DataFrame,
    dy: Sequence[float],
    signal_cols: Sequence[str] = SIGNAL_FEATURES,
    min_pairs_day: int = 4,
) -> dict[str, Any]:
    """Report-only tercile split: LONG top-third, SHORT bottom-third (per day).

    Days with fewer than ``min_pairs_day`` eligible pairs abstain entirely.
    Returns per-selected U' and the geometric null summary (reference only).
    """
    days = pd.to_datetime(pd.Series(day), errors="coerce", utc=True) \
        .dt.tz_convert(None).dt.normalize().to_numpy()
    dy_a = pd.to_numeric(pd.Series(dy), errors="coerce").to_numpy(dtype=float)
    comp, n_pd, _ = within_day_composite(features, days, signal_cols)
    df = pd.DataFrame({"day": days, "comp": comp, "n": n_pd, "dy": dy_a})
    df = df[df["dy"] != 0.0].copy()
    sel = np.zeros(len(df), dtype=bool)
    if len(df):
        df["_q"] = df.groupby("day")["comp"].rank(method="average", pct=True)
        big = df.groupby("day")["comp"].transform("size").to_numpy() >= min_pairs_day
        q = df["_q"].to_numpy()
        sel = big & ((q <= 1.0 / 3.0) | (q > 2.0 / 3.0))
        df = df[sel]
    if not len(df):
        return {"n": 0, "n_days": 0, "u_prime": None, "u0_geo": None,
                "excess": None, "ci_lb": None, "ci_ub": None,
                "contains_zero": None}
    dec = assign_sides(df["comp"].to_numpy())
    correct = side_correct(dec, df["dy"].to_numpy())
    geo = geometric_null_summary(
        day=df["day"].to_numpy(), decision=dec,
        x_atr=np.zeros(len(df), dtype=float), correct=correct)
    return {
        "n": len(df), "n_days": int(df["day"].nunique()),
        "u_prime": float(correct.mean()),
        "u0_geo": geo["u0"], "excess": geo["excess"], "se": geo["se"],
        "ci_lb": geo["ci_lb"], "ci_ub": geo["ci_ub"],
        "contains_zero": geo["contains_zero"],
    }


def by_year_u(
    *,
    day: Sequence[Any],
    features: pd.DataFrame,
    dy: Sequence[float],
    signal_cols: Sequence[str] = SIGNAL_FEATURES,
) -> list[dict[str, float | int]]:
    """Per-year U' on the eligible population (honest denominator)."""
    days = pd.to_datetime(pd.Series(day), errors="coerce", utc=True) \
        .dt.tz_convert(None).dt.normalize().to_numpy()
    dy_a = pd.to_numeric(pd.Series(dy), errors="coerce").to_numpy(dtype=float)
    comp, n_pd, eligible = within_day_composite(features, days, signal_cols)
    pop = (dy_a != 0.0) & eligible
    dec = assign_sides(comp)
    yr = pd.to_datetime(pd.Series(days)).dt.year.to_numpy()
    rows: list[dict[str, float | int]] = []
    for y in sorted({int(v) for v in yr[pop]}):
        m = pop & (yr == y)
        if not bool(m.any()):
            continue
        corr = side_correct(dec[m], dy_a[m])
        rows.append({"year": int(y), "n": int(m.sum()),
                     "u_prime": float(corr.mean())})
    return rows


def smile_rank_corr(
    *,
    day: Sequence[Any],
    smile: Sequence[float],
    dy: Sequence[float],
    n_perm: int = 999,
    seed: int = 1,
) -> dict[str, float | int | None]:
    """Report-only (P1-b pre-reg T-20261207-04): non-directional curvature.

    ``o_smile_25d`` has no sign/direction, so it cannot be a directed side
    ranker; the pre-reg registers it as reference only -- the Spearman
    correlation of the *within-day* percentile rank of ``smile`` with the
    winning side ``dy`` (on val T rows where smile is finite), plus a
    within-day permutation null (shuffle ``dy`` within day) p-value.
    Strictly informational; never gates.
    """
    days = pd.to_datetime(pd.Series(day), errors="coerce", utc=True) \
        .dt.tz_convert(None).dt.normalize().to_numpy()
    s = pd.to_numeric(pd.Series(smile), errors="coerce").to_numpy(dtype=float)
    d = pd.to_numeric(pd.Series(dy), errors="coerce").to_numpy(dtype=float)
    fin = np.isfinite(s) & np.isfinite(d) & (d != 0.0)
    n = int(fin.sum())
    if n < 4:
        return {"n": n, "spearman": None, "perm_p": None}
    sd = pd.DataFrame({"idx": np.flatnonzero(fin),
                       "day": days[fin], "s": s[fin], "dy": d[fin]})
    sd["rank"] = sd.groupby("day")["s"].rank(method="average").to_numpy(dtype=float)
    r = sd["rank"].to_numpy(dtype=float)
    dyy = sd["dy"].to_numpy(dtype=float)
    rho = float(np.corrcoef(r, dyy)[0, 1])
    days_u = sd["day"].to_numpy(dtype=days.dtype)
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        perm_dy = np.empty_like(dyy)
        for g in np.unique(days_u):
            idx = np.flatnonzero(days_u == g)
            perm_dy[idx] = rng.permutation(dyy[idx])
        if np.corrcoef(r, perm_dy)[0, 1] >= rho:
            count += 1
    return {"n": n, "spearman": rho,
            "perm_p": float((count + 1) / (n_perm + 1))}


class CrossRankConfig(BaseModel):
    """P1-a config (``configs/train_cross_rank.yaml``).

    Numeric knobs live here; paths are read by the CLI (kept out of the module).
    """

    h_control: int = Field(default=H_CONTROL)
    k_sl: float = Field(default=K_SL_CONTROL)
    k_tp: float = Field(default=K_TP_CONTROL)
    signal_features: tuple[str, ...] = Field(default=SIGNAL_FEATURES)
    n_boot: int = Field(default=N_BOOT)
    boot_seed: int = Field(default=BOOT_SEED)
    wfcv_folds: int = Field(default=WFCV_FOLDS)
    wfcv_n_pass_min: int = Field(default=WFCV_N_PASS_MIN)
    t_saw: float = Field(default=T_SAW)
    b_net: float = Field(default=B_NET)
    fill8: float = Field(default=FILL8)
    goal_law: float = Field(default=GOAL_LAW)
    val_end: str = "2025-09-26"

    @classmethod
    def from_yaml(cls, path: str | None = None) -> "CrossRankConfig":
        import yaml
        cfg = cls()
        if path:
            raw = yaml.safe_load(open(path, encoding="utf-8"))["cross_rank"]
            cfg = cls(**raw)
        return cfg


__all__ = [
    "H_CONTROL", "K_SL_CONTROL", "K_TP_CONTROL", "P_LONG_GEO", "P_SHORT_GEO",
    "SIGNAL_FEATURES", "N_BOOT", "BOOT_SEED", "WFCV_FOLDS", "WFCV_N_PASS_MIN",
    "T_SAW", "B_NET", "FILL8", "GOAL_LAW", "P_COMP_PASS",
    "PAIRS_ADM", "VAL_T_ADM", "DY_BALANCE_VAL_T",
    "within_day_composite", "assign_sides", "cross_sectional_gate",
    "tercile_split", "by_year_u", "smile_rank_corr", "CrossRankConfig",
]
