"""B2 stage-2: grid engine for the cross-sectional alpha factory (W1, PLAN-20261208d).

Runs the full pre-registered grid ``(family 8 x transform 4 x h 5 x weight 2 x
condition 7) = 2 240`` signal cells + the same 2 240 placebo cells on the frozen
xsec panel (TRIALS.md:1253-1299, T-20261208-02).  Pure numpy/pandas, no RNG
except the two fixed seeds (bootstrap + placebo), CPU-friendly.

Cell semantics (binding, TRIALS.md:1253-1299 / W1 docstring):

* universe: ``eligible`` from B1; a day is active iff at least ``MIN_ELIGIBLE``
  eligible names (radix gate).  ``test`` rows are never used for any statistic.
* score (per day, [n_day, n_secid]): family members -> ``z`` (per-day
  cross-sectional z over eligible, ``|z|<=20``, mean over >=1 non-NaN member);
  ``rank`` (mean per-day percentile rank, average ties); ``tz`` (member
  own-history z 252d/min 126d, then per-day cross-sectional z, mean);
  ``minr`` (min per-day rank).  ``regime`` family is market timing: members are
  day scalars and the score is a *day scalar* (row-broadcast):
  ``z`` = mean raw member scalar, ``tz`` = mean own-history z, ``rank`` = mean
  own-history percentile rank, ``minr`` = min own-history percentile rank.
* weights (gross 1.0): ``quint`` top/bottom 20 % percentiles (0.5 long /
  0.5 short); ``rw`` linear ``(rank-0.8)/sum`` / ``(0.2-rank)/sum`` normalized
  to 0.5 each; then HOLD=10 active-day tranche smoothing (rolling mean over the
  active-day subsequence, min_periods=1, 0-fill).  ``regime`` cells use
  ``tone*0.5`` for all eligible, ``tone = sign(score)`` for z/tz and
  ``tone = 1`` iff ``score > 0.5`` for rank/minr.
* per-day rate ``r_t = (sum_i W_it * fwd_ret_h_it) / h``; turnover
  ``turn_t = |W_t - W_{t-1}|.sum`` over the active-day subsequence
  (``W_{-1} = 0``); ``net = r - cost * turn`` with cost in {0.0010, 0.0007}
  (primary = costs[0] drives the gate, secondary is reported).
* conditions (7): none; reg1..reg4 = (bull,lo)/(bull,hi)/(bear,lo)/(bear,hi)
  with ``bull = imoex_ret21 > 0``, ``hi_vol = imoex_sig20 > train-median``;
  disp_lo/disp_hi = cross-sectional dispersion below/above train terciles
  (thresholds derived from sim/train days only; PIT).  Conditions only select
  which active days enter the statistics; weights/turnover are always
  active-day.
* statistics (monthly, on the shared ``sim``-day grid, 0-fill for empty
  months): net %/mo, sd (ddof=1), Sharpe/mo, t, q=%/quarter (x3),
  DD p5 (mean - 1.645*sd), +month fraction, turnover/day, per-year net sums.
  dayblock CI = month block bootstrap (B=2000, seed 20261208); deflated Sharpe
  over N_trials=2240 (``deflated_sharpe``); PBO via ``pboc_cscv`` on a
  deterministic cell subsample (report only).
* gate (train only): a real cell passes iff ``sharpe_mo >= 0.35`` and
  deflated LB > 0 (``sharpe_mo > sr_star``) and ``psr >= 0.95`` and >= 6 of the
  last min(10, n_years) calendar years are positive; the same filter applied to
  the placebo cells must select none.  ``val`` is reported only for the single
  best (highest deflated LB) real cell (independent of the gate); ``test`` is
  never read.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd

from nn_robot.backtest.selection_bias import deflated_sharpe, pboc_cscv, zbar
from nn_robot.data.xsec_factory import FAMILY_BY_FEATURE, FAMILIES, FEATURE_NAMES

# ---------------------------------------------------------------------------
# grid constants (binding, TRIALS.md:1253-1299)
# ---------------------------------------------------------------------------
FAMILIES_GRID: tuple[str, ...] = tuple(FAMILIES)          # 8, sorted
TRANSFORMS: tuple[str, ...] = ("z", "rank", "tz", "minr")
HS: tuple[int, ...] = (1, 3, 5, 10, 21)
WEIGHTS: tuple[str, ...] = ("quint", "rw")
CONDITIONS: tuple[str, ...] = (
    "none", "reg1", "reg2", "reg3", "reg4", "disp_lo", "disp_hi")

N_TRIALS = 2240          # 8*4*5*2*7 == len(FAMILIES_GRID)*len(TRANSFORMS)*...
HOLD = 10                # active-day tranche length (as probe_xsec_panel)
MIN_ELIGIBLE = 40        # radix gate: days with >= this many eligible names
DEFAULT_COSTS: tuple[float, float] = (0.0010, 0.0007)
Z_CLIP = 20.0            # cross-sectional z clip per member
TZ_WINDOW = 252          # member own-history z window
TZ_MINP = 126
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 20261208
PLACEBO_SEED = 20261208
PBO_SAMPLES = 16         # complementary pairs (n_splits_cv) - report only
PBO_NULL = 250           # permutation-null size for deflated PBO (report only)
PBO_SEED = 42
PBO_CELLS_MAX = 512      # deterministic cell subsample cap for the report PBO

# gate (TRIALS.md:1293): Sharpe/mo, deflated bits, years
SR_MIN = 0.35
PSR_MIN = 0.95
YEARS_POS_MIN = 6
YEARS_CONSIDER_MAX = 10

_FAMILY_MEMBERS: dict[str, tuple[str, ...]] = {
    fam: tuple(n for n in FEATURE_NAMES if FAMILY_BY_FEATURE[n] == fam)
    for fam in FAMILIES_GRID
}


# ---------------------------------------------------------------------------
# small helpers (pure, deterministic)
# ---------------------------------------------------------------------------
def _row_z_clip(x: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    """Per-day cross-sectional z over eligible, clip |z|<=20, NaN outside."""
    valid = eligible & ~np.isnan(x)
    xv = np.where(valid, x, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"), \
            warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu = np.nanmean(xv, axis=1)
        sd = np.nanstd(xv, axis=1, ddof=0)
        z = (x - mu[:, None]) / np.where(sd > 0.0, sd, np.nan)[:, None]
    z = np.clip(z, -Z_CLIP, Z_CLIP)
    return np.where(valid, z, np.nan)


def _own_history_z(x: np.ndarray) -> np.ndarray:
    """Column-wise rolling z (window 252 / minp 126, ddof=0) over the day axis.

    Row ``d`` uses value ``x[d]`` and window statistics over rows
    ``[d-251, d]`` (the current value is known at decision time -> no
    lookahead of the *target*; the row's own value is the signal, that is the
    intended semantics of "tz").
    """
    df = pd.DataFrame(x)
    mu = df.rolling(TZ_WINDOW, min_periods=TZ_MINP).mean()
    sd = df.rolling(TZ_WINDOW, min_periods=TZ_MINP).std(ddof=0)
    z = (df - mu) / sd.replace(0.0, np.nan)
    return z.to_numpy(dtype="float64")


def _own_history_pctrank(x: np.ndarray) -> np.ndarray:
    """Per-day percentile rank vs the trailing window (rows d-251..d-1, PIT).

    Average-tying percentile of ``x[d]`` within the *previous* ``TZ_WINDOW``
    rows (min ``TZ_MINP``): (count_less + 0.5*count_equal)/n_window; NaN when
    the window is too short.  Operates on column 0 (regime members are day
    scalars) but returns the full ``[n_day, n_secid]`` broadcast.
    """
    v = np.asarray(x, dtype="float64")
    scalar = v[:, 0]
    n = len(scalar)
    out = np.full((n, v.shape[1]), np.nan, dtype="float64")
    if n < TZ_MINP:
        return out
    for d in range(TZ_MINP, n):
        win = scalar[d - TZ_WINDOW:d]
        win = win[np.isfinite(win)]
        if win.size < TZ_MINP or not np.isfinite(scalar[d]):
            continue
        win_sorted = np.sort(win)
        less = int(np.searchsorted(win_sorted, scalar[d], side="left"))
        leq = int(np.searchsorted(win_sorted, scalar[d], side="right"))
        pct = (less + 0.5 * (leq - less)) / win.size
        out[d, :] = pct
    return out


def _rank_rows_pct(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per-row percent rank with average ties (pandas ``rank(pct=True)``
    compatible), NaN where ``valid`` is False.  Deterministic (mergesort)."""
    n_day, n_sec = x.shape
    V = np.where(valid, x, np.inf)
    nv = valid.sum(axis=1)
    order = np.argsort(V, axis=1, kind="mergesort")
    sorted_v = np.take_along_axis(V, order, axis=1)
    eq = np.ones_like(sorted_v, dtype=bool)
    eq[:, 1:] = sorted_v[:, 1:] != sorted_v[:, :-1]
    pos_flat = (np.arange(1, n_sec + 1, dtype="float64")[None, :]
                .repeat(n_day, axis=0)).ravel()
    gid = np.cumsum(eq, axis=1) - 1
    row_groups = eq.sum(axis=1)
    prefix = np.cumsum(row_groups, dtype=np.int64) - row_groups
    global_gid = (prefix[:, None] + gid).ravel()
    starts = np.flatnonzero(np.concatenate([[True], global_gid[1:] !=
                                            global_gid[:-1]]))
    with np.errstate(invalid="ignore"):
        group_sum = np.add.reduceat(pos_flat, starts)
        group_cnt = np.add.reduceat(np.ones_like(pos_flat), starts)
    avg_rank = group_sum / np.maximum(group_cnt, 1)
    rank1 = avg_rank[global_gid].reshape(n_day, n_sec)
    pct = rank1 / np.maximum(nv[:, None], 1)
    scatter = np.empty_like(pct)
    scatter[np.arange(n_day)[:, None], order] = pct
    return np.where(valid, scatter, np.nan)


def _nanmean_stack(members: Sequence[np.ndarray]) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"), \
            warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.stack(members, axis=0), axis=0)


def _nanmin_stack(members: Sequence[np.ndarray]) -> np.ndarray:
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmin(np.stack(members, axis=0), axis=0)


def eligible_wide(frame: pd.DataFrame, day: pd.DatetimeIndex,
                  secid: np.ndarray) -> np.ndarray:
    """Wide ``[n_day, n_secid]`` *bool* eligible from the long B1 frame.

    A ``(day, secid)`` combo absent from the long frame is **not** eligible
    (False) -- this is the binding universe semantics (TRIALS.md:1258-1259:
    VALUE20 >= 50 M RUB and age >= 120 d and liquid20; missing means the name
    is not in the tradable panel that day).  Regression: ``to_numpy(dtype="bool")``
    casts NaN -> True, which silently ballooned the universe to ~330 names/day
    (all 2 749 days "active") on the frozen panel instead of ~50 names/day /
    800 of 1 925 train days -- fixed 2026-12-08 (incident, W1-canon superseded).
    """
    pivot = (pd.DataFrame({"day": frame["day"].values,
                           "secid": frame["secid"].values,
                           "v": frame["eligible"].to_numpy(dtype="float64")})
             .pivot(index="day", columns="secid", values="v")
             .sort_index().sort_index(axis=1)
             .reindex(index=day, columns=secid))
    filled = np.nan_to_num(pivot.to_numpy(dtype="float64"), nan=0.0)
    return filled.astype(bool)


# ---------------------------------------------------------------------------
# required public API
# ---------------------------------------------------------------------------
def make_scores(members: Sequence[np.ndarray], family: str, transform: str,
                eligible: np.ndarray) -> np.ndarray:
    """Per-day score [n_day, n_secid] for a family+transform cell.

    ``members``: one [n_day, n_secid] float array per family member (regime
    members are day scalars, row-broadcast).  See module docstring for the
    per-transform semantics; ``tz`` non-regime chains own-history z then a
    cross-sectional z.
    """
    if not members:
        raise ValueError(f"family {family!r} has no members")
    if transform not in TRANSFORMS:
        raise ValueError(f"unknown transform {transform!r}")
    if family == "regime":
        if transform == "z":
            return _nanmean_stack(members)                       # raw scalar
        if transform == "tz":
            return _nanmean_stack([_own_history_z(m) for m in members])
        pcts = [_own_history_pctrank(m) for m in members]
        if transform == "rank":
            return _nanmean_stack(pcts)
        if transform == "minr":
            return _nanmin_stack(pcts)
        raise ValueError(f"unknown regime transform {transform!r}")
    if transform == "z":
        return _nanmean_stack([_row_z_clip(m, eligible) for m in members])
    if transform == "tz":
        return _nanmean_stack(
            [_row_z_clip(_own_history_z(m), eligible) for m in members])
    ranks = [_rank_rows_pct(m, eligible & ~np.isnan(m)) for m in members]
    if transform == "rank":
        return _nanmean_stack(ranks)
    if transform == "minr":
        return _nanmin_stack(ranks)
    raise ValueError(f"unknown transform {transform!r}")


def make_weights(score: np.ndarray, family: str, transform: str,
                 weight_type: str, eligible: np.ndarray,
                 active: np.ndarray) -> np.ndarray:
    """Raw (pre-tranche) [n_day, n_secid] weights, gross 1.0.

    ``quint``/``rw`` for non-regime families; ``regime`` uses ``tone*0.5`` for
    all eligible (market timing) with ``tone = sign(score)`` for z/tz and
    ``tone = 1`` iff ``score > 0.5`` for rank/minr.  Non-eligible names and
    non-active days are zeroed.
    """
    if weight_type not in WEIGHTS:
        raise ValueError(f"unknown weight_type {weight_type!r}")
    if family == "regime":
        row = score[:, 0]
        if transform in ("z", "tz"):
            tone = np.sign(row)
            tone[tone == 0.0] = 1.0
        else:  # rank / minr: score is a percentile, neutral point 0.5
            tone = np.where(np.isfinite(row) & (row > 0.5), 1.0, -1.0)
        w = np.where(eligible, 0.5 * tone[:, None], 0.0)
        w = np.where(active[:, None], w, 0.0)
        return w.astype("float64")

    valid = eligible & ~np.isnan(score)
    rank = _rank_rows_pct(score, valid)
    if weight_type == "quint":
        longw = (rank >= 1.0 - 0.20).astype("float64")
        shortw = (rank <= 0.20).astype("float64")
    else:  # rw
        longw = np.maximum(rank - 0.80, 0.0)
        shortw = np.maximum(0.20 - rank, 0.0)
    longw = np.where(valid, longw, 0.0)
    shortw = np.where(valid, shortw, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        lsum = longw.sum(axis=1)
        ssum = shortw.sum(axis=1)
        W = 0.5 * longw / np.where(lsum > 0, lsum, np.nan)[:, None]
        W = W - 0.5 * shortw / np.where(ssum > 0, ssum, np.nan)[:, None]
    W = np.where(active[:, None], W, 0.0)
    return W


def radix_gate(eligible: np.ndarray, min_eligible: int = MIN_ELIGIBLE
               ) -> np.ndarray:
    """[n_day] bool: day active iff at least ``min_eligible`` names eligible."""
    return eligible.sum(axis=1) >= min_eligible


def _day_scalar_from_wide(arr: np.ndarray) -> np.ndarray:
    """[n_day] nan-mean of a row-broadcast (day-scalar) wide feature."""
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(arr, axis=1)


def condition_masks(gdata: "GridData", train_mask: np.ndarray,
                    min_eligible: int = MIN_ELIGIBLE) -> dict[str, np.ndarray]:
    """Per-condition [n_day] bool masks.

    Thresholds (bull / hi_vol median / dispersion terciles) are derived from
    ``train_mask`` rows only (PIT).  A day enters a condition only if it also
    passes the radix gate and the driver scalar is finite.
    """
    active = radix_gate(gdata.eligible, min_eligible)
    tr = train_mask & active

    imoex_ret21 = _day_scalar_from_wide(gdata.features["imoex_ret21"])
    imoex_sig20 = _day_scalar_from_wide(gdata.features["imoex_sig20"])
    disp = _day_scalar_from_wide(gdata.features["xsec_disp"])

    bull = np.zeros(len(gdata.day), dtype=bool)
    hi_vol = np.zeros(len(gdata.day), dtype=bool)
    disp_lo = np.zeros(len(gdata.day), dtype=bool)
    disp_hi = np.zeros(len(gdata.day), dtype=bool)

    fin = np.isfinite(imoex_ret21)
    bull[fin] = imoex_ret21[fin] > 0.0

    sig_tr = imoex_sig20[tr & np.isfinite(imoex_sig20)]
    if sig_tr.size:
        med = float(np.median(sig_tr))
        fin_sig = np.isfinite(imoex_sig20)
        hi_vol[fin_sig] = imoex_sig20[fin_sig] > med

    disp_tr = disp[tr & np.isfinite(disp)]
    if disp_tr.size:
        lo, hi = np.quantile(disp_tr, [1.0 / 3.0, 2.0 / 3.0])
        fin_disp = np.isfinite(disp)
        disp_lo[fin_disp] = disp[fin_disp] < lo
        disp_hi[fin_disp] = disp[fin_disp] > hi

    bear = ~bull
    return {
        "none": active,
        "reg1": active & bull & ~hi_vol,
        "reg2": active & bull & hi_vol,
        "reg3": active & bear & ~hi_vol,
        "reg4": active & bear & hi_vol,
        "disp_lo": active & disp_lo,
        "disp_hi": active & disp_hi,
    }


def smooth_tranches(weights: np.ndarray, active: np.ndarray,
                    hold: int = HOLD) -> np.ndarray:
    """Rolling mean over the active-day subsequence (min_periods=1),
    reindexed to the full day axis, 0-fill (probe conventions)."""
    W = pd.DataFrame(weights)
    act = W.iloc[np.flatnonzero(active)]
    smooth = act.rolling(hold, min_periods=1).mean()
    out = smooth.reindex(W.index).fillna(0.0).to_numpy(dtype="float64")
    return out


def cell_series(weights_smooth: np.ndarray, fwd: np.ndarray, h: int,
                active: np.ndarray, day_index: pd.DatetimeIndex,
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-active-day (return, turnover, day) for a cell.

    ``ret_day = sum_i W_it * fwd_ret_h_it / h``; a day with any selected name
    lacking a forward return is excluded (NaN).  ``turn_day[j] =
    |W_j - W_{j-1}|.sum`` over the active subsequence (``W_{-1}=0``).
    """
    idx = np.flatnonzero(active)
    W = weights_smooth[idx]
    F = fwd[idx]
    bad_day = ((W != 0.0) & np.isnan(F)).any(axis=1)
    with np.errstate(invalid="ignore"):
        ret = np.where(bad_day, np.nan, np.nansum(W * F, axis=1) / float(h))
    turn = np.zeros(len(idx), dtype="float64")
    if len(idx):
        turn[0] = float(np.abs(W[0]).sum())
        if len(idx) > 1:
            turn[1:] = np.abs(W[1:] - W[:-1]).sum(axis=1)
    days = day_index[idx].to_numpy()
    return ret, turn, days


def cell_stats(ret_day: np.ndarray, turn_day: np.ndarray,
               month_codes: np.ndarray, year_codes: np.ndarray,
               year_labels: Sequence[int], cond_mask: np.ndarray,
               costs: Sequence[float], n_months: int, n_years: int
               ) -> dict[str, Any]:
    """Performance stats for one cell over its condition days.

    ``cond_mask`` is [n_active] bool; ``month_codes``/``year_codes`` in
    [0..n_months)/[0..n_years) aligned with ``ret_day``; months/years without
    included days contribute 0.0 (shared-grid 0-fill).  Returns
    ``{"costs": {<cost>: {...}}, "years": {<year>: net}, "monthly": {<cost>:
    [n_months]}}``.
    """
    keep = cond_mask & ~np.isnan(ret_day)
    n_days = int(keep.sum())
    r = ret_day[keep]
    t = turn_day[keep]
    m = month_codes[keep]
    y = year_codes[keep]
    ret_mo = np.bincount(m, weights=r, minlength=n_months).astype("float64")
    turn_mo = np.bincount(m, weights=t, minlength=n_months).astype("float64")
    year_ret = np.bincount(y, weights=r, minlength=n_years).astype("float64")

    costs_out: dict[float, dict[str, float]] = {}
    monthly_out: dict[float, np.ndarray] = {}
    for cost in costs:
        net_mo = ret_mo - float(cost) * turn_mo
        mean = float(net_mo.mean())
        var = float(net_mo.var(ddof=1)) if n_months > 1 else 0.0
        sd = float(np.sqrt(var)) if var > 0 else 0.0
        sharpe = float(mean / sd) if sd > 0 and np.isfinite(sd) else None
        t_star = (float(mean / (sd / np.sqrt(n_months)))
                  if sd > 0 and np.isfinite(sd) else None)
        dd = (mean - 1.645 * sd) if np.isfinite(sd) else None
        costs_out[float(cost)] = {
            "n_days": n_days,
            "mean_mo_pct": round(100.0 * mean, 6),
            "sd_mo_pct": round(100.0 * sd, 6),
            "sharpe_mo": round(sharpe, 6) if sharpe is not None else None,
            "t": round(t_star, 6) if t_star is not None else None,
            "q_pct": round(300.0 * mean, 6),
            "dd_p5_pct": round(100.0 * dd, 6) if dd is not None else None,
            "pos_month_frac": round(float((net_mo > 0).mean()), 6),
            "turnover_daily": round(float(t.mean()), 6) if n_days else 0.0,
        }
        monthly_out[float(cost)] = net_mo

    yearly_sum: dict[int, float] = {}
    for code, val in enumerate(year_ret):
        yearly_sum[int(year_labels[code])] = round(float(val), 6)
    return {
        "costs": costs_out,
        "monthly": monthly_out,
        "years": yearly_sum,
        "n_months": int(n_months),
        "n_days": n_days,
    }


def dayblock_ci(net_mo: np.ndarray, *,
                b: int = BOOTSTRAP_B, seed: int = BOOTSTRAP_SEED
                ) -> dict[str, Any]:
    """Bootstrap CI of the mean monthly net over shared months.

    ``net_mo`` [n_cells, n_months] (already 0-fill for empty months).
    Resamples ``n_months`` months with replacement (block length 1), mean over
    the drawn months.  Deterministic for a fixed ``seed``.
    """
    M = np.asarray(net_mo, dtype="float64")
    n_months = M.shape[1]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_months, size=(b, n_months))
    means = np.empty((M.shape[0], b), dtype="float64")
    for cell in range(M.shape[0]):
        m = M[cell]
        means[cell] = m[idx].mean(axis=1)
    lo = np.percentile(means, 2.5, axis=1)
    hi = np.percentile(means, 97.5, axis=1)
    mean = means.mean(axis=1)
    return {
        "b": int(b), "seed": int(seed), "n_months": int(n_months),
        "mean_mo": mean.tolist(), "ci_low": lo.tolist(), "ci_high": hi.tolist(),
    }


# ---------------------------------------------------------------------------
# GridData
# ---------------------------------------------------------------------------
@dataclass
class GridData:
    """Wide (day x secid) representation of the frozen panel + B1 features.

    ``features``: feature name -> [n_day, n_secid] float64 wide array (regime
    members are row-broadcast day scalars).  ``eligible`` bool [n_day,n_secid].
    ``fwd_ret``: h -> [n_day, n_secid].  ``day`` sorted DatetimeIndex,
    ``secid`` sorted secid array, ``segment_of_day`` [n_day] object array.
    """
    day: pd.DatetimeIndex
    secid: np.ndarray
    features: dict[str, np.ndarray]
    eligible: np.ndarray
    fwd_ret: dict[int, np.ndarray]
    segment_of_day: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=object))


# ---------------------------------------------------------------------------
# grid runner
# ---------------------------------------------------------------------------
def _run_axis(gdata: GridData, weights_smooth: np.ndarray, family: str,
              transform: str, weight_type: str, h: int, active: np.ndarray,
              cond_masks: dict[str, np.ndarray], costs: Sequence[float],
              month_codes: np.ndarray, year_codes: np.ndarray,
              year_labels: Sequence[int], n_months: int, n_years: int,
              sim_act: np.ndarray) -> list[dict[str, Any]]:
    ret_day, turn_day, days = cell_series(weights_smooth, gdata.fwd_ret[h], h,
                                          active, gdata.day)
    act_idx = np.flatnonzero(active)
    rows: list[dict[str, Any]] = []
    for cond in CONDITIONS:
        cm = cond_masks[cond][act_idx] & sim_act
        stats = cell_stats(ret_day, turn_day, month_codes, year_codes,
                           year_labels, cm, costs, n_months, n_years)
        rows.append({
            "family": family, "transform": transform, "h": int(h),
            "weight": weight_type, "condition": cond,
            "costs": stats["costs"], "years": stats["years"],
            "monthly": stats["monthly"], "n_days": stats["n_days"],
        })
    return rows


def run_grid(gdata: GridData, sim_mask: np.ndarray, *,
             costs: Sequence[float] = DEFAULT_COSTS,
             placebo: bool = True, n_trials: int = N_TRIALS,
             bootstrap_seed: int = BOOTSTRAP_SEED,
             placebo_seed: int = PLACEBO_SEED,
             run_pbo: bool = True,
             smoke: bool = False,
             ) -> dict[str, Any]:
    """Run the full grid (real + placebo) over the ``sim_mask`` day window.

    Returns per-cell records, shared dayblock CI, deflated Sharpe/PBO blocks
    and the gate verdict.  ``sim_mask`` [n_day] selects the days (train) that
    contribute to statistics; val/test days must be False here.  ``smoke=True``
    skips the gate/PBO/CI (structure-only smoke runs).
    """
    active = radix_gate(gdata.eligible)
    cond_masks = condition_masks(gdata, sim_mask)
    day_arr = gdata.day

    sim_days = day_arr[sim_mask]
    grid_months = sorted(sim_days.to_period("M").unique())
    grid_years = sorted(sim_days.year.unique())
    month_to_code = {m: i for i, m in enumerate(grid_months)}
    year_to_code = {int(y): i for i, y in enumerate(grid_years)}
    n_months = len(grid_months)
    n_years = len(grid_years)

    period_of_day = day_arr.to_period("M")
    mc_all = np.array([month_to_code.get(m, 0) for m in period_of_day],
                      dtype=np.int64)
    yc_all = np.array([year_to_code.get(int(y), 0) for y in day_arr.year],
                      dtype=np.int64)
    act_idx = np.flatnonzero(active)
    month_codes = mc_all[act_idx]
    year_codes = yc_all[act_idx]
    sim_act = sim_mask[act_idx]
    year_labels = [int(y) for y in grid_years]

    # real scores: one per family x transform
    score_for: dict[str, dict[str, np.ndarray]] = {}
    for family in FAMILIES_GRID:
        members = [gdata.features[n] for n in _FAMILY_MEMBERS[family]]
        score_for[family] = {
            t: make_scores(members, family, t, gdata.eligible)
            for t in TRANSFORMS}
    cells = _run_all_cells(
        gdata, score_for, active, cond_masks, costs, month_codes, year_codes,
        year_labels, n_months, n_years, sim_act)

    # placebo: single shared uniform score matrix, same code path (8 families
    # re-iterated so the multiplicity matches the real 2240).
    placebo_cells: list[dict[str, Any]] = []
    if placebo:
        rng = np.random.default_rng(placebo_seed)
        pscore = rng.random((len(day_arr), len(gdata.secid)))
        pscore_for = {
            fam: {t: pscore for t in TRANSFORMS} for fam in FAMILIES_GRID}
        placebo_cells = _run_all_cells(
            gdata, pscore_for, active, cond_masks, costs, month_codes,
            year_codes, year_labels, n_months, n_years, sim_act)

    if smoke:
        return {
            "n_real": len(cells), "n_placebo": len(placebo_cells),
            "n_months": n_months, "n_years": n_years,
            "month_grid": [str(m) for m in grid_months],
            "year_grid": grid_years,
            "ci": {}, "ci_placebo": {},
            "deflated": {}, "pbo": {}, "gate": {}, "best": None,
            "cells": cells, "placebo_cells": placebo_cells,
        }

    primary = float(costs[0])
    real_mat = _monthly_matrix(cells, primary, n_months)
    pla_mat = (_monthly_matrix(placebo_cells, primary, n_months)
               if placebo_cells else None)

    ci = dayblock_ci(real_mat, seed=bootstrap_seed)
    ci_placebo = (dayblock_ci(pla_mat, seed=bootstrap_seed)
                  if pla_mat is not None else None)

    verdict = gate_verdict(cells, placebo_cells, real_mat=real_mat,
                           pla_mat=pla_mat, n_trials=n_trials,
                           n_months=n_months, primary=primary,
                           ci_low=ci["ci_low"],
                           ci_high=ci["ci_high"], run_pbo=run_pbo)

    return {
        "n_real": len(cells), "n_placebo": len(placebo_cells),
        "n_months": n_months, "n_years": n_years,
        "month_grid": [str(m) for m in grid_months],
        "year_grid": grid_years,
        "ci": ci, "ci_placebo": ci_placebo,
        "deflated": verdict["deflated"],
        "pbo": verdict["pbo"],
        "gate": verdict["gate"],
        "best": verdict["best"],
        "cells": cells, "placebo_cells": placebo_cells,
    }


def _run_all_cells(gdata: GridData, score_for: dict[str, dict[str, np.ndarray]],
                   active: np.ndarray, cond_masks: dict[str, np.ndarray],
                   costs: Sequence[float], month_codes: np.ndarray,
                   year_codes: np.ndarray, year_labels: Sequence[int],
                   n_months: int, n_years: int, sim_act: np.ndarray,
                   ) -> list[dict[str, Any]]:
    """All 8*4*2*5*7 = 2240 cells for a (family -> transform -> score) map."""
    cells: list[dict[str, Any]] = []
    for family in FAMILIES_GRID:
        scores = score_for[family]
        for transform in TRANSFORMS:
            score = scores[transform]
            for weight_type in WEIGHTS:
                W_raw = make_weights(score, family, transform, weight_type,
                                     gdata.eligible, active)
                W_s = smooth_tranches(W_raw, active, HOLD)
                for h in HS:
                    cells.extend(_run_axis(
                        gdata, W_s, family, transform, weight_type, h, active,
                        cond_masks, costs, month_codes, year_codes, year_labels,
                        n_months, n_years, sim_act))
    return cells


def _monthly_matrix(cells: Sequence[dict[str, Any]], primary: float,
                    n_months: int) -> np.ndarray:
    mat = np.zeros((len(cells), n_months), dtype="float64")
    for i, c in enumerate(cells):
        mat[i] = c["monthly"][primary]
    return mat


def _run_pbo(real_mat: np.ndarray, *,
             n_splits_cv: int = PBO_SAMPLES, n_trials: int = PBO_NULL,
             seed: int = PBO_SEED, max_cells: int = PBO_CELLS_MAX,
             ) -> dict[str, Any]:
    """Deterministic cell-subsampled PBO (report only)."""
    n_cells = real_mat.shape[0]
    if n_cells > max_cells:
        stride = n_cells / max_cells
        idx = np.unique((np.arange(max_cells) * stride + 0.5).astype(np.int64))
        sub = real_mat[idx]
        names = [str(int(i)) for i in idx]
    else:
        sub = real_mat
        names = [str(i) for i in range(n_cells)]
    sub = np.nan_to_num(sub, nan=0.0)
    try:
        # pboc_cscv expects S x T (strategies x folds): here cells x months.
        # (orientation bug: passing sub.T made T = #cells and names mismatched
        #  -> "names (512) must match n strategies (93)", PBO never computed;
        #  fixed 2026-12-08)
        return pboc_cscv(sub, n_splits_cv=n_splits_cv, n_trials=n_trials,
                         seed=seed, names=names)
    except ValueError as exc:  # pragmatic fallback (never silently pass)
        return {"error": str(exc), "reason": "not-computed"}


def gate_verdict(cells: Sequence[dict[str, Any]],
                 placebo_cells: Sequence[dict[str, Any]], *,
                 real_mat: np.ndarray | None = None,
                 pla_mat: np.ndarray | None = None,
                 n_trials: int = N_TRIALS, n_months: int,
                 primary: float | None = None,
                 ci_low: Sequence[float] | None = None,
                 ci_high: Sequence[float] | None = None,
                 run_pbo: bool = True,
                 ) -> dict[str, Any]:
    """Gate over the real vs placebo grids (train only).

    A real cell passes iff (primary cost) ``sharpe_mo >= SR_MIN``,
    ``sharpe_mo > sr_star`` (deflated LB > 0) and PSR >= PSR_MIN and >= 6 of
    the last min(YEARS_CONSIDER_MAX, n_years) calendar years are positive; the
    same filter must select no placebo cell.  ``best`` = passing real cell with
    the highest deflated LB (deterministic tie-break by cell order).
    """
    cells = list(cells)
    placebo_cells = list(placebo_cells)
    primary = float(primary) if primary is not None else float(DEFAULT_COSTS[0])

    sigma_sr = 1.0 / np.sqrt(max(n_months - 1, 1))
    sr_star = sigma_sr * zbar(n_trials)

    def _passes(c: dict[str, Any]) -> bool:
        stats = c["costs"][primary]
        sr = stats.get("sharpe_mo")
        if sr is None or sr < SR_MIN:
            return False
        defl = deflated_sharpe(float(sr), n_months, n_trials)
        if not defl["sr_star"] < float(sr):
            return False
        if not defl["psr_95_gate"]:
            return False
        yitems = sorted((int(y), float(v)) for y, v in c["years"].items())
        consider = yitems[-min(YEARS_CONSIDER_MAX, len(yitems)):]
        if len(consider) < YEARS_POS_MIN:
            return False
        return sum(1 for _, v in consider if v > 0.0) >= YEARS_POS_MIN

    real_pass = [i for i, c in enumerate(cells) if _passes(c)]
    pla_pass = [i for i, c in enumerate(placebo_cells) if _passes(c)]

    gate = {
        "n_trials": n_trials, "n_months": n_months,
        "sr_min": SR_MIN, "psr_min": PSR_MIN, "years_pos_min": YEARS_POS_MIN,
        "sr_star_common": float(sr_star),
        "n_pass_real": len(real_pass),
        "n_pass_placebo": len(pla_pass),
        "pass": bool(len(real_pass) >= 1 and len(pla_pass) == 0),
    }

    # best-under-deflation is reported over **all** real cells
    # (TRIALS.md:1294-1295: val = report-only of the single selected best),
    # independently of the gate: with 0 passing cells the val anchor is still
    # the grid's best cell (regression: best was -inf/None on a FAIL grid).
    best: dict[str, Any] | None = None
    best_lb = -np.inf
    for i, c in enumerate(cells):
        stats = c["costs"].get(primary)
        if not stats or stats.get("sharpe_mo") is None:
            continue                      # no finite Sharpe -> no deflation
        mean = float(stats["mean_mo_pct"]) / 100.0
        sd_pct = float(stats["sd_mo_pct"]) / 100.0
        if not (np.isfinite(sd_pct) and sd_pct > 0.0):
            continue
        defl_lb = mean - sr_star * sd_pct
        if defl_lb > best_lb:
            best_lb = defl_lb
            best = {
                "index": i, "family": c["family"], "transform": c["transform"],
                "h": c["h"], "weight": c["weight"], "condition": c["condition"],
                "costs": c["costs"], "years": c["years"],
                "sharpe_mo": float(stats["sharpe_mo"]),
                "deflated_lb_pct": round(100.0 * defl_lb, 6),
            }
            if ci_low is not None and i < len(ci_low):
                best["ci_low_pct"] = round(100.0 * ci_low[i], 6)
                best["ci_high_pct"] = round(100.0 * ci_high[i], 6)

    deflated: dict[str, Any] = {}
    if cells:
        sr_all = [float(c["costs"][primary].get("sharpe_mo") or 0.0)
                  for c in cells]
        deflated = {
            "n_trials": n_trials, "n_months": n_months,
            "sr_star_common": float(sr_star), "sigma_sharpe": float(sigma_sr),
            "max_sharpe": round(float(np.max(sr_all)), 6),
            "max_deflated_lb_pct": (round(100.0 * best_lb, 6)
                                    if best is not None else None),
            "n_ge_sr_star": int(sum(1 for s in sr_all if s > sr_star)),
        }
    pbo = (_run_pbo(real_mat) if (real_mat is not None and run_pbo) else {})

    return {"gate": gate, "deflated": deflated, "pbo": pbo, "best": best,
            "real_pass_indices": real_pass, "placebo_pass_indices": pla_pass}
