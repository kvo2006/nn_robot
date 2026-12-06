"""Eval harness -- single metric judge for the E1 pipeline (PLAN-20261202 slice 6).

Consumes a T0 ``predictions.parquet`` (schema ``PREDICTIONS_SCHEMA_V2``) and,
for a segment (default ``val``; ``test`` is report-only), applies the exact
judge pipeline (PLAN-20261203 W0.1 / ADR-0017 amend):

    1. sort by ``score_col`` (default ``p_raw``) within day (descending);
    2. cost filter ``c_R <= cost_r_max`` (margin-basis, ADR-0018) -- BEFORE
       counting takes;
    3. portfolio limits: ``<=1 position per cluster``, ``<=max_positions``
       concurrent, holding ``H`` trading days;
    4. selection protocol:
       - ``forced_k`` (back-compat, reproduces P9): take the top
         ``k = round(selectivity * N_segment)`` entered rows;
       - ``threshold`` (default, ADR-0017 amend): abstention allowed; take the
         top ``k_cap = floor(max_rate * n_days / 21)`` entered rows by the same
         within-day order; ``p_min`` = score of the ``k_cap``-th row; frequency
         is measured **per trading day**: ``rate = n_selected / (n_days/21)``
         (not ``k / N_rows`` -- the P9 protocol defect, ADR-0017 amend #1);
    5. metrics: ``precision@k`` (hit rate), ``wilson_lb_95``, ``ev_net`` (on
       ``c_R_cash`` when present, else ``c_R`` -- MED-1 A5 fix), ``auc_pr``;
       extras ``precision@k/2, precision@k/4`` as a curve;
    6. controls: ``always_long``, ``random@rate`` (20 fixed seeds), per-seed
       predictions (``p_seed_<i>`` columns, MED-3), and the E1 baseline is the
       model under evaluation itself.

Pure core functions are importable for tests (no IO).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any, Sequence
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score

from nn_robot.backtest.metrics import wilson_lower_bound
from nn_robot.data.ingest import make_run_id
from nn_robot.models.gbdt_v2 import PREDICTIONS_SCHEMA_V2

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SELECTIVITY = 0.025        # k = round(selectivity * N_segment) (forced_k)
DEFAULT_COST_R_MAX = 0.10          # c_R <= 0.10 (ADR-0015/ADR-0018)
DEFAULT_HOLDING = 7                # H trading days (frozen barriers 1.5/3.0/H7)
DEFAULT_MAX_POSITIONS = 3          # <=3 concurrent positions (risk limits)
DEFAULT_RANDOM_SEEDS = (           # 20 fixed seeds for random@rate control
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29,
    31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
)
TRADING_DAYS_PER_YEAR = 252
TRADING_DAYS_PER_MONTH = 21        # ~21 trading days / month for rate@day basis
CLUSTER_FALLBACK = "UNKNOWN"       # contract_id that maps to no family prefix
DEFAULT_SCORE_COL = "p_raw"        # ranking score; == E1 report PR-AUC basis
DEFAULT_PROTOCOL = "threshold"     # abstention allowed; rate capped at max_rate
DEFAULT_MAX_TRADES_PER_MONTH = 10.0  # ADR-0016/ADR-0017 <= 10 new trades/month

# --- P0 hardening (PLAN-20261205): per-row holding, degenerate-ensemble guard,
# day-block bootstrap CI ----------------------------------------------
HOLDING_TS_COL_DEFAULT = "t1_ts"   # CLI default; flat-fallback when absent
P_STD_MIN = 1e-4                   # fail-fast: median row-std of p_seed_<i>
BOOT_B = 2000                      # day-block bootstrap resamples (P0(c))
BOOT_SEED = 20261205               # fixed seed for byte-determinism (P0(c))


# ---------------------------------------------------------------------------
# Pure pipeline core
# ---------------------------------------------------------------------------


def validate_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Schema/type guard for a T0 ``predictions.parquet`` frame.

    Returns a sorted, typed copy (mutates nothing). Raises ``ValueError`` when
    the frame does not satisfy the judge contract.
    """
    missing = [c for c in PREDICTIONS_SCHEMA_V2 if c not in df.columns]
    if missing:
        raise ValueError(f"predictions missing columns: {missing}")
    out = df.copy()
    out["day"] = pd.to_datetime(out["day"], errors="coerce")
    for col in ("p_calibrated", "p_raw", "y", "r_multiple", "c_R"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if out["day"].isna().any():
        raise ValueError("predictions contain unparseable day timestamps")
    if not out["p_calibrated"].between(0.0, 1.0).all():
        raise ValueError("p_calibrated must lie in [0, 1]")
    if out["segment"].isna().any() or out["cluster"].isna().any():
        raise ValueError("predictions contain NaN segment/cluster")
    return out.sort_values(["day", "contract_id"]).reset_index(drop=True)


def rank_within_day(
    df: pd.DataFrame, score_col: str = "p_calibrated",
) -> pd.DataFrame:
    """Assign a ``rank_within_day`` (1 = best score) to each row.

    Rows are ordered by ``score`` descending within each ``day``; ties broken
    by ``contract_id`` for determinism. Pure.
    """
    out = df.copy()
    out["rank_within_day"] = (
        out.groupby("day")[score_col]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    return out


def cluster_from_contract(
    contract_ids: pd.Series,
    *,
    exact: dict[str, str] | None = None,
    prefix_map: dict[str, str] | None = None,
    fallback: str = CLUSTER_FALLBACK,
) -> pd.Series:
    """Map ``contract_id`` -> portfolio cluster (family).

    Resolution order: exact ``secid`` lookup first (handles families whose
    secid prefix differs from the family name, e.g. ``MA*`` secids whose family
    is ``MMI``), then the longest ``prefix_map`` key the code starts with
    (covers future/unlisted contracts), then ``fallback``.

    This fixes the degenerate-cluster artifact (VER-20261204-001 MED): a
    constant ``cluster`` column collapses the ``<=1 per cluster`` portfolio rule
    into a global 1-position cap regardless of ``max_positions``. Re-clustering
    by family gives the judge the real risk granularity. Pure.
    """
    exact = exact or {}
    prefix_map = prefix_map or {}
    prefixes = sorted(prefix_map, key=len, reverse=True)
    out: list[str] = []
    for code in contract_ids.astype(str):
        fam = exact.get(code)
        if fam is None:
            for pr in prefixes:
                if code.startswith(pr):
                    fam = prefix_map[pr]
                    break
        out.append(fam if fam is not None else str(fallback))
    return pd.Series(out, index=contract_ids.index, dtype=object)


def apply_limits(
    df: pd.DataFrame,
    *,
    cost_r_max: float = DEFAULT_COST_R_MAX,
    holding: int = DEFAULT_HOLDING,
    max_positions: int = DEFAULT_MAX_POSITIONS,
    score_col: str = "p_calibrated",
    holding_ts_col: str | None = None,
) -> pd.DataFrame:
    """Sequential trading simulation honoring portfolio limits.

    Sort candidates by ``(day, -score, contract_id)`` (plan slice 6 step 1/2
    already applied by the caller), then walk chronologically:

    * a row is skipped when ``c_R > cost_r_max`` (cost filter before counting);
    * a row is skipped when its ``cluster`` already holds a position opened
      within the last ``holding`` trading days;
    * a row is skipped when ``max_positions`` are already open the same day.

    Returns the cap of rows actually entered with their ``entry_index``
    (0-based day-sequence index) as ``day_seq``. Pure.

    **P0(a) per-row holding (PLAN-20261205):** when ``holding_ts_col`` names a
    column present in ``df`` with at least one valid timestamp, positions are
    released on the day of ``t1_ts`` (the label's real barrier/vertical exit)
    instead of ``entry + holding``. The release calendar is the deterministic
    dense-rank of the **union** of ``day`` and ``t1_date`` timestamps, so a
    window crossing the segment tail is measured on the same trading-day scale.
    Rows without a valid timestamp (or when the column is absent) fall back to
    the flat ``day_seq + holding`` rule -- this is byte-identical to the
    pre-P0 behavior (back-compat).
    """
    out = df.copy()
    use_t1 = False
    if holding_ts_col is not None and holding_ts_col in out.columns:
        base_days = pd.to_datetime(out["day"], errors="coerce").dt.normalize()
        t1 = pd.to_datetime(out[holding_ts_col], errors="coerce").dt.normalize()
        use_t1 = bool(t1.notna().any())
    if use_t1:
        day_seq, t1_rank = _union_day_rank(base_days, t1)
        out["day_seq"] = day_seq
        has_t1 = t1.notna() & base_days.notna()
        rel = pd.Series(np.nan, index=out.index)
        rel.loc[has_t1] = t1_rank.loc[has_t1].astype(float)
        rel = rel.fillna(out["day_seq"].astype(float) + holding)
        out["release_day_seq"] = rel.astype("Int64")
        out["holding_source"] = "t1_ts"
    else:
        # back-compat flat rule (byte-identical day_seq to pre-P0)
        out["day_seq"] = out["day"].rank(method="dense").astype(int) - 1
        out["release_day_seq"] = out["day_seq"] + holding
        out["holding_source"] = "flat"
    cand = out.sort_values(
        ["day", score_col, "contract_id"],
        ascending=[True, False, True],
    )
    # per-cluster: day_seq at which the cluster again becomes free
    cluster_release: dict[str, int] = {}
    open_positions: list[int] = []
    out["entered"] = False
    out["enter_rank"] = 0
    entered_by_idx: dict[Any, bool] = {}
    rank_by_idx: dict[Any, int] = {}
    idx_arr = cand["day_seq"].to_numpy(dtype=int)
    release_arr = cand["release_day_seq"].to_numpy(dtype=int)
    cluster_arr = cand["cluster"].to_numpy(dtype=str)
    row_ix = cand.index.to_numpy()
    cr_arr = cand["c_R"].to_numpy(dtype=float)
    walk_rank = 0
    for pos in range(len(cand)):
        day_seq = int(idx_arr[pos])
        # cost filter before counting (defense in depth; judge_metrics also
        # pre-filters, but apply_limits must not enter an un-tradeable row)
        if not np.isfinite(cr_arr[pos]) or cr_arr[pos] > cost_r_max:
            entered_by_idx[row_ix[pos]] = False
            continue
        # drop positions that released before this day
        open_positions = [r for r in open_positions if r > day_seq]
        cl = cluster_arr[pos]
        if cluster_release.get(cl, -1) > day_seq:
            entered_by_idx[row_ix[pos]] = False
            continue
        if len(open_positions) >= max_positions:
            entered_by_idx[row_ix[pos]] = False
            continue
        # enter: hold until release day_seq (per-row t1 or flat day_seq+holding)
        release = int(release_arr[pos])
        cluster_release[cl] = release
        open_positions.append(release)
        entered_by_idx[row_ix[pos]] = True
        walk_rank += 1
        rank_by_idx[row_ix[pos]] = walk_rank
    out["entered"] = np.asarray(
        [entered_by_idx.get(i, False) for i in out.index.to_numpy()],
        dtype=bool,
    )
    out["enter_rank"] = np.asarray(
        [rank_by_idx.get(i, 0) for i in out.index.to_numpy()],
        dtype=np.int64,
    )
    return out.reset_index(drop=True)


def _union_day_rank(
    base_days: pd.Series, t1: pd.Series
) -> tuple[pd.Series, pd.Series]:
    """Dense rank (0-based) over the union of ``day`` and ``t1`` dates, and the
    per-row ``t1``-release ranks.

    The rank map is keyed on **int64-ns** values, not ``datetime64``/``Timestamp``
    objects: numpy>=2 ``datetime64[ns].tolist()`` yields int nanoseconds, so dict
    keys built from raw datetimes would incompatibly match the ``Timestamp`` keys
    ``Series.map`` passes for a datetime64 column (all-NaN ``day_seq``). Normalising
    both sides to int64-ns keeps the lookup exact and deterministic. NaT rows are
    dropped before ranking; their ``day_seq`` stays NA (release falls back to
    ``day_seq + holding``). Pure.
    """
    def _ns(s: pd.Series) -> pd.Series:
        idx = pd.DatetimeIndex(pd.to_datetime(s, errors="coerce"))
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        return pd.Series(idx.normalize().asi8.astype(np.int64), index=s.index)

    b = _ns(base_days)
    t = _ns(t1)
    union = np.union1d(
        b.dropna().to_numpy(dtype=np.int64),
        t.dropna().to_numpy(dtype=np.int64),
    )
    rank = {int(d): i for i, d in enumerate(np.sort(union))}
    day_seq = b.map(rank).astype("Int64")
    t1_rank = t.map(rank)
    return day_seq, t1_rank


def _aupr(y: np.ndarray, score: np.ndarray) -> float:
    if len(y) == 0 or (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return float("nan")
    return float(average_precision_score(y, score))


def _selection(
    df: pd.DataFrame,
    *,
    k_cap: int,
    cost_r_max: float,
    holding: int,
    max_positions: int,
    score_col: str,
    holding_ts_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, int, pd.DataFrame]:
    """Run the ranking/cost/limits walk.

    Returns ``(cost_ok, selected, n_cost_ok, entered_ordered)`` where
    ``entered_ordered`` is the full feasible set sorted by
    ``(rank_within_day, day, contract_id)`` (used for the selectivity curve)
    and ``selected`` is its ``head(k_cap)``. Pure.
    """
    ranked = rank_within_day(df, score_col=score_col)
    cost_ok = ranked[ranked["c_R"].fillna(np.inf) <= cost_r_max].copy()
    n_cost_ok = int(len(cost_ok))
    limited = apply_limits(
        cost_ok, cost_r_max=cost_r_max, holding=holding,
        max_positions=max_positions, score_col=score_col,
        holding_ts_col=holding_ts_col,
    )
    entered = limited[limited["entered"]]
    n_entered_avail = int(len(entered))
    entered_ordered = entered.sort_values(
        ["rank_within_day", "day", "contract_id"])
    k_actual = min(k_cap, n_entered_avail)
    sel = entered_ordered.head(k_actual)
    return cost_ok, sel, n_cost_ok, entered_ordered


def _day_block_ci(
    sel: pd.DataFrame,
    *,
    y_col: str = "y",
    r_net_col: str | None = None,
    n_boot: int = BOOT_B,
    seed: int = BOOT_SEED,
) -> tuple[list[float] | None, list[float] | None]:
    """Day-block bootstrap 95% CI (P0(c), PLAN-20261205).

    Block = all selected rows of one ``day``; blocks are resampled iid with
    replacement (``n_boot`` draws, fixed ``seed`` for determinism). For each
    draw the precision (mean y) and, when ``r_net_col`` is given, EV (mean
    r_net) are recomputed over the resampled rows; CI = [p2.5, p97.5].

    Returns ``(precision_ci_95, ev_ci_95)``; ``(None, None)`` when there are
    fewer than 2 unique days (block bootstrap has no power). Pure.
    """
    if not len(sel) or sel["day"].nunique() < 2:
        return None, None
    y = pd.to_numeric(sel[y_col], errors="coerce").to_numpy(dtype=float)
    days = pd.to_datetime(sel["day"], errors="coerce").dt.normalize()
    r_net = None
    if r_net_col is not None and r_net_col in sel.columns:
        r_net = pd.to_numeric(sel[r_net_col], errors="coerce").to_numpy(dtype=float)
    unique_days = sorted(pd.unique(days.to_numpy()))
    day_to_rows: dict[Any, np.ndarray] = {}
    for i, d in enumerate(days.to_numpy()):
        day_to_rows.setdefault(d, []).append(i)
    row_idx_by_day = {d: np.asarray(v, dtype=int) for d, v in day_to_rows.items()}
    n_days = len(unique_days)
    rng = np.random.default_rng(int(seed))
    prec_arr: list[float] = []
    ev_arr: list[float] = []
    for _ in range(int(n_boot)):
        drawn = rng.choice(n_days, size=n_days, replace=True)
        idx = np.concatenate([row_idx_by_day[unique_days[k]] for k in drawn])
        yy = y[idx]
        prec_arr.append(float(np.nanmean(yy)) if np.isfinite(yy).any() else float("nan"))
        if r_net is not None:
            rr = r_net[idx]
            ev_arr.append(float(np.nanmean(rr)) if np.isfinite(rr).any() else float("nan"))
    prec_ci = [
        float(np.percentile(prec_arr, 2.5)),
        float(np.percentile(prec_arr, 97.5)),
    ] if prec_arr else None
    ev_ci = [
        float(np.percentile(ev_arr, 2.5)),
        float(np.percentile(ev_arr, 97.5)),
    ] if ev_arr else None
    return prec_ci, ev_ci


def _per_seed_columns(df: pd.DataFrame) -> list[str]:
    """Sorted list of ``p_seed_<int>`` columns in ``df`` (MED-3; [] if absent)."""
    import re
    return sorted(
        (c for c in df.columns if re.fullmatch(r"p_seed_\d+", c)),
        key=lambda c: int(c.split("_")[-1]),
    )


def judge_metrics(
    df: pd.DataFrame,
    *,
    selectivity: float = DEFAULT_SELECTIVITY,
    cost_r_max: float = DEFAULT_COST_R_MAX,
    holding: int = DEFAULT_HOLDING,
    max_positions: int = DEFAULT_MAX_POSITIONS,
    score_col: str = DEFAULT_SCORE_COL,
    protocol: str = DEFAULT_PROTOCOL,
    max_rate: float = DEFAULT_MAX_TRADES_PER_MONTH,
    holding_ts_col: str | None = None,
    p_std_min: float = P_STD_MIN,
    n_boot: int = BOOT_B,
    boot_seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Run the judge pipeline on a segment and return the metrics dict.

    ``df`` must already be :func:`validate_predictions`-shaped and filtered to
    the segment under evaluation; ``test`` is report-only (see CLI).

    ``protocol`` selects the selection rule (PLAN-20261203 W0.1):
    * ``forced_k`` -- reproduce the old E1 reports: take the top
      ``k = round(selectivity * N_segment)`` entered rows (no abstention cap by
      rate; k=96 -> 6.7 trades/month on val -- kept only for back-compat).
    * ``threshold`` (default) -- abstention allowed; cap the rate at
      ``max_rate`` trades/month: ``k_cap = floor(max_rate * n_days / 21)``,
      select the top ``k_cap`` entered rows by the same within-day order.

    Frequency is measured **per trading day** in both protocols:
    ``rate_per_month = n_selected / (n_days / 21)`` (not ``k / N_rows`` --
    ADR-0017 amend #1), where ``n_days`` = number of unique trading days.

    ``ev_net`` uses ``c_R_cash`` when the frame carries it (MED-1 A5 fix),
    otherwise falls back to ``c_R``; ``ev_basis`` records which was used.

    P0 hardening (PLAN-20261205):
    * ``holding_ts_col`` -- per-row holding from ``t1_ts`` (flat back-compat
      when absent/NaN), see :func:`apply_limits`;
    * ``p_std_min`` -- fail-fast ``ValueError`` when the per-seed ensemble is
      degenerate (median row-std of ``p_seed_<i>`` below the floor);
    * day-block bootstrap CI (``n_boot``/``boot_seed``) for ``precision`` and
      ``ev_net`` on the selected set.
    """
    n = len(df)
    y = pd.to_numeric(df["y"], errors="coerce").to_numpy(dtype=np.int64)
    n_days = int(df["day"].nunique())
    protocol = str(protocol)
    assert protocol in ("threshold", "forced_k"), protocol

    # P0(b) degenerate per-seed ensemble guard (VER-20261204-001 MED): a
    # p_std ~ 1e-5 means every seed yields the same ranking -> the "ensemble"
    # is one model and its variance is not evidence of robustness. Fail fast.
    seed_cols = _per_seed_columns(df)
    if len(seed_cols) >= 2:
        seed_mat = np.stack([
            pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
            for c in seed_cols
        ], axis=1)
        p_std_rows = seed_mat.std(axis=1)
        finite = p_std_rows[np.isfinite(p_std_rows)]
        p_std_med = float(np.median(finite)) if len(finite) else float("nan")
        if np.isfinite(p_std_med) and p_std_med < float(p_std_min):
            raise ValueError(
                f"degenerate per-seed ensemble: median row-std over "
                f"{seed_cols} = {p_std_med:.3g} < p_std_min={float(p_std_min)}. "
                "Fix the calibration/seed diversity before judging; do not "
                "report a degenerate ensemble as evidence (VER-20261204-001).")

    holding_source = "flat"
    if holding_ts_col is not None and holding_ts_col in df.columns:
        if pd.to_datetime(df[holding_ts_col], errors="coerce").notna().any():
            holding_source = "t1_ts"

    # Degenerate-cluster guard (VER-20261204-001 MED): a constant cluster
    # column collapses the <=1-per-cluster rule into a global 1-position cap.
    # We surface it (never silently re-cluster); the CLI re-clusters via
    # --cluster-map / --cluster-calendar at the caller's explicit request.
    cluster_nunique = int(df["cluster"].nunique())
    cluster_warning: str | None = None
    if cluster_nunique <= 1 and max_positions > 1:
        cluster_warning = (
            f"cluster column is constant (nunique={cluster_nunique}) -> the "
            f"<=1 per-cluster rule collapses into a global <=1-position cap, "
            f"so rate/precision do NOT reflect max_positions={max_positions}. "
            "Re-cluster via --cluster-map / --cluster-calendar before "
            "interpreting the rate or comparing to throughput.")

    if protocol == "threshold":
        k_cap = int(math.floor(max_rate * n_days / TRADING_DAYS_PER_MONTH))
        k_requested = k_cap
    else:
        k_cap = max(1, int(round(selectivity * n)))
        k_requested = k_cap

    # AUC-PR over the whole segment on the ranking score (cost filter only
    # removes un-tradeable rows; the ranking signal of the model is measured
    # on all rows of the segment). E1 report PR-AUC (0.1344) is on raw fold
    # probs (gbdt_v2.py:717), so the judge's default score matches it; we also
    # report the calibrated AUC-PR as a diagnostic.
    auc_pr = _aupr(y, df[score_col].to_numpy(dtype=float))
    auc_pr_calibrated = _aupr(
        y, df["p_calibrated"].to_numpy(dtype=float))

    cost_ok, sel, n_cost_ok, entered_ordered = _selection(
        df, k_cap=k_cap, cost_r_max=cost_r_max, holding=holding,
        max_positions=max_positions, score_col=score_col,
        holding_ts_col=holding_ts_col,
    )
    k_actual = int(len(sel))

    n_hits = int((sel["y"] == 1).sum()) if len(sel) else 0
    precision = (n_hits / k_actual) if k_actual else float("nan")
    wilson = wilson_lower_bound(n_hits, k_actual) if k_actual else None
    rate_per_month = (
        float(k_actual / (n_days / TRADING_DAYS_PER_MONTH))
        if n_days else float("nan")
    )
    # p_min = the score of the k_cap-th (threshold) / k-th (forced_k) selected row
    p_min = None
    if k_actual and k_actual <= len(entered_ordered):
        p_min = float(entered_ordered[score_col].iloc[k_actual - 1])

    # EV_net on c_R_cash when available (MED-1 A5), else fallback c_R
    ev_col = "c_R_cash" if "c_R_cash" in df.columns else "c_R"
    if len(sel):
        ev_costs = pd.to_numeric(sel[ev_col], errors="coerce").fillna(
            sel["c_R"]).to_numpy(dtype=float)
        r_net = sel["r_multiple"].to_numpy(dtype=float) - ev_costs
        ev_net = float(np.mean(r_net))
    else:
        r_net = np.asarray([], dtype=float)
        ev_net = float("nan")

    # P0(c) day-block bootstrap CI on the selected set (day = block)
    if len(sel):
        sel_tmp = sel.copy()
        sel_tmp["r_net"] = r_net
        precision_ci_95, ev_ci_95 = _day_block_ci(
            sel_tmp, y_col="y", r_net_col="r_net",
            n_boot=n_boot, seed=boot_seed)
    else:
        precision_ci_95, ev_ci_95 = None, None
    bootstrap = {
        "n_boot": int(n_boot), "seed": int(boot_seed), "block": "day",
        "n_days_in_selected": int(sel["day"].nunique()) if len(sel) else 0,
        "ev_basis": ev_col,
    }

    # selectivity curve: precision at 10/мес (k), 20/мес, 40/мес -- same
    # within-day-rank ordering as the k-selection (full entered set)
    curve: dict[str, float] = {}
    for mult, label in ((1, "10/mo (k)"), (2, "20/mo"), (4, "40/mo")):
        if protocol == "forced_k":
            kk = min(max(1, int(round(selectivity * n * mult))),
                     len(entered_ordered))
        else:
            kk = min(max(1, int(round(k_cap * mult))), len(entered_ordered))
        sub = entered_ordered.head(kk)
        curve[label] = (
            float((sub["y"] == 1).mean()) if len(sub) else float("nan")
        )

    # always_long: enter all cost-ok rows -> base rate
    always_long_pos = int((cost_ok["y"] == 1).sum())
    always_long = {
        "n": n_cost_ok,
        "precision": (always_long_pos / n_cost_ok) if n_cost_ok else float("nan"),
        "n_hits": always_long_pos,
    }

    # random@rate: 20 fixed seeds, sample k_actual rows from the cost-ok set
    random_series: list[dict[str, float | int]] = []
    n_pick = min(k_actual, n_cost_ok)
    y_cost_ok = cost_ok["y"].to_numpy(dtype=np.int64)
    if n_pick and n_cost_ok:
        for s in DEFAULT_RANDOM_SEEDS:
            rng = np.random.default_rng(int(s))
            pick = rng.choice(n_cost_ok, size=n_pick, replace=False)
            random_series.append({
                "seed": int(s),
                "precision": float((y_cost_ok[pick] == 1).mean()),
                "n_hits": int((y_cost_ok[pick] == 1).sum()),
            })
    rand_prec = [r["precision"] for r in random_series]
    random_control = {
        "n_pick": n_pick,
        "seeds": random_series,
        "mean": float(np.mean(rand_prec)) if rand_prec else float("nan"),
        "std": float(np.std(rand_prec)) if rand_prec else float("nan"),
    }

    # per-seed predictions (MED-3): precision@k / auc_pr for each p_seed_<i>
    per_seed: list[dict[str, Any]] = []
    for seed_col in _per_seed_columns(df):
        seed_num = int(seed_col.split("_")[-1])
        _, sel_s, _, _ = _selection(
            df, k_cap=k_cap, cost_r_max=cost_r_max, holding=holding,
            max_positions=max_positions, score_col=seed_col,
            holding_ts_col=holding_ts_col,
        )
        per_hits = int((sel_s["y"] == 1).sum()) if len(sel_s) else 0
        per_seed.append({
            "seed": seed_num,
            "n_selected": int(len(sel_s)),
            "precision": (per_hits / len(sel_s)) if len(sel_s) else float("nan"),
            "n_hits": per_hits,
            "auc_pr": _aupr(y, df[seed_col].to_numpy(dtype=float)),
        })

    return {
        "n": n,
        "n_days": n_days,
        "protocol": protocol,
        "max_rate": max_rate,
        "n_selected_requested": k_requested,
        "n_selected": k_actual,
        "rate_per_month": rate_per_month,
        "p_min": p_min,
        "n_cost_ok": n_cost_ok,
        "n_hits": n_hits,
        "precision": precision,
        "wilson_lb_95": wilson,
        "precision_ci_95": precision_ci_95,
        "ev_ci_95": ev_ci_95,
        "bootstrap": bootstrap,
        "holding_source": holding_source,
        "ev_net": ev_net,
        "ev_basis": ev_col,
        "auc_pr": auc_pr,
        "auc_pr_calibrated": auc_pr_calibrated,
        "curve": curve,
        "always_long": always_long,
        "random": random_control,
        "per_seed": per_seed,
        "selected": sel,
        "c_r_min": float(df["c_R"].min()) if len(df) else float("nan"),
        "c_r_max_kept": float(cost_ok["c_R"].max()) if len(cost_ok) else float("nan"),
        "cluster_nunique": cluster_nunique,
        "cluster_warning": cluster_warning,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cluster_map(
    path: Path,
) -> tuple[dict[str, str], dict[str, str]]:
    """Build ``(exact secid->asset, prefix->asset)`` maps from a front calendar.

    Reads a front_v2 ``front_calendar.parquet`` (``secid``/``asset`` columns).
    The exact map handles families whose secid prefix differs from the family
    name (``MA*`` secids -> asset ``MMI``); the prefix map is the leading
    alphabetic part of each secid and covers future/unlisted contracts.
    """
    import re as _re
    cal = pd.read_parquet(path)
    missing = [c for c in ("secid", "asset") if c not in cal.columns]
    if missing:
        raise ValueError(f"cluster-calendar {path} missing columns: {missing}")
    cal = cal.dropna(subset=["secid", "asset"])
    exact = {str(s): str(a) for s, a in zip(cal["secid"], cal["asset"])}
    prefix_map: dict[str, str] = {}
    for secid, asset in exact.items():
        m = _re.match(r"^[A-Za-z]+", str(secid))
        if m:
            prefix_map.setdefault(m.group(0), str(asset))
    return exact, prefix_map


def _git_sha() -> str:
    """Short HEAD sha of the worktree, or ``n/a`` when git is unavailable."""
    try:
        import subprocess
        out = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT), capture_output=True, text=True,
            check=True, timeout=10,
        )
        return out.stdout.strip() or "n/a"
    except Exception:
        return "n/a"


def _ufd(d: dict[str, Any]) -> dict[str, Any]:
    """JSON-safe recursive converter for numpy scalars / NaN handling."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[k] = _ufd(v)
        elif isinstance(v, list):
            out[k] = [
                _ufd(i) if isinstance(i, dict) else (
                    i if not isinstance(i, float) or not math.isnan(i)
                    else None)
                for i in v
            ]
        elif isinstance(v, (np.integer, int)):
            out[k] = int(v)
        elif isinstance(v, (np.floating, float)):
            out[k] = None if math.isnan(float(v)) else float(v)
        elif isinstance(v, (np.bool_, bool)):
            out[k] = bool(v)
        else:
            out[k] = v
    return out


def _write_md(path: Path, run_id: str, seg: str, m: dict[str, Any],
              pred_sha: str, git_sha: str, pred_path: Path) -> None:
    r = m["random"]
    lines = [
        f"# eval — {run_id} (segment {seg})",
        "",
        f"- pred: `{pred_path}` sha256 `{pred_sha[:16]}…`",
        f"- git_sha: `{git_sha}`; judge: rank-within-day -> c_R<={m.get('cost_r_max')} "
        f"-> limits (<=1 cluster / <=3 pos / H={m.get('holding')}) -> "
        f"protocol={m.get('protocol')}",
        f"- holding_source: `{m.get('holding_source', 'flat')}` "
        f"(P0(a): per-row release from t1_ts when present, else flat H)",
    ]
    if m.get("protocol") == "forced_k":
        lines.append(f"- forced_k: k=round({m.get('selectivity')}·N) (back-compat "
                     "reproduction of P9 reports; abstention is NOT allowed)")
    else:
        lines.append(f"- threshold (default): abstention allowed; k_cap=floor("
                     f"{m.get('max_rate')}·n_days/21); p_min = score of the "
                     "k_cap-th selected row; frequency measured per trading day "
                     "(ADR-0017 amend #1)")
    if seg == "test":
        lines.append("- **report-only power-check**: test is read once, never used "
                     "for selection or tuning (RULES §3, PLAN §6 E5).")
    lines += [
        "",
        f"- cluster granularity: `{m.get('cluster_source', 'as_provided')}` "
        f"({m.get('n_clusters_used', '?')} clusters used)",
    ]
    if m.get("cluster_warning"):
        lines.append(f"- **cluster warning**: {m['cluster_warning']}")
    lines += [
        "",
        "| metric | value |",
        "|---|---|",
        f"| n | {m['n']} |",
        f"| n_days | {m.get('n_days')} |",
        f"| k (requested / entered) | {m['n_selected_requested']} / {m['n_selected']} |",
        f"| n_cost_ok | {m['n_cost_ok']} |",
        f"| rate (trades / month) | {m['rate_per_month']:.6f} |",
        f"| precision@k (=hit rate) | {m['precision']:.6f} |",
        f"| wilson_lb_95 | {m['wilson_lb_95'] if m['wilson_lb_95'] is not None else 'n/a'} |",
        f"| precision_ci_95 (day-block) | "
        f"{'(%.6f, %.6f)' % tuple(m['precision_ci_95']) if m.get('precision_ci_95') else 'n/a'} |",
        f"| ev_ci_95 (day-block) | "
        f"{'(%.6f, %.6f)' % tuple(m['ev_ci_95']) if m.get('ev_ci_95') else 'n/a'} |",
        f"| ev_net ({m.get('ev_basis', 'c_R')}) | {m['ev_net']:.6f} |",
        f"| auc_pr ({m.get('score_col', 'p_raw')}) | {m['auc_pr']:.6f} |",
        f"| auc_pr (p_calibrated, diag) | {m['auc_pr_calibrated']:.6f} |",
        "",
        "| curve | precision |",
        "|---|---|",
    ]
    for kk, vv in m["curve"].items():
        lines.append(f"| {kk} | {vv:.6f} |")
    lines += [
        "",
        "## Controls",
        "",
        "| control | value |",
        "|---|---|",
        f"| always_long precision | {m['always_long']['precision']:.6f} "
        f"({m['always_long']['n_hits']}/{m['always_long']['n']}) |",
        f"| random@k mean ± std | {r['mean']:.6f} ± {r['std']:.6f} "
        f"(n_pick={r['n_pick']}, seeds={len(r['seeds'])}) |",
    ]
    for row in r["seeds"]:
        lines.append(f"| random seed {row['seed']} | {row['precision']:.6f} "
                     f"({row['n_hits']}) |")
    if m.get("per_seed"):
        lines += ["", "## Per-seed (MED-3)", "",
                  "| seed | n_selected | precision | n_hits | auc_pr |",
                  "|---|---|---|---|---|"]
        for row in m["per_seed"]:
            p = row["precision"]
            a = row["auc_pr"]
            lines.append(f"| {row['seed']} | {row['n_selected']} | "
                         f"{p if p == p else 'n/a'} | {row['n_hits']} | "
                         f"{a if a == a else 'n/a'} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", required=True, type=Path,
                        help="T0 predictions.parquet (PREDICTIONS_SCHEMA_V2)")
    parser.add_argument("--labels", default=None, type=Path,
                        help="optional labels dir (cross-check only, not required)")
    parser.add_argument("--segment", default="val", choices=["train", "val", "test"],
                        help="segment to evaluate (test = report-only, no selection)")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--out", default=None, type=Path,
                        help="output dir for reports (default REPORTS_ROOT, direct files)")
    parser.add_argument("--selectivity", default=DEFAULT_SELECTIVITY, type=float)
    parser.add_argument("--cost-r-max", default=DEFAULT_COST_R_MAX, type=float)
    parser.add_argument("--holding", default=DEFAULT_HOLDING, type=int)
    parser.add_argument(
        "--holding-ts-col", default=HOLDING_TS_COL_DEFAULT,
        help="column with per-row t1_ts for holding/release timing (P0(a)); "
             "'' (empty) disables per-row holding -> flat holding (back-compat)")
    parser.add_argument("--max-positions", default=DEFAULT_MAX_POSITIONS, type=int)
    parser.add_argument("--score", default=DEFAULT_SCORE_COL,
                        choices=["p_raw", "p_calibrated"],
                        help="ranking score (default p_raw -- matches E1 PR-AUC)")
    parser.add_argument("--protocol", default=DEFAULT_PROTOCOL,
                        choices=["threshold", "forced_k"],
                        help="selection protocol (default threshold -- ADR-0017 "
                             "amend; forced_k reproduces P9 reports)")
    parser.add_argument("--max-trades-per-month", default=DEFAULT_MAX_TRADES_PER_MONTH,
                        type=float,
                        help="upper rate cap (trades/month) for threshold protocol")
    parser.add_argument("--yaml", default=None, type=Path,
                        help="optional config file (overrides defaults)")
    parser.add_argument(
        "--cluster-map", default=None, type=Path,
        help="YAML mapping prefix->cluster to re-cluster predictions by family "
             "(fixes the constant-cluster global-cap artifact; longest-prefix)")
    parser.add_argument(
        "--cluster-calendar", default=None, type=Path,
        help="front_v2 front_calendar.parquet (secid/asset) to derive the "
             "family cluster map from (exact secid + longest-prefix)")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.yaml is not None:
        raw = yaml.safe_load(args.yaml.read_text(encoding="utf-8"))
        sec = raw.get("eval_harness", raw) if isinstance(raw, dict) else {}
        selectivity = float(sec.get("selectivity", args.selectivity))
        cost_r_max = float(sec.get("cost_r_max", args.cost_r_max))
        holding = int(sec.get("holding", args.holding))
        max_positions = int(sec.get("max_positions", args.max_positions))
        score_col = str(sec.get("score", args.score))
        protocol = str(sec.get("protocol", args.protocol))
        max_rate = float(sec.get("max_rate", args.max_trades_per_month))
        holding_ts = str(sec.get("holding_ts_col", args.holding_ts_col))
    else:
        selectivity, cost_r_max, holding, max_positions = (
            args.selectivity, args.cost_r_max, args.holding, args.max_positions)
        score_col = args.score
        protocol = args.protocol
        max_rate = args.max_trades_per_month
        holding_ts = args.holding_ts_col

    holding_ts = holding_ts or None  # "" (empty) disables per-row holding

    if protocol not in ("threshold", "forced_k"):
        parser.error(f"invalid protocol: {protocol!r}")

    if not args.pred.is_file():
        parser.error(f"predictions file not found: {args.pred}")

    df = pd.read_parquet(args.pred)
    df = validate_predictions(df)
    seg = df[df["segment"] == args.segment]
    if not len(seg):
        parser.error(f"no rows for segment {args.segment!r} in {args.pred}")

    # Re-cluster by family when requested (VER-20261204-001 MED fix): a constant
    # cluster column collapses the per-cluster rule into a global 1-position cap.
    cluster_source = "as_provided"
    if args.cluster_map is not None or args.cluster_calendar is not None:
        if args.cluster_map is not None:
            raw_map = yaml.safe_load(args.cluster_map.read_text(encoding="utf-8"))
            if not isinstance(raw_map, dict):
                parser.error("--cluster-map must be a YAML mapping prefix->cluster")
            exact: dict[str, str] = {}
            prefix_map = {str(k): str(v) for k, v in raw_map.items()}
            cluster_source = f"yaml:{args.cluster_map.name}"
        else:
            exact, prefix_map = load_cluster_map(args.cluster_calendar)
            cluster_source = f"calendar:{args.cluster_calendar.name}"
        seg = seg.copy()
        seg["cluster"] = cluster_from_contract(
            seg["contract_id"], exact=exact, prefix_map=prefix_map,
            fallback=CLUSTER_FALLBACK)
        n_unk = int((seg["cluster"] == CLUSTER_FALLBACK).sum())
        if n_unk:
            logging.getLogger("eval_harness").warning(
                "%d/%d rows could not be mapped to a family (cluster=%r)",
                n_unk, len(seg), CLUSTER_FALLBACK)

    m = judge_metrics(
        seg, selectivity=selectivity, cost_r_max=cost_r_max,
        holding=holding, max_positions=max_positions, score_col=score_col,
        protocol=protocol, max_rate=max_rate, holding_ts_col=holding_ts,
    )
    selected = m.pop("selected")
    m["segment"] = args.segment
    m["selectivity"] = selectivity
    m["cost_r_max"] = cost_r_max
    m["holding"] = holding
    m["max_positions"] = max_positions
    m["score_col"] = score_col
    m["protocol"] = protocol
    m["max_rate"] = max_rate
    m["cluster_source"] = cluster_source
    m["n_clusters_used"] = int(seg["cluster"].nunique())
    m["pred_sha256"] = _file_sha256(args.pred)
    m["config_hash"] = hashlib.sha256(
        json.dumps({"selectivity": selectivity, "cost_r_max": cost_r_max,
                    "holding": holding, "max_positions": max_positions,
                    "score_col": score_col, "protocol": protocol,
                    "max_rate": max_rate, "holding_ts_col": holding_ts},
                   sort_keys=True).encode()
    ).hexdigest()[:16]
    m["n_rows_by_segment"] = {
        s: int((df["segment"] == s).sum()) for s in ("train", "val", "test")}

    run_id = args.run_id or make_run_id()
    out_dir = args.out or (ROOT / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"eval-{run_id}-{args.segment}.json"
    md_path = out_dir / f"eval-{run_id}-{args.segment}.md"
    sel_path = out_dir / f"eval-{run_id}-{args.segment}-selected.parquet"

    # git sha before writing so BOTH json and md carry it
    m["git_sha"] = _git_sha()

    # selected trades (protocol trades), deterministic (rank, day, contract)
    if len(selected):
        sel_out = pd.DataFrame({
            "day": selected["day"],
            "contract_id": selected["contract_id"],
            "score": pd.to_numeric(selected[score_col], errors="coerce"),
            "rank_within_day": selected["rank_within_day"],
            "entered": selected["entered"],
            "y": selected["y"],
            "r_multiple": selected["r_multiple"],
            "c_R": selected["c_R"],
        })
        if "c_R_cash" in selected.columns:
            sel_out["c_R_cash"] = selected["c_R_cash"]
        ev_costs = pd.to_numeric(selected.get("c_R_cash", selected["c_R"]),
                                 errors="coerce").fillna(selected["c_R"])
        sel_out["ev_row"] = (selected["r_multiple"].to_numpy(dtype=float)
                             - ev_costs.to_numpy(dtype=float))
    else:
        sel_out = pd.DataFrame(
            columns=["day", "contract_id", "score", "rank_within_day",
                     "entered", "y", "r_multiple", "c_R", "ev_row"])
    sel_out.to_parquet(sel_path, index=False)
    m["selected_parquet_sha256"] = _file_sha256(sel_path)

    json_path.write_text(
        json.dumps(_ufd(m), ensure_ascii=False, indent=2, sort_keys=True)
        + "\n", encoding="utf-8")
    _write_md(md_path, run_id, args.segment, m, m["pred_sha256"], m["git_sha"],
              args.pred)

    logging.getLogger("eval_harness").info(
        "%s: segment=%s n=%d k=%d precision=%.4f wilson=%s ev_net=%.4f "
        "auc_pr=%.4f random=%.4f±%.4f -> %s",
        run_id, args.segment, m["n"], m["n_selected"], m["precision"],
        (f"{m['wilson_lb_95']:.4f}" if m["wilson_lb_95"] is not None else "n/a"),
        m["ev_net"], m["auc_pr"], m["random"]["mean"], m["random"]["std"],
        md_path,
    )
    print(json.dumps(_ufd(m), ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
