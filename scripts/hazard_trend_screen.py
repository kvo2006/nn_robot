r"""W4-GATE screen "hazard-trend" (PLAN-20261206b, TRIALS T-20261206-13, amended 7a77138).

QUESTION (screen, NOT a full W4-hazard model): can a cheap hazard-trend score select
"movement" (T = either side wins on the frozen control 1.0/1.65/H30 label) better than
the saw-channel of W0.5?  A positive answer would only *refine the ceiling* — with the
side a coin (U'=0.50, W2-race FAIL) the composite has no path to the goal, so even a
PASS does NOT fund the full W4 (W4 research only by explicit owner decision).

Target quantity (WRITTEN IN TRIALS before measurement):
    T'@13% = P(either | selected at 13% of the val adm_30 pairs)
with the SAME protocol as W0.5 (`scripts/kill_chop_channel.py`):
    score     = rowwise mean of train-percentile-ranks (LOW = better)
    threshold = 13% quantile of the TRAIN score (PIT), applied to val
    T'@13%    = mean(either) over selected val rows
    day-block bootstrap B=2000 seed 20261206 -> 2.5% LB of levels.

SCORE (PRE-REGISTERED, max 3 existing PIT features, all low = better):
  PRIMARY "hazard-trend":
    1. ret_vol_corr_21            LOW  (trend purity / no saw - saw-canal core)
    2. x_vol_percentile_252       LOW  (calm vol regime - saw-canal core)
    3. htz = -|ret_21|/(atr_pct*sqrt(21))  LOW = strong |21d trend| in ATR units
       (sign-agnostic direction persistence -> higher P(either))
  CONTROL saw (reproducible anchor, fail-fast): mean(rank ret_vol_corr_21,
     rank x_vol_percentile_252) -> MUST reproduce T'@13% = 0.8421 (n190, LB ~0.7853).
  REPORT-ONLY (diagnosis of the signal source, NOT the gate; same single-feature
     protocol): ALT-1 `e_tp_over_exp_park` LOW (hazard-distance, E block);
     ALT-2 `time_to_first_1pct_move_ma21` LOW (M/grid intraday speed).

GATE (T-20261206-13, amended): verdict PASS <=> PRIMARY T'@13% >= 0.87 (>=1.18x to
0.7398) AND day-block LB >= 0.80 AND WFCV >= 4/5 (per-fold T'@13% >= 0.84, fixed
pre-run) AND within-day perm-null p <= 0.05; otherwise FAIL -> stop: ceiling-
decomposition + owner fork (W4 not funded).  The ECONOMIC ceiling (EV/N_min/%/q at
each outcome, coin side U'=0.50) is reported SEPARATELY from the gate verdict:
    L = T'/0.7398;  F = fairness(0.3699, 1.569) = 0.950273;  EV = L*F - 1;
    p = T'*0.50;  N_min = 7.5/EV;  %/q = 0.4%*3*N*EV.

INTEGRITY (amended): BAN-ASSERTED as score inputs — race_times outcome columns
(t_up/t_down/dt/up_first/resolved/censored/observed/t_exit) and the F4 `hazard`
(label time-to-barrier target): using them would leak the outcome (lookahead).
assert day <= 2025-09-26 (test NEVER loaded; pair construction drops it first).

Determinism: two runs -> byte-identical JSON (run_id outside payload); a FAIL is
still committed and logged in the ledgeder (RULES / ADR-0024).

Repro:   .\scripts\run.ps1 scripts\hazard_trend_screen.py --run-id HTS-<id>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nn_robot.backtest.lift_ladder import F_WORKING, add_ledger_row  # noqa: E402
from nn_robot.backtest.target_stats import fairness  # noqa: E402
from scripts.decomp_diag import _cell_mask, pair_frame  # noqa: E402

POOL_DEFAULT = ROOT / "data/processed/touch_grid/v1/RUN-20261205-touchgrid1/pool.parquet"
F4_DEFAULT = ROOT / "data/processed/features_v4/F4/v1/f4.parquet"
MGRID_DEFAULT = ROOT / "data/processed/features_v4/M/grid/mgrid.parquet"
LEDGER_DEFAULT = ROOT / "reports/lift-ledger.json"

H = 30                      # frozen control point (ADR-0020)
K_SL = 1.0
K_TP = 1.65
VAL_END = "2025-09-26"      # test boundary: day > VAL_END is test, NEVER read
N_BOOT = 2000
SEED = 20261206
FRAC_MAIN = 0.13
N_NULL = 999
THR_FOLD = 0.84             # WFCV per-fold T'@13% level (fixed pre-run, amendment)
WFCV_FOLDS = 5
PURGE_DAYS = 30
EMBARGO_DAYS = 5
F_F_CEIL = fairness(0.3699, 1.569)      # 0.950273... (F = base*(1+b_net))
EITHER_POOLED = 0.7398                  # decomp anchor (pooled either, train+val)
POOLED_BASE = 0.3699                    # decomp anchor (pooled label base)

# race_times outcome columns + F4 label-target column: BANNED from the score (lookahead)
RACE_OUTCOME_COLS = ("t_up", "t_down", "dt", "up_first", "resolved",
                     "censored", "observed", "t_exit")
# exact-name ban for label-target / outcome columns; substring ban only for
# distinctive RACE prefixes (not general "_tp_" which is a legit PIT name).
BANNED_EXACT = RACE_OUTCOME_COLS + ("hazard", "t1_ts", "t1_ts_long", "t1_ts_short",
                                    "y", "y_long", "y_short", "r_long", "r_short",
                                    "r_multiple", "barrier")
BANNED_SUBSTR = ("t_up", "t_down", "up_first", "resolved", "censored",
                 "observed", "t_exit")

PRIMARY_FEATURES = ("ret_vol_corr_21", "x_vol_percentile_252", "htz")
CONTROL_FEATURES = ("ret_vol_corr_21", "x_vol_percentile_252")
ALT1_FEATURES = ("e_tp_over_exp_park",)
ALT2_FEATURES = ("time_to_first_1pct_move_ma21",)

# anchors (T-20261206-13 pre-registration / amendment; fail-fast)
ANCHOR = {
    "n_train_adm": 8769, "n_val_adm": 2114,
    "T_train": 0.7406, "T_val": 0.7365,
    "saw_T_013": 0.8421, "saw_n_013": 190,
}


def percentile_rank(ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Deterministic empirical rank of x within finite `ref` (in [0,1]); NaN -> NaN."""
    ref = np.asarray(ref, dtype=float)
    x = np.asarray(x, dtype=float)
    ref_ok = ref[np.isfinite(ref)]
    s = np.sort(ref_ok)
    denom = max(len(s), 1)
    rank = np.searchsorted(s, x, side="left").astype(float) / denom
    return np.where(np.isfinite(x), rank, np.nan)


def htz_component(ret_21: np.ndarray, atr_pct: np.ndarray) -> np.ndarray:
    """htz = -|ret_21|/(atr_pct*sqrt(21)); NaN unless both finite and atr>0."""
    r = np.asarray(ret_21, dtype=float)
    a = np.asarray(atr_pct, dtype=float)
    out = np.full(len(r), np.nan, dtype=float)
    ok = np.isfinite(r) & np.isfinite(a) & (a > 0)
    out[ok] = -np.abs(r[ok]) / (a[ok] * np.sqrt(21.0))
    return out


def score_components(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Low=better component arrays for the score (PIT features only; ban-checked)."""
    out: dict[str, np.ndarray] = {}
    out["ret_vol_corr_21"] = pd.to_numeric(df["ret_vol_corr_21"],
                                           errors="coerce").to_numpy(dtype=float)
    out["x_vol_percentile_252"] = pd.to_numeric(df["x_vol_percentile_252"],
                                                errors="coerce").to_numpy(dtype=float)
    out["htz"] = htz_component(
        pd.to_numeric(df["ret_21"], errors="coerce").to_numpy(dtype=float),
        pd.to_numeric(df["atr_pct"], errors="coerce").to_numpy(dtype=float))
    out["e_tp_over_exp_park"] = pd.to_numeric(df["e_tp_over_exp_park"],
                                              errors="coerce").to_numpy(dtype=float)
    out["time_to_first_1pct_move_ma21"] = pd.to_numeric(
        df["time_to_first_1pct_move_ma21"], errors="coerce").to_numpy(dtype=float)
    return out


def row_score(components: dict[str, np.ndarray], names: Sequence[str]) -> np.ndarray:
    """Mean of per-feature percentile-ranks (row NaN if ANY input is non-finite)."""
    arr = np.column_stack([components[c] for c in names])
    fin = np.all(np.isfinite(arr), axis=1)
    out = np.full(arr.shape[0], np.nan)
    out[fin] = arr[fin].mean(axis=1)
    return out


def model_scores(tr_comp: dict[str, np.ndarray], va_comp: dict[str, np.ndarray],
                 names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """(train_score, val_score) via train-referenced percentile-ranks, rowwise mean."""
    tr = np.column_stack([percentile_rank(tr_comp[c], tr_comp[c]) for c in names])
    va = np.column_stack([percentile_rank(tr_comp[c], va_comp[c]) for c in names])
    tr_fin = np.all(np.isfinite(tr), axis=1)
    va_fin = np.all(np.isfinite(va), axis=1)
    ts = np.full(len(tr), np.nan)
    vs = np.full(len(va), np.nan)
    ts[tr_fin] = tr[tr_fin].mean(axis=1)
    vs[va_fin] = va[va_fin].mean(axis=1)
    return ts, vs


def select_low(score_tr: np.ndarray, score_va: np.ndarray, frac: float) -> tuple[float, np.ndarray]:
    """Threshold from TRAIN q-frac (low = better); float threshold; mask on val."""
    thr = float(np.nanquantile(score_tr, frac))
    sel = np.isfinite(score_va) & (score_va <= thr)
    return thr, sel


def day_block_levels(t_sel: np.ndarray, days_sel: np.ndarray, n_boot: int = N_BOOT,
                     seed: int = SEED) -> tuple[np.ndarray, float, np.ndarray]:
    """Day-block bootstrap of SELECTED-subset mean T' (levels).

    Returns (levels, lb, diff_quantiles): lb = 2.5% quantile of levels;
    diff_quantiles = 2.5/97.5% quantiles of (level - base_level) of all VAL-day
    selected rows (report-only)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(days_sel)
    idx = {u: np.flatnonzero(days_sel == u) for u in uniq}
    base = float(t_sel.mean())
    reps = np.empty(n_boot)
    for k in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        vals = np.concatenate([t_sel[idx[u]] for u in pick])
        reps[k] = vals.mean()
    lb = float(np.quantile(reps, 0.025))
    return reps, lb, np.quantile(reps - base, [0.025, 0.975])


def within_day_null(either_full: np.ndarray, days_full: np.ndarray, sel: np.ndarray,
                    observed: float, n_null: int = N_NULL, seed: int = SEED,
                    ) -> tuple[np.ndarray, float]:
    """Within-day permutation null of T'@13% on the FIXED selected val rows.

    Exact permutation: for each val day the `either` truth is shuffled uniformly
    among ALL adm rows of that day (breaks feature->T association, preserves day
    composition and the full-day either-rate); null T' = mean(either) over the
    SELECTED rows (selection depends only on the score, which is fixed)."""
    rng = np.random.default_rng(seed)
    e = np.asarray(either_full, dtype=float)
    uniq = np.unique(days_full)
    sel = np.asarray(sel, dtype=bool)
    nulls = np.empty(n_null)
    for j in range(n_null):
        e_j = e.copy()
        for u in uniq:
            idx = np.flatnonzero(days_full == u)
            e_j[idx] = e[idx][rng.permutation(len(idx))]
        nulls[j] = float(e_j[sel].mean())
    p = float((int(np.sum(nulls >= observed)) + 1) / (n_null + 1))
    return nulls, p


def wfcv_folds(days: np.ndarray, n_folds: int = WFCV_FOLDS,
               purge: int = PURGE_DAYS, embargo: int = EMBARGO_DAYS,
               ) -> list[dict[str, Any]]:
    """Border arrays of chronological expanding folds over unique train `days`.

    Mirrors ``wf_cv_folds_v2`` layout: (n_folds+1) contiguous groups of the unique
    sorted day lattice; group 0 is the warm-up prefix (never eval); fold k evaluates
    group (k+1) with a purge gap of `purge` lattice positions before its start and an
    `embargo` head dropped.  Returns boundary ordinals that the caller applies."""
    days_u = np.unique(pd.DatetimeIndex(days).as_unit("ns").to_numpy())
    n = len(days_u)
    if n < n_folds + 1:
        raise ValueError(f"too few train days ({n}) for {n_folds} folds (+warm-up)")
    c = np.array([int(round(n * j / (n_folds + 1))) for j in range(n_folds + 2)],
                 dtype=np.int64)
    c = np.maximum(np.minimum(c, n), 0)
    for j in range(1, len(c)):
        c[j] = max(int(c[j]), int(c[j - 1]) + 1)
    c[-1] = n
    folds = []
    for k in range(n_folds):
        lo, hi = int(c[k + 1]), int(c[k + 2])
        tr = (np.arange(n) < lo) & ~((np.arange(n) >= lo - purge) & (np.arange(n) < lo))
        ev = (np.arange(n) >= lo) & (np.arange(n) < hi) & (np.arange(n) >= lo + embargo)
        folds.append({
            "fold": int(k),
            "lo": lo, "hi": hi,
            "train_ord": np.flatnonzero(tr),
            "eval_ord": np.flatnonzero(ev),
        })
    return folds


def fold_gate(fold_stats: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-fold results; gate bit = fraction of PASS folds >= 4/5."""
    used = [f for f in fold_stats if f["n_selected"] >= 30]
    n_pass = sum(1 for f in used if f["T_prime"] >= THR_FOLD)
    n_used = len(used)
    ok = n_used >= WFCV_FOLDS and n_pass >= 4
    return {"fold_stats": fold_stats, "n_used": n_used, "n_pass": n_pass,
            "n_folds": WFCV_FOLDS, "thr_fold": THR_FOLD, "gate_ok": bool(ok)}


def check_ban(names: Sequence[str]) -> None:
    """Ban-assert: no race_times outcome column / label-target may enter the score."""
    bad = [c for c in names
           if c in BANNED_EXACT or any(b in c for b in BANNED_SUBSTR)]
    if bad:
        raise AssertionError(
            f"banned (outcome/lookahead) feature(s) in score: {sorted(set(bad))}; "
            "race_times outcome cols / F4 `hazard` (label target) are NOT PIT")


def _as_ns_days(days: np.ndarray) -> np.ndarray:
    return pd.DatetimeIndex(days).as_unit("ns").to_numpy()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str:
    import subprocess
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:  # pragma: no cover
        return "unknown"


def run(pool_path: Path, f4_path: Path, mgrid_path: Path) -> dict[str, Any]:
    # 1) pairs + masks (test excluded inside pair_frame)
    pool = pq.read_table(pool_path).to_pandas()
    pair = pair_frame(pool)
    # assert test never read (amendment MED)
    day_max = pd.DatetimeIndex(pair["_day"]).normalize().max()
    if day_max > pd.Timestamp(VAL_END):
        raise AssertionError(f"pair frame contains day > {VAL_END} (test must not be read)")
    masks = _cell_mask(pair, h=H, k_sl=K_SL, k_tp=K_TP)
    adm = masks["adm"]
    T = masks["either"].astype(float)
    seg = pair["segment_L"].astype(str).to_numpy()

    # 2) features: F4 (side>0, dedup) + M/grid (dedup) on (contract_id, day)
    f4 = pq.read_table(f4_path).to_pandas()
    f4 = f4[f4["side"] > 0]
    need = ["contract_id", "day"] + ["ret_vol_corr_21", "x_vol_percentile_252",
                                     "ret_21", "atr_pct", "e_tp_over_exp_park"]
    f4 = f4[need].drop_duplicates(["contract_id", "day"])
    pool_dt = pool["day"].dtype
    f4["day"] = pd.to_datetime(f4["day"]).astype(pool_dt)
    mg = pq.read_table(mgrid_path).to_pandas()[["contract_id", "day",
                                                "time_to_first_1pct_move_ma21"]]
    mg["day"] = pd.to_datetime(mg["day"]).astype(pool_dt)
    mg = mg.drop_duplicates(["contract_id", "day"])

    p = pair.reset_index()
    p["day"] = pd.to_datetime(p["_day"]).astype(pool_dt)
    p = p.merge(f4, on=["contract_id", "day"], how="left", validate="one_to_one")
    p = p.merge(mg, on=["contract_id", "day"], how="left", suffixes=("", "_m"),
                validate="one_to_one")

    tr = (seg == "train") & adm
    va = (seg == "val") & adm
    n_tr, n_va = int(tr.sum()), int(va.sum())
    T_tr = float(T[tr].mean())
    T_va = float(T[va].mean())
    T_val = T[va]
    day_va = _as_ns_days(p.loc[va, "_day"])
    val_rows = np.flatnonzero(va)               # positional indices of adm val rows
    # 3) score components (ban-checked PIT)
    comp = score_components(p)
    check_ban(list(PRIMARY_FEATURES) + list(CONTROL_FEATURES)
              + list(ALT1_FEATURES) + list(ALT2_FEATURES))

    def subcomp(mask: np.ndarray) -> dict[str, np.ndarray]:
        return {c: a[mask] for c, a in comp.items()}

    def measure(names: Sequence[str]) -> dict[str, Any]:
        s_tr, s_va = model_scores(subcomp(tr), subcomp(va), names)
        thr, sel = select_low(s_tr, s_va, FRAC_MAIN)
        t_sel = T_val[sel]
        d_sel = day_va[sel]
        tp = float(t_sel.mean()) if t_sel.size else float("nan")
        if t_sel.size:
            _, lb, dq = day_block_levels(t_sel, d_sel)
            null_p = within_day_null(T_val, day_va, sel,
                                     tp if np.isfinite(tp) else float("nan"))[1]
        else:
            lb, dq, null_p = float("nan"), [float("nan"), float("nan")], float("nan")
        return {
            "features": list(names), "thr_train": thr,
            "n_selected": int(sel.sum()), "rate_frac": float(sel.sum() / n_va),
            "rate_month": float(sel.sum() / max(1, np.unique(day_va).size) * 21.0),
            "T_prime": tp, "lift_to_val_base": tp / T_va,
            "lift_to_pooled_either": tp / EITHER_POOLED,
            "lb": lb, "diff_ci": [float(dq[0]), float(dq[1])],
            "null_p": null_p,
            "by_year": _by_year(day_va, sel, T_val),
        }
    primary = measure(PRIMARY_FEATURES)
    control = measure(CONTROL_FEATURES)
    alt1 = measure(ALT1_FEATURES)
    alt2 = measure(ALT2_FEATURES)

    # 4) anchors fail-fast (incl. saw control must reproduce T'@13% = 0.8421)
    anchors_ok = all([
        abs(n_tr - ANCHOR["n_train_adm"]) <= 1,
        abs(n_va - ANCHOR["n_val_adm"]) <= 1,
        abs(T_tr - ANCHOR["T_train"]) <= 2e-3,
        abs(T_va - ANCHOR["T_val"]) <= 2e-3,
    ])
    if not anchors_ok:
        raise AssertionError(
            f"anchors not reproduced: n_tr/n_va={n_tr}/{n_va} "
            f"T_train/T_val={T_tr:.4f}/{T_va:.4f} vs {ANCHOR}")
    if not (abs(control["T_prime"] - ANCHOR["saw_T_013"]) <= 6e-3
            and abs(control["n_selected"] - ANCHOR["saw_n_013"]) <= 10):
        raise AssertionError(f"saw control not reproduced: {control} vs {ANCHOR}")

    # 5) WFCV: per-fold RANK+THRESHOLD refit on preceding train days only
    train_days = np.unique(_as_ns_days(p.loc[tr, "_day"]))
    day_ord = np.searchsorted(train_days, p["_day"].to_numpy(dtype="datetime64[ns]"))
    folds = wfcv_folds(train_days)
    fold_stats = []
    for f in folds:
        lo, hi = int(f["lo"]), int(f["hi"])
        tr_ord, ev_ord = f["train_ord"], f["eval_ord"]
        # training rows: adm train rows whose day ordinal is in tr_ord
        tr_sel = tr & np.isin(day_ord, tr_ord)
        ev_sel = tr & np.isin(day_ord, ev_ord)
        if int(tr_sel.sum()) < 50 or int(ev_sel.sum()) < 30:
            fold_stats.append({"fold": int(f["fold"]), "n_selected": int(ev_sel.sum()),
                               "T_prime": float("nan"), "base": float("nan"),
                               "T_prime_ok": None, "reason": "insufficient rows"})
            continue
        s_tr_f, s_ev_f = model_scores(subcomp(tr_sel), subcomp(ev_sel), PRIMARY_FEATURES)
        thr_f, sel_f = select_low(s_tr_f, s_ev_f, FRAC_MAIN)
        t_ev = T[ev_sel]
        if int(sel_f.sum()) < 30:
            fold_stats.append({"fold": int(f["fold"]), "n_selected": int(sel_f.sum()),
                               "T_prime": float("nan"), "base": float(t_ev.mean()),
                               "T_prime_ok": None, "reason": "selected<30"})
            continue
        tp_f = float(t_ev[sel_f].mean())
        fold_stats.append({"fold": int(f["fold"]), "n_selected": int(sel_f.sum()),
                           "T_prime": tp_f, "base": float(t_ev.mean()),
                           "T_prime_ok": bool(tp_f >= THR_FOLD), "reason": None})
    wfcv = fold_gate(fold_stats)

    # 7) gate verdict + economic ceiling (separate)
    vp = primary
    gate_bits = {
        "T_prime_ge_0_87": bool(vp["T_prime"] >= 0.87),
        "lb_ge_0_80": bool(vp["lb"] >= 0.80),
        "wfcv_4_of_5": bool(wfcv["gate_ok"]),
        "null_p_le_0_05": bool(vp["null_p"] <= 0.05),
    }
    gate_pass = all(gate_bits.values())
    l_t = vp["T_prime"] / EITHER_POOLED
    ev_flow = l_t * F_F_CEIL - 1.0
    p_comp = vp["T_prime"] * 0.50
    n_min = 7.5 / ev_flow if ev_flow > 0 else float("inf")
    pct_q = 0.4 * 3.0 * 29.0 * ev_flow if np.isfinite(ev_flow) else float("-inf")
    ceiling = {
        "u_prime": 0.50, "p_composite": p_comp,
        "L": l_t, "F": F_F_CEIL, "ev_flow_R": ev_flow,
        "n_min_month": n_min, "n_max_8_slots": 29.0,
        "quarter_pct_at_29": pct_q, "quarter_pct_at_20": 0.4 * 3.0 * 20.0 * ev_flow,
        "path_to_goal": bool(ev_flow * 29.0 >= 7.5),
    }

    out: dict[str, Any] = {
        "run_id": None, "pool": str(pool_path), "f4": str(f4_path),
        "mgrid": str(mgrid_path), "git_sha": _git_sha(),
        "h": H, "k_sl": K_SL, "k_tp": K_TP, "val_end": VAL_END,
        "frac_main": FRAC_MAIN, "n_boot": N_BOOT, "seed": SEED, "n_null": N_NULL,
        "thr_fold": THR_FOLD, "wfcv_folds": WFCV_FOLDS,
        "pairs": {"n_total": int(len(pair)), "n_train_adm": n_tr, "n_val_adm": n_va},
        "base": {"T_train": T_tr, "T_val": T_va, "either_pooled": EITHER_POOLED},
        "anchors_ok": anchors_ok, "saw_control": control,
        "scores": {
            "primary": primary, "control": control,
            "alt1_hazard_distance": alt1, "alt2_intraday_speed": alt2,
        },
        "wfcv": wfcv,
        "gate": dict(gate_bits, pass_=bool(gate_pass)),
        "ceiling": ceiling,
        "verdict": {
            "gate_T13": "PASS" if gate_pass else "FAIL",
            "T_prime_13": vp["T_prime"], "lb_13": vp["lb"],
            "null_p": vp["null_p"], "wfcv_pass_used": f"{wfcv['n_pass']}/{wfcv['n_used']}",
            "note": ("PASS = только ceiling-обновление (ам. MATERIAL): сторона монетка "
                     "p=T'*0.50, N_min 64/mo >> 29; W4-исследование только по решению "
                     "владельца") if gate_pass else
                    ("FAIL -> стоп: ceiling-decomposition + развилка владельцу "
                     "(W4 НЕ запускается)"),
        },
        "shas": {"pool": _sha256_file(pool_path)[:16],
                 "f4": _sha256_file(f4_path)[:16],
                 "mgrid": _sha256_file(mgrid_path)[:16]},
    }
    return out


def _by_year(day_va: np.ndarray, sel: np.ndarray, t_val: np.ndarray) -> dict[str, dict[str, float]]:
    yrs = pd.DatetimeIndex(day_va).year.to_numpy()
    out: dict[str, dict[str, float]] = {}
    for y in np.unique(yrs):
        m = sel & (yrs == y)
        out[str(y)] = {"n": int(m.sum()),
                       "T_prime": float(np.mean(t_val[m])) if int(m.sum()) else float("nan")}
    return out


def _fmt_md(o: dict[str, Any], run_id: str) -> str:
    g = o["gate"]
    sc = o["scores"]
    ce = o["ceiling"]
    lines = [
        f"# W4-GATE screen «hazard-trend» — `{run_id}`",
        "",
        f"- H={o['h']} k_sl={o['k_sl']} k_tp={o['k_tp']} (frozen control ADR-0020), "
        f"frac_main {o['frac_main']:.2f}, B={o['n_boot']} seed={o['seed']}, within-day null {o['n_null']}, "
        f"WFCV folds={o['wfcv_folds']} per-fold T'@13% >= {o['thr_fold']}.",
        f"- test (day > {o['val_end']}) ИСКЛЮЧЁН до построения пар; assert day<=VAL_END прошёл.",
        f"- pairs {o['pairs']['n_total']}; adm train/val = {o['pairs']['n_train_adm']}/{o['pairs']['n_val_adm']}; "
        f"T_train {o['base']['T_train']:.4f} / T_val base {o['base']['T_val']:.4f} / either pooled "
        f"{o['base']['either_pooled']:.4f} (anchors OK={o['anchors_ok']}).",
        f"- git {o['git_sha']} · pool/f4/mgrid sha {o['shas']['pool']}/{o['shas']['f4']}/{o['shas']['mgrid']}",
        "",
        "## T'@13% (val) по score",
        "",
        "| score | features | thr(train) | n | rate/мес | T' | L(vs 0.7398) | day-LB | diff_CI | null_p | by-year T' |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in (("primary", "**PRIMARY hazard-trend**"), ("control", "CONTROL saw (якорь)"),
                       ("alt1_hazard_distance", "ALT-1 e_tp_over_exp_park (report)"),
                       ("alt2_intraday_speed", "ALT-2 time_to_first_1pct_move_ma21 (report)")):
        r = sc[key]
        by = ", ".join(f"{y}:{v['T_prime']:.3f}" for y, v in sorted(r["by_year"].items()))
        lines.append(
            f"| {label} | {', '.join(map(str, r['features']))} | {r['thr_train']:.4f} | {r['n_selected']} "
            f"| {r['rate_month']:.1f} | **{r['T_prime']:.4f}** | {r['lift_to_pooled_either']:.3f} "
            f"| {r['lb']:.4f} | [{r['diff_ci'][0]:+.4f},{r['diff_ci'][1]:+.4f}] "
            f"| {r['null_p']:.4f} | {by} |")
    w = o["wfcv"]
    lines += [
        "",
        f"## WFCV (per-fold T'@13%, threshold порог >= {o['thr_fold']:.2f} pre-run)",
        "",
        f"| fold | n_selected | T' | fold-base either | PASS(>={o['thr_fold']:.2f}) |",
        "|---|---:|---:|---:|---:|",
    ]
    for f in w["fold_stats"]:
        ok = "—" if f["T_prime_ok"] is None else ("PASS" if f["T_prime_ok"] else "fail")
        lines.append(f"| {f['fold']} | {f['n_selected']} | {f['T_prime']:.4f} | {f['base']:.4f} | {ok} |")
    lines += [
        "",
        f"WFCV гейт-бит: **{w['n_pass']}/{w['n_used']}** (≥4/5 → {w['gate_ok']}).",
        "",
        "## Gate T-20261206-13 (amended)",
        "",
        f"| criterion | value | target | ok |",
        "|---|---|---|---|",
        f"| T'@13% | {o['verdict']['T_prime_13']:.4f} | >= 0.87 | {g['T_prime_ge_0_87']} |",
        f"| day-block LB | {o['verdict']['lb_13']:.4f} | >= 0.80 | {g['lb_ge_0_80']} |",
        f"| WFCV | {w['n_pass']}/{w['n_used']} | >= 4/5 | {g['wfcv_4_of_5']} |",
        f"| within-day null p | {o['verdict']['null_p']:.4f} | <= 0.05 | {g['null_p_le_0_05']} |",
        "",
        f"**VERDICT (gate T-13): {o['verdict']['gate_T13']}** — {o['verdict']['note']}",
        "",
        "## Экономический потолок (ОТДЕЛЬНО от вердикта; сторона монетка U'=0.50)",
        "",
        f"- p = T'·0.50 = **{ce['p_composite']:.4f}**; L = T'/0.7398 = **{ce['L']:.3f}**",
        f"- F = fairness(0.3699,1.569) = {ce['F']:.6f}; EV = L·F − 1 = **{ce['ev_flow_R']:+.4f}R**",
        f"- N_min = 7.5/EV = **{ce['n_min_month']:.1f}/мес** vs N_max(8 слотов) = {ce['n_max_8_slots']}",
        f"- %/квартал @29 = **{ce['quarter_pct_at_29']:+.2f}**; @20 = {ce['quarter_pct_at_20']:+.2f}",
        f"- путь к цели 9 %/кв: **{ce['path_to_goal']}** (требуется EV·29 ≥ 7.5)",
        "",
        "- **MATERIAL (ам. SpecAudit):** даже PASS-скрин = только ceiling-обновление, НЕ путь к цели и НЕ",
        "  обоснование финансирования полного W4 (W4-исследование — только по явному решению владельца).",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", type=Path, default=POOL_DEFAULT)
    ap.add_argument("--f4", type=Path, default=F4_DEFAULT)
    ap.add_argument("--mgrid", type=Path, default=MGRID_DEFAULT)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--ledger", type=Path, default=LEDGER_DEFAULT)
    args = ap.parse_args(argv)

    out = run(args.pool, args.f4, args.mgrid)
    # run_id deliberately NOT in the JSON payload: strict byte-determinism across
    # runs differing only by run_id (brief: "byte, run-id вне payload").
    jp = ROOT / "reports" / f"hazard-trend-screen-{args.run_id}.json"
    mp = ROOT / "reports" / f"hazard-trend-screen-{args.run_id}.md"
    jp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    mp.write_text(_fmt_md(out, args.run_id), encoding="utf-8")

    # ledger append (RULES/plan: each wave adds a row; validation via add_ledger_row)
    rows: list[dict[str, Any]] = []
    if args.ledger.exists():
        rows = json.loads(args.ledger.read_text(encoding="utf-8"))
    v = out["verdict"]
    g = out["gate"]
    w = out["wfcv"]
    ce = out["ceiling"]
    by = out["scores"]["primary"]["by_year"]
    by_s = " ".join(f"{y}:{d['n']}/{len(by)}" for y, d in sorted(by.items()))
    row = {
        "wave": "W4-GATE",
        "channel": ("hazard-trend screen (ret_vol_corr_21+x_vol_percentile_252+htz, low)"),
        "seg": "val",
        "base": EITHER_POOLED,
        "lift": round(ce["L"], 4),
        "ci": f"[{out['scores']['primary']['diff_ci'][0]:.3f},{out['scores']['primary']['diff_ci'][1]:.3f}]",
        "null_p": round(v["null_p"], 4),
        "wfcv": f"{w['n_pass']}/{w['n_used']}",
        "by_year": by_s,
        "ev": round(ce["ev_flow_R"], 4),
        "ev_ci": "—",
        "f": round(F_F_CEIL, 4),
        "rate": round(out["scores"]["primary"]["rate_month"], 1),
        "state": (
            f"{v['gate_T13']} (T'@13% {v['T_prime_13']:.4f}, LB {v['lb_13']:.4f}, "
            f"wfcv {w['n_pass']}/{w['n_used']}, null p {v['null_p']:.4f}; "
            f"ceiling: EV {ce['ev_flow_R']:+.3f}R, N_min {ce['n_min_month']:.0f}/mo, "
            f"@29 {ce['quarter_pct_at_29']:+.2f}%/q; PASS=ceiling-only, W4 only by owner)"),
    }
    rows = add_ledger_row(rows, row)
    args.ledger.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(out["verdict"], ensure_ascii=False))
    print(f"reports written: {jp.name}, {mp.name}; ledger rows: {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
