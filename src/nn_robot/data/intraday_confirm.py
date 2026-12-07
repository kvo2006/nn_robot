"""P0-b -- intraday entry-confirmation on the 1m lake (PLAN-20261207, T-20261207-02).

Question (pre-registered before measurement): on the frozen control T-pairs
(1.0/1.65/H30, adm_30 on both sides, exactly one side wins within H=30 from the
entry open) does the **early realized side** of the underlying carry information
about the winner?  More precisely:

    U'_k = P( sign(ret_k) == winner )  on rows where the pair does NOT resolve
    inside the observation window (honest gate against the mechanical effect).

Signal (1m, PIT, ``begin < 16:05 UTC`` -- identical windowing to M_*/G4/Q_*):

* ``P_0`` = open of the FIRST 1m bar of session D+1 (the entry open, matching
  first_passage: entry = open of the next session);
* ``P_k`` = close of the LAST 1m bar with ``begin < 16:05 UTC`` of session D+k;
* ``ret_k = P_k/P_0 - 1``, ``dec_k = sign(ret_k)``.

Sessions D+1..D+k are the next ``k`` trading dates of the same contract from the
pool front calendar (per-contract sorted unique decision days).  Abstention: no
window bars / NaN price, or ``ret_k == 0`` -> no trade (row outside the U'
population).  Primary ``k=1``; ``k=2,3`` are report-only ablations (NOT separate
trials).

Honesty: a row enters the U' population only if ``rd = min(t1_control_L,
t1_control_S) > k`` -- the winner is not revealed by a 1m pattern inside the
observation window.  The unfiltered slice is reported as information reference
(a row belongs only if winner resolves strictly after the window).

Gate (T-20261207-02, all bits on one val population
``T & adm_30 & val & dec != 0 & rd > k``, primary k=1):

* ``U' >= 0.55``;
* day-block 95% CI LB > 0.50 (``side_selector.accuracy_ci_by_day``, B=2000,
  seed=20261206);
* ``dL = (U' - acc_naive)/acc_naive >= 0.05`` -- coin = train-pinned majority
  side (PIT: pinned from train T-rows), ``acc_naive`` measured on the SAME
  valid rows (like-for-like);
* within-day null ``p <= 0.05`` (``null_accuracy_within_day``, 999 perm,
  seed=20261206 -- decision fixed, winner reshuffled within each day);
* WFCV >= 4/5: 5 chronological day-folds of the population, per-fold
  ``U' >= 0.52`` in >= 4/5.

Verdict: PASS (all bits) -> side engine found; PARTIAL (0.52 <= U' < 0.55,
LB > 0.50) -> feed the P2 composite as ~0.52-0.55; FAIL (U' < 0.52) -> keep
U' = 0.50, next side test is P1-a (T-20261207-03).  FAIL is committed (ADR-0024).

All functions are pure (no IO, no RNG without fixed seed) -- the CLI in
``scripts/train_intraday_confirm.py`` adds IO/manifests/determinism.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from nn_robot.models.side_selector import (
    SIDE_ABSTAIN,
    SIDE_LONG,
    SIDE_SHORT,
    accuracy_ci_by_day,
    null_accuracy_within_day,
    side_correct,
)

# --- frozen constants derived from the pool / touch-grid control cell ---------
H_CONTROL = 30               # ADR-0020 control horizon (touch-grid pool H=30)
K_SL_CONTROL = 1.0           # ADR-0020 control cell k_sl (barrier distance)
K_TP_CONTROL = 1.65          # ADR-0020 control cell k_tp (barrier distance)
DECISION_HHMM = "16:05"      # decision instant (UTC) shared with labels_v2
N_BOOT = 2000                # day-block bootstrap replications
BOOT_SEED = 20261206         # fixed bootstrap seed (race_gate convention)
N_PERM = 999                 # within-day null permutations
PERM_SEED = 20261206         # fixed null seed
WFCV_FOLDS = 5               # chronological day-folds of the U' population
WFCV_FOLD_FLOOR = 0.52       # per-fold U' floor
WFCV_N_PASS_MIN = 4          # >= 4/5 folds at/above the floor

# Gate targets (T-20261207-02)
U_TARGET = 0.55
CI_LB_FLOOR = 0.50
DL_TARGET = 0.05
NULL_P_MAX = 0.05

# Sanity anchors (verified diagnostics; fail-fast in the CLI)
PAIRS_ADM = 10883            # pair_frame(pool) adm_30 pairs (train+val)
VAL_T_ADM = 1557             # val T adm_30 pairs
NAIVE_REF_VAL_T = 0.5092     # train-pinned majority accuracy on all 1557 val T
DY_BALANCE_VAL_T = 0.5042    # long-wins share on that population

DAY_NS = 24 * 60 * 60 * 10**9


def decision_ns(hhmm: str = DECISION_HHMM) -> int:
    """Nanoseconds of the UTC decision instant since the session's UTC midnight."""
    parts = hhmm.split(":")
    if len(parts) != 2:
        raise ValueError(f"decision time out of range: {hhmm!r}")
    hour, minute = int(parts[0]), int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"decision time out of range: {hhmm!r}")
    return (hour * 60 + minute) * 60 * 10**9


def session_window_stats(
    begin: Sequence[Any],
    open_: Sequence[Any],
    close: Sequence[Any],
    hhmm: str = DECISION_HHMM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-session-day (first-open, last-close, n_bars) over the 1m bars.

    Window of a session day d = bars with ``begin`` in
    ``[d 00:00 UTC, d + decision)`` (identical to features_q/M_*/G4).  For
    every unique UTC civil day of ``begin`` returns the open of the FIRST bar
    and the close of the LAST bar in the window (NaN when the day has no bars),
    plus the bar count.  Days sorted ascending.  Deterministic (no RNG).
    """
    b = pd.to_datetime(pd.Series(begin), errors="coerce", utc=True)
    keep = b.notna().to_numpy()
    if not bool(keep.any()):
        empty = np.empty(0, dtype="datetime64[ns]")
        return empty, np.empty(0, dtype=float), np.empty(0, dtype=float), \
            np.zeros(0, dtype=np.int64)
    b = b[keep].dt.tz_convert(None)
    o = pd.to_numeric(pd.Series(open_)[keep], errors="coerce").to_numpy(dtype=float)
    c = pd.to_numeric(pd.Series(close)[keep], errors="coerce").to_numpy(dtype=float)
    ns = b.astype("datetime64[ns]").to_numpy(dtype="datetime64[ns]").view("int64")
    order = np.argsort(ns, kind="stable")
    ns = ns[order]
    o, c = o[order], c[order]
    day = (ns // DAY_NS) * DAY_NS
    unique = np.unique(day)
    decide = decision_ns(hhmm)
    n = len(unique)
    first_open = np.full(n, np.nan, dtype=float)
    last_close = np.full(n, np.nan, dtype=float)
    n_bars = np.zeros(n, dtype=np.int64)
    for i, d in enumerate(unique):
        lo = int(np.searchsorted(ns, d, side="left"))
        hi = int(np.searchsorted(ns, d + decide, side="left"))
        n_bars[i] = hi - lo
        if hi > lo:
            first_open[i] = o[lo]
            last_close[i] = c[hi - 1]
    return unique.astype("datetime64[ns]"), first_open, last_close, n_bars


def contract_calendar(pool_rows: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per-contract sorted unique decision days (UTC ns) from the pool.

    The trading dates for the ``D+k`` session lookup.  A contract's day list is
    the sorted unique ``day`` column of its pool rows (read-only, not modified).
    """
    out: dict[str, np.ndarray] = {}
    for cid, g in pool_rows.groupby(pool_rows["contract_id"].astype(str)):
        days = pd.to_datetime(g["day"], errors="coerce", utc=True) \
            .dt.tz_convert(None).dt.normalize() \
            .astype("datetime64[ns]").to_numpy().view("int64")
        out[str(cid)] = np.unique(days)
    return out


def _lookup(days_ns: np.ndarray, first: np.ndarray, last: np.ndarray,
            sess: int) -> tuple[float, float, int] | None:
    """(first_open, last_close, idx) for session day ``sess`` or None."""
    i = int(np.searchsorted(days_ns.astype("int64"), int(sess), side="left"))
    if i >= len(days_ns) or int(days_ns[i]) != int(sess):
        return None
    return float(first[i]), float(last[i]), i


def confirm_decisions(
    session_days: Mapping[str, np.ndarray],
    session_first: Mapping[str, np.ndarray],
    session_last: Mapping[str, np.ndarray],
    calendar: Mapping[str, np.ndarray],
    contracts: Sequence[str],
    days: Sequence[Any],
    k: int,
    hhmm: str = DECISION_HHMM,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row (dec, ret, covered) for the intraday-confirmation rule.

    ``contracts[i]`` / ``days[i]`` are aligned row lists; for each row the rule
    looks up the next ``k`` trading sessions of the contract after ``days[i]``,
    reads ``P_0`` (first open of session D+1) and ``P_k`` (last close of session
    D+k), and returns ``dec = sign(P_k/P_0 - 1)`` (0 = abstain).  ``covered``
    marks rows where the window bars existed (P_0 and P_k valid, positive); on
    those rows ``dec`` is still 0 when ``ret == 0`` (abstention, "no trade").
    Deterministic.
    """
    decide = decision_ns(hhmm)
    n = len(contracts)
    dec = np.zeros(n, dtype=np.int64)
    ret = np.full(n, np.nan, dtype=float)
    covered = np.zeros(n, dtype=bool)
    if n == 0:
        return dec, ret, covered
    dates = pd.to_datetime(pd.Series(days), errors="coerce", utc=True) \
        .dt.tz_convert(None).dt.normalize() \
        .astype("datetime64[ns]").to_numpy().view("int64")
    for idx in range(n):
        cal = calendar.get(str(contracts[idx]))
        sd = session_days.get(str(contracts[idx]))
        sf = session_first.get(str(contracts[idx]))
        sl = session_last.get(str(contracts[idx]))
        if cal is None or sd is None or sf is None or sl is None:
            continue
        d = int(dates[idx])
        pos = int(np.searchsorted(cal, d, side="left"))
        if pos >= len(cal) or int(cal[pos]) != d:
            continue  # decision day missing from the contract calendar
        if pos + k >= len(cal):
            continue  # fewer than k future sessions in the calendar
        sess1 = int(cal[pos + 1])
        sessk = int(cal[pos + k])
        got1 = _lookup(sd, sf, sl, sess1)
        gotk = _lookup(sd, sf, sl, sessk)
        if got1 is None or gotk is None:
            continue
        p0, _, _ = got1
        _, pk, _ = gotk
        if np.isnan(p0) or np.isnan(pk) or p0 <= 0.0 or pk <= 0.0:
            continue
        covered[idx] = True  # window present (ret may be 0 -> abstain below)
        r = pk / p0 - 1.0
        if r == 0.0:
            continue  # abstention (ret == 0 -> no trade, outside U' population)
        ret[idx] = float(r)
        dec[idx] = int(SIDE_LONG if r > 0.0 else SIDE_SHORT)
    return dec, ret, covered


def resolution_day(t1_l: Sequence[Any], t1_s: Sequence[Any]) -> np.ndarray:
    """Pair resolution day ``rd = min(t1_control_L, t1_control_S)``.

    1-based touch day of the control cell; H (=30) when neither barrier touched
    inside the horizon.  The pair resolves when the first of the two barriers is
    touched -- the winner's touch day.
    """
    a = pd.to_numeric(pd.Series(t1_l), errors="coerce").to_numpy(dtype=float)
    b = pd.to_numeric(pd.Series(t1_s), errors="coerce").to_numpy(dtype=float)
    out = np.full(len(a), H_CONTROL + 1, dtype=np.int64)
    fin = np.isfinite(a) & np.isfinite(b)
    out[fin] = np.minimum(a[fin], b[fin]).astype(np.int64)
    return out


def u_prime_metrics(
    day: Sequence[Any],
    dec: Sequence[Any],
    dy: Sequence[Any],
    rd: Sequence[Any],
    k: int,
    *,
    train_dy: Sequence[Any],
    n_boot: int = N_BOOT,
    boot_seed: int = BOOT_SEED,
    n_perm: int = N_PERM,
    perm_seed: int = PERM_SEED,
    wfcv_folds: int = WFCV_FOLDS,
    wfcv_floor: float = WFCV_FOLD_FLOOR,
    u_target: float = U_TARGET,
    ci_floor: float = CI_LB_FLOOR,
    dl_target: float = DL_TARGET,
    null_max: float = NULL_P_MAX,
) -> dict[str, Any]:
    """Full gate report for one ``k`` on the honest val population.

    All inputs are row-aligned; the population mask is built inside from
    ``dec != 0``, ``rd > k`` and a caller-provided base tens (T/adm/val -- the
    caller passes already-restricted ``dy``; here we further require ``dy != 0``
    and the honesty filter).  ``train_dy`` = train T-rows (pinned side source,
    PIT).  Returns all gate numbers + bookkeeping. Deterministic.
    """
    days = pd.to_datetime(pd.Series(day), errors="coerce", utc=True) \
        .dt.tz_convert(None).dt.normalize().to_numpy()
    dec_a = np.asarray(dec, dtype=np.int64)
    dy_a = pd.to_numeric(pd.Series(dy), errors="coerce").to_numpy(dtype=float)
    rd_a = pd.to_numeric(pd.Series(rd), errors="coerce").to_numpy(dtype=float)
    fin = np.isfinite(days).astype(bool) & np.isfinite(dy_a) & np.isfinite(rd_a)
    pop = fin & (dec_a != SIDE_ABSTAIN) & (dy_a != 0.0).astype(bool) & (rd_a > k)

    # naive coin: train-pinned majority side (PIT -- only train rows)
    dy_train = pd.to_numeric(pd.Series(train_dy), errors="coerce").to_numpy(dtype=float)
    nz = dy_train[dy_train != 0.0]
    if len(nz) == 0:
        raise ValueError("train_dy has no d_y != 0 rows (pin source empty)")
    pinned = int(SIDE_LONG if (nz == 1.0).mean() >= 0.5 else SIDE_SHORT)

    if not bool(pop.any()):
        return {
            "k": int(k), "n_pop": 0, "u_prime": None, "ci_lb": None,
            "ci_ub": None, "acc_naive": None, "pinned_side": pinned,
            "dL": None, "null_p": None, "wfcv": {
                "folds_n": 0, "n_pass": 0, "fold_u": [], "gate_ok": False},
            "u_ok": False, "ci_ok": False, "dl_ok": False, "null_ok": False,
            "wfcv_ok": False, "pass": False, "n_days": 0}

    d_pop = days[pop]
    dec_pop = dec_a[pop]
    dy_pop = dy_a[pop]
    correct = side_correct(dec_pop, dy_pop)
    u = float(correct.mean())
    ci = accuracy_ci_by_day(d_pop, correct, n_boot=n_boot, seed=boot_seed)
    # naive coin measured on the SAME rows (like-for-like): pinned side decision
    acc_naive = float(side_correct(
        np.full(len(d_pop), pinned), dy_pop).mean())
    # long-win share on the population (reference; equals acc_naive when pinned
    # side == long)
    naive_majority_ref = float((dy_pop == 1.0).mean())
    dL = (u - acc_naive) / acc_naive if acc_naive > 0.0 else float("nan")

    null = null_accuracy_within_day(
        d_pop, decision=dec_pop, d_y=dy_pop,
        dy_mask=np.ones(len(d_pop), dtype=bool), n_perm=n_perm, seed=perm_seed)

    # WFCV: 5 chronological day-folds of the population
    fold_u, fold_stats = chronological_fold_u(
        d_pop, correct, n_folds=wfcv_folds, floor=wfcv_floor)
    wfcv_ok = bool(fold_stats["n_pass"] >= WFCV_N_PASS_MIN)

    u_ok = bool(u >= u_target)
    ci_ok = bool(ci["ci_lb"] > ci_floor)
    dl_ok = bool(dL >= dl_target)
    null_ok = bool(null["p"] <= null_max)

    return {
        "k": int(k), "n_pop": int(pop.sum()),
        "n_days": int(len(np.unique(d_pop))),
        "u_prime": u, "ci_lb": float(ci["ci_lb"]), "ci_ub": float(ci["ci_ub"]),
        "acc_naive": float(acc_naive), "pinned_side": int(pinned),
        "naive_majority_ref": float(naive_majority_ref),
        "dL": None if not np.isfinite(dL) else float(dL),
        "null_p": float(null["p"]), "null_mean": float(null["null_mean"]),
        "null_std": float(null["null_std"]),
        "wfcv": {"folds_n": int(fold_stats["folds_n"]),
                 "n_pass": int(fold_stats["n_pass"]),
                 "fold_u": [float(f) for f in fold_u],
                 "gate_ok": wfcv_ok},
        "u_ok": u_ok, "ci_ok": ci_ok, "dl_ok": dl_ok, "null_ok": null_ok,
        "wfcv_ok": wfcv_ok,
        "pass": bool(u_ok and ci_ok and dl_ok and null_ok and wfcv_ok),
    }


def geometric_null_u(
    decision: Sequence[int],
    x_atr: Sequence[Any],
    sl_distance: float = K_SL_CONTROL,
    tp_distance: float = K_TP_CONTROL,
) -> np.ndarray:
    """Per-row P(win | barrier-geometry null), a pure function of ``x_atr``.

    The ``rd > k``-conditioned population makes the near/far barrier odds
    mechanically asymmetric: a driftless random walk that has moved ``x_atr``
    (ATR units) toward a barrier is geometrically more likely to hit it first.
    For a symmetric walk on [-sl_distance, +tp_distance] starting at ``x`` the
    exact infinite-horizon first-passage probability of hitting ``+tp`` before
    ``-sl`` is ``(sl + x)/(sl + tp)`` (gambler's ruin, no free parameters).
    So under a zero-information null, a ``SIDE_LONG`` decision wins with that
    probability and a ``SIDE_SHORT`` decision with its complement.

    Returns one probability per row (NaN when the decision is abstain or ``x``
    is not finite).  ``correct`` (observed) vs these per-row probabilities is
    the honest gate against the geometric artifact.
    """
    dec = np.asarray(decision, dtype=np.int64)
    x = pd.to_numeric(pd.Series(x_atr), errors="coerce").to_numpy(dtype=float)
    denom = float(sl_distance) + float(tp_distance)
    p_up = np.clip((float(sl_distance) + x) / denom, 0.0, 1.0)
    out = np.full(len(dec), np.nan, dtype=float)
    m_long = (dec == SIDE_LONG) & np.isfinite(x)
    out[m_long] = p_up[m_long]
    m_short = (dec == SIDE_SHORT) & np.isfinite(x)
    out[m_short] = 1.0 - p_up[m_short]
    return out


def geometric_null_summary(
    day: Sequence[Any],
    decision: Sequence[int],
    x_atr: Sequence[Any],
    correct: Sequence[bool],
    sl_distance: float = K_SL_CONTROL,
    tp_distance: float = K_TP_CONTROL,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Observed U' vs the analytic geometric null + day-block CI of the excess.

    ``u0 = mean_i P(win_i | geometry)`` under the zero-information null;
    ```excess = obs - u0`` is the information edge beyond barrier geometry.
    SE is the mean-variance SE of a Bernoulli mixture ``mean(p_i(1-p_i))``;
    the CI is a day-block bootstrap of the per-row residual ``correct_i - p_i``
    (resample days, keep all rows of a day).  ``contains_zero`` = the 95% CI of
    the residual covers 0 -> observed is consistent with the geometric null.
    Deterministic (fixed seed).  Rows with NaN ``x_atr`` or abstain are dropped.
    """
    p_i = geometric_null_u(decision, x_atr, sl_distance, tp_distance)
    ok = np.isfinite(p_i)
    day_a = pd.to_datetime(pd.Series(day), errors="coerce", utc=True) \
        .dt.tz_convert(None).dt.normalize().to_numpy()
    corr = np.asarray(correct, dtype=bool)
    if not bool(ok.any()):
        return {"n": 0, "obs": None, "u0": None, "excess": None,
                "se": None, "z": None, "ci_lb": None, "ci_ub": None,
                "contains_zero": None, "n_days": 0,
                "valid_for_k": "need finite x_atr and non-abstain rows"}
    d = day_a[ok]
    p = p_i[ok]
    c = corr[ok]
    obs = float(c.mean())
    u0 = float(p.mean())
    resid = c.astype(float) - p
    se = float(np.sqrt((p * (1.0 - p)).mean() / len(p)))
    z = (obs - u0) / se if se > 0.0 else float("nan")
    uniq = np.unique(d)
    idx = np.searchsorted(uniq, d)
    n_row = np.bincount(idx, minlength=len(uniq)).astype(float)
    n_res = np.bincount(idx, weights=resid, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(int(seed))
    counts = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)),
                             size=int(n_boot))
    tot_r = counts @ n_row
    tot_s = counts @ n_res
    with np.errstate(divide="ignore", invalid="ignore"):
        boot = np.where(tot_r > 0, tot_s / tot_r, np.nan)
    lb, ub = (float(v) for v in np.nanpercentile(boot, [2.5, 97.5]))
    return {
        "n": int(len(p)), "n_days": int(len(uniq)),
        "obs": obs, "u0": u0, "excess": obs - u0, "se": se, "z": z,
        "ci_lb": lb, "ci_ub": ub,
        "contains_zero": bool(lb <= 0.0 <= ub),
        "sl_distance": float(sl_distance), "tp_distance": float(tp_distance),
        "note": "u0 = analytic gambler's-ruin P(win|geometry), no free params",
    }


def chronological_fold_u(
    day: Sequence[Any],
    correct: Sequence[bool],
    *,
    n_folds: int = WFCV_FOLDS,
    floor: float = WFCV_FOLD_FLOOR,
) -> tuple[list[float], dict[str, Any]]:
    """Per-fold U' over ``n_folds`` chronological day-folds (by day rank).

    Sorted unique days are split into contiguous quantile buckets; per-fold
    accuracy of ``correct`` is returned with count of folds at/above ``floor``.
    Deterministic.
    """
    days = pd.to_datetime(pd.Series(day), errors="coerce", utc=True) \
        .dt.tz_convert(None).dt.normalize().to_numpy()
    corr = np.asarray(correct, dtype=bool)
    uniq, inv = np.unique(days, return_inverse=True)
    n_day = len(uniq)
    if int(n_folds) < 1 or int(n_folds) > n_day:
        n_folds = int(min(max(n_folds, 1), n_day))
    fold_of_day = np.clip((np.arange(n_day) * n_folds) // n_day, 0, n_folds - 1)
    fold_id = fold_of_day[inv]
    fold_u: list[float] = []
    n_pass = 0
    for f in range(int(n_folds)):
        m = fold_id == f
        if not bool(m.any()):
            continue
        fu = float(corr[m].mean())
        fold_u.append(fu)
        if fu >= floor:
            n_pass += 1
    return fold_u, {"folds_n": int(n_folds), "n_pass": int(n_pass), "floor": float(floor)}


class IntradayConfirmConfig(BaseModel):
    """P0-b config (``configs/train_intraday_confirm.yaml``).

    Numeric knobs live here; paths are read by the CLI (kept out of the module).
    """

    decision_hhmm: str = Field(default=DECISION_HHMM, description="UTC decision instant")
    k_primary: int = 1
    k_ablations: tuple[int, ...] = (2, 3)
    n_boot: int = N_BOOT
    boot_seed: int = BOOT_SEED
    n_perm: int = N_PERM
    perm_seed: int = PERM_SEED
    wfcv_folds: int = WFCV_FOLDS
    wfcv_floor: float = WFCV_FOLD_FLOOR
    wfcv_n_pass_min: int = WFCV_N_PASS_MIN
    u_target: float = U_TARGET
    ci_lb_floor: float = CI_LB_FLOOR
    dl_target: float = DL_TARGET
    null_p_max: float = NULL_P_MAX
    val_end: str = "2025-09-26"

    @classmethod
    def from_yaml(cls, path: str | None = None) -> "IntradayConfirmConfig":
        import yaml
        cfg = cls()
        if path:
            raw = yaml.safe_load(open(path, encoding="utf-8"))["intraday_confirm"]
            cfg = cls(**raw)
        return cfg
