"""D4 — cost-aware action policy layer (PLAN-20261219s, pre-reg T-20261219-65).

The D4 policy is a **pre-processing** layer on the D3 OOF row-scores (L2/L3)
that builds the ``(S, sides)`` matrices handed to the canonical judge
``judge_rollout_hourly`` — the judge itself is unchanged (byte-identical to
D3/D5).  Suppressed cells get ``sides=0`` and the judge skips them
(``hg_hourly_judge`` entry loop, sides==0 check).

Frozen components (pre-reg T-20261219-65, fixed before D4 code; see TRIALS):

* ``apply_delta`` — cost-aware gate, **L3 only**: the score is the predicted
  net return ``ret_net_h8`` (already net of the 14.5 bp round-trip,
  ``hg_d2_dataset``), so a bp threshold is well-defined: a cell trades iff
  ``|score| >= delta`` (return fraction).  L2's score is a GBDT-rank margin
  with **no return scale** -> the delta gate does not apply (pre-registered
  asymmetry, not a cherry-pick).
* ``apply_uncertainty`` — 5-seed ensemble abstention, **L3 only**: a cell
  trades iff ``|score| >= T * seed_std`` (effect size >= T; T=1.0 frozen).
  L2 has no ensemble (one deterministic GBDT, seed=0) -> ``t<=0`` disables the
  gate.
* ``would_hold_topk`` / ``cooldown_mask`` — hysteresis, **both models,
  scale-free**: the per-slot "would-hold top-k" set = top-k by |gated score|
  among eligible cells (an approximation of what the judge holds, modulo its
  cluster/cap state).  A name that was in the would-hold set of slot ``s-1``
  but not of slot ``s`` ("left the top set") is NOT tradeable for the next
  ``cooldown_h`` slots of the same trading day — no instant re-entry / churn
  control (ADR-0039 "гистерезис порогов"; gamma*turnover realised by this
  rule — the headline book is real economics, costs are already charged by the
  judge at 7.25 bp/side).
* ``build_entry_masks`` — applies delta -> uncertainty -> cooldown in the
  frozen order and returns the ``(S_abs, sides)`` pair for the judge.
* ``val_only`` — zeroes the sides of all non-val slots so a judge run yields
  the val-only book (delta calibration, pre-reg rule).

All helpers are pure numpy, deterministic, carry no RNG and never read
``test`` (the panel is the D2 hard-cut panel <= VAL_END).
"""
from __future__ import annotations

import numpy as np

# frozen policy constants (pre-reg T-20261219-65 amendment, TRIALS 2026-12-20)
DELTA_GRID_BP: tuple[float, ...] = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)
UNCERT_T = 1.0                      # effect-size gate |mean| >= T * seed_std
COOLDOWN_H = 4                      # hysteresis window (same trading day)
MIN_VAL_TRADES = 10                 # delta-candidate needs >= 10 val trades
TOP_K = 5
_BP = 1e4


def apply_delta(score: np.ndarray, *, delta_bp: float) -> np.ndarray:
    """(N,) bool — cells whose |score| passes the cost-aware gate (L3).

    The score is the predicted net return ``ret_net_h8`` (already net of the
    14.5 bp round-trip); the gate adds the frozen economic margin ``delta``.
    """
    s = np.asarray(score, dtype=float)
    if delta_bp <= 0.0:
        return np.isfinite(s)
    return np.isfinite(s) & (np.abs(s) >= delta_bp / _BP)


def apply_uncertainty(score: np.ndarray, std: np.ndarray | None, *,
                      t: float = UNCERT_T) -> np.ndarray:
    """(N,) bool — cells passing the 5-seed effect-size abstention (L3).

    ``t <= 0`` or ``std is None`` disables the gate (L2: no ensemble).
    """
    s = np.asarray(score, dtype=float)
    if t <= 0.0 or std is None:
        return np.isfinite(s)
    sd = np.asarray(std, dtype=float)
    return (np.isfinite(s) & np.isfinite(sd) & (np.abs(s) >= t * sd))


def would_hold_topk(s_abs: np.ndarray, eligible: np.ndarray, *,
                    k: int = TOP_K) -> np.ndarray:
    """(n, m) bool — per-slot top-k by |score| among eligible cells.

    ``eligible`` (bool) restricts the candidate set (finite + gated); slots
    with ``< k`` eligible cells mark **all** of them as would-hold (the judge
    would enter every such candidate).  This is an approximation of judge
    holds (it also respects cluster uniqueness and position caps — not
    replicated here; documented in EXP).
    """
    s_abs = np.asarray(s_abs, dtype=float)
    elig = np.asarray(eligible, dtype=bool)
    n, m = s_abs.shape
    S = np.where(elig, s_abs, -np.inf)
    out = np.zeros((n, m), dtype=bool)
    for s in range(n):
        row = S[s]
        fin = np.isfinite(row)
        cnt = int(fin.sum())
        if cnt == 0:
            continue
        if cnt < k:
            out[s] = elig[s]
        else:
            order = np.argsort(-row, kind="stable")[:k]
            out[s, order] = True
    return out


def cooldown_mask(in_top: np.ndarray, day_idx: np.ndarray, *,
                  cooldown_h: int = COOLDOWN_H) -> np.ndarray:
    """(n, m) bool — True where a cell is SUPPRESSED by the hysteresis rule.

    A name that was in the would-hold top-k of slot ``s-1`` but not of slot
    ``s`` ("left the top set") cannot re-enter for the next ``cooldown_h``
    slots of the **same trading day** (cooldown resets at a day boundary).
    """
    n, m = in_top.shape
    sup = np.zeros((n, m), dtype=bool)
    cd = np.zeros(m, dtype=int)
    prev_day = None
    for s in range(n):
        day = int(day_idx[s])
        if day != prev_day:
            cd[:] = 0                       # new trading day -> cooldown reset
            prev_day = day
        if s > 0:
            left = (in_top[s - 1] & ~in_top[s])
            new = left & (cd <= 1)
            cd[new] = cooldown_h
        sup[s] = cd > 0
        cd -= 1
        cd[cd < 0] = 0
    return sup


def build_entry_masks(index, panel, row_score: np.ndarray,
                      seed_std: np.ndarray | None = None, *,
                      delta_bp: float = 0.0, t: float = UNCERT_T,
                      cooldown_h: int = COOLDOWN_H, k: int = TOP_K) -> dict:
    """Assemble the judge-entry ``(S_abs, sides)`` for the policy at frozen
    parameters.  Order: delta gate -> uncertainty abstention -> cooldown.

    Returns a dict with ``s_abs`` (n,m), ``sides`` (n,m) in {+1,-1,0} and the
    diagnostic masks ``gated``/``suppressed`` (n,m) used by the tests.
    """
    sr = index["slot_row"].to_numpy(dtype=np.int64)
    nc = index["name_col"].to_numpy(dtype=np.int64)
    n_slots, n_cols = panel.n, panel.m
    row = np.asarray(row_score, dtype=float)
    fin = np.isfinite(row)

    s_abs = np.full((n_slots, n_cols), np.nan)
    sides = np.zeros((n_slots, n_cols), dtype=int)
    s_abs[sr[fin], nc[fin]] = np.abs(row[fin])
    sides[sr[fin], nc[fin]] = np.sign(row[fin]).astype(int)
    # at this point sides == +1/-1 exactly where the row score is finite

    eligible = np.zeros((n_slots, n_cols), dtype=bool)
    eligible[sr[fin], nc[fin]] = True
    # delta gate (L3)
    if delta_bp > 0.0:
        rgate = apply_delta(row, delta_bp=delta_bp)
        gate_rows = np.zeros(len(row), dtype=bool)
        gate_rows[rgate] = True
        eligible &= _rows_to_mat(gate_rows, sr, nc, n_slots, n_cols)
    # uncertainty abstention (L3)
    if t > 0.0 and seed_std is not None:
        sd = np.asarray(seed_std, dtype=float)
        ugate = apply_uncertainty(row, sd, t=t)
        u_rows = np.zeros(len(row), dtype=bool)
        u_rows[ugate] = True
        eligible &= _rows_to_mat(u_rows, sr, nc, n_slots, n_cols)

    gated = eligible.copy()

    if cooldown_h > 0:
        in_top = would_hold_topk(s_abs, eligible, k=k)
        day_idx = panel.day_idx
        sup = cooldown_mask(in_top, day_idx, cooldown_h=cooldown_h)
        eligible &= ~sup
    else:
        sup = np.zeros_like(eligible)

    sides[~eligible] = 0
    s_abs_entries = np.where(eligible & np.isfinite(s_abs), s_abs, np.nan)
    return {
        "s_abs": s_abs,
        "s_abs_entries": s_abs_entries,
        "sides": sides,
        "gated": gated,
        "suppressed": sup,
        "eligible": eligible,
    }


def _rows_to_mat(rows: np.ndarray, sr: np.ndarray, nc: np.ndarray,
                 n_slots: int, n_cols: int) -> np.ndarray:
    out = np.zeros((n_slots, n_cols), dtype=bool)
    out[sr[rows], nc[rows]] = True
    return out


def val_only(masks: dict, val_slots: np.ndarray) -> dict:
    """Zero the sides of every non-val slot -> a judge run is the val-only book.

    ``val_slots`` — (n,) bool of the common val slice (precomputed by the
    runner from ``hg_d3_cv.val_mask(index)``).  The cooldown context was
    already computed on the full panel (PIT); only the *entry* availability is
    restricted to the common val slice.
    """
    out = dict(masks)
    sides = out["sides"].copy()
    sides[~(np.asarray(val_slots, dtype=bool)), :] = 0
    out["sides"] = sides
    return out


__all__ = [
    "DELTA_GRID_BP", "UNCERT_T", "COOLDOWN_H", "MIN_VAL_TRADES", "TOP_K",
    "apply_delta", "apply_uncertainty", "would_hold_topk", "cooldown_mask",
    "build_entry_masks", "val_only",
]
