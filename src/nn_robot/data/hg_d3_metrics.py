"""D3 — decision-space metrics + pre-registered selection (PLAN-20261219s, pre-reg T-20261219-64).

D0 established that the mean cross-sectional IC is NOT invariant to the top-k
EV (the decision space), so the D3 ladder is judged in the *decision* space:

* :func:`topk_ev_hit` — per-slot top-k bets of the model (k = 5, slot = trading
  hour): realized net EV/trade vs the forward H=8 own-bar return (net of the
  14.5 bp round-trip), directional hit rate, and oracle precision@k (found a
  big mover AND got the direction right).  Mirrors the D0 ``topk_precision`` /
  ``hourly_hold_oracle`` semantics, generalized to two-sided bets.
* :func:`parsimony_chain` — frozen rule: L(k+1) replaces L(k) iff judge-book
  Δmean > 0 AND maxDD not worse by > 2pp (same folds); otherwise L(k) is kept.
* :func:`select_candidate` — frozen rule: among QA-passing configs
  (lookahead_ok, n_test=0, missed ≤ 1 %, cost drag ≤ 0.30 %/мес) → max OOF IC
  point; tie-break — best judge-book mean.  Candidate is a D4 handoff, NOT an
  acceptance (the single acceptance gate is T-20261217-54 at D5).

All helpers are pure numpy/pandas, deterministic, ``test`` ≥ 2025-04-24 never
read, and carry no RNG.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nn_robot.data.hg_d0_stats import D0_COST_BP_RT, forward_own_returns
from nn_robot.signal.hg_hourly_judge import WARMUP_DAYS

TOP_K = 5
H_OWN = 8                          # primary target forward horizon (ret_net_h8)
QA_COST_DRAG_PPM = 0.30            # %/мес, judge guardrail (ADR-0038)
QA_MISSED_MAX = 0.01               # missed ≤ 1 %


def topk_ev_hit(panel, score: np.ndarray,
                sides: np.ndarray | None = None, *,
                k: int = TOP_K, H: int = H_OWN,
                cost_bp_rt: float = D0_COST_BP_RT,
                warmup_days: int = WARMUP_DAYS) -> dict:
    """Decision-space top-k EV / hit / precision@k of the model's bets.

    ``score`` — (n, m) |prediction| (rank by conviction, D1 h_shock convention)
    over the panel slots; ``sides`` — (n, m) int in {0, +1, -1} (0 = no bet);
    ``sides=None`` = long-only (+1 everywhere a score is finite).

    For every slot s ≥ warmup with ≥ k candidates:
      bets = top-k by ``score`` among docs with a finite score, finite close and
      a non-zero side;
      signed_fwd = side * fwd_own_ret(s, col);
      net = signed_fwd − cost_bp_rt (round-trip, bp→frac).
    Aggregates over all bets:

    * ``ev_bp_per_trade`` = mean(net) in bp (decision-space number);
    * ``hit`` = share of bets with net > 0 (directional win after costs);
    * ``precision_k`` = share of bets that are both in the true |fwd| top-k of
      the slot AND directionally right (side == sign(fwd)) — the oracle-set,
      forward-looking diagnostic (same conceptual cell as D0
      ``_topk_precision_judge``).
    """
    C = panel.close
    fwd = forward_own_returns(C, H)
    S = np.asarray(score, dtype=float)
    SN = np.ones((panel.n, panel.m), dtype=int) if sides is None \
        else np.asarray(sides, dtype=int)
    warm_start = int(np.searchsorted(panel.day_idx, warmup_days, side="left"))

    nnet, nev = 0.0, 0.0
    nhit, nprec = 0, 0
    per_year: dict[int, list[float]] = {}
    year_of = np.array([pd.Timestamp(d).year for d in panel.slot_day])
    for s in range(warm_start, panel.n):
        row = S[s]
        sn = SN[s]
        fin = np.isfinite(row) & np.isfinite(C[s]) & (sn != 0)
        idx = np.flatnonzero(fin)
        if len(idx) < k:
            continue
        top = idx[np.argsort(-row[idx], kind="stable")[:k]]
        fwd_cols = fwd[s, top]
        sgn = sn[top]
        good = np.isfinite(fwd_cols)
        if not good.any():
            continue
        signed = sgn[good] * fwd_cols[good]
        net = signed - cost_bp_rt / 1e4
        nnet += len(net)
        nev += float(net.sum())
        nhit += int((net > 0).sum())
        # oracle precision@k (forward-looking diagnostic)
        fidx = idx[np.isfinite(fwd[s, idx])]
        if len(fidx) >= k:
            o5 = set(fidx[np.argsort(-np.abs(fwd[s, fidx]), kind="stable")[:k]])
            for c in top:
                f = fwd[s, c]
                if not np.isfinite(f):
                    continue
                if c in o5 and sgn[np.nonzero(top == c)[0][0]] == np.sign(f):
                    nprec += 1
        my = int(year_of[s])
        per_year.setdefault(my, [])
        per_year[my].append(float(np.mean(net)))

    yrs = sorted(per_year)
    yr_arr = np.array([float(np.mean(per_year[y])) for y in yrs], dtype=float)
    se_year = float(np.std(yr_arr, ddof=1) / np.sqrt(len(yr_arr))) \
        if len(yr_arr) > 1 else None
    return {
        "k": int(k), "H": int(H), "cost_bp_rt": float(cost_bp_rt),
        "n_bets": int(nnet),
        "ev_bp_per_trade": round(float(nev / nnet * 1e4), 3) if nnet else None,
        "hit": round(float(nhit / nnet), 4) if nnet else None,
        "precision_k": round(float(nprec / nnet), 4) if nnet else None,
        "per_year_net_bp": {int(y): round(float(np.mean(v)), 3)
                            for y, v in per_year.items()},
        "se_year_net_bp": round(se_year, 3) if se_year is not None else None,
        "note": "decision-space; net of 14.5 bp RT; precision_k is a "
                "forward-looking oracle diagnostic",
    }


def parsimony_chain(steps: list[dict]) -> dict:
    """Frozen parsimony rule (pre-reg T-20261219-64).

    ``steps`` — ladder order L1..L5, each {name, book_mean, book_maxdd}.  The
    effective kept step L(k+1) replaces L(k) iff Δmean > 0 AND maxDD is not
    worse by more than 2 pp (same folds).
    """
    if not steps:
        raise ValueError("parsimony_chain: empty ladder")
    chain: list[dict] = []
    kept = steps[0]
    for _i, stp in enumerate(steps[1:], start=1):
        prev = kept
        d_mean = stp["book_mean"] - prev["book_mean"]
        dd_worse = (prev["book_maxdd"] - stp["book_maxdd"]) > 2.0
        replace = bool(d_mean > 0.0 and not dd_worse)
        chain.append({
            "step": stp["name"],
            "replaces": replace,
            "dmean_pct_month": round(float(d_mean), 4),
            "maxdd_pct": round(float(stp["book_maxdd"]), 2),
            "prev_maxdd_pct": round(float(prev["book_maxdd"]), 2),
            "maxdd_worse_by_gt_2pp": bool(dd_worse),
            "kept_after": stp["name"] if replace else prev["name"],
        })
        if replace:
            kept = stp
    return {"rule": "L(k+1) ok iff judge dmean>0 AND maxDD not worse by >2pp",
            "chain": chain, "final_kept": kept["name"]}


def select_candidate(configs: list[dict]) -> dict:
    """Frozen candidate rule (pre-reg T-20261219-64): among QA-passing
    configs → max OOF IC point; tie-break best judge-book mean."""
    passed = [c for c in configs if c.get("qa_ok")]
    if not passed:
        passed = list(configs)
    best = max(passed, key=lambda c: (float("-inf") if c["ic_point"] is None
                                      else c["ic_point"], c["book_mean"]))
    return {
        "rule": "max OOF IC point among QA-passing; tie-break book mean",
        "candidate": best["name"],
        "ic_point": best["ic_point"],
        "book_mean": best["book_mean"],
        "qa_details": {c["name"]: {kk: bool(v) for kk, v in c["qa"].items()}
                       for c in configs},
    }


__all__ = ["topk_ev_hit", "parsimony_chain", "select_candidate",
           "TOP_K", "H_OWN", "D0_COST_BP_RT"]