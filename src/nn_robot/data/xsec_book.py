"""F2 empirical net-book (PLAN-20261209f, wave F2, ``wip/ic-first``).

Pre-registration: ``docs/experiments/TRIALS.md`` T-20261209-04 -- the
component list + embedded signs + clusters + weighting rule (cluster
risk-parity via IPF on **train-active-day-only** covariance + a 0.35
tail-cap, equal within-cluster shares) and the OOF gate (all 5 bits
fail-closed) are FIXED before any run.  No search / refit on ``val``; weights
are train-only; ``test`` never enters a statistic.

The book is the weighted sum of 6 canonical quintile books
(:func:`xsec_eval.build_book`, the same path as S0/F1/F3):

    liquidity  {lowturn}                          (component #1, reference)
    calendar   {month_end}
    lottery    {maxret_20}
    volatility {low_vol}
    momentum   {res_mom, mom_12_1}

``B = sum_i w_i * book_i``;  ``gross_net = (B*r_next).sum(axis=1)``;
``turn_net = |d(B)|.sum(axis=1)``;  ``sum_turn = sum_i w_i*turn_i``.
The cost ladder is the direct monthly-sum count (:func:`xsec_ledger.monthly_ladder`)
at 7/5/3/2/1/0 bp; the gate base is 3 bp (shares TQBR, the F0/F1/F3 path).

The empirical OOF portfolio IR "IR_p" of the book at cost ``c`` is the net-IR
of the *monthly sums* (mean / std, ddof=1) on the segment mask -- exactly the
``net_IR_mo`` of the ladder.  The gate compares it against 0.70 (val),
against the lowturn-alone book (delta >= +0.35), and checks a month-block
bootstrap 95% LB of the mean monthly net profit > 0 (B=2000, seed 20261209).

Anti-overfit sleeve (report-only, N_trials=1 -> deflation N/A): a
sign-permutation placebo flips each of the 5 non-lowturn books with the SAME
fixed weights (200 slashes, seed 20261209) and reports p = P(null >= obs).

Guarantees (mirror S0/ledger): pure, deterministic (only bootstrap/placebo use
an RNG with fixed seeds), no network; ``test`` rows never enter a statistic
(only ``train``/``val`` masks are used; the CLI carries the audit bit).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from nn_robot.data.xsec_eval import (MIN_NAMES_FOR_STAT, XsecJudgeConfig,
                                     build_book, lowturn_signal)
from nn_robot.data.xsec_ledger import (SIGMA_MAX_PCT_MO, budget_audit,
                                       component_corr, daily_ic_series,
                                       ir_p, monthly_ladder)
from nn_robot.data.xsec_zoo import (SIGNAL_META, universes, yearly_net_ir,
                                    zoo_frames, zoo_signals)

DEFAULT_XSEC_F2_YAML = "configs/xsec_f2.yaml"

# --- PLAN-20261209f F2 constants (pre-reg T-20261209-04, checked by tests) --
LOWTURN_NAME = "lowturn"
NON_LOWTURN_NAMES: tuple[str, ...] = ("month_end", "maxret_20", "low_vol",
                                      "res_mom", "mom_12_1")
COMPONENT_NAMES: tuple[str, ...] = (LOWTURN_NAME,) + NON_LOWTURN_NAMES
CLUSTER_ORDER: tuple[str, ...] = ("liquidity", "calendar", "lottery",
                                  "volatility", "momentum")
DEFAULT_CLUSTERS: dict[str, tuple[str, ...]] = {
    "liquidity": ("lowturn",),
    "calendar": ("month_end",),
    "lottery": ("maxret_20",),
    "volatility": ("low_vol",),
    "momentum": ("res_mom", "mom_12_1"),
}
TAIL_CAP = 0.35          # component weight cap (excess redistributed)
N_BOOK_COMPONENTS = 6


class F2Config(BaseModel):
    """F2 net-book config (``configs/xsec_f2.yaml``, section ``xsec_f2``).

    All pre-reg knobs live here; a bare config is a valid test config.  The
    gate base is ``gate_cost_bp`` (3 bp); ``costs_bp`` drives the reported
    ladder.
    """

    panel: str = "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
    hold: int = Field(default=5, ge=1)
    cost_one_way: float = Field(default=0.0007, gt=0.0)   # passport basis (report)
    min_names_per_day: int = Field(default=40, ge=2)
    min_names_for_stat: int = Field(default=MIN_NAMES_FOR_STAT, ge=2)
    side_frac: float = Field(default=0.20, gt=0.0, lt=0.5)
    value_window: int = Field(default=20, ge=2)
    value_min_periods: int = Field(default=12, ge=1)
    tier: str = Field(default="liquid",
                      pattern="^(liquid|nonexc|all)$")
    costs_bp: tuple[float, ...] = (7.0, 5.0, 3.0, 2.0, 1.0, 0.0)

    # --- F2 gate (PLAN §5; pre-reg T-20261209-04) -------------------------
    gate_cost_bp: float = Field(default=3.0, gt=0.0)
    gate_ir_p: float = Field(default=0.70, gt=0.0)
    gate_delta_lowturn: float = Field(default=0.35, ge=0.0)
    turn_ratio_max: float = Field(default=0.80, gt=0.0, lt=1.0)

    # --- weighting (train-only covariance, OOF weights) --------------------
    tail_cap: float = Field(default=TAIL_CAP, gt=0.0, lt=1.0)
    tail_cap_max_passes: int = Field(default=10, ge=1)
    ipf_max_iter: int = Field(default=1000, ge=1)
    ipf_tol: float = Field(default=1e-12, gt=0.0)

    # --- bootstrap (gate bit 4) + placebo (report-only) --------------------
    bootstrap_b: int = Field(default=2000, ge=2)
    bootstrap_q: float = Field(default=0.05, gt=0.0, lt=0.5)
    bootstrap_seed: int = Field(default=20261209, ge=0)
    placebo_n: int = Field(default=200, ge=1)
    placebo_seed: int = Field(default=20261209, ge=0)

    # --- target/budget (report-only) ---------------------------------------
    target_ir_p: float = Field(default=0.822, gt=0.0)
    sigma_max_pct_mo: float = Field(default=SIGMA_MAX_PCT_MO, gt=0.0)

    @classmethod
    def from_yaml(cls, path: Any = None) -> "F2Config":
        import yaml

        cfg_path = Path(path if path is not None else DEFAULT_XSEC_F2_YAML)
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "xsec_f2" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'xsec_f2' key")
        return cls.model_validate(raw["xsec_f2"])


def clusters_of(cfg: F2Config) -> dict[str, tuple[str, ...]]:
    """Ordered cluster -> components (fixed pre-reg mapping)."""
    return {cl: tuple(DEFAULT_CLUSTERS[cl]) for cl in CLUSTER_ORDER}


def f2_signals(frames: dict[str, Any], cfg: F2Config) -> dict[str, pd.DataFrame]:
    """The 6 fixed book signals as wide ``[day x secid]`` frames.

    ``lowturn`` comes from the judge (component #1, reference), the other five
    from the zoo (signs embedded by mechanism, never flipped -- pre-reg).
    """
    zoo = zoo_signals(frames)
    sigs: dict[str, pd.DataFrame] = {
        LOWTURN_NAME: lowturn_signal(frames["value"], cfg.value_window,
                                     cfg.value_min_periods),
    }
    for name in NON_LOWTURN_NAMES:
        sigs[name] = zoo[name]
    return sigs


def component_books(signals: Mapping[str, pd.DataFrame],
                    el: pd.DataFrame, active: pd.Series,
                    hold: int, side: float) -> dict[str, pd.DataFrame]:
    """Canonical quintile book per component (S0/F1/F3 path, 1-в-1)."""
    return {name: build_book(sig, el, active, hold=hold, side=side)
            for name, sig in signals.items()}


def cluster_books(books: Mapping[str, pd.DataFrame],
                  clusters: Mapping[str, Sequence[str]]) -> dict[str, pd.DataFrame]:
    """Equal-weight cluster book: elementwise mean of its component books.

    A cluster book stays a **per-(day, secid) weight** DataFrame (the same
    columns as the component books), so the cluster P&L below is the true
    cross-sectional dot product ``(book_c * r_next).sum(axis=1)``.
    """
    out: dict[str, pd.DataFrame] = {}
    for cl, names in clusters.items():
        acc = None
        for n in names:
            acc = books[n] if acc is None else acc + books[n]
        out[cl] = acc / len(names)
    return out


def cluster_pnl(cluster_books_m: Mapping[str, pd.DataFrame],
                r_next: pd.DataFrame) -> dict[str, pd.Series]:
    """Daily cluster P&L: ``(book_c * r_next).sum(axis=1)`` (PLAN §5).

    The book is a per-(day, secid) weight DataFrame, so the product with
    ``r_next`` aligns on both axes (a plain elementwise DataFrame product) --
    never a row-broadcast of a column-averaged Series.
    """
    return {cl: (bk * r_next).sum(axis=1)
            for cl, bk in cluster_books_m.items()}


def cluster_cov(pnl: Mapping[str, pd.Series], keep_days: pd.Series
                ) -> tuple[np.ndarray | None, list[str], dict[str, Any]]:
    """Covariance of cluster daily P&L on the kept days (train-active only).

    Returns ``(cov, names, meta)``; ``cov`` is None when fewer than 2 kept
    days or a non-finite covariance (the caller falls back to equal cluster
    weights -- pre-reg).
    """
    names = list(pnl)
    frame = pd.concat({k: pnl[k] for k in names}, axis=1)
    m = keep_days.reindex(frame.index).fillna(False).astype(bool)
    sub = frame[m].dropna(how="any")
    n_days = len(sub)
    if n_days < 2:
        return None, names, {"n_days": n_days,
                             "note": "<2 train-active days -> fallback"}
    cov = np.cov(sub.to_numpy(float), rowvar=False)
    if not np.all(np.isfinite(cov)):
        return None, names, {"n_days": n_days,
                             "note": "non-finite cluster covariance on train -> fallback"}
    return cov, names, {"n_days": n_days,
                        "note": "np.cov (ddof=1), train-active days only"}


def ipf_risk_parity(cov: np.ndarray, max_iter: int, tol: float
                    ) -> tuple[np.ndarray | None, bool]:
    """IPF risk parity: equal risk contributions (pre-reg, deterministic).

    ``w_{i} <- w_{i} * mean(rc)/rc_{i}`` renormalized, ``rc = w * (C w)``
    (Chaves-Hsu-Li IPF).  Returns ``(None, False)`` on degenerate input
    (non-finite / non-positive risk contribution -> caller falls back).
    """
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    if n == 1:
        return np.array([1.0]), True
    w = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        cv = cov @ w
        rc = w * cv
        if not (np.all(np.isfinite(rc)) and np.all(rc > 0)):
            return None, False
        target = float(rc.mean())
        w_new = w * (target / rc)
        s = float(w_new.sum())
        if not np.isfinite(s) or s <= 0.0:
            return None, False
        w_new = w_new / s
        if float(np.max(np.abs(w_new - w))) <= tol:
            return w_new, True
        w = w_new
    return w, False   # reached max_iter without tol; usable, note in report


def tail_cap_weights(weights: Mapping[str, float], cap: float,
                     max_passes: int) -> tuple[dict[str, float], dict[str, Any]]:
    """Component weight cap ``cap``; excess redistributed to non-capped.

    Deterministic loop (<= ``max_passes`` rounds).  A component that has reached
    ``cap`` never receives further redistribution (its weight stays exactly at
    ``cap``), so the loop terminates in at most ``n_capped_total`` rounds; when
    every component is capped (``sum <= n*cap``) the residual stays unspread.
    Reports the capped names and the number of redistribution passes.
    """
    names = list(weights)
    w = np.array([float(weights[n]) for n in names], dtype=float)
    capped = np.zeros(len(names), dtype=bool)
    passes = 0
    max_passes = max(int(max_passes), 1)
    while True:
        over = (w > cap) & ~capped
        if not over.any():
            break
        capped = capped | over
        excess = float((w[over] - cap).sum())
        w[over] = cap
        keep = ~capped
        base = float(w[keep].sum()) if keep.any() else 0.0
        if not keep.any() or base <= 0.0 or not np.isfinite(base):
            break            # degenerate: everything capped -> leave as-is
        w[keep] = w[keep] + excess * (w[keep] / base)
        passes += 1
        if passes >= max_passes:
            break
    out = {n: float(v) for n, v in zip(names, w)}
    caps = [n for n, v in zip(names, w) if v >= cap - 1e-9]
    return out, {"capped": caps, "passes": passes}


def book_weights(cfg: F2Config, pnl: Mapping[str, pd.Series],
                 keep_days: pd.Series) -> dict[str, Any]:
    """Full pre-reg weighting: cluster IPF risk-parity + tail-cap (train-only).

    ``keep_days`` must mask **train-active** days (the only place the cluster
    covariance is measured).  Falls back to equal cluster weights on a
    degenerate covariance (documented, deterministic).
    """
    clusters = clusters_of(cfg)
    names = list(clusters)
    cov, cnames, cov_meta = cluster_cov(pnl, keep_days)
    wc: np.ndarray | None = None
    fallback: str | None = None
    converged: bool | None = None
    if cov is None:
        fallback = "equal_cluster_weights (degenerate covariance on train)"
        wc = np.full(len(names), 1.0 / len(names))
    else:
        w, conv = ipf_risk_parity(cov, cfg.ipf_max_iter, cfg.ipf_tol)
        if w is None:
            # transparency: record why the pre-reg IPF did not produce weights
            # (so A2 can distinguish a genuine non-convergence from a bug).
            diag = np.sqrt(np.clip(np.diag(cov), 0.0, None))
            with np.errstate(all="ignore"):
                corr = cov / np.outer(diag, diag)
            cov_meta = dict(cov_meta)
            cov_meta["ipf_reason"] = (
                "plain IPF risk-parity hits a non-positive risk contribution; "
                "min off-diag corr = %.3f, min eigval = %.2e "
                "(equal-cluster fallback, pre-reg)" % (
                    float(np.nanmin(np.where(np.eye(len(corr), dtype=bool),
                                             0.0, corr))) if len(corr) > 1
                    else 0.0,
                    float(np.linalg.eigvalsh(cov).min())))
            fallback = "equal_cluster_weights (IPF degenerate on train)"
            wc = np.full(len(names), 1.0 / len(names))
        else:
            wc = w
            converged = bool(conv)
    comp_w: dict[str, float] = {}
    cl_w: dict[str, float] = {}
    for cl, v in zip(names, wc):
        members = list(clusters[cl])
        cl_w[cl] = float(v)
        for m in members:
            comp_w[m] = float(v) / len(members)
    comp_w, cap_meta = tail_cap_weights(comp_w, cfg.tail_cap,
                                        cfg.tail_cap_max_passes)
    return {
        "components": comp_w,
        "cluster_weights": cl_w,
        "cluster_names": names,
        "cov_meta": cov_meta,
        "fallback": fallback,
        "ipf_converged": converged,
        "tail_cap": cap_meta,
        "n_components": len(comp_w),
    }


def assemble_book(books: Mapping[str, pd.DataFrame],
                  weights: Mapping[str, float],
                  r_next: pd.DataFrame) -> dict[str, Any]:
    """Net book ``B = sum_i w_i*book_i`` + gross/turn/turn-sum series."""
    B: pd.DataFrame | None = None
    for n, w in weights.items():
        bi = books[n] * w
        B = bi if B is None else B + bi
    assert B is not None
    gross_net = (B * r_next).sum(axis=1)
    turn_net = (B - B.shift(1)).abs().sum(axis=1)
    sum_turn: pd.Series | None = None
    for n, w in weights.items():
        tn = (books[n] - books[n].shift(1)).abs().sum(axis=1)
        sum_turn = w * tn if sum_turn is None else sum_turn + w * tn
    assert sum_turn is not None
    return {"B": B, "gross_net": gross_net, "turn_net": turn_net,
            "sum_turn": sum_turn}


def turn_ratio(turn_net: pd.Series, sum_turn: pd.Series,
               mask: pd.Series) -> float | None:
    """``sum(turn_net)/sum(sum_turn)`` over the masked (active) days.

    Pre-reg bit 1: ``turn_net/sum_turn <= 0.8`` per segment, where both sums are
    over the segment's actually-active days.
    """
    m = mask.reindex(turn_net.index).fillna(False).astype(bool)
    a = float(turn_net[m].sum())
    b = float(sum_turn[m].sum())
    return (a / b) if b > 0 else None


def net_monthly_series(gross: pd.Series, turn: pd.Series, months: pd.Series,
                       mask: pd.Series, cost_bp: float) -> pd.Series:
    """Direct monthly net sums at ``cost_bp`` (same convention as the ladder).

    ``months`` is a day-indexed PeriodIndex Series; ``mask`` is a day-indexed
    boolean Series (train/val only).  ``test`` never enters.
    """
    m = mask.reindex(gross.index).fillna(False).astype(bool)
    g = gross[m]
    t = turn[m]
    mm = months.reindex(g.index)
    g_mo = g.groupby(mm).sum()
    t_mo = t.groupby(mm).sum()
    return g_mo - (cost_bp / 1e4) * t_mo


def net_ir_from_monthly(net_mo: pd.Series) -> dict[str, Any]:
    """``(mean, sigma, net_IR_mo)`` of monthly sums (ddof=1), ladder convention."""
    n = int(len(net_mo))
    sd = float(net_mo.std(ddof=1)) if n >= 2 else 0.0
    return {
        "n_months": n,
        "net_pct_mo": round(100 * float(net_mo.mean()), 4) if n else None,
        "sigma_pct_mo": round(100 * sd, 4) if n >= 2 else None,
        "net_IR_mo": (round(float(net_mo.mean()) / sd, 4)
                      if n >= 2 and sd > 0 else None),
    }


def month_block_bootstrap(net_mo: pd.Series, B: int, q: float,
                          seed: int) -> dict[str, Any]:
    """Month-block bootstrap (calendar months, with replacement), gate bit 4.

    Resamples the monthly net-profit series and reports the ``q``-quantile
    (95% LB) of the *mean monthly net profit*.  ``lb_gt_0`` is the gate bit.
    Deterministic (``seed`` fixed).
    """
    vals = net_mo.to_numpy(float)
    n = int(len(vals))
    if n < 2:
        return {"n_months": n, "B": B, "q": q, "seed": seed, "mean": None,
                "lb": None, "lb_gt_0": False,
                "note": "<2 months -> no CI (fail-closed)"}
    rng = np.random.default_rng(seed)
    means = np.empty(B, dtype=float)
    for b in range(B):
        ix = rng.integers(0, n, size=n)
        means[b] = float(vals[ix].mean())
    lb = float(np.quantile(means, q))
    return {
        "n_months": n, "B": B, "q": q, "seed": seed,
        "mean_pct": round(100 * float(vals.mean()), 4),
        "lb_pct": round(100 * lb, 4),
        "median_pct": round(100 * float(np.median(means)), 4),
        "p95_pct": round(100 * float(np.quantile(means, 1.0 - q)), 4),
        "lb_gt_0": bool(lb > 0),
        "note": "mean of resampled calendar-month net profits (raw %), B-final",
    }


def sign_placebo(books: Mapping[str, pd.DataFrame],
                 weights: Mapping[str, float], r_next: pd.DataFrame,
                 months: pd.Series, mask: pd.Series, cost_bp: float,
                 n_iters: int, seed: int,
                 observed_ir_p: float | None) -> dict[str, Any]:
    """Report-only placebo: flip each of the 5 non-lowturn books, fixed weights.

    Each of the ``n_iters`` slashes independently signs ``+-1`` each non-lowturn
    book, keeps the pre-reg weights, and recomputes the OOF ``IR_p`` on the
    ``mask`` (val).  ``p_null_ge_observed`` = P(null IR_p >= observed).
    """
    flip = [n for n in books if n != LOWTURN_NAME]
    rng = np.random.default_rng(seed)
    signs_pool = np.array([-1.0, 1.0])
    irs = np.full(n_iters, np.nan, dtype=float)
    for it in range(n_iters):
        signs = {n: float(rng.choice(signs_pool)) for n in flip}
        B: pd.DataFrame | None = None
        for n, w in weights.items():
            bi = books[n]
            if n in signs:
                bi = bi * signs[n]
            B = bi * w if B is None else B + bi * w
        assert B is not None
        g = (B * r_next).sum(axis=1)
        t = (B - B.shift(1)).abs().sum(axis=1)
        ns = net_monthly_series(g, t, months, mask, cost_bp)
        ir = net_ir_from_monthly(ns)["net_IR_mo"]
        irs[it] = float(ir) if ir is not None else np.nan
    valid = irs[np.isfinite(irs)]
    n_valid = int(len(valid))
    p = float(np.mean(valid >= observed_ir_p)) if n_valid and observed_ir_p is not None else None
    mean_null = float(valid.mean()) if n_valid else None
    return {
        "n_iters": n_iters, "n_valid": n_valid, "seed": seed,
        "cost_bp": cost_bp, "flipped": flip,
        "observed_ir_p": (round(float(observed_ir_p), 4)
                          if observed_ir_p is not None else None),
        "mean_null_ir_p": round(mean_null, 4) if mean_null is not None else None,
        "median_null_ir_p": (round(float(np.median(valid)), 4)
                             if n_valid else None),
        "q05_null_ir_p": (round(float(np.quantile(valid, 0.05)), 4)
                          if n_valid else None),
        "p_null_ge_observed": (round(p, 4) if p is not None else None),
        "pct_null_ge_observed": (round(100.0 * p, 2)
                                 if p is not None else None),
        "note": ("report-only (N_trials=1 -> deflated PBO N/A); flips the 5 "
                 "non-lowturn books with the fixed pre-reg weights"),
    }


def f2_verdict(cfg: F2Config, ir_p_val: float | None) -> str:
    """Pre-reg verdict bands (PLAN-20261209f §5 / §8, T-20261209-04).

    PASS only when every gate bit holds (caller guarantees; the standalone
    function maps the IR_p band).  ``ir_p_val`` is the empirical OOF IR_p of
    the book at ``gate_cost_bp`` on ``val``.
    """
    if ir_p_val is not None and ir_p_val >= 0.55:
        return ("PARTIAL 0.55-0.70 -> R3 second tranche (breadth), "
                "then rerun F2")
    return ("FAIL <0.55 -> R3 (breadth across classes/events) is the "
            "only handle; R1-netting exhausted by measurement")


def f2_gate(cfg: F2Config, ladders: Mapping[str, dict[str, Any]],
            low_ladders: Mapping[str, dict[str, Any]],
            turn_ratios: Mapping[str, float | None],
            boot: Mapping[str, Any]) -> dict[str, Any]:
    """The 5 OOF gate bits + verdict (fail-closed, pre-reg T-20261209-04).

    ``ladders``/``low_ladders`` are per-segment ``monthly_ladder`` dicts; the
    gate IR uses ``gate_cost_bp`` (default 3 bp).  Any missing quantity flips
    the corresponding bit to False (never a silent PASS).
    """
    gate_key = f"{cfg.gate_cost_bp:g}bp"
    ir_p_train = ladders["train"]["costs"][gate_key]["net_IR_mo"]
    ir_p_val = ladders["val"]["costs"][gate_key]["net_IR_mo"]
    low_ir_p_val = low_ladders["val"]["costs"][gate_key]["net_IR_mo"]
    delta_lowturn = (round(float(ir_p_val) - float(low_ir_p_val), 4)
                     if ir_p_val is not None and low_ir_p_val is not None
                     else None)
    gate_bits = {
        "turn_ratio_train_le_080": (turn_ratios["train"] is not None
                                    and turn_ratios["train"]
                                    <= cfg.turn_ratio_max),
        "turn_ratio_val_le_080": (turn_ratios["val"] is not None
                                  and turn_ratios["val"] <= cfg.turn_ratio_max),
        "ir_p_val_ge_070": (ir_p_val is not None
                            and ir_p_val >= cfg.gate_ir_p),
        "delta_lowturn_ge_035": (delta_lowturn is not None
                                 and delta_lowturn >= cfg.gate_delta_lowturn),
        "ci_lb_gt_0": bool(boot["lb_gt_0"]),
    }
    gate_pass = bool(all(gate_bits.values()))
    return {
        "gate_bits": gate_bits,
        "gate_pass": gate_pass,
        "ir_p_train@3bp": ir_p_train,
        "ir_p_val@3bp": ir_p_val,
        "lowturn_alone_ir_p_val@3bp": low_ir_p_val,
        "delta_lowturn": delta_lowturn,
        "turn_ratio": dict(turn_ratios),
        "bootstrap": dict(boot),
        "verdict": "PASS -> F4 (GPU cost-aware ranker + era-adversarial)"
        if gate_pass else f2_verdict(cfg, ir_p_val),
    }


def f2_compute(cfg: F2Config, frames: dict[str, Any] | None = None,
               tier: dict[str, Any] | None = None) -> dict[str, Any]:
    """Pure F2 net-book measurement (train+val only; test never enters).

    ``frames``/``tier`` are optional (computed from the frozen panel when
    omitted).  Returns the full data payload, including the 5 gate bits
    (fail-closed) and the pre-reg verdict.
    """
    if frames is None:
        judge_cfg = XsecJudgeConfig(panel=cfg.panel,
                                    min_names_per_day=cfg.min_names_per_day)
        frames = zoo_frames(cfg.panel, judge_cfg)
    if tier is None:
        tier = universes(frames)[cfg.tier]
    el, active = tier["el"], tier["active"]

    # --- 1. signals + component books (fixed pre-reg list) ------------------
    signals = f2_signals(frames, cfg)
    books = component_books(signals, el, active, cfg.hold, cfg.side_frac)

    # --- 2. weights: cluster IPF risk-parity, covariance on train-active only
    clusters = clusters_of(cfg)
    cl_books = cluster_books(books, clusters)
    pnl = cluster_pnl(cl_books, frames["r_next"])
    keep_train = (frames["seg"] == "train") & active
    wmeta = book_weights(cfg, pnl, keep_train)
    weights = wmeta["components"]

    # --- 3. net book + series ----------------------------------------------
    assem = assemble_book(books, weights, frames["r_next"])
    gross_net, turn_net, sum_turn = (assem["gross_net"], assem["turn_net"],
                                     assem["sum_turn"])

    # --- 4. per-segment ladders + turn ratios -------------------------------
    ladders: dict[str, Any] = {}
    turn_ratios: dict[str, Any] = {}
    for seg in ("train", "val"):
        m = (frames["seg"] == seg) & active
        ladders[seg] = monthly_ladder(gross_net, turn_net, frames["months"],
                                      m, cfg.costs_bp)
        turn_ratios[seg] = turn_ratio(turn_net, sum_turn, m)

    # --- 5. component passports (report-only, full ladder) ------------------
    comp_pass: dict[str, Any] = {}
    for name in COMPONENT_NAMES:
        bi = books[name]
        gi = (bi * frames["r_next"]).sum(axis=1)
        ti = (bi - bi.shift(1)).abs().sum(axis=1)
        lad: dict[str, Any] = {}
        for seg in ("train", "val"):
            m = (frames["seg"] == seg) & active
            lad[seg] = monthly_ladder(gi, ti, frames["months"], m, cfg.costs_bp)
        if name == LOWTURN_NAME:
            mech = "low-turnover premium: -z20(ln(value)) (judge component #1)"
        else:
            mech = SIGNAL_META[name]["mechanism"]
        comp_pass[name] = {"mechanism": mech,
                           "cluster": next(cl for cl, members in clusters.items()
                                           if name in members),
                           "ladder": lad}

    # --- 6. lowturn-alone book (the gate-delta reference) -------------------
    low_book = books[LOWTURN_NAME]
    low_gross = (low_book * frames["r_next"]).sum(axis=1)
    low_turn = (low_book - low_book.shift(1)).abs().sum(axis=1)
    low_ladders: dict[str, Any] = {}
    for seg in ("train", "val"):
        m = (frames["seg"] == seg) & active
        low_ladders[seg] = monthly_ladder(low_gross, low_turn, frames["months"],
                                          m, cfg.costs_bp)

    # --- 7. gate quantities (placebo needs ir_p_val) ------------------------
    gate_key = f"{cfg.gate_cost_bp:g}bp"
    ir_p_val = ladders["val"]["costs"][gate_key]["net_IR_mo"]

    m_val = (frames["seg"] == "val") & active
    net_mo_val = net_monthly_series(gross_net, turn_net, frames["months"],
                                    m_val, cfg.gate_cost_bp)
    boot = month_block_bootstrap(net_mo_val, cfg.bootstrap_b, cfg.bootstrap_q,
                                 cfg.bootstrap_seed)
    placebo = sign_placebo(books, weights, frames["r_next"], frames["months"],
                           m_val, cfg.gate_cost_bp, cfg.placebo_n,
                           cfg.placebo_seed, ir_p_val)

    # --- 8. rho-bar (6 daily rank-IC), projection, budget (report-only) -----
    ic_series = {
        name: daily_ic_series(signals[name], frames["r_next"], el,
                              (frames["seg"] != "test") & active,
                              min_names=cfg.min_names_for_stat)
        for name in COMPONENT_NAMES}
    ic_in = {k: v for k, v in ic_series.items() if len(v) > 0}
    if ic_in:
        corr = component_corr(ic_in)
    else:
        corr = {"names": [], "matrix": [], "rho_bar": None,
                "n_common_days": 0,
                "note": "no common days across signals -> rho_bar unavailable"}
    rho_bar = corr.get("rho_bar")
    rho_used = rho_bar if rho_bar is not None else 0.10
    ir_vals = [comp_pass[n]["ladder"]["val"]["costs"][gate_key]["net_IR_mo"]
               for n in COMPONENT_NAMES]
    ir_vals_f = [float(v) if v is not None else 0.0 for v in ir_vals]
    avg_ir_val = float(np.mean(ir_vals_f)) if ir_vals_f else None
    projection = {
        "n": N_BOOK_COMPONENTS, "rho_bar_used": rho_used,
        "avg_net_ir_val": round(avg_ir_val, 4) if avg_ir_val is not None else None,
        "ir_p_projected": round(ir_p(avg_ir_val, N_BOOK_COMPONENTS, rho_used), 4)
                          if avg_ir_val is not None else None,
        "note": "report-only: ir_p(avg net IR_c @3bp val, n=6, rho_bar)",
    }
    audit = budget_audit(ir_vals_f, N_BOOK_COMPONENTS, rho_used,
                         cfg.sigma_max_pct_mo, cfg.target_ir_p)

    yearly: dict[str, Any] = {}
    for seg in ("train", "val"):
        m = (frames["seg"] == seg) & active
        yearly[seg] = yearly_net_ir(gross_net, turn_net, frames["months"], m,
                                    cfg.gate_cost_bp)

    # --- 9. gate bits + verdict (fail-closed, pure f2_gate) -----------------
    gate = f2_gate(cfg, ladders, low_ladders, turn_ratios, boot)

    net_mo_series: dict[str, Any] = {}
    for seg in ("train", "val"):
        m = (frames["seg"] == seg) & active
        ns = net_monthly_series(gross_net, turn_net, frames["months"],
                                m, cfg.gate_cost_bp)
        net_mo_series[seg] = [
            {"month": str(ts), "net_pct": round(100 * float(v), 4)}
            for ts, v in ns.items()]

    return {
        "report_kind": "xsec-book-F2",
        "panel": cfg.panel, "hold": cfg.hold, "tier": cfg.tier,
        "side_frac": cfg.side_frac, "cost_one_way": cfg.cost_one_way,
        "costs_bp": [float(c) for c in cfg.costs_bp],
        "gate_cost_bp": cfg.gate_cost_bp,
        "components": list(COMPONENT_NAMES),
        "clusters": {k: list(v) for k, v in clusters.items()},
        "n_components": N_BOOK_COMPONENTS,
        "weights": wmeta,
        "component_passports": comp_pass,
        "book": {
            "ladder": ladders,
            "turn_ratio": turn_ratios,
            "monthly_net_pct_at_gate": net_mo_series,
            "yearly_net_ir_at_gate": yearly,
        },
        "lowturn_alone": low_ladders,
        "gate": gate,
        "placebo": placebo,
        "corr_matrix": corr,
        "rho_bar_measured": rho_bar,
        "projection": projection,
        "budget_audit": audit,
        "n_test_days_read_but_never_used": int(frames["n_test_days"]),
    }
