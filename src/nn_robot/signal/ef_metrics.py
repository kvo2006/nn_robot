"""EVENT-FOUNDRY E0 judge — ``ef_metrics`` (ADR-0034 / PLAN-20261215k §4).

The canonical, power-aware judge the whole EVENT-FOUNDRY sequence (E1–E6) runs
every score / channel / model through.  Everything here is **train-OOF** when a
``d`` with a ``seg`` column is passed and the caller selects the scope; the
module itself is scope-agnostic (it only needs ``family``/``month``/``d_ex``/
``R``/``cost_R``/``dyield``/``net_R`` columns).

Definitions (PLAN-20261215k §4, verbatim from the 2026-12-15 probes):

* :func:`book` — S6-exact monthly combined book from a per-row *score*:
  within ``(family, month)`` top-``cap`` by the score, pnl = ``(R - cost_R) *
  RISK * 100`` summed per family-month, families unioned (NaN→0).  ``month``
  is recomputed as ``d_ex.to_period('M')`` (S5/S6 convention).
* :func:`zfam` — within ``(family, month)`` z-score of an arbitrary column
  (used for the ``dyield`` blind rule and as score baseline).
* :func:`partial_rank_ic` — **SK metric**: mean over ``(family, month)`` cells
  (``n >= min_cell_n``) of the partial rank correlation of *score* vs
  ``net_R`` given ``dyield`` (regress both on [1, rank(dyield)] and correlate
  residuals).
* :func:`sk_stats` — SK point + month-block bootstrap CI95 (B=2000,
  seed 20261214) + within-cell placebo (B=200, seed 20261213).
  **SK PASS ⇔ point ≥ 0.10 ∧ CI LB > 0 ∧ placebo ≥ q99**.
* :func:`bk_stats` — **BK (secondary)**: delta of the X5 book vs blind
  (``zfam(dyield)``), month-block bootstrap CI95.  **BK PASS ⇔ Δ ≥ +0.30 ∧
  CI LB > 0** (MDE₈₀ = 0.720 on 48 months — power documentation, not a gate).
* :func:`power_tables` — null SD / MDE₈₀ / q99 of (Δ-book, partial-IC);
  B=600 seed 20261213 + control B=300 seed 20261215.
* :func:`sk_gate_power` — analytic power of the SK gate at IC 0.10/0.15/0.20
  (= 50/90/99 % with SE 0.040).
* :func:`oracle_and_caps` — oracle ranking book (blind gap) + cap-binding
  shares.
* :func:`skill_money_curve` — the skill→money table (60 reps, measured
  predictor partial-IC, seed 20261215) + exact-residual oracle rows.

Determinism: fixed ``numpy.random.RandomState`` seeds and draw order -> the
canon script ``scripts/diag/ef_s0_20261215.py`` is byte-reproducible (canon ==
RERUN).  CPU-only by design (no torch, no GPU — used by every wave).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

# --- frozen parameters (ADR-0034 / PLAN §4; do not change) -------------------
CAPS = {"M1a": 8, "M1b": 5}          # S6 allocator X5
CAPS_V0 = {"M1a": 10, "M1b": 10}     # S6 allocator V0 (anchor only)
RISK = 0.004
YIELD_BAND = (0.003, 0.20)
MIN_CELL_N = 6
MDE80_Z = 2.485                       # one-sided alpha 0.05, power 0.80

SK_GATE_POINT = 0.10
BK_GATE_DELTA = 0.30
BOOK_MD = 2.914                       # 9 %/quar / 3 = goal %/month

BOOT_B = 2000
BOOT_SEED = 20261214
PLACEBO_B = 200
PLACEBO_SEED = 20261213
POWER_B = 600
POWER_SEED = 20261213
POWER_CTRL_B = 300
POWER_CTRL_SEED = 20261215
SKILL_REPS = 60
SKILL_SEED = 20261215
SKILL_TARGETS = (0.05, 0.10, 0.15, 0.20, 0.30)
SKILL_LAMBDAS = (0.35, 0.70)


# ---------------------------------------------------------------------------
# data loading / prep
# ---------------------------------------------------------------------------
def load_events(path, band=YIELD_BAND):
    """Load an events parquet (or accept an in-memory frame) and prep columns.

    ``month`` is recomputed from ``d_ex.to_period('M')`` (S5/S6 convention, NOT
    the stored ``month`` column); ``net_R = R - cost_R``; cells outside the
    yield band are dropped (as in every probe / the S6 canon).
    """
    d = pd.read_parquet(path) if not isinstance(path, pd.DataFrame) else path
    d = d.reset_index(drop=True).copy()
    d["month"] = pd.to_datetime(d["d_ex"]).dt.to_period("M").astype(str)
    d["net_R"] = d["R"].astype(float) - d["cost_R"].astype(float)
    lo, hi = band
    d = d[(d["dyield"].astype(float) > lo) & (d["dyield"].astype(float) < hi)]
    return d.reset_index(drop=True)


# ---------------------------------------------------------------------------
# book / score primitives
# ---------------------------------------------------------------------------
def zfam(d, col, caps=CAPS):
    """Within (family, month) z-score of ``col`` (family index aligned)."""
    out = pd.Series(index=d.index, dtype=float)
    for fam in caps:
        idx = d.index[d["family"] == fam]
        s = d.loc[idx, col].astype(float)
        m = s.groupby(d.loc[idx, "month"]).transform("mean")
        sd = s.groupby(d.loc[idx, "month"]).transform("std") + 1e-9
        out.loc[idx] = (s - m) / sd
    return out.fillna(0.0)


def book(d, score, caps=CAPS, risk=RISK):
    """S6-exact monthly combined book (%/month) from a per-row score.

    Verbatim S5/S6: per family-month take the top-``cap`` events by ``score``
    (descending), pnl = sum(R - cost_R) * risk * 100; families union over their
    months (NaN -> 0).  ``month`` column must already be the canonical one.
    """
    x = d.assign(_s=np.asarray(score, dtype=float))
    parts = {}
    for fam, cap in caps.items():
        g = x[x["family"] == fam]
        rows = {}
        for m, gg in g.groupby("month"):
            k = min(cap, len(gg))
            idx = gg["_s"].to_numpy().argsort()[::-1][:k]
            rows[m] = float(np.nansum(gg["R"].to_numpy()[idx]
                                     - gg["cost_R"].to_numpy()[idx])) * risk * 100.0
        parts[fam] = pd.Series(rows)
    return pd.DataFrame(parts).fillna(0.0).sum(axis=1)


# ---------------------------------------------------------------------------
# SK: partial rank-IC and its gate statistics
# ---------------------------------------------------------------------------
def partial_rank_ic(d, score, min_n=MIN_CELL_N):
    """SK metric: mean over cells (n>=min_n) of partial rank corr(score|dyield,
    net_R|dyield).  Probes: ``probe_plan10_20261215.partial_ic`` verbatim.
    """
    x = d.assign(_s=np.asarray(score, dtype=float))
    vals = []
    for _, g in x.groupby(["family", "month"]):
        if len(g) < min_n or g["_s"].nunique() < 2 or g["net_R"].nunique() < 2:
            continue
        rs = g["_s"].rank(pct=True).to_numpy(float)
        ry = g["net_R"].rank(pct=True).to_numpy(float)
        rz = g["dyield"].rank(pct=True).to_numpy(float)
        Z = np.column_stack([np.ones(len(rz)), rz])
        rx = rs - Z @ np.linalg.lstsq(Z, rs, rcond=None)[0]
        ry2 = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
        if rx.std() < 1e-12 or ry2.std() < 1e-12:
            continue
        vals.append(float(np.corrcoef(rx, ry2)[0, 1]))
    return float(np.mean(vals)) if vals else 0.0


def _month_blocks(d, min_cell_n=MIN_CELL_N):
    """Cell indexers grouped by month (for block bootstrap)."""
    blocks: dict[str, list[np.ndarray]] = {}
    for (fam, month), g in d.groupby(["family", "month"]):
        if len(g) < min_cell_n:
            continue
        blocks.setdefault(str(month), []).append(g.index.to_numpy())
    order = sorted(blocks)
    return [np.concatenate(blocks[m]) for m in order]


def sk_stats(d, score, *, boot_b=BOOT_B, boot_seed=BOOT_SEED,
             placebo_b=PLACEBO_B, placebo_seed=PLACEBO_SEED,
             min_cell_n=MIN_CELL_N):
    """SK with month-block bootstrap CI95 + within-cell placebo.

    Bootstrap: resample DISTINCT months (blocks of their cells) with
    replacement, recompute the partial-IC mean over the cells of the sampled
    months.  Placebo: permute the score within (family, month) and recompute
    the SK (null distribution of the point estimate).
    """
    point = partial_rank_ic(d, score, min_n=min_cell_n)
    groups = [(str(k[1]), v.index.to_numpy())
              for k, v in d.groupby(["family", "month"]) if len(v) >= min_cell_n]
    months = sorted({m for m, _ in groups})
    cells = [g for _, g in groups]
    cel_month = [m for m, _ in groups]
    r = d.assign(_s=np.asarray(score, dtype=float))
    rng = np.random.RandomState(boot_seed)
    boot = []
    for _ in range(boot_b):
        picked = set(rng.choice(months, size=len(months), replace=True))
        idx = np.concatenate([c for c, m in zip(cells, cel_month) if m in picked])
        if len(idx) == 0:
            boot.append(point)
            continue
        boot.append(_partial_rank_ic_rows(r, idx, min_n=min_cell_n))
    boot = np.array(boot)
    ci = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]

    rng2 = np.random.RandomState(placebo_seed)
    null = []
    for _ in range(placebo_b):
        perm = r.groupby(["family", "month"])["_s"].transform(
            lambda s: rng2.permutation(s.to_numpy()))
        null.append(partial_rank_ic(r, perm.to_numpy(), min_n=min_cell_n))
    null = np.array(null)
    return {
        "point": float(point),
        "ci95": ci,
        "ci_lb_gt_0": bool(ci[0] > 0),
        "pass_point_ge": bool(point >= SK_GATE_POINT),
        "boot_b": int(boot_b),
        "boot_seed": int(boot_seed),
        "placebo": {
            "real": float(point),
            "q99": float(np.quantile(null, 0.99)),
            "pass_q99": bool(point >= float(np.quantile(null, 0.99))),
            "b": int(placebo_b),
            "seed": int(placebo_seed),
        },
        "n_cells": int(len(cells)),
        "n_months": int(len(months)),
        "min_cell_n": int(min_cell_n),
    }


def _partial_rank_ic_rows(x, idx, min_n=MIN_CELL_N):
    """partial_rank_ic on a pre-computed frame restricted to ``idx`` rows."""
    vals = []
    g = x.loc[idx]
    for _, gg in g.groupby(["family", "month"]):
        if len(gg) < min_n or gg["_s"].nunique() < 2 or gg["net_R"].nunique() < 2:
            continue
        rs = gg["_s"].rank(pct=True).to_numpy(float)
        ry = gg["net_R"].rank(pct=True).to_numpy(float)
        rz = gg["dyield"].rank(pct=True).to_numpy(float)
        Z = np.column_stack([np.ones(len(rz)), rz])
        rx = rs - Z @ np.linalg.lstsq(Z, rs, rcond=None)[0]
        ry2 = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
        if rx.std() < 1e-12 or ry2.std() < 1e-12:
            continue
        vals.append(float(np.corrcoef(rx, ry2)[0, 1]))
    return float(np.mean(vals)) if vals else 0.0


# ---------------------------------------------------------------------------
# BK: delta-book vs blind
# ---------------------------------------------------------------------------
def bk_stats(d, score, blind_col="dyield", *, caps=CAPS, risk=RISK,
             boot_b=BOOT_B, boot_seed=BOOT_SEED):
    """BK (secondary): Δ of the caps-book vs the blind ``zfam(dyield)`` book.

    Month-block bootstrap CI95 on the delta (resample months of the combined
    book, recompute both books, difference).
    """
    zy = zfam(d, blind_col, caps=caps)
    blind = book(d, zy, caps=caps, risk=risk)
    model = book(d, score, caps=caps, risk=risk)
    delta_ser = model - blind
    delta = float(delta_ser.mean())
    mm = delta_ser.index.to_numpy()
    rng = np.random.RandomState(boot_seed)
    repl_mean = []
    for _ in range(boot_b):
        pick = rng.choice(np.arange(len(mm)), size=len(mm), replace=True)
        repl_mean.append(float((model.to_numpy()[pick] - blind.to_numpy()[pick]).mean()))
    boot = np.array(repl_mean)
    ci = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
    return {
        "delta": round(delta, 4),
        "ci95": [round(ci[0], 4), round(ci[1], 4)],
        "ci_lb_gt_0": bool(ci[0] > 0),
        "pass_delta_ge": bool(delta >= BK_GATE_DELTA),
        "blind_mean": round(float(blind.mean()), 4),
        "model_mean": round(float(model.mean()), 4),
        "model_p5": round(float(model.quantile(0.05)), 4),
        "n_months": int(len(model)),
        "boot_b": int(boot_b),
        "boot_seed": int(boot_seed),
    }


# ---------------------------------------------------------------------------
# power tables (PLAN §0.2-0.4 probes: probe_recheck4 / probe_recheck2)
# ---------------------------------------------------------------------------
def _global_rank_pic(score, cs, ry, rz) -> float:
    """probe_recheck4 (primary power) variant: rank the score **globally** then
    take per-cell slices for the partial-when-ranked correlation.  This was the
    original primary-probe convention (STATE q99 **0.105**); the canonical SK
    gate metric (probe_plan10/recheck2/recheck3, and :func:`partial_rank_ic`)
    ranks **within cell** (q99 0.092).  SD/MDE are identical; only the tail
    percentile differs (documented, non-material for the gate)."""
    r = pd.Series(np.asarray(score, float)).rank(pct=True).to_numpy(float)
    out = []
    for idx in cs:
        a, b, z = r[idx], ry[idx], rz[idx]
        Z = np.column_stack([np.ones(len(z)), z])
        ra = a - Z @ np.linalg.lstsq(Z, a, rcond=None)[0]
        rb = b - Z @ np.linalg.lstsq(Z, b, rcond=None)[0]
        if ra.std() < 1e-12 or rb.std() < 1e-12:
            continue
        out.append(float(np.corrcoef(ra, rb)[0, 1]))
    return float(np.mean(out)) if out else 0.0


def _power_one(d, seed, b):
    """null SD / MDE80 / q99 of (Δ-book, partial-IC) — verbatim probe_recheck4
    statistics, gate-consistent within-cell partial IC as the canonical metric
    (plus the global-rank recheck4 variant for provenance)."""
    tr = d[d["seg"] == "train"].reset_index(drop=True)
    base_tr = float(book(tr, zfam(tr, "dyield")).mean())
    rng = np.random.RandomState(int(seed))
    nb, ni, nig = [], [], []
    x0 = tr.copy()
    x0["ry"] = x0.groupby(["family", "month"])["net_R"].rank(pct=True)
    x0["rz"] = x0.groupby(["family", "month"])["dyield"].rank(pct=True)
    cs = []
    for _, idx in x0.groupby(["family", "month"]).groups.items():
        if len(idx) >= MIN_CELL_N:
            cs.append(x0.index.get_indexer(idx))
    RY = x0["ry"].to_numpy(float)
    RZ = x0["rz"].to_numpy(float)
    for _ in range(int(b)):
        x = tr.copy()
        x["_p"] = x.groupby(["family", "month"])["dyield"].transform(
            lambda s: rng.permutation(s.to_numpy()))
        sc = zfam(x, "_p")
        nb.append(float(book(x, sc).mean()) - base_tr)
        ni.append(partial_rank_ic(x, sc.to_numpy()))
        nig.append(_global_rank_pic(sc.to_numpy(), cs, RY, RZ))
    nb = np.array(nb)
    ni = np.array(ni)
    nig = np.array(nig)
    return {
        "B": int(b),
        "seed": int(seed),
        "book_sd": round(float(np.std(nb, ddof=1)), 3),
        "book_mde80": round(float(MDE80_Z * np.std(nb, ddof=1)), 3),
        "book_q99_abs": round(float(np.quantile(np.abs(nb), 0.99)), 3),
        "ic_sd": round(float(np.std(ni, ddof=1)), 3),
        "ic_mde80": round(float(MDE80_Z * np.std(ni, ddof=1)), 3),
        "ic_q99_abs": round(float(np.quantile(np.abs(ni), 0.99)), 3),
        "ic_q99_recheck4_global_abs": round(float(np.quantile(np.abs(nig), 0.99)), 3),
    }


def power_tables(d, *, b=POWER_B, seed=POWER_SEED,
                 ctrl_b=POWER_CTRL_B, ctrl_seed=POWER_CTRL_SEED):
    """PLAN §0.2 power: primary B=600 seed 20261213 + control B=300
    seed 20261215."""
    return {
        "primary": _power_one(d, seed, b),
        "control": _power_one(d, ctrl_seed, ctrl_b),
    }


def sk_gate_power(se, gate_point=SK_GATE_POINT, effects=(0.10, 0.15, 0.20),
                  z=1.96):
    """Analytic power of the SK gate (point >= 0.10 ∧ CI LB > 0), normal
    approx with measurement SE ``se`` (from the IC null SD).

    Power = P(point >= max(gate_point, z*se)).  With SE 0.040 the CI-LB
    constraint (0.0784) is dominated by the point gate 0.10, giving ≈50 %
    at IC 0.10, ≈90 % at 0.15, ≈99 % at 0.20.
    """
    binding = max(gate_point, z * se)
    out = {}
    for e in effects:
        out[float(e)] = round(float(norm.cdf((e - binding) / se)), 4)
    return {str(k): v for k, v in out.items()}


# ---------------------------------------------------------------------------
# oracle + cap binding (PLAN §0.4: probe_plan9b / probe_plan10)
# ---------------------------------------------------------------------------
def oracle_and_caps(d, *, caps=CAPS, caps_v0=CAPS_V0):
    """Oracle book (perfect ranking by ``net_R`` within family-month) under the
    X5 caps + V0 anchor + cap-binding shares (PLAN §0.4)."""
    def _book_scored(df, col, cps):
        return book(df, zfam(df, col, caps=cps), caps=cps)

    out: dict = {}
    for name, df in (("train", d[d["seg"] == "train"]),
                     ("trainval", d)):
        if len(df) == 0:
            continue
        b = _book_scored(df, "dyield", caps)
        v0 = _book_scored(df, "dyield", caps_v0)
        o = _book_scored(df, "net_R", caps)
        out[name] = {
            "n_months": int(len(b)),
            "blind_mean": round(float(b.mean()), 3),
            "blind_p5": round(float(b.quantile(0.05)), 3),
            "v0_mean": round(float(v0.mean()), 3),
            "v0_p5": round(float(v0.quantile(0.05)), 3),
            "oracle_mean": round(float(o.mean()), 3),
            "oracle_gap": round(float(o.mean() - b.mean()), 3),
            "gap_to_goal_pct_month": round(BOOK_MD - float(b.mean()), 3),
        }
    tr = d[d["seg"] == "train"]
    out["cap_binding"] = {}
    for fam, cap in caps.items():
        n = tr[tr["family"] == fam].groupby("month").size()
        out["cap_binding"][fam] = {
            "mean_events_per_month": round(float(n.mean()), 2),
            "n_months": int(len(n)),
            "share_months_lt_cap": round(float((n < cap).mean()), 3),
            "mean_selected": round(float(np.minimum(n, cap).mean()), 2),
            "selected_share": round(
                float(np.minimum(n, cap).sum() / max(n.sum(), 1)), 3),
        }
    return out


# ---------------------------------------------------------------------------
# skill -> money (PLAN §0.3: probe_recheck3 + probe_plan11 exact residual)
# ---------------------------------------------------------------------------
def _residual_rank(d):
    """rank(net_R) resid on [1, rank(dyield)] within (family, month)."""
    x = d.copy()
    x["rz"] = x.groupby(["family", "month"])["dyield"].rank(pct=True)
    x["ry"] = x.groupby(["family", "month"])["net_R"].rank(pct=True)
    x["r_ry"] = np.nan
    for _, g in x.groupby(["family", "month"]):
        rz = g["rz"].to_numpy(float)
        ry = g["ry"].to_numpy(float)
        Z = np.column_stack([np.ones(len(rz)), rz])
        x.loc[g.index, "r_ry"] = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    return x


def _cells(x):
    out = []
    for _, idx in x.groupby(["family", "month"]).groups.items():
        if len(idx) >= MIN_CELL_N:
            out.append(x.index.get_indexer(idx))
    return out


def _pic_vec(vals, ry, rz, cs):
    """Mean partial rank corr of a vector ``vals`` vs ``ry`` given ``rz``."""
    v = pd.Series(np.asarray(vals, float))
    r = v.rank(pct=True).to_numpy(float)
    out = []
    for idx in cs:
        a, b, z = r[idx], ry[idx], rz[idx]
        Z = np.column_stack([np.ones(len(z)), z])
        ra = a - Z @ np.linalg.lstsq(Z, a, rcond=None)[0]
        rb = b - Z @ np.linalg.lstsq(Z, b, rcond=None)[0]
        if ra.std() < 1e-12 or rb.std() < 1e-12:
            continue
        out.append(float(np.corrcoef(ra, rb)[0, 1]))
    return float(np.mean(out))


def skill_money_curve(d, *, reps=SKILL_REPS, seed=SKILL_SEED,
                      targets=SKILL_TARGETS, lambdas=SKILL_LAMBDAS):
    """PLAN §0.3 skill→money table.  ``pred`` is a synthetic predictor:
    residual rank of ``net_R`` given ``dyield`` + gaussian noise with the
    weight calibrated so the *measured* partial-IC of the predictor hits the
    target (probe_recheck3 verbatim: 6 calibration draws, bisection 30 iters,
    60 MC reps per cell, seed 20261215).  Plus exact-residual oracle rows at
    λ = 0.70 / 1.50 (probe_plan11).
    """
    tr = _residual_rank(d[d["seg"] == "train"].copy())
    tv = _residual_rank(d.copy())
    zy_tr, zy_tv = zfam(tr, "dyield"), zfam(tv, "dyield")
    base = {"train": float(book(tr, zy_tr).mean()),
            "trainval": float(book(tv, zy_tv).mean())}

    C_TR, C_TV = _cells(tr), _cells(tv)
    RY_TR = tr["ry"].to_numpy(float)
    RY_TV = tv["ry"].to_numpy(float)
    RZ_TR = tr["rz"].to_numpy(float)
    RZ_TV = tv["rz"].to_numpy(float)
    RR_TR = tr["r_ry"].to_numpy(float)
    RR_TV = tv["r_ry"].to_numpy(float)
    S_R = float(np.std(RR_TR)) or 1.0

    rng = np.random.RandomState(int(seed))
    cal_eps = [rng.standard_normal(len(tr)) for _ in range(6)]
    cal = {}
    for target in targets:
        lo, hi = 0.0, 200.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            ics = [_pic_vec(RR_TR / S_R + mid * e, RY_TR, RZ_TR, C_TR)
                   for e in cal_eps]
            if float(np.mean(ics)) < target:
                hi = mid
            else:
                lo = mid
        cal[target] = 0.5 * (lo + hi)

    rows = []
    for target, c in cal.items():
        for lam in lambdas:
            dtr, dtv, ictr, ictv, icptr = [], [], [], [], []
            for _ in range(reps):
                e_tr = rng.standard_normal(len(tr))
                e_tv = rng.standard_normal(len(tv))
                p_tr = RR_TR / S_R + c * e_tr
                p_tv = RR_TV / S_R + c * e_tv
                mu, sd = float(p_tr.mean()), float(p_tr.std() + 1e-12)
                p_tr = (p_tr - mu) / sd
                p_tv = (p_tv - mu) / sd
                s_tr = zy_tr.to_numpy(float) + lam * p_tr
                s_tv = zy_tv.to_numpy(float) + lam * p_tv
                dtr.append(float(book(tr, s_tr).mean()))
                dtv.append(float(book(tv, s_tv).mean()))
                ictr.append(_pic_vec(s_tr, RY_TR, RZ_TR, C_TR))
                ictv.append(_pic_vec(s_tv, RY_TV, RZ_TV, C_TV))
                icptr.append(_pic_vec(p_tr, RY_TR, RZ_TR, C_TR))
            rows.append({
                "skill_target": float(target), "lam": float(lam),
                "pred_ic": round(float(np.mean(icptr)), 3),
                "ic_train": round(float(np.mean(ictr)), 3),
                "ic_trainval": round(float(np.mean(ictv)), 3),
                "dtrain": round(float(np.mean(dtr)) - base["train"], 3),
                "dtrain_se": round(float(np.std(dtr, ddof=1) / np.sqrt(reps)), 3),
                "dtrainval": round(float(np.mean(dtv)) - base["trainval"], 3),
                "dtrainval_se": round(float(np.std(dtv, ddof=1) / np.sqrt(reps)), 3),
            })
    # exact-residual oracle rows (PLAN §0.3): predictor = residual, no noise
    r_tr, r_tv = tr["r_ry"], tv["r_ry"]
    oracle = {}
    for lam in (0.70, 1.50):
        oracle[f"{lam:.2f}"] = {
            "train": round(float(book(tr, zy_tr + lam * r_tr).mean()) - base["train"], 3),
            "trainval": round(float(book(tv, zy_tv + lam * r_tv).mean()) - base["trainval"], 3),
        }
    return {
        "base_anchor": {k: round(v, 3) for k, v in base.items()},
        "reps": int(reps),
        "seed": int(seed),
        "noise_c": {f"{k:.2f}": round(float(v), 4) for k, v in cal.items()},
        "rows": rows,
        "exact_residual": oracle,
    }


__all__ = [
    "CAPS", "CAPS_V0", "RISK", "YIELD_BAND", "MIN_CELL_N", "MDE80_Z",
    "SK_GATE_POINT", "BK_GATE_DELTA", "BOOK_MD",
    "BOOT_B", "BOOT_SEED", "PLACEBO_B", "PLACEBO_SEED",
    "POWER_B", "POWER_SEED", "POWER_CTRL_B", "POWER_CTRL_SEED",
    "SKILL_REPS", "SKILL_SEED", "SKILL_TARGETS", "SKILL_LAMBDAS",
    "load_events", "zfam", "book", "partial_rank_ic", "sk_stats", "bk_stats",
    "power_tables", "sk_gate_power", "oracle_and_caps", "skill_money_curve",
]
