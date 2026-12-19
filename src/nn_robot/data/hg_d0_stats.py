"""D0 «Диагностика данных и постановки» — PLAN-20261219s (pre-reg T-20261219-61).

Diagnostics on the canonical G0/G1 **hourly** object (40u, 2019-01-03…2025-04-23,
`test` ≥ 2025-04-24 is NEVER read — asserted by the panel builder).  No models and
no gates: the wave ends with a report and always proceeds to D1.  Metrics are in the
decision space (net EV/trade, hit rate, book); mean IC is diagnostics only.

Parts (pre-reg T-20261219-61):

* :func:`variance_decomposition` — sequential variance decomposition of hourly own-
  bar returns (market EW slot level -> sector -> name -> time-of-day -> idio), with
  residual-market correlation and SD ratios + :func:`overnight_share`.
* :func:`power_requirement` — B1: ``E[R_net]`` per trade needed for 3 %/мес at the
  base-comp turnover/risk, and the multiplier over the base EV.
* :func:`hourly_hold_oracle` / judge-oracle (runner) — B2: lookahead-intentional
  upper bounds (top-k hold over forward H own bars, net of 14.5 bp RT).
* :func:`event_study` — C: conditional structure map over PIT buckets (|ret1h| decile,
  volume-z, hour-of-day, overnight gap, 20-bar vol, liquidity, weekday, dividend
  window, expiration window, market regime) on forward own-H net returns, with
  year-block SE and year stability; candidate-zone rule is diagnostics only (not a
  gate).
* :func:`sensitivity_scores` — D: synthetic scores where mean IC is near zero but
  top-k EV is large (D1) and where mean IC > 0 but top-k sees a random upper tail
  (D2).  The judge books are run by the runner (plan+guards, allow=both, 7′).

Determinism: no RNG except the seeded D-part splines; ``kind='stable'`` sorts; canon
== RERUN.  Static 6-group sector map for the 40u (diagnostic covariate, public MOEX
blue-chip classification, not a tradable fact).

Baseline numbers referenced by the runner (from the frozen G0 canon
``reports/hg-g0-20261218.json``), NOT re-derived here: comp +0.074/−16.17, empty
46.3 %, 9.86 trades/мес, cost 0.25 %/мес.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from nn_robot.signal.hg_portfolio_metrics import COST_BP_PER_SIDE, VAL_END

# ---------------------------------------------------------------------------
# frozen diagnostic parameters (pre-reg T-20261219-61)
# ---------------------------------------------------------------------------

D0_COST_BP_RT = 2 * COST_BP_PER_SIDE      # 14.5 bp round trip (ADR-0010/0036)
D0_WARMUP_DAYS = 60                        # skip the first 60 trading days
CAND_MEAN_BP = 2 * D0_COST_BP_RT           # candidate zone: |mean| >= 29 bp
MIN_BUCKET_N = 500                         # candidate zone: n >= 500
MIN_YEAR_N = 50                            # a year is "active" with >= 50 samples
MIN_STABLE_YEARS = 5                       # candidate zone: sign in >= 5 calendar years
VOLZ_WINDOW = 200                          # volume-z rolling window (own bars)
VOLZ_MINP = 50
VOL20_WINDOW = 20                          # 20-own-bar rolling vol
VOL20_MINP = 8

# Part D synthetic-score parameters (pre-reg T-20261219-61; tuned so the
# pedagogical contrast holds: D1 mean IC ~ 0 with an oracle top-k book, D2
# positive mean IC with a random top-k; formulas in the report).
D1_ANCHOR = 2.0        # score of the true forward-H top-5 (oracle anchors)
D1_CLAMP = 1.5         # clamped ceiling of the anti-ranked tail (below anchors)
D1_F_ANTI = 0.60       # tail: P(name is anti-ranked); rest iid noise -> IC ~ 0
D2_MID_LO = 0.30       # middle skill band: lower quantile of the slot cross-section
D2_MID_HI = 0.70       # middle skill band: upper quantile

# static 6-group sector map for the 40u (public MOEX blue-chip classification;
# diagnostic covariate only)
SECTOR_GROUPS = (
    "Финансы", "НефтьГаз", "МеталлыДобыча", "Энергетика", "ТелекомИТ",
    "ПотребТранспорт",
)
SECTOR_MAP_40 = {
    # Финансы (6)
    "CBOM": "Финансы", "MOEX": "Финансы", "SBER": "Финансы", "SBERP": "Финансы",
    "SPBE": "Финансы", "VTBR": "Финансы",
    # НефтьГаз (10)
    "GAZP": "НефтьГаз", "LKOH": "НефтьГаз", "NVTK": "НефтьГаз", "ROSN": "НефтьГаз",
    "SIBN": "НефтьГаз", "SNGSP": "НефтьГаз", "SNGS": "НефтьГаз", "TATN": "НефтьГаз",
    "TATNP": "НефтьГаз", "TRNFP": "НефтьГаз",
    # МеталлыДобыча (10)
    "ALRS": "МеталлыДобыча", "CHMF": "МеталлыДобыча", "GMKN": "МеталлыДобыча",
    "MAGN": "МеталлыДобыча", "MTLR": "МеталлыДобыча", "NLMK": "МеталлыДобыча",
    "PHOR": "МеталлыДобыча", "PLZL": "МеталлыДобыча", "RASP": "МеталлыДобыча",
    "RUAL": "МеталлыДобыча",
    # Энергетика (3)
    "FEES": "Энергетика", "HYDR": "Энергетика", "IRAO": "Энергетика",
    # ТелекомИТ (5)
    "MTSS": "ТелекомИТ", "POSI": "ТелекомИТ", "RTKM": "ТелекомИТ",
    "SMLT": "ТелекомИТ", "VKCO": "ТелекомИТ",
    # ПотребТранспорт (6)
    "AFKS": "ПотребТранспорт", "AFLT": "ПотребТранспорт", "FLOT": "ПотребТранспорт",
    "MGNT": "ПотребТранспорт", "OZON": "ПотребТранспорт", "SGZH": "ПотребТранспорт",
}

HOUR_LABELS = {
    "7": "MORN", "8": "MORN", "9": "MORN", "10": "OPEN", "11": "OPEN",
    "12": "MID", "13": "MID", "14": "PM", "15": "PM", "16": "PM", "17": "PM",
    "18": "CLOSE", "19": "EVE", "20": "EVE", "21": "EVE", "22": "EVE", "23": "EVE",
}

# ---------------------------------------------------------------------------
# own-bar helpers (deterministic, per-name scatter back to (n, m))
# ---------------------------------------------------------------------------


def _own_mapped(C: np.ndarray, fn) -> np.ndarray:
    """Apply ``fn`` to each name's own-bar subsequence, scatter back to (n, m)."""
    C = np.asarray(C, dtype=float)
    n, m = C.shape
    out = np.full((n, m), np.nan)
    for j in range(m):
        col = C[:, j]
        own = np.flatnonzero(np.isfinite(col))
        if len(own) == 0:
            continue
        vals = fn(col[own])
        out[own, j] = vals
    return out


def own_prev_close(C: np.ndarray) -> np.ndarray:
    """Previous own-bar close per cell (NaN for each name's first own bar)."""
    def f(x):
        o = np.full(len(x), np.nan)
        if len(x) > 1:
            o[1:] = x[:-1]
        return o
    return _own_mapped(C, f)


def own_hourly_returns(C: np.ndarray) -> np.ndarray:
    """Own-bar hourly return per cell (NaN at each name's first own bar)."""
    prev = own_prev_close(C)
    return C / prev - 1.0


def forward_own_returns(C: np.ndarray, H: int) -> np.ndarray:
    """Forward H-own-bar return per cell (NaN near each name's tail)."""
    def f(x):
        o = np.full(len(x), np.nan)
        if len(x) > H:
            o[: len(x) - H] = x[H:] / x[: len(x) - H] - 1.0
        return o
    return _own_mapped(C, f)


def first_of_day_mask(panel) -> np.ndarray:
    """(n, m) bool — True where the cell is the first own bar of its (name, day)."""
    C = panel.close
    n, m = C.shape
    out = np.zeros((n, m), dtype=bool)
    for j in range(m):
        col = C[:, j]
        own = np.flatnonzero(np.isfinite(col))
        days = np.array([panel.slot_day[s].date() for s in own])
        first = np.ones(len(own), dtype=bool)
        first[1:] = days[1:] != days[:-1]
        out[own, j] = first
    return out


# ---------------------------------------------------------------------------
# Part A — variance decomposition
# ---------------------------------------------------------------------------


def variance_decomposition(panel, sector_of: dict | None = None) -> dict:
    """Sequential variance decomposition of hourly own-bar returns.

    Pooled OLS against the slot EW market mean (the single dominant factor), then
    incremental variance shares of sector / name / time-of-day / idio.  Also
    reports the residual-vs-market correlation, the SD ratio and a data-quality
    (per-name-per-slot) count.  Diagnostics only — no gate.
    """
    sector_of = sector_of if sector_of is not None else SECTOR_MAP_40
    C = panel.close
    n, m = C.shape
    r = own_hourly_returns(C)
    mkt = np.asarray([np.nanmean(r[s]) if np.isfinite(r[s]).any() else np.nan
                      for s in range(n)])            # EW slot market level
    x = np.broadcast_to(mkt[:, None], (n, m))
    fin = np.isfinite(r)
    a = r[fin]
    b = x[fin]
    mu_y, mu_x = a.mean(), b.mean()
    sxy = ((a - mu_y) * (b - mu_x)).sum()
    sxx = ((b - mu_x) ** 2).sum()
    beta = sxy / sxx if sxx > 0 else 0.0
    alpha = mu_y - beta * mu_x
    SS0 = ((a - mu_y) ** 2).sum()
    SS_mkt = ((a - (alpha + beta * b)) ** 2).sum()
    r2_market = 1.0 - SS_mkt / max(SS0, 1e-30)

    e1 = np.full((n, m), np.nan)
    e1[fin] = a - (alpha + beta * b)

    # sector (after market)
    sectors = np.asarray([sector_of.get(sid, sid) for sid in panel.secids])
    lab = sectors[np.arange(m)]
    sec_mean = np.full((n, m), np.nan)
    for g in np.unique(lab):
        cols = np.flatnonzero(lab == g)
        e_local = e1[:, cols]
        ok = np.isfinite(e_local).any(axis=1)
        if not ok.any():
            continue
        mu = np.full(n, np.nan)
        mu[ok] = np.nanmean(e_local[ok], axis=1)
        sec_mean[:, cols] = mu[:, None]
    e2 = e1 - sec_mean
    ss_e1 = np.nansum(e1 ** 2)
    ss_e2 = np.nansum(e2 ** 2)
    r2_sector = (ss_e1 - ss_e2) / max(SS0, 1e-30)

    # name (after sector)
    e3 = np.full((n, m), np.nan)
    for j in range(m):
        col = e2[:, j]
        if np.isfinite(col).any():
            e3[:, j] = col - np.nanmean(col)
    ss_e3 = np.nansum(e3 ** 2)
    r2_name = (ss_e2 - ss_e3) / max(SS0, 1e-30)

    # time-of-day (after name; additive partition)
    e4 = np.full((n, m), np.nan)
    for h in np.unique(panel.slot_hour):
        rows = np.flatnonzero(panel.slot_hour == h)
        e_local = e3[rows, :]
        ok = np.isfinite(e_local).any(axis=1)
        if not ok.any():
            continue
        mu = np.full(len(rows), np.nan)
        mu[ok] = np.nanmean(e_local[ok], axis=1)
        e4[rows, :] = e_local - mu[:, None]
    ss_e4 = np.nansum(e4 ** 2)
    r2_tod = (ss_e3 - ss_e4) / max(SS0, 1e-30)
    r2_idio = ss_e4 / max(SS0, 1e-30)

    # diagnostic: time-of-day after market only (informational, overlaps)
    e1_hr = np.full((n, m), np.nan)
    for h in np.unique(panel.slot_hour):
        rows = np.flatnonzero(panel.slot_hour == h)
        e_local = e1[rows, :]
        ok = np.isfinite(e_local).any(axis=1)
        if not ok.any():
            continue
        mu = np.full(len(rows), np.nan)
        mu[ok] = np.nanmean(e_local[ok], axis=1)
        e1_hr[rows, :] = mu[:, None]
    e_tod = e1 - e1_hr
    r2_tod_after_mkt = (ss_e1 - np.nansum(e_tod ** 2)) / max(SS0, 1e-30)

    corr_resid_mkt = float(np.corrcoef(e1[fin], b)[0, 1])
    sd_ratio = float(np.nanstd(e1) / max(np.nanstd(r), 1e-30))

    return {
        "method": "sequential (market EW -> sector -> name -> time-of-day -> idio)",
        "total_var": round(float(np.nanvar(r)), 6),
        "r2_market_pct": round(r2_market * 100, 2),
        "r2_sector_after_market_pct": round(r2_sector * 100, 2),
        "r2_name_after_sector_pct": round(r2_name * 100, 2),
        "r2_timeofday_after_name_pct": round(r2_tod * 100, 2),
        "r2_idiosyn_pct": round(r2_idio * 100, 2),
        "r2_timeofday_after_market_pct_diag": round(r2_tod_after_mkt * 100, 2),
        "corr_resid_market": round(corr_resid_mkt, 4),
        "sd_ratio_resid_raw": round(sd_ratio, 4),
        "beta_market": round(float(beta), 4),
        "alpha_market": round(float(alpha), 8),
        "n_pooled": int(fin.sum()),
        "n_slots": int(n),
        "beta_r2_vs_ew_diag": round(float(beta * beta), 4),
    }


def overnight_share(panel) -> dict:
    """Σ|overnight| / (Σ|overnight| + Σ|intraday|) computed per name (pooled).

    Overnight = log(open_i / prev-day-last-close), intraday = |log| of consecutive
    own-bar closes.  Diagnostics only (same semantics as the G0 base decomposition).
    """
    C = panel.close
    O = panel.open
    n, m = C.shape
    days = sorted(set(panel.slot_day))
    rows_of_day = {}
    for s in range(n):
        rows_of_day.setdefault(panel.slot_day[s], []).append(s)
    last_close = np.full(m, np.nan)
    osum = 0.0
    isum = 0.0
    for d in days:
        first_open = np.full(m, np.nan)
        last_day_close = np.full(m, np.nan)
        for s in rows_of_day[d]:
            for j in range(m):
                if not np.isfinite(C[s, j]):
                    continue
                if not np.isfinite(first_open[j]):
                    first_open[j] = O[s, j]
                last_day_close[j] = C[s, j]
        for j in range(m):
            if np.isfinite(first_open[j]) and np.isfinite(last_close[j]) \
                    and first_open[j] > 0 and last_close[j] > 0:
                osum += abs(np.log(first_open[j] / last_close[j]))
        last_close = last_day_close
    for j in range(m):
        col = C[:, j]
        own = np.flatnonzero(np.isfinite(col))
        for p in range(1, len(own)):
            aa, bb = col[own[p - 1]], col[own[p]]
            if aa > 0 and bb > 0:
                isum += abs(np.log(bb / aa))
    denom = osum + isum if (osum + isum) > 0 else 1.0
    return {
        "overnight_share": round(osum / denom, 4),
        "sum_abs_overnight": round(osum, 2),
        "sum_abs_intraday": round(isum, 2),
        "n_names": m,
    }


# ---------------------------------------------------------------------------
# Part B1 — power / requirement for 3 %/мес
# ---------------------------------------------------------------------------


def power_requirement(base_mean_pct: float, trades_pm: float, avg_gross_exp: float,
                      trail: float = 0.08, goal_pct: float = 3.0) -> dict:
    """E[R_net] per trade required for ``goal_pct`` %/мес.

    With ``f̄ = avg_gross_exposure * trail`` engaged risk per position and ``ν``
    trades/мес, ``E[R_net](R) = goal / (f̄·ν)``; per-trade EV in % NAV = ``goal/ν``.
    Compares against the base book's realised EV and computes the multiplier over
    the base EV needed to reach the goal (same turnover risk budget).
    """
    fbar = avg_gross_exp * trail
    nu = trades_pm
    req_ev_R = goal_pct / 100.0 / (fbar * nu) if fbar * nu > 0 else None
    req_ev_pct_nav = goal_pct / nu if nu > 0 else None
    actual_ev_pct_nav = base_mean_pct / nu if nu > 0 else None
    actual_ev_R = (base_mean_pct / 100.0) / (fbar * nu) if fbar * nu > 0 else None
    mult = (req_ev_R / actual_ev_R) if (req_ev_R and actual_ev_R and actual_ev_R != 0) \
        else None
    return {
        "goal_pct_month": goal_pct,
        "trades_per_month_base": round(nu, 2),
        "avg_gross_exposure": round(avg_gross_exp, 4),
        "fbar_engaged_risk": round(fbar, 4),
        "base_book_mean_pct": round(base_mean_pct, 3),
        "base_ev_pct_nav_per_trade": round(actual_ev_pct_nav, 4)
        if actual_ev_pct_nav is not None else None,
        "base_ev_R_per_trade": round(actual_ev_R, 3) if actual_ev_R is not None else None,
        "req_ev_R_per_trade": round(req_ev_R, 3) if req_ev_R is not None else None,
        "req_ev_pct_nav_per_trade": round(req_ev_pct_nav, 3)
        if req_ev_pct_nav is not None else None,
        "multiplier_over_base_ev": round(mult, 2) if mult is not None else None,
        "formula": "E[R_net](R) = goal/(fbar*nu); EV% NAV = goal/nu; multiplier = req/actual",
    }


# ---------------------------------------------------------------------------
# Part B2 — hold-oracle ceiling (lookahead-intentional upper bound)
# ---------------------------------------------------------------------------


def hourly_hold_oracle(panel, H: int, k: int = 5, *,
                       cost_bp_rt: float = D0_COST_BP_RT,
                       warmup_days: int = D0_WARMUP_DAYS) -> dict:
    """Top-k hold oracle over forward H own bars (upper bound, NOT a strategy).

    For every decision slot after warm-up, rank names by the forward H-own-bar
    return (forward-looking by construction), take the best ``k``, pay 14.5 bp RT
    and report the net EV/trade (bp), hit rate and per-calendar-year stability.
    Entries at the hourly close — an intentional admissional ceiling for the
    hourly object (no fill delay, no SL/TP geometry).
    """
    C = panel.close
    fwd = forward_own_returns(C, H)
    n, m = C.shape
    warm_start = int(np.searchsorted(panel.day_idx, warmup_days, side="left"))
    evs: list[float] = []
    per_year: dict[int, list[float]] = {}
    for s in range(warm_start, n):
        row = fwd[s]
        fin = np.flatnonzero(np.isfinite(row) & np.isfinite(C[s]))
        if len(fin) == 0:
            continue
        nk = min(k, len(fin))
        top = fin[np.argsort(-row[fin], kind="stable")[:nk]]
        net_bp = (row[top] * 1e4 - cost_bp_rt).tolist()
        evs.extend(net_bp)
        per_year.setdefault(int(panel.hidx[s].year), []).extend(net_bp)
    arr = np.asarray(evs, dtype=float)
    years = sorted(per_year)
    yr_means = {int(y): round(float(np.mean(per_year[y])), 2)
                for y in years if len(per_year[y]) > 0}
    active = [y for y in years if len(per_year[y]) >= MIN_YEAR_N]
    yr_mean_arr = np.array([float(np.mean(per_year[y])) for y in active], dtype=float) \
        if active else np.array([], dtype=float)
    se_year = float(np.std(yr_mean_arr, ddof=1) / np.sqrt(len(yr_mean_arr))) \
        if len(yr_mean_arr) > 1 else None
    sign_stable = float(np.mean(np.sign(yr_mean_arr) == np.sign(float(np.mean(arr))))) \
        if len(yr_mean_arr) and np.isfinite(np.mean(arr)) and np.mean(arr) != 0 else None
    return {
        "H": int(H), "k": int(k), "cost_bp_rt": cost_bp_rt,
        "n": int(len(evs)),
        "ev_bp_per_trade": round(float(np.mean(arr)), 2) if len(arr) else None,
        "hit_rate": round(float(np.mean(arr > 0)), 4) if len(arr) else None,
        "se_year_mean_bp": round(se_year, 2) if se_year is not None else None,
        "sign_stable_share": round(sign_stable, 3) if sign_stable is not None else None,
        "per_year_ev_bp": yr_means,
        "note": "forward-looking oracle (upper bound, not a strategy)",
    }


# ---------------------------------------------------------------------------
# Part C — event study (conditional structure map, PIT features)
# ---------------------------------------------------------------------------


def _bincount_2d(keys: np.ndarray, weights: np.ndarray, shape) -> np.ndarray:
    bc = np.bincount(keys, weights=weights, minlength=int(np.prod(shape)))
    return bc.reshape(shape)


def _aggregate(label: np.ndarray, y: np.ndarray, year: np.ndarray,
               n_labels: int, n_years: int, label_names: list[str],
               years_present: list[int]) -> list[dict]:
    """Aggregate net-bp ``y`` by integer ``label`` and calendar year (deterministic)."""
    if year.ndim == 1:
        year2 = np.broadcast_to(year[:, None], y.shape)
    else:
        year2 = year
    valid = np.isfinite(y) & (label >= 0)
    if not valid.any():
        return []
    lab = label[valid].astype(int)
    yr = year2[valid].astype(int)
    yy = y[valid].astype(float)
    if lab.size and (lab.max() >= n_labels or lab.min() < 0):
        raise AssertionError(
            f"_aggregate: label out of [0, {n_labels}): min={lab.min()} max={lab.max()}")
    n = np.bincount(lab, minlength=n_labels)
    s = np.bincount(lab, weights=yy, minlength=n_labels)
    sp = np.bincount(lab, weights=(yy > 0), minlength=n_labels)
    key = lab * n_years + yr
    nt = _bincount_2d(key, np.ones(len(key), dtype=float), (n_labels, n_years))
    st = _bincount_2d(key, yy, (n_labels, n_years))
    yrm = np.where(nt > 0, st / np.maximum(nt, 1), np.nan)
    act = nt >= MIN_YEAR_N
    yr_mean = np.where(act, yrm, np.nan)
    n_act = np.nansum(act, axis=1)
    se = np.full(n_labels, np.nan)
    for li in range(n_labels):
        if n_act[li] >= 2:
            se[li] = np.nanstd(yr_mean[li], ddof=1) / np.sqrt(n_act[li])
    overall = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    share_pos = np.where(n > 0, sp / np.maximum(n, 1), np.nan)
    stable = np.where(
        np.isfinite(overall) & (overall != 0),
        np.nansum((np.sign(yr_mean) == np.sign(overall)[:, None]) & act, axis=1),
        0)
    active_cnt = np.nansum(act, axis=1)
    rows = []
    for li in range(n_labels):
        if int(n[li]) == 0:
            continue
        rows.append({
            "bucket": label_names[li],
            "n": int(n[li]),
            "mean_bp": round(float(overall[li]), 2),
            "se_year_bp": round(float(se[li]), 2) if np.isfinite(se[li]) else None,
            "share_pos": round(float(share_pos[li]), 3),
            "stable_years": int(stable[li]),
            "active_years": int(active_cnt[li]),
            "per_year_mean_bp": {
                str(years_present[k]): round(float(yrm[li, k]), 2)
                for k in range(n_years) if nt[li, k] >= MIN_YEAR_N
            },
        })
    return rows


def _candidate(label_dict: dict, feat: str, H: int, n_years: int) -> list[dict]:
    """Candidate-zone rule (diagnostic only): |mean fwdH| >= 29 bp ∧ n>=500 ∧
    sign stable in >=5 calendar years."""
    out = []
    for row in label_dict.get("buckets", []):
        n = row["n"]
        mean = row["mean_bp"]
        stable = row["stable_years"]
        if n < MIN_BUCKET_N or not np.isfinite(mean) or abs(mean) < CAND_MEAN_BP:
            continue
        if stable >= MIN_STABLE_YEARS:
            out.append({
                "feature": feat, "bucket": row["bucket"], "H": int(H),
                "mean_bp": mean, "n": n,
                "stable_years": stable, "active_years": row["active_years"],
            })
    return out


def event_study(panel, *, imoex_daily: pd.DataFrame | None,
                div_ex_dates: dict[str, list],
                allow_both_slots: np.ndarray,
                Hset: tuple[int, ...] = (1, 4, 8, 24),
                warmup_days: int = D0_WARMUP_DAYS) -> dict:
    """Conditional structure of forward net returns by PIT buckets.

    Features (PIT on the closing of slot ``s``): |ret1h| cross-sectional decile,
    volume-z (200 own bars), hour-of-day, overnight gap (first bar of day, sign ×
    magnitude vs the slot median), 20-own-bar vol decile, name liquidity tercile,
    weekday, dividend window (trading days to ex = last_buy_date+1, |Δ|<=5), month
    expiration window (±3 calendar days around the 3rd Thursday), market regime
    (allow_both slot; IMOEX 20d return quartile, shift(1) PIT).  Dependent = forward
    own-H net return (raw own-bar, minus 14.5 bp RT) for H in ``Hset``.  Returns one
    table per feature with year-block SE and year stability + candidate-zone hits.
    """
    C = panel.close
    O = panel.open
    n, m = C.shape
    r = own_hourly_returns(C)
    warm_start = int(np.searchsorted(panel.day_idx, warmup_days, side="left"))

    # --- precompute net forward bp for each H --------------------------------
    fwd = {h: forward_own_returns(C, h) for h in Hset}
    year = np.full(n, -1, dtype=int)
    for s in range(n):
        year[s] = int(panel.hidx[s].year)
    years_present = sorted({int(y) for y in np.unique(year) if y >= 0 and y <= 2025})
    n_years = len(years_present)
    yr_lookup = {int(y): i for i, y in enumerate(years_present)}
    for s in range(n):
        if year[s] >= 0:
            year[s] = yr_lookup[year[s]]

    # --- PIT feature label arrays (n, m); -1 = missing ----------------------
    # hour-of-day
    hour_lab = np.full((n, m), -1, dtype=int)
    hnames = ["MORN", "OPEN", "MID", "PM", "CLOSE", "EVE"]
    hour_map = {v: i for i, v in enumerate(hnames)}
    for s in range(n):
        lab = HOUR_LABELS.get(str(int(panel.slot_hour[s])))
        if lab is not None:
            hour_lab[s, :] = hour_map[lab]

    # |ret1h| cross-sectional decile (1..10)
    aret = np.full((n, m), -1, dtype=int)
    for s in range(warm_start, n):
        row = np.abs(r[s])
        fin = np.flatnonzero(np.isfinite(row))
        if len(fin) < 5:
            continue
        vals = row[fin]
        edges = np.quantile(vals, np.arange(0.1, 1.0, 0.1))
        dec = np.searchsorted(edges, vals, side="right") + 1
        aret[s, fin] = dec - 1     # 1..10 -> 0..9 (0-based index into names)

    # volume-z (200 own bars) -> 3 buckets
    logv = np.log(np.maximum(panel.value, 1e-9))
    vmean = _own_mapped(logv, lambda x: pd.Series(x).rolling(VOLZ_WINDOW, VOLZ_MINP).mean().to_numpy())
    vstd = _own_mapped(logv, lambda x: pd.Series(x).rolling(VOLZ_WINDOW, VOLZ_MINP).std().to_numpy())
    vz = (logv - vmean) / (vstd + 1e-12)
    zlab = np.full((n, m), -1, dtype=int)
    zlab[vz < -1.0] = 0
    zlab[(vz >= -1.0) & (vz <= 1.0)] = 1
    zlab[vz > 1.0] = 2
    znames = ["VZ_neg", "VZ_mid", "VZ_pos"]

    # overnight gap (first bar of day): sign × magnitude vs slot median |gap|
    first_day = first_of_day_mask(panel)
    ov = np.full((n, m), np.nan)
    ov[first_day] = O[first_day] / own_prev_close(C)[first_day] - 1.0
    ovlab = np.full((n, m), -1, dtype=int)
    for s in range(n):
        row = ov[s]
        fin = np.flatnonzero(np.isfinite(row))
        if len(fin) < 3:
            continue
        med = np.nanmedian(np.abs(row[fin]))
        for j in fin:
            v = row[j]
            big = abs(v) >= med
            if v < 0 and big:
                ovlab[s, j] = 0
            elif v < 0:
                ovlab[s, j] = 1
            elif v > 0 and big:
                ovlab[s, j] = 2
            elif v > 0:
                ovlab[s, j] = 3
    ovnames = ["OV_-big", "OV_-small", "OV_+small", "OV_+big"]
    # non-first-of-day bars (the intraday majority)
    ovlab[~first_day & np.isfinite(r)] = len(ovnames)
    ovnames = ovnames + ["OV_intraday"]

    # 20-own-bar vol decile (cross-sectional within slot)
    varc = _own_mapped(r, lambda x: pd.Series(x).rolling(VOL20_WINDOW, VOL20_MINP).std().to_numpy())
    vdec = np.full((n, m), -1, dtype=int)
    for s in range(warm_start, n):
        row = varc[s]
        fin = np.flatnonzero(np.isfinite(row))
        if len(fin) < 5:
            continue
        vals = row[fin]
        edges = np.quantile(vals, np.arange(0.1, 1.0, 0.1))
        vdec[s, fin] = np.searchsorted(edges, vals, side="right")  # 0..9

    # liquidity tercile: per-name median value / (hbp+1)
    liq_ratio = np.full(m, np.nan)
    for j in range(m):
        col = panel.value[:, j]
        own = np.flatnonzero(np.isfinite(col) & np.isfinite(panel.close[:, j]))
        if len(own) == 0 or not np.isfinite(panel.hbp[j]):
            continue
        liq_ratio[j] = np.nanmedian(col[own]) / (panel.hbp[j] + 1.0)
    fin_liq = np.isfinite(liq_ratio)
    lq = np.full((n, m), -1, dtype=int)
    if fin_liq.sum() >= 3:
        edg = np.quantile(liq_ratio[fin_liq], [1 / 3, 2 / 3])
        lq[:, fin_liq] = np.searchsorted(edg, liq_ratio[fin_liq], side="right")

    # day-of-week
    dow = np.full((n, m), -1, dtype=int)
    for j in range(m):
        for s in range(n):
            # clamp Sat(5)/Sun(6) makeup sessions into [0..4]
            dow[s, j] = min(int(pd.Timestamp(panel.slot_day[s]).weekday()), 4)

    # dividend window (per day per name) and expiration window / market regime
    days = sorted(set(panel.slot_day))
    d_rank = {d: i for i, d in enumerate(days)}
    divlab = np.full((len(days), m), -1, dtype=int)      # -1 = none
    for j, sid in enumerate(panel.secids):
        ex_dates = []
        for ex in div_ex_dates.get(sid, []):
            exp = pd.Timestamp(ex)
            pos = int(np.searchsorted(days, exp, side="left"))
            if pos < len(days):
                ex_dates.append(d_rank[days[pos]])
        if not ex_dates:
            continue
        for i, d in enumerate(days):
            mind = min((abs(d_rank[d] - e) for e in ex_dates), default=999)
            if mind > 5:
                continue
            # signed distance to the nearest ex in trading ranks
            sig = min((d_rank[d] - e for e in ex_dates), key=lambda x: (abs(x), x))
            if -5 <= sig <= -1:
                divlab[i, j] = 0
            elif sig == 0:
                divlab[i, j] = 1
            elif 1 <= sig <= 5:
                divlab[i, j] = 2
    divnames = ["DV_-5..-1", "DV_0", "DV_+1..5"]

    # expiration window: 3rd Thursday of month ±3 calendar days
    expwin = np.zeros(len(days), dtype=int)             # 0=off, 1=on
    for d in days:
        ts = pd.Timestamp(d)
        yr, mo = ts.year, ts.month
        # find the 3rd Thursday of (yr, mo)
        start = pd.Timestamp(yr, mo, 1)
        thursdays = [start + pd.Timedelta(days=dd) for dd in range(0, 31)
                     if (start + pd.Timedelta(days=dd)).month == mo
                     and (start + pd.Timedelta(days=dd)).day in range(15, 22)
                     and (start + pd.Timedelta(days=dd)).weekday() == 3]
        if not thursdays:
            continue
        exp3 = thursdays[0]
        lo, hi = exp3 - pd.Timedelta(days=3), exp3 + pd.Timedelta(days=3)
        if lo <= ts <= hi:
            expwin[d_rank[d]] = 1

    # market regime: IMOEX 20d return quartiles (day-level, shift(1) PIT)
    imq = np.full(len(days), -1, dtype=int)
    if imoex_daily is not None and len(imoex_daily):
        ir = imoex_daily["ret20_q"].to_numpy(float)     # quartile 1..4 per day
        imap = dict(zip(imoex_daily["day"], ir))
        for i, d in enumerate(days):
            v = imap.get(pd.Timestamp(d))
            if v is not None and np.isfinite(v):
                imq[i] = int(v) - 1                      # 0..3

    # allow_both slot regime
    allowl = np.where(allow_both_slots.astype(bool), 0, 1).astype(int)

    # broadcast day-level features to slots
    slot_idx = np.array([d_rank[panel.slot_day[s]] for s in range(n)], dtype=int)
    div_slot = divlab[slot_idx, :]
    exp_slot = expwin[slot_idx][:, None] * np.ones(m, dtype=int)
    imq_slot = imq[slot_idx][:, None] * np.ones(m, dtype=int)

    features = [
        ("abs_ret1h_decile", aret, [f"AR{d}" for d in range(1, 11)]),
        ("volume_z", zlab, znames),
        ("hour_of_day", hour_lab, hnames),
        ("overnight_gap", ovlab, ovnames),
        ("vol20_decile", vdec, [f"V{d}" for d in range(1, 11)]),
        ("liquidity_tercile", lq, ["LQ1", "LQ2", "LQ3"]),
        ("day_of_week", dow, ["Mon", "Tue", "Wed", "Thu", "Fri"]),
        ("dividend_window", div_slot, divnames),
        ("expiration_window", exp_slot, ["exp_off", "exp_on"]),
        ("regime_allow", allowl[:, None] * np.ones(m, dtype=int), ["RA_on", "RA_off"]),
        ("regime_imoex20d_q", imq_slot, ["IQ1", "IQ2", "IQ3", "IQ4"]),
    ]

    tables = {}
    candidates = []
    # pre-warmup samples are excluded from every horizon (label/y masked)
    pre_warm = np.zeros((n, m), dtype=bool)
    pre_warm[: warm_start, :] = True
    for fname, lab, names in features:
        n_labels = len(names)
        per_h = {}
        for h in Hset:
            y = fwd[h] * 1e4 - D0_COST_BP_RT
            y[pre_warm] = np.nan
            per_h[f"H{h}"] = _aggregate(lab, y, year, n_labels, n_years, names,
                                        years_present)
        tables[fname] = {
            "feature": fname,
            "buckets": per_h[f"H{min(Hset)}"],
            "per_horizon": {str(h): per_h[f"H{h}"] for h in Hset},
        }
        # candidate zone evaluated per-horizon (fwd1h AND fwd8h, pre-reg)
        for h in (1, 8):
            cand_dict = {"buckets": tables[fname]["per_horizon"][str(h)]}
            candidates.extend(_candidate(cand_dict, fname, h, n_years))

    # dedupe candidates (same feature/bucket may pass both H=1 and H=8)
    seen = set()
    cand_dedup = []
    for c in candidates:
        key = (c["feature"], c["bucket"])
        if key in seen:
            continue
        seen.add(key)
        cand_dedup.append(c)
    return {
        "features": {fname: tables[fname]["per_horizon"] for fname in tables},
        "n_hours": int(Hset.__len__()),
        "cost_bp_rt": D0_COST_BP_RT,
        "warmup_days": int(warmup_days),
        "candidate_zone": cand_dedup,
        "candidate_condition": "|mean fwd1h or fwd8h| >= 29 bp ∧ n>=500 ∧ sign stable in >=5 of 7 years (diagnostic only)",
        "n_candidates": int(len(cand_dedup)),
    }


# ---------------------------------------------------------------------------
# Part D — metric sensitivity: mean IC vs top-k EV
# ---------------------------------------------------------------------------


def _sensitivity_d1(panel, seed: int, H: int = 8) -> pd.DataFrame:
    """Top-k oracle + tail noise: mean IC ~ 0, top-k EV large (pre-reg D1).

    The true forward-H top-5 of every slot score D1_ANCHOR (oracle); each of the
    other 35 names is, independently with probability D1_F_ANTI and seeded, an
    anti-ranked value (negative quantile of its truth position among the tail,
    clamped to D1_CLAMP below the anchors) — this cancels the anchor block's
    positive IC contribution, landing the cross-sectional mean IC ~ 0 — and with
    probability 1 - D1_F_ANTI plain iid noise.  A k=5 book loads the oracle
    names (precision@k ~ 0.95) despite the near-zero mean IC.
    """
    C = panel.close
    fwd = forward_own_returns(C, H)
    n, m = C.shape
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(n, m))
    coin = rng.random(size=(n, m))
    out = np.full((n, m), np.nan)
    for s in range(n):
        row = fwd[s]
        fin = np.flatnonzero(np.isfinite(row) & np.isfinite(C[s]))
        if len(fin) < 6:
            continue
        top = fin[np.argsort(-row[fin], kind="stable")[:5]]
        out[s, top] = D1_ANCHOR + 0.01 * noise[s, top]
        others = fin[~np.isin(fin, top)]
        n_oth = len(others)
        o = np.argsort(row[others], kind="stable")
        pos = np.empty(n_oth, dtype=int)
        pos[o] = np.arange(n_oth)
        u = norm.ppf(np.clip(pos / max(n_oth - 1, 1), 1e-9, 1 - 1e-9))
        anti = np.clip(-u, -20.0, D1_CLAMP)
        for idx, j in enumerate(others):
            if coin[s, j] < D1_F_ANTI:
                out[s, j] = anti[idx]
            else:
                out[s, j] = noise[s, j]
    return pd.DataFrame(out, index=panel.hidx, columns=panel.secids)


def _sensitivity_d2(panel, seed: int, H: int = 8) -> pd.DataFrame:
    """Middle-of-distribution skill only: mean IC > 0, top-k sees a random tail.

    Names inside the [D2_MID_LO, D2_MID_HI] cross-sectional rank band of each
    slot are ranked exactly (positive IC contribution); both outer tails are
    tied at a constant, so the k=5 book draws from the tie (a random upper tail)
    and precision@k ~ 0.  The whole construction is deterministic (``seed`` is
    reserved for the pre-reg signature).
    """
    C = panel.close
    fwd = forward_own_returns(C, H)
    n, m = C.shape
    out = np.full((n, m), np.nan)
    for s in range(n):
        row = fwd[s]
        fin = np.flatnonzero(np.isfinite(row) & np.isfinite(C[s]))
        if len(fin) < 10:
            continue
        order = np.argsort(row[fin], kind="stable")
        pos = np.empty(len(fin))
        pos[order] = np.arange(len(fin))
        frac = pos / max(len(fin) - 1, 1)
        u = norm.ppf(np.clip(frac, 1e-9, 1 - 1e-9))
        mid = (frac >= D2_MID_LO) & (frac <= D2_MID_HI)
        score = np.zeros(len(fin))
        score[mid] = u[mid]
        out[s, fin] = score
    return pd.DataFrame(out, index=panel.hidx, columns=panel.secids)


def sensitivity_scores(panel, seed: int = 20261219, H: int = 8) -> dict:
    """Both D-part synthetic score frames (seeded, deterministic)."""
    return {
        "d1": _sensitivity_d1(panel, seed, H),
        "d2": _sensitivity_d2(panel, seed, H),
    }


def mean_ic_score(panel, score: pd.DataFrame, H: int = 8) -> dict:
    """Overall cross-sectional Spearman IC of ``score`` vs fwd-H (diagnostic)."""
    from nn_robot.signal.hg_hourly_judge import _fwd_own_returns
    fwd = _fwd_own_returns(panel, H)
    S = score.to_numpy(float)
    vals = []
    for s in range(panel.n):
        a, b = S[s], fwd[s]
        fin = np.isfinite(a) & np.isfinite(b)
        if int(fin.sum()) < 20:
            continue
        rho = spearmanr(a[fin], b[fin], nan_policy="omit").statistic
        if np.isfinite(rho):
            vals.append(float(rho))
    arr = np.asarray(vals, dtype=float)
    return {
        "mean_ic": round(float(np.nanmean(arr)), 4) if len(arr) else None,
        "n_slots": int(len(arr)),
        "horizon_h": int(H),
    }


def topk_precision(panel, score: pd.DataFrame, entered: list[tuple], H: int = 8) -> float:
    """Fraction of judge-entered names that were in the true fwd-H top-5 at entry.

    ``entered`` = list of ``(slot, col_index)`` from a judge run; forward-looking
    (diagnostic only) — measures how close the score's top-k matches the oracle.
    """
    fwd = forward_own_returns(panel.close, H)
    C = panel.close
    hits = 0
    tot = 0
    for s, col in entered:
        row = fwd[s]
        fin = np.flatnonzero(np.isfinite(row) & np.isfinite(C[s]))
        if len(fin) < 5:
            continue
        top = set(fin[np.argsort(-row[fin], kind="stable")[:5]].tolist())
        tot += 1
        if col in top:
            hits += 1
    return round(hits / max(tot, 1), 4)


def __all__() -> list[str]:
    return ["SECTOR_GROUPS", "SECTOR_MAP_40", "D0_COST_BP_RT", "own_prev_close",
            "own_hourly_returns", "forward_own_returns", "first_of_day_mask",
            "variance_decomposition", "overnight_share", "power_requirement",
            "hourly_hold_oracle", "event_study", "sensitivity_scores",
            "mean_ic_score", "topk_precision"]
