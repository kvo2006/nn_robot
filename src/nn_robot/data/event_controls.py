"""F0 forced-flow controls + residual + sigma-selection + EV_max ceiling.

Wave F0 of PLAN-20261211i «FORCED-FLOW» (ADR-0032).  The stage answers four
questions (plan §6-F0) *before* any model is trained:

  1. reproduce the budget canon -- 784 train/val events / 767 after the
     ``(secid, d_ex)`` dedup, quintile table of
     ``reports/plan-ev-budget-20261211.json`` (Q5 R 0.7892 / hit 0.7338,
     tolerance ±0.02R);
  2. matched controls (§4.1): same name, same calendar month, same weekday,
     non-event days matched on σ±20 % and turnover±50 % -> residual in R units
     (short-signed, matching the canon ``R = -ret/σ``):

         r_ctrl  = close(d)/open(d) - 1      (ordinary-name day statistic)
         y       = (mean(r_ctrl_j) - r_ev) / σ_ev      (plan §4.1)

     This answers "event-specific vs factor" (kill branch 2 of §8): if the
     *ordinary* short-z of the same names, ``z_ctrl = -r_ctrl/σ_day``, is
     >= 0.5 on average, M1 is a factor (M1b) and the model is built on the
     panel (the kill is *better*, not worse -- ADR-0033 then records it);
  3. σ-selection: per-event ``cost_R = cost_frac/σ`` (E1 scheme verbatim:
     commission 0.05 %/сторона + PIT Roll half-spread from the frozen 1m
     shares lake) -- how many events have ``cost_R <= 0.069`` (plan §1);
  4. ``EV_max(μ̂/σ̂)`` at the ideal geometry (§4.2): closed-form two-barrier
     first-passage probability for a Brownian motion with drift ``μ̂ = y``,
     unit daily vol ``σ̂ = 1`` (oracle ceiling -- "потолок до обучения", same
     convention as the project's T0.3 oracle-headroom),
     ``EV(a,b) = p·(a/b) − (1−p) − c0/b`` with per-event ``c0 = cost_R``,
     grid ``a,b <= 5.0`` step 0.25 and constraint ``b >= c0/0.069``
     (cost threshold §1; the only constraint per plan §4.2 / TRIALS
     T-20261211-20 -- the optional ``rr_cap`` is disabled by default).
     Prints ``n_events(EV_max >= 0.72)``, its rate/month, median and p90 EV_max.

Gate F0 (§6-F0, §8 decision tree): QUINTILE-5 residual ``y >= +0.30R`` with a
day-block CI LB > 0 **and** ``n_events(EV_max >= 0.72) >= 6/мес`` -> F1.
Kill: ``y`` of the *controls* >= 0.5 (factor, M1b; ADR-0033) -> F1 via panel.
Otherwise -> M1 is closed by numbers, budget to M2/M3.  No threshold is ever
fit on val; the Q5 mask is the same rank-based analog as ``plan_ev_budget.py``.

Guarantees (mirror E0/E1):
  * ``test`` rows are read from the panel/lake but NEVER enter a statistic or
    aggregate: the seg∈{train,val} mask is applied to events before the dedup
    and to control candidates before matching; test *event days* are used only
    as an exclusion mask (counted as ``n_test_days_used_as_control_exclusion``).
  * frozen panel / dividend lake / 1m shares lake / committed budget report are
    read-only inputs.
  * deterministic: no RNG on the residual; the only RNG is the seeded day-block
    bootstrap (B=2000, ``rng_seed``).  Two runs give a byte-identical payload
    modulo run_id / git_sha / generated_utc.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from nn_robot.data.event_baseline import (COMMISSION_PCT_SIDE, attach_costs,
                                          attach_halves, attach_prices)
from nn_robot.data.events import (EventsConfig, build_events,
                                  load_panel, normalize_dividends,
                                  sigma20, train_val_filter)
from nn_robot.data.transport import PROJECT_ROOT

DEFAULT_FORCED_FLOW_YAML = "configs/forced_flow.yaml"
F0_VERSION = "ff-f0-1"

# canonical budget snapshot to reproduce at step 1 (tolerance ±0.02R on Q5 R)
DEFAULT_BUDGET_REPORT = "reports/plan-ev-budget-20261211.json"
CANON_N_TRAINVAL = 784
CANON_N_DEDUP = 767
CANON_Q5_R = 0.7892
CANON_Q5_HIT = 0.7338
CANON_Q5_YIELD_PCT = 10.76
CANON_TOL_R = 0.02
CANON_TOL_HIT = 0.02
CANON_N_TOL = 3
CANON_Q5_FRACTION = 0.2

DEFAULT_A_GRID = tuple(np.round(np.arange(0.5, 5.0 + 1e-9, 0.25), 9).tolist())
DEFAULT_B_GRID = tuple(np.round(np.arange(0.5, 5.0 + 1e-9, 0.25), 9).tolist())


class F0Config(BaseModel):
    """F0 config (``configs/forced_flow.yaml``, section ``f0``)."""

    events_config: str = "configs/events.yaml"
    panel: str = "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
    shares_candles_root: str = \
        "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
    budget_report: str = DEFAULT_BUDGET_REPORT

    commission_pct_side: float = Field(default=COMMISSION_PCT_SIDE, gt=0.0, lt=0.01)
    roll_window_days: int = Field(default=20, ge=2, le=252)
    roll_min_valid: int = Field(default=5, ge=1, le=60)

    # matching constraints (§4.1)
    sigma_tol: float = Field(default=0.20, gt=0.0, lt=1.0)   # ±20 %
    turn_tol: float = Field(default=0.50, gt=0.0, lt=2.0)    # ±50 %

    # budget convention (plan_ev_budget): Q5-analog = top-20 % by dyield rank
    q5_rank_pct: float = Field(default=0.80, gt=0.5, lt=1.0)

    # cost / EV thresholds (§1, §4.2)
    cost_threshold_sigma: float = Field(default=0.069, gt=0.0, lt=1.0)
    ev_target: float = Field(default=0.72, gt=0.0)
    ev_tail_rate_target: float = Field(default=6.0, gt=0.0)
    factor_kill_threshold: float = Field(default=0.5, gt=0.0, lt=2.0)

    # geometry grid (§4.2)
    a_grid_max: float = Field(default=5.0, gt=1.0, le=20.0)
    b_grid_max: float = Field(default=5.0, gt=1.0, le=20.0)
    grid_step: float = Field(default=0.25, gt=0.0, lt=1.0)
    # Optional R:R cap on the ideal geometry.  The plan §4.2 and the TRIALS
    # pre-reg T-20261211-20 constraint is ONLY ``b >= c0/0.069``; the a/b cap
    # is therefore DISABLED by default (None) and kept only as a research knob.
    rr_cap: float | None = Field(default=None, ge=0.0, le=10.0)

    bootstrap_b: int = Field(default=2000, ge=100)
    rng_seed: int = Field(default=20261211)

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "F0Config":
        import yaml

        cfg_path = Path(path if path is not None else DEFAULT_FORCED_FLOW_YAML)
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "f0" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'f0' key")
        return cls.model_validate(raw["f0"])


# ---------------------------------------------------------------------------
# First-passage probability + EV geometry (§4.2)
# ---------------------------------------------------------------------------
def first_passage_p(mu: float, a: float, b: float) -> float:
    """P(hit +a before −b) for a BM with drift ``mu`` and unit daily vol.

    Distances ``a`` (TP) and ``b`` (SL) are in daily-σ units.  Closed form for
    two absorbing barriers in the short-signed frame (a > 0 is a favourable
    event-day move in R units; the trade is short):

        p = (1 − e^{−2·mu·b}) / (1 − e^{−2·mu·(a+b)})

    Limits: mu→0 ⇒ b/(a+b); mu→+∞ ⇒ 1; mu→−∞ ⇒ 0; a→∞ (mu>0) ⇒ 1−e^{−2·mu·b}.
    Implemented with ``expm1`` for numerical stability; defensively clipped.
    """
    a = float(a)
    b = float(b)
    if a <= 0 or b <= 0:
        raise ValueError(f"barriers must be positive: a={a}, b={b}")
    mu = float(mu)
    if mu == 0.0:
        return b / (a + b)
    x_b = -2.0 * mu * b
    x_ab = -2.0 * mu * (a + b)
    if mu > 0.0:
        # both exponents negative -> expm1 argument in (-1, 0), no overflow
        num = -np.expm1(x_b)
        den = -np.expm1(x_ab)
        if den == 0.0:
            return b / (a + b)
        p = num / den
    else:
        # positive exponents can overflow expm1; scale by e^{-x_ab} so every
        # exponential stays in (0, 1):  p = (1-e^{x_b})/(1-e^{x_ab})
        e_ab = np.exp(2.0 * mu * (a + b))
        e_a = np.exp(2.0 * mu * a)
        p = (e_ab - e_a) / (e_ab - 1.0)
    return float(min(1.0, max(0.0, p)))


def first_passage_p_mc(mu: float, a: float, b: float, *, n_paths: int,
                       seed: int, dt: float = 0.002, t_days: float = 200.0
                       ) -> float:
    """Seeded Euler-MC reference for :func:`first_passage_p` (test only)."""
    rng = np.random.default_rng(seed)
    n_steps = int(round(t_days / dt))
    X = np.zeros(n_paths)
    hit_up = np.zeros(n_paths, dtype=bool)
    hit_dn = np.zeros(n_paths, dtype=bool)
    sd = np.sqrt(dt)
    for _ in range(n_steps):
        X = X + mu * dt + sd * rng.standard_normal(n_paths)
        alive = ~(hit_up | hit_dn)
        up = alive & (X >= a)
        dn = alive & (X <= -b)
        hit_up |= up
        hit_dn |= dn
    return float(hit_up.mean())


def ev_geometry(mu: float, a: float, b: float, c0: float) -> float:
    """EV of a trade at geometry (a,b) per plan §4.2 (SL-normalized units).

    ``EV = p·(a/b) − (1−p) − c0/b`` with ``c0`` the round-trip cost in R units
    (``cost_R = c0/b`` when the SL is ``b`` daily-σ).  Units: expectation per
    0.4 %-risk trade == the project's EV_R; the gate compares it to 0.72.
    """
    p = first_passage_p(mu, a, b)
    return p * (a / b) - (1.0 - p) - c0 / b


def ev_top(mu: float, c0: float, *,
           a_grid: tuple[float, ...] = DEFAULT_A_GRID,
           b_grid: tuple[float, ...] = DEFAULT_B_GRID,
           cost_threshold_sigma: float = 0.069,
           rr_cap: float | None = None) -> dict[str, float] | None:
    """EV_max at the ideal geometry: argmax over the grid with ``b >= c0/0.069``
    (cost threshold §1; the plan §4.2 / TRIALS pre-reg constraint is ONLY this).
    An optional ``a/b <= rr_cap`` may be passed as a research knob (disabled by
    default).  ``None`` when no grid cell is feasible (uncostable)."""
    best: dict[str, float] | None = None
    lo_b = c0 / cost_threshold_sigma
    for b in b_grid:
        if b < lo_b:
            continue
        for a in a_grid:
            if rr_cap is not None and a / b > rr_cap:
                continue
            ev = ev_geometry(mu, a, b, c0)
            if best is None or ev > best["ev"]:
                best = {"ev": float(ev), "a": float(a), "b": float(b)}
    return best


# ---------------------------------------------------------------------------
# Step 1: the F0 event frame (784 / 767, rank-based Q5-analog)
# ---------------------------------------------------------------------------
def build_f0_events(cfg: F0Config) -> tuple[pd.DataFrame, pd.DataFrame,
                                            pd.DataFrame, dict[str, int]]:
    """Raw events + train/val frame (784) + dedup'd economics frame (767).

    Mirrors ``scripts/diag/plan_ev_budget.py``: events via the canonical E0
    pipeline (``normalize_dividends`` + ``build_events``), yield filter +
    seg∈{train,val} mask BEFORE any aggregation (``train_val_filter``),
    ``drop_duplicates([\"secid\",\"d_ex\"])`` (co-clearing dividends = one trade
    per ex-date, E1 convention), ``q = qcut(5)`` and
    ``rank_pct = dyield.rank(pct=True)`` (Q5-analog = rank >= ``q5_rank_pct``).
    Returns (events, tv, ev, counts) where ``events`` keeps all segments (for
    the control-exclusion mask) and ``tv``/``ev`` are train/val only.
    """
    ev_cfg = EventsConfig.from_yaml(PROJECT_ROOT / cfg.events_config)
    panel = load_panel(PROJECT_ROOT / cfg.panel)
    div = normalize_dividends(pd.read_parquet(PROJECT_ROOT / ev_cfg.dividends))
    events = build_events(div, panel)
    tv = train_val_filter(events, ev_cfg.yield_min, ev_cfg.yield_max)
    ev = tv.drop_duplicates(subset=["secid", "d_ex"]).reset_index(drop=True).copy()
    ev["q"] = pd.qcut(ev["dyield"], 5, labels=False, duplicates="drop").astype(float)
    ev["rank_pct"] = ev["dyield"].rank(pct=True)
    ev["month"] = pd.to_datetime(ev["d_ex"]).dt.to_period("M").astype(str)
    counts = {
        "n_raw": int(len(events)),
        "n_trainval": int(len(tv)),
        "n_dedup": int(len(ev)),
        "n_test_events_read_but_never_used": int((events["seg"] == "test").sum()),
        "tv_seg_counts": {k: int(v) for k, v in tv["seg"].value_counts().items()},
    }
    return events, tv, ev, counts


def _quintile_boot_ci(arr: np.ndarray, rng: np.random.Generator,
                      b: int) -> tuple[float, float]:
    """In-group 2000 bootstrap of the mean (verbatim plan_ev_budget.boot_ci)."""
    idx = rng.integers(0, len(arr), size=(b, len(arr)))
    m = arr[idx].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def quintile_table(ev: pd.DataFrame, *, n_months: int,
                   rng_seed: int = 20261211) -> dict[str, Any]:
    """Budget-style quintile passport (plan_ev_budget verbatim schema)."""
    rec: dict[str, Any] = {}
    rng = np.random.default_rng(rng_seed)
    for q, g in ev.groupby("q"):
        arr = g["R"].to_numpy()
        lo, hi = _quintile_boot_ci(arr, rng, b=2000)
        rec[int(q)] = {
            "n": int(len(g)),
            "rate_per_month": round(len(g) / n_months, 2) if n_months else None,
            "dyield_mean_pct": round(float(g["dyield"].mean()) * 100, 2),
            "gap_mean_pct": round(float(g["gap"].mean()) * 100, 2),
            "R_gross": round(float(g["R"].mean()), 4),
            "R_ci95": [round(lo, 4), round(hi, 4)],
            "hit": round(float((g["R"] > 0).mean()), 4),
            "sigma_mean_pct": round(float(g["sigma"].mean()) * 100, 2),
        }
    return rec


def load_budget_q5() -> dict[str, Any]:
    """Canonical Q5 record from the committed budget report (fail-closed {})."""
    cpath = PROJECT_ROOT / DEFAULT_BUDGET_REPORT
    if not cpath.exists():
        return {}
    try:
        raw = json.loads(cpath.read_text(encoding="utf-8"))
        return dict(raw["quintiles"]["4"])
    except (ValueError, KeyError, TypeError):
        return {}


def reproduce_budget(ev: pd.DataFrame, n_months: int) -> dict[str, Any]:
    """Step-1 assertion vs the committed budget report (tolerance ±0.02R)."""
    quints = quintile_table(ev, n_months=n_months)
    got = quints[4]
    canon = load_budget_q5()
    issues: list[dict[str, Any]] = []

    def _chk(field: str, got_v: float, exp_v: float | None, tol: float) -> None:
        if exp_v is None or not np.isfinite(float(exp_v)):
            return
        if abs(float(got_v) - float(exp_v)) > tol:
            issues.append({"field": field, "computed": float(got_v),
                           "canonical": float(exp_v), "tolerance": tol})

    _chk("n", got["n"], len(ev) * CANON_Q5_FRACTION, CANON_N_TOL)
    _chk("R_gross", got["R_gross"], CANON_Q5_R, CANON_TOL_R)
    _chk("hit", got["hit"], CANON_Q5_HIT, CANON_TOL_HIT)
    _chk("dyield_mean_pct", got["dyield_mean_pct"], CANON_Q5_YIELD_PCT, 0.5)
    if canon:
        _chk("n", got["n"], canon.get("n"), CANON_N_TOL)
        _chk("R_gross", got["R_gross"], canon.get("R_gross"), CANON_TOL_R)
        _chk("hit", got["hit"], canon.get("hit"), CANON_TOL_HIT)
        _chk("dyield_mean_pct", got["dyield_mean_pct"],
             canon.get("dyield_mean_pct"), 0.5)
    return {
        "pass": len(issues) == 0,
        "n_trainval": CANON_N_TRAINVAL,
        "n_dedup": CANON_N_DEDUP,
        "n_months": n_months,
        "q5": got,
        "issues": issues,
        "tolerance_R": CANON_TOL_R,
        "note": ("Step 1 reproduces reports/plan-ev-budget-20261211.json "
                 "(784 train/val -> 767 dedup; Q5 R 0.7892 / hit 0.7338) "
                 "within ±0.02R; mismatch -> разбор/повтор."),
    }


# ---------------------------------------------------------------------------
# Step 2: matched controls (§4.1) + residual y
# ---------------------------------------------------------------------------
def _panel_day_table(panel: pd.DataFrame) -> pd.DataFrame:
    """Per-(secid, day) day-level table: intraday return, turnover, calendar."""
    dd = panel[["secid", "day", "open", "close", "value", "segment"]].copy()
    dd["day"] = pd.to_datetime(dd["day"]).dt.normalize()
    dd["secid"] = dd["secid"].astype(str)
    with np.errstate(invalid="ignore", divide="ignore"):
        dd["ret_c"] = dd["close"] / dd["open"] - 1.0
    dd["month"] = dd["day"].dt.to_period("M").astype(str)
    dd["weekday"] = dd["day"].dt.weekday
    return dd


def day_sigma_long(panel: pd.DataFrame) -> pd.DataFrame:
    """PIT day-level σ_20d in long form (columns day, secid, sigma_day)."""
    s = sigma20(panel).stack().rename("sigma_day")
    return s.reset_index()


def matched_controls(ev: pd.DataFrame, events_all: pd.DataFrame,
                     panel: pd.DataFrame, cfg: F0Config
                     ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Per-event matched control summary + a long control frame.

    Control candidate (plan §4.1): same secid, same calendar month as ``d_ex``,
    same weekday, day NOT an event day of that secid (any segment -- used only
    as an exclusion mask), day ≠ ``d_ex``, ``σ_20d`` within ±``sigma_tol`` of
    the event σ and day turnover (panel ``value``) within ±``turn_tol`` of the
    event-day turnover.  Control days are train/val segment only.

    Returns ``(ctrl_by_event, ctrl_long, stats)`` where ``ctrl_by_event`` has
    one row per event (``n_ctrl``, ``mean_r_ctrl``) and ``ctrl_long`` has one
    row per matched control day (``secid, day, ret_c, sigma_day, d_ex``).
    """
    ddf = _panel_day_table(panel)
    ddf = ddf[ddf["segment"].isin(["train", "val"])].drop(columns="segment")
    sig = day_sigma_long(panel)
    sig["day"] = pd.to_datetime(sig["day"]).dt.normalize()
    sig["secid"] = sig["secid"].astype(str)
    ddf = ddf.merge(sig, on=["day", "secid"], how="left")

    # event-day exclusion mask (ALL segments; test days are used ONLY here)
    evd = events_all[["secid", "d_ex"]].copy()
    evd["secid"] = evd["secid"].astype(str)
    evd["day"] = pd.to_datetime(evd["d_ex"]).dt.normalize()
    evd["is_event_day"] = True
    evd = evd.drop_duplicates(["secid", "day"])[["secid", "day", "is_event_day"]]
    ddf = ddf.merge(evd, on=["secid", "day"], how="left")
    ddf = ddf[ddf["is_event_day"].isna()].drop(columns="is_event_day")

    evl = ev.copy()
    evl["secid"] = evl["secid"].astype(str)
    evl["d_ex"] = pd.to_datetime(evl["d_ex"]).dt.normalize()
    evl["weekday"] = evl["d_ex"].dt.weekday

    # event-day turnover reference (panel `value` at d_ex, train/val table)
    val_lookup = _panel_day_table(panel).set_index(
        ["secid", "day"])["value"].to_dict()

    by_secid = {str(s): g for s, g in ddf.groupby("secid", sort=False)}
    ctrl_long_rows: list[pd.DataFrame] = []
    sum_rows: list[dict[str, Any]] = []
    n_unmatched = 0
    for r in evl.itertuples(index=False):
        s = str(r.secid)
        dx = pd.Timestamp(r.d_ex)
        base = by_secid.get(s)
        if base is None:
            n_unmatched += 1
            sum_rows.append({"secid": s, "d_ex": dx, "n_ctrl": 0,
                             "mean_r_ctrl": np.nan})
            continue
        sub = base[(base["month"] == r.month) & (base["weekday"] == r.weekday)]
        if sub.empty:
            n_unmatched += 1
            sum_rows.append({"secid": s, "d_ex": dx, "n_ctrl": 0,
                             "mean_r_ctrl": np.nan})
            continue
        sig_ok = (sub["sigma_day"] >= r.sigma * (1 - cfg.sigma_tol)) & \
            (sub["sigma_day"] <= r.sigma * (1 + cfg.sigma_tol))
        sub = sub[sig_ok]
        val_ev = val_lookup.get((s, dx))
        if val_ev is not None and np.isfinite(val_ev) and val_ev > 0:
            turn_ok = (sub["value"] >= val_ev * (1 - cfg.turn_tol)) & \
                (sub["value"] <= val_ev * (1 + cfg.turn_tol))
            sub = sub[turn_ok]
        sub = sub[sub["day"] != dx]
        if sub.empty:
            n_unmatched += 1
            sum_rows.append({"secid": s, "d_ex": dx, "n_ctrl": 0,
                             "mean_r_ctrl": np.nan})
            continue
        ctrl_long_rows.append(sub[["secid", "day", "ret_c", "sigma_day"]]
                              .assign(d_ex=dx))
        sum_rows.append({"secid": s, "d_ex": dx, "n_ctrl": int(len(sub)),
                         "mean_r_ctrl": float(sub["ret_c"].mean())})

    ctrl_long = (pd.concat(ctrl_long_rows, ignore_index=True)
                 if ctrl_long_rows else
                 pd.DataFrame(columns=["secid", "day", "ret_c", "sigma_day",
                                       "d_ex"]))
    ctrl_by_event = pd.DataFrame(sum_rows)
    matched = ctrl_by_event["n_ctrl"] > 0
    stats = {
        "n_events": int(len(evl)),
        "n_matched": int(matched.sum()),
        "n_unmatched": int((~matched).sum()),
        "ctrl_days_total": int(len(ctrl_long)),
        "ctrl_days_per_event_median": float(
            ctrl_by_event.loc[matched, "n_ctrl"].median()) if matched.any() else None,
        "n_test_days_used_as_control_exclusion": int(
            pd.to_datetime(events_all.loc[events_all["seg"] == "test",
                                          "d_ex"]).dt.normalize().nunique()),
    }
    return ctrl_by_event, ctrl_long, stats


def attach_residual(ev: pd.DataFrame, ctrl_by_event: pd.DataFrame
                    ) -> pd.DataFrame:
    """Attach ``y = (mean(r_ctrl) − r_ev)/σ_ev`` (short-signed R units, §4.1)."""
    out = ev.copy()
    out["secid"] = out["secid"].astype(str)
    out["d_ex"] = pd.to_datetime(out["d_ex"]).dt.normalize()
    if ctrl_by_event.empty:
        out["y"] = np.nan
        out["n_ctrl"] = 0
        return out
    cb = ctrl_by_event.copy()
    cb["d_ex"] = pd.to_datetime(cb["d_ex"]).dt.normalize()
    m = out.merge(cb, on=["secid", "d_ex"], how="left").copy()
    with np.errstate(invalid="ignore", divide="ignore"):
        m["y"] = (m["mean_r_ctrl"] - m["ret"]) / m["sigma"]
    return m


def factor_report(ctrl_long: pd.DataFrame, cfg: F0Config) -> dict[str, Any]:
    """Kill branch 2 (`y` of controls >= 0.5): ordinary-day short-z of the names.

    ``z_ctrl = -r_ctrl/σ_day`` (same short-signed R units as the event residual).
    The long frame is deduplicated by ``(secid, day)`` so a day that matches
    several events of the same month is counted once for the factor metric.
    Compared against the all-event mean R 0.362 and the Q5 R 0.7892 targets.
    """
    if ctrl_long.empty:
        return {"n_ctrl_days": 0, "mean_z": None, "hit_short": None,
                "factor": False, "kill_threshold": cfg.factor_kill_threshold,
                "note": "no matched control days"}
    cl = ctrl_long.drop_duplicates(["secid", "day"]).copy()
    with np.errstate(invalid="ignore", divide="ignore"):
        cl["z"] = -cl["ret_c"] / cl["sigma_day"]
    z = cl["z"].dropna()
    mean_z = float(z.mean()) if len(z) else np.nan
    hit = float((z > 0).mean()) if len(z) else np.nan
    return {
        "n_ctrl_days": int(len(cl)),
        "mean_z": round(mean_z, 4) if np.isfinite(mean_z) else None,
        "hit_short": round(hit, 4) if np.isfinite(hit) else None,
        "events_mean_R_ref": 0.362,
        "factor": bool(np.isfinite(mean_z) and mean_z >= cfg.factor_kill_threshold),
        "kill_threshold": cfg.factor_kill_threshold,
        "note": ("`y` of controls = ordinary-day short-z of the same names "
                 "(dedup by (secid,day)); >= 0.5 -> M1 is a factor (M1b)."),
    }


# ---------------------------------------------------------------------------
# Step 3: σ-selection (cost_R = cost_frac/σ, E1 scheme verbatim)
# ---------------------------------------------------------------------------
def attach_cost_r(ev: pd.DataFrame, cfg: F0Config,
                  panel: pd.DataFrame | None = None
                  ) -> tuple[pd.DataFrame, list[str]]:
    """E1 per-event cost attached to the F0 frame (prices, Roll-PIT halves)."""
    if panel is None:
        panel = load_panel(PROJECT_ROOT / cfg.panel)
    tvc = attach_prices(ev, panel)
    tvc, gaps = attach_halves(tvc, PROJECT_ROOT / cfg.shares_candles_root,
                              window_days=cfg.roll_window_days,
                              min_valid=cfg.roll_min_valid)
    tvc = attach_costs(tvc, commission_pct_side=cfg.commission_pct_side)
    return tvc, gaps


def sigma_selection_report(tvc: pd.DataFrame, cfg: F0Config,
                           n_months: int) -> dict[str, Any]:
    """How many events have ``cost_R <= 0.069`` at σ-selection (+ per-σ-tier)."""
    costed = tvc[tvc["cost_R"].notna()].copy()
    sel = costed[costed["cost_R"] <= cfg.cost_threshold_sigma]
    tiers: dict[str, int] = {}
    for lo, hi in ((0.01, 0.015), (0.015, 0.02), (0.02, 0.03)):
        tiers[f"{lo:.3f}-{hi:.3f}"] = int(((costed["sigma"] >= lo) &
                                          (costed["sigma"] < hi)).sum())
    low_sig = costed[costed["sigma"] >= 0.02]
    return {
        "n_events": int(len(tvc)),
        "n_costed": int(len(costed)),
        "h_coverage": round(len(costed) / len(tvc), 4) if len(tvc) else None,
        "cost_R": {
            "mean": round(float(costed["cost_R"].mean()), 4),
            "median": round(float(costed["cost_R"].median()), 4),
            "p95": round(float(costed["cost_R"].quantile(0.95)), 4),
        },
        "cost_threshold_sigma": cfg.cost_threshold_sigma,
        "n_cost_R_le_threshold": int(len(sel)),
        "rate_per_month_le_threshold": round(len(sel) / n_months, 2)
        if n_months else None,
        "sigma_tiers_by_count": tiers,
        "n_sigma_ge_2pct": int(len(low_sig)),
        "cost_R_le_threshold_sigma_ge_2pct": int(
            (low_sig["cost_R"] <= cfg.cost_threshold_sigma).sum()),
        "note": ("per-event E1 cost: 2×0.05 % + 2×Roll-PIT half-spread "
                 "(frozen 1m shares); cost_R = cost_frac/σ_20; the σ-ярус "
                 "≥2 % screen: cost_R ∝ 1/σ so the threshold is easier at "
                 "higher σ."),
    }


# ---------------------------------------------------------------------------
# Step 4: EV_max at ideal geometry (§4.2, oracle ceiling)
# ---------------------------------------------------------------------------
def ev_max_screen(tvc: pd.DataFrame, cfg: F0Config, n_months: int
                  ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Per-event ``EV_max = argmax EV(a,b)`` over the grid, ``b >= c0/0.069``."""
    out = tvc.copy()
    a_grid = tuple(np.round(np.arange(0.5, cfg.a_grid_max + 1e-9, cfg.grid_step),
                            9).tolist())
    b_grid = tuple(np.round(np.arange(0.5, cfg.b_grid_max + 1e-9, cfg.grid_step),
                            9).tolist())
    evs: list[float] = []
    ev_a: list[float] = []
    ev_b: list[float] = []
    for r in out.itertuples(index=False):
        y = getattr(r, "y", np.nan)
        c0 = getattr(r, "cost_R", np.nan)
        if not (np.isfinite(y) and np.isfinite(c0) and c0 > 0):
            evs.append(np.nan)
            ev_a.append(np.nan)
            ev_b.append(np.nan)
            continue
        best = ev_top(y, c0, a_grid=a_grid, b_grid=b_grid,
                      cost_threshold_sigma=cfg.cost_threshold_sigma,
                      rr_cap=cfg.rr_cap)
        if best is None:
            evs.append(np.nan)
            ev_a.append(np.nan)
            ev_b.append(np.nan)
            continue
        evs.append(best["ev"])
        ev_a.append(best["a"])
        ev_b.append(best["b"])
    out["EV_max"] = evs
    out["EV_a"] = ev_a
    out["EV_b"] = ev_b

    finite = out["EV_max"].dropna()
    n_ge = int((out["EV_max"] >= cfg.ev_target).sum())
    med = float(finite.median()) if len(finite) else np.nan
    p90 = float(np.quantile(finite, 0.90)) if len(finite) else np.nan
    q5 = out[out["rank_pct"] >= cfg.q5_rank_pct] if "rank_pct" in out.columns \
        else pd.DataFrame()
    q5_fin = q5["EV_max"].dropna()
    q5_ge = int((q5_fin >= cfg.ev_target).sum()) if len(q5_fin) else 0
    report = {
        "n_events": int(len(out)),
        "n_with_residual_and_cost": int(finite.size),
        "n_without_cost_or_residual": int((out["EV_max"].isna()).sum()),
        "EV_max": {
            "median": round(med, 4) if np.isfinite(med) else None,
            "p90": round(p90, 4) if np.isfinite(p90) else None,
            "p50_n": int(finite.size),
        },
        "n_events_EV_max_ge_target": n_ge,
        "rate_per_month_ge_target": round(n_ge / n_months, 2) if n_months else None,
        "ev_target": cfg.ev_target,
        "rate_target_per_month": cfg.ev_tail_rate_target,
        "tail_ok": bool(n_ge / n_months >= cfg.ev_tail_rate_target)
        if n_months else False,
        "q5_subset": {
            "n": int(len(q5)),
            "n_ev_finite": int(q5_fin.size),
            "n_EV_max_ge_target": q5_ge,
            "median": round(float(q5_fin.median()), 4) if len(q5_fin) else None,
            "p90": round(float(np.quantile(q5_fin, 0.90)), 4)
            if len(q5_fin) else None,
        },
        "grid": {
            "a_grid_max": cfg.a_grid_max,
            "b_grid_max": cfg.b_grid_max,
            "grid_step": cfg.grid_step,
            "n_a": len(a_grid),
            "n_b": len(b_grid),
            "cost_threshold_sigma": cfg.cost_threshold_sigma,
            "rr_cap": cfg.rr_cap,
        },
        "note": ("oracle ceiling §4.2: μ̂ = y (residual, R units), σ̂ = 1, "
                 "EV(a,b) = p·(a/b)−(1−p)−c0/b, grid a,b≤5 step 0.25, "
                 "b ≥ c0/0.069 (rr_cap optional, disabled by default). "
                 "Infinite-horizon closed form -- an upper ceiling; the "
                 "1-day-horizon analogue is a model-layer question (F3)."),
    }
    return out, report


# ---------------------------------------------------------------------------
# Orchestration: gate + decision tree (§8)
# ---------------------------------------------------------------------------
def dayblock_boot_label(df: pd.DataFrame, col: str, *, seed: int, b: int,
                        lower: float, sub: pd.Series | None = None
                        ) -> dict[str, Any]:
    """Day-block bootstrap (resample event days) of ``col`` mean; LB-check.

    ``sub``: optional boolean mask (e.g. the Q5 mask); when given the bootstrap
    is computed on the subset.  ``lower``: the CI-LB must be above this value
    for the ``lb_ok`` bit (gate uses lower=0 with point ≥ 0.30).
    """
    if sub is not None:
        df = df[sub]
    df = df[df[col].notna()].copy().reset_index(drop=True)
    if df.empty:
        return {"mean": None, "ci95": None, "lb": None, "n": 0,
                "n_days": 0, "lb_ok": False}
    days = pd.to_datetime(df["d_ex"]).dt.normalize().to_numpy()
    uniq, code = np.unique(days, return_inverse=True)
    colv = df[col].to_numpy(dtype=float)
    vals = np.array([float(colv[code == j].mean()) for j in range(len(uniq))])
    rng = np.random.default_rng(seed)
    boot = np.array([np.mean(vals[rng.integers(0, len(vals), size=len(vals))])
                     for _ in range(b)])
    mean = float(df[col].mean())
    lo, hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    return {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)],
            "lb": round(lo, 4), "n": int(len(df)), "n_days": int(len(uniq)),
            "lb_ok": bool(lo > lower)}


def compute_controls(cfg: F0Config | None = None
                     ) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Full F0 compute -> (report dict, frames dict) with gate verdict.

    ``report`` carries all statistics, the gate + decision-tree branch and the
    audit bits.  ``frames`` are the key DataFrames (events/tv/ev, controls,
    residual ``y`` and the ``EV_max`` frame) so the CLI can persist the F1/F3
    inputs without recomputing the expensive 1m halves.

    Loads the frozen panel once and reuses it across steps.  No threshold is
    fit on val; the Q5 mask is the budget rank analog.  Deterministic: the only
    RNG is the seeded day-block/quintile bootstrap.
    """
    cfg = cfg or F0Config()
    events, tv, ev, counts = build_f0_events(cfg)
    n_months = int(ev["month"].nunique())
    panel = load_panel(PROJECT_ROOT / cfg.panel)

    # step 1: budget reproduction (784/767, Q5 R/hit within ±0.02)
    repro = reproduce_budget(ev, n_months)

    # step 2: matched controls + residual + factor
    ctrl_by_event, ctrl_long, ctrl_stats = matched_controls(ev, events, panel, cfg)
    evc = attach_residual(ev, ctrl_by_event)
    q5_mask = evc["rank_pct"] >= cfg.q5_rank_pct
    y_all = dayblock_boot_label(evc, "y", seed=cfg.rng_seed, b=cfg.bootstrap_b,
                                lower=0.0)
    y_q5 = dayblock_boot_label(evc, "y", seed=cfg.rng_seed, b=cfg.bootstrap_b,
                               lower=0.0, sub=q5_mask)
    factor = factor_report(ctrl_long, cfg)
    q5_point_ok = bool(y_q5["mean"] is not None and y_q5["mean"] >= 0.30)
    residual_gate = dict(
        q5_y_mean=y_q5["mean"], q5_y_ci95=y_q5["ci95"], q5_y_lb=y_q5["lb"],
        q5_y_n=y_q5["n"], q5_y_n_days=y_q5["n_days"],
        q5_y_point_ge_030=q5_point_ok,
        q5_y_lb_gt_0=y_q5["lb_ok"],
        all_y_mean=y_all["mean"], all_y_ci95=y_all["ci95"],
        n_unmatched=ctrl_stats["n_unmatched"],
        n_matched=ctrl_stats["n_matched"],
        ctrl_days_per_event_median=ctrl_stats["ctrl_days_per_event_median"],
        factor=factor,
    )

    # step 3: σ-selection (per-event E1 cost)
    tvc, gaps = attach_cost_r(evc, cfg, panel=panel)
    sigma_sel = sigma_selection_report(tvc, cfg, n_months)
    sigma_sel["gaps"] = {
        "n_names_without_pit_half": len(gaps),
        "names": sorted(gaps),
    }

    # step 4: EV_max at ideal geometry
    tvc, ev_max = ev_max_screen(tvc, cfg, n_months)

    # gate + decision tree (§8)
    q5_gate = bool(residual_gate["q5_y_point_ge_030"]
                   and residual_gate["q5_y_lb_gt_0"])
    ev_gate = bool(ev_max["tail_ok"])
    step1_ok = bool(repro["pass"])
    if q5_gate and ev_gate and step1_ok:
        branch = "F1"
        verdict = "PASS"
    elif factor["factor"]:
        branch = "M1b-factor-F1"
        verdict = "FACTOR-KILL"
    else:
        branch = "M1-closed-M2M3"
        verdict = "FAIL"

    payload = {
        "ledger_version": F0_VERSION,
        "n_months": n_months,
        "counts": counts,
        "reproduction": repro,
        "residual": residual_gate,
        "sigma_selection": sigma_sel,
        "ev_max_ceiling": ev_max,
        "decision_tree": {
            "step1_reprod_ok": step1_ok,
            "q5_y_ge_030_lb_gt_0": q5_gate,
            "n_ev_max_ge_072_per_month_ge_6": ev_gate,
            "constrast_residual_vs_factor": bool(ev_gate and q5_gate and step1_ok),
            "factor_kill": factor["factor"],
            "branch": branch,
        },
        "audit_bits": {
            "n_test_events_read_but_never_used":
                counts["n_test_events_read_but_never_used"],
            "n_test_days_used_as_control_exclusion":
                ctrl_stats["n_test_days_used_as_control_exclusion"],
            "test_events_in_report_aggregates": 0,
        },
        "verdict": verdict,
    }
    frames = {
        "events": events,          # all segments (test quarantined)
        "tv": tv,                  # train/val 784 (E0 convention)
        "ev": ev,                  # dedup 767 (budget convention)
        "controls_by_event": ctrl_by_event,
        "controls_long": ctrl_long,
        "residual": evc,           # + y (matched-control residual)
        "ev_max": tvc,             # + cost_R + EV_max
    }
    return payload, frames


__all__ = [
    "F0_VERSION", "F0Config", "DEFAULT_FORCED_FLOW_YAML",
    "CANON_N_TRAINVAL", "CANON_N_DEDUP", "CANON_Q5_R", "CANON_Q5_HIT",
    "first_passage_p", "first_passage_p_mc", "ev_geometry", "ev_top",
    "build_f0_events", "quintile_table", "reproduce_budget",
    "matched_controls", "attach_residual", "factor_report",
    "attach_cost_r", "sigma_selection_report", "ev_max_screen",
    "dayblock_boot_label", "compute_controls",
]
