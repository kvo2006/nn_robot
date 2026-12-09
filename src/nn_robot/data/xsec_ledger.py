"""ΣIR²-ledger instrument (PLAN-20261209f, wave F0).

Purpose
-------
A public, testable component-ledger for the IC-first book:
  * component passport   -- judge quadruple output for each signal (train+val);
  * direct monthly-sum cost ladder -- the *corrected* measure
    (per-month sums of gross/turnover on actually-active days, IR = mean/std;
    NOT the ``turn*21`` formula that inflated the old 0.412/0.416 figures);
  * corr-matrix machinery -- Pearson corr of daily rank-IC series (rho-bar);
  * IR_p projection       -- ``IR_p = IR_c*sqrt(n/(1+(n-1)*rho))`` + sensitivity
    grid (PLAN §1);
  * budget audit (PLAN §10) -- Appendix A (14 positions) vs the 0.822 target.

Wave F0 registers ``lowturn`` as component #1 (PLAN §5, row F0):
gross IR 0.345/0.385 (train/val), net 0.110/0.144 @7 bp, cost-ladder
7/5/3/2/1/0 bp, IR_p(14, 0.10) printed, direct monthly-sum count matches the
plan numbers (gross 0.5704 %/mo, sigma 1.6529, <=2% deviation).

Guarantees (mirror S0 judge):
  * ``test`` rows are read from the panel by pandas but NEVER enter a
    statistic: only ``train``/``val`` keys are produced anywhere; the audit bit
    ``n_test_days_read_but_never_used`` is carried in the report.
  * frozen panel / canonical baseline are read-only inputs.
  * pure compute, no RNG -> byte-deterministic (modulo run-id/git-sha/utc).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from nn_robot.data.xsec_eval import (MIN_NAMES_FOR_STAT, TOL_IC, TOL_SHARPE,
                                     TOL_TURN, XsecJudgeConfig, build_book,
                                     build_judge_frames, daily_ic, day_mask,
                                     diff_vs_baseline, evaluate_signal,
                                     lowturn_signal)

DEFAULT_XSEC_LEDGER_YAML = "configs/xsec_ledger.yaml"

# --- PLAN-20261209f constants (checked by tests, not magic) ----------------
BUDGET_TARGET_IR_P = 0.822          # monthly IR_p target  (0.822^2 = 0.676)
BUDGET_SIGMA_IR2 = 0.676            # sum of squared component IRs
SIGMA_MAX_PCT_MO = 3.65             # sigma that keeps monthly DD p5 >= -3 %
LADDER_TOL_REL = 0.02               # <=2% vs plan direct-count numbers (F0 gate)

# PLAN §10 Appendix A: net IR_цель (per month) for the 14 positions.
# Component #1 uses 0.28 (measured lowturn net @2 bp), not gross 0.345 --
# the budget audit is on *net* quality.  Sum = 3.13 -> mean 0.2236 (~0.223).
APPENDIX_A_NET_IR = (0.28, 0.25, 0.25, 0.20, 0.25, 0.20,
                     0.20, 0.20, 0.20, 0.25, 0.30, 0.20, 0.20, 0.15)


class LedgerConfig(BaseModel):
    """F0 ledger config (``configs/xsec_ledger.yaml``, section ``xsec_ledger``).

    Judge knobs mirror :class:`XsecJudgeConfig` defaults so a bare config is a
    valid test config.  ``costs_bp`` drives the ladder, ``ladder_reference`` /
    ``ladder_tol_rel`` drive the F0 direct-count gate.
    """

    panel: str = "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
    baseline_report: str = "reports/xsec-s0-baseline.json"
    hold: int = Field(default=5, ge=1)
    cost_one_way: float = Field(default=0.0007, gt=0.0)   # passport net basis
    min_names_per_day: int = Field(default=40, ge=2)
    min_names_for_stat: int = Field(default=MIN_NAMES_FOR_STAT, ge=2)
    side_frac: float = Field(default=0.20, gt=0.0, lt=0.5)
    value_window: int = Field(default=20, ge=2)
    value_min_periods: int = Field(default=12, ge=1)
    costs_bp: tuple[float, ...] = (7.0, 5.0, 3.0, 2.0, 1.0, 0.0)

    # F0 gate: direct monthly-sum count must match the plan's measured numbers
    ladder_reference: dict[str, dict[str, float]] = Field(
        default_factory=lambda: {"train": {"gross_pct_mo": 0.5704,
                                           "sigma_pct_mo": 1.6529}})
    ladder_tol_rel: float = Field(default=LADDER_TOL_REL, gt=0.0, lt=1.0)

    # projections (PLAN §1 / §10)
    target_ir_p: float = Field(default=BUDGET_TARGET_IR_P, gt=0.0)
    sigma_max_pct_mo: float = Field(default=SIGMA_MAX_PCT_MO, gt=0.0)
    ns: tuple[int, ...] = (10, 14, 16, 20, 24)
    rhos: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20)
    appendix_a_n: int = Field(default=14, ge=2)
    appendix_a_rho: float = Field(default=0.10, ge=0.0, lt=1.0)
    appendix_a_net_ir: tuple[float, ...] = APPENDIX_A_NET_IR

    @classmethod
    def from_yaml(cls, path: Any = None) -> "LedgerConfig":
        import yaml

        cfg_path = Path(path if path is not None else DEFAULT_XSEC_LEDGER_YAML)
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "xsec_ledger" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'xsec_ledger' key")
        return cls.model_validate(raw["xsec_ledger"])

    def to_judge(self) -> XsecJudgeConfig:
        """View this ledger config as the S0 judge config (same knobs)."""
        return XsecJudgeConfig(
            panel=self.panel, baseline_report=self.baseline_report,
            hold=self.hold, cost_one_way=self.cost_one_way,
            min_names_per_day=self.min_names_per_day,
            min_names_for_stat=self.min_names_for_stat,
            side_frac=self.side_frac, value_window=self.value_window,
            value_min_periods=self.value_min_periods,
            signals=["lowturn"], tolerance={"rank_ic": 0.0005,
                                            "net_sharpe_mo": 0.005,
                                            "turnover_day": 0.002})


# ---------------------------------------------------------------------------
# direct monthly-sum cost ladder (the corrected measure)
# ---------------------------------------------------------------------------
def monthly_ladder(gross: pd.Series, turn: pd.Series, months: pd.Series,
                   mask: pd.Series, costs_bp: Sequence[float],
                   ) -> dict[str, Any]:
    """Direct monthly-sum cost ladder for one segment.

    Convention: per-month SUMS of gross and turnover over actually-active days
    (NOT the ``turn*21`` formula -- active days/month is 17.5/19.8, not 21).
    ``net_IR_mo = mean(net monthly sums) / std(net monthly sums, ddof=1)``.

    Degenerate: a segment with < 2 months returns ``months`` only (no stats).
    ``mask`` is a day-indexed boolean Series (train/val only, never test).
    """
    m = mask.reindex(gross.index).fillna(False).astype(bool)
    g = gross[m]
    t = turn[m]
    mm = months.reindex(g.index)
    g_mo = g.groupby(mm).sum()
    t_mo = t.groupby(mm).sum()
    n_days = g.groupby(mm).count()
    sd = float(g_mo.std(ddof=1)) if len(g_mo) >= 2 else 0.0
    out: dict[str, Any] = {
        "months": int(len(g_mo)),
        "active_days_per_month": round(float(n_days.mean()), 2),
        "gross_pct_mo": round(100 * float(g_mo.mean()), 4) if len(g_mo) else None,
        "sigma_pct_mo": round(100 * sd, 4) if len(g_mo) >= 2 else None,
        "gross_IR_mo": (round(float(g_mo.mean()) / sd, 4)
                        if len(g_mo) >= 2 and sd > 0 else None),
        "annual_gross_IR": annual_gross_ir(g_mo),
        "costs": {},
    }
    gm = float(g_mo.mean()) if len(g_mo) else 0.0
    for c in costs_bp:
        cc = c / 1e4
        net_mo = g_mo - cc * t_mo
        nsd = float(net_mo.std(ddof=1)) if len(net_mo) >= 2 else 0.0
        out["costs"][f"{c:g}bp"] = {
            "cost_pct_mo": round(100 * float((cc * t_mo).mean()), 4)
                           if len(t_mo) else None,
            "net_pct_mo": round(100 * float(net_mo.mean()), 4)
                          if len(net_mo) else None,
            "net_IR_mo": (round(float(net_mo.mean()) / nsd, 4)
                          if len(net_mo) >= 2 and nsd > 0 else None),
            "net_gross_ratio": round(float(net_mo.mean() / gm), 4) if gm else None,
        }
    return out


def annual_gross_ir(g_mo: pd.Series) -> dict[str, dict[str, Any]]:
    """Per-calendar-year gross stats of monthly sums (PLAN §2.1: IR by year)."""
    out: dict[str, dict[str, Any]] = {}
    for y, gs in g_mo.groupby(g_mo.index.year):
        sd = float(gs.std(ddof=1))
        out[str(int(y))] = {
            "months": int(len(gs)),
            "gross_pct_mo": round(100 * float(gs.mean()), 4),
            "sigma_pct_mo": round(100 * sd, 4) if sd > 0 else None,
            "gross_IR_mo": round(float(gs.mean()) / sd, 4) if sd > 0 else None,
        }
    return out


def check_ladder_reference(ladder: dict[str, Any],
                           reference: Mapping[str, float],
                           tol_rel: float) -> dict[str, Any]:
    """F0 gate: direct-count vs plan reference, relative tolerance ``tol_rel``."""
    checks: dict[str, Any] = {}
    ok = True
    for k, expected in reference.items():
        actual = ladder.get(k)
        if actual is None or expected is None:
            checks[k] = {"expected": expected, "actual": actual,
                         "rel_diff_pct": None, "ok": False}
            ok = False
            continue
        rel = abs((float(actual) - float(expected)) / float(expected))
        okk = rel <= tol_rel
        ok = ok and bool(okk)
        checks[k] = {"expected": float(expected), "actual": float(actual),
                     "rel_diff_pct": round(rel * 100.0, 4), "ok": bool(okk)}
    return {"checks": checks, "pass": bool(ok)}


# ---------------------------------------------------------------------------
# IR_p projection + budget audit (PLAN §1 / §10)
# ---------------------------------------------------------------------------
def ir_p(ir_c: float, n: int, rho: float) -> float:
    """Portfolio IR from equal component IR ``ir_c``, ``n`` comps, corr ``rho``.

    ``IR_p = IR_c * sqrt(n / (1 + (n-1)*rho))`` (PLAN §1).  n<=1 -> ir_c.
    """
    if n <= 1:
        return float(ir_c)
    denom = 1.0 + (n - 1) * rho
    if denom <= 0.0:
        raise ValueError("rho must be < 1/(n-1)")
    return ir_c * math.sqrt(n / denom)


def ir_p_table(ir_c: float, ns: Sequence[int],
               rhos: Sequence[float]) -> dict[str, dict[str, float]]:
    """Sensitivity grid n x rho for a single component quality ``ir_c``."""
    return {f"n={int(n)}": {f"rho={r:g}": round(ir_p(ir_c, n, r), 4)
                            for r in rhos} for n in ns}


def required_avg_ir(n: int, rho: float, target: float = BUDGET_TARGET_IR_P) -> float:
    """Average net component IR needed for IR_p >= ``target`` at (n, rho)."""
    if n <= 1:
        return float(target)
    return target / math.sqrt(n / (1.0 + (n - 1) * rho))


def budget_audit(ir_list: Sequence[float], n: int, rho: float,
                 sigma_max_pct_mo: float = SIGMA_MAX_PCT_MO,
                 target_ir_p: float = BUDGET_TARGET_IR_P) -> dict[str, Any]:
    """PLAN §10 audit: average component IR -> IR_p -> %/mo -> %/quarter + gap.

    ``%/mo = IR_p * sigma_max_pct_mo`` (the DD-safe sigma), quarterly is
    compounded ``(1 + %/mo)^3 - 1``.  ``gap_pct`` = how far above the average
    the required component quality is.
    """
    avg = float(np.mean([float(v) for v in ir_list]))
    proj = ir_p(avg, n, rho)
    pct_mo = proj * sigma_max_pct_mo
    pct_quarter = (1.0 + pct_mo / 100.0) ** 3 - 1.0
    req = required_avg_ir(n, rho, target_ir_p)
    return {
        "n": int(n), "rho": rho,
        "n_comps": int(len(list(ir_list))),
        "avg_net_ir_c": round(avg, 4),
        "ir_p_projected": round(proj, 4),
        "pct_mo": round(pct_mo, 4),
        "pct_quarter_pct": round(pct_quarter * 100.0, 2),
        "required_avg_ir": round(req, 4),
        "gap_pct": round((req / avg - 1.0) * 100.0, 2) if avg else None,
        "target_met": bool(proj >= target_ir_p),
        "note": ("Appendix A is the FIRST tranche only; closing the budget needs "
                 "second tranche (R3) + selection |IR_c|>=0.30 + R4 passive fills"),
    }


# ---------------------------------------------------------------------------
# corr-matrix machinery (daily rank-IC Pearson corr, rho-bar)
# ---------------------------------------------------------------------------
def daily_ic_series(signal: pd.DataFrame, r_next: pd.DataFrame,
                    el: pd.DataFrame, days_keep: pd.Series,
                    min_names: int = MIN_NAMES_FOR_STAT) -> pd.Series:
    """Daily rank-IC series for one signal on the kept days.

    ``days_keep`` must be a day-indexed boolean Series that EXCLUDES ``test``
    (the caller masks with ``seg != "test"``) -- daily IC / rho-bar are
    statistics and test days must never enter them.
    """
    mask = day_mask(el, days_keep)
    return daily_ic(signal, r_next, mask, min_names=min_names).dropna()


def component_corr(ic_series: Mapping[str, pd.Series]) -> dict[str, Any]:
    """Pearson corr of daily rank-IC series aligned on common days.

    ``rho_bar`` = mean off-diagonal correlation (None for a single component --
    measured from F1 onward; a 1x1 matrix is registered as the placeholder).
    """
    names = list(ic_series)
    if not names:
        raise ValueError("component_corr needs >= 1 signal")
    frame = pd.concat({k: ic_series[k] for k in names}, axis=1)
    frame = frame.dropna(how="any")
    if len(names) == 1:
        return {"names": names, "matrix": [[1.0]],
                "rho_bar": None, "n_common_days": int(len(frame)),
                "note": "single component -> 1x1 placeholder; rho_bar from F1"}
    corr = frame.corr(method="pearson")
    vals = corr.to_numpy()
    off = [vals[i][j] for i in range(len(names)) for j in range(i + 1, len(names))]
    rho = float(np.mean(off)) if off else None
    return {"names": names,
            "matrix": [[round(float(v), 6) for v in row] for row in vals],
            "rho_bar": round(rho, 6) if rho is not None else None,
            "n_common_days": int(len(frame)),
            "note": f"Pearson corr of daily rank-IC, {len(names)} components"}


# ---------------------------------------------------------------------------
# top-level assembly
# ---------------------------------------------------------------------------
def compute_ledger(cfg: LedgerConfig, frames: dict[str, Any],
                   baseline: dict[str, Any] | None = None,
                   ) -> dict[str, Any]:
    """Pure F0 ledger for the frozen panel (train+val only; test never enters).

    Returns the full data payload (component #1 ``lowturn`` passport + cost
    ladder + projections + audit).  ``baseline`` = canonical S0 report JSON
    (optional; drives ``s0_baseline_ok`` and the final verdict fail-closed).
    """
    low = lowturn_signal(frames["value"], cfg.value_window,
                         cfg.value_min_periods)
    judge = evaluate_signal(
        low, frames["r_next"], frames["el"], frames["active"],
        frames["seg"], frames["months"], frames["mkt"],
        cost=cfg.cost_one_way, hold=cfg.hold,
        min_names_for_stat=cfg.min_names_for_stat)
    book = build_book(low, frames["el"], frames["active"],
                      hold=cfg.hold, side=cfg.side_frac)
    turn = (book - book.shift(1)).abs().sum(axis=1)
    gross = (book * frames["r_next"]).sum(axis=1)

    ladders: dict[str, Any] = {}
    for seg in ("train", "val"):
        m = ((frames["seg"] == seg) & frames["active"])
        ladders[seg] = monthly_ladder(gross, turn, frames["months"], m,
                                      cfg.costs_bp)

    # F0 gate: train direct-count matches plan (gross 0.5704 / sigma 1.6529)
    ref_train = cfg.ladder_reference.get("train", {})
    ladder_ref = check_ladder_reference(ladders["train"], ref_train,
                                        cfg.ladder_tol_rel)
    ladder_ref_val: dict[str, Any] | None = None
    ref_val = cfg.ladder_reference.get("val")
    if ref_val:
        ladder_ref_val = check_ladder_reference(ladders["val"], ref_val,
                                                cfg.ladder_tol_rel)

    # S0 canonical diff (lowturn within |ΔIC|<=0.0005, |ΔSh|<=0.005, ...)
    diffs: dict = {}
    baseline_ok: bool | None = None
    if baseline:
        tol_dict = {"rank_ic": TOL_IC, "net_sharpe_mo": TOL_SHARPE,
                    "turnover_day": TOL_TURN}
        diffs, baseline_ok = diff_vs_baseline({"lowturn": judge}, baseline,
                                              tol_dict)

    ic_series = {"lowturn": daily_ic_series(
        low, frames["r_next"], frames["el"],
        (frames["seg"] != "test") & frames["active"],
        min_names=cfg.min_names_for_stat)}
    corr = component_corr(ic_series)

    # projections
    avg_a = float(np.mean([float(v) for v in cfg.appendix_a_net_ir]))
    proj_14 = ir_p(avg_a, cfg.appendix_a_n, cfg.appendix_a_rho)
    table = ir_p_table(avg_a, cfg.ns, cfg.rhos)
    audit = budget_audit(cfg.appendix_a_net_ir, cfg.appendix_a_n,
                         cfg.appendix_a_rho, cfg.sigma_max_pct_mo,
                         cfg.target_ir_p)
    # measured: lowturn gross quality -> what does the *measured* quality give?
    low_gross_ir = {"train": ladders["train"].get("gross_IR_mo"),
                    "val": ladders["val"].get("gross_IR_mo")}

    data = {
        "ledger_version": 1,
        "invariant": {"target_ir_p": cfg.target_ir_p,
                      "sigma_ir2": round(cfg.target_ir_p ** 2, 3),
                      "sigma_max_pct_mo": cfg.sigma_max_pct_mo},
        "components": {
            "lowturn": {
                "id": 1,
                "mechanism": "премия за ликвидность/внимание: -z20 ln(value)",
                "horizon": "F (1-5 d)", "venue": "акции MOEX TQBR",
                "status": "measured",
                "passport": judge,
                "cost_ladder": ladders,
            }
        },
        "corr_matrix": corr,
        "ir_p_projection": {
            "formula": "IR_p = IR_c * sqrt(n / (1 + (n-1)*rho))",
            "appendix_a_n": cfg.appendix_a_n,
            "appendix_a_rho": cfg.appendix_a_rho,
            "appendix_a_avg_net_ir_c": round(avg_a, 4),
            "ir_p_14_010_print": round(proj_14, 4),
            "table": table,
        },
        "budget_audit": audit,
        "measured_lowturn_gross_ir": low_gross_ir,
        "ladder_reproduced": ladder_ref,
        "ladder_reproduced_val": ladder_ref_val,
        "s0_baseline_diff": diffs,
        "s0_baseline_ok": baseline_ok,
        "audit_bits": {"n_test_days_read_but_never_used":
                       int(frames["n_test_days"])},
    }
    data["verdict"] = ledger_verdict(data)
    return data


def ledger_verdict(data: dict[str, Any]) -> str:
    """F0 verdict: PASS iff direct-count reproduced (train) AND S0 baseline ok.

    Fail-closed: a missing/unavailable baseline report is a FAIL.
    """
    ladder_ok = bool(data.get("ladder_reproduced", {}).get("pass"))
    baseline_ok = data.get("s0_baseline_ok")
    if ladder_ok and baseline_ok is True:
        return "PASS"
    return "FAIL"


def load_ledger_frames(cfg: LedgerConfig) -> dict[str, Any]:
    """Load frozen panel + build judge inputs (test read, never used)."""
    return build_judge_frames(cfg.panel, cfg.to_judge())
