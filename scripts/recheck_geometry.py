"""Re-check (research): does a bar geometry exist that makes hit>=0.70 reachable?

Goal is NOT changed: the question is only whether (k_sl, k_tp, H) can be chosen
so that the *measured* base rate is high enough for a 1.3-2.0x selector lift to
reach hit=0.70, while b_net>=1.45 keeps 9%/quarter arithmetically open.

Method (independent of label_sweep):
  1. population = rows of the FROZEN long label set (front, non-roll, ATR<=D-1);
  2. per contract the daily bars are normalised with the labeler's own
     ``_normalize_daily`` and window matrices (open/high/low/close, k=1..HMAX)
     are built once;
  3. barriers are re-scanned vectorised for each (k_sl, ratio, H) with the
     labeler's rules (SL-first on a simultaneous touch, gap fill open+slip,
     timeout = close of D+H);
  4. the replicator is validated against ``label_daily_contract`` (frozen combo
     reproduces y / barrier / r_multiple) and the cost mirror against
     ``CostModel.breakdown`` on a random sample.

Usage:
    .\\scripts\\run.ps1 scripts\\recheck_geometry.py --grid quick --run-id RECHECK-QUICK-W04
    .\\scripts\\run.ps1 scripts\\recheck_geometry.py --grid final --run-id RECHECK-FINAL-A \\
        --acceptance-rule adr0020
    .\\scripts\\run.ps1 scripts\\recheck_geometry.py --grid corridor \\
        --run-id RECHECK-CORRIDOR-A --acceptance-rule adr0020
    .\\scripts\\run.ps1 scripts\\recheck_geometry.py --reconcile
    .\\scripts\\run.ps1 -m pytest -q     # full suite unaffected (research script)

Acceptance rule lives in ONE source -- ``configs/label_geometry_acceptance.yaml``
(profiles ``adr0020`` = ADR-0020 §2, active by default, and ``legacy_script`` =
the pre-W0.4 inline rule, kept for reproduction). ``metrics_for`` delegates the
``eligible`` flag to ``labels_v2.acceptance`` (no second inline rule).
``--reconcile`` writes ``reports/geometry-acceptance-reconciliation.{md,json}``
for all 66 points of the final+corridor grids from the ``*-A`` run reports,
evaluating BOTH profiles on the same metrics and cross-checking that every
number equals the frozen reports (diff only by the eligibility flag).

Evidence (committed): ``reports/recheck-geometry-*.json|.md``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from nn_robot.backtest.costs import CostModel, CostsConfig
from nn_robot.data.front_v2 import load_daily_lake
from nn_robot.data.labels_v2 import (
    LabelsV2Config,
    _normalize_daily,
    acceptance,
    label_daily_contract,
    load_label_geometry_acceptance,
)

ROOT = Path(".")
FRONT = ROOT / "data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet"
FROZEN_LABELS = ROOT / "data/processed/labels_v2/RUN-20261201-112000-b4cbe99/long"
DAILY = [
    ROOT / "data/raw/moex_iss/daily/RUN-20261128-211210-3fe426b",
    ROOT / "data/raw/moex_iss_v2/RUN-20261130-214437-b199927/daily",
]
FAMILIES = ROOT / "configs/contract_families.yaml"
LABELS_CFG = ROOT / "configs/labels_v2.yaml"
REPORTS = ROOT / "reports"
HMAX = 30
DAILY_TURNOVER = 5_000_000.0          # tier-1 base, same as label_sweep
MAX_COST_R = 0.10                     # engine c_R filter (ADR-0018)
POSITION_CAP = 3                      # risk limit: <=3 concurrent positions
TRADING_DAYS_PER_MONTH = 21.0

GRIDS = {
    "quick": ([1.5, 2.0], [1.55, 2.0], [7, 14]),
    "corridor": ([0.75, 1.0, 1.25, 1.5], [1.45, 1.55, 1.7, 1.9], [14, 20, 30]),
    "final": ([1.0, 1.25, 1.5], [1.55, 1.6, 1.65], [20, 30]),
    "full": ([0.75, 1.0, 1.25, 1.5, 2.0, 2.5],
             [1.3, 1.45, 1.55, 1.7, 1.9, 2.0],
             [7, 10, 14, 20, 30]),
}



def load_families() -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    raw = yaml.safe_load(FAMILIES.read_text(encoding="utf-8"))["families"]
    mpp = {k: float(v["mpp"]) for k, v in raw.items()}
    fee = {k: float(v["fee"]) for k, v in raw.items()}
    go = {k: float(v["go_ratio"]) for k, v in raw.items()}
    return mpp, fee, go


def cost_mirror(df: pd.DataFrame, sec2asset: dict[str, str],
                mpp: dict[str, float], fee: dict[str, float],
                go: dict[str, float], cfg: CostsConfig) -> pd.DataFrame:
    """Exact vectorised mirror of ``CostModel.breakdown`` (as in label_sweep)."""
    out = df.copy()
    assets = out["contract_id"].astype(str).map(sec2asset)
    m = assets.map(lambda a: mpp.get(a, np.nan)).astype(float)
    f = assets.map(lambda a: fee.get(a, np.nan)).astype(float)
    g = assets.map(lambda a: go.get(a, np.nan)).astype(float)
    notional = out["entry"].astype(float) * m
    sl_dist = (out["entry"] - out["sl"]).abs() * m
    tier = 0.040 / 100.0
    base = notional * g if cfg.commission_basis == "margin" else notional
    cash = 2.0 * (base * tier + f)
    slip_bps = cfg.entry_bps + cfg.stop_market_bps
    c_r = (cash + notional * slip_bps / 10000.0) / sl_dist
    out["c_R"] = np.where(np.isfinite(c_r) & (sl_dist > 0), c_r, np.nan)
    out["cost_ok"] = out["c_R"] <= MAX_COST_R
    return out


def window_matrices(bars: pd.DataFrame) -> dict[str, np.ndarray]:
    o = bars["OPEN"].to_numpy(float)
    hi = bars["HIGH"].to_numpy(float)
    lo = bars["LOW"].to_numpy(float)
    cl = bars["CLOSE"].to_numpy(float)
    n = len(bars)
    win = {"open": np.full((n, HMAX), np.nan), "high": np.full((n, HMAX), np.nan),
           "low": np.full((n, HMAX), np.nan), "close": np.full((n, HMAX), np.nan)}
    for k in range(HMAX):
        j = np.arange(n) + 1 + k
        ok = j < n
        win["open"][ok, k] = o[j[ok]]
        win["high"][ok, k] = hi[j[ok]]
        win["low"][ok, k] = lo[j[ok]]
        win["close"][ok, k] = cl[j[ok]]
    return {"open": win["open"], "close": win["close"],
            "cummax_high": np.fmax.accumulate(win["high"], axis=1),
            "cummin_low": np.fmin.accumulate(win["low"], axis=1), "n": n}


def _first(mask: np.ndarray) -> np.ndarray:
    """Index of the first True per row, or the row length when none."""
    idx = np.argmax(mask, axis=1)
    return np.where(mask.any(axis=1), idx, mask.shape[1])


def scan_combo(per_contract: dict[str, dict], rows: pd.DataFrame,
               k_sl: float, ratio: float, h: int, side: int,
               entry_slip: float, gap_slip: float) -> pd.DataFrame:
    """Re-scan barriers for one combo on the frozen decision population."""
    n_rows = len(rows)
    y = np.zeros(n_rows, dtype=np.int8)
    barrier = np.empty(n_rows, dtype=object)
    fill = np.full(n_rows, np.nan)
    t1k = np.full(n_rows, np.nan)
    r_mult = np.full(n_rows, np.nan)
    ok = np.zeros(n_rows, dtype=bool)

    for cid, grp in rows.groupby("contract_id", sort=False):
        pc = per_contract.get(cid)
        if pc is None:
            continue
        pos_all = grp["i"].to_numpy(int)
        atr_all = grp["atr_pct"].to_numpy(float)
        keep = (pos_all + h <= pc["n"] - 1) & np.isfinite(atr_all) & (pos_all >= 1)
        if not keep.any():
            continue
        local = np.arange(n_rows)[grp.index.to_numpy()][keep]
        p = pos_all[keep]
        atr = atr_all[keep]
        entry = pc["open"][p, 0] * (1.0 + side * entry_slip)
        sl = entry * (1.0 - side * k_sl * atr)
        tp = entry * (1.0 + side * ratio * k_sl * atr)
        hi = pc["cummax_high"][p, :h]
        lo = pc["cummin_low"][p, :h]
        if side == 1:
            tp_hit, sl_hit = hi >= tp[:, None], lo <= sl[:, None]
        else:
            tp_hit, sl_hit = lo <= tp[:, None], hi >= sl[:, None]
        tp_f, sl_f = _first(tp_hit), _first(sl_hit)
        tp_win, sl_win = tp_f < h, sl_f < h
        yv = tp_win & (~sl_win | (tp_f < sl_f))
        slv = sl_win & (~tp_win | (sl_f <= tp_f))
        tov = ~yv & ~slv
        opens_w = pc["open"][p, :h]
        kk = np.clip(sl_f, 0, h - 1)
        gap = opens_w[np.arange(len(p)), kk] <= sl if side == 1 else \
            opens_w[np.arange(len(p)), kk] >= sl
        fill_sl = np.where(gap, opens_w[np.arange(len(p)), kk] * (1.0 - side * gap_slip), sl)
        fill_v = np.where(yv, tp, np.where(slv, fill_sl, pc["close"][p, h - 1]))
        bar = np.where(yv, "tp", np.where(slv, "sl", "time"))
        hit_k = np.where(yv, tp_f, np.where(slv, sl_f, h - 1))
        r = side * (fill_v - entry) / np.abs(entry - sl)

        y[local] = yv.astype(np.int8)
        barrier[local] = bar
        fill[local] = fill_v
        t1k[local] = hit_k + 1
        r_mult[local] = r
        ok[local] = True

    out = rows.copy()
    out["y2"] = y
    out["barrier2"] = barrier
    out["fill2"] = fill
    out["t1_k"] = t1k
    out["r2"] = r_mult
    out["ok2"] = ok
    return out


def build_population(lake: dict[str, pd.DataFrame],
                     front: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict]]:
    frames = [pd.read_parquet(p) for p in sorted(FROZEN_LABELS.glob("*.parquet"))]
    lab = pd.concat(frames, ignore_index=True)
    print(f"frozen labels: {len(lab)} rows / {lab['contract_id'].nunique()} contracts")
    per_contract: dict[str, dict] = {}
    keep_rows = []
    for cid, grp in lab.groupby("contract_id", sort=False):
        raw = lake.get(cid)
        if raw is None:
            print(f"  WARN no daily bars for {cid} ({len(grp)} rows) -- dropped")
            continue
        bars = _normalize_daily(raw).reset_index(drop=True)
        dates = pd.to_datetime(bars["TRADEDATE"]).dt.normalize()
        pos = pd.Index(dates).get_indexer(pd.to_datetime(grp["day"]).dt.normalize())
        good = pos >= 1
        if not good.all():
            print(f"  WARN {cid}: {int((~good).sum())} labels without a bar index -- dropped")
        if not good.any():
            continue
        g = grp.loc[good].copy()
        g["i"] = pos[good]
        g["_row"] = np.arange(len(g))
        keep_rows.append(g)
        per_contract[cid] = window_matrices(bars)
    pop = pd.concat(keep_rows, ignore_index=True)
    pop["_row"] = np.arange(len(pop))
    print(f"population for re-scan: {len(pop)} rows / {len(per_contract)} contracts")
    return pop, per_contract



def _frozen_combo(pop: pd.DataFrame, cfg: LabelsV2Config
                  ) -> tuple[float, float, int]:
    """The (k_sl, k_tp, H) combo the replicator must reproduce exactly.

    Read from the frozen labels' own ``k_sl``/``k_tp``/``h`` columns (every
    decision row carries its geometry), falling back to the config. W0.2 moved
    ``configs/labels_v2.yaml`` to 1.0/1.65/H30 while ``FROZEN_LABELS`` stays the
    ADR-0015 freeze 1.5/3.0/H7 -- validating against the labels' own combo keeps
    the A-runs able to reproduce the frozen reports exactly (0 mismatch).
    """
    try:
        k_sl = float(pop["k_sl"].mode().iloc[0])
        k_tp = float(pop["k_tp"].mode().iloc[0])
        h = int(pop["h"].mode().iloc[0])
    except (KeyError, IndexError, TypeError):
        k_sl, k_tp, h = cfg.k_sl, cfg.k_tp, cfg.h_trading_days
    return k_sl, k_tp, h


def validate_replicator(pop: pd.DataFrame, per_contract: dict[str, dict],
                        lake: dict[str, pd.DataFrame], sec2asset: dict[str, str],
                        front: pd.DataFrame, cfg: LabelsV2Config,
                        entry_slip: float, gap_slip: float) -> dict:
    """Frozen combo must reproduce the canonical labeler exactly."""
    frozen_combo = _frozen_combo(pop, cfg)
    frozen = scan_combo(per_contract, pop, frozen_combo[0],
                        frozen_combo[1] / frozen_combo[0],
                        frozen_combo[2], 1, entry_slip, gap_slip)
    frozen = frozen[frozen["ok2"]]
    mism_barrier = int((frozen["barrier2"].to_numpy() != frozen["barrier"].to_numpy()).sum())
    mism_y = int((frozen["y2"].to_numpy() != frozen["y"].to_numpy()).sum())
    mism_r = int((np.abs(frozen["r2"].to_numpy()
                         - frozen["r_multiple"].to_numpy()) > 1e-6).sum())
    checks = []
    # Crosscheck the vectorised replicator against the canonical labeler on a
    # few contracts, using a config with the FROZEN combo (configs/labels_v2.yaml
    # now carries the W0.2 geometry 1.0/1.65/H30, not the frozen 1.5/3.0/H7).
    frozen_cfg = cfg.model_copy(update={
        "k_sl": frozen_combo[0], "k_tp": frozen_combo[1],
        "h_trading_days": frozen_combo[2]})
    for cid in sorted(per_contract)[::37][:6]:
        asset = sec2asset.get(cid)
        if cid not in lake or asset is None:
            continue
        fam = front[front["asset"] == asset]
        df, _ = label_daily_contract(lake[cid], config=frozen_cfg, side=1,
                                     contract_id=cid, front_family=fam)
        sub = frozen[frozen["contract_id"] == cid]
        # Resolution guard (pandas 3.0): label_daily_contract normalizes ``day``
        # to datetime64[us], while the frozen labels parquet stores datetime64[ns].
        # A cross-resolution merge/reindex is rejected by pandas >= 3.0. Normalise
        # BOTH sides to one resolution here -- this is only the research
        # crosscheck of the replicator; the metrics path (``metrics_for``) never
        # merges on ``day`` and the frozen labels keep their ns ``day``, so no
        # number changes. (Pre-existing runtime issue, not introduced by W0.4.)
        df_cmp = df.assign(day=pd.to_datetime(df["day"]).astype("datetime64[ns]"))
        sub_cmp = sub.assign(day=pd.to_datetime(sub["day"]).astype("datetime64[ns]"))
        m = df_cmp.merge(sub_cmp[["day", "y2", "barrier2", "r2"]],
                         on="day", how="inner")
        if not len(m):
            continue
        checks.append({"contract": cid, "n": int(len(m)),
                       "y_mismatch": int((m["y"] != m["y2"]).sum()),
                       "barrier_mismatch": int((m["barrier"] != m["barrier2"]).sum()),
                       "r_max_abs_diff": float((m["r_multiple"] - m["r2"]).abs().max())})
    return {"rows": int(len(frozen)),
            "barrier_mismatch": mism_barrier, "y_mismatch": mism_y,
            "r_mismatch": mism_r,
            "base_rescan": round(float(frozen["y2"].mean()), 6),
            "base_frozen": round(float((frozen["y"] == 1).mean()), 6),
            "timeout_rescan": round(float((frozen["barrier2"] == "time").mean()), 6),
            "labeler_crosscheck": checks}


def metrics_for(per_contract: dict[str, dict], pop: pd.DataFrame, k_sl: float,
                ratio: float, h: int, side: int, entry_slip: float,
                gap_slip: float, sec2asset: dict[str, str],
                mpp: dict[str, float], fee: dict[str, float],
                go: dict[str, float], costs_cfg: CostsConfig,
                acceptance_profile: str = "adr0020") -> dict | None:
    df = scan_combo(per_contract, pop, k_sl, ratio, h, side, entry_slip, gap_slip)
    df = df[df["ok2"]].copy()
    df["sl"] = df["entry"].astype(float) * (1.0 - side * k_sl * df["atr_pct"].astype(float))
    df = cost_mirror(df, sec2asset, mpp, fee, go, costs_cfg)
    seg = np.where(df["day"] <= pd.Timestamp("2024-07-26"), "train",
                   np.where(df["day"] <= pd.Timestamp("2025-09-26"), "val", "test"))
    df["segment"] = seg
    tv = df[df["segment"] != "test"]
    ok = tv[tv["cost_ok"].fillna(False).to_numpy(bool)]
    if not len(ok):
        return None
    days_span = (ok["day"].max() - ok["day"].min()).days / 30.44
    hold = float(ok["t1_k"].mean())
    base_all = float(tv["y2"].mean())
    base_ok = float(ok["y2"].mean())
    c_r_med = float(ok["c_R"].median())
    b_net = ratio - c_r_med
    yrs = ok["day"].dt.year
    sizes = ok.groupby(yrs).size()
    keep_years = sizes[sizes >= 50].index
    rates = (ok[yrs.isin(keep_years)].groupby(yrs[yrs.isin(keep_years)])["y2"].mean()
             if len(keep_years) else pd.Series(dtype=float))
    rec = {
        "k_sl": k_sl, "ratio": round(ratio, 4), "k_tp": round(ratio * k_sl, 4), "h": h,
        "n_tv": int(len(tv)), "n_cost_ok": int(len(ok)),
        "base_all": round(base_all, 6), "base_cost_ok": round(base_ok, 6),
        "timeout_share": round(float((ok["barrier2"] == "time").mean()), 6),
        "sl_share": round(float((ok["barrier2"] == "sl").mean()), 6),
        "avg_holding_days": round(hold, 3), "c_R_median": round(c_r_med, 6),
        "cost_ok_share": round(float(tv["cost_ok"].fillna(False).mean()), 6),
        "b_net": round(b_net, 6), "ev_at_p070": round(0.70 * b_net - 0.30, 6),
        "required_lift_cost_ok": round(0.70 / base_ok, 4) if base_ok > 0 else None,
        "required_lift_all": round(0.70 / base_all, 4) if base_all > 0 else None,
        "year_base_min": round(float(rates.min()), 6) if len(rates) else None,
        "year_base_max": round(float(rates.max()), 6) if len(rates) else None,
        "capacity_per_month": round(float(len(ok) / days_span), 1) if days_span > 0 else None,
        "throughput_cap_per_month": round(POSITION_CAP
                                          / (hold / TRADING_DAYS_PER_MONTH), 2),
    }
    # Admissibility comes from the single source of truth
    # (configs/label_geometry_acceptance.yaml, profile ``acceptance_profile``) --
    # see ``labels_v2.acceptance`` / ADR-0020 §2. All numbers above are computed
    # exactly as before; only the eligibility flag is delegated (one rule, not two).
    acc = acceptance(rec, acceptance_profile)
    rec["eligible"] = acc["eligible"]
    rec["acceptance"] = {"rule": acc["profile"], "failed": acc["failed"]}
    return rec


# Numeric metric fields that must stay byte-identical to the frozen reports
# when the grid is re-run under the new acceptance contract (diff only by
# the eligibility flag -- W0.4 acceptance criterion).
_NUMERIC_FIELDS = [
    "k_sl", "ratio", "k_tp", "h", "n_tv", "n_cost_ok",
    "base_all", "base_cost_ok", "timeout_share", "sl_share",
    "avg_holding_days", "c_R_median", "cost_ok_share", "b_net",
    "ev_at_p070", "required_lift_cost_ok", "required_lift_all",
    "year_base_min", "year_base_max", "capacity_per_month",
    "throughput_cap_per_month",
]
_ACCEPTANCE_PROFILES = ("adr0020", "legacy_script")
_A_RUNS = ("RECHECK-FINAL-A", "RECHECK-CORRIDOR-A")
_FROZEN_RUNS = ("RECHECK-FINAL", "RECHECK-CORRIDOR")


def reconcile_reports(output_dir: Path) -> int:
    """Write ``geometry-acceptance-reconciliation.{md,json}`` from the A-runs.

    Pure bookkeeping over the already-computed grid reports (no heavy recompute):
    every A-run point is evaluated under **both** acceptance profiles
    (``adr0020`` and ``legacy_script``) on the same metrics record, and two
    invariants are checked:

    - every numeric field of an A-run point equals the frozen report's field
      (numbers unchanged, diff only by the eligibility flag, W0.4 acceptance);
    - ``legacy_script`` reproduces the frozen ``eligible`` flag exactly (it is
      the pre-W0.4 inline rule, ADR-0020 §2 vs code -- source of the bug).
    """
    active_profile = load_label_geometry_acceptance().get(
        "active_profile", "adr0020")
    rows: list[dict] = []
    mismatches: list[dict] = []
    legacy_fail: list[dict] = []
    legacy_points = 0
    for a_run, frozen_run, grid_name in zip(
            _A_RUNS, _FROZEN_RUNS, ("final", "corridor")):
        a_path = output_dir / f"recheck-geometry-{a_run}.json"
        f_path = output_dir / f"recheck-geometry-{frozen_run}.json"
        if not a_path.exists():
            raise SystemExit(
                f"--reconcile: missing {a_path} (run the {grid_name} grid with "
                f"--run-id {a_run} first)")
        if not f_path.exists():
            raise SystemExit(f"--reconcile: missing frozen reference {f_path}")
        a = json.loads(a_path.read_text(encoding="utf-8"))
        frozen = json.loads(f_path.read_text(encoding="utf-8"))
        by_point = {(r["k_sl"], r["ratio"], r["h"]): r
                    for r in frozen["results"]}
        for r in a["results"]:
            key = (r["k_sl"], r["ratio"], r["h"])
            fr = by_point.get(key)
            if fr is None:
                mismatches.append({"point": list(key), "grid": grid_name,
                                   "reason": "point missing in frozen report"})
            else:
                for field in _NUMERIC_FIELDS:
                    av, fv = r.get(field), fr.get(field)
                    if not _num_eq(av, fv):
                        mismatches.append({"point": list(key), "grid": grid_name,
                                           "field": field,
                                           "a_run": av, "frozen": fv})
                legacy_points += 1
                st = acceptance(r, "legacy_script")
                if st["eligible"] != fr["eligible"]:
                    legacy_fail.append({"point": list(key), "grid": grid_name,
                                        "legacy_eligible": st["eligible"],
                                        "frozen_eligible": bool(fr["eligible"]),
                                        "failed": st["failed"]})
            status = {p: acceptance(r, p) for p in _ACCEPTANCE_PROFILES}
            rows.append({
                "k_sl": r["k_sl"], "ratio": r["ratio"], "h": r["h"],
                "grid": grid_name, "n_cost_ok": r["n_cost_ok"],
                "base": r["base_cost_ok"], "b_net": r["b_net"],
                "cost_ok": r["cost_ok_share"], "hold": r["avg_holding_days"],
                "throughput": r["throughput_cap_per_month"],
                "adr0020": status["adr0020"],
                "legacy_script": status["legacy_script"],
            })

    total = len(rows)
    elig = {p: sum(1 for r in rows if r[p]["eligible"])
            for p in _ACCEPTANCE_PROFILES}
    chosen = next((r for r in rows if r["k_sl"] == 1.0
                   and r["ratio"] == 1.65 and r["h"] == 30), None)

    lines = [f"# Reconciliation приёмки геометрии метки (W0.4)", "",
             "- Единственный источник правила допустимости: "
             "`configs/label_geometry_acceptance.yaml` "
             f"(active profile: **`{active_profile}`**). Критерии читаются из "
             "YAML, не из кода (`labels_v2.acceptance`).",
             f"- А-прогоны (новый контракт): "
             + ", ".join(f"`recheck-geometry-{r}.json`" for r in _A_RUNS) + ".",
             f"- Frozen-эталон чисел (не перезаписывался): "
             + ", ".join(f"`recheck-geometry-{r}.json`" for r in _FROZEN_RUNS)
             + ".",
             f"- Точек всего: **{total}** (final 18 + corridor 48).",
             f"- **Числовая сверка с frozen** (поля "
             + ", ".join(_NUMERIC_FIELDS) + "): "
             + (f"**0 расхождений** — числа (base/b_net/c_R/timeout/hold/"
                "throughput) не изменились; diff только по флагу допустимости."
                if not mismatches else
                f"**{len(mismatches)} РАСХОЖДЕНИЙ** — смотреть JSON `numeric_mismatches`!"),
             f"- `legacy_script` воспроизводит frozen-`eligible`: "
             f"**{legacy_points - len(legacy_fail)}/{legacy_points}** "
             + ("✓ (профиль == пре-W0.4 inline-правило)."
                if not legacy_fail else f"; fail: {legacy_fail}"),
             "", "## Итог по профилям", "",
             f"- eligible@**adr0020** (активный): **{elig['adr0020']}** / {total}.",
             f"- eligible@legacy_script (исторический): **{elig['legacy_script']}** / {total}.",
             f"- Выбранная точка ADR-0020 **1.0/1.65/H30**: "
             f"{'ПРИНЯТА' if chosen and chosen['adr0020']['eligible'] else 'НЕ ПРИНЯТА'}"
             f"@adr0020; "
             f"{'НЕ ПРИНЯТА' if chosen and not chosen['legacy_script']['eligible'] else 'принята'}"
             f"@legacy_script.",
             "",
             "## 66 точек: base/b_net/cost_ok/hold/throughput + статус по обоим профилям", "",
             "| k_sl | ratio | H | base(ok) | b_net | cost_ok | hold | thr | "
             "n_ok | adr0020 | legacy_script |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]

    for r in rows:
        a0 = _fmt_status(r["adr0020"])
        leg = _fmt_status(r["legacy_script"])
        mark = " **← ADR-0020**" if (r["k_sl"] == 1.0 and r["ratio"] == 1.65
                                     and r["h"] == 30) else ""
        lines.append(
            f"| {r['k_sl']} | {r['ratio']} | {r['h']} | {r['base']:.3f} | "
            f"{r['b_net']:.3f} | {r['cost_ok']:.3f} | {r['hold']:.1f} | "
            f"{r['throughput']:.1f} | {r['n_cost_ok']} | {a0} | {leg} |"
            + mark)

    lines += ["",
              "_Числа взяты из А-прогонов и frozen-отчётов без пересчёта; "
              "флаги — чистой функцией `labels_v2.acceptance` по обоим "
              "профилям на одной и той же записи._"]

    payload = {
        "active_profile": active_profile,
        "sources": {"a_runs": list(_A_RUNS), "frozen": list(_FROZEN_RUNS)},
        "numeric_crosscheck_fields": list(_NUMERIC_FIELDS),
        "numeric_mismatches": mismatches,
        "legacy_reproduces_frozen": {
            "points": legacy_points,
            "mismatches": len(legacy_fail),
            "details": legacy_fail,
        },
        "total_points": total,
        "eligible_count": elig,
        "chosen_point_1_0_1_65_H30": {
            "adr0020": None if chosen is None else chosen["adr0020"],
            "legacy_script": None if chosen is None else chosen["legacy_script"],
        },
        "rows": rows,
    }
    (output_dir / "geometry-acceptance-reconciliation.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "geometry-acceptance-reconciliation.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print(f"reconcile: {total} points; eligible adr0020={elig['adr0020']} "
          f"legacy={elig['legacy_script']}; numeric mismatches="
          f"{len(mismatches)}; legacy-vs-frozen mismatches={len(legacy_fail)}")
    print(f"REPORT: {output_dir / 'geometry-acceptance-reconciliation.md'}")
    return 0


def _num_eq(a: object, b: object) -> bool:
    """Exact equality for JSON-round-tripped record values (None-safe)."""
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return a == b
    return a == b


def _fmt_status(s: dict) -> str:
    """'PASS' or 'F:crit1,crit2' for a per-profile acceptance result."""
    if s["eligible"]:
        return "**PASS**"
    return "**F:**" + ",".join(s["failed"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="quick", choices=sorted(GRIDS))
    ap.add_argument("--run-id", default=None,
                    help="run_id for the report file (required unless --reconcile)")
    ap.add_argument("--acceptance-rule", default="adr0020",
                    choices=["adr0020", "legacy_script"],
                    help="acceptance profile from configs/label_geometry_acceptance.yaml"
                         " (default adr0020)")
    ap.add_argument("--out-dir", default=str(REPORTS))
    ap.add_argument("--skip-full-check", action="store_true")
    ap.add_argument("--reconcile", action="store_true",
                    help="write reports/geometry-acceptance-reconciliation.{json,md} "
                         "from the A-runs (RECHECK-FINAL-A / RECHECK-CORRIDOR-A); "
                         "no heavy recompute")
    args = ap.parse_args(argv)
    if args.reconcile:
        return reconcile_reports(output_dir=Path(args.out_dir))
    if not args.run_id:
        ap.error("--run-id is required (use --reconcile to regenerate "
                 "reports/geometry-acceptance-reconciliation.*)")

    cfg = LabelsV2Config.from_yaml(LABELS_CFG)
    costs_cfg = CostsConfig.from_yaml()
    mpp, fee, go = load_families()
    front = pd.read_parquet(FRONT)
    sec2asset = dict(zip(front["secid"].astype(str), front["asset"].astype(str)))
    lake = load_daily_lake([str(p) for p in DAILY])
    entry_slip = cfg.entry_slippage_bps / 1e4
    gap_slip = cfg.gap_slippage_bps / 1e4

    pop, per_contract = build_population(lake, front)
    frozen_combo = _frozen_combo(pop, cfg)
    print(f"frozen combo (replicator): k_sl={frozen_combo[0]} "
          f"k_tp={frozen_combo[1]} H={frozen_combo[2]}")
    val = validate_replicator(pop, per_contract, lake, sec2asset, front, cfg,
                              entry_slip, gap_slip)
    print("REPLICATOR:", json.dumps(val, ensure_ascii=False)[:500])
    if val["barrier_mismatch"] or val["y_mismatch"] or val["r_mismatch"]:
        raise SystemExit("replicator mismatch -- abort (do not trust the grid)")

    cm = CostModel(costs_cfg)
    sample = pop.sample(min(200, len(pop)), random_state=7).copy()
    mirrored = cost_mirror(sample, sec2asset, mpp, fee, go, costs_cfg)
    diffs = []
    for idx, r in sample.iterrows():
        a = sec2asset[str(r["contract_id"])]
        notional = float(r["entry"]) * mpp[a]
        bd = cm.breakdown(notional=notional, daily_turnover=DAILY_TURNOVER,
                          buy_sell_fee=fee[a],
                          sl_distance_rub=abs(float(r["entry"]) - float(r["sl"])) * mpp[a],
                          contracts=1, additional_list=False,
                          margin_per_contract=notional * go[a])
        diffs.append(abs(float(bd.c_R) - float(mirrored.loc[idx, "c_R"])))
    cost_check = {"n": len(diffs), "max_abs_diff": float(np.max(diffs))}
    print("COST MIRROR:", cost_check)
    if cost_check["max_abs_diff"] > 1e-9:
        raise SystemExit("cost mirror mismatch vs CostModel.breakdown -- abort")

    results = []
    for k_sl in GRIDS[args.grid][0]:
        for ratio in GRIDS[args.grid][1]:
            for h in GRIDS[args.grid][2]:
                rec = metrics_for(per_contract, pop, k_sl, ratio, h, 1, entry_slip,
                                  gap_slip, sec2asset, mpp, fee, go, costs_cfg,
                                  acceptance_profile=args.acceptance_rule)
                if rec is None:
                    continue
                results.append(rec)
                print(f"k_sl={k_sl:4} ratio={ratio:4} H={h:2d} | base_ok={rec['base_cost_ok']:.3f} "
                      f"timeout={rec['timeout_share']:.3f} hold={rec['avg_holding_days']:.1f} "
                      f"c_R={rec['c_R_median']:.3f} b_net={rec['b_net']:.2f} "
                      f"lift={rec['required_lift_cost_ok']} "
                      f"cap={rec['throughput_cap_per_month']} elig={rec['eligible']}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"run_id": args.run_id, "grid": args.grid, "side": "long",
               "population": int(len(pop)), "hmax": HMAX,
               "replicator_validation": val,
               "cost_mirror_validation": cost_check,
               "frozen_combo": {"k_sl": frozen_combo[0], "k_tp": frozen_combo[1],
                                "h": frozen_combo[2]},
               "eligible_count": int(sum(r["eligible"] for r in results)),
               "results": sorted(results, key=lambda r: -(r["base_cost_ok"] or 0))}
    (out_dir / f"recheck-geometry-{args.run_id}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"# Re-check geometry — `{args.run_id}` ({args.grid} grid, long)", "",
             f"- population: {len(pop)} frozen decision rows, HMAX={HMAX}",
             f"- replicator: y_mismatch={val['y_mismatch']}, "
             f"barrier_mismatch={val['barrier_mismatch']}, "
             f"r_mismatch={val['r_mismatch']}, base rescan {val['base_rescan']} "
             f"vs frozen {val['base_frozen']}, timeout {val['timeout_rescan']}",
             f"- cost mirror vs CostModel: max|dc_R|={cost_check['max_abs_diff']:.3e}",
             "", "| k_sl | ratio | H | base(cost_ok) | base(all) | timeout | hold | c_R | "
             "b_net | lift→0.70 | EV@0.70 | cap/мес | year spread | eligible |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in payload["results"]:
        spread = (None if r["year_base_min"] is None
                  else round(r["year_base_max"] - r["year_base_min"], 3))
        lines.append(
            f"| {r['k_sl']} | {r['ratio']} | {r['h']} | {r['base_cost_ok']:.3f} | "
            f"{r['base_all']:.3f} | {r['timeout_share']:.3f} | {r['avg_holding_days']:.1f} | "
            f"{r['c_R_median']:.3f} | {r['b_net']:.2f} | {r['required_lift_cost_ok']} | "
            f"{r['ev_at_p070']:+.3f} | {r['throughput_cap_per_month']} | {spread} | "
            f"{'YES' if r['eligible'] else 'no'} |")
    (out_dir / f"recheck-geometry-{args.run_id}.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print(f"\neligible: {payload['eligible_count']} / {len(results)}")
    print(f"REPORT: {out_dir / ('recheck-geometry-' + args.run_id + '.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
