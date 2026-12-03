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
    .\\scripts\\run.ps1 scripts\\recheck_geometry.py --grid corridor
    .\\scripts\\run.ps1 scripts\\recheck_geometry.py --grid final --run-id RECHECK-FINAL
    .\\scripts\\run.ps1 -m pytest -q     # full suite unaffected (research script)

Evidence (committed): ``reports/recheck-geometry-*.json|.md``.
"""
from __future__ import annotations

import argparse
import json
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
    label_daily_contract,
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



def validate_replicator(pop: pd.DataFrame, per_contract: dict[str, dict],
                        lake: dict[str, pd.DataFrame], sec2asset: dict[str, str],
                        front: pd.DataFrame, cfg: LabelsV2Config,
                        entry_slip: float, gap_slip: float) -> dict:
    """Frozen combo must reproduce the canonical labeler exactly."""
    frozen = scan_combo(per_contract, pop, cfg.k_sl, cfg.k_tp / cfg.k_sl,
                        cfg.h_trading_days, 1, entry_slip, gap_slip)
    frozen = frozen[frozen["ok2"]]
    mism_barrier = int((frozen["barrier2"].to_numpy() != frozen["barrier"].to_numpy()).sum())
    mism_y = int((frozen["y2"].to_numpy() != frozen["y"].to_numpy()).sum())
    mism_r = int((np.abs(frozen["r2"].to_numpy()
                         - frozen["r_multiple"].to_numpy()) > 1e-6).sum())
    checks = []
    for cid in sorted(per_contract)[::37][:6]:
        asset = sec2asset.get(cid)
        if cid not in lake or asset is None:
            continue
        fam = front[front["asset"] == asset]
        df, _ = label_daily_contract(lake[cid], config=cfg, side=1,
                                     contract_id=cid, front_family=fam)
        sub = frozen[frozen["contract_id"] == cid]
        m = df.merge(sub[["day", "y2", "barrier2", "r2"]], on="day", how="inner")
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
                go: dict[str, float], costs_cfg: CostsConfig) -> dict | None:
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
    rec["eligible"] = bool(
        0.33 <= base_ok <= 0.50 and b_net >= 1.45 and c_r_med <= 0.07
        and rec["cost_ok_share"] >= 0.70 and rec["timeout_share"] <= 0.15
        and hold <= 8.0 and rec["throughput_cap_per_month"] >= 8.0
        and rec["year_base_min"] is not None
        and (rec["year_base_max"] - rec["year_base_min"]) <= 0.10)
    return rec



def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="quick", choices=sorted(GRIDS))
    ap.add_argument("--run-id", default="RECHECK-GEOM")
    ap.add_argument("--out-dir", default=str(REPORTS))
    ap.add_argument("--skip-full-check", action="store_true")
    args = ap.parse_args(argv)

    cfg = LabelsV2Config.from_yaml(LABELS_CFG)
    costs_cfg = CostsConfig.from_yaml()
    mpp, fee, go = load_families()
    front = pd.read_parquet(FRONT)
    sec2asset = dict(zip(front["secid"].astype(str), front["asset"].astype(str)))
    lake = load_daily_lake([str(p) for p in DAILY])
    entry_slip = cfg.entry_slippage_bps / 1e4
    gap_slip = cfg.gap_slippage_bps / 1e4

    pop, per_contract = build_population(lake, front)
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
                                  gap_slip, sec2asset, mpp, fee, go, costs_cfg)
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
               "frozen_combo": {"k_sl": cfg.k_sl, "k_tp": cfg.k_tp,
                                "h": cfg.h_trading_days},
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
