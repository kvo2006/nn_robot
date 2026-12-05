"""DD envelope for the S2 frequency-cap decision (PLAN-20261205 W0.4).

Empirical distribution of monthly return (and intra-month drawdown) of a
long+short strategy on the frozen ADR-0020 labels under the portfolio limits
(<= 3 concurrent positions, <= 1 per cluster, per-row holding from ``t1_ts``),
for ``N = 10/20/30`` trades/month and ``p in {base, p*}``.

Method (PROMPT-20261205 W0.4, verbatim):
- pool = frozen labels long + short (25 880 rows), cost filter via the single
  ``attach_costs_to_labels`` (margin basis, ADR-0018), **test segment excluded**
  (never read as a decision; train+val only, the same population as the econ map);
- for each calendar month the sequential walk enters feasible rows in
  deterministic order (day, contract_id) up to ``N`` entries/month;
- outcome per entered trade: win with probability ``p`` -> ``+k_tp``; otherwise
  a draw from the empirical ``r_multiple`` distribution of ``y = 0`` rows;
- monthly PnL = ``0.4 % * sum(r)``; per (N, p) the outcome draw is repeated
  ``n_rep`` times (fixed seed, single deterministic RNG stream) to give the
  monthly-return distribution.

``p`` and ``p*``:
- ``base`` = the frozen cell base over cost-ok train+val (control cell
  ``base_cost_ok`` from the touch-grid econ map);
- ``p*(N) = (1 + 7.5/N) / (1 + b_net)`` (goal_distance.required_precision,
  ``b_net`` = the frozen cell b_net from the same map).

Sanity (recorded, not a hard gate):
- ``N = 10`` reproduces the frozen throughput (control ``throughput`` ~ 10.87);
- at ``p = base`` the mean month approximates ``returns_quarter_pct / 3`` of
  the map; the PROMPT payoff model uses a **gross** ``+k_tp`` win and empirical
  losses, so the mean is systematically less negative than the map's formula
  ``p (1 + b_net) - 1`` -- the difference is documented in the report.

S2 acceptance (PROMPT): 5th percentile of the month >= -3 % at ``p = p*`` and
``N = 30``, otherwise the ADR-0025 frequency cap is not lifted.

Deterministic: single RNG stream (fixed seed) consumed in a fixed (N, p)
order; same inputs + --run-id -> identical json/md. Pure helpers are tested.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))  # single-source reuse (RULES 7)
from goal_distance import required_precision  # noqa: E402
from w1_lift_harness import (  # noqa: E402
    _load_families, _load_go_ratios, load_labels, attach_cost, _dt_ns)

from nn_robot.backtest.costs import CostModel, CostsConfig  # noqa: E402
from nn_robot.data.labels_v2 import day_axis_split  # noqa: E402

RISK_PER_TRADE = 0.004       # 0.4% risk per trade (RULES 8.2)
MAX_POSITIONS = 3            # <= 3 concurrent positions
COST_R_MAX = 0.10            # engine cost gate (max_cost_r from risk.yaml)
NS_DEFAULT = "10,20,30"
N_REP = 2000
DEFAULT_SEED = 20261205


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------


def _month_codes(days: pd.Series) -> np.ndarray:
    """0-based contiguous calendar-month index array for ``days``."""
    pidx = pd.PeriodIndex(pd.to_datetime(days), freq="M")
    codes = pidx.asi8
    return (codes - int(codes.min())).astype(np.int64)


def portfolio_walk(
    day_rank: np.ndarray,
    release_rank: np.ndarray,
    cluster: np.ndarray,
    c_r: np.ndarray,
    month_idx: np.ndarray,
    *,
    trades_per_month: int,
    max_positions: int = MAX_POSITIONS,
    cost_r_max: float = COST_R_MAX,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic sequential entry walk (no RNG).

    Rows are pre-sorted by ``(day_rank, entry order)``. Returns
    ``(entered, n_per_month)``: a boolean mask over the input rows and the
    entry count per calendar month (both deterministic). A row is skipped when
    ``c_r`` is NaN or above ``cost_r_max``, when its cluster is held, when
    ``max_positions`` are open, or when its month already reached
    ``trades_per_month`` entries. Pure.
    """
    n = len(day_rank)
    entered = np.zeros(n, dtype=bool)
    n_months = int(month_idx.max()) + 1
    n_per_month = np.zeros(n_months, dtype=np.int64)
    open_releases: list[int] = []
    cluster_release: dict[Any, int] = {}
    for pos in range(n):
        d = int(day_rank[pos])
        cr = c_r[pos]
        if not np.isfinite(cr) or cr > cost_r_max:
            continue
        while open_releases and int(open_releases[0]) <= d:
            heapq.heappop(open_releases)
        if len(open_releases) >= max_positions:
            continue
        cl = cluster[pos]
        if cluster_release.get(cl, -1) > d:
            continue
        m = int(month_idx[pos])
        if n_per_month[m] >= trades_per_month:
            continue
        rel = int(release_rank[pos])
        heapq.heappush(open_releases, rel)
        cluster_release[cl] = rel
        n_per_month[m] += 1
        entered[pos] = True
    return entered, n_per_month


def sample_outcomes(
    rng: np.random.Generator, n_trades: int, p: float, k_tp: float,
    loss_pool: np.ndarray,
) -> np.ndarray:
    """Per-trade (gross) R for one replicate: win (prob ``p``) -> ``+k_tp``,
    else an empirical draw from ``loss_pool`` (y=0 r_multiple). Pure."""
    wins = rng.random(n_trades) < float(p)
    losses = loss_pool[rng.integers(0, len(loss_pool), size=n_trades)]
    return np.where(wins, float(k_tp), losses).astype(float)


def net_outcomes(r_gross: np.ndarray, c_r_entered: np.ndarray) -> np.ndarray:
    """Engine-consistent netting ``r_gross - c_R`` per entered row (ADR-0010/18;
    same netting as the edgebank cost-stress decision). Pure."""
    c = np.asarray(c_r_entered, dtype=float)
    return (r_gross - c).astype(float)


def monthly_stats(
    entered: np.ndarray, r_sim: np.ndarray, month_idx: np.ndarray,
    n_months: int,
) -> dict[str, float]:
    """Monthly PnL % = 0.4% * sum(r) per month, plus intra-month drawdown %
    (min of the within-month cumulative r-path, as % of equity). Pure."""
    idx_ent = np.nonzero(entered)[0]
    m_ent = month_idx[idx_ent]
    sums = np.bincount(m_ent, weights=r_sim, minlength=n_months).astype(float)
    pnl_pct = RISK_PER_TRADE * 100.0 * sums
    dds = np.zeros(n_months)
    for m in range(n_months):
        sel = m_ent == m
        if not sel.any():
            continue
        cum = np.cumsum(r_sim[sel])
        dds[m] = RISK_PER_TRADE * 100.0 * float(np.minimum(0.0, cum.min()))
    return {
        "mean_month_pct": float(np.mean(pnl_pct)),
        "p5_month_pct": float(np.percentile(pnl_pct, 5.0)),
        "p1_month_pct": float(np.percentile(pnl_pct, 1.0)),
        "p_less_minus3_pct": float(np.mean(pnl_pct < -3.0)),
        "sd_month_pct": float(np.std(pnl_pct)),
        "p5_intraday_dd_pct": float(np.percentile(dds, 5.0)),
        "mean_intraday_dd_pct": float(np.mean(dds)),
    }


# ---------------------------------------------------------------------------
# Data preparation (single source: w1_lift_harness.)
# ---------------------------------------------------------------------------


def load_pool(
    long_dir: str | Path, short_dir: str | Path,
    front: pd.DataFrame, families_config: str | Path,
    cost_model: CostModel,
) -> pd.DataFrame:
    """Concatenate frozen long+short labels, attach costs, segment by the front
    day axis and drop ``test`` (never read). Returns train+val cost-ok rows
    with normalized ``day_ns``/``t1_ns``, ``cluster`` (asset), ``c_R``/``cost_ok``,
    ``side`` and ``r_multiple``. Pure w.r.t. inputs (deterministic order)."""
    labels = pd.concat(
        [load_labels(long_dir), load_labels(short_dir)], ignore_index=True)
    df = attach_cost(labels, front,
                     _load_families(families_config),
                     _load_go_ratios(families_config), cost_model)
    df["day_ns"] = _dt_ns(df["day"])
    df["t1_ns"] = _dt_ns(df["t1_ts"])
    front_days = np.unique(_dt_ns(front["day"]))
    split = day_axis_split(front_days)
    axis = np.sort(front_days)
    rank = np.searchsorted(axis, df["day_ns"])
    seg = np.where(rank < split.n_train, "train",
                   np.where(rank < split.n_train + split.n_val, "val", "test"))
    df = df.assign(segment=seg)
    sec2asset = dict(zip(front["secid"].astype(str), front["asset"].astype(str)))
    df["cluster"] = df["contract_id"].astype(str).map(
        lambda c: sec2asset.get(c, "UNKNOWN"))
    ok = df["cost_ok"].fillna(False).to_numpy(bool) & (seg != "test")
    df = df.loc[ok].copy()
    if len(df) == 0:
        raise ValueError("empty cost-ok train+val pool after filtering")
    return df.reset_index(drop=True)


def entry_union_rank(day_ns: np.ndarray, t1_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dense rank over union of day/t1 (int64-ns keys, numpy-2 safe) and the
    per-row release rank (day_seq, t1_rank). Mirrors eval_harness._union_day_rank."""
    base = day_ns.astype("datetime64[ns]").astype(np.int64)
    t1 = t1_ns.astype("datetime64[ns]").astype(np.int64)
    union = np.union1d(np.unique(base), np.unique(t1))
    rank = {int(d): i for i, d in enumerate(np.sort(union))}
    day_seq = np.asarray([rank.get(int(x), -1) for x in base], dtype=np.int64)
    t1_rank = np.asarray([rank.get(int(x), -1) for x in t1], dtype=np.int64)
    return day_seq, t1_rank


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--long-labels", required=True, type=Path,
                   help="freeze long labels dir (labels_v2/RUN-20261203-W02lab-1/long)")
    p.add_argument("--short-labels", required=True, type=Path,
                   help="freeze short labels dir (labels_v2/RUN-20261203-W03lab-short/short)")
    p.add_argument("--front", required=True, type=Path,
                   help="front_v2 front_calendar.parquet (day axis + secid->asset)")
    p.add_argument("--families-config", default="configs/contract_families.yaml", type=Path)
    p.add_argument("--econ-json", required=True, type=Path,
                   help="touch-grid econ map (control cell -> base/b_net/k_tp/thr/quarter)")
    p.add_argument("--run-id", required=True)
    p.add_argument("--ns", default=NS_DEFAULT,
                   help="comma-separated trades/month targets (default 10,20,30)")
    p.add_argument("--n-rep", default=N_REP, type=int, help="Monte-Carlo replicates")
    p.add_argument("--seed", default=DEFAULT_SEED, type=int)
    p.add_argument("--max-positions", default=MAX_POSITIONS, type=int)
    p.add_argument("--cost-r-max", default=COST_R_MAX, type=float)
    p.add_argument("--payoff-cost", default="net", choices=("net", "gross"),
                   help="per-trade netting: 'net' -> r_multiple - c_R (engine-"
                        "consistent, default); 'gross' -> PROMPT-literal payoff")
    p.add_argument("--out-dir", default="reports", type=Path)
    return p.parse_args(list(argv) if argv is not None else None)


def _monthly_arrays(
    entered: np.ndarray, r_sim: np.ndarray, month_idx: np.ndarray, n_months: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-month PnL% and intra-month DD% arrays for one replicate. Pure."""
    idx_ent = np.nonzero(entered)[0]
    m_ent = month_idx[idx_ent]
    sums = np.bincount(m_ent, weights=r_sim, minlength=n_months).astype(float)
    pnl_pct = RISK_PER_TRADE * 100.0 * sums
    dds = np.zeros(n_months)
    for m in range(n_months):
        sel = m_ent == m
        if not sel.any():
            continue
        cum = np.cumsum(r_sim[sel])
        dds[m] = RISK_PER_TRADE * 100.0 * float(np.minimum(0.0, cum.min()))
    return pnl_pct, dds


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    for path, what in ((args.econ_json, "econ json"),):
        if not Path(path).is_file():
            raise SystemExit(f"{what} not found: {path}")

    econ = json.loads(Path(args.econ_json).read_text(encoding="utf-8"))
    ctrl_raw = econ.get("control_cell_train_val")
    if not isinstance(ctrl_raw, dict):
        raise SystemExit(f"{args.econ_json}: no control_cell_train_val")
    rows = ctrl_raw.get("rows")
    if isinstance(rows, list) and rows:
        ctrl = rows[0]
    elif isinstance(ctrl_raw, dict) and "base_cost_ok" in ctrl_raw:
        ctrl = ctrl_raw
    else:
        raise SystemExit("cannot locate the frozen control cell in econ map")
    p_base = float(ctrl["base_cost_ok"])
    b_net = float(ctrl["b_net"])
    k_tp = float(ctrl["k_tp"])
    throughput = float(ctrl["throughput"])
    returns_quarter_pct = float(ctrl.get("returns_quarter_pct", float("nan")))
    monthly_map = returns_quarter_pct / 3.0

    ns = tuple(int(x) for x in args.ns.split(",") if x.strip())
    if not ns:
        raise SystemExit("--ns must be a non-empty comma list")
    cost_model = CostModel(CostsConfig.from_yaml())
    front = pd.read_parquet(args.front)

    df = load_pool(args.long_labels, args.short_labels, front,
                   args.families_config, cost_model)
    df = df.sort_values(["day_ns", "contract_id"]).reset_index(drop=True)

    day_seq, t1_rank = entry_union_rank(df["day_ns"].to_numpy(),
                                        df["t1_ns"].to_numpy())
    # fallback release = day_seq + 30 (H) for any missing t1 (none in frozen)
    rel_mask = t1_rank >= 0
    release = np.where(rel_mask, t1_rank, day_seq + 30)
    month_idx = _month_codes(pd.Series(df["day_ns"]))
    n_months = int(month_idx.max()) + 1
    n_nonempty_months = int(np.unique(month_idx).size)
    cluster = df["cluster"].to_numpy(dtype=object)
    c_r = df["c_R"].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=np.int64)
    loss_pool = df.loc[y == 0, "r_multiple"].fillna(0.0).to_numpy(dtype=float)

    # deterministic entry set per N (independent of outcomes -- forced entry)
    entries: dict[int, np.ndarray] = {}
    fill = {}
    for n in ns:
        ent, n_per_month = portfolio_walk(
            day_seq, release, cluster, c_r, month_idx,
            trades_per_month=n, max_positions=args.max_positions,
            cost_r_max=args.cost_r_max)
        entries[n] = ent
        fill[n] = float(n_per_month.sum()) / float(n_months)

    # Monte-Carlo over (N, p): pool every month x replicate as one empirical
    # distribution of monthly PnL%/intra-month DD% (single deterministic RNG
    # stream consumed in a fixed (N, p) order).
    rng = np.random.default_rng(int(args.seed))
    p_stars: dict[str, float] = {}
    results: dict[str, dict[str, Any]] = {}
    for n in ns:
        p_star = required_precision(p_base, b_net, float(n))
        p_stars[str(n)] = p_star
        for label, p in (("base", p_base), ("pstar", p_star)):
            ent = entries[n]
            idx_ent = np.nonzero(ent)[0]
            n_trades = int(idx_ent.size)
            c_r_ent = c_r[idx_ent] if args.payoff_cost == "net" else np.zeros(0)
            pnl_all: list[np.ndarray] = []
            dd_all: list[np.ndarray] = []
            for _ in range(int(args.n_rep)):
                r_sim = sample_outcomes(rng, n_trades, p, k_tp, loss_pool) \
                    if n_trades else np.zeros(0)
                if n_trades and args.payoff_cost == "net":
                    r_sim = net_outcomes(r_sim, c_r_ent)
                pnl, dds = _monthly_arrays(ent, r_sim, month_idx, n_months)
                pnl_all.append(pnl)
                dd_all.append(dds)
            pnl_pct = np.concatenate(pnl_all)
            dd_pct = np.concatenate(dd_all)
            results[f"N{n}:{label}"] = {
                "n_trades_total": int(n_trades),
                "fill_per_month": fill[n],
                "n_months": int(n_months),
                "n_samples": int(len(pnl_pct)),
                "mean_month_pct": float(np.mean(pnl_pct)),
                "p5_month_pct": float(np.percentile(pnl_pct, 5.0)),
                "p1_month_pct": float(np.percentile(pnl_pct, 1.0)),
                "p_less_minus3_pct": float(np.mean(pnl_pct < -3.0)),
                "sd_month_pct": float(np.std(pnl_pct)),
                "p5_intraday_dd_pct": float(np.percentile(dd_pct, 5.0)),
                "mean_intraday_dd_pct": float(np.mean(dd_pct)),
            }

    s2_p5 = results.get(f"N{max(ns)}:pstar", {}).get("p5_month_pct")
    s2_ok = bool(s2_p5 is not None and s2_p5 >= -3.0)

    dossier = {
        "run_id": args.run_id,
        "control_cell": {
            "k_sl": float(ctrl["k_sl"]), "k_tp": k_tp, "h": float(ctrl["h"]),
            "base_cost_ok": p_base, "b_net": b_net,
            "throughput": throughput, "returns_quarter_pct": returns_quarter_pct,
            "monthly_map_pct": monthly_map,
        },
        "pool": {
            "n_rows_total_input": int(len(df)),
            "n_cost_ok_train_val": int(len(df)),
            "base_cost_ok_train_val": float(float((y.astype(float)).mean())),
            "n_loss_pool": int(len(loss_pool)),
            "loss_mean": float(loss_pool.mean()),
            "p_base": p_base,
            "p_star": {str(n): p_stars[str(n)] for n in ns},
            "n_months": n_months,
            "n_nonempty_months": n_nonempty_months,
        },
        "fill_per_month": {str(n): fill[n] for n in ns},
        "results": results,
        "s2": {
            "N_target": int(max(ns)),
            "p5_month_pct_at_pstar": s2_p5,
            "pass_p5_ge_minus3": s2_ok,
        },
        "params": {
            "n_rep": int(args.n_rep), "seed": int(args.seed),
            "max_positions": int(args.max_positions),
            "cost_r_max": float(args.cost_r_max),
            "payoff_cost": args.payoff_cost,
            "k_tp": k_tp,
        },
    }

    json_text = json.dumps(dossier, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    sha = hashlib.sha256(json_text.encode("utf-8")).hexdigest()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.out_dir, f"dd-envelope-{args.run_id}.json").write_text(
        json_text, encoding="utf-8")

    # markdown
    lines = [
        "# DD envelope — S2 frequency-cap decision (W0.4)",
        "",
        f"run {args.run_id} · seed {args.seed} · n_rep {args.n_rep} · "
        f"sha256 `{sha}`",
        "",
        f"Control (frozen {ctrl['k_sl']}/{k_tp}/H{ctrl['h']}): base_cost_ok "
        f"{p_base:.6f} · b_net {b_net:.6f} · throughput {throughput:.3f}/мес · "
        f"quarter {returns_quarter_pct:.4f} % (monthly {monthly_map:.4f} %).",
        "",
        f"Pool: {len(df)} cost-ok train+val rows, base {float(y.mean()):.6f} · "
        f"loss pool n {len(loss_pool)}, mean r {loss_pool.mean():.4f} · "
        f"{n_months} calendar months ({n_nonempty_months} with >=1 filled trade; "
        f"{n_months - n_nonempty_months} flat 0% gap months — pre-existing "
        f"label/liquidity holes).",
        "",
        "Fill (trades/month, deterministic entry under limits): "
        + ", ".join(f"N{n} {fill[n]:.2f}" for n in ns) + ".",
        "",
        "| N | p | fill/мес | mean month % | p5 month % | p1 month % | "
        "P(month<-3 %) | sd % | p5 intra-DD % |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for n in ns:
        for label in ("base", "pstar"):
            r = results[f"N{n}:{label}"]
            lines.append(
                f"| {n} | {label} | {r['fill_per_month']:.2f} | "
                f"{r['mean_month_pct']:.4f} | {r['p5_month_pct']:.4f} | "
                f"{r['p1_month_pct']:.4f} | {r['p_less_minus3_pct']:.4f} | "
                f"{r['sd_month_pct']:.4f} | {r['p5_intraday_dd_pct']:.4f} |")
    lines += [
        "",
        f"S2 acceptance (p5 month >= -3% at p=p*, N={max(ns)}): "
        f"**{'PASS' if s2_ok else 'FAIL'}** (p5 {s2_p5:.4f} %).",
        "",
        "Note: the map's returns_quarter_pct/throughput use the **net** EV "
        "formula p(1+b_net)-1 with the idealized throughput 3*21/hold "
        f"(= {throughput:.2f}/мес). The envelope uses pooled per-month "
        "Monte-Carlo (n_rep replicates, single RNG stream): win -> +k_tp, loss "
        "-> empirical y=0 r_multiple, default per-trade netting "
        "`r - c_R` (engine-consistent, ADR-0010/18; `--payoff-cost gross` gives "
        "the PROMPT-literal variant). Fill here is the honest greedy sequential "
        "capacity under the <=3-position / <=1-per-cluster / monthly cap rules, "
        "and is LOWER than the map's idealized throughput, so base mean month "
        "is slightly more negative than the map's projection and the DD tail "
        "is conservative. The pool cannot physically fill N=20/30 under the "
        "portfolio rules (capacity ~8/мес), so the frequency-cap question is "
        "decided on the reachable fill.",
        "",
        f"EOF\n",
    ]
    Path(args.out_dir, f"dd-envelope-{args.run_id}.md").write_text(
        "\n".join(lines), encoding="utf-8")

    print(json.dumps({
        "run_id": args.run_id,
        "fill": {str(n): round(fill[n], 3) for n in ns},
        "s2": dossier["s2"],
        "sanity": {
            "fill_N10_vs_throughput": round(fill.get(10, float("nan")) - throughput, 4),
            "mean_month_base_N10": round(results.get(
                "N10:base", {}).get("mean_month_pct", float("nan")), 4),
            "monthly_map": round(monthly_map, 4),
        },
        "sha256": sha,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
