"""Eval harness -- single metric judge for the E1 pipeline (PLAN-20261202 slice 6).

Consumes a T0 ``predictions.parquet`` (schema ``PREDICTIONS_SCHEMA_V2``) and,
for a segment (default ``val``; ``test`` is report-only), applies the exact
judge pipeline of the plan (slice 6 E1):

    1. sort by ``p_calibrated`` within day (descending);
    2. cost filter ``c_R <= cost_r_max`` (margin-basis, ADR-0018) -- BEFORE
       counting takes;
    3. portfolio limits: ``<=1 position per cluster``, ``<=max_positions``
       concurrent, holding ``H`` trading days;
    4. ``k = round(selectivity * N_segment)`` (on val N=3765 -> k=94);
    5. metrics: ``precision@k`` (hit rate), ``wilson_lb_95``, ``ev_net``,
       ``auc_pr``; extras ``precision@k/2, precision@k/4`` as a curve;
    6. controls: ``always_long``, ``random@k`` (5 seeds), and the E1 baseline
       is the model under evaluation itself.

Pure core functions are importable for tests (no IO).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score

from nn_robot.backtest.metrics import wilson_lower_bound
from nn_robot.data.ingest import make_run_id
from nn_robot.models.gbdt_v2 import PREDICTIONS_SCHEMA_V2

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SELECTIVITY = 0.025        # k = round(selectivity * N_segment)
DEFAULT_COST_R_MAX = 0.10          # c_R <= 0.10 (ADR-0015/ADR-0018)
DEFAULT_HOLDING = 7                # H trading days (frozen barriers 1.5/3.0/H7)
DEFAULT_MAX_POSITIONS = 3          # <=3 concurrent positions (risk limits)
DEFAULT_RANDOM_SEEDS = (11, 17, 23, 29, 31)   # 5 seeds for random@k control
TRADING_DAYS_PER_YEAR = 252
DEFAULT_SCORE_COL = "p_raw"        # ranking score; == E1 report PR-AUC basis


# ---------------------------------------------------------------------------
# Pure pipeline core
# ---------------------------------------------------------------------------


def validate_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Schema/type guard for a T0 ``predictions.parquet`` frame.

    Returns a sorted, typed copy (mutates nothing). Raises ``ValueError`` when
    the frame does not satisfy the judge contract.
    """
    missing = [c for c in PREDICTIONS_SCHEMA_V2 if c not in df.columns]
    if missing:
        raise ValueError(f"predictions missing columns: {missing}")
    out = df.copy()
    out["day"] = pd.to_datetime(out["day"], errors="coerce")
    for col in ("p_calibrated", "p_raw", "y", "r_multiple", "c_R"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if out["day"].isna().any():
        raise ValueError("predictions contain unparseable day timestamps")
    if not out["p_calibrated"].between(0.0, 1.0).all():
        raise ValueError("p_calibrated must lie in [0, 1]")
    if out["segment"].isna().any() or out["cluster"].isna().any():
        raise ValueError("predictions contain NaN segment/cluster")
    return out.sort_values(["day", "contract_id"]).reset_index(drop=True)


def rank_within_day(
    df: pd.DataFrame, score_col: str = "p_calibrated",
) -> pd.DataFrame:
    """Assign a ``rank_within_day`` (1 = best score) to each row.

    Rows are ordered by ``score`` descending within each ``day``; ties broken
    by ``contract_id`` for determinism. Pure.
    """
    out = df.copy()
    out["rank_within_day"] = (
        out.groupby("day")[score_col]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    return out


def apply_limits(
    df: pd.DataFrame,
    *,
    cost_r_max: float = DEFAULT_COST_R_MAX,
    holding: int = DEFAULT_HOLDING,
    max_positions: int = DEFAULT_MAX_POSITIONS,
    score_col: str = "p_calibrated",
) -> pd.DataFrame:
    """Sequential trading simulation honoring portfolio limits.

    Sort candidates by ``(day, -score, contract_id)`` (plan slice 6 step 1/2
    already applied by the caller), then walk chronologically:

    * a row is skipped when ``c_R > cost_r_max`` (cost filter before counting);
    * a row is skipped when its ``cluster`` already holds a position opened
      within the last ``holding`` trading days;
    * a row is skipped when ``max_positions`` are already open the same day.

    Returns the cap of rows actually entered with their ``entry_index``
    (0-based day-sequence index) as ``day_seq``. Pure.
    """
    out = df.copy()
    out["day_seq"] = out["day"].rank(method="dense").astype(int) - 1
    cand = out.sort_values(
        ["day", score_col, "contract_id"],
        ascending=[True, False, True],
    )
    # per-cluster: day_seq at which the cluster again becomes free
    cluster_release: dict[str, int] = {}
    open_positions: list[int] = []
    out["entered"] = False
    out["enter_rank"] = 0
    entered_by_idx: dict[Any, bool] = {}
    rank_by_idx: dict[Any, int] = {}
    idx_arr = cand["day_seq"].to_numpy(dtype=int)
    cluster_arr = cand["cluster"].to_numpy(dtype=str)
    row_ix = cand.index.to_numpy()
    cr_arr = cand["c_R"].to_numpy(dtype=float)
    walk_rank = 0
    for pos in range(len(cand)):
        day_seq = int(idx_arr[pos])
        # cost filter before counting (defense in depth; judge_metrics also
        # pre-filters, but apply_limits must not enter an un-tradeable row)
        if not np.isfinite(cr_arr[pos]) or cr_arr[pos] > cost_r_max:
            entered_by_idx[row_ix[pos]] = False
            continue
        # drop positions that released before this day
        open_positions = [r for r in open_positions if r > day_seq]
        cl = cluster_arr[pos]
        if cluster_release.get(cl, -1) > day_seq:
            entered_by_idx[row_ix[pos]] = False
            continue
        if len(open_positions) >= max_positions:
            entered_by_idx[row_ix[pos]] = False
            continue
        # enter: hold for `holding` trading days (release at day_seq+holding)
        cluster_release[cl] = day_seq + holding
        open_positions.append(day_seq + holding)
        entered_by_idx[row_ix[pos]] = True
        walk_rank += 1
        rank_by_idx[row_ix[pos]] = walk_rank
    out["entered"] = [
        entered_by_idx.get(i, False) for i in out.index.to_numpy()
    ]
    out["enter_rank"] = [
        rank_by_idx.get(i, 0) for i in out.index.to_numpy()
    ]
    return out.reset_index(drop=True)


def _aupr(y: np.ndarray, score: np.ndarray) -> float:
    if len(y) == 0 or (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return float("nan")
    return float(average_precision_score(y, score))


def judge_metrics(
    df: pd.DataFrame,
    *,
    selectivity: float = DEFAULT_SELECTIVITY,
    cost_r_max: float = DEFAULT_COST_R_MAX,
    holding: int = DEFAULT_HOLDING,
    max_positions: int = DEFAULT_MAX_POSITIONS,
    score_col: str = DEFAULT_SCORE_COL,
) -> dict[str, Any]:
    """Run the whole E1 judge pipeline on a segment and return the metrics dict.

    ``df`` must already be :func:`validate_predictions`-shaped and filtered to
    the segment under evaluation; ``test`` is report-only (see CLI).

    ``score_col`` selects the ranking score (``p_calibrated`` = decision score
    of the E1 threshold protocol; ``p_raw`` = model's native score -- matches
    the E1 WFCV PR-AUC which is measured on raw fold probs, gbdt_v2.py:717).
    """
    n = len(df)
    y = pd.to_numeric(df["y"], errors="coerce").to_numpy(dtype=np.int64)
    k = max(1, int(round(selectivity * n)))

    # AUC-PR over the whole segment on the ranking score (cost filter only
    # removes un-tradeable rows; the ranking signal of the model is measured
    # on all rows of the segment). E1 report PR-AUC (0.1344) is on raw fold
    # probs (gbdt_v2.py:717), so the judge's default score matches it; we also
    # report the calibrated AUC-PR as a diagnostic.
    auc_pr = _aupr(y, df[score_col].to_numpy(dtype=float))
    auc_pr_calibrated = _aupr(
        y, df["p_calibrated"].to_numpy(dtype=float))

    # cost filter first, then limits
    ranked = rank_within_day(df, score_col=score_col)
    cost_ok = ranked[ranked["c_R"].fillna(np.inf) <= cost_r_max].copy()
    n_cost_ok = int(len(cost_ok))
    limited = apply_limits(
        cost_ok, cost_r_max=cost_r_max, holding=holding,
        max_positions=max_positions, score_col=score_col,
    )
    entered = limited[limited["entered"]]
    # selection = the top-k by within-day ranking among the feasible (limit-
    # passing) entered trades -- E1 step 1 "rank within day" is the ranking key,
    # ties broken by day/contract; the walk (enter_rank) resolves feasibility
    # only and does not affect which trade outranks which.
    n_entered_avail = int(len(entered))
    k_actual = min(k, n_entered_avail)
    sel_ordered = entered.sort_values(["rank_within_day", "day", "contract_id"])
    sel = sel_ordered.head(k_actual)

    n_hits = int((sel["y"] == 1).sum()) if len(sel) else 0
    precision = (n_hits / k_actual) if k_actual else float("nan")
    wilson = wilson_lower_bound(n_hits, k_actual) if k_actual else None

    # EV_net: mean net R = r_multiple - c_R over the entered selection
    r_net = (sel["r_multiple"] - sel["c_R"]).to_numpy(dtype=float)
    ev_net = float(np.mean(r_net)) if len(r_net) else float("nan")

    # selectivity curve (plan slice 6 E1, "as a curve, not a decision"):
    # precision at 10/мес (k), 20/мес (2k), 40/мес (4k) multiples -- same
    # within-day-rank ordering as the k-selection
    curve: dict[str, float] = {}
    for mult, label in ((1, "10/mo (k)"), (2, "20/mo"), (4, "40/mo")):
        kk = min(max(1, int(round(selectivity * n * mult))), n_entered_avail)
        sub = sel_ordered.head(kk)
        curve[label] = (
            float((sub["y"] == 1).mean()) if len(sub) else float("nan")
        )

    # always_long: enter all cost-ok rows -> base rate
    always_long_pos = int((cost_ok["y"] == 1).sum())
    always_long = {
        "n": n_cost_ok,
        "precision": (always_long_pos / n_cost_ok) if n_cost_ok else float("nan"),
        "n_hits": always_long_pos,
    }

    # random@k: 5 seeds, sample k rows from the cost-ok set
    random_series: list[dict[str, float | int]] = []
    n_pick = min(k_actual, n_cost_ok)
    y_cost_ok = cost_ok["y"].to_numpy(dtype=np.int64)
    if n_pick and n_cost_ok:
        for s in DEFAULT_RANDOM_SEEDS:
            rng = np.random.default_rng(int(s))
            pick = rng.choice(n_cost_ok, size=n_pick, replace=False)
            random_series.append({
                "seed": int(s),
                "precision": float((y_cost_ok[pick] == 1).mean()),
                "n_hits": int((y_cost_ok[pick] == 1).sum()),
            })
    rand_prec = [r["precision"] for r in random_series]
    random_control = {
        "n_pick": n_pick,
        "seeds": random_series,
        "mean": float(np.mean(rand_prec)) if rand_prec else float("nan"),
        "std": float(np.std(rand_prec)) if rand_prec else float("nan"),
    }

    return {
        "n": n,
        "n_selected_requested": k,
        "n_selected": k_actual,
        "n_cost_ok": n_cost_ok,
        "n_hits": n_hits,
        "precision": precision,
        "wilson_lb_95": wilson,
        "ev_net": ev_net,
        "auc_pr": auc_pr,
        "auc_pr_calibrated": auc_pr_calibrated,
        "curve": curve,
        "always_long": always_long,
        "random": random_control,
        "c_r_min": float(df["c_R"].min()) if len(df) else float("nan"),
        "c_r_max_kept": float(cost_ok["c_R"].max()) if len(cost_ok) else float("nan"),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_sha() -> str:
    """Short HEAD sha of the worktree, or ``n/a`` when git is unavailable."""
    try:
        import subprocess
        out = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT), capture_output=True, text=True,
            check=True, timeout=10,
        )
        return out.stdout.strip() or "n/a"
    except Exception:
        return "n/a"


def _ufd(d: dict[str, Any]) -> dict[str, Any]:
    """JSON-safe recursive converter for numpy scalars / NaN handling."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[k] = _ufd(v)
        elif isinstance(v, list):
            out[k] = [
                _ufd(i) if isinstance(i, dict) else (
                    i if not isinstance(i, float) or not math.isnan(i)
                    else None)
                for i in v
            ]
        elif isinstance(v, (np.integer, int)):
            out[k] = int(v)
        elif isinstance(v, (np.floating, float)):
            out[k] = None if math.isnan(float(v)) else float(v)
        elif isinstance(v, (np.bool_, bool)):
            out[k] = bool(v)
        else:
            out[k] = v
    return out


def _write_md(path: Path, run_id: str, seg: str, m: dict[str, Any],
              pred_sha: str, git_sha: str, pred_path: Path) -> None:
    r = m["random"]
    lines = [
        f"# eval — {run_id} (segment {seg})",
        "",
        f"- pred: `{pred_path}` sha256 `{pred_sha[:16]}…`",
        f"- git_sha: `{git_sha}`; judge: rank-within-day -> c_R<={m.get('cost_r_max')} "
        f"-> limits (<=1 cluster / <=3 pos / H={m.get('holding')}) -> "
        f"k=round({m.get('selectivity')}·N)",
    ]
    if seg == "test":
        lines.append("- **report-only power-check**: test is read once, never used "
                     "for selection or tuning (RULES §3, PLAN §6 E5).")
    lines += [
        "",
        "| metric | value |",
        "|---|---|",
        f"| n | {m['n']} |",
        f"| k (requested / entered) | {m['n_selected_requested']} / {m['n_selected']} |",
        f"| n_cost_ok | {m['n_cost_ok']} |",
        f"| precision@k (=hit rate) | {m['precision']:.6f} |",
        f"| wilson_lb_95 | {m['wilson_lb_95'] if m['wilson_lb_95'] is not None else 'n/a'} |",
        f"| ev_net | {m['ev_net']:.6f} |",
        f"| auc_pr ({m.get('score_col', 'p_raw')}) | {m['auc_pr']:.6f} |",
        f"| auc_pr (p_calibrated, diag) | {m['auc_pr_calibrated']:.6f} |",
        "",
        "| curve | precision |",
        "|---|---|",
    ]
    for kk, vv in m["curve"].items():
        lines.append(f"| {kk} | {vv:.6f} |")
    lines += [
        "",
        "## Controls",
        "",
        "| control | value |",
        "|---|---|",
        f"| always_long precision | {m['always_long']['precision']:.6f} "
        f"({m['always_long']['n_hits']}/{m['always_long']['n']}) |",
        f"| random@k mean ± std | {r['mean']:.6f} ± {r['std']:.6f} (n_pick={r['n_pick']}) |",
    ]
    for row in r["seeds"]:
        lines.append(f"| random seed {row['seed']} | {row['precision']:.6f} "
                     f"({row['n_hits']}) |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", required=True, type=Path,
                        help="T0 predictions.parquet (PREDICTIONS_SCHEMA_V2)")
    parser.add_argument("--labels", default=None, type=Path,
                        help="optional labels dir (cross-check only, not required)")
    parser.add_argument("--segment", default="val", choices=["train", "val", "test"],
                        help="segment to evaluate (test = report-only, no selection)")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--out", default=None, type=Path,
                        help="output dir for reports (default REPORTS_ROOT, direct files)")
    parser.add_argument("--selectivity", default=DEFAULT_SELECTIVITY, type=float)
    parser.add_argument("--cost-r-max", default=DEFAULT_COST_R_MAX, type=float)
    parser.add_argument("--holding", default=DEFAULT_HOLDING, type=int)
    parser.add_argument("--max-positions", default=DEFAULT_MAX_POSITIONS, type=int)
    parser.add_argument("--score", default=DEFAULT_SCORE_COL,
                        choices=["p_raw", "p_calibrated"],
                        help="ranking score (default p_raw -- matches E1 PR-AUC)")
    parser.add_argument("--yaml", default=None, type=Path,
                        help="optional config file (overrides defaults)")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.yaml is not None:
        raw = yaml.safe_load(args.yaml.read_text(encoding="utf-8"))
        sec = raw.get("eval_harness", raw) if isinstance(raw, dict) else {}
        selectivity = float(sec.get("selectivity", args.selectivity))
        cost_r_max = float(sec.get("cost_r_max", args.cost_r_max))
        holding = int(sec.get("holding", args.holding))
        max_positions = int(sec.get("max_positions", args.max_positions))
        score_col = str(sec.get("score", args.score))
    else:
        selectivity, cost_r_max, holding, max_positions = (
            args.selectivity, args.cost_r_max, args.holding, args.max_positions)
        score_col = args.score

    if not args.pred.is_file():
        parser.error(f"predictions file not found: {args.pred}")

    df = pd.read_parquet(args.pred)
    df = validate_predictions(df)
    seg = df[df["segment"] == args.segment]
    if not len(seg):
        parser.error(f"no rows for segment {args.segment!r} in {args.pred}")

    m = judge_metrics(
        seg, selectivity=selectivity, cost_r_max=cost_r_max,
        holding=holding, max_positions=max_positions, score_col=score_col,
    )
    m["segment"] = args.segment
    m["selectivity"] = selectivity
    m["cost_r_max"] = cost_r_max
    m["holding"] = holding
    m["max_positions"] = max_positions
    m["score_col"] = score_col
    m["pred_sha256"] = _file_sha256(args.pred)
    m["config_hash"] = hashlib.sha256(
        json.dumps({"selectivity": selectivity, "cost_r_max": cost_r_max,
                    "holding": holding, "max_positions": max_positions,
                    "score_col": score_col},
                   sort_keys=True).encode()
    ).hexdigest()[:16]
    m["n_rows_by_segment"] = {
        s: int((df["segment"] == s).sum()) for s in ("train", "val", "test")}

    run_id = args.run_id or make_run_id()
    out_dir = args.out or (ROOT / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"eval-{run_id}-{args.segment}.json"
    md_path = out_dir / f"eval-{run_id}-{args.segment}.md"

    # git sha before writing so BOTH json and md carry it
    m["git_sha"] = _git_sha()

    json_path.write_text(
        json.dumps(_ufd(m), ensure_ascii=False, indent=2, sort_keys=True)
        + "\n", encoding="utf-8")
    _write_md(md_path, run_id, args.segment, m, m["pred_sha256"], m["git_sha"],
              args.pred)

    import logging
    logging.getLogger("eval_harness").info(
        "%s: segment=%s n=%d k=%d precision=%.4f wilson=%s ev_net=%.4f "
        "auc_pr=%.4f random=%.4f±%.4f -> %s",
        run_id, args.segment, m["n"], m["n_selected"], m["precision"],
        (f"{m['wilson_lb_95']:.4f}" if m["wilson_lb_95"] is not None else "n/a"),
        m["ev_net"], m["auc_pr"], m["random"]["mean"], m["random"]["std"],
        md_path,
    )
    print(json.dumps(_ufd(m), ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
