"""W4 selection-bias audit CLI: PBO/CSCV + deflated metrics + lift audit.

Reads ONE JSON of the final candidate's val metrics (flexible schema, see
below), computes the P9-B multiple-comparison audit via
``nn_robot.backtest.selection_bias`` and writes ``<out>.json`` + ``<out>.md``.

Pure CPU; no GPU, no network, no model loads. Deterministic by seed.

Input JSON schema (documented; ``candidate`` optional -- if absent a flat
judge output (eval_harness ``eval-*.json``) is used directly):

.. code-block:: json

    {
      "meta": {
        "run_id": "RUN-<w2>", "git_sha": "...", "model": "W2-TCN-ens",
        "segment": "val", "protocol": "threshold",
        "n_deflation_trials": 91,          // TRIALS.md Itogo: 74+12+5
        "n_obs": 96, "sd_r": 1.033,        // sd of per-decision r_net (P9-B value)
        "aupr_null_mu0": 0.1, "aupr_null_sigma": 0.031
      },
      "candidate": {
        "precision": 0.70, "n_hits": 67, "n_selected": 96,
        "wilson_lb_95": null,
        "ev_net": 0.782, "ev_basis": "c_R_cash",
        "auc_pr": 0.18, "rate_per_month": 8.9, "n_cost_ok": 7318, "n_days": 287,
        "random": {"mean": 0.379, "std": 0.021, "n_pick": 96, "seeds": [...]},
        "random_auc": {"mean": 0.115, "std": 0.008},
        "always_long": {"precision": 0.379, "n": 7318, "n_hits": 2774},
        "per_seed": [{"seed": 7, "n_selected": 96, "precision": 0.5,
                      "n_hits": 48, "auc_pr": 0.14}]
      },
      "fold_matrix": {                      // optional: PBO/CSCV input, S x T
        "rows": ["W2_s0", ..., "W2_s4"],    //   (per-seed x per-fold OOS AUC-PR)
        "columns": 7, "values": [[...], ...]
      }
    }

The W2 fold matrix is assembled by the orchestrator from the W2 model's
per-fold / per-seed predictions (same extraction pbo_cpcv.py used for P9-B);
``scripts/eval_harness.py`` is NOT modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from nn_robot.backtest.selection_bias import (
    AUPR_NULL_MU0,
    AUPR_NULL_SIGMA,
    DEFAULT_SD_R,
    deflated_aupr,
    deflated_sharpe,
    pboc_cscv,
    selection_lift_audit,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEFLATION_TRIALS = 91  # TRIALS.md: 74 sweep + 12 W1 + 5 seeds


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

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


def _ufd(d: Any) -> Any:
    """JSON-safe recursive converter (numpy scalars -> python, NaN -> None)."""
    if isinstance(d, dict):
        return {str(k): _ufd(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_ufd(i) for i in d]
    if isinstance(d, (np.integer, int)):
        return int(d)
    if isinstance(d, (np.floating, float)):
        f = float(d)
        return None if math.isnan(f) else f
    if isinstance(d, (np.bool_, bool)):
        return bool(d)
    if isinstance(d, np.ndarray):
        return _ufd(d.tolist())
    return d


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_input(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("input JSON must be an object")
    return data


def _get_candidate(data: dict[str, Any]) -> dict[str, Any]:
    cand = data.get("candidate")
    if isinstance(cand, dict):
        return cand
    return data  # flat judge output


def _meta(data: dict[str, Any]) -> dict[str, Any]:
    m = data.get("meta")
    return m if isinstance(m, dict) else {}


def _fold_matrix(data: dict[str, Any]) -> tuple[np.ndarray, list[str] | None] | None:
    fm = data.get("fold_matrix")
    if not isinstance(fm, dict):
        return None
    values = fm.get("values")
    if not isinstance(values, list) or not values:
        raise ValueError("fold_matrix.values must be a non-empty S x T list")
    M = np.asarray(values, dtype=np.float64)
    if M.ndim != 2:
        raise ValueError("fold_matrix.values must be 2-D (rows=strategies)")
    rows = fm.get("rows")
    names = list(rows) if isinstance(rows, list) and len(rows) == M.shape[0] else None
    return M, names


def _parse_float_flag(raw: str | None, meta: dict[str, Any], key: str,
                      default: float) -> float:
    if raw is not None:
        return float(raw)
    if key in meta and meta[key] is not None:
        return float(meta[key])
    return default


# ---------------------------------------------------------------------------
# markdown report
# ---------------------------------------------------------------------------

def _fmt(v: Any, digits: int = 4) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if v is None:
        return "n/a"
    if isinstance(v, float):
        if math.isnan(v):
            return "n/a"
        return f"{v:.{digits}f}"
    return str(v)


def _render_md(run_id: str, tag: str, data: dict[str, Any],
               r: dict[str, Any], input_sha: str) -> str:
    cand = r["candidate"]
    ctl = r["controls"]
    gates = r["w2_gates"]
    lines = [
        f"# PBO / selection-bias audit — W4 ({tag})",
        "",
        f"- run_id: `{run_id}` · model: `{data.get('model', 'n/a')}` · "
        f"segment: `{data.get('segment', 'n/a')}`",
        f"- input: sha256 `{input_sha[:16]}…` · git_sha: `{r.get('git_sha')}`",
        f"- seed {r.get('seed')} · n_trials(perm) {r.get('n_trials')} · "
        f"n_deflation {r.get('n_deflation')} (TRIALS.md)",
        "",
        "## Candidate (judge v2, val)",
        "",
        "| metric | value |", "|---|---|",
        f"| precision@k (=hit rate) | {_fmt(cand['precision'])} |",
        f"| n_hits / n_selected | {_fmt(cand['n_hits'], 0)} / {_fmt(cand['n_selected'], 0)} |",
        f"| wilson_lb_95 (recomputed) | {_fmt(cand['wilson_lb_recomputed'])} |",
        f"| wilson_lb_95 (reported) | {_fmt(cand['wilson_lb_reported'])} |",
        f"| ev_net ({cand.get('ev_basis') or 'c_R'}) | {_fmt(cand['ev_net'])} R |",
        f"| auc_pr | {_fmt(cand['auc_pr'])} |",
        f"| rate (trades/month) | {_fmt(cand['rate_per_month'])} |",
        "",
        "## Controls (null) and lift",
        "",
        "| control | value |",
        "|---|---|",
        f"| random@rate mean ± std | {_fmt(ctl['random']['mean'], 6)} ± "
        f"{_fmt(ctl['random']['std'], 6)} (n_pick={_fmt(ctl['random']['n_pick'], 0)}) |",
        f"| always_long precision | {_fmt(ctl['always_long_precision'])} |",
        f"| **z(precision)** | {_fmt(ctl['precision_z'], 3)} |",
        f"| **p(precision, one-sided)** | {_fmt(ctl['precision_p_one_sided'], 6)} |",
        f"| z(auc_pr) | {_fmt(ctl['auc_z'], 3)} |",
        f"| p(auc_pr, one-sided) | {_fmt(ctl['auc_p_one_sided'], 6)} |",
        "",
        "## W2 acceptance gates (report-only)",
        "",
        "| gate | result |",
        "|---|---|",
        f"| hit >= 0.70 | {_fmt(gates['hit_ok_ge_0.70'])} |",
        f"| EV >= +0.75R | {_fmt(gates['ev_ok_ge_0.75'])} |",
        f"| Wilson LB >= 0.60 (diagnostic) | {_fmt(gates['wilson_lb_ok_ge_0.60'])} |",
        f"| trigger 7.5–10 trades/month | {_fmt(gates['trigger_ok_7.5_10'])} |",
        f"| **clears W2 acceptance** | {_fmt(r['clears_w2_acceptance'])} |",
        "",
    ]
    ps = r.get("per_seed") or {}
    if isinstance(ps, dict) and ps.get("n_seeds"):
        lines += [
            "| per-seed (MED-3) | value |", "|---|---|",
            f"| n_seeds | {_fmt(ps.get('n_seeds'), 0)} |",
            f"| best / worst precision | {_fmt(ps.get('best_precision'), 4)} / "
            f"{_fmt(ps.get('worst_precision'), 4)} |",
            f"| best-seed is null-outlier (z>=2) | {_fmt(ps.get('best_is_outlier'))} |",
            "",
        ]

    pbo = r.get("pbo")
    if pbo:
        d = pbo["deflated_pbo"]
        lines += [
            "## PBO / CSCV (P9-B protocol)",
            "",
            "| stat | value |", "|---|---|",
            f"| strategies × folds | {_fmt(pbo['S'], 0)} × {_fmt(pbo['T'], 0)} |",
            f"| pairs evaluated | {_fmt(pbo['n_pairs'], 0)} "
            f"(full enumeration: {_fmt(pbo['full_enumeration'])}) |",
            f"| **PBO (omega <= 0.5)** | **{_fmt(pbo['PBO_le_0.5'])}** "
            f"(accept <= {_fmt(pbo['pbo_accept_max'])}) |",
            f"| PBO strict (< 0.5) | {_fmt(pbo['PBO_lt_0.5'])} |",
            f"| rel-rank mean ± std | {_fmt(pbo['rel_rank_mean'], 3)} ± "
            f"{_fmt(pbo['rel_rank_std'], 3)} |",
            f"| rel-rank CI (2.5–97.5 %) | {_fmt(pbo['rel_rank_ci_low'], 3)} – "
            f"{_fmt(pbo['rel_rank_ci_high'], 3)} |",
            f"| rank-reversal fraction | {_fmt(pbo['frac_rank_reversal'])} |",
            f"| IS-best strategy counts | {json.dumps(pbo.get('is_best_names', pbo['is_best_counts']))} |",
            "",
            "### Deflated PBO (permutation null, labels permuted within folds)",
            "",
            "| stat | value |", "|---|---|",
            f"| null mean ± std | {_fmt(d['null_mean'], 4)} ± {_fmt(d['null_std'], 4)} |",
            f"| z(PBO, deflated) | {_fmt(d['z'], 3)} |",
            f"| p(PBO_null <= PBO_obs) | {_fmt(d['p_null_le_obs'], 6)} |",
            f"| PBO_obs − null mean | {_fmt(d['obs_minus_null_mean'], 4)} |",
            "",
        ]

    sr = r.get("deflated_sharpe")
    if sr:
        lines += [
            "## Deflated Sharpe (Bailey & López de Prado 2014)",
            "",
            "| stat | value |", "|---|---|",
            f"| SR_obs (per decision) | {_fmt(sr['sharpe_obs'])} |",
            f"| n_obs | {_fmt(sr['n_obs'], 0)} |",
            f"| N trials | {_fmt(sr['n_trials'], 0)} |",
            f"| sigma_SR = 1/sqrt(n-1) | {_fmt(sr['sigma_sharpe'], 6)} |",
            f"| **SR* = sigma_SR·zbar(N)** | **{_fmt(sr['sr_star'])}** |",
            f"| **PSR** | **{_fmt(sr['psr'])}** (deflated > 0 if PSR > 0.5) |",
            f"| PSR >= 0.95 | {_fmt(sr['psr_95_gate'])} |",
            "",
        ]
    else:
        lines += ["## Deflated Sharpe — n/a",
                  f"- reason: {r.get('sharpe_skip_reason', 'n/a')}", ""]

    au = r.get("deflated_aupr")
    if au:
        lines += [
            "## Deflated AUC-PR (P9-B §3.2 order statistic)",
            "",
            "| stat | value |", "|---|---|",
            f"| AUC-PR obs | {_fmt(au['auc_obs'])} |",
            f"| N trials | {_fmt(au['n_trials'], 0)} |",
            f"| null mu0 / sigma | {_fmt(au['mu0'], 5)} / {_fmt(au['sigma'], 5)} |",
            f"| **E[max|N] = mu0+σ·zbar(N)** | **{_fmt(au['e_max_null'])}** |",
            f"| **P(obs beats max of N noise)** | **{_fmt(au['p_beat_max'], 6)}** |",
            f"| beats E[max] | {_fmt(au['beats_emax'])} |",
            "",
        ]
    else:
        lines += ["## Deflated AUC-PR — n/a",
                  f"- reason: {r.get('aupr_skip_reason', 'n/a')}", ""]

    lines += [
        "## Verdict (report-only; decision is the orchestrator's)",
        "",
        f"- {r['note']}",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in", dest="in_path", required=True, type=Path,
                   help="input JSON (candidate + optional fold_matrix, schema above)")
    p.add_argument("--out", default=None, type=Path,
                   help="output path PREFIX (writes <out>.json and <out>.md); "
                        "default reports/pbo-W4-<tag>")
    p.add_argument("--tag", default=None, help="report tag; default from meta.run_id")
    p.add_argument("--seed", default=42, type=int)
    p.add_argument("--n-trials", default=1000, type=int,
                   help="permutation trials for deflated PBO")
    p.add_argument("--n-splits", default=16, type=int,
                   help="CSCV complementary-pair cap (0 = full enumeration, "
                        "P9-B exact)")
    p.add_argument("--n-deflate", default=None, type=int,
                   help="deflation N (default 91 = 74+12+5, TRIALS.md)")
    p.add_argument("--n-obs", default=None, type=int,
                   help="observations for the SR estimate (default meta.n_obs)")
    p.add_argument("--sd-r", default=None, type=float,
                   help="sd of per-decision r_net (default meta.sd_r or 1.033)")
    p.add_argument("--sharpe-obs", default=None, type=float,
                   help="explicit observed SR (else ev_net/sd_r)")
    p.add_argument("--mu0", default=None, type=float,
                   help="AUC-PR null location (default meta.aupr_null_mu0 or 0.1)")
    p.add_argument("--sigma", default=None, type=float,
                   help="AUC-PR null scale (default meta.aupr_null_sigma or 0.031)")
    return p.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.in_path.is_file():
        raise SystemExit(f"input not found: {args.in_path}")
    data = _load_input(args.in_path)
    cand = _get_candidate(data)
    meta = _meta(data)
    input_sha = _file_sha256(args.in_path)
    git_sha = _git_sha()

    n_deflate = args.n_deflate or int(
        meta.get("n_deflation_trials", DEFAULT_DEFLATION_TRIALS))
    run_id = str(meta.get("run_id", "RUN-W4"))
    tag = args.tag or run_id
    model = str(meta.get("model", "n/a"))
    segment = str(meta.get("segment", "n/a"))

    r: dict[str, Any] = {
        "run_id": run_id,
        "tag": tag,
        "model": model,
        "segment": segment,
        "git_sha": git_sha,
        "input_sha256": input_sha,
        "seed": int(args.seed),
        "n_trials": int(args.n_trials),
        "n_deflation": int(n_deflate),
        "n_splits_cv": int(args.n_splits),
        "protocol": str(meta.get("protocol", "threshold")),
    }

    # --- lift audit against controls + W2 gates ----------------------------
    audit = selection_lift_audit(cand, protocol=r["protocol"])
    r["candidate"] = audit["candidate"]
    r["controls"] = audit["controls"]
    r["w2_gates"] = audit["w2_gates"]
    r["per_seed"] = audit["per_seed"]
    r["clears_w2_acceptance"] = audit["clears_w2_acceptance"]
    r["note"] = audit["note"]

    # --- PBO/CSCV (optional fold matrix) ------------------------------------
    fm = _fold_matrix(data)
    if fm is not None:
        M, names = fm
        r["pbo"] = pboc_cscv(
            M, n_splits_cv=int(args.n_splits), n_trials=int(args.n_trials),
            seed=int(args.seed), names=names, n_deflation=int(n_deflate),
        )
    else:
        r["pbo"] = None

    # --- deflated Sharpe -----------------------------------------------------
    sharpe_obs = args.sharpe_obs
    ev_net = audit["candidate"]["ev_net"]
    sd_r = _parse_float_flag(
        None if args.sd_r is None else str(args.sd_r), meta, "sd_r", DEFAULT_SD_R)
    n_obs = args.n_obs or (int(meta["n_obs"]) if meta.get("n_obs") else None)
    if sharpe_obs is None and segment != "test":
        if ev_net is not None and sd_r is not None and sd_r > 0.0:
            sharpe_obs = ev_net / sd_r
        else:
            r["sharpe_skip_reason"] = (
                "no ev_net/sd_r -> no observed per-decision Sharpe available")
    if sharpe_obs is not None and n_obs is not None:
        r["deflated_sharpe"] = deflated_sharpe(
            float(sharpe_obs), int(n_obs), int(n_deflate))
    else:
        r["sharpe_skip_reason"] = r.get(
            "sharpe_skip_reason",
            "no n_obs available (supply --n-obs or meta.n_obs)")

    # --- deflated AUC-PR ------------------------------------------------------
    aupr_obs = audit["candidate"]["auc_pr"]
    if segment != "test" and aupr_obs is not None:
        mu0 = _parse_float_flag(args.mu0, meta, "aupr_null_mu0", AUPR_NULL_MU0)
        sigma = _parse_float_flag(args.sigma, meta, "aupr_null_sigma",
                                  AUPR_NULL_SIGMA)
        r["deflated_aupr"] = deflated_aupr(
            float(aupr_obs), int(n_deflate), mu0=float(mu0), sigma=float(sigma))
    else:
        r["aupr_skip_reason"] = ("auc_pr missing or segment is test "
                                 "(report-only)")

    out_prefix: Path = args.out or (ROOT / "reports" / f"pbo-W4-{tag}")
    out_prefix = out_prefix if out_prefix.suffix == "" else out_prefix.with_suffix("")
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    md_path = out_prefix.with_suffix(".md")
    json_path.write_text(
        json.dumps(_ufd(r), ensure_ascii=False, indent=2, sort_keys=True)
        + "\n", encoding="utf-8")
    md_path.write_text(
        _render_md(run_id, tag, {"model": model, "segment": segment}, r,
                   input_sha),
        encoding="utf-8")

    print(json.dumps(_ufd(r), ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
