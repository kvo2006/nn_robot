r"""W0.5 kill-test "saw/chop channel" (PLAN-20261206b W0.5, TRIALS T-20261206-07b).

Can the "saw/chop" channel deliver the headroom needed for the goal? Cheap monotone
model (<= 3 PIT features, signs pre-registered: LOW ret_vol_corr_21 and LOW
x_vol_percentile_252 => less saw / more clean trend) with a FIXED control point
(k_sl 1.0 / k_tp 1.65 / H 30). Thresholds are learned on TRAIN only; evaluation on
VAL only. Test split (segment == "test") is excluded BEFORE any aggregation and is
never read.

Primary metric: T' = P(either side wins | selected) at 13% selection (level for
N ~ 29/month at 8 slots), with day-block bootstrap CI (B=2000, seed fixed).

Gate (pre-registered in TRIALS T-20261206-07b):
  model T'@13% >= 0.85 and day-block LB > 0.80  =>  LEAD  (W1 funded)
  0.80 <= T' < 0.85                              =>  PAIRED (channel only with W2/W4)
  T' < 0.80                                      =>  PIVOT  (W4 hazard + q_travel/q_dir;
                                                          W1-W3 not funded; ceiling report)

Anchors that MUST reproduce (diagnostic 2026-12-06, `.tmp/screen_T_static.py`):
  train 8 769 / val 2 114 adm_30 rows; T_train 0.7406 / T_val base 0.7365;
  single ret_vol_corr_21: T' 0.8021 (13%) / 0.8222 (10%);
  single x_vol_percentile_252: T' 0.7857 (13%).
vol_ratio: reference-only (no pre-registered sign -> NOT in the model).

Determinism: two runs produce byte-identical JSON (sha256 reported). Even a FAIL
is committed and logged in the ledger (RULES/ADR-0024).

Repro:  .\scripts\run.ps1 scripts\kill_chop_channel.py --run-id CHOP-KILL-<id>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nn_robot.backtest.first_passage import KSL_LEVELS, KTP_LEVELS, H_LEVELS  # noqa: F401,E402
from scripts.decomp_diag import _cell_mask, pair_frame  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
POOL_DEFAULT = ROOT / "data/processed/touch_grid/v1/RUN-20261205-touchgrid1/pool.parquet"
F4_DEFAULT = ROOT / "data/processed/features_v4/F4/v1/f4.parquet"

H = 30                      # frozen control point (ADR-0020)
K_SL = 1.0
K_TP = 1.65
N_BOOT = 2000
SEED = 20261206

# signs pre-registered (plans W0.5): LOW -> less saw -> selected first (ascending)
SIGNED_FEATURES = ("ret_vol_corr_21", "x_vol_percentile_252")
REFERENCE_FEATURES = ("vol_ratio",)  # no pre-registered sign -> reference only
FRAC_MAIN = 0.13
FRACS = (0.13, 0.10, 0.05)

# anchors from diagnostic 2026-12-06 (pre-registered; tolerance 2e-3 on T', 1 on counts)
ANCHOR = {
    "n_train_adm": 8769,
    "n_val_adm": 2114,
    "T_train": 0.7406,
    "T_val_base": 0.7365,
    "single_ret_vol_corr_21_013": 0.8021,
    "single_ret_vol_corr_21_010": 0.8222,
    "single_x_vol_percentile_252_013": 0.7857,
}


# ---------------------------------------------------------------------------
# Pure helpers (no IO; RNG only in bootstrap with fixed seed)
# ---------------------------------------------------------------------------


def percentile_rank(ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Deterministic empirical rank of x within finite `ref` (in [0,1]); NaN -> NaN.

    rank = (# finite ref values < x) / (# finite ref values), via searchsorted.
    """
    ref = np.asarray(ref, dtype=float)
    x = np.asarray(x, dtype=float)
    ref_ok = ref[np.isfinite(ref)]
    s = np.sort(ref_ok)
    denom = max(len(s), 1)
    rank = np.searchsorted(s, x, side="left").astype(float) / denom
    return np.where(np.isfinite(x), rank, np.nan)


def _row_score(feat_cols: list[np.ndarray]) -> np.ndarray:
    """Mean over feature percentiles; row NaN if ANY feature is non-finite."""
    arr = np.column_stack(feat_cols)
    fin = np.all(np.isfinite(arr), axis=1)
    out = np.full(arr.shape[0], np.nan)
    out[fin] = arr[fin].mean(axis=1)
    return out


def model_scores(train: dict[str, np.ndarray], val: dict[str, np.ndarray],
                 signed: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """(train_score, val_score): per-feature percentile-rank vs TRAIN, then rowwise mean."""
    tr_feats: list[np.ndarray] = []
    va_feats: list[np.ndarray] = []
    for f in signed:
        ref = np.asarray(train[f], dtype=float)
        tr_feats.append(percentile_rank(ref, ref))
        va_feats.append(percentile_rank(ref, np.asarray(val[f], dtype=float)))
    return _row_score(tr_feats), _row_score(va_feats)


def select_low(score_tr: np.ndarray, score_va: np.ndarray, frac: float) -> tuple[float, np.ndarray]:
    """Threshold from TRAIN q-frac (low = better); mask on val; float threshold."""
    thr = float(np.nanquantile(score_tr, frac))
    sel = np.isfinite(score_va) & (score_va <= thr)
    return thr, sel


def day_block_levels(t_sel: np.ndarray, days_sel: np.ndarray, n_boot: int = N_BOOT,
                     seed: int = SEED) -> tuple[np.ndarray, float, np.ndarray]:
    """Day-block bootstrap of the SELECTED-subset mean T' (levels).

    Returns (levels, lb, diff_quantiles): lb = 2.5% quantile of levels;
    diff_quantiles = 2.5/97.5% quantiles of (level - base_level) of all VAL-day
    selected rows (used only for reporting; gate uses LB of levels).
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(days_sel)
    idx = {u: np.flatnonzero(days_sel == u) for u in uniq}
    base = float(t_sel.mean())
    reps = np.empty(n_boot)
    for k in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        vals = np.concatenate([t_sel[idx[u]] for u in pick])
        reps[k] = vals.mean()
    lb = float(np.quantile(reps, 0.025))
    return reps, lb, np.quantile(reps - base, [0.025, 0.975])


def verdict(t_prime: float, lb: float) -> str:
    """Pre-registered gate (TRIALS T-20261206-07b)."""
    if t_prime >= 0.85 and lb > 0.80:
        return "LEAD"
    if t_prime >= 0.80:
        return "PAIRED"
    return "PIVOT"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str:
    try:
        import subprocess
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:  # pragma: no cover
        return "unknown"


def run(pool_path: Path, f4_path: Path) -> dict[str, Any]:
    pool = pq.read_table(pool_path).to_pandas()
    f4 = pq.read_table(f4_path).to_pandas()

    # ---- pairs + masks (reuse decomp_diag, test excluded inside pair_frame) ----
    pair = pair_frame(pool)
    masks = _cell_mask(pair, h=H, k_sl=K_SL, k_tp=K_TP)
    adm = masks["adm"]
    T = masks["either"].astype(float)

    # ---- F4 features (side>0, dedup, day dtype cast to pool ns) ----
    f4 = f4[f4["side"] > 0]
    feats = ["contract_id", "day"] + list(SIGNED_FEATURES) + list(REFERENCE_FEATURES)
    f4 = f4[feats].drop_duplicates(["contract_id", "day"])
    f4["day"] = f4["day"].astype(pool["day"].dtype)

    p = pair.reset_index()
    j = p.merge(f4, on=["contract_id", "day"], how="left", validate="one_to_one")
    tr = j["segment_L"].eq("train").to_numpy() & adm
    va = j["segment_L"].eq("val").to_numpy() & adm

    n_tr, n_va = int(tr.sum()), int(va.sum())
    T_tr = float(T[tr].mean())
    T_va = float(T[va].mean())
    T_val = T[va]
    day_va = _as_ns_days(j.loc[va, "day"].to_numpy())

    # ---- anchors (must reproduce; fail-fast otherwise) ----
    anchors_ok = all([
        abs(n_tr - ANCHOR["n_train_adm"]) <= 1,
        abs(n_va - ANCHOR["n_val_adm"]) <= 1,
        abs(T_tr - ANCHOR["T_train"]) <= 2e-3,
        abs(T_va - ANCHOR["T_val_base"]) <= 2e-3,
    ])
    if not anchors_ok:
        raise AssertionError(
            f"premise anchors not reproduced: n_tr/n_va={n_tr}/{n_va} "
            f"T_train/T_val={T_tr:.4f}/{T_va:.4f} vs {ANCHOR}")

    # ---- single-feature anchors + reference-only vol_ratio ----
    singles: dict[str, dict[str, Any]] = {}
    for f in list(SIGNED_FEATURES) + list(REFERENCE_FEATURES):
        row: dict[str, Any] = {"base_val": T_va}
        x_tr = j.loc[tr, f].to_numpy(float)
        x_va = j.loc[va, f].to_numpy(float)
        for frac in FRACS:
            thr = float(np.nanquantile(x_tr, frac))
            sel = np.isfinite(x_va) & (x_va <= thr)
            t_p = float(T_val[sel].mean()) if sel.sum() else float("nan")
            _, lb, dq = day_block_levels(T_val[sel], day_va[sel])
            row[f"frac_{frac:.2f}"] = {
                "thr": thr, "n": int(sel.sum()), "rate": float(sel.sum() / n_va),
                "T_prime": t_p, "lift": t_p / T_va,
                "lb": lb, "diff_ci": [float(dq[0]), float(dq[1])],
            }
        singles[f] = row

    # ---- model: mean of signed-feature percentile ranks (low = better) ----
    train_feats = {f: j.loc[tr, f].to_numpy(float) for f in SIGNED_FEATURES}
    val_feats = {f: j.loc[va, f].to_numpy(float) for f in SIGNED_FEATURES}
    tr_score, va_score = model_scores(train_feats, val_feats, SIGNED_FEATURES)

    model_rows: dict[str, dict[str, Any]] = {}
    for frac in FRACS:
        thr, sel = select_low(tr_score, va_score, frac)
        t_p = float(T_val[sel].mean()) if sel.sum() else float("nan")
        reps, lb, dq = day_block_levels(T_val[sel], day_va[sel])
        model_rows[f"frac_{frac:.2f}"] = {
            "thr": thr, "n": int(sel.sum()), "rate": float(sel.sum() / n_va),
            "T_prime": t_p, "lift": t_p / T_va,
            "lb": lb, "diff_ci": [float(dq[0]), float(dq[1])],
            "levels_sha": hashlib.sha256(reps.tobytes()).hexdigest()[:16],
        }

    primary = model_rows[f"frac_{FRAC_MAIN:.2f}"]
    v = verdict(primary["T_prime"], primary["lb"])

    out: dict[str, Any] = {
        "run_id": None, "pool": str(pool_path), "f4": str(f4_path),
        "git_sha": _git_sha(), "h": H, "k_sl": K_SL, "k_tp": K_TP,
        "n_boot": N_BOOT, "seed": SEED, "frac_main": FRAC_MAIN,
        "pairs": {"n_total": int(len(pair)), "n_train_adm": n_tr, "n_val_adm": n_va},
        "base": {"T_train": T_tr, "T_val": T_va},
        "anchors_ok": anchors_ok,
        "singles": singles,
        "model": {"features": list(SIGNED_FEATURES), "rows": model_rows},
        "reference": {"features": list(REFERENCE_FEATURES)},
        "verdict": {
            "T_prime_13": primary["T_prime"], "lb_13": primary["lb"],
            "result": v,
        },
        "shas": {"pool": _sha256_file(pool_path)[:16],
                 "f4": _sha256_file(f4_path)[:16]},
    }
    return out


def _as_ns_days(days: np.ndarray) -> np.ndarray:
    return pd.DatetimeIndex(days).as_unit("ns").to_numpy()


def _fmt_md(o: dict[str, Any], run_id: str) -> str:
    rows = []
    for f, row in o["singles"].items():
        for frac in FRACS:
            r = row[f"frac_{frac:.2f}"]
            rows.append((f, frac, r))
    lines = [
        f"# Chop-channel kill-test — `{run_id}`",
        "",
        f"- H={o['h']} k_sl={o['k_sl']} k_tp={o['k_tp']} (frozen control, ADR-0020), "
        f"B={o['n_boot']} seed={o['seed']}, test NOT read.",
        f"- Pairs: {o['pairs']['n_total']} total; adm_30 train/val = "
        f"{o['pairs']['n_train_adm']}/{o['pairs']['n_val_adm']}; "
        f"T_train {o['base']['T_train']:.4f} / T_val base {o['base']['T_val']:.4f} "
        f"(anchors OK={o['anchors_ok']}).",
        f"- git {o['git_sha']}",
        "",
        "## T' (P(either wins | selected)) by selection rate — VAL",
        "",
        "| model/feature | frac | thr(train) | n_sel | rate | T' | L_T'× | day-block LB | diff_CI |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    # model rows first
    for frac in FRACS:
        r = o["model"]["rows"][f"frac_{frac:.2f}"]
        lines.append(
            f"| **model** ({', '.join(o['model']['features'])}) | {frac:.2f} | {r['thr']:.4f} | "
            f"{r['n']} | {r['rate']:.3f} | **{r['T_prime']:.4f}** | {r['lift']:.3f} | "
            f"{r['lb']:.4f} | [{r['diff_ci'][0]:+.4f},{r['diff_ci'][1]:+.4f}] |")
    for f, frac, r in rows:
        lines.append(
            f"| {f} | {frac:.2f} | {r['thr']:.4f} | {r['n']} | {r['rate']:.3f} | "
            f"{r['T_prime']:.4f} | {r['lift']:.3f} | {r['lb']:.4f} | "
            f"[{r['diff_ci'][0]:+.4f},{r['diff_ci'][1]:+.4f}] |")
    v = o["verdict"]
    lines += [
        "",
        f"## Вердикт (gate T-20261206-07b, primary frac {FRAC_MAIN:.2f})",
        "",
        f"**T'@13% = {v['T_prime_13']:.4f}**, **day-block LB = {v['lb_13']:.4f}** => "
        f"**{v['result']}**",
        "",
        "- LEAD (T'≥0.85 ∧ LB>0.80): канал ведущий, W1 финансируется.",
        "- PAIRED (0.80≤T'<0.85): канал только в паре с W2/W4 (цель по `N_min`).",
        "- PIVOT (T'<0.80): W4(hazard)+`q_travel/q_dir` в приоритет, W1–W3 не финансируются, ceiling-отчёт.",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", type=Path, default=POOL_DEFAULT)
    ap.add_argument("--f4", type=Path, default=F4_DEFAULT)
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args(argv)

    out = run(args.pool, args.f4)
    out["run_id"] = args.run_id

    jp = ROOT / "reports" / f"chop-kill-{args.run_id}.json"
    mp = ROOT / "reports" / f"chop-kill-{args.run_id}.md"
    jp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    mp.write_text(_fmt_md(out, args.run_id), encoding="utf-8")
    print(json.dumps(out["verdict"], ensure_ascii=False))
    print(f"reports written: {jp.name}, {mp.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
