r"""P0-a structural first-passage T' kill-test (PLAN-20261207, T-20261207-01).

Can a structural roughness model (<= 6-8 physics params) predict "tradeability"
of a day (T = exactly one side wins in H=30 from open(D+1)) better than ATR-only
and the saw-channel control (0.8421 @ 13%)?

Primary metric T'@13% = P(T | top-13% of val-adm rows by p_hat(T)) with:

  (a) T'@13% >= 0.87
  (b) day-block bootstrap LB >= 0.80   (B=2000, seed 20261206)
  (c) WFCV >= 4/5       (5 chrono val-day folds, FIXED model, per-fold re-selection
                         top-floor(0.13*n_i); fold PASS <=> k_i>=13 and n_i>=100 and T'>=0.80)
  (d) within-day null p <= 0.05        (999 perm, seed 20261206, same selected rows)
  (e) Brier skill > 0 vs ATR-only      (all val-adm rows, pairwise-finite)

Verdict (TRIALS amendment 5): PASS (all 5 bits) / PARTIAL (0.84<=T'<0.87 and LB>=0.80)
/ FAIL (T'<0.84 or LB<0.80; committed, ADR-0024, return T'=0.8421).

Estimator (amendment 1): sklearn LogisticRegression (LBFGS, random_state=0,
n_jobs=1, small L2 ridge C=1000) on [log(width), jump_share, vr_5_21,
vol_of_vol, xcorr_21] + intercept = 6 params.  beta_width >= 0 is pre-registered
(theory), the fitted train sign is REPORTED and never re-estimated on val.

Data (all read-only, PIT <= D-1, test day > 2025-09-26 NEVER read):
  pool.parquet -> pair_frame/_cell_mask (defaults H=30, k_sl=1.0, k_tp=1.65);
  daily lake data/raw/moex_iss_v3/RUN-20261202-114407-209a008/daily/<SECID>.parquet.

Determinism: two runs with the same config/run-id produce byte-identical JSON
(modulo the run_id field).  ``--repro`` compares the payload SHA256 to a stored
snapshot (config/report dir is deterministic).

CPU-only kill-test (no GPU).  Repro:
  .\scripts\run.ps1 scripts\train_trend_state.py --run-id TREND-P0a
  .\scripts\run.ps1 scripts\train_trend_state.py --run-id TREND-P0a-repro
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import nn_robot.models.trend_state as ts  # noqa: E402
from nn_robot.data.vol_forecast import (  # noqa: E402
    build_vol_features,
    fit_har_log_ols,
    load_clean_daily,
    sigma_h_from_har,
)
from scripts.decomp_diag import _cell_mask, pair_frame  # noqa: E402
from scripts.kill_chop_channel import day_block_levels  # noqa: E402

CONFIG_DEFAULT = ROOT / "configs/train_trend_state.yaml"
POOL_DEFAULT = ROOT / "data/processed/touch_grid/v1/RUN-20261205-touchgrid1/pool.parquet"
VAL_END = np.datetime64("2025-09-26", "ns")

_BANNED = ts.BANNED_SUBSTRINGS
_N_CROSS_SENTINEL = 61


def _cfg(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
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


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def _load_anchor_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    a = cfg.get("anchors", {})
    return {
        "n_train_adm": int(a.get("n_train_adm", 8769)),
        "n_val_adm": int(a.get("n_val_adm", 2114)),
        "t_train": float(a.get("t_train", 0.7406)),
        "t_val": float(a.get("t_val", 0.7365)),
        "n_val_t": int(a.get("n_val_t", 1557)),
    }


def _saw_controls(cfg: dict[str, Any]) -> tuple[float, float]:
    return float(cfg.get("saw_control", 0.8421)), float(cfg.get("always_t_val", 0.7365))


def run(daily_lake: Path, pool_path: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    # ------------------------------------------------------------------ pool
    pool = pq.read_table(pool_path).to_pandas()
    pair = pair_frame(pool)
    m = _cell_mask(pair, h=int(cfg.get("h", 30)), k_sl=float(cfg.get("k_sl", 1.0)),
                   k_tp=float(cfg.get("k_tp", 1.65)))
    adm = np.asarray(m["adm"], dtype=bool)
    T = np.asarray(m["either"], dtype=float)

    df = pair.reset_index()[["contract_id", "day", "_day", "segment_L", "asset_L",
                             "atr_pct_L", "tp_1.00_L", "sl_1.00_L"]].copy()
    df["T"] = T
    df["_day_ns"] = pd.DatetimeIndex(df["_day"]).as_unit("ns").to_numpy().astype("int64")
    df["_day"] = pd.DatetimeIndex(df["_day"]).as_unit("ns").to_numpy()
    seg = df["segment_L"].to_numpy()
    tr = (seg == "train") & adm
    va = (seg == "val") & adm

    # ------------------------------------------------------------ anchors
    n_tr, n_va = int(tr.sum()), int(va.sum())
    t_tr = float(np.mean(T[tr])) if n_tr else float("nan")
    t_va = float(np.mean(T[va])) if n_va else float("nan")
    n_val_t = int(T[va].sum())
    anc = _load_anchor_cfg(cfg)
    anchors_ok = (n_tr == anc["n_train_adm"] and n_va == anc["n_val_adm"]
                  and abs(t_tr - anc["t_train"]) <= 2e-3
                  and abs(t_va - anc["t_val"]) <= 2e-3 and n_val_t == anc["n_val_t"])
    if not anchors_ok:
        raise RuntimeError(
            "ANCHOR MISMATCH: n_train_adm/n_val_adm/T_train/T_val/n_val_t = "
            f"{n_tr}/{n_va}/{t_tr:.4f}/{t_va:.4f}/{n_val_t} "
            f"(expected {anc['n_train_adm']}/{anc['n_val_adm']}/"
            f"{anc['t_train']}/{anc['t_val']}/{anc['n_val_t']})")
    val_days = np.unique(df["_day_ns"].to_numpy()[va])
    n_val_days = int(len(val_days))

    # ----------------------------------------------------------- daily lake
    asset_of: dict[str, str] = (
        pool.drop_duplicates("contract_id").set_index("contract_id")["asset"].to_dict())
    contracts = sorted({str(c) for c in pool["contract_id"].unique()})
    need_contracts = sorted({str(c) for c in df.loc[tr | va, "contract_id"].unique()})
    clean: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    for c in contracts:
        f = daily_lake / f"{c}.parquet"
        if not f.exists():
            if c in need_contracts:
                missing.append(c)
            continue
        clean[c] = load_clean_daily(pq.read_table(f).to_pandas())
    if missing:
        raise RuntimeError(f"missing daily lake files for {len(missing)} pool contracts: "
                           f"{','.join(sorted(missing)[:10])}")

    # ------------------------------------------------------------- features
    grid = df.loc[tr | va, ["contract_id", "day"]].copy()
    feats = build_vol_features(grid, clean, asset_of)
    df = df.merge(feats, on=["contract_id", "day"], how="left", suffixes=("", "_f"))

    har_rows = df[tr].copy()
    har_c = fit_har_log_ols(har_rows)
    har_n = int(har_c.get("n", 0))
    if har_n < 20:
        raise RuntimeError(f"HAR-OLS train rows too few: n={har_n}")
    df["sigma_hat_H"] = sigma_h_from_har(
        har_c, df["logrv_d"].to_numpy(float), df["logrv_w"].to_numpy(float),
        df["logrv_m"].to_numpy(float), h=int(cfg.get("har_h", 30)))

    atr = df["atr_pct_L"].to_numpy(float)
    sh = df["sigma_hat_H"].to_numpy(float)
    width = np.where(np.isfinite(atr) & (atr > 0.0) & np.isfinite(sh) & (sh > 0.0),
                     atr / np.where(sh > 0.0, sh, np.nan), np.nan)
    df["log_width"] = np.where(np.isfinite(width) & (width > 0.0), np.log(width), np.nan)

    fam_dummy, fam_names = ts.build_family_dummies(df["asset_L"].astype(str).to_numpy())
    design = np.column_stack([
        df["log_width"].to_numpy(float),
        df["jump_share"].to_numpy(float),
        df["vr_5_21"].to_numpy(float),
        df["vol_of_vol"].to_numpy(float),
        df["xcorr_21"].to_numpy(float),
        fam_dummy,
    ])
    # ban-assert (TRIALS): outcome/auxiliary columns must NOT be design inputs.
    design_cols = list(ts.FEATURES) + list(fam_names)
    for col in design_cols:
        if any(b in col for b in _BANNED):
            raise RuntimeError(f"banned feature name in design: {col}")
    if design_cols[: len(ts.FEATURES)] != list(ts.FEATURES):
        raise RuntimeError(f"design must start with {list(ts.FEATURES)}: {design_cols}")
    if len(design_cols) != len(ts.FEATURES) + len(fam_names):
        raise RuntimeError(f"unexpected design columns: {design_cols}")

    # --------------------------------------------------------------- model
    tr_fin = tr & np.isfinite(design).all(axis=1)
    if int(tr_fin.sum()) < 100:
        raise RuntimeError(f"train finite rows too few: {int(tr_fin.sum())}")
    mdl = ts.fit_main_logistic(design[tr_fin], T[tr_fin],
                               c=float(cfg.get("estimator", {}).get("C", 1000.0)))
    params = ts.model_params(mdl, design_cols)
    wdir_ok, wdir_coef = ts.width_direction_ok(params)
    p_train = ts.predict_p(mdl, design[tr])
    p_val = ts.predict_p(mdl, design[va])

    atr_mdl = ts.fit_atr_only_logistic(
        df["atr_pct_L"].to_numpy(float)[tr & np.isfinite(df["atr_pct_L"].to_numpy(float))],
        T[tr & np.isfinite(df["atr_pct_L"].to_numpy(float))],
        c=float(cfg.get("estimator", {}).get("C", 1000.0)))
    p_atr = ts.predict_p(atr_mdl, df["atr_pct_L"].to_numpy(float)[va].reshape(-1, 1))

    # ---------------------------------------------------------- Brier (e)
    brier = ts.brier_skill(p_val, p_atr, T[va])

    # ---------------------------------------------------------- selection
    frac = float(cfg.get("frac", 0.13))
    n_pop = int(np.isfinite(p_val).sum())
    k = int(np.floor(frac * n_pop))
    ckey = df["contract_id"].to_numpy()[va]
    dkey = df["_day_ns"].to_numpy()[va]
    sel = ts.select_top_k(p_val, (ckey, dkey), k)
    if not sel.any():
        raise RuntimeError(f"selection empty: n_pop={n_pop}, k={k}")

    t_sel = T[va][sel]
    d_sel = df["_day"].to_numpy()[va][sel]
    reps, lb, diff_ci = day_block_levels(
        t_sel, d_sel, n_boot=int(cfg.get("n_boot", 2000)), seed=int(cfg.get("seed", 20261206)))
    t13 = float(np.mean(t_sel))
    day_va = df["_day"].to_numpy()[va]
    sel_stat = ts.selection_stats(T[va], sel, day_va, n_val_days)
    wfcv = ts.wfcv_stability(p_val, T[va], day_va,
                             (ckey, dkey), frac=frac,
                             folds=int(cfg.get("wfcv_folds", 5)),
                             t_min=float(cfg.get("wfcv_fold_t_min", 0.80)),
                             k_min=int(cfg.get("wfcv_k_min", 13)),
                             n_min=int(cfg.get("wfcv_n_min", 100)),
                             n_pass_min=int(cfg.get("wfcv_n_pass_min", 4)))
    wnull = ts.within_day_null(T[va], sel, day_va,
                               n_null=int(cfg.get("n_null", 999)),
                               seed=int(cfg.get("seed", 20261206)),
                               k_min=int(cfg.get("wfcv_k_min", 13)))

    # -------------------------------------------------- report-only controls
    maxcell = ts.max_cell_null(
        {f: df[f].to_numpy(float)[va] for f in ts.FEATURES}, T[va],
        day_va, frac=frac,
        n_perm=int(cfg.get("n_perm_maxcell", 199)), seed=int(cfg.get("seed", 20261206)))
    byyear = ts.by_year_prime(T[va], sel, day_va)
    n_cross = ((df["tp_1.00_L"].to_numpy(float)[va] < _N_CROSS_SENTINEL).astype(float)
               + (df["sl_1.00_L"].to_numpy(float)[va] < _N_CROSS_SENTINEL).astype(float))
    has_cross = np.isfinite(n_cross)
    if (has_cross & np.isfinite(p_val)).any():
        nc = (n_cross[has_cross & np.isfinite(p_val)],
              p_val[has_cross & np.isfinite(p_val)])
        rho = float(pd.Series(nc[0]).corr(pd.Series(nc[1]), method="spearman"))
    else:
        rho = float("nan")
    n_cross_sel = float(np.mean(n_cross[sel])) if sel.any() else float("nan")
    n_cross_all = float(np.mean(n_cross[has_cross]))

    saw_ctl, always_t = _saw_controls(cfg)
    result = ts.verdict(t13, lb, bool(wfcv["gate_ok"]), float(wnull["p"]),
                        float(brier["skill"]),
                        t_pass=float(cfg.get("gate_t_pass", 0.87)),
                        t_partial_lo=float(cfg.get("gate_t_partial_lo", 0.84)),
                        lb_ok=float(cfg.get("gate_lb_ok", 0.80)),
                        null_alpha=float(cfg.get("gate_null_alpha", 0.05)))

    # deterministic payload order
    out: dict[str, Any] = {
        "run_id": None,
        "git_sha": _git_sha(),
        "pool": _rel(pool_path),
        "daily_lake": _rel(daily_lake),
        "h": int(cfg.get("h", 30)), "k_sl": float(cfg.get("k_sl", 1.0)),
        "k_tp": float(cfg.get("k_tp", 1.65)), "har_h": int(cfg.get("har_h", 30)),
        "frac": frac, "n_boot": int(cfg.get("n_boot", 2000)),
        "seed": int(cfg.get("seed", 20261206)),
        "anchors": {
            "n_train_adm": n_tr, "n_val_adm": n_va, "T_train": t_tr,
            "T_val": t_va, "n_val_T": n_val_t, "n_val_days": n_val_days,
            "ok": anchors_ok,
        },
        "har": {"n_fit_rows": har_n, "coefs": {k: float(v) for k, v in har_c.items()}},
        "model": {
            "features": list(ts.FEATURES),
            "family_dummies": list(fam_names),
            "n_family_dummies": len(fam_names),
            "tau_fixed": float(cfg.get("tau_fixed", ts.TAU_FIXED)),
            "n_params": len(design_cols) + 1,
            "params": {k: float(v) for k, v in params.items()},
            "width_direction_pre_registered": "beta_width >= 0",
            "width_sign_ok": wdir_ok, "beta_log_width": wdir_coef,
        },
        "brier": brier,
        "selection": {
            "n_pop": n_pop, "k": k, "coverage": round(float(n_pop / max(n_va, 1)), 4),
            **sel_stat,
        },
        "gate": {
            "T_prime_13": t13, "lb_13": lb, "diff_ci": [float(diff_ci[0]), float(diff_ci[1])],
            "wfcv": wfcv, "null": wnull, "skill": float(brier["skill"]),
            "result": result,
        },
        "controls": {
            "saw_control_T_prime_13": saw_ctl, "always_T_val": always_t,
            "random_select": {"mean": float(wnull["random_mean"]),
                              "sd": float(wnull["random_sd"])},
            "by_year": byyear,
            "max_cell_null": maxcell,
            "n_cross": {
                "spearman_vs_p_hat": rho, "mean_selected": n_cross_sel,
                "mean_all": n_cross_all,
                "n_val_rows_finite_cross": int(has_cross.sum())},
        },
        "anchors_ok": anchors_ok,
        "shas": {
            "pool": _sha256_file(pool_path)[:16],
            "daily_lake_marker": _sha256_file(daily_lake / "SiZ6.parquet")[:16] if
            (daily_lake / "SiZ6.parquet").exists() else "n/a",
            "null_levels": str(wnull.get("levels_sha", "")),
        },
    }
    return out


def _fmt_md(o: dict[str, Any]) -> str:
    a = o["anchors"]
    g = o["gate"]
    s = o["selection"]
    m = o["model"]
    c = o["controls"]
    lines = [
        f"# Structural first-passage T' kill-test — `{o['run_id']}`",
        "",
        f"- H={o['h']} k_sl={o['k_sl']} k_tp={o['k_tp']} (frozen control, ADR-0020), "
        f"frac {o['frac']}, B={o['n_boot']} seed={o['seed']}, test NOT read.",
        f"- Pairs: train/val adm_30 = {a['n_train_adm']}/{a['n_val_adm']}; "
        f"T_train {a['T_train']:.4f} / T_val base {a['T_val']:.4f} / n_val_T {a['n_val_T']} "
        f"/ {a['n_val_days']} days (anchors OK={a['ok']}).",
        f"- git {o['git_sha']}",
        "",
        f"## Модель (sklearn LR, {m['n_params']} params: "
        f"{', '.join(m['features'])} + {m['n_family_dummies']} family dummies "
        f"(16-1), tau fixed {m['tau_fixed']} NOT estimated)",
        "",
        "- Monotonicity pre-registered: `beta_width >= 0`; fitted train sign -> "
        f"`beta_log_width = {m['beta_log_width']:.4f}` (sign OK={m['width_sign_ok']}).",
        f"- HAR-RV(log) OLS fit rows {o['har']['n_fit_rows']} "
        f"(coefs {', '.join(f'{k}={v:.3f}' for k, v in o['har']['coefs'].items() if k != 'n')}).",
        "",
        "## Gate (val, primary 13%)",
        "",
        f"| bit | value | gate |",
        "|---|---|---|",
        f"| T'@13% | **{g['T_prime_13']:.4f}** | >= 0.87 |",
        f"| day-block LB | {g['lb_13']:.4f} (diff_CI [{g['diff_ci'][0]:+.4f},"
        f"{g['diff_ci'][1]:+.4f}]) | >= 0.80 |",
        f"| WFCV | {g['wfcv']['n_pass']}/{g['wfcv']['folds_n']} | >= 4/5 |",
        f"| within-day null | p={g['null']['p']:.4f} (random {c['random_select']['mean']:.4f}"
        f"±{c['random_select']['sd']:.4f}) | <= 0.05 |",
        f"| Brier skill | {g['skill']:.4f} (main {o['brier']['brier_main']:.5f}, "
        f"atr {o['brier']['brier_atr']:.5f}, n {o['brier']['n']}) | > 0 |",
        "",
        f"**Selection**: n_pop {s['n_pop']} (coverage {s['coverage']}), "
        f"k={s['k']}, n_sel {s['n']}, rate {s['rate_per_month']:.2f}/мес.",
        "",
        "## Вердикт (TRIALS amendment 5): **" + g["result"] + "**",
        "",
        "- PASS (все биты) → структурный T'-движок найден, в леджедр, композит T'·U'.",
        "- PARTIAL (0.84≤T'<0.87 ∧ LB≥0.80) → T' в леджедр, центр тяжести на U'/ёмкость.",
        "- FAIL (T'<0.84 ИЛИ LB<0.80) → вернуть T'=0.8421, FAIL в леджедр (ADR-0024).",
        "",
        "## Отчёты (не гейт)",
        "",
        "- saw-channel контроль T'@13% = {} (EXP-20261207-001, статичный, НЕ пересчитывается); "
        "always-T val {}.".format(c['saw_control_T_prime_13'], c['always_T_val']),
        f"- by_year: " + "; ".join(
            f"{y['year']}: {y['T_prime']:.4f} (n {y['n']})" for y in c["by_year"]["years"]),
        f"- max-cell null p={c['max_cell_null']['p']:.4f} "
        f"(best {c['max_cell_null']['best_cell']}, obs {c['max_cell_null']['obs_max']:.4f}).",
        f"- n_cross proxy: spearman vs p_hat {c['n_cross']['spearman_vs_p_hat']:.4f}, "
        f"mean sel {c['n_cross']['mean_selected']:.4f} / all {c['n_cross']['mean_all']:.4f}.",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", type=Path, default=POOL_DEFAULT)
    ap.add_argument("--daily-lake", type=Path,
                    default=ROOT / (_cfg(Path(CONFIG_DEFAULT)).get("daily_lake")
                                    or "data/raw/moex_iss_v3/RUN-20261202-114407-209a008/daily"))
    ap.add_argument("--config", type=Path, default=Path(CONFIG_DEFAULT))
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args(argv)

    cfg = _cfg(args.config)
    out = run(args.daily_lake, args.pool, cfg)
    out["run_id"] = args.run_id

    jp = ROOT / "reports" / f"trend-state-{args.run_id}.json"
    mp = ROOT / "reports" / f"trend-state-{args.run_id}.md"
    jp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    mp.write_text(_fmt_md(out), encoding="utf-8")
    g = out["gate"]
    print(json.dumps({"result": g["result"], "T_prime_13": g["T_prime_13"],
                      "lb_13": g["lb_13"], "wfcv": g["wfcv"]["n_pass"],
                      "null_p": g["null"]["p"], "skill": g["skill"]},
                     ensure_ascii=False))
    print(f"reports written: {jp.name}, {mp.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
