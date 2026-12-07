"""P1-a / P1-b -- cross-sectional relative U' (PLAN-20261207, T-20261207-03/-04).

Canonical CLI that measures ``U' = P(assigned side == winner)`` on the frozen
control T-pairs (1.0/1.65/H30, adm_30 both sides, exactly one side wins)
where the side is assigned by the **cross-sectional relative rank** of the
front calendar within the day:

* P1-a (T-20261207-03, default): LONG the composite-strong half (mean of
  within-day percentile ranks of ``carry_z_252`` and ``x_ret_21_raw`` >= 0.5),
  SHORT the weak half (< 0.5).
* P1-b (T-20261207-04, ``--signal o_rr_25d --negate-signal ...``): the
  directional risk-reversal measure ``o_rr_25d`` from the options surface
  store (PIT <= D-1).  Direction fixed at pre-registration: LOW rr (call
  skew) -> LONG, HIGH rr (put skew) -> SHORT.  Mechanically we feed
  ``-(o_rr_25d)`` so that side = LONG at composite >= 0.5 exactly mirrors the
  P1-a median split (equivalence documented in TRIALS T-04).

Population (pre-registered): ALL val T-pairs (``d_y != 0 & adm_30 & val &
day <= VAL_END`` & signal feature(s) finite), WITHOUT the ``rd > k`` filter
(the signal is PIT <= D-1 -- no intra-window move, no mechanical barrier
asymmetry).  Abstention: NaN feature or a day with < 2 eligible pairs.

Gate (fixed before val): PRIMARY = day-block 95% CI of
``excess = U' - U0(geo)`` has LB > 0, where ``U0(geo)`` is the analytic
barrier-geometry null at entry ``x = 0`` (p_long = 1.0/2.65 = 0.37736,
p_short = 0.62264 -- P0-b lesson: the null must be a PROCESS model, not a
coin); WFCV >= 4/5 (per-fold excess > 0); economics ``p_comp = T'_saw * U'``
with the goal law ``F * ((1+b_net)*p_comp - 1) >= 7.5`` (PASS requires
``p_comp >= 0.5548 <=> U' >= 0.6589``).  PASS -> P2/P1-fill; PARTIAL (info
present, no path) -> ledger + P0-a; FAIL -> P0-a (T-01).  FAIL is committed
(ADR-0024).

Inputs / outputs:

  data/processed/touch_grid/v1/RUN-20261205-touchgrid1/pool.parquet  (input)
  <feature store> (--features): F4 store (P1-a) or O_* options store (P1-b)
  data/processed/cross_rank/v1/<run-id>/decisions.parquet            (+ run.json, sha256)
  reports/<prefix>-<run-id>.{json,md}

Determinism: run twice with the same config/run-id -> byte-identical
json/md/payload.  ``--repro`` compares the payload SHA256 to the first run.

test (``day > VAL_END=2025-09-26``) is never read or used (assert); the pool
is read, pairs built from train+val only (mirrors decomp_diag.pair_frame).
No 1m lake is read (inputs are only pool + feature store).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nn_robot.data.cross_rank import (
    CrossRankConfig,
    by_year_u,
    cross_sectional_gate,
    smile_rank_corr,
    tercile_split,
    within_day_composite,
)
from nn_robot.data.transport import repo_git_sha
from nn_robot.models.side_selector import SIDE_LONG

DEFAULT_CONFIG = ROOT / "configs" / "train_cross_rank.yaml"
DEFAULT_OUT = ROOT / "reports"
VAL_END = "2025-09-26"
K_SL, K_TP, H = 1.0, 1.65, 30          # control cell (ADR-0020)
SIGNAL = ("carry_z_252", "x_ret_21_raw")

# Sanity anchors (verified diagnostics of the orchestrator / pre-reg):
PAIRS_ADM = 10883
VAL_T_ADM = 1557
DY_BALANCE_VAL_T = 0.5042
TRIALS_TRIAL = "T-20261207-03"
TRIALS_PLAN = "PLAN-20261207-goal-path"
T_SAW = 0.8421
B_NET = 1.569043
FILL8 = 17.62
GOAL_LAW = 7.5


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p: Path) -> str:
    return _sha256_bytes(p.read_bytes())


def pair_frame(pool: pd.DataFrame) -> pd.DataFrame:
    """Long x short pairs on (contract_id, day); test excluded (mirrors
    scripts/decomp_diag.pair_frame / train_intraday_confirm.pair_frame)."""
    d = pool[pool["segment"] != "test"].copy()
    key = ["contract_id", "day"]
    lg = d[d["side"] > 0].set_index(key)
    sh = d[d["side"] < 0].set_index(key)
    pair = lg.join(sh, lsuffix="_L", rsuffix="_S", how="inner")
    day_idx = pd.DatetimeIndex(pair.index.get_level_values("day"))
    pair["_day"] = day_idx.as_unit("ns").to_numpy()
    return pair.reset_index()


def cell_mask(pair: pd.DataFrame) -> dict[str, np.ndarray]:
    """Control-cell masks for 1.0/1.65/H30 (mirror decomp_diag._cell_mask)."""
    adm = (pair[f"adm_{H}_L"].to_numpy() == 1) & (pair[f"adm_{H}_S"].to_numpy() == 1)
    tp_l = pair[f"tp_{K_TP:.2f}_L"].to_numpy(dtype=int)
    sl_l = pair[f"sl_{K_SL:.2f}_L"].to_numpy(dtype=int)
    tp_s = pair[f"tp_{K_TP:.2f}_S"].to_numpy(dtype=int)
    sl_s = pair[f"sl_{K_SL:.2f}_S"].to_numpy(dtype=int)
    yl = (tp_l <= H) & (sl_l > tp_l)
    ys = (tp_s <= H) & (sl_s > tp_s)
    return {"adm": adm, "y_long": yl, "y_short": ys}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--signal", default=None,
                    help="comma-separated signal columns (overrides config; "
                         "P1-b: o_rr_25d)")
    ap.add_argument("--features", default=None,
                    help="feature store path (overrides config `f4`; "
                         "P1-b: O_*/v1/o.parquet)")
    ap.add_argument("--negate-signal", action="store_true",
                    help="feed -(signal) before ranking (P1-b direction: "
                         "LOW rr -> LONG / HIGH rr -> SHORT, fixed pre-reg)")
    ap.add_argument("--prefix", default="p1a",
                    help="report filename prefix (P1-b: p1b)")
    ap.add_argument("--trial", default=None,
                    help="trial id (P1-b: T-20261207-04)")
    ap.add_argument("--report-extra", default=None,
                    help="comma-separated report-only columns loaded from the "
                         "store (P1-b: o_smile_25d -- curvature reference, "
                         "never gating)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--repro", action="store_true",
                    help="re-run and compare the payload SHA256 to run.json")
    return ap.parse_args(argv)


def _load_signal_features(path: Path, cols: Sequence[str]) -> pd.DataFrame:
    """Signal feature rows deduped on (contract_id, day).

    Works for both the F4 store (has a ``side`` column, side-identical
    features -- we keep the long row) and the O_* options store (no ``side``
    column, one row per (contract_id, day)).
    """
    need = [c for c in cols if c not in ("contract_id", "day")]
    probe = pd.read_parquet(path, columns=None)
    read_cols = ["contract_id", "day"] + [c for c in need if c in probe.columns]
    f = pd.read_parquet(path, columns=read_cols)
    if "side" in f.columns:
        f = f[f["side"] == 0]  # side-identical features -- long row
    f = f[["contract_id", "day"] + [c for c in read_cols
                                    if c not in ("contract_id", "day")]].copy()
    f["_day"] = pd.DatetimeIndex(pd.to_datetime(f["day"], errors="coerce")) \
        .normalize().as_unit("ns")
    f = f.drop_duplicates(subset=["contract_id", "_day"])
    return f


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_yaml = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cfg = dict(cfg_yaml["cross_rank"])
    routes = {k: cfg[k] for k in ("pool", "f4", "reports_root", "out_root")}

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or ("P1A-" + pd.Timestamp.utcnow().strftime("%Y%m%d-%H%M%S"))

    val_end = pd.Timestamp(cfg["val_end"])
    signal = tuple(cfg.get("signal_features", list(SIGNAL)))
    if args.signal:
        signal = tuple(s.strip() for s in args.signal.split(",") if s.strip())
    if not signal:
        raise ValueError("signal is empty; pass --signal or configure signal_features")
    store_path = Path(args.features) if args.features else \
        ROOT / Path(cfg.get("feature_store", routes["f4"]))
    negate = bool(args.negate_signal)
    prefix = args.prefix or "p1a"
    trial = args.trial or TRIALS_TRIAL
    report_extra = [s.strip() for s in (args.report_extra or "").split(",")
                    if s.strip()]

    # Single-column signal (P1-b): append a constant column so the composite
    # reduces to the feature's own cross-sectional rank (median split).
    signal_cols = list(signal)
    if len(signal_cols) == 1:
        signal_cols.append("__const")

    # ---- load pool / pairs / control masks (test never used) ----
    pool = pd.read_parquet(ROOT / Path(routes["pool"]))
    pair = pair_frame(pool)
    if (pd.to_datetime(pair["day"]) > val_end).any():
        raise ValueError("pair frame contains rows with day > VAL_END (test touched)")
    m = cell_mask(pair)
    dy = np.where(m["y_long"], 1.0, np.where(m["y_short"], -1.0, 0.0)).astype(float)
    T = (dy != 0.0) & m["adm"]
    seg = pair["segment_L"].astype(str).to_numpy()
    day = pair["_day"].to_numpy(dtype="datetime64[ns]")
    val = (seg == "val") & (day <= np.datetime64(str(val_end.date())))
    val_T = val & T

    # ---- anchors (fail-fast, same as P0-b) ----
    n_pairs_adm = int(m["adm"].sum())
    n_val_T = int(val_T.sum())
    dy_bal = float((dy[val_T] == 1.0).mean())
    if n_pairs_adm != PAIRS_ADM:
        raise ValueError(f"anchors changed: adm pairs {n_pairs_adm} != {PAIRS_ADM}")
    if n_val_T != VAL_T_ADM:
        raise ValueError(f"anchors changed: val T {n_val_T} != {VAL_T_ADM}")
    if abs(dy_bal - DY_BALANCE_VAL_T) > 1e-4:
        raise ValueError(f"anchors changed: val T dy-balance {dy_bal}"
                         f" != {DY_BALANCE_VAL_T}")

    # ---- merge signal features onto the pair frame (PIT <= D-1) ----
    need_all = list(signal) + list(report_extra)
    loaded = _load_signal_features(store_path, need_all)
    pair["_day"] = day
    feat = pair[["contract_id", "_day"]].merge(
        loaded, on=["contract_id", "_day"], how="left", validate="one_to_one",
        suffixes=("", "_src"))
    for c in need_all:
        if c + "_src" in feat.columns:
            feat[c] = feat[c + "_src"]
    feat = feat[["contract_id", "_day"] + need_all]
    # direction: P1-b feeds -(o_rr_25d) so LOW rr -> composite>=0.5 -> LONG
    neg_col = signal[0] if negate else None
    if neg_col is not None:
        v = pd.to_numeric(feat[neg_col], errors="coerce").to_numpy(dtype=float)
        feat[neg_col] = pd.Series(np.where(np.isfinite(v), -v, np.nan), index=feat.index)
    fin = np.isfinite(pd.to_numeric(feat[signal[0]], errors="coerce").to_numpy())
    coverage = {
        "val_T": int(len(np.flatnonzero(val_T))),
        "finite_features": int((val_T & fin).sum()),
        "coverage_rate": float((val_T & fin).sum() / int(val_T.sum())),
    }

    # ---- eligible val T rows for the measurement ----
    idx_vt = np.flatnonzero(val_T)
    v_day = [pair["_day"].iloc[i] for i in idx_vt]
    v_dy = dy[idx_vt]
    v_feat = pd.DataFrame()
    for c in signal_cols:
        if c == "__const":
            v_feat[str(c)] = np.ones(len(idx_vt), dtype=float)
        else:
            v_feat[str(c)] = pd.to_numeric(feat.iloc[idx_vt][c], errors="coerce") \
                .to_numpy(dtype=float)
    v_feat = v_feat[list(signal_cols)]
    v_extra = {c: pd.to_numeric(feat.iloc[idx_vt][c], errors="coerce")
               .to_numpy(dtype=float) for c in report_extra}

    cfgmod = CrossRankConfig.from_yaml(str(args.config))
    main_gate = cross_sectional_gate(
        day=v_day, features=v_feat, dy=v_dy,
        signal_cols=signal_cols,
        n_boot=cfgmod.n_boot, boot_seed=cfgmod.boot_seed,
        wfcv_folds=cfgmod.wfcv_folds, wfcv_n_pass_min=cfgmod.wfcv_n_pass_min)
    gate = dict(cfgmod.model_dump())
    gate.update(main_gate)

    # ---- report-only ablations (never gating) ----
    tercile = tercile_split(day=v_day, features=v_feat, dy=v_dy,
                            signal_cols=signal_cols)
    by_year = by_year_u(day=v_day, features=v_feat, dy=v_dy,
                        signal_cols=signal_cols)
    report_only = {"tercile_split": tercile, "by_year": by_year}
    # single-feature variants (report-only): rank by the real column only
    # (e.g. P1-a carry_only / momentum_only; P1-b primary only is trivially
    # equal to the main gate, so we skip it).  The second ("__const") column is
    # constant (rank 0.5), so the composite reduces to the single feature's own
    # cross-sectional rank, median split.
    single_feat = {}
    for name, col in ((f"{signal[0]}_only", signal[0]),):
        if col == "__const":
            continue
        g1 = cross_sectional_gate(
            day=v_day,
            features=pd.DataFrame({
                str(col): pd.to_numeric(v_feat[str(col)], errors="coerce")
                .to_numpy(dtype=float),
                "__const": np.ones(len(v_feat)),
            }),
            dy=v_dy, signal_cols=(str(col), "__const"),
            n_boot=cfgmod.n_boot, boot_seed=cfgmod.boot_seed,
            wfcv_folds=cfgmod.wfcv_folds, wfcv_n_pass_min=cfgmod.wfcv_n_pass_min)
        single_feat[name] = {
            "n_pop": g1["n_pop"], "u_prime": g1["u_prime"],
            "u0_geo": g1["u0_geo"], "excess": g1["excess"],
            "ci_lb": g1["ci_lb"], "ci_ub": g1["ci_ub"],
            "contains_zero": g1["contains_zero"], "verdict_report_only": g1["verdict"],
        }
    report_only["single_feature"] = single_feat

    # ---- P1-b report-only options-surface references (never gating): the
    # non-directional curvature o_smile_25d and the rr+smile combo (direction
    # only from rr).  Registered in pre-reg T-20261207-04 as reference. ----
    if report_extra and negate and prefix == "p1b":
        smile_col = report_extra[0]
        smile_raw = v_extra[smile_col]
        report_only["smile_corr"] = smile_rank_corr(
            day=v_day, smile=smile_raw, dy=v_dy, n_perm=999, seed=20261207)
        # combo: composite = mean(rank(neg rr), rank(smile)); direction from rr.
        combo_feat = pd.DataFrame({
            str(signal[0]): pd.to_numeric(v_feat[str(signal[0])],
                                          errors="coerce").to_numpy(dtype=float),
            str(smile_col): smile_raw,
        })
        g_combo = cross_sectional_gate(
            day=v_day, features=combo_feat, dy=v_dy,
            signal_cols=(str(signal[0]), str(smile_col)),
            n_boot=cfgmod.n_boot, boot_seed=cfgmod.boot_seed,
            wfcv_folds=cfgmod.wfcv_folds, wfcv_n_pass_min=cfgmod.wfcv_n_pass_min)
        report_only["combo_rr_smile"] = {
            "signal": f"mean(rank(neg {signal[0]}), rank({smile_col}))",
            "direction": "from rr only (smile non-directional)",
            "n_pop": g_combo["n_pop"], "n_days": g_combo["n_days"],
            "u_prime": g_combo["u_prime"], "u0_geo": g_combo["u0_geo"],
            "excess": g_combo["excess"], "ci_lb": g_combo["ci_lb"],
            "ci_ub": g_combo["ci_ub"], "contains_zero": g_combo["contains_zero"],
            "wfcv": g_combo["wfcv"], "verdict_report_only": g_combo["verdict"],
        }

    verdict = gate["verdict"]
    payload = {
        "run_id": run_id,
        "trial": trial,
        "plan": TRIALS_PLAN,
        "git_sha": repo_git_sha(),
        "val_end": str(val_end.date()),
        "config_file": str(Path(args.config).resolve().relative_to(ROOT)),
        "cfg": cfg,
        "anchors": {"n_pairs_adm": n_pairs_adm, "n_val_T": n_val_T,
                    "dy_balance_val_T": dy_bal},
        "signal": {"features": list(signal), "split": "median (primary)",
                   "tercile": "report-only", "negate": negate},
        "coverage": coverage,
        "gate": gate,
        "report_only": report_only,
        "verdict": verdict,
        "verdict_reason": {
            "PASS": "excess day-CI LB > 0 AND WFCV >= 4/5 AND law >= 7.5",
            "PARTIAL": "excess day-CI LB > 0 but (WFCV < 4/5 OR law < 7.5)",
            "FAIL": "excess day-CI contains 0 (no info) -> P0-a (T-01)",
        }[verdict],
    }

    # -- persist decisions parquet (A1 reproducibility) --
    env = ROOT / "data" / "processed" / "cross_rank" / "v1" / run_id
    env.mkdir(parents=True, exist_ok=True)
    comp, n_pd, elig = within_day_composite(v_feat, v_day, signal_cols)
    dec_cols = {"contract_id": [str(pair["contract_id"].iloc[i]) for i in idx_vt],
                "day": [pd.Timestamp(d).normalize() for d in v_day],
                "d_y": v_dy,
                "composite": comp,
                "n_pairs_day": n_pd,
                "eligible": elig}
    for c in signal:
        dec_cols[str(c)] = v_feat[str(c)].to_numpy()
    dec_df = pd.DataFrame(dec_cols)
    dec_path = env / "decisions.parquet"
    dec_df.to_parquet(dec_path, index=False)
    dec_sha = _sha256_file(dec_path)
    payload["decisions_parquet"] = str(dec_path.relative_to(ROOT))
    payload["decisions_sha256"] = dec_sha
    payload["payload_sha256"] = _sha256_bytes(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8"))

    prev_sha, prev_dec = None, None
    run_json_path = env / "run.json"
    if args.repro and run_json_path.exists():
        prev = json.loads(run_json_path.read_text(encoding="utf-8"))
        prev_sha = prev.get("payload_sha256")
        prev_dec = prev.get("decisions_sha256")
    run_json = {"run_id": run_id, "payload_sha256": payload["payload_sha256"],
                "decisions_sha256": dec_sha, "verdict": verdict}
    run_json_path.write_text(
        json.dumps(run_json, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n", encoding="utf-8")

    if args.repro:
        same = (prev_sha == payload["payload_sha256"]) and prev_sha is not None
        same_dec = (prev_dec == dec_sha) and prev_dec is not None
        payload["repro"] = {"payload_sha256_match": same,
                            "decisions_sha256_match": same_dec}
        print(f"repro: payload_sha256_match={same} "
              f"decisions_sha256_match={same_dec}")

    report_path = out_dir / f"{prefix}-{run_id}.json"
    report_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n", encoding="utf-8")
    _write_md(out_dir / f"{prefix}-{run_id}.md", payload, report_path=report_path)

    print(json.dumps({"run_id": run_id, "verdict": verdict,
                      "u_prime": gate["u_prime"], "n_pop": gate["n_pop"],
                      "excess": gate["excess"],
                      "payload_sha256": payload["payload_sha256"]}))
    return 0


def _write_md(path: Path, p: dict, *, report_path: Path) -> None:
    g = p["gate"]
    tag = "P1-a" if "o_rr_25d" not in p["signal"]["features"] else "P1-b"
    lines = [
        f"# {tag} cross-sectional directional U' — {p['run_id']}",
        "",
        f"- trial: **{p['trial']}** · plan: {p['plan']} · git `{p['git_sha'][:8]}`",
        f"- val_end (PIT assert): `{p['val_end']}` · config: `{p['config_file']}`",
        f"- anchors: adm pairs {p['anchors']['n_pairs_adm']}, val T "
        f"{p['anchors']['n_val_T']}, dy-balance {p['anchors']['dy_balance_val_T']:.4f}",
        f"- signal: {', '.join(p['signal']['features'])}"
        + (f" (feed **−(signal)**, direction fixed pre-reg: LOW rr → LONG / "
           f"HIGH rr → SHORT)" if p["signal"]["negate"] else "")
        + f" · primary split: {p['signal']['split']}",
        f"- coverage: {p['coverage']['finite_features']}/{p['coverage']['val_T']} "
        f"val T-pairs ({p['coverage']['coverage_rate']:.4f})",
        "",
        "## Gate (median split; primary = excess over geo-null)",
        "",
        "| metric | value | bit |",
        "|---|---:|---:|",
        f"| U' (absolute, reference) | {g['u_prime']:.4f} | — |",
        f"| U0(geo) (x=0: long {g['p_long_geo']:.5f}, short {g['p_short_geo']:.5f}) | "
        f"{g['u0_geo']:.4f} | — |",
        f"| excess (U' − U0geo) | {g['excess']:+.4f} (se {g['se']:.4f}, "
        f"z {g['z']:+.2f}) | PRIMARY: day-CI ["
        f"{g['ci_lb']:+.4f}, {g['ci_ub']:+.4f}] LB>0 ⇒ {g['primary_ok']} |",
        f"| n_pop / n_days | {g['n_pop']} / {g['n_days']} | — |",
        f"| WFCV | {g['wfcv']['n_pass']}/{g['wfcv']['folds_n']} folds "
        f"excess>0 {[f'{x:+.4f}' for x in g['wfcv']['fold_excess']]} | "
        f"≥ 4/5 ⇒ {g['wfcv']['gate_ok']} |",
        f"| economics | p_comp = T'_saw·U' = {g['p_comp']:.4f}; "
        f"law F·((1+b_net)·p−1) = {g['law']['lhs']:.3f} ≥ {g['law']['need']:.1f} "
        f"⇒ {g['econ_ok']} | PASS-гейт ⇒ {g['law']['ok']} |",
        f"| abstention | NaN feat {g['n_abstain_nan_feat']}, single-pair day "
        f"{g['n_abstain_single_pair_day']}, dy=0 {g['n_abstain_dy0']} | — |",
        "",
        f"**Verdict: {p['verdict']}** — {p['verdict_reason']}",
        "",
        "## Report-only: по-year (честный знаменатель eligible-пар)",
        "",
        "| year | n | U' |",
        "|---|---:|---:|",
    ]
    for r in p["report_only"]["by_year"]:
        lines.append(f"| {r['year']} | {r['n']} | {r['u_prime']:.4f} |")
    t = p["report_only"]["tercile_split"]
    lines += [
        "",
        "## Report-only: терциль-сплит (top/bottom third, n/day≥4)",
        "",
        f"| n | U' | U0(geo) | excess | CI |",
        "|---|---:|---:|---:|---:|",
        f"| {t['n']} | {t['u_prime']:.4f} | {t['u0_geo']:.4f} | "
        f"{t['excess']:+.4f} | [{t['ci_lb']:+.4f}, {t['ci_ub']:+.4f}] |",
        "",
        "## Report-only: одиночные фичи (rank композит = одна фича)",
        "",
        "| variant | n | U' | U0(geo) | excess | CI |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, s in p["report_only"]["single_feature"].items():
        lines.append(
            f"| {name} | {s['n_pop']} | {s['u_prime']:.4f} | {s['u0_geo']:.4f} | "
            f"{s['excess']:+.4f} | [{s['ci_lb']:+.4f}, {s['ci_ub']:+.4f}] |")
    if "smile_corr" in p["report_only"]:
        sc = p["report_only"]["smile_corr"]
        sp = f"{sc['spearman']:.4f}" if sc["spearman"] is not None else "—"
        lines += [
            "",
            "## Report-only: o_smile_25d (кривизна, не направленная) — "
            "Spearman(внутридневной ранг, dy)",
            "",
            "| n | spearman | within-day perm p (999) |",
            "|---|---:|---:|",
            f"| {sc['n']} | {sp} | {sc['perm_p']:.4f} |",
        ]
    if "combo_rr_smile" in p["report_only"]:
        cb = p["report_only"]["combo_rr_smile"]
        lines += [
            "",
            "## Report-only: комбо (rr+smile; направление только из rr)",
            "",
            f"| n | U' | U0(geo) | excess | CI |",
            "|---|---:|---:|---:|---:|",
            f"| {cb['n_pop']} | {cb['u_prime']:.4f} | {cb['u0_geo']:.4f} | "
            f"{cb['excess']:+.4f} | [{cb['ci_lb']:+.4f}, {cb['ci_ub']:+.4f}] |",
        ]
    lines += [
        "",
        "## Артефакты",
        f"- decisions: `{p['decisions_parquet']}` sha `{p['decisions_sha256']}`",
        f"- payload: sha `{p['payload_sha256']}` · json: "
        f"`{report_path.relative_to(ROOT)}`",
        f"- воспроизведение: `.\\.venv\\Scripts\\python.exe "
        f"scripts\\train_cross_rank.py --config {p['config_file']} "
        f"--run-id {p['run_id']} --repro`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
