"""P0-b -- intraday entry-confirmation (PLAN-20261207, T-20261207-02).

Canonical CLI that measures ``U'_k = P(sign(ret_k) == winner)`` on the frozen
control T-pairs (1.0/1.65/H30, adm_30 both sides, exactly one side wins) where
the pair does NOT resolve inside the observation window (``rd = min(t1_L,t1_S)
> k``) -- the honest gate against the mechanical "prices moved toward the
winner" artifact.  Primary ``k=1``; ``k=2,3`` report-only ablations.

Inputs / outputs:

  data/processed/touch_grid/v1/RUN-20261205-touchgrid1/pool.parquet  (input)
  <candles_roots>/<secid>/1m.parquet                                  (input, later-wins v2)
  data/processed/intraday_confirm/v1/<run-id>/decisions.parquet       (+ run.json, sha256)
  reports/iconf-P0b-<run-id>.{json,md}

Determinism: run twice with the same config -> byte-identical json/md/payload.
Re-run with ``--repro`` compares the payload SHA256 to the first run.

test (``day > VAL_END=2025-09-26``) is never read or used (assert); the pool is
read, pairs built from train+val only (mirrors decomp_diag.pair_frame).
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

from nn_robot.data.intraday_confirm import (
    confirm_decisions,
    contract_calendar,
    geometric_null_summary,
    resolution_day,
    session_window_stats,
    u_prime_metrics,
)
from nn_robot.data.transport import repo_git_sha
from nn_robot.models.side_selector import SIDE_LONG

DEFAULT_CONFIG = ROOT / "configs" / "train_intraday_confirm.yaml"
DEFAULT_OUT = ROOT / "reports"
VAL_END = "2025-09-26"
K_SL, K_TP, H = 1.0, 1.65, 30          # control cell (ADR-0020)

# Sanity anchors (verified diagnostics of the orchestrator / pre-reg):
PAIRS_ADM = 10883
VAL_T_ADM = 1557
NAIVE_REF_VAL_T = 0.5092
DY_BALANCE_VAL_T = 0.5042
# W0.5 kill-test saw-channel T' (fixed, PIT); used only for the report-only
# composite T' * U' reference (not part of the T-02 gate).
T_SAW = 0.8421
B_NET = 1.569043
FILL8 = 17.62                      # honest greedy fill @8 slots (dd_envelope)
GOAL_LAW = 7.5                     # F * ((1+B_NET)*p - 1) >= 7.5 (plan_verify v2)
TRIALS_TRIAL = "T-20261207-02"
TRIALS_PLAN = "PLAN-20261207-goal-path"

PARTIAL_LO, PARTIAL_HI = 0.52, 0.55


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p: Path) -> str:
    return _sha256_bytes(p.read_bytes())


def pair_frame(pool: pd.DataFrame) -> pd.DataFrame:
    """Long x short pairs on (contract_id, day); test excluded (mirrors
    scripts/decomp_diag.pair_frame)."""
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
    travel = (tp_l <= H) | (tp_s <= H)
    either = yl | ys
    return {
        "adm": adm, "y_long": yl, "y_short": ys, "travel": travel,
        "either": either, "chop": travel & ~either, "none": ~travel,
        "both": yl & ys,
    }


def _load_candles_laterwins(secid: str, roots: list[str]) -> pd.DataFrame | None:
    """Canonical 1m bars: the LAST root holding <secid>/1m.parquet wins (the v2
    root is the QA-passed canonical source) -- mirrors scripts/features_v2
    ``_load_intraday``.  Returns None when the contract has no 1m file."""
    found: Path | None = None
    for r in roots:
        p = Path(r) / str(secid) / "1m.parquet"
        if p.is_file():
            found = p
    if found is None:
        return None
    return pd.read_parquet(found, columns=["begin", "open", "high", "low",
                                           "close", "volume"])


def _by_year(day, correct) -> list[dict[str, float | int]]:
    days = pd.to_datetime(pd.Series(day), errors="coerce").dt.normalize()
    yr = days.dt.year.to_numpy()
    corr = np.asarray(correct, dtype=bool)
    rows = []
    for y in sorted({int(x) for x in yr}):
        m = yr == y
        if not bool(m.any()):
            continue
        rows.append({"year": int(y), "n": int(m.sum()),
                     "u_prime": float(corr[m].mean())})
    return rows


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--repro", action="store_true",
                    help="re-run and compare the payload SHA256 to run.json")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_yaml = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cfg = dict(cfg_yaml["intraday_confirm"])
    routes = {k: cfg[k] for k in ("pool", "candles_roots", "reports_root",
                                  "out_root")}

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or ("ICONF-" + pd.Timestamp.utcnow().strftime("%Y%m%d-%H%M%S"))

    val_end = pd.Timestamp(cfg["val_end"])
    k_primary = int(cfg["k_primary"])
    k_ablations = [int(k) for k in cfg.get("k_ablations", [2, 3])]
    ks = [k_primary] + [k for k in k_ablations if k != k_primary]

    # ---- load pool / pairs / control masks (test never used) ----
    # The pool FILE legitimately contains test rows; pair_frame() drops them
    # before any measurement, and the population is further restricted to
    # ``val & day <= val_end``.  Future-session 1m bars (public prices) of a val
    # row are its entry-confirmation features -- mirroring how t1_control /
    # race_times span future bars; test OUTCOMES are never read.
    pool = pd.read_parquet(ROOT / Path(routes["pool"]))
    pair = pair_frame(pool)
    if (pd.to_datetime(pair["day"]) > val_end).any():
        raise ValueError("pair frame contains rows with day > VAL_END (test touched)")
    m = cell_mask(pair)
    dy = np.where(m["y_long"], 1.0,
                  np.where(m["y_short"], -1.0, 0.0)).astype(float)
    T = (dy != 0.0) & m["adm"]
    seg = pair["segment_L"].astype(str).to_numpy()
    day = pair["_day"].to_numpy(dtype="datetime64[ns]")
    val = (seg == "val") & (day <= np.datetime64(str(val_end.date())))
    train = seg == "train"
    val_T = val & T

    # ---- anchors (fail-fast) ----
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

    # ---- calendar + 1m session maps for the val T contracts ----
    cal = contract_calendar(pool)
    cid = pair["contract_id"].astype(str).to_numpy()
    cids = np.unique(cid[val_T])
    sess, sfirst, slast, missing = {}, {}, {}, []
    for c in cids:
        bars = _load_candles_laterwins(str(c),
                                       [str(r) for r in routes["candles_roots"]])
        if bars is None:
            missing.append(str(c))
            continue
        sd_, f, l, _nb = session_window_stats(bars["begin"], bars["open"],
                                              bars["close"])
        sess[str(c)] = sd_; sfirst[str(c)] = f; slast[str(c)] = l
    if missing:
        raise ValueError(f"{len(missing)} val T contracts lack 1m candles: "
                         f"{sorted(missing)[:10]} ...")

    rd_all = resolution_day(pair[f"t1_control_L"].to_numpy(dtype=float),
                            pair[f"t1_control_S"].to_numpy(dtype=float))

    # ---- decisions per k (val T rows only) ----
    idx_vt = np.flatnonzero(val_T)
    v_c = [cid[i] for i in idx_vt]
    v_day = [day[i] for i in idx_vt]
    v_dy = dy[idx_vt]
    v_rd = rd_all[idx_vt]

    # atr_pct (ATR units normaliser) aligned per val row -- from the POOL
    # (pair frame carries atr_pct_L/_S; pool holds BOTH sides per
    # (contract_id, day), atr is per day -> dedup)
    pool_atr = pool[["contract_id", "day", "atr_pct"]].copy()
    pool_atr["day"] = pd.to_datetime(pool_atr["day"]).dt.normalize()
    atr_tbl = (pool_atr.dropna(subset=["atr_pct"])
               .drop_duplicates(subset=["contract_id", "day"]))
    atr_map = {(r.contract_id, pd.Timestamp(r.day).normalize()): float(r.atr_pct)
               for r in atr_tbl.itertuples(index=False)}
    v_atr = np.array([atr_map.get(
        (str(c), pd.Timestamp(d).normalize()), np.nan)
        for c, d in zip(v_c, v_day)], dtype=float)

    dec_store: dict[int, np.ndarray] = {}
    ret_store: dict[int, np.ndarray] = {}
    cov_store: dict[int, np.ndarray] = {}
    blocks: dict[str, dict] = {}
    for k in ks:
        dec, ret, cov = confirm_decisions(sess, sfirst, slast, cal, v_c, v_day,
                                          k=k)
        dec_store[k], ret_store[k], cov_store[k] = dec, ret, cov
        nz = dec != 0
        # unfiltered information reference (mechanical U'): winner may resolve
        # inside the window -- reported only as information, never the gate.
        nzref = nz & (v_dy != 0.0)
        u_ref = None
        if bool(nzref.any()):
            u_ref = float((dec[nzref] == v_dy[nzref]).mean())
        blocks[f"k{k}"] = {
            "k": k, "val_T": int(len(idx_vt)),
            "n_covered": int(cov.sum()),
            "coverage_rate": float(cov.mean()) if len(cov) else float("nan"),
            "n_abstain_no_bars": int((~cov).sum()),
            "n_abstain_ret0": int((cov & ~nz).sum()),
            "unfiltered_u_prime": u_ref,
            "unfiltered_n": int(nzref.sum()),
            "by_year": [],
        }

    # ---- honest gate for every k (rd > k) ----
    for k in ks:
        dec, ret, cov = dec_store[k], ret_store[k], cov_store[k]
        g = u_prime_metrics(
            day=v_day, dec=dec, dy=v_dy, rd=v_rd, k=k,
            train_dy=dy[train & T],
            u_target=float(cfg["u_target"]),
            ci_floor=float(cfg["ci_lb_floor"]),
            dl_target=float(cfg["dl_target"]),
            null_max=float(cfg["null_p_max"]))
        blocks[f"k{k}"]["gate"] = g
        honest = (dec != 0) & (v_rd > k) & np.isfinite(v_atr)
        blocks[f"k{k}"]["n_honest_pop"] = int(honest.sum())
        # correct by-year on the SAME honest population (correct denominator)
        corr = (dec == SIDE_LONG) == (v_dy == 1.0)
        blocks[f"k{k}"]["by_year"] = _by_year(
            [v_day[i] for i in np.flatnonzero(honest)],
            corr[honest])
        # barrier-geometry null: observed U' vs memberwise P(win|geometry).
        # NOTE (post-hoc methodological correction, T-20261207-02): the
        # pre-registered coin/within-day null ignores that conditioning on
        # ``rd > k`` makes the near/far barrier odds mechanically asymmetric.
        # The analytic gambler's-ruin baseline (frozen barriers only, per-row
        # x1 = ret_k/atr) is the correct reference; if observed == it within
        # noise, the nominal PASS is a geometric artifact -> honest FAIL.
        # The geo null is evaluated on the SAME honest population as the gate
        # (dec != 0 & rd > k & finite atr).  Unfiltered rows (winner may have
        # resolved inside the window) would add a mechanical positive excess.
        x1 = np.full(len(v_dy), np.nan, dtype=float)
        fint = np.isfinite(v_atr)
        x1[fint] = np.where(cov[fint], ret[fint] / v_atr[fint], np.nan)
        blocks[f"k{k}"]["geo"] = geometric_null_summary(
            day=[v_day[i] for i in np.flatnonzero(honest)],
            decision=dec[honest],
            x_atr=x1[honest],
            correct=corr[honest])

    # ---- verdict (primary k only) ----
    g = blocks[f"k{k_primary}"]["gate"]
    geo = blocks[f"k{k_primary}"]["geo"]
    u = g["u_prime"]
    nominal_pass = bool(g["pass"])
    # Corrected gate: the pre-registered coin/within-day null is invalid for
    # the rd>k-conditioned population (mechanical barrier asymmetry).  The
    # barrier-geometry null is the honest reference.  A nominal PASS that is
    # within noise of the geometric null is a geometric artifact -> FAIL.
    # (post-hoc methodological correction, documented in TRIALS/EXP/VER;
    # reclassification is CONSERVATIVE -- toward stopping, RULES 0.2.)
    reclassified = False
    if nominal_pass and geo["contains_zero"]:
        verdict = "FAIL"
        reclassified = True
    elif nominal_pass:
        verdict = "PASS"  # genuine excess beyond geometry -> needs confirmation
    elif (u is not None and PARTIAL_LO <= u < PARTIAL_HI
          and g["ci_lb"] > float(cfg["ci_lb_floor"])):
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"

    composite_p = (float(u) * T_SAW) if u is not None else None
    law = None
    if composite_p is not None:
        lhs = float(FILL8 * ((1.0 + B_NET) * composite_p - 1.0))
        law = {"t_prime": T_SAW, "u_prime": float(u),
               "composite_p": composite_p, "f_fill": FILL8,
               "lhs": lhs, "need": GOAL_LAW, "ok": bool(lhs >= GOAL_LAW)}

    payload = {
        "run_id": run_id,
        "trial": TRIALS_TRIAL,
        "plan": TRIALS_PLAN,
        "git_sha": repo_git_sha(),
        "val_end": str(val_end.date()),
        "config_file": str(Path(args.config).resolve().relative_to(ROOT)),
        "cfg": cfg,
        "anchors": {"n_pairs_adm": n_pairs_adm, "n_val_T": n_val_T,
                    "dy_balance_val_T": dy_bal,
                    "naive_ref_val_T": NAIVE_REF_VAL_T,
                    "missing_1m_contracts": [str(c) for c in missing]},
        "blocks": blocks,
        "verdict": verdict,
        "nominal_gate_pass": nominal_pass,
        "reclassified": reclassified,
        "reclassified_reason": (
            "nominal gate PASS is within noise of the barrier-geometry null "
            "(gambler's ruin on frozen barriers 1.0/1.65 from measured x1); "
            "the rd>k-conditioned population has mechanically asymmetric "
            "near/far barrier odds, so a coin/within-day null is invalid; "
            "observed == geometric null -> no information edge -> honest FAIL"
            if reclassified else None),
        "composite_report_only": law,
    }

    # -- persist decisions parquet (A1 reproducibility) --
    env = ROOT / "data" / "processed" / "intraday_confirm" / "v1" / run_id
    env.mkdir(parents=True, exist_ok=True)
    dec_df = pd.DataFrame({
        "contract_id": [str(c) for c in v_c],
        "day": [pd.Timestamp(d).normalize() for d in v_day],
        "d_y": v_dy,
        "rd": v_rd,
    })
    for k in ks:
        dec_df[f"dec_k{k}"] = dec_store[k]
        dec_df[f"ret_k{k}"] = ret_store[k]
        dec_df[f"covered_k{k}"] = cov_store[k]
    dec_path = env / "decisions.parquet"
    dec_df.to_parquet(dec_path, index=False)
    dec_sha = _sha256_file(dec_path)
    payload["decisions_parquet"] = str(dec_path.relative_to(ROOT))
    payload["decisions_sha256"] = dec_sha
    payload["payload_sha256"] = _sha256_bytes(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8"))

    # Determinism: with --repro compare against the PREVIOUSLY persisted
    # run.json (read it BEFORE overwriting), not the payload just computed.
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

    report_path = out_dir / f"iconf-P0b-{run_id}.json"
    report_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n", encoding="utf-8")
    _write_md(out_dir / f"iconf-P0b-{run_id}.md", payload,
              report_path=report_path)

    print(json.dumps({"run_id": run_id, "verdict": verdict,
                      "u_prime": g["u_prime"], "n_honest": g["n_pop"],
                      "payload_sha256": payload["payload_sha256"]}))
    return 0


def _write_md(path: Path, p: dict, *, report_path: Path) -> None:
    kp = int(p["cfg"]["k_primary"])
    g = p["blocks"][f"k{kp}"]["gate"]
    lines = [
        f"# P0-b intraday entry-confirmation — {p['run_id']}",
        "",
        f"- trial: **{p['trial']}** · plan: {p['plan']} · git `{p['git_sha'][:8]}`",
        f"- val_end (PIT assert): `{p['val_end']}` · config: `{p['config_file']}`",
        f"- anchors: adm pairs {p['anchors']['n_pairs_adm']}, val T "
        f"{p['anchors']['n_val_T']}, dy-balance {p['anchors']['dy_balance_val_T']:.4f}",
        "",
        "## Coverage (val T-pairs)",
        "",
        "| k | val_T | covered | rate | abstain no-bars | abstain ret=0 | "
        "honest pop | unfiltered U' | unfiltered n |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b in p["blocks"].values():
        uf = "-" if b["unfiltered_u_prime"] is None else \
            f"{b['unfiltered_u_prime']:.4f}"
        lines.append(
            f"| {b['k']} | {b['val_T']} | {b['n_covered']} | "
            f"{b['coverage_rate']:.4f} | {b['n_abstain_no_bars']} | "
            f"{b['n_abstain_ret0']} | {b['n_honest_pop']} | {uf} | "
            f"{b['unfiltered_n']} |")
    lines += [
        "",
        "## Gate (primary k={}, honest population `T & adm_30 & val & dec!=0 & "
        "rd>k`)".format(kp),
        "",
        "| bit | value | target | ok |",
        "|---|---:|---:|---:|",
        f"| U' | {g['u_prime']:.4f} | ≥ {p['cfg']['u_target']:.2f} | "
        f"{g['u_ok']} |",
        f"| day-CI LB | {g['ci_lb']:.4f} | > {p['cfg']['ci_lb_floor']:.2f} | "
        f"{g['ci_ok']} |",
        f"| acc_naive (train-pinned, same rows) | {g['acc_naive']:.4f} "
        f"(side {g['pinned_side']:+d}) | — | — |",
        "| ΔL | {} | ≥ {:.2f} | {} |".format(
            "-" if g["dL"] is None else f"{g['dL']:.4f}",
            p["cfg"]["dl_target"], g["dl_ok"]),
        f"| within-day null p | {g['null_p']:.4f} | ≤ "
        f"{p['cfg']['null_p_max']:.2f} | {g['null_ok']} |",
        f"| WFCV | {g['wfcv']['n_pass']}/{g['wfcv']['folds_n']} "
        f"(fold U' {[f'{x:.3f}' for x in g['wfcv']['fold_u']]}) | "
        f"≥ {p['cfg']['wfcv_n_pass_min']}/5 | {g['wfcv']['gate_ok']} |",
        f"| n_pop | {g['n_pop']} | — | — |",
        "",
        "## Geometric-null audit (КОРРЕКТИРОВКА pre-registered gate, "
        "T-20261207-02)",
        "",
        "Пред-registered гейт сравнивал U' с «монеткой» (train-pinned / "
        "within-day null). Это НЕВЕРНО для популяции `rd > k`: условие «победитель "
        "ещё не определён в окне» делает шансы барьеров механически "
        "асимметричными. Правильный нуль — геометрия барьеров (gambler's ruin, "
        "frozen 1.0/1.65, от измеренного x1 = ret_k/atr, без свободных "
        "параметров): `P(win|geometry) = (sl+x)/(sl+tp)` для long, "
        "`1 − (sl+x)/(sl+tp)` для short.",
    ]
    geo = p["blocks"][f"k{kp}"]["geo"]
    if geo["obs"] is not None:
        lines += [
            "",
            "| metric | value |",
            "|---|---:|",
            f"| observed U' | {geo['obs']:.4f} |",
            f"| geometric-null U0(geo) | {geo['u0']:.4f} |",
            f"| excess (obs − U0geo) | {geo['excess']:+.4f} "
            f"(se {geo['se']:.4f}, z {geo['z']:+.2f}) |",
            f"| day-block 95% CI of residual | "
            f"[{geo['ci_lb']:+.4f}, {geo['ci_ub']:+.4f}] "
            f"(n={geo['n']}, days={geo['n_days']}) |",
            f"| contains zero | {geo['contains_zero']} |",
        ]
    lines += [
        "",
        f"**Verdict: {p['verdict']}**",
        f"- nominal gate pass: {p['nominal_gate_pass']}",
        f"- reclassified: {p['reclassified']}",
    ]
    if p.get("reclassified_reason"):
        lines += [
            f"- reason: {p['reclassified_reason']}",
            "",
            "**Итог: nominal PASS = геометрический артефакт (observed ≈ U0geo, "
            "CI ⊇ 0) → честный FAIL. Intraday-confirmation канал не несёт "
            "информации сверх геометрии барьеров.**",
        ]
    lines += [
        "",
        "## By-year (primary honest population, правильный знаменатель)",
        "",
        "| year | n | U' |",
        "|---|---:|---:|",
    ]
    for r in p["blocks"][f"k{kp}"]["by_year"]:
        lines.append(f"| {r['year']} | {r['n']} | {r['u_prime']:.4f} |")
    if p.get("composite_report_only"):
        c = p["composite_report_only"]
        lines += [
            "",
            "## Composite reference (report-only, не гейт)",
            f"- T' (saw, W0.5) = {c['t_prime']:.4f}; U' (этот шаг) = "
            f"{c['u_prime']:.4f} ⇒ p = T'·U' = {c['composite_p']:.4f}",
            f"- закон F·((1+b_net)·p−1) ≥ {c['need']:.1f} (F = honest fill "
            f"@8 слотов {FILL8}/мес): {c['lhs']:.3f} ⇒ "
            f"{'OK' if c['ok'] else 'НЕ достигнут'}",
        ]
    lines += [
        "",
        "## Артефакты",
        f"- decisions: `{p['decisions_parquet']}` sha `{p['decisions_sha256']}`",
        f"- payload: sha `{p['payload_sha256']}` · json: "
        f"`{report_path.relative_to(ROOT)}`",
        f"- воспроизведение: `.\\.venv\\Scripts\\python.exe "
        f"scripts\\train_intraday_confirm.py --config "
        f"configs/train_intraday_confirm.yaml --run-id {p['run_id']} --repro`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
