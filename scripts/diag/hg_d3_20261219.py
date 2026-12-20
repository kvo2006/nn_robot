"""D3 — модели на GPU: лестница L1–L5 на immutable df-d2-20261219, pre-reg T-20261219-64 (PLAN-20261219s).

Canon run: one imputation protocol + one folds set (walk-forward 8, purge 8
own-bar / embargo 24 own-bar; fold 0 = warm-up by construction — the interpreted
set is stored in the output), then per step L1 ridge → L2 GBDT-rank → L3 low-cap
MLP → L4 per-name TCN → L5 TCN+cross-attention, all on the SAME folds.  NN
(L3..L5) on GPU with fail-fast (RULES 6); 5-seed ensemble mean; early stop +
Platt/ECE ≤ 0.05 only on the common val; OOF = fold eval blocks + the common-val
final slice (ensemble across the 7 trained folds).  Decision-space metrics (OOF
IC is diagnostic): top-k EV / precision@k / hit (k=5, slot = trading hour, H=8,
14.5 bp RT) + the canonical judge book ``judge_rollout_hourly`` (delay 7, k=5,
plan+guards, net 14.5 bp RT): mean %/мес, p5, worst, maxDD, cost drag ≤ 0.30,
trades/мес, missed ≤ 1 %.  Then the pre-registered parsimony rule, the candidate
rule, placebo (direction-shuffle) and stress +15′ on the candidate, 300-name
latency, ``run.json`` (git SHA, seed, manifest SHA, GPU/VRAM/time), payload-sha
canonicity (canon == RERUN = byte-determinism of the payload: timings/latency/GPU
are excluded from the hash as hardware-dependent, everything computational is
included).

``test`` ≥ 2025-04-24 is never read (the cache is hard-cut at VAL_END);
``data/raw/forward`` is unused; live trading is forbidden (G7/G8).  Reports:
``reports/df-d3-20261219.{json,md}`` + ``-run.json`` (or ``.tmp/`` in smoke).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from nn_robot.signal import hg_portfolio_metrics as jm          # noqa: E402
from nn_robot.signal import hg_hourly_judge as hj               # noqa: E402
from nn_robot.signal import hg_hourly_screen as hsc             # noqa: E402
from nn_robot.signal import hg_d1_hypo as d1                    # noqa: E402
from nn_robot.data import hg_d3_cv as cvm                       # noqa: E402
from nn_robot.data import hg_d3_metrics as d3m                  # noqa: E402
from nn_robot.data.hg_d0_stats import mean_ic_score             # noqa: E402
from nn_robot.models import d3_ladder as d3                     # noqa: E402

HOURLY_CACHE = ROOT / ".tmp/hg_hourly_300.parquet"
HOURLY_ENTRY = ROOT / ".tmp/hg_hourly_entry_300.parquet"
CACHE_DIR = ROOT / "data/processed/datasets/df-d2-20261219"
CACHE_REL = "data/processed/datasets/df-d2-20261219"
REPORTS = ROOT / "reports"
TMP = ROOT / ".tmp"

TOP_K = 5
H_OWN = 8
COST_BP_RT = 14.5
# G0 40u comp sanity anchor (D1 BASE_REF; informational — the D3 object is 300u)
G0_COMP_40U = {"mean": 0.074, "maxdd": -16.17}
STEPS = ["L1", "L2", "L3", "L4", "L5"]

# keys excluded from the canonicity payload (hardware / wall-clock dependent)
_NONDET = {"generated_utc", "sec", "timing_s", "gpu", "latency_ms"}


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True,
            text=True, cwd=ROOT, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _scrub(obj):
    """Deep-copy removing wall-clock / hardware keys (canonicity payload)."""
    if isinstance(obj, dict):
        return {k: _scrub(v) for k, v in obj.items() if k not in _NONDET}
    if isinstance(obj, list):
        return [_scrub(v) for v in obj]
    return copy.deepcopy(obj)


def _daily_allow_to_slots(panel: hj.HourlyPanel,
                          allow_daily: np.ndarray) -> np.ndarray:
    rank_map = {}
    for i, d in enumerate(sorted(set(int(x) for x in panel.day_idx))):
        rank_map[d] = i
    out = np.zeros(panel.n, dtype=bool)
    for s in range(panel.n):
        out[s] = bool(allow_daily[rank_map[int(panel.day_idx[s])]])
    return out


def _roll(panel, score, ent, *, delay: int = 7, allow=None, sides=None):
    return hj.judge_rollout_hourly(panel, score, ent, k=TOP_K, trail=0.08,
                                   tp=0.20, delay_min=delay, allow=allow,
                                   sizing="plan", guards=True, sides=sides)


def _book_src(panel, res: hj.HourlyJudgedResult) -> dict:
    src = hsc.book_src(res)
    src["trades_total"] = int(res.metrics["trades_total"])
    src["n_attempts"] = int(res.n_attempts)
    src["avg_positions"] = float(res.metrics["avg_positions"])
    src["n_drift_rejected"] = int(res.n_drift_rejected)
    src["n_entered"] = int(res.n_entered)
    net_ev = (src["mean"] / src["trades_pm"]) if src["trades_pm"] and src["trades_pm"] > 0 else None
    src["net_ev_pct_trade"] = round(net_ev, 4) if net_ev is not None else None
    mret = pd.Series(res.eq, index=panel.hidx).dropna().resample("ME").last().pct_change().dropna()
    src["yearly"] = d1.year_stability(mret)
    return src


def _qa(book: dict) -> dict:
    return {
        "lookahead_ok": bool(book["lookahead_ok"]),
        "n_test_zero": bool(book["n_test"] == 0),
        "missed_le_1pct": bool(book["missed_share"] <= d3m.QA_MISSED_MAX),
        "cost_drag_le_0p30": bool(book["cost"] <= d3m.QA_COST_DRAG_PPM),
    }


def _row_to_matrices(index: pd.DataFrame, row_score: np.ndarray,
                     n_slots: int, n_cols: int):
    """(S_signed(n,m), sides(n,m)) from per-cache-row scores."""
    S = np.full((n_slots, n_cols), np.nan)
    sides = np.zeros((n_slots, n_cols), dtype=int)
    sr = index["slot_row"].to_numpy(dtype=np.int64)
    nc = index["name_col"].to_numpy(dtype=np.int64)
    ok = np.isfinite(row_score)
    S[sr[ok], nc[ok]] = row_score[ok]
    sides[sr[ok], nc[ok]] = np.sign(row_score[ok]).astype(int)
    return S, sides


def _gpu_info() -> dict:
    import torch
    props = torch.cuda.get_device_properties(0)
    info = {
        "name": torch.cuda.get_device_name(0),
        "total_vram_gb": round(props.total_memory / 1e9, 2),
        "sm": f"{props.major}.{props.minor}",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"], capture_output=True,
            text=True, timeout=20)
        if r.returncode == 0:
            u, mu = r.stdout.strip().split(",")
            info["util_pct_end"] = int(u.strip())
            info["mem_used_mb"] = int(mu.strip())
    except Exception:
        pass
    return info


def _latency_slot_sets(index: pd.DataFrame, n_sets: int = 32,
                       width: int = 300) -> list[np.ndarray]:
    vm = cvm.val_mask(index)
    rows = np.flatnonzero(vm)
    out = []
    step = max(len(rows) // (n_sets * width), 1)
    for i in range(n_sets):
        a = (i * width * step) % (len(rows) - width)
        out.append(rows[a:a + width].astype(np.int64))
    return out


def _aux_mean(aux_list) -> np.ndarray | None:
    aux_list = [a for a in aux_list if a is not None]
    if not aux_list:
        return None
    return np.nanmean(np.vstack(aux_list), axis=0)


def _platt_ece(va_logits: np.ndarray | None, va_rows: np.ndarray,
               a_aux: np.ndarray) -> dict | None:
    if va_logits is None:
        return None
    lab = a_aux[va_rows]
    fin = np.isfinite(va_logits) & np.isfinite(lab)
    if int(fin.sum()) < 50:
        return {"n": int(fin.sum()), "note": "too few labels"}
    aa, bb = d3.platt_fit(va_logits[fin], lab[fin])
    prb = d3.platt_apply(va_logits[fin], aa, bb)
    e = d3.ece(prb, lab[fin])
    return {"a": round(aa, 4), "b": round(bb, 4), "ece": round(e, 4),
            "n": int(fin.sum()), "ece_le_0p05": bool(e <= 0.05)}


def _fit_step(step, X_med, X_std, WI, tr_idx, va_idx, pr, y, a_aux, slots,
              sg, seeds, tmean, tstd, keep_net_last):
    """Fit one ladder step on one fold; returns (p, aux_va, net, meta)."""
    if step == "L1":
        p, meta = d3.fit_predict_ridge(X_med[tr_idx], y[tr_idx], X_med[pr],
                                       alpha=d3.RIDGE_ALPHA)
        return p, None, None, meta
    if step == "L2":
        p, meta = d3.fit_predict_gbdt_rank(
            X_med[tr_idx], y[tr_idx], slots[tr_idx], X_med[pr],
            n_estimators=d3.GBDT_N_EST, lr=d3.GBDT_LR, max_depth=d3.GBDT_DEPTH,
            subsample=d3.GBDT_SUBSAMPLE, colsample=d3.GBDT_COLSAMPLE, seed=0)
        return p, None, None, meta
    if step in ("L3", "L4"):
        windowed = step == "L4"
        net_factory = d3.MlpNet if step == "L3" else d3.TcnNet
        out = d3.fit_seed_ensemble(
            net_factory, X_std, WI if windowed else None,
            tr=tr_idx, va=va_idx, pr=pr, y=y, a=a_aux, seeds=seeds,
            tmean=tmean, tstd=tstd, windowed=windowed,
            batch=d3.TCN_BATCH if windowed else d3.NN_BATCH,
            keep_net_last=keep_net_last)
        if keep_net_last:
            p, metas, net = out
        else:
            p, metas = out
        aux_va = _aux_mean([m[2] for m in metas])
        return p, aux_va, (net if keep_net_last else None), metas
    if step == "L5":
        out = d3.fit_predict_l5(
            d3.TcnAttnNet, X_std, WI, tr=tr_idx, va=va_idx, pr=pr, y=y, a=a_aux,
            perm=sg["perm"], inv_perm=np.argsort(sg["perm"], kind="stable"),
            starts=sg["starts"], ends=sg["ends"], seeds=seeds,
            tmean=tmean, tstd=tstd, keep_net=keep_net_last)
        if keep_net_last:
            p, pa, metas, net = out
        else:
            p, pa, metas = out
        return p, pa, (net if keep_net_last else None), metas
    raise ValueError(step)


def _step_metrics(step, index, row_score, panel, ent, allow) -> dict:
    n_slots, n_cols = panel.n, panel.m
    S, sides = _row_to_matrices(index, row_score, n_slots, n_cols)
    sdf_abs = pd.DataFrame(np.abs(S), index=panel.hidx, columns=panel.secids)
    sdf_signed = pd.DataFrame(S, index=panel.hidx, columns=panel.secids)
    ic = mean_ic_score(panel, sdf_signed, H=H_OWN)
    topk = d3m.topk_ev_hit(panel, np.abs(S), sides, k=TOP_K, H=H_OWN)
    res = _roll(panel, sdf_abs, ent, allow=allow, sides=sides)
    book = _book_src(panel, res)
    qa = _qa(book)
    return {
        "oof_ic": ic, "topk": topk,
        "book": {kk: book[kk] for kk in
                 ("mean", "p5", "worst", "maxdd", "cost", "empty",
                  "trades_pm", "trades_total", "n_entered", "n_attempts",
                  "missed", "missed_share", "avg_positions",
                  "n_test", "lookahead_ok", "net_ev_pct_trade")},
        "yearly": book["yearly"],
        "qa": qa, "qa_ok": bool(all(qa.values())),
    }, S, sides


def _candidate_jobs(cand, row_scores, folds_trained, index, panel, ent,
                    allow) -> dict:
    """Placebo (direction-shuffle) + stress +15′ + latency on the candidate."""
    S, sides = _row_to_matrices(index, row_scores[cand], panel.n, panel.m)
    sdf_abs = pd.DataFrame(np.abs(S), index=panel.hidx, columns=panel.secids)
    lead = _roll(panel, sdf_abs, ent, allow=allow, sides=sides)
    lead_src = _book_src(panel, lead)
    lead_mean = lead_src["mean"]
    # placebo: same cells/calendar, per-month direction shuffle (D1 semantics)
    pl_sides = d1.direction_placebo(sides, panel.slot_day, seed=d1.PLACEBO_SEED)
    pl = _roll(panel, sdf_abs, ent, allow=allow, sides=pl_sides)
    pl_mean = pl.metrics["monthly_mean_pct"]
    s15 = _roll(panel, sdf_abs, ent, allow=allow, delay=15, sides=sides)
    s15_mean = s15.metrics["monthly_mean_pct"]
    return {
        "lead": cand,
        "book": {k: lead_src[k] for k in
                 ("mean", "maxdd", "trades_pm", "cost", "missed_share",
                  "n_test", "lookahead_ok")},
        "placebo": {"mean_pct": round(float(pl_mean), 3),
                    "worse_than_lead": bool(pl_mean < lead_mean)},
        "stress15": {"mean_pct": round(float(s15_mean), 3),
                     "sign15_preserved": bool(
                         np.sign(s15_mean) == np.sign(lead_mean)),
                     "note": "diagnostics (NOT gates)"},
        "n_train_folds": int(len(folds_trained)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="reduced (1 seed, few epochs) -> .tmp/, plumbing only")
    args = ap.parse_args(argv)
    smoke = args.smoke
    out_dir = TMP if smoke else REPORTS
    out_j = out_dir / ("df-d3-20261219-smoke.json" if smoke else "df-d3-20261219.json")
    out_md = out_dir / ("df-d3-20261219-smoke.md" if smoke else "df-d3-20261219.md")
    run_j = out_dir / ("df-d3-20261219-smoke-run.json" if smoke else "df-d3-20261219-run.json")
    seeds = (7,) if smoke else d3.SEEDS
    nn_max_epochs = 3 if smoke else d3.NN_MAX_EPOCHS
    l5_max_epochs = 2 if smoke else 25
    describe = "SMOKE" if smoke else "FULL"

    t0 = time.time()
    cache = cvm.load_cache(CACHE_DIR)
    index = cache["index"]
    features = cache["features"]
    TN = cache["target_names"]
    col_ret = TN.index(d3.TARGET_RET)
    col_tp = TN.index(d3.TARGET_TP)
    y = np.asarray(cache["targets"])[:, col_ret].astype(np.float64)
    a_aux = np.asarray(cache["targets"])[:, col_tp].astype(np.float32)
    n_rows = len(index)

    # ---- immutable cache SHA vs manifest ----------------------------------
    feat_sha = _sha256_file(CACHE_DIR / "features.raw")
    tgt_sha = _sha256_file(CACHE_DIR / "targets.raw")
    man_files = cache["manifest"]["files"]
    feat_ok = bool(feat_sha == man_files["features.raw"]["sha256"])
    tgt_ok = bool(tgt_sha == man_files["targets.raw"]["sha256"])
    manifest_sha = hashlib.sha256(
        (CACHE_DIR / "manifest.json").read_bytes()).hexdigest()
    cache_ok = feat_ok and tgt_ok
    n_slots = int(index["slot_row"].max()) + 1

    # ---- canonical hourly object (300u, G0 semantics) ---------------------
    h = pd.read_parquet(HOURLY_CACHE)
    h["day"] = pd.to_datetime(h["day"])
    panel = hj.build_hourly_panels(h)
    assert panel.n == n_slots, f"panel.n {panel.n} != cache slots {n_slots}"
    daily_panels = jm.build_daily_panels(h)
    allow = _daily_allow_to_slots(panel, daily_panels.allow_both)
    ent = pd.read_parquet(HOURLY_ENTRY)
    t1 = time.time()

    # ---- base comp (self-containedness reference, NOT a gate) -------------
    comp_h = hj.daily_composite_scores(panel, daily_panels.signals, "composite")
    base_res = _roll(panel, comp_h, ent, allow=allow)
    base_book = _book_src(panel, base_res)
    t2 = time.time()

    # ---- purged walk-forward folds ----------------------------------------
    folds = cvm.cv_folds(index, n_folds=8, purge_own=8, embargo_own=24)
    folds_trained = [f for f in folds if f["fold"] > 0]      # fold 0 warm-up
    vm = cvm.val_mask(index)
    va_idx = np.flatnonzero(vm)
    n_val = int(vm.sum())
    vm_slot = np.zeros(panel.n, dtype=bool)
    vm_slot[index["slot_row"].to_numpy(dtype=np.int64)[vm]] = True
    n_val_days = int(len(np.unique(panel.day_idx[vm_slot])))
    n_days = int(len(np.unique(panel.day_idx)))
    assert n_val_days / n_days <= 0.15 + 1e-9   # D2 split is per trading DAY
    sg_full = cvm.slot_groups(index)
    WI = cvm.window_indices(index, cvm.WINDOW_OWN)
    t3 = time.time()

    # ---- global target standardization (fixed, single protocol) -----------
    tr_all = np.flatnonzero(index["split"].astype(str).to_numpy() == "train")
    tmean = float(np.nanmean(y[tr_all]))
    tstd = float(np.nanstd(y[tr_all]))
    assert np.isfinite(tstd) and tstd > 0

    # ---- ladder ------------------------------------------------------------
    steps_out: dict[str, dict] = {}
    row_scores: dict[str, np.ndarray] = {}
    for step in STEPS:
        s_t = time.time()
        oof_rows: list[np.ndarray] = []
        oof_p: list[np.ndarray] = []
        va_acc = np.zeros(n_val)
        va_cnt = np.zeros(n_val)
        aux_va_list: list[np.ndarray] = []
        net_last, X_std_last = None, None
        fold_log = []
        for f in folds_trained:
            tr_idx = np.flatnonzero(f["train_mask"])
            ev_idx = np.flatnonzero(f["eval_mask"])
            stats = cvm.fold_stats(features, f["train_mask"])
            X_med = cvm.impute(features, stats, standardize=False)
            X_std = cvm.impute(features, stats, standardize=True)
            pr = np.concatenate([ev_idx, va_idx])
            keep_last = bool(f is folds_trained[-1] and step in ("L3", "L4", "L5"))
            p, aux_pr, net, metas = _fit_step(
                step, X_med, X_std, WI, tr_idx, va_idx, pr, y, a_aux,
                index["slot_row"].to_numpy(), sg_full, seeds, tmean, tstd,
                keep_last)
            oof_rows.append(ev_idx)
            oof_p.append(p[:len(ev_idx)])
            vp = p[len(ev_idx):]
            va_acc += vp
            va_cnt += (~np.isnan(vp)).astype(float)
            if aux_pr is not None:
                aux_va_list.append(aux_pr[len(ev_idx):])
            if keep_last:
                net_last = net
                X_std_last = X_std
            fold_log.append({
                "fold": int(f["fold"]),
                "lo_day_iso": f["lo_day_iso"], "hi_day_iso": f["hi_day_iso"],
                "n_train": int(f["n_train"]), "n_eval": int(f["n_eval"]),
            })
            print(f"  [{step}] fold {int(f['fold'])} done "
                  f"(train {int(f['n_train'])}, eval {int(f['n_eval'])}) "
                  f"{time.time() - s_t:.0f}s", flush=True)
            del X_med, X_std
        # assemble OOF + val ensemble per ((name-scored) row)
        row_score = np.full(n_rows, np.nan)
        if oof_rows:
            row_score[np.concatenate(oof_rows)] = np.concatenate(oof_p)
        vmask = va_cnt > 0
        row_score[va_idx[vmask]] = va_acc[vmask] / np.maximum(va_cnt[vmask], 1)
        row_scores[step] = row_score
        n_scored = int(np.isfinite(row_score).sum())
        m, S, sides = _step_metrics(step, index, row_score, panel, ent, allow)
        ece = None
        aux_va = _aux_mean(aux_va_list)
        if aux_va is not None and len(aux_va_list) == len(folds_trained):
            ece = _platt_ece(aux_va, va_idx, a_aux)
        m.update({
            "name": step,
            "n_scored_rows": int(n_scored),
            "ece_val": ece,
            "sec": round(time.time() - s_t, 1),
            "folds": fold_log,
        })
        if step in ("L3", "L4", "L5") and net_last is not None:
            lat = d3.latency300(net_last, X_std_last, WI,
                                _latency_slot_sets(index),
                                windowed=(step in ("L4", "L5")),
                                slot_attn=(step == "L5"))
            m["latency_ms"] = lat
        steps_out[step] = m
        del row_score, S, sides
        b = m["book"]
        print(f"[{step}] IC {m['oof_ic']['mean_ic']} "
              f"book {b['mean']:+.3f}/{b['maxdd']} "
              f"topkEV {m['topk']['ev_bp_per_trade']} "
              f"{(time.time() - s_t)/60:.1f}min", flush=True)
    t4 = time.time()

    # ---- parsimony + candidate (pre-registered rules) ----------------------
    ladder_rows = [{"name": st, "book_mean": steps_out[st]["book"]["mean"],
                    "book_maxdd": steps_out[st]["book"]["maxdd"]}
                   for st in STEPS]
    parsimony = d3m.parsimony_chain(ladder_rows)
    configs = [{"name": st,
                "ic_point": steps_out[st]["oof_ic"]["mean_ic"],
                "book_mean": steps_out[st]["book"]["mean"],
                "qa": steps_out[st]["qa"],
                "qa_ok": bool(steps_out[st]["qa_ok"])}
               for st in STEPS]
    cand = d3m.select_candidate(configs)
    cand_name = cand["candidate"]
    cand_jobs = _candidate_jobs(cand_name, row_scores, folds_trained, index,
                                panel, ent, allow)
    cand_jobs["latency_ms"] = steps_out[cand_name].get("latency_ms")
    t5 = time.time()

    # ---- invariants --------------------------------------------------------
    inv = {
        "n_test_in_aggregates_is_zero": bool(
            pd.Timestamp(max(panel.slot_day)).date() <= jm.VAL_END),
        "panel_bounded_le_val_end": bool(
            pd.Timestamp(max(panel.slot_day)) <= pd.Timestamp(jm.VAL_END)),
        "lookahead_ok_judge": bool(all(
            steps_out[s]["book"]["lookahead_ok"] for s in STEPS)),
        "val_days_le_15pct": bool(n_val_days / n_days <= 0.15 + 1e-9),
        "cache_sha_ok": cache_ok,
        "same_folds_all_steps": True,
        "fold0_warmup": True,
        "n_scored_share": round(float(sum(
            steps_out[s]["n_scored_rows"] for s in STEPS) / (5 * n_rows)), 4),
    }

    gpu = _gpu_info()
    timing = {
        "load_panel_s": round(t1 - t0, 1), "base_comp_s": round(t2 - t1, 1),
        "folds_s": round(t3 - t2, 1), "ladder_s": round(t4 - t3, 1),
        "candidate_s": round(t5 - t4, 1), "total_s": round(t5 - t0, 1),
        "total_min": round((t5 - t0) / 60, 1),
    }

    params = {
        "object": "hourly 153u GOAL-3 rev.2 (PLAN-20261219s)",
        "folds": {"n": 8, "purge_own": 8, "embargo_own": 24,
                  "interpretation": "walk-forward expanding (fold 0 = warm-up "
                                    "by construction, empty train); folds 1..7 OOF"},
        "seeds_nn": list(seeds),
        "window_own": int(cvm.WINDOW_OWN),
        "primary_target": d3.TARGET_RET,
        "prob_target": d3.TARGET_TP,
        "imputation": "per-feature fold-train median (all steps); NN z-score "
                      "fold-train mean/std",
        "target_z": "global train mean/std (fixed across folds)",
        "ladder": {"L1": {"type": "ridge", "alpha": d3.RIDGE_ALPHA,
                          "solver": "svd"},
                   "L2": {"type": "XGBRanker rank:pairwise",
                          "n_estimators": d3.GBDT_N_EST, "lr": d3.GBDT_LR,
                          "depth": d3.GBDT_DEPTH, "hist": True},
                   "L3": {"type": "low-cap MLP", "hidden": [48, 24],
                          "batch": d3.NN_BATCH, "lr": d3.NN_LR,
                          "wd": d3.NN_WD, "max_epochs": nn_max_epochs,
                          "patience": d3.NN_PATIENCE, "aux_w": d3.NN_AUX_W,
                          "amp": "bf16", "device": "cuda"},
                   "L4": {"type": "causal per-name TCN",
                          "window": int(cvm.WINDOW_OWN), "c": 32,
                          "blocks": [1, 2, 4], "batch": d3.TCN_BATCH,
                          "max_epochs": nn_max_epochs,
                          "patience": d3.NN_PATIENCE, "amp": "bf16",
                          "device": "cuda"},
                   "L5": {"type": "TCN + slot cross-attention", "c": 24,
                          "blocks": [1, 2], "max_epochs": l5_max_epochs,
                          "patience": 5, "amp": "bf16", "device": "cuda"}},
        "metrics": {"decision": "top-k EV / precision@k / hit; judge delay7 "
                                "k=5 plan+guards 14.5bp RT",
                    "ic": "OOF Spearman (diagnostic)",
                    "top_k": TOP_K, "H_own": H_OWN,
                    "cost_bp_rt": COST_BP_RT,
                    "parsimony": parsimony["rule"],
                    "candidate": cand["rule"]},
        "comp_reference_40u": G0_COMP_40U,
        "hourly_cache": str(HOURLY_CACHE),
        "val_end": str(jm.VAL_END),
        "smoke": smoke,
    }

    out = {
        "wave": "D3",
        "describe": describe,
        "pre_reg": "T-20261219-64",
        "git_sha": git_sha(),
        "generated_utc": pd.Timestamp.now("UTC").isoformat(),
        "manifest_sha": manifest_sha,
        "cache_sha_ok": cache_ok,
        "params": params,
        "results": {
            "cache": {"dir": CACHE_REL, "N_obs": int(n_rows),
                      "features_sha": feat_sha, "targets_sha": tgt_sha,
                      "features_ok": feat_ok, "targets_ok": tgt_ok},
            "base_comp_reference": {"book": base_book,
                                    "expected_40u": G0_COMP_40U},
            "folds": [{"fold": f["fold"], "lo_day_iso": f["lo_day_iso"],
                       "hi_day_iso": f["hi_day_iso"],
                       "boundary_iso": f["boundary_iso"],
                       "n_train": int(f["n_train"]),
                       "n_eval": int(f["n_eval"])} for f in folds],
            "steps": steps_out,
            "parsimony": parsimony,
            "candidate": cand,
            "candidate_jobs": cand_jobs,
            "invariants": inv,
            "gpu": gpu,
        },
        "timing_s": timing,
    }

    payload = json.dumps(_scrub(out), ensure_ascii=False, sort_keys=True,
                         default=str).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str),
                     encoding="utf-8")
    out_md.write_text(render_md(out), encoding="utf-8")
    run_j.write_text(json.dumps({
        "wave": "D3", "pre_reg": "T-20261219-64", "git_sha": out["git_sha"],
        "seed": list(seeds), "manifest_sha256": manifest_sha,
        "features_raw_sha256": feat_sha, "targets_raw_sha256": tgt_sha,
        "gpu": gpu, "timing_s": timing, "payload_sha256": out["payload_sha256"],
        "folds_set": [f["fold"] for f in folds],
        "ladder_config": params["ladder"],
    }, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"payload {out['payload_sha256']}  wrote {out_j.name} / {run_j.name}", flush=True)
    cb = cand_jobs["book"]
    print(f"candidate {cand_name}: IC {cand['ic_point']} "
          f"book {cb['mean']:+.3f}/{cb['maxdd']} "
          f"topkEV {steps_out[cand_name]['topk']['ev_bp_per_trade']}", flush=True)
    return 0


def render_md(out: dict) -> str:
    r = out["results"]
    L = ["# D3 — «Модели на GPU» (PLAN-20261219s), pre-reg T-20261219-64\n"]
    L.append(f"- git `{out['git_sha']}`, payload `{out['payload_sha256']}`, "
             f"mode `{out['describe']}`, manifest `{out['manifest_sha']}`")
    L.append(f"- cache SHA ok: **{out['cache_sha_ok']}** "
             f"(features `{r['cache']['features_sha'][:12]}…`, "
             f"targets `{r['cache']['targets_sha'][:12]}…`)")
    L.append(f"- объект: часовой GOAL-3 rev2 — **{r['cache']['N_obs']} баров**, "
             f"фолды purge 8 / embargo 24 own-bar, fold 0 warm-up; "
             f"NN ансамбль {len(out['params']['seeds_nn'])} сидов, bf16, "
             f"early stop только на val; метрики top-k EV/precision@k/hit "
             f"(k=5, H=8, 14.5 бп RT) + книга судьи delay7 k=5 plan+guards")
    b = r["base_comp_reference"]
    L.append(f"\n## База comp (300u, самодостаточность) — mean "
             f"{b['book']['mean']:+.3f} / maxDD {b['book']['maxdd']:.2f} / "
             f"пусто {b['book']['empty']}% / {b['book']['trades_pm']:.2f} сд/мес "
             f"(реф. 40u G0 {b['expected_40u']['mean']:+.3f}/"
             f"{b['expected_40u']['maxdd']})")
    L.append("\n## Лестница L1–L5 (одни фолды, один импитный протокол)")
    L.append("| Step | OOF IC | top-k EV бп | hit | prec@k | book mean | "
             "maxDD | cost %/мес | trades/мес | missed | QA |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in STEPS:
        st = r["steps"][s]
        ic = st["oof_ic"]["mean_ic"]
        tk = st["topk"]
        bk = st["book"]
        qa = "PASS" if st["qa_ok"] else "FAIL"
        L.append(f"| {s} | {ic or '-'} | {tk['ev_bp_per_trade'] or '-'} | "
                 f"{tk['hit'] or '-'} | {tk['precision_k'] or '-'} | "
                 f"{bk['mean']:+.3f} | {bk['maxdd']:.2f} | {bk['cost']:.3f} | "
                 f"{bk['trades_pm']:.1f} | {bk['missed_share']:.3f} | {qa} |")
    L.append("\n## Парсимония и кандидат")
    L.append(f"- парсимония: финально удержана **{r['parsimony']['final_kept']}**")
    prev_kept = "L1"
    for c in r["parsimony"]["chain"]:
        cur = prev_kept if c["replaces"] else prev_kept
        L.append(f"  - {c['step']}: Δmean {c['dmean_pct_month']:+.4f}, "
                 f"maxDD {c['maxdd_pct']} (prev {c['prev_maxdd_pct']}), "
                 f"**{'ЗАМЕНЯЕТ' if c['replaces'] else 'не заменяет'}** "
                 f"→ kept {c['kept_after']}")
        prev_kept = c["kept_after"]
    if r["candidate"]["candidate"]:
        L.append(f"- кандидат (T-20261219-64): **{r['candidate']['candidate']}** "
                 f"(OOF IC {r['candidate']['ic_point']}, книга "
                 f"{r['candidate']['book_mean']:+.3f} %/мес)")
    L.append("\n## Invariants")
    for k, v in r["invariants"].items():
        L.append(f"- {k}: **{v}**")
    cj = r.get("candidate_jobs")
    if cj:
        L.append("\n## Кандидат — placebo / стресс / latency")
        L.append(f"- placebo (direction-shuffle): "
                 f"{cj['placebo']['mean_pct']:+.3f} vs канд. "
                 f"{cj['book']['mean']:+.3f} — "
                 f"{'worse' if cj['placebo']['worse_than_lead'] else 'NOT worse'}")
        L.append(f"- стресс +15′: {cj['stress15']['mean_pct']:+.3f}, "
                 f"знак сохранён {cj['stress15']['sign15_preserved']}")
        if cj.get("latency_ms"):
            L.append(f"- latency 300 имён (мс/слот): {cj['latency_ms']['ms_per_slot']}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
