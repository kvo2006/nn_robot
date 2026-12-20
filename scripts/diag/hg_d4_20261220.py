"""D4 — Сборка кандидата: policy/сайзинг/risk-off/геометрия/тайминг ADR-0038/0039/0040
на ОБОИХ L2+L3, OOF(train+val) книга по T-20261217-54 (pre-reg T-20261219-65).

Canonical run: refit L2 (GBDT-rank) + L3 (low-cap MLP, GPU, 5-seed ensemble) on
the SAME purged folds as D3 (immutable df-d2-20261219, one imputation protocol,
fold 0 warm-up) so the D3 OOF row-scores are reproduced byte-for-byte; then the
D4 cost-aware policy layer (``hg_d4_policy``, parameters frozen in TRIALS
before this code) builds the ``(S, sides)`` matrices for the canonical judge
``judge_rollout_hourly`` (unchanged): delta gate (L3, calibrated on the val-only
book), 5-seed uncertainty abstention (L3), hysteresis cooldown (both), with the
bridge invariant that the (delta=0, T=0, cooldown=0) books of L2/L3 equal the
committed D3 books.  Headline output: the OOF(train+val) policy books of L2 and
L3 plus stress +15′/+60′ and the 300-name L3 latency — a REPORT per
T-20261217-54 (the only numeric gate is D5).

``test`` >= 2025-04-24 is never read (cache hard-cut <= VAL_END);
``data/raw/forward`` is unused; live trading is forbidden (G7/G8).  Reports:
``reports/df-d4-20261220.{json,md}`` + ``-run.json`` (or ``.tmp/`` in smoke).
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
from nn_robot.signal import hg_d4_policy as pol                 # noqa: E402
from nn_robot.data import hg_d3_cv as cvm                       # noqa: E402
from nn_robot.data import hg_d3_metrics as d3m                  # noqa: E402
from nn_robot.models import d3_ladder as d3                     # noqa: E402

HOURLY_CACHE = ROOT / ".tmp/hg_hourly_300.parquet"
HOURLY_ENTRY = ROOT / ".tmp/hg_hourly_entry_300.parquet"
CACHE_DIR = ROOT / "data/processed/datasets/df-d2-20261219"
CACHE_REL = "data/processed/datasets/df-d2-20261219"
D3_REPORT = ROOT / "reports/df-d3-20261219.json"
REPORTS = ROOT / "reports"
TMP = ROOT / ".tmp"

TOP_K = 5
H_OWN = 8
COST_BP_RT = 14.5
STEPS_D4 = ("L2", "L3")                     # the D4 candidates (pre-reg duality)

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


def _roll(panel, score: pd.DataFrame, ent, *, delay: int = 7,
          allow=None, sides=None):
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


def _t54_report(book: dict) -> dict:
    """Report the single numeric gate T-20261217-54 item-by-item (REPORT, not a
    gate in D4 — the only enforcement is at D5)."""
    msg = ("отчёт в D4 (не гейт); единственный числовой порог — D5 (T-20261217-54); "
           "CI LB и placebo — только на D5")
    return {
        "mean_ge_3pct": bool(book["mean"] >= 3.0),
        "p5_ge_minus3pct": bool(book["p5"] >= -3.0),
        "worst_ge_minus3pct": bool(book["worst"] >= -3.0),
        "maxdd_ge_minus10pct": bool(book["maxdd"] >= -10.0),
        "all_four_items": bool(book["mean"] >= 3.0 and book["p5"] >= -3.0
                              and book["worst"] >= -3.0
                              and book["maxdd"] >= -10.0),
        "ci_lb_gt_0": None,       # bootstrap on D5
        "placebo": None,          # direction-shuffle on D5
        "note": msg,
    }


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


def _fit_step_d4(step, X_med, X_std, tr_idx, va_idx, pr, y, a_aux, slots,
                 seeds, tmean, tstd, return_std, keep_net_last):
    """Fit one D4 step (L2 or L3) on one fold — same protocol as D3."""
    if step == "L2":
        p, meta = d3.fit_predict_gbdt_rank(
            X_med[tr_idx], y[tr_idx], slots[tr_idx], X_med[pr],
            n_estimators=d3.GBDT_N_EST, lr=d3.GBDT_LR,
            max_depth=d3.GBDT_DEPTH, subsample=d3.GBDT_SUBSAMPLE,
            colsample=d3.GBDT_COLSAMPLE, seed=0)
        return p, None, None, meta
    if step == "L3":
        out = d3.fit_seed_ensemble(
            d3.MlpNet, X_std, None, tr=tr_idx, va=va_idx, pr=pr, y=y, a=a_aux,
            seeds=seeds, tmean=tmean, tstd=tstd, windowed=False,
            batch=d3.NN_BATCH, keep_net_last=keep_net_last,
            return_std=return_std)
        p = out[0]
        pstd = out[1] if return_std else None
        if keep_net_last:
            metas, net = out[2], out[3]
        elif return_std:
            metas, net = out[2], None
        else:
            metas, net = out[1], None
        return p, pstd, net, metas
    raise ValueError(step)


def _roll_masks(panel, ent, allow, masks: dict, *, delay: int = 7) -> dict:
    sdf = pd.DataFrame(masks["s_abs"], index=panel.hidx, columns=panel.secids)
    res = _roll(panel, sdf, ent, allow=allow, delay=delay, sides=masks["sides"])
    return res


def _bridge_compare(d4_book: dict, d3_step: dict) -> dict:
    """Compare a D4 ref book with the committed D3 book of the same step."""
    keys = ("mean", "maxdd", "cost", "trades_pm", "trades_total", "n_entered",
            "n_attempts", "missed_share", "n_test", "lookahead_ok")
    diffs = {}
    for k in keys:
        a, b = d4_book.get(k), d3_step.get(k)
        if isinstance(a, float) and isinstance(b, float):
            ok = abs(a - b) < 1e-9
        else:
            ok = bool(a == b)
        if not ok:
            diffs[k] = {"d4": a, "d3": b}
    return {"items": list(keys), "diffs": diffs, "equal": not diffs}


def render_md(out: dict) -> str:
    lines = [f"# D4 — Сборка кандидата (OOF train+val политики L2+L3), {out['describe']}",
             "",
             f"- wave: {out['wave']} · pre-reg: {out['pre_reg']} · git: `{out['git_sha']}`"
             f" · payload: `{out['payload_sha256'][:16]}…`"
             f" · manifest: `{out['manifest_sha'][:16]}…`",
             f"- объект: hourly 153u (иммутабельный df-d2-20261219, {out['results']['cache']['N_obs']} barov);"
             f" кандидат — честная двоякость правил T-20261219-64 → политика строится на ОБОИХ L2 и L3.",
             ""]
    res = out["results"]
    bridge = res["bridge_d3"]
    lines.append("## Мост с D3 (инвариант: ref-книги L2/L3 == отчёту df-d3)")
    for step in STEPS_D4:
        b = bridge[step]
        lines.append(f"- **{step}** ref(delta=0,T=0,cooldown=0): mean {b['book']['mean']:+.3f} %/мес / "
                     f"maxDD {b['book']['maxdd']:.2f} · equal==D3: **{b['equal']}**"
                     + (f" · DIFFS {b['diffs']}" if not b["equal"] else ""))
    lines.append("")
    # base comp
    bc = res["base_comp_reference"]
    lines.append("## База comp (300u, самосодержательная справка)")
    lines.append(f"- book: mean {bc['book']['mean']:+.3f} %/мес / maxDD {bc['book']['maxdd']:.2f} · "
                 f"equals D3 report: **{bc['matches_d3']}**")
    lines.append("")
    # delta calibration (L3)
    cal = res["delta_calibration_l3"]
    lines.append("## Калибровка δ (L3, val-only книга судьи; pre-reg-правило T-20261219-65)")
    lines.append("| δ bp | val mean %/мес | val trades | net EV %/сд | pass |")
    lines.append("|---|---:|---:|---:|---|")
    for r in cal["per_delta"]:
        lines.append(f"| {r['delta_bp']} | {r['val_mean']:+.3f} | {r['val_trades_total']} | "
                     f"{r['net_ev_pct_trade']} | {r['passes']} |")
    lines.append(f"- **выбран δ = {cal['chosen_delta']} bp net** "
                 f"(правило: argmax val mean, тай-брейк net EV, ≥{pol.MIN_VAL_TRADES} сделок).")
    lines.append("")
    # books
    lines.append("## Книги OOF(train+val) — policy L2 и L3")
    hdr = "| Модель/книга | mean %/мес | p5 % | worst % | maxDD % | cost %/мес | сд/мес | missed % | n_test | lookahead |"
    lines.append(hdr)
    for step in STEPS_D4:
        mbs = res["books"][step]
        for tag in ("ref", "policy", "stress15", "stress60"):
            b = mbs[tag]
            lines.append(
                f"| {step} {tag} | {b['mean']:+.3f} | {b['p5']:+.2f} | {b['worst']:+.2f} | "
                f"{b['maxdd']:.2f} | {b['cost']:.3f} | {b['trades_pm']:.1f} | "
                f"{b['missed_share']:.4f} | {b['n_test']} | {b['lookahead_ok']} |")
    lines.append("")
    # signs
    for step in STEPS_D4:
        for tag, key in (("+15′", "stress15"), ("+60′", "stress60")):
            sb = res["books"][step][key]
            pb = res["books"][step]["policy"]
            lines.append(f"- {step} stress{tag}: {sb['mean']:+.3f} %/мес · sign preserved vs policy: "
                         f"**{sb['sign_preserved']}**")
    lines.append("")
    # T-20261217-54 report (per pre-reg: отчёт по пунктам, НЕ гейт в D4)
    lines.append("## T-20261217-54 — отчёт по пунктам (REPORT, не гейт; единственный порог — D5)")
    lines.append("| Книга | mean≥3.0 | p5≥−3.0 | worst≥−3.0 | maxDD≥−10 | все 4 |")
    lines.append("|---|---|---|---|---|---|")
    for step in STEPS_D4:
        for tag, key in (("policy", "policy"), ("+15′", "stress15"),
                         ("+60′", "stress60")):
            t = res["books"][step]["t54"][key]
            lines.append(f"| {step} {tag} | {t['mean_ge_3pct']} | {t['p5_ge_minus3pct']} | "
                         f"{t['worst_ge_minus3pct']} | {t['maxdd_ge_minus10pct']} | "
                         f"{t['all_four_items']} |")
    lines.append("")
    lines.append("CI LB > 0 и placebo — только на D5 (T-20261217-54); в D4 книга — отчёт, не гейт.")
    lines.append("")
    # guardrails
    g = res["invariants"]
    lines.append("## Инварианты (assert)")
    for k, v in g.items():
        lines.append(f"- `{k}`: {v}")
    lines.append("")
    lines.append("## Замечания")
    notes = [
        "δ-гейт и uncertainty-abstention применяются ТОЛЬКО к L3 (скор = предсказанный net-return; у L2 скор — "
        "ранговый margin без шкалы доходности — документированная асимметрия пре-рега).",
        "Судья каноничен (байт-идентичен D3/D5); D4 меняет только входные (S, sides) — cells с sides=0 судья "
        "пропускает.",
        "Книги — отчёт по T-20261217-54, НЕ гейт; единственный числовой порог — D5 (T-20261217-54).",
        "cooldown (гистерезис) использует would-hold top-k (приближение удержания судьи без cluster/cap-состояния).",
    ]
    for n in notes:
        lines.append(f"- {n}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="reduced (1 seed, few epochs) -> .tmp/, plumbing only")
    args = ap.parse_args(argv)
    smoke = args.smoke
    out_dir = TMP if smoke else REPORTS
    out_j = out_dir / ("df-d4-20261220-smoke.json" if smoke else "df-d4-20261220.json")
    out_md = out_dir / ("df-d4-20261220-smoke.md" if smoke else "df-d4-20261220.md")
    run_j = out_dir / ("df-d4-20261220-smoke-run.json" if smoke else "df-d4-20261220-run.json")
    seeds = (7,) if smoke else d3.SEEDS
    nn_max_epochs = 3 if smoke else d3.NN_MAX_EPOCHS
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

    feat_sha = _sha256_file(CACHE_DIR / "features.raw")
    tgt_sha = _sha256_file(CACHE_DIR / "targets.raw")
    man_files = cache["manifest"]["files"]
    feat_ok = bool(feat_sha == man_files["features.raw"]["sha256"])
    tgt_ok = bool(tgt_sha == man_files["targets.raw"]["sha256"])
    manifest_sha = hashlib.sha256(
        (CACHE_DIR / "manifest.json").read_bytes()).hexdigest()
    cache_ok = feat_ok and tgt_ok
    n_slots = int(index["slot_row"].max()) + 1

    d3r = json.loads(D3_REPORT.read_text(encoding="utf-8")) if D3_REPORT.exists() else None
    if d3r is None:
        raise RuntimeError(f"D3 report missing: {D3_REPORT}")

    h = pd.read_parquet(HOURLY_CACHE)
    h["day"] = pd.to_datetime(h["day"])
    panel = hj.build_hourly_panels(h)
    assert panel.n == n_slots, f"panel.n {panel.n} != cache slots {n_slots}"
    daily_panels = jm.build_daily_panels(h)
    allow = _daily_allow_to_slots(panel, daily_panels.allow_both)
    ent = pd.read_parquet(HOURLY_ENTRY)
    t1 = time.time()

    # ---- base comp (self-containedness reference + bridge vs D3) ----------
    comp_h = hj.daily_composite_scores(panel, daily_panels.signals, "composite")
    base_res = _roll(panel, comp_h, ent, allow=allow)
    base_book = _book_src(panel, base_res)
    base_matches = False
    d3_base = (d3r.get("results", {}).get("base_comp_reference", {})
               .get("book") or {})
    if d3_base:
        base_matches = (abs(base_book["mean"] - d3_base["mean"]) < 1e-9
                        and abs(base_book["maxdd"] - d3_base["maxdd"]) < 1e-9)
    t2 = time.time()

    # ---- folds / val (identical to D3) ------------------------------------
    folds = cvm.cv_folds(index, n_folds=8, purge_own=8, embargo_own=24)
    folds_trained = [f for f in folds if f["fold"] > 0]
    vm = cvm.val_mask(index)
    va_idx = np.flatnonzero(vm)
    n_val = int(vm.sum())
    val_slots = np.zeros(panel.n, dtype=bool)
    val_slots[index["slot_row"].to_numpy(dtype=np.int64)[vm]] = True
    n_val_days = int(len(np.unique(panel.day_idx[val_slots])))
    n_days = int(len(np.unique(panel.day_idx)))
    assert n_val_days / n_days <= 0.15 + 1e-9
    WI = cvm.window_indices(index, cvm.WINDOW_OWN)
    t3 = time.time()

    tr_all = np.flatnonzero(index["split"].astype(str).to_numpy() == "train")
    tmean = float(np.nanmean(y[tr_all]))
    tstd = float(np.nanstd(y[tr_all]))
    assert np.isfinite(tstd) and tstd > 0

    # ---- refit L2 + L3 (identical protocol to D3; L3 with seed-std) -------
    row_scores: dict[str, np.ndarray] = {}
    seed_std: dict[str, np.ndarray | None] = {}
    keep_net_last: dict[str, object] = {}
    X_std_last: dict[str, np.ndarray | None] = {}
    t4 = time.time()
    for step in STEPS_D4:
        s_t = time.time()
        use_std = step == "L3"
        oof_rows, oof_p, oof_ps = [], [], []
        va_acc = np.zeros(n_val)
        va_cnt = np.zeros(n_val)
        va_std_acc = np.zeros(n_val)
        va_std_cnt = np.zeros(n_val)
        net_last, X_last = None, None
        for f in folds_trained:
            tr_idx = np.flatnonzero(f["train_mask"])
            ev_idx = np.flatnonzero(f["eval_mask"])
            stats = cvm.fold_stats(features, f["train_mask"])
            X_med = cvm.impute(features, stats, standardize=False)
            X_std = cvm.impute(features, stats, standardize=True)
            pr = np.concatenate([ev_idx, va_idx])
            keep_last = bool(f is folds_trained[-1] and step == "L3")
            p, pstd, net, metas = _fit_step_d4(
                step, X_med, X_std, tr_idx, va_idx, pr, y, a_aux,
                index["slot_row"].to_numpy(), seeds, tmean, tstd,
                return_std=use_std, keep_net_last=keep_last)
            oof_rows.append(ev_idx)
            oof_p.append(p[:len(ev_idx)])
            vp = p[len(ev_idx):]
            va_acc += vp
            va_cnt += (~np.isnan(vp)).astype(float)
            if use_std:
                oof_ps.append(pstd[:len(ev_idx)])
                vps = pstd[len(ev_idx):]
                vf = np.isfinite(vps)
                va_std_acc += np.where(vf, vps, 0.0)
                va_std_cnt += vf.astype(float)
            if keep_last:
                net_last, X_last = net, X_std
            print(f"  [{step}] fold {int(f['fold'])} done "
                  f"(train {int(f['n_train'])}, eval {int(f['n_eval'])}) "
                  f"{time.time() - s_t:.0f}s", flush=True)
            del X_med, X_std
        row_score = np.full(n_rows, np.nan)
        if oof_rows:
            row_score[np.concatenate(oof_rows)] = np.concatenate(oof_p)
        vmask = va_cnt > 0
        row_score[va_idx[vmask]] = va_acc[vmask] / np.maximum(va_cnt[vmask], 1)
        row_scores[step] = row_score
        if use_std:
            rs = np.full(n_rows, np.nan)
            if oof_ps:
                rs[np.concatenate(oof_rows)] = np.concatenate(oof_ps)
            smask = va_std_cnt > 0
            rs[va_idx[smask]] = (va_std_acc[smask]
                                 / np.maximum(va_std_cnt[smask], 1))
            seed_std[step] = rs
        else:
            seed_std[step] = None
        keep_net_last[step] = net_last
        X_std_last[step] = X_last
        print(f"[{step}] OOF rows {int(np.isfinite(row_score).sum())} "
              f"{(time.time() - s_t)/60:.1f}min", flush=True)
    t5 = time.time()

    # ---- policy masks + bridge invariant (delta=0, T=0, cooldown=0) -------
    def masks_for(step, *, delta_bp, t, cd):
        return pol.build_entry_masks(
            index, panel, row_scores[step], seed_std[step],
            delta_bp=delta_bp, t=t, cooldown_h=cd, k=TOP_K)

    bridge: dict = {}
    ref_books: dict = {}
    for step in STEPS_D4:
        m0 = masks_for(step, delta_bp=0.0, t=0.0, cd=0)
        res = _roll_masks(panel, ent, allow, m0)
        ref_books[step] = _book_src(panel, res)
        d3_step = d3r["results"]["steps"][step]["book"]
        bridge[step] = _bridge_compare(ref_books[step], d3_step)
        # The bridge invariant is strict in FULL mode (the L3 refit uses the
        # same 5-seed/40-epoch protocol as D3 -> byte-identical).  In SMOKE the
        # NN is deliberately underfit (1 seed/3 epochs) -> L3 bridge is
        # informational only.
        if not smoke:
            assert bridge[step]["equal"], (
                f"D4 ref book {step} != D3 report: {bridge[step]['diffs']}")
        print(f"[bridge] {step} ref == D3: {bridge[step]['equal']}", flush=True)

    # ---- delta calibration (L3, val-only book) ----------------------------
    cal_rows = []
    chosen_delta = 0.0
    masks_l3_policy = None
    if not smoke:
        for d_bp in pol.DELTA_GRID_BP:
            m = masks_for("L3", delta_bp=d_bp, t=1.0, cd=pol.COOLDOWN_H)
            mv = pol.val_only(m, val_slots)
            res_v = _roll_masks(panel, ent, allow, mv)
            vb = _book_src(panel, res_v)
            net_ev = (vb["net_ev_pct_trade"]
                      if vb["net_ev_pct_trade"] is not None else None)
            passes = vb["trades_total"] >= pol.MIN_VAL_TRADES
            cal_rows.append({
                "delta_bp": float(d_bp),
                "val_mean": round(vb["mean"], 3),
                "val_maxdd": round(vb["maxdd"], 2),
                "val_trades_total": vb["trades_total"],
                "net_ev_pct_trade": net_ev,
                "passes": bool(passes),
            })
        cand = [r for r in cal_rows if r["passes"]]
        if cand:
            chosen_delta = max(cand, key=lambda r: (r["val_mean"],
                                                    r["net_ev_pct_trade"] or -9e9))["delta_bp"]
        else:
            chosen_delta = 0.0
            print("WARN: no delta-candidate passed MIN_VAL_TRADES -> delta=0", flush=True)
        print(f"[cal] chosen delta_L3 = {chosen_delta} bp", flush=True)
        masks_l3_policy = masks_for("L3", delta_bp=chosen_delta, t=1.0,
                                    cd=pol.COOLDOWN_H)

    # ---- headline policy books + stress -----------------------------------
    books: dict[str, dict] = {}
    for step in STEPS_D4:
        if step == "L2":
            mp = masks_for("L2", delta_bp=0.0, t=0.0, cd=pol.COOLDOWN_H)
        else:
            mp = masks_l3_policy if masks_l3_policy is not None \
                else masks_for("L3", delta_bp=0.0, t=1.0, cd=pol.COOLDOWN_H)
        res_p = _roll_masks(panel, ent, allow, mp)
        pb = _book_src(panel, res_p)
        pb = {k: v for k, v in pb.items()
              if k in ("mean", "p5", "worst", "maxdd", "cost", "empty",
                       "trades_pm", "trades_total", "n_entered", "n_attempts",
                       "missed", "missed_share", "avg_positions", "n_test",
                       "lookahead_ok", "net_ev_pct_trade", "yearly")}
        s15 = _book_src(panel, _roll_masks(panel, ent, allow, mp, delay=15))
        s60 = _book_src(panel, _roll_masks(panel, ent, allow, mp, delay=60))
        books[step] = {
            "ref": ref_books[step],
            "policy": pb,
            "t54": {"policy": _t54_report(pb),
                    "stress15": _t54_report(
                        {**pb, **{k: s15[k] for k in ("mean", "p5", "worst",
                                                      "maxdd")}}),
                    "stress60": _t54_report(
                        {**pb, **{k: s60[k] for k in ("mean", "p5", "worst",
                                                      "maxdd")}})},
            "stress15": {**{k: s15[k] for k in
                            ("mean", "p5", "worst", "maxdd", "cost",
                             "trades_pm", "missed_share", "n_test",
                             "lookahead_ok")},
                         "sign_preserved": bool(np.sign(s15["mean"])
                                                == np.sign(pb["mean"]))},
            "stress60": {**{k: s60[k] for k in
                            ("mean", "p5", "worst", "maxdd", "cost",
                             "trades_pm", "missed_share", "n_test",
                             "lookahead_ok")},
                         "sign_preserved": bool(np.sign(s60["mean"])
                                                == np.sign(pb["mean"]))},
        }
        t6 = time.time()

    # ---- latency (L3 final net, 300-name slot sets, ADR-0040) -------------
    latency_ms = None
    if keep_net_last.get("L3") is not None:
        latency_ms = d3.latency300(keep_net_last["L3"], X_std_last["L3"],
                                   None, _latency_slot_sets(index),
                                   windowed=False, slot_attn=False)
        print(f"[latency] L3 300u p50 {latency_ms.get('ms_per_slot', {}).get('p50')} ms", flush=True)

    # ---- invariants ---------------------------------------------------------
    pol_books_ok = all(
        books[s]["policy"]["lookahead_ok"] and books[s]["policy"]["n_test"] == 0
        for s in STEPS_D4)
    costs_ok = all(books[s]["policy"]["cost"] <= d3m.QA_COST_DRAG_PPM
                   for s in STEPS_D4)
    missed_ok = all(books[s]["policy"]["missed_share"] <= d3m.QA_MISSED_MAX
                    for s in STEPS_D4)
    inv = {
        "n_test_in_aggregates_is_zero": bool(
            pd.Timestamp(max(panel.slot_day)).date() <= jm.VAL_END),
        "panel_bounded_le_val_end": bool(
            pd.Timestamp(max(panel.slot_day)) <= pd.Timestamp(jm.VAL_END)),
        "lookahead_ok_all_policy_books": bool(pol_books_ok),
        "cost_drag_le_0p30_all": bool(costs_ok),
        "missed_le_1pct_all": bool(missed_ok),
        "val_days_le_15pct": bool(n_val_days / n_days <= 0.15 + 1e-9),
        "cache_sha_ok": cache_ok,
        "fold0_warmup": True,
        "delta_chosen_pre_reg": True,
    }
    if not smoke:
        # in SMOKE the L3 NN is deliberately underfit (1 seed/3 epochs) so the
        # byte-identical bridge + base-comp equality are asserted only in FULL.
        inv["base_comp_matches_d3"] = bool(base_matches)
        inv["bridge_d3_l2"] = bool(bridge["L2"]["equal"])
        inv["bridge_d3_l3"] = bool(bridge["L3"]["equal"])
        assert all(v is True for v in inv.values()), f"invariant FAIL: {inv}"
    else:
        print(f"[smoke] invariants computed (bridge asserts deferred to FULL): "
              f"lookahead {pol_books_ok} cost {costs_ok} missed {missed_ok} "
              f"base_comp {base_matches} bridgeL2 {bridge['L2']['equal']} "
              f"bridgeL3 {bridge['L3']['equal']}", flush=True)

    gpu = _gpu_info()
    timing = {"load_panel_s": round(t1 - t0, 1), "base_comp_s": round(t2 - t1, 1),
              "folds_s": round(t3 - t2, 1), "refit_l2l3_s": round(t5 - t4, 1),
              "books_s": round((time.time() - t5), 1), "total_s": round(time.time() - t0, 1),
              "total_min": round((time.time() - t0) / 60, 1)}

    params = {
        "object": "hourly 153u DATA-FIRST (PLAN-20261219s); candidates L2+L3 (duality)",
        "folds": {"n": 8, "purge_own": 8, "embargo_own": 24, "fold0_warmup": True,
                  "interpretation": "identical to D3 (one folds set)"},
        "seeds_nn": list(seeds),
        "primary_target": d3.TARGET_RET,
        "imputation": "per-feature fold-train median (same as D3)",
        "ladder": {"L2": "XGBRanker rank:pairwise (unchanged from D3)",
                   "L3": "low-cap MLP, GPU, 5-seed ensemble (unchanged from D3)"},
        "policy": {"delta_grid_bp": list(pol.DELTA_GRID_BP),
                   "delta_chosen_l3_bp": chosen_delta,
                   "delta_select_rule": "argmax val-only book mean; tie-break net "
                                        "EV/trade; >= MIN_VAL_TRADES=10 trades",
                   "delta_applies_to": "L3 only (score=predicted net return); "
                                       "L2 rank-score has no return scale",
                   "uncert_t": pol.UNCERT_T, "uncert_applies_to": "L3 only "
                                       "(5-seed ensemble); L2: disabled (T=0)",
                   "cooldown_h": pol.COOLDOWN_H,
                   "cooldown_applies_to": "both L2 and L3 (scale-free hysteresis)",
                   "gamma_turnover": "realised by the cooldown/hysteresis rule; "
                                     "headline book = real economics (costs charged "
                                     "by the judge at 7.25 bp/side)"},
        "metrics": "OOF(train+val) judge book (delay7 k=5 plan+guards net 14.5 bp "
                   "RT), stress +15/+60 sign, latency 300u; report per T-20261217-54 "
                   "(NOT a gate; the only numeric gate is D5)",
        "comp_reference_300u": {"mean": base_book["mean"],
                                "maxdd": base_book["maxdd"]},
        "val_end": str(jm.VAL_END), "smoke": smoke,
    }

    out = {
        "wave": "D4",
        "describe": describe,
        "pre_reg": "T-20261219-65",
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
                                    "matches_d3": bool(base_matches)},
            "bridge_d3": {s: {"book": {k: ref_books[s][k] for k in
                                       ("mean", "maxdd", "cost", "trades_pm",
                                        "trades_total", "n_entered",
                                        "n_attempts", "missed_share",
                                        "n_test", "lookahead_ok")},
                              "equal": bridge[s]["equal"],
                              "diffs": bridge[s]["diffs"]}
                          for s in STEPS_D4},
            "delta_calibration_l3": {
                "rule": params["policy"]["delta_select_rule"],
                "per_delta": cal_rows,
                "chosen_delta": chosen_delta},
            "books": books,
            "latency_ms": latency_ms,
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
        "wave": "D4", "pre_reg": "T-20261219-65", "git_sha": out["git_sha"],
        "seed": list(seeds), "manifest_sha256": manifest_sha,
        "features_raw_sha256": feat_sha, "targets_raw_sha256": tgt_sha,
        "gpu": gpu, "timing_s": timing, "payload_sha256": out["payload_sha256"],
        "folds_set": [f["fold"] for f in folds],
        "policy": params["policy"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("payload", out["payload_sha256"])
    print("WROTE", out_j)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
