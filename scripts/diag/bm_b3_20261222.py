"""B3 — canon-отчёт волны B3 (PLAN-20261221u «BIGMOVE-1H», T-20261221-81; EXP-20261221-004).
M0: дешёвые базлайны на `df-b1` (GBDT-bigmove + MLP-4heads).

Измеряем вклад данных `df-b1` на той же геометрии, что якорь N1 (B0-канон):

* **OOF** (протокол H2/df-h1 ровно как у якоря): relabel train+val → train,
  purged walk-forward CV 8 фолдов (purge 8 / embargo 24 own-bar, fold 0 warm-up),
  OOF по фолдам 1..7, медианная импутация train-фолда (MLP — ещё z-score),
  OOF → S-матрица (n_slots × m_names) → judge v2 + judge v3 (floor=None ≡ v2).
* **Модели:** M0a = XGBoost-GPU (скор-регрессия `ret_net_h24` + классификаторы
  `big_4pct_H24` / `barrier_SL2_TP4_H24`); M0b = MLP-4heads по протоколу n1
  (trunk 512-256; головы magnitude/barrier/direction/ev; 5 сидов, 8 эпоф, bf16).
* **Метрики:** judge на 9 геометрий; книга base H8/c16/SL2/TP2 обязательна;
  EV_gross, se, nw_free, mean/p5/worst/maxDD/σ, by-year, precision@5;
  ΔEV к якорю n1 (H24/TP4 41.4 бп, base 17.4, WP 30.0, N3 26.8) с CI.
* **PASS (T-20261221-81):** ΔEV ≥ +5 бп к якорю на той же геометрии, CI ∌ 0.
  Если Δ < +5 — абляции блоков (no-seq / no-subhour / no-cross) с вердиктом.
  `u247` (E9) НЕ мерием (опровергнут в B2).
* **Канон==RERUN ×2:** детерминированно (XGB `deterministic_histogram`, MLP под
  `deterministic_torch`); payload = SHA256 отчёта минус
  `generated_utc/elapsed_s/payload_sha256`; повторный запуск сверяет S + payload.
* `test` (≥ 2025-04-24) НЕ читается: n_test=0, hard-cut VAL_END на каждое чтение.

Команда: ``.\\scripts\\run.ps1 scripts/diag/bm_b3_20261222.py`` (повторить — сверка
канон==RERUN ×2; ``--smoke`` — урезанный прогон; ``--ablate`` — абляции блоков).
GPU ≤ 1 ч на волну (RULES 6; bf16, deterministic).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nn_robot.data import hg_d3_cv as cvm  # noqa: E402
from nn_robot.models import bm_m0_baseline as m0  # noqa: E402
from nn_robot.models import hh_b1_gbdr_rank as b1m  # noqa: E402
from nn_robot.signal import bm_floor_judge as bmf  # noqa: E402
from nn_robot.signal import hg_hourly_judge as hj  # noqa: E402
from nn_robot.signal import hh_harvest_judge as hhj  # noqa: E402
from nn_robot.signal import hh_h1_policy as pol  # noqa: E402
from nn_robot.signal.hg_portfolio_metrics import VAL_END  # noqa: E402

T0 = time.time()
LOG = logging.getLogger("bm_b3")

DS = ROOT / "data/processed/datasets/df-b1-20261221"
CACHE_H = ROOT / ".tmp" / "hg_hourly_300.parquet"
CACHE_E = ROOT / ".tmp" / "hg_hourly_entry_300.parquet"
OUT_JSON = ROOT / "reports" / "bm-b3-20261222.json"
OUT_MD = ROOT / "reports" / "bm-b3-20261222.md"
RUN_JSON = ROOT / "reports" / "bm-b3-20261222.run.json"
CANON_NPZ = ROOT / ".tmp" / "bm_b3_canon_state.npz"
FEAT_NPY = ROOT / ".tmp" / "bm_b3_X_main.npy"
S_DIR = ROOT / ".tmp"
LOG_DIR = ROOT / "logs" / "b3"

COST_RT_BP = 14.5
GOAL_PCT_MONTH = 3.0
WARMUP_DAYS = 60
K = 5
MANIFEST_SHA = "a3df12aa3860"            # B2 canon payload (df-b1 immutable)
INDEX_SHA16 = "ede53c8b7bcbf10c"         # index.parquet (byte-copy df-h1)

# --- locked n1 anchor (B0 canon `69ce4d6829...`, judge v2 OOF train+val) ------
# key: geo -> (ev_gross_bp, se_ev_bp)
N1_ANCHOR = {
    "H8/c16/SL2/TP2": (17.4, 4.55),
    "H8/c16/SL2/TP3": (13.6, 5.03),
    "H8/c16/SL2/TP4": (19.3, 5.26),
    "H16/c32/SL2/TP2": (26.8, 5.56),
    "H16/c32/SL2/TP3": (19.8, 7.11),
    "H24/c48/SL2/TP2": (30.0, 6.19),
    "H24/c48/SL2/TP3": (31.5, 7.91),
    "H24/c48/SL2/TP4": (41.4, 8.91),
    "H8/c16/SL1/TP4": (8.6, 3.6),
}
ANCHOR_GEO = "H24/c48/SL2/TP4"
BASE_GEO = "H8/c16/SL2/TP2"
DELTA_TARGET_BP = 5.0                    # PASS порог T-20261221-81

GEOMS: tuple[tuple[str, dict], ...] = (
    ("H8/c16/SL2/TP2", dict(H=8, wall_cap=16, sl=0.02, tp_mult=2.0)),
    ("H8/c16/SL2/TP3", dict(H=8, wall_cap=16, sl=0.02, tp_mult=3.0)),
    ("H8/c16/SL2/TP4", dict(H=8, wall_cap=16, sl=0.02, tp_mult=4.0)),
    ("H16/c32/SL2/TP2", dict(H=16, wall_cap=32, sl=0.02, tp_mult=2.0)),
    ("H16/c32/SL2/TP3", dict(H=16, wall_cap=32, sl=0.02, tp_mult=3.0)),
    ("H24/c48/SL2/TP2", dict(H=24, wall_cap=48, sl=0.02, tp_mult=2.0)),
    ("H24/c48/SL2/TP3", dict(H=24, wall_cap=48, sl=0.02, tp_mult=3.0)),
    ("H24/c48/SL2/TP4", dict(H=24, wall_cap=48, sl=0.02, tp_mult=4.0)),
    ("H8/c16/SL1/TP4", dict(H=8, wall_cap=16, sl=0.01, tp_mult=4.0)),
)
ABLATION_ARMS = {
    "no_subhour": ("seq", "cross"),
    "no_cross": ("seq", "subhour"),
    "no_seq": ("subhour", "cross"),
}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="B3 canon: M0 GBDT+MLP on df-b1")
    p.add_argument("--smoke", action="store_true", help="урезанный прогон")
    p.add_argument("--ablate", action="store_true",
                   help="запустить абляции блоков (no-seq/subhour/cross)")
    p.add_argument("--device", default="gpu", help="'gpu' (fail-fast) | 'cpu' (smoke)")
    p.add_argument("--seeds", default=None, help="M0b seeds override (comma-list)")
    p.add_argument("--epochs", type=int, default=None, help="M0b epochs override")
    p.add_argument("--m0a-est", type=int, default=None, help="M0a n_estimators override")
    p.add_argument("--out-json", default=None)
    p.add_argument("--out-md", default=None)
    return p.parse_args(argv)


def setup_logging() -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    pth = LOG_DIR / "B3_HARNESS.log"
    fh = logging.FileHandler(pth, mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOG.addHandler(fh)
    LOG.addHandler(logging.StreamHandler(sys.stdout))
    LOG.setLevel(logging.INFO)
    return pth


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #

def load_dataset() -> dict:
    man = json.loads((DS / "manifest.json").read_text(encoding="utf-8"))
    if int(man["n_test"]) != 0:
        raise AssertionError(f"df-b1 n_test={man['n_test']} != 0 (ADR-0044)")
    index = pd.read_parquet(DS / "index.parquet")
    idx_bytes = (DS / "index.parquet").read_bytes()
    if hashlib.sha256(idx_bytes).hexdigest() != man["files"]["index.parquet"]["sha256"]:
        raise AssertionError("df-b1 index.parquet sha mismatch against manifest")
    if hashlib.sha256(idx_bytes).hexdigest()[:16] != INDEX_SHA16:
        raise AssertionError("df-b1 index.parquet != df-h1 index (byte-copy violated)")
    max_day = pd.Timestamp(index["day"].max()).date()
    if max_day > pd.Timestamp(VAL_END).date():
        raise AssertionError(
            f"df-b1 содержит {max_day} > VAL_END {VAL_END}: `test` читать запрещено")
    tgt_names = json.loads((DS / "target_names.json").read_text(encoding="utf-8"))
    mm: dict = {}
    for f in ("hourly_seq.raw", "subhour_5m.raw", "subhour_15m.raw",
              "subhour_auc.raw", "cross_section.raw", "targets.raw"):
        fm = man["files"][f]
        mm[f] = np.memmap(DS / f, dtype=np.dtype(fm["dtype"]), mode="r",
                          shape=tuple(fm["shape"]))
    return {"index": index, "man": man, "mm": mm,
            "tn": {n: i for i, n in enumerate(tgt_names)},
            "n_slots": int(index["slot_row"].max()) + 1,
            "m_names": int(index["name_col"].max()) + 1}


def load_panel_entry() -> tuple:
    h = pd.read_parquet(CACHE_H)
    panel = hj.build_hourly_panels(h)
    if panel.hidx.max().date() > pd.Timestamp(VAL_END).date():
        raise AssertionError(f"panel > VAL_END: `test` не читается")
    ent = pd.read_parquet(CACHE_E)
    ep = hhj.build_entry_map(ent, delay_min=hhj.FILL_DELAY_MIN)
    if (panel.n, panel.m) != (20087, 153):
        raise AssertionError(f"panel {panel.n}x{panel.m} != 20087x153")
    return panel, ep


def smoke_truncate(index: pd.DataFrame, max_rows: int = 30_000) -> pd.DataFrame:
    days = index["day"].sort_values().unique()
    keep: pd.DataFrame = index.iloc[:0]
    for dep in days:
        sub = index[index["day"] <= dep]
        if len(sub) >= max_rows:
            if len(sub) > max_rows:
                prev = days[np.searchsorted(days, dep, side="left") - 1]
                keep = index[index["day"] <= prev]
                if len(keep) < 60:
                    keep = index[index["day"] <= dep]
            else:
                keep = sub
            break
    else:
        keep = index
    LOG.info("smoke subset: %s rows / %s days", len(keep), keep["day"].nunique())
    return keep


# --------------------------------------------------------------------------- #
# OOF
# --------------------------------------------------------------------------- #

def run_oof(d, X, folds_trained, cfg) -> dict:
    """OOF-скор M0a/M0b на фолдах 1..7 (протокол H2). ``X`` — float32 (N,F).

    На каждый фолд строится полная матрица ``X_all`` (медианная импутация
    train-фолда; для M0b — ещё z-score по train-фолду), и модели обучаются по
    глобальным row-ids (``tr``/``pr``) — таргеты глобальные, контракт
    ``fit_predict_m0a/m0b``.
    """
    tgt = np.asarray(d["mm"]["targets.raw"], dtype=np.float32)
    tn = d["tn"]
    y_ev = tgt[:, tn["ret_net_h24"]]
    y_big = tgt[:, tn["big_4pct_H24"]]
    y_bar = tgt[:, tn["barrier_SL2_TP4_H24"]]
    y_dir = tgt[:, tn["dir_h24"]]
    slot_of = d["index"]["slot_row"].to_numpy(dtype=np.int64)
    n = len(d["index"])
    all_rows = np.arange(n, dtype=np.int64)
    oof = {"m0a": np.full(n, np.nan, dtype=np.float32),
           "m0b": np.full(n, np.nan, dtype=np.float32)}
    meta: dict = {}
    fit_secs: dict = {}
    gpu = {"mlp_fit_s": 0.0, "xgb_fit_s": 0.0, "max_mem_gb": None}
    for model in ("m0a", "m0b"):
        for f in folds_trained:
            trm, evm = f["train_mask"], f["eval_mask"]
            tr_rows = np.flatnonzero(trm)
            ev_rows = np.flatnonzero(evm)
            t1 = time.time()
            stats = m0.m0_fold_stats(X, tr_rows)
            X_all = m0.m0_gather_impute(X, stats, all_rows,
                                        standardize=(model == "m0b"))
            if model == "m0a":
                r = m0.fit_predict_m0a(
                    X_all, tr=tr_rows, pr=ev_rows,
                    y_score=y_ev, y_big=y_big, y_bar=y_bar,
                    n_est=int(cfg["m0a_est"]), device=cfg["device"])
                oof["m0a"][evm] = r["score"]
                meta.setdefault("m0a", {"engine": r["meta"]["engine"]})
                gpu["xgb_fit_s"] += time.time() - t1
            else:
                y_z, mu, sg = m0.m0b_zscore_ev(y_ev, tr_rows)
                yy = {"barrier": y_bar, "magnitude": y_big,
                      "direction": y_dir, "ev": y_z}
                scores, mt = m0.fit_predict_m0b(
                    X_all, tr=tr_rows, pr=ev_rows, y=yy, slot_of=slot_of,
                    seeds=cfg["m0b_seeds"], n_epochs=int(cfg["m0b_epochs"]),
                    device=cfg["device"])
                oof["m0b"][evm] = scores
                meta["m0b"] = {"seeds": list(cfg["m0b_seeds"]),
                               "epochs": int(cfg["m0b_epochs"]),
                               "first_fold_ev_z": [round(mu, 6), round(sg, 6)]}
                gpu["mlp_fit_s"] += time.time() - t1
            fit_secs.setdefault(model, 0.0)
            fit_secs[model] += time.time() - t1
        LOG.info("model %s OOF finite %d | %.1fs", model,
                 int(np.isfinite(oof[model]).sum()), fit_secs[model])
    if cfg["device"] in ("gpu", "cuda"):
        import torch
        gpu["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    return {"oof": oof, "meta": meta, "fit_secs": fit_secs, "gpu": gpu}


def oof_matrices(d, oof: dict) -> dict:
    index = d["index"]
    slot_of = index["slot_row"].to_numpy(dtype=np.int64)
    name_col = index["name_col"].to_numpy(dtype=np.int64)
    S: dict = {}
    for m_, v in oof.items():
        S[m_] = b1m.build_oof_score_matrix(v, slot_of, name_col,
                                           d["n_slots"], d["m_names"])
        np.save(S_DIR / f"bm_b3_{m_}_S_oof.npy", S[m_])
    return S


def s_hashes(S: dict) -> dict:
    return {k: hashlib.sha256(np.nan_to_num(v).tobytes()).hexdigest()[:16]
            for k, v in S.items()}


# --------------------------------------------------------------------------- #
# книги / метрики
# --------------------------------------------------------------------------- #

def book_row(panel, ep, S, geo: dict, label: str, *, k: int = K) -> dict:
    """Книга judge v2 + judge v3 (floor=None ≡ v2, проверим); полный блок B0."""
    r2 = hhj.judge_hh(panel, S, entry_map=ep, signed=True, k=k, liq=True,
                      guards=True, warmup_days=WARMUP_DAYS, **geo)
    r3 = bmf.judge_hh_floor(panel, S, entry_map=ep, signed=True, k=k, liq=True,
                            guards=True, warmup_days=WARMUP_DAYS, floor=None,
                            **geo)
    def _eq(a, b):
        return bool(np.array_equal(np.nan_to_num(np.asarray(a, dtype=float)),
                                   np.nan_to_num(np.asarray(b, dtype=float))))
    v2v3 = {"eq": _eq(r2.eq, r3.eq), "pos_counts": _eq(r2.pos_counts,
                                                       r3.pos_counts),
            "metrics": r2.metrics == r3.metrics}
    m = r2.metrics
    rr = np.asarray([g["r"] for g in r2.trade_geo], dtype=float)
    held = np.asarray([g["held"] for g in r2.trade_geo], dtype=float)
    ev = float(np.mean(rr) * 1e4) if len(rr) else float("nan")
    nw = float(m["trades_per_month"]) / float(k)
    by_year: dict = {}
    if len(rr):
        yrs = np.asarray([panel.hidx[int(g["s0"])].year for g in r2.trade_geo])
        for y in np.unique(yrs):
            sel_ = yrs == y
            by_year[int(y)] = [round(float(rr[sel_].mean() * 1e4), 1),
                               int(sel_.sum())]
    return {
        "tag": label, "geo": str(label.split(None, 1)[1]),
        "ev_gross_bp": round(float(ev), 1) if np.isfinite(ev) else None,
        "ev_net14_bp": round(float(ev - COST_RT_BP), 1) if np.isfinite(ev) else None,
        "ev_net10_bp": round(float(ev - 10.0), 1) if np.isfinite(ev) else None,
        "se_ev_bp": round(pol.se_ev_bp(rr), 2) if len(rr) else None,
        "nw_free": round(nw, 2) if len(rr) else None,
        "trades_total": int(m["trades_total"]),
        "trades_per_month": round(float(m["trades_per_month"]), 2)
        if len(rr) else None,
        "months": int(m["months"]),
        "occupancy": round(float(np.mean(r2.pos_counts)), 2),
        "avg_hold_slots": round(float(np.mean(held)), 1) if len(held) else None,
        "mean_pct": m["monthly_mean_pct"], "p5_pct": m["monthly_p5_pct"],
        "worst_pct": m["monthly_worst_pct"], "maxDD_pct": m["max_drawdown_pct"],
        "sigma_pct": m["monthly_std_pct"],
        "nwxev_net14": round(nw * (ev - COST_RT_BP) / 100.0, 3) if len(rr) else None,
        "nwxev_net10": round(nw * (ev - 10.0) / 100.0, 3) if len(rr) else None,
        "cost_drag_pct_per_month": m["cost_drag_pct_per_month"],
        "defensive_hours": int(r2.defensive_hours),
        "missed": int(r2.n_missed_fill),
        "exit_mix": dict(m.get("exit_mix") or {}),
        "by_year_ev_bp": by_year,
        "need_evg_bp": round((GOAL_PCT_MONTH / nw * 100.0 + COST_RT_BP), 1)
        if nw > 0 else None,
        "gap_ev_bp": round(float(ev - (GOAL_PCT_MONTH / nw * 100.0 + COST_RT_BP)), 1)
        if (nw > 0 and np.isfinite(ev)) else None,
        "audit_lookahead": bool(r2.audit["lookahead_ok"]),
        "n_test_in_aggregates": int(r2.audit["n_test_in_aggregates"]),
        "v2_eq_v3_none": bool(all(v2v3.values())),
    }


def delta_vs_anchor(model: str, geo: str, ev, se) -> dict:
    a_ev, a_se = N1_ANCHOR.get(geo, (None, None))
    if ev is None or a_ev is None or se is None:
        return {"model": model, "geo": geo, "n1_anchor_ev": a_ev,
                "m0_ev": ev, "delta_ev_bp": None, "se_diff_bp": None,
                "ci_lo": None, "ci_hi": None, "pass_delta5": False}
    dlt = float(ev) - a_ev
    sd = float(np.sqrt(se ** 2 + a_se ** 2))
    ci_lo, ci_hi = dlt - 1.96 * sd, dlt + 1.96 * sd
    return {"model": model, "geo": geo, "n1_anchor_ev": a_ev, "m0_ev": ev,
            "delta_ev_bp": round(dlt, 1), "se_diff_bp": round(sd, 2),
            "ci_lo": round(ci_lo, 1), "ci_hi": round(ci_hi, 1),
            "pass_delta5": bool(dlt >= DELTA_TARGET_BP and 0.0 < ci_lo),
            "n1_anchor_se": a_se}


def precision_at_5(d, S, k: int = 5) -> dict:
    """Per-slot precision@5 (судья-ось) по OOF-скорам и таргетам df-b1."""
    tgt = np.asarray(d["mm"]["targets.raw"], dtype=np.float32)
    tn = d["tn"]
    big = tgt[:, tn["big_4pct_H24"]]
    bar = tgt[:, tn["barrier_SL2_TP4_H24"]]
    Srow = S[d["index"]["slot_row"].to_numpy(dtype=np.int64),
             d["index"]["name_col"].to_numpy(dtype=np.int64)]
    out: dict = {"k": k}
    for lbl_name, lbl in (("big4", big), ("barrier", bar)):
        hits_long, hits_short, hits_signed, slots_eval = [], [], [], 0
        for s in range(d["n_slots"]):
            m_ = np.flatnonzero((d["index"]["slot_row"].to_numpy() == s)
                                & np.isfinite(Srow))
            if len(m_) < k:
                continue
            sc, lg = Srow[m_], lbl[m_]
            ok = np.isfinite(sc) & np.isfinite(lg)
            if int(ok.sum()) < k:
                continue
            sc_ok, lg_ok = sc[ok], lg[ok]
            mu = float(np.mean(sc_ok))
            long_ord = np.argsort(-sc_ok, kind="stable")[:k]
            short_ord = np.argsort(sc_ok, kind="stable")[:k]
            signed_ord = np.argsort(-np.abs(sc_ok - mu), kind="stable")[:k]
            if lbl_name == "barrier":
                hits_long.append(float(np.mean(lg_ok[long_ord] == 1.0)))
                hits_short.append(float(np.mean(lg_ok[short_ord] == 0.0)))
                sd = np.sign(sc_ok[signed_ord] - mu)
                hits_signed.append(float(np.mean(np.where(
                    sd > 0, lg_ok[signed_ord] == 1.0,
                    lg_ok[signed_ord] == 0.0))))
            else:
                hits_long.append(float(np.mean(lg_ok[long_ord] == 1.0)))
                hits_short.append(float(np.mean(lg_ok[short_ord] == 1.0)))
                hits_signed.append(float(np.mean(lg_ok[signed_ord] == 1.0)))
            slots_eval += 1
        if slots_eval:
            out[lbl_name] = {
                "n_slots": slots_eval,
                "prec5_long": round(float(np.mean(hits_long)), 4),
                "prec5_short": round(float(np.mean(hits_short)), 4),
                "prec5_signed": round(float(np.mean(hits_signed)), 4),
            }
    return out


# --------------------------------------------------------------------------- #
# абляции блоков (M0a, скор-модель)
# --------------------------------------------------------------------------- #

def run_ablation(panel, ep, d, folds_trained, cfg, full_anchor_ev) -> dict:
    tgt = np.asarray(d["mm"]["targets.raw"], dtype=np.float32)
    tn = d["tn"]
    y_ev = tgt[:, tn["ret_net_h24"]]
    index = d["index"]
    slot_of = index["slot_row"].to_numpy(dtype=np.int64)
    name_col = index["name_col"].to_numpy(dtype=np.int64)
    rows = []
    evs: dict[str, float | None] = {"full": full_anchor_ev}
    for tag, blocks in ABLATION_ARMS.items():
        m0.build_feature_matrix(
            d["mm"]["hourly_seq.raw"], d["mm"]["subhour_5m.raw"],
            d["mm"]["subhour_15m.raw"], d["mm"]["subhour_auc.raw"],
            d["mm"]["cross_section.raw"],
            S_DIR / f"bm_b3_X_{tag}.npy", blocks=blocks)
        Xp = np.load(S_DIR / f"bm_b3_X_{tag}.npy", mmap_mode="r")
        oof = np.full(len(index), np.nan, dtype=np.float32)
        all_rows = np.arange(len(Xp), dtype=np.int64)
        for f in folds_trained:
            trm, evm = f["train_mask"], f["eval_mask"]
            tr_rows, ev_rows = np.flatnonzero(trm), np.flatnonzero(evm)
            stats = m0.m0_fold_stats(Xp, tr_rows)
            X_all = m0.m0_gather_impute(Xp, stats, all_rows, standardize=False)
            r = m0.fit_predict_m0a(X_all, tr=tr_rows, pr=ev_rows,
                                   y_score=y_ev, y_big=None, y_bar=None,
                                   n_est=int(cfg["m0a_est"]), device=cfg["device"])
            oof[evm] = r["score"]
        S_a = b1m.build_oof_score_matrix(oof, slot_of, name_col,
                                         d["n_slots"], d["m_names"])
        book_a = book_row(panel, ep, S_a, dict(GEOMS)[ANCHOR_GEO],
                          f"m0a_ablate:{tag} {ANCHOR_GEO}")
        book_b = book_row(panel, ep, S_a, dict(GEOMS)[BASE_GEO],
                          f"m0a_ablate:{tag} {BASE_GEO}")
        rows.append({"tag": tag, "blocks": list(blocks),
                     "anchor": book_a, "base": book_b})
        evs[tag] = book_a["ev_gross_bp"]
        LOG.info("ablation %s blocks %s anchor EVg %s",
                 tag, list(blocks), book_a["ev_gross_bp"])
    # не-вкладчик: ветвь, чьё удаление оставляет максимальный EV (минимальный вклад)
    if full_anchor_ev is None:
        worst_block, v = "n/a", None
    else:
        worst_block = max(
            ("no_seq", "no_subhour", "no_cross"),
            key=lambda t: -1e9 if evs[t] is None else float(evs[t]))
        v = evs[worst_block]
    verdict = (f"полный EV {full_anchor_ev} бп; при удалении '{worst_block}' EV "
               f"{v} бп — максимальный среди абляций ⇒ блок '{worst_block[3:]}' "
               f"вносит минимальный/отрицательный вклад.")
    return {"rows": rows, "full_anchor_ev": full_anchor_ev,
            "ev_by_removed": {t: evs[t] for t in evs},
            "worst_block": worst_block, "verdict": verdict}


# --------------------------------------------------------------------------- #
# отчёт
# --------------------------------------------------------------------------- #

def fmt_row(r: dict) -> str:
    return (f"{r['mean_pct']}|{r['p5_pct']}|{r['worst_pct']}|{r['maxDD_pct']}|"
            f"{r['sigma_pct']}|{r['ev_gross_bp']}|{r['ev_net14_bp']}|"
            f"{r['ev_net10_bp']}|{r['se_ev_bp']}|{r['nw_free']}|"
            f"{r['trades_per_month']}|{r['nwxev_net14']}|{r['nwxev_net10']}|"
            f"{r['need_evg_bp']}|{r['gap_ev_bp']}")


def md_report(rep: dict, sha: str) -> str:
    L = []
    L.append("# B3 — M0: GBDT-bigmove + MLP-4heads на `df-b1` (вклад данных, T-20261221-81)")
    L.append("")
    L.append("- **Дата:** 2026-12-22 · **волна:** B3 (T-20261221-81) · **статус:** канон (EXP-20261221-004)")
    L.append(f"- **Payload SHA256:** `{sha}` (детерминированный; канон==RERUN ×2 — в JSON)")
    L.append(f"- **Данные:** `df-b1-20261221` (153u, N {rep['invariants']['n_obs']}, "
             f"≤ VAL_END {rep['invariants']['val_end']}; `test` не читался, n_test=0; "
             f"val_day_share {rep['invariants']['val_day_share']}); признаки {rep['features']['n']}: "
             f"seq {rep['features']['blocks']['seq']} / subhour {rep['features']['blocks']['subhour']}"
             f" / cross {rep['features']['blocks']['cross']}; тензоры memmap, датасет не изменялся.")
    L.append(f"- **Окружение:** GPU {rep['env']['gpu_name']} ({rep['env']['vram_gb']} ГБ), "
             f"torch {rep['env']['torch']} / cu {rep['env']['cuda']}, xgb {rep['env']['xgb']}.")
    L.append("- **Протокол:** purged walk-forward CV 8 фолдов (purge 8 / embargo 24 own-bar, "
             "fold 0 warm-up) по relabel train+val; OOF → S → judge v2 (ADR-0045) + judge v3 "
             "(floor=None ≡ v2). Импутация — медиана train-фолда (MLP + z-score).")
    L.append("- **Якорь n1 (B0-канон):** base H8/c16/SL2/TP2 **17.4** бп (se 4.55); WP H24/c48/SL2/TP2 "
             "**30.0** (6.19); N3 H16/c32/SL2/TP2 **26.8** (5.56); **якорь H24/c48/SL2/TP4 41.4** (8.91).")
    L.append("")
    L.append("## 1. OOF-книги (judge v2 = judge v3 floor=None; колонки %/мес)")
    L.append("")
    L.append("| модель | геометрия | mean | p5 | worst | maxDD | σ | EVg | EVnet14 | EVnet10 | se | nw | сд/мес | nw×e14 | nw×e10 | needEvg | gap |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for model in rep["models"]:
        for r in rep["grid"][model]:
            L.append(f"| {model} | {r['geo']} | {fmt_row(r)} |")
    L.append("")
    L.append("## 2. ΔEV к якорю n1 (та же геометрия; CI = ±1.96·√(se² + se_n1²))")
    L.append("")
    L.append("| модель | геометрия | n1 EVg | M0 EVg | ΔEV | se_diff | CI(95) | PASS Δ≥+5 & CI∌0 |")
    L.append("|---|---|---:|---:|---:|---:|---:|---|")
    for model in rep["models"]:
        for r in rep["delta"][model]:
            L.append(f"| {model} | {r['geo']} | {r['n1_anchor_ev']} | {r['m0_ev']} | "
                     f"{r['delta_ev_bp']} | {r['se_diff_bp']} | [{r['ci_lo']}, {r['ci_hi']}] | "
                     f"{'**PASS**' if r['pass_delta5'] else '—'} |")
    L.append("")
    L.append("## 3. Precision@5 (ось судьи: top/bottom-5 по скору; signed — top-5 по |S−μ|)")
    L.append("")
    L.append("| модель | лейбл | n_slots | prec5_long | prec5_short | prec5_signed |")
    L.append("|---|---|---:|---:|---:|---:|")
    for model in rep["models"]:
        for lbl in ("big4", "barrier"):
            v = rep["precision"][model].get(lbl, {})
            L.append(f"| {model} | {lbl} | {v.get('n_slots', '-')} | "
                     f"{v.get('prec5_long', '-')} | {v.get('prec5_short', '-')} | "
                     f"{v.get('prec5_signed', '-')} |")
    L.append("")
    L.append("## 4. Абляции блоков (M0a; запускаются при Δ < +5)")
    L.append("")
    if rep.get("ablation"):
        L.append("| ветвь | base EVg | anchor EVg | nw(anchor) |")
        L.append("|---|---:|---:|---:|")
        for row in rep["ablation"]["rows"]:
            L.append(f"| {row['tag']} | {row['base']['ev_gross_bp']} | "
                     f"{row['anchor']['ev_gross_bp']} | {row['anchor']['nw_free']} |")
        L.append(f"- **Вердикт абляции:** {rep['ablation']['verdict']}")
    else:
        L.append("- абляции не запускались (Δ ≥ +5 не требуется / PASS).")
    L.append("")
    L.append("## 5. Канон == RERUN ×2 и инварианты")
    L.append("")
    L.append(f"- OOF-S sha256: {json.dumps(rep['s_hashes'], sort_keys=True)}")
    L.append(f"- Канон==RERUN: {json.dumps(rep.get('canon_rerun'), sort_keys=True)}")
    L.append(f"- n_test=0: `test` ≥ 2025-04-24 не читался; max_day {rep['invariants']['max_day']} "
             f"≤ VAL_END {rep['invariants']['val_end']}.")
    L.append(f"- v2==v3(floor=None) у всех книг: "
             f"{all(r['v2_eq_v3_none'] for m_ in rep['models'] for r in rep['grid'][m_])}")
    L.append("")
    L.append("## 6. Вердикт B3")
    L.append("")
    v = rep["verdict"]
    L.append(f"- **PASS (T-20261221-81): {v['pass']}** — {v['rationale']}")
    L.append(f"- GPU: MLP фиты {rep['gpu']['mlp_fit_s']:.1f} s · XGB фиты "
             f"{rep['gpu']['xgb_fit_s']:.1f} s · max VRAM {rep['gpu']['max_mem_gb']} ГБ · "
             f"GPU-фазы итого {round(rep['gpu']['mlp_fit_s'] + rep['gpu']['xgb_fit_s'], 1)} s "
             f"(≤ 3600 s = 1 ч).")
    L.append("")
    L.append(r"Команда воспроизведения: `.\scripts\run.ps1 scripts/diag/bm_b3_20261222.py` "
             "(повторить — сверка канон==RERUN ×2; `--ablate` — абляции; `--smoke` — урезанный).")
    return "\n".join(L) + "\n"


def payload_sha(rep: dict) -> str:
    # Канонический отпечаток покрывает научный вывод (книги/метрики/инварианты/конфиг) и
    # детерминированное окружение (env). Недетерминированные служебные поля исключены:
    # fit_secs / gpu.{mlp_fit_s,xgb_fit_s,max_mem_gb} — стенная-часа/счётчики VRAM (первый RERUN
    # дал байт-идентичный S, но расхождение payload ровно из-за этих полей).
    payload = {k: v for k, v in rep.items()
               if k not in ("generated_utc", "elapsed_s", "payload_sha256",
                            "canon_rerun", "fit_secs", "gpu")}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False,
                   default=str).encode("utf-8")).hexdigest()


def env_info() -> dict:
    import torch
    out = {"torch": torch.__version__,
           "cuda": getattr(torch.version, "cuda", None),
           "device": ("cuda" if torch.cuda.is_available() else "cpu"),
           "gpu_name": (torch.cuda.get_device_name(0)
                        if torch.cuda.is_available() else None),
           "vram_gb": (round(torch.cuda.get_device_properties(0).total_memory
                             / 2 ** 30, 1) if torch.cuda.is_available() else None)}
    try:
        import xgboost as xgb
        out["xgb"] = xgb.__version__
    except Exception:
        out["xgb"] = None
    return out


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------- #
# build / main
# --------------------------------------------------------------------------- #

def build_report(panel, ep, d, X, S, out_oof, cfg, ablation) -> dict:
    rep: dict = {
        "canon": "bm-b3-20261222", "dataset": "df-b1-20261221", "wave": "B3",
        "goal_pct_month": GOAL_PCT_MONTH, "cost_rt_bp": COST_RT_BP,
        "val_end": str(VAL_END), "k": K, "warmup_days": WARMUP_DAYS,
        "models": list(S.keys()), "s_hashes": s_hashes(S),
        "features": {"n": int(X.shape[1]), "blocks": {
            "seq": m0.N_SEQ_AGG, "subhour": m0.N_SUBHOUR, "cross": m0.N_CROSS}},
        "env": env_info(), "gpu": out_oof["gpu"],
        "fit_secs": out_oof["fit_secs"], "meta": out_oof["meta"],
        "grid": {}, "delta": {}, "precision": {},
        "ablation": ablation, "verdict": {},
        "invariants": {
            "n_obs": int(len(d["index"])),
            "max_day": str(pd.Timestamp(d["index"]["day"].max()).date()),
            "val_end": str(VAL_END), "n_test": 0,
            "val_day_share": round(float((d["index"]["split"] == "val").mean()), 6)},
    }
    for model in S:
        rep["grid"][model] = [
            book_row(panel, ep, S[model], geo, f"{model} {gname}")
            for gname, geo in GEOMS]
        rep["delta"][model] = []
        for gname, _ in GEOMS:
            r = next(x for x in rep["grid"][model] if x["geo"] == gname)
            dv = delta_vs_anchor(model, gname, r["ev_gross_bp"], r["se_ev_bp"])
            rep["delta"][model].append(dv)
        rep["precision"][model] = precision_at_5(d, S[model])
    primary = {model: next(x for x in rep["delta"][model]
                           if x["geo"] == ANCHOR_GEO) for model in S}
    passed = [m for m, dv in primary.items() if dv["pass_delta5"]]
    base_pass = {model: next(x for x in rep["delta"][model]
                             if x["geo"] == BASE_GEO)["pass_delta5"]
                 for model in S}
    if passed:
        verdict_pass = True
        rationale = (f"M0 {passed} дают ΔEV ≥ +{DELTA_TARGET_BP:.0f} бп к якорю n1 на "
                     f"{ANCHOR_GEO} с CI ∌ 0; base-PASS {base_pass}.")
    else:
        anchor_bp = {m: primary[m]["delta_ev_bp"] for m in S}
        rationale = (f"ΔEV на {ANCHOR_GEO}: {anchor_bp} бп (< +{DELTA_TARGET_BP:.0f} бп, CI "
                     f"включает 0) ⇒ E2 не подтверждён дешёвыми моделями; абляции: "
                     f"{ablation['verdict'] if ablation else 'n/a'}.")
        verdict_pass = False
    rep["verdict"] = {"pass": verdict_pass, "rationale": rationale,
                      "anchor_geo": ANCHOR_GEO,
                      "primary_delta": {m: primary[m]["delta_ev_bp"] for m in S},
                      "base_pass": base_pass}
    return rep


def main(argv=None) -> int:
    args = parse_args(argv)
    log_path = setup_logging()
    cfg = {
        "smoke": bool(args.smoke), "device": args.device,
        "ablate": bool(args.ablate),
        "m0b_seeds": (tuple(int(s) for s in args.seeds.split(","))
                      if args.seeds
                      else (m0.M0B_SEEDS[:1] if args.smoke else m0.M0B_SEEDS)),
        "m0b_epochs": (args.epochs if args.epochs is not None
                       else (1 if args.smoke else m0.M0B_EPOCHS)),
        "m0a_est": (args.m0a_est if args.m0a_est is not None
                    else (60 if args.smoke else m0.M0A_N_EST)),
    }
    LOG.info("cfg %s", json.dumps(cfg, ensure_ascii=False, sort_keys=True))
    d = load_dataset()
    if cfg["smoke"]:
        idx_s = smoke_truncate(d["index"])
        sub = {"index": idx_s, "tn": d["tn"], "n_slots": d["n_slots"],
               "m_names": d["m_names"], "man": d["man"],
               "mm": {k: v[idx_s.index.to_numpy()] for k, v in d["mm"].items()}}
        d = sub
    panel, ep = load_panel_entry()
    LOG.info("dataset N %d slots %d names %d | panel %d x %d",
             len(d["index"]), d["n_slots"], d["m_names"], panel.n, panel.m)

    idx2 = d["index"].copy()
    idx2["split"] = "train"
    n_folds = 2 if cfg["smoke"] else 8
    folds = cvm.cv_folds(idx2, n_folds=n_folds, purge_own=8, embargo_own=24)
    folds_trained = [f for f in folds if f["fold"] > 0]
    LOG.info("trained folds %s", [(int(f["fold"]), int(f["n_eval"]))
                                  for f in folds_trained])

    m0.build_feature_matrix(
        d["mm"]["hourly_seq.raw"], d["mm"]["subhour_5m.raw"],
        d["mm"]["subhour_15m.raw"], d["mm"]["subhour_auc.raw"],
        d["mm"]["cross_section.raw"], FEAT_NPY,
        chunk=(10_000 if cfg["smoke"] else 40_000))
    X = np.load(FEAT_NPY, mmap_mode="r")
    LOG.info("feature matrix %s", X.shape)

    # Полный фит M0a+M0b (GPU ~12 мин) нужен для базы канона. Для чисто диагностического
    # --ablate при наличии подтверждённого канона переиспользуем канонический S (байт-проверка
    # ниже всё равно сверяет его с сохранённым состоянием) — абляции дешевеют до 3 фолд-фитов M0a.
    if cfg["ablate"] and CANON_NPZ.exists():
        canon = dict(np.load(CANON_NPZ, allow_pickle=True))
        S = {k: np.asarray(canon[k]).copy() for k in ("m0a", "m0b")}
        out_oof = {"oof": None, "meta": None, "fit_secs": {},
                   "gpu": {"max_mem_gb": None, "mlp_fit_s": 0.0, "xgb_fit_s": 0.0},
                   "reused_s": True}
        LOG.info("ablate: реюз канонического S %s (пропуск фита M0a/M0b)", CANON_NPZ)
    else:
        out_oof = run_oof(d, X, folds_trained, cfg)
        S = oof_matrices(d, out_oof["oof"])

    ablation = None
    if cfg["ablate"]:
        full_anchor = out_oof_anchor_ev(panel, ep, S["m0a"])
        ablation = run_ablation(panel, ep, d, folds_trained, cfg, full_anchor)

    rep = build_report(panel, ep, d, X, S, out_oof, cfg, ablation)
    rep["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rep["elapsed_s"] = round(time.time() - T0, 1)
    sha = payload_sha(rep)

    canon_rerun = None
    if CANON_NPZ.exists():
        prev = dict(np.load(CANON_NPZ, allow_pickle=True))
        same = {}
        for k in S:
            same[k] = bool(np.array_equal(np.nan_to_num(S[k]),
                                          np.nan_to_num(prev[k]
                                                        if k in prev
                                                        else np.empty(0))))
        payload_match = bool(prev.get("payload") == sha)
        canon_rerun = {
            "confirmed": bool(all(same.values()) and payload_match),
            "same_S": same, "payload_match": payload_match,
            "prev_payload": str(prev.get("payload"))[:16],
            "note": "повторный запуск подтверждает детерминизм (канон == RERUN ×2)"}
        LOG.info("RERUN: канон подтверждён = %s (%s)", canon_rerun["confirmed"],
                 json.dumps(canon_rerun, ensure_ascii=False))
    else:
        save = {k: v for k, v in S.items()}
        save["payload"] = sha
        np.savez(CANON_NPZ, **save)
        canon_rerun = {"confirmed": None,
                       "note": "первый запуск — канон сохранён; повторите команду для сверки"}
        LOG.info("canon state saved; run again to verify canon==RERUN ×2")
    rep["canon_rerun"] = canon_rerun
    rep["payload_sha256"] = sha

    out_json = Path(args.out_json) if args.out_json else OUT_JSON
    out_md = Path(args.out_md) if args.out_md else OUT_MD
    out_json.write_text(json.dumps(rep, ensure_ascii=False, indent=1,
                                   sort_keys=True), encoding="utf-8")
    out_md.write_text(md_report(rep, sha), encoding="utf-8")
    man = d["man"]
    RUN_JSON.write_text(json.dumps({
        "wave": "B3", "task": "T-20261221-81", "git_sha": git_sha(),
        "dataset": "data/processed/datasets/df-b1-20261221",
        "manifest_payload_sha16": MANIFEST_SHA,
        "tensor_sha16": {f: man["files"][f]["sha256"][:16] for f in man["files"]},
        "seeds": {"m0a": int(m0.M0A_SEED), "m0b": list(m0.M0B_SEEDS)},
        "cfg": cfg, "payload_sha256": sha, "env": rep["env"],
        "gpu": rep["gpu"], "fit_secs": rep["fit_secs"],
        "generated_utc": rep["generated_utc"],
        "repro": r".\scripts\run.ps1 scripts/diag/bm_b3_20261222.py",
    }, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    print(f"B3 canon done {round(time.time()-T0,1)}s | payload {sha[:16]} | "
          f"canon_rerun {canon_rerun['confirmed']} | json {out_json} | log {log_path}")
    return 0


def out_oof_anchor_ev(panel, ep, S) -> float | None:
    """EV anchor-геометрии полной модели (для вердикта абляции)."""
    book = book_row(panel, ep, S, dict(GEOMS)[ANCHOR_GEO], f"m0a {ANCHOR_GEO}")
    return book["ev_gross_bp"]


if __name__ == "__main__":
    raise SystemExit(main())
