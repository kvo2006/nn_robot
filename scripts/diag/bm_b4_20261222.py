"""B4 — canon-отчёт волны B4 (PLAN-20261221u «BIGMOVE-1H», T-20261221-75; EXP-20261221-005).
M1: кросс-секционный Transformer + M4: лёгкий GRU-энкодер на `df-b1` (пост B3, после M0 FAIL).

Измеряем вклад архитектуры sequence-моделей на данных `df-b1` на той же геометрии, что
якорь N1 (B0-канон) и M0/B3:

* **OOF** (протокол H2/df-h1 ровно как у якоря и B3): relabel train+val → train,
  purged walk-forward CV 8 фолдов (purge 8 / embargo 24 own-bar, fold 0 warm-up),
  OOF по фолдам 1..7; 5 сидов {7,11,15,19,23} усреднены; фикс. эпохи (M1 6 / M4 8,
  без early stop по eval — честный OOF); bf16 AMP; детерминизм (deterministic_torch,
  ручной GRU + маскированный attention, импутация/стандартизация без RNG);
  импутация — медиана train-фолда + z-score по train-фолду; ev-таргет z-нормирован
  по train-фолду; OOF-скор (ev-голова) → S-матрица (n_slots × m_names) →
  judge v2 + judge v3 (floor=None ≡ v2).
* **Модели:** **M1** (M1Crossformer): per-name ручной GRU d=96 по L=32 барам →
  inter-stock self-attention по именам слота (≤110 токенов + маркет-токен, 4 головы,
  блочная маска изолирует слоты) + 5m-CLS-внимание (36 токенов) + 15m/аукционы →
  fusion → головы magnitude/barrier/direction/ev.  **M4** (M4Gru): GRU d=64 по 32
  барам + sub-hour + конкатенация кросс-секционных рангов (cross ×31), БЕЗ
  inter-stock attention (ablation-by-construction, ≈×2.6 менее параметров).
* **Базис Δ (T-20261221-75):** лучшая строка M0/B3 — **M0b H24/c48/SL2/TP4 EVg 25.0**
  (se 11.67). **PASS:** ΔEV к M0b ≥ +3 бп с CI (CI включает 0 → вариант снимается и
  называется в отчёте).  Если ни M1, ни M4 не бьют M0 — архитектуры снимаются с
  числами, работают M0/GBDT, следующая волна B5 (M2/M5).
* **Абляции (--ablate):** M1 без inter-stock (no_interstock, аналог M4 по построению)
  / без sub-hour (no_subhour) / без cross-фич маркет-токена (no_cross) — реюз
  канонического S для полных M1/M4.
* **Метрики:** judge на 9 геометрий; базовая H8/c16/SL2/TP2 обязательна; EV_gross, se,
  nw_free, mean/p5/worst/maxDD/σ, by-year, precision@5; placebo ≥ 20 перм
  (b1m.placebo_ev_distribution, seed 20261222).
* **Канон==RERUN ×2:** payload = SHA256 отчёта минус
  `generated_utc/elapsed_s/payload_sha256`; повторный запуск сверяет S + payload.
* `test` (≥ 2025-04-24) НЕ читается: n_test=0, hard-cut VAL_END на каждое чтение.

Команда: ``.\\scripts\\run.ps1 scripts/diag/bm_b4_20261222.py`` (повторить — сверка
канон==RERUN ×2; ``--smoke`` — урезанный прогон; ``--ablate`` — абляции M1).
GPU ≤ 6 ч на волну (RULES 6; bf16, deterministic).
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
from nn_robot.models import bm_m1_crossformer as bm  # noqa: E402
from nn_robot.models import hh_b1_gbdr_rank as b1m  # noqa: E402
from nn_robot.signal import bm_floor_judge as bmf  # noqa: E402
from nn_robot.signal import hg_hourly_judge as hj  # noqa: E402
from nn_robot.signal import hh_harvest_judge as hhj  # noqa: E402
from nn_robot.signal import hh_h1_policy as pol  # noqa: E402
from nn_robot.signal.hg_portfolio_metrics import VAL_END  # noqa: E402

T0 = time.time()
LOG = logging.getLogger("bm_b4")

DS = ROOT / "data/processed/datasets/df-b1-20261221"
CACHE_H = ROOT / ".tmp" / "hg_hourly_300.parquet"
CACHE_E = ROOT / ".tmp" / "hg_hourly_entry_300.parquet"
OUT_JSON = ROOT / "reports" / "bm-b4-20261222.json"
OUT_MD = ROOT / "reports" / "bm-b4-20261222.md"
OUT_JSON_A = ROOT / "reports" / "bm-b4-20261222-ablate.json"
OUT_MD_A = ROOT / "reports" / "bm-b4-20261222-ablate.md"
RUN_JSON = ROOT / "reports" / "bm-b4-20261222.run.json"
RUN_JSON_A = ROOT / "reports" / "bm-b4-20261222-ablate.run.json"
CANON_NPZ = ROOT / ".tmp" / "bm_b4_canon_state.npz"
S_DIR = ROOT / ".tmp"
LOG_DIR = ROOT / "logs" / "b4"

COST_RT_BP = 14.5
GOAL_PCT_MONTH = 3.0
WARMUP_DAYS = 60
K = 5
MANIFEST_SHA = "a3df12aa3860"            # df-b1 immutable (B2 canon payload)
INDEX_SHA16 = "ede53c8b7bcbf10c"         # index.parquet (byte-copy df-h1)
PLACEBO_N = 40
PLACEBO_SEED = 20261222

# --- M0 baseline (B3 canon `53126cf`, judge v2 OOF): key -> (ev_gross_bp, se_ev_bp)
# M0b = MLP-4heads (best row), M0a = GBDT-bigmove.  Базис Δ для B4 (T-20261221-75).
M0B_ANCHOR = {
    "H8/c16/SL2/TP2": (6.2, 6.71),
    "H8/c16/SL2/TP3": (3.4, 7.91),
    "H8/c16/SL2/TP4": (24.8, 8.64),
    "H16/c32/SL2/TP2": (-0.4, 8.38),
    "H16/c32/SL2/TP3": (22.8, 9.87),
    "H24/c48/SL2/TP2": (2.6, 8.97),
    "H24/c48/SL2/TP3": (22.5, 10.42),
    "H24/c48/SL2/TP4": (25.0, 11.67),
    "H8/c16/SL1/TP4": (-15.3, 6.23),
}
ANCHOR_GEO = "H24/c48/SL2/TP4"
BASE_GEO = "H8/c16/SL2/TP2"
DELTA_TARGET_BP = 3.0                    # PASS порог T-20261221-75 (ΔEV к M0b)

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
ABLATION_ARMS = ("m1_no_interstock", "m1_no_subhour", "m1_no_cross")

# конфиги моделей (фрозен, пре-рег T-20261221-75)
MODEL_CFG = {
    "m1": dict(variant="m1", seeds=list(bm.SEEDS_B4), epochs=bm.M1_EPOCHS,
               batch=bm.M1_BATCH, lr=bm.M1_LR, wd=bm.M1_WD),
    "m4": dict(variant="m4", seeds=list(bm.SEEDS_B4), epochs=bm.M4_EPOCHS,
               batch=bm.M4_BATCH, lr=bm.M4_LR, wd=bm.M4_WD),
    "m1_no_interstock": dict(variant="m1_no_interstock", seeds=list(bm.SEEDS_B4),
                             epochs=bm.M1_EPOCHS, batch=bm.M1_BATCH,
                             lr=bm.M1_LR, wd=bm.M1_WD),
    "m1_no_subhour": dict(variant="m1_no_subhour", seeds=list(bm.SEEDS_B4),
                          epochs=bm.M1_EPOCHS, batch=bm.M1_BATCH,
                          lr=bm.M1_LR, wd=bm.M1_WD),
    "m1_no_cross": dict(variant="m1_no_cross", seeds=list(bm.SEEDS_B4),
                        epochs=bm.M1_EPOCHS, batch=bm.M1_BATCH,
                        lr=bm.M1_LR, wd=bm.M1_WD),
}
CANON_MODELS = ("m1", "m4")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="B4 canon: M1 crossformer + M4 GRU on df-b1")
    p.add_argument("--smoke", action="store_true", help="урезанный прогон")
    p.add_argument("--ablate", action="store_true",
                   help="запустить абляции M1 (no-interstock/subhour/cross)")
    p.add_argument("--device", default="gpu", help="'gpu' (fail-fast) | 'cpu' (smoke)")
    p.add_argument("--seeds", default=None, help="seeds override (comma-list)")
    p.add_argument("--epochs", type=int, default=None, help="epochs override (both)")
    p.add_argument("--placebo", type=int, default=PLACEBO_N,
                   help="N бук-перестановок placebo (>=20)")
    p.add_argument("--out-json", default=None)
    p.add_argument("--out-md", default=None)
    return p.parse_args(argv)


def setup_logging() -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    pth = LOG_DIR / "B4_HARNESS.log"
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
# OOF (sequence models)
# --------------------------------------------------------------------------- #

def run_oof_sequence(d, folds_trained, cfg, models: tuple[str, ...]) -> dict:
    """OOF-скор M1/M4 (или M1-абляций) на фолдах 1..7 (протокол H2/B3).

    Per-fold: импутация/стандартизация = train-фолд (детерминированная подвыборка
    ``bm.input_stats``); ev-таргет z-нормирован по train-фолду; усреднение 5 сидов.
    """
    index = d["index"]
    slot_of = index["slot_row"].to_numpy(dtype=np.int64)
    tgt = np.asarray(d["mm"]["targets.raw"], dtype=np.float32)
    tn = d["tn"]
    y_ev_raw = tgt[:, tn["ret_net_h24"]]
    y_bar = tgt[:, tn["barrier_SL2_TP4_H24"]].astype(np.float32)
    y_mag = np.column_stack([tgt[:, tn[f"big_{p}pct_H24"]] for p in (2, 4, 6, 8)]
                            ).astype(np.float32)
    y_dir = bm._direction_target(tgt[:, tn["dir_h24"]])
    n = len(index)
    oof = {m: np.full(n, np.nan, dtype=np.float32) for m in models}
    fit_secs: dict = {m: 0.0 for m in models}
    meta: dict = {}
    gpu = {"max_mem_gb": None}
    for f in folds_trained:
        trm, evm = f["train_mask"], f["eval_mask"]
        tr_rows, ev_rows = np.flatnonzero(trm), np.flatnonzero(evm)
        stats = bm.input_stats(d["mm"], tr_rows, stride=bm.STRIDE)
        for model in models:
            c = cfg["model_cfg"][model]
            seeds = list(c["seeds"]) if not cfg["smoke"] else list(c["seeds"])[:1]
            epochs = 1 if cfg["smoke"] else int(c["epochs"])
            y_z, mu, sg = bm._zscore_ev(y_ev_raw, tr_rows)
            yy = {"ev": y_z, "barrier": y_bar, "magnitude": y_mag, "direction": y_dir}
            acc = np.zeros(len(ev_rows), dtype=np.float64)
            t1 = time.time()
            for seed in seeds:
                r = bm.fit_predict_sequence(
                    d["mm"], stats, variant=c["variant"], tr=tr_rows, pr=ev_rows,
                    y=yy, slot_of=slot_of, seed=int(seed), device=cfg["device"],
                    n_epochs=epochs, batch_rows=int(c["batch"]),
                    lr=c["lr"], wd=c["wd"])
                acc += np.asarray(r["score"], dtype=np.float64)
            oof[model][evm] = acc / len(seeds)
            fit_secs[model] += time.time() - t1
            meta.setdefault(model, {"variant": c["variant"], "seeds": seeds,
                                    "epochs": epochs, "batch": c["batch"],
                                    "lr": c["lr"], "wd": c["wd"]})
        LOG.info("fold %d done | %s", int(f["fold"]),
                 {m: int(np.isfinite(oof[m]).sum()) for m in oof})
    if cfg["device"] in ("gpu", "cuda"):
        import torch
        gpu["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    return {"oof": oof, "meta": meta, "fit_secs": fit_secs, "gpu": gpu}


def oof_matrices(d, out_oof: dict) -> dict:
    index = d["index"]
    slot_of = index["slot_row"].to_numpy(dtype=np.int64)
    name_col = index["name_col"].to_numpy(dtype=np.int64)
    S: dict = {}
    for m_, v in out_oof["oof"].items():
        S[m_] = b1m.build_oof_score_matrix(v, slot_of, name_col,
                                           d["n_slots"], d["m_names"])
        np.save(S_DIR / f"bm_b4_{m_}_S_oof.npy", S[m_])
    return S


def s_hashes(S: dict) -> dict:
    return {k: hashlib.sha256(np.nan_to_num(v).tobytes()).hexdigest()[:16]
            for k, v in S.items()}


# --------------------------------------------------------------------------- #
# книги / метрики
# --------------------------------------------------------------------------- #

def book_row(panel, ep, S, geo: dict, label: str, *, k: int = K) -> dict:
    """Книга judge v2 + judge v3 (floor=None ≡ v2); полный блок B0."""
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


def delta_vs_m0(model: str, geo: str, ev, se) -> dict:
    """ΔEV к M0b (B3-канон; базис T-20261221-75).  CI = ±1.96·√(se² + se_m0b²)."""
    m_ev, m_se = M0B_ANCHOR.get(geo, (None, None))
    if ev is None or m_ev is None or se is None:
        return {"model": model, "geo": geo, "m0b_ev": m_ev, "b4_ev": ev,
                "delta_ev_bp": None, "se_diff_bp": None,
                "ci_lo": None, "ci_hi": None, "pass_delta3": False}
    dlt = float(ev) - float(m_ev)
    sd = float(np.sqrt(se ** 2 + m_se ** 2))
    ci_lo, ci_hi = dlt - 1.96 * sd, dlt + 1.96 * sd
    return {"model": model, "geo": geo, "m0b_ev": float(m_ev), "b4_ev": float(ev),
            "delta_ev_bp": round(dlt, 1), "se_diff_bp": round(sd, 2),
            "ci_lo": round(ci_lo, 1), "ci_hi": round(ci_hi, 1),
            "pass_delta3": bool(dlt >= DELTA_TARGET_BP and 0.0 < ci_lo),
            "m0b_se": float(m_se)}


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


def section_placebo(panel, ep, S, n_perms: int, geo: dict) -> dict:
    """Бук-плацебо для EV anchor-геометрии (b1m.placebo_ev_distribution, seed дет.)."""
    def judge_ev_bp(Sp, **kw):
        r = hhj.judge_hh(panel, Sp, entry_map=ep, signed=True, k=K, liq=True,
                         guards=True, warmup_days=WARMUP_DAYS, **kw)
        rr = np.asarray([g["r"] for g in r.trade_geo], dtype=float)
        return float(np.mean(rr) * 1e4) if len(rr) else float("nan")
    return b1m.placebo_ev_distribution(judge_ev_bp, S, n_perms, PLACEBO_SEED,
                                       **dict(geo))


# --------------------------------------------------------------------------- #
# абляции M1
# --------------------------------------------------------------------------- #

def run_ablation(panel, ep, d, folds_trained, cfg, full_m1_anchor_ev) -> dict:
    rows = []
    evs: dict[str, float | None] = {"full": full_m1_anchor_ev}
    for tag in ABLATION_ARMS:
        o = run_oof_sequence(d, folds_trained, cfg, (tag,))
        S_a_full = oof_matrices(d, o)[tag]
        book_a = book_row(panel, ep, S_a_full, dict(GEOMS)[ANCHOR_GEO],
                          f"m1_ablate:{tag} {ANCHOR_GEO}")
        book_b = book_row(panel, ep, S_a_full, dict(GEOMS)[BASE_GEO],
                          f"m1_ablate:{tag} {BASE_GEO}")
        rows.append({"tag": tag, "anchor": book_a, "base": book_b,
                     "fit_s": round(o["fit_secs"][tag], 1)})
        evs[tag] = book_a["ev_gross_bp"]
        LOG.info("ablation %s anchor EVg %s (fit %.1fs)",
                 tag, book_a["ev_gross_bp"], o["fit_secs"][tag])
    if full_m1_anchor_ev is None:
        worst_block, v = "n/a", None
    else:
        worst_block = max(ABLATION_ARMS,
                          key=lambda t: -1e9 if evs[t] is None else float(evs[t]))
        v = evs[worst_block]
    verdict = (f"полный M1 {full_m1_anchor_ev} бп; при удалении '{worst_block}' EV "
               f"{v} бп — максимальный среди абляций ⇒ блок "
               f"'{worst_block[3:].replace('_','-')}' вносит минимальный/отрицательный "
               f"вклад; no_interstock ≈ M4-подобный без кросс-конкатенации.")
    return {"rows": rows, "full_anchor_ev": full_m1_anchor_ev,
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
    L.append("# B4 — M1: кросс-секционный Transformer + M4: лёгкий GRU на `df-b1` "
             "(T-20261221-75)")
    L.append("")
    L.append("- **Дата:** 2026-12-22 · **волна:** B4 (T-20261221-75) · **статус:** "
             "канон (EXP-20261221-005)")
    L.append(f"- **Payload SHA256:** `{sha}` (детерминированный; канон==RERUN ×2 — в JSON)")
    L.append(f"- **Данные:** `df-b1-20261221` (153u, N {rep['invariants']['n_obs']}, "
             f"≤ VAL_END {rep['invariants']['val_end']}; `test` не читался, n_test=0; "
             f"val_day_share {rep['invariants']['val_day_share']}); признаки: "
             f"seq {rep['features']['blocks']['seq']} (L={rep['features']['blocks']['seq_len']}) / "
             f"subhour "
             f"({rep['features']['blocks']['sub5_len']}×{rep['features']['blocks']['sub5']} "
             f"+ {rep['features']['blocks']['sub15_len']}×{rep['features']['blocks']['sub15']}"
             f" + auc {rep['features']['blocks']['auc']}) / "
             f"cross {rep['features']['blocks']['cross']}; тензоры memmap, датасет не изменялся.")
    L.append(f"- **Окружение:** GPU {rep['env']['gpu_name']} ({rep['env']['vram_gb']} ГБ), "
             f"torch {rep['env']['torch']} / cu {rep['env']['cuda']}.")
    L.append("- **Протокол:** purged walk-forward CV 8 фолдов (purge 8 / embargo 24 own-bar, "
             "fold 0 warm-up) по relabel train+val; 5 сидов усреднены; фикс. эпохи (M1 6 / M4 8, "
             "без early stop по eval); bf16 AMP; импутация — медиана train-фолда + z-score "
             "(ev-таргет z-нормирован по train-фолду); OOF → S → judge v2 (ADR-0045) + judge v3 "
             "(floor=None ≡ v2). Пороги/`tp_mult` — 9 фрозен-геометрий (та же сетка B0/B3), "
             "без подгонки.")
    L.append("- **Базис Δ (T-20261221-75):** M0b (B3-канон) на якоре H24/c48/SL2/TP4 "
             f"**{rep['verdict']['m0b_anchor_ev']}** бп (se {rep['verdict']['m0b_anchor_se']}); "
             "base H8/c16/SL2/TP2 **6.2** (6.71). **PASS: ΔEV ≥ +3 бп с CI ∌ 0.**")
    L.append("")
    L.append("## 1. OOF-книги (judge v2 = judge v3 floor=None; колонки %/мес)")
    L.append("")
    L.append("| модель | геометрия | mean | p5 | worst | maxDD | σ | EVg | EVnet14 | EVnet10 | se | nw | сд/мес | nw×e14 | nw×e10 | needEvg | gap |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for model in rep["models"]:
        for r in rep["grid"][model]:
            L.append(f"| {model} | {r['geo']} | {fmt_row(r)} |")
    L.append("")
    L.append("## 2. ΔEV к M0b (B3; та же геометрия; CI = ±1.96·√(se² + se_m0b²))")
    L.append("")
    L.append("| модель | геометрия | M0b EVg | B4 EVg | ΔEV | se_diff | CI(95) | PASS Δ≥+3 & CI∌0 |")
    L.append("|---|---|---:|---:|---:|---:|---:|---|")
    for model in rep["models"]:
        for r in rep["delta"][model]:
            L.append(f"| {model} | {r['geo']} | {r['m0b_ev']} | {r['b4_ev']} | "
                     f"{r['delta_ev_bp']} | {r['se_diff_bp']} | [{r['ci_lo']}, {r['ci_hi']}] | "
                     f"{'**PASS**' if r['pass_delta3'] else '—'} |")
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
    L.append("## 4. Placebo (бук-перестановки внутри слота; anchor-геометрия)")
    L.append("")
    L.append("| модель | real EVg | p_value | n_perms |")
    L.append("|---|---:|---:|---:|")
    for model in rep["models"]:
        pb = rep["placebo"].get(model, {})
        L.append(f"| {model} | {pb.get('real_ev_bp', '-')} | {pb.get('p_value', '-')} | "
                 f"{pb.get('n_perms', '-')} |")
    L.append("")
    L.append("## 5. Абляции M1 (--ablate; реюз канонического S для full)")
    L.append("")
    if rep.get("ablation"):
        L.append("| ветвь | base EVg | anchor EVg | nw(anchor) | fit_s |")
        L.append("|---|---:|---:|---:|---:|")
        for row in rep["ablation"]["rows"]:
            L.append(f"| {row['tag']} | {row['base']['ev_gross_bp']} | "
                     f"{row['anchor']['ev_gross_bp']} | {row['anchor']['nw_free']} | "
                     f"{row['fit_s']} |")
        L.append(f"- **Вердикт абляции:** {rep['ablation']['verdict']}")
    else:
        L.append("- абляции не запускались (Δ ≥ +3 / PASS).")
    L.append("")
    L.append("## 6. Канон == RERUN ×2 и инварианты")
    L.append("")
    L.append(f"- OOF-S sha256: {json.dumps(rep['s_hashes'], sort_keys=True)}")
    L.append(f"- Канон==RERUN: {json.dumps(rep.get('canon_rerun'), sort_keys=True)}")
    L.append(f"- n_test=0: `test` ≥ 2025-04-24 не читался; max_day {rep['invariants']['max_day']} "
             f"≤ VAL_END {rep['invariants']['val_end']}.")
    L.append(f"- v2==v3(floor=None) у всех книг: "
             f"{all(r['v2_eq_v3_none'] for m_ in rep['models'] for r in rep['grid'][m_])}")
    L.append("")
    L.append("## 7. Вердикт B4")
    L.append("")
    v = rep["verdict"]
    L.append(f"- **PASS (T-20261221-75): {v['pass']}** — {v['rationale']}")
    L.append(f"- GPU: фиты (M1 {rep['gpu']['m1_fit_s']:.0f} s · M4 {rep['gpu']['m4_fit_s']:.0f} s), "
             f"max VRAM {rep['gpu']['max_mem_gb']} ГБ · GPU-фазы итого "
             f"{round(rep['gpu']['m1_fit_s'] + rep['gpu']['m4_fit_s'], 1)} s "
             f"(≤ 21600 s = 6 ч).")
    L.append("")
    L.append(r"Команда воспроизведения: `.\scripts\run.ps1 scripts/diag/bm_b4_20261222.py` "
             "(повторить — сверка канон==RERUN ×2; `--ablate` — абляции M1; "
             "`--smoke` — урезанный).")
    return "\n".join(L) + "\n"


def payload_sha(rep: dict) -> str:
    # Канонический отпечаток — научный вывод + детерминированное окружение.
    # Недетерминированные служебные поля исключены (стенные часы / VRAM / fit_secs):
    # первый RERUN B3 дал байт-идентичный S, но расхождение payload ровно из них.
    payload = {k: v for k, v in rep.items()
               if k not in ("generated_utc", "elapsed_s", "payload_sha256",
                            "canon_rerun", "fit_secs", "gpu")}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False,
                   default=str).encode("utf-8")).hexdigest()


def env_info() -> dict:
    import torch
    return {"torch": torch.__version__,
            "cuda": getattr(torch.version, "cuda", None),
            "device": ("cuda" if torch.cuda.is_available() else "cpu"),
            "gpu_name": (torch.cuda.get_device_name(0)
                         if torch.cuda.is_available() else None),
            "vram_gb": (round(torch.cuda.get_device_properties(0).total_memory
                              / 2 ** 30, 1) if torch.cuda.is_available() else None)}


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------- #
# build / main
# --------------------------------------------------------------------------- #

def build_report(panel, ep, d, S, out_oof, cfg, ablation, placebo) -> dict:
    rep: dict = {
        "canon": "bm-b4-20261222", "dataset": "df-b1-20261221", "wave": "B4",
        "task": "T-20261221-75",
        "goal_pct_month": GOAL_PCT_MONTH, "cost_rt_bp": COST_RT_BP,
        "val_end": str(VAL_END), "k": K, "warmup_days": WARMUP_DAYS,
        "models": list(S.keys()), "s_hashes": s_hashes(S),
        "features": {"blocks": {
            "seq": bm.N_HOUR_FEAT, "sub5": bm.N_SUB5[1], "sub5_len": bm.N_SUB5[0],
            "sub15": bm.N_SUB15[1], "sub15_len": bm.N_SUB15[0], "auc": bm.N_AUC,
            "cross": bm.N_CROSS, "seq_len": bm.SEQ_LEN}},
        "env": env_info(), "gpu": out_oof["gpu"],
        "fit_secs": out_oof["fit_secs"], "meta": out_oof["meta"],
        "grid": {}, "delta": {}, "precision": {},
        "placebo": placebo, "ablation": ablation, "verdict": {},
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
            rep["delta"][model].append(
                delta_vs_m0(model, gname, r["ev_gross_bp"], r["se_ev_bp"]))
        rep["precision"][model] = precision_at_5(d, S[model])
    primary = {model: next(x for x in rep["delta"][model]
                           if x["geo"] == ANCHOR_GEO) for model in S}
    passed = [m for m, dv in primary.items() if dv["pass_delta3"]]
    base_pass = {model: next(x for x in rep["delta"][model]
                             if x["geo"] == BASE_GEO)["pass_delta3"]
                 for model in S}
    m0_ev, m0_se = M0B_ANCHOR.get(ANCHOR_GEO, (None, None))
    if passed:
        verdict_pass = True
        rationale = (f"M1/M4 {passed} дают ΔEV ≥ +{DELTA_TARGET_BP:.0f} бп к M0b на "
                     f"{ANCHOR_GEO} с CI ∌ 0; base-PASS {base_pass}.")
    else:
        anchor_bp = {m: primary[m]["delta_ev_bp"] for m in S}
        rationale = (f"ΔEV на {ANCHOR_GEO}: {anchor_bp} бп (< +{DELTA_TARGET_BP:.0f} бп "
                     f"или CI включает 0) ⇒ ни M1, ни M4 не бьют M0 (M0b 25.0) — "
                     f"архитектуры снимаются с числами, работают M0/GBDT; "
                     f"следующая волна B5 (M2/M5/M6).")
        verdict_pass = False
    rep["verdict"] = {"pass": verdict_pass, "rationale": rationale,
                      "anchor_geo": ANCHOR_GEO, "m0b_anchor_ev": m0_ev,
                      "m0b_anchor_se": m0_se,
                      "primary_delta": {m: primary[m]["delta_ev_bp"] for m in S},
                      "base_pass": base_pass}
    return rep


def write_outputs(rep, sha, out_json: Path, out_md: Path, cfg) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rep, ensure_ascii=False, indent=1,
                                   sort_keys=True), encoding="utf-8")
    out_md.write_text(md_report(rep, sha), encoding="utf-8")


def write_run_json(rep, sha, cfg, d, out_path: Path, *, used_canon: bool = False,
                   ablation_only: bool = False) -> None:
    man = d["man"]
    out_path.write_text(json.dumps({
        "wave": "B4", "task": "T-20261221-75", "git_sha": git_sha(),
        "dataset": "data/processed/datasets/df-b1-20261221",
        "manifest_payload_sha16": MANIFEST_SHA,
        "tensor_sha16": {f: man["files"][f]["sha256"][:16] for f in man["files"]},
        "seeds": {m: cfg["model_cfg"][m]["seeds"] for m in CANON_MODELS},
        "cfg": cfg, "payload_sha256": sha, "env": rep["env"],
        "gpu": rep["gpu"], "fit_secs": rep["fit_secs"],
        "used_canon_S": bool(used_canon), "ablation_only": bool(ablation_only),
        "generated_utc": rep["generated_utc"],
        "repro": r".\scripts\run.ps1 scripts/diag/bm_b4_20261222.py",
    }, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")


def main(argv=None) -> int:
    args = parse_args(argv)
    log_path = setup_logging()
    placebo_n = max(int(args.placebo), 1)
    smoke = bool(args.smoke)
    cfg = {
        "smoke": smoke, "device": args.device, "ablate": bool(args.ablate),
        "placebo_n": placebo_n,
        "model_cfg": {m: dict(c) for m, c in MODEL_CFG.items()},
    }
    if args.seeds:
        seed_list = tuple(int(s) for s in args.seeds.split(","))
        for m in cfg["model_cfg"]:
            cfg["model_cfg"][m]["seeds"] = [s for s in seed_list
                                            if s in bm.SEEDS_B4] or list(seed_list)
    if args.epochs is not None:
        for m in cfg["model_cfg"]:
            cfg["model_cfg"][m]["epochs"] = int(args.epochs)
    LOG.info("cfg %s", json.dumps(cfg, ensure_ascii=False, sort_keys=True))
    bm.cuda_guard()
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

    # Канон: полный OOF M1+M4 (или реюз при --ablate с существующим каноном).
    reuse_canon = bool(cfg["ablate"]) and CANON_NPZ.exists()
    if reuse_canon:
        canon = dict(np.load(CANON_NPZ, allow_pickle=True))
        S = {k: np.asarray(canon[k]).copy() for k in CANON_MODELS}
        out_oof = {"oof": None, "meta": None, "fit_secs": {},
                   "gpu": {"max_mem_gb": None, "m1_fit_s": 0.0, "m4_fit_s": 0.0},
                   "reused_s": True}
        LOG.info("ablate: реюз канонического S %s (пропуск фита M1/M4)", CANON_NPZ)
    else:
        models_run = CANON_MODELS
        out_oof = run_oof_sequence(d, folds_trained, cfg, models_run)
        S = oof_matrices(d, out_oof)
        out_oof["gpu"]["m1_fit_s"] = float(out_oof["fit_secs"].get("m1", 0.0))
        out_oof["gpu"]["m4_fit_s"] = float(out_oof["fit_secs"].get("m4", 0.0))

    # placebo (детерминированный, CPU; только полные модели, anchor-геометрия)
    placebo = {}
    if not cfg["smoke"]:
        for model in CANON_MODELS:
            placebo[model] = section_placebo(panel, ep, S[model], placebo_n,
                                             dict(GEOMS)[ANCHOR_GEO])
        LOG.info("placebo %s", {m: p["p_value"] for m, p in placebo.items()})

    rep = build_report(panel, ep, d, S, out_oof, cfg, None, placebo)
    rep["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rep["elapsed_s"] = round(time.time() - T0, 1)
    sha = payload_sha(rep)

    canon_rerun = None
    if cfg["smoke"]:
        canon_rerun = {"confirmed": None,
                       "note": "smoke (урезанный) — канон не пишется и не сверяется"}
    elif CANON_NPZ.exists():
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
    write_outputs(rep, sha, out_json, out_md, cfg)
    write_run_json(rep, sha, cfg, d,
                   RUN_JSON if not cfg["ablate"] else RUN_JSON_A)

    # --- абляции M1 (полный M1 из канона) -------------------------------------
    if cfg["ablate"]:
        full_m1_anchor = next(x for x in rep["grid"].get("m1", [])
                              if x["geo"] == ANCHOR_GEO)["ev_gross_bp"]
        ablation = run_ablation(panel, ep, d, folds_trained, cfg,
                                full_m1_anchor)
        rep_a = build_report(panel, ep, d, S, out_oof, cfg, ablation, placebo)
        rep_a["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rep_a["elapsed_s"] = round(time.time() - T0, 1)
        rep_a["canon_rerun"] = canon_rerun
        sha_a = payload_sha(rep_a)
        rep_a["payload_sha256"] = sha_a
        write_outputs(rep_a, sha_a, OUT_JSON_A, OUT_MD_A, cfg)
        LOG.info("ablation verdict: %s", ablation["verdict"])

    print(f"B4 canon done {round(time.time()-T0,1)}s | payload {sha[:16]} | "
          f"canon_rerun {canon_rerun['confirmed']} | json {out_json} | log {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
