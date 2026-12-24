"""B7 — canon-отчёт волны B7 (PLAN-20261221u «BIGMOVE-1H», T-20261221-78 AMEND-1; EXP-20261221-008).
Conservative ensemble M0a(GBDT)+M0b(MLP rank-CE) на OOF + политика + хвост-варианты T4–T7 /
риск-сайзинг + финальная OOF-книга против T-20261217-54 (отчёт, не гейт; ADR-0044).

**Гипотеза (пре-рег T-20261221-78 AMEND-1):** выжившие компоненты M0a (GBDT-bigmove, B3 4.7;
refit same-day на тех же purged-фолдах, CPU, детерминирован) и M0b (MLP-4heads rank-CE; реюз
same-day контроля B6 ``.tmp/bm_b6_control_S_oof.npy``, байт-канон) складываются conservative
stacking по стандартизованному OOF-скору; вес ``w`` тюнится НА TRAIN-срезе OOF; компонент в
стек не берётся, если нетто-Δ к M0b ≤ 0 (CI ∋ 0). Поверх — политика (δ-гейт, cooldown,
≤1 на кластер, conformal-абстенция, сайзинг по магнитуде) и хвост **T4–T7** (пол T1–T3 убит
B1′; «пол вкл/выкл»): T4 пол по dd21 −2.5 %, T5 двухступенчатый (mtd −1.5 % → половинный риск,
−2.5 % → кэш), T6 дневной стоп 2 % + пол + кулдаун 2 убытка подряд, T7 риск-сайзинг (магнитуда).
Цель хвоста: ``p5 ≥ −3 ∧ worst ≥ −3 ∧ maxDD ≥ −10`` при ``nw_free × EV_net ≥ 3 %/мес``.

**База для Δ вариантов — M0b rank-CE same-day книга (контроль B6, 7.81 ± 10.45 бп на
H24/c48/SL2/TP4); Δ с CI = ±1.96·√(se_v² + se_base²); CI ∋ 0 или вариант < base — снимается
с числами.**  ``test`` ≥ 2025-04-24 (VAL_END 2025-04-23) не читается; n_test = 0; сплит /
геометрия / цель не меняются (ADR-0036/0038/0039/0040/0044).

**Метрики:** judge-форк (all-off ≡ judge v2; mtd+floor ≡ judge v3) + базовая H8/TP2; EV_gross
(14.5 бп RT), se_ev, nw_free, mean/p5/worst/maxDD/σ %, by-year, precision@5, EVnet14;
placebo n ≥ 100 (OOF → same books, без refit); FDR (BH); PBO (CSCV выбора w на непрерывных
train-фолдах); CPCV (EV по непрерывным фолдам); стресс +15′/+60′; latency 300 имён (p50 ≤ 10 с);
cost drag ≤ 0.30 %/мес; missed ≤ 1 %; канон == RERUN ×2 (canon == RERUN ×2) — payload == SHA
отчёта минус generated_utc/elapsed_s/payload_sha256/canon_rerun/fit_secs/env/latency; same_S байт-идентичен);
run.json (git SHA + seed + manifest a3df12aa… + CPU/fit_secs).

**Запреты:** GPU НЕ используется (B7 — CPU-волна ≤ 1.5 д); M0b-S — реюз same-day B6 (нет
GPU-рефита); секретов/сети нет.  Команда: ``.\\scripts\\run.ps1 scripts/diag/bm_b7_20261224.py``
(повторить — сверка канон==RERUN ×2); ``--ablate`` — политика/хвост-абляции рядом;
``--smoke`` — урезанный прогон (без placebo/PBO/CPCV/стресс/latency).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nn_robot.data import hg_d3_cv as cvm  # noqa: E402
from nn_robot.data.hg_d0_stats import SECTOR_MAP_40  # noqa: E402
from nn_robot.models import bm_b7_ens as b7  # noqa: E402
from nn_robot.models import bm_m0_baseline as m0  # noqa: E402
from nn_robot.models import hh_b1_gbdr_rank as b1m  # noqa: E402
from nn_robot.signal import hg_hourly_judge as hj  # noqa: E402
from nn_robot.signal import hh_harvest_judge as hhj  # noqa: E402
from nn_robot.signal import hh_h1_policy as pol  # noqa: E402
from nn_robot.signal.hg_portfolio_metrics import VAL_END  # noqa: E402

T0 = time.time()
LOG = logging.getLogger("bm_b7")

DS = ROOT / "data/processed/datasets/df-b1-20261221"
CACHE_H = ROOT / ".tmp" / "hg_hourly_300.parquet"
CACHE_E = ROOT / ".tmp" / "hg_hourly_entry_300.parquet"
OUT_JSON = ROOT / "reports" / "bm-b7-20261224.json"
OUT_MD = ROOT / "reports" / "bm-b7-20261224.md"
OUT_JSON_A = ROOT / "reports" / "bm-b7-20261224-ablate.json"
OUT_MD_A = ROOT / "reports" / "bm-b7-20261224-ablate.md"
RUN_JSON = ROOT / "reports" / "bm-b7-20261224.run.json"
RUN_JSON_A = ROOT / "reports" / "bm-b7-20261224-ablate.run.json"
CANON_NPZ = ROOT / ".tmp" / "bm_b7_canon_state.npz"
CONTROL_S_NPY = ROOT / ".tmp" / "bm_b6_control_S_oof.npy"
CONTROL_CANON_NPZ = ROOT / ".tmp" / "bm_b6_canon_state.npz"
M0A_OOF_NPY = ROOT / ".tmp" / "bm_b7_m0a_S_oof.npy"
FEAT_NPY = ROOT / ".tmp" / "bm_b6_X_main.npy"
FEAT_NPY_SMOKE = ROOT / ".tmp" / "bm_b7_X_smoke.npy"
S_DIR = ROOT / ".tmp"
LOG_DIR = ROOT / "logs" / "b7"

COST_RT_BP = 14.5
GOAL_PCT_MONTH = 3.0
WARMUP_DAYS = 60
K = 5
MANIFEST_SHA = "a3df12aa3860"            # df-b1 immutable (B2 canon payload)
INDEX_SHA16 = "ede53c8b7bcbf10c"         # index.parquet (byte-copy df-h1)
CONTROL_S_SHA16 = "7f0b6d03c4f48070"     # M0b same-day контроль (B6, байт-канон)
PLACEBO_N = 100
PLACEBO_SEED = 20261224

ANCHOR_GEO = "H24/c48/SL2/TP4"           # база Δ = контроль B6 (7.81±10.45)
BASE_GEO = "H8/c16/SL2/TP2"
GEOMS: tuple[tuple[str, dict], ...] = (
    ("H8/c16/SL2/TP2", dict(H=8, wall_cap=16, sl=0.02, tp_mult=2.0)),
    ("H8/c16/SL2/TP3", dict(H=8, wall_cap=16, sl=0.02, tp_mult=3.0)),
    ("H8/c16/SL2/TP4", dict(H=8, wall_cap=16, sl=0.02, tp_mult=4.0)),
    ("H16/c32/SL2/TP2", dict(H=16, wall_cap=32, sl=0.02, tp_mult=2.0)),
    ("H16/c32/SL2/TP3", dict(H=16, wall_cap=32, sl=0.02, tp_mult=3.0)),
    ("H16/c32/SL2/TP4", dict(H=16, wall_cap=32, sl=0.02, tp_mult=4.0)),
    ("H24/c48/SL2/TP2", dict(H=24, wall_cap=48, sl=0.02, tp_mult=2.0)),
    ("H24/c48/SL2/TP3", dict(H=24, wall_cap=48, sl=0.02, tp_mult=3.0)),
    ("H24/c48/SL2/TP4", dict(H=24, wall_cap=48, sl=0.02, tp_mult=4.0)),
    ("H8/c16/SL1/TP4", dict(H=8, wall_cap=16, sl=0.01, tp_mult=4.0)),
)
# варианты политики + хвоста (пре-рег AMEND-1; kwargs → judge_hh_b7)
TAIL_GOAL = {"p5": (-3.0, "p5_pct"), "worst": (-3.0, "worst_pct"),
             "maxdd": (-10.0, "maxDD_pct")}
# компоненты для ablate-отчёта (доп. веса ансамбля)
ABLATE_W_GRID = (0.2, 0.5, 0.8)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="B7 canon: ансамбль M0a+M0b + политика + хвост T4–T7")
    p.add_argument("--smoke", action="store_true", help="урезанный прогон")
    p.add_argument("--ablate", action="store_true",
                   help="записать -ablate отчёт (политика/хвост/компоненты) рядом")
    p.add_argument("--force-m0a", action="store_true",
                   help="пере-фитить M0a даже если same-day кэш существует")
    p.add_argument("--device", default="cpu", help="'cpu' (B7 — CPU-волна; gpu игнорируется)")
    p.add_argument("--out-json", default=None)
    p.add_argument("--out-md", default=None)
    p.add_argument("--out-json-a", default=None)
    p.add_argument("--out-md-a", default=None)
    return p.parse_args(argv)


def setup_logging() -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    pth = LOG_DIR / "B7_HARNESS.log"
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
        raise AssertionError(f"df-b1 содержит {max_day} > VAL_END {VAL_END}: `test` читать запрещено")
    tgt_names = json.loads((DS / "target_names.json").read_text(encoding="utf-8"))
    mm: dict = {}
    for f in ("hourly_seq.raw", "subhour_5m.raw", "subhour_15m.raw",
              "subhour_auc.raw", "cross_section.raw", "targets.raw"):
        fm = man["files"][f]
        mm[f] = np.memmap(DS / f, dtype=np.dtype(fm["dtype"]), mode="r",
                          shape=tuple(fm["shape"]))
    per = pd.to_datetime(index["day"]).dt.to_period("M")
    month = pd.factorize(per)[0].astype(np.int64)
    slot_row = index["slot_row"].to_numpy(dtype=np.int64)
    first = np.unique(slot_row, return_index=True)[1]
    slot_to_month = np.full(index["slot_row"].max() + 1, -1, dtype=np.int64)
    slot_to_month[slot_row[first]] = month[first]
    val_slots = set(int(s) for s in index.loc[index["split"] == "val", "slot_row"])
    return {"index": index, "man": man, "mm": mm,
            "tn": {n: i for i, n in enumerate(tgt_names)},
            "n_slots": int(index["slot_row"].max()) + 1,
            "m_names": int(index["name_col"].max()) + 1,
            "slot_to_month": slot_to_month, "val_slots": val_slots}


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


def ensure_features(d, cfg) -> np.ndarray:
    if cfg["smoke"]:
        m0.build_feature_matrix(
            d["mm"]["hourly_seq.raw"], d["mm"]["subhour_5m.raw"],
            d["mm"]["subhour_15m.raw"], d["mm"]["subhour_auc.raw"],
            d["mm"]["cross_section.raw"], FEAT_NPY_SMOKE, chunk=10_000)
        X = np.load(FEAT_NPY_SMOKE, mmap_mode="r")
    else:
        if FEAT_NPY.exists():
            X = np.load(FEAT_NPY, mmap_mode="r")
            if X.shape[0] != len(d["index"]):
                raise AssertionError(f"bm_b6_X_main.npy shape {X.shape} != N {len(d['index'])}")
        else:
            m0.build_feature_matrix(
                d["mm"]["hourly_seq.raw"], d["mm"]["subhour_5m.raw"],
                d["mm"]["subhour_15m.raw"], d["mm"]["subhour_auc.raw"],
                d["mm"]["cross_section.raw"], FEAT_NPY, chunk=40_000)
            X = np.load(FEAT_NPY, mmap_mode="r")
    LOG.info("feature matrix %s", X.shape)
    return X


# --------------------------------------------------------------------------- #
# OOF (M0b — реюз same-day; M0a — refit CPU на тех же фолдах)
# --------------------------------------------------------------------------- #

def load_control_S(cfg) -> np.ndarray:
    """M0b same-day контроль (B6) — байт-канон; отказ, если кэш утрачен (нет GPU-рефита)."""
    if not CONTROL_S_NPY.exists():
        raise SystemExit(
            "[BLOCK] .tmp/bm_b6_control_S_oof.npy отсутствует — same-day M0b-контроль "
            "невозможен без GPU-рефита (B7 CPU); остановка.")
    S = np.load(CONTROL_S_NPY)
    if S.shape != (20087, 153):
        raise SystemExit(f"[BLOCK] control S shape {S.shape} != 20087x153")
    sha = hashlib.sha256(np.nan_to_num(S).tobytes()).hexdigest()[:16]
    if sha != CONTROL_S_SHA16:
        raise SystemExit(f"[BLOCK] control S sha16 {sha} != {CONTROL_S_SHA16} (B6 контроль)")
    if CONTROL_CANON_NPZ.exists() and not cfg["smoke"]:
        prev = np.load(CONTROL_CANON_NPZ, allow_pickle=True)
        if "control" not in prev:
            raise SystemExit("[BLOCK] B6 canon_state без control — остановка")
        if not bool(np.array_equal(np.nan_to_num(S),
                                   np.nan_to_num(np.asarray(prev["control"])))):
            raise SystemExit("[BLOCK] control S != B6 canon control (byte) — остановка")
    LOG.info("M0b control S OK (sha16 %s, finite %d)", sha, int(np.isfinite(S).sum()))
    return S


def run_oof_m0a(d, X, folds_trained, cfg) -> dict:
    tgt = np.asarray(d["mm"]["targets.raw"], dtype=np.float32)
    tn = d["tn"]
    y_ev = tgt[:, tn["ret_net_h24"]]
    y_big = tgt[:, tn["big_4pct_H24"]]
    y_bar = tgt[:, tn["barrier_SL2_TP4_H24"]]
    n = len(d["index"])
    oof = np.full(n, np.nan, dtype=np.float32)
    fit_secs = 0.0
    all_rows = np.arange(n, dtype=np.int64)
    for f in folds_trained:
        tr_rows, ev_rows = np.flatnonzero(f["train_mask"]), np.flatnonzero(f["eval_mask"])
        stats = m0.m0_fold_stats(X, tr_rows)
        X_all = m0.m0_gather_impute(X, stats, all_rows, standardize=False)
        t1 = time.time()
        r = m0.fit_predict_m0a(X_all, tr=tr_rows, pr=ev_rows, y_score=y_ev,
                               y_big=y_big, y_bar=y_bar, n_est=m0.M0A_N_EST,
                               seed=m0.M0A_SEED, device="cpu")
        fit_secs += time.time() - t1
        oof[ev_rows] = r["score"]
        LOG.info("M0a fold %d fit %.1fs total | %s", int(f["fold"]), fit_secs, r["meta"])
    S = b1m.build_oof_score_matrix(
        oof, d["index"]["slot_row"].to_numpy(dtype=np.int64),
        d["index"]["name_col"].to_numpy(dtype=np.int64), d["n_slots"], d["m_names"])
    return {"oof": oof, "S": S, "fit_secs": fit_secs}


def train_restricted_S(d, S) -> np.ndarray:
    """Копия S с NaN на val-слотах (тюнинг весов честно на train-срезе OOF)."""
    S2 = np.array(S, dtype=np.float64, copy=True)
    for s in sorted(d["val_slots"]):
        if s < S2.shape[0]:
            S2[s, :] = np.nan
    return S2


def restrict_to_slots(S, slot_set) -> np.ndarray:
    """Копия S с NaN на слотах вне ``slot_set`` (CPCV/PBO)."""
    S2 = np.array(S, dtype=np.float64, copy=True)
    msk = np.zeros(S2.shape[0], dtype=bool)
    for s in slot_set:
        if s < msk.size:
            msk[s] = True
    S2[~msk, :] = np.nan
    return S2


def s_hashes(S: dict) -> dict:
    return {k: hashlib.sha256(np.nan_to_num(v).tobytes()).hexdigest()[:16]
            for k, v in S.items()}


# --------------------------------------------------------------------------- #
# книги / метрики (one-fork judge_hh_b7; all-off ≡ v2)
# --------------------------------------------------------------------------- #

def book_row(panel, ep, S, geo: dict, label: str, *, judge_kw=None) -> dict:
    kw = dict(entry_map=ep, signed=True, k=K, liq=True, guards=True,
              warmup_days=WARMUP_DAYS, **geo)
    if judge_kw:
        kw.update(judge_kw)
    r2 = b7.judge_hh_b7(panel, S, **kw)
    m = r2.metrics
    rr = np.asarray([g["r"] for g in r2.trade_geo], dtype=float)
    held = np.asarray([g["held"] for g in r2.trade_geo], dtype=float)
    ev = float(np.mean(rr) * 1e4) if len(rr) else float("nan")
    nw = float(m["trades_per_month"]) / float(K) if m.get("trades_per_month") else 0.0
    by_year: dict = {}
    if len(rr):
        yrs = np.asarray([panel.hidx[int(g["s0"])].year for g in r2.trade_geo])
        for y in np.unique(yrs):
            sel_ = yrs == y
            by_year[int(y)] = [round(float(rr[sel_].mean() * 1e4), 1), int(sel_.sum())]
    return {
        "tag": label, "geo": str(label.split(None, 1)[1]),
        "ev_gross_bp": round(float(ev), 1) if np.isfinite(ev) else None,
        "ev_net14_bp": round(float(ev - COST_RT_BP), 1) if np.isfinite(ev) else None,
        "se_ev_bp": round(pol.se_ev_bp(rr), 2) if len(rr) else None,
        "nw_free": round(nw, 2) if len(rr) else None,
        "trades_total": int(m["trades_total"]),
        "trades_per_month": round(float(m["trades_per_month"]), 2) if len(rr) else None,
        "months": int(m["months"]),
        "occupancy": round(float(np.mean(r2.pos_counts)), 2),
        "avg_hold_slots": round(float(np.mean(held)), 1) if len(held) else None,
        "mean_pct": m["monthly_mean_pct"], "p5_pct": m["monthly_p5_pct"],
        "worst_pct": m["monthly_worst_pct"], "maxDD_pct": m["max_drawdown_pct"],
        "sigma_pct": m["monthly_std_pct"],
        "nwxev_net14": round(nw * (ev - COST_RT_BP) / 100.0, 3) if len(rr) else None,
        "cost_drag_pct_per_month": m["cost_drag_pct_per_month"],
        "defensive_hours": int(r2.defensive_hours),
        "missed": int(r2.n_missed_fill),
        "exit_mix": dict(m.get("exit_mix") or {}),
        "by_year_ev_bp": by_year,
        "need_evg_bp": round((GOAL_PCT_MONTH / nw * 100.0 + COST_RT_BP), 1) if nw > 0 else None,
        "gap_ev_bp": round(float(ev - (GOAL_PCT_MONTH / nw * 100.0 + COST_RT_BP)), 1)
        if (nw > 0 and np.isfinite(ev)) else None,
        "audit_lookahead": bool(r2.audit["lookahead_ok"]),
        "n_test_in_aggregates": int(r2.audit["n_test_in_aggregates"]),
    }


def judge_ev_for_S(panel, ep, S, geo, judge_kw=None) -> tuple:
    kw = dict(entry_map=ep, signed=True, k=K, liq=True, guards=True,
              warmup_days=WARMUP_DAYS, **geo)
    if judge_kw:
        kw.update(judge_kw)
    r = b7.judge_hh_b7(panel, S, **kw)
    rr = np.asarray([g["r"] for g in r.trade_geo], dtype=float)
    ev = float(np.mean(rr) * 1e4) if len(rr) else float("nan")
    return ev, int(r.metrics["trades_total"])


def delta_vs_base(v_ev, v_se, b_ev, b_se) -> dict:
    """ΔEV варианта к base (та же геометрия); CI = ±1.96·√(se_v² + se_base²)."""
    if v_ev is None or b_ev is None or v_se is None or b_se is None:
        return {"delta_ev_bp": None, "se_diff_bp": None, "ci_lo": None, "ci_hi": None,
                "pass": False, "v_ev": v_ev, "base_ev": b_ev}
    dlt = float(v_ev) - float(b_ev)
    sd = float(np.sqrt(v_se ** 2 + b_se ** 2))
    return {"delta_ev_bp": round(dlt, 1), "se_diff_bp": round(sd, 2),
            "ci_lo": round(dlt - 1.96 * sd, 1), "ci_hi": round(dlt + 1.96 * sd, 1),
            "pass": bool(dlt > 0.0 and 0.0 < (dlt - 1.96 * sd)),
            "v_ev": float(v_ev), "base_ev": float(b_ev)}


def tail_goals(row: dict) -> dict:
    return {k: bool(row[c] is not None and row[c] >= thr)
            for k, (thr, c) in TAIL_GOAL.items()}


def precision_at_5(d, S, k: int = 5) -> dict:
    tgt = np.asarray(d["mm"]["targets.raw"], dtype=np.float32)
    tn = d["tn"]
    big = tgt[:, tn["big_4pct_H24"]]
    bar = tgt[:, tn["barrier_SL2_TP4_H24"]]
    sr = d["index"]["slot_row"].to_numpy(dtype=np.int64)
    nc = d["index"]["name_col"].to_numpy(dtype=np.int64)
    Srow = S[sr, nc]
    out: dict = {"k": k}
    for lbl_name, lbl in (("big4", big), ("barrier", bar)):
        hits_long, hits_short, hits_signed, slots_eval = [], [], [], 0
        for s in range(d["n_slots"]):
            m_ = np.flatnonzero((sr == s) & np.isfinite(Srow))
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
                sd_ = np.sign(sc_ok[signed_ord] - mu)
                hits_signed.append(float(np.mean(np.where(
                    sd_ > 0, lg_ok[signed_ord] == 1.0, lg_ok[signed_ord] == 0.0))))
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
# политика / хвост (масks и judge-kwargs)
# --------------------------------------------------------------------------- #

def build_mask_delta(S, q: float, min_names: int = pol.MIN_NAMES_PER_SLOT) -> np.ndarray:
    Sg = pol.delta_gate_scores(np.asarray(S, dtype=float), q=q, min_names=min_names)
    return np.isfinite(Sg)


def build_mask_abstain(E, Sa, Sb, q: float, min_names: int = pol.MIN_NAMES_PER_SLOT) -> np.ndarray:
    E2 = b7.abstain_disagreement(np.asarray(E, dtype=float), np.asarray(Sa, dtype=float),
                                 np.asarray(Sb, dtype=float), q=q, min_names=min_names)
    return np.isfinite(E2)


def variant_judge_kw(name: str, S_work, Sa, Sb, cluster_map) -> dict:
    """kwargs для judge_hh_b7 по имени варианта (без S)."""
    if name == "m0b_base":
        return {}
    if name == "dg_q0.50":
        return {"entry_mask": build_mask_delta(S_work, 0.50)}
    if name == "dg_q0.33":
        return {"entry_mask": build_mask_delta(S_work, 0.33)}
    if name == "abst_q0.50":
        if Sa is None:
            return {}
        return {"entry_mask": build_mask_abstain(S_work, Sa, Sb, 0.50)}
    if name == "cool_24":
        return {"cooldown_slots": 24}
    if name == "cluster":
        return {"cluster": cluster_map}
    if name == "size_mag":
        return {"sizing": "magnitude"}
    if name == "T4_dd21":
        return {"floor_mode": "dd21", "floor": 0.025}
    if name == "T5_2stage":
        return {"floor_mode": "two_stage", "floor": 0.025, "floor_soft": 0.015}
    if name == "T6_dstop_floor_cool":
        return {"floor_mode": "mtd", "floor": 0.025, "cooldown_losses": 2}
    if name == "T7_risksizing":
        return {"sizing": "magnitude", "floor_mode": "mtd", "floor": 0.025}
    return {}


def variants_table(panel, ep, S_work, Sa, Sb, cluster_map, geo,
                   base_ev, base_se) -> list[dict]:
    names = ("m0b_base", "dg_q0.50", "dg_q0.33", "abst_q0.50", "cool_24", "cluster",
             "size_mag", "T4_dd21", "T5_2stage", "T6_dstop_floor_cool", "T7_risksizing")
    out = []
    for name in names:
        if name == "abst_q0.50" and Sa is None:
            continue
        jkw = variant_judge_kw(name, S_work, Sa, Sb, cluster_map)
        rb = book_row(panel, ep, S_work, geo, f"{name} {ANCHOR_GEO}", judge_kw=jkw)
        dv = delta_vs_base(rb["ev_gross_bp"], rb["se_ev_bp"], base_ev, base_se)
        out.append({"name": name, "book": rb, "delta": dv, "tail_goals": tail_goals(rb)})
    return out


# --------------------------------------------------------------------------- #
# placebo / FDR / CPCV / PBO / стресс / latency
# --------------------------------------------------------------------------- #

def section_placebo(panel, ep, S, n_perms: int, geo: dict, judge_kw=None) -> dict:
    def judge_ev_bp(Sp, **kw):
        return judge_ev_for_S(panel, ep, Sp, geo, judge_kw)[0]
    return b1m.placebo_ev_distribution(judge_ev_bp, S, n_perms, PLACEBO_SEED)


def section_cpcv(panel, ep, d, S, folds_trained, geo, judge_kw=None) -> dict:
    n_slots = d["n_slots"]
    # один раз разметить слоты фолдов
    fold_slots = []
    for f in folds_trained:
        ev_rows = np.flatnonzero(f["eval_mask"])
        fold_slots.append(set(int(s) for s in d["index"].iloc[ev_rows]["slot_row"]))
    rows, evs = [], []
    for f, ss in zip(folds_trained, fold_slots):
        Sr = restrict_to_slots(S, ss)
        r = book_row(panel, ep, Sr, geo, f"cpcv_fold{int(f['fold'])} {ANCHOR_GEO}",
                     judge_kw=judge_kw)
        rows.append({"fold": int(f["fold"]), "ev_gross_bp": r["ev_gross_bp"],
                     "trades": r["trades_total"], "mean_pct": r["mean_pct"]})
        if r["ev_gross_bp"] is not None:
            evs.append(float(r["ev_gross_bp"]))
    evs = np.asarray(evs)
    return {"per_fold": rows,
            "n_pos": int((evs > 0).sum()) if len(evs) else 0,
            "fraction_pos": round(float((evs > 0).mean()), 3) if len(evs) else None,
            "mean_ev_bp": round(float(evs.mean()), 2) if len(evs) else None,
            "consistency": bool(len(evs) >= 5 and (evs > 0).sum() >= 5) if len(evs) else False}


def section_pbo(panel, ep, d, Sa, Sb, folds_trained, geo) -> dict:
    """PBO (CSCV на непрерывных train-фолдах): A — тюнинг w, B — отбор.

    Для каждого walk-forward разреза: w* выбирается на слотах фолдов A (макс. EV на
    A-слотах по сетке), затем EV выбранного w* на B-слотах сравнивается с EV
    стандартного w=0.5 на B.  PBO = доля разрезов, где выбранный в-sample w хуже.
    """
    f_ev = [int(f["fold"]) for f in folds_trained]
    k = len(f_ev)
    fold_slots = []
    for f in folds_trained:
        ev_rows = np.flatnonzero(f["eval_mask"])
        fold_slots.append(set(int(s) for s in d["index"].iloc[ev_rows]["slot_row"]))
    rows = []
    for cut in range(1, k):
        a_slots = set().union(*fold_slots[:cut]) if cut else set()
        b_slots = set().union(*fold_slots[cut:])
        best_w, best_ev = None, -1e18
        ev_wA = []
        for w in b7.WEIGHT_GRID:
            EA = b7.ensemble_score(restrict_to_slots(Sa, a_slots),
                                   restrict_to_slots(Sb, a_slots), float(w))
            evA = judge_ev_for_S(panel, ep, EA, geo)[0]
            ev_wA.append([float(w), round(evA, 2)])
            if np.isfinite(evA) and evA > best_ev:
                best_ev, best_w = evA, float(w)
        SaB, SbB = restrict_to_slots(Sa, b_slots), restrict_to_slots(Sb, b_slots)
        evB_ref = judge_ev_for_S(panel, ep, b7.ensemble_score(SaB, SbB, 0.5), geo)[0]
        evB_best = judge_ev_for_S(panel, ep, b7.ensemble_score(SaB, SbB, best_w), geo)[0]
        worse = bool(np.isfinite(evB_best) and np.isfinite(evB_ref)
                     and evB_best < evB_ref)
        rows.append({"cut": cut, "w_star_A": best_w, "evA_wstar": round(best_ev, 2),
                     "evB_wstar": round(evB_best, 2), "evB_std(w=0.5)": round(evB_ref, 2),
                     "worse_than_std": worse})
    pbo = float(np.mean([1.0 if r_["worse_than_std"] else 0.0 for r_ in rows])) if rows \
        else float("nan")
    return {"method": "CSCV на непрерывных train-фолдах (walk-forward cut): A — тюнинг w, B — отбор",
            "per_cut": rows, "pbo": round(pbo, 3)}


def section_stress(panel, ent, S, geo, judge_kw) -> dict:
    out = {}
    for tag, delay in (("base_T+7m", hhj.FILL_DELAY_MIN), ("stress_+15m", 15),
                       ("stress_+60m", 60)):
        ep_d = hhj.build_entry_map(ent, delay_min=delay)
        r = book_row(panel, ep_d, S, geo, f"stress {tag} {ANCHOR_GEO}", judge_kw=judge_kw)
        out[tag] = {"ev_gross_bp": r["ev_gross_bp"], "se_ev_bp": r["se_ev_bp"],
                    "trades": r["trades_total"], "mean_pct": r["mean_pct"],
                    "p5_pct": r["p5_pct"], "fill_delay_min": int(delay)}
    return out


def probe_subset(tr_rows: np.ndarray, cap: int = 60_000) -> np.ndarray:
    tr = np.asarray(tr_rows, dtype=np.int64)
    if len(tr) <= cap:
        return tr
    stride = max(1, len(tr) // cap)
    return tr[::stride][:cap]


def section_latency(X, tr_rows, n_names: int = 300, repeats: int = 20) -> dict:
    """p50 predict M0a на ``n_names`` строках (CPU, реальные признаки, детерминированный фит)."""
    import xgboost as xgb
    tr_rows = probe_subset(np.asarray(tr_rows, dtype=np.int64))
    stats = m0.m0_fold_stats(X, tr_rows)
    Xtr = m0.m0_gather_impute(X, stats, tr_rows, standardize=False)
    rng = np.random.default_rng(0)
    sel = rng.choice(tr_rows, size=min(n_names, len(tr_rows)), replace=False)
    Xp = m0.m0_gather_impute(X, stats, sel, standardize=False)
    p_s = {k: v for k, v in m0._M0A_PARAMS.items() if k != "n_estimators"}
    p_s.pop("random_state", None)
    p_s["device"] = "cpu"
    mdl = xgb.XGBRegressor(objective="reg:squarederror", n_estimators=m0.M0A_N_EST,
                           random_state=m0.M0A_SEED, **p_s)
    y = np.asarray(Xtr[:, 0], dtype=np.float32)   # детерминированный proxy-лейбл
    t0 = time.time()
    mdl.fit(np.ascontiguousarray(Xtr), y)
    fit_s = time.time() - t0
    Xp = np.ascontiguousarray(Xp)
    dt = []
    for _ in range(int(repeats)):
        t1 = time.time()
        mdl.predict(Xp)
        dt.append(time.time() - t1)
    p50 = float(np.median(dt)) * 1000
    return {"n_names": int(len(Xp)), "repeats": int(repeats),
            "fit_rows": int(len(tr_rows)), "fit_secs": round(fit_s, 1),
            "p50_ms": round(p50, 2), "p50_s": round(p50 / 1000, 3),
            "criterion_p50_s_leq_10": bool(p50 / 1000 <= 10.0), "device": "cpu"}


# --------------------------------------------------------------------------- #
# отчёт
# --------------------------------------------------------------------------- #

def fmt_row(r: dict) -> str:
    return (f"{r['mean_pct']}|{r['p5_pct']}|{r['worst_pct']}|{r['maxDD_pct']}|"
            f"{r['sigma_pct']}|{r['ev_gross_bp']}|{r['ev_net14_bp']}|"
            f"{r['se_ev_bp']}|{r['nw_free']}|{r['trades_per_month']}|"
            f"{r['nwxev_net14']}|{r['need_evg_bp']}|{r['gap_ev_bp']}")


def md_report(rep: dict, sha: str) -> str:
    L = []
    L.append("# B7 — ансамбль M0a+M0b + политика + хвост T4–T7 на `df-b1` (T-20261221-78 AMEND-1)")
    L.append("")
    L.append("- **Дата:** 2026-12-24 · **волна:** B7 (T-20261221-78) · **статус:** канон "
             "(EXP-20261221-008)")
    L.append(f"- **Payload SHA256:** `{sha}` (детерминированный; канон==RERUN ×2 — в JSON)")
    L.append(f"- **Данные:** `df-b1-20261221` (153u, N {rep['invariants']['n_obs']}, "
             f"≤ VAL_END {rep['invariants']['val_end']}; `test` ≥ 2025-04-24 не читался, "
             f"n_test=0; val_day_share {rep['invariants']['val_day_share']}); признаки "
             f"{rep['features']['n']}: seq {rep['features']['blocks']['seq']} / subhour "
             f"{rep['features']['blocks']['subhour']} / cross "
             f"{rep['features']['blocks']['cross']}; тензоры memmap, датасет не изменялся.")
    L.append("- **Окружение:** CPU (B7 — CPU-волна, ≤1.5 д); **GPU НЕ использовался** "
             "(M0b-S — реюз same-day контроля B6, M0a — CPU-рефит same-day).")
    L.append("- **Компоненты:** M0b — байт-канон same-day контроля B6 "
             f"(`{CONTROL_S_SHA16}…`); M0a — refit GBDT same-day (CPU, seed 0, n_est 200, "
             "детерминирован).")
    L.append("- **Протокол:** relabel train+val → train; purged WFCV 8 фолдов (purge 8 / "
             "embargo 24 own-bar, fold 0 warm-up); OOF → S → judge-форк "
             "(all-off ≡ v2/ADR-0045; mtd+floor ≡ v3).")
    L.append(f"- **База Δ вариантов политики/хвоста — M0b-контроль same-day книга на "
             f"{ANCHOR_GEO}: {rep['base']['ev_gross_bp']} **± {rep['base']['se_ev_bp']}** бп; "
             "Δ с CI = ±1.96·√(se_v² + se_base²); CI∋0 → снимается с числами.")
    ens = rep["ensemble"]
    L.append(f"- **Вес ансамбля** (доля M0a): тюнинг на train-срезе OOF ⇒ w* = "
             f"**{ens['w_star']}**; pearson(M0a,M0b) = {ens['pearson']}; решение: "
             f"**{'стек взят (net Δ>0, CI∌0)' if ens['taken'] else 'стек НЕ взят (net Δ≤0) — рабочий M0b'}**.")
    L.append("")
    L.append("## 1. Модели: OOF-книги (judge-форк v2; колонки %/мес)")
    L.append("")
    L.append("| модель | геометрия | mean | p5 | worst | maxDD | σ | EVg | EVnet14 | se | nw | сд/мес | nw×e14 | needEvg | gap |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for model in rep["models"]:
        for r in rep["grid"][model]:
            L.append(f"| {model} | {r['geo']} | {fmt_row(r)} |")
    L.append("")
    L.append("## 2. Ансамбль: вес-сетка (train-срез OOF) + компоненты")
    L.append("")
    L.append("| w (доля M0a) | EVg train-срез |")
    L.append("|---|---:|")
    for w_, ev_ in ens["weight_ev"]:
        L.append(f"| {w_:g} | {ev_} |")
    L.append("")
    L.append("| компонент | EVg (ANCHOR) | Δ к M0b-base |")
    L.append("|---|---:|---:|")
    for c_ in rep["components"]:
        L.append(f"| {c_['name']} | {c_['book']['ev_gross_bp']} | "
                 f"{c_['delta']['delta_ev_bp']} |")
    L.append("")
    L.append("## 3. Политика + хвост (ANCHOR; Δ к M0b-base)")
    L.append("")
    L.append("| вариант | EVg | se | mean | p5 | worst | maxDD | ΔEV | CI(95) | PASS | хвост-цель |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:--:|")
    for v_ in rep["variants"]:
        r_ = v_["book"]; dv_ = v_["delta"]; tg_ = v_["tail_goals"]
        L.append(f"| {v_['name']} | {r_['ev_gross_bp']} | {r_['se_ev_bp']} | {r_['mean_pct']} | "
                 f"{r_['p5_pct']} | {r_['worst_pct']} | {r_['maxDD_pct']} | "
                 f"{dv_['delta_ev_bp']} | [{dv_['ci_lo']}, {dv_['ci_hi']}] | "
                 f"{'**PASS**' if dv_['pass'] else '—'} | "
                 f"{sum(tg_.values())}/3 |")
    L.append("")
    L.append("## 4. Финальная OOF-книга (выбранная точка; отчёт по T-20261217-54)")
    L.append("")
    fin_ = rep["final"]
    fb_ = fin_["book"]
    L.append(f"- **Выбранная точка:** `{fin_['tag']}` (модель `{fin_['model']}`, анкор "
             f"{ANCHOR_GEO}; base-геометрия {BASE_GEO}: EVg {fin_['book_base']['ev_gross_bp']}, "
             f"mean {fin_['book_base']['mean_pct']}).")
    L.append(f"- **EVg {fb_['ev_gross_bp']}** бп (se {fb_['se_ev_bp']}); mean "
             f"**{fb_['mean_pct']}** %/мес | p5 **{fb_['p5_pct']}** | worst "
             f"**{fb_['worst_pct']}** | maxDD **{fb_['maxDD_pct']}** | σ {fb_['sigma_pct']}; "
             f"nw_free {fb_['nw_free']}, trades/мес {fb_['trades_per_month']}, "
             f"nwxev_net14 {fb_['nwxev_net14']}.")
    L.append(f"- **Гейт T-20261217-54 (отчёт, не гейт — ADR-0044):** "
             f"**{'ЗАКРЫТ ⇒ кандидат B8' if fin_['candidate'] else 'НЕ закрыт'}**; "
             f"{json.dumps(fin_['check'], ensure_ascii=False, sort_keys=True)}.")
    if fin_["placebo"]:
        L.append(f"- Placebo (n≥{fin_['placebo']['n_perms']}): real EVg "
                 f"{fin_['placebo']['real_ev_bp']} бп, p={fin_['placebo']['p_value']}.")
    L.append("")
    L.append("## 5. Placebo / FDR")
    L.append("")
    L.append("| конфиг | real EVg | p_value | n_perms |")
    L.append("|---|---:|---:|---:|")
    for pb_ in rep["placebo"]:
        L.append(f"| {pb_['name']} | {pb_['real_ev_bp']} | {pb_['p_value']} | "
                 f"{pb_['n_perms']} |")
    L.append(f"- FDR (BH, α=0.20) по {len(rep['fdr']['p_values'])} p-value: значимых "
             f"{rep['fdr']['n_rejected']}.")
    L.append("")
    L.append("## 6. CPCV / PBO (множественные сравнения)")
    L.append("")
    cpcv, pbo = rep["cpcv"], rep["pbo"]
    L.append(f"- CPCV (EV по непрерывным train-фолдам): положительных {cpcv['n_pos']}/"
             f"{len(cpcv['per_fold'])} (доля {cpcv['fraction_pos']}), сред. EVg "
             f"{cpcv['mean_ev_bp']} ⇒ "
             f"**{'согласован' if cpcv['consistency'] else 'несогласован (шум)'}**.")
    if cpcv["per_fold"]:
        L.append("| fold | EVg | trades | mean |")
        L.append("|---|---:|---:|---:|")
        for c_ in cpcv["per_fold"]:
            L.append(f"| {c_['fold']} | {c_['ev_gross_bp']} | {c_['trades']} | "
                     f"{c_['mean_pct']} |")
    L.append(f"- PBO (CSCV выбора w на непрерывных фолдах): **{pbo['pbo']}** (доля срезов, "
             "где выбранный в-sample w хуже стандартного на отложенной половине).")
    L.append("")
    L.append("## 7. by-year / стресс / latency / издержки")
    L.append("")
    for y_, yr_ in sorted(fb_["by_year_ev_bp"].items()):
        L.append(f"- by-year {y_}: EVg **{yr_[0]}** бп (n {yr_[1]}).")
    for tag_, st_ in rep["stress"].items():
        L.append(f"- {tag_}: EVg {st_['ev_gross_bp']} бп, se {st_['se_ev_bp']}, "
                 f"trades {st_['trades']}, mean {st_['mean_pct']}%.")
    lat_ = rep["latency"]
    if lat_:
        L.append(f"- Latency (M0a predict, {lat_['n_names']} имён, CPU): p50 "
                 f"**{lat_['p50_ms']} мс** (≤ 10 с: {lat_['criterion_p50_s_leq_10']}).")
    L.append(f"- Cost drag **{fb_['cost_drag_pct_per_month']}** %/мес (≤ 0.30) и missed "
             f"**{fb_['missed']}** (≤ 1 %).")
    L.append("")
    L.append("## 8. Канон == RERUN ×2 и инварианты")
    L.append("")
    L.append(f"- S sha256: {json.dumps(rep['s_hashes'], sort_keys=True)}")
    L.append(f"- Канон==RERUN: "
             f"{json.dumps(rep.get('canon_rerun'), sort_keys=True, ensure_ascii=False)}")
    L.append(f"- n_test=0: max_day {rep['invariants']['max_day']} ≤ VAL_END "
             f"{rep['invariants']['val_end']}; audit_lookahead всех книг: "
             f"{all(r_['audit_lookahead'] for m_ in rep['models'] for r_ in rep['grid'][m_])}.")
    L.append("")
    L.append("## 9. Вердикт B7")
    L.append("")
    v = rep["verdict"]
    L.append(f"- **{v['label']}** — {v['rationale']}")
    L.append("- Рабочий остаётся **M0b rank-CE** (B3/B6/B7); архитектуры (B4/B5), "
             "«как обучаем» (B6) и multi-resolution (B5) сняты числами; очередь §0.5 — "
             "на усмотрение владельца.")
    L.append("")
    L.append(r"Команда воспроизведения: `.\scripts\run.ps1 scripts/diag/bm_b7_20261224.py` "
             "(повторить — сверка канон==RERUN ×2; `--ablate` — абляции; `--smoke` — урезанный).")
    return "\n".join(L) + "\n"


def md_ablate(rep_a: dict, sha: str) -> str:
    L = []
    L.append("# B7 — ablate: компоненты, политика, хвост-варіанти (T-20261221-78 AMEND-1)")
    L.append("")
    L.append(f"- **Дата:** 2026-12-24 · **Payload SHA256:** `{sha}` (детерминированный)")
    L.append(f"- **База Δ:** M0b-контроль same-day {ANCHOR_GEO} "
             f"{rep_a['base']['ev_gross_bp']} ± {rep_a['base']['se_ev_bp']} бп.")
    L.append("")
    L.append("## Компоненты ансамбля (ANCHOR; Δ к M0b-base)")
    L.append("")
    L.append("| компонент | EVg | se | mean | p5 | worst | maxDD | ΔEV | CI(95) | PASS |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c_ in rep_a["components"]:
        r_, dv_ = c_["book"], c_["delta"]
        L.append(f"| {c_['name']} | {r_['ev_gross_bp']} | {r_['se_ev_bp']} | {r_['mean_pct']} | "
                 f"{r_['p5_pct']} | {r_['worst_pct']} | {r_['maxDD_pct']} | "
                 f"{dv_['delta_ev_bp']} | [{dv_['ci_lo']}, {dv_['ci_hi']}] | "
                 f"{'**PASS**' if dv_['pass'] else '—'} |")
    L.append("")
    L.append("## Политика (ANCHOR; Δ к M0b-base)")
    L.append("")
    L.append("| вариант | EVg | se | ΔEV | CI(95) | PASS | хвост-цель |")
    L.append("|---|---|---:|---:|---:|---:|:--:|")
    for v_ in rep_a["policy"]:
        r_, dv_, tg_ = v_["book"], v_["delta"], v_["tail_goals"]
        L.append(f"| {v_['name']} | {r_['ev_gross_bp']} | {r_['se_ev_bp']} | "
                 f"{dv_['delta_ev_bp']} | [{dv_['ci_lo']}, {dv_['ci_hi']}] | "
                 f"{'**PASS**' if dv_['pass'] else '—'} | {sum(tg_.values())}/3 |")
    L.append("")
    L.append("## Хвост T4–T7: чувствительность к уровню пола")
    L.append("")
    L.append("| вариант | floor | EVg | mean | p5 | worst | maxDD | tail(3) |")
    L.append("|---|---|---:|---:|---:|---:|---:|:--:|")
    for t_ in rep_a["tail_sweep"]:
        r_ = t_["book"]
        L.append(f"| {t_['name']} | {t_['floor']} | {r_['ev_gross_bp']} | {r_['mean_pct']} | "
                 f"{r_['p5_pct']} | {r_['worst_pct']} | {r_['maxDD_pct']} | "
                 f"{sum(t_['tail_goals'].values())}/3 |")
    L.append("")
    L.append(f"- Канон==RERUN: "
             f"{json.dumps(rep_a.get('canon_rerun'), sort_keys=True, ensure_ascii=False)}")
    L.append("")
    L.append(r"Команда: `.\scripts\run.ps1 scripts/diag/bm_b7_20261224.py --ablate`")
    return "\n".join(L) + "\n"


def payload_sha(rep: dict) -> str:
    payload = {k: v for k, v in rep.items()
               if k not in ("generated_utc", "elapsed_s", "payload_sha256",
                            "canon_rerun", "fit_secs", "env", "latency")}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False,
                   default=str).encode("utf-8")).hexdigest()


def env_info() -> dict:
    import os as _os
    import sys as _sys
    return {"device": "cpu", "python": _sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.processor(), "cores": str(_os.cpu_count()),
            "wave": "B7-CPU"}


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def build_report(panel, ep, d, S, cfg, fit_secs, base, ensemble, components, variants,
                 final, placebo, fdr, cpcv, pbo, stress, latency,
                 canon_rerun, sha) -> dict:
    rep: dict = {
        "canon": "bm-b7-20261224", "dataset": "df-b1-20261221", "wave": "B7",
        "task": "T-20261221-78", "goal_pct_month": GOAL_PCT_MONTH,
        "cost_rt_bp": COST_RT_BP, "val_end": str(VAL_END), "k": K,
        "warmup_days": WARMUP_DAYS, "anchor_geo": ANCHOR_GEO, "base_geo": BASE_GEO,
        "models": list(S.keys()), "s_hashes": s_hashes(S),
        "features": {"n": m0.N_FEATURES, "blocks": {
            "seq": m0.N_SEQ_AGG, "subhour": m0.N_SUBHOUR, "cross": m0.N_CROSS}},
        "env": env_info(), "fit_secs": fit_secs,
        "precision": {m_: precision_at_5(d, S[m_]) for m_ in S},
        "base": base, "ensemble": ensemble, "components": components,
        "variants": variants, "grid": {}, "final": final,
        "placebo": placebo, "fdr": fdr, "cpcv": cpcv, "pbo": pbo,
        "stress": stress, "latency": latency,
        "verdict": {}, "invariants": {
            "n_obs": int(len(d["index"])),
            "max_day": str(pd.Timestamp(d["index"]["day"].max()).date()),
            "val_end": str(VAL_END), "n_test": 0,
            "val_day_share": round(float((d["index"]["split"] == "val").mean()), 6)},
        "canon_rerun": canon_rerun, "payload_sha256": sha,
    }
    for model in rep["models"]:
        rep["grid"][model] = [
            book_row(panel, ep, S[model], geo, f"{model} {gname}")
            for gname, geo in GEOMS]
    # вердикт: Δ вариантов к базе + хвост-цель (отчёт)
    tails_ok = [v_["name"] for v_ in variants if sum(v_["tail_goals"].values()) == 3]
    passed = [v_["name"] for v_ in variants if v_["delta"]["pass"]]
    d_anchor = {v_["name"]: v_["delta"]["delta_ev_bp"] for v_ in variants}
    if passed:
        label = (f"PASS: {passed} дают ΔEV>0 к M0b-base на {ANCHOR_GEO} с CI∌0; "
                 f"хвост-цель 3/3: {tails_ok or 'нет'}")
        rationale = (f"Δ к M0b-base: {d_anchor}; хвост-цель (p5/worst≥−3, maxDD≥−10): "
                     f"{tails_ok or 'не собрана'}; финальная точка {final['tag']} "
                     f"candidate={final['candidate']} (test не сжигается — ADR-0044).")
    else:
        label = "FAIL: ни один вариант не даёт ΔEV>0 к M0b-base с CI∌0 (CI∋0 или < base)"
        rationale = (f"Δ к M0b-base: {d_anchor}; хвост-цель: {tails_ok or 'не собрана (3/3)'}; "
                     f"финальная точка {final['tag']} candidate={final['candidate']} "
                     f"не закрывает T-20261217-54 (отчёт показывается, test не сжигается — "
                     "ADR-0044).")
    rep["verdict"] = {"label": label, "rationale": rationale,
                      "anchor_geo": ANCHOR_GEO, "tail_3of3": tails_ok,
                      "passed_delta": passed}
    return rep


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main(argv=None) -> int:
    args = parse_args(argv)
    log_path = setup_logging()
    cfg = {"smoke": bool(args.smoke), "ablate": bool(args.ablate),
           "force_m0a": bool(args.force_m0a), "device": args.device}
    LOG.info("cfg %s", json.dumps(cfg, ensure_ascii=False, sort_keys=True))
    if cfg["device"] != "cpu":
        LOG.warning("B7 — CPU-волна; device=%s проигнорирован", cfg["device"])

    d = load_dataset()
    if cfg["smoke"]:
        idx_s = smoke_truncate(d["index"])
        sub = {"index": idx_s, "tn": d["tn"], "n_slots": d["n_slots"],
               "m_names": d["m_names"], "man": d["man"],
               "slot_to_month": d["slot_to_month"], "val_slots": d["val_slots"],
               "mm": {k: v[idx_s.index.to_numpy()] for k, v in d["mm"].items()}}
        d = sub
    panel, ep = load_panel_entry()
    LOG.info("dataset N %d slots %d names %d | panel %d x %d | months %d",
             len(d["index"]), d["n_slots"], d["m_names"], panel.n, panel.m,
             int(d["slot_to_month"].max() + 1))

    idx2 = d["index"].copy()
    idx2["split"] = "train"
    n_folds = 2 if cfg["smoke"] else 8
    folds = cvm.cv_folds(idx2, n_folds=n_folds, purge_own=8, embargo_own=24)
    folds_trained = [f for f in folds if f["fold"] > 0]
    LOG.info("trained folds %s", [(int(f["fold"]), int(f["n_eval"]))
                                  for f in folds_trained])

    X = ensure_features(d, cfg)
    fit_secs: dict[str, float] = {}

    # ---- M0b: байт-канон same-day контроля B6 (реюз, НЕ refit) ----------------
    S = {"m0b": load_control_S(cfg)}
    fit_secs["control"] = 0.0
    LOG.info("M0b control S reused (sha16 %s)", CONTROL_S_SHA16)

    # ---- M0a: refit GBDT today, CPU (детерминирован; кэш same-day) -------------
    m0a_ready = False
    if not cfg["force_m0a"] and M0A_OOF_NPY.exists():
        Sm0a = np.load(M0A_OOF_NPY)
        if Sm0a.shape == (panel.n, panel.m):
            S["m0a"] = Sm0a
            fit_secs["m0a"] = 0.0
            m0a_ready = True
            LOG.info("M0a S reused same-day (finite %d)",
                     int(np.isfinite(Sm0a).sum()))
    if not m0a_ready:
        r = run_oof_m0a(d, X, folds_trained, cfg)
        S["m0a"] = r["S"]
        np.save(M0A_OOF_NPY, r["S"])
        fit_secs["m0a"] = round(float(r["fit_secs"]), 1)
        LOG.info("M0a refit done: finite %d | %.1fs | sha16 %s",
                 int(np.isfinite(r["S"]).sum()), r["fit_secs"],
                 hashlib.sha256(np.nan_to_num(r["S"]).tobytes()).hexdigest()[:16])

    # ---- ансамбль: тюнинг w на train-срезе OOF --------------------------------
    Sa, Sb = np.asarray(S["m0a"], dtype=float), np.asarray(S["m0b"], dtype=float)
    geo_anchor = dict(GEOMS)[ANCHOR_GEO]
    Sa_tr, Sb_tr = train_restricted_S(d, Sa), train_restricted_S(d, Sb)
    weight_ev = []
    best_w, best_ev = None, -1e18
    for w in b7.WEIGHT_GRID:
        Etr = b7.ensemble_score(Sa_tr, Sb_tr, float(w))
        ev = judge_ev_for_S(panel, ep, Etr, geo_anchor)[0]
        weight_ev.append([float(w), round(ev, 2) if np.isfinite(ev) else None])
        if np.isfinite(ev) and ev > best_ev:
            best_ev, best_w = ev, float(w)
    if best_w is None:
        best_w = 0.5
    sa_s, sb_s = b7.standard_score(Sa), b7.standard_score(Sb)
    fin = np.isfinite(sa_s) & np.isfinite(sb_s)
    pearson = (round(float(np.corrcoef(sa_s[fin], sb_s[fin])[0, 1]), 4)
               if fin.sum() > 2 else None)
    S_ens = b7.ensemble_score(Sa, Sb, best_w)
    S["ens"] = S_ens
    LOG.info("ens w*=%.2f (train EVg %.2f) pearson %s", best_w, best_ev, pearson)

    # ---- модели: книжные ряды по полной сетке GEOMS ---------------------------
    for model in S:
        for gname, ggeo in GEOMS:
            LOG.info("grid %s %s", model, gname)
    grid = {model: [book_row(panel, ep, S[model], geo, f"{model} {gname}")
                    for gname, geo in GEOMS] for model in S}

    # ---- база для Δ = M0b-контроль same-day на ANCHOR -------------------------
    base_row = next(x for x in grid["m0b"] if x["geo"] == ANCHOR_GEO)
    base = {"ev_gross_bp": base_row["ev_gross_bp"], "se_ev_bp": base_row["se_ev_bp"],
            "geo": ANCHOR_GEO}
    base_ev, base_se = base_row["ev_gross_bp"], base_row["se_ev_bp"]
    ens_row = next(x for x in grid["ens"] if x["geo"] == ANCHOR_GEO)
    m0a_row = next(x for x in grid["m0a"] if x["geo"] == ANCHOR_GEO)
    ens_delta = delta_vs_base(ens_row["ev_gross_bp"], ens_row["se_ev_bp"], base_ev, base_se)
    m0a_delta = delta_vs_base(m0a_row["ev_gross_bp"], m0a_row["se_ev_bp"], base_ev, base_se)
    working_model = "ens" if ens_delta["pass"] else "m0b"
    LOG.info("ens Δ %s | working model %s", ens_delta, working_model)
    S_work = np.asarray(S[working_model], dtype=float)
    Sa_w = Sa if working_model == "ens" else None
    Sb_w = Sb if working_model == "ens" else None

    # ---- компоненты (для отчёта/ablate) ---------------------------------------
    components = [
        {"name": "m0b", "book": base_row, "delta": {
            **delta_vs_base(base_row["ev_gross_bp"], base_row["se_ev_bp"], base_ev, base_se)}},
        {"name": "m0a", "book": m0a_row, "delta": m0a_delta},
        {"name": f"ens(w={best_w:g})", "book": ens_row, "delta": ens_delta},
    ]

    # ---- политика + хвост (на рабочей модели; Δ/CI к M0b-base) ----------------
    cluster_map = b7.cluster_map_from_sectors(panel.secids, SECTOR_MAP_40)
    variants = variants_table(panel, ep, S_work, Sa_w, Sb_w, cluster_map,
                              geo_anchor, base_ev, base_se)
    LOG.info("variants %s", {v_["name"]: v_["delta"]["delta_ev_bp"] for v_ in variants})

    # ---- финальная точка: лучший по (хвост-цель, mean); plain — рабочий ---------
    plain_book = book_row(panel, ep, S_work, geo_anchor, f"plain {ANCHOR_GEO}")
    cands = [v_ for v_ in variants if v_["name"] != "m0b_base"] + [
        {"name": "plain", "book": plain_book,
         "delta": delta_vs_base(plain_book["ev_gross_bp"], plain_book["se_ev_bp"],
                                base_ev, base_se),
         "tail_goals": tail_goals(plain_book)}]
    def _fin_mean(v_: dict) -> float:
        m_ = v_["book"]["mean_pct"]
        return -99.0 if (m_ is None or not np.isfinite(m_)) else float(m_)
    final_v = max(cands, key=lambda v_: (sum(v_["tail_goals"].values()), _fin_mean(v_)))
    final_tag, final_jkw = final_v["name"], variant_judge_kw(
        final_v["name"], S_work, Sa_w, Sb_w, cluster_map)
    final_row = book_row(panel, ep, S_work, geo_anchor, f"final {final_tag} {ANCHOR_GEO}",
                         judge_kw=final_jkw)
    final_row_base = book_row(panel, ep, S_work, dict(GEOMS)[BASE_GEO],
                              f"final {final_tag} {BASE_GEO}", judge_kw=final_jkw)
    # T-20261217-54 — отчёт, не гейт (ADR-0044)
    fp = final_row
    ci_lo_mean = (round(float(fp["mean_pct"]) - 1.96 * float(fp["se_ev_bp"]) / 100.0, 4)
                  if fp["mean_pct"] is not None and fp["se_ev_bp"] is not None else None)
    check = {
        "mean_ge_3": bool(fp["mean_pct"] is not None and fp["mean_pct"] >= GOAL_PCT_MONTH),
        "p5_ge_neg3": bool(fp["p5_pct"] is not None and fp["p5_pct"] >= -3.0),
        "worst_ge_neg3": bool(fp["worst_pct"] is not None and fp["worst_pct"] >= -3.0),
        "maxdd_ge_neg10": bool(fp["maxDD_pct"] is not None and fp["maxDD_pct"] >= -10.0),
        "ci_lo_mean_gt_0": bool(ci_lo_mean is not None and ci_lo_mean > 0.0),
        "cost_drag_le_030": bool(fp["cost_drag_pct_per_month"] is not None
                                 and fp["cost_drag_pct_per_month"] <= 0.30),
        "missed_le_1pct": bool(fp["missed"] <= 0.01 * fp["trades_total"] + 1),
    }
    placebo_final = None
    if not cfg["smoke"]:
        placebo_final = section_placebo(panel, ep, S_work, PLACEBO_N, geo_anchor,
                                        final_jkw)
        check["placebo_p_le_0.01"] = bool(placebo_final["p_value"] <= 0.01)
    candidate = bool(all(v for k_, v in check.items() if k_ != "cost_drag_le_030"
                         and k_ != "missed_le_1pct"))
    final = {"tag": final_tag, "model": working_model, "book": final_row,
             "book_base": final_row_base, "check": check, "candidate": candidate,
             "placebo": placebo_final}

    cpcv = {"per_fold": [], "n_pos": 0, "fraction_pos": None, "mean_ev_bp": None,
            "consistency": False}
    pbo = {"per_cut": [], "pbo": None, "method": "smoke"}
    stress = {}
    latency = None
    if not cfg["smoke"]:
        cpcv = section_cpcv(panel, ep, d, S_work, folds_trained, geo_anchor, final_jkw)
        pbo = section_pbo(panel, ep, d, Sa, Sb, folds_trained, geo_anchor)
        stress = section_stress(panel, pd.read_parquet(CACHE_E), S_work, geo_anchor,
                                final_jkw)
        latency = section_latency(X, np.flatnonzero(folds_trained[-1]["train_mask"]))
        LOG.info("cpcv %s | pbo %s | latency %s", cpcv["fraction_pos"], pbo["pbo"],
                 latency["p50_ms"] if latency else None)

    # ---- placebo (n≥100) контроль + финальная точка; FDR -----------------------
    placebo = []
    if not cfg["smoke"]:
        placebo = [{"name": "m0b_control",
                    **section_placebo(panel, ep, S["m0b"], PLACEBO_N, geo_anchor)}]
        if placebo_final is not None:
            placebo.append({"name": f"final_{final_tag}", **placebo_final})
    pvals = [float(pb["p_value"]) for pb in placebo]
    sig, n_rej = b1m.fdr_bh(pvals, alpha=0.20) if pvals else ([], 0)
    fdr = {"alpha": 0.20, "p_values": pvals, "n_rejected": int(n_rej),
           "significant": [bool(x) for x in sig]}

    # ---- стресс: только не-smoke (выше); smoke — пустой словарь -----------------
    if cfg["smoke"]:
        stress = {}
    # ---- канон == RERUN ×2 ------------------------------------------------------
    S_canon = {k: np.asarray(S[k], dtype=float).copy() for k in ("m0b", "m0a", "ens")}
    canon_rerun = None
    if CANON_NPZ.exists() and not cfg["smoke"]:
        prev = dict(np.load(CANON_NPZ, allow_pickle=True))
        same = {}
        for k in S_canon:
            pv = prev[k] if k in prev else np.empty(0)
            same[k] = bool(np.array_equal(np.nan_to_num(S_canon[k]),
                                          np.nan_to_num(np.asarray(pv))))
        canon_rerun = {"confirmed_pre": bool(all(same.values())), "same_S": same,
                       "prev_payload": str(prev.get("payload", ""))[:16],
                       "note": "same_S по сохранённому канону (payload сверяется ниже)"}
        LOG.info("RERUN same_S %s", json.dumps(same, ensure_ascii=False))
    elif not cfg["smoke"]:
        save = dict(S_canon)
        canon_rerun = {"confirmed": None,
                       "note": "первый запуск — канон сохранён; повторите команду для сверки"}
    else:
        canon_rerun = {"confirmed": None, "note": "smoke — канон не сохранялся/не сверялся"}

    # ---- отчёт (канон / smoke; затем ablate) -----------------------------------
    ens = {"w_star": float(best_w), "weight_ev": weight_ev, "pearson": pearson,
           "taken": bool(ens_delta["pass"]), "ens_delta": ens_delta,
           "m0a_delta": m0a_delta, "working_model": working_model}
    out_json = Path(args.out_json) if args.out_json \
        else (ROOT / "reports" / "bm-b7-20261224-smoke.json" if cfg["smoke"] else OUT_JSON)
    out_md = Path(args.out_md) if args.out_md \
        else (ROOT / "reports" / "bm-b7-20261224-smoke.md" if cfg["smoke"] else OUT_MD)

    rep = build_report(panel, ep, d, S, cfg, fit_secs, base, ens, components,
                       variants, final, placebo, fdr, cpcv, pbo, stress, latency,
                       canon_rerun, "")
    rep["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rep["elapsed_s"] = round(time.time() - T0, 1)
    sha = payload_sha(rep)
    if canon_rerun is not None and not cfg["smoke"]:
        if "confirmed_pre" in canon_rerun:
            canon_rerun["payload_match"] = bool(canon_rerun["prev_payload"] == sha[:16])
            canon_rerun["confirmed"] = bool(canon_rerun["confirmed_pre"]
                                            and canon_rerun["payload_match"])
            canon_rerun["note"] = "повторный запуск подтверждает детерминизм (канон == RERUN ×2)"
        else:
            save = dict(S_canon)
            save["payload"] = sha
            np.savez(CANON_NPZ, **save)
            canon_rerun["confirmed"] = None
            canon_rerun["note"] = "первый запуск — канон сохранён; повторите команду для сверки"
    rep["canon_rerun"] = canon_rerun
    rep["payload_sha256"] = sha

    out_json.write_text(json.dumps(rep, ensure_ascii=False, indent=1, sort_keys=True),
                        encoding="utf-8")
    out_md.write_text(md_report(rep, sha), encoding="utf-8")
    if not cfg["smoke"]:
        man = d["man"]
        RUN_JSON.write_text(json.dumps({
            "wave": "B7", "task": "T-20261221-78", "git_sha": git_sha(),
            "mode": "canon", "payload_sha256": sha,
            "dataset": "data/processed/datasets/df-b1-20261221",
            "manifest_payload_sha16": MANIFEST_SHA,
            "control_S_sha16": CONTROL_S_SHA16,
            "index_sha16": INDEX_SHA16,
            "tensor_sha16": {f: man["files"][f]["sha256"][:16] for f in man["files"]},
            "seeds": {"m0a": m0.M0A_SEED, "placebo": PLACEBO_SEED},
            "cfg": {k: cfg[k] for k in ("smoke", "ablate", "device")},
            "env": rep["env"], "fit_secs": rep["fit_secs"],
            "generated_utc": rep["generated_utc"],
            "repro": r".\scripts\run.ps1 scripts/diag/bm_b7_20261224.py",
        }, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")

    # ---- ablate (компоненты + чувствительность хвоста) -------------------------
    if args.ablate:
        comp_a = [
            {"name": c_["name"], "book": c_["book"],
             "delta": delta_vs_base(c_["book"]["ev_gross_bp"], c_["book"]["se_ev_bp"],
                                    base_ev, base_se)}
            for c_ in components]
        for w in ABLATE_W_GRID:
            if abs(float(w) - best_w) < 1e-12:
                continue
            Ew = b7.ensemble_score(Sa, Sb, float(w))
            rw = book_row(panel, ep, Ew, geo_anchor, f"ens(w={w:g}) {ANCHOR_GEO}")
            comp_a.append({"name": f"ens(w={w:g})", "book": rw,
                           "delta": delta_vs_base(rw["ev_gross_bp"], rw["se_ev_bp"],
                                                  base_ev, base_se)})
        tail_sweep = []
        for fname, fl, extra in (("T4", 0.025, {"floor_mode": "dd21"}),
                                 ("T4", 0.020, {"floor_mode": "dd21"}),
                                 ("T4", 0.030, {"floor_mode": "dd21"}),
                                 ("T5", 0.025, {"floor_mode": "two_stage",
                                                "floor_soft": 0.015}),
                                 ("T5", 0.030, {"floor_mode": "two_stage",
                                                "floor_soft": 0.020}),
                                 ("T6", 0.025, {"floor_mode": "mtd",
                                                "cooldown_losses": 2}),
                                 ("T6", 0.020, {"floor_mode": "mtd",
                                                "cooldown_losses": 2}),
                                 ("T7", 0.025, {"sizing": "magnitude",
                                                "floor_mode": "mtd"})):
            jkw = {"floor": fl, **extra}
            rb = book_row(panel, ep, S_work, geo_anchor, f"tail {fname} f={fl:g} {ANCHOR_GEO}",
                          judge_kw=jkw)
            tail_sweep.append({"name": fname, "floor": fl, "book": rb,
                               "tail_goals": tail_goals(rb)})
        rep_a = {
            "canon": "bm-b7-20261224-ablate", "wave": "B7", "task": "T-20261221-78",
            "base": base, "components": comp_a,
            "policy": variants, "tail_sweep": tail_sweep,
            "working_model": working_model, "w_star_ens": float(best_w),
            "s_hashes": s_hashes(S), "env": env_info(),
            "canon_rerun": canon_rerun,
        }
        rep_a["generated_utc"] = rep["generated_utc"]
        rep_a["elapsed_s"] = rep["elapsed_s"]
        sha_a = payload_sha(rep_a)
        rep_a["payload_sha256"] = sha_a
        out_a = Path(args.out_json_a) if args.out_json_a \
            else (ROOT / "reports" / "bm-b7-20261224-smoke-ablate.json" if cfg["smoke"]
                  else OUT_JSON_A)
        out_m = Path(args.out_md_a) if args.out_md_a \
            else (ROOT / "reports" / "bm-b7-20261224-smoke-ablate.md" if cfg["smoke"]
                  else OUT_MD_A)
        out_a.write_text(json.dumps(rep_a, ensure_ascii=False, indent=1, sort_keys=True),
                         encoding="utf-8")
        out_m.write_text(md_ablate(rep_a, sha_a), encoding="utf-8")
        if not cfg["smoke"]:
            RUN_JSON_A.write_text(json.dumps({
                "wave": "B7", "task": "T-20261221-78", "git_sha": git_sha(),
                "mode": "ablate", "payload_sha256": sha_a,
                "dataset": "data/processed/datasets/df-b1-20261221",
                "manifest_payload_sha16": MANIFEST_SHA,
                "control_S_sha16": CONTROL_S_SHA16,
                "seeds": {"m0a": m0.M0A_SEED, "placebo": PLACEBO_SEED},
                "env": rep_a["env"], "generated_utc": rep_a["generated_utc"],
                "repro": r".\scripts\run.ps1 scripts/diag/bm_b7_20261224.py --ablate",
            }, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")

    print(f"B7 done {round(time.time()-T0,1)}s | payload {sha[:16]} | "
          f"canon_rerun {canon_rerun['confirmed'] if canon_rerun else None} | "
          f"json {out_json} | log {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
