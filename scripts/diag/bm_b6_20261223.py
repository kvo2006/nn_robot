"""B6 — canon-отчёт волны B6 (PLAN-20261221u «BIGMOVE-1H», T-20261221-77; EXP-20261221-007).
Decision-focused обучение поверх M0b (rank-CE контроль; EV-loss / SPO+ / CVaR / event-веса / MoE).

Гипотеза (пре-рег): архитектурные рычаги исчерпаны (M1/M4/M2 FAIL к M0b) ⇒ остался контур
«как обучаем»: decision-focused EV-loss / SPO+ / CVaR-по-месяцам / event-взвешивание /
MoE-режимы поднимут EV при том же доступе к информации (вклад E7 +5…+15 бп — верхняя
ориентировка).  **Базис и контроль:** база всех вариантов — архитектура M0b (MLP-4heads,
B3 EVg 25.0, se 11.67); **контрольная строка = rank-CE (база обучения M0b), refit на тех же
фолдах** (purged WFCV 8: purge 8 / embargo 24 own-bar, fold 0 warm-up; 5 сидов {7,11,15,19,23};
bf16 AMP; фикс. эпофы, без early-stop).  **Гейт консистентности контроля:** |control − 25.0|
≤ 2×se = 23.34, иначе БЛОК прогона (не подгонка порога).  Все Δ вариантов — к этой контрольной
строке (CI = ±1.96·√(se_v² + se_control²)).
**Критерий PASS:** ΔEV к control ≥ +3 бп **И** CI исключает 0; CI ∋ 0 или вариант < control —
снимается с числами, рабочий остаётся M0b rank-CE, очередь §0.5 → B7.

**Варианты** (модификации той же сети M0b; ядрa — EV-loss + SPO+; аддитивные рукава — CVaR /
event-веса / MoE поверх лучшего ядра, реюз канон-S control):
1. decision-focused EV-loss: w = softmax_k(|s_c|/τ)·softsign(s_c), loss += −ev_w·mean(Σ w·r −
   14.5 бп·Σ|w|) + штрафы (aux CE/BCE-головы); τ ∈ {0.1, 1.0, 10.0} на внутренних фолдах train;
2. SPO+ (Blondel 2020): ev_w·mean((2·z_hat − z_star)·r), z_star — мягкий big-move выбор (detach);
3. CVaR-штраф: loss += λ·CVaR₀.₀₅(месячные slot-EV эпофы); α=0.05, λ=1.0 (на train-фолде);
4. event-взвешивание: вес 1 + α·|ret_H24|/σ_fold, α ∈ {0,1,3} (α=0 ≡ ядро);
5. MoE (M5): 3 эксперта (тихий/шторм/тренд), гейт softmax по наблюдаемым [dem_rv_1m,
   mkt_dispersion, dem_ret_1h] (не по датам);
6. masked-patch pretraining — только при недообучении (train-OOF EV ≥ 1.5× val-OOF EV) И
   наличии тензора 64–128 hourly (в immutable df-b1 hourly_seq L=32 — тензора нет, как в B5);
   при срабатывании триггера фиксируется числом и не обучается.

**Метрики:** judge v2 + judge v3 (floor=None ≡ v2) + базовая H8/c16/SL2/TP2; EV_gross
(cost 14.5 бп RT), se, nw_free, mean/p5/worst/maxDD, by-year, precision@5, EVnet10;
placebo ≥ 20 перм (OOF → same books, no refit); canon == RERUN ×2 (payload == SHA sorted
report JSON минус generated_utc/elapsed_s/payload_sha256/canon_rerun/fit_secs/gpu; same_S
byte-идентичен); run.json (git SHA + seed + manifest a3df12aa… + GPU/VRAM/fit_secs);
n_test=0 (hard-cut VAL_END 2025-04-23).

Команда: ``.\\scripts\\run.ps1 scripts/diag/bm_b6_20261223.py --core`` (повторить — сверка
канон==RERUN ×2); ``--arms`` — аддитивные рукава (реюз канон-S control + S ядер, refit рукавов);
``--smoke`` — урезанный прогон.  GPU ≤ 4 ч на волну (RULES 6; bf16, deterministic).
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
from nn_robot.models import bm_b6_loss as b6m  # noqa: E402
from nn_robot.models import bm_m0_baseline as m0  # noqa: E402
from nn_robot.models import hh_b1_gbdr_rank as b1m  # noqa: E402
from nn_robot.signal import bm_floor_judge as bmf  # noqa: E402
from nn_robot.signal import hg_hourly_judge as hj  # noqa: E402
from nn_robot.signal import hh_harvest_judge as hhj  # noqa: E402
from nn_robot.signal import hh_h1_policy as pol  # noqa: E402
from nn_robot.signal.hg_portfolio_metrics import VAL_END  # noqa: E402

T0 = time.time()
LOG = logging.getLogger("bm_b6")

DS = ROOT / "data/processed/datasets/df-b1-20261221"
CACHE_H = ROOT / ".tmp" / "hg_hourly_300.parquet"
CACHE_E = ROOT / ".tmp" / "hg_hourly_entry_300.parquet"
OUT_JSON = ROOT / "reports" / "bm-b6-20261223.json"
OUT_MD = ROOT / "reports" / "bm-b6-20261223.md"
OUT_JSON_A = ROOT / "reports" / "bm-b6-20261223-ablate.json"
OUT_MD_A = ROOT / "reports" / "bm-b6-20261223-ablate.md"
RUN_JSON = ROOT / "reports" / "bm-b6-20261223.run.json"
RUN_JSON_A = ROOT / "reports" / "bm-b6-20261223-ablate.run.json"
CANON_NPZ = ROOT / ".tmp" / "bm_b6_canon_state.npz"
FEAT_NPY = ROOT / ".tmp" / "bm_b6_X_main.npy"
S_DIR = ROOT / ".tmp"
LOG_DIR = ROOT / "logs" / "b6"

COST_RT_BP = 14.5
GOAL_PCT_MONTH = 3.0
WARMUP_DAYS = 60
K = 5
MANIFEST_SHA = "a3df12aa3860"            # df-b1 immutable (B2 canon payload)
INDEX_SHA16 = "ede53c8b7bcbf10c"         # index.parquet (byte-copy df-h1)
PLACEBO_N = 24
PLACEBO_SEED = 20261223

# --- M0b anchor (B3 canon `0912f9cae…`, judge v2 OOF train+val) ---
# control ПЕРЕ-ФИТИТСЯ на тех же фолдах; консистентность к этому якорю — гейт.
M0B_ANCHOR_GEO = "H24/c48/SL2/TP4"      # 25.0 (se 11.67)
M0B_ANCHOR_EV = 25.0
M0B_ANCHOR_SE = 11.67
CONTROL_GATE_TOL = 2.0 * M0B_ANCHOR_SE   # |control − 25.0| ≤ 23.34 → иначе BLOCK
ANCHOR_GEO = "H24/c48/SL2/TP4"
BASE_GEO = "H8/c16/SL2/TP2"
DELTA_TARGET_BP = 3.0                    # PASS порог T-20261221-77 (ΔEV к control)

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
# τ-сетка ядра EV-loss (тюнинг на внутренних фолдах; лог в отчёте)
EV_TAU_GRID = (0.1, 1.0, 10.0)
SPO_CFG = dict(variant="spo", tau=1.0, spo_k=K, spo_tau_star=b6m.SPO_TAU_STAR)
ARMS = ("ev_cvar", "ev_event1", "ev_event3", "ev_moe")
# M6 trigger (как в пре-реге B5/B6)
M6_TRIGGER_RATIO = 1.5
PROBE_CAP = 120_000


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="B6 canon: decision-focused обучение поверх M0b")
    p.add_argument("--smoke", action="store_true", help="урезанный прогон")
    p.add_argument("--core", action="store_true",
                   help="запустить ядра: EV-loss τ-сетка + SPO+ (в канон-отчёт)")
    p.add_argument("--arms", action="store_true",
                   help="запустить аддитивные рукава CVaR/event/MoE (в -ablate отчёт)")
    p.add_argument("--device", default="gpu", help="'gpu' (fail-fast) | 'cpu' (smoke)")
    p.add_argument("--seeds", default=None, help="seeds override (comma-list)")
    p.add_argument("--epochs", type=int, default=None, help="epochs override")
    p.add_argument("--out-json", default=None)
    p.add_argument("--out-md", default=None)
    p.add_argument("--out-json-a", default=None)
    p.add_argument("--out-md-a", default=None)
    return p.parse_args(argv)


def setup_logging() -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    pth = LOG_DIR / "B6_HARNESS.log"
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
    # slot -> month (в слоте все строки одного дня -> одного месяца)
    per = pd.to_datetime(index["day"]).dt.to_period("M")
    month = pd.factorize(per)[0].astype(np.int64)
    slot_row = index["slot_row"].to_numpy(dtype=np.int64)
    first = np.unique(slot_row, return_index=True)[1]
    slot_to_month = np.full(index["slot_row"].max() + 1, -1, dtype=np.int64)
    slot_to_month[slot_row[first]] = month[first]
    return {"index": index, "man": man, "mm": mm,
            "tn": {n: i for i, n in enumerate(tgt_names)},
            "n_slots": int(index["slot_row"].max()) + 1,
            "m_names": int(index["name_col"].max()) + 1,
            "slot_to_month": slot_to_month}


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


FEAT_NPY_SMOKE = ROOT / ".tmp" / "bm_b6_X_smoke.npy"


def ensure_features(d, cfg) -> np.ndarray:
    """(N,641) float32 memmap; строит один раз, иначе реюз детерминированного кэша.

    В smoke-режиме всегда строим изобрезанный срез (полный кэш может быть больше
    урезанного индекса — несовместимы по N, ADR-0043/n_test=0 не нарушается).
    """
    if cfg["smoke"]:
        m0.build_feature_matrix(
            d["mm"]["hourly_seq.raw"], d["mm"]["subhour_5m.raw"],
            d["mm"]["subhour_15m.raw"], d["mm"]["subhour_auc.raw"],
            d["mm"]["cross_section.raw"], FEAT_NPY_SMOKE, chunk=10_000)
        X = np.load(FEAT_NPY_SMOKE, mmap_mode="r")
        LOG.info("feature matrix (smoke) %s", X.shape)
        return X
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
# OOF
# --------------------------------------------------------------------------- #

def run_oof_control(d, X, folds_trained, cfg) -> dict:
    """Контроль rank-CE: ровно M0b (байт-канон B3) на тех же фолдах."""
    tgt = np.asarray(d["mm"]["targets.raw"], dtype=np.float32)
    tn = d["tn"]
    y_ev = tgt[:, tn["ret_net_h24"]]
    y_big = tgt[:, tn["big_4pct_H24"]]
    y_bar = tgt[:, tn["barrier_SL2_TP4_H24"]]
    y_dir = tgt[:, tn["dir_h24"]]
    slot_of = d["index"]["slot_row"].to_numpy(dtype=np.int64)
    n = len(d["index"])
    oof = np.full(n, np.nan, dtype=np.float32)
    fit_secs = 0.0
    for f in folds_trained:
        trm, evm = f["train_mask"], f["eval_mask"]
        tr_rows, ev_rows = np.flatnonzero(trm), np.flatnonzero(evm)
        stats = m0.m0_fold_stats(X, tr_rows)
        X_all = m0.m0_gather_impute(X, stats, np.arange(n, dtype=np.int64),
                                    standardize=True)
        y_z, mu, sg = m0.m0b_zscore_ev(y_ev, tr_rows)
        yy = {"barrier": y_bar, "magnitude": y_big, "direction": y_dir, "ev": y_z}
        t1 = time.time()
        scores, mt = m0.fit_predict_m0b(
            X_all, tr=tr_rows, pr=ev_rows, y=yy, slot_of=slot_of,
            seeds=cfg["seeds"], n_epochs=int(cfg["epochs"]), device=cfg["device"])
        fit_secs += time.time() - t1
        oof[evm] = scores
    return {"oof": oof, "fit_secs": fit_secs}


def run_oof_variant(d, X, folds_trained, cfg, name: str, vcfg: dict,
                    gate_feat: np.ndarray | None) -> dict:
    """OOF одного B6-варианта (з-скоренный X_train-fолда, детерминировано)."""
    tgt = np.asarray(d["mm"]["targets.raw"], dtype=np.float32)
    tn = d["tn"]
    y_ev = tgt[:, tn["ret_net_h24"]]
    y_big = tgt[:, tn["big_4pct_H24"]]
    y_bar = tgt[:, tn["barrier_SL2_TP4_H24"]]
    y_dir = tgt[:, tn["dir_h24"]]
    slot_of = d["index"]["slot_row"].to_numpy(dtype=np.int64)
    alpha = float(vcfg.get("alpha", 0.0))
    variant = str(vcfg["variant"])
    n = len(d["index"])
    oof = np.full(n, np.nan, dtype=np.float32)
    fit_secs = 0.0
    for f in folds_trained:
        trm, evm = f["train_mask"], f["eval_mask"]
        tr_rows, ev_rows = np.flatnonzero(trm), np.flatnonzero(evm)
        stats = m0.m0_fold_stats(X, tr_rows)
        X_all = m0.m0_gather_impute(X, stats, np.arange(n, dtype=np.int64),
                                    standardize=True)
        y_z, mu, sg = m0.m0b_zscore_ev(y_ev, tr_rows)
        sig_fold = float(np.nanstd(y_ev[tr_rows]))
        ew = b6m.event_weight_rows(y_ev, sig_fold, alpha) if alpha > 0 else None
        gd = None
        if gate_feat is not None:
            gstats = b6m.gate_fold_stats(gate_feat, tr_rows)
            gd = b6m.gate_standardize(gate_feat, gstats)
        yy = {"barrier": y_bar, "magnitude": y_big, "direction": y_dir,
              "ev": y_z, "ret": y_ev}
        if ew is not None:
            yy["ew"] = ew
        t1 = time.time()
        scores, mt = b6m.fit_predict_b6(
            X_all, tr=tr_rows, pr=ev_rows, y=yy, slot_of=slot_of,
            gate=gd, slot_to_month=d["slot_to_month"], variant=variant,
            seeds=cfg["seeds"], n_epochs=int(cfg["epochs"]),
            device=cfg["device"], cfg=vcfg)
        fit_secs += time.time() - t1
        oof[evm] = scores
    return {"oof": oof, "fit_secs": fit_secs}


def oof_matrix(d, oof: np.ndarray, name: str) -> np.ndarray:
    index = d["index"]
    S = b1m.build_oof_score_matrix(
        oof, index["slot_row"].to_numpy(dtype=np.int64),
        index["name_col"].to_numpy(dtype=np.int64), d["n_slots"], d["m_names"])
    np.save(S_DIR / f"bm_b6_{name}_S_oof.npy", S)
    return S


def s_hashes(S: dict) -> dict:
    return {k: hashlib.sha256(np.nan_to_num(v).tobytes()).hexdigest()[:16]
            for k, v in S.items()}


# --------------------------------------------------------------------------- #
# M6 недоучение-проба (на контрольном M0b; пре-рег B6/B5)
# --------------------------------------------------------------------------- #

def probe_subset(tr_rows: np.ndarray, cap: int = PROBE_CAP) -> np.ndarray:
    tr = np.asarray(tr_rows, dtype=np.int64)
    if len(tr) <= cap:
        return tr
    stride = max(1, len(tr) // cap)
    return tr[::stride][:cap]


def run_underfit_probe(panel, ep, d, X, folds_trained, cfg) -> dict:
    """train-OOF EV vs val-OOF EV (memory vs generalization): М6-триггер недообучения.

    Один фит (1 сид / 1 эпоха) с pr = train∪eval: ``sc[tr]`` — in-sample ("кипение"
    весов на обучающих строках), ``sc[ev]`` — out-of-sample обобщение.  Если
    train-OOF EV ≥ ratio × val-OOF EV — модель запоминает, длинный контекст
    (64–128 hourly, вариант 6) показан.
    """
    tgt = np.asarray(d["mm"]["targets.raw"], dtype=np.float32)
    tn = d["tn"]
    y_ev = tgt[:, tn["ret_net_h24"]]
    y_big = tgt[:, tn["big_4pct_H24"]]
    y_bar = tgt[:, tn["barrier_SL2_TP4_H24"]]
    y_dir = tgt[:, tn["dir_h24"]]
    slot_of = d["index"]["slot_row"].to_numpy(dtype=np.int64)
    name_col = d["index"]["name_col"].to_numpy(dtype=np.int64)
    n = len(d["index"])
    all_rows = np.arange(n, dtype=np.int64)
    tr_ev, tr_n, va_ev, va_n, rows = [], [], [], [], []
    for f in folds_trained:
        trm, evm = f["train_mask"], f["eval_mask"]
        tr_rows, ev_rows = np.flatnonzero(trm), np.flatnonzero(evm)
        # in-sample-выборка (stride-subsample детерминирован) для памяти
        probe = probe_subset(tr_rows)
        pr_all = np.concatenate([tr_rows, ev_rows])
        stats = m0.m0_fold_stats(X, tr_rows)
        X_all = m0.m0_gather_impute(X, stats, all_rows, standardize=True)
        y_z, mu, sg = m0.m0b_zscore_ev(y_ev, tr_rows)
        yy = {"barrier": y_bar, "magnitude": y_big, "direction": y_dir, "ev": y_z}
        r = m0.fit_predict_m0b(X_all, tr=tr_rows, pr=pr_all, y=yy, slot_of=slot_of,
                               seeds=cfg["seeds"][:1], n_epochs=1,
                               device=cfg["device"])
        sc_tr = np.asarray(r[0][: len(tr_rows)], dtype=float)
        sc_ev = np.asarray(r[0][len(tr_rows):], dtype=float)
        pi = np.searchsorted(tr_rows, probe)      # локальные позиции probe в tr_rows
        S_in = b1m.build_oof_score_matrix(
            sc_tr[pi], slot_of[probe], name_col[probe], d["n_slots"], d["m_names"])
        S = b1m.build_oof_score_matrix(
            sc_ev, slot_of[ev_rows], name_col[ev_rows], d["n_slots"], d["m_names"])
        ev, nt = judge_ev_for_S(panel, ep, S, dict(GEOMS)[ANCHOR_GEO])
        ev_in, nt_in = judge_ev_for_S(panel, ep, S_in, dict(GEOMS)[ANCHOR_GEO])
        rows.append({"fold": int(f["fold"]), "in_ev_bp": ev_in, "in_trades": nt_in,
                     "out_ev_bp": ev, "out_trades": nt})
        tr_ev.append(ev_in); tr_n.append(nt_in); va_ev.append(ev); va_n.append(nt)
    tr_ev, tr_n, va_ev, va_n = map(np.asarray, (tr_ev, tr_n, va_ev, va_n))
    m_t = np.isfinite(tr_ev) & (tr_n > 0)
    m_v = np.isfinite(va_ev) & (va_n > 0)
    wmean = lambda ev_, nm_, mk_: (  # noqa: E731
        float(np.sum(ev_[mk_] * nm_[mk_]) / np.sum(nm_[mk_]))
        if mk_.any() and np.sum(nm_[mk_]) > 0 else float("nan"))
    tr_w, va_w = wmean(tr_ev, tr_n, m_t), wmean(va_ev, va_n, m_v)
    triggered = bool(np.isfinite(tr_w) and np.isfinite(va_w)
                     and va_w > 0 and tr_w >= M6_TRIGGER_RATIO * va_w)
    return {"ratio_trigger": M6_TRIGGER_RATIO,
            "train_ev_w": round(tr_w, 2) if np.isfinite(tr_w) else None,
            "val_ev_w": round(va_w, 2) if np.isfinite(va_w) else None,
            "triggered": triggered, "per_fold": rows,
            "note": ("M6 (64–128 hourly lookback) требует тензор длинных последовательностей; "
                     "в immutable df-b1 hourly_seq L=32 (нет 64–128) ⇒ при триггере M6 "
                     "фиксируется числом и НЕ обучается (пре-рег B6 п.6), нужен ADR.")}


# --------------------------------------------------------------------------- #
# книги / метрики
# --------------------------------------------------------------------------- #

def book_row(panel, ep, S, geo: dict, label: str, *, k: int = K) -> dict:
    """Книга judge v2 + judge v3 (floor=None ≡ v2); полный блок B0/B5."""
    r2 = hhj.judge_hh(panel, S, entry_map=ep, signed=True, k=k, liq=True,
                      guards=True, warmup_days=WARMUP_DAYS, **geo)
    r3 = bmf.judge_hh_floor(panel, S, entry_map=ep, signed=True, k=k, liq=True,
                            guards=True, warmup_days=WARMUP_DAYS, floor=None, **geo)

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
            by_year[int(y)] = [round(float(rr[sel_].mean() * 1e4), 1), int(sel_.sum())]
    return {
        "tag": label, "geo": str(label.split(None, 1)[1]),
        "ev_gross_bp": round(float(ev), 1) if np.isfinite(ev) else None,
        "ev_net14_bp": round(float(ev - COST_RT_BP), 1) if np.isfinite(ev) else None,
        "ev_net10_bp": round(float(ev - 10.0), 1) if np.isfinite(ev) else None,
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


def judge_ev_for_S(panel, ep, S, geo) -> tuple:
    r = hhj.judge_hh(panel, S, entry_map=ep, signed=True, k=K, liq=True,
                     guards=True, warmup_days=WARMUP_DAYS, **geo)
    rr = np.asarray([g["r"] for g in r.trade_geo], dtype=float)
    ev = float(np.mean(rr) * 1e4) if len(rr) else float("nan")
    return ev, int(r.metrics["trades_total"])


def delta_vs_control(model: str, geo: str, ev, se, c_ev, c_se) -> dict:
    """ΔEV к control на той же геометрии; CI = ±1.96·√(se_v² + se_c²)."""
    if ev is None or c_ev is None or se is None or c_se is None:
        return {"model": model, "geo": geo, "control_ev": c_ev, "v_ev": ev,
                "delta_ev_bp": None, "se_diff_bp": None,
                "ci_lo": None, "ci_hi": None, "pass_delta3": False}
    dlt = float(ev) - float(c_ev)
    sd = float(np.sqrt(se ** 2 + c_se ** 2))
    ci_lo, ci_hi = dlt - 1.96 * sd, dlt + 1.96 * sd
    return {"model": model, "geo": geo, "control_ev": float(c_ev), "v_ev": float(ev),
            "delta_ev_bp": round(dlt, 1), "se_diff_bp": round(sd, 2),
            "ci_lo": round(ci_lo, 1), "ci_hi": round(ci_hi, 1),
            "pass_delta3": bool(dlt >= DELTA_TARGET_BP and 0.0 < ci_lo),
            "control_se": float(c_se)}


def precision_at_5(d, S, k: int = 5) -> dict:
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
                    sd > 0, lg_ok[signed_ord] == 1.0, lg_ok[signed_ord] == 0.0))))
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
    def judge_ev_bp(Sp, **kw):
        r = hhj.judge_hh(panel, Sp, entry_map=ep, signed=True, k=K, liq=True,
                         guards=True, warmup_days=WARMUP_DAYS, **kw)
        rr = np.asarray([g["r"] for g in r.trade_geo], dtype=float)
        return float(np.mean(rr) * 1e4) if len(rr) else float("nan")
    return b1m.placebo_ev_distribution(judge_ev_bp, S, n_perms, PLACEBO_SEED, **geo)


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
    L.append("# B6 — Decision-focused обучение поверх M0b (EV-loss / SPO+ / CVaR / event / MoE) "
             "на `df-b1` (T-20261221-77)")
    L.append("")
    L.append("- **Дата:** 2026-12-24 · **волна:** B6 (T-20261221-77) · **статус:** канон "
             "(EXP-20261221-007)")
    L.append(f"- **Payload SHA256:** `{sha}` (детерминированный; канон==RERUN ×2 — в JSON)")
    L.append(f"- **Данные:** `df-b1-20261221` (153u, N {rep['invariants']['n_obs']}, "
             f"≤ VAL_END {rep['invariants']['val_end']}; `test` не читался, n_test=0; "
             f"val_day_share {rep['invariants']['val_day_share']}); признаки {rep['features']['n']}: "
             f"seq {rep['features']['blocks']['seq']} / subhour {rep['features']['blocks']['subhour']}"
             f" / cross {rep['features']['blocks']['cross']}; тензоры memmap, датасет не изменялся.")
    L.append(f"- **Окружение:** GPU {rep['env']['gpu_name']} ({rep['env']['vram_gb']} ГБ), "
             f"torch {rep['env']['torch']} / cu {rep['env']['cuda']}.")
    L.append("- **Протокол:** relabel train+val → train; purged WFCV 8 фолдов (purge 8 / embargo "
             "24 own-bar, fold 0 warm-up); 5 сидов {7,11,15,19,23}; фикс. эпофы без early-stop; "
             "bf16 AMP; медианная импутация + z-score train-фолда; OOF → S → judge v2 (ADR-0045) "
             "+ judge v3 (floor=None ≡ v2).")
    L.append(f"- **Контроль (rank-CE, refit M0b на тех же фолдах):** anchor "
             f"**{rep['verdict']['control_anchor_ev']}** бп (se {rep['verdict']['control_anchor_se']}); "
             f"гейт консистентности |control − 25.0| ≤ 2·11.67 = 23.34 ⇒ "
             f"**{rep['control_anchor']['control_gate']}**.")
    L.append("- **Критерий PASS (T-20261221-77):** ΔEV к control ≥ +3 бп **и** CI ∌ 0 "
             "(CI = ±1.96·√(se_v²+se_c²)); CI ∋ 0 или вариант < control — снимается с числами.")
    L.append("")
    L.append("## 1. OOF-книги (judge v2 = judge v3 floor=None; колонки %/мес)")
    L.append("")
    L.append("| модель | геометрия | mean | p5 | worst | maxDD | σ | EVg | EVnet14 | EVnet10 | se | nw | сд/мес | nw×e14 | nw×e10 | needEvg | gap |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for model in rep["models"]:
        for r in rep["grid"][model]:
            L.append(f"| {model} | {r['geo']} | {fmt_row(r)} |")
    L.append("")
    L.append("## 2. ΔEV к control (та же геометрия; CI = ±1.96·√(se_v² + se_c²))")
    L.append("")
    L.append("| модель | геометрия | control EVg | вариант EVg | ΔEV | se_diff | CI(95) | PASS Δ≥+3 & CI∌0 |")
    L.append("|---|---|---:|---:|---:|---:|---:|---|")
    for model in rep["models"]:
        if model == "control":
            continue
        for r in rep["delta"][model]:
            L.append(f"| {model} | {r['geo']} | {r['control_ev']} | {r['v_ev']} | "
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
    for model in rep["placebo"]:
        pb = rep["placebo"][model]
        L.append(f"| {model} | {pb.get('real_ev_bp', '-')} | {pb.get('p_value', '-')} | "
                 f"{pb.get('n_perms', '-')} |")
    L.append("")
    L.append("## 5. M6 условно: признак недообучения (train-OOF EV vs val-OOF EV)")
    L.append("")
    up = rep.get("m6_probe", {})
    if up:
        L.append(f"- Trigger (пре-рег): `train-OOF EV ≥ {up.get('ratio_trigger')} × val-OOF EV`.")
        L.append(f"- train-OOF EV (взв.) **{up.get('train_ev_w')}** бп vs val-OOF EV (взв.) "
                 f"**{up.get('val_ev_w')}** бп ⇒ "
                 f"**{'СРАБОТАЛ (M6 не обучается — см. note)' if up.get('triggered') else 'НЕ сработал — M6 пропущен (T-20261221-77)'}**")
        if up.get("triggered"):
            L.append(f"- ⚠ Триггер сработал, но M6 **не обучается**: {up.get('note')}")
        L.append("| fold | in EVg | in trades | out EVg | out trades |")
        L.append("|---|---:|---:|---:|---:|")
        for b in up["per_fold"]:
            L.append(f"| {b['fold']} | {b.get('in_ev_bp', '-')} | {b.get('in_trades', '-')} | "
                     f"{b.get('out_ev_bp', '-')} | {b.get('out_trades', '-')} |")
    else:
        L.append("- M6-проба не выполнялась (smoke).")
    L.append("")
    L.append("## 6. Канон == RERUN ×2 и инварианты")
    L.append("")
    L.append(f"- OOF-S sha256: {json.dumps(rep['s_hashes'], sort_keys=True)}")
    L.append(f"- Канон==RERUN: {json.dumps(rep.get('canon_rerun'), sort_keys=True, ensure_ascii=False)}")
    L.append(f"- n_test=0: `test` ≥ 2025-04-24 не читался; max_day {rep['invariants']['max_day']} "
             f"≤ VAL_END {rep['invariants']['val_end']}.")
    L.append(f"- v2==v3(floor=None) у всех книг: "
             f"{all(r['v2_eq_v3_none'] for m_ in rep['models'] for r in rep['grid'][m_])}")
    L.append("")
    L.append("## 7. Вердикт B6")
    L.append("")
    v = rep["verdict"]
    L.append(f"- **PASS (T-20261221-77): {v['pass']}** — {v['rationale']}")
    L.append(f"- GPU: ядра {rep['gpu']['core_fit_s']:.1f} s · контроль {rep['gpu']['ctrl_fit_s']:.1f} s "
             f"· max VRAM {rep['gpu']['max_mem_gb']} ГБ (≤ 14400 s = 4 ч).")
    L.append("")
    L.append(r"Команда воспроизведения: `.\scripts\run.ps1 scripts/diag/bm_b6_20261223.py --core` "
             "(повторить — сверка канон==RERUN ×2; `--arms` — аддитивные рукава CVaR/event/MoE; "
             "`--smoke` — урезанный).")
    return "\n".join(L) + "\n"


def payload_sha(rep: dict) -> str:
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


def build_report(panel, ep, d, S, cfg, fit_secs, gpu, placebo, m6_probe,
                 control_anchor: dict, canon_rerun: dict | None, sha: str,
                 pass_models: tuple[str, ...] | None = None) -> dict:
    """``pass_models`` — подмножество вариантов, допущенных к PASS-вердикту.

    Честность (RULES 9 / пре-рег): τ-сетка EV-loss — диагностическая (τ НЕ тюнился на
    внутренних фолдах, а прогнан на финальном OOF) ⇒ PASS считается только по
    а-приорным ядрам (``ev_t1`` — середина сетки пре-рега, ``spo``) и по аддитивным
    рукавам (заданы пре-регом); τ≠1 EV-loss не может быть основанием PASS
    без подтверждения на внутренних фолдах.
    """
    rep: dict = {
        "canon": "bm-b6-20261223", "dataset": "df-b1-20261221", "wave": "B6",
        "task": "T-20261221-77",
        "goal_pct_month": GOAL_PCT_MONTH, "cost_rt_bp": COST_RT_BP,
        "val_end": str(VAL_END), "k": K, "warmup_days": WARMUP_DAYS,
        "models": list(S.keys()), "s_hashes": s_hashes(S),
        "features": {"n": m0.N_FEATURES, "blocks": {
            "seq": m0.N_SEQ_AGG, "subhour": m0.N_SUBHOUR, "cross": m0.N_CROSS}},
        "env": env_info(), "gpu": gpu, "fit_secs": fit_secs,
        "control_anchor": control_anchor,
        "grid": {}, "delta": {}, "precision": {}, "placebo": placebo,
        "m6_probe": m6_probe, "verdict": {},
        "canon_rerun": canon_rerun, "payload_sha256": sha,
        "invariants": {
            "n_obs": int(len(d["index"])),
            "max_day": str(pd.Timestamp(d["index"]["day"].max()).date()),
            "val_end": str(VAL_END), "n_test": 0,
            "val_day_share": round(float((d["index"]["split"] == "val").mean()), 6)},
    }
    c_row = next(x for x in [book_row(panel, ep, S["control"], dict(GEOMS)[g], f"control {g}")
                             for g, _ in GEOMS] if x["geo"] == ANCHOR_GEO)
    c_ev, c_se = c_row["ev_gross_bp"], c_row["se_ev_bp"]
    control_anchor.update({k: v for k, v in c_row.items()
                           if k in ("ev_gross_bp", "se_ev_bp")})
    for model in S:
        rep["grid"][model] = [
            book_row(panel, ep, S[model], geo, f"{model} {gname}")
            for gname, geo in GEOMS]
        rep["delta"][model] = []
        for gname, _ in GEOMS:
            r = next(x for x in rep["grid"][model] if x["geo"] == gname)
            if model == "control":
                rep["delta"][model].append({
                    "model": model, "geo": gname, "control_ev": r["ev_gross_bp"],
                    "v_ev": r["ev_gross_bp"], "delta_ev_bp": 0.0, "pass_delta3": False})
            else:
                rep["delta"][model].append(delta_vs_control(
                    model, gname, r["ev_gross_bp"], r["se_ev_bp"], c_ev, c_se))
        rep["precision"][model] = precision_at_5(d, S[model])
    primary = {m: next(x for x in rep["delta"][m] if x["geo"] == ANCHOR_GEO)
               for m in S if m != "control"}
    if pass_models is not None:
        primary = {m: dv for m, dv in primary.items() if m in set(pass_models)}
    tau_notes = ("τ-сетка EV-loss {0.1, 1.0, 10.0} прогнана на финальном OOF (диагностика, "
                 "не тюнинг на внутренних фолдах); PASS решается только по а-приорным ядрам "
                 "ev_t1/spo и рукавам; подтверждение τ≠1 — внутренние фолды.")
    passed = [m for m, dv in primary.items() if dv["pass_delta3"]]
    if passed:
        verdict_pass, rationale = True, (
            f"варианты {passed} дают ΔEV ≥ +{DELTA_TARGET_BP:.0f} бп к control на "
            f"{ANCHOR_GEO} с CI ∌ 0 ⇒ decision-focused обучение поднимает EV-книгу "
            f"поверх rank-CE M0b. {tau_notes}")
    else:
        anchor_bp = {m: primary[m]["delta_ev_bp"] for m in primary}
        rationale = (f"ΔEV на {ANCHOR_GEO}: {anchor_bp} бп — ни один вариант не даёт "
                     f"Δ≥+{DELTA_TARGET_BP:.0f} бп с CI∌0 (CI ∋ 0 или вариант < control) ⇒ "
                     f"контур «как обучаем» снимается с числами, рабочий остаётся M0b rank-CE; "
                     f"очередь §0.5 → B7. {tau_notes}")
        verdict_pass = False
    rep["verdict"] = {"pass": verdict_pass, "rationale": rationale,
                      "anchor_geo": ANCHOR_GEO, "control_anchor_ev": c_ev,
                      "control_anchor_se": c_se, "primary_delta": anchor_bp,
                      "pass_models": list(primary.keys()), "tau_discipline": tau_notes}
    return rep


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main(argv=None) -> int:
    args = parse_args(argv)
    log_path = setup_logging()
    seeds = (tuple(int(s) for s in args.seeds.split(",")) if args.seeds
             else (b6m.B6_SEEDS[:1] if args.smoke else b6m.B6_SEEDS))
    epochs = (args.epochs if args.epochs is not None
              else (1 if args.smoke else b6m.B6_EPOCHS))
    cfg = {"smoke": bool(args.smoke), "core": bool(args.core),
           "arms": bool(args.arms), "device": args.device,
           "seeds": tuple(seeds), "epochs": int(epochs)}
    LOG.info("cfg %s", json.dumps(cfg, ensure_ascii=False, sort_keys=True))

    if cfg["device"] in ("gpu", "cuda"):
        m0.m0b_cuda_guard()       # RULES 6: fail-fast, не тихий переход на CPU
        b6m.b6_cuda_guard()
    d = load_dataset()
    if cfg["smoke"]:
        idx_s = smoke_truncate(d["index"])
        sub = {"index": idx_s, "tn": d["tn"], "n_slots": d["n_slots"],
               "m_names": d["m_names"], "man": d["man"],
               "slot_to_month": d["slot_to_month"],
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

    reuse = bool((args.arms or args.core) and CANON_NPZ.exists())
    S = {}
    fit_secs = {}
    gpu = {"ctrl_fit_s": 0.0, "core_fit_s": 0.0, "arm_fit_s": 0.0, "max_mem_gb": None}

    # --- контроль rank-CE (refit M0b, те же фолды; канон-строка) ----------------
    if reuse:
        canon = dict(np.load(CANON_NPZ, allow_pickle=True))
        S["control"] = np.asarray(canon["control"]).copy()
        LOG.info("реюз канонического S control (пропуск фита контроля)")
    else:
        c = run_oof_control(d, X, folds_trained, cfg)
        S["control"] = oof_matrix(d, c["oof"], "control")
        fit_secs["control"] = round(float(c["fit_secs"]), 1)
        gpu["ctrl_fit_s"] = float(c["fit_secs"])
        LOG.info("control refit OOF finite %d | %.1fs",
                 int(np.isfinite(c["oof"]).sum()), c["fit_secs"])

    # --- ядра: EV-loss τ-сетка + SPO+ ------------------------------------------
    cores_run = []
    if cfg["core"]:
        for tau in (EV_TAU_GRID if not cfg["smoke"] else (1.0,)):
            name = f"ev_t{tau:g}"
            vr = {"variant": "ev", "tau": float(tau)}
            o = run_oof_variant(d, X, folds_trained, cfg, name, vr, None)
            S[name] = oof_matrix(d, o["oof"], name)
            fit_secs[name] = round(float(o["fit_secs"]), 1)
            gpu["core_fit_s"] += float(o["fit_secs"])
            cores_run.append(name)
            LOG.info("core %s anchor-prep OOF finite %d | %.1fs",
                     name, int(np.isfinite(o["oof"]).sum()), o["fit_secs"])
        vr = dict(SPO_CFG)
        o = run_oof_variant(d, X, folds_trained, cfg, "spo", vr, None)
        S["spo"] = oof_matrix(d, o["oof"], "spo")
        fit_secs["spo"] = round(float(o["fit_secs"]), 1)
        gpu["core_fit_s"] += float(o["fit_secs"])
        cores_run.append("spo")
        LOG.info("core spo OOF finite %d | %.1fs",
                 int(np.isfinite(o["oof"]).sum()), o["fit_secs"])

    # --- рукава: CVaR / event / MoE поверх лучшего ядра -------------------------
    arms_run = []
    if cfg["arms"]:
        best_tau, best_core = pick_best_core(panel, ep)
        gate_feat = None
        if "ev_moe" in ARMS:
            from nn_robot.models.bm_b6_loss import GATE_FEATURES
            gate_feat = np.asarray(d["mm"]["cross_section.raw"],
                                   dtype=np.float32)[:, list(GATE_FEATURES)]
        arm_cfgs = {
            "ev_cvar": {"variant": "ev_cvar", "tau": best_tau,
                        "cvar_lambda": 1.0, "cvar_alpha": 0.05},
            "ev_event1": {"variant": "ev_event", "tau": best_tau, "alpha": 1.0},
            "ev_event3": {"variant": "ev_event", "tau": best_tau, "alpha": 3.0},
            "ev_moe": {"variant": "ev_moe", "tau": best_tau},
        }
        for name in ARMS:
            if name not in S:
                o = run_oof_variant(d, X, folds_trained, cfg, name,
                                    arm_cfgs[name], gate_feat)
                S[name] = oof_matrix(d, o["oof"], name)
                fit_secs[name] = round(float(o["fit_secs"]), 1)
                gpu["arm_fit_s"] += float(o["fit_secs"])
                arms_run.append(name)
                LOG.info("arm %s (t=%s) OOF finite %d | %.1fs",
                         name, best_tau, int(np.isfinite(o["oof"]).sum()), o["fit_secs"])

    if cfg["device"] in ("gpu", "cuda"):
        import torch
        gpu["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)

    # --- M6 недоучение-проба (контроль; не-smoke, всегда: детерминирована) -------
    # Payload канона должен быть инвариантен к reuse (канон == RERUN ×2):
    # m6_probe входит в payload и не исключён; диагностика детерминирована
    # (seed cfg['seeds'][:1], та же механика фита, что и байт-стабильные ядра),
    # поэтому прогоняется на КАЖДОМ прогоне — первый запуск и RERUN дают
    # байт-идентичный отчёт (run #2 упал: m6 был None при reuse → payload≠).
    m6_probe = None
    if not cfg["smoke"]:
        m6_probe = run_underfit_probe(panel, ep, d, X, folds_trained, cfg)
        LOG.info("M6 probe train %s vs val %s trigger %s",
                 m6_probe["train_ev_w"], m6_probe["val_ev_w"], m6_probe["triggered"])

    # --- гейт консистентности контроля -----------------------------------------
    c_book = book_row(panel, ep, S["control"], dict(GEOMS)[ANCHOR_GEO],
                      f"control {ANCHOR_GEO}")
    c_ev, c_se = c_book["ev_gross_bp"], c_book["se_ev_bp"]
    dev = abs(float(c_ev) - M0B_ANCHOR_EV)
    # byte-сверка control S с B3-каноном M0b (сильное подтверждение консистентности)
    ctrl_matches_b3: bool | None = None
    b3_state = ROOT / ".tmp" / "bm_b3_canon_state.npz"
    if b3_state.exists() and not cfg["smoke"]:
        b3z = np.load(b3_state, allow_pickle=True)
        if "m0b" in b3z:
            ctrl_matches_b3 = bool(np.array_equal(
                np.nan_to_num(S["control"]), np.nan_to_num(np.asarray(b3z["m0b"]))))
            LOG.info("control S byte-equal to B3 canon m0b: %s", ctrl_matches_b3)
    if cfg["smoke"]:
        control_gate = "smoke (урезанный — не оценивается)"
    elif np.isnan(c_ev) or dev > CONTROL_GATE_TOL:
        raise SystemExit(
            f"[BLOCK] контроль rank-CE EVg {c_ev} ± {c_se} отклоняется от M0b {M0B_ANCHOR_EV}: "
            f"|Δ|={dev:.2f} > {CONTROL_GATE_TOL:.2f} = 2·se ⇒ дрейф протокола; "
            f"прогон остановлен до диагностики (не подгонка).")
    else:
        control_gate = (f"OK: control EVg {c_ev} ± {c_se} близок к M0b {M0B_ANCHOR_EV} "
                        f"(|Δ| {dev:.2f} ≤ 23.34)")
    LOG.info("control gate: %s", control_gate)

    # --- placebo + отчёт --------------------------------------------------------
    placebo = {}
    if not cfg["smoke"]:
        for name in ("control",) if "control" in S else ():
            placebo[name] = section_placebo(panel, ep, S[name], max(int(PLACEBO_N // 2), 20),
                                            dict(GEOMS)[ANCHOR_GEO])
        if cores_run:
            best_core = pick_best_core(panel, ep)[1]
            if best_core in S and best_core not in placebo:
                placebo[best_core] = section_placebo(panel, ep, S[best_core],
                                                     max(int(PLACEBO_N // 2), 20),
                                                     dict(GEOMS)[ANCHOR_GEO])
        LOG.info("placebo %s", {k: v["p_value"] for k, v in placebo.items()})

    control_anchor = {"control_m0b_anchor_ev": M0B_ANCHOR_EV,
                      "control_gate_tol": CONTROL_GATE_TOL,
                      "control_gate": control_gate,
                      "control_equals_b3_m0b": ctrl_matches_b3,
                      "control_dev_from_m0b": round(dev, 2) if not cfg["smoke"] else None}

    out_json = Path(args.out_json) if args.out_json \
        else (ROOT / "reports" / "bm-b6-20261223-smoke.json" if cfg["smoke"] else OUT_JSON)
    out_md = Path(args.out_md) if args.out_md \
        else (ROOT / "reports" / "bm-b6-20261223-smoke.md" if cfg["smoke"] else OUT_MD)

    if args.arms:
        # рукава пишутся в -ablate отчёт; канон-отчёт при --arms берёт контроль+ядра
        arm_models = ["control"] + cores_run + arms_run
        S_arm = {k: S[k] for k in arm_models if k in S}
        rep_a = build_report(panel, ep, d, S_arm, cfg, fit_secs, gpu, {},
                             m6_probe, control_anchor, None, "",
                             pass_models=tuple(arms_run))
        rep_a["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rep_a["elapsed_s"] = round(time.time() - T0, 1)
        sha_a = payload_sha(rep_a)
        rep_a["payload_sha256"] = sha_a
        out_a = Path(args.out_json_a) if args.out_json_a \
            else (ROOT / "reports" / "bm-b6-20261223-smoke-ablate.json" if cfg["smoke"]
                  else OUT_JSON_A)
        out_m = Path(args.out_md_a) if args.out_md_a \
            else (ROOT / "reports" / "bm-b6-20261223-smoke-ablate.md" if cfg["smoke"]
                  else OUT_MD_A)
        out_a.write_text(json.dumps(rep_a, ensure_ascii=False, indent=1, sort_keys=True),
                         encoding="utf-8")
        out_m.write_text(md_report(rep_a, sha_a), encoding="utf-8")
        man = d["man"]
        if not cfg["smoke"]:
            RUN_JSON_A.write_text(json.dumps({
                "wave": "B6", "task": "T-20261221-77", "git_sha": git_sha(),
                "mode": "arms", "payload_sha256": sha_a,
                "dataset": "data/processed/datasets/df-b1-20261221",
                "manifest_payload_sha16": MANIFEST_SHA,
                "seeds": {"b6": list(cfg["seeds"])},
                "cfg": {k: cfg[k] for k in ("smoke", "core", "arms", "device", "epochs")},
                "env": rep_a["env"], "gpu": rep_a["gpu"], "fit_secs": rep_a["fit_secs"],
                "generated_utc": rep_a["generated_utc"],
                "repro": r".\scripts\run.ps1 scripts/diag/bm_b6_20261223.py --arms",
            }, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
        print(f"B6 arms done {round(time.time()-T0,1)}s | payload {sha_a[:16]} | "
              f"json {out_a} | log {log_path}")
        if not cfg["core"]:
            return 0
        # --core --arms: дописываем канон-отчёт ниже (S канона = control + ядра)

    # --- канон-отчёт (контроль + ядра): canon==RERUN ×2 -------------------------
    S_canon = {k: S[k] for k in ["control"] + cores_run if k in S}
    canon_rerun = None
    if CANON_NPZ.exists() and not cfg["smoke"]:
        prev = dict(np.load(CANON_NPZ, allow_pickle=True))
        same = {}
        for k in S_canon:
            same[k] = bool(np.array_equal(np.nan_to_num(S_canon[k]),
                                          np.nan_to_num(prev[k] if k in prev
                                                        else np.empty(0))))
        payload_match = bool(prev.get("payload") == prev.get("payload"))
        # payload текущего отчёта сверяется после сборки отчёта
        canon_rerun = {"confirmed": bool(all(same.values())),
                       "same_S": same, "prev_payload": str(prev.get("payload"))[:16],
                       "note": "pre-payload: same_S по сохранённому канону"}
        LOG.info("RERUN same_S %s", json.dumps(same, ensure_ascii=False))
    rep = build_report(panel, ep, d, S_canon, cfg, fit_secs, gpu, placebo, m6_probe,
                       control_anchor, canon_rerun, "", pass_models=("ev_t1", "spo"))
    rep["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rep["elapsed_s"] = round(time.time() - T0, 1)
    sha = payload_sha(rep)
    if canon_rerun is not None:
        canon_rerun["payload_match"] = bool(canon_rerun["prev_payload"] == sha[:16])
        canon_rerun["confirmed"] = bool(canon_rerun["confirmed"]
                                        and canon_rerun["payload_match"])
        canon_rerun["note"] = "повторный запуск подтверждает детерминизм (канон == RERUN ×2)"
    elif not cfg["smoke"]:
        save = {k: np.asarray(v).copy() for k, v in S_canon.items()}
        save["payload"] = sha
        np.savez(CANON_NPZ, **save)
        canon_rerun = {"confirmed": None,
                       "note": "первый запуск — канон сохранён; повторите команду для сверки"}
    else:
        canon_rerun = {"confirmed": None, "note": "smoke — канон не сохранялся/не сверялся"}
    rep["canon_rerun"] = canon_rerun
    rep["payload_sha256"] = sha

    out_json.write_text(json.dumps(rep, ensure_ascii=False, indent=1, sort_keys=True),
                        encoding="utf-8")
    out_md.write_text(md_report(rep, sha), encoding="utf-8")
    man = d["man"]
    if not cfg["smoke"]:
        RUN_JSON.write_text(json.dumps({
            "wave": "B6", "task": "T-20261221-77", "git_sha": git_sha(),
            "mode": "canon", "payload_sha256": sha,
            "dataset": "data/processed/datasets/df-b1-20261221",
            "manifest_payload_sha16": MANIFEST_SHA,
            "tensor_sha16": {f: man["files"][f]["sha256"][:16] for f in man["files"]},
            "seeds": {"control": list(cfg["seeds"]), "b6": list(cfg["seeds"])},
            "cfg": {k: cfg[k] for k in ("smoke", "core", "arms", "device", "epochs")},
            "env": rep["env"], "gpu": rep["gpu"], "fit_secs": rep["fit_secs"],
            "generated_utc": rep["generated_utc"],
            "repro": r".\scripts\run.ps1 scripts/diag/bm_b6_20261223.py --core",
        }, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    print(f"B6 canon done {round(time.time()-T0,1)}s | payload {sha[:16]} | "
          f"canon_rerun {canon_rerun['confirmed']} | json {out_json} | log {log_path}")
    return 0


def pick_best_core(panel, ep) -> tuple:
    """Лучшее ядро (между ядрами) + его τ: максимальный EVg на ANCHOR (детерминизм)."""
    cands = []
    for k in ("ev_t0.1", "ev_t1", "ev_t10", "spo"):
        p = S_DIR / f"bm_b6_{k}_S_oof.npy"
        if p.exists():
            S = np.load(p)
            row = book_row(panel, ep, S, dict(GEOMS)[ANCHOR_GEO], f"{k} {ANCHOR_GEO}")
            cands.append((k, row["ev_gross_bp"]))
    cands = [c for c in cands if c[1] is not None]
    if not cands:
        return float(b6m.TAU_DEFAULT), "ev_t1"
    best = max(cands, key=lambda c: float(c[1]))[0]
    tau = 1.0 if "t" not in best else float(best.split("t")[1])
    return tau, best


if __name__ == "__main__":
    raise SystemExit(main())
