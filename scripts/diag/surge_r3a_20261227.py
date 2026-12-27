"""SURGE-2/TANDEM-5 R3a — вложенный отбор слот-тайминг-модели M2 (T-20261226-100;
rev.6 TRIALS + **AMEND R3a-1** (red-team, 2026-12-27, reports/r3a-pre-redteam-20261227.md);
ADR-0058; ADR-0056; ADR-0057; CPU).

AMEND R3a-1 — финальная поверхность измерения (primary-ворота на fold-OOF-книге,
НЕ на полной траектории):

1. **Фолд f=1..7:** train-часть фолда (слоты до блока минус purge) делится
   хронологически на **fit** (первые ~60 % дней) и **select** (последние ~40 %).
   M2 фит на `fit`; `thr_q` = (q·100)-й процентиль `p_hat` по `fit`; выбор конфига —
   книга на окне **select** (`allow = selectmask & M_BOTH & p_hat>=thr`), правило
   «max select-mean при select-worst >= -2.5 И select-cost <= 0.27».
2. **OOF-книга фолда:** M2 рефит на ВСЕЙ train-части фолда (fit+select), порог по
   той же train-части, `allow = evalmask_f & M_BOTH & p_hat>=thr_q(f*)`, конфиг `f*`
   (выбранный в фолде) — единственная честная out-of-sample книга.
3. **Первичные ворота G-R3a = ПУЛ fold-eval месячных доходностей** 7 фолдов:
   mean/p5/worst/maxDD/n; `cost` = 100·Σ_f costs_f / Σ_f (avg_eq_f·months_f)
   (per-fold рестарт, avg_eq ~= 1, ADR-0056). **CI LB** — month-block bootstrap
   B=2000, зерно 20261227 — на пуле.
4. **Placebo** — 100 пермутаций `p_hat` по слотам (зерно 20261227), per-fold
   eval-книга с пермутированным allow (объём тот же), пул ->
   `p = P(mean_placebo >= mean_fact) <= 0.05`. Экран НЕ ворота.
5. **FDR (BH) q <= 0.10** — по **8 уникальным (model,q)** на экранной метрике
   (EVg разрешённых слотов), общая нуль-раздача (те же 100 пермутаций); отчёт
   явно: «FDR покрывает ось (model,q); ось политики (k,dec,floor) — PBO».
6. **PBO/CSCV <= 0.2** — на **книге выбора**: `S[c,f]` = select-окно mean/worst/cost
   конфига c в фолде f (96x7, те же select-книги), реальное правило выбора,
   все C(7,3)=35 сплитов (IS=3 фолда, OOS=4), PBO-сетка = **64** (порядок
   перечисления — фиксированный, см. `pbo64_configs`).
7. **Deployment-книга** (справочно + by-year >= 5/7 как гейт с пометкой
   in-sample для M2): рефит на всём train, модальный (model,q) и модальный
   (k,dec,floor), полная траектория <= VAL_END, `allow = M_BOTH & p_hat>=thr(train)`.
8. **Стандартизация фич и импатация NaN:** по `fit` фолда (отбор), по train-части
   фолда (рефит OOF), по всему train (deployment/final); rolling-окна — только
   прошлое (causal), `test` не читается.

Производительность (ADR-0056/0057): select-книги 96x7 + OOF 7 + placebo 100x7 +
deployment + parity ~= 1382 прогона книги через `multiprocessing.Pool` (<=8
воркеров, spawn-совместимо: воркер грузит данные сам — per-process `_shared()`,
`_p_hat2` per-process lru_cache); стат-слой (CI/placebo/FDR/PBO) <= 5 мин CPU;
канон == RERUN x2 (payload SHA256; excluded: generated_utc/elapsed_s/timing/
payload_sha256 — wall-clock (timing) не входит в SHA, как и elapsed_s).

ОТСТУПЛЕНИЕ (документировано, AMEND-инвариант): TRIALS R3a заявляет «ровно 20»
слот-фич, но перечисляет 18 имён (7 базовых + 11 расширенных); реализованы РОВНО
перечисленные 18 (изобретение признаков запрещено; PLAN §15 допускает «до <= 20»).

Запуск:  .\\scripts\\run.ps1 scripts/diag/surge_r3a_20261227.py
         (второй процесс == RERUN; сравнение payload-файлов).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import multiprocessing as mp
import sys
import time
import warnings
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import surge_d0_20261224 as s0  # noqa: E402
import surge_r1_20261226 as r1  # noqa: E402
import surge_r2_20261226 as r2  # noqa: E402
from nn_robot.signal.surge_judge_v5 import judge_hh_v5  # noqa: E402

try:  # xgboost недоступен на CPU -> HistGradientBoostingClassifier (тот же cfg)
    from xgboost import XGBClassifier as _XGB  # noqa: E402
    _XGB_OK = True
    _XGB_NOTES = "xgb hist, n_jobs=1"
except Exception as exc:  # noqa: BLE001
    _XGB_OK = False
    _XGB_NOTES = repr(exc)[:200]
    from sklearn.ensemble import HistGradientBoostingClassifier as _HGB  # noqa: E402

# --- пре-рег T-20261226-100 + AMEND R3a-1 (фиксация ДО вычислений) -------------
TRIAL = "T-20261226-100"
AMEND = "AMEND R3a-1 (2026-12-27, red-team reports/r3a-pre-redteam-20261227.md)"
SEED = 20261227                 # единое зерно placebo + PBO (запрещено делить)
N_FOLDS = 8                     # 8 purged WFCV (fold 0 — warm-up, обучаемые 1..7)
PURGE, EMBARGO = 8, 24          # slot-уровневые purge/embargo (verbatim R1)
FIT_FRAC = 0.60                 # split train-части фолда: первые 60 % дней = fit
MODELS = ("logit", "gbdt")
Q_GRID = (0.85, 0.88, 0.90, 0.92)
K_GRID = (3, 4, 5)
DEC_GRID = (0.55, 0.65)
FLOOR_GRID = (None, -0.020)
MIN_NAMES_SLOT = 20             # минимум имён в слоте для целевой фичи ev1 (probe)
B_BOOT = 2000                   # month-block bootstrap
PLACEBO_N = 100                 # пермутаций p_hat по слотам (общая нуль-раздача)
FDR_ALPHA = 0.10                # BH q-уровень
PBO_IS = 3                      # CSCV: IS = 3 фолда (все C(T,3); T = usable folds)
PBO_WORSE_Q = 0.2               # гейт PBO <= 0.2
K_SL = 2.0                      # фиксированная геометрия (P0) для всей сетки
# G-R3a (книжные ворота на fold-OOF-пуле)
G_MEAN, G_P5 = 3.0, -3.0
G_WORST, G_DD = -2.5, -10.0
G_COST, G_N = 0.27, 100
G_BY_YEAR = 5
# правило отбора (select-окно фолда)
VALID_WORST = -2.5
VALID_COST = 0.27
YEARS = list(range(2019, 2026))  # 2019..2025 = 7 календарных лет
VAL_END = pd.Timestamp("2025-04-23")

PARITY_EXPECTED = {"n": 3115, "ev_gross_bp": 64.4, "mean_pct": 2.376,
                   "p5_pct": -3.69, "worst_pct": -4.19, "maxdd_pct": -11.21}

# Имена слот-фич (пре-рег перечисляет 18 из «ровно 20» — ОТСТУПЛЕНИЕ ниже)
FEATURE_NAMES = [
    "conv", "sd_g", "v", "n_names", "hour", "mk", "h11",
    "hour_int", "since_open", "session_id", "breadth_net", "breadth_top",
    "p90_p10", "skew_s", "mk_ma3", "mk_ma12", "mk_z", "v_z",
]
N_FEATURES = len(FEATURE_NAMES)          # == 18
_DEVIATION_NOTE = (
    "TRIALS R3a заявляет «ровно 20» слот-фич, но перечисляет 18 имён "
    "(7 базовых + 11 расширенных); реализованы РОВНО перечисленные 18 "
    "(изобретать признаки запрещено; PLAN §15 допускает «до <= 20»).")
_COVERAGE_NOTE = (
    "ДАННЫЕ: замороженный скор-фикс gbdt70 (и все ключи "
    "reports/surge-p2-20261225-real-b.S.npz) не имеет покрытия до слота 1815 "
    "(2019-10-18; 1959 полностью пустых слот-строк из 20087). Следствие: M2-таргет "
    "ev1 вычислим только с 2019-10-18; фолды 1–2 (fit-окно целиком до покрытия) "
    "структурно не обучаемы для отбора — как fold 0 (warm-up) исключены из пула "
    "и ворот. Пул = usable фолды (для df-h1-20261220 это 3..7). Пре-рег полагал "
    "пул=7 фолдов — документированное отклонение данных, не протокола.")
MIN_FIT_TARGETS = 1             # usable фолда: fit содержит хотя бы 1 M2-таргет

_SESSION_OPEN_HOUR = 10


# --- grid / конфиги -----------------------------------------------------------

def grid_configs():
    """96 конфигов: model x q x k x dec x floor. `idx` — фиксированный порядок
    перечисления (model->q->k->dec->floor) = ти-брейк при равенстве mean."""
    out = []
    idx = 0
    for model in MODELS:
        for q in Q_GRID:
            for k in K_GRID:
                for dec in DEC_GRID:
                    for floor in FLOOR_GRID:
                        out.append(dict(idx=int(idx), model=str(model), q=float(q),
                                        k=int(k), dec=float(dec), floor=floor))
                        idx += 1
    if len(out) != 96:
        raise RuntimeError(f"grid size != 96: {len(out)}")
    return out


def pbo64_configs():
    """PBO-сетка = 64 (AMEND A-B2). Фиксированный порядок перечисления
    (документация в коде):

    1) 48 конфигов floor=-0.02, в порядке grid_configs (model->q->k->dec);
    2) 16 конфигов floor=None, dec=0.65, k in {3,4}, model in {logit,gbdt},
       q in Q_GRID, в порядке (model->q->k).
    Ти-брейк в CSCV — первый по этому порядку (`np.argmax` первого максимума).
    """
    out = [c for c in grid_configs() if c["floor"] == -0.020]
    out += [c for c in grid_configs()
            if c["floor"] is None and c["dec"] == 0.65 and c["k"] in (3, 4)]
    if len(out) != 64:
        raise RuntimeError(f"pbo grid size != 64: {len(out)}")
    return out


def cfg_str(c):
    return (f"{c['model']}/q{c['q']}/k{c['k']}/dec{c['dec']}/floor{c['floor']}")


def _cfg_order_str(cfg):
    """(sort key) порядок cfg для детерминированной сортировки в отчёте.
    cfg — либо dict (model/q/k/dec/floor), либо кортеж ключей в том же порядке."""
    if isinstance(cfg, dict):
        model, q, k, dec, floor = (cfg["model"], cfg["q"], cfg["k"],
                                   cfg["dec"], cfg["floor"])
    else:
        model, q, k, dec, floor = cfg
    m = {"logit": 0, "gbdt": 1}
    return (m[model], float(q), int(k), float(dec),
            -1.0 if floor is None else float(floor))


# --- per-slot фичи / target (PIT) ---------------------------------------------

def _session_id(h):
    return 0 if h < 11 else (1 if h < 14 else 2)


def _skew(r):
    return float(pd.Series(r).skew())


def _rolling_features(mk, v):
    """Causal rolling-фичи (mk_ma3, mk_ma12, mk_z, v_z); rolling — только прошлое
    (causal по индексу; сдвиг не требуется). Возвращает (n, 4) в порядке 14..17."""
    m = pd.Series(np.asarray(mk, dtype=float))
    vv = pd.Series(np.asarray(v, dtype=float))
    outs = {
        "mk_ma3": m.rolling(3, min_periods=2).mean(),
        "mk_ma12": m.rolling(12, min_periods=6).mean(),
        "mk_z": (m - m.rolling(120, min_periods=60).mean())
                / (m.rolling(120, min_periods=60).std() + 1e-12),
        "v_z": (vv - vv.rolling(120, min_periods=60).mean())
               / (vv.rolling(120, min_periods=60).std() + 1e-12),
    }
    return pd.DataFrame(outs).to_numpy(dtype=np.float64)


def _slot_arrays(g, ret24m, hour, v, mk, n):
    """Per-slot сырые фичи (n, N_FEATURES) и таргет ev1 (n,) [до масштабирования].

    ev1[i] = sign(s[top|s-mu|] - mu) * ret_net_h24[top] (probe-plan-decompose).
    Фичи — функции скора/одновременных данных слота (PIT). NaN заполняются
    медианой конкретной базы (fit/train) на шаге масштабирования.
    """
    raw = np.full((n, N_FEATURES), np.nan, dtype=np.float64)
    ev1 = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        row = g[i]
        ok = np.isfinite(row) & np.isfinite(ret24m[i])
        if ok.sum() < MIN_NAMES_SLOT:
            continue
        idx = np.flatnonzero(ok)
        r = row[idx]
        mu = float(np.mean(r))
        dev = np.abs(r - mu)
        sd = float(np.std(r))
        if not np.isfinite(sd) or sd <= 0:
            continue
        j = idx[int(np.argmax(dev))]
        ev1[i] = np.sign(r[int(np.argmax(dev))] - mu) * ret24m[i, j]
        q75 = float(np.quantile(dev, 0.75))
        raw[i, 0] = dev.max() / (sd + 1e-12)                       # conv
        raw[i, 1] = sd                                             # sd_g
        raw[i, 2] = float(v[i]) if np.isfinite(v[i]) else np.nan   # v
        raw[i, 3] = float(idx.size)                                # n_names
        raw[i, 4] = float(hour[i])                                 # hour
        raw[i, 5] = float(mk[i]) if np.isfinite(mk[i]) else np.nan  # mk
        raw[i, 6] = float(hour[i] >= 11)                           # h11
        raw[i, 7] = float(hour[i])                                 # hour_int
        raw[i, 8] = float(max(hour[i] - _SESSION_OPEN_HOUR, 0))    # since_open
        raw[i, 9] = float(_session_id(int(hour[i])))               # session_id
        raw[i, 10] = float(np.mean(r > mu) - np.mean(r < mu))      # breadth_net
        raw[i, 11] = float(np.mean(dev > q75))                     # breadth_top
        raw[i, 12] = float(np.quantile(r, 0.90) - np.quantile(r, 0.10))  # p90_p10
        raw[i, 13] = _skew(r)                                      # skew_s
    rol = _rolling_features(mk, v)                                 # 14..17
    raw[:, 14] = rol[:, 0]   # mk_ma3
    raw[:, 15] = rol[:, 1]   # mk_ma12
    raw[:, 16] = rol[:, 2]   # mk_z
    raw[:, 17] = rol[:, 3]   # v_z
    return raw, ev1


def _fit_select_split(day, trm):
    """fit/select по ~60/40 % дней train-части фолда (AMEND A-B1)."""
    tr_days = np.array(sorted({pd.Timestamp(day[i]).normalize()
                               for i in np.flatnonzero(trm)}))
    if len(tr_days) < 4:
        raise RuntimeError(f"train days fold < 4: {len(tr_days)}")
    k = int(np.floor(len(tr_days) * FIT_FRAC))
    k = max(k, 1)
    k = min(k, len(tr_days) - 1)
    boundary = tr_days[k]  # первый день select-окна
    fitmask = trm & (day < boundary)
    selectmask = trm & (day >= boundary)
    if not fitmask.any() or not selectmask.any():
        raise RuntimeError("пустой fit/select после сплита")
    return fitmask, selectmask


@lru_cache(maxsize=1)
def _shared():
    """Данные/сырые фичи/маски/фолды (read-only; per-process кэш; воркер грузит
    через s0._load()). Масштабирование — отдельно по базе (fit/train/global)."""
    panel, ep, _S_n1, *_rest, orc, ret24m, mk, atr = s0._load()
    Sd = {kk: vv.astype(np.float64) for kk, vv in np.load(
        ROOT / "reports/surge-p2-20261225-real-b.S.npz").items()}
    G = Sd["gbdt70"]                              # скор-фикс gbdt70 (frozen, как есть)
    hidx = np.asarray(panel.hidx)                 # datetime64[ns] (as-is, PIT)
    hour = np.asarray(panel.slot_hour, dtype=int)
    day = r1.slot_day_arr(panel)
    mk = np.asarray(mk, dtype=np.float64)
    v = pd.Series(mk).rolling(60, min_periods=30).std().to_numpy()
    q90v = float(np.nanquantile(v[hidx <= s0.TRAIN_END], 0.90))
    M_BOTH = np.where(np.isfinite(v), (hour >= 11) & (v <= q90v), True).astype(bool)
    folds_raw, train_days, c = r1.build_folds(panel)
    tr_all = (hidx <= s0.TRAIN_END).astype(bool)
    raw, ev1 = _slot_arrays(G, np.asarray(ret24m), hour, v, mk, panel.n)
    finite_ev1 = np.isfinite(ev1)
    folds = []
    for fo in folds_raw:
        fo2 = dict(fo)
        if int(fo2["trainmask"].sum()) == 0:
            # fold 0 — warm-up: нет train-части -> fit/select пустые
            fo2["fitmask"] = np.zeros(panel.n, bool)
            fo2["selectmask"] = np.zeros(panel.n, bool)
            fo2["fit_lo"] = fo2["fit_hi"] = fo2["sel_lo"] = fo2["sel_hi"] = None
            fo2["n_fit"] = fo2["n_select"] = 0
        else:
            fo2["fitmask"], fo2["selectmask"] = _fit_select_split(day, fo2["trainmask"])
            fo2["fit_lo"] = pd.Timestamp(day[np.flatnonzero(fo2["fitmask"])].min())
            fo2["fit_hi"] = pd.Timestamp(day[np.flatnonzero(fo2["fitmask"])].max())
            fo2["sel_lo"] = pd.Timestamp(day[np.flatnonzero(fo2["selectmask"])].min())
            fo2["sel_hi"] = pd.Timestamp(day[np.flatnonzero(fo2["selectmask"])].max())
            fo2["n_fit"] = int(fo2["fitmask"].sum())
            fo2["n_select"] = int(fo2["selectmask"].sum())
        # usable: в fit-окне есть хотя бы один M2-таргет ev1 (и в train-части)
        fo2["usable"] = bool((fo2["fitmask"] & finite_ev1).sum() > 0
                             and (fo2["trainmask"] & finite_ev1).sum() > 0)
        folds.append(fo2)
    return dict(panel=panel, ep=ep, G=G, atr=atr, mk=mk, hidx=hidx, day=day,
                hour=hour, v=v, q90=q90v, M_BOTH=M_BOTH, folds=folds,
                train_days=train_days, c=c, tr_all=tr_all, n=panel.n, m=panel.m,
                raw=raw, ev1=ev1, finite_ev1=finite_ev1,
                usable_folds=[int(fo["f"]) for fo in folds
                              if fo["f"] >= 1 and fo["usable"]])


def _scaled(sh, mask):
    """Масштабирование сырых фич по базе mask (fit/train/global): NaN -> медиана
    базы, z-скор по mean/std базы (PIT)."""
    med = np.nanmedian(sh["raw"][mask], axis=0)[np.newaxis, :]
    r = np.where(np.isfinite(sh["raw"]), sh["raw"], np.broadcast_to(med, sh["raw"].shape))
    mu = r[mask].mean(axis=0)
    sd = r[mask].std(axis=0) + 1e-12
    return ((r - mu) / sd).astype(np.float64)


# --- M2 модели (детерминированные) --------------------------------------------

def fit_logit(A, b, lam=1.0, iters=600, lr=0.2):
    """Logit (жёсткий GD, L2 lambda=1.0, 600 итераций, lr=0.2) — verbatim probe."""
    A1 = np.c_[np.ones(len(A)), A]
    w = np.zeros(A1.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-A1 @ w))
        w -= lr * (A1.T @ (p - b) / len(b) + lam * np.r_[0.0, w[1:]] / len(b))
    return w


def _logit_p(Z, w):
    return 1 / (1 + np.exp(-(np.c_[np.ones(len(Z)), Z] @ w)))


def _gbdt_fit(Z, y):
    """GBDT: XGB histogram (<=200 дер, lr 0.05, max_depth 4, mcw 100, seed,
    n_jobs=1); fallback — HistGradientBoostingClassifier (тот же cfg)."""
    if _XGB_OK:
        m = _XGB(n_estimators=200, learning_rate=0.05, max_depth=4,
                 min_child_weight=100, n_jobs=1, tree_method="hist",
                 eval_metric="logloss", random_state=SEED, verbosity=0,
                 seed_per_iteration=False)
        m.fit(Z, y)
    else:
        m = _HGB(max_iter=200, learning_rate=0.05, max_leaf_nodes=16,
                 min_samples_leaf=100, random_state=SEED)
        m.fit(Z, y)
    return m


def _model_p(model, m_or_w, Z):
    if model == "logit":
        return np.asarray(_logit_p(Z, m_or_w), dtype=np.float64)
    return np.asarray(m_or_w.predict_proba(Z)[:, 1], dtype=np.float64)


@lru_cache(maxsize=96)
def _p_hat2(phase, fold, model):
    """p_hat (n,): M2 model, обученная ТОЛЬКО на train-подмножестве:
      phase='sel'  -> fitmask фолда (масштаб fit);     fold = 1..7
      phase='oof'  -> train-часть фолда (масштаб train-части); fold = 1..7
      phase='final'-> весь train <= TRAIN_END (масштаб global); fold = None
    Предсказание на всех n слотов; детерминированно (logit строго; GBDT n_jobs=1).
    """
    sh = _shared()
    if phase == "final":
        base = sh["tr_all"]
        sub = base & sh["finite_ev1"]
    else:
        fo = sh["folds"][int(fold)]
        base = fo["fitmask"] if phase == "sel" else fo["trainmask"]
        sub = base & sh["finite_ev1"]
    Z = _scaled(sh, base)
    y = (sh["ev1"] > 0).astype(float)
    if sub.sum() == 0:
        raise RuntimeError(f"пустое train-подмножество ({phase},{fold})")
    if model == "logit":
        return np.asarray(_logit_p(Z, fit_logit(Z[sub], y[sub])), dtype=np.float64)
    return np.asarray(_gbdt_fit(Z[sub], y[sub]).predict_proba(Z)[:, 1], dtype=np.float64)


# --- книга судьи + метрики окон -----------------------------------------------

def _run_judge(sh, cfg, allow, tag=""):
    res = judge_hh_v5(sh["panel"], np.array(sh["G"], dtype=np.float64, copy=True),
                      entry_map=sh["ep"], signed=True, k=int(cfg["k"]), liq=True,
                      guards=True, warmup_days=60, sl=s0.SL_ATR, tp_mult=4.0,
                      H=s0.H_CANON, wall_cap=s0.WALL_CANON, atr=sh["atr"],
                      k_sl=K_SL, sl_floor=s0.SL_ATR, tp_rule="4sl",
                      risk_sum_cap=0.05, allow=allow,
                      sizing_dec=cfg["dec"], floor_mtd=cfg["floor"])
    assert res.audit["n_test_in_aggregates"] == 0, f"n_test!=0 в {tag}"
    return res


def _window_metrics(sh, res, d0, d1):
    """Метрики книги res за окно [d0, d1]: mean/worst/months/cost/avg_eq/n.
    cost — пуловая база (ADR-0056): 100·costs_total/(avg_eq_win·months_win)."""
    eq = np.asarray(res.eq, dtype=float)
    mm = s0._month_metrics_in(eq, sh["hidx"], d0, d1)
    if mm is None or mm["months"] == 0:
        return None
    s = pd.Series(eq, index=sh["hidx"]).dropna()
    eqw = s[(s.index >= d0) & (s.index <= d1)]
    avg_eq = float(eqw.mean()) if len(eqw) else 1.0
    cost = (100.0 * float(res.costs) / (avg_eq * int(mm["months"]))
            if avg_eq > 0 else None)
    return dict(mean=float(mm["mean_pct"]), worst=float(mm["worst_pct"]),
                months=int(mm["months"]), cost=cost, avg_eq=avg_eq,
                n=int(len(res.trade_geo)))


def _eval_window_returns(sh, res, d0, d1):
    """Месячные доходности книги res (доли) в окне [d0, d1]."""
    mr = r1._month_series(np.asarray(res.eq, dtype=float), sh["hidx"])
    return mr[(mr.index >= d0) & (mr.index <= d1)]


# --- multiprocessing: общая нуль-раздача, воркеры ------------------------------

_W_PERM = None


def _init_worker(perm_idx):
    global _W_PERM
    _W_PERM = perm_idx


def _book_nested_task(task):
    """Отбор: fold x (model,q,k,dec,floor) на select-окне (AMEND A-B1)."""
    sh = _shared()
    f = int(task["fold"])
    fo = sh["folds"][f]
    cfg = dict(k=int(task["k"]), dec=float(task["dec"]),
               floor=(None if task["floor"] is None else float(task["floor"])))
    p_hat = _p_hat2("sel", f, task["model"])
    thr = float(np.quantile(p_hat[fo["fitmask"]], float(task["q"])))
    allow = fo["selectmask"] & sh["M_BOTH"] & (p_hat >= thr)
    res = _run_judge(sh, cfg, allow, tag=f"sel f{f}")
    wm = _window_metrics(sh, res, fo["sel_lo"], fo["sel_hi"])
    if wm is None:
        return dict(idx=int(task["idx"]), fold=f, select_mean=None,
                    select_worst=None, select_cost=None)
    return dict(idx=int(task["idx"]), fold=f, select_mean=wm["mean"],
                select_worst=wm["worst"], select_cost=wm["cost"])


def _book_oof_task(task):
    """OOF-книга фолда: рефит M2 на ВСЕЙ train-части, порог по train-части,
    allow = evalmask & M_BOTH & p_hat>=thr (AMEND A-B1)."""
    sh = _shared()
    f = int(task["fold"])
    fo = sh["folds"][f]
    cfg = dict(k=int(task["k"]), dec=float(task["dec"]),
               floor=(None if task["floor"] is None else float(task["floor"])))
    p_hat = _p_hat2("oof", f, task["model"])
    thr = float(np.quantile(p_hat[fo["trainmask"]], float(task["q"])))
    allow = fo["evalmask"] & sh["M_BOTH"] & (p_hat >= thr)
    res = _run_judge(sh, cfg, allow, tag=f"oof f{f}")
    win = _eval_window_returns(sh, res, pd.Timestamp(fo["start_day"]),
                               pd.Timestamp(fo["end_day"]))
    wm = _window_metrics(sh, res, pd.Timestamp(fo["start_day"]),
                         pd.Timestamp(fo["end_day"]))
    return dict(fold=f, win_index=[str(x) for x in win.index],
                win_values=list(np.asarray(win, dtype=float)),
                costs_f=float(res.costs),
                avg_eq_f=(wm["avg_eq"] if wm else 1.0),
                months_f=(wm["months"] if wm else int(len(win))),
                n_f=int(len(res.trade_geo)), thr=float(thr))


def _book_placebo_task(task):
    """Placebo: пермутация p_hat по слотам, per-fold eval-книга (тот же объём)."""
    sh = _shared()
    f = int(task["fold"])
    fo = sh["folds"][f]
    cfg = dict(k=int(task["k"]), dec=float(task["dec"]),
               floor=(None if task["floor"] is None else float(task["floor"])))
    p_hat = _p_hat2("oof", f, task["model"])
    p_perm = p_hat[_W_PERM[int(task["i"])]]
    allow = fo["evalmask"] & sh["M_BOTH"] & (p_perm >= float(task["thr"]))
    res = _run_judge(sh, cfg, allow, tag=f"placebo i{int(task['i'])} f{f}")
    win = _eval_window_returns(sh, res, pd.Timestamp(fo["start_day"]),
                               pd.Timestamp(fo["end_day"]))
    return dict(i=int(task["i"]), fold=f,
                win_index=[str(x) for x in win.index],
                win_values=list(np.asarray(win, dtype=float)))


# --- статистика (чистые функции; переиспользуются тестами) --------------------

def select_by_rule(scored):
    """Правило выбора конфига фолда (AMEND A-B1): max select-mean при
    select-worst >= -2.5 И select-cost <= 0.27; пустое допустимое -> fold_fail
    (max-mean из доступных); ти-брейк — фиксированный порядок сетки (idx).
    scored — список dict с ключами idx, select_mean, select_worst, select_cost.
    Возвращает (best, fold_fail)."""
    valid = [s for s in scored
             if s["select_mean"] is not None and s["select_worst"] is not None
             and s["select_cost"] is not None
             and s["select_worst"] >= VALID_WORST and s["select_cost"] <= VALID_COST]
    pool = valid if valid else [s for s in scored if s["select_mean"] is not None]
    pool = pool if pool else scored
    fold_fail = not valid
    best = min(pool, key=lambda s: (-float(s["select_mean"] or -1e9), int(s["idx"])))
    return best, bool(fold_fail)


def pool_metric(win_frags):
    """Пул fold-eval месячных доходностей -> mean/p5/worst/dd/months (%).
    Конкатенация: граничные месяцы соседних блоков могут дублироваться (краевой
    эффект per-fold рестарта) — документировано; n сообщается по сырому пулу."""
    p = pd.concat([w for w in win_frags if w is not None and len(w)]).dropna()
    if len(p) == 0:
        return None
    return {"months": int(len(p)),
            "mean": round(float(p.mean() * 100), 3),
            "p5": round(float(p.quantile(0.05) * 100), 2),
            "worst": round(float(p.min() * 100), 2),
            "dd": round(r1._maxdd_from_returns(p) * 100, 2)}


def pooled_cost(oof_rows):
    """cost = 100·Σ_f costs_f / Σ_f (avg_eq_f·months_f) (AMEND A-B1)."""
    denom = sum(float(r["avg_eq_f"]) * int(r["months_f"]) for r in oof_rows)
    if denom <= 0:
        return None
    return 100.0 * sum(float(r["costs_f"]) for r in oof_rows) / denom


def ci_bootstrap(m_ret, B=B_BOOT, seed=SEED):
    """Month-block bootstrap: 95% LB(mean) (B altre — отчёт)."""
    return r2.ci_bootstrap(pd.Series(np.asarray(m_ret, dtype=float)), B=B, seed=seed)


def placebo_pvalue(fact_mean_pct, placebo_means_pct):
    """P(mean_placebo >= mean_fact) = (#>=)/n."""
    return r2.placebo_pvalue(fact_mean_pct, np.asarray(placebo_means_pct, float))


def screen_evg_bp(ev1, allow):
    """Экран EVg разрешённых слотов (bp): mean ev1 в allow (NaN исключены)."""
    a = np.asarray(allow, bool)
    if not a.any():
        return float("nan")
    return float(np.nanmean(np.asarray(ev1, float)[a]) * 1e4)


def cscv_book_pbo(Ms, Ws, Cs, n_configs):
    """PBO на КНИГЕ выбора (AMEND A-B2): Ms/Ws/Cs — (n_configs x T) select-окно
    mean/worst/cost по usable фолдам; все C(T,3) сплитов фолдов пополам
    (IS=3, OOS=T-3); правило выбора — реальное (max mean s.t. worst>=-2.5 и
    cost<=0.27; пустое — max-mean; ти-брейк — первый по фиксированному порядку
    перечисления). PBO = доля сплитов, где выбранный (на IS) < медианы OOS.
    T = len(usable_folds); для данных R3a это 5 (фолды 3..7) → C(5,3)=10."""
    M, W, C = np.asarray(Ms, float), np.asarray(Ws, float), np.asarray(Cs, float)
    T = M.shape[1]
    if T < 2:
        raise ValueError(f"cscv needs >= 2 folds: {T}")
    n_worse, n_splits = 0, 0
    for is_g in itertools.combinations(range(T), PBO_IS):  # IS = 3 фолда, C(T,3)
        is_mask = np.zeros(T, bool)
        is_mask[list(is_g)] = True
        oos = ~is_mask
        is_mean = np.nanmean(M[:, is_mask], axis=1)
        is_worst = np.nanmin(W[:, is_mask], axis=1)
        is_cost = np.nanmean(C[:, is_mask], axis=1)
        good = (np.isfinite(is_mean) & np.isfinite(is_worst) & np.isfinite(is_cost)
                & (is_worst >= VALID_WORST) & (is_cost <= VALID_COST))
        if good.any():
            cand = np.flatnonzero(good)
            sel = int(cand[int(np.argmax(is_mean[cand]))])  # первый максимум
        else:
            fin = np.flatnonzero(np.isfinite(is_mean))
            if len(fin) == 0:
                continue
            sel = int(fin[int(np.argmax(is_mean[fin]))])
        oos_mean = np.where(np.isfinite(M[:, oos].mean(axis=1)),
                            M[:, oos].mean(axis=1), -np.inf)
        med = float(np.median(oos_mean[np.isfinite(oos_mean)])) \
            if np.isfinite(oos_mean).any() else -np.inf
        if np.isfinite(oos_mean[sel]) and oos_mean[sel] < med:
            n_worse += 1
        n_splits += 1
    pbo = n_worse / n_splits if n_splits else float("nan")
    cp_cv = float(np.sqrt(pbo * (1 - pbo) / n_splits)) if n_splits else float("nan")
    return {"pbo": round(float(pbo), 4), "cp_cv": round(float(cp_cv), 4),
            "n_splits": int(n_splits), "n_configs": int(n_configs),
            "rule": "max select-mean s.t. worst>=-2.5 and cost<=0.27 (real)",
            "tiebreak": "fixed enumeration order; IS=3 folds (C(T,3))",
            "n_folds": int(T)}


def fdr_bh_qs(p_values):
    """BH по p-values -> (sig_mask, n_rejected, q_bh_min)."""
    return r2.fdr_bh_qs([float(x) for x in p_values])


# --- эксперимент --------------------------------------------------------------

def run_experiment(n_workers=8, use_pool=True):
    """Полный канон R3a (AMEND R3a-1). Детерминирован; elapsed/generated вне payload."""
    t0 = time.time()
    sh = _shared()
    n = sh["n"]
    day = sh["day"]
    max_day = pd.Timestamp(day.max())
    assert max_day.normalize() <= VAL_END.normalize(), "слоты за VAL_END участвуют"
    configs = grid_configs()
    pbo_cfgs = pbo64_configs()
    cfg_index = {(int(c["idx"])): c for c in configs}
    tuple_index = {(c["model"], c["q"], c["k"], c["dec"], c["floor"]): int(c["idx"])
                   for c in configs}

    # ---- parity-контроль подложки (R0: k=8, dec=None, floor=None) -------------
    r_par = _run_judge(sh, dict(k=8, dec=None, floor=None), np.ones(n, bool),
                       tag="parity")
    b_par = s0._book(r_par, 8)
    parity_ok = all(abs(float(b_par[kk]) - float(PARITY_EXPECTED[kk])) < 1e-9
                    for kk in PARITY_EXPECTED)
    parity_control = {"ok": bool(parity_ok), "n": int(b_par["n"]),
                      "evg_bp": b_par["ev_gross_bp"], "mean": b_par["mean_pct"],
                      "p5": b_par["p5_pct"], "worst": b_par["worst_pct"],
                      "dd": b_par["maxdd_pct"]}

    # ---- общая нуль-раздача (единое зерно; пермутации p_hat по слотам) --------
    rng_perm = np.random.default_rng(SEED)
    perm_idx = [rng_perm.permutation(n).astype(np.int64) for _ in range(PLACEBO_N)]

    # ---- детерминизм M2 (final, лог/тесты) ------------------------------------
    sub_all = sh["tr_all"] & sh["finite_ev1"]
    Za = _scaled(sh, sh["tr_all"])
    ya = (sh["ev1"] > 0).astype(float)
    w1 = fit_logit(Za[sub_all], ya[sub_all])
    w2 = fit_logit(Za[sub_all], ya[sub_all])
    logit_det = bool(np.array_equal(_model_p("logit", w1, Za),
                                    _model_p("logit", w2, Za)))
    g1 = _gbdt_fit(Za[sub_all], ya[sub_all])
    g2 = _gbdt_fit(Za[sub_all], ya[sub_all])
    gbdt_det = bool(np.array_equal(_model_p("gbdt", g1, Za),
                                   _model_p("gbdt", g2, Za)))
    model_determinism = {"logit": logit_det, "gbdt": gbdt_det}

    # ---- вложенный отбор (96 x usable, книга на select-окне) ------------------
    usable_folds = [int(f) for f in sh["usable_folds"]]
    excluded_folds = [int(f) for f in range(1, N_FOLDS)
                      if f not in usable_folds]
    assert usable_folds, "нет usable фолдов (fit-таргеты отсутствуют везде)"
    fold_col = {int(f): j for j, f in enumerate(usable_folds)}
    pool = None
    if use_pool and n_workers > 1:
        pool = mp.Pool(processes=int(n_workers), initializer=_init_worker,
                       initargs=(perm_idx,))
    t_n1 = time.time()
    tasks = [dict(idx=int(c["idx"]), fold=int(f), model=c["model"], q=c["q"],
                  k=c["k"], dec=c["dec"], floor=c["floor"])
             for f in usable_folds for c in configs]
    if pool is not None:
        results = pool.map(_book_nested_task, tasks, chunksize=8)
    else:
        _init_worker(perm_idx)
        results = [_book_nested_task(t) for t in tasks]
    Msel = np.full((len(configs), len(usable_folds)), np.nan)
    Wsel = np.full((len(configs), len(usable_folds)), np.nan)
    Csel = np.full((len(configs), len(usable_folds)), np.nan)
    acc = {}
    for r in results:
        ci2 = int(r["idx"])
        fi = fold_col[int(r["fold"])]
        acc.setdefault(int(r["fold"]), []).append(r)
        Msel[ci2, fi] = r["select_mean"]
        Wsel[ci2, fi] = r["select_worst"]
        Csel[ci2, fi] = r["select_cost"]
    per_fold = []
    for f in usable_folds:
        scored = acc[f]
        best, fold_fail = select_by_rule(scored)
        sel_cfg = cfg_index[int(best["idx"])]
        per_fold.append(dict(
            fold=int(f), cfg=cfg_str(sel_cfg),
            selected=dict(model=sel_cfg["model"], q=sel_cfg["q"], k=sel_cfg["k"],
                          dec=sel_cfg["dec"], floor=sel_cfg["floor"]),
            select_mean=best["select_mean"], select_worst=best["select_worst"],
            select_cost=best["select_cost"], fold_fail=fold_fail))
        print(f"  fold {f}: {cfg_str(sel_cfg)} sel_mean {best['select_mean']} "
              f"sel_worst {best['select_worst']} sel_cost {best['select_cost']} "
              f"fail={fold_fail} [{time.time()-t0:.0f}s]", flush=True)
    t_nested = time.time() - t_n1

    # ---- разброс / модальные ---------------------------------------------------
    sel_cfgs = [dict(pf["selected"]) for pf in per_fold]
    cnt_full = Counter((c["model"], c["q"], c["k"], c["dec"], c["floor"])
                       for c in sel_cfgs)
    uniq_items = sorted(cnt_full.items(),
                        key=lambda kv: (-kv[1], _cfg_order_str(kv[0])))
    unique_configs = [cfg_str(dict(zip(("model", "q", "k", "dec", "floor"), k)))
                      for k, _ in uniq_items]
    n_unique = len(uniq_items)
    stable = n_unique <= 2
    cnt_mq = Counter((c["model"], c["q"]) for c in sel_cfgs)
    mq_order = {k: i for i, k in enumerate(
        (m, qv) for m in MODELS for qv in Q_GRID)}
    modal_mq = min(cnt_mq, key=lambda k: (-cnt_mq[k], mq_order[k]))
    modal_model, modal_q = modal_mq
    cnt_kdf = Counter((int(c["k"]), float(c["dec"]), c["floor"]) for c in sel_cfgs)
    kdf_order = {k: i for i, k in enumerate(
        (kk, dd, ff) for kk in K_GRID for dd in DEC_GRID for ff in FLOOR_GRID)}
    modal_kdf = min(cnt_kdf, key=lambda k: (-cnt_kdf[k], kdf_order[k]))
    modal_k, modal_dec, modal_floor = modal_kdf

    # ---- OOF-книги фолдов (рефит на train-части; пул = primary-ворота) ---------
    t_oof = time.time()
    oof_tasks = [dict(fold=int(pf["fold"]), model=pf["selected"]["model"],
                      q=pf["selected"]["q"], k=pf["selected"]["k"],
                      dec=pf["selected"]["dec"], floor=pf["selected"]["floor"])
                 for pf in per_fold]
    if pool is not None:
        oof_rows = pool.map(_book_oof_task, oof_tasks)
    else:
        oof_rows = [_book_oof_task(t) for t in oof_tasks]
    oof_rows.sort(key=lambda r: int(r["fold"]))
    win_frags = []
    for r in oof_rows:
        win_frags.append(pd.Series(r["win_values"],
                                   index=pd.to_datetime(r["win_index"])))
    pool_m = pool_metric(win_frags)
    oof_cost = pooled_cost(oof_rows)
    oof_n = int(sum(int(r["n_f"]) for r in oof_rows))
    oof_pool = {"mean": pool_m["mean"], "p5": pool_m["p5"],
                "worst": pool_m["worst"], "dd": pool_m["dd"],
                "months": pool_m["months"], "n": oof_n,
                "cost": round(oof_cost, 3) if oof_cost is not None else None,
                "cost_base": "100*sum costs_f/sum(avg_eq_f*months_f) — pool"}
    t_oof_s = time.time() - t_oof

    # ---- стат-слой (CI + placebo + FDR + PBO) ----------------------------------
    t_stat = time.time()
    pfull = pd.concat([w for w in win_frags if w is not None and len(w)]).dropna()
    ci = ci_bootstrap(pfull, B=B_BOOT, seed=SEED)
    ci_ok = bool(ci["lb"] is not None and ci["lb"] > 0)

    # placebo (общие 100 пермутаций; per-fold eval-книга -> пул)
    thr_oof = {int(r["fold"]): float(r["thr"]) for r in oof_rows}
    p_tasks = [dict(i=i, fold=int(pf["fold"]), model=pf["selected"]["model"],
                    k=pf["selected"]["k"], dec=pf["selected"]["dec"],
                    floor=pf["selected"]["floor"], thr=thr_oof[int(pf["fold"])])
               for i in range(PLACEBO_N) for pf in per_fold]
    if pool is not None:
        p_rows = pool.map(_book_placebo_task, p_tasks, chunksize=8)
    else:
        p_rows = [_book_placebo_task(t) for t in p_tasks]
    ph_by_i = {}
    for r in p_rows:
        ph_by_i.setdefault(int(r["i"]), []).append(r)
    placebo_means = []
    for i in sorted(ph_by_i):
        rowmap = {int(r["fold"]): r for r in ph_by_i[i]}
        ordered = [rowmap[int(pf["fold"])] for pf in per_fold]
        frags = [pd.Series(r["win_values"], index=pd.to_datetime(r["win_index"]))
                 for r in ordered]
        pp = pd.concat([w for w in frags if w is not None and len(w)]).dropna()
        placebo_means.append(float(pp.mean() * 100) if len(pp) else None)
    placebo_arr = np.asarray([x for x in placebo_means if x is not None], float)
    fact_mean = float(oof_pool["mean"])
    p_placebo = placebo_pvalue(fact_mean, placebo_arr)
    placebo = {"n_total": PLACEBO_N, "n_used": int(len(placebo_arr)),
               "p_value": round(p_placebo, 4),
               "mean_fact": round(fact_mean, 3),
               "mean_max_placebo": round(float(placebo_arr.max()), 3),
               "n_above": int(np.count_nonzero(placebo_arr >= fact_mean)),
               "p_le_005": bool(p_placebo <= 0.05), "seed": SEED,
               "folds_per_perm": len(per_fold),
               "note": "per-fold eval-книга с пермутированным allow (объём тот же)"}
    placebo_ok = p_placebo <= 0.05

    # FDR (BH) по 8 уникальным (model,q) на экранной метрике (EVg), общая нуль
    p_final = {"logit": _p_hat2("final", None, "logit"),
               "gbdt": _p_hat2("final", None, "gbdt")}
    thr_f = {(m, qv): float(np.quantile(p_final[m][sh["tr_all"]], qv))
             for m in MODELS for qv in Q_GRID}
    stat_real = {}
    for m in MODELS:
        pp = p_final[m]
        for qv in Q_GRID:
            allow = sh["M_BOTH"] & (pp >= thr_f[(m, qv)])
            stat_real[(m, qv)] = screen_evg_bp(sh["ev1"], allow)
    perm_stat = {}
    for i in range(PLACEBO_N):
        for m in MODELS:
            pp = p_final[m][perm_idx[i]]
            for qv in Q_GRID:
                allow = sh["M_BOTH"] & (pp >= thr_f[(m, qv)])
                perm_stat[(m, qv, i)] = screen_evg_bp(sh["ev1"], allow)
    mq_keys = [(m, qv) for m in MODELS for qv in Q_GRID]
    fdr_pvals = []
    for k2 in mq_keys:
        st = stat_real[k2]
        if not np.isfinite(st):
            fdr_pvals.append(1.0)
            continue
        arr = np.asarray([perm_stat[(k2[0], k2[1], i)] for i in range(PLACEBO_N)],
                         dtype=float)
        good = arr[np.isfinite(arr)]
        fdr_pvals.append(float(np.count_nonzero(good >= st) / len(good))
                         if len(good) else 1.0)
    sig_arr, n_sig, q_bh_min = fdr_bh_qs(fdr_pvals)
    sig_mq = [f"{m}/q{q}" for (m, q), sg in zip(mq_keys, sig_arr) if sg]
    fdr_ok = bool(n_sig > 0 and q_bh_min <= FDR_ALPHA)
    fdr = {"axis": "(model,q) — 8 уникальных; ось политики (k,dec,floor) — PBO",
           "n_values": len(mq_keys),
           "stat_real_evg_bp": [round(stat_real[k2], 1) for k2 in mq_keys],
           "p_values": [round(float(x), 4) for x in fdr_pvals],
           "significant": int(n_sig), "significant_mq": sig_mq,
           "q_bh_min": round(float(q_bh_min), 4), "pass_le_010": fdr_ok,
           "null": {"shared_perms": PLACEBO_N, "seed": SEED},
           "stat": "screen EVg (mean ev1 in allow; только диагностика/нуль)"}

    # PBO/CSCV на книге выбора (64 конфига, 35 сплитов)
    pbo_idx = [int(tuple_index[(c["model"], c["q"], c["k"], c["dec"], c["floor"])])
               for c in pbo_cfgs]
    pbo = cscv_book_pbo(Msel[pbo_idx, :], Wsel[pbo_idx, :], Csel[pbo_idx, :],
                        len(pbo_cfgs))
    pbo_ok = bool(pbo["pbo"] <= PBO_WORSE_Q and pbo["cp_cv"] <= PBO_WORSE_Q)
    t_stat_layer = time.time() - t_stat

    # ---- deployment-книга (справочно + by-year гейт, in-sample для M2) ---------
    t_dep = time.time()
    p_f = _p_hat2("final", None, modal_model)
    thr_deploy = float(np.quantile(p_f[sh["tr_all"]], float(modal_q)))
    allow_dep = sh["M_BOTH"] & (p_f >= thr_deploy)
    dep_cfg = dict(k=int(modal_k), dec=float(modal_dec),
                   floor=(None if modal_floor is None else float(modal_floor)))
    dep_res = _run_judge(sh, dep_cfg, allow_dep, tag="deployment")
    b_dep = s0._book(dep_res, int(modal_k))
    dep_eq = np.asarray(dep_res.eq, dtype=float)
    dep_mr = r1._month_series(dep_eq, sh["hidx"])
    dep_months = int(len(dep_mr))
    dep_cost_pooled = (100.0 * float(dep_res.costs) / dep_months
                       if dep_months else None)
    by_year = r1._by_year(dep_eq, sh["hidx"], dep_res.trade_geo, day)
    n_positive_years = int(sum(1 for y in YEARS
                               if (by_year[str(y)]["mean"] or 0.0) > 0))
    by_year_5of7 = n_positive_years >= G_BY_YEAR
    pass_2025 = bool(by_year["2025"]["mean"] is not None
                     and by_year["2025"]["mean"] > 0)
    val_m = s0._month_metrics_in(dep_eq, sh["hidx"],
                                 pd.Timestamp(s0.FIRST_VAL_DAY), s0.VAL_END)
    val_segment = {"mean": val_m["mean_pct"] if val_m else None,
                   "worst": val_m["worst_pct"] if val_m else None,
                   "dd": val_m["maxdd_pct"] if val_m else None,
                   "months": int(val_m["months"]) if val_m else 0}
    t_dep_s = time.time() - t_dep

    if pool is not None:
        pool.close()
        pool.join()

    # ---- ворота G-R3a ----------------------------------------------------------
    gates = {
        "mean_ge_3": bool(oof_pool["mean"] is not None and oof_pool["mean"] >= G_MEAN),
        "p5_ge_-3": bool(oof_pool["p5"] is not None and oof_pool["p5"] >= G_P5),
        "worst_ge_-2.5": bool(oof_pool["worst"] is not None
                              and oof_pool["worst"] >= G_WORST),
        "maxdd_ge_-10": bool(oof_pool["dd"] is not None and oof_pool["dd"] >= G_DD),
        "cost_le_0.27": bool(oof_pool["cost"] is not None
                             and oof_pool["cost"] <= G_COST),
        "n_ge_100": bool(oof_n >= G_N),
        "ci_lb_gt_0": ci_ok,
    }
    gates_book_pass = bool(all(gates.values()))
    g = {"book_pool_gates": gates, "book_pool_pass": gates_book_pass,
         "placebo_le_005": placebo_ok, "fdr_q_le_010": fdr_ok,
         "pbo_le_02": pbo_ok, "by_year_5of7_deployment": by_year_5of7,
         "pass": bool(gates_book_pass and placebo_ok and fdr_ok and pbo_ok
                      and by_year_5of7)}

    report = {
        "generated_by": "scripts/diag/surge_r3a_20261227.py",
        "dataset": "df-h1-20261220", "trial": TRIAL, "amend": AMEND,
        "n_test_read": 0, "val_end": str(VAL_END.date()),
        "config": {
            "models": list(MODELS), "q": list(Q_GRID), "k": list(K_GRID),
            "dec": list(DEC_GRID), "floor": ["None", "-0.02"], "n_grid": 96,
            "pbo_grid_n": 64,
            "pbo_grid_order": "(1) 48 x floor=-0.02 (model->q->k->dec); "
                              "(2) 16 x floor=None, dec=0.65, k in {3,4} "
                              "(model->q->k)",
            "features": list(FEATURE_NAMES), "n_features": int(N_FEATURES),
            "feature_count_note": _DEVIATION_NOTE,
            "k_sl": K_SL, "geometry": "TP=4SL, SL=max(2%, k_sl*ATR20)",
            "seed": SEED,
        },
        "grid": [cfg_str(c) for c in configs],
        "fold_split": {"fit_frac": FIT_FRAC, "fit_frac_note":
                       "train-часть фолда: первые ~60 % дней = fit, последние "
                       "~40 % = select (хронологический сплит)"},
        "usable_folds": usable_folds,
        "excluded_folds": excluded_folds,
        "coverage_note": _COVERAGE_NOTE,
        "trivial": {"n_slots": int(n), "n_names": int(sh["m"]),
                    "vol_q90_train": round(float(sh["q90"]), 6),
                    "n_test_in_aggregates":
                        int(r_par.audit["n_test_in_aggregates"]),
                    "first_val_day": str(s0.FIRST_VAL_DAY.date())},
        "wfcv": {"n_folds": N_FOLDS, "purge": PURGE, "embargo": EMBARGO},
        "selection_rule": {"max_mean": True, "worst_ge": VALID_WORST,
                           "cost_le": VALID_COST,
                           "fold_fail_fallback": "max-mean из доступных",
                           "tiebreak": "fixed grid order (idx)"},
        "model_determinism": model_determinism,
        "model": {"xgb_ok": bool(_XGB_OK), "notes": _XGB_NOTES,
                  "logit": "GD L2 lam=1.0 iters=600 lr=0.2",
                  "gbdt": "XGB hist <=200 lr=0.05 md=4 mcw=100 seed n_jobs=1"},
        "per_fold_selection": [
            {k2: pf[k2] for k2 in ("fold", "selected", "cfg", "select_mean",
                                   "select_worst", "select_cost", "fold_fail")}
            for pf in per_fold],
        "fold_spread": {"unique_configs": unique_configs, "n": int(n_unique),
                        "stable": bool(stable)},
        "modal": dict(model=modal_model, q=modal_q, k=modal_k,
                      dec=modal_dec, floor=modal_floor),
        "nested_surface": {"n_configs": len(configs),
                           "n_folds": len(usable_folds),
                           "note": "S[c,f] = select-окно mean (используется в PBO)"},
        "oof_pool": oof_pool,
        "gates": gates, "book_pool_pass": gates_book_pass,
        "ci": ci, "ci_ok": ci_ok,
        "placebo": placebo, "placebo_ok": placebo_ok,
        "fdr": fdr, "fdr_ok": fdr_ok,
        "pbo": pbo, "pbo_ok": pbo_ok,
        "deployment": {
            "in_sample_note": "deployment refit на всем train — IN-SAMPLE для M2 "
                              "(не ворота; by-year — гейт)",
            "modal": dict(model=modal_model, q=modal_q, k=modal_k,
                          dec=modal_dec, floor=modal_floor),
            "thr_deploy": round(float(thr_deploy), 6),
            "mean": b_dep["mean_pct"], "p5": b_dep["p5_pct"],
            "worst": b_dep["worst_pct"], "dd": b_dep["maxdd_pct"],
            "n": int(b_dep["n"]), "evg_bp": b_dep["ev_gross_bp"],
            "cost_judge_avg_eq": b_dep["cost_drag_pct"],
            "cost_pooled_to_start_nav": (round(dep_cost_pooled, 3)
                                         if dep_cost_pooled is not None else None),
            "months": dep_months,
            "by_year": by_year, "n_positive_years": n_positive_years,
            "by_year_5of7": by_year_5of7, "pass_2025": pass_2025,
            "val_segment": val_segment},
        "parity_control": parity_control,
        "timing": {"nested_selection_s": round(t_nested, 1),
                   "oof_books_s": round(t_oof_s, 1),
                   "stat_layer_s": round(t_stat_layer, 1),
                   "deployment_s": round(t_dep_s, 1)},
        "g": g,
        "expected": {"mean_ge": G_MEAN, "p5_ge": G_P5, "worst_ge": G_WORST,
                     "maxdd_ge": G_DD, "cost_le": G_COST, "n_ge": G_N,
                     "ci_lb_gt_0": True, "placebo_p_le": 0.05,
                     "fdr_q_le": FDR_ALPHA, "pbo_le": PBO_WORSE_Q,
                     "by_year_5of7": G_BY_YEAR},
        "deviations": [_DEVIATION_NOTE, _COVERAGE_NOTE],
    }
    print(f"  nested {t_nested:.0f}s, oof {t_oof_s:.0f}s, stat {t_stat_layer:.0f}s, "
          f"deploy {t_dep_s:.0f}s, total {time.time()-t0:.0f}s", flush=True)
    return report


# --- CLI ----------------------------------------------------------------------

def _payload_sha(report):
    """SHA256 детерминированного payload. Исключены: generated_utc/elapsed_s/
    payload_sha256 + timing (wall-clock breakdown, не научный вывод; как elapsed_s).
    Без исключения timing канон==RERUN x2 неудовлетворим по построению."""
    _ph = {k: v for k, v in report.items()
           if k not in ("generated_utc", "elapsed_s", "payload_sha256", "timing")}
    return hashlib.sha256(
        json.dumps(_ph, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()


def _md(report, payload, elapsed):
    z = report
    pf = [f"f{p['fold']}: {p['cfg']} (mean {p['select_mean']}, worst "
          f"{p['select_worst']}, cost {p['select_cost']}, fail={p['fold_fail']})"
          for p in z["per_fold_selection"]]
    L = [
        "# surge-r3a-20261227 — вложенный отбор слот-тайминг-модели M2 "
        f"({z['trial']}; {z['amend']})", "",
        f"- payload_sha256: `{payload}` · elapsed_s: {elapsed} · n_test_read: 0", "",
        f"- фичи: {z['config']['n_features']} "
        f"({', '.join(z['config']['features'])})\n- {z['config']['feature_count_note']}", "",
        f"- usable фолды: {z['usable_folds']} · excluded: {z['excluded_folds']}\n"
        f"- {z['coverage_note']}", "",
        f"## G-R3a: pass={z['g']['pass']}",
        f"- fold-OOF-пул (7 фолдов): `{json.dumps(z['oof_pool'], ensure_ascii=False)}`", "",
        f"- ворота пула: `{json.dumps(z['gates'], ensure_ascii=False)}` "
        f"book_pool_pass={z['book_pool_pass']}", "",
        f"- CI LB: `{json.dumps(z['ci'], ensure_ascii=False)}` ok={z['ci_ok']}",
        f"- placebo: `{json.dumps(z['placebo'], ensure_ascii=False)}` ok={z['placebo_ok']}",
        f"- FDR: axis={z['fdr']['axis']} · n_sig={z['fdr']['significant']} "
        f"q_bh_min={z['fdr']['q_bh_min']} ok={z['fdr_ok']}",
        f"- PBO/CSCV (книга выбора, 64 конфига): "
        f"`{json.dumps(z['pbo'], ensure_ascii=False)}` ok={z['pbo_ok']}",
        f"- by-year (deployment, гейт): {z['deployment']['n_positive_years']}/7 "
        f"ok={z['deployment']['by_year_5of7']} 2025={z['deployment']['pass_2025']}", "",
        f"## Модальный конфиг (deployment): {json.dumps(z['modal'], ensure_ascii=False)}", "",
        f"## per_fold_selection", "",
        "```", "\n".join(pf), "```", "",
        f"## deployment-книга (справочно, IN-SAMPLE для M2)",
        f"- `{json.dumps({k: z['deployment'][k] for k in ('modal','mean','p5','worst','dd','n','evg_bp','cost_judge_avg_eq','months','val_segment')}, ensure_ascii=False)}`", "",
        f"## parity_control ok={z['parity_control']['ok']} "
        f"`{json.dumps(z['parity_control'], ensure_ascii=False)}`", "",
        f"## timing `{json.dumps(z['timing'], ensure_ascii=False)}`", "",
        f"## отступления: {z['deviations']}", "",
    ]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/surge-r3a-20261227"))
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--serial", action="store_true", help="без multiprocessing")
    a = ap.parse_args(argv)
    print(f"  [ADR-0056/0057] R3a (AMEND R3a-1): отбор {len(grid_configs())} x "
          f"usable-фолды (Pool[{a.n_workers}]) + OOF + placebo {PLACEBO_N} x "
          f"usable + deployment + parity ~= "
          f"{len(grid_configs()) * 7 + 7 + PLACEBO_N * 7 + 2} прогонов книги; "
          f"стат-слой (CI/placebo/FDR/PBO) <= 5 мин CPU; "
          f"xgboost_ok={_XGB_OK}", flush=True)
    t0 = time.time()
    report = run_experiment(n_workers=a.n_workers, use_pool=not a.serial)
    report["generated_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    report["elapsed_s"] = round(time.time() - t0, 1)
    payload = _payload_sha(report)
    report["payload_sha256"] = payload
    _ph = {k: v for k, v in report.items()
           if k not in ("generated_utc", "elapsed_s")}
    out = Path(a.out)
    out.with_suffix(".json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    out.with_suffix(".payload.json").write_text(
        json.dumps(_ph, sort_keys=True, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    out.with_suffix(".md").write_text(
        _md(report, payload, report["elapsed_s"]), encoding="utf-8")
    print(json.dumps({
        "payload_sha256": payload,
        "per_fold": [(p["fold"], p["cfg"]) for p in report["per_fold_selection"]],
        "fold_spread": report["fold_spread"],
        "modal": report["modal"],
        "oof_pool": report["oof_pool"],
        "gates": report["gates"],
        "ci": report["ci"],
        "placebo": {k: report["placebo"][k]
                    for k in ("p_value", "mean_fact", "mean_max_placebo", "n_above")},
        "fdr": {k: report["fdr"][k]
                for k in ("significant", "q_bh_min", "significant_mq")},
        "pbo": report["pbo"],
        "by_year_5of7": report["deployment"]["by_year_5of7"],
        "pass_2025": report["deployment"]["pass_2025"],
        "g": report["g"],
        "timing": report["timing"], "n_test_read": 0,
    }, ensure_ascii=False, default=str))
    print("wrote", out.with_suffix(".json"), out.with_suffix(".payload.json"),
          out.with_suffix(".md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
