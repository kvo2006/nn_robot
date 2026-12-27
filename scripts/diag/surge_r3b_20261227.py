"""SURGE-2/TANDEM-5 R3b — fine-rank маргин: веса по `y_R` / E4 kNN / B2 1m
(T-20261226-101; rev.6 TRIALS §14.4/§16 + **AMEND R3b-1** (2026-12-27, ДО кода,
по red-team reports/r3b-pre-redteam-20261227.md); ADR-0056; CPU; heavy нет).

Пре-рег R3b (docs/experiments/TRIALS.md, блок после «ИТОГ R3a») + AMEND R3b-1 —
ЕДИНСТВЕННАЯ спецификация (AMEND обязателен до канона; результат не смотрелся).

Содержание AMEND (инкорпорировано построчно):
- **A-B1 (BLOCKER):** базис ΔEVg = fold-OOF-пул R3a verbatim (per-fold OOF-книга
  `_book_oof_task`, evalmask_f, выбранный в фолде конфиг `f*` из канона R3a),
  с пересчётом per-trade `r` из судьи (`res.trade_geo`). `EVg_pool =
  Σ_trade r·1e4 / n_pool`. Deployment «122.5 бп» — только справочная строка,
  якорем НЕ является; отчёт даёт обе базы (пуловую и deployment) для base и
  каждого лега; числового ожидания base EVg до прогона не заявляем.
- **A-H1 (HIGH):** оси батареи adopted-леги: L1 → FDR по 8 (model,q), PBO по
  pbo64 (64, фикс. порядок R3a `pbo64_configs`); L2 → FDR по 4 q, PBO по 48
  (вся сетка L2); L3 — n/a.
- **A-H2 (HIGH):** combined-гейт — ЕДИНАЯ пре-рег гипотеза «ΔEVg ≥ +25 бп
  ∧ CI LB>0 ∧ батарея PASS»; Holm по событию «CI LB>0» по исполнившимся легам
  (L3 NOT-RUN → k=2); adjusted-вердикт каждого лега; фраза о НЕ-независимости
  батареи (независимая проверка — R4/test, ADR-0044); >1 qualifying → все в
  батарею, `adopted` = прошедшие батарею, приоритет по ΔEVg.
- **A-M1 (MED):** CI разности — кластерный bootstrap, блок = календарный месяц
  группы сделок книги, ДВУХВЫБОРОЧНО (пул base ⇄ пул леги независимы), пустые
  месяцы пропускаются, B=2000, seed 20261227.
- **A-M2 (MED):** L2 kNN в select-фазе — соседи = fit-слоты ≥ 24 ч от
  запрашиваемого select-слота (PIT-зазор = горизонт H24); OOF/final —
  штатный embargo 24 уже закрывает.
- **A-M3 (MED):** дополнительная строка ΔEVg при замороженной политике
  (модальный R3a q0.88/k5/dec0.55/floorNone для всех фолдов, base и леги) —
  изоляция эффекта модели; гейтом остаётся пуловый ΔEVg.
- **A-M5 (MED):** ΔEVg с se/std и разбросом по фолдам (ожидаемо fold_fail).
- **A-L1 (LOW):** L3 = NOT-RUN честно (PIT-1m/анатомии 1m входа в
  data/processed НЕТ; df-b1-20261221 subhour_5m/15m подставлять ЗАПРЕЩЕНО);
  перенос §7-L3.
- **A-L2 (LOW):** соседи = train-слоты фазы с конечным ev1; <200 → все
  доступные; стандартизация/медиана — по базе фазы PIT.
- **A-L3 (LOW):** L2 kNN детерминизм — два build+query → идентичный EV̂ (assert
  `knn_determinism`); KDTree query однопоточен (n_jobs n/a); в отчёт.

FAIL-критерий R3b (без «план исчерпан»): ни один исполнившийся лега не дал
combined-gate PASS (ΔEVg ≥ +25 ∧ CI LB>0 ∧ батарея PASS ∧ Holm) → зафиксировать
FAIL-числа каждого лега → очередь §7 плана (L2-ансамбль / L3 5m / L4
forward-фон ADR-0022 + options IV), решение владельца; R4 не запускается.

Канон-детерминизм: payload-SHA256 с excluded
`generated_utc/elapsed_s/timing/payload_sha256`; один процесс = один отчёт,
второй == RERUN. multiprocessing.Pool <= 8 (spawn-совместимо). GPU не
используется.

Запуск:  .\\scripts\\run.ps1 scripts/diag/surge_r3b_20261227.py
         (второй процесс == RERUN; сравнение payload-файлов).
"""
from __future__ import annotations

import argparse
import hashlib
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
from sklearn.neighbors import KDTree

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import surge_d0_20261224 as s0  # noqa: E402
import surge_r1_20261226 as r1  # noqa: E402
import surge_r2_20261226 as r2  # noqa: E402
import surge_r3a_20261227 as R3  # noqa: E402
from nn_robot.signal.surge_judge_v5 import judge_hh_v5  # noqa: E402

try:  # xgboost недоступен на CPU -> HistGradientBoostingClassifier (тот же cfg)
    from xgboost import XGBClassifier as _XGB  # noqa: E402
    _XGB_OK = True
    _XGB_NOTES = "xgb hist, n_jobs=1"
except Exception as exc:  # noqa: BLE001
    _XGB_OK = False
    _XGB_NOTES = repr(exc)[:200]
    from sklearn.ensemble import HistGradientBoostingClassifier as _HGB  # noqa: E402

# --- пре-рег R3b + AMEND R3b-1 (фиксация ДО вычислений) ------------------------
TRIAL = "T-20261226-101"
AMEND = ("AMEND R3b-1 (2026-12-27, ДО кода, red-team "
         "reports/r3b-pre-redteam-20261227.md)")
SEED = 20261227                 # единое зерно (bootstrap ΔEVg, пермутации)
B_DELTA = 2000                  # cluster (month-block, two-sample) bootstrap ΔEVg
K_NN = 200                      # число соседей E4 kNN
GATE_DELTA_BP = 25.0            # ΔEVg >= +25 бп (гейт лега)
PLACEBO_N = 100                 # пермутаций (батарея qualifying-леги)
FDR_ALPHA = 0.10
PBO_WORSE_Q = 0.2
HOLM_ALPHA = 0.05               # Holm на событие «CI LB>0» (семейная поправка)
PIT_GAP_H24 = 24                # A-M2: 24 ч зазор fit/select для L2 kNN (H24)
# модальный R3a-конфиг — только справочная строка (A-B1) и forzen-политика (A-M3)
MODAL_POLICY = dict(model="logit", q=0.88, k=5, dec=0.55, floor=None)
R3A_CANON_JSON = ROOT / "reports/surge-r3a-20261227.json"
PARITY_EXPECTED = R3.PARITY_EXPECTED

# сетки/пороги — verbatim R3a (T-20261226-100 + AMEND R3a-1)
MODELS = R3.MODELS
Q_GRID = R3.Q_GRID
K_GRID = R3.K_GRID
DEC_GRID = R3.DEC_GRID
FLOOR_GRID = R3.FLOOR_GRID
N_FOLDS = R3.N_FOLDS
PURGE, EMBARGO = R3.PURGE, R3.EMBARGO
FIT_FRAC = R3.FIT_FRAC
VALID_WORST, VALID_COST = R3.VALID_WORST, R3.VALID_COST
K_SL = R3.K_SL
G_MEAN, G_P5, G_WORST, G_DD, G_COST, G_N = R3.G_MEAN, R3.G_P5, R3.G_WORST, \
    R3.G_DD, R3.G_COST, R3.G_N
G_BY_YEAR = R3.G_BY_YEAR
YEARS = R3.YEARS
VAL_END = R3.VAL_END

_DEVIATIONS = [
    ("amend",
     "AMEND R3b-1 инкорпорирован: A-B1 base=f* per-fold OOF R3a; A-H1 оси "
     "FDR/PBO по легам; A-H2 combined-гейт + Holm(CI LB>0) по исполнившимся "
     "легам; A-M1 two-sample cluster bootstrap (блок=месяц); A-M2 select-зазор "
     "24 ч; A-M3 frozen-политика; A-M5 se/std/разброс; A-L1 L3=NOT-RUN; "
     "A-L2 соседи=finite ev1; A-L3 knn_determinism."),
    ("holm_k",
     "Holm применяется по ИСПОЛНИВШИМСЯ легам (L3=NOT-RUN) -> k=2; пре-рег "
     "писал «3 лега» до фиксации A-L1."),
    ("knn_njobs",
     "sklearn.neighbors.KDTree.query — однопоточный, n_jobs не принимает; "
     "детерминизм проверяется двойным build+query (knn_determinism)."),
    ("a_m2_struct",
     "A-M2 (24ч select-зазор для L2 kNN) на df-h1 СЛАБО активен только на "
     "границе fit/select: fold 3 (зазор fit-select 72 ч) — gap==no-gap "
     "полностью; folds 4-7 (24 ч) — меняется лишь 1-10 select-слотов "
     "(последние ч ← 24 ч фита попадают в окно); NaN в gap-EV̂ появиться не "
     "может (fit непуст); сама логика исключения соседей покрыта юнит-тестом "
     "_knn_mean_ev_gap."),
    ("battery_not_independent",
     "Батарея считается на том же fold-OOF-пуле, что и ΔEVg — это НЕ "
     "независимое подтверждение; независимая проверка — только R4/test "
     "(ADR-0044); конфликт задокументирован."),
]


# --- grid / конфиги -----------------------------------------------------------

def grid_configs_l1():
    """96 конфигов L1: model x q x k x dec x floor (verbatim R3a)."""
    return R3.grid_configs()


def grid_configs_l2():
    """48 конфигов L2: q x k x dec x floor (ось model фиксирована = knn).
    `idx` — фиксированный порядок (q->k->dec->floor) = ти-брейк в select."""
    out = []
    idx = 0
    for q in Q_GRID:
        for k in K_GRID:
            for dec in DEC_GRID:
                for floor in FLOOR_GRID:
                    out.append(dict(idx=int(idx), model="knn", q=float(q),
                                    k=int(k), dec=float(dec), floor=floor))
                    idx += 1
    if len(out) != 48:
        raise RuntimeError(f"L2 grid size != 48: {len(out)}")
    return out


def cfg_str(c):
    return (f"{c['model']}/q{c['q']}/k{c['k']}/dec{c['dec']}/floor{c['floor']}")


def sel_key(leg, c):
    if leg == "L2":
        return (float(c["q"]), int(c["k"]), float(c["dec"]), c["floor"])
    return (c["model"], float(c["q"]), int(c["k"]), float(c["dec"]), c["floor"])


def _sel_order(leg, key):
    if leg == "L2":
        q, k, dec, fl = key
        return (float(q), int(k), float(dec), -1.0 if fl is None else float(fl))
    m, q, k, dec, fl = key
    return ({"logit": 0, "gbdt": 1}[m], float(q), int(k), float(dec),
            -1.0 if fl is None else float(fl))


# --- A-B1: базис из канона R3a (per-fold f*) -------------------------------------

def _r3a_base_configs():
    """[(fold, cfg{model,q,k,dec,floor})] — выбранные в фолде конфиги канона R3a
    (A-B1: базис = fold-OOF-пул R3a verbatim). Читается из
    reports/surge-r3a-20261227.json; отсутствие — fail-fast (детерминированная
    ссылка) — канон R3b не может молча разойтись с базой."""
    if not R3A_CANON_JSON.exists():
        raise RuntimeError(
            f"R3a-канон отсутствует: {R3A_CANON_JSON} (A-B1 требует verbatim "
            "fold-OOF-пул R3a, per-fold f*)")
    data = json.loads(R3A_CANON_JSON.read_text(encoding="utf-8"))
    pfs = data["per_fold_selection"]
    out = []
    for pf in pfs:
        s = pf["selected"]
        out.append((int(pf["fold"]), dict(model=s["model"], q=float(s["q"]),
                                          k=int(s["k"]), dec=float(s["dec"]),
                                          floor=s["floor"])))
    return out


# --- L1: веса по y_R (PIT, детерминизм) -----------------------------------------

def build_weights(ev1, sub):
    """sample_weight = 1 + |ev1|/σ_ev(sub); σ_ev = std ev1 по train-подмножеству
    фазы (PIT: только ev1 подмножества). Вне sub (нет ev1/не обучающие) = 1."""
    ev = np.asarray(ev1, dtype=float)
    sigma = float(np.std(ev[sub]))
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = 1.0
    w = np.ones_like(ev)
    w[sub] = 1.0 + np.abs(ev[sub]) / sigma
    return w


def fit_logit_w(A, b, sw, lam=1.0, iters=600, lr=0.2):
    """Взвешенный logit (GD, L2 lambda=1.0, 600 итераций, lr=0.2); градиент
    нормируется на sum(sw) (при sw≡1 — побайтово совпадает с R3a.fit_logit)."""
    A1 = np.c_[np.ones(len(A)), A]
    w = np.zeros(A1.shape[1])
    sw = np.asarray(sw, dtype=float)
    ssum = float(sw.sum())
    if ssum <= 0:
        raise ValueError("пустая сумма весов")
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(A1 @ w)))
        w -= lr * (A1.T @ (sw * (p - b)) / ssum + lam * np.r_[0.0, w[1:]] / ssum)
    return w


def _gbdt_fit_w(Z, y, sw):
    """GBDT с sample_weight (XGB hist <=200, lr 0.05, md 4, mcw 100, seed,
    n_jobs=1); fallback — HistGradientBoostingClassifier (тот же cfg)."""
    if _XGB_OK:
        m = _XGB(n_estimators=200, learning_rate=0.05, max_depth=4,
                 min_child_weight=100, n_jobs=1, tree_method="hist",
                 eval_metric="logloss", random_state=SEED, verbosity=0,
                 seed_per_iteration=False)
        m.fit(Z, y, sample_weight=sw)
    else:
        m = _HGB(max_iter=200, learning_rate=0.05, max_leaf_nodes=16,
                 min_samples_leaf=100, random_state=SEED)
        m.fit(Z, y, sample_weight=sw)
    return m


@lru_cache(maxsize=96)
def _p_hat2_w(phase, fold, model):
    """p_hat (n,): L1 (веса по y_R), обучена ТОЛЬКО на train-подмножестве:
      phase='sel'  -> fitmask фолда (масштаб fit);     fold = 1..7
      phase='oof'  -> train-часть фолда (масштаб train); fold = 1..7
      phase='final'-> весь train <= TRAIN_END (масштаб global); fold = None
    Предсказание на всех n слотов; детерминированно (A-L3-стиль)."""
    sh = R3._shared()
    if phase == "final":
        base = sh["tr_all"]
        sub = base & sh["finite_ev1"]
    else:
        fo = sh["folds"][int(fold)]
        base = fo["fitmask"] if phase == "sel" else fo["trainmask"]
        sub = base & sh["finite_ev1"]
    if sub.sum() == 0:
        raise RuntimeError(f"пустое train-подмножество (L1 {phase},{fold})")
    Z = R3._scaled(sh, base)
    y = (sh["ev1"] > 0).astype(float)
    sw = build_weights(sh["ev1"], sub)
    if model == "logit":
        return np.asarray(R3._logit_p(Z, fit_logit_w(Z[sub], y[sub], sw[sub])),
                          dtype=np.float64)
    return np.asarray(_gbdt_fit_w(Z[sub], y[sub], sw[sub]).predict_proba(Z)[:, 1],
                      dtype=np.float64)


# --- L2: E4 kNN (PIT, expanding, k=200) -----------------------------------------

def _knn_mean_ev(Ztr, evtr, Zq, k):
    """Pure: mean ev1 по k ближайшим соседям каждой строки Zq в standardized
    фичах. Возвращает (mean_ev, neighbor_row_idx_in_tr). k капится до len(evtr)
    (A-L2: <200 -> все доступные)."""
    Ztr = np.asarray(Ztr, dtype=np.float64)
    Zq = np.asarray(Zq, dtype=np.float64)
    evtr = np.asarray(evtr, dtype=np.float64)
    kk = int(min(int(k), len(evtr)))
    if kk <= 0:
        raise ValueError("пустой kNN-тренинг (sub)")
    tree = KDTree(Ztr, leaf_size=30)
    _, idx = tree.query(Zq, k=kk)
    return evtr[idx].mean(axis=1), idx


def _knn_mean_ev_gap(Ztr, evtr, Zq, q_time, tr_time, gap_h, k):
    """A-M2: как _knn_mean_ev, но для каждой query-строки исключаются соседи
    c tr_time > q_time − gap_h (PIT-зазор). q_time/tr_time — datetime64[M]/до.
    Возвращает (mean_ev, nbr_row_idx_in_tr). Чистая функция (тестируется)."""
    Ztr = np.asarray(Ztr, dtype=np.float64)
    Zq = np.asarray(Zq, dtype=np.float64)
    evtr = np.asarray(evtr, dtype=np.float64)
    qt = np.asarray(q_time, dtype="datetime64[h]")
    tt = np.asarray(tr_time, dtype="datetime64[h]")
    kk = int(min(int(k), len(evtr)))
    if kk <= 0:
        raise ValueError("пустой kNN-тренинг (sub)")
    tree = KDTree(Ztr, leaf_size=30)
    out = np.full(len(Zq), np.nan, dtype=np.float64)
    idx_out = np.full((len(Zq), kk), -1, dtype=np.int64)
    for j in range(len(Zq)):
        cutoff = qt[j] - np.int64(gap_h)
        excl = np.flatnonzero(tt > cutoff)
        ek = int(min(len(evtr), kk + int(len(excl))))
        _, idx = tree.query(Zq[j:j + 1], k=ek)
        exset = set(int(x) for x in excl)
        keep = [int(r) for r in idx[0] if int(r) not in exset][:kk]
        if not keep:
            continue
        out[j] = float(np.mean(evtr[keep]))
        idx_out[j, :len(keep)] = keep
    return out, idx_out


def _ev_hat_sel_24h(sh, fo, Z, sub):
    """A-M2: EV̂ для select-фазы — для select-слотов соседи = fit-слоты,
    отстоящие >= 24 ч (PIT-зазор = горизонт H24); для прочих слотов — обычный
    kNN (без зазора). Возвращает (n,) массив."""
    ev1 = sh["ev1"]
    hidx = pd.to_datetime(sh["hidx"])
    sub_idx = np.flatnonzero(sub)
    select_i = np.flatnonzero(fo["selectmask"])
    out, _ = _knn_mean_ev(Z[sub], ev1[sub], Z, K_NN)     # обычный EV̂ (все слоты)
    out = np.asarray(out, dtype=np.float64)
    if len(select_i):
        means, _ = _knn_mean_ev_gap(Z[sub], ev1[sub], Z[select_i],
                                    hidx[select_i].values, hidx[sub_idx].values,
                                    PIT_GAP_H24, K_NN)
        out[select_i] = means
    return out


@lru_cache(maxsize=N_FOLDS * 2 + 2)
def _ev_hat(phase, fold, exclude24h=False):
    """EV̂ (n,): mean ev1 по k=200 ближайшим соседям в standardized 18 фичах
    среди train-подмножества фазы (только прошлое; A-L2: соседи = конечный
    ev1). exclude24h (A-M2) — только select-фаза."""
    sh = R3._shared()
    if phase == "final":
        base = sh["tr_all"]
    else:
        fo = sh["folds"][int(fold)]
        base = fo["fitmask"] if phase == "sel" else fo["trainmask"]
    sub = base & sh["finite_ev1"]
    if sub.sum() == 0:
        raise RuntimeError(f"пустое train-подмножество (L2 {phase},{fold})")
    Z = R3._scaled(sh, base)
    if phase == "sel" and exclude24h:
        return _ev_hat_sel_24h(sh, fo, Z, sub)
    means, _ = _knn_mean_ev(Z[sub], sh["ev1"][sub], Z, K_NN)
    return np.asarray(means, dtype=np.float64)


def _ev_hat_query(phase, fold, qmask, exclude24h=False):
    """(EV̂[qmask], neighbor_slot_idx) — для тестов PIT (kNN.train ⊆ прошлое)."""
    sh = R3._shared()
    if phase == "final":
        base = sh["tr_all"]
    else:
        fo = sh["folds"][int(fold)]
        base = fo["fitmask"] if phase == "sel" else fo["trainmask"]
    sub = base & sh["finite_ev1"]
    if sub.sum() == 0:
        raise RuntimeError(f"пустое train-подмножество (L2 {phase},{fold})")
    Z = R3._scaled(sh, base)
    qm = np.asarray(qmask, bool)
    if phase == "sel" and exclude24h:
        full = np.asarray(_ev_hat(phase, fold, True), dtype=np.float64)
        means = full[qm]
        # соседи для select-слотов: export для PIT-теста (без зазора — сам
        # зазор уже не выводим отсюда; PIT-тест идёт по oof/final ниже)
        _, idx = _knn_mean_ev(Z[sub], sh["ev1"][sub], Z[qm], K_NN)
        return means, np.flatnonzero(sub)[idx.astype(np.int64)]
    means, idx = _knn_mean_ev(Z[sub], sh["ev1"][sub], Z[qm], K_NN)
    return np.asarray(means, dtype=np.float64), \
        np.flatnonzero(sub)[idx.astype(np.int64)]


def _predict(leg, phase, fold, model=None, exclude24h=False):
    """Замена M2-предиктора: leg = base | L1 | L2."""
    if leg == "L2":
        return _ev_hat(phase, fold, bool(exclude24h))
    if leg == "L1":
        if model is None:
            raise ValueError("L1 требует model")
        return _p_hat2_w(phase, fold, model)
    if leg == "base":
        return R3._p_hat2(phase, fold, model if model is not None else "logit")
    raise ValueError(f"неизвестный leg: {leg}")


# --- сделки пула (per-trade r_bp + месяц; A-B1) ----------------------------------

def _trade_pool(res, day):
    """[(month_str, r_bp)] по trade_geo судьи v5; месяц — по слоту входа s0.
    per-trade r — поле судьи (A-B1)."""
    out = []
    for g in res.trade_geo:
        m = str(pd.Timestamp(day[int(g["s0"])]).normalize())[:7]
        out.append((m, float(g["r"]) * 1e4))
    return out


def _evg_of_trades(trades):
    n = len(trades)
    if n == 0:
        return None
    return float(sum(rb for _, rb in trades)) / n


# --- ΔEVg: cluster bootstrap, блок = календарный месяц, ДВУХВЫБОРОЧНО (A-M1) -------

def delta_evg_ci(base_trades, leg_trades, B=B_DELTA, seed=SEED):
    """CI разности пул-EVg (A-M1):
      - блок = календарный месяц группы сделок книги (per-pool месяц с торгами);
      - двухвыборочно: каждый draw ресемплирует месяцы base-пула и leg-пула
        НЕЗАВИСИМО (size = число месяцев своего пула);
      - EVg per-pool = mean r_bp сделок отобранных месяцев (пустые месяцы
        не входят в месяц-множество пула → пропускаются автоматически);
      - Δ_b = EVg(leg_b) − EVg(base_b); LB = 5-й процентиль, UB95 = 95-й;
      - p_delta = P(Δ_b <= 0) — p-value события «CI LB>0» (для Holm, A-H2);
      - se/std Δ_b (A-M5).
    fact Δ = EVg(leg) − EVg(base) на полных пулах. Детерминированно (seed).
    Чистая функция (переиспользуется тестами)."""
    def agg(tr):
        mm = {}
        for m, r in tr:
            mm[m] = mm.get(m, []) + [float(r)]
        months = sorted(mm)
        su = np.asarray([sum(v) for v in mm.values()], dtype=float)
        ct = np.asarray([len(v) for v in mm.values()], dtype=float)
        return months, su, ct

    bm, bsu, bc = agg(base_trades)
    lm, lsu, lc = agg(leg_trades)
    nb = float(bc.sum()); nl = float(lc.sum())
    if nb <= 0 or nl <= 0:
        raise ValueError("пустые пулы для ΔEVg")
    evg_base = float(bsu.sum()) / nb
    evg_leg = float(lsu.sum()) / nl
    rng = np.random.default_rng(int(seed))
    deltas = np.empty(int(B))
    for i in range(int(B)):
        sb = rng.integers(0, len(bm), size=len(bm))
        sl = rng.integers(0, len(lm), size=len(lm))
        evg_b = float(bsu[sb].sum()) / float(bc[sb].sum())
        evg_l = float(lsu[sl].sum()) / float(lc[sl].sum())
        deltas[i] = evg_l - evg_b
    fact = evg_leg - evg_base
    return {
        "evg_base_bp": round(evg_base, 2),
        "evg_leg_bp": round(evg_leg, 2),
        "fact_delta_bp": round(fact, 2),
        "std_delta_bp": round(float(deltas.std()), 2),
        "se_delta_bp": round(float(deltas.std(ddof=1) / np.sqrt(B)), 2)
        if B > 1 else None,
        "lb": round(float(np.quantile(deltas, 0.05)), 2),
        "ub95": round(float(np.quantile(deltas, 0.95)), 2),
        "p_delta": round(float(np.count_nonzero(deltas <= 0) / B), 4),
        "months_base": int(len(bm)), "months_leg": int(len(lm)),
        "n_draws": int(B), "B": int(B), "seed": int(seed),
        "block": "calendar month (two-sample cluster bootstrap)",
        "gate_delta_bp": GATE_DELTA_BP,
        "pass_": bool(fact >= GATE_DELTA_BP
                      and np.quantile(deltas, 0.05) > 0),
    }


def holm_adjust(p_values, alpha=HOLM_ALPHA):
    """Holm (step-down) по событию «CI LB>0» (A-H2). Возвращает
    {sig_mask, p_adj, alpha, k}. p_adj — Holm-скорректированные p (step-down:
    p'_(j) = max_{i<=j} min((k-i+1)·p_(i), 1))."""
    p = np.asarray([float(x) for x in p_values])
    k = len(p)
    order = np.argsort(p, kind="stable")
    p_adj_sorted = np.empty(k)
    running = 0.0
    for j in range(k):
        running = max(float(min((k - j) * p[order[j]], 1.0)), running)
        p_adj_sorted[j] = running
    p_adj = np.empty(k)
    p_adj[order] = p_adj_sorted
    return {"sig_mask": [bool(p_adj[i] <= alpha) for i in range(k)],
            "p_adj": [round(float(x), 4) for x in p_adj],
            "alpha": float(alpha), "k": int(k)}


def leg_gate(delta_bp, ci_lb):
    """Гейт EVg лега: ΔEVg >= +25 бп ∧ CI LB > 0 (пре-рег G-R3b)."""
    return bool(delta_bp is not None and ci_lb is not None
                and float(delta_bp) >= GATE_DELTA_BP and float(ci_lb) > 0)


# --- multiprocessing: общая нуль-раздача (батарея qualifying-леги) ---------------

_W_PERM = None


def _init_worker(perm_idx):
    global _W_PERM
    _W_PERM = perm_idx


def _book_nested_task(task):
    """Отбор: leg x конфиг на select-окне (AMEND R3a-1: max mean s.t.
    worst>=-2.5 и cost<=0.27; ти-брейк — фиксированный порядок сетки idx)."""
    sh = R3._shared()
    f = int(task["fold"])
    fo = sh["folds"][f]
    leg = str(task["leg"])
    cfg = dict(k=int(task["k"]), dec=float(task["dec"]),
               floor=(None if task["floor"] is None else float(task["floor"])))
    # A-M2: только L2 в select-фазе использует 24ч зазор
    pred = _predict(leg, "sel", f, task.get("model"),
                    exclude24h=(leg == "L2"))
    thr = float(np.quantile(pred[fo["fitmask"]], float(task["q"])))
    allow = fo["selectmask"] & sh["M_BOTH"] & (pred >= thr)
    res = R3._run_judge(sh, cfg, allow, tag=f"sel {leg} f{f}")
    wm = R3._window_metrics(sh, res, fo["sel_lo"], fo["sel_hi"])
    if wm is None:
        return dict(idx=int(task["idx"]), fold=f, select_mean=None,
                    select_worst=None, select_cost=None)
    return dict(idx=int(task["idx"]), fold=f, select_mean=wm["mean"],
                select_worst=wm["worst"], select_cost=wm["cost"])


def _book_oof_task(task):
    """OOF-книга фолда: рефит предиктора на ВСЕЙ train-части, порог по
    train-части, allow = evalmask & M_BOTH & pred>=thr. Возвращает window
    returns, cost info и per-trade (месяц, r_bp) для пула EVg (A-B1)."""
    sh = R3._shared()
    f = int(task["fold"])
    fo = sh["folds"][f]
    leg = str(task["leg"])
    cfg = dict(k=int(task["k"]), dec=float(task["dec"]),
               floor=(None if task["floor"] is None else float(task["floor"])))
    pred = _predict(leg, "oof", f, task.get("model"))
    thr = float(np.quantile(pred[fo["trainmask"]], float(task["q"])))
    allow = fo["evalmask"] & sh["M_BOTH"] & (pred >= thr)
    res = R3._run_judge(sh, cfg, allow, tag=f"oof {leg} f{f}")
    win = R3._eval_window_returns(sh, res, pd.Timestamp(fo["start_day"]),
                                  pd.Timestamp(fo["end_day"]))
    wm = R3._window_metrics(sh, res, pd.Timestamp(fo["start_day"]),
                            pd.Timestamp(fo["end_day"]))
    trades = _trade_pool(res, sh["day"])
    return dict(fold=f, leg=leg, win_index=[str(x) for x in win.index],
                win_values=list(np.asarray(win, dtype=float)),
                costs_f=float(res.costs),
                avg_eq_f=(wm["avg_eq"] if wm else 1.0),
                months_f=(wm["months"] if wm else int(len(win))),
                n_f=int(len(res.trade_geo)), thr=float(thr),
                trades=[(m, float(rb)) for (m, rb) in trades])


def _book_placebo_task(task):
    """Placebo (батарея qualifying-леги): пермутация pred по слотам, per-fold
    eval-книга (тот же объём allow)."""
    sh = R3._shared()
    f = int(task["fold"])
    fo = sh["folds"][f]
    leg = str(task["leg"])
    cfg = dict(k=int(task["k"]), dec=float(task["dec"]),
               floor=(None if task["floor"] is None else float(task["floor"])))
    pred = _predict(leg, "oof", f, task.get("model"))
    p_perm = pred[_W_PERM[int(task["i"])]]
    allow = fo["evalmask"] & sh["M_BOTH"] & (p_perm >= float(task["thr"]))
    res = R3._run_judge(sh, cfg, allow, tag=f"placebo {leg} i{int(task['i'])} f{f}")
    win = R3._eval_window_returns(sh, res, pd.Timestamp(fo["start_day"]),
                                  pd.Timestamp(fo["end_day"]))
    return dict(i=int(task["i"]), fold=f,
                win_index=[str(x) for x in win.index],
                win_values=list(np.asarray(win, dtype=float)))


# --- статистические помощники (чистые; verbatim R3a где возможно) ---------------

def _leg_pool(oof_rows):
    """pool метрики + trades + EVg по OOF-строкам."""
    win_frags = [pd.Series(r["win_values"], index=pd.to_datetime(r["win_index"]))
                 for r in oof_rows]
    pm = R3.pool_metric(win_frags)
    trades = [t for r in oof_rows for t in r["trades"]]
    evg = _evg_of_trades(trades)
    cost = R3.pooled_cost(oof_rows)
    return {
        "pool_mean": pm["mean"] if pm else None,
        "pool_p5": pm["p5"] if pm else None,
        "pool_worst": pm["worst"] if pm else None,
        "pool_dd": pm["dd"] if pm else None,
        "pool_months": pm["months"] if pm else 0,
        "pool_n": int(sum(int(r["n_f"]) for r in oof_rows)),
        "pool_cost": round(cost, 3) if cost is not None else None,
        "evg_pool_bp": round(evg, 2) if evg is not None else None,
        "n_trades_pool": int(len(trades)),
        "trades": trades,
        "_by_fold": {int(r["fold"]): r["trades"] for r in oof_rows},
    }


def _per_fold_evg(base_rows, leg_rows, usable_folds):
    """Per-fold EVg (bp) и разброс Δ по фолдам (A-M5)."""
    base_f = {int(r["fold"]): _evg_of_trades(r["trades"]) for r in base_rows}
    leg_f = {int(r["fold"]): _evg_of_trades(r["trades"]) for r in leg_rows}
    rows = []
    deltas = []
    for f in usable_folds:
        b = base_f.get(int(f))
        l = leg_f.get(int(f))
        d = (l - b) if (b is not None and l is not None) else None
        if d is not None:
            deltas.append(d)
        rows.append(dict(fold=int(f), base_evg_bp=round(b, 2) if b is not None else None,
                         leg_evg_bp=round(l, 2) if l is not None else None,
                         delta_bp=round(d, 2) if d is not None else None))
    deltas = np.asarray(deltas, float)
    return {
        "per_fold": rows,
        "mean_delta_bp": round(float(deltas.mean()), 2) if len(deltas) else None,
        "std_delta_bp": round(float(deltas.std(ddof=1)), 2) if len(deltas) > 1
        else None,
        "se_delta_bp": round(float(deltas.std(ddof=1) / np.sqrt(len(deltas))), 2)
        if len(deltas) > 1 else None,
        "n_folds_evg": int(len(deltas)),
    }


def _modal_sel(leg, per_fold):
    cnt = Counter(sel_key(leg, dict(pf["selected"])) for pf in per_fold)
    items = sorted(cnt.items(), key=lambda kv: (-kv[1], _sel_order(leg, kv[0])))
    key = items[0][0]
    if leg == "L2":
        q, k, dec, fl = key
        cfg = dict(model="knn", q=q, k=k, dec=dec, floor=fl)
    else:
        m, q, k, dec, fl = key
        cfg = dict(model=m, q=q, k=k, dec=dec, floor=fl)
    return {"unique": len(items), "counts": items, "cfg": cfg,
            "cfg_str": cfg_str(cfg)}


def _select_surface(results, n_configs, usable_folds):
    fold_col = {int(f): j for j, f in enumerate(usable_folds)}
    Msel = np.full((n_configs, len(usable_folds)), np.nan)
    Wsel = np.full((n_configs, len(usable_folds)), np.nan)
    Csel = np.full((n_configs, len(usable_folds)), np.nan)
    for r in results:
        Msel[int(r["idx"]), fold_col[int(r["fold"])]] = r["select_mean"]
        Wsel[int(r["idx"]), fold_col[int(r["fold"])]] = r["select_worst"]
        Csel[int(r["idx"]), fold_col[int(r["fold"])]] = r["select_cost"]
    return Msel, Wsel, Csel


def cfg_index(leg, grid, idx):
    for c in grid:
        if int(c["idx"]) == int(idx):
            return dict(c)
    raise KeyError(idx)


# --- подтверждающая батарея (A-H1/H2; только qualifying-леги) --------------------

def _confirm_battery(leg, oof_rows, Msel, Wsel, Csel, per_fold, sh,
                     pool, perm_idx, fold_col):
    """Подтверждающая батарея R3a на книге qualifying-леги (пре-рег G-R3b +
    AMEND A-H1/H2): пул-ворота + CI LB>0 + placebo n=100 + FDR + PBO + by-year.
    Оси батареи по легам (A-H1): L1 -> FDR по 8 (model,q), PBO по pbo64 (64);
    L2 -> FDR по 4 q, PBO по 48 (вся сетка L2). Вызывается ТОЛЬКО для
    qualifying-леги (gate EVg уже PASS). НЕ независимое подтверждение (A-H2)."""
    t0 = time.time()
    result = {}
    res = _leg_pool(oof_rows)
    gates = {
        "mean_ge_3": bool(res["pool_mean"] is not None
                          and res["pool_mean"] >= G_MEAN),
        "p5_ge_-3": bool(res["pool_p5"] is not None and res["pool_p5"] >= G_P5),
        "worst_ge_-2.5": bool(res["pool_worst"] is not None
                              and res["pool_worst"] >= G_WORST),
        "maxdd_ge_-10": bool(res["pool_dd"] is not None and res["pool_dd"] >= G_DD),
        "cost_le_0.27": bool(res["pool_cost"] is not None
                             and res["pool_cost"] <= G_COST),
        "n_ge_100": bool(res["pool_n"] >= G_N),
    }
    result["pool"] = {k: res[k] for k in ("pool_mean", "pool_p5", "pool_worst",
                                          "pool_dd", "pool_n", "pool_cost")}
    result["pool_gates"] = gates
    result["pool_pass"] = bool(all(gates.values()))

    pfull = pd.concat([pd.Series(r["win_values"],
                                 index=pd.to_datetime(r["win_index"]))
                       for r in oof_rows]).dropna()
    ci = R3.ci_bootstrap(pfull, B=R3.B_BOOT, seed=SEED)
    result["ci"] = ci
    result["ci_ok"] = bool(ci["lb"] is not None and ci["lb"] > 0)

    if pool is not None:
        _map = pool.map
    else:
        _map = lambda fn, it, *a, **k: [fn(x) for x in it]  # noqa: E731

    # placebo n=100 p<=0.05
    thr_oof = {int(r["fold"]): float(r["thr"]) for r in oof_rows}
    p_tasks = [dict(leg=leg, i=i, fold=int(pf["fold"]),
                    model=pf["selected"].get("model"),
                    k=pf["selected"]["k"], dec=pf["selected"]["dec"],
                    floor=pf["selected"]["floor"], thr=thr_oof[int(pf["fold"])])
               for i in range(PLACEBO_N) for pf in per_fold]
    p_rows = _map(_book_placebo_task, p_tasks, chunksize=8)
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
    arr_p = np.asarray([x for x in placebo_means if x is not None], float)
    p_placebo = R3.placebo_pvalue(res["pool_mean"] or 0.0, arr_p)
    result["placebo"] = {"n_total": PLACEBO_N, "n_used": int(len(arr_p)),
                         "p_value": round(p_placebo, 4),
                         "mean_fact": res["pool_mean"],
                         "mean_max_placebo": round(float(arr_p.max()), 3)
                         if len(arr_p) else None,
                         "n_above": int(np.count_nonzero(
                             arr_p >= (res["pool_mean"] or 0.0))),
                         "p_le_005": bool(p_placebo <= 0.05)}
    result["placebo_ok"] = bool(p_placebo <= 0.05)

    # FDR (A-H1: L1 -> 8 (model,q); L2 -> 4 q)
    modal = _modal_sel(leg, per_fold)["cfg"]
    if leg == "L1":
        p_final = {m: _predict(leg, "final", None, m) for m in MODELS}
        thr_ = {(m, qv): float(np.quantile(p_final[m][sh["tr_all"]], qv))
                for m in MODELS for qv in Q_GRID}
        keys = [(m, qv) for m in MODELS for qv in Q_GRID]
        stat_real = {(m, qv): R3.screen_evg_bp(sh["ev1"], sh["M_BOTH"]
                                               & (p_final[m] >= thr_[(m, qv)]))
                     for (m, qv) in keys}
        null = {(m, qv, i): R3.screen_evg_bp(
            sh["ev1"], sh["M_BOTH"] & (p_final[m][_W_PERM[i]] >= thr_[(m, qv)]))
            for i in range(PLACEBO_N) for (m, qv) in keys}
        pvals = []
        for k2 in keys:
            st = stat_real[k2]
            if not np.isfinite(st):
                pvals.append(1.0)
                continue
            good = np.asarray([null[(k2[0], k2[1], i)] for i in range(PLACEBO_N)],
                              float)
            good = good[np.isfinite(good)]
            pvals.append(float(np.count_nonzero(good >= st) / len(good))
                         if len(good) else 1.0)
        fdr_axis = "(model,q) — 8 уникальных (L1); ось политики (k,dec,floor) — PBO"
        sig_arr = _bh_sig(pvals, FDR_ALPHA)
        sig_names = [f"{m}/q{qv}" for (m, qv), sg in zip(keys, sig_arr) if sg]
        n_sig = int(sum(sig_arr))
        q_min = _bh_qmin(pvals)
    else:  # L2
        p_final = _predict(leg, "final", None, None)
        thr_ = {qv: float(np.quantile(p_final[sh["tr_all"]], qv))
                for qv in Q_GRID}
        keys = list(Q_GRID)
        stat_real = {qv: R3.screen_evg_bp(sh["ev1"], sh["M_BOTH"]
                                          & (p_final >= thr_[qv]))
                     for qv in keys}
        null = {qv: np.asarray(
            [R3.screen_evg_bp(sh["ev1"], sh["M_BOTH"]
                              & (p_final[_W_PERM[i]] >= thr_[qv]))
             for i in range(PLACEBO_N)], float) for qv in keys}
        pvals = []
        for qv in keys:
            st = stat_real[qv]
            if not np.isfinite(st):
                pvals.append(1.0)
                continue
            good = null[qv][np.isfinite(null[qv])]
            pvals.append(float(np.count_nonzero(good >= st) / len(good))
                         if len(good) else 1.0)
        fdr_axis = "4 q (L2, model fixed=knn); ось политики (k,dec,floor) — PBO"
        sig_arr = _bh_sig(pvals, FDR_ALPHA)
        sig_names = [f"q{qv}" for qv, sg in zip(keys, sig_arr) if sg]
        n_sig = int(sum(sig_arr))
        q_min = _bh_qmin(pvals)
    result["fdr"] = {"axis": fdr_axis, "n_values": len(keys),
                     "stat_real_evg_bp": [round(stat_real[k2], 1) for k2 in keys],
                     "p_values": [round(float(x), 4) for x in pvals],
                     "significant": n_sig, "significant_names": sig_names,
                     "q_bh_min": q_min, "pass_le_010": bool(n_sig > 0
                                                            and q_min <= FDR_ALPHA)}
    result["fdr_ok"] = bool(result["fdr"]["pass_le_010"])

    # PBO/CSCV на книге выбора (A-H1: L1 — pbo64 (64); L2 — 48)
    if leg == "L1":
        pbo_cfgs = R3.pbo64_configs()
    else:
        pbo_cfgs = grid_configs_l2()
    pbo_idx = [int(c["idx"]) for c in pbo_cfgs]
    pbo = R3.cscv_book_pbo(Msel[pbo_idx, :], Wsel[pbo_idx, :], Csel[pbo_idx, :],
                           len(pbo_cfgs))
    result["pbo"] = pbo
    result["pbo_ok"] = bool(pbo["pbo"] <= PBO_WORSE_Q and pbo["cp_cv"] <= PBO_WORSE_Q)

    # deployment + by-year >= 5/7 (IN-SAMPLE для предиктора; гейт по годам)
    p_f = _predict(leg, "final", None, modal.get("model"))
    thr_dep = float(np.quantile(p_f[sh["tr_all"]], float(modal["q"])))
    allow_dep = sh["M_BOTH"] & (p_f >= thr_dep)
    dep_cfg = dict(k=int(modal["k"]), dec=float(modal["dec"]),
                   floor=(None if modal["floor"] is None else float(modal["floor"])))
    dep_res = R3._run_judge(sh, dep_cfg, allow_dep, tag=f"deployment {leg}")
    b_dep = s0._book(dep_res, int(modal["k"]))
    by_year = r1._by_year(np.asarray(dep_res.eq, dtype=float), sh["hidx"],
                          dep_res.trade_geo, sh["day"])
    n_pos = sum(1 for y in YEARS if (by_year[str(y)]["mean"] or 0.0) > 0)
    result["deployment"] = {
        "in_sample_note": "deployment refit на всем train — IN-SAMPLE для "
                          "предиктора леги (не ворота; by-year — гейт)",
        "modal_cfg": modal, "thr_deploy": round(float(thr_dep), 6),
        "mean": b_dep["mean_pct"], "p5": b_dep["p5_pct"],
        "worst": b_dep["worst_pct"], "dd": b_dep["maxdd_pct"],
        "n": int(b_dep["n"]), "evg_bp": b_dep["ev_gross_bp"],
        "months": int(dep_res.metrics.get("months") or 0),
        "by_year": by_year, "n_positive_years": n_pos,
        "by_year_5of7": bool(n_pos >= G_BY_YEAR),
        "pass_2025": bool((by_year["2025"]["mean"] or 0.0) > 0),
    }
    result["by_year_ok"] = bool(n_pos >= G_BY_YEAR)
    result["pass"] = bool(result["pool_pass"] and result["ci_ok"]
                          and result["placebo_ok"] and result["fdr_ok"]
                          and result["pbo_ok"] and result["by_year_ok"])
    result["elapsed_s"] = round(time.time() - t0, 1)
    return result


def _bh_sig(pvals, alpha=FDR_ALPHA):
    _, n_sig, _ = R3.fdr_bh_qs([float(x) for x in pvals])
    sig = [False] * len(pvals)
    order = np.argsort(np.asarray(pvals, float), kind="stable")
    for j in range(int(n_sig)):
        sig[int(order[j])] = True
    return sig


def _bh_qmin(pvals):
    _, _, q = R3.fdr_bh_qs([float(x) for x in pvals])
    return round(float(q), 4) if len(pvals) else 1.0


# --- эксперимент ---------------------------------------------------------------

def run_experiment(n_workers=8, use_pool=True):
    """Полный канон R3b. Детерминирован; elapsed/generated вне payload."""
    t0 = time.time()
    sh = R3._shared()
    n = sh["n"]
    max_day = pd.Timestamp(sh["day"].max())
    assert max_day.normalize() <= VAL_END.normalize(), "слоты за VAL_END участвуют"
    usable_folds = [int(f) for f in sh["usable_folds"]]
    assert usable_folds, "нет usable фолдов"
    fold_col = {int(f): j for j, f in enumerate(usable_folds)}
    base_cfgs = _r3a_base_configs()
    base_cfg_map = {int(f): dict(c) for f, c in base_cfgs}

    # ---- parity-контроль подложки (R0: k=8, dec=None, floor=None) -------------
    r_par = R3._run_judge(sh, dict(k=8, dec=None, floor=None), np.ones(n, bool),
                          tag="parity")
    b_par = s0._book(r_par, 8)
    parity_ok = all(abs(float(b_par[kk]) - float(PARITY_EXPECTED[kk])) < 1e-9
                    for kk in PARITY_EXPECTED)
    parity_control = {"ok": bool(parity_ok), "n": int(b_par["n"]),
                      "evg_bp": b_par["ev_gross_bp"], "mean": b_par["mean_pct"],
                      "p5": b_par["p5_pct"], "worst": b_par["worst_pct"],
                      "dd": b_par["maxdd_pct"]}
    assert int(r_par.audit["n_test_in_aggregates"]) == 0, "n_test != 0 (parity)"

    # ---- детерминизм L1 (веса) + L2 kNN (A-L3) ---------------------------------
    sub_all = sh["tr_all"] & sh["finite_ev1"]
    Za = R3._scaled(sh, sh["tr_all"])
    ya = (sh["ev1"] > 0).astype(float)
    swa = build_weights(sh["ev1"], sub_all)
    w1 = fit_logit_w(Za[sub_all], ya[sub_all], swa[sub_all])
    w2 = fit_logit_w(Za[sub_all], ya[sub_all], swa[sub_all])
    logit_det = bool(np.array_equal(R3._logit_p(Za, w1), R3._logit_p(Za, w2)))
    g1 = _gbdt_fit_w(Za[sub_all], ya[sub_all], swa[sub_all])
    g2 = _gbdt_fit_w(Za[sub_all], ya[sub_all], swa[sub_all])
    gbdt_det = bool(np.array_equal(g1.predict_proba(Za)[:, 1],
                                   g2.predict_proba(Za)[:, 1]))
    f0 = usable_folds[0]
    eva = _ev_hat("oof", f0, False)
    evb = _ev_hat("oof", f0, False)
    knn_determinism = bool(np.array_equal(eva, evb))
    model_determinism = {"logit_w": logit_det, "gbdt_w": gbdt_det,
                         "knn": knn_determinism,
                         "knn_note": "KDTree.query однопоточный (n_jobs n/a); "
                                     "двойной build+query идентичен (assert)"}

    # ---- общая нуль-раздача (батарея qualifying-леги) ---------------------------
    rng = np.random.default_rng(SEED)
    perm_idx = [rng.permutation(n).astype(np.int64) for _ in range(PLACEBO_N)]
    _init_worker(perm_idx)      # и в main-процессе (FDR батареи, fallback)

    pool = None
    if use_pool and n_workers > 1:
        pool = mp.Pool(processes=int(n_workers), initializer=_init_worker,
                       initargs=(perm_idx,))
    if pool is None:
        _map = lambda fn, it, *a, **k: [fn(x) for x in it]  # noqa: E731
    else:
        _map = pool.map

    # ---- БАЗА (A-B1: fold-OOF-пул R3a verbatim, per-fold f*) ---------------------
    t_base = time.time()
    base_oof = _map(_book_oof_task,
                    [dict(leg="base", fold=int(f), model=base_cfg_map[int(f)]["model"],
                          q=float(base_cfg_map[int(f)]["q"]),
                          k=int(base_cfg_map[int(f)]["k"]),
                          dec=float(base_cfg_map[int(f)]["dec"]),
                          floor=base_cfg_map[int(f)]["floor"])
                     for f in usable_folds], chunksize=1)
    base_oof.sort(key=lambda r: int(r["fold"]))
    for i, r in enumerate(base_oof):
        base_oof[i] = dict(r, cfg=cfg_str(base_cfg_map[int(r["fold"])]))
    base_pool_ref = _leg_pool(base_oof)
    base_trades = base_pool_ref["trades"]

    # база, frozen-политика (A-M3): модальный конфиг R3a для всех фолдов
    base_frozen = _map(_book_oof_task,
                       [dict(leg="base", fold=int(f), model="logit",
                             q=float(MODAL_POLICY["q"]), k=int(MODAL_POLICY["k"]),
                             dec=float(MODAL_POLICY["dec"]),
                             floor=MODAL_POLICY["floor"])
                        for f in usable_folds], chunksize=1)
    base_frozen.sort(key=lambda r: int(r["fold"]))
    base_frozen_ref = _leg_pool(base_frozen)
    base_frozen_trades = base_frozen_ref["trades"]

    # база, deployment (A-B1: справочная строка, НЕ якорь)
    p_b = R3._p_hat2("final", None, "logit")
    thr_db = float(np.quantile(p_b[sh["tr_all"]], float(MODAL_POLICY["q"])))
    dep_res_b = R3._run_judge(sh, dict(k=int(MODAL_POLICY["k"]),
                                       dec=float(MODAL_POLICY["dec"]),
                                       floor=MODAL_POLICY["floor"]),
                              sh["M_BOTH"] & (p_b >= thr_db), tag="base deploy")
    b_dep_b = s0._book(dep_res_b, int(MODAL_POLICY["k"]))
    base = {
        "leg": "base",
        "per_fold_cfg": [cfg_str(base_cfg_map[int(f)]) for f in usable_folds],
        "anchor_note": "A-B1: базис = fold-OOF-пул R3a verbatim (per-fold f*); "
                       "EVg_pool = sum r_bp / n_pool; deployment — справочно",
        "pool": {k: base_pool_ref[k] for k in ("pool_mean", "pool_p5",
                                               "pool_worst", "pool_dd",
                                               "pool_months", "pool_n",
                                               "pool_cost")},
        "evg_pool_bp": base_pool_ref["evg_pool_bp"],
        "n_trades_pool": base_pool_ref["n_trades_pool"],
        "frozen_evg_pool_bp": base_frozen_ref["evg_pool_bp"],
        "frozen_n_trades_pool": base_frozen_ref["n_trades_pool"],
        "deployment_ref": {"modal": dict(MODAL_POLICY),
                           "mean": b_dep_b["mean_pct"], "p5": b_dep_b["p5_pct"],
                           "worst": b_dep_b["worst_pct"], "dd": b_dep_b["maxdd_pct"],
                           "n": int(b_dep_b["n"]), "evg_bp": b_dep_b["ev_gross_bp"]},
    }
    t_base_s = time.time() - t_base

    # ---- ЛЕГИ (поверхность ΔEVg) -------------------------------------------------
    legs = {}
    exec_legs = []
    for leg, grid in (("L1", grid_configs_l1()), ("L2", grid_configs_l2())):
        t_leg = time.time()
        nested = _map(_book_nested_task,
                      [dict(leg=leg, idx=int(c["idx"]), fold=int(f),
                            model=c.get("model"), q=c["q"], k=c["k"], dec=c["dec"],
                            floor=c["floor"])
                       for f in usable_folds for c in grid], chunksize=8)
        Msel, Wsel, Csel = _select_surface(nested, len(grid), usable_folds)
        acc = {}
        for r in nested:
            acc.setdefault(int(r["fold"]), []).append(r)
        per_fold = []
        for f in usable_folds:
            best, fold_fail = R3.select_by_rule(acc[f])
            sel = cfg_index(leg, grid, int(best["idx"]))
            per_fold.append(dict(
                fold=int(f), cfg=cfg_str(sel), selected=dict(sel),
                select_mean=best["select_mean"], select_worst=best["select_worst"],
                select_cost=best["select_cost"], fold_fail=bool(fold_fail)))
        oof_tasks = [dict(leg=leg, fold=int(pf["fold"]),
                          model=pf["selected"].get("model"),
                          q=pf["selected"]["q"], k=pf["selected"]["k"],
                          dec=pf["selected"]["dec"], floor=pf["selected"]["floor"])
                     for pf in per_fold]
        oof_rows = _map(_book_oof_task, oof_tasks, chunksize=1)
        oof_rows.sort(key=lambda r: int(r["fold"]))
        # frozen-политика (A-M3): та же модель леги, конфиг модальный R3a
        frozen_tasks = [dict(leg=leg, fold=int(f),
                             model=("knn" if leg == "L2" else "logit"),
                             q=float(MODAL_POLICY["q"]), k=int(MODAL_POLICY["k"]),
                             dec=float(MODAL_POLICY["dec"]),
                             floor=MODAL_POLICY["floor"])
                        for f in usable_folds]
        frozen_rows = _map(_book_oof_task, frozen_tasks, chunksize=1)
        frozen_rows.sort(key=lambda r: int(r["fold"]))
        frozen_ref = _leg_pool(frozen_rows)

        pool_ref = _leg_pool(oof_rows)
        dci = delta_evg_ci(base_trades, pool_ref["trades"], B=B_DELTA, seed=SEED)
        dci_frozen = delta_evg_ci(base_frozen_trades, frozen_ref["trades"],
                                  B=B_DELTA, seed=SEED)
        spread = _per_fold_evg(base_oof, oof_rows, usable_folds)
        modal = _modal_sel(leg, per_fold)
        gate_evg = bool(dci["pass_"])
        exec_legs.append(leg)
        leg_res = {
            "leg": leg, "grid_n": len(grid), "gate_evg": bool(gate_evg),
            "per_fold_selection": [
                {k2: pf[k2] for k2 in ("fold", "selected", "cfg",
                                       "select_mean", "select_worst",
                                       "select_cost", "fold_fail")}
                for pf in per_fold],
            "modal": {k2: modal[k2] for k2 in ("unique", "cfg", "cfg_str")},
            "pool": {k: pool_ref[k] for k in ("pool_mean", "pool_p5",
                                              "pool_worst", "pool_dd",
                                              "pool_months", "pool_n",
                                              "pool_cost")},
            "evg_pool_bp": pool_ref["evg_pool_bp"],
            "n_trades_pool": pool_ref["n_trades_pool"],
            "delta_evg": dci,
            "delta_evg_per_fold": spread,
            "delta_evg_frozen_policy": {
                "base_evg_pool_bp": base_frozen_ref["evg_pool_bp"],
                "leg_evg_pool_bp": frozen_ref["evg_pool_bp"],
                "fact_delta_bp": dci_frozen["fact_delta_bp"],
                "ci_lb": dci_frozen["lb"],
                "note": "frozen-политика: модальный R3a q0.88/k5/dec0.55/"
                        "floorNone для всех фолдов (A-M3); гейтом НЕ является"},
            "deployment_ref": {},
            "timing_s": round(time.time() - t_leg, 1),
            "_oof_rows": oof_rows, "_surfaces": (Msel, Wsel, Csel),
        }
        # deployment (A-B1: справочная строка)
        p_f = _predict(leg, "final", None, modal["cfg"].get("model"))
        thr_deploy = float(np.quantile(p_f[sh["tr_all"]], float(modal["cfg"]["q"])))
        dep_cfg = dict(k=int(modal["cfg"]["k"]), dec=float(modal["cfg"]["dec"]),
                       floor=modal["cfg"]["floor"])
        dep_res = R3._run_judge(sh, dep_cfg,
                                sh["M_BOTH"] & (p_f >= thr_deploy),
                                tag=f"deploy {leg}")
        b_dep = s0._book(dep_res, int(modal["cfg"]["k"]))
        leg_res["deployment_ref"] = {
            "modal": dict(modal["cfg"]),
            "mean": b_dep["mean_pct"], "p5": b_dep["p5_pct"],
            "worst": b_dep["worst_pct"], "dd": b_dep["maxdd_pct"],
            "n": int(b_dep["n"]), "evg_bp": b_dep["ev_gross_bp"]}
        print(f"  {leg}: evg={pool_ref['evg_pool_bp']} n={pool_ref['n_trades_pool']} "
              f"delta={dci['fact_delta_bp']} lb={dci['lb']} p={dci['p_delta']} "
              f"gate={gate_evg} modal={modal['cfg_str']} "
              f"[{time.time()-t0:.0f}s]", flush=True)
        legs[leg] = leg_res

    # ---- Holm по событию «CI LB>0» (A-H2) по исполнившимся легам -----------------
    p_legs = [legs[leg]["delta_evg"]["p_delta"] for leg in exec_legs]
    hm = holm_adjust(p_legs, alpha=HOLM_ALPHA)
    holm_map = dict(zip(exec_legs, hm["sig_mask"]))
    holm_padj = dict(zip(exec_legs, hm["p_adj"]))
    for leg in exec_legs:
        legs[leg]["holm_sig"] = bool(holm_map[leg])
        legs[leg]["holm_p_adj"] = holm_padj[leg]

    # ---- подтверждающая батарея (ТОЛЬКО qualifying: gate EVg PASS) ---------------
    batteries = {}
    for leg in ("L1", "L2"):
        lr = legs.get(leg)
        if lr is None or not lr["gate_evg"]:
            batteries[leg] = {"run": False,
                              "why": "ΔEVg < +25 or CI LB <= 0 (gate EVg FAIL)"}
            continue
        Msel, Wsel, Csel = lr["_surfaces"]
        oof_rows = lr["_oof_rows"]
        print(f"  [battery] {leg} qualifying -> подтверждающая батарея R3a",
              flush=True)
        bat = _confirm_battery(leg, oof_rows, Msel, Wsel, Csel,
                               lr["per_fold_selection"], sh, pool, perm_idx,
                               fold_col)
        lr["battery_pass"] = bool(bat["pass"])
        lr["combined_pass"] = bool(lr["gate_evg"] and lr.get("holm_sig")
                                   and bat["pass"])
        batteries[leg] = dict(run=True,
                              **{k: bat[k] for k in
                                 ("pool_pass", "ci_ok", "placebo_ok", "fdr_ok",
                                  "pbo_ok", "by_year_ok", "pass")},
                              detail={k: bat[k] for k in
                                      ("pool", "pool_gates", "ci", "placebo",
                                       "fdr", "pbo", "deployment")},
                              elapsed_s=bat["elapsed_s"])
        print(f"  [battery] {leg}: pass={bat['pass']} "
              f"(pool={bat['pool_pass']}, ci={bat['ci_ok']}, "
              f"placebo={bat['placebo_ok']}, fdr={bat['fdr_ok']}, "
              f"pbo={bat['pbo_ok']}, by={bat['by_year_ok']})", flush=True)

    for leg in ("L1", "L2"):
        lr = legs.get(leg)
        if lr is None:
            continue
        lr.setdefault("battery_pass", False)
        lr.setdefault("combined_pass", bool(lr["gate_evg"] and lr["holm_sig"]))

    if pool is not None:
        pool.close()
        pool.join()

    # ---- вердикты (A-H2) -----------------------------------------------------------
    exec_verdicts = {leg: ("PASS" if legs[leg]["combined_pass"] else "FAIL")
                     for leg in exec_legs}
    exec_verdicts["L3"] = "NOT-RUN"
    adopted = [leg for leg in exec_legs if legs[leg]["combined_pass"]]
    adopted.sort(key=lambda x: -legs[x]["delta_evg"]["fact_delta_bp"])
    fail_criterion = not adopted

    report = {
        "generated_by": "scripts/diag/surge_r3b_20261227.py",
        "dataset": "df-h1-20261220", "trial": TRIAL, "amend": AMEND,
        "n_test_read": 0, "val_end": str(VAL_END.date()),
        "config": {
            "seed": SEED, "b_delta": B_DELTA, "k_nn": K_NN,
            "gate_delta_bp": GATE_DELTA_BP, "pit_gap_h24": PIT_GAP_H24,
            "holm_alpha": HOLM_ALPHA,
            "modal_policy": dict(MODAL_POLICY),
            "features": list(R3.FEATURE_NAMES), "n_features": int(R3.N_FEATURES),
            "l1_grid_n": 96, "l2_grid_n": 48,
            "l1_grid": "model x q x k x dec x floor (verbatim R3a)",
            "l2_grid": "q x k x dec x floor (model fixed=knn)",
            "k_sl": K_SL, "geometry": "TP=4SL, SL=max(2%, k_sl*ATR20)",
            "wfcv": {"n_folds": N_FOLDS, "purge": PURGE, "embargo": EMBARGO,
                     "fit_frac": FIT_FRAC,
                     "rule": "max select-mean s.t. worst>=-2.5 and cost<=0.27"},
        },
        "usable_folds": usable_folds,
        "excluded_folds": [int(f) for f in range(1, N_FOLDS)
                           if f not in usable_folds],
        "coverage_note": R3._COVERAGE_NOTE,
        "trivial": {"n_slots": int(n), "n_names": int(sh["m"]),
                    "n_test_in_aggregates":
                        int(r_par.audit["n_test_in_aggregates"])},
        "model_determinism": model_determinism,
        "base": base, "legs": legs_now_reportable(legs),
        "holm": {"order": exec_legs, "k": int(hm["k"]),
                 "p_delta": [round(float(legs[l]["delta_evg"]["p_delta"]), 4)
                             for l in exec_legs],
                 "p_adj": hm["p_adj"], "sig": hm["sig_mask"],
                 "event": "CI LB>0 (ΔEVg>0) — bootstrap p", "alpha": HOLM_ALPHA,
                 "note": "Holm по ИСПОЛНИВШИМСЯ легам (L3=NOT-RUN)"},
        "l3": {"leg": "L3", "status": "NOT-RUN",
               "reason": "PIT-1m/анатомии 1m входа top-имени слота в "
                         "data/processed НЕТ (df-b1-20261221 subhour_5m/15m — "
                         "НЕ 1m; подставлять ЗАПРЕЩЕНО, A-L1); перенос в очередь "
                         "§7-L3 (5m-тайминг входа)", "budget_cpu": "<= 5 min"},
        "battery_not_independent_note":
            "Батарея считается на том же fold-OOF-пуле, что и ΔEVg — это НЕ "
            "независимое подтверждение; независимая проверка — только R4/test "
            "(ADR-0044); конфликт задокументирован (A-H2).",
        "battery": batteries,
        "exec_verdicts": exec_verdicts,
        "adopted": adopted,
        "fail_criterion": bool(fail_criterion),
        "parity_control": parity_control,
        "deviations": _DEVIATIONS,
        "timing": {"base_s": round(t_base_s, 1),
                   "legs_s": {leg: lr["timing_s"] for leg, lr in legs.items()},
                   "battery_s": {leg: b.get("elapsed_s")
                                 for leg, b in batteries.items()},
                   "total_s": round(time.time() - t0, 1)},
    }
    print(f"  legs {report['timing']['legs_s']} total "
          f"{report['timing']['total_s']}s  verdicts={exec_verdicts} "
          f"adopted={adopted}", flush=True)
    return report


def legs_now_reportable(legs):
    """Чистый срез легов для отчёта (без рабочих структур/больших массивов)."""
    out = {}
    for leg, lr in legs.items():
        out[leg] = {k3: v for k3, v in lr.items()
                    if k3 not in ("_oof_rows", "_surfaces", "trades")}
    return out


# --- CLI -----------------------------------------------------------------------

def _payload_sha(report):
    """SHA256 детерминированного payload. Исключены: generated_utc/elapsed_s/
    payload_sha256 + timing (wall-clock breakdown, не научный вывод) — включая
    вложенный `timing_s` каждого лега и `elapsed_s` батарей (иначе
    канон==RERUN x2 неудовлетворим по построению, как и в R3a)."""
    _ph = {k: v for k, v in report.items()
           if k not in ("generated_utc", "elapsed_s", "payload_sha256", "timing")}
    _ph = dict(_ph)
    _ph["legs"] = {lg: {k2: v2 for k2, v2 in lr.items() if k2 != "timing_s"}
                   for lg, lr in _ph.get("legs", {}).items()}
    if isinstance(_ph.get("battery"), dict):
        _ph["battery"] = {lg: {k2: v2 for k2, v2 in b.items() if k2 != "elapsed_s"}
                          for lg, b in _ph["battery"].items()}
    return hashlib.sha256(
        json.dumps(_ph, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()


def _md(report, payload, elapsed):
    z = report
    L = [
        "# surge-r3b-20261227 — fine-rank маргин (веса y_R / E4 kNN / B2 1m) "
        f"({z['trial']}; {z['amend']})", "",
        f"- payload_sha256: `{payload}` · elapsed_s: {elapsed} · n_test_read: 0", "",
        f"- base (A-B1, пул R3a verbatim): "
        f"`{json.dumps(z['base'], ensure_ascii=False)}`", "",
        "## Вердикты легов",
        (f"- L1 (веса y_R): {z['exec_verdicts']['L1']} — "
         f"gate_evg={z['legs']['L1']['gate_evg']} holm_sig="
         f"{z['legs']['L1']['holm_sig']} battery_pass="
         f"{z['legs']['L1']['battery_pass']} — "
         f"`{json.dumps(z['legs']['L1']['delta_evg'], ensure_ascii=False)}`"),
        (f"- L2 (E4 kNN k=200): {z['exec_verdicts']['L2']} — "
         f"gate_evg={z['legs']['L2']['gate_evg']} holm_sig="
         f"{z['legs']['L2']['holm_sig']} battery_pass="
         f"{z['legs']['L2']['battery_pass']} — "
         f"`{json.dumps(z['legs']['L2']['delta_evg'], ensure_ascii=False)}`"),
        (f"- L3 (B2 1m): {z['l3']['status']} — {z['l3']['reason']}"), "",
        f"- Holm(event=CI LB>0, k={z['holm']['k']}): p={z['holm']['p_delta']} "
        f"adj={z['holm']['p_adj']} sig={z['holm']['sig']}", "",
        f"- adopted: {z['adopted']} · FAIL-критерий (ни один лега): "
        f"{z['fail_criterion']}", "",
        (f"- батарея НЕ независима: {z['battery_not_independent_note']}"), "",
        (f"- ΔEVg frozen-политика (A-M3): "
         f"L1 {json.dumps(z['legs']['L1']['delta_evg_frozen_policy'], ensure_ascii=False)}"
         f" · L2 "
         f"{json.dumps(z['legs']['L2']['delta_evg_frozen_policy'], ensure_ascii=False)}"),
        "",
        "## per_fold_selection",
        "```",
        "\n".join(f"L1 f{p['fold']}: {p['cfg']} (mean {p['select_mean']}, worst "
                  f"{p['select_worst']}, cost {p['select_cost']}, fail="
                  f"{p['fold_fail']})"
                  for p in z['legs']['L1']['per_fold_selection']),
        "\n".join(f"L2 f{p['fold']}: {p['cfg']} (mean {p['select_mean']}, worst "
                  f"{p['select_worst']}, cost {p['select_cost']}, fail="
                  f"{p['fold_fail']})"
                  for p in z['legs']['L2']['per_fold_selection']),
        "```", "",
        "## parity_control",
        f"- `{json.dumps(z['parity_control'], ensure_ascii=False)}` ok="
        f"{z['parity_control']['ok']}", "",
        f"## model_determinism "
        f"`{json.dumps(z['model_determinism'], ensure_ascii=False)}`", "",
        "## отступления",
        "\n".join(f"- {a}: {b}" for a, b in z['deviations']), "",
    ]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/surge-r3b-20261227"))
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--serial", action="store_true", help="без multiprocessing")
    a = ap.parse_args(argv)
    print(f"  [R3b+AMEND R3b-1] base(f* R3a) + L1({len(grid_configs_l1())} cfgs) "
          f"+ L2({len(grid_configs_l2())} cfgs) + L3(NOT-RUN) через "
          f"Pool[{a.n_workers}]; стат-слой <= 5 мин CPU; xgboost_ok={_XGB_OK}",
          flush=True)
    t0 = time.time()
    report = run_experiment(n_workers=a.n_workers, use_pool=not a.serial)
    report["generated_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    report["elapsed_s"] = round(time.time() - t0, 1)
    payload = _payload_sha(report)
    report["payload_sha256"] = payload
    _ph = {k: v for k, v in report.items() if k not in ("generated_utc", "elapsed_s")}
    out = Path(a.out)
    out.with_suffix(".json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    out.with_suffix(".payload.json").write_text(
        json.dumps(_ph, sort_keys=True, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    out.with_suffix(".md").write_text(
        _md(report, payload, report["elapsed_s"]), encoding="utf-8")
    print(json.dumps({
        "payload_sha256": payload,
        "base": report["base"],
        "exec_verdicts": report["exec_verdicts"],
        "adopted": report["adopted"],
        "L1_delta": report["legs"]["L1"]["delta_evg"],
        "L2_delta": report["legs"]["L2"]["delta_evg"],
        "L1_frozen": report["legs"]["L1"]["delta_evg_frozen_policy"],
        "L2_frozen": report["legs"]["L2"]["delta_evg_frozen_policy"],
        "holm": report["holm"],
        "fail_criterion": report["fail_criterion"],
        "parity_ok": report["parity_control"]["ok"],
        "n_test_read": 0,
    }, ensure_ascii=False, default=str))
    print("wrote", out.with_suffix(".json"), out.with_suffix(".payload.json"),
          out.with_suffix(".md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
