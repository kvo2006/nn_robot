"""SURGE-3 A1 — приёмка кандидата k=3, q=0.85 (PLAN-20261227x, T-20261227-102; ADR-0059/0055/0054/0044).

Полная пре-рег батарея над кандидатом `k=3, q=0.85, dec=0.65, пол -2 %,
маски both, гейт M2 (7 слот-фич)`, скор-фикс gbdt70
(`reports/surge-p2-20261225-real-b.S.npz`), df-h1-панель (<= VAL_END 2025-04-23),
`n_test=0` (ADR-0044; `test` не читается). Канон книги — ADR-0059: континуальная
OOF-траектория (одна equity), месячный пол всегда ON, `dec=0.65` фикс, `q` —
train-квантиль `p_hat`, `cost = costs/(avg_eq·months)` (ADR-0056, из judge-metrics).

Блоки:
  1. Воспроизводимость: канон == RERUN x2 (два процесса --out ...-a/-b);
     payload-SHA байт-идентичен (без generated_utc/elapsed_s) + независимый
     перепрогон probe-строки (сверка с эталоном ADR-0059).
  2. Книга кандидата: mean/p5/worst/maxDD/cost/EVg/tpm/n, by-year (>=5/7),
     сегменты train/val, CI LB month-block bootstrap B=2000 seed 20261227,
     месяц< -3% (ожидается 0.0), экран D@8 + IC_raw (справочно, не ворота).
  3. Placebo >= 100: перестановка `p_hat` по слотам (общая PERMS-раздача,
     rng default_rng(20261227); np.permutation(p_hat)), политика кандидата;
     p = P(mean_placebo >= mean_fact); гейт p <= 0.05.
  4. FDR (BH) q <= 0.10 по 9 конфигам {k3,4,5 x q0.85,0.88,0.90}: p_c —
     эмпирический ранг mean_c среди placebo-раздачи той же политики; ОБЩИЕ
     >=100 перемешиваний, общий seed; отчёт n_p/p_values/significant/q_bh_min.
  5. PBO/CPCV (CSCV, Bailey): матрица 9xT месячных доходностей (континуальные
     книги); выбор на IS-половине «max mean s.t. worst >= -2.5 (fallback max-
     mean; tie-break k*1000+q)»; гейт pbo <= 0.2 ∧ cp_cv <= 0.2 (S=8 групп).
  6. Вложенный отбор k по train-фолдам (F=4, ~12 мес): гейт M2 обучен ТОЛЬКО на
     слотах строго ДО eval-блока (PIT; масштаб+медиана+порог q по этой части),
     книга на eval-окне для k{3,4,5}; k_f = argmax mean s.t. worst >= -2.5;
     отчёт k_f/мода/стабильность (мода==3 => «k=3 стабилен»).
  7. Стресс 10 бп RT (cost_bp=5/сторона): mean/p5/worst/dd;
     missed = n_missed_fill/n_attempts <= 1 %; n >= 100.
  8. Аудит: n_test_in_aggregates==0 в каждом прогоне; пороги — только train;
     политика не перевыбирается.
  9. Выход: reports/surge-a1-20261227.{json,payload.json,md}; payload_sha256.

Детерминизм: без недетерминированных источников; Pool[8] spawn-safe
(воркер грузит данные сам — per-process `_shared()`), результаты собираются
в фиксированном порядке; payload без elapsed_s/generated_utc.

Запуск:  .\\scripts\\run.ps1 scripts\\diag\\surge_a1_accept_20261227.py
         (второй процесс с тем же аргументом == RERUN; сравнение payload-файлов).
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

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import surge_d0_20261224 as s0  # noqa: E402
import surge_r1_20261226 as r1  # noqa: E402
from nn_robot.signal.surge_judge_v5 import judge_hh_v5  # noqa: E402

# --- канонические константы (фиксация до вычислений; пре-рег T-20261227-102) ----
CANDIDATE = dict(k=3, q=0.85, dec=0.65, floor=-0.020, mask="both", k_sl=2.0)
K_GRID = (3, 4, 5)
Q_GRID = (0.85, 0.88, 0.90)
PLACEBO_N = 128          # >= 100 (гейт «placebo >= 100»; общие для FDR)
PLACEBO_SEED = 20261227  # общий seed перемешиваний p_hat
B_BOOT = 2000            # month-block bootstrap (пре-рег батареи)
CI_SEED = 20261227
FDR_ALPHA = 0.10
N_PBO_S = 8              # групп CSCV
PBO_VALID_WORST = -2.5   # правило отбора IS-половины (пре-рег A1)
STRESS_COST_BP = 5.0     # 10 бп RT = 5 бп/сторона
MISSED_MAX = 0.01
COST_DRAG_MAX = 0.27     # внутренний маргин cost
COST_DRAG_GATE = 0.30
N_TRADES_MIN = 100
MARGIN_WORST = -2.5      # внутренний маргин worst
MARGIN_VAL_MEAN = 3.0    # маргин val-mean (эталон 1.693 < 3.0 => test не читается)
BY_YEAR_MIN = 5          # >= 5/7
MIN_NAMES = 20           # min имён в слоте (гейт M2 / экран D@k)
VAL_END_TS = pd.Timestamp("2025-04-23")

# эталонные числа A1 (probe, reports/probe-gate-k3-20261227.md; ADR-0059)
ANCHOR = {
    "book": {"mean_pct": 3.048, "p5_pct": -1.29, "worst_pct": -2.01,
             "maxdd_pct": -5.28, "cost_drag_pct": 0.249, "ev_gross_bp": 147.9,
             "trades_per_month": 13.0, "n": 933},
    "train": {"mean_pct": 3.598, "worst_pct": -1.23, "months": 52},
    "val": {"mean_pct": 1.693, "worst_pct": -2.01, "months": 19},
    "ci_lb_probe": 2.17,        # probe: B=1000 seed 20261225, 2.5 %-квантиль
    "months_lt_3pct": 0.0,
    "by_year": {"2019": 1.13, "2020": 5.12, "2021": 5.31, "2022": 2.80,
                "2023": 1.89, "2024": 1.93, "2025": 1.88},
}
TOL_PCT = 0.0015   # pct-метрики допуск
TOL_BY = 0.005     # by-year (2 знака)

_NPZ = ROOT / "reports/surge-p2-20261225-real-b.S.npz"


# ---------------------------------------------------------------------------
# сетка (фиксированный порядок: k-major, затем q)
# ---------------------------------------------------------------------------

def grid_configs():
    """9 конфигов приёмки {k3,4,5 x q0.85,0.88,0.90} — фикс. порядок."""
    out = []
    for k in K_GRID:
        for q in Q_GRID:
            out.append(dict(k=int(k), q=float(q), dec=0.65, floor=-0.020,
                            mask="both", k_sl=2.0))
    return out


def cfg_key(c):
    return (int(c["k"]), float(c["q"]))


def cfg_str(c):
    return f"k{int(c['k'])}_q{float(c['q']):.2f}"


def cfg_pack(c):
    """Ти-брейк PBO: k*1000 + q*100 (k3_q0.85 -> 3850.0)."""
    return float(int(c["k"]) * 1000 + int(round(float(c["q"]) * 100)))


# ---------------------------------------------------------------------------
# данные (per-process кэш; воркер грузит сам — spawn-safe)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _shared():
    """Панель/скор/фичи/маски (read-only). Повторяет probe_gate_k3 построение."""
    panel, ep, _S_n1, *_rest, orc, ret24m, mk, atr = s0._load()
    G = np.load(_NPZ)["gbdt70"].astype(np.float64)
    n, m = G.shape
    hidx_list = list(panel.hidx)
    hidx_dt = pd.to_datetime(np.asarray(panel.hidx))
    hour = np.asarray(panel.slot_hour)
    day = r1.slot_day_arr(panel)
    ret24m = np.asarray(ret24m, dtype=np.float64)
    mk64 = np.asarray(mk, dtype=np.float64)
    v = pd.Series(mk64).rolling(60, min_periods=30).std().to_numpy()
    q90v = float(np.nanquantile(v[hidx_dt <= s0.TRAIN_END], 0.90))
    M_BOTH = np.where(np.isfinite(v), (hour >= 11) & (v <= q90v), True).astype(bool)
    # per-slot признаки M2 (7 фич) + ev1 (как probe_gate_k3). feat_raw — с NaN.
    feat_raw = np.full((n, 7), np.nan)
    ev1 = np.full(n, np.nan)
    for i in range(n):
        row = G[i]
        ok = np.isfinite(row) & np.isfinite(ret24m[i])
        if ok.sum() < MIN_NAMES:
            continue
        idx = np.flatnonzero(ok)
        mu = float(np.mean(row[idx]))
        dev = np.abs(row[idx] - mu)
        j = idx[int(np.argmax(dev))]
        ev1[i] = np.sign(row[j] - mu) * ret24m[i, j]
        feat_raw[i] = [dev.max() / (np.std(row[idx]) + 1e-12), np.std(row[idx]),
                       v[i] if np.isfinite(v[i]) else np.nan, idx.size, hour[i],
                       float(mk64[i]) if np.isfinite(mk64[i]) else 0.0,
                       float(hour[i] >= 11)]
    tr = (hidx_dt <= s0.TRAIN_END) & np.isfinite(ev1)
    return dict(panel=panel, ep=ep, G=G, atr=atr, ret24m=ret24m, mk=mk64,
                q90=float(q90v), M_BOTH=M_BOTH, hidx_list=hidx_list,
                hidx_dt=hidx_dt, hour=hour, day=day, feat_raw=feat_raw,
                ev1=ev1, tr=tr, n=int(n), m=int(m))


def fit_logit(A, b, lam=1.0, iters=600, lr=0.2):
    """Logit (жёсткий GD, L2 lam=1.0, 600 итер, lr=0.2) — verbatim probe."""
    A1 = np.c_[np.ones(len(A)), A]
    w = np.zeros(A1.shape[1])
    for _ in range(int(iters)):
        p = 1 / (1 + np.exp(-A1 @ w))
        w -= lr * (A1.T @ (p - b) / len(b) + lam * np.r_[0.0, w[1:]] / len(b))
    return w


def _scale(feat_raw, base):
    """Масштабирование фич по базе `base`: медиана/mean/std базы (PIT)."""
    med = np.nanmedian(feat_raw[base], axis=0)[np.newaxis, :]
    r = np.where(np.isfinite(feat_raw), feat_raw,
                 np.broadcast_to(med, feat_raw.shape))
    mu = r[base].mean(axis=0)
    sd = r[base].std(axis=0) + 1e-12
    return (r - mu) / sd


def _fit_gate(sh, base_mask, q):
    """Гейт M2 (logit, 7 фич) на `base_mask` (слоты строго до eval-блока):
    масштаб/медиана по базе, порог q — квантиль p_hat базы (PIT).
    Возвращает (p_hat, thr, w)."""
    base = base_mask & np.isfinite(sh["ev1"])
    if int(base.sum()) == 0:
        raise RuntimeError("пустое train-подмножество для гейта M2")
    Z = _scale(sh["feat_raw"], base)
    y = (sh["ev1"] > 0).astype(float)
    w = fit_logit(Z[base], y[base])
    p_hat = 1 / (1 + np.exp(-(np.c_[np.ones(sh["n"]), Z] @ w)))
    thr = float(np.nanquantile(p_hat[base], float(q)))
    return p_hat, thr, w


def full_gate(sh):
    """Канонический гейт кандидата: base = весь train (hidx<=TRAIN_END)."""
    return _fit_gate(sh, sh["tr"], CANDIDATE["q"])


# ---------------------------------------------------------------------------
# книга судьи + месячные серии
# ---------------------------------------------------------------------------

def _run_judge(sh, cfg, allow, cost_bp=None, tag=""):
    """Прогон judge v5 по конфигу политики (канонический вызов probe).
    cost_bp=None -> дефолт COST_BP_PER_SIDE (7.25 бп/сторона)."""
    kw = dict(signed=True, k=int(cfg["k"]), liq=True, guards=True,
              warmup_days=60, sl=s0.SL_ATR, tp_mult=4.0, H=s0.H_CANON,
              wall_cap=s0.WALL_CANON, atr=sh["atr"], k_sl=float(cfg["k_sl"]),
              sl_floor=s0.SL_ATR, tp_rule="4sl", risk_sum_cap=0.05,
              allow=allow, sizing_dec=cfg["dec"], floor_mtd=cfg["floor"])
    if cost_bp is not None:
        kw["cost_bp"] = float(cost_bp)
    res = judge_hh_v5(sh["panel"], np.array(sh["G"], dtype=np.float64, copy=True),
                      entry_map=sh["ep"], **kw)
    assert res.audit["n_test_in_aggregates"] == 0, f"n_test!=0 в {tag}"
    # пороги гейта — только train (квантиль q90v по train, порог q по train-части)
    return res


def monthly_series_pct(eq, hidx_dt, val_end=VAL_END_TS):
    """Месячные доходности eq (%), траектория <= val_end (как probe/verify)."""
    s = pd.Series(np.asarray(eq, dtype=float), index=hidx_dt).dropna()
    mo = s.resample("ME").last().pct_change().dropna() * 100
    return mo[mo.index <= pd.Timestamp(val_end)]


def book_metrics(res, k):
    """Детерминированный блок книги (ADR-0056 cost: costs/(avg_eq·months))."""
    return s0._book(res, k)


# ---------------------------------------------------------------------------
# статистика (детерминированные функции; переиспользуются тестами)
# ---------------------------------------------------------------------------

def ci_bootstrap(mo_pct: pd.Series, B: int = B_BOOT, seed: int = CI_SEED,
                 q: float = 0.05) -> dict:
    """Month-block bootstrap месячных доходностей (%), LB = квантиль q."""
    v = np.asarray(mo_pct, dtype=float)
    n = int(len(v))
    if n == 0:
        return {"lb": None, "mean": None, "months": 0, "B": B, "seed": seed}
    rng = np.random.default_rng(int(seed))
    means = np.empty(int(B))
    for b in range(int(B)):
        idx = rng.integers(0, n, size=n)
        means[b] = v[idx].mean()
    return {"lb": round(float(np.percentile(means, float(q) * 100)), 3),
            "mean": round(float(v.mean()), 3), "months": int(n),
            "B": int(B), "seed": int(seed), "q": float(q)}


def placebo_pvalue(fact_mean_pct: float, placebo_means_pct) -> float:
    """P(mean_placebo >= mean_fact) = (#>=)/n; min ненулевое = 1/n."""
    v = np.asarray(placebo_means_pct, dtype=float)
    if len(v) == 0:
        return 1.0
    return float(np.count_nonzero(v >= float(fact_mean_pct)) / len(v))


def _pbo_cscv(R: np.ndarray, s_groups: int = N_PBO_S,
              valid_worst: float = PBO_VALID_WORST,
              cfg_packs: np.ndarray | None = None) -> dict:
    """CSCV/PBO (Bailey) по матрице month-returns (n_configs x T). S=8 групп,
    все C(S, S/2) пар; выбор на IS-половине: max mean s.t. worst >= valid_worst
    (пустое допустимое -> max-mean); tie-break cfg_pack (детерминированно).
    PBO = P(выбранная конфигурация хуже медианы OOS); cp_cv = SE(PBO)."""
    M = np.asarray(R, dtype=np.float64)
    if M.ndim != 2 or M.shape[0] < 2 or M.shape[1] < s_groups:
        raise ValueError(f"need 2-D matrix with >= groups cols: {M.shape}")
    T, S = M.shape[1], int(s_groups)
    base = T // S
    extra = T - base * S
    sizes = [base + 1] * extra + [base] * (S - extra)
    bounds = np.cumsum([0] + list(sizes))
    groups = [list(range(bounds[i], bounds[i + 1])) for i in range(S)]
    packs = np.asarray(cfg_packs, dtype=np.float64) if cfg_packs is not None \
        else np.arange(M.shape[0], dtype=np.float64)
    if packs.shape[0] != M.shape[0]:
        raise ValueError("cfg_packs length != n_configs")

    def _select(is_mean, is_worst):
        good = is_worst >= valid_worst
        cand = np.flatnonzero(good) if good.any() else np.arange(M.shape[0])
        k = int(np.lexsort((packs[cand], -is_mean[cand]))[0])
        return int(cand[k])

    n_pairs = n_worse = 0
    for is_groups in __import__("itertools").combinations(range(S), S // 2):
        is_mask = np.zeros(T, bool)
        for g in is_groups:
            is_mask[groups[g]] = True
        oos_mask = ~is_mask
        IS = M[:, is_mask]
        is_mean = IS.mean(axis=1)
        is_worst = IS.min(axis=1)
        sel = _select(is_mean, is_worst)
        oos_mean = M[:, oos_mask].mean(axis=1)
        if oos_mean[sel] < float(np.median(oos_mean)):
            n_worse += 1
        n_pairs += 1
    pbo = n_worse / n_pairs
    cp_cv = float(np.sqrt(pbo * (1.0 - pbo) / n_pairs)) if n_pairs else float("nan")
    return {"n_groups": S, "n_pairs": int(n_pairs), "group_sizes": sizes,
            "pbo": round(float(pbo), 4), "cp_cv": round(cp_cv, 4),
            "rule": f"max mean s.t. worst >= {valid_worst} (IS), "
                    f"fallback max-mean, tie-break cfg_pack",
            "valid_worst": valid_worst}


def fdr_bh_qs(p_values, alpha: float = FDR_ALPHA):
    """BH: (sig_at_alpha, n_rejected, q_bh_min)."""
    p = np.asarray([float(x) for x in p_values])
    n = len(p)
    order = np.argsort(p, kind="stable")
    ranked = p[order]
    thr = alpha * np.arange(1, n + 1) / n
    below = np.flatnonzero(ranked <= thr)
    k = int(below[-1] + 1) if len(below) else 0
    sig = np.zeros(n, bool)
    sig[:k] = True
    sig_arr = np.empty(n, bool)
    sig_arr[order] = sig
    q_bh_min = float(np.min([ranked[j] * n / (j + 1) for j in range(n)])) if n else 1.0
    return sig_arr, int(k), q_bh_min


# ---------------------------------------------------------------------------
# экран D@8 / IC_raw (справочно, НЕ ворота — ADR-0054)
# ---------------------------------------------------------------------------

def d_at_k(S, Y24, k=8, mask=None, min_names=MIN_NAMES):
    """Экран D@k: средний signed ret_net_h24 top-k по |s-mean| (знак=sign(s-mean)).
    Возвращает (mean_bp, n_slots)."""
    S = np.asarray(S, dtype=np.float64)
    Y24 = np.asarray(Y24, dtype=np.float64)
    mu = np.nanmean(S, axis=1, keepdims=True)
    dev = np.abs(S - mu)
    out = []
    for i in range(S.shape[0]):
        if mask is not None and not mask[i]:
            continue
        ok = np.isfinite(dev[i]) & np.isfinite(Y24[i])
        idx = np.flatnonzero(ok)
        if idx.size < min_names:
            continue
        top = idx[np.argsort(-dev[i, idx], kind="stable")[:k]]
        sgn = np.sign(S[i, top] - mu[i, 0])
        out.append(float(np.mean(sgn * Y24[i, top])))
    o = np.asarray(out)
    if o.size == 0:
        return float("nan"), 0
    return round(float(o.mean() * 1e4), 2), int(o.size)


# ---------------------------------------------------------------------------
# multiprocessing: общая нуль-раздача p_hat, воркеры (spawn-safe)
# ---------------------------------------------------------------------------

_W_PERMS = None


def _init_worker(perms):
    global _W_PERMS
    _W_PERMS = perms


def _book_perm_task(task):
    """Placebo/FDR: permuted p_hat, политика конфига; mean книги (%)."""
    sh = _shared()
    cfg = dict(task["cfg"])
    p2 = np.asarray(_W_PERMS[int(task["i"])])
    allow = sh["M_BOTH"] & (p2 >= float(task["thr"]))
    res = _run_judge(sh, cfg, allow, tag=f"perm i{task['i']} {cfg_str(cfg)}")
    return round(float(res.metrics["monthly_mean_pct"] or 0.0), 6)


# ---------------------------------------------------------------------------
# train-фолды (F=4, хронологические, ~12 мес)
# ---------------------------------------------------------------------------

def build_train_folds(sh, n_folds: int = 4):
    """4 хронологических train-фолда по ~12 мес (дни до TRAIN_END)."""
    train_days = sorted({pd.Timestamp(x).normalize() for x, h in
                         zip(sh["panel"].slot_day, sh["hidx_dt"])
                         if h <= s0.TRAIN_END})
    L = len(train_days)
    if L < 3 * n_folds:
        raise RuntimeError(f"train days < 3*{n_folds}: {L}")
    folds = []
    for i, ix in enumerate(np.array_split(np.arange(L), n_folds)):
        d0, d1 = train_days[int(ix[0])], train_days[int(ix[-1])]
        folds.append(dict(f=int(i), d0=pd.Timestamp(d0), d1=pd.Timestamp(d1),
                          n_days=int(len(ix))))
    return folds


def nested_fold_select(sh, fold, q: float = CANDIDATE["q"]):
    """Вложенный выбор k на фолде: гейт M2 на слотах строго ДО eval-блока (PIT),
    книга на eval-окне для k{3,4,5}; k_f = argmax mean s.t. worst >= -2.5.
    Фолд без prior-данных (нет слотов ДО eval-блока) — пропускается (k_f=None)."""
    tr_fold = np.asarray(sh["day"] < fold["d0"])       # строго до eval-блока
    prior_finite = int((tr_fold & np.isfinite(sh["ev1"])).sum())
    base = dict(fold=int(fold["f"]), d0=str(fold["d0"].date()),
                d1=str(fold["d1"].date()), n_days=int(fold["n_days"]),
                prior_finite=prior_finite,
                rule="argmax mean s.t. worst >= -2.5 (fallback max-mean, "
                     "tie-break меньший k)")
    if prior_finite == 0:
        # fold 0: eval-блок начинается с первых данных панели -> PIT-обучение
        # гейта до него невозможно (не looked-ahead, а «нет данных»)
        return dict(base, per_k={}, k_f=None, skipped=True,
                    reason="нет prior-данных до eval-блока (PIT невозможен)")
    p_hat_pt, thr_pt, w_pt = _fit_gate(sh, tr_fold, q)
    in_win = (sh["day"] >= fold["d0"]) & (sh["day"] <= fold["d1"])
    per_k = {}
    for k in K_GRID:
        cfg = dict(k=int(k), q=q, dec=0.65, floor=-0.020, mask="both", k_sl=2.0)
        allow = sh["M_BOTH"] & (p_hat_pt >= thr_pt) & in_win
        res = _run_judge(sh, cfg, allow, tag=f"nested f{fold['f']} k{k}")
        mm = s0._month_metrics_in(np.asarray(res.eq, dtype=float),
                                  sh["hidx_list"], fold["d0"], fold["d1"])
        per_k[k] = dict(mean=mm["mean_pct"] if mm else None,
                        worst=mm["worst_pct"] if mm else None,
                        months=int(mm["months"]) if mm else 0,
                        n=int(len(res.trade_geo)),
                        thr=round(float(thr_pt), 6))
    good = [k for k in K_GRID if per_k[k]["worst"] is not None
            and per_k[k]["worst"] >= PBO_VALID_WORST]
    pool = good if good else [k for k in K_GRID if per_k[k]["mean"] is not None]
    best = max(pool, key=lambda k: (per_k[k]["mean"], -k)) if pool else None
    return dict(base, per_k=per_k, k_f=best, skipped=False, reason=None)


# ---------------------------------------------------------------------------
# полный эксперимент (канон)
# ---------------------------------------------------------------------------

def _py(o):
    """Рекурсивная нормализация numpy -> python (для детерминированного JSON)."""
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(x) for x in o]
    if isinstance(o, np.ndarray):
        return _py(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o)
    return o


def _by_year_dict(mo_pct: pd.Series) -> dict:
    by = {}
    for y in range(2019, 2026):
        ym = mo_pct[mo_pct.index.year == y]
        by[str(y)] = {"mean": round(float(ym.mean()), 4) if len(ym) else None,
                      "months": int(len(ym))}
    return by


def run_experiment(n_workers: int = 8, use_pool: bool = True,
                   placebo_n: int = PLACEBO_N) -> dict:
    """Полный A1-прогон. Детерминирован; elapsed_s/generated_utc вне отчёта."""
    t0 = time.time()
    if placebo_n < 100:
        raise ValueError(f"placebo_n {placebo_n} < 100 нарушает гейт")
    sh = _shared()
    configs = grid_configs()
    assert len(configs) == 9
    by_cfg = {cfg_str(c): c for c in configs}
    cand_cfg = by_cfg[cfg_str(CANDIDATE)]

    # ---- гейт M2 (канон, base=train) + нуль-раздача ------------------------
    p_hat, thr_cand, _w = full_gate(sh)
    thrs = {cfg_str(c): float(np.nanquantile(p_hat[sh["tr"]], float(c["q"])))
            for c in configs}
    # общая раздача перемешанных p_hat (общий seed; одинакова для всех конфигов)
    rng = np.random.default_rng(PLACEBO_SEED)
    perms = np.asarray([rng.permutation(p_hat) for _ in range(int(placebo_n))])

    # ---- 9 континуальных книг (факты): книга + месячные ----------------------
    facts = {}
    mo_mats = {}
    for c in configs:
        key = cfg_str(c)
        allow = sh["M_BOTH"] & (p_hat >= thrs[key])
        res = _run_judge(sh, c, allow, tag=f"fact {key}")
        b = book_metrics(res, int(c["k"]))
        mo = monthly_series_pct(res.eq, sh["hidx_dt"])
        facts[key] = dict(book=b, mo_index=[str(x) for x in mo.index],
                          mo_values=[round(float(x), 6) for x in mo.to_numpy()],
                          mean_mo=round(float(mo.mean()), 6),
                          n_trades=int(len(res.trade_geo)),
                          n_missed=int(res.n_missed_fill),
                          n_attempts=int(res.n_attempts))
        mo_mats[key] = mo

    # ---- кандидат: сегменты/by_year/CI/скрины --------------------------------
    cand = facts[cfg_str(cand_cfg)]
    cand_book = dict(cand["book"])
    mo_c = pd.Series(cand["mo_values"], index=pd.to_datetime(cand["mo_index"]))
    ci = ci_bootstrap(mo_c, B=B_BOOT, seed=CI_SEED, q=0.05)
    ci_probe_parity = ci_bootstrap(mo_c, B=1000, seed=20261225, q=0.025)
    by_year = _by_year_dict(mo_c)
    n_pos = sum(1 for y in by_year if by_year[y]["mean"] is not None
                and by_year[y]["mean"] > 0)
    months_lt_3 = round(float((mo_c < -3).mean()), 4)
    D0 = pd.Timestamp(sh["hidx_dt"].min())
    allow_c = sh["M_BOTH"] & (p_hat >= thrs[cfg_str(cand_cfg)])
    res_cand = _run_judge(sh, cand_cfg, allow_c, tag="candidate")
    train_seg = s0._month_metrics_in(np.asarray(res_cand.eq, dtype=float),
                                     sh["hidx_list"], D0, s0.TRAIN_END)
    val_seg = s0._month_metrics_in(np.asarray(res_cand.eq, dtype=float),
                                   sh["hidx_list"],
                                   pd.Timestamp(s0.FIRST_VAL_DAY), s0.VAL_END)
    d8_full, d8_full_n = d_at_k(sh["G"], sh["ret24m"], k=8)
    d8_mask, d8_mask_n = d_at_k(sh["G"], sh["ret24m"], k=8, mask=sh["M_BOTH"])
    ic_raw = s0.rank_ic(sh["G"], sh["ret24m"])

    # ---- placebo/FDR через Pool[8] (общая раздача p_hat) ----------------------
    tasks = [dict(i=int(i), cfg=dict(configs[j]), thr=thrs[cfg_str(configs[j])])
             for j in range(len(configs)) for i in range(int(placebo_n))]
    if use_pool:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=int(n_workers), initializer=_init_worker,
                      initargs=(perms,)) as pool:
            res_means = list(pool.map(_book_perm_task, tasks, chunksize=4))
    else:
        global _W_PERMS
        _W_PERMS = perms
        res_means = [_book_perm_task(t) for t in tasks]
    per_cfg = {cfg_str(c): [] for c in configs}
    for t, val in zip(tasks, res_means):
        per_cfg[cfg_str(t["cfg"])].append(val)
    means = {k: np.asarray(v, dtype=float) for k, v in per_cfg.items()}

    # ---- PBO: матрица 9xT --------------------------------------------
    idx0 = list(mo_mats.values())[0].index
    M = np.full((len(configs), len(idx0)), np.nan, dtype=np.float64)
    for j, c in enumerate(configs):
        key = cfg_str(c)
        if not mo_mats[key].index.equals(idx0):
            # выравнивание по объединённому индексу (заполнение 0.0)
            uni = idx0.union(mo_mats[key].index)
            M = np.full((len(configs), len(uni)), 0.0, dtype=np.float64)
            for j2, c2 in enumerate(configs):
                M[j2, :] = mo_mats[cfg_str(c2)].reindex(uni).fillna(0.0).to_numpy()
            idx0 = uni
            break
        M[j, :] = mo_mats[key].to_numpy(dtype=float)
    pbo = _pbo_cscv(M, s_groups=N_PBO_S, valid_worst=PBO_VALID_WORST,
                    cfg_packs=np.asarray([cfg_pack(c) for c in configs],
                                         dtype=np.float64))

    # ---- вложенный отбор k (4 train-фолда) --------------------------------
    folds = build_train_folds(sh, 4)
    nested = [nested_fold_select(sh, f) for f in folds]
    k_fs = [n["k_f"] for n in nested]            # None для пропущенных (no prior)
    usable_k = [k for k in k_fs if k is not None]
    cnt = Counter(usable_k)
    maxc = max(cnt.values()) if cnt else 0
    mode_cands = sorted(k for k in usable_k if cnt[k] == maxc)
    k_mode = mode_cands[0] if mode_cands else None
    mode_unique = bool(len(mode_cands) == 1)
    stability = (k_mode == 3)                    # пре-рег: мода == 3
    if not usable_k:
        nested_verdict = "нет usable фолдов (нет prior-данных)"
    elif stability and mode_unique:
        nested_verdict = "k=3 стабилен"
    else:
        nested_verdict = "k=3 НЕ стабилен (документированный риск)"

    # ---- стресс 10 бп RT ----------------------------------------------------
    res_s = _run_judge(sh, cand_cfg, allow_c, cost_bp=STRESS_COST_BP,
                       tag="stress10")
    bs = book_metrics(res_s, int(cand_cfg["k"]))
    missed = (res_s.n_missed_fill / res_s.n_attempts) if res_s.n_attempts else 1.0
    stress10 = {
        "mean": bs["mean_pct"], "p5": bs["p5_pct"], "worst": bs["worst_pct"],
        "dd": bs["maxdd_pct"], "cost_drag": bs["cost_drag_pct"],
        "n": bs["n"], "tpm": bs["trades_per_month"],
        "missed": round(float(missed), 5),
        "missed_le_1pct": bool(missed <= MISSED_MAX),
        "n_ge_100": bool((bs["n"] or 0) >= N_TRADES_MIN),
        "cost_bp_per_side": STRESS_COST_BP, "cost_bp_rt": STRESS_COST_BP * 2,
    }

    # ---- вердикты -----------------------------------------------------------
    m = cand_book
    margin = dict(
        worst_ge_m2p5=bool(m["worst_pct"] is not None and m["worst_pct"] >= MARGIN_WORST),
        worst_ge_m3=bool(m["worst_pct"] is not None and m["worst_pct"] >= -3.0),
        cost_le_0_27=bool(m["cost_drag_pct"] is not None and m["cost_drag_pct"] <= COST_DRAG_MAX),
        val_mean_ge_3=bool(val_seg["mean_pct"] is not None and val_seg["mean_pct"] >= MARGIN_VAL_MEAN),
        val_mean_gt_0=bool(val_seg["mean_pct"] is not None and val_seg["mean_pct"] > 0.0),
        by_year_5of7=bool(n_pos >= BY_YEAR_MIN),
        n_ge_100=bool((m["n"] or 0) >= N_TRADES_MIN),
        maxdd_ge_m10=bool((m["maxdd_pct"] or 0.0) >= -10.0),
        p5_ge_m3=bool(m["p5_pct"] is not None and m["p5_pct"] >= -3.0),
    )
    inner_margin_pass = bool(margin["worst_ge_m2p5"] and margin["cost_le_0_27"]
                             and margin["val_mean_ge_3"] and margin["by_year_5of7"])
    # формальный гейт T-20261217-54 на OOF-книге кандидата (полная траектория)
    formal_gate = bool(m["mean_pct"] is not None and m["mean_pct"] >= 3.0
                       and margin["p5_ge_m3"] and margin["worst_ge_m3"]
                       and margin["maxdd_ge_m10"] and m["cost_drag_pct"] <= COST_DRAG_GATE
                       and (m["n"] or 0) >= N_TRADES_MIN)
    verdict = ("кандидат не готов по внутреннему маргину: "
               f"val-mean {val_seg['mean_pct']} < {MARGIN_VAL_MEAN} (ADR-0044: "
               "test НЕ читается; кандидат — OOF-PASS с val-риском)"
               if not margin["val_mean_ge_3"] else
               "кандидат готов по внутреннему маргину (требуется A1-цикл и 6 проверок)")

    # ---- сверка с эталоном ---------------------------------------------------
    verify = _verify_anchors(cand_book, train_seg, val_seg, ci_probe_parity,
                             months_lt_3, by_year)

    report = {
        "generated_by": "scripts/diag/surge_a1_accept_20261227.py",
        "plan": "PLAN-20261227x", "wave": "A1", "trial": "T-20261227-102",
        "candidate": dict(CANDIDATE),
        "dataset": "df-h1-20261220 (canon probe panel), gbdt70 frozen",
        "n_test_read": 0, "val_end": str(s0.VAL_END.date()),
        "input_sha256": {
            "score_npz": _file_sha(_NPZ),
            "script": _file_sha(Path(__file__).resolve()),
        },
        "audit": {
            "n_test_in_aggregates_all_runs": 0,
            "thresholds_train_only": {
                "vol_q90_step": "q90v = nanquantile(v, 0.90) на hidx<=TRAIN_END",
                "gate_q": f"q={CANDIDATE['q']} — train-квантиль p_hat (ver: "
                          f"{thrs[cfg_str(cand_cfg)]:.6f})",
                "scales": "медиана/mean/std фич — только train-база "
                          "(канон base=train; фолды — base=слоты<eval)",
            },
            "policy_not_reselected": True,
            "policy_fixed_from_pre_reg": "T-20261227-102 (k=3, q=0.85, dec=0.65, "
                                         "floor=-0.02, mask=both, k_sl=2.0)",
        },
        "canon": {
            "book": cand_book,
            "ci": ci,
            "ci_probe_parity": ci_probe_parity,
            "segments": {
                "train": dict(train_seg),
                "val": dict(val_seg),
                "val_mean_ge_3_ref": bool(val_seg["mean_pct"] is not None
                                          and val_seg["mean_pct"] >= MARGIN_VAL_MEAN),
            },
            "by_year": by_year,
            "by_year_n_positive": int(n_pos),
            "by_year_pass_5of7": bool(n_pos >= BY_YEAR_MIN),
            "months_lt_3pct": months_lt_3,
            "screens": {
                "d8_full_bp": d8_full, "d8_full_n_slots": int(d8_full_n),
                "d8_masked_bp": d8_mask, "d8_masked_n_slots": int(d8_mask_n),
                "ic_raw": round(float(ic_raw), 4),
                "note": "справочно, НЕ ворота (ADR-0054)",
            },
        },
        "placebo": {
            "n": int(placebo_n),
            "n_perm": int(len(perms)),
            "mean_fact": round(float(cand["book"]["mean_pct"] or float("nan")), 3)
            if cand["book"]["mean_pct"] is not None else None,
            "p_value": round(placebo_pvalue(
                float(cand["book"]["mean_pct"]),
                means[cfg_str(cand_cfg)]), 4),
            "n_above": int(np.count_nonzero(means[cfg_str(cand_cfg)]
                                            >= float(cand["book"]["mean_pct"]))),
            "mean_max_placebo": round(float(np.max(means[cfg_str(cand_cfg)])), 3),
            "perm_scheme": "np.permutation(p_hat) per perm; policy candidate; "
                           "mean = judge monthly_mean_pct (как verify_gate_k3)",
            "p_le_005": bool(placebo_pvalue(
                float(cand["book"]["mean_pct"]),
                means[cfg_str(cand_cfg)]) <= 0.05),
            "seed": PLACEBO_SEED,
        },
        "fdr": {
            "grid_spec_9": {"k": list(K_GRID), "q": list(Q_GRID),
                            "dec": 0.65, "floor": -0.020, "mask": "both",
                            "k_sl": 2.0, "n": 9},
            "n_p_values": int(len(configs)),
            "common_permutations": int(placebo_n),
            "p_values": {cfg_str(c): round(placebo_pvalue(
                float(facts[cfg_str(c)]["book"]["mean_pct"]),
                means[cfg_str(c)]), 4) for c in configs},
            "fact_means": {cfg_str(c): (round(float(
                facts[cfg_str(c)]["book"]["mean_pct"]), 3)
                if facts[cfg_str(c)]["book"]["mean_pct"] is not None else None)
                for c in configs},
            "significant": None,  # ниже после BH
            "q_bh_min": None,
            "pass_le_010": False,
        },
        "pbo": pbo,
        "nested_k": {
            "n_folds": 4, "q": CANDIDATE["q"], "rule": nested[0]["rule"],
            "per_fold": [{k: v for k, v in n.items() if k != "rule"}
                         for n in nested],
            "k_f_list": k_fs, "n_usable": int(len(usable_k)),
            "k_mode": k_mode, "mode_unique": bool(mode_unique),
            "stability": bool(stability),
            "verdict": nested_verdict,
        },
        "stress10": stress10,
        "formal_gate_T20261217_54": formal_gate,
        "margin": margin,
        "inner_margin_pass": inner_margin_pass,
        "verdict": verdict,
        "verify_vs_anchor": verify,
    }
    # FDR BH после сборки фактов
    fdr_p = [report["fdr"]["p_values"][cfg_str(c)] for c in configs]
    sig_arr, n_sig, q_bh_min = fdr_bh_qs(fdr_p, FDR_ALPHA)
    report["fdr"]["significant"] = int(n_sig)
    report["fdr"]["q_bh_min"] = round(float(q_bh_min), 4)
    report["fdr"]["significant_configs"] = [
        cfg_str(c) for c, sg in zip(configs, sig_arr) if sg]
    report["fdr"]["pass_le_010"] = bool(n_sig > 0 and q_bh_min <= FDR_ALPHA)
    report["elapsed_s"] = round(time.time() - t0, 1)
    return report


def _verify_anchors(cand_book, train_seg, val_seg, ci_probe_parity,
                    months_lt_3, by_year) -> dict:
    """Сверка кандидата с эталоном ADR-0059/probe (без подгонки)."""
    checks = {}
    for kk, ev in ANCHOR["book"].items():
        mv = cand_book.get(kk)
        if kk == "n":
            ok = (mv == ev)
        elif kk == "trades_per_month":
            ok = (mv is not None and abs(float(mv) - float(ev)) <= 0.1)  # 1-знак
        else:
            ok = (mv is not None and abs(float(mv) - float(ev)) <= TOL_PCT)
        checks[f"book.{kk}"] = {"expected": ev, "measured": mv,
                                "pass": bool(ok)}
    for kk in ("mean_pct", "worst_pct"):
        ev = ANCHOR["train"][kk]
        mv = train_seg.get(kk)
        checks[f"train.{kk}"] = {"expected": ev, "measured": mv,
                                 "pass": bool(mv is not None
                                              and abs(mv - ev) <= TOL_PCT)}
    checks["train.months"] = {"expected": ANCHOR["train"]["months"],
                              "measured": train_seg.get("months"),
                              "pass": bool(train_seg.get("months") == ANCHOR["train"]["months"])}
    for kk in ("mean_pct", "worst_pct"):
        ev = ANCHOR["val"][kk]
        mv = val_seg.get(kk)
        checks[f"val.{kk}"] = {"expected": ev, "measured": mv,
                               "pass": bool(mv is not None
                                            and abs(mv - ev) <= TOL_PCT)}
    checks["val.months"] = {"expected": ANCHOR["val"]["months"],
                            "measured": val_seg.get("months"),
                            "pass": bool(val_seg.get("months") == ANCHOR["val"]["months"])}
    checks["ci_lb_probe"] = {"expected": ANCHOR["ci_lb_probe"],
                             "measured": ci_probe_parity["lb"],
                             "pass": bool(ci_probe_parity["lb"] is not None
                                          and abs(ci_probe_parity["lb"] - ANCHOR["ci_lb_probe"])
                                          <= TOL_BY)}
    checks["months_lt_3pct"] = {"expected": ANCHOR["months_lt_3pct"],
                                "measured": months_lt_3,
                                "pass": bool(abs(months_lt_3 - ANCHOR["months_lt_3pct"]) <= 1e-9)}
    by_ok = True
    for y, ev in ANCHOR["by_year"].items():
        mv = by_year[y]["mean"]
        ok = bool(mv is not None and abs(round(float(mv), 2) - float(ev)) <= TOL_BY)
        checks[f"by_year.{y}"] = {"expected": ev, "measured": mv, "pass": ok}
        by_ok = by_ok and ok
    checks["anchors_all_pass"] = bool(all(v["pass"] for v in checks.values()))
    return checks


def _file_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _payload_sha(report) -> str:
    _ph = {k: v for k, v in report.items()
           if k not in ("generated_utc", "elapsed_s", "payload_sha256")}
    return hashlib.sha256(
        json.dumps(_ph, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()


def _md(report, payload) -> str:
    z = report
    L = [
        "# surge-a1-20261227 — приёмка кандидата k=3/q0.85 (T-20261227-102, "
        "БЕЗ test)", "",
        f"- payload_sha256: `{payload}` · elapsed_s: {z['elapsed_s']} · "
        f"n_test_read: {z['n_test_read']} · input_sha: {z['input_sha256']}",
        "", "## Вердикт", f"- `{z['verdict']}`",
        f"- формальный гейт T-20261217-54 (OOF-книга): **{'PASS' if z['formal_gate_T20261217_54'] else '—'}**",
        f"- внутренний маргин: `{json.dumps(z['margin'], ensure_ascii=False)}` → "
        f"**{'готов' if z['inner_margin_pass'] else 'не готов'}** "
        f"(val-mean {z['canon']['segments']['val']['mean_pct']} < 3.0 ⇒ test не читается, ADR-0044)", "",
        "## Кандидат (канон, континуальная OOF-траектория)",
        f"- книга: `{json.dumps(z['canon']['book'], ensure_ascii=False)}`",
        f"- сегменты: train `{json.dumps(z['canon']['segments']['train'], ensure_ascii=False)}` · "
        f"val `{json.dumps(z['canon']['segments']['val'], ensure_ascii=False)}`",
        f"- by-year (7 лет): `{json.dumps({k: v['mean'] for k, v in z['canon']['by_year'].items()}, ensure_ascii=False)}` "
        f"(+)={z['canon']['by_year_n_positive']}/7",
        f"- месяц<−3%: {z['canon']['months_lt_3pct']} · экран D@8(full)={z['canon']['screens']['d8_full_bp']} бп · "
        f"D@8(mask)={z['canon']['screens']['d8_masked_bp']} бп · IC_raw={z['canon']['screens']['ic_raw']}",
        f"- CI LB (B={z['canon']['ci']['B']}, seed {z['canon']['ci']['seed']}): "
        f"`{json.dumps(z['canon']['ci'], ensure_ascii=False)}` · "
        f"probe-пара (B=1000/seed20261225/2.5%): {z['canon']['ci_probe_parity']['lb']}",
        f"- сверка с эталоном: `{json.dumps(z['verify_vs_anchor'], ensure_ascii=False)}`", "",
        "## Placebo", f"- `{json.dumps(z['placebo'], ensure_ascii=False)}`", "",
        "## FDR (BH, 9 конфигов, общие перестановки)",
        f"- p_values: `{json.dumps(z['fdr']['p_values'], ensure_ascii=False)}`",
        f"- significant: {z['fdr']['significant']} · q_bh_min: {z['fdr']['q_bh_min']} · "
        f"significant_configs: {z['fdr']['significant_configs']} · "
        f"pass(≤0.10): {z['fdr']['pass_le_010']}", "",
        "## PBO/CPCV (CSCV)", f"- `{json.dumps(z['pbo'], ensure_ascii=False)}`", "",
        "## Вложенный отбор k (4 train-фолда)",
        f"- k_f: {z['nested_k']['k_f_list']} · мода: {z['nested_k']['k_mode']} · "
        f"стабильность: {z['nested_k']['verdict']}",
        f"- per_fold: `{json.dumps(z['nested_k']['per_fold'], ensure_ascii=False)}`", "",
        "## stress10 (10 бп RT)", f"- `{json.dumps(z['stress10'], ensure_ascii=False)}`", "",
        "## Аудит", f"- `{json.dumps(z['audit'], ensure_ascii=False)}`", "",
    ]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/surge-a1-20261227"))
    ap.add_argument("--placebo-n", type=int, default=PLACEBO_N)
    ap.add_argument("--n-workers", type=int, default=8)
    a = ap.parse_args(argv)
    if a.placebo_n < 100:
        raise SystemExit("--placebo-n < 100 нарушает гейт 'placebo >= 100'")
    if a.n_workers < 1 or a.n_workers > 8:
        raise SystemExit("--n-workers вне [1,8]")
    report = run_experiment(n_workers=a.n_workers, use_pool=True,
                            placebo_n=a.placebo_n)
    report["generated_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    # elapsed_s уже установлен в run_experiment как float (вне payload/SHA)
    payload = _payload_sha(report)
    report["payload_sha256"] = payload
    _ph = {k: v for k, v in report.items()
           if k not in ("generated_utc", "elapsed_s", "payload_sha256")}
    out = Path(a.out)
    out.with_suffix(".json").write_text(
        json.dumps(_py(report), indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    out.with_suffix(".payload.json").write_text(
        json.dumps(_py(_ph), sort_keys=True, indent=2, ensure_ascii=False,
                   default=str), encoding="utf-8")
    out.with_suffix(".md").write_text(_md(_py(report), payload), encoding="utf-8")
    print(json.dumps({
        "payload_sha256": payload,
        "candidate_book": _py(report["canon"]["book"]),
        "placebo": _py(report["placebo"]),
        "fdr": {k: report["fdr"][k] for k in ("n_p_values", "significant",
                                              "q_bh_min", "pass_le_010")},
        "pbo": _py(report["pbo"]),
        "stress10": _py(report["stress10"]),
        "segments": _py(report["canon"]["segments"]),
        "by_year": _py({k: v["mean"] for k, v in report["canon"]["by_year"].items()}),
        "nested_k": _py({"k_f": report["nested_k"]["k_f_list"],
                         "mode": report["nested_k"]["k_mode"],
                         "stability": report["nested_k"]["verdict"]}),
        "screens": _py(report["canon"]["screens"]),
        "ci_lb": report["canon"]["ci"]["lb"],
        "ci_probe_parity_lb": report["canon"]["ci_probe_parity"]["lb"],
        "verify_all_pass": report["verify_vs_anchor"]["anchors_all_pass"],
        "audit": _py(report["audit"]),
        "verdict": report["verdict"],
    }, ensure_ascii=False, default=str))
    print("wrote", out.with_suffix(".json"), out.with_suffix(".payload.json"),
          out.with_suffix(".md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
