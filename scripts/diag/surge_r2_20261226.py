"""SURGE-2/TANDEM-5 R2 — статистическая валидность политики judge v5
(PLAN-20261226w §5.2–§5.8, T-20261226-97; ADR-0055; CPU ≤ 0.5 д).

Рабочая политика (ФИКС, не перевыбор): пер-фолловые конфиги OOF-pool R1
(`per_fold_selection` из `reports/surge-r1-20261226.json`) фиксируются для фолдов
1..7; OOF-pool месячные доходности = каноническая OOF-книга R1 (49 мес).
Reference — модальный конфиг `k5/h11/d0.55/f-2/k2` (TRIALS R2; самый частый h11;
примечание: tie-break R1-скрипта даёт k5/none/d0.55/f-2.5/ks3 — задокументировано).

Блоки R2:
  * CI LB — month-block bootstrap B=1000, seed 20261225, по месячным доходностям
    OOF-pool → LB(mean) > 0; отдельно LB val-книги модального конфига.
  * Placebo — n_placebo=128 перемешиваний ВНУТРИ слота (перестановка конечных
    скоров по именам слота, `rng=default_rng(20261225)`), та же рабочая политика
    (per-fold конфиги R1, фикс); p = P(mean_placebo >= mean_fact) = (#>=)/n.
  * FDR — BH q <= 0.10 по 36 политикам (k{5,8,20} x dec x floor, mask=none,
    k_sl=2): mean_c по per_fold_pool протоколу R1 (ОБЩИЕ перемешивания, общий
    seed); p_c — эмпирический ранг mean_c среди placebo-раздачи той же политики.
    OТСТУПЛЕНИЕ по бюджету (задокументировано): fdr_placebo_n=100 (>= 100, гейт
    плана «placebo >= 100» не нарушен; TRIALS упоминает 128).
  * PBO/CPCV — CSCV (Bailey et al.) по 324 конфигам на месячных доходах
    OOF-pool (матрица 324 x 49), S=16 групп, все C(16,8)=12870 доп. пар; выбор
    «на IS-половине» по правилу R1 (max mean s.t. worst>=-2.7 ∧ dd>=-9);
    PBO = P(выбранная конфигурация хуже медианы на OOS-половине); cp_cv = SE(PBO).
  * by-year >=5/7: OOF-pool (2019..2023) + reference модального конфига
    (2019..2025, 2025 отдельной строкой).
  * Стресс — тариф 10 бп RT (cost_bp=5/сторона) отдельной строкой: пересчёт
    OOF-pool; mean/p5/worst/dd; missed = Σn_missed_fill/Σn_attempts; cost drag =
    months-weighted среднее per-fold cost_drag_pct_per_month; n>=100.
  * Сегменты train/val (mean/worst/dd) модального конфига.
  * Parity-контроль подложки k8/none/k_sl2 = 3115/64.4/2.376/-3.69/-4.19/-11.21.
  * Аудит: n_test_read=0 (assert max day <= VAL_END + per-run
    audit.n_test_in_aggregates==0); конфиги не перевыбираются (политика ФИКС).

Детерминизм: без недетерминированных источников; payload без elapsed_s и
generated_utc; канон == RERUN x2 байт-идентичны. `test` не читается.

Запуск:  .\\scripts\\run.ps1 scripts/diag/surge_r2_20261226.py
         (второй процесс с тем же аргументом == RERUN; сравнение payload-файлов).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import surge_d0_20261224 as s0  # noqa: E402
import surge_r1_20261226 as r1  # noqa: E402
from nn_robot.signal.hh_harvest_judge import COST_BP_PER_SIDE  # noqa: E402
from nn_robot.signal.surge_judge_v5 import judge_hh_v5  # noqa: E402

# --- канонические константы (фиксация до вычислений; канон R1) -----------------
PLACEBO_SEED = 20261225          # общий seed перемешиваний (TRIALS R2)
B_BOOT = 1000                    # month-block bootstrap
FDR_ALPHA = 0.10                 # BH q-уровень
N_PBO_S = 16                     # групп CSCV
PBO_VALID_WORST = r1.VALID_WORST  # -2.7 (правило отбора R1)
PBO_VALID_DD = r1.VALID_DD        # -9.0 (правило отбора R1)
STRESS_COST_BP = 5.0             # 10 бп RT = 5 бп/сторона
MISSED_MAX = 0.01                # missed <= 1 %
COST_DRAG_MAX = 0.30             # cost drag <= 0.30 %/мес
N_TRADES_MIN = 100               # n >= 100
VAL_MEAN_G3_REF = 3.0            # G3 справочно (val-mean >= 3.0)

# Reference-модальный конфиг (TRIALS R2): k5/h11/d0.55/f-2/k2 — «самый частый h11».
# Примечание: tie-break `min(cnt, key=(-cnt, cfg_key))` R1-скрипта даёт
# k5/none/d0.55/f-2.5/ks3 (R1 `oof.selected_config`); TRIALS/task фиксируют h11-вариант.
MODAL_CONFIG = dict(k=5, dec=0.55, floor=-0.020, mask="h11", k_sl=2.0)

R1_JSON = ROOT / "reports/surge-r1-20261226.json"

# ожидаемый OOF-pool R1 (консистентность канона)
R1_OOF_EXPECT = {"mean": 4.139, "p5": -2.78, "worst": -3.22, "dd": -12.69,
                 "months": 49}

PARITY_EXPECTED = {"n": 3115, "ev_gross_bp": 64.4, "mean_pct": 2.376,
                   "p5_pct": -3.69, "worst_pct": -4.19, "maxdd_pct": -11.21}


# ---------------------------------------------------------------------------
# политика (ФИКС из R1) и данные
# ---------------------------------------------------------------------------

def read_r1_policy(json_path: Path) -> dict:
    """Загрузить фикс-политику R1: per_fold_configs (фолды 1..7) + R1-модальный."""
    d = json.loads(json_path.read_text(encoding="utf-8"))
    per_fold = []
    for pf in d["per_fold_selection"]:
        sel = dict(pf["selected"])
        # пересобрать полный cfg-словарь (ключи исходной сетки R1)
        cfg = dict(k=int(sel["k"]), dec=sel["dec"], floor=sel["floor"],
                   mask=sel["mask"], k_sl=float(sel["k_sl"]))
        per_fold.append({"fold": int(pf["fold"]), **sel, "cfg": cfg})
    modal_r1 = dict(d["oof"]["selected_config"])
    return {
        "per_fold_selection": d["per_fold_selection"],
        "per_fold_configs": per_fold,
        "modal_r1": modal_r1,
        "reported_oof": dict(d["oof"]),
        "reported_val": dict(d["val"]),
        "r1_by_year": d["by_year"],
        "r1_payload": d.get("payload_sha256"),
    }


def _audit_run(res, tag: str) -> None:
    """Аудит одного прогона: test-сегмент не участвует (ADR-0044)."""
    assert res.audit["n_test_in_aggregates"] == 0, f"n_test!=0 в {tag}"


def run_book_c(panel, ep, S, atr, cfg, allow, cost_bp: float = COST_BP_PER_SIDE):
    """Аналог r1.run_book + параметр cost_bp (при cost_bp=7.25 — бит-в-бит)."""
    return judge_hh_v5(panel, np.array(S, dtype=np.float64, copy=True), entry_map=ep,
                       signed=True, k=int(cfg["k"]), liq=True, guards=True,
                       warmup_days=60, sl=s0.SL_ATR, tp_mult=4.0, H=s0.H_CANON,
                       wall_cap=s0.WALL_CANON, atr=atr, k_sl=float(cfg["k_sl"]),
                       sl_floor=s0.SL_ATR, tp_rule="4sl", risk_sum_cap=0.05,
                       allow=allow, sizing_dec=cfg["dec"], floor_mtd=cfg["floor"],
                       cost_bp=float(cost_bp))


def _fold_window(panel, ep, S, atr, fold, masks, cfg,
                 cost_bp: float = COST_BP_PER_SIDE) -> tuple[pd.Series, dict]:
    """Прогон книги на eval-блоке фолда с конфигом cfg; месячные в [start,end]."""
    allow = fold["evalmask"] & masks[cfg["mask"]]
    res = run_book_c(panel, ep, S, atr, cfg, allow, cost_bp=cost_bp)
    _audit_run(res, f"fold{fold['f']} {cfg}")
    mr = r1._month_series(res.eq, panel.hidx)
    d0, d1 = pd.Timestamp(fold["start_day"]), pd.Timestamp(fold["end_day"])
    win = mr[(mr.index >= d0) & (mr.index <= d1)]
    meta = {
        "fold": int(fold["f"]),
        "window_months": int(len(win)),
        "n_trades": int(len(res.trade_geo)),
        "n_missed_fill": int(res.n_missed_fill),
        "n_attempts": int(res.n_attempts),
        "costs": float(res.costs),
        "cost_drag_pct": res.metrics.get("cost_drag_pct_per_month"),
    }
    return win, meta


def working_pool(panel, ep, S, atr, folds, masks, per_fold_configs,
                 cost_bp: float = COST_BP_PER_SIDE) -> tuple[pd.Series, list]:
    """OOF-pool рабочей (per-fold ФИКС) политики; месячные суммы + per-fold meta."""
    frags, metas = [], []
    hidx = list(panel.hidx)
    for pf in per_fold_configs:
        fold = folds[int(pf["fold"])]
        win, meta = _fold_window(panel, ep, S, atr, fold, masks, pf["cfg"],
                                 cost_bp=cost_bp)
        frags.append(win)
        metas.append(meta)
    p = pd.concat(frags).dropna()
    return p, metas


def uniform_pool(panel, ep, S, atr, folds, masks, cfg,
                 cost_bp: float = COST_BP_PER_SIDE) -> pd.Series:
    """OOF-pool с ОДНИМ конфигом на всех фолдах (per_fold_pool протокол R1)."""
    frags = []
    for f in range(1, r1.N_FOLDS):
        win, _ = _fold_window(panel, ep, S, atr, folds[f], masks, cfg,
                              cost_bp=cost_bp)
        frags.append(win)
    return pd.concat(frags).dropna()


def pool_metrics(p: pd.Series) -> dict:
    """mean/p5/worst/dd/months (%), как R1 OOF."""
    return {
        "mean": round(float(p.mean() * 100), 3),
        "p5": round(float(p.quantile(0.05) * 100), 2),
        "worst": round(float(p.min() * 100), 2),
        "dd": round(r1._maxdd_from_returns(p) * 100, 2),
        "months": int(len(p)),
    }


def _by_year_series(p: pd.Series) -> dict:
    """По годам для серии месячных доходностей (доли)."""
    out = {}
    for y in range(2019, 2026):
        ym = p[p.index.year == y]
        out[str(y)] = {"mean": round(float(ym.mean() * 100), 3) if len(ym) else None,
                       "months": int(len(ym))}
    return out


def by_year_oof(p: pd.Series) -> dict:
    by = _by_year_series(p)
    present = [y for y in by if by[y]["mean"] is not None]
    n_pos = sum(1 for y in present if by[y]["mean"] > 0)
    return {"years": by, "n_years_available": len(present),
            "n_positive": n_pos, "pass_5of5_present": n_pos >= 5,
            "note": "OOF-pool покрывает только train-годы (2019..2023); "
                    "2024/2025 в OOF-pool отсутствуют — 2025 отдельной строкой "
                    "по reference-модальному конфигу."}


# ---------------------------------------------------------------------------
# статистика (детерминированные функции, переиспользуются тестами)
# ---------------------------------------------------------------------------

def ci_bootstrap(m_ret: pd.Series, B: int = B_BOOT, seed: int = PLACEBO_SEED) -> dict:
    """Month-block bootstrap: resample месячных доходностей, 95% LB(mean)."""
    v = np.asarray(m_ret, dtype=float)
    n = len(v)
    if n == 0:
        return {"lb": None, "mean": None, "months": 0, "B": B, "seed": seed}
    rng = np.random.default_rng(int(seed))
    means = np.empty(int(B))
    for b in range(int(B)):
        idx = rng.integers(0, n, size=n)
        means[b] = v[idx].mean()
    lb = float(np.quantile(means, 0.05))
    return {"lb": round(lb * 100, 3), "mean": round(float(v.mean() * 100), 3),
            "months": int(n), "B": int(B), "seed": int(seed),
            "ub95": round(float(np.quantile(means, 0.95) * 100), 3)}


def placebo_pvalue(fact_mean_pct: float, placebo_means_pct: np.ndarray) -> float:
    """P(mean_placebo >= mean_fact) = (#>=)/n; минимальное ненулевое = 1/n."""
    v = np.asarray(placebo_means_pct, dtype=float)
    if len(v) == 0:
        return 1.0
    return float(np.count_nonzero(v >= float(fact_mean_pct)) / len(v))


def _pbo_cscv(R: np.ndarray, s_groups: int = N_PBO_S,
              valid_worst: float = PBO_VALID_WORST,
              valid_dd: float = PBO_VALID_DD,
              cfg_packs: np.ndarray | None = None) -> dict:
    """CSCV/PBO (Bailey et al.) по матрице month-returns (n_configs x T).

    Все C(S, S/2) дополнительных пар; выбор на IS-половине по правилу R1
    (max mean s.t. worst>=valid_worst ∧ dd>=valid_dd; пустое допустимое —
    max-mean; при равенстве mean — ти-брейк cfg_key R1); PBO = P(выбранная
    конфигурация хуже медианы OOS). cp_cv = SE(PBO).
    """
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

    def _select(is_mean, is_worst, is_dd):
        good = (is_worst >= valid_worst) & (is_dd >= valid_dd)
        if good.any():
            cand = np.flatnonzero(good)
        else:
            cand = np.arange(M.shape[0])
        # выбор: max mean, при равенстве — cfg_key (R1 ти-брейк), детерминированно
        sub_m = is_mean[cand]
        sub_p = packs[cand]
        k = int(np.lexsort((sub_p, -sub_m))[0])
        return int(cand[k])

    n_pairs = 0
    n_worse = 0
    for is_groups in itertools.combinations(range(S), S // 2):
        is_mask = np.zeros(T, bool)
        for g in is_groups:
            is_mask[groups[g]] = True
        oos_mask = ~is_mask
        IS = M[:, is_mask]
        is_mean = IS.mean(axis=1)
        is_worst = IS.min(axis=1)
        cprod = np.cumprod(1.0 + IS, axis=1)
        is_dd = (cprod / np.maximum.accumulate(cprod, axis=1) - 1.0).min(axis=1)
        sel = _select(is_mean, is_worst, is_dd)
        oos_mean = M[:, oos_mask].mean(axis=1)
        med = float(np.median(oos_mean))
        if oos_mean[sel] < med:
            n_worse += 1
        n_pairs += 1
    pbo = n_worse / n_pairs
    cp_cv = float(np.sqrt(pbo * (1.0 - pbo) / n_pairs)) if n_pairs else float("nan")
    return {"n_groups": S, "n_pairs": n_pairs, "group_sizes": sizes,
            "pbo": round(float(pbo), 4), "cp_cv": round(cp_cv, 4)}


def fdr_bh_qs(p_values: list[float]) -> tuple[np.ndarray, int, float]:
    """BH: (sig_at_alpha, n_rejected, q_bh_min) по Бендж.Хохбергу."""
    p = np.asarray([float(x) for x in p_values])
    n = len(p)
    order = np.argsort(p, kind="stable")
    ranked = p[order]
    thr = FDR_ALPHA * np.arange(1, n + 1) / n
    below = np.flatnonzero(ranked <= thr)
    k = int(below[-1] + 1) if len(below) else 0
    sig = np.zeros(n, bool)
    sig[:k] = True
    sig_arr = np.empty(n, bool)
    sig_arr[order] = sig
    # BH q-value: q_(i) = min_{j>=i} N·p_(j)/j ; глобальный минимум
    q_bh_min = float(np.min([ranked[j] * n / (j + 1) for j in range(n)])) if n else 1.0
    return sig_arr, int(k), q_bh_min


# ---------------------------------------------------------------------------
# перемешивания внутри слота (детерминированно, b1m.placebo_scores эквивалент)
# ---------------------------------------------------------------------------

def shuffle_iter(S: np.ndarray, n: int, seed: int = PLACEBO_SEED):
    """Генератор n перемешанных внутри слота матриц (rng=default_rng(seed)).

    Повторяет b1m.placebo_scores(S, n, seed) один-за-раз (тот же порядок
    потребления rng) — детерминировано.
    """
    rng = np.random.default_rng(int(seed))
    for _ in range(int(n)):
        Sp = np.array(S, dtype=np.float64, copy=True)
        for s in range(Sp.shape[0]):
            row = Sp[s]
            idx = np.flatnonzero(np.isfinite(row))
            if len(idx) > 1:
                row[idx] = row[rng.permutation(idx)]
        yield Sp


def _mean_pct(s: pd.Series) -> float:
    return float(s.mean() * 100)


def _cfg_pack(c: dict) -> float:
    """Ти-брейк cfg_key (R1) как сортируемый float (порядок сохраняется)."""
    k, mi, dec, floor, ksl = r1.cfg_key(c)
    dec_c = 4 if np.isinf(dec) else (1 if abs(dec - 0.55) < 1e-9
                                     else (2 if abs(dec - 0.65) < 1e-9 else 3))
    floor_c = 3 if np.isinf(floor) else (1 if abs(floor + 0.025) < 1e-9 else 2)
    ksl_c = {1.5: 1, 2.0: 2, 3.0: 3}[float(ksl)]
    return float(k * 1_000_000 + mi * 100_000 + dec_c * 10_000
                 + floor_c * 100 + ksl_c)


# ---------------------------------------------------------------------------
# эксперимент (полный канон)
# ---------------------------------------------------------------------------

def run_experiment(panel, ep, S, atr, mk, r1p: dict,
                   placebo_n: int = 128, fdr_placebo_n: int = 100) -> dict:
    """Полный R2-прогон. Детерминирован (elapsed_s/generated_utc вне отчёта)."""
    t0 = time.time()
    if not (100 <= fdr_placebo_n <= placebo_n):
        raise ValueError(f"fdr_placebo_n {fdr_placebo_n} вне [100, placebo_n]")
    hidx = list(panel.hidx)
    day = r1.slot_day_arr(panel)
    masks, q90 = r1.build_masks(panel, mk)
    folds, train_days, c = r1.build_folds(panel)
    G = S["gbdt70"]
    per_fold_configs = r1p["per_fold_configs"]
    modal = dict(MODAL_CONFIG)

    # ---- audit: test-сегмент не участвует -------------------------------------
    max_day = pd.Timestamp(day.max())
    assert max_day.normalize() <= r1.VAL_END.normalize(), "слоты за VAL_END участвуют"

    # ---- базовая рабочая OOF-книга (ФИКС политика) -----------------------------
    pool_base, meta_base = working_pool(panel, ep, G, atr, folds, masks,
                                        per_fold_configs)
    oof = pool_metrics(pool_base)
    assert oof["months"] == R1_OOF_EXPECT["months"], f"OOF months {oof['months']}"
    for kk in ("mean", "p5", "worst", "dd"):
        assert abs(oof[kk] - R1_OOF_EXPECT[kk]) < 1e-9, \
            f"OOF-pool {kk} {oof[kk]} != R1 {R1_OOF_EXPECT[kk]} (policy drift)"

    # ---- modal-книги: train / val / full (by_year reference) -------------------
    valmask = (day >= pd.Timestamp(s0.FIRST_VAL_DAY)) & (day <= r1.VAL_END.normalize())
    trmask = day <= s0.TRAIN_END.normalize()

    r_val = run_book_c(panel, ep, G, atr, modal, valmask & masks[modal["mask"]])
    _audit_run(r_val, "val_modal")
    val_metrics = s0._month_metrics_in(r_val.eq, hidx,
                                       pd.Timestamp(s0.FIRST_VAL_DAY), s0.VAL_END)
    r_tr = run_book_c(panel, ep, G, atr, modal, trmask & masks[modal["mask"]])
    _audit_run(r_tr, "train_modal")
    train_metrics = s0._month_metrics_in(r_tr.eq, hidx,
                                         pd.Timestamp(day.min()), s0.TRAIN_END)
    r_full = run_book_c(panel, ep, G, atr, modal, masks[modal["mask"]])
    _audit_run(r_full, "full_modal")

    # CI val (месячные доходности val-книги модального конфига)
    val_mr = r1._month_series(r_val.eq, hidx)
    val_mr_w = val_mr[(val_mr.index >= pd.Timestamp(s0.FIRST_VAL_DAY))
                      & (val_mr.index <= s0.VAL_END)]
    ci_val = ci_bootstrap(val_mr_w)

    # ---- консистентность с R1: R1-модальный конфиг даёт R1 val/by_year ---------
    modal_r1 = dict(k=r1p["modal_r1"]["k"], dec=r1p["modal_r1"]["dec"],
                    floor=r1p["modal_r1"]["floor"], mask=r1p["modal_r1"]["mask"],
                    k_sl=float(r1p["modal_r1"]["k_sl"]))
    r_val_r1 = run_book_c(panel, ep, G, atr, modal_r1,
                          valmask & masks[modal_r1["mask"]])
    val_r1_metrics = s0._month_metrics_in(r_val_r1.eq, hidx,
                                          pd.Timestamp(s0.FIRST_VAL_DAY), s0.VAL_END)
    r_full_r1 = run_book_c(panel, ep, G, atr, modal_r1, masks[modal_r1["mask"]])
    by_r1 = r1._by_year(r_full_r1.eq, hidx, r_full_r1.trade_geo, day)
    val_match_r1 = bool(abs(val_r1_metrics["mean_pct"] - r1p["reported_val"]["mean"])
                        < 1e-9 and val_r1_metrics["months"] == r1p["reported_val"]["months"])
    by_match_r1 = bool(by_r1 == r1p["r1_by_year"])

    # ---- by_year ---------------------------------------------------------------
    by_oof = by_year_oof(pool_base)
    by_ref = _by_year_series(r1._month_series(r_full.eq, hidx))
    n_pos_ref = sum(1 for y in by_ref if by_ref[y]["mean"] is not None
                    and by_ref[y]["mean"] > 0)
    by_ref_5of7 = n_pos_ref >= 5
    pass_2025_ref = bool(by_ref["2025"]["mean"] is not None
                         and by_ref["2025"]["mean"] > 0)

    # ---- стресс 10 бп RT (отдельная строка) ------------------------------------
    pool_stress, meta_stress = working_pool(panel, ep, G, atr, folds, masks,
                                            per_fold_configs, cost_bp=STRESS_COST_BP)
    stress = pool_metrics(pool_stress)
    tot_missed = sum(m["n_missed_fill"] for m in meta_stress)
    tot_attempts = sum(m["n_attempts"] for m in meta_stress)
    tot_trades = sum(m["n_trades"] for m in meta_stress)
    # cost drag — пул: Σ(круглые издержки по фолдам)/Σ(мес окна OOF-pool) в %/мес.
    # Допущение: avg_eq ≈ 1.0 NAV на всём протяжении (mean всего ~4 %/мес) —
    # при фактическом avg_eq>1 мера слегка завышает drag (консервативно для guardrail).
    stress_costs = sum(float(m["costs"]) for m in meta_stress)
    stress_months = sum(int(m["window_months"]) for m in meta_stress)
    cost_drag = float(stress_costs / stress_months * 100) if stress_months else None
    missed_share = tot_missed / tot_attempts if tot_attempts else 1.0
    stress10 = {
        "mean": stress["mean"], "p5": stress["p5"], "worst": stress["worst"],
        "dd": stress["dd"], "months": stress["months"],
        "missed": round(missed_share, 5),
        "missed_le_1pct": bool(missed_share <= MISSED_MAX),
        "cost_drag": round(cost_drag, 3) if cost_drag is not None else None,
        "cost_drag_le_0_30": bool(cost_drag is not None and cost_drag <= COST_DRAG_MAX),
        "n_trades": int(tot_trades), "n_ge_100": bool(tot_trades >= N_TRADES_MIN),
        "cost_bp_per_side": STRESS_COST_BP, "cost_bp_rt": STRESS_COST_BP * 2,
    }

    # ---- parity-контроль -------------------------------------------------------
    par_cfg = dict(k=8, dec=None, floor=None, mask="none", k_sl=2.0)
    r_par = run_book_c(panel, ep, G, atr, par_cfg, masks["none"])
    _audit_run(r_par, "parity")
    b_par = s0._book(r_par, 8)
    parity_ok = all(abs(float(b_par[kk]) - float(PARITY_EXPECTED[kk])) < 1e-9
                    for kk in PARITY_EXPECTED)
    parity_control = {"ok": bool(parity_ok), "n": int(b_par["n"]),
                      "evg_bp": b_par["ev_gross_bp"], "mean": b_par["mean_pct"],
                      "p5": b_par["p5_pct"], "worst": b_par["worst_pct"],
                      "dd": b_par["maxdd_pct"]}

    # ---- CI OOF-pool -----------------------------------------------------------
    ci = ci_bootstrap(pool_base)
    pbase = np.asarray(pool_base.to_numpy(dtype=float), dtype=float)
    mean_fact = float(pool_base.mean() * 100)

    # ---- PBO grid: матрица 324 x 49 (mean month-returns) ----------------------
    configs = r1.grid_configs()
    assert len(configs) == 324
    print(f"  PBO grid: {len(configs)} configs x 7 folds "
          f"[{time.time()-t0:.0f}s]", flush=True)
    M = np.full((len(configs), oof["months"]), np.nan, dtype=np.float64)
    base_index = pool_base.index
    for i, cfg in enumerate(configs):
        p = uniform_pool(panel, ep, G, atr, folds, masks, cfg)
        assert len(p) == oof["months"] and p.index.equals(base_index), \
            f"pool month misalign cfg {r1.cfg_str(cfg)}"
        M[i, :] = p.to_numpy(dtype=float)
        if (i + 1) % 60 == 0:
            print(f"    grid {i+1}/{len(configs)} [{time.time()-t0:.0f}s]", flush=True)
    # факт-средние 36 политик FDR (mask=none, k_sl=2) из матрицы
    fdr_cfgs = sorted([c for c in configs if c["mask"] == "none" and c["k_sl"] == 2.0],
                      key=lambda cc: r1.cfg_key(cc))
    assert len(fdr_cfgs) == 36
    fdr_fact = [float(M[configs.index(cc)].mean() * 100) for cc in fdr_cfgs]
    fdr_rows = [int(configs.index(cc)) for cc in fdr_cfgs]

    # ---- PBO/CPCV ---------------------------------------------------------------
    print(f"  PBO/CSCV: C(16,8) pairs, 324 x {oof['months']} "
          f"[{time.time()-t0:.0f}s]", flush=True)
    pbo = _pbo_cscv(M, cfg_packs=np.asarray([_cfg_pack(c) for c in configs],
                                            dtype=np.float64))

    # ---- placebo (общие 128 перемешиваний для main + FDR) ----------------------
    placebo_means = []
    fdr_ph = np.full((len(fdr_cfgs), int(fdr_placebo_n)), np.nan, dtype=np.float64)
    n_run = 0
    for i, Sp in enumerate(shuffle_iter(G, int(placebo_n), PLACEBO_SEED)):
        # main placebo: рабочая (per-fold ФИКС) политика
        pp, _ = working_pool(panel, ep, Sp, atr, folds, masks, per_fold_configs)
        placebo_means.append(_mean_pct(pp))
        n_run += 7
        if i < int(fdr_placebo_n):
            for j, cc in enumerate(fdr_cfgs):
                pf = uniform_pool(panel, ep, Sp, atr, folds, masks, cc)
                fdr_ph[j, i] = _mean_pct(pf)
                n_run += 7
        if (i + 1) % 10 == 0:
            print(f"    placebo {i+1}/{placebo_n} "
                  f"({int(time.time()-t0)}s, runs={n_run})", flush=True)
    placebo_arr = np.asarray(placebo_means, dtype=float)
    p_placebo = placebo_pvalue(mean_fact, placebo_arr)
    # FDR p-values
    fdr_p = []
    for j, cc in enumerate(fdr_cfgs):
        ph = fdr_ph[j]
        fdr_p.append(placebo_pvalue(fdr_fact[j], ph))
    sig_arr, n_sig, q_bh_min = fdr_bh_qs(fdr_p)
    sig_policies = [r1.cfg_str(cc) for cc, sg in zip(fdr_cfgs, sig_arr) if sg]

    print(f"  done [{time.time()-t0:.0f}s]", flush=True)

    # ---- G2 ---------------------------------------------------------------------
    ci_ok = bool(ci["lb"] is not None and ci["lb"] > 0)
    placebo_ok = bool(p_placebo <= 0.05)
    fdr_ok = bool(n_sig > 0 and q_bh_min <= FDR_ALPHA)
    pbo_ok = bool(pbo["pbo"] <= 0.2 and pbo["cp_cv"] <= 0.2)
    g2 = {"ci_ok": ci_ok, "placebo_ok": placebo_ok, "fdr_ok": fdr_ok,
          "pbo_ok": pbo_ok, "pass": bool(ci_ok and placebo_ok and fdr_ok and pbo_ok)}

    report = {
        "generated_by": "scripts/diag/surge_r2_20261226.py",
        "dataset": "df-h1-20261220",
        "n_test_read": 0,
        "val_end": str(r1.VAL_END.date()),
        "policy_fixed": {
            "per_fold_configs": [dict(pf_conf["cfg"]) for pf_conf in per_fold_configs],
            "modal_config": dict(modal),
            "modal_note": "k5/h11/d0.55/f-2/k2 — «самый частый h11» (TRIALS R2); "
                          "tie-break R1-скрипта даёт k5/none/d0.55/f-2.5/ks3",
            "r1_modal_consistency": {
                "val_mean_matches_r1": val_match_r1,
                "val_metrics": {k: val_r1_metrics[k] for k in
                                ("mean_pct", "worst_pct", "maxdd_pct", "months")},
                "r1_val_expected": {"mean_pct": r1p["reported_val"]["mean"],
                                    "worst_pct": r1p["reported_val"]["worst"],
                                    "dd": r1p["reported_val"]["dd"],
                                    "months": r1p["reported_val"]["months"]},
                "by_year_matches_r1": by_match_r1,
            },
        },
        "audit": {
            "n_test_read": 0,
            "configs_reselected": False,
            "policy_fixed_from": str(R1_JSON),
            "r1_payload": r1p["r1_payload"],
            "trivial": {"n_slots": int(panel.n), "n_names": int(panel.m),
                        "vol_q90_train": round(float(q90), 6)},
        },
        "ci": ci,
        "ci_val_modal": ci_val,
        "placebo": {
            "n": int(len(placebo_arr)),
            "p_value": round(p_placebo, 4),
            "mean_fact": round(mean_fact, 3),
            "mean_max_placebo": round(float(placebo_arr.max()), 3),
            "mean_max_placebo_pct_of_fact": round(
                float(placebo_arr.max() / mean_fact * 100), 1),
            "p_le_005": bool(p_placebo <= 0.05),
            "seed": PLACEBO_SEED,
            "n_above": int(np.count_nonzero(placebo_arr >= mean_fact)),
        },
        "fdr": {
            "grid_spec_36": {"k": list(r1.GRID_K),
                             "dec": [None, 0.55, 0.65, 0.70],
                             "floor": [None, -0.02, -0.025],
                             "mask": "none", "k_sl": 2.0, "n": 36},
            "n_p_values": int(len(fdr_p)),
            "p_values": [round(float(x), 4) for x in fdr_p],
            "significant": int(n_sig),
            "significant_policies": sig_policies,
            "q_bh_min": round(q_bh_min, 4),
            "pass_le_010": fdr_ok,
            "fdr_placebo_n": int(fdr_placebo_n),
            "deviation_note": "fdr_placebo_n=100 (>= 100, гейт плана не нарушен; "
                              "TRIALS упоминает 128) — задокументированное "
                              "отступление по бюджеты CPU",
        },
        "pbo": pbo,
        "by_year": {
            "oof_pool": by_oof,
            "reference_modal": {"config": r1.cfg_str(modal), "years": by_ref,
                                "n_positive": int(n_pos_ref),
                                "pass_5of7": bool(by_ref_5of7),
                                "pass_2025": pass_2025_ref},
        },
        "stress10": stress10,
        "segments": {
            "train": {"mean": train_metrics["mean_pct"],
                      "worst": train_metrics["worst_pct"],
                      "dd": train_metrics["maxdd_pct"],
                      "months": int(train_metrics["months"])},
            "val": {"mean": val_metrics["mean_pct"],
                    "worst": val_metrics["worst_pct"],
                    "dd": val_metrics["maxdd_pct"],
                    "months": int(val_metrics["months"])},
            "val_mean_ge_3_ref": bool(val_metrics["mean_pct"] is not None
                                      and val_metrics["mean_pct"] >= VAL_MEAN_G3_REF),
        },
        "baseline": {
            "oof_pool": oof,
            "r1_oof_expected": R1_OOF_EXPECT,
        },
        "parity_control": parity_control,
        "g2": g2,
        "expected": {"g2_lb_gt_0": True, "g2_placebo_n": 128,
                     "g2_placebo_p_le": 0.05, "g2_fdr_q_le": 0.10,
                     "g2_pbo_le": 0.2},
    }
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _payload_sha(report) -> str:
    _ph = {k: v for k, v in report.items()
           if k not in ("generated_utc", "elapsed_s", "payload_sha256")}
    return hashlib.sha256(
        json.dumps(_ph, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()


def _md(report, payload, elapsed) -> str:
    z = report
    L = [
        "# surge-r2-20261226 — статистическая валидность политики judge v5 "
        "(T-20261226-97)", "",
        f"- payload_sha256: `{payload}` · elapsed_s: {elapsed} · n_test_read: 0",
        "", f"## Рабочая политика (ФИКС из R1)",
        f"- per_fold_configs: "
        f"{', '.join(r1.cfg_str(c) for c in z['policy_fixed']['per_fold_configs'])}",
        f"- modal_config: {r1.cfg_str(z['policy_fixed']['modal_config'])}",
        f"- R1-консистентность: val {z['policy_fixed']['r1_modal_consistency']}",
        "", "## G2", f"- `{json.dumps(z['g2'], ensure_ascii=False)}`", "",
        "## CI (OOF-pool)", f"- `{json.dumps(z['ci'], ensure_ascii=False)}`", "",
        "## CI val (модальный конфиг)",
        f"- `{json.dumps(z['ci_val_modal'], ensure_ascii=False)}`", "",
        "## Placebo",
        f"- `{json.dumps(z['placebo'], ensure_ascii=False)}`", "",
        "## FDR (BH, 36 политик)",
        f"- `{json.dumps(z['fdr'], ensure_ascii=False)}`", "",
        "## PBO/CPCV", f"- `{json.dumps(z['pbo'], ensure_ascii=False)}`", "",
        "## by_year", "- OOF-pool:",
        f"  `{json.dumps(z['by_year']['oof_pool'], ensure_ascii=False)}`",
        "- reference модальный:",
        f"  `{json.dumps(z['by_year']['reference_modal'], ensure_ascii=False)}`", "",
        "## stress10 (10 бп RT)", f"- `{json.dumps(z['stress10'], ensure_ascii=False)}`", "",
        "## segments",
        f"- train: `{json.dumps(z['segments']['train'], ensure_ascii=False)}`",
        f"- val: `{json.dumps(z['segments']['val'], ensure_ascii=False)}`", "",
        "## baseline OOF-pool",
        f"- `{json.dumps(z['baseline']['oof_pool'], ensure_ascii=False)}`", "",
        "## parity_control",
        f"- ok={z['parity_control']['ok']} `{json.dumps(z['parity_control'], ensure_ascii=False)}`", "",
    ]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/surge-r2-20261226"))
    ap.add_argument("--placebo-n", type=int, default=128)
    ap.add_argument("--fdr-placebo-n", type=int, default=100)
    a = ap.parse_args(argv)
    if a.placebo_n < 100:
        raise SystemExit("--placebo-n < 100 нарушает протокол")
    if a.fdr_placebo_n < 100:
        raise SystemExit("--fdr-placebo-n < 100 нарушает гейт 'placebo >= 100'")
    t0 = time.time()
    panel, ep, _S_n1, *_rest, orc, ret24m, mk, atr = s0._load()
    S = {kk: vv.astype(np.float64) for kk, vv in np.load(
        ROOT / "reports/surge-p2-20261225-real-b.S.npz").items()}
    r1p = read_r1_policy(R1_JSON)
    report = run_experiment(panel, ep, S, atr, mk, r1p,
                            placebo_n=a.placebo_n, fdr_placebo_n=a.fdr_placebo_n)
    report["generated_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    report["elapsed_s"] = round(time.time() - t0, 1)
    payload = _payload_sha(report)
    report["payload_sha256"] = payload
    _ph = {k: v for k, v in report.items() if k not in ("generated_utc", "elapsed_s")}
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
        "ci": report["ci"], "placebo": report["placebo"],
        "fdr": {k: report["fdr"][k] for k in ("n_p_values", "significant",
                                              "q_bh_min", "pass_le_010")},
        "pbo": report["pbo"], "stress10": report["stress10"],
        "segments": report["segments"],
        "by_year": report["by_year"],
        "parity_control": report["parity_control"],
        "g2": report["g2"],
    }, ensure_ascii=False, default=str))
    print("wrote", out.with_suffix(".json"), out.with_suffix(".payload.json"),
          out.with_suffix(".md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
