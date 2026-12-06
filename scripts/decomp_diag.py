"""W0 — декомпозиция решения: T/chop/none/U по геометриям + потолки + q_travel/q_dir (PLAN-20261206b).

Read-only (test никогда не читается: ``segment == "test"`` исключается до построения пар).
Потребляет:
- ``data/processed/touch_grid/v1/RUN-20261205-touchgrid1/pool.parquet`` — пул первых касаний
  (tp_*/sl_*/adm_* по всем 8x12x6 геометриям, frozen-контроль 1.0/1.65/30);
- ``data/processed/features_v4/RN/v1/rn.parquet`` — риск-нейтральные вероятности q_rn_long/q_rn_short;
- ``reports/touch-grid-RUN-20261205-touchgrid1-econ.json`` — клетки экономики (b_net, F по H).

Считает для каждой (H, k_sl, k_tp) клетки пары (long x short на (contract_id, day)) состояния пути:
- ``T_travel`` = |move| >= k_tp*ATR в какую-то сторону (пробег),
- ``either``   = хотя бы одна сторона выиграла (чистый тренд),
- ``chop``     = пробег был, но обе стороны проиграли (пила),
- ``none``     = пробега не было,
- ``U_travel``/``U_either`` = P(up-first | state), ``both_win``, supply/мес.

Якоря (T-20261206-07) должны воспроизводиться 0 mismatch:
    travel 0.9698 / either 0.7398 / chop 0.2300 / none 0.0302 / U 0.4088 / both 0
    adm_30: 10 883 пары / 1 053 дня / 10.34 в день / 217 в мес.

Дополнительно: оракульные потолки (side 2.00x, chop-avoidance при монетке, A/B/AxBxC),
власть теста (N_eff дней, day-block SE), ранжирующий тест q_travel/q_dir (RN),
рабочий H по правилу из плана (argmax either при supply>=60/мес и F>=0.94).

Детерминизм: чистые функции без RNG, кроме day-block bootstrap и within-day-null с фиксированным
seed (20261206). Два прогона с разными run-id -> байт-идентичные отчёты (run_id вне payload).

Запуск:
    .\\scripts\\run.ps1 scripts\\decomp_diag.py --run-id DECOMP-W0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from nn_robot.backtest.first_passage import (
    H_LEVELS,
    KSL_LEVELS,
    KTP_LEVELS,
)

TRADING_DAYS = 21.0
HOLD = 5.797024297024297        # control cell hold (дней), econ-JSON
B_NET = 1.569043325007432       # control cell b_net (если в econ нет — fallback)
N_NULL = 999
N_BOOT = 2000
SEED = 20261206

# якоря T-20261206-07 (зафиксированы ДО прогона; допуск 1e-3 для долей / ±1 для supply)
ANCHOR = {
    "T_travel": 0.9698, "either": 0.7398, "chop": 0.2300, "none": 0.0302,
    "U_travel": 0.4088, "both_win": 0.0, "y_long": 0.3964, "y_short": 0.3434,
    "pooled": 0.3699, "n": 10883, "n_days": 1053, "supply_mo": 217.0,
}


# ---------------------------------------------------------------------------
# Чистые функции (без IO; RNG — только bootstrap/null с фиксированным seed)
# ---------------------------------------------------------------------------


def pair_frame(pool: pd.DataFrame) -> pd.DataFrame:
    """Пары long x short на (contract_id, day), test исключён.

    tp_*/sl_*/adm_* удваиваются суффиксами _L/_S; segment/asset — от long.
    Добавляется нормализованный ``_day`` (datetime64[ns]).
    """
    d = pool[pool["segment"] != "test"].copy()
    key = ["contract_id", "day"]
    lg = d[d["side"] > 0].set_index(key)
    sh = d[d["side"] < 0].set_index(key)
    pair = lg.join(sh, lsuffix="_L", rsuffix="_S", how="inner")
    day_idx = pd.DatetimeIndex(pair.index.get_level_values("day"))
    pair["_day"] = day_idx.as_unit("ns").to_numpy()
    return pair


def _cell_mask(pair: pd.DataFrame, *, h: int, k_sl: float, k_tp: float) -> dict[str, np.ndarray]:
    """Маски состояний для одной (H, k_sl, k_tp) клетки (чистая)."""
    adm = (pair[f"adm_{h}_L"].to_numpy() == 1) & (pair[f"adm_{h}_S"].to_numpy() == 1)
    tp_l = pair[f"tp_{k_tp:.2f}_L"].to_numpy(dtype=int)
    sl_l = pair[f"sl_{k_sl:.2f}_L"].to_numpy(dtype=int)
    tp_s = pair[f"tp_{k_tp:.2f}_S"].to_numpy(dtype=int)
    sl_s = pair[f"sl_{k_sl:.2f}_S"].to_numpy(dtype=int)
    H = int(h)
    yl = (tp_l <= H) & (sl_l > tp_l)
    ys = (tp_s <= H) & (sl_s > tp_s)
    travel = (tp_l <= H) | (tp_s <= H)
    either = yl | ys
    chop = travel & ~either
    none = ~travel
    return {
        "adm": adm, "y_long": yl, "y_short": ys, "travel": travel,
        "either": either, "chop": chop, "none": none, "both": yl & ys,
    }


def _adm_rate(arr: np.ndarray, adm: np.ndarray, n: int) -> float:
    return float(arr[adm].mean()) if n else float("nan")


def cell_stats(pair: pd.DataFrame, *, h: int, k_sl: float, k_tp: float) -> dict[str, Any]:
    """Состояния пути + supply для одной клетки (ядро; якоря -> байт-сверка)."""
    m = _cell_mask(pair, h=h, k_sl=k_sl, k_tp=k_tp)
    adm = m["adm"]
    n = int(adm.sum())
    nd = int(np.unique(pair["_day"].to_numpy(dtype="datetime64[ns]")[adm]).size)
    yl_s = _adm_rate(m["y_long"], adm, n)
    ys_s = _adm_rate(m["y_short"], adm, n)
    trav_s = _adm_rate(m["travel"], adm, n)
    eit_s = _adm_rate(m["either"], adm, n)
    chop_s = _adm_rate(m["chop"], adm, n)
    non_s = _adm_rate(m["none"], adm, n)
    both_s = _adm_rate(m["both"], adm, n)
    s_yl = float(m["y_long"][adm].sum())
    s_trav = float(m["travel"][adm].sum())
    s_eit = float(m["either"][adm].sum())
    return {
        "h": int(h), "k_sl": float(k_sl), "k_tp": float(k_tp),
        "n": n, "n_days": nd,
        "supply_mo": float(n / max(nd, 1) * TRADING_DAYS),
        "T_travel": trav_s, "either": eit_s, "chop": chop_s, "none": non_s,
        "both_win": both_s,
        "y_long": yl_s, "y_short": ys_s,
        "pooled": float((s_yl + float(m["y_short"][adm].sum())) / (2.0 * max(n, 1))),
        "U_travel": float(s_yl / max(s_trav, 1)),
        "U_either": float(s_yl / max(s_eit, 1)),
    }


def full_grid(pair: pd.DataFrame) -> list[dict[str, Any]]:
    """Все 6 H x 8 x 12 клеточных статистик (T-20261206-07)."""
    return [
        cell_stats(pair, h=h, k_sl=ksl, k_tp=ktp)
        for h in H_LEVELS for ksl in KSL_LEVELS for ktp in KTP_LEVELS
    ]


def h_control_table(pair: pd.DataFrame, econ_cells: Sequence[Mapping[str, Any]],
                    *, k_sl: float = 1.0, k_tp: float = 1.65) -> list[dict[str, Any]]:
    """Контрольная пара k_sl/k_tp по всем H: состояния + F (econ)."""
    eco = {}
    for c in econ_cells:
        if float(c["k_sl"]) == float(k_sl) and float(c["k_tp"]) == float(k_tp):
            eco[int(c["h"])] = c
    rows = []
    for h in H_LEVELS:
        st = cell_stats(pair, h=h, k_sl=k_sl, k_tp=k_tp)
        c = eco.get(int(h))
        F: float | None = None
        if c is not None:
            base = float(c.get("base_cost_ok", float("nan")))
            b = float(c.get("b_net", B_NET))
            if np.isfinite(base) and 0.0 < base * (1.0 + b) <= 1.0:
                F = base * (1.0 + b)
        row = dict(st)
        row["F"] = F
        row["gate_ok_econ"] = bool(c and c.get("gate_ok"))
        rows.append(row)
    return rows


def working_h(htable: Sequence[Mapping[str, Any]], *, f_min: float = 0.94,
              supply_min: float = 60.0) -> dict[str, Any]:
    """Правило §0.6: argmax either при supply>=supply_min и F>=f_min (задано до просмотра)."""
    cand = [r for r in htable if (r.get("F") or 0.0) >= f_min and r["supply_mo"] >= supply_min]
    if not cand:
        return {"h": None, "reason": "no eligible H (F/supply)", "eligible": []}
    best = max(cand, key=lambda r: r["either"])
    return {"h": best["h"], "either": best["either"], "F": best["F"],
            "supply_mo": best["supply_mo"], "n_eligible": len(cand),
            "eligible": [int(r["h"]) for r in cand]}


def ev_from_p(p: float, b_net: float = B_NET) -> float:
    """EV_R = p*(1+b_net) - 1."""
    return float(p * (1.0 + b_net) - 1.0)


def n_min_from_ev(ev: float, target_r: float = 7.5) -> float:
    """N_min = 7.5/EV (неположительный EV -> inf)."""
    return float("inf") if ev <= 0 else float(target_r / ev)


def slots_from_n(n: float, hold: float = HOLD) -> float:
    """Слотов при hold: N*hold/21."""
    return float(n * hold / TRADING_DAYS)


def p_star(n: float, b_net: float = B_NET) -> float:
    """Требуемая precision: p* = (1+7.5/N)/(1+b_net)."""
    return float((1.0 + 7.5 / n) / (1.0 + b_net))


def chop_coin_ceiling(*, b_net: float = B_NET) -> list[dict[str, Any]]:
    """Оракул «избегай пилы» при стороне-монетке (U'=0.5, precision=0.5*T')."""
    rows = []
    for Tp in (0.7398, 0.85, 0.90, 0.97, 1.00):
        precision = 0.5 * Tp
        ev = ev_from_p(precision, b_net)
        nm = n_min_from_ev(ev)
        rows.append({
            "T_prime": Tp, "precision": precision, "EV_R": round(ev, 4),
            "N_min": None if np.isinf(nm) else round(nm, 2),
            "slots": None if np.isinf(nm) else round(slots_from_n(nm), 2),
        })
    return rows


def combo_ceiling(*, b_net: float = B_NET) -> list[dict[str, Any]]:
    """Проверенные комбо плана §1 A x B x C (числа pre-registered)."""
    rows = []
    for label, Tp, Up, Nmax in (
        ("A x B x C (8 слотов)", 0.95, 0.53, 29.0),
        ("A x B x C (6 слотов)", 0.95, 0.55, 21.7),
        ("chop-only oracle (8 слотов)", 1.00, 0.50, 29.0),
    ):
        precision = Tp * Up
        ev = ev_from_p(precision, b_net)
        nm = n_min_from_ev(ev)
        rows.append({
            "label": label, "T_prime": Tp, "U_prime": Up, "precision": precision,
            "EV_R": round(ev, 4),
            "N_min": round(nm, 2) if np.isfinite(nm) else None,
            "N_max_slots": Nmax, "inside_capacity": bool(np.isfinite(nm) and nm <= Nmax),
        })
    return rows


def within_day_normalized_rank(values: np.ndarray, day_codes: np.ndarray) -> np.ndarray:
    """Средний ранг (avg ties) внутри дня, нормированный в [0,1]; NaN -> NaN."""
    vals = np.asarray(values, dtype=float)
    codes = np.asarray(day_codes, dtype=np.int64)
    out = np.full(len(vals), np.nan)
    for c in np.unique(codes):
        m = codes == c
        v = vals[m]
        ok = np.isfinite(v)
        n = int(ok.sum())
        if n == 0:
            continue
        idx = np.flatnonzero(m)[ok]
        sub = v[ok]
        order = np.argsort(sub, kind="mergesort")
        ranks = np.empty(n)
        ranks[order] = np.arange(1, n + 1)
        uniq, inv, cnt = np.unique(sub, return_inverse=True, return_counts=True)
        avg = np.bincount(inv, weights=ranks) / cnt
        r = (avg[inv] - 1.0) / (n - 1.0) if n > 1 else np.full(n, 0.5)
        out[idx] = r
    return out


def pearson(rank: np.ndarray, target: np.ndarray) -> float:
    """Корреляция Пирсона между рангами и бинарной целью (конечные пары)."""
    r = np.asarray(rank, dtype=float)
    t = np.asarray(target, dtype=float)
    m = np.isfinite(r) & np.isfinite(t)
    a, b = r[m], t[m]
    if len(a) < 2 or np.all(b == b[0]):
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _moments_by_day(rank: np.ndarray, target: np.ndarray, inv: np.ndarray) -> tuple | None:
    """Per-day aggregate moments for an exact concat Pearson via reweighting.

    ``inv`` — 0-based integer code of the day for each row. Returns
    (counts, sum_r, sum_t, sum_r2, sum_t2, sum_rt, n) or None when <2 finite rows.
    """
    r = np.asarray(rank, dtype=float)
    t = np.asarray(target, dtype=float)
    m = np.isfinite(r) & np.isfinite(t)
    n = int(m.sum())
    if n < 2:
        return None
    codes = inv[m]
    rv, tv = r[m], t[m]
    nd = int(codes.max()) + 1 if codes.size else 1
    cnt = np.bincount(codes, minlength=nd)
    s_r = np.bincount(codes, weights=rv, minlength=nd)
    s_t = np.bincount(codes, weights=tv, minlength=nd)
    s_r2 = np.bincount(codes, weights=rv * rv, minlength=nd)
    s_t2 = np.bincount(codes, weights=tv * tv, minlength=nd)
    s_rt = np.bincount(codes, weights=rv * tv, minlength=nd)
    return cnt, s_r, s_t, s_r2, s_t2, s_rt, n


def _corr_from_agg(a: tuple) -> float:
    """Pearson на конкатенации строк дней, выбранных по (под)множеству дней."""
    cnt, s_r, s_t, s_r2, s_t2, s_rt, n = a
    nc = float(cnt.sum())
    if nc < 2:
        return 0.0
    Sr, St = float(s_r.sum()), float(s_t.sum())
    Sr2, St2 = float(s_r2.sum()), float(s_t2.sum())
    Srt = float(s_rt.sum())
    den = math.sqrt(max(Sr2 - Sr * Sr / nc, 0.0) * max(St2 - St * St / nc, 0.0))
    if den == 0.0:
        return 0.0
    return float((Srt - Sr * St / nc) / den)


def day_block_corr_dist(
    rank: np.ndarray, target: np.ndarray, days: np.ndarray, *,
    n_boot: int = N_BOOT, seed: int = SEED,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Day-block bootstrap распределение ранговой корреляции + BCI (2.5/97.5).

    Exact: доля кажднутого дня берётся целиком (блок), корр. пересчитывается
    как concat-Pearson по агрегатам дня. RNG-сэмплирование дней с фиксированным
    seed — байт-детерминизм.
    """
    d = np.asarray(pd.to_datetime(days)).astype("datetime64[ns]")
    _, inv = np.unique(d.astype("datetime64[D]"), return_inverse=True)
    agg = _moments_by_day(rank, target, inv)
    if agg is None:
        return np.array([0.0]), (0.0, 0.0)
    rng = np.random.default_rng(int(seed))
    nd = int(agg[0].size)
    means = np.empty(int(n_boot))
    for i in range(int(n_boot)):
        draw = rng.integers(0, nd, size=nd)
        sub = tuple(a[draw] if j < 6 else a for j, a in enumerate(agg))
        means[i] = _corr_from_agg(sub)
    return means, (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def day_block_mean_dist(
    values: np.ndarray, days: np.ndarray, *, n_boot: int = N_BOOT, seed: int = SEED,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Day-block bootstrap распределение среднего + перцентильный CI (для SE)."""
    d = np.asarray(pd.to_datetime(days)).astype("datetime64[ns]")
    _, inv = np.unique(d.astype("datetime64[D]"), return_inverse=True)
    v = np.asarray(values, dtype=float)
    day_ids = np.unique(inv)
    day_totals = np.array([v[inv == c].sum() for c in day_ids], dtype=float)
    day_counts = np.array([int((inv == c).sum()) for c in day_ids], dtype=float)
    rng = np.random.default_rng(int(seed))
    means = np.empty(int(n_boot))
    for i in range(int(n_boot)):
        draw = rng.integers(0, day_ids.size, size=day_ids.size)
        tot = day_totals[draw].sum()
        cnt = day_counts[draw].sum()
        means[i] = tot / max(cnt, 1)
    return means, (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def within_day_null_p(
    rank: np.ndarray, target: np.ndarray, day_codes: np.ndarray, *,
    n_null: int = N_NULL, seed: int = SEED,
) -> float:
    """p-value: перемешивание цели внутри дня, пересчёт ранговой корреляции.

    p = (1 + #{null >= obs}) / (1 + n_null). day_codes — 0-based код дня.
    Группы по дням предвычисляются однократно (детерминизм: фиксированный seed).
    """
    t = np.asarray(target, dtype=float)
    r = np.asarray(rank, dtype=float)
    fin = np.isfinite(r) & np.isfinite(t)
    if fin.sum() < 2:
        return 1.0
    obs = pearson(r, t)
    # пермутируем только конечные строки, покоординатно секунды
    codes_fin = np.asarray(day_codes)[fin]
    t_fin = t[fin].copy()
    groups = [np.flatnonzero(codes_fin == c) for c in np.unique(codes_fin)]
    rng0 = np.random.default_rng(int(seed))
    ge = 0
    for _ in range(int(n_null)):
        pv = t_fin.copy()
        for g in groups:
            pv[g] = t_fin[g][rng0.permutation(g.size)]
        perm_full = np.full(len(t), np.nan)
        perm_full[fin] = pv
        if pearson(r, perm_full) >= obs:
            ge += 1
    return float((1 + ge) / (1 + int(n_null)))


def q_rank_tests(
    pair: pd.DataFrame, rn: pd.DataFrame, *,
    h: int = 30, k_sl: float = 1.0, k_tp: float = 1.65,
    n_boot: int = N_BOOT, seed: int = SEED,
) -> dict[str, Any]:
    """Ранжирующий тест q_travel/q_dir (RN), day-block CI + within-day null.

    q_travel = q_rn_long + q_rn_short — ранжирует ``either``;
    q_dir = q_rn_long / q_travel — ранжирует ``y_long`` на строках пробега (``travel``).
    Уровень q_travel смещён (-0.089) -> подаётся только как ранг внутри дня.
    """
    m = _cell_mask(pair, h=h, k_sl=k_sl, k_tp=k_tp)
    frame = pd.DataFrame({
        "contract_id": pair.index.get_level_values("contract_id").to_numpy(),
        "day": pair["_day"].to_numpy().astype("datetime64[ns]"),
        "adm": m["adm"], "either": m["either"], "travel": m["travel"],
        "y_long": m["y_long"],
    })
    r = rn.copy()
    r["contract_id"] = r["contract_id"].astype(str)
    r["day"] = pd.to_datetime(r["day"]).astype("datetime64[ns]")
    j = frame.merge(
        r[["contract_id", "day", "q_rn_long", "q_rn_short"]],
        on=["contract_id", "day"], how="left", validate="one_to_one",
    )
    j = j[j["adm"]].copy()
    ql = j["q_rn_long"].to_numpy(float)
    qs = j["q_rn_short"].to_numpy(float)
    qt = ql + qs
    either = j["either"].to_numpy(float)
    travel = j["travel"].to_numpy(bool)
    yl = j["y_long"].to_numpy(float)
    days_ns = j["day"].to_numpy().astype("datetime64[ns]")
    _, day_codes = np.unique(days_ns.astype("datetime64[D]"), return_inverse=True)

    bias = float(np.nanmean(qt) - np.nanmean(either)) if np.isfinite(qt).any() else float("nan")

    rank_qt = within_day_normalized_rank(qt, day_codes)
    corr_qt = pearson(rank_qt, either)
    _, ci_qt = day_block_corr_dist(rank_qt, either, days_ns, n_boot=n_boot, seed=seed)
    null_qt = within_day_null_p(rank_qt, either, day_codes, seed=seed)

    qd = np.full(len(j), np.nan)
    okd = np.isfinite(qt) & (qt != 0) & travel
    qd[okd] = ql[okd] / qt[okd]
    use_qd = np.isfinite(qd)
    rk_qd = np.where(use_qd, within_day_normalized_rank(qd, day_codes), np.nan)
    tgt_qd = np.where(use_qd, yl, np.nan)
    corr_qd = pearson(rk_qd, tgt_qd)
    _, ci_qd = day_block_corr_dist(rk_qd, tgt_qd, days_ns, n_boot=n_boot, seed=seed)
    null_qd = within_day_null_p(rk_qd, tgt_qd, day_codes, seed=seed)

    def verdict(corr: float, ci: tuple[float, float], p: float) -> str:
        return "ranks-better-than-constant" if (corr > 0 and ci[0] > 0 and p <= 0.05) else "no-ranking"

    return {
        "n_rows": int(np.isfinite(qt).sum()),
        "n_qdir_rows": int(use_qd.sum()),
        "bias_level_qtravel_vs_either": round(float(bias), 4),
        "q_travel": {
            "corr_within_day_rank": round(float(corr_qt), 4),
            "ci_95": tuple(round(float(x), 4) for x in ci_qt),
            "null_p": round(float(null_qt), 4),
            "verdict": verdict(corr_qt, ci_qt, null_qt),
        },
        "q_dir": {
            "corr_within_day_rank": round(float(corr_qd), 4),
            "ci_95": tuple(round(float(x), 4) for x in ci_qd),
            "null_p": round(float(null_qd), 4),
            "verdict": verdict(corr_qd, ci_qd, null_qd),
        },
    }


def power_summary(pair: pd.DataFrame, *, h: int = 30) -> dict[str, Any]:
    """Власть теста: N_eff дней, day-block SE для either на val."""
    m = _cell_mask(pair, h=h, k_sl=1.0, k_tp=1.65)
    frame = pd.DataFrame({
        "day": pair["_day"].to_numpy().astype("datetime64[ns]"),
        "segment": pair["segment_L"].to_numpy(),
        "adm": m["adm"], "either": m["either"].astype(float),
    })
    f = frame[frame["adm"]]
    total_days = int(np.unique(f["day"].to_numpy().astype("datetime64[D]")).size)
    val = f[f["segment"] == "val"]
    means, _ = day_block_mean_dist(
        val["either"].to_numpy(), val["day"].to_numpy(),
        n_boot=N_BOOT, seed=SEED,
    )
    se = float(np.std(means)) if means.size else float("nan")
    return {
        "total_days_train_val": total_days,
        "n_days_adm30": total_days,
        "val_base_either": round(float(val["either"].mean()), 4),
        "val_day_block_se": round(se, 5) if np.isfinite(se) else None,
        "min_detectable_delta_2side_95": round(1.96 * np.sqrt(2.0) * se, 5) if np.isfinite(se) else None,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
POOL_DEFAULT = ROOT / "data/processed/touch_grid/v1/RUN-20261205-touchgrid1/pool.parquet"
RN_DEFAULT = ROOT / "data/processed/features_v4/RN/v1/rn.parquet"
ECON_DEFAULT = ROOT / "reports/touch-grid-RUN-20261205-touchgrid1-econ.json"
OUT_DEFAULT = ROOT / "reports"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool", type=Path, default=POOL_DEFAULT)
    p.add_argument("--rn", type=Path, default=RN_DEFAULT)
    p.add_argument("--econ", type=Path, default=ECON_DEFAULT)
    p.add_argument("--run-id", default="DECOMP-W0")
    p.add_argument("--out", type=Path, default=OUT_DEFAULT)
    p.add_argument("--no-rn", action="store_true", help="пропустить ранжирующий тест RN")
    p.add_argument("--no-anchor-check", action="store_true")
    return p.parse_args(list(argv) if argv is not None else None)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def render_md(env: Mapping[str, Any], run_id: str) -> str:
    def f(x: Any, nd: int = 4) -> str:
        return "—" if x is None else f"{float(x):.{nd}f}"

    L: list[str] = [
        "# W0 — декомпозиция решения (PLAN-20261206b, T-20261206-07)",
        "",
        f"read-only, test не читался · run {run_id} (payload без run_id) · "
        f"якоря mismatch **{len(env['anchor_mismatch'])}**",
        "",
        "## 1. Якоря (frozen 1.0/1.65/H30, train+val)",
        "",
    ]
    a = env["anchors"]
    L += [
        f"- пар adm_30 **{a['n']}** · дней **{a['n_days']}** · supply **{a['supply_mo']:.0f}/мес**",
        f"- пробег **{a['T_travel']:.4f}** · either **{a['either']:.4f}** · chop **{a['chop']:.4f}** · "
        f"none **{a['none']:.4f}** · both-win **{a['both_win']:.4f}**",
        f"- y_long {a['y_long']:.4f} / y_short {a['y_short']:.4f} / pooled **{a['pooled']:.4f}**",
        f"- U = y_long/пробег **{a['U_travel']:.4f}** · U = y_long/either {a['U_either']:.4f}",
        "",
        "## 2. H-таблица (control 1.0/1.65) + F (econ)",
        "",
        "| H | either | chop | none | travel | supply/мес | F |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in env["h_control_table"]:
        L.append(f"| {r['h']} | {r['either']:.4f} | {r['chop']:.4f} | {r['none']:.4f} | "
                 f"{r['T_travel']:.4f} | {r['supply_mo']:.1f} | {f(r['F'], 4)} |")
    w = env["working_h_rule"]
    L += [
        "",
        f"**Рабочий H по правилу §0.6 (argmax either, supply≥60/мес, F≥0.94):** `{w['h']}` "
        f"(eligible {w.get('eligible')})",
        "",
        "## 3. Потолки",
        "",
        "### оракул стороны",
        f"- either **{env['ceilings']['either']:.4f}** / pooled {env['ceilings']['pooled']:.4f} ⇒ "
        f"**{env['ceilings']['side_oracle_lift']:.2f}×**",
        "",
        "### p* по N (b_net {:.4f})".format(env["ceilings"]["b_net"]),
    ]
    for n, p in env["ceilings"]["p_star"].items():
        L.append(f"- N={n:>2}: p* **{p:.4f}**")
    L += ["", "### оракул «избегай пилы» при монетке (U'=0.5, EV_R = 0.5·T'·(1+b) − 1)"]
    L += ["| T' | precision | EV_R | N_min | слотов |", "|---|---:|---:|---:|---:|"]
    for r in env["ceilings"]["chop_coin"]:
        L.append(f"| {r['T_prime']:.4f} | {r['precision']:.4f} | {r['EV_R']:+.4f} | "
                 f"{f(r['N_min'], 2)} | {f(r['slots'], 2)} |")
    L += ["", "### комбо A×B×C"]
    L += ["| комбо | T' | U' | precision | EV_R | N_min | N_max | в ёмкости |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in env["ceilings"]["combos"]:
        L.append(f"| {r['label']} | {r['T_prime']} | {r['U_prime']} | {r['precision']:.4f} | "
                 f"{r['EV_R']:+.4f} | {f(r['N_min'], 2)} | {r['N_max_slots']} | "
                 f"{'да' if r['inside_capacity'] else 'нет'} |")
    p = env["power"]
    L += [
        "",
        "## 4. Власть теста",
        f"- N_eff: **{p['total_days_train_val']}** дней пула (train+val, adm_30 = {p['n_days_adm30']})",
        f"- val either base **{p['val_base_either']:.4f}**, day-block SE **{p['val_day_block_se']}**, "
        f"min-delectable Δ (2-side 95%) {p['min_detectable_delta_2side_95']}",
        "",
        "## 5. Ранжирующий тест q_travel/q_dir (RN; уровень смещён −0.089 — только ранг)",
    ]
    q = env.get("q_travel")
    if q:
        L += [
            f"- n рядок {q['n_rows']} · n q_dir {q['n_qdir_rows']} · bias(level) {q['bias_level_qtravel_vs_either']:+.4f}",
            f"- **q_travel** vs either: within-day rank corr {q['q_travel']['corr_within_day_rank']:+.4f} "
            f"CI {q['q_travel']['ci_95']} · null p {q['q_travel']['null_p']:.4f} · **{q['q_travel']['verdict']}**",
            f"- **q_dir** vs y_long|travel: within-day rank corr {q['q_dir']['corr_within_day_rank']:+.4f} "
            f"CI {q['q_dir']['ci_95']} · null p {q['q_dir']['null_p']:.4f} · **{q['q_dir']['verdict']}**",
        ]
    else:
        L += ["- (пропущено: --no-rn)"]
    L += [
        "",
        "## 6. Входы (sha256)",
        f"- pool `{env['input_hashes']['pool']}`",
        f"- rn `{env['input_hashes']['rn'] or '—'}`",
        f"- econ `{env['input_hashes']['econ']}`",
        "",
    ]
    return "\n".join(L) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    for path, what in ((args.pool, "pool"), (args.rn, "rn"), (args.econ, "econ")):
        if not Path(path).is_file():
            raise SystemExit(f"{what} not found: {path}")

    pair = pair_frame(pq.read_table(str(args.pool)).to_pandas())
    econ = json.loads(Path(args.econ).read_text(encoding="utf-8"))
    cells = econ["cells"]
    b_net = B_NET
    ctrl = econ.get("control_cell_train_val", {})
    if isinstance(ctrl, dict):
        src = ctrl.get("rows")[0] if (ctrl.get("rows") and isinstance(ctrl.get("rows"), list)) else ctrl
        if isinstance(src, dict) and "b_net" in src:
            b_net = float(src["b_net"])

    grid = full_grid(pair)
    htab = h_control_table(pair, cells)
    rule = working_h(htab)

    # --- якоря (0 mismatch; проверка на реальном пуле) ---------------------
    anchor = cell_stats(pair, h=30, k_sl=1.0, k_tp=1.65)
    mismatch: list[str] = []
    for k, want in ANCHOR.items():
        got = anchor.get(k)
        tol = 1.0 if k == "supply_mo" else (0.5 if k in ("n", "n_days") else 1e-3)
        if got is None or k == "supply_mo" and abs(float(got) - want) > tol \
                or k in ("n", "n_days") and int(got) != int(want) \
                or k not in ("n", "n_days", "supply_mo") and abs(float(got) - want) > tol:
            mismatch.append(f"{k}: got {got} want {want}")

    rn_out = None
    if not args.no_rn:
        rn_out = q_rank_tests(pair, pq.read_table(str(args.rn)).to_pandas())

    pwr = power_summary(pair)

    env = {
        "anchors": anchor,
        "anchor_mismatch": mismatch,
        "n_grid_cells": len(grid),
        "h_control_table": [dict(r) for r in htab],
        "working_h_rule": rule,
        "ceilings": {
            "b_net": b_net,
            "either": anchor["either"],
            "pooled": anchor["pooled"],
            "side_oracle_lift": round(anchor["either"] / max(anchor["pooled"], 1e-12), 4),
            "p_star": {str(n): round(p_star(n, b_net), 4) for n in (10, 20, 22, 30)},
            "chop_coin": chop_coin_ceiling(b_net=b_net),
            "combos": combo_ceiling(b_net=b_net),
        },
        "power": pwr,
        "q_travel": rn_out,
        "input_hashes": {
            "pool": sha256_file(args.pool),
            "rn": sha256_file(args.rn),
            "econ": sha256_file(args.econ),
        },
    }

    if mismatch and not args.no_anchor_check:
        print("ANCHOR MISMATCH:", "; ".join(mismatch), file=sys.stderr)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    jpath = args.out / f"decomp-{args.run_id}.json"
    mpath = args.out / f"decomp-{args.run_id}.md"
    payload = json.dumps(env, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    jpath.write_text(payload, encoding="utf-8")
    mpath.write_text(render_md(env, args.run_id), encoding="utf-8")
    print(f"decomp -> {jpath}  sha256 {sha256_file(jpath)}")
    print(f"md     -> {mpath}")
    print("anchors ok: 0 mismatch" if not mismatch else f"anchors: {len(mismatch)} mismatch")

    print("\n== H-таблица (control 1.0/1.65) ==")
    print(f"{'H':>3} {'either':>7} {'chop':>7} {'none':>7} {'trav':>7} {'supply':>7} {'F':>7}")
    for r in htab:
        Fs = f"{r['F']:.4f}" if r["F"] is not None else "-"
        print(f"{r['h']:>3} {r['either']:>7.4f} {r['chop']:>7.4f} {r['none']:>7.4f} "
              f"{r['T_travel']:>7.4f} {r['supply_mo']:>7.1f} {Fs:>7}")
    print(f"\nworking H by rule: {rule}")
    if rn_out is not None:
        print("q_travel:", rn_out["q_travel"]["verdict"],
              "| q_dir:", rn_out["q_dir"]["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
