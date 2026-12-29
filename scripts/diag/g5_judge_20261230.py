"""G5 судья-харнесс (PLAN-20261229-goal3 рев.4, ADR-0071): канон-книга judge v5
на dividend-adjusted цене для ЛЮБОЙ score-матрицы.

Что даёт: принимает путь к ``S.npz`` (key ``G`` **или** ``score``, shape
``(n_slots, m)``, CS-центрированную score) и строит канон-книгу судьи v5
**на dividend-adjusted (мультипликативной back-adjustment v2.1) цене** — ровно
по методике шага A v2 (``surge_g5_base_adjusted_v2_20261230.py``) с маской
корп. действий G3 (whitelist ``1557d99c…``) и вселенной shortable 73 (freeze G1).

Каскад обработки скора (канон ≡ step A / G3):
    q-гейт train-q85 на |G| (``gate_threshold``) → маска ``|G| >= thr``
    → mask_score_events (G3, split/consolidation) → restrict_columns (shortable 73)
    → judge v5 signed=True, k=4/dec=0.65/floor −2 %/q=0.85/risk_cap_nav=True.

Выход (json+md): mean %/мес, r_w бп/сделку, T сделки/мес, c бп, Ω %, maxDD %, n,
по-годовая таблица (mean/r_w по годам), EV@top-k (k=5/H=8/cost 14.5 бп RT,
D3-метрика ``topk_ev_hit``), IC/AUC — справка (не гейты).

РЕГРЕССИЯ (жёсткая, ``--regress``): на ``reports/surge-cand3-gbdt70.S.npz`` должна
воспроизвести числа шага A на adjusted: mean **−0.596** %/мес, r_w **−3.69** бп,
T 3.413, c 13.77 бп, n 981; на оракуле Y_book — mean **9.91**, r_w ≈ 416.98 бп,
n 845. Допуски: mean ±0.01, n ТОЧНО.

test/заповедник (≥ 2025-04-24) не читается: панель ≤ 2025-04-23 (assert),
n_test=0 (ADR-0044). GPU не нужен (CPU), seed фиксирован, без RNG. Код — в
``scripts/diag/g5_judge_20261230.py``, юнит-тесты — ``tests/test_g5_judge.py``.

Запуск (произвольный скор):
    .\\scripts\\run.ps1 scripts\\diag\\g5_judge_20261230.py \\
        --score reports\\<model>.S.npz --out reports\\g5-judge-<model>-20261230
Регрессия gbdt70/oracle (артефакт):
    .\\scripts\\run.ps1 scripts\\diag\\g5_judge_20261230.py --regress
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

# --- переиспользуемые скрипты / данные (тот же канон, что step A v2 / G3 / G4) ---
G3_SCRIPT = ROOT / "scripts" / "diag" / "surge_g3_canon_20261229.py"
G4S_SCRIPT = ROOT / "scripts" / "diag" / "surge_g4_screen_20261229.py"
ADJ_SCRIPT = ROOT / "scripts" / "diag" / "surge_g5_base_adjusted_v2_20261230.py"
DIV_PARQUET = ROOT / "data" / "raw" / "dividends" / "RUN-20261215-075954-4f86c04" / "dividends.parquet"
FX_PARQUET = ROOT / "data" / "raw" / "moex_iss" / "candles" / "RUN-20261128-211210-3fe426b" / "USDRUBF" / "1m.parquet"
GBDT70_NPZ = ROOT / "reports" / "surge-cand3-gbdt70.S.npz"
ORACLE_NPZ = ROOT / "reports" / "surge-b0-book-target-20261228-oracle.S.npz"

# frozen-политика (≡ канон G3 / step A v2 / ADR-0069/0071)
CFG = dict(k=4, q=0.85, dec=0.65, floor=-0.020, mask="both", k_sl=2.0)
TOP_K, H_HORIZON, COST_BP_RT = 5, 8, 14.5      # D3-метрика EV@top-k
WARMUP_DAYS = 60                                # судья-пропуск (канон)
MIN_NAMES_IC = 20                               # мин. имён на слот для IC/AUC
MAX_PANEL_DAY = pd.Timestamp("2025-04-23")      # заповедник до G8 (assert)

SEED = 20261230                                 # фиксированный (детерминизм; RNG не нужен)

# --- регрессия шага A на adjusted (ADR-0071 §«Числа») ---
EXPECTED = {
    "gbdt70": dict(mean_pct=-0.596, r_w_bp=-3.69, T=3.413, c_bp=13.77, n=981),
    "oracle": dict(mean_pct=9.91, r_w_bp=416.98, T=2.484, c_bp=17.96, n=845),
}
_TOL = dict(mean_pct=0.01, r_w_bp=0.02, T=0.01, c_bp=0.02, n=0)   # n — точно


# ---------------------------------------------------------------------------
# чистые функции (unit-тестируются; без тяжёлых данных)
# ---------------------------------------------------------------------------

def load_module(path: Path, name: str):
    """Загрузить Python-файл как модуль (изоляция от глобального import)."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None, f"spec {path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def mask_cells(G: np.ndarray, eslots: list) -> np.ndarray:
    """``G[slot, col] = NaN`` на слотах событий корп. действий (≡ g3.mask_score_events)."""
    out = np.array(G, dtype=np.float64, copy=True)
    for ev in eslots:
        idx = np.asarray(ev["slots"], dtype=int)
        col = int(ev["col"])
        if idx.size:
            out[idx, col] = np.nan
    return out


def restrict_columns(G: np.ndarray, secids, universe: list) -> np.ndarray:
    """Колонки имён не из ``universe`` -> NaN (≡ g3.restrict_columns)."""
    out = np.array(G, dtype=np.float64, copy=True)
    keep = {str(s) for s in universe}
    for c, s in enumerate(secids):
        if str(s) not in keep:
            out[:, c] = np.nan
    return out


def deploy_score(G: np.ndarray, thr: float, eslots: list, secids, shortable: list) -> np.ndarray:
    """Канон-деплой скора: q-гейт |G|>=thr → маска G3 → shortable 73.

    Побайтово эквивалентно step A: ``restrict_columns(mask_score_events(mask_gate(G)))``."""
    G = np.asarray(G, dtype=np.float64)
    gated = np.where(np.abs(G) >= thr, G, np.nan).astype(np.float64)
    return restrict_columns(mask_cells(gated, eslots), secids, shortable)


def validate_null_G(G: np.ndarray, thr: float) -> dict:
    """Валидатор входного контракта: если после деплоя нет кандидатов —
    книга пустая (mean None/0, n=0). Для G=0 при thr>0 ``empty`` = True."""
    G = np.asarray(G, dtype=np.float64)
    dep = np.where(np.abs(G) >= thr, G, np.nan)
    return {
        "n_candidates": int(np.isfinite(dep).sum()),
        "empty": bool(not np.isfinite(dep).any()),
        "thr": float(thr),
    }


def directional_auc(pos: np.ndarray, score: np.ndarray) -> float:
    """Направляющий AUC (Mann–Whitney U): P(score(pos) > score(neg)).

    ``pos`` — булева (fwd>0), ``score`` — вещественная. Значения в справку:
    AUC > 0.5 — направление верное (выше score при положительном fwd)."""
    pos = np.asarray(pos, dtype=bool)
    sc = np.asarray(score, dtype=np.float64)
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rk = rankdata(sc)                              # средние ранги при связях
    u = float(rk[pos].sum()) - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def _spearman(a, b) -> float:
    """Версионно-устойчивый Spearman: scipy>=1.9 ``.statistic``, старый — ``[0]``."""
    r = spearmanr(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    if hasattr(r, "statistic"):
        return float(r.statistic)
    return float(r[0])


def _cs_audit(G: np.ndarray) -> dict:
    """Справка о входном скоре: покрытие, знак, CS-центрированность (контракт)."""
    G = np.asarray(G, dtype=np.float64)
    fin = np.isfinite(G)
    n_fin = int(fin.sum())
    slot_mean = np.full(G.shape[0], np.nan)
    with np.errstate(invalid="ignore"):
        slot_mean[fin.any(axis=1)] = np.nanmean(np.where(fin, G, np.nan), axis=1)[fin.any(axis=1)]
    ok = np.isfinite(slot_mean)
    return {
        "n_finite_cells": n_fin,
        "share_gt0": round(float((G[fin] > 0).sum()) / max(n_fin, 1), 4) if n_fin else None,
        "mean": round(float(np.nanmean(G)), 6) if n_fin else None,
        "slot_mean_median": round(float(np.nanmedian(slot_mean[ok])), 6) if ok.any() else None,
        "slot_mean_min_max": [round(float(np.nanmin(slot_mean[ok])), 4) if ok.any() else None,
                              round(float(np.nanmax(slot_mean[ok])), 4) if ok.any() else None],
        "slots_mean_abs_lt_1e-3_share": round(float((np.abs(slot_mean[ok]) < 1e-3).sum() /
                                                     max(int(ok.sum()), 1)), 4) if ok.any() else None,
        "shape": list(G.shape),
        "note": "контракт г5: score CS-центрирована (median по-слотовых mean ≈ 0); не принуждается",
    }


def load_score_matrix(path: Path, shape: tuple) -> np.ndarray:
    """Скор ``(n, m) float64`` из npz — key ``G`` или ``score``; fail-fast."""
    if not Path(path).exists():
        raise FileNotFoundError(f"--score не найден: {path}")
    arr = np.load(path)
    if "G" in arr.keys():
        key = "G"
    elif "score" in arr.keys():
        key = "score"
    else:
        raise KeyError(f"{path}: нет key 'G'/'score' (keys={list(arr.keys())})")
    G = np.asarray(arr[key], dtype=np.float64)
    if G.shape != tuple(shape):
        raise ValueError(f"{path}: score shape {G.shape} != панель {tuple(shape)}")
    return G


# ---------------------------------------------------------------------------
# провайдер adjusted-панели (тяжёлый, ленивый, кэшированный на процесс)
# ---------------------------------------------------------------------------

_provider_cache: dict | None = None


def provider() -> dict:
    """Канон-провайдер шага A v2: исходная панель + маска G3 + adjusted-панель.

    Полностью повторяет сборку ``surge_g5_base_adjusted_v2_20261230.py``:
    батарея/``_shared`` → shortable 73 → маска G3 (87 слотов) → dividend-события
    → мультипликативная back-adjustment + масштаб ep/ATR. Callable в CLI/регрессии;
    юнит-тесты его НЕ трогают (тяжёлые данные вне быстрого гейта, ADR-0043)."""
    global _provider_cache
    if _provider_cache is not None:
        return _provider_cache

    g3 = load_module(G3_SCRIPT, "surge_g3")
    g4s = load_module(G4S_SCRIPT, "surge_g4_screen")
    adj = load_module(ADJ_SCRIPT, "surge_g5_adj")

    b = g4s.load_battery()
    g4s.load_a1()
    sh = g4s.load_shared(b)                      # панель/ep/atr/M_BOTH/clusor (GBDT70=источник панели)
    panel = sh["panel"]
    secids = list(panel.secids)
    g4s.audit_panel(panel)                       # assert panel ≤ 2025-04-23 (заповедник до G8)
    shortable = g4s.load_universe_shortable()    # 73 (freeze G1); assert внутри

    wl_sha, m_events, eslots, n_mask_slots, pm = g4s.build_mask(g3, secids, panel)

    div = pd.read_parquet(DIV_PARQUET)
    div["dividend_net"] = pd.to_numeric(div["dividend_net"], errors="coerce")
    div_panel = div[div["secid"].isin([str(s) for s in secids])]
    fx_daily = adj.load_fx_daily(FX_PARQUET)
    panel_adj, F, adj_audit = adj.build_mult_adjusted(pm, panel, secids, div_panel, fx_daily)
    ep_adj, n_ep_miss = adj.scale_entry_map(sh["ep"], panel, F)
    sh_adj = dict(sh)
    sh_adj["ep"] = ep_adj
    sh_adj["panel"] = panel_adj
    sh_adj["atr"] = b._compute_atr(panel_adj)

    _provider_cache = dict(
        g3=g3, g4s=g4s, adj=adj, b=b, sh=sh, sh_adj=sh_adj,
        panel=panel, panel_adj=panel_adj, pm=pm, F=F, secids=secids,
        shortable=shortable, eslots=eslots, m_events=m_events,
        wl_sha=wl_sha, n_mask_slots=int(n_mask_slots), adj_audit=adj_audit,
        ep_miss=int(n_ep_miss),
    )
    return _provider_cache


# ---------------------------------------------------------------------------
# книга на adjusted + справка EV/IC/AUC
# ---------------------------------------------------------------------------

def book_adjusted(G: np.ndarray) -> dict:
    """Канон-книга judge v5 на dividend-adjusted цене для score ``G``.

    Возвращает ``stats`` (словарь ``_book_stats`` + n_test/mask-violations),
    ``thr_q85``, ``by_year`` и под-срезы ``res``/``Gu`` (не сериализуемые)."""
    p = provider()
    g3, b = p["g3"], p["b"]
    sh, sh_adj, secids, shortable, eslots = p["sh"], p["sh_adj"], p["secids"], p["shortable"], p["eslots"]

    thr = b.gate_threshold(sh, np.asarray(G, dtype=np.float64), CFG["q"])   # train-q85 |G|
    Gu = deploy_score(G, thr, eslots, secids, shortable)
    res = g3._judge(b, sh_adj, p["panel_adj"], CFG, Gu, True)               # signed=True (канон)
    stats = g3._book_stats(res, sh_adj)                                     # числа ≡ step A
    assert res.audit["n_test_in_aggregates"] == 0, "n_test != 0"
    stats["n_test"] = int(res.audit["n_test_in_aggregates"])
    stats["n_missed"] = int(res.n_missed_fill)
    stats["n_attempts"] = int(res.n_attempts)
    stats["mask_entry_violations"] = len(
        g3.mask_entry_violations(res.trade_geo, sh["hidx_dt"], eslots))
    return {
        "thr_q85": round(float(thr), 6),
        "stats": stats,
        "by_year": book_by_year(res, sh_adj),
        "Gu": Gu, "res": res,
    }


def book_by_year(res, sh) -> dict:
    """По-годовая разбивка книги (справка; семантика ADR-0067 §4).

    mean_yr — средняя месячная доходность eq года; T_yr = Σ frac / месяцев года;
    r_w_yr = (mean_yr + cost_alloc_yr)/T_yr·100, где cost_alloc_yr = глобальный
    cost_drag × (T_yr/T_all) (аллокация издержек ∝ обороту); r_net_yr — среднее
    чистое r сделок года в бп. Строка ``ALL`` — сверка с глобальными._stats."""
    m = res.metrics
    eq = np.asarray(res.eq, dtype=float)
    hidx_dt = sh["hidx_dt"]
    tg = res.trade_geo
    s0 = np.array([t["s0"] for t in tg], dtype=int)
    r = np.array([t["r"] for t in tg], dtype=float)
    w = np.array([t["w"] for t in tg], dtype=float)
    frac = np.where(np.isfinite(eq[s0]), w / eq[s0], np.nan)
    tyear = np.array(pd.DatetimeIndex(hidx_dt[s0]).year, dtype=int)

    s_eq = pd.Series(eq, index=hidx_dt).dropna()
    mret = s_eq.resample("ME").last().pct_change().dropna() * 100
    myear = np.array(mret.index.year, dtype=int)

    n_m_all = max(int(m["months"]), 1)
    T_all = float(np.nansum(frac)) / n_m_all
    cost_all = float(m.get("cost_drag_pct_per_month") or 0.0)

    years = sorted(set(int(y) for y in myear.tolist() + tyear.tolist()))
    out: dict = {}
    for y in years:
        sel_t, sel_m = tyear == y, myear == y
        n_tr, n_m0 = int(sel_t.sum()), int(sel_m.sum())
        mean_yr = float(mret[sel_m].mean()) if sel_m.any() else None
        T_yr = float(np.nansum(frac[sel_t])) / max(n_m0, 1) if n_m0 else 0.0
        cost_yr = cost_all * T_yr / max(T_all, 1e-12) if T_all else 0.0
        rw = ((mean_yr + cost_yr) / max(T_yr, 1e-9) * 100.0
              if (mean_yr is not None and T_yr > 0) else None)
        rn = float(np.nanmean(r[sel_t]) * 1e4) if n_tr else None
        out[str(y)] = {
            "n": n_tr, "n_months": n_m0,
            "mean_pct": round(mean_yr, 3) if mean_yr is not None else None,
            "T": round(T_yr, 3),
            "r_w_bp": round(rw, 2) if rw is not None else None,
            "r_net_bp": round(rn, 1) if rn is not None else None,
        }
    mean_all = m.get("monthly_mean_pct")
    out["ALL"] = {
        "n": int(m["trades_total"]), "n_months": n_m_all,
        "mean_pct": mean_all,
        "T": round(T_all, 3),
        "r_w_bp": round((float(mean_all or 0.0) + cost_all) / max(T_all, 1e-9) * 100.0, 2),
        "r_net_bp": round(float(np.nanmean(r) * 1e4), 1) if len(r) else None,
    }
    return out


def ev_topk(G: np.ndarray, panel, k: int = TOP_K, H: int = H_HORIZON,
            cost_bp_rt: float = COST_BP_RT) -> dict:
    """EV@top-k = ``topk_ev_hit`` (k=5/H=8/cost 14.5 бп RT) на deployed-adjusted скоре.

    score=|G|, sides=sign(G) — ЕДИНАЯ конвенция G4/G5 на adjusted-панели."""
    from nn_robot.data.hg_d3_metrics import topk_ev_hit
    S = np.asarray(G, dtype=np.float64)
    score = np.abs(S)
    sides = np.where(np.isfinite(S), np.sign(S), 0).astype(np.int64)
    res = topk_ev_hit(panel, score, sides, k=int(k), H=int(H), cost_bp_rt=float(cost_bp_rt))
    # D3 `per_year_net_bp` хранит доли (не бп) — переводим в бп для отчёта г5
    SE = res.get("se_year_net_bp")
    return {
        "k": int(res["k"]), "H": int(res["H"]), "cost_bp_rt": float(res["cost_bp_rt"]),
        "n_bets": int(res["n_bets"]),
        "ev_bp_per_trade": res["ev_bp_per_trade"],
        "hit": res["hit"],
        "precision_k": res.get("precision_k"),
        "per_year_net_bp": {str(int(y)): round(float(v) * 1e4, 3)
                            for y, v in res.get("per_year_net_bp", {}).items()},
        "se_year_net_bp": (round(float(SE) * 1e4, 3) if SE is not None else None),
    }


def ic_auc_report(G: np.ndarray, panel, H: int = H_HORIZON, min_names: int = MIN_NAMES_IC) -> dict:
    """IC/AUC — справка (не гейт): на deployed-adjusted скоре.

    IC — средний кросс-секционный Spearman G ↔ fwd-H по слотам (≥min_names);
    AUC — направление: P(выше |G| и направление sign(G) верное) по слотам."""
    from nn_robot.data.hg_d0_stats import forward_own_returns
    C = np.asarray(panel.close, dtype=np.float64)
    fwd = forward_own_returns(C, H)
    S = np.asarray(G, dtype=np.float64)
    warn = int(np.searchsorted(np.asarray(panel.day_idx, dtype=np.int64), WARMUP_DAYS, side="left"))
    rho_slots, auc_slots = [], []
    for s in range(warn, panel.n):
        a, f = S[s], fwd[s]
        fin = np.isfinite(a) & np.isfinite(f)
        if fin.sum() < min_names:
            continue
        rho_slots.append(_spearman(a[fin], f[fin]))
        y = f[fin]
        if np.any(y > 0) and np.any(y < 0) and np.any(np.abs(a[fin]) > 0):
            auc_slots.append(directional_auc(y > 0, a[fin]))
    rho = np.asarray(rho_slots, dtype=float)
    auc = np.asarray(auc_slots, dtype=float)
    return {
        "horizon_h": int(H), "min_names": int(min_names),
        "n_slots_ic": int(len(rho_slots)),
        "ic_spearman_mean": round(float(np.nanmean(rho)), 4) if len(rho) else None,
        "ic_spearman_se": round(float(np.nanstd(rho, ddof=1) / np.sqrt(len(rho))), 4)
        if len(rho) > 1 else None,
        "n_slots_auc": int(len(auc_slots)),
        "auc_dir_mean": round(float(np.nanmean(auc)), 4) if len(auc) else None,
        "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; "
                "AUC — направленность (Mann-Whitney, P(выше score при fwd>0))",
    }


# ---------------------------------------------------------------------------
# отчёт + CLI
# ---------------------------------------------------------------------------

def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                            # noqa: BLE001 (аудит)
        return "unknown"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(x) for x in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def run_one(score_path: Path, out: str, oracle_path: Path | None,
            label: str | None = None) -> dict:
    """Прогнать книгу одного скора и записать {out}.json + {out}.md. Возвращает отчёт."""
    p = provider()
    g3 = p["g3"]
    panel_adj = p["panel_adj"]
    secids = p["secids"]

    label = label or Path(score_path).stem
    G = load_score_matrix(score_path, (panel_adj.n, panel_adj.m))
    book = book_adjusted(G)
    st = book["stats"]

    # Ω = r_w / r_w(оракул на той же вселенной) × 100 (шаг A: gbdt70 −0.88 ≡ −3.69/416.98)
    omega = None
    oracle_info = None
    if oracle_path is not None:
        if sha256_of(score_path) == sha256_of(oracle_path):
            omega = 100.0                     # score == оракул → якорь Ω=100 %
        else:
            oracle_info, _ = _oracle_book_cached(oracle_path)
            ow = (oracle_info["stats"].get("r_w_bp")
                  if oracle_info and oracle_info.get("stats") else None)
            if st.get("r_w_bp") is not None and ow:
                omega = round(st["r_w_bp"] / ow * 100.0, 2)

    out_obj = {
        "kind": "G5 judge harness (PLAN-20261229 rev.4, ADR-0071): canon judge "
                "v5 book on dividend-adjusted (multiplicative) price",
        "label": label,
        "score": {
            "path": str(Path(score_path).relative_to(ROOT.resolve())),
            "sha256": sha256_of(score_path),
            "cs_audit": _cs_audit(G),
        },
        "cfg": dict(CFG),
        "universe": "shortable 73 (freeze G1)",
        "mask": {"whitelist_sha256": p["wl_sha"], "events": len(p["m_events"]),
                 "slots_nulled": p["n_mask_slots"]},
        "adj_audit": p["adj_audit"],
        "book_adj": _jsonable(st),
        "by_year": _jsonable(book["by_year"]),
        "omega_pct_rw": omega,
        "ev_topk": _jsonable(ev_topk(book["Gu"], panel_adj)),
        "ic_auc": _jsonable(ic_auc_report(book["Gu"], panel_adj)),
        "oracle_info": oracle_info,
        "audit": {
            "git_sha": git_rev(),
            "script_sha256": sha256_of(Path(__file__).resolve()),
            "judge_sha256": sha256_of(ROOT / "src" / "nn_robot" / "signal" / "surge_judge_v5.py"),
            "n_test_read": 0,
            "panel_max_date": str(pd.Timestamp(max(pd.Timestamp(d) for d in panel_adj.slot_day)).date()),
            "thr_q85": book["thr_q85"],
            "n_test": int(st["n_test"]),
            "mask_entry_violations": int(st.get("mask_entry_violations", 0)),
            "seed": SEED,
        },
    }
    payload = json.dumps({k: v for k, v in out_obj.items() if k not in ("elapsed_s",)},
                         sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    out_obj["payload_sha256"] = hashlib.sha256(payload).hexdigest()

    outp = ROOT / (out + ".json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out_obj, ensure_ascii=False, indent=1), encoding="utf-8")
    (ROOT / (out + ".md")).write_text("\n".join(_render_md(out_obj)) + "\n", encoding="utf-8")
    _log(out_obj)
    return out_obj


_oracle_cache: dict = {}


def _oracle_book_cached(oracle_path: Path) -> tuple[dict | None, dict | None]:
    """Книга оракула (кэш на процесс): возвращает (JSON-свідка, книга)."""
    key = str(Path(oracle_path).resolve())
    if key not in _oracle_cache:
        p = provider()
        G = load_score_matrix(oracle_path, (p["panel_adj"].n, p["panel_adj"].m))
        book = book_adjusted(G)
        info = {"stats": _jsonable(book["stats"]), "by_year": _jsonable(book["by_year"]),
                "sha256": sha256_of(oracle_path)}
        _oracle_cache[key] = (info, book)
    return _oracle_cache[key][0], _oracle_cache[key][1]


def _log(out_obj: dict) -> None:
    st = out_obj["book_adj"]
    print(f"[{out_obj['label']}] mean {st['mean_pct']} %/мес | r_w {st['r_w_bp']} бп | "
          f"T {st['turnover_T_Nav_per_month']} | c {st['c_bp']} бп | "
          f"maxDD {st['maxDD']} | n {st['n']} | Ω {out_obj['omega_pct_rw']} % "
          f"| EV {out_obj['ev_topk']['ev_bp_per_trade']} бп | payload {out_obj['payload_sha256'][:10]}…")


def _render_md(o: dict) -> list[str]:
    st = o["book_adj"]
    md = [
        "# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене",
        f"score `{o['score']['path']}` (key-форма, sha `{o['score']['sha256'][:12]}…`, "
        f"shape {o['score']['cs_audit']['shape']}, n_finite {o['score']['cs_audit']['n_finite_cells']}, "
        f"CS mean {o['score']['cs_audit']['mean']}) · payload `{o['payload_sha256'][:10]}…` · "
        f"CPU · n_test=0 · CFG {json.dumps(o['cfg'], ensure_ascii=False)} · shortable 73 · "
        f"маска G3 ({o['mask']['slots_nulled']} слотов)",
        "",
        f"**Книга (adjusted, judge v5 risk_cap_nav=True): mean {st['mean_pct']} %/мес · "
        f"r_w {st['r_w_bp']} бп · T {st['turnover_T_Nav_per_month']} · c {st['c_bp']} бп · "
        f"Ω {o['omega_pct_rw']} % · maxDD {st['maxDD']} · n {st['n']}**",
        "",
        "| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {st['mean_pct']} | {st['p5']} | {st['worst']} | {st['maxDD']} | {st['n']} | "
        f"{st['turnover_T_Nav_per_month']} | {st['cost']} | {st['c_bp']} | {st['r_w_bp']} | "
        f"{o['omega_pct_rw'] or '—'} | {o['ev_topk']['ev_bp_per_trade']} |",
        "",
        "## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)",
        "| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for y, v in o["by_year"].items():
        md.append(f"| {y} | {v['n']} | {v['n_months']} | {v['mean_pct']} | {v['T']} | "
                  f"{v['r_w_bp']} | {v['r_net_bp']} |")
    md += ["", "## EV@top-k (k=5/H=8/cost 14.5 бп RT)",
           f"- **{o['ev_topk']['ev_bp_per_trade']} бп/сделку** · n_bets {o['ev_topk']['n_bets']} · "
           f"hit {o['ev_topk']['hit']} · prec@k {o['ev_topk']['precision_k']}",
           "- по-годовая `" + json.dumps(o['ev_topk']['per_year_net_bp'], ensure_ascii=False) + "`",
           "", "## IC/AUC (справка, не гейт)",
           f"- `{json.dumps(o['ic_auc'], ensure_ascii=False)}`",
           "", "## Аудит",
           f"- `{json.dumps({k: v for k, v in o['audit'].items()}, ensure_ascii=False)}`",
           "", "Воспроизведение:",
           f"    .\\scripts\\run.ps1 scripts\\diag\\g5_judge_20261230.py "
           f"--score {o['score']['path']} --out {str(o['score']['path']).replace('.S.npz', '-20261230')}",
           "",
    ]
    return md


def _regression_check(label: str, st: dict) -> tuple[bool, dict]:
    exp = EXPECTED[label]
    got = dict(
        mean_pct=st["mean_pct"], r_w_bp=st["r_w_bp"],
        T=st["turnover_T_Nav_per_month"], c_bp=st["c_bp"], n=st["n"],
    )
    ok = {}
    for k, v in exp.items():
        g = got[k]
        if k == "n":
            ok[k] = int(g) == int(v)
        else:
            ok[k] = bool(g is not None and abs(float(g) - float(v)) <= _TOL[k])
    return all(ok.values()), {"expected": exp, "actual": got, "pass": ok}


def regression(out_dir: str = "reports", oracle: str = "") -> int:
    """Жёсткая регрессия: gbdt70/oracle на adjusted (шаг A) → артефакт-отчёты.

    Сохраняет ``reports/g5-judge-{{gbdt70,oracle}}-20261230.{{json,md}}`` и печатает
    таблицу ожидание/факт. Выход 1 при рассогласовании (баг харнесса) — fix до PASS."""
    oracle_path = Path(oracle) if oracle else ORACLE_NPZ
    rows = []
    for label, npz in (("gbdt70", GBDT70_NPZ), ("oracle", ORACLE_NPZ)):
        o = run_one(npz, f"{out_dir}/g5-judge-{label}-20261230", oracle_path, label=label)
        passed, chk = _regression_check(label, o["book_adj"])
        rows.append((label, chk, passed))
        print(f"REGRESS {label}: PASS={passed} " + json.dumps(chk, ensure_ascii=False))
    table = "| скор | метрика | ожидание | факт | PASS |\n|---|---|---|---|---|\n"
    for label, chk, passed in rows:
        for k in EXPECTED[label]:
            table += (f"| {label} | {k} | {chk['expected'][k]} | "
                      f"{chk['actual'][k]} | {'✓' if chk['pass'][k] else '✗'} |\n")
    print(table)
    return 0 if all(p for _, _, p in rows) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="G5 judge harness: canon judge v5 book on dividend-adjusted price "
                    "(PLAN-20261229 rev.4, ADR-0071)")
    ap.add_argument("--score", default="", help="путь к S.npz (key 'G' или 'score')")
    ap.add_argument("--out", default="reports/g5-judge-20261230", help="префикс {out}.json/.md")
    ap.add_argument("--oracle", default=str(ORACLE_NPZ),
                    help="npz оракула Y_book для Ω (пустая строка — отключить)")
    ap.add_argument("--regress", action="store_true",
                    help="жёсткая регрессия gbdt70/oracle на adjusted (артефакт)")
    args = ap.parse_args(argv)
    t0 = time.time()
    if args.regress:
        rc = regression(oracle=args.oracle)
        print(f"elapsed {time.time() - t0:.1f} с")
        return rc
    if not args.score:
        ap.print_help()
        return 2
    oracle_path = Path(args.oracle) if args.oracle else None
    run_one(Path(args.score), args.out, oracle_path)
    print(f"elapsed {time.time() - t0:.1f} с")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
