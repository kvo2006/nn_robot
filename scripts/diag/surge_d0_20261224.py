"""SURGE D0 — канон волны P0 (PLAN-20261224v, T-20261224-82; CPU).

Формализация судьи v4 (`src/nn_robot/signal/surge_judge_v4.py`) + канон R1/R2/R3/R4
(AMEND-1, ADR-0052) + nested-выбор vol-targeting на train-фолдах.

Семантика P0 (ADR-0052/0050, решение владельца):
  * рабочая геометрия — ``TP_i = 4·SL_i`` (``tp_rule='4sl'``): инвариант ``TP ≥ 2×SL``
    по построению (``enforce_tp2sl`` — страховка);
  * ``SL_i = max(2 %, k_sl·ATR20_i)``;
  * вес-кап риска ``w_i = min(nav/k·w_scale, 1.5 %/SL_i)`` ⇒ ``f_i = w_i·SL_i ≤ 1.5 %·nav``
    (обязателен при k=8: SL_i до ~22 % → иначе f_i до ~2.8 %);
  * пол риска ``f_i ≥ 0.10 %`` (ADR-0050; вступает при k=20 в просадках, NAV < 1);
  * ``Σf_i ≤ 5 %·nav`` — NAV-относительный гейт.

Блоки:
  A. **parity**: judge v2 == judge_hh_v4(atr=None, k_sl=0, tp_rule='4sl') бит-в-бит
     (metrics/eq/trades/trade_geo/pos_counts/costs/audit); канон-строка
     n1 H24/c48/SL2/TP4, k=5 → n=2200, EV 41.4, mean 1.645, p5 −4.77, worst −7.80,
     maxDD −17.78;
  B1. «есть» n1 4sl: k=5 → EV 49.5, mean 1.921, p5 −3.80, worst −5.65, maxDD −13.23,
      n=1961, nw 5.45; k=8 → EV 43.2, mean 1.685, p5 −3.88, worst −6.22, maxDD −16.78,
      n=3378, nw 5.87 (пре-рег R2/R3, БЕЗ вес-капа);
  B2. контроль `8pct`+кап (ветка отозвана R4; контрольная строка отчёта):
      n1 k=8: mean 1.997, p5 −3.98, worst −5.10, maxDD −18.24, n=3172, EVg 49.7;
      IC 0.135 k=20: mean 4.131, p5 −0.99, worst −4.23, maxDD −9.00, n=10789 → FAIL
      (revoked: R3-числа 2.321 / worst −1.77);
  B3. **проходная точка**: IC 0.135, k=20, `4sl`, k_sl=2 → mean 4.399, p5 −0.02,
      worst −0.53, maxDD −7.34 → PASS (n=10406, EVg 74.1); k_sl=1.5 → 4.146/−0.96/
      −2.85/−8.16; k_sl=3 → 3.693/−0.03/−2.72/−8.17 (все PASS);
  B4. IC 0.117, k=20, `4sl` — вне прохода (worst −3.59/−5.23/−4.59 по TRIALS AMEND-1);
  C. фронтир IC→книга (`rank_ic` R2-метод: λ=0.05→IC 0.098, 0.075→0.117, 0.1→0.135,
     0.15→0.171, 0.2→0.204; книги k=8/20 `4sl`) — контекст для P4;
  D. nested vt (54 комбо, k=20, ATR `4sl`, k_sl=2): 3 хронологических train-фолда,
     квантиль волатильности PIT (только по данным ДО окна), рестарт портфеля на
     границе окна; выбор = argmax mean по фолдам; подтверждение на val vs atr-only;
     вердикт по пре-регу (vt адаптируется ⇔ val mean/p5/worst/maxDD все ≥ atr-only);
  E. **изоляция (не канон)**: те же ключевые строки с кап+пол ВЫКЛЮЧЕННЫМИ
     (monkeypatch-констант модуля) — доказывает, что разница модуля vs пре-рег чисел
     исходит только из мандатных кап+пол (механика v4 верна);
  V. **сверка**: каждая ожидаемая строка (пре-рег T-20261224-82/AMEND-1, ADR-0052,
     r4 §2/§3) vs измеренная — deltas + PASS/MISMATCH (без подгонки).

Детерминизм: без RNG, `kind="stable"`; payload = отчёт без generated_utc/elapsed_s,
SHA256. Канон==RERUN ×2: два независимых процесса с идентичным payload.

Запуск:  .\\scripts\\run.ps1 scripts\\diag\\surge_d0_20261224.py --out reports\\surge-d0-20261225-a
(второй процесс — `--out reports\\surge-d0-20261225-b`; сравнение payload-файлов = RERUN).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np
import pandas as pd

from nn_robot.signal import hg_hourly_judge as hj
from nn_robot.signal import hh_harvest_judge as hhj
import nn_robot.signal.surge_judge_v4 as s4mod
from nn_robot.signal.surge_judge_v4 import judge_hh_v4

ROOT = Path(__file__).resolve().parents[2]
TMP = ROOT / ".tmp"
DS = ROOT / "data/processed/datasets/df-h1-20261220"

# --- канонические константы (фиксация до вычислений) --------------------------
TRAIN_END = pd.Timestamp("2023-09-12 23:00")   # граница train (инвариант плана)
VAL_END = pd.Timestamp("2025-04-23 23:00")     # VAL_END (hg_portfolio_metrics)
FIRST_VAL_DAY = pd.Timestamp("2023-09-13")
VEC_E_KEY = "ew_mkt_ret_1h"                    # признак рынка для vt (агрегат слота)
ORACLE_TARGET = "ret_net_h24"                  # таргет для IC (R1-определение)
K_CANON = 5                                    # канон-строка parity
H_CANON, WALL_CANON = 24, 48
SL_ATR, K_SL_ATR, TP_WORK = 0.02, 2.0, "4sl"   # рабочая геометрия P0 (ADR-0052)
TP_8PCT = "8pct"                               # контрольная ветка (кап SL ≤ 4 %)
K_ATR_GRID = (5, 8, 20)
N_FOLDS = 3
VT_WINDOWS = (20, 60, 120)
VT_GAMMA = (0.5, 1.0)
VT_CLIP = (0.25, 0.4, 0.5)
VT_QMARK = (0.50, 0.75, 0.90)
VT_K = 20                                      # k для nested-выбора vt (ADR-0050)
FR_LAM = (0.05, 0.075, 0.10, 0.15, 0.20)

# --- ожидания (пре-рег T-20261224-82 + AMEND-1 + ADR-0052 + r4 §2/§3) ---------
# допуски сверки: pct-метрики ±0.03, EVg ±0.6, n ±1 % (rel), nw_free ±0.05
TOL_PCT = 0.03
TOL_EV = 0.6
TOL_N_REL = 0.01
TOL_NW = 0.05

EXPECTED = {
    "parity": {"n": 2200, "ev_gross_bp": 41.4, "mean_pct": 1.645, "p5_pct": -4.77,
               "worst_pct": -7.80, "maxdd_pct": -17.78},
    "exists_k5_4sl": {"n": 1961, "ev_gross_bp": 49.5, "mean_pct": 1.921, "p5_pct": -3.80,
                      "worst_pct": -5.65, "maxdd_pct": -13.23, "nw_free": 5.45},
    "exists_k8_4sl": {"n": 3378, "ev_gross_bp": 43.2, "mean_pct": 1.685, "p5_pct": -3.88,
                      "worst_pct": -6.22, "maxdd_pct": -16.78, "nw_free": 5.87},
    "ctl_k8_8pct": {"n": 3172, "ev_gross_bp": 49.7, "mean_pct": 1.997, "p5_pct": -3.98,
                    "worst_pct": -5.10, "maxdd_pct": -18.24},
    "ctl_k20_8pct": {"n": 10789, "ev_gross_bp": 68.2, "mean_pct": 4.131, "p5_pct": -0.99,
                     "worst_pct": -4.23, "maxdd_pct": -9.00},
    "pass_ksl2": {"n": 10406, "ev_gross_bp": 74.1, "mean_pct": 4.399, "p5_pct": -0.02,
                  "worst_pct": -0.53, "maxdd_pct": -7.34},
    "pass_ksl15": {"mean_pct": 4.146, "p5_pct": -0.96, "worst_pct": -2.85, "maxdd_pct": -8.16},
    "pass_ksl3": {"mean_pct": 3.693, "p5_pct": -0.03, "worst_pct": -2.72, "maxdd_pct": -8.17},
    "ic117_ksl15": {"worst_pct": -3.59},
    "ic117_ksl2": {"worst_pct": -5.23},
    "ic117_ksl3": {"worst_pct": -4.59},
}
# r4-диапазоны для IC 0.117 (B4)
IC117_RANGES = {"mean_pct": (3.23, 3.66), "p5_pct": (-1.28, -1.08),
                "maxdd_pct": (-15.62, -9.53)}
# revoked-ссылки R3/R4 (ветка 8pct, не канон)
REVOKED = {
    "n1_k8_8pct_noenforce": {"n": 3447, "ev_gross_bp": 52.3, "mean_pct": 2.321,
                             "p5_pct": -3.11, "worst_pct": -4.18, "maxdd_pct": -11.38},
    "ic135_k20_8pct_noenforce": {"n": 10888, "ev_gross_bp": 74.9, "mean_pct": 4.692,
                                 "p5_pct": 0.00, "worst_pct": -1.77, "maxdd_pct": -6.70},
}


# ---------------------------------------------------------------------------
# данные (immutable df-h1; та же панель/энтри/скор, что в R1–R4)
# ---------------------------------------------------------------------------

def _load_impl():
    h = pd.read_parquet(TMP / "hg_hourly_300.parquet")
    panel = hj.build_hourly_panels(h)
    ent = pd.read_parquet(TMP / "hg_hourly_entry_300.parquet")
    ep = hhj.build_entry_map(ent, delay_min=7)
    S = np.load(TMP / "hh_h2_n1_S_oof.npy")
    idx = pd.read_parquet(DS / "index.parquet")
    fn = json.loads((DS / "feature_names.json").read_text(encoding="utf-8"))
    tn = json.loads((DS / "target_names.json").read_text(encoding="utf-8"))
    X = np.memmap(DS / "features.raw", dtype="float32", mode="r", shape=(len(idx), len(fn)))
    Y = np.memmap(DS / "targets.raw", dtype="float32", mode="r", shape=(len(idx), len(tn)))
    fi = {k_: i for i, k_ in enumerate(fn)}
    ti = {k_: i for i, k_ in enumerate(tn)}
    n, m = panel.n, panel.m
    slot = idx["slot_row"].to_numpy()
    ncol = idx["name_col"].to_numpy()
    orc = np.full((n, m), np.nan)
    orc[slot, ncol] = np.asarray(Y[:, ti["rank_pct_h8"]], dtype=np.float64)
    ret24 = np.full((n, m), np.nan)
    ret24[slot, ncol] = np.asarray(Y[:, ti[ORACLE_TARGET]], dtype=np.float64)
    mk = np.full(n, np.nan, dtype=np.float32)
    tmp = np.full((n, m), np.nan, dtype=np.float32)
    tmp[slot, ncol] = np.asarray(X[:, fi[VEC_E_KEY]], dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN строки слота (нет признака рынка)
        mk = np.nanmean(tmp, axis=1)
    # ATR (канонический расчёт R3): TR/prev по собственным барам, rolling(20,8), f32
    C = np.asarray(panel.close)
    valid = np.asarray(panel.valid)
    atr = np.full((n, m), np.nan, dtype=np.float32)
    for c in range(m):
        si = np.flatnonzero(valid[:, c])
        if len(si) < 25:
            continue
        cl = C[si, c]
        prev = np.r_[cl[0], cl[:-1]]
        tr = np.maximum(np.asarray(panel.high)[si, c] - np.asarray(panel.low)[si, c],
                        np.maximum(np.abs(np.asarray(panel.high)[si, c] - prev),
                                   np.abs(np.asarray(panel.low)[si, c] - prev))) / prev
        atr[si, c] = pd.Series(tr).rolling(20, min_periods=8).mean().to_numpy()
    return panel, ep, S, idx, fn, tn, fi, ti, X, Y, orc, ret24, mk, atr


# ---------------------------------------------------------------------------
# вспомогательные (детерминированные)
# ---------------------------------------------------------------------------

def _zs(M):
    return (M - np.nanmean(M)) / np.nanstd(M)


def _xrank(M):
    """Per-row ранговый процентиль (R1/R2-определение; NaN остаются NaN)."""
    return pd.DataFrame(M).rank(axis=1, pct=True).to_numpy(dtype=np.float32)


def rank_ic(score, target, min_names=20):
    """Per-slot ранговый IC (R1-определение) vs target; NaN в score/таргете.
    R2-метод: DataFrame.rank(pct=True) — воспроизводит λ→IC (0.05→0.0983,
    0.075→0.1171, 0.1→0.1353, 0.2→0.204). (argsort-вариант давал мусор ~0.90.)"""
    rs = _xrank(score)
    rt = _xrank(target)
    ok = np.isfinite(rs) & np.isfinite(rt)
    nn = ok.sum(1)
    nz = np.maximum(nn, 1)
    x = np.where(ok, rs, 0).astype(np.float64)
    y = np.where(ok, rt, 0).astype(np.float64)
    dx = np.where(ok, x - (x.sum(1) / nz)[:, None], 0)
    dy = np.where(ok, y - (y.sum(1) / nz)[:, None], 0)
    v = (dx * dy).sum(1) / np.sqrt(np.maximum((dx * dx).sum(1) * (dy * dy).sum(1), 1e-12))
    good = (nn >= min_names) & ((dx * dx).sum(1) > 1e-9) & ((dy * dy).sum(1) > 1e-9)
    return round(float(np.nanmean(v[good])), 4)


def _book(result, k):
    """Детерминированный блок книги из HHJudgedResult (EVg/EVnet14/se/nw_free)."""
    mm = result.metrics
    rr = np.asarray([x["r"] for x in result.trade_geo]) if result.trade_geo \
        else np.asarray([t[0] for t in result.trades])
    n = len(rr)
    ev = float(np.mean(rr) * 1e4) if n else None
    sd = float(np.std(rr) * 1e4) if n > 1 else None
    se = float(sd / np.sqrt(n)) if (n and sd is not None) else None
    months = mm.get("months") or 0
    tpm = float(n / months) if months else None
    return {
        "n": int(n),
        "ev_gross_bp": round(ev, 1) if ev is not None else None,
        "ev_net14_bp": round(ev - 14.5, 1) if ev is not None else None,
        "se_bp": round(se, 2) if se is not None else None,
        "nw_free": round(tpm / k, 2) if tpm is not None else None,
        "trades_per_month": round(tpm, 2) if tpm is not None else None,
        "mean_pct": mm.get("monthly_mean_pct"),
        "std_pct": mm.get("monthly_std_pct"),
        "p5_pct": mm.get("monthly_p5_pct"),
        "worst_pct": mm.get("monthly_worst_pct"),
        "maxdd_pct": mm.get("max_drawdown_pct"),
        "cost_drag_pct": mm.get("cost_drag_pct_per_month"),
        "exit_mix": mm.get("exit_mix"),
    }


def _run_jv4(panel, S, ep, k, *, atr=None, k_sl=0.0, tp_rule="4sl", w_scale=None,
             risk_sum_cap=0.05, start=None):
    return judge_hh_v4(panel, S, entry_map=ep, signed=True, k=k, liq=True,
                       guards=True, warmup_days=60, sl=SL_ATR, tp_mult=4.0,
                       H=H_CANON, wall_cap=WALL_CANON, atr=atr, k_sl=k_sl,
                       sl_floor=SL_ATR, tp_rule=tp_rule,
                       risk_sum_cap=risk_sum_cap, w_scale=w_scale, start=start)


def _book_gate(b):
    """Гейт T-20261217-54 по книге (mean ≥ 3 ∧ p5 ≥ −3 ∧ worst ≥ −3 ∧ maxDD ≥ −10)."""
    if b is None or b["mean_pct"] is None:
        return False
    return (b["mean_pct"] >= 3.0 and b["p5_pct"] >= -3.0
            and b["worst_pct"] >= -3.0 and (b["maxdd_pct"] or 0.0) >= -10.0)


def _month_metrics_in(eq, hidx, d0, d1):
    """Метрики книги за [d0, d1] (по месячным доходам полной траектории)."""
    s = pd.Series(np.asarray(eq, dtype=float), index=hidx).dropna()
    if len(s) == 0:
        return None
    mr = s.resample("ME").last().pct_change().dropna()
    m = mr[(mr.index >= d0) & (mr.index <= d1)]
    if len(m) == 0:
        return None
    sl = s[(s.index >= d0) & (s.index <= d1)]
    dd = (sl / sl.cummax() - 1.0).min() if len(sl) else 0.0
    return {
        "months": int(len(m)),
        "mean_pct": round(float(m.mean() * 100), 3),
        "p5_pct": round(float(m.quantile(0.05) * 100), 2) if len(m) else None,
        "worst_pct": round(float(m.min() * 100), 2) if len(m) else None,
        "maxdd_pct": round(float(dd * 100), 2),
    }


def _vt_scale(mk, hidx, fold0_ts, W, gamma, clip, qm):
    """w_scale на всём диапазоне: квантиль волатильности — по данным ДО fold0_ts (PIT)."""
    v = pd.Series(mk).rolling(W, min_periods=max(10, W // 2)).std().to_numpy()
    pref = np.asarray(hidx < fold0_ts)
    q = float(np.nanquantile(v[pref], qm)) if pref.any() else np.nan
    s = np.where(np.isfinite(v) & (v > 0) & np.isfinite(q), np.power(q / v, gamma), 1.0)
    return np.clip(s, clip, 1.0)


# ---------------------------------------------------------------------------
# блоки
# ---------------------------------------------------------------------------

def block_a_parity(panel, ep, S):
    S64 = np.array(S, dtype=np.float64, copy=True)
    r2 = hhj.judge_hh(panel, S64, entry_map=ep, signed=True, k=K_CANON, liq=True,
                      guards=True, warmup_days=60, sl=SL_ATR, tp_mult=4.0,
                      H=H_CANON, wall_cap=WALL_CANON)
    r4 = judge_hh_v4(panel, S64, entry_map=ep, signed=True, k=K_CANON, liq=True,
                     guards=True, warmup_days=60, sl=SL_ATR, tp_mult=4.0,
                     H=H_CANON, wall_cap=WALL_CANON)
    tg = len(r2.trade_geo) == len(r4.trade_geo) and \
        all(a == b for a, b in zip(r2.trade_geo, r4.trade_geo))
    bits = {
        "metrics_equal": r2.metrics == r4.metrics,
        "eq_equal": bool(np.array_equal(r2.eq, r4.eq, equal_nan=True)),
        "trades_equal": r2.trades == r4.trades,
        "trade_geo_equal": bool(tg),
        "pos_counts_equal": bool(np.array_equal(r2.pos_counts, r4.pos_counts)),
        "costs_equal": bool(r2.costs == r4.costs),
        "audit_equal": r2.audit == r4.audit,
    }
    return {
        "parity_bit_equal": all(bits.values()),
        "checks": bits,
        "v2": _book(r2, K_CANON),
        "v4_atr_none": _book(r4, K_CANON),
    }


def block_b1_exists4sl(panel, ep, S, atr):
    out = {}
    out["n1_k5_4sl"] = _run_jv4(panel, np.array(S, dtype=np.float64, copy=True), ep, 5,
                                atr=atr, k_sl=K_SL_ATR, tp_rule=TP_WORK)
    out["n1_k8_4sl"] = _run_jv4(panel, np.array(S, dtype=np.float64, copy=True), ep, 8,
                                atr=atr, k_sl=K_SL_ATR, tp_rule=TP_WORK)
    return {k: _book(r, int(k.split("k")[1].split("_")[0])) for k, r in out.items()}


def block_b2_control8pct(panel, ep, S, atr, orc, ret24):
    zn = _zs(np.where(np.isfinite(S), S, np.nan))
    zo = _zs(np.where(np.isfinite(orc), orc, np.nan))
    S135 = np.where(np.isfinite(S) & np.isfinite(orc), zn + 0.1 * zo, np.nan)
    S117 = np.where(np.isfinite(S) & np.isfinite(orc), zn + 0.075 * zo, np.nan)
    r_k8 = _run_jv4(panel, np.array(S, dtype=np.float64, copy=True), ep, 8,
                    atr=atr, k_sl=K_SL_ATR, tp_rule=TP_8PCT)
    r_k20 = _run_jv4(panel, np.array(S135, dtype=np.float64, copy=True), ep, 20,
                     atr=atr, k_sl=K_SL_ATR, tp_rule=TP_8PCT)
    r_117 = _run_jv4(panel, np.array(S117, dtype=np.float64, copy=True), ep, 20,
                     atr=atr, k_sl=K_SL_ATR, tp_rule=TP_8PCT)
    return {
        "note": "ветка '8pct' ОТОЗВАНА (R4/AMEND-1): нарушение TP≥2·SL при SL_i>4 %; "
                "строки — контроль отчёта (кап SL_i≤4 %)",
        "n1_k8_8pct_cap": _book(r_k8, 8),
        "ic0135_k20_8pct_cap": _book(r_k20, 20),
        "ic0117_k20_8pct_cap": _book(r_117, 20),
        "revoked_ref": REVOKED,
    }


def block_b3_passing4sl(panel, ep, S, atr, orc):
    zn = _zs(np.where(np.isfinite(S), S, np.nan))
    zo = _zs(np.where(np.isfinite(orc), orc, np.nan))
    S135 = np.where(np.isfinite(S) & np.isfinite(orc), zn + 0.1 * zo, np.nan)
    out = {}
    for k_sl in (1.5, 2.0, 3.0):
        r = _run_jv4(panel, np.array(S135, dtype=np.float64, copy=True), ep, 20,
                     atr=atr, k_sl=k_sl, tp_rule=TP_WORK)
        b = _book(r, 20)
        out[f"k_sl{k_sl}"] = dict(book=b, gate_pass=_book_gate(b))
    return out


def block_b4_ic117_4sl(panel, ep, S, atr, orc):
    zn = _zs(np.where(np.isfinite(S), S, np.nan))
    zo = _zs(np.where(np.isfinite(orc), orc, np.nan))
    S117 = np.where(np.isfinite(S) & np.isfinite(orc), zn + 0.075 * zo, np.nan)
    out = {"ic": rank_ic(S117, _ret24_ref), "ranges_expected": IC117_RANGES}
    for k_sl in (1.5, 2.0, 3.0):
        r = _run_jv4(panel, np.array(S117, dtype=np.float64, copy=True), ep, 20,
                     atr=atr, k_sl=k_sl, tp_rule=TP_WORK)
        b = _book(r, 20)
        out[f"k_sl{k_sl}"] = dict(book=b, gate_pass=_book_gate(b))
    return out


_ret24_ref = None  # заполняется в main (для rank_ic в B4)


def block_c_frontier(panel, ep, S, atr, orc, ret24):
    zn = _zs(np.where(np.isfinite(S), S, np.nan))
    zo = _zs(np.where(np.isfinite(orc), orc, np.nan))
    out = []
    for lam in FR_LAM:
        Sb = np.where(np.isfinite(S) & np.isfinite(orc), zn + lam * zo, np.nan)
        ic = rank_ic(Sb, ret24)
        row = {"lambda": lam, "ic": ic}
        for k in (8, 20):
            r = _run_jv4(panel, np.array(Sb, dtype=np.float64, copy=True), ep, k,
                         atr=atr, k_sl=K_SL_ATR, tp_rule=TP_WORK)
            row[f"k{k}"] = _book(r, k)
        out.append(row)
    return out


def block_d_nested_vt(panel, ep, S, atr, mk):
    n = panel.n
    hidx = list(panel.hidx)
    day = np.asarray([pd.Timestamp(x) for x in panel.slot_day])
    train_days = sorted({pd.Timestamp(day[s]).normalize()
                         for s in range(n) if pd.Timestamp(day[s]) <= TRAIN_END})
    L = len(train_days)
    if L < 120:
        raise RuntimeError(f"train days < 120: {L}")
    b = np.array_split(np.asarray(train_days, dtype=object), N_FOLDS)
    folds = []
    for i, grp in enumerate(b):
        d0, d1 = pd.Timestamp(grp[0]), pd.Timestamp(grp[-1])
        folds.append({"i": i, "d0": d0, "d1": d1,
                      "n_days": int(len(grp)), "months_est": int(round(len(grp) / 21))})
    S64 = np.array(S, dtype=np.float64, copy=True)
    hidx_arr = np.asarray(panel.hidx)
    day_idx_codes = np.asarray(panel.day_idx)

    def start_slot(d0):
        return int(np.searchsorted(hidx_arr.astype("datetime64[ns]"),
                                   np.datetime64(d0), side="left"))

    def fold_eval(w_scale, d0):
        r = _run_jv4(panel, S64, ep, VT_K, atr=atr, k_sl=K_SL_ATR, tp_rule=TP_WORK,
                     w_scale=w_scale, start=start_slot(d0))
        return r.eq

    def folds_from_eq(eq):
        return {f["i"]: _month_metrics_in(eq, hidx_arr, f["d0"], f["d1"])
                for f in folds}

    base_folds = folds_from_eq(fold_eval(None, folds[0]["d0"]))
    grid = []
    for W in VT_WINDOWS:
        for gamma in VT_GAMMA:
            for clip in VT_CLIP:
                for qm in VT_QMARK:
                    per_fold = {}
                    means = []
                    for f in folds:
                        ws = _vt_scale(mk, hidx_arr, f["d0"], W, gamma, clip, qm)
                        eq = fold_eval(ws, f["d0"])
                        m = _month_metrics_in(eq, hidx_arr, f["d0"], f["d1"])
                        per_fold[f["i"]] = m
                        means.append(m["mean_pct"] if m else None)
                    valid_means = [x for x in means if x is not None]
                    grid.append({
                        "W": int(W), "gamma": float(gamma), "clip": float(clip),
                        "q": float(qm),
                        "fold_mean_avg_pct": round(float(np.mean(valid_means)), 3)
                        if valid_means else None,
                        "per_fold": {str(k): v for k, v in per_fold.items()},
                    })
    valid = [c for c in grid if c["fold_mean_avg_pct"] is not None]
    order = sorted(range(len(valid)), key=lambda i: (
        -valid[i]["fold_mean_avg_pct"], valid[i]["W"], valid[i]["gamma"],
        valid[i]["clip"], valid[i]["q"]))
    chosen = valid[order[0]] if order else None
    if chosen is not None:
        ws_chosen = _vt_scale(mk, hidx_arr, FIRST_VAL_DAY, chosen["W"], chosen["gamma"],
                              chosen["clip"], chosen["q"])
        eq_vt = fold_eval(ws_chosen, FIRST_VAL_DAY)
        eq_none = fold_eval(None, FIRST_VAL_DAY)
        v_vt = _month_metrics_in(eq_vt, hidx_arr, FIRST_VAL_DAY, VAL_END)
        v_none = _month_metrics_in(eq_none, hidx_arr, FIRST_VAL_DAY, VAL_END)
        keys = ("mean_pct", "p5_pct", "worst_pct", "maxdd_pct")
        better = all(v_vt[k] is not None and v_none[k] is not None
                     and v_vt[k] >= v_none[k] for k in keys)
    else:
        v_vt = v_none = None
        better = False

    def _rs(v):
        return v.isoformat() if isinstance(v, pd.Timestamp) else v
    return {
        "folds": [{k: _rs(v) for k, v in f.items()} for f in folds],
        "base_no_vt_per_fold": {str(k): v for k, v in base_folds.items()},
        "grid_n": int(len(grid)),
        "grid_valid_n": int(len(valid)),
        "chosen": chosen,
        "val_confirmation": {
            "atr_only": v_none,
            "atr_plus_vt": v_vt,
            "adopt_vt_option": bool(better),
            "rule_better": "val mean/p5/worst/maxDD >= atr-only (все 4)",
        },
        "verdict": "vt_adopted" if better else "vt_option_rejected",
    }


def block_e_isolate(panel, ep, S, atr):
    """НЕ канон: ключевые строки с кап+пол ВЫКЛЮЧЕННЫМИ (механика == R4-инструмент).
    Доказывает: разница vs пре-рег чисел — только от мандатных кап/пол (ADR-0052/0050)."""
    cap0, floor0 = s4mod.RISK_F_CAP, s4mod.RISK_F_FLOOR
    s4mod.RISK_F_CAP = 1e9
    s4mod.RISK_F_FLOOR = 0.0
    try:
        out = {}
        b = _run_jv4(panel, np.array(S, dtype=np.float64, copy=True), ep, 8,
                     atr=atr, k_sl=K_SL_ATR, tp_rule=TP_WORK)
        out["n1_k8_4sl_no_capfloor"] = _book(b, 8)
        zn = _zs(np.where(np.isfinite(S), S, np.nan))
        zo = _zs(np.where(np.isfinite(_orc_ref), _orc_ref, np.nan))
        S135 = np.where(np.isfinite(S) & np.isfinite(_orc_ref), zn + 0.1 * zo, np.nan)
        b = _run_jv4(panel, np.array(S135, dtype=np.float64, copy=True), ep, 20,
                     atr=atr, k_sl=K_SL_ATR, tp_rule=TP_WORK)
        out["ic0135_k20_4sl_no_capfloor"] = _book(b, 20)
        return out
    finally:
        s4mod.RISK_F_CAP = cap0
        s4mod.RISK_F_FLOOR = floor0


_orc_ref = None  # заполняется в main (для изоляции E)


def _cmp_row(key_expected, measured, extra=None):
    """Сверка одной строки: {ключ: (expected, measured, delta, pass)}."""
    checks = {}
    ok_all = True
    for kk, ev in key_expected.items():
        mv = measured.get(kk)
        if mv is None:
            checks[kk] = {"expected": ev, "measured": None, "delta": None, "pass": False}
            ok_all = False
            continue
        if kk == "n":
            lo = ev * (1 - TOL_N_REL)
            hi = ev * (1 + TOL_N_REL)
            ok = lo <= mv <= hi
        elif kk in ("mean_pct", "p5_pct", "worst_pct", "maxdd_pct"):
            ok = abs(mv - ev) <= TOL_PCT
        elif kk == "ev_gross_bp":
            ok = abs(mv - ev) <= TOL_EV
        elif kk == "nw_free":
            ok = abs(mv - ev) <= TOL_NW
        else:
            ok = mv == ev
        checks[kk] = {"expected": ev, "measured": mv,
                      "delta": round(float(mv - ev), 3), "pass": bool(ok)}
        ok_all = ok_all and ok
    return {"status": "PASS" if ok_all else "MISMATCH", "checks": checks}


def _verify(measured):
    """Сверка всех ожидаемых строк (без подгонки)."""
    vmsg = {}

    def add(name, book_key_map):
        pass

    rows = {}
    rows["parity"] = _cmp_row(EXPECTED["parity"], measured["A_parity"]["v4_atr_none"])
    b1 = measured["B1_exists_4sl"]
    rows["exists_k5_4sl"] = _cmp_row(EXPECTED["exists_k5_4sl"], b1["n1_k5_4sl"])
    rows["exists_k8_4sl"] = _cmp_row(EXPECTED["exists_k8_4sl"], b1["n1_k8_4sl"])
    b2 = measured["B2_control_8pct"]
    rows["ctl_k8_8pct"] = _cmp_row(EXPECTED["ctl_k8_8pct"], b2["n1_k8_8pct_cap"])
    rows["ctl_k20_8pct"] = _cmp_row(EXPECTED["ctl_k20_8pct"], b2["ic0135_k20_8pct_cap"])
    b3 = measured["B3_passing_4sl"]
    rows["pass_ksl2"] = _cmp_row(EXPECTED["pass_ksl2"], b3["k_sl2.0"]["book"])
    rows["pass_ksl15"] = _cmp_row(EXPECTED["pass_ksl15"], b3["k_sl1.5"]["book"])
    rows["pass_ksl3"] = _cmp_row(EXPECTED["pass_ksl3"], b3["k_sl3.0"]["book"])
    b4 = measured["B4_ic117_4sl"]
    rows["ic117_ksl15"] = _cmp_row(EXPECTED["ic117_ksl15"], b4["k_sl1.5"]["book"])
    rows["ic117_ksl2"] = _cmp_row(EXPECTED["ic117_ksl2"], b4["k_sl2.0"]["book"])
    rows["ic117_ksl3"] = _cmp_row(EXPECTED["ic117_ksl3"], b4["k_sl3.0"]["book"])
    # IC 0.117 диапазонные метрики (r4): только mean/p5/maxDD в диапазоне
    ic117_range = {}
    for kk, (lo, hi) in IC117_RANGES.items():
        mv = b4["k_sl2.0"]["book"][kk]
        ic117_range[kk] = {"expected_range": [lo, hi], "measured": mv,
                           "in_range": bool(mv is not None and lo <= mv <= hi)}
    iso = measured.get("E_isolate", {})
    iso_note = {}
    if iso.get("n1_k8_4sl_no_capfloor"):
        iso_note["n1_k8_4sl"] = _cmp_row(EXPECTED["exists_k8_4sl"],
                                         iso["n1_k8_4sl_no_capfloor"])
    if iso.get("ic0135_k20_4sl_no_capfloor"):
        iso_note["ic0135_k20_4sl"] = _cmp_row(EXPECTED["pass_ksl2"],
                                              iso["ic0135_k20_4sl_no_capfloor"])
    verdicts = {k: v["status"] for k, v in rows.items()}
    all_pass = all(s == "PASS" for s in verdicts.values())
    range_in_range = all(v["in_range"] for v in ic117_range.values())
    return {
        "tolerance": {"pct": TOL_PCT, "ev": TOL_EV, "n_rel": TOL_N_REL, "nw": TOL_NW},
        "rows": rows,
        "ic117_range": ic117_range,
        "ic117_range_all_in": bool(range_in_range),
        "isolate_reference": iso_note,
        "summary_rows": {k: v["status"] for k, v in rows.items()},
        "overall": "ALL PASS" if all_pass else "HAS MISMATCH",
        "mismatch_rows": [k for k, v in rows.items() if v["status"] == "MISMATCH"],
    }


# ---------------------------------------------------------------------------
# сборка отчёта
# ---------------------------------------------------------------------------

def main() -> int:
    global _ret24_ref, _orc_ref
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/surge-d0-20261225-a"))
    args = ap.parse_args()
    out_stem = Path(args.out)
    t0 = time.time()
    panel, ep, S, idx, fn, tn, fi, ti, X, Y, orc, ret24, mk, atr = _load()
    _ret24_ref = ret24
    _orc_ref = orc
    A = block_a_parity(panel, ep, S)
    B1 = block_b1_exists4sl(panel, ep, S, atr)
    B2 = block_b2_control8pct(panel, ep, S, atr, orc, ret24)
    B3 = block_b3_passing4sl(panel, ep, S, atr, orc)
    B4 = block_b4_ic117_4sl(panel, ep, S, atr, orc)
    C = block_c_frontier(panel, ep, S, atr, orc, ret24)
    D = block_d_nested_vt(panel, ep, S, atr, mk)
    E = block_e_isolate(panel, ep, S, atr)
    V = _verify({"A_parity": A, "B1_exists_4sl": B1, "B2_control_8pct": B2,
                 "B3_passing_4sl": B3, "B4_ic117_4sl": B4, "E_isolate": E})
    trivial = {
        "n": int(panel.n), "m": int(panel.m),
        "n_valid_bars": int(np.asarray(panel.valid).sum()),
        "train_end": str(TRAIN_END.date()), "val_end": str(VAL_END.date()),
        "n_test_in_aggregates": int(sum(
            1 for d0 in set(panel.slot_day) if pd.Timestamp(d0) > VAL_END)),
    }
    report = {
        "plan": "PLAN-20261224v", "wave": "P0", "trial": "T-20261224-82",
        "amend": "AMEND-1 (ADR-0052/0050)",
        "generated_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "input_sha": {},
        "params": {
            "k_canon": K_CANON, "H": H_CANON, "wall_cap": WALL_CANON,
            "sl": SL_ATR, "k_sl_atr": K_SL_ATR, "tp_work": TP_WORK,
            "risk_sum_cap": 0.05, "risk_f_cap": 0.015, "risk_f_floor": 0.001,
            "cost_bp_side": 7.25, "vt_k": VT_K, "vt_folds": N_FOLDS,
        },
        "trivial": trivial,
        "A_parity": A,
        "B1_exists_4sl": B1,
        "B2_control_8pct": B2,
        "B3_passing_4sl": B3,
        "B4_ic117_4sl": B4,
        "C_frontier": C,
        "D_nested_vt": D,
        "E_isolate_reference": E,
        "V_verification": V,
    }
    payload_keys = [k for k in report if k not in ("generated_utc", "elapsed_s")]
    payload = {k: report[k] for k in payload_keys}
    payload_sha = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    report["payload_sha256"] = payload_sha
    (out_stem.parent / f"{out_stem.name}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_stem.parent / f"{out_stem.name}.payload.json").write_text(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(json.dumps({
        "payload_sha256": payload_sha,
        "A_parity_equal": A["parity_bit_equal"],
        "B1_k5": B1["n1_k5_4sl"], "B1_k8": B1["n1_k8_4sl"],
        "B3_ksl2": B3["k_sl2.0"]["book"],
        "D_verdict": D["verdict"],
        "V_overall": V["overall"], "V_mismatch": V["mismatch_rows"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# --- кэш загрузки (5.3 с/вызов -> один раз на процесс; данные read-only) ---
from functools import lru_cache as _lru_cache  # noqa: E402


@_lru_cache(maxsize=1)
def _load():
    """Кэшированная обёртка ``_load_impl`` (последовательные вызовы из тестов)."""
    return _load_impl()
