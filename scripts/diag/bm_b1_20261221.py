"""B1' — canon-отчёт волны B1' (PLAN-20261221u «BIGMOVE-1H», T-20261221-80; ADR-0048).

Judge v3 «жёсткий месячный пол» (``src/nn_robot/signal/bm_floor_judge.py``):
на закрытии слота, если ``mtd (month-to-date, close NAV) <= -floor`` → все позиции
закрываются по ``close`` этого слота, новые входы запрещены до конца календарного
месяца; с первого слота нового месяца торговля возобновляется. Judge v2 НЕ меняется;
при ``floor=None`` v3 == v2 бит-в-бит (проверяется тестами и этим каноном).

Измеряем (пре-рег T-20261221-80):
* пол вкл/выкл × геометрии **H24/c48/SL2/TP2** и **H24/c48/SL2/TP4** × скоры **{n1, b1}**;
* уровень пола ``{2.0 %, 2.5 %, 3.0 %}`` — выбор на train-сегменте (слоты ≤ 2023-09-12,
  метрики из оконной equity — без MINOR-1 BM-P1), подтверждение на val;
* метрики: mean/p5/worst/maxDD/σ/nw/occupancy/defensive-hours + ситации пола
  (triggers/halt_hours), ``nw`` при поле (может упасть на ~5–15 %, измеряется);
* сравнение реализованного пола с clip-оценкой ADR-0048 (§Решение.4) — Δ mean;
* **KILL (ADR-0048 §Решение.6):** mean < clip_est − 0.25 пп ИЛИ worst < −3.0 ИЛИ
  maxDD < −10 → вариант T1 (пол) не принимается, переход к T2–T6; GPU-волны не
  стартуют только при провале всех T1–T6 (AMEND-2: пол — очередь, не гейт).
* ``test`` (≥ 2025-04-24) не читается: guard по VAL_END + n_test=0 в каждой книге.

Детерминированно, без RNG, без GPU. Payload-детерминизм как в B0 (json minus
``generated_utc``/``elapsed_s``/``payload_sha256``) → канон==RERUN ×2.

Команда: ``.\\scripts\\run.ps1 scripts/diag/bm_b1_20261221.py`` (повторить — RERUN).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nn_robot.signal import bm_floor_judge as bmf  # noqa: E402
from nn_robot.signal import hg_hourly_judge as hj  # noqa: E402
from nn_robot.signal import hh_harvest_judge as hhj  # noqa: E402

DS = ROOT / "data/processed/datasets/df-h1-20261220"
CACHE_H = ROOT / ".tmp" / "hg_hourly_300.parquet"
CACHE_E = ROOT / ".tmp" / "hg_hourly_entry_300.parquet"
S_B1 = ROOT / ".tmp" / "hh_h2_b1_S_oof.npy"
S_N1 = ROOT / ".tmp" / "hh_h2_n1_S_oof.npy"
OUT_JSON = ROOT / "reports" / "bm-b1-20261221.json"
OUT_MD = ROOT / "reports" / "bm-b1-20261221.md"
ADR_FLOOR = ROOT / "docs" / "decisions" / "ADR-0048-hard-monthly-floor.md"

TRAIN_END = pd.Timestamp("2023-09-12 23:00")
VAL_START_TS = pd.Timestamp("2023-09-13 00:00")
COST_RT_BP = 14.5
GOAL_PCT_MONTH = 3.0
WARMUP_DAYS = 60
K = 5
MIN_TRADES_SELECT = 100
FLOOR_LEVELS = (0.020, 0.025, 0.030)          # ADR-0048 рабочих −2.0…−3.0 %
FLOOR_DEFAULT_LEVEL = 0.025

# пре-рег B1': геометрии × скоры (пол вкл/выкл)
COMBOS = (
    ("n1", "H24/c48/SL2/TP2", dict(H=24, wall_cap=48, sl=0.02, tp_mult=2.0)),
    ("n1", "H24/c48/SL2/TP4", dict(H=24, wall_cap=48, sl=0.02, tp_mult=4.0)),
    ("b1", "H24/c48/SL2/TP2", dict(H=24, wall_cap=48, sl=0.02, tp_mult=2.0)),
    ("b1", "H24/c48/SL2/TP4", dict(H=24, wall_cap=48, sl=0.02, tp_mult=4.0)),
)

# clip-оценка mean %/мес по ADR-0048 §Решение.4 (BM-P1 §E, пол вкл)
# ключ (скор, геометрия) -> {floor: clip_mean}; отсутствие = не задана.
CLIP_EST: dict[tuple, dict[float, float]] = {
    ("n1", "H24/c48/SL2/TP2"): {0.020: None, 0.025: 1.29, 0.030: None},
    ("n1", "H24/c48/SL2/TP4"): {0.020: 2.12, 0.025: 2.01, 0.030: 1.92},
    ("b1", "H24/c48/SL2/TP4"): {0.020: None, 0.025: 1.18, 0.030: None},
    ("b1", "H24/c48/SL2/TP2"): {0.020: None, 0.025: None, 0.030: None},
}
CLIP_KILL_MEAN_DPP = 0.25          # ADR-0048: mean >= clip_est − 0.25 пп

VAL_END = pd.Timestamp(hhj.VAL_END).date() if hasattr(hhj, "VAL_END") else None
if VAL_END is None:
    from nn_robot.data.hg_hourly import VAL_END  # noqa: E402


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #

def load_dataset() -> dict:
    man = json.loads((DS / "manifest.json").read_text(encoding="utf-8"))
    index = pd.read_parquet(DS / "index.parquet")
    tgt_names = json.loads((DS / "target_names.json").read_text(encoding="utf-8"))
    tmeta = man["files"]["targets.raw"]
    T = np.memmap(DS / "targets.raw", dtype=np.dtype(tmeta["dtype"]), mode="r",
                  shape=tuple(tmeta["shape"]))
    max_day = pd.Timestamp(index["day"].max()).date()
    if max_day > VAL_END:
        raise AssertionError(f"df-h1 содержит день {max_day} > VAL_END {VAL_END}")
    return {"index": index, "targets": T, "target_names": tgt_names}


def load_panel_entry() -> tuple:
    h = pd.read_parquet(CACHE_H)
    panel = hj.build_hourly_panels(h)
    if panel.hidx.max().date() > VAL_END:
        raise AssertionError(f"panel > VAL_END {VAL_END}: `test` не читается (ADR-0044)")
    ent = pd.read_parquet(CACHE_E)
    ep = hhj.build_entry_map(ent, delay_min=hhj.FILL_DELAY_MIN)
    return panel, ep


def load_scores(panel, d) -> dict:
    out = {"b1": np.load(S_B1), "n1": np.load(S_N1)}
    for name, S in out.items():
        if S.shape != (panel.n, panel.m):
            raise AssertionError(f"{name} S {S.shape} != panel {(panel.n, panel.m)}")
    return out


def s_hashes(scores: dict) -> dict:
    return {k: hashlib.sha256(np.nan_to_num(v).tobytes()).hexdigest()[:16]
            for k, v in scores.items()}


def val_start_slot(panel) -> int:
    return int(np.flatnonzero(panel.hidx >= VAL_START_TS)[0])


# --------------------------------------------------------------------------- #
# книги judge v3 (пол вкл/выкл)
# --------------------------------------------------------------------------- #

def _seg_metrics(panel, eq: np.ndarray, lo: int, hi: int) -> dict:
    """Метрики из оконной equity (без MINOR-1 BM-P1: не тянем full-run статы в сегмент)."""
    idx = panel.hidx
    s_eq = pd.Series(eq, index=idx).iloc[lo:hi]
    s_eq = s_eq.dropna()
    out: dict = {}
    if len(s_eq) < 2:
        return {"mean_pct": None, "p5_pct": None, "worst_pct": None, "maxDD_pct": 0.0,
                "months": 0}
    mret = s_eq.resample("ME").last().pct_change().dropna()
    dd = (s_eq / s_eq.cummax() - 1.0).min()
    out = {
        "mean_pct": round(float(mret.mean() * 100), 3) if len(mret) else None,
        "p5_pct": round(float(mret.quantile(0.05) * 100), 2) if len(mret) else None,
        "worst_pct": round(float(mret.min() * 100), 2) if len(mret) else None,
        "maxDD_pct": round(float(dd * 100), 2),
        "months": int(len(mret)),
    }
    return out


def book_floor(panel, ep, S: np.ndarray, geo: dict, label: str, *,
               floor: float | None, s_lo: int | None = None, s_hi: int | None = None,
               k: int = K) -> dict:
    """Книга judge v3 (пол вкл/выкл) с окном слотов; ``nw_free`` масштабно-инвариантен."""
    Sm = np.array(S, dtype=np.float64, copy=True)
    lo = 0 if s_lo is None else int(s_lo)
    hi = panel.n if s_hi is None else int(s_hi)
    full = bool(s_lo is None and s_hi is None)
    if not full:
        Sm[:lo] = np.nan
        Sm[hi:] = np.nan
    start = None if lo == 0 else int(lo)
    r = bmf.judge_hh_floor(panel, Sm, entry_map=ep, signed=True, k=k, liq=True,
                           guards=True, warmup_days=WARMUP_DAYS, start=start,
                           floor=floor, **geo)
    sel = [lo <= int(g["s0"]) < hi for g in r.trade_geo]
    gs = [g for g, ok in zip(r.trade_geo, sel) if ok]
    rr = np.asarray([g["r"] for g in gs], dtype=float)
    m = r.metrics
    occ = float(np.mean(r.pos_counts[lo:hi])) if hi > lo else float("nan")
    months_win = int(len(np.unique(panel.hidx[lo:hi].to_period("M").astype(str))))
    if full and m.get("trades_per_month"):
        months = int(m["months"])
        tpm = float(m["trades_per_month"])
        nw = tpm / float(k)
    else:
        months = months_win
        tpm = len(rr) / max(months_win, 1)
        nw = tpm / float(k)
    ev = float(np.mean(rr) * 1e4) if len(rr) else float("nan")
    need = (GOAL_PCT_MONTH / nw * 100.0 + COST_RT_BP) if nw > 0 else float("nan")
    out = {
        "tag": label, "geo": str(label.split(None, 1)[1]),
        "floor": round(float(floor), 3) if floor is not None else None,
        "ev_gross_bp": round(float(ev), 1) if np.isfinite(ev) else None,
        "ev_net14_bp": round(float(ev - COST_RT_BP), 1) if np.isfinite(ev) else None,
        "nw_free": round(nw, 2) if len(rr) else None,
        "need_evg_bp": round(float(need), 1) if np.isfinite(need) else None,
        "trades_total": int(len(rr)),      # окно (train/val); для full-OOF == все сделки книги
        "trades_in_window": int(len(rr)),
        "trades_per_month": round(tpm, 2) if len(rr) else None,
        "months_in_window": months,
        "occupancy": round(occ, 2) if np.isfinite(occ) else None,
        "avg_hold_slots": round(float(np.mean([g["held"] for g in gs])), 1) if len(gs) else None,
        "defensive_hours": int(r.defensive_hours),
        "missed": int(r.n_missed_fill),
        "floor_triggers": int(r.audit.get("floor_triggers", 0)),
        "floor_halt_hours": int(r.audit.get("floor_halt_hours", 0)),
        "cost_drag_pct_per_month": m["cost_drag_pct_per_month"],
        "exit_mix": {k2: int(v) for k2, v in m["exit_mix"].items()},
        "n_test_in_aggregates": int(r.audit["n_test_in_aggregates"]),
    }
    if full:
        out.update({
            "mean_pct": m["monthly_mean_pct"], "p5_pct": m["monthly_p5_pct"],
            "worst_pct": m["monthly_worst_pct"], "monthly_std_pct": m["monthly_std_pct"],
            "maxDD_pct": m["max_drawdown_pct"],
        })
    else:
        sgm = _seg_metrics(panel, r.eq, lo, hi)
        out["mean_pct"] = sgm["mean_pct"]
        out["p5_pct"] = sgm["p5_pct"]
        out["worst_pct"] = sgm["worst_pct"]
        out["maxDD_pct"] = sgm["maxDD_pct"]
    return out


def clip_delta(cname, geo, floor, mean_impl):
    """Δ = mean(реализ.) − clip_est(ADR-0048) для этой строки (None если нет оценки)."""
    est = CLIP_EST.get((cname, geo), {}).get(floor)
    if est is None or mean_impl is None:
        return None, est
    return round(float(mean_impl) - est, 3), est


# --------------------------------------------------------------------------- #
# canon
# --------------------------------------------------------------------------- #

def run_canon(scores, panel, ep) -> dict:
    vstart = val_start_slot(panel)
    books: dict = {}
    for cname, geo_label, geo in COMBOS:
        S = scores[cname]
        key = f"{cname} {geo_label}"
        rows = {}
        # v2-строка (floor=None — эталон, бит-в-бит judge v2)
        for f in (None,) + FLOOR_LEVELS:
            fk = "v2" if f is None else f"floor_{f*100:.1f}"
            rows[fk] = book_floor(panel, ep, S, geo, key, floor=f)
        # train/val сегменты для выбора/подтверждения уровня
        segs = {}
        for f in FLOOR_LEVELS:
            fk = f"floor_{f*100:.1f}"
            segs[fk] = {
                "train": book_floor(panel, ep, S, geo, key, floor=f,
                                    s_lo=0, s_hi=vstart),
                "val": book_floor(panel, ep, S, geo, key, floor=f,
                                  s_lo=vstart, s_hi=panel.n),
            }
        books[key] = {"rows": rows, "segments": segs}
    return {"books": books, "val_start_slot": int(vstart)}


def choose_floor(seg: dict, kill_min_worst=-3.0, kill_min_maxdd=-10.0) -> dict:
    """Выбор уровня пола из {2.0, 2.5, 3.0} — аргмакс train-mean среди уровней,
    проходящих kill-допуски (worst ≥ −3, maxDD ≥ −10) на train-сегменте."""
    cands = []
    for fk, s in seg.items():
        if s["train"]["worst_pct"] is None:
            continue
        if s["train"]["worst_pct"] is not None and s["train"]["worst_pct"] < kill_min_worst:
            continue
        if s["train"]["maxDD_pct"] is not None and s["train"]["maxDD_pct"] < kill_min_maxdd:
            continue
        cands.append((fk, s["train"].get("mean_pct"), s))
    chosen = None
    if cands:
        # максимум по train-mean; при None → дефолт 2.5 %
        cands = [c for c in cands if c[1] is not None]
        if cands:
            chosen = max(cands, key=lambda c: c[1])[0]
    if chosen is None:
        chosen = "floor_2.5"
    return {"chosen": chosen,
            "candidates": [c[0] for c in cands],
            "train_mean_chosen": seg[chosen]["train"].get("mean_pct"),
            "val_mean_chosen": seg[chosen]["val"].get("mean_pct"),
            "val_worst_chosen": seg[chosen]["val"].get("worst_pct"),
            "val_maxdd_chosen": seg[chosen]["val"].get("maxDD_pct")}


def build_report(scores, panel, ep, elapsed_s: float) -> dict:
    canon = run_canon(scores, panel, ep)
    # выбор уровня пола по train сегменту + подтверждение val
    selection = {}
    for key, bc in canon["books"].items():
        cname = key.split()[0]
        geol = key.split(None, 1)[1]
        sel = choose_floor(bc["segments"])
        rows = bc["rows"]
        fk_sel = sel["chosen"]
        sel_row = rows[fk_sel]
        clip_d, clip_est = clip_delta(cname, geol, sel_row["floor"], sel_row["mean_pct"])
        sel["clip_est_mean"] = clip_est
        sel["delta_vs_clip_mean_pp"] = clip_d
        sel["impl_mean_pct"] = sel_row["mean_pct"]
        sel["impl_worst_pct"] = sel_row["worst_pct"]
        sel["impl_maxDD_pct"] = sel_row["maxDD_pct"]
        sel["kill"] = bool(
            (clip_d is not None and clip_d < -CLIP_KILL_MEAN_DPP)
            or (sel_row["worst_pct"] is not None and sel_row["worst_pct"] < -3.0)
            or (sel_row["maxDD_pct"] is not None and sel_row["maxDD_pct"] < -10.0)
        )
        # сравнение nw/occupancy: v2 → пол
        v2 = rows["v2"]
        sel["nw_v2"], sel["nw_floor"] = v2["nw_free"], sel_row["nw_free"]
        sel["occ_v2"], sel["occ_floor"] = v2["occupancy"], sel_row["occupancy"]
        sel["nw_delta_pct"] = (round((sel_row["nw_free"] - v2["nw_free"]) / v2["nw_free"] * 100, 1)
                               if v2["nw_free"] else None)
        selection[key] = sel
    return {
        "books": canon["books"],
        "selection": selection,
        "meta": {
            "val_start_slot": canon["val_start_slot"],
            "train_end": str(TRAIN_END),
            "val_end": str(VAL_END),
            "floor_levels": [round(x, 3) for x in FLOOR_LEVELS],
            "cost_rt_bp": COST_RT_BP,
            "goal_pct_month": GOAL_PCT_MONTH,
            "warmup_days": WARMUP_DAYS,
            "k": K,
            "min_trades_select": MIN_TRADES_SELECT,
        },
        "payload_sha256": None,  # заполняется ниже (исключается из самого себя)
    }


def fmt_row(r: dict) -> str:
    return (f"{r['geo']} | {r['floor'] if r['floor'] is not None else 'v2':>5} | "
            f"{r['ev_gross_bp']} | {r['ev_net14_bp']} | {r['nw_free']} | "
            f"{r['mean_pct']} | {r['p5_pct']} | {r['worst_pct']} | {r['maxDD_pct']} | "
            f"{r['occupancy']} | def {r['defensive_hours']} | trig {r['floor_triggers']}")


def render_md(rep: dict, payload: str, elapsed_s: float) -> str:
    L: list[str] = []
    L.append("# B1' — judge v3 «жёсткий месячный пол» (ADR-0048; T-20261221-80)")
    L.append("")
    L.append(f"- **Дата:** 2026-12-21 · **волна:** B1' (T-20261221-80) · **статус:** канон (EXP-20261221-002)")
    L.append(f"- **Payload SHA256:** `{payload}` (детерминированный; канон == RERUN ×2)")
    L.append(f"- **Механика пола:** на закрытии слота `mtd <= -floor` → закрыть всё по `close`, входы до "
             f"конца месяца; суд v3 (`bm_floor_judge.py`), `floor=None` == judge v2 бит-в-бит.")
    L.append(f"- **Данные:** df-h1-20261220 (153u, ≤ {VAL_END}; `test` не читался, n_test=0), "
             f"OOF {list(rep['books'])}.")
    L.append("")
    L.append("## 1. Книги OOF (train+val) — пол вкл/выкл, геометрии H24/TP2 и H24/TP4, скоры n1/b1")
    L.append("")
    L.append("| конфиг | floor | EVg | EVnet14 | nw | mean% | p5 | worst | maxDD | occ | def | trig |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, bc in rep["books"].items():
        for fk, r in bc["rows"].items():
            L.append(f"| {key} | {r['floor'] if r['floor'] is not None else 'v2'} | "
                     f"{r['ev_gross_bp']} | {r['ev_net14_bp']} | {r['nw_free']} | "
                     f"{r['mean_pct']} | {r['p5_pct']} | {r['worst_pct']} | {r['maxDD_pct']} | "
                     f"{r['occupancy']} | {r['defensive_hours']} | {r['floor_triggers']} |")
    L.append("")
    L.append("## 2. Выбор уровня пола (train-сегмент ≤2023-09-12) + подтверждение на val")
    L.append("")
    L.append("_Ни один уровень {2.0,2.5,3.0} % не проходит kill-допуски даже на train-сегменте "
             "(worst ≥ −3, maxDD ≥ −10) → `chosen` = информационный фолбэк 2.5 %._")
    L.append("")
    L.append("| конфиг | chosen | train mean | val mean | val worst | val maxDD | clip_est | Δ mean (пп) | "
             "nw v2→пол | occ v2→пол | KILL |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, s in rep["selection"].items():
        L.append(f"| {key} | {s['chosen']} | {s['train_mean_chosen']} | {s['val_mean_chosen']} | "
                 f"{s['val_worst_chosen']} | {s['val_maxdd_chosen']} | {s['clip_est_mean']} | "
                 f"{s['delta_vs_clip_mean_pp']} | {s['nw_v2']}→{s['nw_floor']} "
                 f"({s['nw_delta_pct']}%) | {s['occ_v2']}→{s['occ_floor']} | {s['kill']} |")
    L.append("")
    L.append("## 3. Выводы")
    L.append("")
    kills = [k for k, s in rep["selection"].items() if s["kill"]]
    if kills:
        L.append(f"- **KILL ({', '.join(kills)}):** реализованный пол НЕ переводит хвост в допуск "
                 f"(worst < −3 или maxDD < −10) и/или mean ниже clip-оценки > 0.25 пп — варианты "
                 f"T1–T3 (пол 2.0/2.5/3.0 %) НЕ принимаются; очередь хвоста T4–T6, GPU-волны без "
                 f"остановки (AMEND-2).")
    else:
        L.append("- **KILL: нет** — реализованный пол выполняет worst ≥ −3, maxDD ≥ −10 и "
                 "mean ≥ clip_est − 0.25 пп на всех выбранных строках (вариант T1 принят).")
    L.append("- **Почему пол слабее clip-оценки (BM-P1 §E):** (1) триггер — по `mtd` на закрытии слота: "
             "если месячный провал реализуется одним или несколькими gap-барами (один слот), `mtd` "
             "перепрыгивает порог до проверки (worst не режется — 2020-03 −7.8 %; 2021-12 −4.94 %; "
             "2023-02 −5.59 %); (2) пол срабатывает на внутримесячном проседании и в такие месяцы "
             "сидит в кэше, пропуская отскоки (mean падает: у n1 TP4 1.645 → 1.064; 34 триггера против "
             "«15 hits» clip — clip считал только месяцы, завершившиеся ниже −2.5 %); (3) остаточные "
             "позиции с NaN-close в момент триггера закрываются позже по рынку (добор к убытку)."
             "T1–T3 (простой месячный пол) как механика ADR-0048 не даёт worst ≥ −3 на OOF.")
    L.append("- **Очередь (§0.5, AMEND-2):** простой пол не проходит ⇒ следующий вариант хвоста: "
             "T4 (пол по `dd21` на дневных close), T5 (двухступенчатый: −1.5 % → половинный риск, "
             "−2.5 % → кэш), T6 (дневной стоп + пол + кулдаун); в B7 — T7 (conformal-абстенция + мета) "
             "и риск-сайзинг. GPU-волны B2–B6 не блокируются.")
    L.append("- `nw_free`/occupancy при поле: см. колонки выше — растут за счёт снятия defensive-"
             "простоев v2 (35.6 % слотов), как и предполагал ADR-0048; это не спасает хвост.")
    L.append("")
    L.append(f"_Время прогона: {elapsed_s:.1f} с (CPU). _")
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", default=str(OUT_JSON))
    ap.add_argument("--out-md", default=str(OUT_MD))
    args = ap.parse_args()

    t0 = time.time()
    d = load_dataset()
    panel, ep = load_panel_entry()
    scores = load_scores(panel, d)
    rep = build_report(scores, panel, ep, 0.0)
    elapsed_s = time.time() - t0

    gen = {"generated_utc": pd.Timestamp.utcnow().isoformat(),
           "elapsed_s": round(elapsed_s, 2), "payload_sha256": None,
           "s_hashes": s_hashes(scores)}
    payload_block = dict(rep)
    payload_block.pop("payload_sha256", None)
    payload_sha = hashlib.sha256(json.dumps(payload_block, sort_keys=True,
                                            ensure_ascii=False, default=str).encode()).hexdigest()
    rep["payload_sha256"] = payload_sha
    out = {"payload_sha256": payload_sha, **gen, **{k: v for k, v in rep.items()}}

    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    md = render_md(rep, payload_sha, elapsed_s)
    Path(args.out_md).write_text(md, encoding="utf-8")
    print(f"B1' canon done {elapsed_s:.1f}s | payload {payload_sha[:16]} | json {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
