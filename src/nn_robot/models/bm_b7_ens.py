"""B7 — ансамбль M0a+M0b, политика и хвост-варианты (PLAN-20261221u, пре-рег T-20261221-78
AMEND-1; EXP-20261221-008).

Волна B7 (CPU): conservative stacking выживших компонентов M0a (GBDT-bigmove, refit
same-day на тех же purged-фолдах) + M0b (MLP-4heads rank-CE, реюз same-day контроля B6
``.tmp/bm_b6_control_S_oof.npy``), поверх — политика (δ-гейт, cooldown, ≤1 на кластер,
conformal-абстенция по дизагреементу, сайзинг по магнитуде) и хвост-варианты
**T4–T7/риск-сайзинг** (пол T1–T3 убит B1′): T4 пол по dd21, T5 двухступенчатый,
T6 дневной стоп + пол + cooldown, T7 риск-сайзинг. База для Δ всех вариантов —
M0b rank-CE same-day книга (B6 контроль, `7.8±10.45`, `7f0b6d03…`); CI =
±1.96·√(se_v²+se_base²); CI∋0 или вариант < base — снимается с числами.

Здесь — чистые helper'ы ансамбля/политики (без I/O, без RNG) + one-fork судьи
``judge_hh_b7`` для **динамических** политик/хвоста (cooldown, сайзинг, пол-режимы).
Судья-форк: при всех выключенных B7-добавках бит-в-бит == judge v2
(``hh_harvest_judge.judge_hh``), при ``floor_mode='mtd'`` + ``floor`` — бит-в-бит ==
judge v3 floor (``bm_floor_judge.judge_hh_floor``) — проверяется тестами.

Серверная часть (канон == RERUN ×2, --ablate, n_test=0, placebo/FDR/PBO/стресс/латентность)
— ``scripts/diag/bm_b7_20261224.py``.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from nn_robot.signal.bm_floor_judge import (
    COST_BP_PER_SIDE,
    DD_LOOKBACK_DAYS,
    DAY_CASH_3PCT,
    DAY_STOP_2PCT,
    FILL_DELAY_MIN,
    CHECKPOINT_3PCT,
    HHJudgedResult,
    K_DEFAULT,
    LIQ_MIN_VALUE,
    MIN_NAMES_PER_SLOT,
    SL_DEFAULT,
    TP_MULT_MIN,
    TRAIN_LIQ_END,
    WARMUP_DAYS,
    build_entry_map,
    train_liquidity_mask,
)
from nn_robot.signal.hh_harvest_judge import (
    _own_bar_count,
    _hh_metrics,
)
from nn_robot.signal.hg_hourly_judge import HourlyPanel  # re-export

# --------------------------------------------------------------------------- #
# frozen B7 parameters (pre-reg; do not tune silently — tune grid in script)
# --------------------------------------------------------------------------- #

B7_SEED = 20261224
WEIGHT_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
# δ-гейт (по марже |S−μ|); q=0.5 — default H1, q=0.33 — «жёсткий»
GATE_Q_GRID = (0.33, 0.50)
GATE_Q_DEFAULT = 0.50
# conformal-абстенция по дизагреементу |S_a_std − S_b_std| (per-slot квантель)
ABSTAIN_Q_DEFAULT = 0.50
# cooldown (обычных слота после выхода позиции; 24 = торговый день)
COOLDOWN_SLOTS_DEFAULT = 24
# сайзинг-клип (доля от плоского веса nav/k)
SIZING_CLIP = (0.50, 2.0)
# хвост T4–T7 (ADR-0048 рабочие полы −2.0…−3.0 %)
FLOOR_MIN = bf_floor_min = 0.005
FLOOR_MAX = 0.50
FLOOR_HARD_DEFAULT = 0.025      # жёсткий пол (T4/T5 hard / T6)
FLOOR_SOFT_DEFAULT = 0.01       # T5 стадия-1: нет новых входов (держать позиции)
COST_RT_BP = 14.5
GOAL_PCT_MONTH = 3.0
K_DEFAULT_B7 = K_DEFAULT

SIZING_MODES = ("flat", "magnitude")
FLOOR_MODES = (None, "mtd", "dd21", "two_stage")

_CLUSTER_FALLBACK = "_solo"     # имена вне сектор-карты — собственный кластер


# --------------------------------------------------------------------------- #
# ансамбль / политика (чистые helper'ы, без RNG / I/O)
# --------------------------------------------------------------------------- #

def nanstd(X: np.ndarray) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.nanstd(X))


def standard_score(S: np.ndarray) -> np.ndarray:
    """Глобальная стандартизация S: деление на std финитных скоров.

    Judge центрирует по-слоту (|S−μ|, signed), поэтому линейное масштабирование
    не меняет ранжирование внутри слота, но делает M0a/M0b сравнимыми по амплитуде
    перед взвешенной суммой (экспоненциально разные шкалы голов).
    """
    S = np.asarray(S, dtype=np.float64)
    sd = nanstd(S)
    if not np.isfinite(sd) or sd <= 0.0:
        return S
    return S / sd


def ensemble_score(S_a: np.ndarray, S_b: np.ndarray, w: float) -> np.ndarray:
    """Conservative stacking: w·S_a_std + (1−w)·S_b_std, только где оба финитны.

    NaN-паттерн — пересечение (ячейка без обоих скоров не является кандидатом).
    """
    if not (0.0 <= w <= 1.0):
        raise ValueError(f"w должен быть в [0,1], получено {w}")
    Sa = standard_score(np.asarray(S_a, dtype=np.float64))
    Sb = standard_score(np.asarray(S_b, dtype=np.float64))
    if Sa.shape != Sb.shape:
        raise ValueError(f"shape mismatch {Sa.shape} vs {Sb.shape}")
    m = np.isfinite(Sa) & np.isfinite(Sb)
    out = np.full(Sa.shape, np.nan)
    out[m] = w * Sa[m] + (1.0 - w) * Sb[m]
    return out


def disagreement(S_a: np.ndarray, S_b: np.ndarray) -> np.ndarray:
    """Дизагреемент ансамбля: |S_a_std − S_b_std| на ячейках, где оба финитны."""
    Sa = standard_score(np.asarray(S_a, dtype=np.float64))
    Sb = standard_score(np.asarray(S_b, dtype=np.float64))
    if Sa.shape != Sb.shape:
        raise ValueError(f"shape mismatch {Sa.shape} vs {Sb.shape}")
    m = np.isfinite(Sa) & np.isfinite(Sb)
    out = np.full(Sa.shape, np.nan)
    out[m] = np.abs(Sa[m] - Sb[m])
    return out


def abstain_disagreement(S_ens: np.ndarray, S_a: np.ndarray, S_b: np.ndarray,
                         q: float = ABSTAIN_Q_DEFAULT,
                         min_names: int = MIN_NAMES_PER_SLOT) -> np.ndarray:
    """Conformal-абстенция: в слоте оставить имена с дизагреементом < q-квантеля.

    Per-slot: среди финитных кандидатов ансамбля считаем дизагреемент D; порог =
    quantile(D, q); ячейки с D > порога → NaN (не кандидат).  Слоты с менее чем
    ``min_names`` кандидатов не трогаем (порог неинформативен).  q=0 — no-op.
    Детерминированно, без RNG.
    """
    if not (0.0 <= q < 1.0):
        raise ValueError(f"q должен быть в [0,1), получено {q}")
    S = np.array(S_ens, dtype=np.float64, copy=True)
    if q == 0.0:
        return S
    D = disagreement(S_a, S_b)
    for s in range(S.shape[0]):
        row = S[s]
        fin = np.isfinite(row)
        if fin.sum() < min_names:
            continue
        drow = D[s]
        dfin = np.isfinite(drow)
        thr = float(np.quantile(drow[dfin], q)) if dfin.any() else 0.0
        drop = fin & dfin & (drow > thr)
        S[s, drop] = np.nan
    return S


def cluster_map_from_sectors(secids, sector_map: dict[str, str]) -> dict[str, str]:
    """{secid: cluster}: сектор из ``sector_map``, иначе ``_CLUSTER_FALLBACK``.

    Применяется ≤1 позиция на кластер (судья ``cluster=``).  Вне статической
    сектор-карты (40u) каждый тикер — собственный кластер (ограничение ослабляется
    до 40u-групп; фиксируется в отчёте).
    """
    out: dict[str, str] = {}
    for s_ in secids:
        s = str(s_)
        out[s] = sector_map.get(s, _CLUSTER_FALLBACK)
    return out


def cooldown_after(held_slots: int, cool_slots: int = COOLDOWN_SLOTS_DEFAULT) -> int:
    """Слот, с которого имени разрешён новый вход после выхода (после слота выхода)."""
    return int(cool_slots)


# --------------------------------------------------------------------------- #
# судья-форк v2/v3 + B7-политики (one-fork; все off ⇒ байт-v2, mtd+floor ⇒ байт-v3)
# --------------------------------------------------------------------------- #

def _validate_floor_b7(floor: float | None) -> float | None:
    if floor is None:
        return None
    floor_f = float(floor)
    if not (FLOOR_MIN <= floor_f <= FLOOR_MAX):
        raise ValueError(f"floor {floor_f} вне [{FLOOR_MIN}, {FLOOR_MAX}] (ADR-0048/BM-B7)")
    return floor_f


def _validate_floor_soft(floor_soft: float | None, floor: float | None) -> float | None:
    if floor_soft is None:
        return None
    fs = float(floor_soft)
    if not (FLOOR_MIN <= fs <= FLOOR_MAX):
        raise ValueError(f"floor_soft {fs} вне [{FLOOR_MIN}, {FLOOR_MAX}]")
    if floor is not None and fs >= float(floor):
        raise ValueError(f"floor_soft {fs} >= floor {floor}: двухступенчатость требует soft < hard")
    return fs


def judge_hh_b7(
    panel: HourlyPanel,
    S: np.ndarray | Any,
    entry_table: Any = None,
    entry_map: dict | None = None,
    *,
    k: int = K_DEFAULT_B7,
    sl: float = SL_DEFAULT,
    tp_mult: float = TP_MULT_MIN,
    H: int = 8,
    wall_cap: int = 0,
    signed: bool = True,
    sides: Any = None,
    gap_fill: bool = True,
    own_bar_time: bool = True,
    liq: bool = True,
    liq_min_value: float = LIQ_MIN_VALUE,
    liq_train_end: Any = TRAIN_LIQ_END,
    guards: bool = True,
    allow: Any = None,
    cost_bp: float = COST_BP_PER_SIDE,
    warmup_days: int = WARMUP_DAYS,
    cluster: dict[str, str] | None = None,
    start: int | None = None,
    # ---- B7 additions (все off ⇒ judge v2) ----------------------------------
    entry_mask: np.ndarray | None = None,
    cooldown_slots: int = 0,
    cooldown_losses: int = 0,
    two_stage_half_risk: bool = True,
    sizing: str = "flat",
    floor_mode: str | None = None,
    floor: float | None = None,
    floor_soft: float | None = None,
) -> HHJudgedResult:
    """Прогнать судью v2/v3 + B7-политики.

    Параметры/семантика — как ``judge_hh`` (v2, ADR-0045); добавлены:
    - ``entry_mask`` (n_slots, m) bool: False-ячейка не кандидат входа (δ-гейт /
      conformal-абстенция передаются маской, либо S уже преобразована — используется
      маска ДО му-вычисления слота);
    - ``cooldown_slots``: запрет повторного входа имени на N слотов после выхода;
    - ``cooldown_losses`` (T6): после N убыточных выходов подряд (по портфелю)) — запрет
      новых входов до конца торгового дня (кулдаун после 2 убытков, план §T6);
    - ``two_stage_half_risk`` (T5): в стадии-1 двухступенчатого пола новые позиции
      входят с половинным весом (а не блокируются) — план §T5;
    - ``sizing`` ∈ {'flat', 'magnitude'}: магнитудный сайзинг w = nav/k·clip(mag/ref);
    - ``floor_mode``: None (v2) | 'mtd' (≡ v3 floor) | 'dd21' (T4) | 'two_stage' (T5);
    - ``floor`` / ``floor_soft``: уровни пола (жёсткий / стадия-1 двухступенчатого).
    """
    floor = _validate_floor_b7(floor)
    floor_soft = _validate_floor_soft(floor_soft, floor)
    if floor_mode not in FLOOR_MODES:
        raise ValueError(f"floor_mode {floor_mode!r} не в {FLOOR_MODES}")
    if floor_mode is not None and floor is None:
        raise ValueError(f"floor_mode={floor_mode} требует floor")
    if floor_mode == "two_stage" and floor_soft is None:
        raise ValueError("floor_mode='two_stage' требует floor_soft")
    if sizing not in SIZING_MODES:
        raise ValueError(f"sizing {sizing!r} не в {SIZING_MODES}")
    cooldown_slots = int(cooldown_slots)
    if cooldown_slots < 0:
        raise ValueError(f"cooldown_slots {cooldown_slots} < 0")
    cooldown_losses = int(cooldown_losses)
    if cooldown_losses < 0:
        raise ValueError(f"cooldown_losses {cooldown_losses} < 0")
    if tp_mult + 1e-12 < TP_MULT_MIN:
        raise ValueError(f"tp_mult < {TP_MULT_MIN}: TP ≥ 2×SL inv-инвариант")
    if wall_cap and wall_cap > 2 * H:
        raise ValueError(f"wall_cap {wall_cap} > 2×H {2*H}: ADR-0045")

    S_arr = S.to_numpy(float) if hasattr(S, "to_numpy") else np.asarray(S, dtype=float)
    if S_arr.shape != (panel.n, panel.m):
        raise ValueError(f"S shape {S_arr.shape} != panel {(panel.n, panel.m)}")
    if entry_mask is not None:
        em = np.asarray(entry_mask, dtype=bool)
        if em.shape != (panel.n, panel.m):
            raise ValueError(f"entry_mask shape {em.shape} != panel {(panel.n, panel.m)}")
    else:
        em = None
    if sides is not None:
        sides_arr = np.asarray(sides, dtype=int)
        if sides_arr.shape != (panel.n, panel.m):
            raise ValueError(f"sides shape {sides_arr.shape} != panel")
    else:
        sides_arr = None

    C, Lo, Hi, Op = panel.close, panel.low, panel.high, panel.open
    n, m = C.shape
    cost = cost_bp / 1e4

    if entry_map is not None:
        ep = entry_map
    else:
        ep = build_entry_map(entry_table, delay_min=FILL_DELAY_MIN)
    secids = panel.secids

    liq_ok = train_liquidity_mask(panel, train_end=liq_train_end, min_value=liq_min_value) \
        if liq else np.ones(m, dtype=bool)
    med_value = np.full(m, np.nan)
    if liq:
        _trm = np.asarray(panel.hidx <= liq_train_end)
        if _trm.any():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med_value = np.nanmedian(np.where(_trm[:, None], panel.value, np.nan), axis=0)

    own_count = _own_bar_count(panel)
    if start is None:
        start = int(np.searchsorted(panel.day_idx, warmup_days, side="left"))
    allow_arr = None if allow is None else np.asarray(allow, dtype=bool)
    cluster_of = cluster if cluster is not None else None

    cash = 1.0
    pos: dict[int, dict[str, Any]] = {}
    eq = np.full(n, np.nan)
    pos_counts = np.zeros(n, dtype=int)
    trades: list[tuple] = []
    trade_geo: list[dict] = []
    costs_total = 0.0
    n_attempts = 0
    n_missed_fill = 0
    n_entered = 0
    defensive_hours = 0
    daily_stop_hours = 0
    daily_cash_hours = 0
    # B7: пол-счётчики (v2-путь при floor_mode=None — все 0)
    floor_halt = False
    soft_halt = False
    floor_halt_hours = 0
    floor_triggers = 0
    cooldown_until: np.ndarray = np.zeros(m, dtype=np.int64)  # слот, с которого вход разрешён
    consec_losses = 0            # T6: убытки подряд (портфель)
    loss_cool_day: int | None = None   # T6: день, до конца которого входы запрещены
    loss_cool_events = 0
    soft_triggers = 0            # T5: число переходов в стадию-1 (мягкий пол)

    day_start, prev_day = 1.0, None
    day_stop = day_cash = False
    defensive = False
    month_start, cur_month = 1.0, None
    day_close: dict[int, float] = {}

    for s in range(start, n - 1):
        d = int(panel.day_idx[s])
        # ---- exits (SL-first both-touch, gap-fill, time-exit) -----------------
        for col in list(pos.keys()):
            p = pos[col]
            if s - p["s0"] < 1:
                continue
            lo, hi, cl, op = Lo[s, col], Hi[s, col], C[s, col], Op[s, col]
            if not (np.isfinite(lo) and np.isfinite(hi)):
                continue
            sd = int(p["sd"])
            x = None
            why = None
            over = bool((own_count[s, col] - p["own0"] >= H) if own_bar_time
                        else (s - p["s0"] >= H))
            if wall_cap and (s - p["s0"] >= wall_cap):
                over = True
            if sd == 1:
                if lo <= p["level"]:
                    x, why = p["level"], "sl"
                    if gap_fill and np.isfinite(op) and op < p["level"]:
                        x = op
                elif hi >= p["tp"]:
                    x, why = p["tp"], "tp"
                    if gap_fill and np.isfinite(op) and op > p["tp"]:
                        x = op
                elif over:
                    x, why = cl, "time"
            else:
                if hi >= p["level"]:
                    x, why = p["level"], "sl"
                    if gap_fill and np.isfinite(op) and op > p["level"]:
                        x = op
                elif lo <= p["tp"]:
                    x, why = p["tp"], "tp"
                    if gap_fill and np.isfinite(op) and op < p["tp"]:
                        x = op
                elif over:
                    x, why = cl, "time"
            if x is None or not np.isfinite(x):
                continue
            gross = p["units"] * x
            fee = gross * cost
            cash += (gross - fee) if sd == 1 else (-gross - fee)
            costs_total += fee
            r = sd * (x / p["entry"] - 1.0)
            trades.append((r, s - p["s0"], why, p["w"]))
            trade_geo.append(dict(r=r, held=int(s - p["s0"]), why=str(why), w=float(p["w"]),
                                  sd=int(p["sd"]), entry=float(p["entry"]),
                                  level=float(p["level"]), tp=float(p["tp"]), exit=float(x),
                                  s0=int(p["s0"]), secid=str(secids[col])))
            del pos[col]
            if cooldown_slots:  # B7: cooldown после выхода (любой why)
                cooldown_until[col] = int(s) + int(cooldown_slots)
            if cooldown_losses:  # B7/T6: убытки подряд → кулдаун до конца дня
                if r < 0.0:
                    consec_losses += 1
                    if consec_losses >= cooldown_losses and (cooldown_losses > 0
                                                             and loss_cool_day is None):
                        loss_cool_day = d
                        loss_cool_events += 1
                else:
                    consec_losses = 0

        nav = cash
        for col, p in pos.items():
            px = C[s, col] if np.isfinite(C[s, col]) else p["entry"]
            nav += p["units"] * (px if int(p["sd"]) == 1 else -px)
        eq[s] = nav

        # ---- day / month boundaries (close NAV semantics) ---------------------
        if prev_day is not None and d != prev_day:
            day_close[prev_day] = eq[s - 1]
            day_start = eq[s - 1] if np.isfinite(eq[s - 1]) else cash
            day_stop = day_cash = False
            if cooldown_losses:       # T6: кулдаун действует до конца дня
                loss_cool_day = None
        prev_day = d
        mk = panel.hidx[s].to_period("M")
        if mk != cur_month:
            cur_month = mk
            month_start = eq[s - 1] if np.isfinite(eq[s - 1]) else cash
            if floor_mode is not None:   # B7: торговля возобновляется с первого слота месяца
                floor_halt = False
                soft_halt = False

        # ---- guards (close NAV) ------------------------------------------------
        if guards:
            mtd = nav / month_start - 1.0
            rec = [day_close[x] for x in range(d - DD_LOOKBACK_DAYS, d) if x in day_close]
            rec.append(nav)
            dd21 = nav / max(max(rec), 1e-12) - 1.0
            if floor_mode is None:
                trig = bool((mtd <= -CHECKPOINT_3PCT) or (dd21 <= -CHECKPOINT_3PCT))
                if trig:
                    defensive = True
                elif defensive:
                    defensive = False
                if defensive:
                    defensive_hours += 1
            elif floor_mode == "mtd":    # ≡ judge v3 floor
                if mtd <= -floor:
                    if not floor_halt:
                        floor_triggers += 1
                    floor_halt = True
                if floor_halt:
                    floor_halt_hours += 1
            elif floor_mode == "dd21":   # T4: пол по dd21 (а не mtd)
                if dd21 <= -floor:
                    if not floor_halt:
                        floor_triggers += 1
                    floor_halt = True
                if floor_halt:
                    floor_halt_hours += 1
            elif floor_mode == "two_stage":   # T5: стадия-1 (половинный риск) -> стадия-2 (flat)
                if mtd <= -floor:
                    if not floor_halt:
                        floor_triggers += 1
                    floor_halt = True
                elif mtd <= -floor_soft:
                    if not soft_halt:
                        soft_halt = True
                        soft_triggers += 1
                if floor_halt:
                    floor_halt_hours += 1
            # B7: Т6 — day_stop 2% (нет входов) + day_cash 3% (flush) остаются как в v2/v3
            if nav <= day_start * (1 - DAY_CASH_3PCT):
                day_cash = True
                daily_cash_hours += 1
            elif nav <= day_start * (1 - DAY_STOP_2PCT):
                day_stop = True
                daily_stop_hours += 1
            flush_why = None
            if floor_mode is not None and floor_halt:
                flush_why = "floor"
            elif day_cash:
                flush_why = "dstop"
            if flush_why and pos:
                for col in list(pos.keys()):
                    p = pos[col]
                    x = C[s, col]
                    if not np.isfinite(x):
                        continue
                    gross = p["units"] * x
                    fee = gross * cost
                    cash += (gross - fee) if int(p["sd"]) == 1 else (-gross - fee)
                    costs_total += fee
                    _r = int(p["sd"]) * (x / p["entry"] - 1.0)
                    trades.append((_r, s - p["s0"], flush_why, p["w"]))
                    trade_geo.append(dict(r=_r, held=int(s - p["s0"]), why=flush_why,
                                          w=float(p["w"]), sd=int(p["sd"]),
                                          entry=float(p["entry"]), level=float(p["level"]),
                                          tp=float(p["tp"]), exit=float(x),
                                          s0=int(p["s0"]), secid=str(secids[col])))
                    del pos[col]
                    if cooldown_slots:
                        cooldown_until[col] = int(s) + int(cooldown_slots)
                    if cooldown_losses:
                        if _r < 0.0:
                            consec_losses += 1
                            if (consec_losses >= cooldown_losses
                                    and (cooldown_losses > 0 and loss_cool_day is None)):
                                loss_cool_day = d
                                loss_cool_events += 1
                        else:
                            consec_losses = 0
                eq[s] = cash
                nav = cash
        # ---- entries ------------------------------------------------------------
        risk_on = allow_arr is None or bool(allow_arr[s])
        half_weight = bool(soft_halt and floor_mode == "two_stage"
                           and two_stage_half_risk and not floor_halt)
        allowed = risk_on and (not defensive) and (not floor_halt) \
            and (not day_stop) and (not day_cash) \
            and (loss_cool_day is None)
        if allowed and len(pos) < k:
            row = S_arr[s]
            fin = np.isfinite(row)
            if em is not None:               # B7: entry_mask (δ-гейт/conformal)
                fin = fin & em[s]
            if sides_arr is not None:
                fin = fin & (sides_arr[s] != 0)
            if liq:
                fin = fin & liq_ok
            if cooldown_slots:               # B7: cooldown (stateful)
                fin = fin & (s >= cooldown_until)
            idx = np.flatnonzero(fin)
            if len(idx) < MIN_NAMES_PER_SLOT:
                continue
            mu = float(np.mean(row[idx])) if signed else 0.0
            if signed or sides_arr is not None:
                order = idx[np.argsort(-np.abs(row[idx] - mu), kind="stable")]
            else:
                order = idx[np.argsort(-row[idx], kind="stable")]
            # B7: магнитудный сайзинг — опорная медиана маржи по кандидатам слота
            mag_ref = 0.0
            if sizing == "magnitude":
                marg = np.abs(row[idx] - mu)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    mag_ref = float(np.median(marg))
                if not (np.isfinite(mag_ref) and mag_ref > 0.0):
                    mag_ref = 0.0
            for col_idx in order:
                col = int(col_idx)
                if len(pos) >= k:
                    break
                if col in pos:
                    continue
                if sides_arr is not None:
                    sd = int(sides_arr[s, col])
                elif signed:
                    sd = int(np.sign(row[col] - mu))
                else:
                    sd = 1
                if sd == 0:
                    continue
                cl_name = secids[col]
                if cluster_of is not None:
                    cl = cluster_of.get(cl_name, cl_name)
                    if any(cluster_of.get(secids[c], secids[c]) == cl for c in pos):
                        continue
                n_attempts += 1
                fill = ep.get((cl_name, panel.slot_day[s], int(panel.slot_hour[s])))
                if fill is None:
                    n_missed_fill += 1
                    continue
                w = nav / k
                if sizing == "magnitude" and mag_ref > 0.0:   # B7: сайзинг по магнитуде
                    sc = float(np.clip(np.abs(row[col] - mu) / mag_ref,
                                       SIZING_CLIP[0], SIZING_CLIP[1]))
                    w = (nav / k) * sc
                if half_weight:             # B7/T5: стадия-1 — половинный риск
                    w *= 0.5
                if cash < w * (1 + cost):
                    break
                units = w / fill
                fee = w * cost
                if sd == 1:
                    cash -= w + fee
                    lvl, tpl = fill * (1 - sl), fill * (1 + tp_mult * sl)
                else:
                    cash += w - fee
                    lvl, tpl = fill * (1 + sl), fill * (1 - tp_mult * sl)
                costs_total += fee
                pos[col] = dict(entry=fill, units=units, s0=s, level=lvl, tp=tpl, sd=sd,
                                w=w, own0=int(own_count[s, col]))
                n_entered += 1

        eq[s] = cash
        for col, p in pos.items():
            px = C[s, col] if np.isfinite(C[s, col]) else p["entry"]
            eq[s] += p["units"] * (px if int(p["sd"]) == 1 else -px)
        pos_counts[s] = len(pos)

    metrics = _hh_metrics(panel, eq, trades, costs_total, n, start)
    from nn_robot.signal.hg_portfolio_metrics import VAL_END
    max_day = pd.Timestamp(VAL_END)
    test_rows = sum(1 for d0 in set(panel.slot_day) if pd.Timestamp(d0) > max_day)
    audit = {
        "n_test_in_aggregates": int(test_rows),
        "lookahead_ok": bool(test_rows == 0),
        "val_end": str(VAL_END),
        "decision_axis": "hourly_bar_close",
        "fill_semantics": "first_1m_bar_ge_T+7min_(next_session_for_last_hour)",
        "n_slots": int(n),
        "warmup_slots": int(start),
        "tp_ge_2sl_always": bool(tp_mult >= TP_MULT_MIN),
        "sl_first": True,
        "gap_fill": bool(gap_fill),
        "cooldown_slots": int(cooldown_slots),
        "cooldown_losses": int(cooldown_losses),
        "loss_cool_events": int(loss_cool_events),
        "sizing": str(sizing),
        "floor_mode": floor_mode,
    }
    params = {
        "k": int(k), "sl": float(sl), "tp_mult": float(tp_mult), "H": int(H),
        "wall_cap": int(wall_cap), "signed": bool(signed),
        "liq": bool(liq), "liq_min_value": float(liq_min_value),
        "liq_train_end": str(liq_train_end.date()), "guards": bool(guards),
        "cost_bp_side": float(cost_bp), "warmup_days": int(warmup_days),
        "cooldown_slots": int(cooldown_slots), "cooldown_losses": int(cooldown_losses),
        "two_stage_half_risk": bool(two_stage_half_risk),
        "sizing": str(sizing),
    }
    if floor_mode is not None:
        audit["floor"] = float(floor)
        audit["floor_halt_hours"] = int(floor_halt_hours)
        audit["floor_triggers"] = int(floor_triggers)
        params["floor"] = float(floor)
    if floor_mode == "two_stage":
        audit["floor_soft"] = float(floor_soft)
        audit["soft_triggers"] = int(soft_triggers)
        params["floor_soft"] = float(floor_soft)
    return HHJudgedResult(
        metrics=metrics, eq=eq, trades=trades, trade_geo=trade_geo, pos_counts=pos_counts,
        n_attempts=n_attempts, n_missed_fill=n_missed_fill, n_entered=n_entered,
        defensive_hours=defensive_hours, daily_stop_hours=daily_stop_hours,
        daily_cash_hours=daily_cash_hours, costs=costs_total,
        audit=audit, liq_ok=liq_ok, liq_train_median_value=med_value, params=params,
    )


__all__ = [
    "B7_SEED", "WEIGHT_GRID", "GATE_Q_GRID", "GATE_Q_DEFAULT", "ABSTAIN_Q_DEFAULT",
    "COOLDOWN_SLOTS_DEFAULT", "SIZING_CLIP", "FLOOR_HARD_DEFAULT", "FLOOR_SOFT_DEFAULT",
    "COST_RT_BP", "GOAL_PCT_MONTH", "SIZING_MODES", "FLOOR_MODES",
    "nanstd", "standard_score", "ensemble_score", "disagreement",
    "abstain_disagreement", "cluster_map_from_sectors", "cooldown_after",
    "judge_hh_b7",
]
