"""Judge v3 — жёсткий месячный пол (ADR-0048), отдельный модуль (волна B1', T-20261221-80).

Judge v2 (``hh_harvest_judge.judge_hh``) НЕ меняется (ADR-0045 frozen). Этот модуль —
форк цикла v2 c единственным добавлением: параметр ``floor`` (жёсткий месячный пол).

Механика пола (ADR-0048 §Решение.1):
  на закрытии слота, если ``mtd (month-to-date, close NAV) <= -floor`` → все позиции
  закрываются по ``close`` этого слота (причина ``floor``), новые входы запрещены до
  конца календарного месяца; с первого слота нового месяца торговля возобновляется.
  Чекпоинт −3 % «defensive» (ADR-0038 §8) при включённом поле ЗАМЕНЯЕТСЯ полом
  (``mtd``/``dd21`` defensive-триггер не используется), дневной стоп 2 % остаётся.

Инвариант: ``floor=None`` ⇒ поведение **бит-в-бит == judge v2** (тот же цикл, те же
числа: metrics/eq/trades/trade_geo/pos_counts/costs/audit — проверяется тестами).

Форк цикла v2 (на момент commit B0, payload `69ce4d6829…`); аргументы/семантика v2
сохранены, изменения помечены ``# v3:``.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from nn_robot.signal.hh_harvest_judge import (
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
from nn_robot.signal.hg_hourly_judge import HourlyPanel  # re-export из v2 __all__
from nn_robot.signal.hg_portfolio_metrics import VAL_END

# рабочая точка поля по ADR-0048 (вариант T1; уровни T2 −2.0 %, T3 −3.0 % — параметр)
FLOOR_DEFAULT = 0.025
# допустимый диапазон поля (ADR-0048 §Решение.2: рабочие −2.0…−3.0 %; приёмка валит вне)
FLOOR_MIN = 0.005
FLOOR_MAX = 0.50


def _validate_floor(floor: float | None) -> float | None:
    """Валидация уровня поля (None = пол выключен, v2-совместимо)."""
    if floor is None:
        return None
    floor_f = float(floor)
    if not (FLOOR_MIN <= floor_f <= FLOOR_MAX):
        raise ValueError(f"floor {floor_f} вне допустимого [{FLOOR_MIN}, {FLOOR_MAX}] (ADR-0048)")
    return floor_f


def judge_hh_floor(
    panel: HourlyPanel,
    S: np.ndarray | pd.DataFrame,
    entry_table: pd.DataFrame | None = None,
    entry_map: dict | None = None,
    *,
    k: int = K_DEFAULT,
    sl: float = SL_DEFAULT,
    tp_mult: float = TP_MULT_MIN,
    H: int = 8,
    wall_cap: int = 0,
    signed: bool = True,
    sides: np.ndarray | None = None,
    gap_fill: bool = True,
    own_bar_time: bool = True,
    liq: bool = True,
    liq_min_value: float = LIQ_MIN_VALUE,
    liq_train_end: pd.Timestamp = TRAIN_LIQ_END,
    guards: bool = True,
    allow: np.ndarray | None = None,
    cost_bp: float = COST_BP_PER_SIDE,
    warmup_days: int = WARMUP_DAYS,
    cluster: dict[str, str] | None = None,
    start: int | None = None,
    floor: float | None = None,
) -> HHJudgedResult:
    """Прогнать judge v2 + жёсткий месячный пол по скору ``S``.

    Параметры/семантика — как у ``judge_hh`` (v2, ADR-0045); добавлен ``floor``:
    ``None`` → бит-в-бит judge v2; иначе месячный пол ``floor`` (ADR-0048).
    """
    floor = _validate_floor(floor)
    if tp_mult + 1e-12 < TP_MULT_MIN:
        raise ValueError(f"tp_mult < {TP_MULT_MIN}: нарушение инварианта TP ≥ 2×SL")
    if wall_cap and wall_cap > 2 * H and wall_cap != H:
        if wall_cap > 2 * H:
            raise ValueError(f"wall_cap {wall_cap} > 2×H {2*H}: нарушение ADR-0045")
    S_arr = S.to_numpy(float) if isinstance(S, pd.DataFrame) else np.asarray(S, dtype=float)
    if S_arr.shape != (panel.n, panel.m):
        raise ValueError(f"S shape {S_arr.shape} != panel {(panel.n, panel.m)}")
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

    from nn_robot.signal.hh_harvest_judge import _own_bar_count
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
    # v3: месячный пол — счётчик/событийный флаг (в режиме floor=None всегда False/0)
    floor_halt = False
    floor_halt_hours = 0
    floor_triggers = 0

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
        prev_day = d
        mk = panel.hidx[s].to_period("M")
        if mk != cur_month:
            cur_month = mk
            month_start = eq[s - 1] if np.isfinite(eq[s - 1]) else cash
            if floor is not None:  # v3: торговля возобновляется с первого слота месяца
                floor_halt = False

        # ---- guards (close NAV) ------------------------------------------------
        if guards:
            mtd = nav / month_start - 1.0
            rec = [day_close[x] for x in range(d - DD_LOOKBACK_DAYS, d) if x in day_close]
            rec.append(nav)
            dd21 = nav / max(max(rec), 1e-12) - 1.0
            if floor is not None:
                # v3: жёсткий месячный пол (ADR-0048); defensive-чекпоинт заменён полом
                if mtd <= -floor:
                    if not floor_halt:
                        floor_triggers += 1
                    floor_halt = True
                if floor_halt:
                    floor_halt_hours += 1
            else:
                trig = bool((mtd <= -CHECKPOINT_3PCT) or (dd21 <= -CHECKPOINT_3PCT))
                if trig:
                    defensive = True
                elif defensive:
                    defensive = False
                if defensive:
                    defensive_hours += 1
            if nav <= day_start * (1 - DAY_CASH_3PCT):
                day_cash = True
                daily_cash_hours += 1
            elif nav <= day_start * (1 - DAY_STOP_2PCT):
                day_stop = True
                daily_stop_hours += 1
            # v3: принудительное закрытие — по полю (floor) или по day-cash (dstop) по close
            flush_why = None
            if floor is not None and floor_halt:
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
                eq[s] = cash
                nav = cash
        # ---- entries ------------------------------------------------------------
        risk_on = allow_arr is None or bool(allow_arr[s])
        allowed = risk_on and (not defensive) and (not floor_halt) \
            and (not day_stop) and (not day_cash)
        if allowed and len(pos) < k:
            row = S_arr[s]
            fin = np.isfinite(row) & np.isfinite(C[s])
            if sides_arr is not None:
                fin = fin & (sides_arr[s] != 0)
            if liq:
                fin = fin & liq_ok
            idx = np.flatnonzero(fin)
            if len(idx) < MIN_NAMES_PER_SLOT:
                continue
            mu = float(np.mean(row[idx])) if signed else 0.0
            if signed or sides_arr is not None:
                order = idx[np.argsort(-np.abs(row[idx] - mu), kind="stable")]
            else:
                order = idx[np.argsort(-row[idx], kind="stable")]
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

    from nn_robot.signal.hh_harvest_judge import _hh_metrics
    metrics = _hh_metrics(panel, eq, trades, costs_total, n, start)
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
    }
    params = {
        "k": int(k), "sl": float(sl), "tp_mult": float(tp_mult), "H": int(H),
        "wall_cap": int(wall_cap), "signed": bool(signed),
        "liq": bool(liq), "liq_min_value": float(liq_min_value),
        "liq_train_end": str(liq_train_end.date()), "guards": bool(guards),
        "cost_bp_side": float(cost_bp), "warmup_days": int(warmup_days),
    }
    if floor is not None:
        audit["floor"] = float(floor)
        audit["floor_halt_hours"] = int(floor_halt_hours)
        audit["floor_triggers"] = int(floor_triggers)
        params["floor"] = float(floor)
    return HHJudgedResult(
        metrics=metrics, eq=eq, trades=trades, trade_geo=trade_geo, pos_counts=pos_counts,
        n_attempts=n_attempts, n_missed_fill=n_missed_fill, n_entered=n_entered,
        defensive_hours=defensive_hours, daily_stop_hours=daily_stop_hours,
        daily_cash_hours=daily_cash_hours, costs=costs_total,
        audit=audit, liq_ok=liq_ok, liq_train_median_value=med_value, params=params,
    )


__all__ = [
    "judge_hh_floor", "FLOOR_DEFAULT", "FLOOR_MIN", "FLOOR_MAX",
]
