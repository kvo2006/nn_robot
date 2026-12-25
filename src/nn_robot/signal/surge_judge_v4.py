"""Judge v4 — per-trade ATR-стопы + Σrisk (NAV-относительный) + vol-targeting
(волна P0, PLAN-20261224v «SURGE-1H», T-20261224-82; ADR-0049/0050/0051).

Judge v2 (``hh_harvest_judge.judge_hh``, ADR-0045) НЕ меняется. Этот модуль — форк
цикла v2 с тремя добавлениями (механика формализована один-в-один из канонов
R1/R2/R3, ``.tmp/judge_v4.py``):

1. **per-trade уровни (ADR-0049 + ADR-0052):** ``SL_i = max(sl_floor, k_sl·ATR20_i)``,
   ``TP_i = tp_rule(SL_i)``. ATR20 — массив ``atr (n, m)`` (собственные бары имени,
   ``rolling(20, min_periods=8)`` по TR/prev, float32 — расчёт в канон-скрипте);
   **рабочая геометрия — ``'4sl'``** (при ``tp_mult=4``: ``TP_i = 4·SL_i`` —
   инвариант ``TP_i ≥ 2·SL_i`` по построению, равно как и ``'2sl'`` ⇒
   ``enforce_tp2sl`` для них — no-op). ``'8pct'`` (TP фикс. 8 %) — только
   контрольная строка: ``SL_i = min(SL_i, tp_i/2)`` ⇒ **кап ``SL_i ≤ 4 %``**
   (SL_floor/k_sl·ATR не ограничены). «Нет сделки с ``TP_i < 2·SL_i``» — тест-инвариант.
   Уровни и риск ``f_i = w·SL_i`` считаются от капнутого ``SL_i``.
2. **Вес-кап риска позиции (ADR-0038/0052):** ``w_i = min(nav/k·w_scale[s], RISK_F_CAP/SL_i)``
   ⇒ ``f_i = w_i·SL_i ≤ 1.5 %·nav``. При k=8 обязателен (SL_i до ~22 % → f_i иначе до ~2.8 %).
   При k=20 на стартовом NAV не связывает (w=5 %, f_i ≤ 1.14 % при SL 22 %), но эмпирически
   (канон P0) вступает в позднем сегменте роста NAV: связывает при ``SL_i > 0.3/nav`` (при
   nav≈5 уже SL_i > 6 %). На parity-дефолтах (SL=2 %, k=5) — no-op.
   **Пол риска (ADR-0050):** ``f_i ≥ RISK_F_FLOOR = 0.10 %`` (абс. доля NAV) — сделка ниже
   пола не открывается; при k=20 отсекает сделки в просадках (NAV < 1 при SL_i = 2 %);
   на integrity-parity-дефолтах — no-op.
3. **Σrisk-гейт (ADR-0038, урок R3):** суммарный риск ``Σf_i ≤ 5 %·nav`` —
   **NAV-относительный** (R2-числа с абсолютным 5 % были багом гейта); при выходе
   за лимит кандидат пропускается (``continue``).
4. **vol-targeting (ADR-0051, опция):** ``w_scale[s]`` — по-слотовый масштаб веса
   (внутри ``w_i = min((nav/k)·w_scale[s], RISK_F_CAP/SL_i)``), ``s_t ≤ 1``,
   рабочий вид ``√(q/v)`` с clip.

Инвариант: при ``atr=None, k_sl=0.0, tp_rule='4sl', risk_sum_cap=0.05, w_scale=None``
поведение **бит-в-бит == judge v2** (тот же цикл, те же metrics/eq/trades/trade_geo/
pos_counts/costs/audit — проверяется тестами и каноном R3: n=2200, EV 41.4,
mean 1.645, p5 −4.77, worst −7.80, maxDD −17.78).

Валидация v4-параметров (``_validate_v4_params``, fail-fast): ``k_sl`` обязан быть
конечным (``ValueError`` на NaN/inf); все элементы ``w_scale`` обязаны быть конечными
(``ValueError`` на любой NaN/inf). NaN в массиве ``atr`` **не** запрещается — в цикле
такой слот имени не является per-trade кандидатом (``continue`` при не-конечном ATR).

Форк цикла v2 (на момент commit `69ce4d6829…` payload B0; аргументы/семантика v2
сохранены), изменения помечены ``# v4:``.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from nn_robot.signal.hh_harvest_judge import (
    CHECKPOINT_3PCT,
    COST_BP_PER_SIDE,
    DAY_CASH_3PCT,
    DAY_STOP_2PCT,
    DD_LOOKBACK_DAYS,
    FILL_DELAY_MIN,
    HHJudgedResult,
    K_DEFAULT,
    LIQ_MIN_VALUE,
    MIN_NAMES_PER_SLOT,
    SL_DEFAULT,
    TP_MULT_MIN,
    TRAIN_LIQ_END,
    WARMUP_DAYS,
    build_entry_map,
    build_hourly_panels,
    train_liquidity_mask,
)
from nn_robot.signal.hg_hourly_judge import HourlyPanel  # re-export из v2 __all__
from nn_robot.signal.hg_portfolio_metrics import VAL_END

# v4: рабочая точка ATR (ADR-0049): SL_i = max(sl_floor, k_sl·ATR20_i)
K_SL_DEFAULT = 0.0                  # 0 → per-trade уровни выключены (parity v2)
SL_FLOOR_DEFAULT = 0.02             # нижняя граница SL_i (дефолт v2 2 %)
TP_RULE_DEFAULT = "4sl"             # '4sl' | '8pct' | 'max8_2sl' | '2sl'
# v4: Σrisk-гейт — суммарный риск ≤ 5 % NAV (ADR-0038; NAV-относительный, урок R3)
RISK_SUM_CAP_DEFAULT = 0.05
# v4: вес-кап риска на позицию — f_i = w_i·SL_i ≤ 1.5 %·nav (ADR-0052/0038; при k=8 обязателен)
RISK_F_CAP = 0.015
# v4: пол риска на позицию — f_i ≥ 0.10 %·nav (ADR-0050; при k=20)
RISK_F_FLOOR = 0.001
# v4: волатильность-таргетинг — допустимый диапазон w_scale[s] (s_t ≤ 1)
W_SCALE_MIN = 0.0
W_SCALE_MAX = 1.0
_TP_RULES = ("4sl", "8pct", "max8_2sl", "2sl")


def _validate_v4_params(
    panel: HourlyPanel,
    atr: np.ndarray | None,
    k_sl: float,
    sl_floor: float,
    tp_rule: str,
    risk_sum_cap: float,
    w_scale: np.ndarray | None,
) -> tuple[np.ndarray | None, float, float, str, float, np.ndarray | None]:
    """Валидация v4-параметров (contracted); валидные входы не меняют поведение."""
    if tp_rule not in _TP_RULES:
        raise ValueError(f"tp_rule {tp_rule!r} не в {_TP_RULES}")
    k_sl_f = float(k_sl)
    if not np.isfinite(k_sl_f):
        raise ValueError(f"k_sl {k_sl_f} не конечен (NaN/inf запрещены)")
    if k_sl_f < 0.0:
        raise ValueError(f"k_sl {k_sl_f} < 0")
    sl_floor_f = float(sl_floor)
    if not (0.0 < sl_floor_f <= 1.0):
        raise ValueError(f"sl_floor {sl_floor_f} вне (0, 1]")
    risk_cap = float(risk_sum_cap)
    if not (0.0 < risk_cap <= 1.0):
        raise ValueError(f"risk_sum_cap {risk_cap} вне (0, 1]")
    atr_arr = None if atr is None else np.asarray(atr, dtype=float)
    if atr_arr is not None and atr_arr.shape != (panel.n, panel.m):
        raise ValueError(f"atr shape {atr_arr.shape} != panel {(panel.n, panel.m)}")
    ws = None if w_scale is None else np.asarray(w_scale, dtype=float)
    if ws is not None:
        if ws.ndim != 1 or len(ws) != panel.n:
            raise ValueError(f"w_scale len {len(ws)} != panel.n {panel.n}")
        if not bool(np.all(np.isfinite(ws))):
            raise ValueError(f"w_scale содержит NaN/inf (все элементы обязаны быть конечными)")
        if np.any(ws < W_SCALE_MIN) or np.any(ws > W_SCALE_MAX):
            raise ValueError(f"w_scale вне [{W_SCALE_MIN}, {W_SCALE_MAX}] (s_t <= 1)")
    return atr_arr, k_sl_f, sl_floor_f, tp_rule, risk_cap, ws


def judge_hh_v4(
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
    atr: np.ndarray | None = None,
    k_sl: float = K_SL_DEFAULT,
    sl_floor: float = SL_FLOOR_DEFAULT,
    tp_rule: str = TP_RULE_DEFAULT,
    risk_sum_cap: float = RISK_SUM_CAP_DEFAULT,
    w_scale: np.ndarray | None = None,
) -> HHJudgedResult:
    """Прогнать горизонт-выровненный harness judge v2 + v4-механики по скору ``S``.

    Все параметры/семантика v2 (см. ``hh_harvest_judge.judge_hh``, ADR-0045)
    сохранены. Добавлено (v4):

    Args:
        atr: ATR20 ``(n, m)`` по собственным барам имени (``rolling(20,
            min_periods=8)`` по TR/prev; расчёт в вызывающем скрипте).
            ``None`` → per-trade стопы выключены (``SL_i = sl``).
        k_sl: множитель ATR в ``SL_i = max(sl_floor, k_sl·ATR20_i)``; ``<= 0`` →
            v2-семантика (``SL_i = sl``).
        sl_floor: нижняя граница per-trade SL (дефолт = v2 SL 2 %).
        tp_rule: ``'4sl'`` (TP = max(2·SL_i, tp_mult·SL_i) — при tp_mult=4 рабочая
            геометрия ``TP_i = 4·SL_i``, инвариант ``TP ≥ 2·SL`` по построению),
            ``'8pct'`` (TP = 8 % — только контроль: кап ``SL_i ≤ 4 %``),
            ``'max8_2sl'`` (max(8 %, 2·SL_i)), ``'2sl'`` (TP = 2·SL_i).
        risk_sum_cap: Σrisk-гейт ``Σ f_i <= risk_sum_cap·nav`` (f_i = w·SL_i);
            дефолт 5 % NAV (ADR-0038). Кандидат за лимитом → ``continue``.
        w_scale: по-слотовый масштаб веса ``(n,)``, ``s_t float <= 1.0``
            (волатильность-таргетинг ADR-0051); ``None`` → выключен. Вес после
            масштаба капится: ``w_i = min(nav/k·w_scale[s], RISK_F_CAP/SL_i)``
            (f_i ≤ 1.5 %·nav); пол ``f_i ≥ RISK_F_FLOOR`` (0.10 %·nav, ADR-0050).

    Returns:
        :class:`HHJudgedResult` (детерминированное). При v4-дефолтах
        (``atr=None, k_sl=0, tp_rule='4sl'``) — бит-в-бит judge v2.
    """
    (atr_arr, k_sl_f, sl_floor_f, tp_rule_s, risk_cap, ws) = _validate_v4_params(
        panel, atr, float(k_sl), float(sl_floor), str(tp_rule), float(risk_sum_cap), w_scale,
    )
    if tp_mult + 1e-12 < TP_MULT_MIN:
        raise ValueError(f"tp_mult < {TP_MULT_MIN}: нарушение инварианта TP ≥ 2×SL")
    if wall_cap and wall_cap > 2 * H and wall_cap != H:
        # ADR-0045: потолок ≤ 2×H; равенство H допускается (wall_cap == H валиден).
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

        # ---- guards (close NAV) ------------------------------------------------
        if guards:
            mtd = nav / month_start - 1.0
            rec = [day_close[x] for x in range(d - DD_LOOKBACK_DAYS, d) if x in day_close]
            rec.append(nav)
            dd21 = nav / max(max(rec), 1e-12) - 1.0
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
            if day_cash and pos:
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
                    trades.append((_r, s - p["s0"], "dstop", p["w"]))
                    trade_geo.append(dict(r=_r, held=int(s - p["s0"]), why="dstop", w=float(p["w"]),
                                          sd=int(p["sd"]), entry=float(p["entry"]),
                                          level=float(p["level"]), tp=float(p["tp"]), exit=float(x),
                                          s0=int(p["s0"]), secid=str(secids[col])))
                    del pos[col]
                eq[s] = cash
                nav = cash
        # ---- entries ------------------------------------------------------------
        risk_on = allow_arr is None or bool(allow_arr[s])
        allowed = risk_on and (not defensive) and (not day_stop) and (not day_cash)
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
                # v4: vol-targeting — масштаб веса слота (ADR-0051; s_t <= 1)
                if ws is not None:
                    w = w * float(ws[s])
                # v4: per-trade SL/TP (ADR-0049)
                if atr_arr is None or k_sl_f <= 0.0:
                    sl_i = sl
                else:
                    sg = atr_arr[s, col]
                    if not np.isfinite(sg):
                        continue
                    sl_i = max(sl_floor_f, k_sl_f * sg)
                if tp_rule_s == '8pct':
                    tp_i = 0.08
                elif tp_rule_s == 'max8_2sl':
                    tp_i = max(0.08, 2.0 * sl_i)
                elif tp_rule_s == '2sl':
                    tp_i = 2.0 * sl_i
                else:
                    tp_i = max(2.0 * sl_i, tp_mult * sl_i)
                # v4: cap TP>=2*SL (ADR-0049) — инвариант TP_i >= 2*SL_i конструктивен.
                #     '8pct': TP фикс. 8 % → SL_i <= 4 % (SL_floor/k_sl·ATR не ограничен);
                #     '2sl'/'4sl'/'max8_2sl' и parity-дефолты — no-op по построению.
                #     SL_i пересчитывается из капнутого значения → уровни и f_i=w·SL_i
                #     используют меньший (корректный) риск.
                sl_i = min(sl_i, tp_i / 2.0)
                # v4: вес-кап риска — f_i = w_i·SL_i <= 1.5 %·nav (ADR-0052/0038):
                #     w_i = min(nav/k·w_scale, RISK_F_CAP/SL_i); кэш-проверка по капнутому w.
                w = min(w, RISK_F_CAP / sl_i)
                f_i = w * sl_i
                if cash < w * (1 + cost):
                    break
                # v4: пол риска — f_i >= 0.10 %·nav (ADR-0050; при k=20): сделка ниже пола
                #     не открывается (на parity/8pct-кап/k=8-дефолтах — no-op).
                if f_i < RISK_F_FLOOR - 1e-12:
                    continue
                # v4: Σrisk-гейт — Σ f_i <= risk_sum_cap·nav (NAV-относительный)
                tot_f = sum(p["f"] for p in pos.values())
                if tot_f + f_i > risk_cap * nav + 1e-12:
                    continue
                units = w / fill
                fee = w * cost
                if sd == 1:
                    cash -= w + fee
                    lvl, tpl = fill * (1 - sl_i), fill * (1 + tp_i)
                else:
                    cash += w - fee
                    lvl, tpl = fill * (1 + sl_i), fill * (1 - tp_i)
                costs_total += fee
                pos[col] = dict(entry=fill, units=units, s0=s, level=lvl, tp=tpl, sd=sd,
                                w=w, f=f_i, own0=int(own_count[s, col]))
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
    return HHJudgedResult(
        metrics=metrics, eq=eq, trades=trades, trade_geo=trade_geo, pos_counts=pos_counts,
        n_attempts=n_attempts, n_missed_fill=n_missed_fill, n_entered=n_entered,
        defensive_hours=defensive_hours, daily_stop_hours=daily_stop_hours,
        daily_cash_hours=daily_cash_hours, costs=costs_total,
        audit=audit, liq_ok=liq_ok, liq_train_median_value=med_value, params=params,
    )


__all__ = [
    "HHJudgedResult", "judge_hh_v4", "build_entry_map", "train_liquidity_mask",
    "build_hourly_panels", "HourlyPanel",
    "K_SL_DEFAULT", "SL_FLOOR_DEFAULT", "TP_RULE_DEFAULT", "RISK_SUM_CAP_DEFAULT",
    "RISK_F_CAP", "RISK_F_FLOOR", "W_SCALE_MIN", "W_SCALE_MAX",
]
