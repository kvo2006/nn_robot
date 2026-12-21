"""Harness ``judge v2`` (horizon-exit) — второй канонический часовой судья (H0, PLAN-20261220t).

ADR-0045 (принято владельцем 2026-12-20 после верификации V): горизонт-выровненный harness для
часового кросс-секционного объекта 153u (HARVESTER-1H). Детерминированный numpy-судья — точный
порт верифицированного ``sim()`` из ``scripts/diag/hh_p0_verify.py`` (реалистичный harness,
числа раздела «V» отчёта ``reports/hh-p0-20261220.md`` — мост-инвариант H0).

Параметры заморожены **до кода** (пре-рег T-20261220-67; ADR-0045 §2–§3):

* ``k = 5``, ``sides ∈ {0, +1, −1}`` (двусторонние ставки long/short, gross ≤ 100 % без плеча);
* геометрия: ``SL = sl`` (дефолт 2.0 %; ATR-производная 1.5–3.0 % — параметр), ``TP = tp_mult × SL``
  (инвариант ``TP ≥ 2×SL`` всегда — ``tp_mult ≥ 2`` по построению, проверяется в тестах; шорт зеркально);
* ``H ∈ {4, 8, 24}`` **собственных** баров имени; ``wall_cap ≤ 2×H`` wall-clock слотов (потолок удержания);
* выход: первый тач SL/TP (**SL-first** при обоих в одном баре) либо по времени = собственные бары ``H``
  ИЛИ потолок ``wall_cap``; **gap-fill** — бар открылся ЗА уровнем → исполнение по open (для стопа хуже,
  для цели лучше);
* доходность сделки ``r = side × (exit/entry − 1)`` (шорт — НЕ ``entry/exit − 1``);
* вход T+7 минут (ADR-0040): цена = первый 1m-бар ≥ решение+delay из ``entry_table``
  (последний час name-day → следующий торговый день, next-session fill);
* издержки ``7.25 бп/сторона`` (дефолт), ``weight = nav/k`` (f_i = w×sl ≤ 1.5 %, Σrisk ≤ 5 % при
  k=5, sl ≤ 2 % — смотри §метрики); ≤ 1 на кластер (опционально ``cluster``);
* guards по **close NAV**: дневной стоп −2 % (запрет входов) / −3 % (кэш, ликвидация по close),
  чекпоинт −3 % (месяц / 21 торг. день по дневным close) → defensive со state-based release
  (релиз при не-триггере — семантика верификации V);
* отсутствие фила у кандидата → **пропуск кандидата** (не отмена слота, без ``break``);
* **PIT-фильтр ликвидности**: медианный часовой оборот по train (``hidx ≤ 2023-09-12 23:00``,
  граница train/val плана) ≥ ``LIQ_MIN_VALUE`` = 3 млн ₽ (порог зафиксирован в H0);
* ``warmup 60`` торговых дней (пропуск первых 60 day-рангов).

Инварианты: `test` (≥ 2025-04-24) не читается (панель assert в ``build_hourly_panels`` + аудит
``n_test_in_aggregates=0``); детерминизм (без RNG, ``kind="stable"``); CPU-only; TP≥2×SL в каждой
сделке; missed ≤ 1 %; cost drag ≤ 0.30 %/мес (отчёт). Утечек нет (верификация V: перемешанные
ярлыки ≈ random, сдвинутый таргет ≈ шум) — моделированию проверки не нужны.

Канонический судья ``judge_rollout_hourly`` (``hg_hourly_judge``) НЕ отменён — отчёт по нему
публикуется рядом (ADR-0045). ``test`` не сжигается до H5 (ADR-0044).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from nn_robot.signal.hg_hourly_judge import HourlyPanel, build_hourly_panels  # noqa: F401 (re-export)
from nn_robot.signal.hg_portfolio_metrics import VAL_END

# ---------------------------------------------------------------------------
# frozen parameters (pre-reg T-20261220-67, ADR-0045; do not tune)
# ---------------------------------------------------------------------------

COST_BP_PER_SIDE = 7.25            # фиксированные издержки на сторону (канон судьи; 14.5 бп RT)
K_DEFAULT = 5                      # максимальное число позиций
SL_DEFAULT = 0.02                  # дефолтный SL 2 % of entry
TP_MULT_MIN = 2.0                  # инвариант TP >= 2 × SL (всегда, шорт зеркально)
H_DEFAULT = 8                      # собственных часовых баров удержания
WALL_CAP_MAX_MULT = 2.0            # потолок wall-clock слотов <= 2 × H
LIQ_MIN_VALUE = 3_000_000.0        # PIT-фильтр ликвидности: медианный часовой оборот train >= 3 млн ₽
TRAIN_LIQ_END = pd.Timestamp("2023-09-12 23:00")   # граница train/val плана (ликвида-трон train)
WARMUP_DAYS = 60                   # пропуск первых 60 торговых дней (probe parity)
FILL_DELAY_MIN = 7                 # вход не раньше T+7 мин (ADR-0040)
MIN_NAMES_PER_SLOT = 10            # минимум кандидатов в слоте для входа (parity sim())
DAY_STOP_2PCT = 0.02               # дневной стоп: запрет входов до конца дня
DAY_CASH_3PCT = 0.03               # дневной стоп: ликвидация в кэш по close
CHECKPOINT_3PCT = 0.03             # чекпоинт −3 % (месяц / 21 торг. день) -> defensive
DD_LOOKBACK_DAYS = 21              # окно просадки по дневным close
MIN_F_BP = 0.0025                  # нижняя граница риска на позицию 0.25 % (ADR-0038)
RISK_F_CAP = 0.015                 # 1.5 % риск на позицию (ADR-0038)
RISK_SUM_CAP = 0.05                # суммарный риск <= 5 % (ADR-0038)

_REASONS = ("sl", "tp", "time", "dstop")


@dataclass
class HHJudgedResult:
    """Детерминированный результат ``judge_hh`` (метрики + траектория + аудит).

    ``trades`` — список кортежей ``(r, held_slots, reason, w)``: ``r`` — доходность сделки
    ``side×(exit/entry − 1)``, ``held_slots`` — wall-clock слоты удержания, ``reason`` —
    ``sl/tp/time/dstop``, ``w`` — вес позиции (доля NAV на входе, ``nav/k``).
    """

    metrics: dict
    eq: np.ndarray                       # по-слотовый equity (NaN до warmup)
    trades: list[tuple]
    pos_counts: np.ndarray               # по-слотовое число позиций
    n_attempts: int
    n_missed_fill: int
    n_entered: int
    defensive_hours: int
    daily_stop_hours: int
    daily_cash_hours: int
    costs: float
    audit: dict
    trade_geo: list[dict] = field(default_factory=list)  # per-trade entry/level/tp/exit (для тестов/проверок)
    # траектория ликвидности (для отчёта/аудита PIT)
    liq_ok: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))
    liq_train_median_value: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    params: dict = field(default_factory=dict)


def build_entry_map(entry_table: pd.DataFrame, *, delay_min: int = FILL_DELAY_MIN) -> dict:
    """``(secid, day_ts, hour) -> entry_open`` для ``delay_min`` (has=True только)."""
    ep: dict[tuple, float] = {}
    if entry_table is None or len(entry_table) == 0:
        return ep
    sub = entry_table[entry_table["delay_min"] == delay_min] \
        if "delay_min" in entry_table.columns else entry_table
    for r in sub.itertuples(index=False):
        if bool(r.has):
            key = (str(r.secid), pd.Timestamp(r.day), int(r.hour))
            ep[key] = float(r.entry_open)
    return ep


def train_liquidity_mask(panel: HourlyPanel, *, train_end: pd.Timestamp = TRAIN_LIQ_END,
                         min_value: float = LIQ_MIN_VALUE) -> np.ndarray:
    """PIT-маска ликвидности: медианный часовой оборот по train ≥ ``min_value``.

    Фильтр считается ТОЛЬКО по train-периоду (``hidx ≤ train_end``, граница сплита плана),
    ``test``/val не участвуют ⇒ PIT. Возвращает ``(m,)`` bool; имя без медианы — False.
    """
    _trm = np.asarray(panel.hidx <= train_end)
    if not _trm.any():
        return np.zeros(panel.m, dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns (name w/o value in train)
        med_val = np.nanmedian(np.where(_trm[:, None], panel.value, np.nan), axis=0)
    return np.isfinite(med_val) & (med_val >= min_value)


def _own_bar_count(panel: HourlyPanel) -> np.ndarray:
    """Кумулятивное число валидных баров имени по слотам (для time-exit by own bars)."""
    return np.cumsum(panel.valid.astype(np.int64), axis=0)


def judge_hh(
    panel: HourlyPanel,
    S: np.ndarray | pd.DataFrame,
    entry_table: pd.DataFrame | None = None,
    entry_map: dict | None = None,
    *,
    k: int = K_DEFAULT,
    sl: float = SL_DEFAULT,
    tp_mult: float = TP_MULT_MIN,
    H: int = H_DEFAULT,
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
) -> HHJudgedResult:
    """Прогнать горизонт-выровненный harness ``judge v2`` по скору ``S``.

    Args:
        panel: часовой панель ``HourlyPanel`` (из ``build_hourly_panels``).
        S: скор ``(n, m)`` (плотный ndarray или DataFrame). NaN = нет сигнала (не кандидат).
        entry_table: таблица заполнения (cols ``secid/day/hour/delay_min/entry_open/has``);
            используется ``delay_min = FILL_DELAY_MIN`` (T+7 мин). Либо ``entry_map`` напрямую.
        entry_map: готовый ``{(secid, day_ts, hour): entry_open}`` (приоритет над entry_table).
        k: число позиций (≤1 на кластер — опция ``cluster``).
        sl: SL как доля entry (дефолт 2 %). TP = ``tp_mult×sl`` (≥ 2×SL by default).
        tp_mult: кратность TP/SL (инвариант ``TP ≥ 2×SL``).
        H: собственных баров удержания (time-exit).
        wall_cap: потолок wall-clock слотов (≤ 2×H); 0 = без потолка.
        signed: True → ставка ``sign(score − μ_слота)``, отбор top-k по |score−μ|; False → long-only
            top-k по score. Игнорируется в ячейках, заданных ``sides``.
        sides: опциональная ``(n, m)`` int {0, ±1} — принудительные ставки (0 = никогда);
            если задана, для ячейки приоритет над ``signed``.
        gap_fill: выход по open, если бар открылся за уровнем (обязателен по верификации V).
        own_bar_time: time-exit по собственным барам имени (иначе wall-clock слоты).
        liq: PIT-фильтр ликвидности (медианный часовой оборот train ≥ лимита).
        liq_min_value: порог оборота (зафиксирован 3 млн ₽ в H0).
        liq_train_end: граница train по hidx для медианы оборота.
        guards: суточные/чековые guardrail'ы (close NAV).
        allow: по-слотовый risk-on маска (None = всегда risk-on).
        cost_bp: издержки одной стороны, бп.
        warmup_days: пропуск первых N торговых дней (parity 60).
        cluster: ``{secid: cluster}`` — ≤1 позиция на кластер (None = без ограничения).
        start: явный индекс стартового слота (перекрывает warmup_days).

    Returns:
        :class:`HHJudgedResult` (детерминированное).
    """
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


def _hh_metrics(panel: HourlyPanel, eq: np.ndarray, trades: list[tuple],
                costs_total: float, n: int, start: int) -> dict:
    """Детерминированный metric block judge v2 (семантика верификации V)."""
    s_eq = pd.Series(eq, index=panel.hidx).dropna()
    mret = s_eq.resample("ME").last().pct_change().dropna()
    dd = (s_eq / s_eq.cummax() - 1.0).min() if len(s_eq) else 0.0
    tr = pd.DataFrame(trades, columns=["r", "hh", "why", "w"]) if trades \
        else pd.DataFrame(columns=["r", "hh", "why", "w"])
    n_m = max(len(mret), 1)
    avg_eq = float(s_eq.mean()) if np.isfinite(s_eq).any() else 1.0
    hours_finite = max(n - start, 1)
    cost_drag = float(costs_total) / max(avg_eq, 1e-9) / n_m * 100
    return {
        "final_equity": round(float(s_eq.iloc[-1]), 4) if len(s_eq) else None,
        "monthly_mean_pct": round(float(mret.mean() * 100), 3) if len(mret) else None,
        "monthly_p5_pct": round(float(mret.quantile(0.05) * 100), 2) if len(mret) else None,
        "monthly_worst_pct": round(float(mret.min() * 100), 2) if len(mret) else None,
        "monthly_std_pct": round(float(mret.std() * 100), 3) if len(mret) > 1 else None,
        "max_drawdown_pct": round(float(dd * 100), 2),
        "months": int(len(mret)),
        "trades_total": int(len(tr)),
        "trades_per_month": round(float(len(tr) / n_m), 2) if n_m else None,
        "avg_hold_slots": round(float(tr["hh"].mean()), 1) if len(tr) else None,
        "hold_p90_slots": round(float(tr["hh"].quantile(0.9)), 1) if len(tr) else None,
        "hold_max_slots": int(tr["hh"].max()) if len(tr) else None,
        "avg_weight": round(float(tr["w"].mean()), 4) if len(tr) else None,
        "ev_per_trade_bp": round(float(tr["r"].mean() * 1e4), 1) if len(tr) else None,
        "sum_wr_pct": round(float((tr["w"] * tr["r"]).sum() * 100), 2) if len(tr) else None,
        "cost_drag_pct_per_month": round(cost_drag, 3),
        "exit_mix": {k2: int(v) for k2, v in tr["why"].value_counts().items()} if len(tr) else {},
    }


__all__ = [
    "HHJudgedResult", "judge_hh", "build_entry_map", "train_liquidity_mask",
    "build_hourly_panels", "HourlyPanel",
    "COST_BP_PER_SIDE", "K_DEFAULT", "SL_DEFAULT", "TP_MULT_MIN", "H_DEFAULT",
    "WALL_CAP_MAX_MULT", "LIQ_MIN_VALUE", "TRAIN_LIQ_END", "WARMUP_DAYS",
    "FILL_DELAY_MIN", "MIN_NAMES_PER_SLOT",
]
