"""Judge v6 — per-slot rank gate (N0, PLAN-20261230 «SIGNAL-RESET» rev.3).

``judge_hh_v6`` is an exact fork of ``judge_hh_v5`` (SURGE-2/TANDEM-5, ADR-0055) with
ONE new parameter ``rank_gate`` (N0, PLAN-20261230 «SIGNAL-RESET» rev.3): when
``rank_gate=True`` the slot entry gate is the **per-slot rank** gate — there is NO
absolute threshold ``|G| >= const`` and ``MIN_NAMES_PER_SLOT`` is checked BEFORE entry,
on the valid names of the slot (only the names inside the slot compete, ranked by
``|s − μ|`` as in v4/v5). When ``rank_gate=False`` (default) the behaviour is
**bit-for-bit == judge_hh_v5** (mandatory parity test).

HONESTY NOTE (verification A2, 2026-12-30): inside ``judge_hh_v6`` the ``rank_gate=True``
and ``rank_gate=False`` branches are behaviorally identical (byte-identical fin-list,
MIN_NAMES check and ordering) — the flag is a **semantic marker**, not a switch.
The absolute-price-level gate ``|G| >= thr`` never lived inside the judge: it was applied
by the CALLER before the judge (``g5_judge.deploy_score(thr)`` / ``measure_universe``,
train-q85 default). The N0 fix therefore lives in the deploy path of the measuring
scripts (``g6_n0_judge_20261230.py`` / ``g6_n1_decay_20261230.py``: ``deploy_thr=None`` =
full score to the judge, no abs threshold). Keep that contract when wiring future steps:
``rank_gate=True`` means "caller must NOT apply an absolute |G| threshold".

All v5/v4 mechanics are unchanged: conviction sizing (``w = nav · W_RANK``), hard
monthly floor (``floor_mtd``), per-trade ATR stops, weight-cap ``f_i <= 1.5 %·nav``,
risk floor ``f_i >= 0.10 %·nav``, ``Σrisk <= 5 %·nav``, vol-targeting ``w_scale`` and
the ADR-0067 flags ``risk_cap_nav``/``cash_break``. With every v5-default ON
(``sizing_dec=None, floor_mtd=None, rank_gate=False``) ``judge_hh_v6`` reproduces
``judge_hh_v5`` and ``judge_hh_v4`` **bit-for-bit**.

Module-level constants/validation are reused from ``surge_judge_v4`` (frozen; never
modified here): ``K_SL_DEFAULT``, ``SL_FLOOR_DEFAULT``, ``TP_RULE_DEFAULT``,
``RISK_SUM_CAP_DEFAULT``, ``RISK_F_CAP``, ``RISK_F_FLOOR``, ``W_SCALE_MIN/MAX`` and
``_validate_v4_params``; the v2 imports (``hh_harvest_judge``/``hg_hourly_judge``)
mirror v4 exactly.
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
from nn_robot.signal.surge_judge_v4 import (
    K_SL_DEFAULT,
    RISK_F_CAP,
    RISK_F_FLOOR,
    RISK_SUM_CAP_DEFAULT,
    SL_FLOOR_DEFAULT,
    TP_RULE_DEFAULT,
    W_SCALE_MAX,
    W_SCALE_MIN,
    _validate_v4_params,
)

# v5: диапазоны новых параметров (ADR-0055)
SIZING_DEC_MIN = 0.0          # 0 < dec <= 1 (строгий пол для дерекции)
SIZING_DEC_MAX = 1.0
FLOOR_MTD_MIN = -1.0          # -1 < floor_mtd < 0 (жёсткий месячный пол)
FLOOR_MTD_MAX = 0.0


def _validate_v6_params(
    panel: HourlyPanel,
    atr: np.ndarray | None,
    k_sl: float,
    sl_floor: float,
    tp_rule: str,
    risk_sum_cap: float,
    w_scale: np.ndarray | None,
    sizing_dec: float | None,
    floor_mtd: float | None,
) -> tuple[np.ndarray | None, float, float, str, float, np.ndarray | None,
           float | None, float | None]:
    """V4-валидация (``_validate_v4_params``) + валидация параметров v5 (fail-fast)."""
    atr_arr, k_sl_f, sl_floor_f, tp_rule_s, risk_cap, ws = _validate_v4_params(
        panel, atr, float(k_sl), float(sl_floor), str(tp_rule), float(risk_sum_cap), w_scale,
    )
    if sizing_dec is not None:
        dec_f = float(sizing_dec)
        if not np.isfinite(dec_f):
            raise ValueError(f"sizing_dec {dec_f} не конечен (NaN/inf запрещены)")
        if not (SIZING_DEC_MIN < dec_f <= SIZING_DEC_MAX):
            raise ValueError(f"sizing_dec {dec_f} вне (0, {SIZING_DEC_MAX}]")
    else:
        dec_f = None
    if floor_mtd is not None:
        fl_f = float(floor_mtd)
        if not np.isfinite(fl_f):
            raise ValueError(f"floor_mtd {fl_f} не конечен (NaN/inf запрещены)")
        if not (FLOOR_MTD_MIN < fl_f < FLOOR_MTD_MAX):
            raise ValueError(f"floor_mtd {fl_f} вне ({FLOOR_MTD_MIN}, 0)")
    else:
        fl_f = None
    return atr_arr, k_sl_f, sl_floor_f, tp_rule_s, risk_cap, ws, dec_f, fl_f


def judge_hh_v6(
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
    cost_mat: np.ndarray | None = None,
    adv_mat: np.ndarray | None = None,
    sigma_mat: np.ndarray | None = None,
    impact_coef: float = 0.0,
    nav_rub: float = 250_000.0,
    warmup_days: int = WARMUP_DAYS,
    cluster: dict[str, str] | None = None,
    start: int | None = None,
    atr: np.ndarray | None = None,
    k_sl: float = K_SL_DEFAULT,
    sl_floor: float = SL_FLOOR_DEFAULT,
    tp_rule: str = TP_RULE_DEFAULT,
    risk_sum_cap: float = RISK_SUM_CAP_DEFAULT,
    w_scale: np.ndarray | None = None,
    sizing_dec: float | None = None,
    floor_mtd: float | None = None,
    risk_cap_nav: bool = False,
    cash_break: bool = True,
    rank_gate: bool = False,
) -> HHJudgedResult:
    """Прогнать judge v5 + per-slot rank gate по скору ``S``.

    Все параметры/семантика ``judge_hh_v5`` сохранены (см. docstring модуля; v5 —
    форк v4, ADR-0052/0051/0050/0049]. Добавлено (v6):

    Args:
        sizing_dec: база весов убеждённости ``W_RANK ∝ dec^j`` (ΣW_RANK = 1);
            ``None`` → равные веса ``w = nav/k`` (бит-в-бит v4). Валиден
            ``0 < dec <= 1``.
        floor_mtd: жёсткий месячный пол — при ``mtd <= floor_mtd`` закрыть все
            позиции по close и запретить входы до конца месяца (флаг сбрасывается
            на смене месяца). ``None`` → поведение v4. Валиден ``-1 < floor < 0``.
        risk_cap_nav: ``True`` — исправить единицы риск-капа (ADR-0067): пер-позиционный
            кап ``w_i <= RISK_F_CAP·nav / SL_i`` и пол ``f_i >= RISK_F_FLOOR·nav``
            считаются от **текущего** NAV (как и заявлено в ADR-0038/0052: ``f_i <= 1.5 %·nav``);
            ``False`` — унаследованное поведение v4/v5 (константа 0.015 в единицах
            начального капитала), бит-в-бит parity с ``judge_hh_v4`` сохраняется.
        cash_break: ``True`` (дефолт, parity) — при ``cash < w·(1+cost)`` цикл входов
            прерывается (``break``); ``False`` — ``continue`` (пробуем следующего
            кандидата с меньшим рангом/весом), чтобы книга не оставалась недоинвестированной
            из-за веса ранга 1 (ADR-0067).
        rank_gate (v6, N0): ``True`` — per-slot rank-гейт: абсолютного порога
            ``|G| >= const`` НЕТ и ``MIN_NAMES_PER_SLOT`` проверяется ДО гейта, по
            валидным именам слота (входы — по рангу ``|s − μ|`` уже внутри слота);
            ``False`` — бит-в-бит поведение ``judge_hh_v5`` (валидность + мин. числа
            имён по ячейкам скора как в v4/v5).

    Returns:
        :class:`HHJudgedResult` (детерминированное). При v5-дефолтах
        (``sizing_dec=None, floor_mtd=None, rank_gate=False``) — бит-в-бит
        ``judge_hh_v5`` / ``judge_hh_v4``.
    """
    (atr_arr, k_sl_f, sl_floor_f, tp_rule_s, risk_cap, ws,
     dec_f, floor_f) = _validate_v6_params(
        panel, atr, float(k_sl), float(sl_floor), str(tp_rule), float(risk_sum_cap),
        w_scale, sizing_dec, floor_mtd,
    )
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

    # A1 (PLAN-20270101): per-name/per-day PIT costs. ``cost_mat`` is (n, m) bp/side,
    # indexed by slot (entry/exit slot) x name, replacing the flat ``cost_bp``. When
    # ``None`` -> flat ``cost_bp`` (bit-for-bit parity). Optional square-root market
    # impact: impact_frac = impact_coef * sigma_day_fraction * sqrt(participation),
    # participation = actual position w * NAV_rub / adv_mat[slot, name] (PIT ADV).
    _cm: np.ndarray | None = None
    if cost_mat is not None:
        _cm = np.asarray(cost_mat, dtype=float) / 1e4
        if _cm.shape != (n, m):
            raise ValueError(f"cost_mat shape {_cm.shape} != panel {n}x{m}")
    _adv = None if adv_mat is None else np.asarray(adv_mat, dtype=float)
    _sig = None if sigma_mat is None else np.asarray(sigma_mat, dtype=float)
    if impact_coef > 0.0 and (_adv is None or _sig is None):
        raise ValueError("impact_coef > 0 requires adv_mat and sigma_mat")

    def _side_cost(s_: int, col_: int, w_: float) -> float:
        """Per-side cost (fraction of notional): PIT cost_mat at (s_, col_) or flat."""
        c = cost if _cm is None else float(_cm[s_, col_])
        if impact_coef > 0.0:
            adv = float(_adv[s_, col_])
            sig = float(_sig[s_, col_])
            if np.isfinite(sig) and np.isfinite(adv) and adv > 0.0:
                part = float(np.clip(w_ * nav_rub / adv, 1e-4, 0.5))
                c += float(impact_coef * sig * np.sqrt(part))
        return c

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

    # v5: conviction weights (ADR-0055 §3.2) — вычисляются ПЕРЕД циклом по слотам
    w_rank = None
    if dec_f is not None:
        _wr = np.array([dec_f ** j for j in range(k)])
        w_rank = _wr / np.sum(_wr)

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
    # v5: жёсткий месячный пол (ADR-0055 §3.3, ADR-0048)
    month_floor = False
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
            fee = gross * _side_cost(s, col, p["w"])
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
            # v5: сброс месячного пола при смене месяца (ADR-0055 §3.3)
            month_floor = False
            month_start = eq[s - 1] if np.isfinite(eq[s - 1]) else cash

        # ---- guards (close NAV) ------------------------------------------------
        if guards:
            mtd = nav / month_start - 1.0
            # v5: жёсткий месячный пол — при mtd <= floor закрыть всё и стоп-входы
            if floor_f is not None and mtd <= floor_f:
                month_floor = True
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
            # v5: месячный пол закрывает позиции по close, как day_cash (ADR-0048)
            if (day_cash or month_floor) and pos:
                for col in list(pos.keys()):
                    p = pos[col]
                    x = C[s, col]
                    if not np.isfinite(x):
                        continue
                    gross = p["units"] * x
                    fee = gross * _side_cost(s, col, p["w"])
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
        # v5: месячный пол блокирует новые входы до конца месяца
        allowed = (risk_on and (not defensive) and (not day_stop) and (not day_cash)
                   and (not month_floor))
        if allowed and len(pos) < k:
            row = S_arr[s]
            if rank_gate:
                # v6 (N0): per-slot rank-гейт — абсолютного порога |G|>=const нет;
                # MIN_NAMES_PER_SLOT проверяется ДО гейта, по валидным именам слота.
                fpre = np.isfinite(row) & np.isfinite(C[s])
                if sides_arr is not None:
                    fpre = fpre & (sides_arr[s] != 0)
                if liq:
                    fpre = fpre & liq_ok
                if int(fpre.sum()) < MIN_NAMES_PER_SLOT:
                    continue
                idx = np.flatnonzero(fpre)
                mu = float(np.mean(row[idx])) if signed else 0.0
                if signed or sides_arr is not None:
                    order = idx[np.argsort(-np.abs(row[idx] - mu), kind="stable")]
                else:
                    order = idx[np.argsort(-row[idx], kind="stable")]
            else:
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
            # v5: enumerate — ранг убеждённости r_i (ADR-0055 §3.1)
            for _rank, col_idx in enumerate(order, start=1):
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
                # v5: сайзинг по убеждённости — w = nav·W_RANK[rank−1] (ΣW=1);
                #     sizing_dec=None → ровно «nav / k» (мантисса бит-в-бит v4)
                if dec_f is None:
                    w = nav / k
                else:
                    w = nav * float(w_rank[min(_rank, k) - 1])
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
                sl_i = min(sl_i, tp_i / 2.0)
                # v4: вес-кап риска — f_i = w_i·SL_i <= 1.5 %·nav (ADR-0052/0038):
                #     w_i = min(nav/k·w_scale, RISK_F_CAP/SL_i); кэш-проверка по капнутому w.
                # ADR-0067: risk_cap_nav=True — кап и пол считаются от ТЕКУЩЕГО nav
                # (иначе константа 0.015 = 1.5 % начального капитала; баг единиц v4/v5).
                cap_risk = RISK_F_CAP * nav if risk_cap_nav else RISK_F_CAP
                w = min(w, cap_risk / sl_i)
                f_i = w * sl_i
                if cash < w * (1 + _side_cost(s, col, w)):
                    # ADR-0067: cash_break=False — не выходим из цикла, а пробуем
                    # следующего кандидата (меньший ранг ⇒ меньший вес): иначе при
                    # conviction-сайзинге книга остаётся недоинвестированной (≈50 % NAV).
                    if cash_break:
                        break
                    continue
                # v4: пол риска — f_i >= 0.10 %·nav (ADR-0050; при k=20): сделка ниже пола
                #     не открывается (на parity/8pct-кап/k=8-дефолтах — no-op).
                floor_risk = RISK_F_FLOOR * nav if risk_cap_nav else RISK_F_FLOOR
                if f_i < floor_risk - 1e-12:
                    continue
                # v4: Σrisk-гейт — Σ f_i <= risk_sum_cap·nav (NAV-относительный)
                tot_f = sum(p["f"] for p in pos.values())
                if tot_f + f_i > risk_cap * nav + 1e-12:
                    continue
                units = w / fill
                fee = w * _side_cost(s, col, w)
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
        "sizing_dec": (None if dec_f is None else float(dec_f)),
        "floor_mtd": (None if floor_f is None else float(floor_f)),
    }
    if risk_cap_nav:
        params["risk_cap_nav"] = True   # ADR-0067 (ключ только при True — parity payload)
    if not cash_break:
        params["cash_break"] = False    # ADR-0067 (ключ только при не-дефолте — parity payload)
    if rank_gate:
        params["rank_gate"] = True      # v6 (N0): ключ только при True — parity payload
    if cost_mat is not None:
        params["cost_mat"] = True       # A1: ключ только при врезке PIT-издержек
    if impact_coef > 0.0:
        params["impact_coef"] = float(impact_coef)
        params["nav_rub"] = float(nav_rub)
    return HHJudgedResult(
        metrics=metrics, eq=eq, trades=trades, trade_geo=trade_geo, pos_counts=pos_counts,
        n_attempts=n_attempts, n_missed_fill=n_missed_fill, n_entered=n_entered,
        defensive_hours=defensive_hours, daily_stop_hours=daily_stop_hours,
        daily_cash_hours=daily_cash_hours, costs=costs_total,
        audit=audit, liq_ok=liq_ok, liq_train_median_value=med_value, params=params,
    )


__all__ = [
    "HHJudgedResult", "judge_hh_v6", "build_entry_map", "train_liquidity_mask",
    "build_hourly_panels", "HourlyPanel",
    "K_SL_DEFAULT", "SL_FLOOR_DEFAULT", "TP_RULE_DEFAULT", "RISK_SUM_CAP_DEFAULT",
    "RISK_F_CAP", "RISK_F_FLOOR", "W_SCALE_MIN", "W_SCALE_MAX",
    "SIZING_DEC_MIN", "SIZING_DEC_MAX", "FLOOR_MTD_MIN", "FLOOR_MTD_MAX",
    "_validate_v6_params",
]
