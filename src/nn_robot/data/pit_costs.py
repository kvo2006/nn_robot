"""A1 (PLAN-20270101 «FULL-STACK»): PIT per-name/per-day trading costs from the 1m lake.

Издержки канон-книги в судье v6 — плоская ставка ``cost_bp=7.25`` бп/сторону на все
имена и годы (PRE-A1/parity). Этот модуль строит **PIT-честную** ставку per-name×per-day
из 1m-озера:

* ``H`` — эффективный полу-спред: per-day Roll (1984) из 1m close-to-close, PIT-медиана
  за предыдущие ``window_days`` торговых дней имени (строго до дня сделки) — то же ядро,
  что ``passive_fill.day_roll_half_spread`` + ``pit_h_per_bar`` (verif. F3);
* кросс-проверка: Corwin–Schultz (2012) high-low-close полу-спред на паре (D-2, D-1);
* ``commission`` — 0.05 %/сторона («Трейдер», акции, STATE §5);
* импакт — квадратный коренной закон ``impact = impact_coef * sigma_day * sqrt(participation)``,
  ``participation = w * NAV_rub / ADV_rub`` (PIT ADV за предыдущие ``window_days`` дней);
  фактический размер позиции ``w`` дбль судья изнутри по сделке.

Все величины день-в-день асчитаны **PIT**: для сделки в день ``D`` используются только
данные ``<= D-1`` (окна сдвинуты; знаменатель спреда — close_{D-1}). Единицы: спред/импакт/
комиссия — бп на сторону, sigma_day — доля (не бп).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from nn_robot.data.event_baseline import bar_days_msk
from nn_robot.data.passive_fill import day_roll_half_spread, pit_h_per_bar

# тариф «Трейдер», акции: 0.05 %/сторона (биржа включена) — STATE §5
COMMISSION_PCT_SIDE = 0.0005
COMMISSION_BP_SIDE = 10000.0 * COMMISSION_PCT_SIDE

# плоская ставка канона (PRE-A1): для fallback на отсутствующих ячейках
FLAT_COST_BP_SIDE = 7.25


def pit_h_by_day(close: np.ndarray, days: np.ndarray, *,
                 window_days: int, min_valid: int) -> dict[int, float]:
    """Per-{MSK-day} PIT Roll half-spread (price units) — канонический путь.

    Идентично ``event_baseline.read_pit_h_by_day`` (per-day Roll + PIT медиана за
    предыдущие ``window_days`` дней), но считает по уже загруженным массивам (один
    проход паркета).
    """
    roll = day_roll_half_spread(close, days, ddof=1, min_pairs=2)
    h_bar = pit_h_per_bar(days, roll, window=window_days, min_valid=min_valid)
    uniq, first = np.unique(days, return_index=True)
    out: dict[int, float] = {}
    for d0, i in zip(uniq, first):
        v = float(h_bar[i])
        if np.isfinite(v):
            out[int(d0)] = v
    return out


def corwin_schultz_half_spread_pair(hl: np.ndarray, ll: np.ndarray,
                                    hln: np.ndarray, lln: np.ndarray) -> float:
    """Corwin–Schultz (2012) полу-спред по паре соседних дней (в долях цены).

    Форма (The Journal of Finance 67(2), 719–760, eq. 22–24):

        beta  = ln(H_t/L_t)^2 + ln(H_{t+1}/L_{t+1})^2
        gamma = ln(max(H_t,H_{t+1}) / min(L_t,L_{t+1}))^2
        alpha = (sqrt(2*beta) - sqrt(beta)) / (3 - 2*sqrt(2)) - sqrt(gamma / (3 - 2*sqrt(2)))
        S     = 2*(exp(alpha) - 1)/(1 + exp(alpha))     # полный спред
        h     = S/2  (полу-спред)

    Отрицательный alpha (сильный тренд/гэп) -> S<=0 -> h=0 (клип). Без overnight-gap
    поправки — RAW оценка (для кросс-проверки Roll, не в книгу).
    """
    # тотальность: некорректный/нулевой/неположительный OHLC -> нет оценки (0)
    if not (np.isfinite(hl) and np.isfinite(ll) and np.isfinite(hln) and np.isfinite(lln)):
        return 0.0
    if min(hl, ll, hln, lln) <= 0.0 or ll > hl or lln > hln:
        return 0.0
    beta = float(np.log(hl / ll) ** 2 + np.log(hln / lln) ** 2)
    gamma = float(np.log(max(hl, hln) / min(ll, lln)) ** 2)
    if beta <= 0.0:
        return 0.0
    k = 3.0 - 2.0 * math.sqrt(2.0)          # ~0.17157
    alpha = (math.sqrt(2.0 * beta) - math.sqrt(beta)) / k \
        - math.sqrt(gamma / k)
    if not np.isfinite(alpha) or alpha <= 0.0:
        return 0.0
    try:  # exp(alpha) при огромном beta (данные-глюки) — OverflowError → нет оценки
        S = 2.0 * (math.exp(alpha) - 1.0) / (1.0 + math.exp(alpha))
    except OverflowError:
        return 0.0
    h = max(S / 2.0, 0.0)
    return float(h)


def pit_cost_frame(shares_root: Path | str, secid: str, *,
                   window_days: int = 20, min_valid: int = 5) -> pd.DataFrame | None:
    """Per-{MSK-day} PIT-издержки для одного имени из 1m-озера.

    Возвращает DataFrame, индексированный remove day-ордиником по ``bar_days_msk``
    (datetime64[D] c epoch), колонки:

    * ``close_prev`` — close последнего торгового дня < D (знаменатель спреда, PIT);
    * ``h_price``    — PIT Roll полу-спред в единицах цены;
    * ``h_bp``       — ``h_price / close_prev * 1e4`` (бп на сторону);
    * ``cs_half_bp`` — Corwin–Schultz полу-спред на паре (D-2, D-1) (бп; справочно);
    * ``adv_rub``    — PIT медиана дневного оборота ₽ за предыдущие ``window_days``;
    * ``sigma_day``  — PIT дневная волатильность (доля): std лог-доходностей
      close-to-close за предыдущие ``window_days`` дней (ddof=1);
    * ``n_olap_prev`` — сколько дней в PIT-окне (для диагностики покрытия).

    ``None`` когда файл имени отсутствует/нечитаем (gap покрытия).
    """
    path = Path(shares_root) / secid / "1m.parquet"
    if not path.exists():
        return None
    try:
        d = pd.read_parquet(path, columns=["begin", "open", "high", "low", "close", "value"])
    except Exception:  # noqa: BLE001 — отсутствие лейка = gap покрытия издержек
        return None
    if len(d) == 0:
        return None
    days = bar_days_msk(pd.to_datetime(d["begin"], utc=True))
    close = d["close"].to_numpy(dtype=float)
    high = d["high"].to_numpy(dtype=float)
    low = d["low"].to_numpy(dtype=float)
    value = d["value"].to_numpy(dtype=float)

    g = pd.DataFrame({
        "day": days,
        "close": close,
        "high": high,
        "low": low,
        "value": value,
    }).groupby("day").agg(
        close=("close", "last"), high=("high", "max"),
        low=("low", "min"), value=("value", "sum"),
    ).sort_index()
    g.index.name = "day_ord"
    darr = g["close"].to_numpy(dtype=float)
    day_ords = g.index.to_numpy(dtype=np.int64)

    out = pd.DataFrame(index=g.index)
    out["close_prev"] = pd.Series(darr, index=g.index).shift(1).to_numpy()
    # PIT Roll per-day
    hmap = pit_h_by_day(close, days, window_days=window_days, min_valid=min_valid)
    h_price = np.array([hmap.get(int(o), np.nan) for o in day_ords], dtype=float)
    out["h_price"] = h_price
    with np.errstate(divide="ignore", invalid="ignore"):
        out["h_bp"] = np.where(np.isfinite(h_price),
                               h_price / out["close_prev"] * 1e4, np.nan)
    # CS полу-спред на паре (D-2, D-1) — справочная кросс-проверка
    hl = g["high"].to_numpy(dtype=float)
    ll = g["low"].to_numpy(dtype=float)
    cs = np.full(len(g), np.nan)
    for i in range(2, len(g)):
        cs[i] = corwin_schultz_half_spread_pair(hl[i - 2], ll[i - 2], hl[i - 1], ll[i - 1])
    out["cs_half_bp"] = cs * 1e4
    # PIT median ADV и PIT sigma по строго предыдущим дням (shift(1) rolling)
    val_s = pd.Series(g["value"].to_numpy(dtype=float), index=g.index)
    out["adv_rub"] = val_s.rolling(window_days, min_periods=min_valid).median().shift(1).to_numpy()
    r = np.diff(np.log(darr))
    r = np.concatenate([[np.nan], r])
    r_s = pd.Series(r, index=g.index)
    out["sigma_day"] = (r_s.rolling(window_days, min_periods=min_valid)
                        .std(ddof=1).shift(1).to_numpy())
    out["n_olap_prev"] = (val_s.rolling(window_days, min_periods=1).count().shift(1)).to_numpy()
    return out


def panel_pit_matrices(panel, frames: Mapping[str, pd.DataFrame | None], *,
                       commission_bp_side: float = COMMISSION_BP_SIDE,
                       fallback_bp_side: float = FLAT_COST_BP_SIDE,
                       ) -> dict[str, np.ndarray]:
    """Отображение per-name/per-day издержек на сетку панели.

    ``panel`` — HourlyPanel (имеет ``secids``, ``slot_day`` — MSK-день слота).
    Возвращает ``(n, m)`` массивы, выровненные по ``panel.secids``:

    * ``cost_bp`` — спред + комиссия, бп/сторонa; для ячейки без PIT-данных:
      медианный спред имени (по его фрейму), если нет вовсе — ``fallback_bp_side``;
    * ``adv`` — PIT ADV ₽ (NaN где нет данных — judge пропустит импакт);
    * ``sigma`` — PIT дневная волатильность (доля), NaN где нет данных.
    """
    n = int(panel.n)
    m = int(panel.m)
    cost = np.full((n, m), fallback_bp_side, dtype=float)
    adv = np.full((n, m), np.nan, dtype=float)
    sigma = np.full((n, m), np.nan, dtype=float)

    # per-slot day ordinal (MSK), совпадает с bar_days_msk конвенцией
    slot_ord = np.array([
        np.datetime64(pd.Timestamp(ts), "D").astype("int64") for ts in panel.slot_day
    ], dtype=np.int64)

    secids = list(panel.secids)
    for col, name in enumerate(secids):
        fr = frames.get(name)
        if fr is None or len(fr) == 0:
            continue
        h_med = float(np.nanmedian(fr["h_bp"])) if np.isfinite(fr["h_bp"]).any() \
            else fallback_bp_side
        # быстрый lookup по индексу (day_ord -> позиция строки)
        ords = fr.index.to_numpy(dtype=np.int64)
        pos_of = {int(o): i for i, o in enumerate(ords)}
        hb = fr["h_bp"].to_numpy(dtype=float)
        advv = fr["adv_rub"].to_numpy(dtype=float)
        sig = fr["sigma_day"].to_numpy(dtype=float)
        for s in range(n):
            i = pos_of.get(int(slot_ord[s]))
            if i is None:
                continue
            hv = float(hb[i])
            cost[s, col] = (hv if np.isfinite(hv) else h_med) + commission_bp_side
            av = float(advv[i])
            if np.isfinite(av):
                adv[s, col] = av
            sv = float(sig[i])
            if np.isfinite(sv):
                sigma[s, col] = sv
    return {"cost_bp": cost, "adv": adv, "sigma": sigma}
