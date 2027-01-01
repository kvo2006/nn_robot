"""A2 (PLAN-20270101): нарезка test-сегмента по конвенции календаря (RULES §3).

Панель ``g5-20261230`` жёстко обрезана ``VAL_END = 2025-04-23`` (n_test=0).
Текущий заповедник 2025-10-01…2026-12-07 = 397 дн = 18.6 % всех / 15.3 % будних —
нарушает «``test`` ≤ 15 %». Здесь — чистая логика пере-нарезки: ``test`` = последние
``floor(0.15·N)`` торговых дней озера (строгий лимит; round-up может давать > 15 %,
например 320/2133 = 15.002 % — запрещён). Плюс freed-окно (буфер+старый заповедник
→ train/val) и purge/embargo (``H_метки + lookback`` торговых дней).

Конвенции (ADR-0088):
  (а) все дни        — 319/2133 = 14.9555 % ≤ 15 % -> test = 2025-12-26…2026-12-07;
  (б) только будни   — 298/1990 = 14.9749 % ≤ 15 % -> test = 2025-10-09…  (fallback).
Выбор — (а): максимально открывает новейший режим и строго соблюдает лимит.

Единицы: day-ординалы — MSK-день-с-эпохи (``bar_days_msk`` конвенция, days since
epoch, np.datetime64[ns] astype int64 / 86400e9 эквивалент).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# старый режим (панель g5-20261230 / заповедник ADR-0068/0088)
VAL_END = pd.Timestamp("2025-04-23")            # панель train+val жёстко ≤ этого дня
OLD_BUFFER_START = pd.Timestamp("2025-04-24")   # буфер 147 дней (не читался)
OLD_RESERVE_START = pd.Timestamp("2025-10-01")  # старый заповедник (не читался)
LAKE_LAST = pd.Timestamp("2026-12-07")          # последний день озера (ADR-0068)

# purge/embargo (RULES §3): H_метки + lookback признаков
H_LABEL_TRADING_DAYS = 1        # судья v6 H=24 ч = 1 торг. день (барьер до 24 слотов)
LOOKBACK_TRADING_DAYS = 20      # статистики 20–63 дн; NN-окно 96 слотов = 4 дн < 20
EMBARGO_TRADING_DAYS = H_LABEL_TRADING_DAYS + LOOKBACK_TRADING_DAYS  # = 21

# канонический размер календаря озера (ADR-0088): 300 имён, 1m
LAKE_TOTAL_DAYS = 2133


def to_day_ts(ordinal: int) -> pd.Timestamp:
    """MSK-день-ординал (days-since-epoch) -> Timestamp."""
    return pd.to_datetime(np.datetime64(int(ordinal), "D"))


def compute_split(ords: np.ndarray, weekdays_only: bool) -> dict:
    """``test`` = последние ``floor(0.15·N)`` дней; границы + доли + ассерт ≤ 15 %.

    ``ords`` — отсортированный массив MSK-день-ординалов (unique, ascending).
    Возвращает dict с  «boundary» (1-й день test), «first»/«last» (ординалы),
    «span», «n_days», «test_n_days», «test_share».
    """
    ords = np.asarray(ords, dtype=np.int64)
    dts = pd.DatetimeIndex(pd.to_datetime(ords.astype("datetime64[D]")))
    if weekdays_only:
        sel = dts.weekday < 5
        ords = ords[sel]
        dts = dts[sel]
    n = int(len(ords))
    test_n = int(np.floor(0.15 * n))
    share = test_n / n
    assert share <= 0.15 + 1e-12, f"test_share {share} > 0.15 (test ≤ 15 % нарушен)"
    if test_n == 0:
        return dict(convention="weekdays" if weekdays_only else "all_days",
                    n_days=n, test_n_days=0, test_share=round(share, 6),
                    boundary=None, first=None, last=int(ords[-1]),
                    span="(no test days: n < 7)")
    boundary = dts[n - test_n]
    return dict(convention="weekdays" if weekdays_only else "all_days",
                n_days=n, test_n_days=test_n, test_share=round(share, 6),
                boundary=str(boundary.date()), first=int(ords[n - test_n]),
                last=int(ords[-1]),
                span=str(dts[n - test_n].date()) + " .. " + str(dts[-1].date()))


def freed_window(ords: np.ndarray, test_first_ord: int) -> dict:
    """Дни озера в (VAL_END, test_first_ord) — переходят в train/val."""
    lo = int(np.datetime64(VAL_END + pd.Timedelta(days=1), "D").astype("int64"))
    win = ords[(ords >= lo) & (ords < test_first_ord)]
    buf_lo = int(np.datetime64(OLD_BUFFER_START, "D").astype("int64"))
    res_lo = int(np.datetime64(OLD_RESERVE_START, "D").astype("int64"))
    old_buf = win[(win >= buf_lo) & (win < res_lo)]
    old_res = win[(win >= res_lo) & (win < test_first_ord)]
    return dict(freed_days=int(len(win)),
                from_=str(to_day_ts(int(win[0])).date()) if len(win) else None,
                to=str(to_day_ts(int(win[-1])).date()) if len(win) else None,
                freed_old_buffer=int(len(old_buf)),
                freed_old_reserve=int(len(old_res)))


def embargo_info(ords: np.ndarray, test_first_ord: int) -> dict:
    """Последний валидный лабельный день ≤ test_start − EMBARGO (торг. дней)."""
    idx = int(np.searchsorted(ords, test_first_ord, side="left"))
    last_label_ord = int(ords[idx - EMBARGO_TRADING_DAYS - 1])
    return dict(embargo_trading_days=EMBARGO_TRADING_DAYS,
                h_label_trading_days=H_LABEL_TRADING_DAYS,
                lookback_trading_days=LOOKBACK_TRADING_DAYS,
                last_label_day=str(to_day_ts(last_label_ord).date()),
                test_start=str(to_day_ts(int(test_first_ord)).date()))
