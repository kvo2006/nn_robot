# N2 — g6: спецификация фич из 1m (PLAN-20261230 «SIGNAL-RESET» рев.3, §N2)

**Статус: спецификация (проектное решение оркестратора), 2026-12-30.**
Исполнитель-билдер — субагент B1 (промпт от 2026-12-30); ревью — субагент волны проверки N2.

## 1. Источник и выравнивание

- Источник: `data/raw/moex_shares/RUN-20261207-224128-ca68936/candles/<SECID>/1m.parquet`
  (колонки `begin` [UTC datetime64, us], `open/high/low/close/volume/value`).
- Сетка и строки: **та же валидная сетка, что g5-20261230** — `index.parquet`
  (`secid, day, hour, slot_row, name_col, split`; N_obs = 1 197 705). g6 строит
  ТОЛЬКО `features.raw` + `feature_names.json` + `manifest.json` на этой сетке;
  `index.parquet`/`targets.raw`/`fold_indices_ext.npz` — из g5/cvext (не дублируются).
- MSK = UTC+3. `day` слота = стен-часовой MSK день, `hour` = MSK час начала слота.
  Слот (day, hour) использует 1m-бары с `begin_MSK ∈ [day hour:00, day (hour+1):00)`
  (решение «в момент закрытия часового бара»; бар следующего часа не заглядываем).
- Adjusted-цена: `p_adj(b) = p_raw(b) × F_day(secid, day)`, где `F_day` — подневной
  фактор dividend back-adjustment v2.1 из `g5_judge.provider()["F"]` (F[slot, col]
  константен в пределах дня; берётся по любой строке слота дня). Для дней без F
  (нет баров/маска) — фичи NaN.
- Ограничение: все бары `≤ 2025-04-23` (test/буфер не читаются, assert `day ≤ VAL_END`).
- Вселенная признаков: все 153 имени панели (для сравнения ΔIC/Δedge с g5 на тех же
  фолдах/строках). Имя без 1m → колонка его фич NaN (импут на train медиану).

## 2. Порог minutes-per-slot

- По решению (по распределению пробника покрытия): `MIN_ROWS = max(5, …)` — конкретное
  значение зафиксировать в manifest из числа пробника; фичи для слота считаются только
  при `n_1m ≥ MIN_ROWS`, иначе NaN. Порог и доля NaN по годам — в manifest.

## 3. Группы и формулы (PIT, нет look-ahead)

Для каждого слота (secid, day, hour) на **adjusted** 1m-барах часа (и day-to-date «до
слота включительно», dtd = от открытия сессии 10:00 MSK до закрытия слота):

### micro_ret — доходности 5/15/30 мин и часовой бар
- `ret_1h_h` — (close_h / open_h) − 1; open_h = open первого 1m бара часа.
- `ret_5m_lh` — возврат последних 5 минут часа: close_h / close(5m назад) − 1 (NaN, если <5 мин).
- `ret_15m_lh` — close_h / close(15m назад) − 1.
- `ret_30m_h` — close_h / close(30m назад) − 1 (внутри часа, если прошло ≥30 мин).

### rv — реализованная вола at 1/5/15/30 мин
- `rv_1m_h` — sqrt(Σ r_1m²) по барам часа (r_1m = adj close₁/close₀−1), пусто → NaN.
- `rv_5m_h` — sqrt(Σ r_5m²) по 5m-клозам внутри часа.
- `rv_15m_d` — sqrt(Σ r_15m²) по 15m-клозам day-to-date.
- `rv_1m_d` — sqrt(Σ r_1m²) day-to-date.
- `rv_ratio` — rv_1m_h / rv_1m_d_prev, где _prev = dtd-значение до часа (NaN у первого часа).

### dist — распределение 1m-возвратов часа
- `skew_1m_h` — skewness r_1m часа (NaN при ≤2 точках).
- `kurt_1m_h` — эксцесс r_1m часа (NaN при ≤3 точках).
- `jump_1m_h` — max |r_1m,i − median(r_1m)| / (1e-9 + MAD(r_1m)).
- `n0ret_min_h` — доля баров часа с |r_1m| == 0 (машинные нули).
- `n0vol_min_h` — доля баров часа с volume == 0.
- `maxret_1m_h`, `minret_1m_h` — экстремумы r_1m часа.
(7 фич в группе)

### excursion — PIT-путь внутри часа
- `mfe_h` — (high_h / open_h) − 1 (max favorable excursion внутри часа).
- `mae_h` — (low_h / open_h) − 1 (max adverse excursion внутри часа).
- `range_pos_h` — (close_h − low_h) / max(1e-9, high_h − low_h).
- `hl_ratio_h` — (high_h − low_h) / open_h.

### vwap — путь VWAP
- `vwap_dev_h` — close_h / vwap_h − 1; vwap_h = Σvalue/Σvolume по бару часа (Σvalue=0 → NaN).
- `vwap_dev_d` — close_h / vwap_d − 1; vwap_d = Σvalue/Σvolume day-to-date.
- `vwap_path_d` — (vwap_d − open_d) / open_d (направление внутридневного тренда VWAP).
- **Вердикт исполнителя (зафиксировано в сборке 2026-12-30):** в raw 1m колонка `value` —
  в raw-периодном базисе, а `close` — back-adjusted к общему базису (у сплит-имён
  `Σvalue/Σvolume ≠ цене`: VTBR ×5000, PLZL ×10, GMKN ×100; до фикса max|vwap_dev_d| ≈ 5388).
  Сборщик использует **vwap = Σ(close_adj × volume) / Σvolume** (взвешенная цена; тождественно
  истинному VWAP при постоянном лоте). `inten` остаётся value-based (руб./мин).

### volprof — профиль объёма ПРЕДЫДУЩЕГО дня (PIT: профиль известен к началу дня)
- `poc_dist_pd` — (close_h − POC_pd) / max(1e-9, hi_pd − lo_pd) (−1…1).
- `vah_pos_pd` — (close_h − VAL_pd) / max(1e-9, VAH_pd − VAL_pd).
- `volnear_pd` — доля объёма вчера в бинках в пределах ±1.5 % от close_h к общему объёму дня.
- `ret_pd` — last_close_pd / last_close_pd2 − 1 (вчера/позавчера, adjusted).
- POC/VAH/VAL по ценовым бинкам (≤40 бинков в [lo_pd, hi_pd]) объёма вчера: POC =
  бин макс. объёма; VAH/VAL = границы value area 70 % от POC наружу.

### auction_session — открытие/структура сессии
- `auc_first15_ret` — close(10:15) / open(10:00) − 1 (константа дня, PIT).
- `auc_share_d` — объём первых 15 мин / объём dtd (дисбаланс открытия; к концу дня → 0).
- `sess_phase` — (минуты с 10:00 MSK до слота) / 480 (прогресс сессии).
- `last15_ret_h` — close_h / close(15m назад) − 1 — дублирует ret_15m_lh; взять только
  ret_15m_lh (не дуплицировать).

### flow — BVC/OFI-прокси (tick-rule по 1m)
- `bvc_h` — Σvolume_down(баров с close < prev close) / Σvolume часа (share продаж, 0..1).
- `ofi_h` — Σ sign(close − open)₁m × volume / max(1e-9, Σvolume) часа (−1..1).
- `bvc_d` — то же day-to-date.

### intensity — интенсивность (value/min) и z
- `inten_h` — Σvalue часа / n_1m часа (value на минуту).
- `inten_z` — (inten_h − медиана inten за прошлые ≤20 дней, тот же час сессии) / std.
- `inten_ratio` — inten_h / max(1e-9, inten_d_prev).

### interactions (константы сетки, облегчают модели)
- НЕ включаем: hour-фичи уже в g5. Взаимодействия выполняет модель по `sess_phase`.
  Дополнительно не добавлять.

**Итого:** `n_features_g6 = count(micro_ret 4 + rv 5 + dist 7 + excursion 4 + vwap 3 +
volprof 4 + auction 3 + flow 3 + intensity 3) = 36`. Групповая раскладка — в
feature_names.json (`{"name": ..., "group": "rv"}`) и manifest `n_features_by_group`.

## 4. Контракт датасета g6 (для сравнения ΔIC/Δedge и аблаций)

- `features.raw` float32 (N_obs × 35), `feature_names.json` (list[dict] с `name`+`group`),
  `manifest.json` (payload_sha256 от фич, `N_obs`, `n_features`, `MIN_ROWS`, источник,
  `val_end`, `git_sha`, `canon==RERUN` детерминизм).
- Сетка/таргеты/фолды — g5/g5-cvext (тот же `index.parquet`; сравниваются скоры на тех
  же eval-строках). n_test=0 (assert; `day.max() ≤ 2025-04-23`).
- Аблации по группам: трейнер принимает `--drop-groups ...`.

## 5. Ориентир N2 (из плана)

- ΔIC ≥ +0.01 И Δedge ≥ +15 бп (к bазалиновым скорам g5 на тех же фолдах; по всему OOF
  и отдельно на 2024–2025). Вывод и метрики — в N2-отчёте.
