# PLAN-20261205 — continuous first-passage (touch-grid) engine + judge hardening

- **Дата:** 2026-12-05
- **Владелец:** пользователь (kvo2006), исполнитель — opencode + субагенты
- **Статус:** P0 (судья) + P1 (движок + экономика) — текущий пакет
- **Ветка:** `wip/touch-grid`

## 0. Контекст и цель

Внутренняя стена подтверждена на всех уровнях (EXP-20261201-002/003, NOTE-20261203-P9,
PLAN-20261203, PLAN-20261204): текущий набор фич не даёт ранжирующего сигнала для
`hit ≥ 0.70`; следующий research-цикл — только на новых данных (W3 forward-сбор
ADR-0022 идёт фоном, ≈130 торговых дн). Пока forward-данные копятся, владелец
поставил **P0+P1**: сделать инженерно необходимый базис, который:

1. **P0** — ужесточает судью (`scripts/eval_harness.py`), закрывая три дефекта из
   VER-20261204-001 (MED) и VER-20261203-004 (MED-A5-3):
   - (a) удержание позиции из фактического `t1_ts` (fallback на плоское `H` при
     отсутствии — back-compat);
   - (b) fail-fast `ValueError`, когда разброс пер-сидовых предсказаний
     дегенеративен (`p_std` = медиана row-std по `p_seed_<i>` < 1e-4);
   - (c) block-bootstrap CI **по дням** для `precision@k` и `EV_net` (день = блок,
     корректа при внутридневной кросс-секционной корреляции, MED-A5-3).
2. **P1** — непрерывный first-passage движок (touch-grid) по **всему** решению-полу:
   `T_profit[k_tp]` / `T_loss[k_sl]`, решётка 8×12×6 = 576 геометрий, per-H
   исключение roll/expiry, экономика каждой ячейки с гейтами. Это даёт полную карту
   геометрии метки на всех данных (не только на 25 880 строках H=30-выживших) без
   survivorship-смещения для H≠30.

Цель/риск/сплит/test **не меняются** (0.70 / 9 % / −3 % / 10 сделок/мес; split
70/15/15; test не читается). W3-сбор идёт фоном и не гейтируется.

## 1. P0 — судья `eval_harness.py` (обязательная правка)

### 1.1 Удержание из `t1_ts` (a)

`apply_limits` и `judge_metrics` получают опциональный `holding_ts_col` (по умолчанию
CLI `t1_ts`). Когда колонка есть в предсказаниях и у строки есть валидное `t1_ts`:

- строится единый торгово-дневый индекс по объединению множеств дат `day` и
  `t1_date = t1_ts.dt.normalize()` (детерминированный dense-rank);
- позиция освобождается в `day_seq`, соответствующий `t1_date` (а не
  `day_seq_входа + фиксированный H`);
- сравнение открытых позиций идёт в единой шкале этого индекса.

Когда колонки нет / все значения NaN → плоское удержание `day_seq + holding`
(ровно текущее поведение; набор `day_seq` = dense-rank `day` — **back-compat,
байт-идентично** для всех существующих вызовов/тестов).

CLI: `--holding-ts-col t1_ts` (default; авто-fallback, если колонки нет),
`--holding-ts-col ""` отключает. Значение по умолчанию LOUD: в отчёте пишется
`holding_source: t1_ts | flat`.

### 1.2 fail-fast `p_std` (b)

В `judge_metrics` на входе: если `len(_per_seed_columns(df)) >= 2`, вычислять
row-`std` по `p_seed_<i>`; если медиана < `P_STD_MIN = 1e-4` — `raise ValueError`
(«дегенеративный пер-сидовый ансамбль»). Это делает невозможным тихую упаковку
дегенеративной калибровки (W2 p_std≈2e-5, D5 p_std≈4e-5 → будущие такие прогоны
будут обязаны исправить калибровку, а не отчитаться). Тестовые синтетические фреймы
без `p_seed_*` не затронуты (guard не срабатывает).

### 1.3 Block-bootstrap CI по дням (c)

Для выбранного набора `selected` (строки протокола) — day-block bootstrap:
- блок = все строки одного дня; B = `BOOT_B = 2000`, seed = `BOOT_SEED = 2026_12_05`
  (фиксирован для детерминизма);
- каждая пересэмплировка батчит дни с повторением и даёт `precision` и `EV_net`
  (на том же basis EV, `c_R_cash` > `c_R`);
- CI: процентили 2.5 / 97.5 → `precision_ci_95`, `ev_ci_95`;
- если уникальных дней в selected < 2 → `None` (мощность недостаточна).

В отчёт добавляются строки `precision_ci_95`, `ev_ci_95`, `bootstrap_source`.
Тесты: синтетика — CI внутри [0,1] для precision, EV-CI внутри размаха выборки,
детерминизм (2 вызова байт-идентичны), back-compat (без `t1_ts`/без `p_seed` старые
числа не меняются).

## 2. P1 — непрерывный touch-grid движок

### 2.1 Пул (все данные, не только выжившие H=30)

Ошибка старого recheck-`build_population`: он берёт **frozen H=30 метки** (25 880) —
для H≠30 это survivorship/misinspection (ячейки H=5/10/20 адмитируются по-другому).

Новый пул строится с полного front-календаря:

- вход: `front_calendar.parquet` (28 843 строки, 80 NaN-secid → дедуп (secid,day) → **28 763**) × 2
  стороны = **57 526** решений;
- для каждого секьюрити: PIT-бары `_normalize_daily`, `atr_pct` строго `≤ D−1`
  (Wilder-ATR-14, тот же `atr_wilder`);
- колонки пула (на строку): `contract_id, day (D), side, asset (из календаря),
  atr_pct, entry = open[D+1]·(1 + side·entry_slip_bps/1e4), i (индекс бара D),
  segment (train/val/test по границам 2024-07-26 / 2025-09-26); test хранится, но
  в экономику клеток **не входит** (сегменты — как в frozen: `day ≤ 2024-07-26`
  train, `≤ 2025-09-26` val, иначе test);
- только секьюрити с лейком и пригодным баром+PIT atr (522 из 523 front-контрактов в
  пуле; полный лейк 1 129 secid).

Адмиссия строки **по каждому H отдельно** (одна и та же функция
`_build_front_index`/`_is_front_day`/`_span_reason` из `labels_v2`, тот же
`roll_days_before_expiry=5`):
- D — не-гэп front-день контракта (тривиально: пул из календаря);
- `atr_pct[D−1]` конечен и есть бары `D+1..D+H`;
- `_span_reason(front_index, None, D+1, D+H)` = None (рок/экспир-неделя для
  **этого H**).

→ построчные маски `adm_H` (6 колонок), `n_valid_per_H` считается по train+val.

### 2.2 Непрерывный скан: `T_profit` / `T_loss`

Для каждой строки пула один раз, векторно, по горизонту `HMAX = 60`:

- `cummax_high[j]` / `cummin_low[j]` по окну `D+1..D+j` (j=1..60);
- для каждого уровня `k_tp ∈ K_TP`: `T_profit[k_tp]` = день первого касания TP
  (1-based, долгая: `cummax_high ≥ tp`; короткая: `cummin_low ≤ tp`), иначе
  **sentinel `HMAX+1 = 61`**;
- для каждого `k_sl ∈ K_SL`: `T_loss[k_sl]` — аналогично по SL;
- `tp = entry·(1 + side·k_tp·atr)`, `sl = entry·(1 − side·k_sl·atr)`.

Комбо `(a = k_sl, b = k_tp, H)`:
- `tp_h = min(T_profit[b], H+1)`, `sl_h = min(T_loss[a], H+1)`;
- `y = (tp_h ≤ H) & (tp_h < sl_h)`  (SL-first при одновременном касании —
  ADR-0002; sentinel H+1 корректно даёт timeout);
- `barrier = tp | sl | time`, `t1 = min(tp_h, sl_h, H)` (для timeout = H) — из
  `t1` считается `hold`.

### 2.3 Решётка (576)

`K_SL = {0.5,0.75,1.0,1.25,1.5,2.0,2.5,3.0}` (8),
`K_TP = {0.5,0.75,1.0,1.25,1.5,1.65,1.75,2.0,2.5,3.0,3.5,4.0}` (12),
`H = {5,10,20,30,45,60}` (6). Контроль `(1.0,1.65,30)` — обычный член решётки.

### 2.4 Контроль (обязательный инвариант)

Комбо `(1.0,1.65,30)` на пересечении с frozen метками (`long` + `short`):
- пересечение по `(contract_id, day, side)` = **ровно 25 880**;
- пересчитанный `y` == frozen `y` — **25 880/25 880** (0 mismatch);
- `barrier` match — **25 880/25 880**;
- `base` (доля y=1 по **всем** строкам контроля, оба side, все сегменты) =
  **0.37218** (факт: 0.372179);
- `entry`/`atr_pct` контроля берутся из самого движка (тот же код пути), а не из
  frozen — независимое воспроизведение.

Если контроль не сходится — движок считается сломанным, клетки не публикуются.

### 2.5 Экономика клетки (`geometry_econ.py`)

Для каждой из 576 клеток, на train+val, cost-ok строки (`c_R ≤ 0.10`, ADR-0018,
через канонический `attach_costs_to_labels`, база комиссии = ГО):

- `base_all` (все adm-строки), `base_cost_ok`, `timeout_share`, `hold` (mean t1),
  `throughput = 3·21/hold` (POSITION_CAP=3), `c_R_median`,
  `b_net = k_tp/k_sl − c_R_median` (cost-additive),
  `ev_at_measured_p = base_cost_ok·b_net − (1−base_cost_ok)`,
  `ev_at_p070 = 0.70·b_net − 0.30` (форма ADR-0020, справка),
  `required_lift = 0.70/base_cost_ok`,
  `returns_quarter_pct = 100·0.004·(throughput·3)·ev_at_measured_p`
  (риск/сделку 0.4%, N = throughput в мес × 3),
  `n_valid_H`, `n_cost_ok`, `underpowered = n_cost_ok < 300` (стандарт проекта,
  W1/W0.3), block-CI по дням для `base_cost_ok` и EV (B=2000, seed фикс);
- **гейты**: `throughput ≥ 7.5/мес` **и** `c_R_median ≤ 0.10` → `gate_ok`;
  клетки с `gate_ok` сортируются по `ev_at_measured_p` (и по `b_net` для справки);
- test **не читается** в экономике (сегмент test исключён до агрегации).

Артефакт: `reports/touch-grid-<run>.{json,md}`, `data/processed/touch_grid/v1/`
(parquet пула + T-массивов + adm-H, manifest, SHA256, run.json).

## 3. Данные и конфиги (входы)

| Вход | Путь | sha / факт |
|---|---|---|
| front календарь | `data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet` | 28 843 стр., 80 NaN-secid, dedup 28 763 (secid,day), 16 assets |
| daily lake | `data/raw/moex_iss/daily/RUN-20261128-211210-3fe426b` + `data/raw/moex_iss_v2/RUN-20261130-214437-b199927/daily` | 1 129 secid |
| frozen labels (контроль) | `data/processed/labels_v2/RUN-20261203-W02lab-1/long` + `RUN-20261203-W03lab-short/short` | 12 940 × 2 = 25 880 |
| конфиг | `configs/labels_v2.yaml` (labels_v2, ADR-0020), `configs/contract_families.yaml`, `configs/costs.yaml`/`risk.yaml` | ADR-0018 margin |

Всё внутри проекта; запуск через `scripts\run.ps1`. Никаких сетевых вызовов.
Детерминизм: без RNG в движке; единственные RNG — блок-бутстрап и random-контроль,
с фиксированными seed.

## 4. Что НЕ меняется / не читается

- test не читается (в отчёт экономики test не входит; в пуле поле segment
  есть, но сегмент test не агрегируется);
- цель/риск/сплит (0.70/9 %/−3 %/10/мес; 70/15/15; purge/embargo не трогаем);
- frozen метки/F3/F4/модели не перезаписываются;
- пороги не подбираются под результат: критерии зарегистрированы в TRIALS до прогона.

## 5. Критерии приёмки P0+P1

1. P0: `tests/test_eval_harness.py` покрывает (a)(b)(c); существующие тесты
   проходят без изменений (back-compat); полный `pytest` зелёный.
2. Движок: контроль `(1.0,1.65,30)` — y 25 880/25 880, barrier 25 880/25 880,
   base **0.37218**; тесты `test_first_passage.py` (sentinel, SL-first tie, per-H
   эксклюзия, детерминизм).
3. Экономика: `test_geometry_econ.py` (синтетика: формулы, гейты, underpowered,
   CI детерминизм); реальный прогон даёт 576 клеток, артефакт + отчёты.
4. Детерминизм: повторный прогон `build_touch_grid` → байт-идентичный parquet
   (SHA256 в manifest).
5. Материальный артефакт проходит 3×2 verification (VER) — до merge в main.

## 6. Проверка (обязательная, RULES §1)

Запускается **после** реализации и прогонов: волны A1–A6 (3×2, слепо, макс. 2
субагента одновременно, пары последовательно). Тикет VER по шаблону; доказательства
в `docs/verification/VER-.../`. Автор артефакта не проверяет себя.

## 7. Артефакты пакета

- `docs/research/PLAN-20261205-first-passage.md` (этот файл);
- `src/nn_robot/backtest/first_passage.py` — ядро движка (чистое);
- `scripts/build_touch_grid.py` — сборка пула/T-массивов/контроля;
- `scripts/geometry_econ.py` — экономика клеток + гейты;
- `scripts/eval_harness.py` + `tests/test_eval_harness.py` — P0;
- `tests/test_first_passage.py`, `tests/test_geometry_econ.py`;
- `data/processed/touch_grid/v1/…`, `reports/touch-grid-*.{json,md}`,
  `docs/experiments/TRIALS.md` (pre-reg T-20261205-01..), EXP-20261205-001,
  `docs/journal/2026-12-05.md`, STATE, commit + push.
