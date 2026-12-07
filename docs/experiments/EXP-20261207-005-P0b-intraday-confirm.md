# EXP-20261207-005 — P0-b: интрадей-конфирмация входа `U'` (PLAN-20261207 P0-b, TRIALS T-20261207-02) — FAIL (реклассифицирован из nominal PASS)

- **Статус:** **FAIL (реклассификация)**. Номинальный гейт pre-registered T-20261207-02 дал **PASS**
  (U' = 0.633, day-LB 0.598, null_p 0.001, WFCV 5/5), но независимый методический аудит вскрыл, что
  pre-registered «монетка»-null **(train-pinned / within-day permutation)** НЕВАЛИДЕН для популяции
  `rd > k` (условие «победитель ещё не определён в окне резолюции» делает шансы ближнего/дальнего
  барьеров механически асимметричными). Правильный нуль — **аналитическая геометрия барьеров**
  (gambler's ruin на frozen 1.0/1.65 от измеренного `x1 = ret_k/atr_pct`, без свободных параметров):
  observed **0.6330** = U0(geo) **0.6283** (excess +0.0046, z +0.34, day-block 95% CI [−0.030,+0.039]
  содержит 0) ⇒ **информации сверх геометрии нет → честный FAIL**. Verification reduced-scope 2/2 —
  VER-20261207-005.
- **Автор/оркестратор:** opencode (владелец: kvo2006); **дата прогона:** 2026-12-07 (MSK)
- **Git SHA:** `650767e` на момент прогона (код волны — в интеграционном коммите; см. VER-20261207-005)
- **Данные (манифест):**
  - `data/processed/touch_grid/v1/RUN-20261205-touchgrid1/pool.parquet` (sha `c27a2f9e…`, 56 052 строки) —
    пары, `adm_30`, `t1_control_*`, `atr_pct`;
  - 1m-свечи later-wins v2 (`data/raw/moex_iss/candles/RUN-20261128-211210-3fe426b`,
    `data/raw/moex_iss_v2/RUN-20261130-214437-b199927/candles`), PIT `begin < 16:05 UTC`;
  - test (`day > 2025-09-26`) исключён до измерения (assert в CLI; 0 test-строк в измерениях).
- **Сплит:** не менялся (70/15/15, purge=30/embargo=5 frozen). **GPU:** не требуется (CPU ~2–3 мин).
- **Связанные ADR:** ADR-0020 (геометрия 1.0/1.65/H30 — точка контроля), ADR-0024 (no-idle, FAIL коммитится).
- **Pre-registration:** TRIALS.md T-20261207-02 (до прогонов; N_trials пакета 3).
- **Первичный (артефактный) прогон:** `ICONF-P0b` (`reports/iconf-P0b-ICONF-P0b.json`, историческое
  свидетельство nominal PASS) — сохранён, не удаляется (RULES: история провалов не стирается).

## 1. Гипотеза и критерии (зафиксированы ДО прогона — TRIALS T-20261207-02)

Ключевой непроверенный рычаг плана: не предсказывать 30-дневный знак (мартингал), а **уточнять его по
факту** на 1m-ленте — внутридневная конфирмация входа:

- Популяция: val T-пары frozen-контроля (1.0/1.65/H30, `adm_30=1`, одна сторона выигрывает, резолюция
  до open(D+1)); пары 10 883, val T 1557, naive pinned 0.5092, dy-balance val T 0.504.
- Вход (1m, PIT): `P_0` = закрытие 1m-бара сессии D входа (≈ open(D+1)); `P_k` = закрытие бара с
  `begin < 16:05 UTC` дня `D+k`; `ret_k = P_k/P_0 − 1`; `dec_k = sign(ret_k)`; абстиненция при
  no-bars/`ret_k==0`; `k ∈ {1,2,3}`, **primary k=1**, k=2,3 — report-only.
- **Честная популяция:** T-пары, где победитель НЕ разрешился в окне наблюдения — `rd = min(t1_L,t1_S) > k`
  (иначе «цены двигались к победителю» похоже на сигнал, но это тавтология).
- **Гейт (val, honest, primary k=1):** `U' ≥ 0.55` ∧ day-block 95% CI LB > 0.50 ∧
  `ΔL = (U'−acc_naive)/acc_naive ≥ 0.05` (монетка = train-пиннинг, same rows) ∧ within-day null p ≤ 0.05 ∧
  WFCV ≥ 4/5.
- Вердикт: PASS → «сильный канал», идём в портфель P2/P1-fill; PARTIAL (0.52 ≤ U' < 0.55) → в парк;
  FAIL (U' < 0.52) → U' = 0.50, только путь через T'; **FAIL коммитится (ADR-0024)**.

## 2. Метод и код

- `src/nn_robot/data/intraday_confirm.py` — чистые функции: `confirm_decisions` (резолюция 1m-бара дня
  `k` от последнего бара D, PIT `begin < 16:05`), `session_window_stats`, `contract_calendar`,
  `resolution_day`, `u_prime_metrics` (U', day-block CI B=2000 seed 20261206, acc_naive train-pinned
  same-rows, within-day permutation-null 999 seed 20261206, WFCV 5 day-folds), `geometric_null_u` /
  `geometric_null_summary` (аналитический gambler's-ruin нуль, day-block bootstrap остатка).
- `scripts/train_intraday_confirm.py` — CLI: загрузка pool/1m (later-wins), якоря fail-fast
  (10883/1557/0.5042), honest-гейт на каждый k, geo-блок, by-year (правильный знаменатель = honest),
  судья-вердикт с реклассификацией, `decisions.parquet`+`run.json`+sha, json/md отчёты, `--repro`
  (детерминизм против ранее персистённого run.json).
- `configs/train_intraday_confirm.yaml` — routes/`val_end=2025-09-26`/k/u_target=0.55/ci_lb_floor=0.50/
  dl_target=0.05/null_p_max=0.05/wfcv_flags.
- `tests/test_intraday_confirm.py` (**17 тестов**) — контракт резолюции бара, PIT, абстиненция,
  честная популяция `rd>k`, WFCV, geo-null (точные формулы, short-flip, монотонность, abstain→NaN,
  zero-excess synthetic, clearly-above-null synthetic).

## 3. Результаты (val, honest `T & adm_30 & val & dec≠0 & rd>k`; test не читался)

Канонический прогон **`ICONF-P0bG`** (детерминизм: повтор `--repro` байт-идентичен, payload_sha
`6562450e…`, decisions_sha `90bfbb47…`).

| k | n_honest | U' (obs) | U0(geo) | excess | z | day-CI 95% остатка | contains 0 | gate (nominal) |
|---|---:|---:|---:|---:|---:|---|---|---|
| **1 (primary)** | **1147** | **0.6330** | **0.6283** | **+0.0046** | **+0.34** | **[−0.030, +0.039]** | **true** | **PASS → FAIL** |
| 2 | 730 | 0.6315 | 0.6485 | −0.0170 | −1.02 | [−0.070, +0.036] | true | PASS → FAIL |
| 3 | 462 | 0.6602 | 0.6480 | +0.0122 | +0.58 | [−0.045, +0.070] | true | PASS → FAIL |

- **Номинальный гейт k1:** U' 0.633 ≥ 0.55 ✓; day-LB 0.598 > 0.50 ✓; ΔL +0.254 ≥ 0.05 ✓
  (acc_naive 0.5048, pinned side +1, same rows); within-day null p 0.001 ✓; WFCV 5/5 ✓ → **nominal gate
  pass = true**.
- **Реклассификация:** observed 0.6330 ≈ U0(geo) 0.6283 (excess +0.0046, z +0.34, CI ∋ 0) →
  **весь nominal PASS — геометрический артефакт** (условно `rd>k` обрезает исходы, где победитель
  разрешился раньше k дней — такие строки механически сдвигают U' вверх, что и дало «сигнал»).
- **By-year (k1, honest, правильный знаменатель n_honest):** 2024 n=402 U' 0.6468; 2025 n=745 U' 0.6255
  (исправлен баг первого отчёта: знаменатель был всеми val 1557, а не honest 1147).
- **Контраст unfiltered vs honest:** unfiltered (все val T, dec≠0) n=1538, U' 0.6951 — механический
  кусок, который «имитирует» сигнал; honest `rd>k` n=1147 честно 0.6330.
- **Composite (report-only):** `T'·U' = 0.8421·0.6330 = 0.5330`, `F·(2.569·p−1) = 17.62·0.3694 = 6.51
  < 7.5` (FILL8=17.62 — honest fill 8 слотов) → путь к цели не закрывается даже при номинальном PASS.
- Полный pytest: **1447 passed exit 0** (1430 + 17).

## 4. Вердикт и чтение

- **FAIL (реклассифицирован)** — интрадей-конфирмация `sign(ret_k)==winner` на честной популяции
  `rd>k` НЕ несёт информации сверх геометрии барьеров: observed U' = 0.6330 ≡ аналитический
  gambler's-ruin нуль 0.6283 (z +0.34, CI ⊇ 0). «Внутридневной сигнал» был артефактом процедуры
  отбора популяции, а не рыночного эффекта.
- Методический урок (в документ/ADR-очередь): для популяции, **условной на нерезолюции**, брать в
  качестве нуля модель-процесс (барьерную/геометрическую), а не «монетку»; within-day permutation-null
  применим только к безусловным популяциям.
- Кумулятивно с W2/W3/W4/W5/W6 + W2-race + W3-cgeom + T13: стена в **информации фич**, не в
  форм-факторе сигнала; oracle T0.3 (0.9324 @ 7.9/мес) — потолок достижим, но реальные каналы
  (производные daily-приоры, опционы, лог-сигнатуры, супервизия-решётка, hazard) не дают ранжирующей
  информации сверх геометрии.
- **Честность:** первичный артефактный PASS сохранён как историческое свидетельство; реклассификация
  консервативна (в сторону stop, RULES 0.2); провал коммитится (ADR-0024).
- test не читался/не сжигался (0 test-строк); цель/риск/сплит/геометрия не менялись;
  frozen (labels/F4/pool/touch_grid/RN) не тронуты; живая торговля запрещена (G7/G8).

## 5. Воспроизведение

```
.\scripts\run.ps1 scripts\train_intraday_confirm.py --run-id ICONF-P0bG
.\scripts\run.ps1 scripts\train_intraday_confirm.py --run-id ICONF-P0bG --repro   # детерминизм
.\scripts\run.ps1 -m pytest tests\test_intraday_confirm.py -q                     # 17 passed
```

Отчёты: `reports/iconf-P0b-ICONF-P0bG.{json,md}` (канон), `reports/iconf-P0b-ICONF-P0b.{json,md}`
(историч. артефакт-прогон); payload sha `6562450e4a554a9edc3dec4dab0ab1fe0aec0c510cd63d35c5568be32f6e40a2`,
decisions sha `90bfbb4775d94613e8193faf8420f45e43ed869614ec2b4f2bd435eef8b35f7b`. Леджер: строка
`P0b-iconf` **FAIL** (U' 0.633 ≈ U0geo 0.628, z +0.34, CI ∋ 0; composite 6.51 < 7.5).
