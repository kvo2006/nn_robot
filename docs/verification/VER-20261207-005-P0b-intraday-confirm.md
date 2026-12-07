# VER-20261207-005 — P0-b: интрадей-конфирмация входа `intraday_confirm.py`/`train_intraday_confirm.py` (T-20261207-02, reduced-scope 2/2) — статус: PENDING (A1+A2)

- **Артефакт:** `src/nn_robot/data/intraday_confirm.py` (new), `scripts/train_intraday_confirm.py` (new),
  `configs/train_intraday_confirm.yaml` (new), `tests/test_intraday_confirm.py` (**17 тестов**);
  канонический прогон `ICONF-P0bG` + репро `ICONF-P0bG --repro` (**байт-идентичны**: payload sha
  `6562450e4a554a9edc3dec4dab0ab1fe0aec0c510cd63d35c5568be32f6e40a2`, decisions sha
  `90bfbb4775d94613e8193faf8420f45e43ed869614ec2b4f2bd435eef8b35f7b`);
  отчёты `reports/iconf-P0b-ICONF-P0bG.{json,md}` (канон) + `reports/iconf-P0b-ICONF-P0b.{json,md}`
  (историческое свидетельство nominal PASS-артефакта); EXP-20261207-005; TRIALS T-20261207-02 →
  **выполнен → FAIL (реклассифицирован)**; леджедр-строка `P0b-iconf` FAIL (L 1.007 vs U0(geo),
  day-CI ∋ 0); полный pytest **1447 passed exit 0** (1430 + 17).
- **Git SHA:** канон и репро прогонялись на `wip/decomposition` HEAD `650767e` + незакоммиченные новые
  файлы (детерминизм подтверждён повторным прогоном тех же файлов; RULES §7 / git поле отражает HEAD).
  Интеграционный коммит волны — `goal-P0b-done` (после 2/2 PASS).
- **Критерии приёмки (pre-registered, TRIALS.md T-20261207-02; + методическая коррекция null в EXP §3/§4):**
  популяция = val T-пары frozen 1.0/1.65/H30 (`adm_30`, одна сторона выигрывает), честная популяция
  `rd = min(t1_L,t1_S) > k` (победитель не разрешился в окне наблюдения); вход = 1m PIT (`begin < 16:05`),
  `ret_k = P_k/P_0 − 1`, `dec_k = sign(ret_k)`, абстиненция no-bars/ret=0; primary k=1, k=2,3 report-only.
  Гейт: `U' ≥ 0.55` ∧ day-CI 95% LB > 0.50 ∧ `ΔL ≥ 0.05` (train-pinned same-rows) ∧ within-day null
  p ≤ 0.05 ∧ WFCV ≥ 4/5. **Корректировка:** для популяции `rd>k` «монетка»-null невалиден (механическая
  асимметрия барьеров); правильный нуль — аналитический gambler's ruin на frozen 1.0/1.65 от
  `x1 = ret_k/atr_pct`; nominal PASS, неотличимый от U0(geo) (day-CI остатка ∋ 0) → **FAIL
  (геометрический артефакт)**. Frozen inputs не трогать; test не читать.
- **Ключевые числа (канон `ICONF-P0bG`):**
  - n_honest **1147**, U' **0.6330**, day-CI **LB 0.598** (175 дн, B=2000 seed 20261206),
    acc_naive 0.5048 (pinned +1), ΔL **+0.254**, within-day null p **0.001** (999, seed 20261206,
    mean 0.5447/std 0.0120), WFCV **5/5** (fold-U 0.669/0.606/0.710/0.583/0.614) → **nominal gate pass
    = true**;
  - **geo-null (honest pop): u0 = 0.6283 (analytic, from measured x1/atr), obs 0.6330,
    excess +0.0046, se 0.0136, z +0.34, day-block 95% CI остатка [−0.0303, +0.0390] содержит 0**;
  - k=2: n 730, obs 0.6315, u0 0.6485, excess −0.0170, z −1.02, CI [−0.070, +0.036] ∋ 0;
  - k=3: n 462, obs 0.6602, u0 0.6480, excess +0.0122, z +0.58, CI [−0.045, +0.070] ∋ 0;
  - unfiltered (все val T, dec≠0) k1: n 1538, U' 0.6951 — механический кусок (не популярный);
  - by-year (k1, honest, правильный знаменатель n_honest): 2024 n 402 U' 0.6468 / 2025 n 745 U' 0.6255;
  - composite (report-only): T'·U' = 0.8421·0.6330 = 0.5330, F·(2.569·p−1) = 17.62·0.3694 = **6.51 < 7.5**;
  - **Вердикт: FAIL (реклассифицирован)** — observed U' == U0(geo) в пределах шума → информация
    отсутствует; `nominal_gate_pass=true`, `reclassified=true` (поля payload).
- **Особенности воспроизведения для A1:**
  - входы: `pool.parquet` (`c27a2f9e…`, 56 052) + 1m later-wins (два корня, `begin < 16:05` UTC);
  - честная популяция = `dec≠0 & rd>k & day≤VAL_END` (+finite atr для geo);
  - geo-null: `p = clip((sl+x)/denom)` для long, `1−p` для short; `denom = sl+tp = 2.65`;
    `x = ret[covered]/atr_pct`; SE = √(mean(p(1−p))/n); day-block bootstrap остатка (B=2000, seed BOOT_SEED);
  - `day` обязан быть `datetime64[ns]` (модуль `_day_ns`), atr-таблицы — dedup (contract_id, day) из pool;
  - `--repro` читает **ранее персистённый** `run.json` (не только что записанный) — детерминизм осмысленный.
- **Доказательства A1/A2** — заполняются субагентами ниже (слепо, параллельно; вердикты друг друга не видят).

## Волна 1 — A1 (Reproducer): PENDING

(независимый репро с нуля на сырых входных паркетах: якоря 10883/1557/0.5042, n_honest 1147, U' 0.6330,
день-CI LB 0.598, acc_naive 0.5048, ΔL +0.254, null_p 0.001, WFCV 5/5, geo u0 0.6283/excess/z/CI,
by-year 2024/2025, детерминизм `6562450e…`, pytest 1447)

## Волна 1 — A2 (Code-review): PENDING

(слепое ревью против спецификации EXP §1-§2 + TRIALS T-02: PIT 1m `begin<16:05`; честная популяция
`rd>k`; корректность реклассификации nominal PASS→FAIL через геометрический нуль; отсутствие утечек/
переписывания frozen; тесты 17 passed; отсутствие «подгонки под результат»)

## Итог (заполняет оркестратор после вердиктов)

- Волна 1 (A1+A2): **?/2**. Reduced-scope 2/2 по решению владельца 2026-12-06 для research/FAIL-волн
  до первого кандидата; полный 3×2 — только при кандидате и перед merge в `main`.
- Блокирующих замечаний: —.
- Код/данные/метрики после вердиктов не меняются; test не читался/не сжигался; frozen не тронуты;
  живая торговля запрещена (G7/G8).
- Решение оркестратора: —.
- Подпись/дата: оркестратор opencode, 2026-12-07.
