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

## Волна 1 — A1 (Reproducer): PASS

- Независимый пересчёт с нуля (scratch `.tmp\a1_recompute.py`, из `pool.parquet` + персистённого
  `decisions.parquet`, только чистые функции модуля) воспроизводит **все 114 числовых полей 1-в-1
  (tolerance 1e-12)** для k1/k2/k3: gate (n_pop/n_days/U'/CI/acc_naive/ΔL/null/WFCV), geo-null
  (u0/obs/excess/se/z/CI/contains_zero), by-year, coverage, unfiltered.
- Ключевые: k1 U' **0.6329555361** (n 1147, 175 дн), day-CI **[0.5978713246, 0.6672505010]**,
  acc_naive **0.5047951177**, ΔL **0.2538860104**, null_p **0.001** (mean 0.5447/std 0.0120),
  WFCV fold-U **[0.6695, 0.6061, 0.7097, 0.5833, 0.6142]** 5/5; geo u0 **0.6283394481** / excess
  **+0.0046161** / se 0.0135535 / z **+0.3406** / day-CI **[−0.0303030851, +0.0390046054]**
  contains_zero TRUE; unfiltered k1 n 1538 U' **0.6950585176**; by-year 2024 n402 **0.6467661692** /
  2025 n745 **0.6255033557**; composite p 0.5330118570, lhs 6.5076013 < 7.5.
- **Детерминизм:** 2 свежих прогона на HEAD 755a0c4 (`A1REPRO`, `--repro`) → payload/decisions
  `match=True`, **decisions `90bfbb47…` байт-идентичен закоммиченному**; закоммиченный payload
  `6562450e…` внутренне консистентен (пересчёт payload-minus-sha/repro). Diff committed vs fresh:
  после удаления только `git_sha`/`run_id`/`payload_sha256`/`decisions_parquet` — **все поля численно
  идентичны** («различия только через meta-поля» подтверждено на факте).
- Тесты: `test_intraday_confirm.py` **17 passed**; полный pytest **1447 passed** (совпадает с заявкой).
- Test-not-read: код `train_intraday_confirm.py:174-182` assert `day ≤ 2025-09-26`; все 1557 val-T
  дней decision ≤ VAL_END (подтверждено независимо из parquet).
- Санity гео-null: x=0 → 1.0/2.65 = 0.37736; x=+1.0 → 2.0/2.65 = 0.7547; short 1−p; contains_zero
  lb≤0≤ub — ✓.
- **1 INFO (принято оркестратором):** `NAIVE_REF_VAL_T=0.5092` (intraday_confirm.py:89) — хардкод-эхо
  в отчёте (anchors.naive_ref_val_T), не равен честному dy-balance 0.5042 (module:90); гейт его не
  использует (используется per-row `acc_naive` 0.5048) — не влияет ни на один бит, stale-label.

## Волна 1 — A2 (Code-review): PASS

- Полное пере-чтение спеки/кода/тестов/отчётов; **17/17 тестов**; независимый пересчёт с
  `pool.parquet` + `decisions.parquet` воспроизводит **все** канонические числа байт-в-байт
  (U' 0.6330, u0 0.6283, z +0.34, day-CI [−0.030,+0.039] ∋ 0, contains_zero TRUE, decisions
  `90bfbb47…`, якоря 10883/1557/0.5042, honest n 1147).
- Чек-лист: (1) PIT чист — 1m `begin<16:05 UTC`, day везде `datetime64[ns]` (нет us/int64-риска
  rank-union), ATR per (contract_id, day) из pool (PIT); (2) честная популяция gate == geo
  (`dec≠0 ∧ dy≠0 ∧ rd>k`, n 1147), unfiltered 0.6951 — info-only, y/t1/c_R outcome в decision не
  входит (только бары); (3) гео-null `(sl+x)/(sl+tp)`, clip [0,1], short-флип, drop NaN/abstain,
  SE = mean(p(1−p))/n, day-block bootstrap seed-фикс, свободных параметров нет; (4) реклассификация
  консервативна: `nominal_pass ∧ contains_zero → FAIL`, `contains_zero=False ⇒ PASS сохраняется`,
  мало n → широкий CI → FAIL (fail-closed); (5) by_year — честный знаменатель (402+745=1147);
  (6) `--repro` читает ранее персистённый run.json ДО перезаписи (нет self-compare); (9) запись
  только в `data/processed/intraday_confirm/v1/<run>/` + `reports/`; секретов нет; frozen не тронуты.
- **Реклассификация обоснована:** для `rd>k` монетка/within-day-нуль невалиден (мартингал:
  P(win|pos x) = (sl+x)/(sl+tp) ≠ 0.5; сильная марковость → x1 полностью определяет шансы hit);
  excess тем самым измеряет информацию **СВЕРХ геометрии**; obs ≡ null (z +0.34, CI ∋ 0) → edge нет.
  Направление — к stop, документировано в TRIALS:834-855/EXP; **пути «подавления истинного
  позитива» не найдено** (истинный excess с CI ∌ 0 сохранил бы PASS — тест `clearly_below_null`
  это доказывает).
- Находки (все приняты оркестратором; код после вердиктов НЕ меняется):
  - **MED-1 (латентная семантика, не блокер):** `resolution_day` (intraday_confirm.py:245-248) для
    single-NaN t1 ставит sentinel `H_CONTROL+1=31` вместо min-конечного → rd семантически «позже»
    истинного победителя. **Измерено на val-T: `code_keep == true_keep` для k=1,2,3 (0 строк
    переклассифицировано; both-NaN=0)** → на текущих данных не материально. Харденинг на будущее:
    sentinel = min-of-finite (корректное исключение строк при single-touch с t1 ≤ k).
  - **LOW-1:** ветки реклассификации/by_year/`--repro` живут только в CLI (script:313-323, 279-282,
    383-400), unit-тестами не покрыты (связаны real-прогоном + A1).
  - **INFO-1:** `manager`-конфиг `out_root`/`reports_root` — мёртвые (читаются в routes, не
    используются; script:154).
  - **INFO-2:** EXP §1 формулировка «P_0 = закрытие бара сессии D» vs код «first open of D+1»
    (module:187-190); код соответствует pre-reg TRIALS:809 — поправить формулировку EXP
    (док-очередь).

## Итог (заполнен оркестратором после вердиктов)

- Волна 1 (A1+A2): **2/2 PASS** (оба субагента PASS, слепо, параллельно). Reduced-scope 2/2 по
  решению владельца 2026-12-06 для research/FAIL-волн до первого кандидата; полный 3×2 — только при
  кандидате и перед merge в `main`.
- Блокирующих замечаний: **0**.
- Принятые находки (код/данные/метрики после вердиктов НЕ меняются, числа не пересчитываются;
  зафиксированы документально и в трекер/док-очередь):
  - **A1-INFO:** `NAIVE_REF_VAL_T=0.5092` (intraday_confirm.py:89) — stale-label эхо; гейт использует
    per-row `acc_naive` 0.5048; не влияет на биты.
  - **A2-MED-1:** sentinel `H_CONTROL+1=31` в `resolution_day` (intraday_confirm.py:245-248) для
    single-NaN-t1; на val-T 0 строк переклассифицировано (k=1,2,3), both-NaN=0 → не материально;
    харденинг «min-of-finite» — в трекер будущих волн.
  - **A2-LOW-1:** CLI-ветки реклассификации/by_year/`--repro` не покрыты unit-тестами.
  - **A2-INFO-1:** `manager` out_root/reports_root мёртвые (script:154).
  - **A2-INFO-2:** EXP-20261207-005 §1 формулировка P_0 («закрытие бара D» vs код «first open D+1»,
    совпадает с pre-reg) — правка док-очереди.
- Код/данные/метрики после вердиктов не меняются; test не читался/не сжигался; frozen не тронуты;
  живая торговля запрещена (G7/G8).
- Решение оркестратора: **ПРИНЯТО — 2/2 PASS; волна P0-b закрыта честным FAIL (реклассификация из
  nominal PASS через геометрический нуль: obs 0.6330 == U0(geo) 0.6283, z +0.34, day-CI ∋ 0)**;
  тикет закрыт; тег `goal-P0b-done` на `wip/decomposition` (755a0c4). Следующий ход — P1-a
  (T-20261207-03), pre-reg в TRIALS до измерения.
- Подпись/дата: оркестратор opencode, 2026-12-07.
