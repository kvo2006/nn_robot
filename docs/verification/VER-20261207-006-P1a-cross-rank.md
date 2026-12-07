# VER-20261207-006 — P1-a: кросс-секционная относительная `U'` (`cross_rank.py`/`train_cross_rank.py`, T-20261207-03, reduced-scope 2/2) — статус: PENDING (A1+A2)

- **Артефакт:** `src/nn_robot/data/cross_rank.py` (new), `scripts/train_cross_rank.py` (new),
  `configs/train_cross_rank.yaml` (new), `tests/test_cross_rank.py` (**12 тестов**); канонический прогон
  `P1A-20261207-can2` + репро `P1A-20261207-can2 --repro` (**байт-детерминизм**: payload sha
  `1721e84e9e7c1e07a0194bdb3031f2dbea74db9ece50dda079a1b4dc56835071`, decisions sha
  `98b70f5de0d422119fd9d067f5cae11bd8bb2ade193f3eab99ed38a69fdfd694`);
  отчёты `reports/p1a-P1A-20261207-can2.{json,md}` (канон) + `reports/p1a-P1A-20261207-can1.{json,md}`
  (исторический прогон с прежним счётчиком абстиненции; числа не менялись); EXP-20261207-006; TRIALS
  T-20261207-03 → **выполнен → FAIL (все гейт-биты)**; леджедр-строка `P1a-cross-rank` FAIL
  (L 0.9594 = U'/U0geo); полный pytest **1459 passed exit 0** (1447 + 12).
- **Git SHA:** HEAD `wip/decomposition` `ef105e5` (интеграционный коммит волны), тег `goal-P1a-done`
  (2026-12-07). Pre-reg — `2a3bd8f` (ДО val-измерений, запушен).
- **Критерии приёмки (pre-registered, TRIALS.md T-20261207-03):** популяция = ВСЕ val T-пары frozen
  1.0/1.65/H30 (`d_y≠0 ∧ adm_30 ∧ val ∧ day ≤ 2025-09-26`), **без `rd>k`** (сигнал PIT ≤ D−1 из
  F4-стора `carry_z_252`+`x_ret_21_raw`, внутридневные перцентиль-ранги по both-finite-подмножеству дня,
  композит = mean, median-сплит: LONG при композите ≥ 0.5 / SHORT < 0.5; абст. день < 2 eligible-пары
  или NaN фич). **PRIMARY null = геометрия барьеров x=0:** p_long = sl/(sl+tp) = 1.0/2.65 = 0.37736,
  p_short = 0.62264, `U0(geo) = mean(p_i)`, SE = √(mean(p(1−p))/n), день-блочный 95% CI остатка
  `correct_i − p_i` (B=2000, seed=20261206). **Гейт (PASS):** day-CI 95% excess LB > 0 ∧ WFCV ≥ 4/5
  (5 хроно-день-фолдов, per-fold excess > 0) ∧ экономика `fill8·(2.569·p_comp − 1) ≥ 7.5` с
  `p_comp = T'_saw·U'` (0.8421), fill8 = 17.62 ⇒ требует U' ≥ 0.6589. **FAIL (excess CI ∋ 0) → P1-b
  (T-04); FAIL коммитится (ADR-0024).** Терциль, by-year, одиночные фичи — report-only. Frozen inputs
  не трогать; test (`day > 2025-09-26`) не читать.
- **Ключевые числа (канон `P1A-20261207-can2`, val):**
  - якоря fail-fast: n_pairs_adm **10883**, n_val_T **1557**, dy_balance_val_T **0.5042** — PASS;
  - coverage **1157/1557 (0.7431)**; abstain: NaN_фич **400** + single_pair_day **33** (433 = 1557−1124);
  - n_pop **1124** / n_days **156**; n_correct 518;
  - **U' = 0.460854** < **U0(geo) = 0.480360** → excess **−0.019506** (se 0.014458, z −1.349),
    day-CI 95% **[−0.049813, +0.013369] ∋ 0** → PRIMARY FAIL;
  - WFCV **1/5** (fold_excess −0.073014, −0.019162, +0.040554, −0.016819, −0.038729) → FAIL;
  - экономика: p_comp 0.388085, lhs **−0.052725 ≪ 7.5**, u_required 0.658990 → FAIL;
  - report-only: by_year 2024 n404 U' 0.4381 / 2025 n720 U' 0.4736; carry_only excess **−0.031961**
    (CI [−0.061176, −0.000713] исключает 0 — анти-ранжирует); momentum_only n1525 excess **+0.031921**
    (CI [−0.002558, +0.064059] ∋ 0 — NS); tercile n725 excess −0.037814 (CI [−0.079906, +0.003317] ∋ 0);
  - **Вердикт: FAIL** — `verdict_reason: excess day-CI contains 0 (no info) -> P1-b (T-04)`.
- **Особенности воспроизведения для A1:**
  - входы: `data/processed/touch_grid/v1/RUN-20261205-touchgrid1/pool.parquet` + `F4/v1/f4.parquet`
    (side 0), 1m-лейк НЕ читается; test исключён до измерения (assert в CLI);
  - geo-null: `p_long = sl/(sl+tp)`; `p_short = 1 − p_long`; `U0geo = mean(p_i)`; остаток
    `correct_i − p_i`; SE = √(mean(p(1−p))/n); день-блочный bootstrap (B=2000, seed 20261206);
  - WFCV = 5 хронологических day-фолдов по val, per-fold excess = mean(correct−p); gate_ok ≥ 4/5;
  - `day` обязан быть `datetime64[ns]`; decisions.parquet: 1557 строк × [contract_id, day, d_y,
    composite, n_pairs_day, eligible, carry_z_252, x_ret_21_raw];
  - `--repro` читает ранее персистённый `run.json` — `repro.payload_sha256_match/decisions_sha256_match` = true.
- **Доказательства A1/A2** — заполняются субагентами ниже (слепо, параллельно; вердикты друг друга не видят).

## Волна 1 — A1 (Reproducer): PASS

- Независимый пересчёт С НУЛЯ (scratch `.tmp/a1_repro_p1a.py`, без импорта `cross_rank.py`, только
  pyarrow/pandas из pool.parquet + F4/v1/f4.parquet) воспроизводит **все** заявленные числа
  (tolerance ≪ 1e-4, большинство точно до 8+ знаков): n_pairs_adm 10883 / n_val_T 1557 /
  dy_balance 0.5042; coverage 1157/1557 (0.7431); n_pop 1124 / 156 дн / n_correct 518;
  **U' 0.460854 / U0geo 0.480360 / excess −0.019506 / se 0.014458 / z −1.349**,
  день-CI **[−0.049813, +0.013369] ∋ 0**; WFCV fold_excess [−0.073014, −0.019162, +0.040554,
  −0.016819, −0.038729], n_pass 1 (gate_ok False); law lhs −0.052725 / p_comp 0.388085 /
  u_required 0.658990; by_year 0.4381(404)/0.4736(720); carry_only −0.031961 (CI [−0.061176,−0.000713]);
  momentum_only n1525 +0.031921 (CI [−0.002558,+0.064059]); tercile n725/144д −0.037814
  (CI [−0.079906,+0.003317]).
- **Детерминизм:** decisions.parquet пересчитан байт-в-байт; 2 свежих прогона пайплайна
  (`A1-REPRO` baseline + `--repro`) → `payload_sha256_match=True`, `decisions_sha256_match=True`;
  decisions sha == канон `98b70f5d…`. pytest `test_cross_rank.py` **12 passed**; полный pytest
  **1459 passed exit 0** (совпадает с заявкой).
- **Test-not-read:** decisions day max **2025-09-26 = VAL_END**; CLI reads только `pool.parquet` +
  `f4.parquet` (без 1m/candles); сигнал — только `carry_z_252`/`x_ret_21_raw` (PIT ≤ D−1, side 0);
  y/t1/c_R в путь сигнала не входят (d_y только для `correct`).
- **Замечания (не блокируют):** A1-REPRO оставил untracked `reports/p1a-A1-REPRO.{json,md}`
  (доказательства; data gitignored) — сохранены коммитом закрытия; правка в собственном scratch-коде
  (индексация by_year), не в их коде; расхождений с `cross_rank.py` не найдено.

## Волна 1 — A2 (Code-review): PASS

- Независимый пересчёт (свой скрипт, без импорта модуля): n_pop 1124/156 дн, U' 0.4608540925,
  U0geo 0.4803599006, excess −0.0195058081, se 0.0144582, z −1.349, день-CI [−0.049813, +0.013369] ∋ 0,
  WFCV 1/5 (−0.073014/−0.019162/+0.040554/−0.016819/−0.038729), p_comp 0.388085, law lhs −0.052725,
  u_required 0.65899, L 0.95939 — **все побитово совпадают с каноном**.
- Чек-лист: а) пре-reg честен (коммит `2a3bd8f`, docs-only; run пишет git_sha=`2a3bd8f`; тело пре-reg
  (TRIALS:859-908) не менялось после; реализация 1-в-1); б) популяция = все val T (без rd>k),
  абстиненция 400 NaN + 33 single-pair, элиджибилити только по PIT-фичам ≤ D−1 и размеру дня (не исход),
  correct = (pred-long)==(d_y==1); в) гео-null x=0 (0.37736/0.62264), только сторона+геометрия, 0
  свободных параметров; SE/день-CI B=2000 seed=20261206 репро 1-в-1; г) primary = ci_lb>0; FAIL при ∋0;
  PASS/PARTIAL при позитиве не подавляются (тест all-LONG→PASS); econ_ok=false согласован; д) merge
  (contract_id,day) side-0 PIT ≤ D−1; 1m-лейк не читается; d_y только в correct; `day` datetime64[ns];
  val assert + исключение test; е) `--repro` читает ранее персистённый run.json; can2 payload/decisions
  sha matched=true; з) EXP/ledger числа = канон, отчётность не завышает; и) `_fold_id` — хронологические
  квант-баки по дням.
- **Находки (MATERIAL 0; вердикт FAIL, честен; код после вердиктов НЕ меняется):**
  - **MEDIUM (латентный, не влияет):** гео-null — бесконечно-горизонтный gambler's ruin на популяции,
    условной на T-фиксации в H=30 (cross_rank.py:242-243 via intraday_confirm.py:349-439);
    кондиционирование сдвигает U0geo нюансом, но в **не-выгодную** тестеру сторону → FAIL робастен
    (obs < null). Харденинг «конечно-горизонтный нуль» — в трекер будущих волн.
  - **LOW-1:** строка таблицы TRIALS:801 — «квартиль дня; медиан-сплит — report-only», «z ≥ 1.96» —
    устаревшая формулировка vs авторитетного блока (медиан primary, день-CI LB>0); реализация следует
    детальному блоку. → doc-fix коммитом закрытия.
  - **LOW-2:** «мин 1, медиана 7 пар/день» (TRIALS:915, EXP) — факт по eligible-популяции **min 2,
    median 8**; проза, гейт не затрагивает. → doc-fix коммитом закрытия.
  - **LOW-3:** journal/EXP заявляют «ban-assert y/t1/c_R» — в коде явного assert нет
    (train_cross_rank.py:180-186,199-204); запрет выполнен структурно (селекция колонок) — утечки
    нет. → формулировка doc-fix коммитом закрытия.

## Итог (заполнен оркестратором после вердиктов)

- Волна 1 (A1+A2): **2/2 PASS**. A1 — независимый репро с нуля, все числа 1-в-1 (tolerance ≪ 1e-4),
  детерминизм подтверждён (decisions sha `98b70f5d…`, `--repro` True/True), pytest 12 passed / 1459
  total exit 0, test не читался (day max 2025-09-26). A2 — слепое ревью: пре-reg честен (коммит
  `2a3bd8f` до val-измерений, тело пре-reg не менялось), утечек/PIT-нарушений 0, математика 1-в-1,
  вердикт-логика не подавляет позитив (PASS/PARTIAL при CI LB>0 воспроизводим), отчётность не завышает.
- Блокирующие замечания: нет (MATERIAL 0).
- Принятые находки:
  - **MEDIUM (латентный, в трекер будущих волн):** гео-null — бесконечно-горизонтный gambler's ruin на
    популяции, условной на T-фиксации в H=30 (cross_rank.py:242-243 via intraday_confirm.py:349-439);
    кондиционирование смещает U0geo в **невыгодную** тестеру сторону → FAIL робастен (obs < null).
    Харденинг «конечно-горизонтный нуль» — при следующем использовании гео-нуля.
  - **LOW-1/2/3 (non-material, doc-fix коммитом закрытия):** устаревшая формулировка таблицы TRIALS:801
    («квартиль дня; z ≥ 1.96») → медиан primary / день-CI LB>0; «мин 1, медиана 7 пар/день» (TRIALS:915,
    EXP) → факт **min 2, median 8**; «ban-assert y/t1/c_R» → запрет структурный (селекция колонок,
    явного assert нет).
- Решение оркестратора: **VER-20261207-006 ЗАКРЫТ 2/2 PASS**. Код/данные/метрики после вердиктов
  НЕ меняются; только non-material doc-fixes коммитом закрытия. Вердикт волны сохраняется: **P1-a FAIL** —
  кросс-секционный направленный скоринг стороны по carry+momentum (PIT ≤ D−1) не даёт информации сверх
  геометрии барьеров; следующий ход — **P1-b (T-20261207-04)** (пре-reg зарегистрирован, commit `9161c9a`).
- Подпись/дата: opencode (оркестратор), 2026-12-07.
