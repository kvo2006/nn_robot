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

## Волна 1 — A1 (Reproducer): PENDING

## Волна 1 — A2 (Code-review): PENDING

## Итог (заполнен оркестратором после вердиктов)

- Волна 1 (A1+A2): **2/2 PASS / FAIL** (заполнить).
- Блокирующие замечания: (заполнить)
- Принятые находки: (заполнить)
- Решение оркестратора: (заполнить)
- Подпись/дата: (заполнить)
