# VER-20261207-007 — P1-b: направленный риск-реверсал опционной поверхности (T-20261207-04, reduced-scope 2/2) — статус: PENDING (A1+A2)

- **Артефакт:** `src/nn_robot/data/cross_rank.py` (+`smile_rank_corr`), `scripts/train_cross_rank.py`
  (`--signal/--features/--negate-signal/--prefix p1b/--report-extra`; single-col `__const`), новый
  `configs/train_cross_rank_p1b.yaml`, `tests/test_cross_rank.py` (**15 тестов**); канонический прогон
  `P1B-20261207-can1` + репро `--repro` + `P1B-20261207-can2` (**байт-детерминизм**: decisions sha
  `c0a3664be5bef5e85da0e93fd0a5d1ab0e1fc7cca61b0ba595789987c1b911c3` идентичен, payload sha `b3e46e9f73b4…`);
  отчёты `reports/p1b-P1B-20261207-can1.{json,md}` + `reports/p1b-P1B-20261207-can2.{json,md}`;
  EXP-20261207-007; TRIALS T-20261207-04 → **выполнен → FAIL (все гейт-биты)**; леджедр-строка `P1b-rr`
  FAIL (L 1.0635 = U'/U0geo); полный pytest **1462 passed exit 0** (1461+3−2 dead).
- **Git SHA:** HEAD `wip/decomposition` — интеграционный коммит волны (см. «Итог»), тег `goal-P1b-done`
  (2026-12-07). Pre-reg — `9161c9a` (ДО val-измерений, запушен; тело пре-reg T-20261207-04 не менялось).
- **Критерии приёмки (pre-registered, TRIALS.md T-20261207-04):** популяция = ВСЕ val T-пары frozen
  1.0/1.65/H30 (`d_y≠0 ∧ adm_30 ∧ val ∧ day ≤ 2025-09-26`), **без `rd>k`** (сигнал PIT ≤ D−1 из O_*-стора
  `data/processed/features_v4/O/v1/o.parquet`, one строка/(contract_id, day), side-независим).
  **Сигнал (primary):** `o_rr_25d` = IV 25Δ put − IV 25Δ call; внутридневной перцентиль-ранг
  (average-rank, [0,1]) по both-finite-подмножеству дня; медианный сплит; **направление зафиксировано
  пре-reg: LOW rr (call-скью) → LONG / HIGH rr (put-скью) → SHORT**; реализация — feed `−o_rr_25d`
  (side = LONG при композите ≥ 0.5), single-col → `__const` (ранг 0.5; медианный сплит ≡ ранг ≥ 0.5).
  **PRIMARY null = геометрия барьеров x=0 (verbatim P1-a):** p_long = sl/(sl+tp) = 1.0/2.65 = 0.37736,
  p_short = 0.62264, `U0(geo) = mean(p_i)`, SE = √(mean(p(1−p))/n), день-блочный 95% CI остатка
  `correct_i − p_i` (B=2000, seed=20261206). **Гейт (PASS):** день-CI 95% excess LB > 0 ∧ WFCV ≥ 4/5
  (5 хроно-день-фолдов, per-fold excess > 0) ∧ экономика `fill8·(2.569·p_comp − 1) ≥ 7.5` с
  `p_comp = T'_saw·U'` (0.8421), fill8 = 17.62 ⇒ требует U' ≥ 0.65899. **FAIL (excess CI ∋ 0) → P0-a
  (T-01); FAIL коммитится (ADR-0024); направление НЕ переворачивается постфактум** (смена знака = новый
  триал). Report-only: `o_smile_25d` (кривизна — только корреляция rank vs dy + within-day perm null),
  комбо rr+smile, терциль rr, by_year, single_feature. Frozen inputs не трогать; test (`day > 2025-09-26`)
  не читать; входы ТОЛЬКО pool + O_*-стор (без 1m-лейка); запрет `y/t1/c_R` в сигнале (структурная
  селекция колонок).
- **Ключевые числа (канон `P1B-20261207-can1`, val):**
  - якоря fail-fast: n_pairs_adm **10883**, n_val_T **1557**, dy_balance_val_T **0.5042** — PASS;
  - coverage **365/1557 (0.2344)**; abstain: NaN_фич **1192** + single_pair_day **27** (1219 = 1557−338);
  - n_pop **338** / n_days **96**; n_correct 174;
  - **U' = 0.514793** > **U0(geo) = 0.484035** → excess **+0.030758** (se 0.026367, z +1.167),
    день-CI 95% **[−0.016121, +0.077489] ∋ 0** → PRIMARY FAIL;
  - WFCV **3/5** (fold_excess +0.077, −0.045, +0.176, +0.048, −0.070) → FAIL;
  - экономика: p_comp 0.433543, lhs **2.002559 ≪ 7.5**, u_required **0.658990** → FAIL;
  - report-only: by_year 2024 n146 U' 0.493151 / 2025 n192 U' 0.531250; smile_corr (o_smile_25d, кривизна)
    n365 spearman **−0.067160**, within-day perm p **0.974**; combo_rr_smile n338 U' 0.485207 vs U0geo
    0.447750, excess +0.037457, CI [−0.016068, +0.091859] ∋ 0 (FAIL справочно); tercile rr n223/n96
    U' 0.533632, excess **+0.067180**, CI **[+0.001600, +0.130267] НЕ содержит 0** — маргинальный
    справочный след (report-only, не гейт; направление НЕ переворачивается); single_feature
    o_rr_25d_only == гейт;
  - **Вердикт: FAIL** — `verdict_reason: excess day-CI contains 0 (no info) -> P0-a (T-01)`.
- **Особенности воспроизведения для A1:**
  - входы: `data/processed/touch_grid/v1/RUN-20261205-touchgrid1/pool.parquet` +
    `data/processed/features_v4/O/v1/o.parquet` (O_*-стор: one строка/(contract_id, day), дедуп; side при
    наличии фильтруется на 0 — side-идентичны); 1m-лейк НЕ читается; test исключён до измерения
    (assert в CLI: `(pair.day > VAL_END).any()` → raise);
  - geo-null: `p_long = sl/(sl+tp)`; `p_short = 1 − p_long`; `U0geo = mean(p_i)`; остаток `correct_i − p_i`;
    SE = √(mean(p(1−p))/n); день-блочный bootstrap (B=2000, seed 20261206);
  - WFCV = 5 хронологических day-фолдов по val, per-fold excess = mean(correct−p); gate_ok ≥ 4/5;
  - `day` обязан быть `datetime64[ns]`; decisions.parquet: 338 строк × [contract_id, day, d_y, composite,
    n_pairs_day, eligible, o_rr_25d]; все 338 строк val → day max 2025-09-26 = VAL_END;
  - `--repro` читает ранее персистённый `run.json` — `repro.payload_sha256_match/decisions_sha256_match` = true.
- **Команда:**
  ```
  $env:PYTHONPATH='src'; .\.venv\Scripts\python.exe scripts\train_cross_rank.py --config configs/train_cross_rank_p1b.yaml --run-id P1B-20261207-can1 --signal o_rr_25d --negate-signal --prefix p1b --trial T-20261207-04 --report-extra o_smile_25d
  ... --run-id P1B-20261207-can1 --repro   # детерминизм (byte-identical)
  ... --run-id P1B-20261207-can2            # независимый повтор (decisions sha идентичен)
  $env:PYTHONPATH='src'; .\.venv\Scripts\python.exe -m pytest tests/test_cross_rank.py -q   # 15 passed
  ```
- **Доказательства A1/A2** — заполняются субагентами ниже (слепо, параллельно; вердикты друг друга не видят).

## Волна 1 — A1 (Reproducer): PENDING

- (заполняет субагент A1)

## Волна 1 — A2 (Code-review): PENDING

- (заполняет субагент A2)

## Итог (заполнен оркестратором после вердиктов)

- (статус: открытый тикет 2026-12-07)
