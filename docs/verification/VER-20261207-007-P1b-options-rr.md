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
  - экономика: p_comp 0.433507, lhs **2.003365 ≪ 7.5**, u_required **0.658990** → FAIL;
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

## Волна 1 — A1 (Reproducer): **PASS** (закрыт 2026-12-07)

- Независимый прогон с нуля под новым run-id `P1B-20261207-verA1` (не перечитывал чужой run.json;
  `--repro` канона не запускался, чтобы не мутировать tracked-артефакт другим `git_sha`).
- Детерминизм собственной парой: `payload_sha256_match=True`, `decisions_sha256_match=True`
  (payload `6cbe5605…`); decisions sha **`c0a3664be5bef5e85da0e93fd0a5d1ab0e1fc7cca61b0ba595789987c1b911c3`**
  == can1 == can2 (byte-identical). Входы только pool + O_*-стор; 1m-лейк не читается (по коду и колонкам). HEAD `35a3561`, worktree чист.
- Сверка 1-в-1 (заявлено/факт): anchors 10883/1557/0.5041747 ✓; coverage 365/1557 (0.234425) ✓;
  n_pop 338 / n_days 96 / n_correct 174 ✓; U' 0.514792899 / U0(geo) 0.484034833 ✓; excess +0.030758
  (se 0.026366, z 1.166598) ✓; день-CI [−0.016121,+0.077489] ✓ (bootstrap независимо переимплементирован,
  совпал до 12 знаков); WFCV 3/5 [0.076764,−0.045283,0.175568,0.048289,−0.069706] ✓; smile_corr −0.067160/
  perm p 0.974 ✓; терциль n223 excess +0.067180 CI [+0.001600,+0.130267] ✓; verdict FAIL тот же ✓.
- PIT/защита: decisions 1557 строк, day max = **2025-09-26 = VAL_END**, 0 строк > VAL_END; O-стор без
  ban-колонок (y/t1/c_R/c_R_cash/tp/sl/h); пре-reg `9161c9a` < интеграция `35a3561`, направление до val;
  pytest `tests/test_cross_rank.py` **15 passed exit 0**.
- ⚠ Единственное расхождение — DOK (не эксперимент): тикет/бриф заявляли `p_comp 0.433543 / lhs 2.002559`,
  факт (канон+репро) **0.4335071 / 2.003365** — опечатка транскрипции, обе версии ≪ 7.5, вердикт не меняется;
  исправлено doc-fix'ом в тикете (закрывающий коммит).

## Волна 1 — A2 (Code-review): **PASS** (закрыт 2026-12-07) — с 1 MATERIAL-находкой, см. «Итог»

- Направление зафиксировано пре-reg (`9161c9a` < HEAD); negated feed `LOW rr→LONG`
  (train_cross_rank.py:240-244; cross_rank.py:85-86/237); тесты `comp(−v)=1−comp(v)` и идентичный dy ✓.
- PIT/no-test: пара исключает test (line 104); `day > val_end` → raise (207-208); decisions day
  2024-07-29…2025-09-26 (=val); сигнал PIT на `(contract_id,_day)` (233-235), side-независим.
- Честность: abstain учтён точно (1192 NaN + 27 single-pair + 338 pop = 1557); терциль (+0.0672,
  CI LB>0) — report-only, направление НЕ перевёрнуто (EXP §3); smile_corr p=0.974; by_year оба NS;
  детерминизм can1/can2 decisions sha идентичен.
- Числа 1-в-1 в JSON/MD/EXP: coverage 0.2344, U' 0.5148, U0geo 0.4840, excess +0.0308 (se 0.0264, z 1.17,
  CI [−0.0161,+0.0775] ∋ 0), WFCV 3/5, econ lhs 2.00 ≪ 7.5, u_required 0.659.
- **MATERIAL (общий null):** `geometric_null_u` SHORT-ветка = `1 − p_up = (tp−x)/(sl+tp)` вместо
  отражённой вероятности `(sl−x)/(sl+tp)`; при x=0 код даёт 0.62264 вместо корректных 0.37736;
  эмпирика пула подтверждает P(y=1|short, val)=0.3367, а не 0.62; U0(geo) применяет по-позиционные
  passage-вероятности как бар точности T-пары — честный бейзлайн ≈ 0.5 (эмпирически dy_balance 0.5042).
- **Под null=0.5: excess = +0.0148, z≈0.54 → первичный бит всё равно FAIL; WFCV и экономика
  независимо FAIL ⇒ вердикт P1-b робастен (не флипается).**

## Итог (заполнен оркестратором после вердиктов)

- **2/2 PASS (A1 + A2)** — вердикт эксперимента P1-b = честный FAIL **подтверждён и робастен**: под
  любым честным null (гео-код 0.484, корректное отражение 0.377, T-парный 0.5/0.5042) первичный бит и
  WFCV и экономика не проходят; направление не перевёрнуто постфактум; детерминизм byte-идентичен;
  test не читался (0 строк); frozen не тронуты. Тикет **ЗАКРЫТ**.
- **MATERIAL-находка A2 принята и трекается (не меняет P1-b, но влияет на выводы других волн):**
  баг отражения/байесовской семантики в общем `geometric_null_u` (intraday_confirm.py:378) —
  SHORT-ветка даёт `(tp−x)/(sl+tp)` вместо `(sl−x)/(sl+tp)`; и U0(geo) как бар точности T-пары
  завышен/занижен относительно честного `≈0.5`. **Обязателен независимый аудит влияния на прошлые
  вердикты, зависящие от гео-null: P0-b (VER-20261207-005, реклассификация FAIL) и P1-a
  (VER-20261207-006) — arrhira под тикет VER-20261207-008 (создан); до решения аудита выводы
  P0-b/P1-a НЕ переутверждаются автоматически.**
- Doc-fix (по A1/A2, non-material): `p_comp 0.433543/lhs 2.002559` → `0.433507/2.003365` (тикет);
  математика и вердикт не менялись.
- Команда воспроизведения и ключевые числа — см. шапку тикета; pytest **1462 passed exit 0**.
