# VER-20261230-027-G5-target — волна «ось таргетов» (T-20261230-G5T, 72 триала) — терминал PLAN-20261229

- **Артефакт:** FAIL-артефакт волны G5-target: обучающий скрипт `scripts/diag/g5_target_train_20261230.py` +
  сборщик расширенных фолдов `scripts/diag/g5_ext_folds_20261230.py` + тесты `tests/test_g5_target_train.py`
  (13 тестов); отчёты `reports/g5-target-20261230.{json,md}` + 72 скора `reports/g5-target-20261230-scores/*.S.npz`
  + `reports/g5-judge-<cfg>-20261230.*`; датасет `g5-20261230` (payload `c0669c94…`) и расширенные фолды
  `g5-20261230-cvext` (payload `5f599d94…`, canon==RERUN).
- **Git SHA:** `74b9368` (тренер+фолды+тесты+TRIALS); VER-записи — после этого тикета; отчёты — gitignored.
- **Автор (не проверяет):** ведущий агент сессии.
- **Оркестратор:** ведущий агент сессии.
- **Критерии приёмки:** пре-рег T-20261230-G5T (TRIALS.md, до кода, commit `8e9b5c8`) — 9 осей × 8 конфигов =
  72 триала, ворота `r_w ≥ 50 бп ∧ mean > 0` ∧ ≥5 положительных ПОКРЫТЫХ лет (n>0); «после ВСЕХ осей лучший
  r_w < 50 или mean ≤ 0 → честный FAIL с числом + ADR (терминальная FAIL-ветвь)»; DSR-семейство 34+72 = **106**;
  RULES §9 / §2 reduced 2/2 до первого кандидата (решение владельца 2026-12-06).

## Объём (reduced 2/2)

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение чисел | **PASS (NUMBERS-PASS)** | Проверено 72/72 npz: shape G=(20087,153), provenance (ticket/class/model/target/kind/seed 20261230/cs_center/oof), n_finite и oof_sha256 пересчитаны — расхождений 0; CS-центрированность share=1.0 во всех. **Независимое переобучение на GPU** (RTX 5060 Ti, seed 20261230, peak 929.1 МБ, 184.2 с): 10 триалов (rank_pct_h8, tp_before_sl_8, barrier_outcome_24, trend_ret_8, qv_8 × xgb_md6_lr03_n800, r1_ridge_a1) — mean/r_w/T/n и oof_sha256 **побайтово совпадают** с каноном (deltaMean=0.0000, n точно; same-day детерминизм). **Ворота независимо**: по book_adj+by_year всех 72 — прошедших **0**, best=None, равно `verdict` отчёта; лучший r_w = **48.92** (trend_ret_8:xgb_md6_lr03_n800) < 50 ⇒ честный FAIL. Honesty: (a) test/буфер не читаются (assert day.max()≤2025-04-23, `not split==test` trainer:174-175; n_test_read=0 ×72); (b) ворота — до кода (TRIALS.md:5580,5624-5633, pre-reg commit `8e9b5c8`, N=72/DSN 106); (c) фолды cvext валидны (fold0 warm-up, purge 8/embargo 24, train∩eval=0, 7/7 лет покрыты); (d) судья независимо `--regress` PASS (gbdt70 −0.596/−3.69/981, oracle 9.91/416.98/845); rerun лучшего скора 1:1 (mean 0.782, r_w 48.92, n 751). Артефакты: `.tmp/ver_a1_g5t_*`, `reports/_ver_a1_g5t*`. |
| A2 | Ревью кода/логики/протокола | **PASS** (6/6 пунктов) | (1) PIT: fold_stats/impute/z-score train-only того же фолда (train:424,428-429,444-454); early-stop на stop-срезе ВНУТРИ train (:300-311,445-453); isotonic leave-one-fold на OOF (:493-511); CS-центр per-slot по ПРЕДСКАЗАНИЯМ (:528-535). (2) Фолды: build_ext_folds семантика = build_folds датасета (g5_dataset:335-349); purge/embargo на границах, fold0 warm-up — lookahead нет. (3) Таргеты: frozen barrier {0=SL,1=TP,2=timeout} (hg_d2h1:734-776) → multiclass num_class=3, скор P(TP)−P(SL); binary timeout=0; R1-LPM timeout исключён из обоих индикаторов; rank relevance clip(round(pct·30),0,30) монотонно; qv_8=spa/sqrt(qv). (4) Судья: CFG k=4/q .85/dec .65/floor −0.02, risk_cap_nav=True, q85 — только train-регион (surge_cand2:336-343), маска G3 + shortable 73; harness не изменён. (5) Ворота: verdict() строго одновременно, порог не менялся; пересчёт лучшего — r_w 48.92<50 ⇒ FAIL; pass_all из 72 = []. (6) Гигиена: assert ≤2025-04-23, n_test=0, canon==RERUN, **быстрый гейт 523 passed / 19.54 s / exit 0**. Замечание (не-блокер): sha256 совпадает у xgb_md6_lr03/_n800 на rank_pct_h8 (артефакт early-stop best_iteration<400, данные целы). |

## Итог

- Результат: **волна G5-target — ЧЕСТНЫЙ FAIL → терминал PLAN-20261229** (пре-рег: FAIL-ветвь). Лучший по волне
  `trend_ret_8:xgb_md6_lr03_n800` mean +0.782 %/мес, r_w **48.92 бп < 50 бп**, Ω 11.73 %, n 751, покрытые годы
  5/7 положительных (2022/2025 отрицательны) — ворота не выполнены по единственному критерию r_w. Все 8
  альтернативных осей таргетов слабее якорной регрессии (binary 36.84 · path 27.55 · qv 24.14 · multiclass 24.33 ·
  rank 17.88 бп); pass_all из 72 = 0. Для цели 3 %/мес нужен r_w ≈ 102 бп = 24 % adj-оракула (9.91 %/мес).
- Сводка: 72 триала, max r_w 48.92 бп, max положительных лет 5/7; кандидата на dividend-adjusted нет.
- Все 6 PASS: **нет** (reduced 2/2 — решение владельца 2026-12-06 до первого кандидата).
- Блокирующие замечания: нет.
- Что исправлено: 3 фикса тренера в ходе смоука (CLI nargs PS-safe; XGB rank int-relevance 0..30; R1-LPM NaN-safe
  fit) — до полного прогона, все покрыты тестами; пост-прогон правок не было. Быстрый гейт **523 passed**.
- Решение оркестратора: **принять** терминальный FAIL G5-target с числом 48.92 бп; материал для ADR-0072
  (терминал PLAN-20261229 → ПЛАН ВЫПОЛНЕН).
- Подпись/дата: оркестратор, 2026-12-30.
