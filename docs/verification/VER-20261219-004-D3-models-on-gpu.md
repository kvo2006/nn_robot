# VER-20261219-004 — D3: модели на GPU — лестница L1–L5 (DATA-FIRST → GPU-NN, PLAN-20261219s, T-20261219-64)

- **Артефакт:** лестница L1 ridge → L2 GBDT-rank → L3 low-cap MLP → L4 per-name TCN → L5 TCN+cross-slot-attention на
  immutable `df-d2-20261219` (одни purged-фолды); код —
  `src/nn_robot/models/d3_ladder.py`, `src/nn_robot/data/hg_d3_cv.py`, `src/nn_robot/data/hg_d3_metrics.py`,
  раннер `scripts/diag/hg_d3_20261219.py`, тесты `tests/test_d3_cv.py` + `tests/test_d3_metrics.py` +
  `tests/test_d3_models.py` (31), отчёт `reports/df-d3-20261219.{json,md}` + `-run.json`
  (payload `43b3efaa535078b152626eb4b01db8969ffa579ff906e8a5e0049cf0220c1418`, канон == RERUN ×2),
  EXP-20261219-004
- **Git SHA:** ветка `wip/lp-net`; HEAD `629ba40` (на время генерации канона; финальный коммит — в чек-листе задачи)
- **Автор (не проверяет):** opencode
- **Оркестратор:** opencode
- **Критерии приёмки:** пре-рег `docs/experiments/TRIALS.md` T-20261219-64 (лестница на одних purged-фолдах 8 блоков
  purge 8 / embargo 24 own-bar, fold 0 warm-up; NN на GPU fail-fast; 5 сидов ансамбль; early stop + Platt/ECE ≤ 0.05
  только на common val; метрики — top-k EV / precision@k / hit (k=5, H=8, 14.5 бп RT) + книга судьи
  `judge_rollout_hourly` delay7 k=5 план+guards; парсимония и правило кандидата до прогона; placebo + стресс +15′ +
  latency 300 имён p50≤10с/p95≤30с; инварианты; `run.json`; канон == RERUN; ≤12 GPU-ч);
  `docs/research/PLAN-20261219s-data-first-gpu-nn.md` (§3 D3), ADR-0042 (без производных гейтов);
  reduced-scope 2/2 для research/FAIL-артефакта до первого кандидата (решение владельца 2026-12-06);
  единственный числовой порог T-20261217-54 — только D5.
- **Ограничения/инварианты:** `test` (≥ 2025-04-24) не читается (кэш hard-cut ≤ VAL_END 2025-04-23,
  `n_test_in_aggregates=0`); `data/raw/forward` не используется; GPU обязателен (L3–L5, fail-fast без CUDA);
  живая торговля запрещена (G7/G8); одних фолдов/импитного протокола для всех ступеней — обязательно.
- **Пакет контекста:**
  - Пре-рег: `docs/experiments/TRIALS.md` L3161–3214 (T-20261219-64), L… (T-20261219-61…63);
  - Кэш: `data/processed/datasets/df-d2-20261219/` (features.raw f16 1197785×37 `b9187185f2ad…`,
    targets.raw f32 1197785×9, index.parquet, manifest.json);
  - Данные судьи: `.tmp/hg_hourly_300.parquet`, `.tmp/hg_hourly_entry_300.parquet`;
  - Ожидаемые числа (пре-рег): OOF на folds 1–7 + val; IC диагностика; candidate по правилу; QA: n_test=0,
    lookahead_ok, missed ≤ 1 %, cost ≤ 0.30 %/мес; канон == RERUN.
  - Команды (см. §«Воспроизведение» EXP-20261219-004): `.\scripts\run.ps1 scripts\diag\hg_d3_20261219.py`
    (канон + RERUN), `.\scripts\run.ps1 -m pytest tests\test_d3_cv.py tests\test_d3_metrics.py tests\test_d3_models.py -q`.

## Волна 1 — воспроизведение и корректность (reduced 2/2)

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля | **PASS** | полный отчёт: `logs/verification/VER-20261219-004/A1-reproduce.md`. 5/5 пунктов: (1) независимый GPU-прогон канона (прямой запуск, exit 0, 137.4 мин) — **payload `43b3efaa…` дословно равен канону**, diff против резерва `_NONDET`: scrubbed_equal=True, invariants/ladder numbers равны; (2) immutable кэш — поблочный SHA256 features.raw `b9187185…` / targets.raw `b9e68e2e…` / manifest `29dcc2ba…` совпали; (3) пересчёт с нуля (`A1_reproduce.py`, EXIT=0): 1 197 785 баров / 20087 слотов / 1589 дней ≤ 2025-04-23, val 14.978 %, cv_folds 8/8 совпали (fold 0 warm-up), полный L1 ridge OOF+книга дословно = канону (IC 0.0016, top-kEV 16.286, книга +0.076/−17.82, n_test=0); (4) тесты: pytest-трио 31 passed (вкл. CUDA-детерминизм), fast gate 217 passed; (5) run.json — git `629ba40`, seeds (7,11,15,19,23), все SHA, GPU/VRAM/peak совпали. Non-blocking: метадата `amp:bf16` у L5 (фактически fp32) — косметика, зафиксирована в EXP §2; канон намеренно не переснимался. |
| A2 | Ревью кода/логики против спецификации | **PASS** | полный отчёт: `logs/verification/VER-20261219-004/A2-code-review.md`. 6/6 пунктов PASS: (1) CV-протокол — 8 блоков по train-дням, fold 0 warm-up (канон n_train=0), purge 8 / embargo 24 own-bar (`hg_d3_cv.py:176,182-183`), ассерт порядка; val ≤15 % вне train/eval; общие фолды; (2) имputation/окна/L5 — fold-train медиана единый протокол, причинные окна, слот=(день,час) ⇒ val-день не контекст train-слота; (3) NN/GPU — `cuda_guard` fail-fast (L394,517), init в seeded-контексте (L412,542), тест байт-детерминизма, bf16 L3/L4; (4) метрики — top-k EV/precision@k/hit, судья delay7 k=5 plan+guards, QA-формула; (5) **расхождение правил — корректная двоякость двух независимых пре-регистрированных формул (парсимония→L3, кандидат→L2), не противоречие**; (6) OOF/канон — payload `43b3efaa…` пересчитан со снапшота независимо, совпал точно; инварианты True; run.json. Тесты сам запускал: 31 passed. Non-blocking 4: метка `amp:bf16` у L5 неточна (L5 фактически fp32, что по пре-регу допустимо — bf16 явно только для L3); GPU-детерминизм-тест same-process (межпроцессный базис — механизм deterministic_torch + seeded-init + канон==RERUN); парсимония сравнивает с running-kept (на данных итог идентичен L3); утилизация GPU на пике не замерялась (end-снимок 7 %). |

## Волны 2–3

Полный 3×2 — только при кандидате и перед merge в `main` (решение владельца 2026-12-06); для D3 (research,
информационная волна — выход лестница + OOF + книга → кандидат на D4) — reduced 2/2.

## Известные особенности протокола (пре-рег, диагностика, не гейты)

1. **OOF включает val-срез** («OOF = eval-блоки фолдов 1..7 + финальный val-срез, ансамбль по 7 фолдам» — пре-рег).
   Val используется и для early stopping (выбор эпохи по val-loss) ⇒ val-часть OOF слегка оптимистична;
   eval-блоки чисты. A3/A4-вопрос для D4 — не гейт здесь.
2. **ECE (≤ 0.05)** калибруется и измеряется на том же val (in-sample) — диагностика, не гейт.
3. **IC — диагностика** (D0: средняя IC не инвариантна к top-k EV); решательное пространство — top-k EV / hit / книга.
4. **Candidate — handoff на D4**, НЕ приёмка: приёмка — T-20261217-54 на D5, один `test`.

## Итог

- Вердикт: **PASS — A1 PASS (5/5) + A2 PASS (6/6); блокеров нет**.
- Замечания: 1 non-blocking у обоих проверяющих (метадата `amp:bf16` у L5 — L5 обучается в fp32, что по пре-регу
  допустимо, bf16 явно только L3; косметика, канон намеренно не переснимался). Расхождение «парсимония→L3 /
  правило кандидата→L2» — независимые пре-регистрированные правила (A2 PASS), решено в пре-реге D4 на ОБОИХ L2+L3.
- Решение оркестратора: **D3 закрыт, переход D3 → D4** (T-20261219-65, пре-рег зафиксирован до кода D4). `test`
  не читался (n_test=0 во всех 5 книгах); frozen не тронуты; живая торговля запрещена (G7/G8).
- Подпись/дата: opencode, 2026-12-20

> Вердикт без доказательств недействителен. Автор артефакта не может быть проверяющим.
