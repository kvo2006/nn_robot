# VER-20261208-003 — W1 xsec-alpha-factory: канон FAIL + фиксы входного слоя (PLAN-20261208d, reduced-scope 2/2)

- **Артефакт:** `src/nn_robot/data/xsec_grid.py` (`eligible_wide`, `_run_pbo`, `gate_verdict.best`,
  `condition_masks`, `make_scores`/`make_weights`/`cell_series`/`cell_stats`/`dayblock_ci`/`run_grid`) +
  `scripts/xsec_factory.py` (`build_gdata` на `eligible_wide`, universe-фильтр, `payload_sha256`,
  `--reuse`→SystemExit 1) + `tests/test_xsec_grid.py` (+3 регрессионных теста);
  `.tmp/verify_universe_fix.py`, `.tmp/val_report_best_cell.py` (отчётные, не в `src/`).
- **Артефакт данных/отчёты:** канон `data/reference/xsec_factory/xsec-factory-W1CANON2/{run.json,
  manifest.json,cells.json}` + `reports/xsec-factory-xsec-factory-W1CANON2.{json,md}` +
  `-val.{json,md}`; репро `data/reference/xsec_factory_repro/`; superseded `…W1CANON.{json,md}`
  (не перезаписывался).
- **Масштаб 2/2:** W1 = research/FAIL-артефакт до первого кандидата — reduced-scope A1+A2 (решение
  владельца 2026-12-06; полная 3×2 только для кандидата, перед merge в `main`).
- **Git SHA:** HEAD `517a8b6` (B2 grid) + незакоммиченные фиксы в рабочем дереве; канон собран на
  `517a8b6` (payload несёт `git_sha=517a8b6` по дизайну); коммит фиксов+доков — при закрытии волны,
  тег `xsec-W1-done`.
- **Автор (не проверяет):** opencode; **оркестратор:** opencode; **владелец:** kvo2006.
- **Мотивация:** материал — канонный результата W1 (гейт) + 3 фикса дефектов входного слоя (влияют на
  семантику all-pass/селекции ячейки).
- **Критерии приёмки (W1 done_when, PLAN §2/TRIALS T-20261208-02):** ∃ real-ячейка net-Sharpe ≥ 0.35 ∧
  day-CI LB > 0 после дефляции за N_trials=2240 ∧ ≥ 6/10 лет «+» ∧ плацебо не проходит; иначе FAIL.

## Канонические числа (для слепой сверки A1; не подсказывать «правильный ответ»)

- Вселенная (фикс 1): **mean 50.06 имён/день, медиана 42, train-активных дней 800/1925 = 0.416**;
  sim-окно 2016-01-04…2023-09-12 (1925 дн), 93 мес / 8 лет; costs 0.0010/0.0007 one-way.
- Гейт: `gate.pass=false`; **n_pass_real 0 / n_pass_placebo 0**; n_real == n_placebo == 2240.
- **max_sharpe 0.260198** (top-1 = `mom/minr/h1/quint/reg1`); **n_ge_sr_star 0** (sr_star_common
  0.362588); **max_deflated_lb_pct −0.014538**; **PBO_le_0.5 0.625** (S=512, T=93, rel_rank_mean
  0.388; дефляционная PBO z 0.779 / p 0.832 — report-only).
- **best (по дефляции) index 1844 = `risk/tz/h10/quint/reg3`**: train cost 0.001 — n_days 53,
  mean +0.0131 %/мес, sd 0.0763, sharpe 0.1719, t 1.658, dd p5 −0.112 %, pos_month_frac 0.086,
  turnover 0.0816/день; годы «+» 2/8 (2020 +0.0078, 2021 +0.0103); день-CI (B=2000, seed 20261208)
  [−0.048, +2.97]·10⁻² %/мес.
- **Val-отчёт (report-only) той же ячейки**: 57 активных дней, **mean +0.033 %/мес, sharpe 0.028,
  t 0.123, день-CI [−0.463, +0.602] ∋ 0**, dd p5 −1.95 %, годы 2023 +0.0015 / 2024 +0.0094 / 2025 0.0.
- **Байт-детерминизм:** репро того же run-id в `--data-root data/reference/xsec_factory_repro` →
  **payload_sha256 = `d3c32087c196b6d03743b263efae416c415cf2225d35fd5fbf900294e80085e4` байт-идентичен**
  (run2: другой run-id → другой payload по дизайну — run_id/git_sha в payload).
- Тесты: `pytest test_xsec_grid.py test_xsec_factory.py` = **37 passed**; полный pytest ≈ 1530 passed.
- test-сегмент в симуляции НЕ участвует (симметрично train; тест 0 test-дней прочитано).

## Пакет контекста A1 — независимое воспроизведение с нуля (слепое)

1. Собрать и прогнать тесты: `.\scripts\run.ps1 -m pytest tests\test_xsec_grid.py tests\test_xsec_factory.py -q`
   (ожидание 37 passed). Полный non-GPU pytest при желании.
2. **Независимая проверка вселенной** (не через `build_gdata` целиком): из frozen panel
   `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet` по дням train-окна посчитать eligible
   = медианный VALUE20 ≥ 50 млн ₽ ∧ age ≥ 120 дн ∧ liquid20; день активен при ≥ 40 eligible; сверить
   mean 50.06 / медиана 42 / 800 активных train-дней из 1925.
3. **Канон**: пере-прогнать тем же скриптом того же run-id `xsec-factory-W1CANON2` в ДРУГОМ data-root
   (например `--data-root data\reference\xsec_factory_verify --out reports\a1-verify`) — скрипт должен
   выйти 0 и дать `payload_sha256` **байт-идентичный `d3c32087…`** (в существующем data-root тот же run-id
   = exit 1, по дизайну). Сверить ключевые числа из JSON артефакта: max_sharpe 0.260198, n_ge_sr_star 0,
   sr_star 0.362588, max_deflated_lb_pct −0.014538, PBO 0.625, best index 1844 со всеми полями.
4. **Val-отчёт**: `.\.scripts\run.ps1 .tmp\val_report_best_cell.py` → числа из §Val выше; сверить
   CI ∋ 0 и 57 активных дней.
5. **Плацебо/дефляция**: убедиться, что placebo прошли тот же код-путь (0/2240) и что дефляция использовала
   N=2240 (sr_star в отчёте), т.е. multiple-comparisons учтены.
6. Проверить, что `reports/xsec-factory-xsec-factory-W1CANON.{json,md}` и `data/reference/xsec_factory/
   xsec-factory-W1CANON/` **не изменены** (superseded-история), frozen panel `panel.parquet` не тронута
   (mtime/sha `a04866cd…`), test-строки не использованы.

## Пакет контекста A2 — слепое ревью кода против RULES/PLAN/TRIALS (слепое)

- `xsec_grid.py`: `eligible_wide` (NaN→False, единый источник маски), `build_gdata` потребитель маски,
  `_run_pbo` (интерфейс `pboc_cscv`: хрянит ли `sub`/наблюдения без `.T`), `gate_verdict.best` (по всем
  2240 real; `max_deflated_lb_pct` в %), `condition_masks` (пороги ТОЛЬКО train — PIT), `make_scores`
  tz-ветка (own-history 252, min 126 — без lookahead), `dayblock_ci` (B=2000, seed 20261208),
  placebo (shared uniform rank, rng seed 20261208).
- `scripts/xsec_factory.py`: `build_gdata` (fwd_ret_* — таргеты из frozen panel, НЕ фичи; reindex
  hygiene; universe-фильтр 50 млн/120 дн/liquid20), `--reuse`/существующий run-id → fail-fast (не
  перезаписывать канон), `payload_sha256` (sort_keys, исключая generated_utc), PBO subsample ≤512
  (report-only, не гейтит).
- Критично: (1) никакого lookahead — признаки ≤ D, условия по train, fwd-таргеты не входят в признаки;
  (2) дефляция честно за N_trials=2240 (а не за 1); (3) плацебо тот же путь; (4) фиксы багов 1–3
  реально меняют поведение (NaN-ячейки не eligible; PBO без transpose-ошибки; best из всех 2240);
  (5) канон/сущест. артефакты не перезаписываются; frozen panel не тронута; (6) гигиена: без абсолютных
  путей/секретов, детерминизм, типизация.
- Формат ответа: ≤ 300 слов + `file:line` + команды/числа/доказательства; вердикт PASS/FAIL/BLOCKED.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля | **PASS** | `logs/verification/VER-20261208-003/A1.md`: 37 passed exit 0; независимая eligibility 50.06/42/800-1925 (0 mismatch); канон-репро → payload_sha256 `d3c32087…` байт-идентичен; все гейт-числа 1-в-1 (0.260198/0/2240/−0.014538/PBO 0.625/best 1844); val 57 дн/+0.033258 %/мес/CI [−0.4627,+0.6020] ∋ 0/dd_p5 −1.948 %; плацебо 0/2240; N=2240 дефляция; test не читался; superseded+канон не тронуты; 1 не-материальная doc-опечатка (CI 0.297→2.97·10⁻²) → исправлена до коммита |
| A2 | Ревью кода/логики против спеки/гейта | **PASS** | `logs/verification/VER-20261208-003/A2.md`: 37 passed exit 0; no-lookahead подтверждён (признаки ≤ D, условия только train, `fwd_ret_*` не фичи); дефляция N=2240 (sr_star 0.3626 совпал); плацебо тот же путь; 3 фикса — реальные регрессии; канон не перезаписывается (SystemExit 1); гигиена/типизация; TRIALS-соответствие; 0 BLOCKER/0 материальных MED; 3 LOW приняты документально |

## Итог

**Волна закрыта 2/2 PASS** (2026-12-08). Вердикт W1 — честный **FAIL** (гейт TRIALS T-20261208-02 не
достигнут: max_sharpe 0.260 < 0.35, n_ge_sr_star 0, deflated 95 % LB −0.0145 %/мес, PBO 0.625, плацебо
0/2240; val-отчёт лучшей ячейки — шум, CI ∋ 0). **Дальше — ветка §4.1 плана:** дневные+1m-агрегаты
исчерпаны ⇒ forward-микроструктура (ADR-0022, стакан/лента, собирается) и/или платные исторические
данные (MOEX OrderLog/1m, пакет B 4 500 ₽/мес — решение владельца); W2 (T-03) не финансируется до
решения. Коммит фиксов+доков → push → тег `xsec-W1-done` (HEAD после коммита). test не читался/не
сжигался; цель/риск/сплит не менялись; frozen panel `a04866cd…` не тронута; живая торговля запрещена.
