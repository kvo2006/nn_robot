# VER-20261207-004 — W4-GATE-скрин «hazard-trend» `scripts/hazard_trend_screen.py` (T-20261206-13 аменда `7a77138`, reduced-scope 2/2) — ЗАКРЫТ (2/2 PASS)

- **Артефакт:** `scripts/hazard_trend_screen.py` (new) + `tests/test_hazard_trend_screen.py` (new,
  **19 тестов**); канонические прогоны `HTS-1`/`HTS-2`/`HTS-3` (**JSON байт-идентичен**: sha
  `3F0B8895AB2F199D2AF98BC82A5601744A297840AD31454F71761D9C0A0563F9`, run-id вне payload — фактически
  `HTS-1`/`HTS-2` в репо + байт-идентичный 3-й прогон A1); отчёты
  `reports/hazard-trend-screen-HTS-{1,2}.{json,md}`; EXP-20261207-004;
  TRIALS T-20261206-13 → **выполнен → FAIL** (гейт, аменда `7a77138`); леджедр-строка `W4-gate-screen`
  FAIL (L 1.0979, EV +0.0433R, f 0.9503) + `reports/lift-ladder-W4gate-render.{json,md}`; полный pytest
  **1430 passed exit 0** (1411 + 19).
- **Git SHA:** коммит волны — **`8cccf6e`** на `wip/decomposition`, тег **`decomp-T13-done`**;
  прогон `HTS-1` — живой HEAD на момент запуска `7a77138` (аменда), `git_sha` в payload смещён на
  `8cccf6e` после коммита — ожидаемое смещение HEAD, числовые поля не трогаются.
- **Критерии (pre-registered, TRIALS.md T-20261206-13 + аменда):** PASS ⇔ PRIMARY `T'@13% ≥ 0.87`
  (≥1.18× к base 0.7398) ∧ day-block LB ≥ 0.80 ∧ WFCV ≥ 4/5 (per-fold `T'@13% ≥ 0.84` pre-run) ∧
  within-day perm-null p ≤ 0.05; **PASS = только ceiling-обновление (~4.1 %/кв @29), НЕ путь к цели
  и НЕ финансирование polite-W4** (даже при 0.87: p=0.435 → EV +0.1175R → N_min 64 ≫ N_max 29);
  FAIL → **стоп: ceiling-decomposition + развилка владельцу (W4 НЕ запускается)**. INTEGRITY:
  ban+assert outcome-колонок `race_times` (t_up/t_down/Δt/цензуры) и F4 `hazard`; assert
  `day ≤ 2025-09-26`; test-строк 0 в парах (val-оценка). Frozen inputs
  (labels/F4/pool/touch_grid/RN) не трогаются.
- **Ключевые числа (канон `HTS-1`):** PRIMARY (3 low-фичи `ret_vol_corr_21`+`x_vol_percentile_252`+
  `htz=−|ret_21|/(atr_pct·√21)`): `T'@13%` **0.8122** (n 213, rate 22.7/мес), day-LB **0.7521**,
  diff_CI [−0.0601,+0.0529], within-day null p **0.1830**, WFCV **0/5** (per-fold
  0.7778/0.7222/0.7231/0.7284/0.7151) → **все 4 бита FAIL**. CONTROL saw (якорь) воспроизведён точно:
  `T'@13%` 0.8421 (n 190, LB 0.7853, null p 0.008); якоря 8769/2114, T 0.7406/0.7365, either 0.7398 —
  все OK. `htz` ухудшает ядро saw (0.8122 < 0.8421); ALT-1 `e_tp_over_exp_park` 0.7000 (анти);
  ALT-2 `time_to_first_1pct_move_ma21` — вырожденное покрытие 776/23 362 (76 в val) → 0 отобранных.
  Экономпотолок (отдельно, монетка U'=0.50): `p = 0.4061`, `L = 1.098`, `F = 0.950273`,
  `EV = +0.0433R`, `N_min = 7.5/EV = 173.3/мес ≫ N_max(8 слотов) 29.0`, `%/кв @29 = +1.51` (@20 +1.04),
  `path_to_goal = false`. **Вердикт: FAIL (гейт T-13) → стоп-ветка ceiling-decomposition +
  развилка владельцу; W4 не финансируется.**

## Волна 1 — A1 (Reproducer)

- **Scope:** (1) независимый пере-счёт С НУЛЯ своим скриптом `.tmp/t13_a1_repro.py` (без импорта
  `hazard_trend_screen.py` в расчёте метрик: пары, маска ячейки, фичи, ранги, порог, day-block
  bootstrap B=2000 seed 20261206, within-day null 999, WFCV переписаны самостоятельно);
  (2) сверка всех чисел: T'@13%/n/LB/null_p PRIMARY, CONTROL saw 0.8421/190/LB 0.7853, ALT-1 0.7000,
  ALT-2 вырождение, WFCV per-fold, экономпотолок; (3) детерминизм: пере-прогон ×2 байт-идентичен и
  payload-совпадает с `HTS-1`; (4) `test_hazard_trend_screen.py` — 19 passed, полный pytest — 1430;
  (5) PIT/test-защита: day_max == VAL_END (assert), outcome-колонок в score нет, banned-колонка
  `hazard` не читается.
- **Доказательства:** команда, выход, таблица своих vs заявленных чисел, sha, git HEAD.

## Волна 1 — A2 (Code-review)

- **Scope (слепое ревью):** (1) честность пре-reg: score-формула/знаки/frac/порог зафиксированы в
  TRIALS ДО измерения val; аменда `7a77138` — до прогона (`git_sha=7a77138` в HTS-1.json); пост-хок
  подгонки нет (PRIMARY жёстко 3 фичи, порог из train); (2) математика T' (доля either среди
  отобранных val, день-block bootstrap LB, within-day null 999) — протокол 1-в-1 с
  `kill_chop_channel.py`, CONTROL воспроизводит saw → сопоставимость с W0.5 обоснована;
  (3) PIT/утечки: test исключён в `pair_frame`, score-компоненты (G-блок ≤ D−1), `hazard` — label
  target (бан+тест), WFCV ре-фитит ранг/порог только на train-днях до блока; (4) htz-формула
  `−|ret_21|/(atr_pct·√21)` корректна (PIT, знак LOW согласован); (5) экономпотолок: EV=L·F−1,
  F=0.950273, N_min=7.5/EV, path_to_goal=false — без двойного счёта, MATERIAL-аменда выдержана даже
  при PASS (потолок ~4.1 %/кв ≠ путь к цели); (6) код/стиль/детерминизм (типизация, pathlib, ROOT из
  `__file__`, якоря fail-fast, run-id вне payload, sort_keys); (7) doc-гигиена (EXP-20261207-004,
  TRIALS T-13 закрыт, леджедр-строка FAIL, STATE/journal); (8) не-дублирование (T' vs W2-U', saw —
  контроль/якорь).
- **Доказательства:** `file:line`, пересчёты, перечень расхождений/замечаний (LOW).

## Итог

- **Волна 1 (A1+A2): PASS — 2/2 (закрыто 2026-12-07).** Reduced-scope 2/2 по решению владельца
  2026-12-06 для research/FAIL-волн до первого кандидата; полный 3×2 — только при кандидате и перед
  merge в `main`. Запускались слепо, вердикты не подсказывались.
- **A1 (Reproducer) — PASS:** независимый пере-счёт с нуля (pair total 23 362 / day_max 2025-09-26,
  n train/val adm 8769/2114, T 0.7406/0.7365, either 0.7398): PRIMARY **T'@13% 0.8122 / n 213 /
  LB 0.7521 / null_p 0.183** — 1-в-1; CONTROL saw **0.8421 / 190 / 0.7853** — 1-в-1; ALT-1 0.7000/n230
  — 1-в-1; ALT-2 776/23 362, 76 val → 0 — 1-в-1; WFCV per-fold
  0.7778/0.7222/0.7231/0.7284/0.7151 (0/5) — 1-в-1; экономпотолок
  L 1.0979 / EV +0.0433 / F 0.950273 / N_min 173.3 / +1.51 % / false — 1-в-1; леджедр-строка
  совпадает; детерминизм: HTS-1 ≡ HTS-2 (`3F0B8895…`), мой 3-й прогон байт-идентичен (различие
  только `git_sha` 7a77138→8cccf6e — ожидаемое смещение HEAD); `test_hazard_trend_screen.py` 19
  passed, полный pytest 1430; PIT/test-защита подтверждена (day_max == VAL_END, outcome-колонок нет,
  banned-колонка `hazard` не читается).
- **A2 (Code-review) — PASS:** пре-reg честен (аменда до прогона, пост-хок нет); математика T'/
  bootstrap/null/WFCV — протокол 1-в-1 с W0.5; PIT/утечки 0; htz корректен; экономпотолок без
  двойного счёта (даже PASS — не путь к цели); детерминизм/формат/тесты OK; doc-гигиена OK;
  материальных дефектов не найдено.
  - **LOW-1 (гигиена, принят):** заявлено «×3 (HTS-1/2/3)» коммитнутых JSON, фактически в репо
    `HTS-1`/`HTS-2`; детерминизм всё равно независимо подтверждён байт-идентичным 3-м прогоном A1.
  - **LOW-2 (гигиена, принят):** мёртвая переменная `val_rows` (`hazard_trend_screen.py:339`);
    for-год формат в леджедре «2024:64/2» = n/total_years — небрежный, безвредный.
- Блокирующих замечаний: **0**. Волна принята по честности FAIL (скрин честно измеряет потолок и
  останавливает W4 по числу, а не по предположению; ADR-0024 no-idle).
- Код/данные/метрики после вердиктов не менялись (при правках — только доки EXP/TRIALS/STATE);
  test не читался/не сжигался (0 test-строк); frozen (labels/F4/pool/touch_grid/RN) не тронуты.
- Подпись/дата: оркестратор opencode, 2026-12-07 (закрыт 2/2 PASS; commit W4-GATE + tag
  `decomp-T13-done` на `wip/decomposition`).
