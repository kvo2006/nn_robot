# VER-20261214-006 — S5: признание книги продукта по умолчанию (SIGNAL-FORGE) (тег `sf-S5-done`)

- **Артефакт:** движок `scripts/diag/sf_s5_20261214.py` (правило `dyield` + издержки futures-нога 2.1 бп
  + широта M1a+M1b; verbatim-функции S4/S1: `base_transform`/`build_base`/`apply_yield_band`/
  `z_by_month`/`spearman`/`book_from_score`/`delta_bootstrap`/`permute_within_month`/`sha256_file`/
  `git_sha`/`render_md`, БЕЗ импорта `sf_net`; + семейные книги/combined/стоп/corr/CI/placebo/gate-bits)
  + тесты `tests/test_sf_s5.py` (16) + вход (`data/processed/sf_ds1/RUN-20261214-164954-sfds1/
  sf_ds1.parquet`, 1636 = train 1143? нет — raw 1636 = train 1196/val 440; band `0.003<dyield<0.20`
  → 1560 = train 1143/val 417, 0 test-строк) + канон `reports/sf-s5-20261214.{json,md}` + метрики
  (книги/gate-биты/CI/placebo/audit) + документы с числами (TRIALS T-20261214-41, EXP-20261214-006,
  STATE update-37) — материальный.
- **Git SHA:** HEAD канона `7faf0d1` (незакоммиченные пре-рег/harness/тесты/отчёт до коммита волны —
  A1/A2 работают на этом HEAD, payload 1-в-1); финальный HEAD волны = коммит + тег `sf-S5-done`
  (docs+reports+scripts+tests в одном коммите, push `wip/lp-net --tags`).
- **Автор (не проверяет):** opencode (оркестратор — автор артефакта; субагенты — только проверка).
- **Критерии приёмки:** `docs/experiments/TRIALS.md` T-20261214-41 (пре-рег до прогона —
  метод/гейт зафиксирован) и `docs/research/PLAN-20261213j-signal-forge.md` (S5, §7 стр. 498–500).
  **Продукт по умолчанию** (SIGNAL-FORGE, после S4-KILL): правило `dyield` + издержки (futures-нога
  2.1 бп) + широта (M1a short ex-date + M1b long 5д) — НЕ NN. **Метод:** per-семейные книги топ-10/мес
  × RISK 0.004 × 100 по месячному `z(dyield)` внутри `family × месяц` (M1a-short/M1b-long; направление
  в `R`, не инвертируется); `combined` = сумма семей (union месяцев, NaN→0); cost-режимы `event`
  (per-event `cost_R`, гейт) и `flat_0.069` (report); scope `train` (гейт) + `trainval` (report-only).
  **Гейт (3 primary, PASS ⇔ 3/3):** `mean_ge_2_914` (combined mean %/мес ≥ 2.914), `p5_ge_minus_3`
  (raw месячный p5 ≥ −3.0, НЕ после стопа), `worst_ge_minus_3_with_stop` (месячный ряд со стопом
  floor −3.0, worst ≥ −3.0). **Supporting (не блокируют PASS):** `corr_families_le_0_3` (≤ 0.3),
  `both_families_positive`, `ci_lb_gt_0` (month-block bootstrap B=2000 seed 20261214, CI LB > 0),
  placebo (perm `dyield` внутри (family,month), B=200 seed 20261213, real ≥ q99). **Verdict:** PASS ⇔
  3/3 primary → S6 allocator/DD; иначе **REDUCE** (снижение риска/широты, не подгонка).
- **Масштаб проверки:** по решению владельца (2026-12-06, research-цикл) — reduced-scope **2/2 (A1+A2)**;
  полная 3×2 — только при кандидате/merge в `main` (ветка `wip/lp-net`, не `main`).

## Факты канона (2026-12-14 — канон+RERUN выполнены, детерминизм ×2 подтверждён)

- Канон `reports/sf-s5-20261214.{json,md}` + RERUN (та же команда `.\scripts\run.ps1 scripts\diag\sf_s5_20261214.py --scope train`
  на незакоммиченном HEAD `7faf0d1`) — **payload 1-в-1** (`37b04082b6de040d8d957847c499fdad13fbabada174b2a54cc62a2283b6e7e2`).
- **Scope `train` (гейт, event_cost, combined %/мес):** mean **4.064** ≥ 2.914 (bit True);
  p5 **−4.408** ≥ −3.0 (bit False); worst raw −13.529 (4 мес ниже floor −3.0) / со стопом **−3.0**
  (bit True); corr(семей) **0.326** ≤ 0.3 (bit False); both mean>0 (True); month-block CI
  **[2.253, 5.996]** LB>0 (True, B=2000 seed 20261214); placebo real 4.064 ≥ q99 3.8529 (True,
  B=200 seed 20261213). **n_primary_true 2/3 → verdict REDUCE.**
- **Книги (event_cost, %/мес):** train M1a 574/48 мес mean 1.28 p5 −2.872; M1b 569/48 mean 2.784
  p5 −5.607; combined 1143/48 mean 4.064 p5 −4.408 worst −13.529 (стоп −3.0). train flat_0.069
  (report): combined 3.764 / p5 −4.855.
- **Scope `trainval` (report-only, 1560):** combined mean **2.611** < 2.914, p5 −6.901, worst raw
  −14.663 (11 мес < floor) / стоп −3.0; corr 0.195 ≤ 0.3 (True); CI [0.977, 4.3] LB>0; placebo
  real 2.6105 ≥ q99 2.5297; M1a 784/64 mean 1.243 p5 −2.539; M1b 776/64 mean 1.368 p5 −7.604.
- **Аудит:** band `[0.003, 0.2]` → n_drop_le 63 / n_drop_ge 13 / n_kept **1560** = train 1143 / val 417;
  M1a train 574, M1b train 569; n_secid 138; n_month_train 48; **test-строк в файле 0 / в агрегатах 0**;
  pit_flagged_rows 0; lookahead_ok true; test читался только seg-маской (0).
- Полный pytest **1943 passed exit 0** (1927 S4 + 16 sf_s5 unit).

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| А1 | Независимое воспроизведение с нуля | **PASS** | байт-репро 1-в-1 (payload `37b04082…`, diff только `generated_utc`, MD byte-identical; канон в `.tmp/a1-canon-s5/` до прогона); независимый пересчёт `.tmp/a1_s5_recheck.py` — mean/p5/worst/corr/n_kept/trainval/flat макс.Δ=0.000; pytest 16 passed, exit 0; test-строк 0/0 |
| A2 | Ревью кода/логики против спецификации | **PASS** | слепое ревью 8/8 пунктов пре-рега vs код (популяция/фильтр s5:72-100, z внутри family×month s5:173-181, combined union→NaN→0 s5:184-189, event/flat s5:130-131, гейт p5 raw/worst со стопом s5:192-203,336-338 — n_primary 2/3→REDUCE, утечки test 0/0, детерминизм seeds+payload, канон vs код — независимый пересчёт до 0.001); pytest 16 + полный **1943 passed exit 0**; RULES §9 соблюдён (пре-рег TRIALS 2305-2342 до результата 2343). **0 BLOCKER / 0 MEDIUM / 3 LOW non-material** (LOW-1 frozen `month`-колонка в sf_ds1 ~1 мес лаг у M1b — перезаписывается s5:76, на числа не влияет, трекер данных; LOW-2 commit+push после верификации; LOW-3 «OOF mean» → scope `train` операционализирован пре-регом) |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки, PIT, roll, survivorship | — | reduced-scope (полная 3×2 только перед merge в `main`); вход — frozen sf_ds1 (S3 VER-004 PASS), направление семьи в `R` (не переопределяется), `test_events_in_aggregates=0`/`pit_flagged_rows=0`/`lookahead_ok=true` — проверены A2 с file:line и аудит-счётчиками канона |
| A4 | CV, калибровка, CI, множественные сравнения | — | там же; month-block bootstrap B=2000 seed 20261214 (CI LB>0 — supporting), placebo q99 B=200 seed 20261213; N_trials пре-закреплён (1 правило, без подбора) |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Стресс: гэпы, ликвидность, издержки | — | reduced-scope; `flat_0.069` (report) + стоп floor −3.0; издержки event_cost (futures-нога 2.1 бп, S2-PASS); REDUCE-семантика: снижение риска/широты, не подгонка |
| A6 | Приёмка, документация, готовность | — | там же; docs-as-code в коммите волны (TRIALS/EXP/journal/STATE/NEXT/VER) |

## Итог

- 6 PASS: reduced-scope **2/2 (A1+A2) — ЗАКРЫТ** (A1 байт-репро 1-в-1 + независимый пересчёт; A2 слепое
  ревью + полный pytest 1943).
- Интерпретация (независимо подтверждена): код после канона `7faf0d1` НЕ менялся (git clean по
  scripts/tests; дифф волны — только docs + новые untracked отчёты). А1 байт-репро 1-в-1 (payload
  `37b04082…`, max|Δ|=0.000), А2 слепое ревью 8/8 пунктов пре-рега, 0 BLOCKER / 0 MEDIUM / 3 LOW
  non-material (LOW-1 `month`-колонка frozen sf_ds1 → трекер данных; LOW-2, LOW-3 — процесс/отчёты).
- Блокирующие замечания: —
- Решение оркестратора: **S5 = REDUCE** (по пре-регу T-20261214-41: n_primary_true 2/3, p5 raw
  пропущен) — книга продукта по умолчанию в текущем составе: mean выше цели, но левый хвост глубже
  −3 %/мес; REDUCE → снижение риска/широты (не подгонка), следующий шаг S6 allocator/DD с учётом
  хвоста; test не читался/не сжигался; frozen-входы не тронуты; цель/риск/сплит/геометрия не менялись;
  живая торговля запрещена (G7/G8); медаль — коммит + тег `sf-S5-done` + push `wip/lp-net --tags`.
- Подпись/дата: opencode, 2026-12-14.
