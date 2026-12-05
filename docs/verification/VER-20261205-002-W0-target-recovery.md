# VER-20261205-002 — W0: goal-distance + edge-bank A/B + DD-envelope + ADR-0025

- **Артефакт:** scripts `goal_distance.py`, `build_edgebank_preds.py`, `dd_envelope.py`; фикс судьи
  `eval_harness.py::_union_day_rank`; отчёты goal-distance / edgebank A/B + cost-stress / dd-envelope;
  ADR-0025; итог `reports/edgebank-W0-20261205.md`; 27 новых тестов (goal_distance 13 + edgebank 4 +
  dd_envelope 10), полный pytest **1052 passed exit 0**.
- **Git SHA:** commits `0d51557` (doc/plan), `f1f48ea` (W0.1), `10c1aa2` (W0.2–W0.6, фикс судьи,
  ADR-0025, STATE/journal) на **`wip/target-recovery`** (origin синхронизирован, HEAD `10c1aa2`, worktree чист).
- **Автор (не проверяет):** opencode-оркестратор (реализация W0).
- **Оркестратор:** пользователь (kvo2006), исполнитель — verification-волны.
- **Критерии приёмки:** [PROMPT-20261205-W0](../research/PROMPT-20261205-W0-goal-distance.md) §61–79
  (tier-1 PASS по каждой вариации: `ev_ci_95` не покрывает 0 ∧ `rate ≥ 5/мес` ∧ EV(stress×1.5)>0),
  §61–70 (S2: 5-й процентиль месяца ≥ −3 % при `p=p*`, `N=30`); [PLAN-20261205 §2-W0](../research/PLAN-20261205-target-recovery.md);
  [ADR-0025](../decisions/ADR-0025-two-tier-acceptance.md); TRIALS T-20261205-10/11/15.
- **Пакет контекста:**
  - Входы: `data/processed/labels_v2/RUN-20261203-W02lab-1/long` (12 940 строк) + `RUN-20261203-W03lab-short/short` (dd-envelope), `data/processed/features_v4/grid/mgrid.parquet` (M_*), `data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet`, `reports/touch-grid-RUN-20261205-touchgrid1-econ.json` (контроль-клетка), `configs/contract_families.yaml`, `configs/labels_v2.yaml`.
  - Артефакты: `reports/goal-distance-WR20261205{a,b}.{json,md}` (ша `0f6385dd…`), `reports/eval-edgebank-20261205-eb2-{A,B}-val.{json,md}` (+`-selected.parquet`, gitignored, на диске), `reports/edgebank-stress-edgebank-20261205-eb2.json`, `reports/pbo-W4-RUN-W4.{json,md}`, `reports/dd-envelope-RUN-20261205-ddenv1.{json,md}` (ша `fb4539c5…`), `reports/edgebank-W0-20261205.md`.
  - Заявленные числа (перепроверить): A prec 0.3548 / EV −0.126 [CI −0.398,+0.159] / stress ×1.5 −0.159; B prec 0.2903 / EV −0.294 [CI −0.554,+0.014] / stress ×1.5 −0.326; PBO prec_z A +0.381 (p 0.352) / B −1.90 (p 0.972), deflated AUPR e_max 0.1774; S2 p5 месяц −1.4753 % @ p*=0.4866, N=30, нет (gross −1.33); fill N10 6.53/20 7.99/30 8.05; база пула 0.367842; санity mean мес (base,N10) −0.197 vs map −0.238.
  - **Материальный фикс судьи `_union_day_rank`** (eval_harness.py, numpy-2 `datetime64[ns].tolist()` → int ns; per-row `t1_ts` holding) — обязательная проверка обратной совместимости: вариант без `t1_ts` (fallback плоское H) байт-воспроизводит прежнее поведение (покрыто тестами).
  - **Медиум A6-вводный:** 17 пустых gap-месяцев в train+val frozen-лейбла → плоские 0 % в DD-оболочке (n_nonempty 64/81) — пред-существующие дыры, не баг, но проверить.
  - Команды воспроизведения — в docstring каждого скрипта и в журнале 2026-12-05.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля | PENDING | команды, exit code, SHA256, сравнение с заявленными числами |
| A2 | Ревью кода/логики против спецификации | PENDING | `file:line`, test_goal_distance/test_build_edgebank_preds/test_dd_envelope, логика судьи/stress |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки, point-in-time, выживаемость, roll | PENDING | PIT спреда/DD-оболочки, t1_ts holding, q2_search на search-половине train, gap-месяцы |
| A4 | CV, калибровка, CI, множественные сравнения | PENDING | day-block CI 2000, PBO/deflated, сравнение с random/always_long, «0 из 278» кварталов |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Стресс: гэпы, ликвидность, издержки | PENDING | cost-stress ×1.5/×2, капем 10/мес, ёмкость fill ~8, корреляция A/B |
| A6 | Приёмка, runbook, документация | PENDING | чек-лист, STATE §4/6/8, журнал, TEST не читался |

## Итог

- Все 6 PASS: **да/нет**
- Блокирующие замечания:
- Что исправлено и какие волны перезапущены:
- Решение оркестратора:
- Подпись/дата: 2026-12-05

> Вердикт без доказательств недействителен. Автор артефакта не может быть проверяющим.
