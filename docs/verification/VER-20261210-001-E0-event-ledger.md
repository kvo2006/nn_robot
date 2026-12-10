# VER-20261210-001 — E0 событийный леджер (дивидендные отсечки, PLAN-20261210h EV-FIRST)

- **Артефакт:** код + воспроизведение канона (`src/nn_robot/data/events.py`,
  `scripts/events_ledger.py`, `configs/events.yaml`, `tests/test_events.py`; отчёт
  `reports/events-E0.json`/`.md`; леджер `data/processed/events/<run>/`)
- **Git SHA:** `bef7ef9` (тег `ev-E0-done`, ветка `wip/lp-net`; generation HEAD `83b8f93`)
- **Автор (не проверяет):** opencode (оркестратор — автор; проверка субагентами A1/A2 слепая)
- **Оркестратор:** opencode
- **Критерии приёмки:** TRIALS T-20261210-08 (пре-рег), PLAN-20261210h §3 (E0 спека), §5/§8/§9
  (E2-гейты: hit ≥0.70 ∧ EV ≥0.72R ∧ n≥100 ∧ ECE≤0.05 ∧ CI LB(EV)>0.30 ∧ Δ≥+0.10R ∧ placebo q99)
  — E0 должен воспроизвести committed канон `reports/verify-events-LPNET-20261210.json` (784)
  field-for-field; маска test ДО агрегации (audit-бит); детерминизм ×2; pytest exit 0.
- **Пакет контекста:** `src/nn_robot/data/events.py` (весь модуль), `scripts/events_ledger.py`,
  `configs/events.yaml`, `tests/test_events.py`, `reports/events-E0.json` (последний прогон
  `RUN-20261210-164101-83b8f93`), канон `reports/verify-events-LPNET-20261210.json`,
  oracle `scripts/diag/verify5c.py` + `.tmp/repro_verify5c.py`,
  входы (read-only) `data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet`,
  `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet`.
  Команды: `.\scripts\run.ps1 scripts\events_ledger.py --stage all`;
  `$env:PYTHONPATH='src'; .\.venv\Scripts\python.exe -m pytest tests/test_events.py -q`.

## Волна 1 — воспроизведение и корректность (reduced-scope 2/2, решение владельца 2026-12-06)

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля против канона | ⏳ | команды, SHA256, все числа |
| A2 | Слепое ревью кода против спеки (ex-date/PIT/маска/RNG-порядок/дедуп) | ⏳ | `file:line`, тесты |

> Reduced-scope 2/2 (A1+A2) для research-волн до первого кандидата (решение владельца,
> TRIALS «Решение владельца», VER-20261206-001/002). Волны 2/3 (A3–A6) — только при кандидате
> и перед merge в `main`.

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки, point-in-time, выживаемость, roll | — (reduced) | в полный 3×2 при кандидате |
| A4 | CV, калибровка, CI, множественные сравнения | — (reduced) | в полный 3×2 при кандидате |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Стресс: гэпы, ликвидность, издержки | — (reduced) | в полный 3×2 при кандидате |
| A6 | Приёмка, документация | — (reduced) | в полный 3×2 при кандидате |

## Итог

- Все PASS: **⏳ (A1+A2 после коммита+тега)**
- Блокирующие замечания: —
- Что исправлено и какие волны перезапущены: —
- Решение оркестратора: —
- Подпись/дата: opencode / 2026-12-10

> Вердикт без доказательств недействителен. Автор артефакта не может быть проверяющим.
> A1/A2 работают слепо, не видя вердиктов друг друга.
