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
| A1 | Независимое воспроизведение с нуля против канона | **PASS** | 2 прогона `run.ps1 scripts\events_ledger.py --stage all --report .tmp\e0-a1-repro.json` (run `RUN-20261210-170602-9ff5d87` / `-170703-`), exit 0, reconcile **issues=0**, **87/87 полей** 1-в-1 с каноном; `events.parquet` sha `1e77e246c7637129860a429738d7765b0f9731fa9f21edb8da17a6c8d486d05c` байт-идентичен ×2 (107 180 B); audit 293/285/0, filter 864→784 (66+14), dupe 23/17; 3 hand-checked строки (VSMO val/train, CNRU test) 1-в-1 до 1e-15 |
| A2 | Слепое ревью кода против спеки (ex-date/PIT/маска/RNG-порядок/дедуп) | **PASS** | 10/10 пунктов спеки PASS (events.py:135-150 ex_date + guards; :123-129 sigma shift(1) PIT; :239-243 маска train/val ДО qcut; :259-292 default_rng seed + bootstrap q0..q4→placebo, без sort; :399-436 reconcile fail-closed + int(q); :360-376 стубы BLOCKED-for-data); pytest test_events **31 passed** 145с; LOW-1..3 приняты |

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

- Все PASS: **2/2 PASS (A1 + A2)** — reduced-scope 2/2 (решение владельца 2026-12-06 для research-волн).
  Подтверждено: канон 784 воспроизведён field-for-field (issues 0), детерминизм `1e77e246…` ×2,
  тест-маска до агрегации (293 прочитаны, 0 в агрегатах), дубликаты честно (16 co-clearing + 1 дубль
  лейка), reconcile fail-closed, ex-date/PIT/RNG-порядок без сортировки корректны.
- Блокирующие замечания: **нет** (0 BLOCKER / 0 MEDIUM).
- LOW (приняты задокументированно, код не менялся — артефакт `bef7ef9` остаётся байт-верифицированным):
  - **LOW-1** (A2): `n_dupe_groups_raw=23` включает 4 test-only пары (DATA×2, EUTR, ZAYM); trainval-скоуп
    `n_dupe_groups_trainval=17` корректен и прозрачно отделён — raw диагностика избыточна, но не вводит в
    заблуждение (является «прочитать и не использовать» в духе audit-бита).
  - **LOW-2** (A2): `test_events_in_report_aggregates=0` — структурно гарантировано маской ДО агрегации
    (не пересчитывается); зафиксировано константой с поясняющей note в `audit_bits`.
  - **LOW-3** (A2): опечатка в комментарии events.py:349 («воспроизвёд») — косметика, логика не затронута.
- Что исправлено и какие волны перезапущены: — (не требуется; оба PASS, правок нет).
- Решение оркестратора: **E0 ЗАКРЫТ PASS**; фиксация в STATE обновление-15, тег `ev-E0-done` (`bef7ef9`),
  push `wip/lp-net`. Полный 3×2 (A3–A6) — отложен до кандидата/merge в `main` (решение владельца;
  у данных этого направления: test-маска/audit-бит — предмет A3, сплит/CI/placebo — A4 при кандидате).
- Подпись/дата: opencode / 2026-12-10

> Вердикт без доказательств недействителен. Автор артефакта не может быть проверяющим.
> A1/A2 работают слепо, не видя вердиктов друг друга.
