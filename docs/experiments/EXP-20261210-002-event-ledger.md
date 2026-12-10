# EXP-20261210-002 — E0 событийный леджер (PLAN-20261210h, EV-FIRST)

- **Статус:** passed
- **Автор/оркестратор:** opencode
- **Дата:** 2026-12-10
- **Git SHA:** тег `ev-E0-done`, ветка `wip/lp-net` (generation HEAD `83b8f93`; входит в коммит E0)
- **Конфиг:** `configs/events.yaml`
- **Данные (манифест):** `data/processed/events/RUN-20261210-165452-83b8f93/manifest.json`
  (events.parquet sha256 `1e77e246…`, manifest sha256 `98aab07e…`)
- **Входы (frozen, только чтение):** `data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet`
  (T-Invest PIT-лейк, 1220 строк), `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet`
  (frozen панель), `reports/verify-events-LPNET-20261210.json` (канон для reconcile)
- **GPU:** — (E0 — CPU-интеграция, <5 мин; RULES §6.2)
- **Связанные ADR:** ADR-0030; PLAN-20261210h §3 (E0 спека), §5/§8/§9 (гейты)

## 1. Гипотеза (до просмотра test)

E0 — не модель, а **детерминированный событийный леджер** дивидендных отсечек MOEX
(несущий контур EV-FIRST). Критерии приёмки (TRIALS T-20261210-08):

1. `ex_date() = следующий торговый день после last_buy_date` (каноническая семантика
   verify5c; `searchsorted(side="left")+1`, guards `i==0` и `i+1>=len`).
2. **Воспроизведение committed канона 1-в-1**: `reports/verify-events-LPNET-20261210.json`
   (784 события train/val; R 0.362 / hit 0.607; Q5 0.776 [0.526..1.026] / hit 0.731
   / val 0.844 / 0.618; Spearman 0.1403; placebo p 0.002 / q95 0.623) — reconcile
   field-for-field, fail-closed (нет/битый канон → FAIL).
3. Маска `seg ∈ {train, val}` ДО любой агрегации: test-события читаются, но **0 в
   агрегатах** (audit-бит `n_test_events_read_but_never_used=293`).
4. Аудит дубликатов `(secid, d_ex)`: честная классификация (16 групп — ДВЕ разные
   дивиденды на одну отсечку (co-clearing, E1 суммирует), 1 — истинный дубль лейка
   AQUA 2024-07-08); канон воспроизводится БЕЗ дедупликации (все 784 строки).
5. Фильтр артефактов `0.3 % < yield < 20 %` (864 → 784: 66 ≤min + 14 ≥max).
6. Det.: фиксированный seed/RNG-порядок; `events.parquet` байт-идентичен ×2;
   `pytest test_events.py` exit 0 (31 passed); полный pytest exit 0.
7. Календарь ребалансов/экспираций — заглушка `BLOCKED-for-data` (M3/M4 → E4).

Никакой тест-фитинг: test-данные не используются для выбора параметров/порогов.

## 2. Метод

Модуль `src/nn_robot/data/events.py` + CLI `scripts/events_ledger.py` (+ `configs/events.yaml`,
+ `tests/test_events.py`), паттерн — 1-в-1 из канонического диагностика
`scripts/diag/verify5c.py`:

- `ex_date()`: per-secid отсортированный календарь торговых дней панели;
  `d_lb = первый день ≥ last_buy_date`, `d_ex = следующий день`.
- событие: `pre = close(d_lb)`, `o/c = open/close(d_ex)`, `dyield = net/pre`,
  `gap = o/pre − 1`, `ret = c/o − 1`; `sigma = pivot(close).pct_change().clip(±0.25)
  .rolling(20, min15).std().shift(1)` на `d_lb`; принимаются `pre>0 ∧ o>0 ∧ sigma` конечна >0.
- `R = −ret/sigma` (шорт `open(d_ex)→close(d_ex)`).
- маска train/val ДО агрегаций; `qcut(5, duplicates="drop")` только на tv.
- RNG `default_rng(20261210)`: bootstrap CI q0..q4 (2000 каждая), затем 500
  перестановок `dyield` → max-квинтильный R (placebo).
- **Ключевая деталь воспроизводимости:** строки событий НЕ сортируются — канон
  сохраняет row-order лейка; bootstrap `rng.choice` зависит от порядка строк внутри
  квинтиля (сортировка ломает CI/placebo — проверено).

## 3. Результаты (train/val, test исключён из агрегатов)

| Метрика | Значение | 95 % CI | Комментарий |
|---|---:|---:|---|
| n_raw_events | 1157 | — | seg {train 628, val 236, test 293} |
| n_trainval (после маски+фильтра) | **784** | — | 664→... фильтр 864→784 (66/14) |
| mean gap d_ex | **−1.14 %** | — | канон 1-в-1 |
| R (все, шорт open→close) | **0.362** | — | train 0.322 / val 0.469 |
| Hit (все) | **0.607** | — | train 0.624 / val 0.562 |
| Q1 (yield 1.25 %) R | 0.275 | [0.081, 0.463] | hit 0.592 |
| Q3 (4.24 %) R | 0.227 | [−0.016, 0.465] | hit 0.59 |
| **Q5 (yield 10.72 %) R** | **0.776** | **[0.526, 1.026]** | **hit 0.731** (train 0.762 / **val 0.618**) |
| Spearman(dyield, R) | 0.1403 | — | |
| Placebo (500 перм) real | 0.776 | q95 0.623 | mean 0.499, **p_real_ge 0.002** |
| Reconcile vs канон | **PASS** | — | issues 0 |
| test-события в агрегатах | **0** | — | audit 293 прочитаны, 0 использованы |

Аудит дубликатов: raw групп 23 / trainval 17; co-clearing 16; истинный дубль лейка 1 (AQUA).
Record-date audit (справочно): mean gap на record-date (то же pre) −1.19 % ≈ гэп d_ex
(−1.14 %), **НЕ** воспроизводит отозванное «+0.25 % на record_date» — задокументировано.

## 4. Test

Test не читается/не агрегируется в E0: audit-бит `n_test_events_read_but_never_used=293`
(285 после фильтра), `test_events_in_report_aggregates=0`. Один `test` — только на L4
(T-20261210-15), при выполненных гейтах E/L. Границы сплита — frozen-панель (train ≤
2023-09-12, val ..., test последний отрезок); E0 их не меняла.

## 5. Проверка

- Reduced-scope 2/2 (решение владельца 2026-12-06 для research-волн):
  - A1 — независимый байт-репро + числа (после коммита E0);
  - A2 — слепое ревью кода (PIT/ex-date/маска/RNG-порядок/дедуп-честность).
- Тикет: `docs/verification/VER-20261210-001-E0-event-ledger.md`.

## 6. Решение

**Принято (PASS).** E0 леджер воспроизводит committed канон field-for-field; гейт E0
закрыт. Числа для E1/E2: база **R 0.362 / hit 0.607**, целевой квинтиль **Q5 R 0.776 /
hit 0.731**, разрыв на val-сегменте Q5 **hit_val 0.618 < 0.70** — предмет модели E2.
test не тронут; frozen входы (лейк/панель/канон) не изменены; живая торговля запрещена
(G7/G8). Следующее — E1 (baseline/издержки/DD, T-20261210-09).

## 7. Воспроизведение

```powershell
.\scripts\run.ps1 scripts\events_ledger.py --stage all
$env:PYTHONPATH='src'; .\.venv\Scripts\python.exe -m pytest tests/test_events.py -q
```

Артефакты: `reports/events-E0.{json,md}` (последний прогон `RUN-20261210-165452-83b8f93` через run.ps1),
`data/processed/events/RUN-20261210-165452-83b8f93/{events.parquet,manifest.json}`.
