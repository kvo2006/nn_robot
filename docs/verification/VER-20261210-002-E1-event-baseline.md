# VER-20261210-002 — E1 событийный baseline: издержки, шорт-доступность, DD (PLAN-20261210h EV-FIRST)

- **Артефакт:** `src/nn_robot/data/event_baseline.py`, `scripts/event_baseline.py`,
  `configs/event_baseline.yaml`, `tests/test_event_baseline.py` (13 тестов); отчёт
  `reports/event-baseline-E1-RUN-20261210-192322-4d4c39a.{json,md}` (payload `618e9577be7efd53…`);
  снимок шорт-доступности `data/processed/events_baseline/shares_tqbr_smal.snapshot.parquet` (gitignored, sha `aa06a3f5…`)
- **Git SHA:** `84ea39e` (тег `ev-E1-done`, ветка `wip/lp-net`)
- **Автор (не проверяет):** opencode (оркестратор — автор; проверка субагентами A1/A2 слепая)
- **Оркестратор:** opencode
- **Критерии приёмки:** TRIALS T-20261210-09 (pre-reg): baseline R 0.362 / hit 0.607 ±0.02;
  издержки в R (2×0.05 % + 2×Roll-PIT, НДФЛ отдельной строкой); шорт-доступность ~73 имён (событийное
  покрытие); месячная DD p5 против −3 % (по сегментам + Q5 + торгуемое + dedup). PLAN-20261210h §4 (E1 спека).
- **Пакет контекста:**
  - `src/nn_robot/data/event_baseline.py` (весь модуль), `scripts/event_baseline.py`,
    `configs/event_baseline.yaml`, `tests/test_event_baseline.py`;
  - отчёт `reports/event-baseline-E1.json` (прогон `RUN-20261210-192322-4d4c39a`) + `.md`;
  - канон E0 `reports/verify-events-LPNET-20261210.json`, леджер E0 `src/nn_robot/data/events.py`,
    `configs/events.yaml` (вход `events.compute_events`);
  - верифицированные оценки спреда: `src/nn_robot/data/passive_fill.py`
    (`day_roll_half_spread`, `pit_h_per_bar`) — E1 переиспользует их verbatim;
  - входы (read-only): `data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet`,
    `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet`,
    `data/raw/moex_shares/RUN-20261207-224128-ca68936/candles/`;
    эксклюзия: **не коммитить** `data/processed/events_baseline/*`, `reports/xsec-book-F2-F2-*`.
  - Команды:
    ```powershell
    .\scripts\run.ps1 scripts\event_baseline.py --report .tmp\e1-a1-repro.json   # RERUN (снимок уже есть; без сети)
    $env:PYTHONPATH="src"; .\.venv\Scripts\python.exe -m pytest tests/test_event_baseline.py -q
    ```
    RERUN детерминистичен: отличаются только `run_id/git_sha/generated_utc/payload_sha256/report_path/`
    и сегменты отчёта, считающиеся от них; все прочие поля 1-в-1 с каноном.

## Волна 1 — воспроизведение и корректность (reduced-scope 2/2, решение владельца 2026-12-06)

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля против канона | **PASS** | RERUN `RUN-20261210-194503-84ea39e` (`.tmp\e1-a1-repro.json`), exit 0; рекурсивный diff → 4 различающихся пути, **все metadata** (`run_id/git_sha/generated_utc/payload_sha256`), **0 non-metadata**; независимый numpy пересчёт из tv-фрейма `events.compute_events` == E0-канон (0.362/0.607/0.322/0.624/0.469/0.562, seg 574/210; Q5 0.776/0.731, spearman 0.1403, placebo p 0.002); h-покрытие 138/138 событийных secid имеют 1m-файл (gaps []); raw test 293 = audit-биту; snapshot sha `aa06a3f5…` == канон, shortable 97/nonqual 97; pytest **13 passed**; секретов 0; сеть не использовалась (снимок с диска); коммитов нет |
| A2 | Слепое ревью кода против спеки (cost-идентичность/PIT/net_hit/шорт/DD) | **PASS** | 10/10 пунктов спеки PASS, 0 BLOCKER/0 MEDIUM-материальных; cost-идентичность `event_baseline.py:176-179` (net 0.151 = 0.364 − 0.2133 ✓, `net_hit⟺ret+cost_frac<0` алгебра, НДФЛ в R не свёрнут); PIT `bar_days_msk:72-73` дни-с-эпохи (не toordinal), окно строго < d_ex `passive_fill.py:268-275`; object-bool `_rate:393-402` + `.astype(float)` `:495-499` (два независимых пути совпали 0.533); baseline fail-closed `:206-224` NaN→False; маска test ДО агрегации `events.py:239-244`, audit 293/0 `:382-396`; шорт-инжекция + снимок один раз `:355-376`, nonqual `:271-273`, read-only клиент; DD 0.4%×Σnet_R `:186-189`, срезы 7 `:534-561`, dedup одна позиция `:557`; детерминизм RNG-0, groupby sort=False `:151`; pytest **13 passed**; секретов 0. 2 LOW/INFO задокументированы |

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
  Подтверждено: baseline 0.362/0.607 re-computed 1-в-1 в ±0.02 (0 non-metadata diffs в RERUN);
  издержки честны (net 0.151 = 0.364 − 0.2133, net_hit⟺ret+cost_frac<0, НДФЛ отдельно, объект-bool баг
  исправлен двумя путями); PIT-окно строго < d_ex (дни-с-эпохи, не toordinal); маска test ДО агрегации
  (293 прочитано, 0 в агрегатах); шорт-доступность снапшот один раз + инжекция без сети; DD 0.4%×Σnet_R
  по 7 срезам; детерминизм RNG-0; pytest 13 passed.
- Блокирующие замечания: **нет** (0 BLOCKER / 0 MEDIUM-материальных).
- LOW/INFO (приняты задокументированно, артефакт `84ea39e` не пересобирается — вердикты не
  изменяют код/числа):
  - **LOW-1** (A2): нет юнит-теста ветки object-bool с NaN (в E2E costed-строки non-NaN → dtype bool,
    объектная ветка `_rate` не исполняется; поведение проверено ревью и кросс-проверкой 0.533==0.533).
  - **LOW-2** (A2): при инжекции shares и существующем снимке sha берётся из файла (`:378-379`) —
    только тестовый путь; production корректен.
  - **INFO** (A2): dedup `drop_duplicates(keep=first)` дропает вторую co-clearing строку (идентичный
    net_R, та же d_ex) — согласуется с «одна позиция», отчёт совпал; пустые месяцы не заполняются 0
    (единая конвенция).
  - (A1): 4 diff-пути RERUN = metadata-группа (`run_id/git_sha/generated_utc/payload_sha256`), как заявлено
    в контракте детерминизма; `report_path` в JSON отсутствует (CLI добавляет только в .md).
- Решение оркестратора: **E1 ЗАКРЫТ PASS**; фиксация в STATE обновление-16, тег `ev-E1-done`
  (`84ea39e`), push `wip/lp-net`. Полный 3×2 (A3–A6) — отложен до кандидата/merge в `main`
  (решение владельца; у этого артефакта: test-маска/audit-бит — предмет A3, CI/placebo Q5 — A4 при кандидате).
- Подпись/дата: opencode / 2026-12-10

> Вердикт без доказательств недействителен. Автор артефакта не может быть проверяющим.
> A1/A2 работают слепо, не видя вердиктов друг друга.
