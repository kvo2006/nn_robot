# EXP-20261202-004 — Пакет T1: daily ре-ингест полных колонок (PLAN-20261202 §8 A5)

- **Статус:** passed (приёмка T1 3/3; data-пакет, не гипотеза)
- **Автор/оркестратор:** opencode исполнил субагент (ses_dc991ba61ffeD8dIFh86z89RHk), приёмка/интеграция — оркестратором
- **Дата:** 2026-12-02
- **Git SHA (сборки):** write-time в манифестах (209a008…4e22d91 — mid-run коммиты T2/T3); интеграционный коммит — отдельно
- **Конфиг:** `configs/ingest_v3.yaml` (`lake: moex_iss_v3`, years 2019–2026, `daily_families: []` = 16/16 семейств, reuse_daily=false; config_hash `cc4f0798…`)
- **Данные (входы):** розовый лейк не трогался — новый root `data/raw/moex_iss_v3/RUN-20261202-114407-209a008/`
- **GPU:** не требуется (I/O)
- **Связанные ADR:** ADR-0014 (план V2), ADR-0008 (ISS — история), ADR-0009 (composite)
- **Связанные документы:** [PLAN-20261202 §8 T1](../research/PLAN-20261202-max-extraction.md#L253) (A5: ре-ингест daily без потерь с полными колонками)

## 1. Проблема и цель (до запуска)

NOTE-20261202 (P1): daily-лейк должен покрывать **всю кривую** семейства с полными
колонками (`SETTLEPRICE`, `WAPRICE`, `NUMTRADES`, `OPENPOSITIONVALUE`), т.к.
в текущем v2-лейке front-контракты непусты только **249/523** (потери при
ре-ингесте), а carry-блок (T2) и будущие pressure/liquidity-признаки (B1/B5)
требуют дневных данных всех контрактов. Цель T1 — пере-ингест daily в **новый**
root `moex_iss_v3` без изменений frozen v1/v2 лейков:

- full daily 16/16 семейств (полная кривая, не только front-пары);
- расширенные колонки с presence ≥99% и NaN ≤1% **на торговых строках**
  (WAPRICE на нулевом объёме — рыночная правда данных);
- 0 failed per-secid; детерминизм байт-в-байт при повторе; frozen v1/v2/F2 0 изменений.

**Критерии приёмки (из плана, зафиксированы до запуска):**
523/523 front-контрактов непустые в v3 (чинит «ре-ингест без потерь»);
presence расширенных колонок 100%, NaN на торговых днях 0.0%;
QA PASS; повтор байт-идентичен; старые RUN не изменены.

## 2. Метод

- `src/nn_robot/data/moex_iss.py`: `DAILY_HISTORY_COLUMNS` (11 колонок: 7-ядро +
  SETTLEPRICE/WAPRICE/NUMTRADES/OPENPOSITIONVALUE); `get_daily_history` запрашивает
  и нормализует расширенные поля; отсутствующая колонка → NaN (никогда exception).
- `src/nn_robot/data/ingest_v2.py`: поле `lake` (default `moex_iss_v2` — путь/схема
  прежних прогонов неизменны; T1 использует `moex_iss_v3`), `_to_daily_columns()`
  (паддинг в 11 колонок), `_fetch_daily_secid` пишет расширенные колонки,
  per-secid `*.manifest.json` + индекс `daily/manifest.json` (sha256/rows),
  `daily_columns_qa()` (чистая, read-only), `lake` в run.json; `IngestV2Run._v2_root`
  → `raw/<lake>/<run_id>` (v2 по умолчанию байт-совместим).
- `scripts/ingest_front.py`: новые аргументы `--lake`, `--daily-families` (пустая
  строка = вес 16 семейств); defaults не менялись.
- `configs/ingest_v3.yaml`: v3-лейк, full daily, coverage QA сохранён.
- `scripts/qa_daily_columns.py`: QA расширенных колонок → `reports/ingest_v2/<run>/`
  + `logs/ingest_v2/`; exit 0 = PASS; опциональный `--front` 523-чек.
- Прогон: `.\scripts\run.ps1 scripts\ingest_front.py --config configs/ingest_v3.yaml --stage 'resolve,daily' --run-id RUN-20261202-114407-209a008`

## 3. Результаты (QA)

| Метрика | Значение |
|---|---:|
| resolve / daily handled | 1404 / **1404, 0 failed** |
| daily parquet | 1404 (526 непустых — полная кривая), 525 840 строк |
| front-контракты непустые | **523/523** (v2 был 249/523) |
| presence расширенных колонок | **100 %** (4/4) |
| NaN **на торговых строках** | **0.0 %** (4/4) |
| WAPRICE NaN overall | 14.65 % = 19 254 строки, **все** на днях без сделок (19254=19254, 0 необъяснённых) — рыночный факт |
| QA gate | `pass: True` |
| детерминизм | живой повтор `RUN-20261202-125101-4e22d91` — **96/96 byte-identical** |
| frozen v1/v2 | baseline 26 685 файлов → **0 changed / 0 missing / 0 added** |
| pytest (полный) | **607 passed exit 0** (подтверждено оркестратором) |

## 4. Test

Не применимо: T1 — data-пакет (новый лейк), кандидат/обучение не производятся;
таймлайны/сплит не меняются (ингест в новый root, frozen сплит/метки не тронуты).

## 5. Проверка

- [x] Волна 1/2/3 (A1–A6) — в составе финального цикла P9 (план §7). Уже покрыто:
  - полный pytest **607 passed exit 0**;
  - QA PASS с зафиксированной семантикой гейта;
  - независимый повтор байт-идентичен (96/96);
  - **frozen-целостность**: baseline-снимок 26 685 файлов v1/v2 → 0 изменений;
    F2/v1b и labels V2 — mtime до окна T1 (не тронуты); default `lake=moex_iss_v2`
    сохраняет путь/схему прошлых прогонов;
  - code-review оркестратора: схема константна, NaN-padding без exception,
    QA по торговым строкам, RAMO run.6-добавки не ломают существующие пути.
- **Кавеат для владельца (семантика гейта):** «NaN ≤1 %» интерпретирован как доля
  **на торговых строках** (необъяснённый NaN): WAPRICE на нулевом объёме — правда
  данных ISS, не дефект пайплайна. Прошу зафиксировать в реестре ADR/проверок.

## 6. Решение

Пакет T1 **принят** (приёмка 3/3). Лейк `moex_iss_v3` (полная кривая + расширенные
колонки) — источник для B1/B5-признаков и feature store **F3**; v2-лейк сохранён как
frozen baseline (F2/v1, v1b не пересобираются).

## 7. Воспроизведение

```powershell
.\scripts\run.ps1 scripts\ingest_front.py --config configs/ingest_v3.yaml --stage 'resolve,daily' --run-id RUN-<id>
.\scripts\run.ps1 scripts\qa_daily_columns.py --daily data/raw/moex_iss_v3/<RUN>/daily --front data/reference/front_v2/RUN-20261130-214437-b199927/front_calendar.parquet
.\scripts\run.ps1 -m pytest -q
```

Артефакты: `data/raw/moex_iss_v3/RUN-20261202-114407-209a008/{daily,securities,specs}/`;
QA `reports/ingest_v2/RUN-20261202-114407-209a008/daily_columns_qa.{json,md}`;
логи `logs/ingest_v2/RUN-...daily_columns_qa.jsonl`.
