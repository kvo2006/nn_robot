# VER-20261128-003 — ingest + universe + data quality (cycle 2)

- **Артефакт:** цикл 2 (шаг B): `scripts/ingest.py` (passes 0–4), `scripts/universe_snapshot.py`, `scripts/data_quality.py`, модули `src/nn_robot/data/{ingest,universe,quality}.py`, `configs/ingest.yaml`, `reports/` (первый live-run стартового пула)
- **Git SHA:** <будет после интеграции>
- **Автор (не проверяет):** T-2a (ingest), T-2b (universe+quality) — субагенты-имплементаторы
- **Оркестратор:** opencode
- **Критерии приёмки:** [data-ingest-cycle2.md](../architecture/data-ingest-cycle2.md) §10 (G1), план §4.2–§4.6, §8.6 (G1)
- **Пакет контекста:** spec §1–§11; дата-лейк §4–§5; тесты tests/test_ingest.py, test_quality.py, test_universe.py
- **Статус:** PENDING (после интеграции — VERIFICATION IN PROGRESS)

## Заметки оркестратора (2026-11-28, до запуска)

- **Блокер резолва найден live-пробой:** `get_security_specs`/`securities/<SECID>.json` отдаёт данные
  только для ТЕКУЩИХ контрактов; истёкшие (SiM6, SiZ5, SiZ1, SiZ9) и несуществующие (ZZZ9) → PermanentError.
  История (daily + 1m candles) для истёкших доступна (SiZ9/2019: daily 246, candles 10460; SiZ5/2025: daily 246).
  → `resolve_contracts` переведён на подтверждение через daily-данные (rows>0 ⇒ существует), активное окно —
  наблюдаемое, метаданные исторических — семейные дефолты (`metadata_source: family_reference_live_<SECID>`).
  Спека §3 обновлена. (Проверено live 2026-11-28; MIX/CR — поздний листинг, BR 1m исторически мала — норма.)
- **Дефект парсера T-Invest-истории (Pass 4) найден на живом прогоне:** bulk-архив `get_history_year`
  — спецификация с `;`-разделителем БЕЗ заголовка (`figi;time;open;high;low;close;volume;`), а
  `load_tinkoff_history_year` парсил как запятые+заголовок → пустая сверка (`crosscheck_no_tinkoff` на SiZ6/BRZ6 2026),
  хотя архивы скачаны (SiZ6 261 файл, BRZ6 207 файлов). Парсер переписан толерантно к обоим форматам
  (`_read_tinkoff_history_csv`, фикс `180 passed`); Pass 4 перезапущен на том же run_id (идемпотентно).

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение | PENDING | – |
| A2 | Ревью кода против spec cycle-2 + data-ingest.md | PENDING | – |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Point-in-time, манифесты, idempotency, survivorship, layout | PENDING | – |
| A4 | Значения лимитеров/через CFO, окна, счёт рядов, сверка ISS/T-Invest | PENDING | – |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Red team: чанки/PageLimit, битые данные, таймауты, ликвидность-метрика | PENDING | – |
| A6 | Приёмка: G1-критерии, отчёты, воспроизводимость, docs, merge | PENDING | – |

## Итог

- Все 6 PASS: **нет (PENDING)**
- Блокирующие замечания: –
- Что исправлено и какие волны перезапущены: –
- Решение оркестратора: –
- Подпись/дата: –

> Вердикт без доказательств недействителен. Автор артефакта не может быть проверяющим.
