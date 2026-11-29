# VER-20261128-003 — ingest + universe + data quality (cycle 2)

- **Артефакт:** цикл 2 (шаг B): `scripts/ingest.py` (passes 0–4), `scripts/universe_snapshot.py`, `scripts/data_quality.py`, модули `src/nn_robot/data/{ingest,universe,quality}.py`, `configs/ingest.yaml`, `reports/` (первый live-run стартового пула)
- **Git SHA:** `RUN-20261128-211210-3fe426b` (данные); freeze кода — после 6 PASS (текущая ветка `wip/cycle2-ingest`)
- **Автор (не проверяет):** T-2a (ingest), T-2b (universe+quality) — субагенты-имплементаторы
- **Оркестратор:** opencode
- **Критерии приёмки:** [data-ingest-cycle2.md](../architecture/data-ingest-cycle2.md) §10 (G1), план §4.2–§4.6, §8.6 (G1)
- **Пакет контекста:** spec §1–§11; дата-лейк §4–§5; тесты tests/test_ingest.py, test_quality.py, test_universe.py
- **Статус:** VERIFICATION IN PROGRESS (артефакты готовы, G1-письмо сформировано)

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
- **Материальная находка (Q6):** побаровый порог «close ≤ 0.1%» недостижим по конструкции — T-Invest 1m-close это брокерская реконструкция; фиды — один тейп (opens 99.7%+, close всегда в баре ISS). **ADR-0008** (ISS — основная история, T-Invest — исполнение), **ADR-0009** (композит «один тейп» + скоуп G1) — приняты владельцем 2026-11-29.
- **Исправления качества (реальные данные):** Q1 — неторговые дни ISS (NULL/0.0-сентинел) теперь `no_trade_rows`, не нарушение (343→2 FAIL, 2 подлинных артефакта в неторгуемых контрактах); Q5 — robust MAD/1.4826 + floor 2% (10σ ломался на гладких рядах).
- **Финальный прогон data_quality** (после изменений): Q1 FAIL×2 / PASS×484; Q2 PASS×487; Q3 FAIL×125 (non-blocking, покрытие за весь срок жизни; активное окно плотное)/WARN×359/PASS×2; Q4 WARN; Q5 WARN×52/PASS×309; **Q6 PASS** (композит: SiZ6 99.71% opens, close-in-range 100%, mean 0.012%; BRZ6 99.86%/100%/0.033%); Q7 PASS; Q8 PASS (350 исторических, история до 2023); Q9 PASS; Q10 PASS×487. Trade-6 (IMOEXF, CNYRUBF, USDRUBF, SiZ6, SRZ6, GZZ6): Q1/Q2/Q10 PASS; Q3 non-blocking (активное окно 448–1009 бар/день).
- **G1:** письмо [gate-g1-RUN-20261128-211210-3fe426b.md](../../reports/gate-g1-RUN-20261128-211210-3fe426b.md) — G1 ПРИНЯТ с кавеатами (решение владельца, ADR-0009); блокирующих FAIL, кроме 2 задокументированных артефактов в неторгуемых контрактах, нет.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение | **PASS** | [A1-reproducer.md](../../logs/verification/VER-20261128-003/A1-reproducer.md): pytest 188 passed exit 0; counters Q1–Q10 совпали; Q6 композит пересчитан (SiZ6/BRZ6 6/6 критериев); Q1-артефакты GZM2/SiM2 подтверждены из сырых свечей; universe 6 tradable; SHA256 7 артефактов |
| A2 | Ревью кода против spec cycle-2 + data-ingest.md | **FAIL (F1) → исправлен → пересдача** | [A2-code-review.md](../../logs/verification/VER-20261128-003/A2-code-review.md): F1 MATERIAL — FAIL summary-проверки Q6 не ронял `_status`/exit code (Q6 вне `failures`, `data_quality.py`): перепутанный фид дал бы «PASS». Запущенные тесты: 188 passed. F2 minor — split-ветка PageLimitError не кэширует месяц (`ingest.py`). F3–F5 — документация |

## Исправления по A2 (2026-11-29, повторная сдача)

- **F1 (материальный):** агрегация статуса централизована в `summarize_status()` (`src/nn_robot/data/quality.py`) — FAIL, если блокирующий FAIL в любом per-dataset **или** в summary-проверке Q6; `_status`/exit code теперь учитывает summary. CLI `scripts/data_quality.py` использует её; `_status` пишется в отчёт-JSON. End-to-end sanity: битый Q6-evidence → `_status=FAIL` (`.tmp/f1_sanity.py`).
- **F2 (minor):** `_fetch_window` на PageLimitError-ветке теперь пишет объединённый месячный parquet — повторный pass 3 того же run_id не перекачивает сеть.
- **F3/F5:** в письме G1 задокументирован скоуп Q7 (живые контракты; исторические — через Q8); из `tests/README.md` убрана stale-ссылка на `test_no_lookahead.py`.
- Тесты: добавлены `summarize_status`-тесты (Q6-blocking-регрессия), расширен `test_pagelimit_splits_window_in_half` (идемпотентность split). **192 passed exit 0.**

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
