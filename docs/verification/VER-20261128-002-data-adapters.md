# VER-20261128-002 — data-адаптеры: transport, MOEX ISS, T-Invest REST

- **Артефакт:** `src/nn_robot/data/` (transport.py, moex_iss.py, tinkoff_rest.py), `configs/data_sources.yaml`, расширение `scripts/check_env.py`, тесты `test_transport.py`, `test_moex_iss.py`, `test_tinkoff_rest.py`, `test_data_adversarial.py`
- **Спецификация:** [docs/architecture/data-ingest.md](../architecture/data-ingest.md)
- **Git SHA:** `0a9d2b6` (ветка `wip/data-adapters`; `48ffd99` → `5dd9aa9` (A2) → `48f38e1` (A3/A4) → `0a9d2b6` (D1–D6), pushed)
- **Автор (не проверяет):** субагент T-1 (имплементация и фикс); adversarial — T-2
- **Оркестратор:** opencode
- **Статус:** `VERIFICATION IN PROGRESS (FINAL)` — артефакт заморожен на `0a9d2b6`; D1–D6 + LOW закрыты; финальный полный прогон всех 3 волн
- **Критерии приёмки:** §10 спецификации: pytest exit 0 >= 15 тестов; check_env --strict exit 0; импорты клиентов OK; grep-запреты пусты (`CERT_NONE`, `verify=False`, `C:\`, `_create_unverified_context`); smoke ISS + T-Invest с read-only токеном и CA bundle; манифест с обязательными полями; docs-as-code в одном коммите

## Scope

- `src/nn_robot/data/__init__.py`, `transport.py`, `moex_iss.py`, `tinkoff_rest.py`
- `configs/data_sources.yaml`
- `scripts/check_env.py` (блок `data_modules`)
- `tests/test_transport.py`, `tests/test_moex_iss.py`, `tests/test_tinkoff_rest.py`, `tests/test_data_adversarial.py`
- `docs/architecture/data-ingest.md`, `docs/architecture/data-ingest-redteam.md`

## Собранные доказательства (не заменяют 6 проверок)

| Проверка | Результат | Где |
|---|---|---|
| pytest (full suite) | **115 passed**, exit 0 (после консолидации D1–D6) | `logs/console/20261128_194735_-m.log` |
| check_env --strict | exit 0, `data_modules` OK, GPU RTX 5060 Ti bf16 | `logs/env/20261128T164738Z/` |
| Smoke ISS listing | 536 строк, одностраничный fetch, без ранвея | `logs/console/20261128_164855_.tmp_smoke_data.py.log` |
| Smoke ISS specs/buy/sell | `get_security_specs(SiZ6)` — 28 ключей; `BUYSELLFEE=3.81` (совпадает с STATE) | там же |
| Smoke ISS candles | SiZ6 2d 1m: 2005 строк, `begin` UTC tz-aware; манифест записан | там же + `.tmp/smoke_manifest/manifest.json` |
| Smoke ISS daily | SiZ6 2026: 230 строк | там же |
| Smoke T-Invest | futures 608 строк, accounts, margin — PASS (read-only токен + CA) | там же |
| Manifest | все поля §8: source/dataset/url/params/ingest_ts_utc/rows/min_ts/max_ts/sha256/schema_version/git_sha; повторная запись → FileExistsError | `.tmp/smoke_manifest/manifest.json` |
| Grep безопасность | src/: 0 совпадений `CERT_NONE`/`verify=False`/`_create_unverified_context`/`C:\`; configs/: слово `CERT_NONE` только в 3 комментариях-запретах (`base.yaml:50`, `execution.yaml:13`, `configs/certs/README.md:15`), директивы `verify: true`/`allow_insecure: false` | консоль + A1/A1-RE |
| Git | `wip/data-adapters` @ `48ffd99`, 14 файлов, 2693 insertions, без секретов в diff | `git show --stat` |

## История провалов (фиксируется, не скрывается)

**2026-11-28, живой smoke #1 (ISS, HTTPS) — найдено и исправлено T-1 (follow-up):**
- `get_futures_securities` — пагинация-ранвей: `securities.json` игнорирует `start` (возвращает те же 536 строк), `n < limit` не срабатывает → 200 страниц × 536 = **107 200 дублей**. Исправлено: одностраничный fetch.
- `get_security_specs` — парсил несуществующий блок `description`; реальный блок — `securities` → пустой dict. Исправлено.
- Бонус-фикс: параметр `write_manifest: Path` затенял функцию `write_manifest` (`WindowsPath is not callable`) — переименован `write_manifest_file`, исправлены 3 call-site.
- `get_candles` 0 строк в smoke #1 — НЕ баг кода (строки: probe использовал `92F7`=AI92 с пустым окном); probe `SiZ6` подтвердил корректность пагинации.
- Регресс-тесты добавлены до фикса (TDD: сначала воспроизводят баг): listing single-request (игнорирует start), empty/missing block fail-fast, specs из блока securities, manifest FRSTTRADE-range.

**Фикс A2 (2026-11-28, commit `5dd9aa9`) — 4 бага из независимого ревью:**
1. **[HIGH] timezone:** `moex_iss.py` candles `begin` — naive-строки ISS (Europe/Moscow) трактовались как UTC (сдвиг +3ч в манифест). Исправлено `tz_localize("Europe/Moscow").tz_convert("UTC")`; проверено live: 06:59 MSK → 03:59Z, вечерняя сессия 23:50 MSK → 20:50Z.
2. **[MED] ISS rate limit:** `rate_limit_per_second: 50` применялся как 50/мин (замер 49.6/мин). Исправлено per_seconds=1.0 (50/с).
3. **[MED] тип 4xx:** голый `HTTPError` → обёртка: 429/5xx `TransientError`, прочие 4xx `PermanentError` (§3.6).
4. **[MED, sec] http-guard T-Invest:** добавлен fail-fast на `http://` base_url (Bearer по открытому каналу запрещён; `allow_http` нет).
- Все 4 воспроизведены регресс-тестами до фикса (5 FAIL на старом коде → PASS после); 73 → 79 passed. Повторно запускаются все 3 волны (изменение логики).

**Фикс A3/A4 (2026-11-28, Волна 2 findings, сходятся в `get_history_year` + tz-конфиг):**
- **A3 (FAIL):** `get_history_year` (tinkoff_rest.py:229,232) `write_bytes`/`extractall` выполняются ДО guard `write_manifest` (:234) → повторный запуск тихо перезаписывает zip (sha `fb452c4e`→`b2aeff0a`), FileExistsError поднимается после мутации, манифест-`sha256` рассинхронизируется. Исправление: guard `forbid_overwrite` — до любой записи/распаковки.
- **A4 (FAIL D1):** `get_history_year` (tinkoff_rest.py:219) для 4xx/5xx отдаёт голый `urllib.error.HTTPError` вместо `PermanentError`/`TransientError` (нарушение §3.6, data-ingest.md:40); ретрай работает верно. Исправление: маппинг по образцу `_request`.
- **LOW (A2-RE):** tz `tz_localize("Europe/Moscow")` захардкожен (moex_iss.py:315), не из конфига `timezone_session`.
- После фикса — повтор всех 3 волн (изменение логики).

**Консолидация D1–D6 (2026-11-28, commit `0a9d2b6`) — вердикты Волны 3 (A5 FAIL, A6 PASS условно) + LOW Волн 1–2:**
1. **D1 (major):** транспортные ошибки в read-фазе (`URLError`/`Timeout`/`ConnectionReset`/`IncompleteRead`/`JSONDecodeError`) обёрнуты в `TransientError` во всех 3 путях (`_get_json`/`_request`/`history_year`) — ретраятся и выходят как DataError, не голым `URLError` (transport.py:325,348; moex_iss.py:152-159; tinkoff_rest.py:159-172,258-268).
2. **D2:** missing `candles` block → `PermanentError` (важный случай «пустое окно» → пустой DF rows=0) (moex_iss.py:218-222).
3. **D3:** max_pages cap → `PageLimitError(DataError)` вместо тихой обрезки (transport.py:50; moex_iss.py:243).
4. **D4:** `allow_http_fallback` из конфига теперь работает (не мёртв) (moex_iss.py:88-94).
5. **D5:** битый/пустой zip в `get_history_year` → `DataError` (tinkoff_rest.py:276,283-289).
6. **LOW A2-RE2:** naive datetime в `get_candles` → `TypeError` (tinkoff_rest.py:198-204).
7. **LOW A3-RE2:** guard-first манифеста для candles/daily/listing (0 сетевых вызовов при повторе); `min_ts/max_ts` из csv для history_year.
8. **LOW A6:** `manifest.forbid_overwrite` читается из конфига (transport.py:306; moex_iss.py:97-98; tinkoff_rest.py:97-98).
- Регресс сначала воспроизвёл баги (30 FAIL на старом коде) → фикс → **115 passed** (adversarial 28 без изменений). Финальный полный прогон всех волн на `0a9d2b6`.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 / A1-RE / **A1-F** | Независимо воспроизвести: pytest, check_env, ISS-проб (public, без токена) с нуля | **PASS / PASS / PASS** | Оригинал (48ffd99): 73 passed; 536/28/2005/3.81/230; manifest+FileExistsError; no-token fail-fast. Повторы: 79 → 115 passed; фиксы A2/A3/A4/D1–D6 подтверждены. ФИНАЛ (0a9d2b6): 115/115, все числа совпали, D1/D2/D3 поведение подтверждено live/юнитами. Замечание (не код): `INVEST_TOKEN` в Machine-env мешал no-token тесту (RULES §8: не держать trade-токен в системных переменных). `A1.md`, `A1-RE.md`, `A1-F.md` |
| A2 / A2-RE / **A2-F** | Ревью кода против спецификации data-ingest.md и ADR-0001/0007 | **FAIL / PASS / PASS** | A2: 4 бага → исправлены. A2-RE: 12 пунктов PASS, LOW naive datetime. ФИНАЛ (0a9d2b6): 15 пунктов PASS — сигнатуры, TLS, секреты, read-only, время (naive→TypeError), пагинация (PageLimitError), ошибки D1 (read/decode→Transient+retry, JSONDecode не маскирует 4xx), D2, D5, D4, guard-first, лимитеры, манифест, пути, check_env. `A2.md`, `A2-RE.md`, `A2-F.md` |

## Волна 2 — данные и безопасность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 / A3-RE2 / **A3-F** | Point-in-time, UTC, манифесты, идемпотентность, нет absolute paths, dedup/порядок | **FAIL → PASS (RE2) / PASS** | A3: `get_history_year` писал/распаковывал zip ДО guard манифеста (tinkoff_rest.py:229,232) → повторная запись мутировала zip, sha рассинхронизировался. Фикс в 48f38e1/0a9d2b6 (guard первым, до мутации). A3-RE2: PASS. ФИНАЛ (0a9d2b6): PASS — guard-first candles/daily/listing (0 сети при повторе), min/max_ts из csv, forbid_overwrite из конфига, D3 PageLimitError, точки времени UTC из конфига. LOW (не блокируют): абсолютный data_root допустим конфигом (не активирован), candles не фильтруются [start,end] на клиенте. `A3.md`, `A3-RE2.md`, `A3-F.md` |
| A4 / A4-RE2 / **A4-F** | Лимиты API (300/100/50, ISS 50/с), retry/backoff, RateLimiter, математика пагинации | **FAIL (D1) → FAIL (D2, RE2) / PASS** | D1 и D2 закрыты (0a9d2b6). ФИНАЛ: PASS — лимитер 20.02мс/202.7мс (rel ≤1.3%), backoff [0.5,1,2,4,8], сетевые отказы → TransientError с calls==attempts во всех 3 путях, PageLimitError на max_pages, dedup на границах, sha256 детерминизм. `A4.md`, `A4-RE2.md`, `A4-F.md` |

Фиксы A3/A4: commit `48f38e1` (83 passed; tz-конфиг `timezone_session`/`timezone_storage` вместо хардкода — LOW от A2-RE). Повторный прогон Волн 1–3 — на `48f38e1`.

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 / **A5-F** | Red team: TLS/CA, redaction токена, pagination runaway, пустые ответы, перезапись манифеста, HTTP-fallback | **FAIL (D1 major) / PASS** | A5: D1 major + D2–D6 (см. историю провалов) → закрыты в 0a9d2b6. ФИНАЛ (0a9d2b6): PASS — TLS/CA, redaction (401/403 calls==1), пагинация (listing 1 запрос, PageLimitError), пустые ответы (missing→Permanent, `data==[]`→rows=0), перезапись (guard-first), HTTP-fallback, D1 (сетевые отказы→Transient+retry), лимиты, read-only — всё PASS, «ломающих» находок нет. Live: candles 10 дней = 8228 строк tz-UTC, дублей 0. LOW (cycle 2): ssl.SSLError ретраится как Transient (лучше Permanent), bucket capacity==rate → burst до 2×, битый zip остаётся на диске при DataError. `A5.md`, `A5-F.md` |
| A6 / **A6-F** | Приёмка: config/check_env/docs/gitignore, отсутствие ордерных методов, воспроизводимость, готовность к ingest | **PASS (условно) / PASS** | A6: PASS условно (блокеры D1–D6). ФИНАЛ (0a9d2b6): PASS, рекомендовано merge — config/check_env/docs-as-code/gitignore/нет ордеров/воспроизводимость (115 passed)/безопасность/готовность к cycle 2 (требование: чанковать окна при загрузке истории). `A6.md`, `A6-F.md` |

## Итог

- Все 6 PASS: **ДА** (A1-F, A2-F, A3-F, A4-F, A5-F, A6-F — весь финальный прогон на `0a9d2b6`; плюс повторные прогоны предыдущих волн)
- Вердикты: Волна 1 A1-F PASS, A2-F PASS; Волна 2 A3-F PASS, A4-F PASS; Волна 3 A5-F PASS, A6-F PASS
- Из 30 обнаруженных за цикл дефектов (listing runaway, specs block, нет idempotency_guard, tz +3ч, rate 50/мин, 4xx-тип, http-guard, D1–D6) — все закрыты; финальный SHA `0a9d2b6` заморожен и запушен
- Блокирует merge в main / релиз / live: **нет** — merge разрешён
- MERGED: `wip/data-adapters` → `main`; STATE.md + journal обновлены; push выполнен
- Открытые LOW (не блокируют, в трекер cycle 2): ssl.SSLError→Permanent, burst 2× бакета (capacity==rate), битый zip на диске при DataError; absolute data_root допустим конфигом; candles не фильтруются [start,end] на клиенте.
