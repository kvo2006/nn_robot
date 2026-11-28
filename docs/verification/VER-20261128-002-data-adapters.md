# VER-20261128-002 — data-адаптеры: transport, MOEX ISS, T-Invest REST

- **Артефакт:** `src/nn_robot/data/` (transport.py, moex_iss.py, tinkoff_rest.py), `configs/data_sources.yaml`, расширение `scripts/check_env.py`, тесты `test_transport.py`, `test_moex_iss.py`, `test_tinkoff_rest.py`, `test_data_adversarial.py`
- **Спецификация:** [docs/architecture/data-ingest.md](../architecture/data-ingest.md)
- **Git SHA:** `48f38e1` (ветка `wip/data-adapters`; `48ffd99` → `5dd9aa9` (A2) → `48f38e1` (A3/A4), pushed)
- **Автор (не проверяет):** субагент T-1 (имплементация и фикс); adversarial — T-2
- **Оркестратор:** opencode
- **Статус:** `VERIFICATION IN PROGRESS` — артефакт заморожен на `48f38e1`; A1-RE/A2-RE PASS, фиксы A3/A4 внесены, повтор всех 3 волн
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
| pytest (full suite) | **83 passed**, exit 0 (после фикса A3/A4) | `logs/console/20261128_181747_-m.log` |
| check_env --strict | exit 0, `data_modules` OK, GPU RTX 5060 Ti bf16 | `logs/env/20261128T134747Z/` |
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

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 / A1-RE | Независимо воспроизвести: pytest, check_env, ISS-проб (public, без токена) с нуля | **PASS / PASS** | Оригинал (48ffd99): 73 passed; 536/28/2005/3.81/230; manifest+FileExistsError; no-token fail-fast. Повтор (5dd9aa9): все 4 фикса подтверждены (tz −3ч, лимитер 20.5мс, 4xx-маппинг, http-guard), 79 passed. `logs/verification/VER-20261128-002/A1.md`, `A1-RE.md` |
| A2 / A2-RE | Ревью кода против спецификации data-ingest.md и ADR-0001/0007 | **FAIL / PASS** | A2: 4 бага (HIGH tz, MED rate 50/н vs 50/с, MED 4xx→PermanentError, MED sec http-guard) → исправлены. A2-RE: пункты 1–12 PASS, баги закрыты, регрессий нет. `logs/verification/VER-20261128-002/A2.md`, `A2-RE.md` |

## Волна 2 — данные и безопасность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 / A3-RE2 | Point-in-time, UTC, манифесты, идемпотентность, нет absolute paths, dedup/порядок | **FAIL → PASS (RE2)** | A3: `get_history_year` писал/распаковывал zip ДО guard манифеста (tinkoff_rest.py:229,232) → повторная запись мутировала zip, sha рассинхронизировался. Фикс в 48f38e1 (guard первым, до мутации). A3-RE2: PASS — фикс подтверждён live (2-й вызов отказал без мутации и без новых network), остальное PASS. LOW: асимметрия guard (candles/listing/daily — сеть до FileExistsError), history_year min/max_ts null. `A3.md`, `A3-RE2.md` |
| A4 / A4-RE2 | Лимиты API (300/100/50, ISS 50/с), retry/backoff, RateLimiter, математика пагинации | **FAIL (D1) → FAIL (D2, RE2)** | D1: `get_history_year` 4xx голым `HTTPError` (§3.6) — фикс в 48f38e1. A4-RE2: D1 исправлен (24 комбинации код×путь), лимитеры 20.42мс/200.62мс (dev ≤2.1%), backoff [0.5..8.0], пагинация, sha256 — PASS. **Новый D2 (материал):** сетевые отказы (URLError/Timeout) после исчерпания ретраев выходят голым `URLError`, не `TransientError`/`DataError`, в 3 путях (`_get_json` moex_iss.py:131-134, `_request` и `get_history_year` tinkoff_rest.py) — противоречит docstring transport.py:41-46. Ремонт ~3 строк, передано в консолидированный фикс. `A4.md`, `A4-RE2.md` |

Фиксы A3/A4: commit `48f38e1` (83 passed; tz-конфиг `timezone_session`/`timezone_storage` вместо хардкода — LOW от A2-RE). Повторный прогон Волн 1–3 — на `48f38e1`.

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Red team: TLS/CA, redaction токена, pagination runaway, пустые ответы, перезапись манифеста, HTTP-fallback | **FAIL (D1 major)** | D1 (major): сетевые отказы в read-фазе (`URLError`/`Timeout`/`ConnectionReset`) выходят голым `URLError`, `IncompleteRead`/bad-JSON не ретраятся → halt/reconcile по DataError не сработает. D2: missing `candles` block → тихий пустой DF+манифест. D3: max_pages cap → тихая обрезка DF. D4: `allow_http_fallback` мёртв. D5: тихий пустой/битый zip. D6: перекачка до cap. TLS/redaction/таблица пагинации/лимиты — PASS. `logs/verification/VER-20261128-002/A5.md` |
| A6 | Приёмка: config/check_env/docs/gitignore, отсутствие ордерных методов, воспроизводимость, готовность к ingest | **PASS (условно)** | config/check_env/docs-as-code/gitignore/нет ордеров/воспроизводимость (83 passed)/безопасность/готовность к ingest — PASS. Merge в main только после закрытия D1–D6 и 6 PASS. LOW: figi AAA (удалён оркестратором), `manifest.forbid_overwrite` не читается кодом, history_year min/max null. `logs/verification/VER-20261128-002/A6.md` |

## Итог

- Все 6 PASS: **нет**
- Блокирует merge в main / релиз / live: **да, до 6 PASS** (сейчас в `wip/data-adapters`)
- Следующее действие: собрать вердикты A1–A6 в `docs/verification/VER-20261128-002/` + `logs/verification/VER-20261128-002/`, разрешить конфликты, при 6 PASS — merge в main, обновить STATE/journal, push.
