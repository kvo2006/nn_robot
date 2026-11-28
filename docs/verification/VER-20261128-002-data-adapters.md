# VER-20261128-002 — data-адаптеры: transport, MOEX ISS, T-Invest REST

- **Артефакт:** `src/nn_robot/data/` (transport.py, moex_iss.py, tinkoff_rest.py), `configs/data_sources.yaml`, расширение `scripts/check_env.py`, тесты `test_transport.py`, `test_moex_iss.py`, `test_tinkoff_rest.py`, `test_data_adversarial.py`
- **Спецификация:** [docs/architecture/data-ingest.md](../architecture/data-ingest.md)
- **Git SHA:** `48ffd99` (ветка `wip/data-adapters`, pushed to origin)
- **Автор (не проверяет):** субагент T-1 (имплементация и фикс); adversarial — T-2
- **Оркестратор:** opencode
- **Статус:** `VERIFICATION IN PROGRESS` — A1–A6 запущены параллельно, артефакт заморожен на 48ffd99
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
| pytest (full suite) | **73 passed**, exit 0 | `logs/console/20261128_164744_-m.log` |
| check_env --strict | exit 0, `data_modules` OK, GPU RTX 5060 Ti bf16 | `logs/env/20261128T134747Z/` |
| Smoke ISS listing | 536 строк, одностраничный fetch, без ранвея | `logs/console/20261128_164855_.tmp_smoke_data.py.log` |
| Smoke ISS specs/buy/sell | `get_security_specs(SiZ6)` — 28 ключей; `BUYSELLFEE=3.81` (совпадает с STATE) | там же |
| Smoke ISS candles | SiZ6 2d 1m: 2005 строк, `begin` UTC tz-aware; манифест записан | там же + `.tmp/smoke_manifest/manifest.json` |
| Smoke ISS daily | SiZ6 2026: 230 строк | там же |
| Smoke T-Invest | futures 608 строк, accounts, margin — PASS (read-only токен + CA) | там же |
| Manifest | все поля §8: source/dataset/url/params/ingest_ts_utc/rows/min_ts/max_ts/sha256/schema_version/git_sha; повторная запись → FileExistsError | `.tmp/smoke_manifest/manifest.json` |
| Grep безопасность | src/: 0 совпадений `CERT_NONE`/`verify=False`/`_create_unverified_context`/`C:\`; configs/: слово `CERT_NONE` только в 2 комментариях-запретах (`base.yaml:50`, `execution.yaml:13`), директивы `verify: true`/`allow_insecure: false` | консоль + A1 |
| Git | `wip/data-adapters` @ `48ffd99`, 14 файлов, 2693 insertions, без секретов в diff | `git show --stat` |

## История провалов (фиксируется, не скрывается)

**2026-11-28, живой smoke #1 (ISS, HTTPS) — найдено и исправлено T-1 (follow-up):**
- `get_futures_securities` — пагинация-ранвей: `securities.json` игнорирует `start` (возвращает те же 536 строк), `n < limit` не срабатывает → 200 страниц × 536 = **107 200 дублей**. Исправлено: одностраничный fetch.
- `get_security_specs` — парсил несуществующий блок `description`; реальный блок — `securities` → пустой dict. Исправлено.
- Бонус-фикс: параметр `write_manifest: Path` затенял функцию `write_manifest` (`WindowsPath is not callable`) — переименован `write_manifest_file`, исправлены 3 call-site.
- `get_candles` 0 строк в smoke #1 — НЕ баг кода (строки: probe использовал `92F7`=AI92 с пустым окном); probe `SiZ6` подтвердил корректность пагинации.
- Регресс-тесты добавлены до фикса (TDD: сначала воспроизводят баг): listing single-request (игнорирует start), empty/missing block fail-fast, specs из блока securities, manifest FRSTTRADE-range.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимо воспроизвести: pytest, check_env, ISS-проб (public, без токена) с нуля | **PASS** | 73 passed; 536/28/2005/3.81/230; manifest+FileExistsError; no-token fail-fast. `logs/verification/VER-20261128-002/A1.md` |
| A2 | Ревью кода против спецификации data-ingest.md и ADR-0001/0007 | **FAIL** | 4 бага: HIGH tz (begin MSK→UTC, moex_iss.py:296); MED ISS rate 50/н vs 50/с (:72); MED 4xx→PermanentError (:96-101); MED sec guard http:// в T-Invest (tinkoff_rest.py:124). `logs/verification/VER-20261128-002/A2.md` |

## Волна 2 — данные и безопасность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Point-in-time, UTC, манифесты, идемпотентность, нет absolute paths, dedup/порядок | PENDING | — |
| A4 | Лимиты API (300/100/50, ISS 50/с), retry/backoff, RateLimiter, математика пагинации | PENDING | — |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Red team: TLS/CA, redaction токена, pagination runaway, пустые ответы, перезапись манифеста, HTTP-fallback | PENDING | — |
| A6 | Приёмка: config/check_env/docs/gitignore, отсутствие ордерных методов, воспроизводимость, готовность к ingest | PENDING | — |

## Итог

- Все 6 PASS: **нет**
- Блокирует merge в main / релиз / live: **да, до 6 PASS** (сейчас в `wip/data-adapters`)
- Следующее действие: собрать вердикты A1–A6 в `docs/verification/VER-20261128-002/` + `logs/verification/VER-20261128-002/`, разрешить конфликты, при 6 PASS — merge в main, обновить STATE/journal, push.
