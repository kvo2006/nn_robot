# Red-team отчёт T-2 — data-ингест (слепой, по спеке)

Спецификация: `data-ingest.md` (§ поданы ниже). Тесты: `tests/test_data_adversarial.py` (28 шт., только моки, без сети/токенов).

## Must-hold инварианты (с ссылками)

| # | Инвариант | Источник |
|---|---|---|
| I-1 | TLS `verify=True`: `CERT_REQUIRED` + `check_hostname` | spec §4:49, ADR-0007 §2 |
| I-2 | Токен не в exception/log/URL; `Authorization: Bearer` | spec §3.4:38, §6:97, ADR-0007 §3 |
| I-3 | Нет `verify=False`/`CERT_NONE`/`_create_unverified_context`/абс. путей в `src`,`configs` | spec §3.2–3.3:36–37, §10.4:140 |
| I-4 | `end < start` → `ValueError`/`PermanentError` до сети | spec §9:133 |
| I-5 | Пустой/blank `secid` → отказ без сети | spec §9:133 |
| I-6 | Пустые страницы/0 свечей/«start в будущем» → терминация (без вечного цикла) | spec §9:133, §5:71 |
| I-7 | Пагинация: слияние без дублей, `begin` tz-aware UTC, без отрицат. `start` | spec §5:71 |
| I-8 | Жёсткий `max_pages`: остановка/ошибка на runaway-курсоре | spec §5:71, §7:107 |
| I-9 | RateLimiter: блок при превышении, thread-safe, контекст-менеджер | spec §4:54 |
| I-10 | Лимиты из конфига = 300/100/50/мин | spec §4:55, §7:113, RULES §8 |
| I-11 | Retry только 429/5xx; 400/401/404 без retry; переброс после исчерпания | spec §3.6:40, §4:53 |
| I-12 | manifest: `FileExistsError` при повторе, все поля §8, ISO-8601 UTC, sha256 стабилен | spec §4:52, §8:124–126 |

## Ловушки типичной реализации

- Нет валидации `end<start` и пустого `secid` → уходят запросы `from>till`, `securities//candles.json` — **найдено у T-1 (I-4, I-5): 4 теста FAIL**.
- `start += len(page)` при 0 строк → вечный цикл (ловится bounded-stub).
- `verify=False`/`CERT_NONE` (grep + context-тест); токен в исключении/логе (mock 401/403 + caplog/capsys).
- Retry 4xx (счётчик вызовов); неучтённый `max_pages`.
- Grep фолсифицирует по комментариям/докам (`base.yaml:50`, `certs/README.md:15`, `execution.yaml:13`) — тест вырезает комментарии и игнорирует `.md`/`__pycache__`.

## Статус против T-1

28 тестов: **24 PASS, 4 FAIL (I-4, I-5)** — `moex_iss.get_candles` не отклоняет невалидные входы; нужен фикс, затем повторный прогон. До мержа T-1 модуль скипался через `importorskip`.

## Не покрыто/почему

- Задержки jitter и реальная сеть (запрещено правилами); HTTP-fallback-лог; `get_daily_history` (месячная пагинация); `get_history_year` (zip-бинарный ответ).

## Команда

`.\scripts\run.ps1 -m pytest tests\test_data_adversarial.py -q`
