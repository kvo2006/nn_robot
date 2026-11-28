# VER-20261128-002 — data-адаптеры: transport, MOEX ISS, T-Invest REST

- **Артефакт:** `src/nn_robot/data/` (transport.py, moex_iss.py, tinkoff_rest.py), `configs/data_sources.yaml`, расширение `scripts/check_env.py`, тесты `test_transport.py`, `test_moex_iss.py`, `test_tinkoff_rest.py`, `test_data_adversarial.py`
- **Спецификация:** [docs/architecture/data-ingest.md](../architecture/data-ingest.md)
- **Git SHA:** TBD (после завершения имплементации)
- **Автор (не проверяет):** субагент T-1 (имплементация); adversarial — T-2
- **Оркестратор:** opencode
- **Статус:** `PENDING` — артефакт в сборке (T-1, T-2 запущены параллельно)
- **Критерии приёмки:** §10 спецификации: pytest exit 0 >= 15 тестов; check_env --strict exit 0; импорты клиентов OK; grep-запреты пусты (`CERT_NONE`, `verify=False`, `C:\`); smoke ISS + T-Invest с read-only токеном и CA bundle; манифест с обязательными полями; docs-as-code в одном коммите

## Scope

- `src/nn_robot/data/__init__.py`, `transport.py`, `moex_iss.py`, `tinkoff_rest.py`
- `configs/data_sources.yaml`
- `scripts/check_env.py` (блок `data_modules`)
- `tests/test_transport.py`, `tests/test_moex_iss.py`, `tests/test_tinkoff_rest.py`, `tests/test_data_adversarial.py`
- `docs/architecture/data-ingest.md`, `docs/architecture/data-ingest-redteam.md`

## Доказательства (черновик, заполняется после имплементации)

| Проверка | Результат | Где |
|---|---|---|
| pytest | TBD | `logs/console/*.log` |
| check_env --strict | TBD | `logs/env/<stamp>/` |
| Smoke ISS get_futures_securities | TBD (оркестратор, read-only) | лог smoke |
| Smoke T-Invest get_instruments_futures | TBD (оркестратор, read-only) | лог smoke |
| grep CERT_NONE / verify=False / C:\ | TBD | консоль |
| manifest.json поля | TBD | data/raw/.../manifest.json |

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимо воспроизвести: pytest, check_env, smoke ISS/T-Invest с нуля | PENDING | — |
| A2 | Ревью кода против спецификации data-ingest.md и ADR-0001/0007 | PENDING | — |

## Волна 2 — данные и безопасность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | ПР-линия: point-in-time, UTC, манифесты, идемпотентность, отсутствие absolute paths | PENDING | — |
| A4 | Лимиты API (300/100/50, ISS 50/с), retry/backoff, RateLimiter — корректность | PENDING | — |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Red team: TLS/CA, redaction токена, pagination, гэпы/пустые ответы, перезапись манифеста | PENDING | — |
| A6 | Приёмка: config/check_env/docs/STATE/journal/gitignore совместимость, отсутствие ордерных методов | PENDING | — |

## История провалов (фиксируется, не скрывается)

**2026-11-28, живой smoke #1 (ISS, HTTPS) — найдено и передано T-1 на исправление:**
- `get_futures_securities` — пагинация-ранвей: `securities.json` игнорирует `start` (возвращает те же 536 строк), терминирующее условие `n < limit` не срабатывает → 200 страниц × 536 = **107 200 дублей** (лог `futures_securities: ISS page cap reached`).
- `get_security_specs` — парсит блок `description`, которого нет; реальный блок — `securities` → пустой dict (smoke FAIL).
- `get_candles` 0 строк в smoke — НЕ баг кода: probe использовал `92F7` (AI92, листинг с 2026-10-23) с пустым окном 12–13.10. Probe `SiZ6` подтвердил: `start` в candles работает, `limit` клампится до 500, terminator `n < limit` корректен.
- T-Invest (REST, read-only токен, CA): `get_instruments_futures` 608 строк, accounts, margin — PASS.

**Статус:** T-1 follow-up на исправлении; после мержа — повторный smoke #2 и полный pytest.

## Итог

- Все 6 PASS: **нет (PENDING)**
- Блокирует merge/релиз/live: **да, до 6 PASS**
- Следующее действие: дождаться фикса T-1 (ISS listing/ specs), прогнать full pytest + smoke #2 (SiZ6 + manifest), заморозить артефакт, запустить A1–A6 по узким пакетам.
