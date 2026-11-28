# Спецификация: data-адаптеры (MOEX ISS + T-Invest REST)

**Статус:** в работе · **Цикл:** 1 (первый цикл проекта) · **Дата:** 2026-11-28
**Референсы:** [ADR-0001](../decisions/ADR-0001-data-sources.md), [ADR-0007](../decisions/ADR-0007-tinkoff-transport-and-tls.md),
[RULES.md](../RULES.md) §5 (хранение), §7 (код), §8 (безопасность), [base.yaml](../../configs/base.yaml).

Это единственная спецификация (single source of truth) для субагентов T-1 (имплементация) и T-2 (adversarial-тесты/ревью).
Проверки A1–A6 (волны 1–3) сверяют реализацию именно с этим документом.

## 1. Цель и рамки

- Написать пакет `src/nn_robot/data/`: общий транспорт (TLS/CA, retry, rate limiter), клиент **MOEX ISS** и клиент **T-Invest REST**.
- Эти клиенты — **только чтение данных** для research. Никаких методов ордеров/стоп-заявок в этом цикле.
- Живая торговля запрещена (G7+G8 не пройдены); код не должен содержать путь к execution.
- Субагенты **не получают секреты**: работают с фикстурами/моками. Реальная проверка токеном — только у оркестратора локально.

## 2. Структура модуля

```text
src/nn_robot/data/
  __init__.py            # exports, __version__
  transport.py           # общая инфраструктура (см. §4)
  moex_iss.py            # клиент MOEX ISS (см. §5)
  tinkoff_rest.py        # клиент T-Invest REST (см. §6)
configs/data_sources.yaml# конфигурация источников (см. §7)
tests/
  test_transport.py
  test_moex_iss.py
  test_tinkoff_rest.py
  test_data_adversarial.py   # пишет T-2, независимо от T-1
```

## 3. Требования к коду (общие, из RULES §7/§8)

1. Python >= 3.11, аннотации типов у публичных функций/классов, `pathlib.Path` для путей.
2. **Без абсолютных путей.** Корень проекта вычисляется из `__file__` (`Path(__file__).resolve().parents[2]` для `src/nn_robot/data/`). Проверка: grep в `src/`/`configs/` — нет `C:\`, нет `C:/`.
3. **TLS:** `verify=True` всегда; `ssl.CERT_NONE`/`verify=False` **запрещены** для всего (grep-запрет). Только публичный ISS допускает опциональный HTTP-fallback с явным флагом и записью в лог; для T-Invest — никогда.
4. **Секреты:** токен только из env/`.env`; никогда в логах/исключениях/URL. Redact: исключения не должны включать значение токена. `print` запрещён в production-коде; логи — через `logging` (структурированные, но без секретов).
5. Время хранения — **UTC** (tz-aware); сессия MSK — отдельно/явно.
6. Ошибки: transient (429, 5xx, network) — retry; прочие 4xx — `PermanentError` без retry. `fail-fast` на конфигурационные проблемы (нет CA bundle, нет токена).
7. Без магических чисел: лимиты/интервалы — из `configs/data_sources.yaml`.

## 4. Транспорт — `transport.py`

| Символ | Сигнатура | Обязательное поведение |
|---|---|---|
| `PROJECT_ROOT` | `Path` | корень проекта из `__file__` |
| `load_ca_bundle() -> Path` | — | возвращает `configs/certs/ca_bundle.pem`; `FileNotFoundError` при отсутствии (fail-fast) |
| `make_ssl_context() -> ssl.SSLContext` | — | `create_default_context(cafile=ca_bundle)`, `check_hostname=True`, `verify_mode=CERT_REQUIRED` |
| `repo_git_sha() -> str` | — | короткий SHA (git rev-parse в `PROJECT_ROOT`; при недоступности — `"unknown"`) |
| `sha256_file(path: Path) -> str` | — | hex-хэш файла |
| `write_manifest(dir: Path, *, source, dataset, url, params, rows, min_ts, max_ts, sha256, schema_version, git_sha, **extra) -> Path` | — | пишет `manifest.json` (см. §8); **отказ перезаписывать** существующий файл по умолчанию (`FileExistsError`); опция `overwrite=False` |
| `retry_call(fn, *, attempts=4, base_delay_s=0.5, max_delay_s=8.0, backoff=2.0, jitter=0.1, retryable=(429,500,502,503,504), on_retry=None)` | — | exponential backoff + random jitter; retry только transient; переброс последнего исключения после исчерпания попыток |
| `RateLimiter` | `RateLimiter(rate: float, per_seconds: float = 60.0)` | token-bucket, thread-safe; `acquire(tokens=1)` блокирует до появления жетонов; поддержка контекст-менеджера |
| `RateLimits` (dataclass) | `candles_per_minute, orders_per_minute, stop_orders_per_minute` | значения T-Invest 300/100/50 |
| `TransientError`, `PermanentError` | exceptions | понятная иерархия чуть ниже `Exception` |

## 5. MOEX ISS — `moex_iss.py`

```python
class MoexIssClient:
    def __init__(self, *, config: dict | None = None, allow_http: bool = False,
                 limiter: RateLimiter | None = None): ...
```

- Base URL из config (`data_sources.moex_iss.base_url`), по умолчанию `https://iss.moex.com/iss/`.
- `allow_http=False` по умолчанию; при `True` допустим HTTP только для чтения публичных данных И только с warning-логом; для T-Invest этот флаг не существует.
- Методы (все — через retry + rate limiter + TLS):
  - `get_futures_securities() -> pd.DataFrame` — список FORTS (`SECID, SHORTNAME, ASSETCODE, ...`).
  - `get_security_specs(secid: str) -> dict` — спецификации контракта: `LOT`, `MINSTEP`, `STEPPRICE`, `INITIALMARGIN`/GO, `SHORTNAME`, `BUYSELLFEE`, `FIRST1MINCANDLEDATE` и т.п.
  - `get_candles(secid: str, start: date, end: date, interval: str = "1", board: str = "FUT") -> pd.DataFrame` — колонки `begin, open, high, low, close, volume, value`; `begin` — **UTC tz-aware**; пагинация `start` (limit из config, по умолчанию 500), жёсткий предохранитель на число страниц (`max_pages`).
  - `get_daily_history(secid: str, year: int) -> pd.DataFrame` — `TRADEDATE, OPEN, HIGH, LOW, CLOSE, VOLUME, OPENPOSITION` (OI), пагинация по месяцу/start.
  - `get_buysellfee(secid: str) -> float | None`.
- Каждый метод, наполняющий датасет, принимает опцию `write_manifest: Path | None` — при задании пишет манифест со всеми полями §8.
- URL строится по правилам ISS: `?iss.meta=off&iss.only=<block>&columns=...&start=&limit=`.
- Никаких глобальных state-переменных; каждый call идемпотентен.

## 6. T-Invest REST — `tinkoff_rest.py`

```python
class TinkoffRestClient:
    def __init__(self, *, config: dict | None = None, token: str | None = None,
                 account_id: str | None = None, limiter: RateLimiter | None = None): ...
```

- Токен: из параметра → env `TINKOFF_READONLY_TOKEN` → env `INVEST_TOKEN`; отсутствие → `PermanentError` (fail-fast). Account id: параметр → env `TINKOFF_ACCOUNT_ID`.
- Base URL из config (`data_sources.tinkoff.base_url`), по умолчанию `https://invest-public-api.tbank.ru/rest/tinkoff.public.invest.api.contract.v1.`; история — `data_sources.tinkoff.history_base_url`.
- Transport REST через `urllib`/`http.client` (без внешних зависимостей поверх stdlib) с CA-контекстом, Bearer-заголовком, rate limiter (300/100/50), retry.
- Методы (**read-only**):
  - `get_accounts() -> list[dict]` — `UsersService/GetAccounts`.
  - `get_margin_attributes(account_id: str | None = None) -> dict` — `UsersService/GetMarginAttributes`.
  - `get_instruments_futures() -> pd.DataFrame` — `InstrumentsService/Futures`.
  - `get_candles(figi: str, interval: str, from_utc, to_utc) -> pd.DataFrame` — `MarketDataService/GetCandles`; интервалы по enum (`CANDLE_INTERVAL_1_MIN`, ...); время — UTC tz-aware.
  - `get_history_year(figi: str, year: int) -> Path` — скачивание годового архива с `history_base_url` `GetHistory` (zip минутных свечей) в каталог `data/raw/tinkoff/history/<figi>/<year>/`; возвращает путь к распакованному файлу/файлам; пишет манифест.
  - `get_orderbook(figi: str, depth: int = 50) -> dict` — OrderBook.
- **Запрещено добавлять методы ордеров/стоп-заявок** (спецификация чувствительна; отдельный модуль `execution/` — позже).
- Redaction: `_request(...)` логирует только метод/путь/статус; при ошибке исключение не содержит `Authorization`.

## 7. Конфиг — `configs/data_sources.yaml`

```yaml
data_sources:
  moex_iss:
    base_url: https://iss.moex.com/iss/
    allow_http_fallback: false
    page_limit: 500
    max_pages: 200
    rate_limit_per_second: 50
    retry: { attempts: 4, base_delay_s: 0.5, max_delay_s: 8.0 }
  tinkoff:
    base_url: https://invest-public-api.tbank.ru/rest/tinkoff.public.invest.api.contract.v1.
    history_base_url: https://invest-public-api.tinkoff.ru/history-data
    rate_limits: { candles_per_minute: 300, orders_per_minute: 100, stop_orders_per_minute: 50 }
    retry: { attempts: 4, base_delay_s: 0.5, max_delay_s: 8.0 }
  manifest:
    schema_version: "1.0"
    forbid_overwrite: true
  timezone_storage: UTC
  timezone_session: Europe/Moscow
```

Поддерживать переопределение по умолчаниям; парсинг — безопасный YAML (PyYAML), без eval.

## 8. Манифест — `manifest.json`

Обязательные поля: `{source, dataset, url, params, ingest_ts_utc, rows, min_ts_utc, max_ts_utc, sha256, schema_version, git_sha}` + доп. поля по датасету. `min_ts_utc/max_ts_utc` — ISO-8601 в UTC. `sha256` — содержимого артефакта/файла (по смыслу датасета).

## 9. Тесты (только фикстуры, без сети и токенов)

- `test_transport.py`: SSL-контекст (`verify_mode == CERT_REQUIRED`), retry (transient → успех; исчерпание → исключение; 400 без retry), RateLimiter, manifest (`FileExistsError` при повторе; поля; sha256; git_sha не пуст).
- `test_moex_iss.py`: построение URL, пагинация (mock из нескольких страниц → один DF), ограничитель страниц, retry на 429/5xx (mock), парсинг candle `begin` в UTC tz-aware, отсутствие абсолютных путей.
- `test_tinkoff_rest.py`: точный REST-path метода, Bearer-заголовок, redaction (исключение не содержит токен), годовой архив URL, парсинг candles, лимиты из конфига (300/100/50).
- `test_data_adversarial.py` (T-2): граничные случаи и безопасность: 0 свечей, пустая страница → терминация, отрицательная страница, гигантский `end` перед `start`, `verify=False`/`CERT_NONE` отсутствуют в `src/` (grep), токен не печатается, манифест запрещает перезапись, превышение `max_pages`.

## 10. Критерии приёмки (цикл 1)

1. `.\scripts\run.ps1 -m pytest -q` — exit 0; тестов >= 15 (5 существующих + новые).
2. `.\scripts\run.ps1 scripts\check_env.py --strict` — exit 0 (после добавления проверки импорта `nn_robot.data` и парсинга `data_sources.yaml` в `check_env.py`).
3. `python -c "from nn_robot.data.moex_iss import MoexIssClient; from nn_robot.data.tinkoff_rest import TinkoffRestClient"` — OK.
4. Grep-проверки безопасности: в `src/`/`configs/` нет `CERT_NONE`, `verify=False`, `ssl._create_unverified_context`, абсолютных путей `C:\`.
5. Smoke у оркестратора с реальным CA + read-only токеном (не у субагентов): `get_futures_securities()` (ISS) и `get_instruments_futures()` (T-Invest) возвращают строки; манифесты пишутся.
6. Документация и config в том же коммите, что код (docs-as-code).
7. VER-тикет: 6 проверок (3 волны × 2 субагента) с доказательствами, см. шаблон `docs/templates/verification_ticket.md`.
