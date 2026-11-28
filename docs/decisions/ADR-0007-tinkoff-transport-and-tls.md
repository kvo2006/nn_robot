# ADR-0007: T-Invest REST, проверенный TLS, раздельные read-only/trade токены

- **Статус:** принято
- **Дата:** 2026-11-28
- **Контекст:** официальный `tinkoff-investments` SDK не импортируется на Python 3.14 (`TypeError: Metaclasses with custom tp_new are not supported` в protobuf `_upb`). REST-шлюз работает. Сертификат `*.tbank.ru` выпущен Russian Trusted Sub CA; корневой CA Минцифры отсутствует в Windows/Python, поэтому `verify=True` падает с `CERTIFICATE_VERIFY_FAILED`. Текущий токен — read-only; API показывает один счёт `ACCOUNT_ACCESS_LEVEL_READ_ONLY` и `liquidPortfolio ≈ 23 126,89 ₽`.
- **Решение:**
  1. **Транспорт:** основной — REST `https://invest-public-api.tbank.ru/rest/tinkoff.public.invest.api.contract.v1.<Service>/<Method>`, Bearer, JSON. История — `https://invest-public-api.tinkoff.ru/history-data`. gRPC/SDK — опционально только на Python 3.11.
  2. **TLS:** проектный `configs/certs/ca_bundle.pem` = certifi + Russian Trusted Root CA + Russian Trusted Sub CA. Все REST-запросы — `verify=True`; `CERT_NONE` для торговых запросов запрещён.
  3. **Токены:** read-only (`TINKOFF_READONLY_TOKEN`, `INVEST_TOKEN`) — только исследование/данные; full-access (`TINKOFF_TOKEN`) — только execution-процесс. Значения не печатать, не логировать, не коммитить.
  4. **Капитал:** планируемый 250 000 ₽; фактический `liquidPortfolio` брать из API перед sizing. При 23 126,89 ₽ tradable universe пуст (1 контракт Si требует ~206 тыс. ₽ при SL 1%).
- **Последствия:** live невозможен без full-access токена, пополнения до 250 тыс., включения маржинальной торговли и live smoke 1 контрактом. SDK-путь не считается основным; код не должен импортировать `tinkoff.invest` по умолчанию.
- **Альтернативы:** SDK на Python 3.11 (возможен, но отдельное окружение); `CERT_NONE` (отклонено — MITM); HTTP (отклонено).
