# Runbook: Phase 0 — окружение, токены, TLS, счёт

## 1. Локальное окружение

```powershell
# Если .venv ещё нет — создать и поставить CUDA-PyTorch:
.\scripts\bootstrap.ps1

# Проверка:
.\scripts\run.ps1 scripts\check_env.py --strict
```

Фактически на 2026-11-28 локальный `.venv` создан, CUDA-PyTorch 2.14 работает, пакеты установлены. `scripts/run.ps1` держит TEMP/кэши внутри проекта и выставляет `SSL_CERT_FILE`/`REQUESTS_CA_BUNDLE`.

## 2. TLS

`configs/certs/ca_bundle.pem` = certifi + Russian Trusted Root CA + Russian Trusted Sub CA.
Источник: `https://gu-st.ru/content/lending/russian_trusted_root_ca_pem.crt` и `.../russian_trusted_sub_ca_pem.crt`.

Проверка:

```powershell
.\scripts\run.ps1 -c "import ssl,urllib.request; ctx=ssl.create_default_context(cafile='configs/certs/ca_bundle.pem'); print(urllib.request.urlopen('https://iss.moex.com/iss/engines/futures/markets/forts/securities.json?iss.meta=off&iss.only=securities&securities.columns=SECID', context=ctx, timeout=15).status)"
```

Ожидаемо: `200`. `CERT_NONE` для ордеров запрещён.

## 3. Токены

- `TINKOFF_READONLY_TOKEN`, `INVEST_TOKEN` — текущий read-only токен; только данные/исследование.
- `TINKOFF_TOKEN` — **пуст**; нужен full-access trade-токен для ордеров.
- Выпуск: Т-Инвест → Профиль → Настройки → Токены → выпустить токен с полным доступом; положить в `.env` как `TINKOFF_TOKEN`, не в чат и не в git.
- При компрометации — отозвать/перевыпустить.

## 4. Счёт и маржинальная торговля — НЕ ДЕЛАТЬ СЕЙЧАС

Это live-предпосылки, отложенные до G7+G8. Для research они не нужны: read-only токена достаточно для данных, 250 000 ₽ — только параметр sizing/universe.

API на 2026-11-28: один счёт `ACCOUNT_TYPE_TINKOFF`, `ACCOUNT_STATUS_OPEN`, `ACCOUNT_ACCESS_LEVEL_READ_ONLY`, `liquidPortfolio ≈ 23 126,89 ₽`.

Когда придёт время (после test PASS):
1. Пополнить счёт до 250 000 ₽ (или подтвердить другой счёт).
2. В приложении/терминале включить маржинальную торговлю для счёта; для срочного рынка без неё API вернёт 30051.
3. Убедиться, что тариф «Трейдер» и доступ к срочному рынку активны.
4. Выпустить full-access trade-токен.

## 5. Подтверждение

- Уровень токена: `GetAccounts` → `accessLevel`; сейчас `ACCOUNT_ACCESS_LEVEL_READ_ONLY`.
- Баланс: `GetMarginAttributes.liquidPortfolio`; сейчас 23 126,89 ₽.
- Маржа: явного флага в API нет; подтверждается попыткой `PostOrder` (1 контракт) — без включения будет 30051.
- Стоп-заявки: `PostStopOrder` + `GetStopOrders` на 1 контракте; при отказе — fallback.
- Комиссии: `OperationsService/GetOperations` после тестовой сделки; сверить брокер + биржевой сбор.

## 6. Запреты

- Не печатать токены и полный account_id.
- Не использовать `CERT_NONE` для торговли.
- Не включать live до G7+G8.
