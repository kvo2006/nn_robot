# STATE — текущее состояние проекта

Обновляется **после каждой задачи**. Это первое, что читает оркестратор в новой сессии, чтобы не перечитывать репозиторий.

- **Дата:** 2026-11-28
- **Фаза:** 1 — data ingest (адаптеры готовы, прошли VER-20261128-002 6 PASS; legacy ingest/universe/quality — следующий шаг)
- **Модель:** **нет**. Ни одна нейросеть не обучена, данных/меток/бэктеста пока нет.
- **Живая торговля:** запрещена
- **Владелец:** пользователь (kvo2006), исполнитель — opencode + субагенты

## 1. Цель и рамки (кратко)

- Фьючерсы MOEX FORTS через Т-Инвестиции, тариф «Трейдер».
- <= 10 новых сделок/мес; калиброванная `P(TP раньше SL) >= 0.70` (95% Wilson LB >= 0.60); >= 9% за квартал; месячная просадка не ниже -3%.
- Каждая сделка: SL по рынку + TP.
- Сплит: train / validation / test; **validation <= 15%**, **test <= 15%**; по умолчанию 70/15/15; test — последний непрерывный отрезок, используется один раз; после успеха артефакт запускается без дообучения.
- Ансамбль нейросетей + GBDT-бейзлайны + мета-модель + калибровка + conformal-отказ.

## 2. Что уже сделано

- [x] Изучены предметная область, T-Invest API, тарифы, MOEX ISS.
- [x] Проверены GPU/CUDA, Python, пакеты, RAM/CPU, диски.
- [x] Проверен доступ к MOEX ISS (HTTP fallback), минутные свечи на проверенных контрактах 2019–2026, история, спецификации фьючерсов.
- [x] Зафиксированы комиссии «Трейдер» и биржевые сборы.
- [x] Создан каркас проекта, конфиги, README, ADR, шаблоны.
- [x] Создан план и правила (см. ссылки).
- [x] Зафиксирован сплит 70/15/15 и добавлен `tests/test_validation_split.py`.
- [x] Добавлены `scripts/check_env.py`, `scripts/run.ps1`, `scripts/bootstrap.ps1`; GPU и split проверены.
- [x] Открыт verification-тикет [VER-20261128-001](verification/VER-20261128-001-bootstrap.md), статус PENDING (6 проверок).
- [x] Проведён аудит плана: исправлены Wilson LB (0.60), expectancy (0.75R), fit на train+val, время решения 18:55, квалификация sandbox/2019.
- [x] Git-workflow добавлен в план/правила: commit + push после каждой задачи/вехи, WIP-ветки, запрет секретов; первый commit `bfa48f0` запушен.
- [x] Добавлены `AGENTS.md` (opencode) и `opencode.jsonc` с instructions.
- [x] Локальный `.venv` создан; CUDA-PyTorch 2.14, пакеты установлены; `requirements.lock.txt` сгенерирован.
- [x] Cоздан `.env` (gitignored), account_id записан; CA-bundle Минцифры собран; REST проверен с `verify=True`.
- [x] Токен проверен: read-only, `ACCOUNT_ACCESS_LEVEL_READ_ONLY`; полный доступ отсутствует.
- [x] **Цикл 1 завершён: data-адаптеры** (`src/nn_robot/data/`: transport, moex_iss, tinkoff_rest), `configs/data_sources.yaml`, `check_env.py` блок data_modules; тесты (115 passed); спецификация `docs/architecture/data-ingest.md`; verification [VER-20261128-002](verification/VER-20261128-002-data-adapters.md) — **6 PASS** (A1-F..A6-F), заморожено `0a9d2b6`, merged в main.
- [x] Smoke (read-only токен + CA): ISS listing 536, specs SiZ6 28 ключей, buysellfee 3.81 ₽, candles SiZ6 tz-UTC, daily 230; T-Invest futures 608, accounts, margin — все PASS.
- [ ] **Безопасность:** read-only токен случайно попал в вывод сессии — отозвать/перевыпустить.
- [ ] Full-access trade-токен (текущий read-only), пополнение до 250 000 ₽, маржинальная торговля, sandbox.
- [ ] Проверка стоп-заявок на боевом контуре 1 контрактом.
- [ ] **Первый ingest истории (2019–2026, чанкование окон) + universe-снимок + data quality report** (cycle 2, шаг B плана).

## 3. Проверенные факты

| Факт | Значение | Источник |
|---|---|---|
| GPU | RTX 5060 Ti, 16 ГБ, sm_120, bf16 | `nvidia-smi`, torch |
| RAM / CPU | 63 ГБ / Ryzen 5 7600X, 6C/12T | Win32_ComputerSystem |
| Python (venv) | 3.14.7, torch 2.14.0+cu132 | явный запуск venv python |
| Активный venv | `D:/Projects/nn_robot/.venv` — локальный | `check_env.py` |
| Транспорт T-Invest | REST `invest-public-api.tbank.ru/rest/...`; SDK на Python 3.14 не работает | ADR-0007 |
| TLS | `configs/certs/ca_bundle.pem`; MOEX/REST verify=True OK | `verified_probe.py` |
| Токен | read-only (`ACCOUNT_ACCESS_LEVEL_READ_ONLY`) | `UsersService/GetAccounts` |
| Счёт | один `ACCOUNT_TYPE_TINKOFF`, OPEN; `liquidPortfolio 23 126,89 ₽` | `GetMarginAttributes` |
| Счёт (план) | 250 000 ₽ | владелец |
| Lock | `requirements.lock.txt`, 78 строк | `pip freeze` |
| Git | `main`, первый commit `bfa48f0` в `origin/main` | `git log`, `git ls-remote` |
| TLS REST | `tinkoff_rest=OK`, MOEX `https=OK` | `check_env.py` |
| Комиссия «Трейдер», фьючерсы | 0,040% / 0,030% / 0,025% за сторону по дневному обороту; 0,080% доп. список | PDF тарифа от 18.11.2026 |
| Обслуживание «Трейдер» | 0 или 390 ₽/мес (0 при отсутствии сделок) | help.tbank.ru |
| T-Invest лимиты | котировки 300/мин, ордера 100/мин, стоп-ордера 50/мин | investAPI/limits |
| История T-Invest | архив минутных свечей по 1 году за запрос | investAPI/head-marketdata |
| Sandbox | стоп-заявок в `SandboxService` нет | investAPI/sandbox |
| ISS TLS | с CA-bundle HTTPS 200 (без bundle — ошибка цепочки) | verified probe |
| ISS история | минутные свечи с 2019 на проверенных контрактах, пагинация `start` | ISS candles/history |
| Si-12.26 | цена 82 525 ₽, ГО 12 631,31 ₽, шаг 1 ₽, сбор 3,81 ₽/контракт | ISS securities |

## 4. Открытые вопросы / блокеры

### Текущие блокеры research (Phase 1–4)

1. **Данные:** адаптеры готовы (VER-20261128-002 6 PASS), но НЕТ ingest истории (2019–2026), universe-снимка и data quality report.
2. **Метки/бэктест:** не реализованы triple-barrier, cost model и event-driven backtest.
3. **Модели:** нет baseline-моделей, purged CV и обучения; нейросети ещё не начинали.
4. **Качество ISS:** проверить `first_1min_candle_date`, пропуски, аукционы, выходные, вечные фьючерсы (в data quality).
5. **Комиссии:** подтвердить, включены ли биржевые сборы в брокерскую комиссию.
6. **Налоги:** НДФЛ с финансового результата; включить в net-цель после консультации.

### Открытые LOW data-адаптеров (трекер cycle 2, не блокируют)

- `ssl.SSLError` ретраится как Transient (лучше Permanent); bucket capacity==rate → burst до 2×; битый zip остаётся на диске при DataError; absolute data_root допустим конфигом (не активирован); candles не фильтруются [start,end] на клиенте.
- Требование cycle 2: при загрузке истории **чанковать окна** (PageLimitError — не resume, а признак перебора окна).

### Live-предпосылки (отложены до G7+G8, сейчас НЕ нужны)

- Пополнение до 250 000 ₽ — это **параметр планирования** для universe/sizing, а не требование пополнить счёт сейчас.
- Full-access trade-токен, маржинальная торговля, sandbox-счёт, проверка стоп-заявок 1 контрактом — только после PASS test.
- Текущий read-only токен достаточен для данных; TLS уже решён через CA-bundle.
- Read-only токен был случайно выведен; отозвать/перевыпустить можно позже, это не блокирует research.

## 5. Следующие 10 действий

1. ✅ ~~Написать `src/nn_robot/data/tinkoff_rest.py` + smoke~~ — готово (VER-20261128-002 6 PASS).
2. ✅ ~~Написать `src/nn_robot/data/moex_iss.py` + smoke~~ — готово.
3. Реализовать цикл 2 (шаг B): ingest истории 2019–2026 (ISS candles/daily/history, чанкование окон) с манифестами + скрипт `scripts/ingest.py`; test >= 100 сделок учтём на бэктесте.
4. Собрать universe-снимок и отчёт по ликвидности/ГО/комиссиям (250 тыс. — только параметр sizing) + data quality report; подписать G1/G2.
5. Реализовать triple-barrier labeling + unit-тесты на отсутствие утечек.
6. Реализовать cost/slippage model и golden-тест на Si.
7. Реализовать event-driven backtest + baseline (always-long, momentum, GBDT).
8. Обучить baseline на GPU, purged CV; только потом TCN/Transformer.
9. (VER-20261128-001 bootstrap всё ещё не закрыт; VER-20261128-002 закрыт 6 PASS.)
10. Live-предпосылки (токен/деньги/маржа) — только после G7.

## 6. Принятые решения

- [ADR-0001](decisions/ADR-0001-data-sources.md) — T-Invest для исполнения, ISS + T-Invest для истории, HTTP fallback для ISS.
- [ADR-0002](decisions/ADR-0002-labeling.md) — triple-barrier + meta-labeling; 70% = P(TP раньше SL).
- [ADR-0003](decisions/ADR-0003-split-and-deploy.md) — 70/15/15, test один раз, немедленный запуск принятого артефакта.
- [ADR-0004](decisions/ADR-0004-verification.md) — 3 волны × 2 субагента, контекст-экономия.
- [ADR-0005](decisions/ADR-0005-project-local-runtime.md) — все скрипты, логи, кэши и venv внутри проекта.
- [ADR-0006](decisions/ADR-0006-risk-budget.md) — риск 0,4%/сделка, R:R >= 1,7, kill-switch.
- [ADR-0007](decisions/ADR-0007-tinkoff-transport-and-tls.md) — REST вместо SDK, проверенный TLS/CA, read-only/trade токены.

## 7. Ссылки

- [План](PROJECT_PLAN.md)
- [Правила](RULES.md)
- [Индекс документации](README.md)
- [Шаблоны](templates/)
- [Журнал](journal/)
