# Runbook: forward-сбор стакана и ленты (ADR-0022)

Ежедневный read-only сбор микроструктуры по front-контрактам 16 семейств MOEX FORTS
в окно 18:45–18:58 MSK: снапшоты стакана глубин 10/20/50 + лента сделок (GetLastTrades).
Единственный источник информации, который **нельзя дозакачать задним числом** — поэтому
сбор стартует сразу, параллельно research (не блокирует, но и не ждёт результатов W0–W2).

- **Владелец:** оркестратор (расписание), исполнитель — `scripts/collect_orderbook.py`.
- **Связано:** [ADR-0022](../decisions/ADR-0022-forward-microstructure-collection.md),
  [PLAN-20261203-goal-recovery W3](../research/PLAN-20261203-goal-recovery.md).

## 1. Предусловия

- Read-only токен в env (`.env`): `TINKOFF_READONLY_TOKEN` или `INVEST_TOKEN`. Скрипт
  никогда не логирует и не принимает токен как аргумент.
- `configs/forward_collect.yaml` и `configs/universe_v2.yaml` на месте (фамилии —
  источник правды 16 семейств).
- Все запуски — из корня проекта через `scripts/run.ps1` (RULES §5.2): TEMP/cache/venv
  внутри проекта.
- Расписание живёт у оркестратора (OS/CI job, старт в ~18:44 MSK), **не** внутри скрипта.

## 2. Запуск

```powershell
.\scripts\run.ps1 scripts\collect_orderbook.py --date today --verbose
```

Ежедневная команда одна; `--date` принимает `YYYY-MM-DD` или `today`. Полезные флаги:

- `--dry-run` — только план (без сети и записи); front-контракты не резолвятся.
- `--prune [--retention-days 180]` — после успешного дня удалить партиции старше 180 дней.
- `--no-check-calendar` — пропустить проверку торгового календаря MOEX ISS
  (только replay/backfill; в проде не использовать).

### Ожидаемый план (--dry-run, реальные конфиги)

```
n_families: 16, depths: [10,20,50], qpr: 64  (16 × (3 глубины + 1 лента))
spacing_s: 15.0  (max(interval, budget) = max(2, 60/floor(300/64)=15))
rounds: 53 за 13 минут, calls_per_60s: 256 ≤ max_quotes_min: 300
```

## 3. Бюджет API (T-Invest, 300 котировок/мин)

- `GetOrderBook` + `GetLastTrades` ходят в **quotes-корзину** (300/мин): вместо
  `get_orderbook` (orders-корзина 100/мин) коллектор использует `get_orderbook_md`
  (`src/nn_robot/data/tinkoff_rest.py:334`), добавлен `get_last_trades`
  (`tinkoff_rest.py:349`). Ордера не выставляются — стоп-лимит (50/мин) не затрагивается.
- Шаг между раундами выводится из бюджета: `qpr = n_families × (n_depths + 1)` тривиально
  кодирует лимит; `spacing = max(interval_seconds, 60/floor(max_quotes_min/qpr))` +
  jitter ±0.25 c (`QuotesBudget`, `effective_spacing`
  `src/nn_robot/data/forward_collect.py:369/408`). Плюс собственный `RateLimiter` внутри
  сессии и `retry_call` в транспорте на 429/5xx с экспоненциальным backoff
  (страховка от дробления окна).
- Трёхглубинный дизайн: 48 стаканов/раунд + 16 лент = 64 вызова; итого ~53×64 ≈ 3 400
  вызовов/день ≤ 300/мин — в лимите, но **не** в пологе «208 запросов» из ADR §6
  (там одна глубина). Медианное время раунда ~48 вызовов стакана — при рассинхроне
  T-Invest раунд может «съесть» свои 15 c; jitter + раздельный тайм-аут держат робастность.

## 4. Цикл сбора (что делает `ForwardCollector.run`)

1. Проверка торгового дня: fast-path выходные → GET `iss/calendars/trading.json?date=…`
   (публичный ISS, без токена) → `is_traded`. Нет строки/блока календаря — **fail-fast**
   (`DataError`), не угадываем.
2. Если партиция дня уже `complete` — `skipped`, без сети (`is_day_complete`).
3. Резолв front-контрактов: `resolve_front` — T-Invest `Futures`, ticker-префикс +
   min `expiration_date > дня сбора`. Недостающие колонки / нет живого контракта —
   `FrontResolutionError` (exit 2, BLOCKED). ID не выдумываются.
4. Ранд: для каждой семьи снапшоты 10/20/50 + лента `[prev_poll, now]`; каждые ~15 c.
5. После каждого раунда — crash-safe checkpoint (партиции + `manifest.json status=partial`).
6. Финал: merge существующих partial-партиций + дедуп
   (книги: `(secid, depth, captured_ts_utc, side, level)`, лента: `(secid, time_utc,
   direction, price, quantity)`) → QA-гейт → партиции + `manifest.json status=complete`.

## 5. Хранение и формат

```
data/raw/forward/<YYYY-MM-DD>/
    <TICKER>_depth10.parquet      ORDERBOOK_COLUMNS
    <TICKER>_depth20.parquet      secid, captured_ts_utc, round_index, depth,
    <TICKER>_depth50.parquet      side, level, price, quantity
    <TICKER>_trades.parquet       secid, time_utc, direction, price, quantity
    manifest.json                 status, run_id, front{asset→secid/figi},
                                  artifacts{sha256, rows, min/max ts}, qa, git_sha
```

Standalone QA-отчёт дня — `reports/orderbook-qa-<date>.json` (§6).

- Партиция по дню; ключ идемпотентности — финальный артефакт (`manifest.status == complete`).
- Retention 180 дней: `--prune` / `ForwardCollector.prune`.
- Все пути относительны к корню проекта; наружу ничего не пишется.

## 6. QA-гейт (блокирующий, до `complete`)

`check_orderbook_qa` (`forward_collect.py:422`) падает при любом из:
rows>0; нет NaN-цен; метки внутри окна (±slack 1 c); `ask ≥ bid` по уровням;
монотонность цен; ≥ `min_snapshots_per_family` (3) снапшотов на (семейство, глубина);
depth-patch консистентность (первые уровни 10/20/50 одного раунда, допуск — доля ≥0.5);
лента непустая и `trades_present_all_families` (если `require_trades: true`).
Отчёт пишется в `manifest.json → qa` **и** standalone-файл
`reports/orderbook-qa-<date>.json` (записывается и при FAIL — audit trail;
`ForwardCollector._write_qa_report`, `forward_collect.py:1093`).

**Известное ограничение:** `require_trades: true` требует ленты у каждой семьи; на
квазиликвидных днях (праздничные пятницы, тонкие MMI/PT окна) это честно падает в
`QAFailure` (exit 3), партиция остаётся `partial` — повторный запуск догрузит, НЕ
ослабив гейт вручную (разве что через YAML `qa.require_trades` документированным
решением владельца).

## 7. Коды завершения

| Код | Смысл |
|---|---|
| 0 | ok / skipped (не торговый день или уже complete) / dry-run / prune |
| 1 | ошибка конфига или выполнения |
| 2 | BLOCKED: front-резолюция или неоднозначность торгового календаря (стоп) |
| 3 | QA-гейт не пройден (партиция `partial`) |

## 8. Проверка после сбора

- `manifest.json.status == complete`, `artifacts` содержат sha256/rows/min-max ts.
- `data/raw/forward/<date>/*.parquet` открываются; `captured_ts_utc` ⊆ (15:45, 15:58) UTC.
- Детерминизм: повторный `--date <date>` возвращает `skipped(already-complete)` без сети.
- Тесты: `tests/test_forward_collect.py` (все запросы мокаются; ни одного вызова API).

## 9. Аварии и откат

- 429/5xx/TLS: `retry_call` (4 попытки, 0.5→8 c) — транзиентные повторы; финальная
  ошибка ложится в лог, частичный день остаётся `partial`.
- Падение процесса / отключение сети в окне: партиция `partial`; повторный запуск за
  тот же день merge + дедуп (без потери и дублей).
- Сбой front-резолва (например, новый контракт деплоится позже): exit 2 BLOCKED,
  день не пишется — решить вручную, не подставлять secid.
- Откат: партиция удаляется только осознанно (RULES §5.3 — архив/запись в journal).

## 10. Когда данные готовы к использованию

- Первые ~60 торговых дней (~1 000 решений со стаканом) — только экран (permutation-null,
  WFCV), не модель; ~130 дней — пригодны для обучения. Блок фич `D_*` (spread bps,
  depth imbalance, slope, OFI, VPIN-прокси, trade imbalance) — следующий шаг после сбора
  (ADR-0022 §5).
