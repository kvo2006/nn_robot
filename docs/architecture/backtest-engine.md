# Event-driven backtest engine (фаза 2, шаг 7)

- **Статус:** черновик спецификации, реализация — фаза 2 (шаг 7 плана). Принятые решения — [ADR-0011](../decisions/ADR-0011-backtest-engine.md), [ADR-0010](../decisions/ADR-0010-cost-model.md), план §8.2/§8.3/§9.1, `configs/costs.yaml`, `configs/risk.yaml`, `configs/backtest.yaml`, `configs/contracts.yaml`.
- **Цель:** честный event-driven бэктест, который потребляет замороженный набор меток (эталон `RUN-20261128-211210-3fe426b/long`, 2 575 146) как **ground-truth fills**, добавляет к филлам только денежные издержки (ADR-0010), применяет sizing (0.4% риск, ГО, floor) и портфельные ограничения (1 позиция на контракт, ≤1 на кластер, ≤3 всего), считает метрики плана §8.3, стресс (cost ×1.5/×2) и отчёт для G2.
- **Вне скоупа (шаги 7b–8):** признаки, GBDT/logistic, обучение, purged CV, meta-labeler, PBO/CPCV, execution-адаптеры и runbooks. Здесь — только детерминированные бейзлайны и честная машинерия бэктеста.

---

## 1. Границы и принципы

- Модули — **чистые функции** без I/O/сети/секретов (кроме `scripts/backtest.py` и загрузчиков конфигов); детерминированы; seed задаётся (для random-контролей).
- **Метки как ground-truth fills:** метка строки `(t0, side)` уже содержит `entry, sl, tp, fill_price, r_multiple, barrier, is_timeout, gap_sl` (схема labeling.md §7). Движок **не пересчитывает** барьеры и не трогает `fill_price` — он выбирает подмножество решений политикой и оценивает исход из метки. Это гарантирует согласованность с замороженными метками (один код, train/serve-скев невозможен).
- **Издержки (ADR-0010):** `fill_price` и `r_multiple` уже включают слиппедж (entry 2 bps, гэп 10 bps). Движок добавляет к каждой сделке **только cash** (комиссия + биржевой сбор) через `CostModel(…).breakdown(…).total_cash_round_rub`. Двойного учёта слиппеджа нет.
- **Точная экономика через c_R:** `net_R = r_multiple − c_R_cash`, где `c_R_cash = cash_round_rub / (sl_distance_rub · contracts)`. Тогда `P&L_net_rub = net_R · sl_distance_rub · contracts`.
- Всё внутри `d:\Projects\nn_robot`; pydantic/YAML; без магических чисел; пути из `__file__`.

## 2. Входные данные

### 2.1. Метки (эталон, read-only)

- `data/processed/labels/RUN-20261128-211210-3fe426b/long/*.parquet` (по контракту), колонки по labeling.md §7 + `atr_na`:
  `secid, t0, t1, side, entry, sl, tp, y, barrier, is_timeout, gap_sl, atr_pct, fill_price, r_multiple, atr_na`.
- `manifest.json` (sha256, counts, config-labeling).
- Движок принимает **объединённый DataFrame** со схемой §7 (порядок — глобальный по `t0`).

### 2.2. Параметры контрактов (`configs/contracts.yaml`, checked-in)

Период — 6 tradable-контрактов, эталон RUN-20261128-211210-3fe426b:

| secid | money_per_point (₽/пункт/контракт) | cluster | additional_list | BUYSELLFEE (₽/сторона) | GO (₽) |
|---|---|---|---|---|---|
| SiZ6 | 1.0 | currency | false | 3.81 | 12631.31 |
| SRZ6 | 1.0 | stock | false | 5.70 | 5049.09 |
| GZZ6 | 1.0 | stock | false | 2.02 | 1788.86 |
| IMOEXF | 10.0 | index | false | 1.55 | 2351.34 |
| CNYRUBF | 1000.0 | currency | false | 0.57 | 993.88 |
| USDRUBF | 1000.0 | currency | false | 3.79 | 12365.57 |

- `money_per_point = STEPPRICE / MINSTEP` из `securities.parquet` того же RUN. Проверено для tradable-6: Si/SR/GZ → 1.0, IMOEXF → 10.0, CNYRUBF/USDRUBF → 1000.0; `notional_rub = entry_points · money_per_point`, `sl_distance_rub = |entry − sl| · money_per_point` (план §2.3: Si шаг 1 ₽ → golden сходится).
- `BUYSELLFEE`/`GO` — из замороженного снимка universe/securities (для воспроизводимости продублированы в конфиге; источник указан в комментарии).
- LOW (трекер, шаг 8): автоматический вывод `money_per_point` из securities для всего спектра (здесь — проверен только tradable-6).

### 2.3. Конфиги

- `configs/backtest.yaml` — параметры движка (ниже §11).
- `configs/risk.yaml` — equity 250 000, риск 0.40%, ГО ≤35%, буфер ≥2.5×, ≤3 позиции, ≤1 на кластер, `max_cost_r=0.10`.
- `configs/costs.yaml` — тиры 0.040/0.030/0.025%, доп. список 0.080%, слиппедж 2/10/0 bps, stress ×2.

## 3. Модель денег и сделки

Для исполненной сделки (1 контракт = 1 лот по контракту):

```text
money_per_point      = contracts.yaml
notional_rub         = entry × money_per_point
sl_distance_rub      = |entry − sl| × money_per_point
risk_rub             = equity × risk_per_trade_pct / 100          # sizing.py
contracts            = floor(risk_rub / sl_distance_rub)           # 0 → сделки нет (reason)
costs                = CostModel(notional_rub, daily_turnover_rub, BUYSELLFEE, additional_list).breakdown(
                             notional=notional_rub, sl_distance_rub=sl_distance_rub, contracts=contracts)
rule_ok              = costs.c_R <= max_cost_r                     # иначе сделки нет (фильтр tradability)
gross_rub            = r_multiple × sl_distance_rub × contracts    # уже со слиппеджем метки
cash_rub             = costs.total_cash_round_rub                  # только комиссия+сбор (ADR-0010)
net_rub              = gross_rub − cash_rub
net_R                = r_multiple − costs.c_R_cash                 # R-относительный результат
```

- **Пропуск сделки** строго с причиной: `contracts == 0` (риск не влезает), `rule_ok == False` (издержки > 10% 1R), нарушение портфельных лимитов, нет `D_ref`/`atr_na` (в метках уже отфильтровано).
- ГО/буфер: `go_check(contracts, GO, equity)` из `sizing.py` — при нарушении сделка **пропускается** (не дробим, не увеличиваем риск), причина фиксируется.
- `daily_turnover_rub` для тира — параметр бэктеста (research-значение или из лейка); по умолчанию `5_000_000` (тир №1, консервативно для всех контрактов пока нет фактических оборотов позиции).

## 4. Политики решений (бейзлайны)

План §5.3: основное решение 1 раз в день в **18:55 MSK** (= 15:55 UTC), горизонт 1–3 дня.

- **Старший общий канал принятия**: для каждого контракта и торгового дня выбрать **один** барьер-кандидат — бар с `t0` ближайшим к 15:55 UTC в окне [15:45, 16:05] UTC; если точного нет — ближайший к 15:55 в окне; если в окне нет ни одного — день пропускается. (Детерминировано, без RNG.)
- **always-long**: все отобранные дневные кандидаты стороны `side=+1`.
- **momentum**: сигнал по **point-in-time** дневным close **строго до дня `t0`** (previous close, не текущий день): `mom = C_{D−1} / C_{D−1−K} − 1`, вход, если `mom ≥ threshold` (для long). `K` и `threshold` — из backtest.yaml. Данные подаются в чистую функцию (CLI читает daily parquet этом контракте).
- **random_entries (контроль удачи, план §7.1/§8.5)**: выбранная доля `fraction` отобранных дневных кандидатов детерминированным RNG (seed из конфига); повтор на 5 сидах → среднее/CI. Служит контролем против «синхронности с гэпами».
- **none** (модельные сигналы, шаг 8): политика принимает внешний массив решений `(t0, side, score)` — движок не отличается.

Каждая политика — произведение **масок на строках label-таблицы** (чистая функция) → движок.

## 5. Event loop и портфельные ограничения

- Кандидаты сканируются в порядке глобального `t0`. Для каждого кандидата:
  1. позиция по этому контракту уже открыта (`t1` предыдущей > `t0`) → **skip** (одна позиция на контракт во времени);
  2. в кластере контракта уже есть открытая позиция → **skip** (≤1 на кластер);
  3. число открытых позиций == max_concurrent (3) → **skip**;
  4. sizing/rule_ok/ГО см. §3 → иначе skip с причиной;
  5. иначе — открыть: `entry_time=next бар после t0` (= моменту входа; по метке уже зафиксировано), `close_time=t1`, `contracts`, `cost_cash`, `net_R`, `net_rub`, `segment`.
- Закрытие — автоматически по метке (`t1`); SL/TP-ордера на бэктесте не эмулируются (шаг execution — фаза 4).
- Equity-ledger: дефолт **constant** (equity = `account_equity_rub`, без компаундинга; research-режим `compound` — опционально, с пометкой, что компаундинг в бэктесте усиливает шум). Размер сделки в R не зависит от уверенности (план §9.1: уверенность влияет только на отбор).
- Детерминизм: тот же вход → байт-в-байт тот же trade-book и метрики (без RNG, кроме явных seed-контролей).

## 6. Метрики (план §8.3)

Период — по всем исполненным сделкам и по сегментам train/validation/test:

| Метрика | Определение |
|---|---|
| n_trades | число исполненных сделок |
| hit_rate | mean(y) по исполненным (TP-раньше-SL; таймаут = y=0) |
| wilson_lb_95 | нижняя граница 95% Wilson CI для hit_rate |
| gross_profit / gross_loss | суммарный net_rub > 0 / < 0 по модулю |
| profit_factor_net | gross_profit / gross_loss (net) |
| expectancy_r | mean(net_R) |
| trades_per_month | n_trades / (месяцев в диапазоне t0..t1 ужесточённого периода) |
| max_monthly_dd_pct | min(сумм net_rub по месяцам) / equity × 100 |
| sharpe / sortino | годовые по последнему дневному equity (для step-7 — информативно; daily P&L маркируется `t1`) |
| cost_sensitivity | PF_net при cost_multiplier ∈ {1.0, 1.5, 2.0} (см. §7) |

- **Wilson 95% LB** (уже есть эталон): для `n=100, k=70` LB ≈ 0.6041 (validation.yaml §acceptance). Формула стандартная: `p̂ = k/n`; `z=1.96`; `LB = (p̂ + z²/2n − z·sqrt(p̂(1−p̂)/n + z²/4n²)) / (1 + z²/n)`.
- Метрики всех сегментов всегда в отчёте; вердикт по критериям — только в соответствии с планом (port G7), движок не «выбирает лучший срез».
- raw-метрики (до издержек) тоже в отчёте: `hit_rate_raw = hit_rate` (не зависит), `PF_raw`, `expectancy_r_raw` (= mean(r_multiple)) — для cost-sensitivity честности.

## 7. Стресс (план §8.4, лёгкий срез шага 7)

- **cost sensitivity**: повтор прогона с `CostModel(…, stress_multiplier)` и с `cost_multiplier ∈ {1.5, 2.0}` на cash (замена `cash_rub` → `cash_rub × m`); отчёт: PF_net(m), hit не меняется (исход уже в метке), trades могут меняться только через c_R-фильтр (если включён ре-фильтр с multiplier — по умолчанию НЕ пересчитываем, только НЕТ trades не меняются).
  - Финальная семантика: **исход (barrier, r_multiple, fill) — фиксирован меткой**; стресс меняет только экономику (cash). Это не нарушает event-loop и не вносит утечек.
- Стресс-масштабирование реализовано ровно в одном месте: `stress.cost_sensitivity` (отчёты). Конфиг-флаг движка `cash_multiplier` (`BacktestConfig`) — research-канал для прогонов «дешёвый/дорогой» ровно так же умножает cash в движке; **их не комбинировать** (композиция удвоила бы издержки). CLI использует `cash_multiplier=1.0` (дефолт) и никогда не совмещает оба канала.
- **slippage sensitivity (информативно)**: если в будущем метки пересчитаются со stress-слиппеджем — отдельный прогон; в шаге 7 — только cash-стресс (ADR-0010).

## 8. Отчёт

- Machine: `reports/backtest/<RUN>/<side>/<baseline>.json` — конфиг+seed+git-sha, counts по причинам skip, trade-book (компактно), метрики (overall + train/val/test + raw), stress-PF, версии модулей.
- Human: `reports/backtest/<RUN>/<side>/<baseline>.md` — таблицы.
- `run.json`/манифест: входные sha256 (labels manifest), contracts.yaml/sha, backtest.yaml/sha, git sha, seed.
- Skip-причины: таблица `{reason: count}` — обязательна (нельзя молча дропать сделки).
- Секреты/абс. пути запрещены.

## 9. Golden-тест (эталонная арифметика)

Синтетическая фикстура на Si-экономике (price 82 525, money_per_point=1, тир №1 0.040%, BUYSELLFEE 3.81, equity 250 000):

- `commission_side=33.01`, `exchange_side=3.81`, `cash_round=73.64`, `c_R_cash(1%)=73.64/825.25=0.089233565…`
- Три сделки (sl_dist=825.25 pts → sl_distance_rub=825.25, contracts=floor(1000/825.25)=1):
  - A: r_multiple=+1.70 (TP) → net_R = 1.70 − 0.089233; net_rub = (1.70−0.089233)·825.25 ≈ 1329.28
  - B: r_multiple=−1.00 (SL) → net_R = −1.089233; net_rub ≈ −898.89
  - C: r_multiple=0.00 (timeout, fill=entry) → net_R = −0.089233; net_rub ≈ −73.64
- Итог: n=3, hit=1/3, PF_net = 1329.28/(898.89+73.64) ≈ 1.3668, expectancy_R = (1.70−1.00+0)/3 − 0.089233 ≈ 0.1441.
- **Инвариант торгового уровня:** результат сделки НЕ содержит слиппеджа дважды: заменить cash на cash+99.03 → PF меняется (это была бы ошибка double-count; тест-негатив).
- Wilson LB(100,70) ≈ 0.6041 — отдельный тест функции.

## 10. Обязательные тесты (RULES §7.2 + инварианты шага 7)

- `test_engine.py`: golden из §9; пропуски с причинами (contracts=0, rule_ok=False, cluster/позиция занята, max_positions); net_R = r_multiple − c_R_cash; P&L; equity constant/compound; детерминизм; **no-lookahead**: добавление шока по данным после t1 не меняет trade-book; выбор дневного кандидата 18:55 детерминирован.
- `test_metrics.py`: hit/Wilson(100,70)≈0.6041; PF; expectancy; monthly DD; segment-маски (доли ≤15%, хронология) — на фикстуре.
- `test_baselines.py`: always_long — отбирает ровно 1 кандидата/контракт/день; momentum — point-in-time (сигнал НЕ использует текущий день; сдвиг на 1 день подтверждён); random_entries — детерминирован (seed), совпадает по сидам.
- `test_stress.py`: cost ×2 → PF_net снижается, hit не меняется; результаты воспроизводимы.
- `test_reports.py`: JSON-схема, все сегменты, skip-причины, sha-поля.
- Полный `pytest -q` — старые 314 зелёные + новые.

## 11. configs/backtest.yaml (схема)

```yaml
backtest:
  equity_rub: 250000            # == risk.yaml account_equity_rub (assert)
  equity_mode: constant         # constant | compound (compound — research)
  risk_per_trade_pct: 0.40      # == risk.yaml (assert)
  daily_turnover_rub: 5000000   # тир 0.040% (консервативно)
  decision:
    time_utc: "15:55"
    window_utc_min: ["15:45", "16:05"]
  constraints:
    one_position_per_contract: true
    one_per_cluster: true
    max_concurrent_positions: 3   # == risk.yaml (assert)
  baselines:
    always_long: true
    momentum: {lookback_trading_days: 5, threshold: 0.0}
    random_entries: {fraction: 0.10, seeds: [0, 1, 2, 3, 4]}
  stress:
    cost_multipliers: [1.0, 1.5, 2.0]
  output_dir: reports/backtest   # относительный от корня проекта
```

## 12. Файлы

- `src/nn_robot/backtest/{engine,broker_sim,fills,metrics,stress,reports,baselines}.py` (+ правки `__init__.py` экспортирует public API).
- `tests/test_{engine,metrics,baselines,stress,reports}.py`.
- `configs/backtest.yaml`, `configs/contracts.yaml`.
- `scripts/backtest.py` — CLI-прогон по эталону (эталонный RUN, side=long, все бейзлайны), манифест + sha.
- Dark: не менять `src/nn_robot/data/*`, `costs.py`, `sizing.py`, существующие тесты.

## 13. Команды воспроизведения

```powershell
.\scripts\run.ps1 -m pytest -q
.\scripts\run.ps1 -m pytest tests/test_engine.py tests/test_metrics.py tests/test_baselines.py tests/test_stress.py tests/test_reports.py -q
.\scripts\run.ps1 scripts\backtest.py --run-id RUN-20261128-211210-3fe426b --side long
```

## 14. Находки/ограничения (фиксируются в STATE/тикет, НЕ «чинятся» в шаге 7)

1. **Sizing при 250k старит книгу:** при SL ≈ 2·ATR (k_sl=2) `sl_distance_rub` для Si/SR/USD ≈ 1100–2300 ₽ > risk_rub=1000 → `contracts=0`. Реально торгуют GZZ6 (≈1 контракт), IMOEXF, CNYRUBF. План-премиса «250k → 1 Si» справедлива только при SL≈1% (equity_min≈206k); при SL≈2.4% нужно ≈ 500k+. Это материал для решения владельца (капитал vs k_sl/H) — отдельно, не блокирует G2.
2. **Trades/month при дневном решении и H=3** ≈ 1 позиция на контракт за ~3 дня и 3 торгующих контракта → ~1–3 сделки/мес < целевых 6–10. Цель 6–10 достигается meta-labeling на большом пуле кандидатов (шаг 8+), а не always-long.
3. **Проверка кластеров:** CNYRUBF/USDRUBF/SiZ6 все в `currency` → кластерный лимит сильно снижает валютную экспозицию (это честно и ожидаемо).
4. LOW-трекер (шаг 8): auto `money_per_point` из securities; momentum с консервативным временным сдвигом (квант по дню); компаундинг; календарные гэпы на праздниках.
