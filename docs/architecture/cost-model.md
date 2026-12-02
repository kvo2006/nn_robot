# Cost / slippage model (фаза 2, шаг 6)

- **Статус:** постановка к реализации (ветка `wip/phase2-costs`)
- **Цель:** перевести метки в экономику — издержки (комиссия, биржевой сбор, слиппедж) в ₽ и в R (`c_R`), фильтр tradability, стресс ×2, sizing-примитивы (0.4% риск, ГО, floor) и **golden-тест на Si**.
- **Связано:** [ADR-0010](../decisions/ADR-0010-cost-model.md), [ADR-0006](../decisions/ADR-0006-risk-budget.md), `configs/costs.yaml`, `configs/risk.yaml`, план §2.3/§8.2/§8.3, RULES §7.2.
- **Вне скоупа (шаг 7):** event-driven backtest engine, broker_sim, fills из меток, динамическое ГО, roll контрактов.

---

## 1. Границы и принципы

- Модули — **чистые функции** без I/O, сети, секретов; детерминированы; деньги в float с явными допусками в тестах (монетарные — rtol 1e-6, c_R-таблица — abs 1e-3 к числам плана).
- Один источник параметров — `configs/costs.yaml` + `configs/risk.yaml` (pydantic, дефолты == конфигам; без абсолютных путей; путь из `__file__`).
- Per-contract входы (BUYSELLFEE, дополнительный список, тир по обороту) передаются явно — модель не читает лейк; инъекция значений — забота сборщика датасета бэктеста (шаг 7).
- **Два уровня издержек (ADR-0010):**
  - `c_R_cash` — **комиссия + биржевой сбор** (без слиппеджа) — должен совпадать с числами плана §2.3 (golden).
  - `c_R` — **полный** (cash + слиппедж round-trip) — проспективный фильтр tradability.
  - Движок бэктеста добавляет к `fill_price` (уже со слиппеджем из меток) только денежную комиссию+сбор; двойного учёта слиппеджа нет.

## 2. Параметры (`configs/costs.yaml`, `configs/risk.yaml`)

- Комиссия брокера, за сторону, по дневному обороту: `0.040%` ≤ 5 млн ₽ / `0.030%` ≤ 10 млн ₽ / `0.025%` > 10 млн ₽; **дополнительный список** — `0.080%` (независимо от тира).
- **База комиссии (ADR-0018, 2026-12-02): `commission_basis: margin`** — процент берётся от **ГО** (initial margin), а не от стоимости контракта. Факт по истории операций: BR-7.26 — 6.03/6.50/6.66/6.71 ₽ за контракт за сторону = `0.0400%` от ГО (16.4–18.6 тыс. ₽ при нотионале 69–77 тыс. ₽). `commission_basis: notional` оставлен для воспроизведения фрозен-артефактов (labels V2, отчёты E1 до 2026-12-02). ГО задаётся либо явно (`margin_per_contract`, движок — из `configs/contracts.yaml::go`), либо как `notional * go_ratio` семейства (`configs/contract_families.yaml`).
- Биржевой сбор: `BUYSELLFEE` `₽/контракт/сторона` (SiZ6 = 3.81).
- Слиппедж: entry `2` bps, stop-market `10` bps (гэп-модель: open + gap_slip), tp-limit `0` bps; стресс-множитель `2.0`.
- Риск: `risk_per_trade_pct=0.40`, `margin_utilization_max_pct=35`, `min_go_buffer_x=2.5`, `max_cost_r=0.10`.
- Месячная плата 390 ₽ — в net-отчётах бэктеста (не в per-trade c_R); при отсутствии сделок = 0.

## 3. Формулы (за сторону, если не сказано иное; `contracts` по умолчанию 1)

```text
commission_side   = base_per_contract * tier_pct / 100          # base = notional (legacy) | ГО (ADR-0018); additional_list → 0.080%
exchange_side     = BUYSELLFEE * contracts                          # ₽ за сторону
slippage_round    = notional_per_contract * contracts * (entry_bps + stop_bps) / 10000   # tp = 0
total_cash_round  = 2 * commission_side * contracts + 2 * exchange_side
total_full_round  = total_cash_round + slippage_round
c_R_cash          = total_cash_round / (sl_distance_rub * contracts)
c_R               = total_full_round / (sl_distance_rub * contracts)
stress_c_R        = (total_cash_round + 2 * slippage_round) / (sl_distance_rub * contracts)   # стресс ×2 только к слиппеджу
rule_ok           = c_R <= max_cost_r                       # 0.10; false → сделка запрещена
```

- `c_R` инвариантен относительно `contracts` (все компоненты линейны по контракту) — проверяется тестом.
- `sl_distance_rub` — денежное расстояние до SL на 1 контракт (приходит из метки/стратегии: `|entry - sl| * price_multiplier` для Si = 1 ₽ за пункт).

## 4. Output-схема (`CostBreakdown`)

| Поле | Тип | Смысл |
|---|---|---|
| `commission_round_rub` | float | 2·комиссия·contracts |
| `exchange_round_rub` | float | 2·BUYSELLFEE·contracts |
| `slippage_round_rub` | float | слиппедж round-trip |
| `total_cash_round_rub` | float | cash (для golden) |
| `total_full_round_rub` | float | cash + слиппедж |
| `sl_distance_rub` | float | вход |
| `c_R_cash` / `c_R` / `stress_c_R` | float | R-относительные издержки |
| `rule_ok` | bool | `c_R <= max_cost_r` |
| `contracts` | int | вход |

Детерминизм: повторные вызовы → идентичные значения; функция не меняет состояние.

## 5. Golden-тест на Si (фикстура из плана §2.3, 2026-11-28)

Входы: `price 82525`, `broker 0.040%` (тир ≤5 млн), `BUYSELLFEE 3.81`, `contracts=1`.

| SL, % | sl_distance_rub | c_R_cash (план §2.3) | c_R full (со слиппеджем) | Решение фильтра |
|---:|---:|---:|---:|---|
| 0.5 | 412.625 | 0.178 (0.17847…) | ≈ 0.418 | запрещено |
| 1.0 | 825.25 | 0.089 (0.08923…) | ≈ 0.209 | запрещено |
| 1.5 | 1237.875 | 0.059 (0.05949…) | ≈ 0.140 | запрещено |
| 2.0 | 1650.5 | 0.044 (0.04462…) | ≈ 0.105 | запрещено (порог) |
| 3.0 | 2475.75 | 0.030 (0.02974…) | ≈ 0.070 | **разрешено** |

- `commission_side = 82525·0.0004 = 33.01`; `exchange_side = 3.81`; `total_cash_round = 2·(33.01+3.81) = 73.64`.
- `slippage_round = 82525·12/10000 = 99.03`; `total_full_round = 172.67`.
- Тест: (а) `c_R_cash` совпадает с числами плана в пределах **abs 1e-3**; (б) формула `2·(cc+ee)/sl_dist` воспроизводится с rtol 1e-9; (в) `stress_c_R` = cash + 2·slippage (проверка ×2 только к слиппеджу).
- Комиссия «Трейдер» меньшего тира (0.03/0.025%) и доп. список (0.080%) — свои золотые пары (проверка конверсии `% → ₽`).

## 6. Sizing-примитивы (0.4%, ГО, floor)

```text
risk_rub       = equity * risk_per_trade_pct / 100
contracts      = floor(risk_rub / sl_distance_rub)          # целые контракты
contracts      = 0  если risk_rub < sl_distance_rub          # 1 контракт не влезает в риск → сделки нет
equity_min     = sl_distance_rub / (risk_per_trade_pct / 100)
go_usages      = contracts * GO
go_ok          = go_usages <= margin_utilization_max_pct * equity
buffer_ok      = equity - go_usages >= min_go_buffer_x * go_usages   # свободные средства >= 2.5·ГО
```

- Сигнатуры: `contracts_for_risk(equity, sl_distance_rub, risk_per_trade_pct, go_per_contract) -> int`, `equity_min_for_contract(sl_distance_rub, risk_per_trade_pct) -> float`, `go_check(contracts, go_per_contract, equity, ...) -> (bool, reason)`.
- Golden Si: `equity_min(825.25, 0.4%) = 206312.5` ≈ план «~206 000 ₽»; `contracts(250000, 825.25) = 1`; `go_check(1, 12631.31, 250000)` ok (12 631.31 ≤ 87 500).
- Порог/причины возвращаются строго (не молчаливый 0): `contracts==0` с `reason`.

## 7. Тесты (обязательные, RULES §7.2 `costs`, `sizing`)

- `test_costs.py`:
  1. Тиры: 0.040% (≤5M), 0.030% (5M<x≤10M, граница ровно), 0.025% (>10M); доп. список 0.080%.
  2. Биржевой сбор: за сторону, `×contracts`.
  3. Слиппедж: entry/stop/tp, round-trip, гэп-модель, `stress ×2` только к слиппеджу.
  4. Golden Si §5: таблица c_R_cash ±1e-3, формула rtol 1e-9, полный c_R, stress.
  5. Правило `c_R <= 0.10`: SL 0.5/1.0/1.5/2.0 → `rule_ok=False`, SL 3.0 → True.
  6. Инвариантность по `contracts` (c_R одинаков при contracts=1..5).
  7. Детерминизм: два вызова → идентичные значения; без I/O (модуль не читает файлы при вызовах).
- `test_sizing.py`:
  1. 0.4%: `risk_rub`, `contracts = floor`, граница `risk_rub == sl_distance_rub` → 1.
  2. Floor: `risk_rub < sl_distance_rub` → 0 + reason.
  3. ГО: `go_ok` при utilization ≤35%; превышение → False + reason; буфер 2.5×ГО.
  4. Golden Si §6: `equity_min ≈ 206312.5`, `contracts(250k, 825.25)=1`, `go_ok(1,12631.31,250k)=True`.
- Полный `pytest -q` — без регрессий (старые 260 + новые зелёные).

## 8. Файлы

- `src/nn_robot/backtest/__init__.py`, `src/nn_robot/backtest/costs.py` (CostsConfig, CostModel, CostBreakdown), `src/nn_robot/backtest/sizing.py` (sizing-примитивы).
- `tests/test_costs.py`, `tests/test_sizing.py`.
- Если где-то уже есть `backtest/` — внутри `src/nn_robot/`; иначе создать пакет по плану §9 (структура: `engine, broker_sim, costs, fills, stress, reports`).

## 9. Стиль/ограничения

- Python >= 3.11, типизация публичных функций, `pathlib`, pydantic, без магических чисел (константы — из конфигов или именованные константы с `_`).
- Документация ru / код en; комментарии в коде — en.
- Без абсолютных путей и I/O в модели; без секретов; без изменения существующих модулей (`src/nn_robot/data/*`, метки, сплит).
- Не ломать старые тесты; `pytest -q` — 260 старых + новые PASS.

## 10. Команды воспроизведения

```powershell
.\scripts\run.ps1 -m pytest -q
.\scripts\run.ps1 -m pytest tests/test_costs.py tests/test_sizing.py -q
# Golden cross-check (без I/O): python -m nn_robot.backtest.costs, в README-пример из §5
```
