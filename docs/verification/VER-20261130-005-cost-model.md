# VER-20261130-005 — cost/slippage model + sizing (фаза 2, шаг 6)

- **Артефакт:** `src/nn_robot/backtest/{__init__,costs,sizing}.py`, `tests/test_{costs,sizing}.py`, спека `docs/architecture/cost-model.md`, `docs/decisions/ADR-0010-cost-model.md`; golden reveal — Si 82 525 ₽, круг 73.64 ₽, c_R-таблица §2.3
- **Git SHA (freeze):** `66c9971` + фиксы `5974ac9`/`4724308` (ветка `wip/phase2-costs`, от `main` `42b021a`)
- **Автор (не проверяет):** T-6a (costs), T-6b (sizing) — субагенты-имплементаторы; интеграция/спека/ADR — оркестратор opencode
- **Оркестратор:** opencode
- **Критерии приёмки:** [cost-model.md](../architecture/cost-model.md) (полный контракт, §3 формулы, §4 схема, §5 golden Si, §6 sizing, §7 тесты), [ADR-0010](../decisions/ADR-0010-cost-model.md), `configs/{costs,risk}.yaml`, план §2.3/§8.2/§8.3
- **Пакет контекста:** спека §1–§10; конфиги costs/risk; ADR-0010; golden-таблица §5; существующий стиль `src/nn_robot/data/{labels,split}.py` (не обязательно, но разрешено для справки)
- **Статус:** **ЗАКРЫТ — 6/6 PASS (2026-11-30)**: freeze `66c9971` + фиксы `5974ac9` (MED max_cost_r/tier_pct) и `4724308` (MED input guards); merged в `main`

## Заметки оркестратора (2026-11-30)

- **Реализация:** T-6a `costs.py` (CostsConfig/CostBreakdown/CostModel; чистые функции, без I/O, детерминизм; инвариантность c_R по контрактам) + `test_costs.py` 29 passed; T-6b `sizing.py` (SizingConfig/SizingResult, risk_rub, contracts_for_risk с floor+reason, equity_min_for_contract, go_check с util+буфер, size_position) + `test_sizing.py` 20 passed.
- **Golden (независимый кросс-чек оркестратора через установленный модуль):** cash_round=73.64, slippage=99.03, full=172.67; cR_cash SL1%=0.0892, SL3%=0.0297; stress=0.1097; rule_ok: SL1% → False, SL3% → True; инвариантность contracts 1==3; sizing: risk_rub(250k)=1000, contracts=1, equity_min=206312.5, go_check(1,12631.31,250k)=(True,None). Совпадает с планом §2.3 и спекой §5/§6.
- **Полный pytest: 309 passed exit 0** (260 старых + 49 новых).
- **Решение для верификаторов:** `c_R_cash` (комиссия+сбор) должен совпадать с числами плана §2.3 в tendancy абс 1e-3; полный `c_R` со слиппеджем (12 bps round-trip) — проспективный фильтр `≤0.10` → для Si SL≥3%. Агрегация консервативная (ADR-0010), Q5 (сборы в комиссии) НЕ подтверждён.
- **Freeze:** `66c9971` (реализация + тесты + тикет); тикет обновлён после коммита.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля | **PASS** | [A1-reproducer.md](../../logs/verification/VER-20261130-005/A1-reproducer.md): 309 passed exit 0; ручная математика (тиры 5M/10M, комиссия 33.01, круг 73.64, c_R-таблица, stress, инвариантность, sizing) сходится с модулем; from_yaml()==costs.yaml/risk.yaml |
| A2 | Ревью кода/логики против спецификации | **PASS** (с MED) | [A2-code-review.md](../../logs/verification/VER-20261130-005/A2-code-review.md): формулы §3/§6 точны; golden не подогнаны; 49+309 passed; **MED-эскалации**: (а) max_cost_r не читался из risk.yaml → silent-дрейф; (б) tier_pct(NaN)→0.025 неконсервативно. Фиксы `5974ac9` |

## Волна 2 — данные и статистика (после волны 1)

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Экономика: тиры, двойной учёт, консистентность | **PASS** | [A3-economics.md](../../logs/verification/VER-20261130-005/A3-economics.md): 7/7 — тариф §2.3 воспроизводится, двойного счёта нет (ADR-0010), конфиги согласованы (costs/risk/labels), golden Si, доп. список «вдвое»; LOW-заметки → трекер |
| A4 | Численные инварианты: golden-инвариантность, stress | **PASS** (с MED) | [A4-statistician.md](../../logs/verification/VER-20261130-005/A4-statistician.md): c_R_cash=2·(33.01+3.81)/sl_dist (rtol 1e-9), инвариантность по contracts (≤2.5e-16), stress=+2·slippage, устойчивость 1e-9..1e12, детерминизм; **MED-эскалация**: negative notional→c_R<0 rule_ok=True (мусор проходит фильтр). Фикс `4724308` |

## Исправления по волнам (2026-11-30)

- **MED1 (`5974ac9`)** — `CostsConfig.from_yaml()` теперь читает `risk.yaml["risk"]["max_cost_r"]` (0.10) вместо хардкода → невозможен молчаливый дрейф риск-параметра в фильтре tradability; `tier_pct` fail-fast на NaN/Inf/negative (раньше NaN→0.025, занижение издержек). +3 теста-стража.
- **MED2 (`4724308`)** — `breakdown`/`commission_side_rub`/`slippage_round_rub`/`exchange_side_rub` получили guards (`_require_positive/_require_nonnegative/_require_contracts`): negative/NaN/0 notional или sl_distance, fee<0, contracts<1 → loud error (раньше negative notional давал c_R<0 с rule_ok=True). +2 теста-стража.
- **Пересдачи (2 агента на фикс):** волна 1 → R1 (cost-MED-review) **PASS** + R2 (cost-repro) **PASS**; волна 2 → R3 (cost-inputguards) **PASS** + R4 (cost-econ-regression) **PASS**. В каждом: скоп диффа ограничен, golden не изменился, 314 passed.

## Волна 3 — адверсариальная и операционная (после волны 2)

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Стресс: дегенеративные входы, границы, конфиг-абсурд | **PASS** | [A5-red-team.md](../../logs/verification/VER-20261130-005/A5-red-team.md): 9/9 сценариев (32 проверки): конфиг-абсурд ValidationError; экстримы конечны; тиры на границах; negative-c_R невозможен после guards; слиппедж-вырождение c_R==c_R_cash; sizing атаки; monthly_fee вне c_R; детерминизм без I/O; RULES §8.2 согласован. 2 LOW → трекер |
| A6 | Приёмка: DoD, docs, secret-пути, merge | **PASS** | [A6-acceptance.md](../../logs/verification/VER-20261130-005/A6-acceptance.md): 314 passed; git чист (freeze+2 фикса); docs в потоке (спека/ADR/тикет); golden независимо пересчитан (0.0892336…); секретов/абс.путей нет; структура §8; RULES §7.2 покрыт поименованными тестами. Блокеров нет |

## Итог

- **Все 6 PASS:** **да — 6/6** (A1–A6) + пересдачи R1–R4 PASS
- **Блокирующие замечания:** нет. MED1/MED2 (риск-параметр и input-валидация) исправлены `5974ac9`/`4724308` и перепроверены двумя агентами каждая.
- **Что исправлено и какие волны перезапущены:** MED1/MED2 — затронутые волны 1 и 2 перезапущены (R1/R2, R3/R4) на фикс-коммитах; golden-числа на всех этапах неизменны.
- **Tрекер LOW (не блокирует):**
  - `sizing.py:136-137` (A5 LOW-1): `min_go_buffer_x=NaN` проходит guard (проверка только `<0`), молча отключает буфер-проверку; в прод-пути значение из pydantic-`SizingConfig` (NaN отклоняется) → экспозиция мала; добавить `math.isfinite`.
  - `risk.yaml:18` (A5 LOW-2): `max_slippage_r=0.10` без потребителя — полный c_R уже включает слиппедж; риск дрейфа мёртвого параметра; решить при подключении к бэктесту (шаг 7).
  - `test_costs.py` (A3): нет golden full-c_R для тиров 0.03/0.025% и доп. списка; monthly_fee-исключение из c_R не закреплено тестом; нет кросс-теста labels.yaml↔costs.yaml slippage; конверсия price_multiplier≠1 не покрыта.
  - `costs.py` (A2 minor): `int(contracts)` (после guard — no-op), bool в `_validate`-стиле.
  - R6/A6 note: `run.ps1 -c <длинная строка>` падает на 260-символьном имени лог-файла — артефакт Windows-обёртки, не влияет на модель.
- **Решение оркестратора:** VER ЗАКРЫТ 6/6 PASS; freeze `66c9971` + фиксы `5974ac9`/`4724308`; merge `wip/phase2-costs` → `main`; следующий шаг 7 — event-driven backtest engine (использует этот cost-модуль).
- **Подпись/дата:** opencode (оркестратор), 2026-11-30.

> Вердикт без доказательств недействителен. Автор артефакта не может быть проверяющим. Субагенты слепы, работают с фикстурами/кодом только на чтение; сети/токенов нет.
