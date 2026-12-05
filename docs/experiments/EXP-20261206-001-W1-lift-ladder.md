# EXP-20261206-001 — W1 lift-ladder: единый калькулятор L и леджджер (PLAN-20261206 §1)

- **Статус:** passed (verification 2/2: A1 репро + A2 code-review, слепо, оба PASS)
- **Автор/оркестратор:** opencode (владелец: kvo2006)
- **Дата:** 2026-12-06
- **Git SHA:** см. коммит `feat(W1): ...` (ветка `wip/lift-program`)
- **Конфиг:** не требуется (pure-модуль; якоря из `reports/touch-grid-RUN-20261205-touchgrid1-econ.json`)
- **Данные (манифест):** frozen long+short метки ADR-0020
  (`data/processed/labels_v2/RUN-20261203-W02lab-1/long`, `RUN-20261203-W03lab-short/short`), только
  `day <= 2025-09-26` (train+val); test не читается.
- **Сплит:** не менялся (70/15/15); test (day > 2025-09-26) — read-only, не сжигался
- **GPU:** не требуется (CPU, <1 c)
- **Связанные ADR:** ADR-0020 (геометрия), ADR-0025 (two-tier); якоря max EV/min money-lift из карты PL-1205.

## 1. Гипотеза (до прогона, T-20261206-01)

Единый скаляр лифта `L` и калькулятор леджера, построенные на **уже измеренной** оболочке
(576 клеток карты + 10 883 пары сторон), воспроизводят якоря без пересчёта рынка и без чтения test.

Критерии (TRIALS T-20261206-01, до прогона):
- `max_ev_all = +0.0370` и `min_money_lift = 1.388` из econ-JSON;
- пары сторон = 10 883, `either = 0.7398`, `pooled = 0.3699`;
- детерминизм: 2 прогона дают байт-идентичные `reports/lift-ladder-<id>.{json,md}`;
- леджджер создан с 6 baseline-строк (измеренных фактов), каждая волна добавляет строку даже при вкладе 0.

## 2. Метод

- `src/nn_robot/backtest/lift_ladder.py` (pure, read-only): `EV = L·F − 1`, `F = base·(1+b_net)`,
  `L* = (1 + 7.5/N)/F`, остаток `7.5/N − EV` (R) и `0.4%·3N·…` (%/кв); сторона: `side_ceiling`
  (pooled/both/neither/either/ceiling_lift), `side_lift_from_accuracy = either·acc/pooled`,
  `required_side_accuracy` (обратная); `cell_measured_lift` с guard на `F>1`; леджджер:
  `validate_ledger_row` (13 обязательных полей) + `add_ledger_row` (не мутирует вход).
- `scripts/lift_ladder.py` (CLI): загрузка econ-JSON + меток train+val → sanity (5 якорей, fail-fast) →
  рендер `reports/lift-ledger.{md,json}` + детерминированный снапшот `reports/lift-ladder-<run-id>.{json,md}`.
- `tests/test_lift_ladder.py` (17 тестов): identity EV⇄L, лестница L*(10/13/20/30) @ F=0.935,
  остаток пути, сторона (синтетика + якоря), инверсия `required_side_accuracy`, guard `F>1`,
  валидация/иммутабельность леджера, регрессия на econ-JSON (`max_ev_all 0.0370`, `min_money_lift 1.388`).

Используется только измеренное: baseline-строки леджера таблицы PLAN §0.4/§0.5 (static side 1.008×/0.998×,
M_* 1.199, B_* 1.270, oracle 2.000×, max-EV 1.109), EV — только измеренные судьёй (M_* −0.126 [CI ±], макс-клетка +0.037).

## 3. Результаты (validation — якоря, воспроизводимо)

| Якорь | ожидание | получено | тест |
|---|---:|---:|---|
| max_ev_all | 0.0370 | 0.0370 | `test_map_sanity_regression_via_lift_ladder` |
| min_money_lift | 1.388 | 1.3876 | там же |
| fairness_mean | 0.935 | 0.9350 | там же |
| n_pairs | 10 883 | 10 883.0 | sanity CLI |
| either | 0.7398 | 0.7398 | sanity CLI |
| pooled | 0.3699 | 0.3699 | sanity CLI |

Детерминизм: 2 прогона `--run-id W1` → `lift-ladder-W1.json`/`.md` SHA256 идентичны (проверено оркестратором
и независимо A1). Полный pytest тест-файла: **17 passed** (в т.ч. `test_target_stats.py`, 0.39 c).

## 4. Test

Не запускался, не сжигался (цель 70 %/9 %/−3 % не менялась; test read-only). T-20261206-01 — W1 не трогает test.

## 5. Леджджер (строка волны W1)

`reports/lift-ledger.md` создан с 6 baseline-строками (измеренные факты, не выдуманные EV):
static side per-asset 1.008×, expanding-PIT 0.998×, M_* 1.199 (ev −0.126R, CI содержит 0),
B_* 1.270 (мёртв: EUR/RUB оборван), oracle-side 2.000× (потолок), map max-EV 1.109 (+0.037R).
Вклад самой волны W1 — инструмент+реестр; фактическая строка канала W2 будет добавлена по итогам W2.

## 6. Вердикт

PASS: калькулятор L и леджджер построены на измеренной оболочке, воспроизводят все 5 якорей, детерминизм
байт-в-байт, baseline-строки — только измеренные факты. **2 проверки (A1+A2, слепо) — PASS**; замечания
A2 — только LOW (L1/L2/L5 устранены в финальном коммите: guard `F>1`, удалён dead-code, assert y∈{0,1}+тесты;
L3/L4 приняты задокументированно — источники чисел PLAN/STATE указаны, basis EV не выдуман).

## 7. Команда воспроизведения

```powershell
.\scripts\run.ps1 scripts\lift_ladder.py                                  # sanity + леджджер + снапшот
.\scripts\run.ps1 scripts\lift_ladder.py --run-id W1   # 2-й прогон, байт-идентичен
.\scripts\run.ps1 -m pytest tests\test_lift_ladder.py tests\test_target_stats.py -q   # 17 passed
```

## 8. Дальше

- **W2** (T-20261206-02): `side_labels.py` → `side.parquet` (10 883 пары) + `features_drift.py`
  (PIT ≤ D−1, 12–18 фич) → правила/GDBT → судья v2; гейт accuracy ≥ 0.62, CI LB ≥ 0.56, L_side ≥ 1.20×,
  WFCV ≥ 4/5, null p ≤ 0.05, ≥5/7 лет, EV_net > 0 @ ≥7.5/мес, stress ×1.5 > 0.
- Каждая следующая волна добавляет строку леджера (и при вкладе 0).
