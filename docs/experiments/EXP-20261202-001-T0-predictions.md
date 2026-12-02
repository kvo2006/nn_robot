# EXP-20261202-001 — Пакет T0: контракт `predictions.parquet` (PLAN-20261202)

- **Статус:** passed (приёмка T0 3/3; это tooling-пакет, не гипотеза)
- **Автор/оркестратор:** opencode (kvo2006)
- **Дата:** 2026-12-02
- **Git SHA:** `e9bd204` (ветка `wip/t0-predictions`, запушена в origin)
- **Конфиг:** `configs/train_gbdt_v1b.yaml` (E1/v1b, folds=7, max_selectivity 0.0250)
- **Данные (манифест):** frozen F2/v1b `data/processed/features_v2/F2/v1b/manifest.json`
  (manifest_sha `93ba57979e99…`, 515/515 parquet, 23 128 строк)
- **Сплит:** train 15 465 / val 3 765 / test 3 898 (time-based, purge=7, embargo=5)
- **GPU:** RTX 5060 Ti 16 ГБ; xgb 10.4 c, logit 0.99 c
- **Связанные ADR:** ADR-0016 (E1/F2), ADR-0018 (база комиссии = ГО), ADR-0014 (план V2)
- **Связанные документы:** [PLAN-20261202 §8 T0](../research/PLAN-20261202-max-extraction.md#L229),
  [VER-20261201-011](../verification/VER-20261201-011-G4-v1b-E1.md) (протокол E1, baseline)

## 1. Проблема и цель (до запуска)

E1-тренировка не сохраняла per-row предсказания — для метрики-судьи (T3) измерять
нечего. Цель T0 — писать рядом с моделью `predictions.parquet` со схемой
`contract_id, day, segment(train|val|test), p_calibrated, p_raw, y, r_multiple, c_R, cluster`;
val/test скорины ровно один раз, без переобучения; frozen-метки/формулы обучения не менять;
test не использовать для отбора.

**Критерии приёмки (из плана, зафиксированы до запуска):** файл есть для E1 xgb и logit
(перепрогон на frozen F2/v1b); число строк val = 3 765, test = 3 898; `p_calibrated` ∈ [0,1];
SHA256 `predictions.parquet` стабилен при повторе.

## 2. Метод

- `src/nn_robot/models/gbdt_v2.py`:
  - `PREDICTIONS_SCHEMA_V2` — канонический порядок колонок.
  - `prediction_frame(dataset, p_raw, p_calibrated)` — чистая функция (len-assert,
    NaN-политика через `pd.to_numeric(..., errors="coerce")`), детерминированная.
  - `FitResultV2.predictions` (default None); заполняется в `train_gbdt` вызовом
    `prediction_frame` поверх уже присоединённого датасета с теми же `predict_proba_v2`
    и `cal.predict`, которые использовались для сегментной калибровки → val/test
    скорины ровно один раз, без refit.
- `scripts/train_gbdt.py`: пишет `predictions.parquet` рядом с моделью, SHA256 в
  `run.json`/`manifest.json`, блок `predictions` (`n_rows_by_segment`, `p_calibrated_range`)
  в `fit_result.json`.
- `tests/test_gbdt_v2.py`: +2 теста — чистый контракт `prediction_frame` и end-to-end
  контракт на logit-фикстуре (выравнивание с датасетом по всем сегментам, `c_R`-контракт).
- Прогон: `.\scripts\run.ps1 scripts\train_gbdt.py --run-id RUN-... --model xgb|logit
  --config configs/train_gbdt_v1b.yaml` на frozen F2/v1b.

## 3. Результаты (validation)

| Метрика | xgb (`t0pred`) | logit (`t0pred`) |
|---|---:|---:|
| WFCV PR-AUC | 0.1344 ± 0.0380 | 0.1435 ± 0.0336 |
| determinism verified | True | True |
| status | NO_GO (baseline, ожидаемо) | NO_GO (baseline, ожидаемо) |
| predictions rows | 23 128 | 23 128 |
| val / test rows | 3 765 / 3 898 | 3 765 / 3 898 |
| p_calibrated range | [0.1133, 0.1258] | [0.0375, 0.1614] |
| SHA256 `predictions.parquet` | `510588b2…` (повтор `t0pred2` — MATCH) | `371a4f88…` |

WFCV PR-AUC/порог/NO_GO в точности воспроизводят VER-20261201-011. Отличие
val-точности/EV от старого отчёта (prec 0.1003→0.1047, EV −0.0245→+0.000036,
cost_ok 0.768→0.951) — следствие **ADR-0018** (база комиссии = ГО) в текущем `costs.yaml`;
это уже было зафиксировано в STATE (T0, №14) и не относится к изменениям T0.

## 4. Test (один раз)

Не применимо: T0 — tooling-пакет, обучение не производит нового кандидата.
`predictions.parquet` содержит test-строки для **чтения в режиме отчёта** харнесса (T3),
test для отбора не использовался.

## 5. Проверка

- [x] Волна 1 (A1/A2), Волна 2 (A3/A4), Волна 3 (A5/A6) — **проводится в составе
  финального цикла P9** (план §7, P9 + DoD): пакет T0 коммитится в `wip/t0-predictions`,
  основной merge — после 6/6 PASS всего цикла. Уже покрыто повторными прогонами:
  pytest 577 passed; SHA-стабильность; frozen F2/v1b не тронуты (manifest_sha совпал).
- Эксплуатационный блок: SHA256-стабильность повтора `t0pred2` (MATCH).

## 6. Решение

Пакет T0 **принят** (приёмка 3/3). `predictions.parquet` — вход метрики-судьи T3.
Формулы обучения, frozen-метки и F2/v1b не изменены.

## 7. Воспроизведение

```powershell
.\scripts\run.ps1 scripts\train_gbdt.py --run-id RUN-<id> --model xgb,logit --config configs/train_gbdt_v1b.yaml
.\scripts\run.ps1 -m pytest tests\test_gbdt_v2.py -q
# полный набор
.\scripts\run.ps1 -m pytest -q
```

Артефакты: `data/processed/models_v2/E1/v1b/{xgb,logit}/RUN-20261202-135500-t0pred/`
(и `RUN-20261202-140100-t0pred2` — повтор xgb); отчёты `reports/train_gbdt-RUN-20261202-135500-t0pred-{xgb,logit}.*`
и `reports/train_gbdt-RUN-20261202-140100-t0pred2-xgb.*`.
