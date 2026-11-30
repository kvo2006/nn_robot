# Models — реестр моделей и model cards

Каждая модель: `MDL-YYYYMMDD-NNN-slug.md` по шаблону `docs/templates/model_card.md` + артефакт в `artifacts/models/MDL-.../`.

## Реестр

| ID | Тип | Данные | Hit rate (test) | ECE | Статус | Деплой |
|---|---|---|---:|---:|---|---|
| [MDL-20261130-001](MDL-20261130-001-logit-f1.md) | logit | F1/v1 long, train 1 778 354 | — (test без событий) | 0.0052 (val daily) | NO_GO (precision 1.6% на val daily) | нет |
| [MDL-20261130-002](MDL-20261130-002-xgb-f1.md) | XGB-GPU | F1/v1 long, train 1 778 354 | — (test без событий) | 0.0020 (val daily) | NO_GO (precision 1.8% на val daily) | нет |

## Обязательные поля

- точный артефакт (SHA256), feature pipeline, scaler, калибровка, порог;
- метрики по overall и по классам активов, отдельно stress-периоды;
- ограничения и режимы деградации;
- risk controls и мониторинг;
- команда воспроизведения и rollback.

Модель без model card не может быть задеплоена.
