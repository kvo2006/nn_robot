# Models — реестр моделей и model cards

Каждая модель: `MDL-YYYYMMDD-NNN-slug.md` по шаблону `docs/templates/model_card.md` + артефакт в `artifacts/models/MDL-.../`.

## Реестр

| ID | Тип | Данные | Hit rate (test) | ECE | Статус | Деплой |
|---|---|---|---:|---:|---|---|
| — | — | — | — | — | — | — |

## Обязательные поля

- точный артефакт (SHA256), feature pipeline, scaler, калибровка, порог;
- метрики по overall и по классам активов, отдельно stress-периоды;
- ограничения и режимы деградации;
- risk controls и мониторинг;
- команда воспроизведения и rollback.

Модель без model card не может быть задеплоена.
