# artifacts — артефакты обучения и исполнения

```text
artifacts/
  models/<model_id>/          # weights, scaler, feature list, calibration, config, SHA256
  experiments/<exp_id>/       # run.json, metrics.json, predictions, plots
  backtests/<run_id>/         # equity, trades, fills, costs, report
  execution/state.json        # состояние робота (позиции/ордера), если не БД
  verification/               # компактные доказательства (крупные — в logs/)
```

Правила:

- Каждый артефакт имеет `manifest.json` с git SHA, конфигом, данными, seed, GPU, метриками.
- Модель без model card и verification ticket не деплоится.
- Артефакты не перезаписываются; новая версия — новый ID.
- Крупные бинарники gitignored; в git — только метаданные/сводки.
