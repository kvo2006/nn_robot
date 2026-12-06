# MDL-20261206-001 — Side-selector GBDT (drift-признаки, W2)

- **Версия:** v1
- **Тип:** GBDT (XGBoost-GPU, `deterministic_histogram`), бинарный на `longwin=(d_y==+1)`
- **Git SHA:** ветка `wip/lift-program`, коммит волны W2 (см. git log)
- **Артефакт:** `artifacts/side_model/v1/W2SIDE3/{model.joblib, calib.joblib, cfg.json}`;
  predictions `data/processed/side_predictions/v1/W2SIDE3/predictions.parquet`
  SHA256 `39c20f83eff3aa60c2ba816a72b714a76af432a3d1e695b4fdc4f4e86de73edf`
  (байт-идентичен репро `W2SIDE3R`)
- **Обучение:** пары сторон long+short ADR-0020/0021 (10 883, `data/processed/side/v1`),
  train `day <= 2024-07-26` (dy-строки), seed 20261206, CUDA, ~1–2 мин; репро байт-идентичен
- **Калибровка:** Platt на WFCV-OOF (train dy, n_oof 4730), `CalibrationConfig(method="platt")`;
  ECE/«калибровка» не информативна — p_calibrated полоса [0.5134, 0.5206] (модель константна)
- **Порог:** 0.5 на `p_calibrated` (pre-reg T-20261206-02); фактически все val-решения = long
- **Владелец:** opencode (владелец: kvo2006)

## Назначение

Динамический выбор стороны (long/short) на паре `(contract_id, day)` из 18 PIT-признаков
`features_drift` (≤ D−1) для «lift-1.6»-канала стороны (PLAN-20261206 §2, EXP-20261206-002).

## Не предназначена

Для торговых решений — **NO_GO** на val (см. ниже). Для side-выбора в живой торговле;
для прогноза самого движения цены (это каналы W3/W4/W6); для чтения test.

## Признаки

18 drift-фич (PIT ≤ D−1, `features_drift.py`): наклон front/next/3rd кривой (roll_yield, carry_z),
carry_rank, momentum 5/21/63 в ATR, vol-adjusted trend, кросс-моментум (fx_eu/cr/si_mom_21),
days_to_expiry, ATR-нормировки, позиция в 21-дневном коридоре. Абляция +15 asset-dummy
(`W2SIDE3A`) — не помогло (roc_auc 0.5149).

## Метрики (validation W2SIDE3)

| Срез | accuracy (dy val) | L_side | null_p | WFCV | EV_net (R) | н/выборка |
|---|---:|---:|---:|---:|---:|---:|
| Overall val (dy, n=1557) | **0.5042** | 1.0083 | 1.000 | 1/6 | −0.2429 (CI [−0.466,+0.019]) | 93/1552 cost-ok |
| Judge precision | 0.2903 (Wil LB 0.2079) | — | — | — | — | random 0.3355±0.0307, always_long 0.3402 |
| Gradient roc_auc(p_raw,longwin) | 0.5194 | — | — | — | — | — |
| by-year (train oof / val holdout) | 2023 0.604 / 2024 0.508 / 2025 0.491 | — | — | 1/7 сильных | — | — |
| Stress ×1.5 / ×2 | — | — | — | — | −0.1428 / −0.0249 | — |

## Ограничения и риски

- **Модель вырождена:** все val-решения = long (p_raw min 0.500014); «калибровка» — узкая полоса.
- judge-выборка хуже случайной (0.29 < 0.335) и всегда-long (0.34) → применение увеличило бы убытки.
- 1/6 WFCV-фолдов > 0.55; within-day null p = 1.0 (решение константно) — отсутствие лифта
  подтверждается всеми протоколами.
- Интерпретация результата: стена — в информации признаков (daily-приоры не предсказывают сторону),
  не в протоколе/судье/oracle-ёмкости.
- Модель **не** подлежит дообучению/деплою; заморожена как воспроизводимый отрицательный результат
  (A/A-baseline контраст для W4/W6).

## Risk controls

Не применяется (NO_GO). Если бы применялся: SL/TP каждой сделки, 0.4 % риск, ≤10/мес — не релевантно.

## Deployment

Не деплоится. Артефакт сохранён для воспроизводимости (joblib + cfg.json + sha в run.json).

## Мониторинг

Не требуется (заморожена). При будущем пересмотре канала — тот же pre-reg-гейт.
