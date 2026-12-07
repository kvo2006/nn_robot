# MDL-20261207-001 — W2 race-of-times side classifier (XGB, 37 PIT-фич) — NO_GO

- **Версия:** v1 (классификатор-первичный, SpecAudit-аменда, коммит `47d4969`)
- **Тип:** GBDT (XGBoost-GPU, бинарный классификатор P(long win | T-either))
- **Git SHA:** `47d4969` (канон `RUN-20261207-W2`; репро `RUN-20261207-W2REPRO2` байт-идентичен)
- **Артефакт:** `data/processed/race_predictions/v1/RUN-20261207-W2/predictions.parquet`
  SHA256 `30be70e58e335f661cc3d446b62ca0b25789186932a9fba8872b4d1fa60bf7f8` (пер-модель веса не сохранялись,
  воспроизводимость — детерминированный xgb + seed 20261207)
- **Обучение:** train T-строки (9 632 из 10 883 пар, n_train_T 6 494), purged WFCV 7 фолдов / purge 30 /
  embargo 5 / min_train_fraction 0.30; final fit на всех train T; Platt-калибровка на WFCV-OOF (3 979);
  seed 20261207, device cuda, ~2 мин/прогон
- **Калибровка:** Platt (OOF); `n_oof` 3 979 (2 072 pos)
- **Порог:** 0.5 (side_decision на calibrated prob)
- **Владелец:** opencode (kvo2006)

## Назначение

Выбор стороны (long/short) на паре `(contract_id, day)` в рамках PLAN-20261206b W2: заменяет
«непрерывную гонку времён Δt» (M1: sign(Δt) ≡ ỹ, релаксация снята) на прямую классификацию вероятности
победы long при условии, что ровно одна сторона выиграла (T-either, truth = `y_control` frozen 1.0/1.65/H30).

## Не предназначена

Для trade-решений (GATE FAIL): классификатор НЕ показывает лифт над train-пиннинг-монеткой (acc 0.4978
vs naive 0.5042, ΔL −0.013), судья анти-отбирает (EV −0.110R). Не для прогноза величины/TP-ранга; не для
портфельных решений до полного кандидата; test не читался.

## Признаки

37 PIT-фич ≤ D−1 из F4/v1 (MED-6 whitelist, ban-assert в `race_side.assemble_features`): C_* (7: carry/наклон/
календарь/term-structure), K_* (11: кривая/roll-yield/базис/крутизна), X_* (12: mkt/x-момент, бета, ликвид-
лэги, jackknife-ранги), e_* (6: ожидаемые барьеры Park/RV, tp/sl-over-exp), saw_score (1: W0.5 mean-перцентиль
`ret_vol_corr_21`+`x_vol_percentile_252`, train-эталон, NaN при любом NaN-входе). Запрещены (assert): y/y_control/
t1_control/barrier_control/entry/atr_pct/cR_*/cOk_*/horizon/tp_1.00/sl_1.00/t1_ts/side/O_*/RN/q_rn.

## Метрики

Популяция = val T-строки (n=1557, 190 дн); truth = `y_control`.

| Срез | Accuracy | 95% day-CI lb | ΔL vs naive | null p | WFCV | Judge EV (rate) |
|---|---:|---:|---:|---:|---:|---:|
| Overall val T | **0.4978** | 0.4616 | −0.0127 | 0.214 | 5/5 | −0.110R @ 9.91/мес |
| Judge prec | 0.3441 | Wil LB 0.2554 | — | — | — | ≈ random 0.3344±0.038 / always_long 0.3344 |
| AUC-PR | 0.3829 (cal 0.4173) | — | — | — | — | ≈ F4 base |
| Stress ×1.5 / ×2 | — | — | — | — | — | −0.170 / −0.101 R |

WFCV фолды (fold-acc > 0.50): 0.511, 0.543, 0.513, 0.510, 0.534 (5/7 used, 5/5 pass).

## Ограничения и риски

- Модель вырождена к монетке на val: после Platt-калибровки решения константно-long при p_naive (pinned side
  +1 = long, 0.5042). Никакого ранжирующего сигнала в C/K/X/E+saw на H=30 (что согласуется с W0.3/W2-drift:
  стена в информации дневных фич).
- max-cell rule-null p 0.005 (carry_z_252:lo@0.75, observed 0.599 vs null 0.550) — маргинальный след в
  пределах custom-null, НЕ трактуется как лифт; подлежит проверке в будущих волнах только как гипотеза.
- Судья на масштабированных издержках ×1.5/×2 даёт EV < 0 — модель непригодна даже под tier-1.
- Малый размер val T (1 557) — day-block CI шириной ~0.07; различие naive/model (±0.006) много меньше шума.
- Пары 10 883 → выборка небольшая; любые claims требуют purged-WFCV и null-проверок, здесь не достигнуты.

## Risk controls

Неприменимо — модель не используется для позиций (GATE FAIL). Формальные правила проекта (SL/TP, 0.4%,
лимиты) остаются незыблемыми; живая торговля запрещена (G7/G8).

## Deployment

Не деплоится. Артефакт — research-диагностика; воспроизводимость через повторный прогон (детерминированный
xgb). При будущем кандидате — pipeline `train_w2_race.py` + судья v2 + стресс как acceptance-gate.

## Мониторинг

Не применяется (нет live-кандидатов). Леджер учитывает FAIL (L 0.9873, EV −0.110R).
