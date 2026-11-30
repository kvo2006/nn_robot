# EXP-20261130-001 — Baseline-модели шага 8 (logit + XGB-GPU) на F1/v1

- **Статус:** failed (NO_GO; test не сжигался — не использовался для выбора)
- **Автор/оркестратор:** opencode (kvo2006), имплементация — субагенты T-8a/T-8b (слепые)
- **Дата:** 2026-11-30
- **Git SHA:** `596934866827727204f542ca04d38abf9e068da5` (ветка `wip/phase2-baselines`)
- **Конфиг:** `configs/features.yaml` (F1/v1, seed 7, isotonic, порог daily-канал 6–10 сделок/мес, min_precision 0.70)
- **Данные (манифест):** `data/processed/datasets/F1/v1/manifest.json` (2 575 146 → 2 495 422 после гейта; sha parquet не изменился при регенерации)
- **Сплит:** row-count 70/15/15 с purge/embargo 5; границы `train_val=2026-04-20T20:20Z`, `val_test=2026-09-05T11:46Z`; test = 2026-09-05…2026-11-27 (2.8 мес)
- **GPU:** XGBoost hist/cuda, RTX 5060 Ti; обучение 40 с (logit 37 с)
- **Связанные ADR:** ADR-0012 (популяция/статус test), ADR-0013 (test без событий, row-count сплит)

## 1. Гипотеза (до просмотра test)

Мета-метка `P(TP раньше SL)` на полной популяции меток (AU+класс-веса) даст на **validation**
daily-канале precision ≥ 0.70 при 6–10 сделках/мес после издержек — то есть GBDT/logit
побьют always-long/momentum/random и дадут основание для нейросетей (PROJECT_PLAN §7.1).
Критерий успеха шага 8: `status=OK` порога + precision ≥ 0.70 + PF_net > 1 на val;
иначе честный NO_GO, test не трогаем.

**Оговорка честности:** при QA датасета (до любых моделей) обнаружено, что в test **0 событий y=1**
(см. ADR-0013). Это проверка распределения данных, не производительности модели; test не
использовался для выбора признаков/порога/гиперпараметров.

## 2. Метод

- Признаки: F1/v1, 30 PIT-признаков (daily D-1 + intraday бары `< t0`), no-lookahead-тесты.
- Популяция: полная (2.5M минутных решений), веса `average_uniqueness × class_weight` (train).
- Модели: LogisticRegression (StandardScaler, медианная импутация train; all-NaN колонки
  исключаются) и XGBoost (`device=cuda`, 600 деревьев, depth 6, aucpr; NaN нативно).
- CV: purged expanding WFCV (6 фолдов по 1M, embargo 5) → OOF → isotonic-калибровка.
- Порог: **daily-канал** val (один бар/день, 15:55 UTC), precision и trades/month на этих же
  кандидатах; fallback на все строки только с явной пометкой `channel`.
- Оценка после издержек: движок шага 7 (ADR-0011), только train+val; test исключён.

## 3. Результаты (validation и train+val)

| Метрика | logit val (daily) | xgb val (daily) | logit train+val | xgb train+val |
|---|---:|---:|---:|---:|
| daily-кандидатов / позитивов | 584 / 4 | 584 / 4 | 3 243 / — | 3 243 / — |
| PR-AUC (daily) | 0.0094 | 0.0141 | — | — |
| WFCV PR-AUC | 0.0084 ± 0.0056 (2 фолда) | 0.0869 ± 0.0320 (2 фолда) | — | — |
| ECE / Brier (daily) | 0.0052 / 0.00683 | 0.0020 / 0.00683 | — | — |
| Порог | 0.006545 | 0.020910 | — | — |
| precision @ порога | 0.016 (1/61) | 0.018 (1/56) | — | — |
| Trades | 14 | 16 | 77 | 50 |
| Hit rate | 0.000 | 0.000 | 0.039 | 0.080 |
| Wilson LB | 0.000 | 0.000 | 0.0133 | 0.0315 |
| PF_net | 0.135 | 0.868 | 0.775 | 1.893 |
| Expectancy, R | −0.351 | −0.024 | −0.079 | +0.146 |
| Max monthly DD, % | −1.44 | −0.45 | −1.68 | 0.00 |

Сравнение (val, единственный OOS-срез шага 8): `reports/baselines-RUN-20261128-211210-3fe426b-long.md` —
step7 always_long 78 сделок/hit 0/PF 0.697; momentum 38/0/0.843; random 20–29 (PF 0.575–1.215);
модели 14–16 сделок/hit 0. Ни одна модель не бьёт бейзлайны на val.

`status=NO_GO` обеих моделей: `precision_below_min_precision` (1.6–1.8% vs 70%).

## 4. Test (один раз)

**Не запускался.** Test содержит 0 событий y=1 (360 919 строк, 449 daily-кандидатов) —
см. ADR-0013. Метрики test не публикуются, test не сжигается модельным выбором; требуется
решение владельца по расширению истории/сплиту до Phase 4.

## 5. Проверка

- [ ] Волна 1: воспроизведение (A1) + код (A2)
- [ ] Волна 2: утечки (A3) + статистика (A4)
- [ ] Волна 3: адверсариальная (A5) + приёмка (A6)
- Тикет: `docs/verification/VER-20261130-007-step8-baselines.md` (PENDING)

## 6. Решение

**NO_GO.** Гипотеза «бейзлайны дают precision ≥ 0.70 на val» отклонена: сигнала нет,
val-событий 4 (все в июне 2026), test не содержит событий. Нейросети не запускаются
до: (1) пересборки истории на rolling front-контракты 2019–2026; (2) отдельного ADR по
time-based сплиту; (3) пересмотра k_tp/H только на train/val. Запись в `STATE.md`/ADR-0013.

## 7. Воспроизведение

```powershell
.\scripts\run.ps1 scripts\features.py       --run-id RUN-20261128-211210-3fe426b --side long
.\scripts\run.ps1 scripts\train_baseline.py --run-id RUN-20261128-211210-3fe426b --side long --models logit,xgb
.\scripts\run.ps1 scripts\backtest_model.py --run-id RUN-20261128-211210-3fe426b --side long --model logit --threshold 0.0065447745688759626
.\scripts\run.ps1 scripts\backtest_model.py --run-id RUN-20261128-211210-3fe426b --side long --model xgb   --threshold 0.020910406948689078
```
