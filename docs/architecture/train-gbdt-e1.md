# E1 — GBDT baseline (train_gbdt) на frozen F2/v1

- **Статус:** черновик → удалён? нет: критерии зафиксированы ДО запуска (RULES §9)
- **Дата:** 2026-12-01
- **Входы (frozen, read-only):**
  - датасет F2/v1: `data/processed/features_v2/F2/v1/*.parquet` (23 128 строк:
    train 15 465 / val 3 765 / test 3 898; y_rate 11.48/10.65/9.29 %) + manifest/run.json;
  - frozen labels `RUN-20261201-112000-b4cbe99` (для `t1_ts` при purged WFCV — join по
    (contract_id, day); сам датасет не меняем);
  - `configs/contract_families.yaml` + cost-модель (ADR-0010, `backtest/costs.py`) для EV.
- **Цель (неделя 3 плана):** GBDT (XGBoost-GPU) + logit-референс, purged WFCV ≥6,
  калибровка на OOF, порог на val, сравнение с always_long/random; test — только power-check.

## 1. Контракт фич (A4 MED1 — строго)

Подаются **ровно** `FEATURE_V2_NAMES` (40) + `cluster` + 4 `*_na`-флага. Из served-паркета
**исключаются** label/мета: `contract_id, day, decision_ts, side, y, r_multiple, barrier,
is_timeout, is_gap_sl, segment, au, cls_w, n_daily_closed` (r_multiple/barrier/is_timeout —
будущее метки → протечка таргета). Проверка: `feature_cols == [FEATURE_V2_NAMES] + [cluster] +
[volume_z_na, oi_z_na, vol_atr_na, cross_na]`; assert; иначе fail-fast.

## 2. Веса (MED-3 F2 — пересчёт)

`au`/`cls_w` в F2 считались на train **до** гейта (15 799), обучение на 15 465 (~2.1 % сдвиг).
В `train_gbdt`:
- пересчитать au (average uniqueness по окнам [decision_ts, t1_ts] из labels, train-only,
  на отгейтченном train) и cls_w (balanced, train-only) — самостоятельно, из labels;
- в отчёт вывести оба набора: stored vs recomputed (max |diff| как доказательство);
- weight = au · cls_w (для строк train), 0/subset вне train.

## 3. Purged WFCV (train, ≥6 фолдов)

- Фолды строятся по **торговым дням** train (меняющийся expanding): train-дни (1400)
  делятся на сетку ≥6 рубежей `step` (~1 шаг × 6..8); fold_i: train = дни ≤ boundary_{i-1},
  eval = следующий блок дней. **min_train_fraction = 0.30** (MED-4: фолд 1 на 1 дне/11 строках
  вырожден → первый фолд с <30 % лет train пропускается/объединяется, фиксируется в отчёте).
- purge на границах: из train-фолда исключаются строки с `t1_ts` (join с labels) или
  `day` в окне `[boundary - purge, boundary + embargo)`, purge = H(7) торговых дней,
  embargo = 5 (те же, что в frozen split).
- Экономия: OOF PR-AUC seq each fold; метрика E1 = mean ± std WFCV PR-AUC (≥6 значений).
- XGB: device=cuda fail-fast (нет CUDA → RuntimeError, никакого CPU-fallback, RULES 6);
  `deterministic_histogram=True`, seed из конфига.

## 4. Фит финальной модели + early stopping

- Финальный fit — на **полном train (15 465)**, с inner time-based early stopping:
  последние ~15 % дней train — внутренний eval (не val, не test); лучшая итерация фиксируется,
  `best_iteration` в отчёт. val/test не участвуют в выборе итераций.
- logit-референс: StandardScaler(train) + LogisticRegression (sample_weight) — для сравнения
  силы сигнала (как v1), те же валидационные меры.

## 5. Калибровка (A4 MED2 — по сегментам)

- Isotonic (Platt fallback при малом n_pos) на **OOF-train** вероятностях; применяется к train/val/test.
- В отчёт: ECE/Brier **по каждому сегменту отдельно** (train/val/test) — нестационарность
  y_rate (11.4→10.5→9.3 %, χ² p=0.0006) может не переноситься.
- EV считаем по фактической val- и test-rate, не по OOF.

## 6. Порог и приёмка (val-канал; тест НЕ трогается)

Поскольку каждая F2-строка = решение (contract, день), «daily-channel» = сам val (3 765 строк,
299 дней ≈ 10 мес). **Плотность val = 268.9 реш/мес** (аудит B; T3-оценка 251 ≈ −7 %).
- `select_threshold` (как v1, но на val-строках напрямую): target 8–10 сделок/мес при
  `n_candidates_per_month` из val; min_precision = 0.70; **max_selectivity = 0.0372**
  (10/268.9 → лимит «≤10 сделок/мес» при фактической плотности; 4 % даёт 10.8 > лимит);
- **EV (MED-1, честный):** НЕ `p·3 − (1−p) − c`. Истинные условные возвраты по frozen labels:
  `E[r|y=1] ≈ +2.00R` (TP/SL), `E[r|y=0] ≈ −0.215R` (таймауты). Отчёт: `EV = p·E[r|1] −
  (1−p)·|E[r|0]| − c_median` (r из labels, c = медианный c_R кандидатов; расчёт в коде, не хардкод).
  EV>0 ⇔ p > (|E[r|0]|+c)/(E[r|1]+|E[r|0]|) ≈ **p > 0.129** при c=0.07;
- **cost_ok на финальном наборе (MED-2):** P↔c_R корреляция +0.55 (оценка аудита B); базовая
  cost_ok 76.8 % (медиана c_R 0.0624); **уточнение A5 (VER-20261201-010):** на реальных данных
  cost_ok top-140 = 0.93, фильтр c_R≤0.10 после ранжирования съедает ~6–17 % кандидатов (не
  «~85 %»). Доля cost_ok и медиана c_R считаются **на итоговом кандидатном наборе** (после
  порога), а не на базе;
- **селективность ≤3.7 %** + жёсткий кап 10 сделок/мес правят независимо от найденного порога;
- итоговые метрики кандидатного набора (val): n_trades/mes (≤10), precision (hit) ≥0.70,
  EV_честное (выше), Wilson CI;
- сравнение на том же val: always_long (precision = base rate), random (5 сидов, precision ≈ base
  rate ≈ 10.5 %). E1 PASS на val = реальный edge **над этими бейзлайнами**, не только «порог найден».
- Если val-кандидатов < требуемого для precision 0.70/8–10/мес → `status=NO_GO` (как v1);
  это считается честным результатом шага (эксперимент, не провал процесса).

## 7. Test — один раз, после заморозки

- После выбора модели/калибровки/порога (val) — **один** прогон на test (3 898; power: при
  3.7 % селективности ~145 решений ≥100; при 4 % ~156). Wilson@0.70 n=156 → LB **0.623**;
  при n=145 → LB ≈0.619? (уточняется) ≥0.60. Test НЕ используется для выбора; после прогона
  артефакт замораживается.
- Приёмка артефакта (правило проекта): point ≥0.70, 95 % Wilson LB ≥0.60, ≥100 сделок test.
  Ожидаемая честная оценка: edge, вероятно, не достижим первым дневным набором (y_rate ~10 %)
  — итог фиксируется как EXP (принять/отклонить), без подгонки.

## 8. Артефакты и команда

- `data/processed/models_v2/E1/<run>/`: `model.json` (XGB booster) | `model.joblib` (logit),
  `preprocessor.joblib`, `calibrator.joblib`, `fit_result.json`, `run.json` (seed, config_hash,
  code_sha, git_sha, dataset_manifest_sha, costs), `manifest.json`.
- `reports/train_gbdt-<run>.json|.md`; model card MDL-..., EXP-...
- Команда: `.\scripts\run.ps1 scripts\train_gbdt.py --run-id RUN-... --model xgb --features
  data/processed/features_v2/F2/v1 --labels data/processed/labels_v2/.../long`
- Детерминизм: seed фиксирован, deterministic_histogram, байт-повторяемый fit (XGB save_model).

## 9. Критерии ДО запуска (гипотеза)

- H1: daily-first GBDT даст WFCV PR-AUC заметно выше base rate (валидно > random 5 сидов на val).
- H2: на val достижима точность ≥0.70 при ≤3.7 % селективности (≈10 кандидатов/мес, ≥70 % TP).
  **Аудит B (до запуска): нереалистично на daily-фичах F2/v1** — logit-probe (train-only, inner
  20 %) PR-AUC 0.110 vs base 0.109, top-4 % precision 0.120 (lift ~1.1× против нужных ~7×);
  согласуется с v1 (1.6–1.8 %). NO_GO — ожидаемый честный исход, не провал процесса.
- H3: cost-фильтр c_R≤0.10 не уничтожает кандидатов. **Аудит B: угроза реальна** — P↔c_R +0.55,
  топ-P — индексные (NA/SF), median c_R 0.144, cost_ok 14–19 % на топ-кандидатах (база 76.8 %).
  Проверяется на итоговом кандидатном наборе (MED-2); совместный отбор по вероятности и c_R.
  **Корр. A5 (VER-20261201-010): измерение на реальных данных опровергло «14–19 %»** — cost_ok
  top-140 = 0.93, фильтр съедает 6–17 % кандидатов (P↔c_R корреляция слабее, чем оценка аудита B);
  базовый медианный c_R 0.0624, cost_ok базы 0.7679/0.744.
- H4 (new, cost-честность): EV по условным возвратам (E[r|1]=+2.00R, E[r|0]=−0.215R) > 0 на
  кандидатах с cap ≤10 сделок/мес.
- Решение: PASS (H1+H2+H3+H4) → EXP/MDL PASS → дальше E2; иначе — EXP documented, причины,
  дообучение не планируется «ради красивого числа».
