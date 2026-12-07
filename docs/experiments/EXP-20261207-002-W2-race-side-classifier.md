# EXP-20261207-002 — W2: сторона через классификатор на T-either парах (PLAN-20261206b §W2)

- **Статус:** **FAIL** (pre-reg T-20261206-09, SpecAudit-аменда коммит `47d4969`; verification 2/2:
  A1 репро + A2 code-review — тикет VER-20261207-002)
- **Автор/оркестратор:** opencode (владелец: kvo2006)
- **Дата:** 2026-12-07
- **Git SHA:** ветка `wip/decomposition`, канонический прогон `RUN-20261207-W2` (вывод — ниже)
- **Конфиг:** [`configs/train_w2_race.yaml`](../../configs/train_w2_race.yaml) — XGB-классификатор
  (n_estimators 500, lr 0.05, max_depth 4, subsample 0.85, colsample 0.85, min_child_weight 5,
  deterministic_histogram, device cuda, seed 20261207); purged WFCV 7 фолдов / purge 30 / embargo 5 /
  `min_train_fraction` 0.30 / `require_used_folds` ≥4 (наследование `side_selector.wfcv_summary`);
  гейт: acc ≥ 0.53 ∧ day-CI LB > 0.50 ∧ `ΔL := (acc_model − acc_naive)/acc_naive ≥ 0.05`
  (acc_naive = train-пиннинг мажоритарной стороны, M2) ∧ within-day null p ≤ 0.05 (999, seed 20261206)
  ∧ WFCV ≥ 4/5.
- **Данные:**
  - пары: `data/processed/touch_grid/v1/RUN-20261205-touchgrid1/pool.parquet` → **10 883** T-пар
    (train+val, **1 053 дн**), контроль 1.0/1.65/H30, `adm_30==1` на обеих сторонах;
  - truth: `y_control` (frozen, ≡ F4.y, 25 880/25 880);
  - фичи: F4/v1 whitelist `{C_*, K_*, X_*, e_*}` (36) + saw-score W0.5 = **37 фич** (PIT ≤ D−1);
  - издержки: через `attach_costs_to_labels` на long-фрейме (симметрия → общие `c_R`/`c_R_cash`);
  - front-календарь `RUN-20261201-062645-b199927/front_calendar.parquet` (cluster=family).
- **Сплит:** не менялся (train/val/test по `day ≤ 2025-09-26`); **test не читался и не сжигался**
  (fail-fast: `pair_frame` исключает test, CLI assert `day ≤ VAL_END`; 0 test-строк в отчёте).
- **GPU:** CUDA (xgb deterministic_histogram; две GPU-очереди последовательно — канон + репро).
- **Связанные ADR:** ADR-0020 (геометрия), ADR-0021 (short+пул), ADR-0024 (no-idle), ADR-0025 (two-tier).

## 1. Гипотеза (pre-registered + SpecAudit-аменд, до прогона)

Документировано в TRIALS.md (T-20261206-09 + «Адаптация» + «Аменда по SpecAudit»). Ключевое из аменды:

- **M1:** `sign(Δt)` детерминированно повторяет бинарный `y` (0 нарушений на 9 632 win-строках) →
  континуальная релаксация снята; **модель = классификатор P(long win | T-either)**, truth = `y_control`.
- **M2:** монетка = train-пиннинг мажоритарной стороны (ref 0.5358), НЕ fair 0.5; `ΔL ≥ 0.05` — обязателен.
- **M3:** популяция accuracy = val T-строки (tie/both-censored исключаются с подсчётом); отчёт `n_T`,
  `n_excl_both`, `n_excl_neither`, `n_tie`, `n_cens`.
- **M4:** H фиксирован = 30.
- **MED-6:** whitelist `{C,K,X,e,saw}` + ban-assert; **MED-8:** null по парам/внутри дня (999),
  max-cell custom, WFCV-наследование; PIT-assert `day ≤ 2025-09-26`.

Гипотеза: динамическая сторона на T-парах **ранжируется** PIT-признаками F4 (carry/кривая/кросс-момент/
IV-скью + saw-канал W0.5), т.е. `accuracy_model > acc_naive` на ≥5 % относительных при conservative гейте.

## 2. Метод

- `src/nn_robot/data/race_times.py` (новое): `race_attributes`/`race_summary` (гонка времён 1.0-ATR
  барьеров, h=30 / obs_limit=60, цензурные флаги); вспомогательная Δt-голова — report-only (M1).
- `src/nn_robot/models/race_side.py` (новое): whitelist/ban-assert, `saw_score` (PIT mean-перцентиль
  `ret_vol_corr_21`+`x_vol_percentile_252`, NaN-safe, эталон — train), `assemble_features`,
  `RaceConfig`, `race_wfcv` (= `side_selector.wfcv_side`), `race_gate` (acc + day-block CI + within-day
  null + ΔL), `maxcell_rule_null` (custom, 2 стороны × n_фич, 199 perms, min_cell_n 50), `m3_counts`,
  `economic_summary` (MED-7 report-only), `dt_aux_stats`.
- `scripts/train_w2_race.py` (новое, CLI): load inputs → `pair_frame` (10 883) → cell_mask → costs +
  per-side outcomes → фичи → WFCV на train T → final fit + Platt на OOF → gate на val T →
  max-cell → economics → `build_side_predictions` → **канонический судья v2 как subprocess**
  (`scripts/eval_harness.py --protocol threshold --max-trades-per-month 10 --cost-r-max 0.10
  --holding-ts-col t1_ts --cluster-calendar front_calendar.parquet`) → stress ×1.5/×2
  (`judge_metrics` на масштабированных `c_R`) → отчёты JSON/MD + `predictions.parquet` + SHA256.

## 3. Результаты (validation)

Канонический прогон **`RUN-20261207-W2`**, репро **`RUN-20261207-W2REPRO2`** — байт-идентичны
(pred sha `30be70e58e335f661cc3d446b62ca0b25789186932a9fba8872b4d1fa60bf7f8`; gate/m3/maxcell/
economics/stress совпали 1-в-1).

| Метрика | Значение | 95% CI | Порог | Вердикт |
|---|---:|---|---:|---|
| accuracy (val T, n=1557, 190 дн) | **0.4978** | [0.4616, 0.5312] | ≥ 0.53 | FAIL |
| acc_naive (train-pinned, val T) | 0.5042 | — | ref 0.5358 | — |
| ΔL | **−0.0127** | — | ≥ 0.05 | FAIL |
| within-day null p | **0.214** | null mean 0.493 | ≤ 0.05 | FAIL |
| WFCV (fold-acc > 0.50) | **5/5** | [0.5108, 0.5426] | ≥ 4/5 | PASS (единственный) |
| Judge prec @ 9.91/мес | 0.3441 | Wil LB 0.2554 | > base | FAIL |
| Judge AV_net | **−0.110R** | [−0.352, +0.146] ∋ 0 | > 0 | FAIL |
| random@k | 0.3344 ± 0.038 | — | — | prec ≈ random |
| always_long | 0.3344 | — | — | prec ≈ always_long |
| AUC-PR | 0.3829 (cal 0.4173) | — | > base | ≈ base |
| stress ×1.5 / ×2 EV | −0.170 / −0.101 | — | > 0 | FAIL |
| max-cell rule-null p | 0.005 (report) | observed 0.599 | ≤ 0.05 | след маргинальный (не лифт) |

M3 отчёт: `n_T` 1557, `n_tie` 0, `n_cens` 0, `n_excl_neither` 557, `n_excl_both` 0.
MED-7 (report): `p_composed = 0.8421 × 0.4978 = 0.4192`, E[r|win] +1.65, E[r|lose] −1.011,
EV_measured +0.314R gross, N_min 23.9/мес — один W2 не тянет EV (как спроектировано).

## 4. Test (один раз)

**Не читался и не сжигался** (gейт FAIL → W5-тест не запускается; 0 test-строк: `day max 2025-09-25`).

## 5. Проверка

- [x] A1 — независимый байт-репро (отдельный прогон `W2REPRO2`, pred sha идентичен) + независимый
  пере-счёт якорей (10 883/1053, either 0.7398, chop 0.23, none 0.0302, pooled 0.3699, val T 1557;
  F4-покрытие val T 100 %).
- [x] A2 — blind code-review (см. тикет; ban-assert, PIT, ns-day, стоимость/исходы, судья-мост).
- Ссылка: `docs/verification/VER-20261207-002-W2-race.md`

## 6. Решение

**FAIL честный (все биты гейта кроме WFCV не выполнены):** динамическая сторона из дневных PIT-признаков
F4 (C/K/X/E + saw) НЕ показывает точности выше train-пиннинг-монетки (0.4978 vs 0.5042), within-day null
p 0.214 (неотличимо от перемешивания победителя), судья анти-отбирает (prec ≈ random, EV < 0 со стрессом).
Аккуратно подтверждает мёртвую статическую сторону (W0: 1.008× / 0.998×); стена — в информации фич, не в
форм-факторе. **FAIL → сторона остаётся монеткой (`U' = 0.50`), путь через `T'` (saw 0.8421 не тянет один —
p·U' = 0.42), W4 не триггерится (нет кандидата).** test не сожжён; цель/риск/сплит/геометрия не менялись;
frozen (labels/F4/pool/touch_grid) не тронуты; живая торговля запрещена. Леджер-строка `W2-race` FAIL
(L 0.9873, EV −0.110R).

## 7. Воспроизведение

```powershell
# полный pytest (база 1342 + 47 новых = 1389 passed)
$env:PYTHONPATH="src"; .\.venv\Scripts\python.exe -m pytest -q
# канонический прогон (GPU)
.\scripts\run.ps1 scripts\train_w2_race.py --run-id RUN-20261207-W2
# репро (байт-идентичные артефакты)
.\scripts\run.ps1 scripts\train_w2_race.py --run-id RUN-20261207-W2REPRO2
# леджедр (строка W2-race)
.\scripts\run.ps1 scripts\lift_ladder.py
```

Артефакты: `reports/race-W2-RUN-20261207-W2.{json,md}` (+REPRO2),
`reports/eval-race-RUN-20261207-W2-val.json`, `data/processed/race_predictions/v1/RUN-20261207-W2/…`
(predictions.parquet sha `30be70e5…`, run.json).
