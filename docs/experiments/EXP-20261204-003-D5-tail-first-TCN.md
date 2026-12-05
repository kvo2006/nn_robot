# EXP-20261204-003 — D5: tail-first TCN на F4/F5 (PLAN-20261204 step 3, ADR-0023)

- **Дата:** 2026-12-04
- **Статус:** **ЗАКРЫТ — честный NO_GO (F4 и F5)**; D5-on-F4 = NO_GO (parity W2),
  **D5-on-F5 = NO_GO** (`RUN-20261205-D5tcn-F5`, prec 0.2973, EV −0.235R, ΔF5−F4 ≈ 0)
- **Цикл:** PLAN-20261204 «no-wait», шаг 3 (T-20261204-03)
- **Ветка:** `wip/no-wait-options`
- **Спека:** [options-o-block.md](../architecture/options-o-block.md) §4/§6; ADR-0020 (геометрия 1.0/1.65/H30), ADR-0021 (side-пул), ADR-0018 (база комиссии = ГО), ADR-0023 (no-wait)

## 1. Гипотеза (pre-registered, TRIALS T-20261204-03, до прогона)

Опционная информация ISS (2019–2026, Black-76 IV, блок `O_*` из 22 фич) добавляет
к F4 (160 фич) ранжирующий lift для tail-first TCN: судья v2 (`--protocol threshold`,
score `p_raw`, 10 сделок/мес) на val даёт `lift ≥ 1.20` относительно F4-W2-бейзлайна
(prec@k 0.2703, reclust) при `n ≥ 100` судья-сделок. **Конформ-abstention (α=0.10)
не снижает recall на хвосте: согласованный набор судьи ≥ 0.90 от полного.**

## 2. Критерии приёмки (pre-reg, до прогона)

- Судья v2: `hit@≤10/мес ≥ 0.70` (гейт ADR-0017 amend — **lift ≥ 1.20** в ячейке/кандидате
  при n≥100); Wilson LB ≥ 0.60; `EV ≥ +0.75R`; cost_ok на финальном наборе; stress ×1.5 `EV > 0`.
- Контроли: always_long / random@20 / W2-on-F4 (`reports/eval-W2tcn1-val-reclust-val.json`:
  PREC@74 = **0.2703**, EV **−0.364R**, rate **7.89/мес**).
- **NO_GO** ⇔ судья-val `lift < 1.20` (или precision ≈ base/random) ⇒ test **не читать/не
  сжигать** (stop-rule ADR-0023 T-04), фиксация NO_GO + ceiling-отчёт.
- F5 (f5.parquet) может быть недостроен TASK-A → валидация на frozen F4 как легитимная
  Д5-на-F4 проверка (та же модель/протокол; разница только вход). Если f5.parquet
  появился к моменту прогона — F5-реран в тот же протокол.

## 3. Данные

- **F4/v1** (`data/processed/features_v4/F4/v1/f4.parquet`): 25 880 × 168, **160 фич** =
  колонки F4 минус 8 core; side 0/1 = long/short по 12 940; сплит train/val/test
  **17 512 / 4 224 / 4 144** (2024-07-26 / 2025-09-26); manifest `6046ecd4abc7…`.
- **F5/v1** (`data/processed/features_v5/F5/v1/f5.parquet`): F4 + `O_*` 22 фичи
  (182 фичи, 0 дроп; MMI/PT/PD и pre-listing дни → O_* NaN → канал маскируется в 0).
  На 2026-12-04 19:00 **не построен** (TASK-A) → падает на F4 fallback.
- Метки канона ADR-0020 (1.0/1.65/H30), re-join `t1_ts/entry/sl/decision_ts`:
  `RUN-20261203-W02lab-1/long`, `RUN-20261203-W03lab-short/short`; биекция side, rejoin 0 NaN.
- sec2asset из front-календаря; семьи `configs/contract_families.yaml`; cost — margin-базис
  (ADR-0018).

## 4. Метод

- **Адаптер** `src/nn_robot/data/dataset_v5.py` (schema-driven F4/F5, mode по наличию
  `o_*`, 160/182, side-биекция, au/cls_w только train, `cast_missing_channels` → NaN-маска,
  cluster = константа F4/F5); переиспользует `dataset_v4`-хелперы (RULES §7 один код).
- **Модель** — тот же `tcn_v3` TCN (D2/W2), НЕ модифицирован: window 90, d_model 128,
  blocks 7, kernel 3, dropout 0.15, batch 256, max_epochs 30, ES 5/0.15 внутри train,
  bf16 AMP, CUDA (fail-fast), детерминизм, 5 сидов `[7,11,15,19,23]`,
  WFCV 7 фолдов/purge=30/embargo=5/require≥6, isotonic (min_pos 30).
- **Новое (над W2):**
  - **`c_R_cash` в predictions** (`gbdt_v2.attach_costs_v2`, margin ADR-0018; W2 не имел →
    судья падал на `c_R` fallback, MED-1 A5 fix).
  - **split-conformal abstention** α=0.10 (калибратор — на первых `fit_frac=0.5` OOF-train
    дней, конформ-подмножество — дизъюнктный остаток; score = 1 − p_calibrated,
    reject = score > quantile). `predictions_abstain.parquet` маскирует rejected-строки по
    ранжирующим колонкам (`p_raw` + `p_seed_<i>`) в **0.0** (sklearn-`average_precision_score`
    отвергает −inf/NaN; 0.0 конечен и опускает строку в низ ранга дня) → ±conformal
    сравниваются одной командой судьи.
  - per-seed `p_seed_<i>` (MED-3) + `p_std`.
- **Конфиг** `configs/train_d5.yaml` (блок `train_d5:`).
- **Судья:** `scripts/eval_harness.py` v2, `--segment val --protocol threshold
  --max-trades-per-month 10 --score p_raw --cluster-calendar front_calendar.parquet`
  (эквивалент W2-канона EXP-20261203-009:136 + cluster-map ADR-0023; праздники —
  календарь семьи). Test — только report-only power-check.

## 5. Метрики

### 5.0 Smoke (CPU, реальный F4-срез, 1 шаг) — PASS

`--smoke` (2 прогона, `SMOKE_RUN_ID=smoke-d5-cpu`, фикс. clock): rows 296 / контрактов 5 /
feats 160 (F4-mode) / y 0.3885 / p [0.3711, 0.8934] / **c_R_cash_med 0.0133** /
cuda_used=False / peak 144 МБ / X_bytes 2.27 МБ; **state_sha `061d90ab`, pred_sha `f4054390`
байт-идентичны между прогонами** (детерминизм).
Артефакт: `data/processed/models_v5/D5tcn/smoke/smoke-d5-cpu/`.

### 5.1 GPU-прогон на F4 (`RUN-20261204-D5tcn-F4`) — PASS (детерминизм), NO_GO (метрики)

Два независимых GPU-прогона (17:46 и 17:58, второй после фикса abstain-маски 0.0):
**байт-идентичны** — `predictor_sha ff9d3e96acfd`, `thr 0.3696725809401867`,
`precision 0.3663876368319382`, `EV −0.08073461158438386`, `AUC-PR 0.3667±0.0331`
(второй run_time 439.4 с). Адаптер: F4-fallback, 25 880 × 176 (8 core + 160 фич),
split 17 512/4 224/4 144, биекция 0 unmatched, O_*=0.

| метрика | значение |
|---|---|
| store / mode | F4 / F4-fallback |
| внутренний статус (train_w2-эквивалент) | **NO_GO** (`precision_below_min_precision`) |
| threshold / n_final / precision | 0.3697 / 3106 / **0.3664** |
| EV (внутр.) / WFCV PR-AUC | −0.0807R / **0.3667 ± 0.0331** (used_folds 6) |
| params / p_std_mean | 368 397 / **2.09e-05** (ансамбль ≈ 1 сид) |
| c_R_cash в predictions | **25 880/25 880 finite** (min 0.0010, max 0.1064) |
| conformal q / n_rejected_val / coverage | 0.6303 / **0** / 1.0 (вакуумно: дегенеративная калибровка) |
| run_time | 439.4–442.0 с |

**Судья v2 — val (первичная приёмка), p_raw, threshold, 10/мес, reclust (15 кластеров):**
n=4224, n_days=197, k_cap=93 → **n_selected=74**, rate **7.89/мес**,
p_min 0.99997.

| вариант | n_selected | precision | Wilson LB | EV (базис) | AUC-PR | selected_sha |
|---|---|---|---|---|---|---|
| **base** (predictions) | 74 | **0.27027** (20/74) | 0.1823 | **−0.3187R (c_R_cash)** | 0.3718 | `c25f3123…` |
| **±conformal** (abstain) | 74 | **0.27027** (20/74) | 0.1823 | −0.3187R (c_R_cash) | 0.3718 | `c25f3123…` (идентичен — 0 reject) |

Контроли val: always_long **0.3664** (1138/3106); random@20 **0.3703 ± 0.0479**
(seed min 0.297 / max 0.473) → **модель ≈ random, precision < base**.
per-seed prec (p_raw): 0.284/0.351/0.284/0.338/0.216 — шум; best-of-5 0.351 post-hoc.

**Сравнение с W2-on-F4 (`reports/eval-W2tcn1-val-reclust-val.json`):**

| метрика | W2-on-F4 | **D5-on-F4** | Δ |
|---|---|---|---|
| prec@k (k=74) | 0.2703 | **0.27027** | **0.0000 → lift 1.000 (parity)** |
| EV | −0.364R (c_R fallback) | **−0.3187R (c_R_cash)** | +0.045 (MED-1 A5 fix активен: базис честнее) |
| rate | 7.89/мес | 7.89/мес | 0 |

→ **Д5-на-F4 байт-в-байт воспроизводит W2** (та же модель/данные/протокол — это контроль
корректности harness: конформ-слой, per-seed, c_R_cash не изменили результат; единственная
разница — судья теперь считает EV по `c_R_cash`, MED-1 закрыт). **Lift = 1.000 < 1.20** →
stop-rule: **test не читать/не сжигать**. О_*-тест невозможен до постройки `f5.parquet` (TASK-A).

### 5.2 F5-прогон (`RUN-20261205-D5tcn-F5`) — NO_GO (главный результат цикла)

После постройки `f5.parquet` (полный 13-активный лейк, см. EXP-20261204-002):
store auto-F5, **182 фичи**, O_* NaN 186 764 → канал-0 маска.

| метрика | значение |
|---|---|
| store / mode | F5 / auto-F5 (182 фичи, O_*=22) |
| внутренний статус | **NO_GO** (`precision_below_min_precision`, thr=0) |
| threshold / n_final / precision | 0.0 / 3106 / **0.36638** |
| EV (внутр.) / WFCV PR-AUC | −0.0807R / **0.3637 ± 0.0328** (used_folds 6) |
| params / p_std_mean | 371 213 / **4e-05** (дегенеративная калибровка) |
| conformal q / n_rejected_val | 0.6319 / **25** (не вакуумен, но на шуме) |
| run_time / predictor_sha | 525.2 с / `ca27520258…` |

**Судья v2 — val (p_raw, threshold, 10/мес, reclust 15 кластеров), F5:**

| вариант | n_selected | precision | Wilson LB | EV (базис) | AUC-PR |
|---|---|---|---|---|---|
| **F5** (`eval-judge-D5tcn-F5-val-thr`) | 74 | **0.2973** (22/74) | 0.2053 | **−0.2351R (c_R_cash)** | 0.3699 |
| F4 (справка, §5.1) | 74 | 0.27027 | 0.1823 | −0.3187R | 0.3718 |

Контроли val: always_long **0.3664**; random@20 **0.3703 ± 0.0479** → **F5 ≈ random/base,
precision < base**. per-seed prec 0.270/0.351/0.297/0.311/0.297 — шум.

**ΔF5−F4:** AUC-PR +0.0000 (0.3699 vs 0.3718), prec +0.027, EV +0.084R — **все в пределах шума
→ O_* (22 опционные фичи) НЕ добавили ранжирующей информации** (lift ≈ 1.0). Это независимо
подтверждает T-02: блок O_* REJECTED (EXP-20261204-002).

### 5.3 Test

- **НЕ читался для селекции**; в predictions.parquet только report-only power-check строка
  (train_d5 пишет строку test_power, не гейт). test не сожжён.

## 6. Вердикт

**D5 = honest NO_GO на обеих сторах:**
- **D5-on-F4** (harness parity-контроль): судья val prec@74 **0.27027** ≈ base 0.3664 = random
  0.3703, `lift 1.000`, `EV −0.3187R` → воспроизводит W2 байт-в-байт.
- **D5-on-F5** (главный результат цикла): prec@74 **0.2973** < base 0.3664 < random 0.3703±0.048,
  `lift 0.81x`, `EV −0.2351R`; **ΔF5−F4 ≈ 0** → O_* не добавила ранжирующей информации.
- Гипотеза T-03 (`lift ≥ 1.20` на val) **НЕ подтвердилась** → NO_GO по stop-rule ADR-0023 T-04,
  ceiling-отчёт `reports/ceiling-OPTIONS-NO-GO.md`; **test не читался/не сожжён**; живая
  торговля запрещена.
- Подтверждает блокер #0 (стена в информации признаков): ни F4-расширение (S/K/B/V/Х/R/E),
  ни опционная поверхность O_* не дали устойчивого edge; конформ-abstention на дегенеративной
  калибровке ничего не добавляет. Единственный не дозакачиваемый источник — W3 forward-сбор
  (ADR-0022), идёт фоном.

## 7. Проверка

- `tests/test_dataset_v5.py` (16) + `tests/test_conformal_d5.py` (10) — новые; полный
  pytest **967 passed exit 0** (без регрессий).
- Smoke (CPU, реальный F4-срез, 1 шаг): 2 прогона **byte-identical** (state `061d90ab`,
  pred `f4054390`), c_R_cash finite, CUDA off, peak 144 МБ.
- GPU-детерминизм: 2 полный прогона с фиксом abstain-маски → **predictor_sha байт-идентичен**
  (ff9d3e96acfd) → прогон воспроизводим.
- Судья: base и ±conformal байт-идентично (selected sha `c25f3123…`), EV на `c_R_cash`
  (ev_basis подтверждён) — MED-1 A5 закрыт.
- Полный 3×2 verification (A1–A6) — **оркестратор** (тикет VER после документации);
  MDL-карта не нужна (NO_GO, прецедент P5–P8/EXP-20261203-009).

## 8. Решение и влияние на план

- **D5-on-F4 = NO_GO** (lift 1.000, prec ≈ random/base, EV<0) — harness готов и валидирован;
  конформ-abstention вакуумен на дегенеративной калибровке.
- **D5-on-F5 = NO_GO** (prec 0.2973 < base, EV −0.235R, lift 0.81x; ΔF5−F4 ≈ 0) — **O_* не
  починила калибровку и не добавила ранжирующей информации** (prec-здоровый прогноз:
  если O_* не даёт lift-ячейку ≥1.20 на блок-гейте T-02, TCN тоже не вытянет). Цикл
  PLAN-20261204 закрыт честным NO_GO: блок O_* REJECTED, TCN на F5 NO_GO, test не сожжён.
- **Следующий шаг (по PLAN-20261204):** цикл закрыт — ceiling-отчёт
  `reports/ceiling-OPTIONS-NO-GO.md`; research продолжается на всех доступных данных
  (по ADR-0023/0024 сессия не простаивает: следующие циклы идут на экранах/блоках из
  существующих лейков — oracle-headroom T0.3, блок `Q_*` 1m, вселенная/кривая I5,
  execution readiness; W3 forward-сбор ADR-0022 — фоном, не гейт). Цель/риск/сплит/геометрия не менялись.

## 9. Команды воспроизведения

```powershell
# тесты
.\scripts\run.ps1 -m pytest tests/test_dataset_v5.py tests/test_conformal_d5.py -q
# smoke (CPU, реальный F4, 1 шаг); детерминизм = 2-й прогон byte-identical
.\scripts\run.ps1 scripts\train_d5.py --smoke --config configs/train_d5.yaml
# GPU (одна очередь; повтор = byte-identical)
.\scripts\run.ps1 scripts\train_d5.py --run-id RUN-20261204-D5tcn-F4 --config configs/train_d5.yaml
# судья v2 — val, base / ±conformal
.\scripts\run.ps1 scripts\eval_harness.py --pred data/processed/models_v5/D5tcn/v1/RUN-20261204-D5tcn-F4/predictions.parquet --segment val --protocol threshold --max-trades-per-month 10 --score p_raw --cluster-calendar data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet --run-id judge-D5tcn-F4-val-thr
.\scripts\run.ps1 scripts\eval_harness.py --pred data/processed/models_v5/D5tcn/v1/RUN-20261204-D5tcn-F4/predictions_abstain.parquet --segment val --protocol threshold --max-trades-per-month 10 --score p_raw --cluster-calendar data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet --run-id judge-D5tcn-F4-val-thr-abs
# F5-реран (полный лейк, RUN-20261205-D5tcn-F5): та же GPU-команда (store auto-F5) + судья
.\scripts\run.ps1 scripts\train_d5.py --run-id RUN-20261205-D5tcn-F5 --config configs/train_d5.yaml
.\scripts\run.ps1 scripts\eval_harness.py --pred data/processed/models_v5/D5tcn/v1/RUN-20261205-D5tcn-F5/predictions.parquet --segment val --protocol threshold --score p_raw --cluster-calendar data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet --run-id judge-D5tcn-F5-val-thr
```

Артефакты: `data/processed/models_v5/D5tcn/v1/<RUN>/` (gitignored), отчёты
`reports/train_d5-<RUN>.{json,md}`, `reports/eval-judge-D5tcn-*-val-*.{json,md,parquet}`.
