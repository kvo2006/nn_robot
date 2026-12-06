# EXP-20261206-002 — W2: динамический side-selector из PIT-drift-признаков (PLAN-20261206 §2)

- **Статус:** **FAIL** (pre-reg T-20261206-02; verification 2/2: A1 репро + A2 code-review — см. тикет VER)
- **Автор/оркестратор:** opencode (владелец: kvo2006)
- **Дата:** 2026-12-06
- **Git SHA:** ветка `wip/lift-program`, коммит волны W2 (см. git log)
- **Конфиг:** `SideSelectorConfig` (defaults) — folds 7, purge 30/embargo 5, n_estimators 500, lr 0.05,
  max_depth 4, deterministic_histogram, device cuda, seed 20261206; гейт: acc ≥ 0.62, CI LB ≥ 0.56
  (⇔ L_side ≥ 1.20×), WFCV ≥ 4/5 (>0.55), within-day null p ≤ 0.05 (999), ≥5/7 лет > 0.55,
  EV_net > 0 @ rate ≥ 7.5/мес, stress ×1.5 > 0; частичный PASS 0.56–0.62 → фича в стек W4/W6.
- **Данные (манифест):**
  - пары сторон `data/processed/side/v1/side.parquet` (**10 883**, sha `1130b021…`) из long
    `RUN-20261203-W02lab-1` + short `RUN-20261203-W03lab-short` (frozen ADR-0020/0021);
  - drift-признаки `data/processed/side_drift/v1/drift.parquet` (**18 фич**, PIT ≤ D−1, sha `7aaad14a…`);
  - front-календарь `data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet`;
  - издержки через `attach_costs_to_labels` на long-фрейме (симметрия геометрии → `c_R`/`c_R_cash`
    общие для обеих сторон).
- **Сплит:** не менялся (train/val по `day <= 2024-07-26` / `<= 2025-09-26`); **test (day > 2025-09-26)
  не читался и не сжигался** (fail-fast в CLI: `assert day <= VAL_END`).
- **GPU:** CUDA (xgb `deterministic_histogram`, bf16 не используется — деревья), ~1–2 мин/прогон;
  только одна GPU-очередь.
- **Связанные ADR:** ADR-0020 (геометрия), ADR-0021 (short+пул), ADR-0024 (no-idle), ADR-0025 (two-tier).

## 1. Гипотеза (pre-registered, до прогона)

Сторона на паре `(contract_id, day)` — **динамическая** величина `d_y = y_long − y_short` — не может быть
предсказана статически (уже измерено: per-asset 1.008×, expanding-PIT 0.998×), но PIT-признаки
`features_drift` (18 шт.: каry/наклон кривой, momentum в ATR, vol-adjusted trend, кросс-моментум,
ставки/курсы, days-to-expiry) могут дать **динамический** лифт ≥ гейта:

- `accuracy ≥ 0.62` (доля правильного выбора стороны на dy-строках val), 95 % day-CI LB ≥ 0.56;
- WFCV (purged) ≥ 4/5 фолдов с fold-accuracy > 0.55;
- within-day perm-null p ≤ 0.05 (999 реп), ≥ 5/7 лет > 0.55;
- судья v2 (threshold, cap 10/мес, `c_R ≤ 0.10`, per-row `t1_ts`, cluster = family): `EV_net > 0`
  при rate ≥ 7.5/мес и stress ×1.5 > 0;
- частичный PASS 0.56–0.62 → score как фича в стек W4/W6.

## 2. Метод

- `src/nn_robot/data/side_labels.py` (pre-W2): построение пар + `d_y`; `features_drift.py`: 18 PIT-фич
  (окно до D−1, `searchsorted`-семантика), байт-детерминизм.
- `src/nn_robot/models/side_selector.py` (новая, волна W2): `SideSelectorConfig`; `d_y_nonzero`,
  `longwin_target=(d_y==+1)`, `side_decision` (порог 0.5 на `p_calibrated`), `side_correct`;
  `accuracy_ci_by_day` (day-block bootstrap, B=2000, seed 20261205); within-day perm-null (999)
  и max-cell (199) на общем `_shuffle_within_day`; `accuracy_by_year` (train — OOF-calibrated,
  val — holdout-calibrated); `wfcv_side` поверх `wf_cv_folds_v2` (fold 0 = warm-up/NaN);
  `fit_xgb` (XGBoost-GPU, `deterministic_histogram`, target = longwin); `fit_calibration`
  (Platt на WFCV-OOF, `CalibrationConfig(method="platt")`); `build_side_predictions`
  (схема 9 канонических + `t1_ts`/`c_R_cash`/`side`).
- `scripts/train_side_selector.py` (CLI, новая): load/join (пары + drift + per-side `t1_ts` из
  long/short-лейблов + costs с long-фрейма) → PIT-assert `day <= 2025-09-26` → WFCV (train dy) →
  final fit (train dy) → Platt → gate-метрики на val → `build_side_predictions` →
  **канонический судья v2 как отдельный subprocess** (`scripts/eval_harness.py`, `--score` default
  `p_raw`, protocol threshold, cap 10/мес, `c_R ≤ 0.10`, `--holding-ts-col t1_ts`) →
  stress ×1.5/×2 (`judge_metrics` на масштабированных `c_R`/`c_R_cash`) → отчёты + артефакты.
- Абляция `--with-asset`: +15 one-hot-активов (диагностика «может ли статический приор вернуть лифт»).
- Исправленный в волне дефект моста к судье: **`day` обязан быть `datetime64[ns]`**. Строковый `day`
  в pandas≥3 парсится в `datetime64[us]` (asi8 ≈ 1.7e15), а `t1_ts` — `datetime64[ns]` (1.7e18):
  `_union_day_rank` судьи получал два разномасштабных множества → ранги не интеркалировали →
  все 3 слота портфеля занимались на 1-й день val (rate 0.32/мес вместо ~10). Канонические
  predictions-фреймы всех прошлых волн хранят `day` как `datetime64[ns]`; фикс — нормализация
  `day` в `build_side_predictions` (единая точка). Регрессионный тест добавлен.

## 3. Результаты (validation, канон `W2SIDE3`)

| Гейт (T-20261206-02) | значение | целевое | ok |
|---|---:|---:|---|
| accuracy (val dy) | **0.5042** | ≥ 0.62 | ✗ |
| 95 % day-CI LB | 0.4680 (CI [0.468, 0.542], n_days 190, n_rows 1557) | ≥ 0.56 | ✗ |
| L_side = 2·acc | **1.0083** | ≥ 1.20 | ✗ |
| WFCV (purged, fold-acc > 0.55) | 1/6 (фолды [0.495, 0.502, 0.432, 0.507, 0.569, 0.525]; fold 0 — warm-up) | ≥ 4/5 | ✗ |
| within-day null p | **1.000** (null_std 0.0 — решение константно) | ≤ 0.05 | ✗ |
| max-cell null p | 0.005 (GD 0.7727; бонус, 199 реп) | ≤ 0.05 | ✗ |
| by-year | 1/7 лет > 0.55 (2023-train 0.604; 2024/2025 val 0.5079/0.4912) | ≥ 5/7 | ✗ |
| судья EV_net | **−0.2429 R** (CI [−0.466, +0.019]) | > 0 | ✗ |
| rate | 9.91/мес (n_selected 93/1552 cost-ok) | ≥ 7.5 | ✓ |
| stress ×1.5 EV | **−0.1428 R** (×2 −0.0249) | > 0 | ✗ |
| **ВЕРДИКТ** | — | — | **FAIL** |

Ключевая фактура (честная, антisentive к протоколу):
- **Модель вырождена:** весь val `p_raw > 0.5` (min 0.500014) → судья фактически «всегда long»;
  Platt сжимает `p_calibrated` в [0.5134, 0.5206] (2114 уникальных значений нет, полоса узкая).
  Это не артефакт калибровки: даже сырой `p_raw` не даёт ни одной short-решения.
- **Судья:** precision **0.2903** (n=93, Wil LB 0.2079) < random **0.3355 ± 0.0307** < always_long
  **0.3402** → top-k по `p_raw` **анти-отбирает** (худше случайного выбора).
- **Gradient-check (добавлен в отчёт):** spearman(p_raw, longwin|dy) = **+0.0337**, roc_auc =
  **0.5194** (val, n_dy 1557) — ранжирующий сигнал в сыром score практически нулевой.
- **Абляция с-активами** (`W2SIDE3A`, 33 фичи): roc_auc 0.5149, acc 0.5042 — статический приор
  лифта не даёт (согласуется с мёртвой статической стороной 1.008×).
- **Правило-бейзлайн (sign(carry)×sign(trend)):** accuracy 0.4583 (n 624, coverage 29.5 %) — ниже 0.5.

Детерминизм: 2 полных GPU-прогона (`W2SIDE3`, `W2SIDE3R`) → `predictions.parquet` SHA256
**идентичны** — `39c20f83eff3aa60c2ba816a72b714a76af432a3d1e695b4fdc4f4e86de73edf`.

## 4. Test

Не запускался, не сжигался (read-only: assert `day <= 2025-09-26` в CLI; test — будущая единственная
точка). Цель/риск/сплит/геометрия не менялись.

## 5. Леджджер (строка W2)

`reports/lift-ledger.md` добавлена строка:

| channel | seg | base | L | CI | null_p | WFCV | by-year | EV_net | EV_CI | F | rate | state |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| drift side GBDT (18 PIT) | val | +0.500 | +1.008 | [0.468, 0.542] | 1.000 | 1/6 | 1/7 | −0.243 | [−0.466, +0.019] | +0.935 | 9.9 | **FAIL** (no dynamic side signal) |

## 6. Вердикт

**FAIL** — честный, с доказательствами: динамический side-selector на 18 PIT-признаках не даёт
точности выше монетки (0.5042, CI LB 0.468), вырождается в «всегда long», judge-выборка хуже
случайной (0.29 < 0.335), EV < 0 и под stress < 0, WFCV 1/6, within-day null p = 1.0.
**acc < 0.56 → не тянет даже частичный PASS → не фича для стека W4/W6.** Канал стороны
(PLAN §0.4: потолок 2.00× от pooled) информационно закрыт теми же данными, что и P1/P9-каналы:
сигнал для выбора стороны не в наблюдаемых daily-приорах. Это **не** дефект протокола/судьи
(oracle 0.9324 @ 7.9/мес — потолок достижим, стена — в информации фич).
**2 проверки (A1 + A2, слепо) — см. VER-20261206-001.** test не сожжён, цель/риск/сплит не менялись.

## 7. Команда воспроизведения

```powershell
.\scripts\run.ps1 scripts\train_side_selector.py --run-id W2SIDE3      # канон (GPU)
.\scripts\run.ps1 scripts\train_side_selector.py --run-id W2SIDE3R     # репро (байт-идентичен)
.\scripts\run.ps1 scripts\train_side_selector.py --with-asset --run-id W2SIDE3A   # абляция
.\scripts\run.ps1 -m pytest tests\test_side_selector.py tests\test_side_labels.py tests\test_features_drift.py -q
```

Полный pytest (весь репозиторий): **1152 passed exit 0**.

## 8. Дальше (T-20261206-03, следующий информационный блок)

- **W3 (PLAN §3): риск-нейтральная `q_rn = P(TP раньше SL)` из опционной поверхности**
  (24.36M строк опционного лейка `RUN-20261204-142502-dbebb05`; Breeden–Litzenberger / смесь
  логнормалей + Монте-Карло на GPU): калибровка `y` vs `q_rn`, премия `y − q_rn`, селекция по
  терцилю (verbatim W1-гейт). Это «чужая модель» (мера), а не переработка агрегатов `O_*`.
- W4 (плотная решётка 29.8M), W5 (лог-сигнатуры), W6 (meta-labeling) — по плану, без простоя (ADR-0024).
