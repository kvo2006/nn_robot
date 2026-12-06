# EXP-20261206-004 — W4: плотная решётка геометрий как супервизия (argmax EV̂ по 576 клеткам) (PLAN-20261206 §4)

- **Статус:** **FAIL** (pre-reg T-20261206-04; verification 2/2: A1 репро + A2 code-review — см. VER-20261206-003)
- **Автор/оркестратор:** opencode (владелец: kvo2006)
- **Дата:** 2026-12-06
- **Git SHA:** ветка `wip/lift-program` (HEAD до коммита волны W4 — см. git log; волны W1–W3: теги `lift-W1..3-done`)
- **Конфиг:** `configs/train_multigeom.yaml` — MultiGeomConfig (hidden [256] → embed 128, dropout 0.15, epochs 30,
  lr 1e-3, batch 256, CUDA bf16 AMP, seeds [7,11,15,19,23], quantiles [0.1..0.9] (диагностика), head {pinball 0.1,
  bce 1.0}, include_na_flags, sample_weights, min_cell_train_n_cost_ok 300, max_cost_r 0.10, WFCV 7/purge7/embargo5
  require 6, control 1.0/1.65/30, judge threshold cap 10/мес c_R≤0.10 holding 7 max_pos 3 score p_raw t1_ts,
  n_trials_deflate 576).
- **Данные (манифест, входы НЕ пересчитывались):**
  - `data/processed/touch_grid/v1/RUN-20261205-touchgrid1/pool.parquet` (sha `c27a2f9e…`, 56 052 строки
    front-dedup × side; колонки tp_<12>/sl_<8>/adm_<6>/cR_<8>/cOk_<8> = 576 геометрий + идентичность
    contract_id/day/side/asset/segment/entry/atr_pct/horizon/i);
  - `data/processed/features_v4/F4/v1/f4.parquet` (sha `6046ecd4abc7…`, 168 колонок, сплит 17 512/4 224/4 144);
  - `reports/touch-grid-RUN-20261205-touchgrid1-econ.json` — только архив/санити, в решение НЕ входит
    (пейоффы из train-распределения r_multiple).
- **Сплит:** не менялся (train/val по `day <= 2025-09-26`); **test (day > 2025-09-26) не читался**
  (load_joined жёстко дропает test + fail-fast `day.max() > 2025-09-26`).
- **GPU:** CUDA (RTX 5060 Ti, bf16 AMP, детерминизм включён); одна очередь.
- **Связанные ADR:** ADR-0017 (edge-гейт, lift-единицы), ADR-0020 (геометрия 1.0/1.65/30 — контроль ΔL),
  ADR-0024 (no-idle), ADR-0025 (two-tier).

## 1. Гипотеза (pre-registered, T-20261206-04, до прогона)

Плотная решётка 576 геометрий (8 k_sl × 12 k_tp × 6 H) несёт **супервизию сверх одной frozen-метки**:
модель, предсказывающая `r_multiple` по каждой клетке и выбирающая `argmax EV̂` на строку, даёт лифт
прецизии на отобранных сделках против контроля (frozen 1.0/1.65/30) **на тех же выбранных строках**:

- гейт: **`L ≥ 1.25×` ИЛИ `ΔL ≥ +0.12`** (в ×-единицах, конвенция W3, те же выбранные строки — TRIALS §7 amend);
- **`EV_ci_95` не накрывает 0**; **stress ×1.5 > 0**; дефлейтинг `selection_bias.py` N=576.
- Частичный PASS 1.12–1.25 → фичи в стек W4/W6.

## 2. Метод

- `src/nn_robot/models/multigeom_v1.py` (новая): общий энкодер (MLP) по F4 + **факторизованная голова**
  (k_sl, k_tp, H) × сторона; выходы — 5 квантилей `r_multiple` (pinball, только диагностика) + `P(y=1)` (BCE).
  `cell_index(k_sl,k_tp,H)` → 0..575; `build_dense` строит по pool столбцы `y`/`r`/`t1`-индексы обращения
  первой границы (TP/SL/H) по `tp_<ktp>`/`sl_<ksl>`/`adm_<H>`; **timeout/гэп → `r_multiple = −1`**
  (TIMEOUT_R; конвенция touch-grid, консервативная); SL-first при одновременном касании.
  `cell_stats_train` — `g_win=E[r|win]`, `g_loss=E[r|loss]` **только по train**;
  `ev_matrix` = **`p̂·g_win − (1−p̂)·|g_loss| − c_r`** (издержки РОВНО один раз; формула
  `p̂·(1+b_net)−1−ĉ_R` ЗАПРЕЩЕНА — b_net уже net; в r_multiple нет exit-слиппеджа → net = r − c_R);
  `decide_cells` — argmax по `EV̂`, ограниченный `cOk_<k_sl> ∧ adm_<H> ∧ train_n_cost_ok≥300`; нет
  eligible-клетки → no-trade. `t1_matrix` — per-cell день первого касания (tp/sl/H) → `datetime64[ns]`.
- `scripts/train_multigeom.py` (CLI, новая): load/join → dense → grid-матрицы (c_ok/c_r/adm из pool) →
  WFCV-диагностика (PR-AUC по контрольной клетке) → final fit на full train → per-seed EV̂:
  score строки = `EV̂` выбранной клетки (`argmax`), `p_raw` = EV̂, `p_calibrated` = EV̂-ранг-percentile;
  `build_predictions` → judge-фрейм **PREDICTIONS_SCHEMA_V2 + t1_ts + c_R_cash + y_control
  (frozen 1.0/1.65/30 метка строки)** → `predictions.parquet`.
  → **канонический судья v2 (subprocess eval_harness.py**, threshold, cap 10/мес, c_R≤0.10, t1_ts, score p_raw)
  → stress ×1.5/×2 (`judge_metrics` на масштабированных c_R/c_R_cash) → гейт → леджджер → отчёты.
- **Гейт-ΔL (TRIALS §7 amend, 2026-12-06, pre-canonical):** `base_always_long` = judge always_long precision
  (occupancy-база выбранных клеток, pooled mean chosen-cell y по cost-ok val); `prec_ctrl_same` = mean
  `y_control` по **тем же выбранным судьёй сделкам**; `L_ctrl = prec_ctrl_same/base`;
  **`ΔL = (precision − prec_ctrl_same)/base` — в ×-единицах** (конвенция W3: ΔL = 1.080−1.008 = +0.072);
  прямое сравнение «lift − raw-проб.» = единичный микс, ЗАПРЕЩЕНО (red-team: старое dL = L − 0.3664 ≈ +0.578
  тривиально проходило бы). Round-trip: прямой `judge_metrics(val_frame)` == CLI JSON (один источник истины),
  `_assert_close` fail-fast; выбранные сделки несут `y_control` для честной базы.
- **Факт в коде:** `y_control` добавлена в `build_predictions` **и в возвращаемый селектор колонок** —
  первый вариант кода строил колонку, но отбрасывал её в `out[...]` (найдено поведенческим probe-тестом,
  не глядя на тесты; регрессия добавлена).

## 3. Результаты (validation, канон `RUN-20261206-w4canon`; репро `w4canon2` — байт-идентичен)

| Гейт (T-20261206-04) | значение | целевое | ok |
|---|---:|---:|---|
| WFCV PR-AUC (контроль-клетка), per seed | 0.3733/0.3738/0.3777/0.3763/0.3717 (7/7 фолдов) | — (диагностика) | — |
| judge precision | **0.3704** (n_selected 81) | — | — |
| base_always_long (occupancy) | 0.3790 | — | — |
| control_base (frozen 1.0/1.65/30, cost-ok val) | 0.3664 | — | — |
| prec_ctrl_same (выбранные сделки) | 0.3704 | — | — |
| **L = precision/base** | **0.9772** | ≥ 1.25 | ✗ |
| **ΔL (×, те же строки)** | **+0.0000** (L_ctrl 0.9772) | ≥ +0.12 | ✗ |
| EV_net | +0.0425 R (CI [−0.380, +0.507]) | > 0 и CI ∌ 0 | ✗ |
| rate | 8.63/мес | ≤ 10 (cap) | ✓ |
| stress ×1.5 EV / ×2 EV | **−0.1546 / −0.0669** | ×1.5 > 0 | ✗ |
| deflated AUPR (N=576) | E[max|null] 0.1959, p_beat_max 7.2e-09 | — | — |
| **ВЕРДИКТ** | — | — | **FAIL** |

Фактура (честна, устойчива к протоколу):
- **ΔL = +0.0000**: контроль (frozen 1.0/1.65/30) на **собственных выбранных сделках модели** даёт ту же
  прецизию 0.3704, что и выбранные геометрии → argmax-выбор геометрии **не добавляет ничего** к
  фиксированной мороженой геометрии на том же пороге. Это строже исторических баз (W2 1.008 / W3 1.080 —
  другие вселенные): на одной вселенной и одних строках лифт модели = 1.0.
- precision (0.3704) ≈ base (0.3790) ≈ контроль-база (0.3664) → **модель не отличима от случайного выбора
  геометрии/строки**; WFCV-диагностика всех 5 сидов ≈ base-rt.
- EV_net +0.0425R положителен точечно, но CI [−0.380, +0.507] широко перекрывает 0, stress ×1.5/×2 − EV < 0
  → экономика не устойчива.
- test не читался/не сжигался (0 test-строк, day max 2025-09-25, fail-fast в load_joined).

Детерминизм: **2 полных GPU-прогона (`w4canon`, `w4canon2`) → `predictions.parquet` SHA256 идентичен** —
`161cc9c8a8287958580cd2c13cab91994d452262b6c3b6b42b5f63a146701f5f`; eval-json `36309b20e0b36f71` (оба
прогона), WFCV/judge/bases/гейт байт-совпадают.

## 4. Test

Не запускался, не сжигался (0 test-строк в predictions.parquet; read-only: assert `day <= 2025-09-26`).
Цель/риск/сплит/геометрия не менялись.

## 5. Леджджер (строка W4)

`reports/lift-ledger.json` добавлена строка (source of truth; `.md` — ровно та же):

| channel | seg | base | L | dL | CI | null_p | WFCV | by-year | EV_net | EV_CI | F | rate | state |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| multigeom-576 (argmax EV̂) | val | 0.3790 | 0.9772 | +0.0000 | [0.2592, 0.5000] | 7.2e-09 | 7/7 | 21736 rows | +0.0425 | [−0.380, +0.507] | 0.935 | 8.63 | **FAIL** (ΔL=0 vs frozen-control на тех же сделках) |

## 6. Вердикт

**FAIL** — честный, с доказательствами: плотная решётка 576 геометрий + argmax EV̂ не даёт лифта против
frozen-контроля **на тех же выбранных сделках** (ΔL = +0.0000 < +0.12; L 0.9772 < 1.25), EV-асимметрия не
устойчива (CI ∋ 0, stress ×1.5/×2 < 0), WFCV всех 5 сидов ≈ base. Модель не получает преимущества от
выбора геометрии на строку: стена — в информации фич (как W2/W3/P9), а не в форм-факторе супервизии.
**2 проверки (A1 репро + A2 code-review) — см. VER-20261206-003.** test не сожжён, цель/риск/сплит не менялись.

## 7. Команда воспроизведения

```powershell
.\scripts\run.ps1 scripts\train_multigeom.py --run-id RUN-20261206-w4canon   # канон (GPU)
.\scripts\run.ps1 scripts\train_multigeom.py --run-id RUN-20261206-w4canon2  # репро (байт-идентичен sha 161cc9c8…)
.\scripts\run.ps1 -m pytest tests\test_multigeom.py -q                       # 17 passed
```

Полный pytest (весь репозиторий): **1218 passed exit 0**. Артефакты:
`data/processed/models_v4/train_multigeom/v1/RUN-20261206-w4canon/{predictions,run,manifest,scaler_stats}.json|parquet`,
`reports/train_multigeom-RUN-20261206-w4canon.{json,md}`, `reports/eval-w4-RUN-20261206-w4canon-val.{json,md}`.

## 8. Дальше (T-20261206-05/06)

W5 (лог-сигнатуры пути, ур. 2–3, null «перемешать приращения внутри дня») → W6 (meta-labeling +
EV-ранжированный портфель + capacity `dd_envelope`). Проверка 2/2 (A1+A2) для каждого research/FAIL-артефакта
(Решение владельца 2026-12-06); полная 3×2 — только при кандидате перед merge в `main`.
