# EXP-20261206-007 — W0: декомпозиция решения (потолки, власть теста, capacity) (PLAN-20261206b §2 W0)

- **Статус:** passed (W0 гейт пройден; verification 2/2 — по решению владельца 2026-12-06,
  reduced-scope A1+A2 для research-артефактов до первого кандидата)
- **Автор/оркестратор:** opencode (владелец: kvo2006)
- **Дата:** 2026-12-06
- **Git SHA:** см. коммит `exp(W0): ...` (ветка `wip/decomposition`, тег `decomp-W0-done`)
- **Конфиг:** не требуется (decomp_diag читает `touch_grid/.../pool.parquet`, `RN/v1/rn.parquet`,
  `touch-grid-...-econ.json`; dd_envelope — verified tool как есть)
- **Данные (манифест):**
  - `data/processed/touch_grid/v1/RUN-20261205-touchgrid1/pool.parquet` (sha `c27a2f9e…`, 56 052 строки);
  - `data/processed/features_v4/RN/v1/rn.parquet` (sha `ab30ec830d47…`, `q_rn_long/short`);
  - `reports/touch-grid-RUN-20261205-touchgrid1-econ.json` (576 клеток; sha `0cd7035c…`);
  - frozen long/short метки ADR-0020; test (day > 2025-09-26) исключён до агрегации.
- **Сплит:** не менялся (70/15/15); test read-only, не сжигался
- **GPU:** не требуется (CPU <1 c ×2 + dd_envelope 4×, каждая ~10 c)
- **Связанные ADR:** ADR-0020 (геометрия 1.0/1.65/H30), ADR-0024 (no-idle), ADR-0025 (two-tier)
- **Pre-registration:** TRIALS T-20261206-07 (до прогона), пакет N_trials = 7

## 1. Гипотеза (до прогона, T-20261206-07)

Декомпозиция решения на три рычага (A capacity / B тренд-пила / C сторона) воспроизводится как
артефакт с нуля (байт-якоря), потолки по каналам честно измеряются, связывающее ограничение
идентифицируется числом до запуска W1–W6.

Критерии (до прогона, TRIALS):
- якоря `T 0.9698 / either 0.7398 / chop 0.2300 / none 0.0302 / U 0.4088 / both 0` воспроизведены **0 mismatch**
  (×2 прогона байт-идентично, json sha);
- якоря supply `adm_30` = 10 883 пары / 1 053 дня / 10.34 в день / 217 в мес;
- `T/chop/none/U/supply` для всех 6 H × 8×12 клеток × 2 стороны;
- `N_eff` по дням (1 053 дня, перекрытие 30/30);
- оракульные потолки: side 2.00×; chop-avoidance при монетке `0.5·T'` → EV +0.2845R, `N_min` 26.4 ⇒ 7–8 слотов;
- `q_travel`/`q_dir` из `RN/v1` — ранжирующий тест (уровень смещён −0.089 → только ранг/перекалибровка);
- `dd_envelope` слоты 3/4/6/8 → вход в ADR по capacity;
- рабочий `H` = argmax `T` при `supply ≥ 60/мес` и `F ≥ 0.94` (правило зафиксировано ДО прогона);
- гейт W0: якоря 0 mismatch; per-H `T/p*/supply`; рабочий H; `q_travel` ранжирует `either` лучше константы —
  **FAIL = ошибка расчёта, а не рынка** (при no-ranking — только честная фиксация, не «дожатый» вывод).

## 2. Метод

- `scripts/decomp_diag.py` (pure + CLI, 6 багов исправлено в процессе, все детерминизм-локальные):
  `pair_frame` (long×short inner на (contract_id,day), segment=="test" исключён до агрегации, day→`datetime64[ns]`),
  `cell_stats`/`full_grid` (6 H × 8×12 клеток: T_travel/chop/none/both/U_y/supply/мес, pooled = either/2),
  `h_control_table` (T по паре + F из econ) + `working_h` (argmax T при supply ≥ 60 ∧ F ≥ 0.94),
  `p_star(N)=(1+7.5/N)/(1+b_net)`, `chop_coin_ceiling` (T' 0.74…1.0), `combo_ceiling` (A×B×C),
  `within_day_normalized_rank`/`day_block_corr_dist` (B=2000, seed 20261206, exact concat-Pearson по
  пер-дневным агрегатам) /`within_day_null_p` (999, внутридневная перестановка цели),
  `q_rank_tests` (q_travel = q_rn_long+q_rn_short ранжирует either; q_dir = q_rn_long/q_travel ранжирует
  y_long на пробеге).
- `tests/test_decomp_diag.py` (18 тестов): чистая математика + синтетика (состояния пар, идентичности
  масок, потолки из плана §0.3/§0.4, дебаг null/rank), байт ранг/N/EV-якоря.
- DD-оболочка: переиспользован **verified** `scripts/dd_envelope.py` как есть (4 прогона sequential,
  единый seed 20261205); параметр слотов = `--max-positions` (у CLI нет `--slots`).

## 3. Результаты (train+val; test исключён до агрегации; 0 mismatch ×2)

| Величина | получено |
|---|---:|
| H-таблица контроля 1.0/1.65 (T_travel / either / chop / none / supply/мес / F) | H5 {0.4391 / 0.0371 / 0.5238 / 258.5 / 0.5431}; H10 {0.6395 / 0.1075 / 0.2530 / 234.5 / 0.8064}; H20 {0.7264 / 0.1965 / 0.0771 / 230.2 / 0.9241}; H30 {0.7398 / 0.2300 / 0.0302 / 217.0 / 0.9452}; H45 {0.7510 / 0.2413 / 0.0077 / 179.5 / 0.9544}; H60 {0.7500 / 0.2490 / 0.0010 / 70.0 / 0.9699} |
| рабочий H (supply ≥ 60 ∧ F ≥ 0.94, argmax T) | **H = 45**; eligible [30, 45, 60]; H20 отсекается по F 0.924 |
| pooled / либо / потолок стороны | 0.3699 / 0.7398 / **2.00×** |
| p* @N10/20/22/30 (b_net 1.5690) | 0.6812 / 0.5352 / 0.5219 / 0.4866 |
| chop-coin ceiling | T'=0.85 → EV +0.0918R (N_min 81.7); T'=0.90 → +0.1561R (48.1); T'=0.97 → +0.246R (30.5); **T'=1.0 → +0.2845R, N_min 26.36, 7.28 слотов** |
| комбо A×B×C | 8-слот (T' 0.95/U' 0.53) precision 0.5035 → **EV +0.2935R**, N_min 25.55 ≤ 29.0 ✓; 6-слот (0.95/0.55) 0.5225 → +0.3423R, N_min 21.91 > 21.7 ✗; chop-only oracle 8-слот +0.2845R ✓ |
| власть теста | val either base 0.7365, day-block SE 0.0113, **min обнаруживаемый Δ = 0.0313** @ 1 053 дня, B=2000 |
| q_travel (ранжирующий) | corr within-day **+0.0199**, CI [−0.0019, +0.0401] — **CI покрывает 0 → no-ranking**; within-day null_p 0.029 (слабо в сторону ранжирования, не утверждается); bias уровня −0.0945 |
| q_dir | corr **−0.0124**, CI [−0.0329, +0.0084], null_p 0.907 → **no-ranking** |
| DD-оболочка (p5 мес @N30, p*, net) | слот 3: fill 8.05/мес, **−1.4837 %**; слот 4: 10.37, −1.5233 %; слот 6: 14.77, −1.5751 %; **слот 8: 17.62, −1.4740 %** — все ≥ −3 % (DD не связывает; связывает информация) |
| детерминизм | ×2 прогона `DECOMP-W0`/`DECOMP-W0-REPRO`: 0 mismatch, json SHA `4004fa575cac972d1540a4c73e6c0b0c65f65a999ed79f9b86b541def2b9926a` |
| леджджер | +2 строки W0 (chop-coin ceiling; RN q_travel NO-RANKING) |
| pytest | полный **1326 passed exit 0** (1308 + 18 новых) |

## 4. Вердикт W0

- **Гейт W0:** якоря 0 mismatch ✓; per-H `T/p*/supply` ✓ (таблица); рабочий H по правилу §0.6 ✓ (H=45,
  eligible [30,45,60], frozen H=30 остаётся контролем); `q_travel`: **CI [−0.0019, +0.0401] покрывает 0 →
  ранжирующей силы нет**, null_p 0.029 слабо — детерминированный расчёт, **не ошибка**: no-ranking
  фиксируется честно, без утверждения (важно для маршрута W0.5-fail: пивот идёт на hazard, не на q_dir — q_dir −0.0124).
- **Чтение:** связывающее ограничение — **информация** (oracle-потолок T0.3 0.9324 достижим; протокол не
  лимитирует). Capacity-рычаг подтверждён: 8 слотов не связывают DD (p5 −1.474 %), честный fill 17.6/мес vs
  идеализированные 29; реальный гейт N идёт по информации (T′/U′), а не по слотам.
- **Следующий ход (по плану, условно):** W0.5 kill-test (T-20261206-07b) → PASS → W1 (T-20261206-08);
  partial 0.80–0.85 → канал только в паре с W2/W4; **< 0.80 → пивот на W4(hazard)+q_travel/q_dir** c ceiling-отчётом.

## 5. Воспроизведение

```
.\scripts\run.ps1 scripts\decomp_diag.py --run-id DECOMP-W0
.\scripts\run.ps1 -m pytest tests\test_decomp_diag.py -q        # 18 passed
.\scripts\run.ps1 scripts\dd_envelope.py --long-labels data\processed\labels_v2\RUN-20261203-W02lab-1\long --short-labels data\processed\labels_v2\RUN-20261203-W03lab-short\short --front data\reference\front_v2\RUN-20261201-062645-b199927\front_calendar.parquet --families-config configs\contract_families.yaml --econ-json reports\touch-grid-RUN-20261205-touchgrid1-econ.json --run-id DECOMP-W0-s8 --ns "8,13,20,30" --max-positions 8 --seed 20261205 --payoff-cost net
```

Отчёты: `reports/decomp-DECOMP-W0.{json,md}`, `reports/dd-envelope-DECOMP-W0-s{3,4,6,8}.{json,md}`, 2 строки
леggера `reports/lift-ledger.{json,md}`.
