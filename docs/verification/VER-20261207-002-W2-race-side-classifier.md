# VER-20261207-002 — W2: race-of-times side classifier `race_side.py`/`race_times.py`/`train_w2_race.py` (T-20261206-09, reduced-scope 2/2) — ЗАКРЫТ 2/2 PASS

- **Артефакт:** `src/nn_robot/models/race_side.py` (new), `src/nn_robot/data/race_times.py` (new),
  `scripts/train_w2_race.py` (new), `configs/train_w2_race.yaml` (new),
  `tests/test_race_side.py` + `tests/test_race_times.py` (**47 тестов**); канонический прогон
  `RUN-20261207-W2` + репро `RUN-20261207-W2REPRO2` (**байт-идентичны**: pred sha
  `30be70e58e335f661cc3d446b62ca0b25789186932a9fba8872b4d1fa60bf7f8`);
  отчёты `reports/race-W2-RUN-20261207-W2.{json,md}` (+REPRO2),
  `reports/eval-race-RUN-20261207-W2-val.{json,md}`; EXP-20261207-002; MDL-20261207-001;
  TRIALS T-20261206-09 → **выполнен → FAIL**; леджедр-строка `W2-race` FAIL (L 0.9873, EV −0.110R);
  полный pytest **1389 passed exit 0** (1342 + 47).
- **Git SHA:** коммит волны W2 будет `***` (после интеграционного коммита); канон и репро прогонялись
  на `wip/decomposition` HEAD `47d4969` + незакоммиченные новые файлы (детерминизм подтверждён
  повторным прогоном тех же файлов — RULES §7 / run.json git field отражает HEAD).
- **Критерии приёмки (pre-registered, TRIALS.md T-20261206-09 + SpecAudit-аменда `47d4969`):**
  population = T-either пары (`y_control`, frozen 1.0/1.65/H30); truth `y_control`;
  `accuracy ≥ 0.53` ∧ day-block 95% CI LB `> 0.50` ∧ `ΔL := (acc_model − acc_naive)/acc_naive ≥ 0.05`
  (монетка = train-пиннинг мажоритарной стороны) ∧ within-day null p `≤ 0.05` (999, seed 20261206)
  ∧ purged WFCV `≥ 4/5`. FAIL → сторона остаётся монеткой (`U' = 0.50`), путь через `T'`.
  Frozen inputs (labels/F4/pool/touch_grid/oracle) не трогаются; test не читается.
- **Ключевые числа (канон `RUN-20261207-W2`, судья v2 val threshold cap 10/мес c_R≤0.10 t1_ts cluster=family):**
  accuracy **0.49775208734746307**, day-CI **[0.4616421242889799, 0.5312333214299275]** (LB 0.4616,
  190 дн, n 1557), acc_naive **0.50417469492614** (train-pinned side +1), **ΔL −0.012738853503184646**;
  within-day null p **0.214** (null_mean 0.4926, std 0.0061, max 0.5157); WFCV **5/5** (fold-acc
  0.511/0.543/0.513/0.510/0.534); судья prec **0.3441** (Wil LB 0.2554), **EV_net −0.110R**
  (CI [−0.3521, +0.1455] ∋ 0), rate 9.91/мес, AUC-PR 0.3829; random 0.3344±0.038 / always_long 0.3344;
  stress ×1.5 **−0.170R** / ×2 **−0.101R**; max-cell rule-null p **0.005** (report-only;
  `carry_z_252:lo@0.75`, observed 0.5986 vs null 0.5500±0.0014). M3: `n_T` 1557, `n_excl_neither` 557,
  `n_tie` 0, `n_cens` 0, `n_excl_both` 0. MED-7 (report-only): `p_composed` 0.4192, E[r|win] +1.65,
  E[r|lose] −1.011, EV_measured +0.314R gross, N_min 23.9/мес.
  **Вердикт: GATE FAIL полный (все биты кроме WFCV 5/5).**

## Волна 1 — A1 (Reproducer): PASS

- **Байт-репро:** независимый повторный прогон `--run-id RUN-20261207-W2REPRO2` → `predictions.parquet`
  sha256 **идентичен** канону (`30be70e5…`), блоки report JSON (`gate`, `m3`, `maxcell_rule_null`,
  `economics_med7`, `stress`) **1-в-1 совпадают**; `n_train_T` 6494 / `n_val_T` 1557 оба прогона.
- **Независимый пере-счёт с нуля (на сырых входных паркетах, без импорта логики CLI):**
  - якоря популяции: пары 10 883 / 1 053 дн, either 0.7398, chop 0.2300, none 0.0302, both 0,
    pooled (yl+ys)/2 = 0.3699, val T = 1557 — совпали с `decomp_diag`/leadger;
  - accuracy/dL/naive через **производственный `race_gate` на независимо восстановленных
    `day_vt/dec_cal/dy_vt`** (контроль-клетка 1.65/1.00/H30 из `pool.parquet` + `side`/`y` из
    `predictions.parquet`) — **байт-идентично**: 0.49775208734746307, CI
    [0.4616421242889799, 0.5312333214299275], naive 0.50417469492614, dL −0.012738853503184646,
    null p 0.214 (все 12 знаков совпали с отчётом);
  - ручной ресэмплинг day-block (B=2000, seed 20261206, multinomial по дням + `nanpercentile`) —
    CI **совпал** [0.461642124, 0.531233321];
  - ручной within-day null (999, seed 20261206): mean 0.4927/std 0.0061, p 0.237 vs 0.214 —
    **статистическое совпадение** (разброс частичных перестановок), оба ≫ 0.05 → FAIL устойчив;
  - F4-покрытие val T: 100 % (достижимые val T-строки с конечным признаком — все 1557).
- **pytest:** полный 1389 passed exit 0; новые 47 тестов (`test_race_side`/`test_race_times`) passed.
- **test не читался:** 0 test-строк в паре (day max 2025-09-25), CLI assert `day ≤ VAL_END`; в отчётах
  gate-популяция = val T 1557 без test-вклада.

## Волна 1 — A2 (Code-review): PASS

- 10/10 пунктов PASS: (1) whitelist MED-6 ровно `{C_*,K_*,X_*,e_*}` (36) + saw = 37, `check_whitelist`
  fail-fast; (2) ban-assert (y/y_control/t1_control/barrier_control/entry/atr_pct/cR_*/cOk_*/
  horizon/tp_1.00/sl_1.00/t1_ts/side/O_*/RN/q_rn) в `assemble_features`; (3) PIT: фичи только ≤ D−1,
  saw-эталон — train, порог quantile — по train-половине; assert `day ≤ 2025-09-26` и `pair_frame`
  исключает test; (4) truth = `y_control` (pool ≡ F4, 25 880/25 880); популяция accuracy = val T,
  M3-счётчики честно отчитываются (`n_excl_neither` 557); (5) WFCV наследует `side_selector.wfcv_side`
  (7 фолдов/purge 30/embargo 5/min_train_frac 0.30, `require_used_folds` ≥4, `n_used`/`n_pass` логируются);
  (6) Platt на OOF train T; (7) судья-мост корректный: `build_side_predictions` даёт `day` как
  `datetime64[ns]` (единая точка нормализации, `_union_day_rank` 1-в-1), `--holding-ts-col t1_ts`,
  `--cluster-calendar` front (обрезает по семейству); (8) ns-day — единственная choke point;
  (9) издержки: `attach_costs_to_labels` на long-фрейме (симметрия геометрии) → стоимость 0 из 10 883 NaN;
  (10) стресс ×1.5/×2 масштабирует только `c_R`/`c_R_cash` в судье, gates/CLI — тот же модуль
  `eval_harness`.
- **Замечания LOW (приняты задокументированно, код после вердиктов НЕ менялся):**
  - LOW-1 (race_side): `maxcell_rule_null` использует `np.nanquantile` на всей колонке (train-эталон
    для quantile не фиксирован отдельно — семантика rule-null report-only, не влияет на gate);
  - LOW-2: в `race_gate` блок `out |= {acc_naive...}` дублирует naive-вычисление
    (`race_gate` сам и CLI-`nv`) — эквивалентен, чистота кода;
  - LOW-3 (INFO): `decision_threshold=0.5` на calibrated-вероятности — side решения вырождаются почти
    константно-long на val (152 short на 2114 val) — согласуется с FAIL, не маскирует.
- **Наблюдение (интерпретация, вердикта не меняет):** persisted `p_calibrated` = `max(p,1−p)`
  (confidence, всегда ≥0.5) — решение реконструируется по колонке `side`; при независимой репродукции
  нужно использовать `side`+`y`, а не `p_calibrated≥0.5`.

## Итог

- **Волна 1 (A1+A2): 2/2 PASS.** Reduced-scope 2/2 по решению владельца 2026-12-06 для research-волн
  до первого кандидата; полный 3×2 — только при кандидате и перед merge в `main`
  (TRIALS «Решение владельца»; RULES §10.5). Запущены слепо (A1 через независимый повторный прогон +
  независимый пере-счёт; A2 через слепое ревью против спецификации, вердикты не подсказывались).
- Блокирующих замечаний: 0 (все LOW задокументированы, не меняют FAIL).
- Код/данные/метрики после вердиктов не менялись; test не читался/не сжигался;
  frozen labels/F4/pool/touch_grid не тронуты; живая торговля запрещена (G7/G8).
- Решение оркестратора: **PASS (2/2)** — артефакт честный, FAIL задокументирован;
  сторона остаётся монеткой (`U' = 0.50`); W4 не триггерится (нет кандидата).
- Подпись/дата: оркестратор opencode, 2026-12-07.
