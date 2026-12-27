# VER-20261227-002 — R3b fine-rank, волна A2 (независимое ревью кода против спецификации)

**Объект:** `scripts/diag/surge_r3b_20261227.py` + `tests/test_surge_r3b_20261227.py` против
`docs/experiments/TRIALS.md` «### R3b (T-20261226-101)» + «#### AMEND R3b-1» (единственный обязательный контракт).
**Метод:** построчное ревью + исполнение полного набора тестов с `NNR_HEAVY=1` (28/28 passed, 206.5 с)
и независимый пересчёт payload-SHA. Прочие вердикты других проверяющих не просматривались.

## Проверенные пункты (8), каждый с file:line и числами

### 1. A-B1/базис — PASS
- Per-fold `f*` читается из канона R3a обязательным fail-fast:
  `_r3a_base_configs` читает `reports/surge-r3a-20261227.json` → `per_fold_selection` (`surge_r3b_20261227.py:199-216`).
  Воспроизведено тестом `test_r3a_base_configs_reads_canon` (`tests/test_surge_r3b_20261227.py:306-318`, folds == [3,4,5,6,7]).
- Base-книги **пересчитаны**, не взяты из R3a-отчёта: `run_experiment` гонит `_book_oof_task(leg="base", cfg=f*)`
  по всем usable-фолдам (`:936-942`); OOF-рефит на train-части, порог по trainmask, allow = evalmask_f & M_BOTH & pred≥thr (`:549-574`).
- Per-trade `r` извлекается из `res.trade_geo["r"]`, месяц — по слоту входа (`_trade_pool`, `:416-423`);
  `EVg_pool = Σ r·1e4 / n_pool` (`_evg_of_trades`, `:426-430`). В судье v5 `trade_geo.r = sd·(x/entry−1)`
  (`surge_judge_v5.py:283-288`) — байт-в-байт декомпозиция `s0._book.ev_gross_bp` (mean r×1e4, `surge_d0_20261224.py:207-224`) —
  т.е. та самая «та же величина, что evg 122.5 бп» из пре-рега.
- Пуловые метрики base **совпадают с R3a точно**: mean 5.326 / p5 −3.15 / worst −5.15 / maxDD −7.76 / cost 0.615 /
  n 645 (r3b `reports/surge-r3b-20261227.json:90-98` vs r3a `reports/surge-r3a-20261227.json:304-313`).
- Cost-база per-fold ADR-0056: `pooled_cost = 100·Σcosts_f/Σ(avg_eq_f·months_f)` (`:606`, `R3.pooled_cost` 550-555),
  база совпадает с R3a (0.615).
- Deployment — справочная строка и совпадает с R3a verbatim (3.31/−1.06/−1.48/−4.47/1445/**122.5**) (`:960-985`).

### 2. Леги L1/L2/L3 — PASS
- **L1:** `sample_weight = 1+|ev1|/σ_ev(sub)` (`build_weights`, `:221-230`; σ_ev по train-подмножеству фазы, PIT);
  логит — взвешенный градиент GD с нормировкой на `sum(sw)` (`fit_logit_w`, `:233-245`); при sw≡1 байт-в-байт равен
  `R3a.fit_logit` (тест `test_fit_logit_w_equals_r3a_when_sw1`). GBDT — `sample_weight` (`_gbdt_fit_w`, `:248-261`).
- **L2:** kNN k=200 на standardized 18 фичах (`_knn_mean_ev`, `:293-305`), соседи = train-слоты фазы с конечным ev1
  (`_ev_hat`, `:355-373`; `sub = base & finite_ev1`), <200 → все доступные (кап `kk`, `:300`). Стандартизация/медиана —
  по базе фазы (PIT, `R3._scaled`, `:369`).
- **A-M2:** в select-фазе у L2 соседи = fit-слоты ≥24 ч от select-слота (`_knn_mean_ev_gap`, `:308-334`;
  `_ev_hat_sel_24h`, `:337-352`; `exclude24h=(leg=="L2")` в `_book_nested_task`, `:535-537`). OOF/final — без зазора
  (`:559`, `:370-372`), embargo 24 закрывает по структуре фолдов.
- **L3 = NOT-RUN честно** (`:1175-1179`): PIT-1m нет в `data/processed`, 5m/15m не подставляются
  (запрет A-L1); сетка легов только L1/L2 (`:991`).

### 3. Гейт — PASS
- `ΔEVg ≥ +25 бп ∧ CI LB>0` (`GATE_DELTA_BP=25`, `:99`; `leg_gate`, `:510-513`; `dci["pass_"]`, `:486-487`).
- CI — кластерный bootstrap, **блок = календарный месяц сделок**, **двухвыборочно**, пустые месяцы пропущены,
  B=2000, seed 20261227 (`delta_evg_ci`, `:435-488`). Реализация — именно month-block resample независимо по пулам,
  не iid-ресемплит сделок: месяцы агрегируются (`agg`, `:447-454`), ресемплируются индексы месяцев (`:466-467`),
  EVg базы и леги считаются по сделкам отобранных месяцев (`:468-470`).
- Holm по событию «CI LB>0» по **исполнившимся** легам, k=2 (`holm_adjust`, `:491-507`; применение `:1083-1090`);
  порядок — по возрастанию p (больший CI LB значимее первым). adjusted-вердикт по каждому легу в отчёте.
- Combined-гейт — единая гипотеза `gate_evg ∧ holm_sig ∧ battery_pass` (`:1107-1109`); при отсутствии qualifying-леги
  батарея не запускается и это отражено (`:1094-1099`, отчёт `battery.*.run=false/why=...`); фраза о
  НЕ-независимости батареи (`:1180-1183`) — по A-H2.
- Оси A-H1: L1 → FDR по 8 (model,q), PBO по pbo64 (64); L2 → FDR по 4 q, PBO по всей сетке 48
  (`:755-807`, `:817-825`); PBO на книге выбора через `R3.cscv_book_pbo`.

### 4. A-M3 frozen-политика — PASS
- Дополнительная строка ΔEVg при модальном R3a-конфиге q0.88/k5/dec0.55/floorNone на всех фолдах: base-frozen
  (`:949-958`), frozen-леги L1 (logit) и L2 (knn) (`:1017-1026`); отчёт `delta_evg_frozen_policy` с пометкой
  «гейтом НЕ является» (`:1052-1058`). Гейтом остаётся пуловый ΔEVg — подтверждено.

### 5. Детерминизм/инварианты — PASS
- Payload-SHA исключает `generated_utc/elapsed_s/payload_sha256/timing` + вложенные `timing_s`/`elapsed_s` (`:1213-1228`).
  **Независимо пересчитан** по хранимому JSON: `e8df9333…` == stored `e8df9333…` (MATCH).
- `knn_determinism`: двойной build+query `np.array_equal` + assert (`:911-914`); `logit_w`/`gbdt_w` (`:899-910`).
- `mp.Pool(processes=8)`, per-process `_shared()` (спавн-совместимо) (`:926-928`).
- Книга ≪1 с: полный канон 155.7 с на ~985 книг ≈ 0.16 с/книгу — бюджет «книга ≤1 с» выдержан.
- Стат-слой ≤5 мин CPU (R3a-прецедент 49.3 с); GPU не используется (код без torch/CUDA).
- `n_test=0`: assert в `_run_judge` (`R3a:419`) на каждой книге, assert-контроль `max_day ≤ VAL_END` (`:880`),
  parity-audit (`:897`).
- Frozen v5/gbdt70/df-h1 не меняются (только импорт/чтение); признаков ровно 18 (`config.features`, `n_features=18`).

### 6. PIT/утечки — PASS
- kNN-соседи ⊆ train-подмножество фазы: `sub = base & finite_ev1` с base = fitmask/trainmask/tr_all — только
  прошлое; проверено тестом `test_knn_pit_neighbors_subset_train` (`:356-376`).
- q90-M_BOTH — по train (`R3a:301-302`, `hidx ≤ TRAIN_END`); fit/select 60/40 хронологически
  (`R3a._fit_select_split`, `:271-285`); выбор конфига — только select-окно, не eval (`:538-541`).
- Rolling-фичи causal (`R3a:209-222`); ev1-таргет — из R3a-машинерии (не новая утечка).
- A-M2 select-зазор 24 ч покрыт юнит-тестом `_knn_mean_ev_gap` (`:158-188`).

### 7. Тесты — PASS
- Light (без данных): L2-сетка 48/порядок, build_weights, fit_logit_w (детерминизм + эквивалентность R3a при sw=1),
  gbdt_w, kNN mean+gap, delta_evg_ci (детерминизм/факт/month-block/empty), leg_gate, holm, payload-SHA.
- Data-часть — `skipif`-гейтед по ассетам ($DATA_GATE) **и** `NNR_HEAVY=1` ($HEAVY_GATE), `pytest.mark.heavy`.
- Файл **не входит** в `scripts/test_fast.ps1` (список `:7-37`) и в полный прогон по умолчанию — `test_full.ps1:19`
  ставит `NNR_HEAVY=0` (heavy skip). **Исполнен мной с NNR_HEAVY=1: 28/28 passed** (включая канон-инварианты и
  `test_canon_payload_matches` = in-process канон == хранимый payload).
- Тестов «под результат» не найдено: они проверяют формулы/структуру/инварианты/детерминизм; число-тесты — только на
  frozen-parity-константы (3115/64.4/2.376/…).

### 8. Отчёт — PASS
- `reports/surge-r3b-20261227.{json,payload.json,md}` согласованы (md-строки, per_fold_selection, вердикты L1/L2/L3,
  Holm, frozen, parity, deviations идентичны JSON).
- Отступления задокументированы: `amend`, `holm_k` (k=2, L3 NOT-RUN), `knn_njobs`, `a_m2_struct`, `battery_not_independent` (`:127-151`, в отчёте `deviations`).
- per-fold select-строки согласованы: L1 (3: gbdt/q0.85/k5/dec0.55/None … 7: logit/q0.92/k5/dec0.55/−0.02),
  L2 (idx 21/8/40/32/36 ↔ cfg, проверено по порядку сетки) — JSON == md.

## Вердикты легов (числа канона, проверены по коду/тестам)
- L1: evg_pool base 101.96 / leg 142.11, Δ=+40.16 бп, CI LB −14.29, p 0.1105 → combined FAIL (CI LB≤0).
- L2: evg_pool leg 121.92, Δ=+19.96 бп, CI LB −29.3, p 0.246 → combined FAIL (Δ<25 см. gate; CI LB≤0).
- Holm k=2: p_adj [0.221, 0.246], sig [F,F]. Батарея не запускалась честно (нет qualifying).
- FAIL-критерий (ни один лега) = True, adopted=[] — согласуется с кодом (`:1134-1140`).

## Замечания (ни одно не BLOCKER/HIGH/MED; не влияют на вердикт пунктов)
- **LOW (документация):** в тексте AMEND A-B1 стоит «per-trade net», а реализация берёт **gross** `r` из судьи —
  это корректно соответствует пре-регу `ev_gross_bp` («та же величина, что 122.5 бп»; costs вычитаются только в
  cost-воротах батареи, что симметрично для base и легов). Стоит в отчёте явно написать «EVg gross».
- **LOW:** `months_base` (30) в CI ≠ pool `months` (35) — разные определения (календарные месяцы со сделками vs
  месячный ряд с краевым дублированием per-fold); в отчёте оба поля присутствуют, путаницы в чисел нет.
- **LOW:** `test_knn_select_24h_gap_boundary` ассертит эмпирическое свойство данных (fold 3 gap==no-gap, ≤5 %
  select-слотов на folds 4–7) — это инвариант, сопоставимый с документированным до-канон отклонением `a_m2_struct`,
  а не «подгонка под результат».
- **INFO:** двухвыборочный month-block bootstrap трактует пулы base⇄леги как независимые кластеры (общий календарь
  рынка остаётся общим) — ровно как предписано A-M1 («пулы независимы»); оговорка о не-независимости, требуемая
  A-H2, присутствует и в коде/отчёте.

## ИТОГ
**PASS** — 8/8 пунктов PASS по доказательствам file:line + числа, 28/28 тестов с NNR_HEAVY=1, payload-SHA
пересчитан независимо и совпадает, base пула совпадает с R3a (5.326/−3.15/−5.15/−7.76/0.615/645), вердикты легов
(оба FAIL, L3 NOT-RUN) честно выведены из кода и спецификации; FAIL/BLOCKER не найдены. Изменений не вносилось.
