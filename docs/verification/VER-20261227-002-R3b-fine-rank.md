# VER-20261227-002 — волна R3b: fine-rank маргин (веса `y_R` / E4 kNN / B2 1m) (T-20261226-101)

- **Тип:** VER reduced 2/2 (A1 + A2) — решение владельца от 2026-12-06 (research/FAIL-артефакт до кандидата).
- **Артефакт:** `scripts/diag/surge_r3b_20261227.py` + `tests/test_surge_r3b_20261227.py` +
  `reports/surge-r3b-20261227.{json,payload.json,md}` (канон == RERUN ×2). Канонический payload `e8df9333…`
  (из SHA исключены generated_utc/elapsed_s/timing/payload_sha256 + вложенные timing_s/elapsed_s).
- **Вердикт волны:** **G-R3b FAIL (честный)** — EXP-20261227-002; `test` не читался (n_test=0, ADR-0044).
  Пре-рег §R3b + AMEND R3b-1 (до кода/канона) — TRIALS.md; red-team `reports/r3b-pre-redteam-20261227.md`
  (1 BLOCKER + 2 HIGH + 5 MED + 3 LOW → AMEND R3b-1).
- **Дата:** 2026-12-27. **Git SHA:** пре-рег + AMEND + red-team — `bee43c9`; волновой коммит R3b (см. журнал/STATE).

## А1 — слепой независимый воспроизводитель (REPRODUCED) — **PASS**

Условие: собственные прогоны канон + RERUN (без кода/отчётов билдера на этапе прогона); сравнение с эталоном ПОСЛЕ.

| Проверка | Результат | Доказательство |
|---|---|---|
| Детерминизм канон == RERUN | **PASS** | канон `.tmp/r3b_a1/canon` и RERUN `.tmp/r3b_a1_rerun/rerun` — payload-SHA `e8df93331c480ffe71b46e8f4911ad36101970df9c6f22c57d588c4baf98fd1c` оба; dict-в-dict научное содержимое равно эталону (`compare_key.py: payload (scientific) equal: True`); SHA пересчитан независимо функцией `_payload_sha` |
| Ключевые числа (10/10) | **PASS** | base pool 5.326/−3.15/−5.15/−7.76/0.615/645, EVg_pool 101.96, frozen 129.43/763, deployment_ref (3.31/−4.47/1445/122.5); L1 evg 142.11/Δ40.16/LB−14.29/UB94.24/p0.1105/std33.12; L2 evg 121.92/Δ19.96/LB−29.30/UB71.5/p0.246; Holm adj [0.221,0.246]/sig[F,F]/adopted[]/FAIL=True; frozen-политика L1 −14.05 (LB−60.63), L2 −16.41 (LB−63.1); parity v5 3115/64.4/2.376/−3.69/−4.19/−11.21 ok; model_determinism {logit_w,gbdt_w,knn}=true |
| Per-fold select | **PASS** | L1 (gbdt/q0.85/k5/…, logit/q0.92/k4/…, logit/q0.92/k5/…, gbdt/q0.88/k5/dec0.65/…, logit/q0.92/k5/floor−0.02); L2 (knn/q0.88/k5/floor−0.02, q0.85/k5, q0.92/k4, q0.9/k5, q0.92/k3) — совпали; fold_fail=True во всех 10 строках |
| Инварианты | **PASS** | n_test_read=0 (+ assert `n_test_in_aggregates==0`); frozen v4/v5/gbdt70/df-h1 не изменены (git + SHA S.npz `E9EC75C5…`, df-h1 `5A7EC733…`); Pool[8] spawn; книга ≪1 с; GPU нет |
| Гейты | **PASS** | fast `379 passed`; heavy `NNR_HEAVY=1` **28 passed** (вкл. in-process канон == хранимый payload) |
| A-M2 (24ч select-зазор L2 kNN) | **PASS** | `_knn_mean_ev_gap` (`:308-334`), `exclude24h=(leg=="L2")` только select-фаза; на df-h1: fold 3 gap==no-gap (зазор 72 ч), folds 4–7 меняются 1–10 слотов; NaN из-за gap невозможен; heavy-тест `test_knn_select_24h_gap_boundary` PASS |
| Проблемы | — | BLOCKER/HIGH/MED нет; LOW только операционное (`--out` в несуществующий каталог падает — штатный `reports/` не затронут) |

**Вердикт A1: REPRODUCED.** Оба исполнившихся лега FAIL (L1 Δ+40.16, CI LB −14.29; L2 Δ+19.96, CI LB −29.30),
L3 NOT-RUN; вердикт артефакта соответствует FAIL-критерию пре-рега.

## А2 — ревью кода против спецификации ($R3b + AMEND R3b-1) — **PASS** (замечания LOW/info)

Условие: построчное сопоставление `surge_r3b_20261227.py` с буквой пре-рега §R3b и AMEND R3b-1; доказательства `file:line` (+ числа).

| Пункт | Вердикт | Доказательство |
|---|---|---|
| A-B1/базис | ✓ | `_r3a_base_configs` читает канон R3a fail-fast (`:199-216`); base-книги ПЕРЕсчитаны, не взяты из R3a-отчёта (`run_experiment` гонит `_book_oof_task(leg="base", cfg=f*)` `:936-942`); per-trade `r` из `res.trade_geo["r"]` (`:416-423`), `trade_geo.r = sd·(x/entry−1)` (v5 `:283-288`) — байт-в-байт декомпозиция `s0._book.ev_gross_bp`; `EVg_pool = Σ r·1e4/n` (`:426-430`); пул base совпадает с R3a точно (5.326/−3.15/−5.15/−7.76/0.615/645); cost-база per-fold ADR-0056 (`pooled_cost`, `:606`); deployment 122.5 — справочная строка |
| Леги L1/L2/L3 | ✓ | L1 `1+\|ev1\|/σ_ev(sub)` (`:221-230`), взвешенный GD (`:233-245`), при sw≡1 ║ R3a.fit_logit (тест); GBDT `sample_weight` (`:248-261`); L2 kNN k=200 standardized 18 фич (`:293-305`), соседи = train-слоты с конечным ev1 (`:355-373`), `<200 → все доступные` (`:300`), стандартизация/медиана PIT (`:369`); select-зазор 24 ч только L2-select (`:535-537`), OOF/final — embargo закрывает; L3 = NOT-RUN честно (`:1175-1179`), 5m/15m не подставляются (A-L1) |
| Гейт | ✓ | `GATE_DELTA_BP=25` (`:99`); CI — двухвыборочный кластерный bootstrap, блок = календарный месяц сделок, пустые месяцы пропущены, B=2000, seed 20261227 (`delta_evg_ci` `:435-488`) — month-block, не iid; Holm по исполнившимся (k=2) (`:491-507`, `:1083-1090`); combined `gate_evg ∧ holm_sig ∧ battery_pass` (`:1107-1109`); батарея не запускалась (нет qualifying, `:1094-1099`); не-независимость задокументирована (`:1180-1183`) |
| Оси A-H1 | ✓ | L1 → FDR 8 (model,q), PBO pbo64; L2 → FDR 4 q, PBO 48 (вся сетка) (`:755-807`, `:817-825`) |
| A-M3 frozen-политика | ✓ | base-frozen + frozen-леги L1/L2 на модальном q0.88/k5/dec0.55/floorNone (`:949-958`, `:1017-1026`); в отчёте `delta_evg_frozen_policy` — гейтом НЕ является; гейтом остаётся пуловый ΔEVg |
| Детерминизм/инварианты | ✓ | payload-SHA exclusions (`:1213-1228`), пересчитан независимо == stored; `knn_determinism` двойной build+query (`:911-914`), logit_w/gbdt_w (`:899-910`); Pool[8] spawn; книга ~0.16 с; GPU нет; n_test=0 (ассерты `:880`,`:897`); frozen не меняются; ровно 18 фич |
| PIT/утечки | ✓ | kNN-соседи ⊆ прошлое (тест `test_knn_pit_neighbors_subset_train`); q90/M_BOTH по train; fit/select 60/40 хронологически; выбор конфига — только select-окно; rolling-фичи causal; A-M2 покрыт юнит-тестом |
| Тесты | ✓ | light без данных; data-часть — skipif ($$DATA_GATE) + NNR_HEAVY=1; не в быстром гейте; `NNR_HEAVY=1` **28/28 passed** (вкл. `test_canon_payload_matches`); тестов «под результат» нет (числа — только frozen-parity) |
| Отчёт | ✓ | json/payload/md согласованы; отступления (`amend`,`holm_k=2`,`knn_njobs`,`a_m2_struct`,`battery_not_independent`) задокументированы (`:127-151`); per-fold select JSON == md |

**Замечания (все LOW/info, не влияют на вердикт):**
- **LOW (док):** AMEND A-B1 пишет «per-trade net», реализация берёт **gross** `r` судьи — корректно соответствует
  пре-регу `ev_gross_bp` (costs вычитаются только в cost-воротах, симметрично для base и легов); в отчёте стоит
  писать «EVg gross».
- **LOW:** `months_base` (30) в CI ≠ pool `months` (35) — разные определения (календарные месяцы со сделками vs
  месячный ряд с краевым дублированием per-fold); оба поля в отчёте присутствуют.
- **LOW:** `test_knn_select_24h_gap_boundary` ассертит эмпирическое свойство данных (согласуется с до-канон
  отклонением `a_m2_struct`) — инвариант, не подгонка.
- **INFO:** двухвыборочный month-block считает пулы независимыми кластерами — как предписано A-M1; оговорка
  A-H2 о не-независимости присутствует.

## Итог

**VER 2/2 PASS.** A1 REPRODUCED (канон == RERUN == эталон `e8df9333…`, 10/10 чисел, инварианты/аудит hold, frozen
v4/v5/gbdt70/df-h1 чисты, fast 379 + heavy 28 зелёные). A2 PASS (8/8 пунктов с file:line и числами; payload-SHA
пересчитан независимо; base пула совпадает с R3a; вердикты легов честно выведены из кода). Волна R3b закрыта
**честным FAIL** (EXP-20261227-002): ни один лега не дал ΔEVg ≥ +25 бп с CI LB>0 — L1 (веса `y_R`) Δ+40.16 бп, но
CI LB −14.29 (p 0.1105, Holm 0.221); L2 (E4 kNN k=200) Δ+19.96 бп, CI LB −29.30 (p 0.246); L3 (B2 1m) NOT-RUN
(PIT-1m отсутствует); при замороженной политике ΔEVg отрицателен (−14.05/−16.41) — apparent-прирост даёт
пере-выбор политики по OOF, а не модель. Канон == RERUN ×2 payload-идентичен; `test` не читался.
Следующее — по FAIL-критерию R3b: очередь §7 плана (L2 декоррелированный ансамбль / L3 5m-тайминг / L4 forward-фон
ADR-0022 + options IV) — решение владельца; R4 не запускается (ADR-0044).
