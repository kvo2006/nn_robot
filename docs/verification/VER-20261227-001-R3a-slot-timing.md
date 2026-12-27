# VER-20261227-001 — волна R3a: вложенный отбор слот-тайминг-модели M2 (T-20261226-100)

- **Тип:** VER reduced 2/2 (A1 + A2) — решение владельца от 2026-12-06 (research/FAIL-артефакт до кандидата).
- **Артефакт:** `scripts/diag/surge_r3a_20261227.py` + `tests/test_surge_r3a_20261227.py` +
  `reports/surge-r3a-20261227.{json,payload.json,md}` (+ RERUN ×2). Канонический payload `52248ba8…`
  (из SHA исключены generated_utc/elapsed_s/timing/payload_sha256).
- **Вердикт волны:** **G-R3a FAIL (честный)** — EXP-20261227-001; `test` не читался (n_test=0, ADR-0044).
- **Дата:** 2026-12-27. **Git SHA:** волновой коммит R3a, тег `sg2-R3a-done` (см. журнал/STATE).

## А1 — слепой независимый воспроизводитель (REPRODUCED) — **PASS**

Условие: независимая реализация пайплайна из спецификации (пре-рег R3a + AMEND R3a-1), без кода/отчётов билдера;
свои числа; вердикт-консистентность.

| Проверка | Результат | Доказательство |
|---|---|---|
| Детерминизм канон == RERUN | **PASS** | бэкап отчётов → повторный канон-прогон (exit 0, ~127 с); научное содержимое `.payload.json` байт-в-байт (расхождение только `timing` — вне SHA); `payload_sha256 = 52248ba8…` из обоих файлов (`.tmp/ver-r3a-a1/`, бэкап восстановлен) |
| Независимый расчёт f7 select-окна | **PASS (точь-в-точь)** | gbdt/q0.92/k5/dec0.55/floorNone: select_mean 7.283, select_worst −0.85, select_cost 0.4622265967374469 (`.tmp/a1_indep_r3a_f7.py`) |
| Независимый пересчёт OOF-пула (5 фолдов) | **PASS (точь-в-точь)** | pool mean 5.326 / p5 −3.15 / worst −5.15 / dd −7.76 / cost 0.615 / n 645, 35 мес (`.tmp/a1_indep_r3a_oof_pool.py`; собственный баг — обучение на всех строках вместо `Z[sub],y[sub]` — исправлен; GBDT-фолды совпали с первого раза) |
| G-R3a | **FAIL** (консистентно) | mean 5.326 ✓ · p5 −3.15 ✗ · worst −5.15 ✗ · maxDD −7.76 ✓ · **cost 0.615 ✗ (≤0.27)** · n 645 ✓ → book_pool_pass=False |
| CI / placebo / FDR / PBO | lb 2.841 ✓ · placebo p=0.01 ✓ · FDR 8/8 ✓ · PBO 0.1 ✓ (книга выбора, 64 кфг, 10 сплитов) | там же |
| Инварианты книги (audit/params) | **PASS** | n_test_in_aggregates=0, lookahead_ok, геометрия tp_mult=4/H24/wall48/k_sl2/tp_rule4sl/risk_sum_cap0.05, sizing_dec/floor_mtd модального конфига, allow = M_BOTH & порог p_hat (счёт 2391 для deployment) |
| Сплит / test / frozen | **PASS** | max day = 2025-04-23 ≤ VAL_END; n_test_read=0; `git diff HEAD -- surge_judge_v4.py surge_judge_v5.py` пуст |

## А2 — ревью кода против спецификации — **PASS** (отклонения non-material/info)

Условие: построчное сопоставление `surge_r3a_20261227.py` с буквой пре-рега (§R3a TRIALS) и AMEND R3a-1; доказательства `file:line`.

| Пункт | Вердикт | Доказательство |
|---|---|---|
| (а) Сетка 96 + ти-брейк | ✓ | `grid_configs()` — model×q×k×dec×floor, фикс. порядок; report grid байт-в-байт; PBO-64 (48×floor−0.02 + 16×floor=None/dec0.65/k∈{3,4}) совпадает с A-B2 |
| (б) Фолды/split fit-select-eval | ✓ | purge 8/embargo 24 verbatim r1.build_folds; fit/select ~60/40 % по дням (`fit_hi < sel_lo`); M2 фит на fit + thr_q по fit; выбор max select-mean s.t. worst≥−2.5 AND cost≤0.27, fallback max-mean + fold_fail; OOF — рефит на всей train-части + evalmask_f + конфиг фолда |
| (в) PIT/lookahead | ✓ | 18 фич — функции скора/одновременных данных; rolling причинные (тест causal); медианы/квантили — по оконам (fit/train); q90/M_BOTH по train; ev1 — точная копия probe. *LOW:* n_names/сечения зависят от доступности метки (наследие определения таргета, лёгкий train/serve-перекос для делистов) |
| (г) Ворота честны | ✓ | `g.pass=false` (p5 −3.15, worst −5.15, cost 0.615 — провалены; mean 5.326 + CI LB 2.841 прошли); отчёт НЕ подгоняет под проход; cost = 100·Σcosts_f/Σ(avg_eq_f·months_f) (per-fold пул, ADR-0056) |
| (д) CI/placebo/FDR/PBO | ✓ | CI B=2000 seed 20261227; placebo 100 перм (seed 20261227) per-fold eval с пермутированным allow (объём сохранён), p=0.01; FDR BH по 8 (model,q) на общей нуль-раздаче; PBO/CSCV на select-поверхности книги (10 сплитов C(5,3)) |
| (е) Инварианты judge v5 | ✓ | `_run_judge` — ровно параметры пре-рега (signed, liq, guards, warmup 60, sl=0.02, tp_mult=4.0, H=24, wall_cap=48, k_sl=2.0, sl_floor=0.02, tp_rule='4sl', risk_sum_cap=0.05); parity ok (3115/64.4/2.376/−3.69/−4.19/−11.21) |
| (ж) Аудит/детерминизм | ✓ | n_test=0 (assert + audit); SHA исключает только generated_utc/elapsed_s/timing/payload_sha256; единственный RNG — default_rng(20261227); XGB n_jobs=1 + seed; `model_determinism {logit:true, gbdt:true}` |
| (з) Отклонения — реальные, не подгонка | ✓ | 18 vs «ровно 20» (пре-рег перечисляет ровно 18 имён); usable 3..7 (gbdt70 пуст до слота 1815 — проверено напрямую: фолды 1–2 с 0 таргетами) |
| (и) fail-честность | ✓ | все 5 фолдов fold_fail=True (ни один конфиг не дал cost ≤ 0.27; select cost 0.46–0.98) — «выбранные» fallback max-mean; stable=false — отчёт честно показывает |

**Найденные замечания (все LOW/INFO, не дефекты):**
- **LOW** — `ci_bootstrap` — iid-ресемпл месяцев (не «block», терминология наследована из R2).
- **LOW** — FDR-экранная статистика — final-M2 по всему датасету (in-sample по train) → p=0.0 для всех 8 (model,q):
  читать как диагностику (так и помечено в отчёте).
- **LOW** — placebo пермутирует только тайминг-гейт (отбор имён внутри слота не меняется) → mean_max_placebo 5.383 ≈
  fact 5.326, p=0.01 (1/100) — ножевой, значимость тайминг-эджа пограничная (согласуется с общим FAIL).
- **INFO** — краевое дублирование граничных месяцев в пуле документировано в коде.

## Итог

**VER 2/2 PASS.** A1 REPRODUCED (канон==RERUN с тем же payload `52248ba8…`, независимо пересчитаны f7 select-окно и
весь OOF-пул с точностью до бита, инварианты/аудит hold, frozen v4/v5 чисты; собственный обучающий баг A1 найден и
исправлен). A2 PASS (построчно; сетка/фолды/PIT/ворота/инварианты/детерминизм/отклонения — все пункты; замечания
LOW/INFO). Волна R3a закрыта **честным FAIL** (EXP-20261227-001): слот-тайминг M2 значимо добавляет mean
(placebo/FDR/PBO зелёные), но worst −5.15 и cost 0.615 пула вне ворот; канон == RERUN ×2 payload-идентичен;
`test` не читался. Следующее — R3b по FAIL-критерию пре-рега.
