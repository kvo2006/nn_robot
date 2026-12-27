# VER-20261227-003-A1-candidate — A2: ревью кода против спецификации

- **Артефакт:** `scripts/diag/surge_a1_accept_20261227.py` (+ `tests/test_surge_a1_accept_20261227.py`)
- **Триал:** T-20261227-102 (PLAN-20261227x «SURGE-3», батарея A1, БЕЗ test)
- **Контракт:** пре-рег `docs/experiments/TRIALS.md` §T-20261227-102; ADR-0059 (канон книги), ADR-0055 (judge v5), ADR-0054 (метрика решения); эталоны `scripts/diag/probe_gate_k3_20261227.py`, `scripts/diag/verify_gate_k3_20261227.py`
- **Тип проверки:** A2 — ревью кода/логики против спецификации (BLIND; другие вердикты не читались)
- **Дата:** 2026-12-28
- **Вердикт:** **PASS** (0 BLOCKER / 0 HIGH / 2 MED / 2 LOW) — все 8 пунктов пре-рег-батареи реализованы в коде без отклонений параметров от канона; PIT/нет-lookahead корректен; детерминизм подтверждён канон==RERUN; лёгкие тесты 18 passed / 4 skipped (heavy).

---

## 1. Таблица проверок

| # | Проверка | файл:строка | Результат | Примечание |
|---|---|---|---|---|
| 1.1 | q90 ВЧТ-вола — только train | `surge_a1_accept_20261227.py:153` (`nanquantile(v[hidx_dt <= TRAIN_END], 0.90)`) | PASS | совпадает с probe `probe_gate_k3:25` и verify `verify_gate_k3:25` |
| 1.2 | v = trailing rolling60 std (min_periods=30) | `:152` | PASS | только прошлое; идентично probe `:24` |
| 1.3 | логит-гейт M2 — фит только на train | `full_gate` `:214-217` → `_fit_gate(sh, tr_mask)` `:199-211` | PASS | каноническая база = `hidx<=TRAIN_END` (`tr`, `:172`) |
| 1.4 | q — train-квантиль p_hat | `:210` (`nanquantile(p_hat[base], q)`) | PASS | base=train (канон) и base=слоты<eval (фолды, `:434`) — PIT |
| 1.5 | масштаб/медиана фич — только по train-базе | `_scale` `:189-196` | PASS | median-филл `:191-193`, mean/std `:194-195` по `base` |
| 1.6 | NaN-имputation = train-медиана | `:191-193` | PASS | = probe `:44` |
| 1.7 | Z — train mean/std | `:194-195` | PASS | = probe `:45` |
| 1.8 | логит: lam=1.0, iters=600, lr=0.2 | `fit_logit` `:179-186` | PASS | формула байт-в-байт == probe `:49-55` (L2 `lam·w[1:]/len(b)`, GD) |
| 1.9 | аудит `n_test_in_aggregates==0` в КАЖДОМ прогоне судьи | `_run_judge` `:235` (assert) + вызовы: факты `:513`, кандидат `:536`, placebo `:394`, стресс `:600`, nested `:440` | PASS | `judge_v5 audit.n_test_in_aggregates` = число slot_day > VAL_END (`surge_judge_v5.py:462-464`); панель df-h1 обрезана на VAL_END ⇒ 0 |
| 1.10 | месячные серии — траектория ≤ VAL_END | `monthly_series_pct` `:240-244` | PASS | = verify `:87` (V1=2025-04-23) |
| 2.1 | conv = max\|s−μ\|/sd | `:168` | PASS | = probe `:40` |
| 2.2 | sd_g = std(slot) | `:168` | PASS | = probe `:40` |
| 2.3 | n_names (count finite) | `:169` | PASS | = probe `:41` |
| 2.4 | hour / mk / h11 | `:169-171` | PASS | = probe `:41-42`; NaN→0 для mk `:170` (как в probe) |
| 2.5 | min имён гейта = 20 | `MIN_NAMES=20` `:88`, `:161` | PASS | = probe `:33` |
| 2.6 | гейт M2 = 7 фич (conv,sd_g,v,n,hour,mk,h11) | `:156-171` | PASS | фикс. порядок == ADR-0059 §4 |
| 3.1 | вызов судьи — канон параметров | `_run_judge` `:226-234` | PASS | signed, k, liq, guards, warmup 60, sl=0.02 (SL_ATR), tp_mult=4.0, H=24 (H_CANON), wall_cap=48, atr, k_sl=2.0, sl_floor=0.02, tp_rule='4sl', risk_sum_cap=0.05, allow, dec=0.65, floor=−0.02 — ВСЁ == пре-рег / probe `:70-73` / verify `:69-72` |
| 3.2 | cost_bp дефолт = COST_BP_PER_SIDE 7.25 бп/сторона (14.5 бп RT) | `:223-232`; `hh_harvest_judge.py:54` | PASS | канон судьи |
| 4.1 | mean/p5/worst/maxDD из метрик судьи | `book_metrics`→`s0._book` `:247-249`; `surge_d0:225-229` | PASS | = probe `:74` |
| 4.2 | cost канон `costs/(avg_eq·months)` | `surge_d0:207-232`←`_hh_metrics` `hh_harvest_judge.py:470-472` | PASS | ADR-0056, ADR-0059 |
| 4.3 | CI month-block bootstrap B=2000, seed 20261227, LB = 5-й процентиль | `ci_bootstrap` `:256-270`; вызов `:528` | PASS | resample('ME') месячных доходностей, ресэмпл с возвратом, LB=percentile(5%) |
| 4.4 | probe-паритет CI: B=1000, seed 20261225, 2.5 % | `:529` | PASS | = probe `:78-80` |
| 4.5 | by-year ≥ 5/7 | `_by_year_dict` `:478-484`, `n_pos` `:531-532` | PASS | 7 лет 2019–2025 |
| 4.6 | месяц<−3 % (ожидание 0.0) | `:533` | PASS | доля < −3 % по месяцам до VAL_END |
| 4.7 | экран D@8 / IC_raw — справочно, НЕ ворота | `d_at_k` `:352-373`, `rank_ic` `:544` | PASS | ADR-0054 §3 («не ворота») — в отчёте с пометкой |
| 5.1 | placebo = перестановка p_hat по слотам (НЕ скоров) | `:504-505` (`rng.permutation(p_hat)`, default_rng(20261227)) | PASS | = verify `:91-95`; схема по пре-рег/ADR-0059 |
| 5.2 | placebo n ≥ 100 (=128), общий seed | `PLACEBO_N=128` `:73`, гейт `:491-492` | PASS | min ненулевой p = 1/128 |
| 5.3 | p = P(mean_placebo ≥ mean_fact) | `placebo_pvalue` `:273-278`, `:693-697` | PASS | = verify `:99`; строгое ≥ |
| 5.4 | FDR (BH) q ≤ 0.10 по 9 конфигам | `fdr_bh_qs` `:331-345`, вызов `:741-747` | PASS | 9 кфг {k3,4,5×q0.85,0.88,0.90}; порог α·i/n; n_p=9 |
| 5.5 | FDR p_c = эмпирический ранг среди placebo той же политики | `:712-714` (per-config placebo-серия) | PASS | общая раздача `perms` для всех конфигов (`:505`), общий seed |
| 6.1 | PBO/CPCV = CSCV (Bailey), S=8, C(8,4)=70 пар | `_pbo_cscv` `:281-328` | PASS | группы хронологич. блоки, IS/OOS половинки; полный перебор пар |
| 6.2 | правило отбора IS «max mean s.t. worst ≥ −2.5», fallback max-mean, tie-break k×1000+q | `:302-306` | PASS | lexsort(packs, −mean) |
| 6.3 | гейты pbo ≤ 0.2 ∧ cp_cv ≤ 0.2 | пре-рег; отчёт `:723`, md `:844` | PASS (репортируется) | канон pbo=0.3857 ✗ / cp_cv=0.0582 ✓ — **число репортится, но вне вердикта** → MED-01 |
| 6.4 | матрица PBO 9×T месячных, выравнивание по индексу | `:564-576` | PASS | общий индекс (fillna(0.0) — защитный fallback; индексы 9 книг совпадают) |
| 7.1 | nested-k: F=4 хронологических train-фолда (~12 мес) | `build_train_folds` `:402-415` | PASS | np.array_split по дням, непересекаемость (тест `test_build_train_folds_four_chronological`) |
| 7.2 | гейт M2 на слотах строго ДО eval-блока (PIT) | `:422-434` (`day < d0`; масштаб/медиана/порог q по этой части) | PASS | fold без prior — skip с обоснованием (`:429-433`) |
| 7.3 | книга на eval-окне для k{3,4,5} при q=0.85 | `:435-447` | PASS | метрики через `_month_metrics_in(eq,[d0,d1])` (`:441-442`) |
| 7.4 | k_f = argmax mean s.t. worst ≥ −2.5, fallback max-mean, tie-break меньший k | `:448-451` | PASS | |
| 7.5 | стабильность: мода == 3 | `:588-591` | PASS (с оговоркой) | канон: k_f=[None,4,5,3], вердикт «k=3 НЕ стабилен», но JSON `stability=True` (mode tie) → MED-02 |
| 8.1 | стресс 10 бп RT = cost_bp=5/сторона | `STRESS_COST_BP=5.0` `:80`, `:600-601` | PASS | 5 бп/сторона ×2 = 10 бп RT |
| 8.2 | missed = n_missed_fill/n_attempts ≤ 1 % | `:602-603`, гейт `:609` | PASS | канон missed_le_1pct=True, n_ge_100=True |
| 8.3 | политика не перевыбирается по OOF | `audit.policy_not_reselected=True` `:663-665`; скрипт не выбирает конфиг по результату | PASS | кандидат зафиксирован пре-регом; выбор k — только внутри-фолдовый (PIT) |
| 9.1 | детерминизм: канон == RERUN ×2, payload-байт-идентичен (без generated_utc/elapsed_s) | `_payload_sha` `:806-811`; main `:867-872` | PASS | **проверено по артефактам**: SHA256(a.payload.json)==SHA256(b.payload.json)==`E516E945…`; payload_sha256 в a/b = `0aa84b30…` (commit `3b994d3` — подтверждено) |
| 9.2 | фикс. сиды | `:74,76,529` | PASS | placebo 20261227, CI 20261227, probe-parity 20261225 |
| 9.3 | `multiprocessing.Pool` spawn-safe | `:550-553` (`mp.get_context("spawn")`, `_init_worker`), воркер грузит данные per-process (`_shared()` `:140`), порядок через `pool.map` | PASS | локальный пул; детерминизм результатов сохранён |
| 10.1 | тесты якорей с допуском | `test_*.py`: быстрые — жёсткие равенства (детерминированные ф-ции); heavy — TOL_PCT=0.0015 | PASS | ослабленных утверждений/`assert True` нет (grep — 0 попаданий) |
| 10.2 | heavy-марк + NNR_HEAVY=1 skip, не в fast-гейте | `:31-39`, `_DATA_GATE`/`_HEAVY_GATE` | PASS | ADR-0043 |
| 10.3 | light-pytest | `.\scripts\run.ps1 -m pytest tests/test_surge_a1_accept_20261227.py -q -k "not heavy"` | **18 passed, 4 skipped, exit 0** | 4 skip = heavy data-тесты (NNR_HEAVY-гейт) |
| 11.1 | вердикт «кандидат готов/не готов по внутреннему маргину» | `:634-638` | PASS | канон: «не готов … val-mean 1.693 < 3.0 (ADR-0044: test НЕ читается)» |
| 11.2 | PBO-fail и нестабильность nested — НЕ скрыты | md `:838-848` печатает pbo/fdr/nested | PASS (числа) | но нет явных FAIL-флагов в вердикте/маргине → MED-01 |
| 11.3 | нет post-hoc подгонки параметров по OOF | II весь скрипт | PASS | сетка 9 кфг = probe-сетка пре-рега |

---

## 2. Находки

### HIGH — нет

### MED
- **MED-01 — PBO/FDR не входят в формулу внутреннего маргина (отклонение от пре-рега §Вердикт).**
  Пре-рег T-20261227-102: «вердикт по внутреннему маргину (worst ≥ −2.5 ∧ cost ≤ 0.27 ∧ val-mean ≥ 3.0 ∧
  by-year ≥ 5/7 ∧ **PBO/FDR** …)». Код: `inner_margin_pass` = worst≥−2.5 ∧ cost≤0.27 ∧ val-mean≥3.0 ∧ by-year≥5/7
  (`:627-628`) — **PBO/FDR не участвуют**; явного флага `pbo_pass`/`fdr_pass` и FAIL-ярлыка в вердикте нет
  (`:634-638`, md `:821-824`). Числа PBO/FDR в отчёте присутствуют (не скрыты; канон: pbo=0.3857 ✗ при гейте
  0.2, fdr 9/9 ✓), и по факту вердикт «не готов» из-за val-mean, поэтому исхода канона это не ломает. **Риск:**
  конфиг с val-mean≥3.0 и PBO>0.2 был бы объявлен «готов» без FAIL по PBO. Рекомендация: включить
  `pbo<=0.2 ∧ fdr.pass_le_010` в `inner_margin_pass` и вердикт (или вывести отдельные флаги).

- **MED-02 — `nested_k.stability` (bool) противоречит вердикту при ничьей мод.** Мода считается по
  `Counter(usable_k)`; при каноне k_f=[None,4,5,3] (3 usable, все разные, counts {3:1,4:1,5:1}) `k_mode=3`
  (первый из отсортированных кандидатов ничьей, `:588-590`), `stability=(k_mode==3)=True`, но
  `mode_unique=False` → вердикт «k=3 НЕ стабилен (документированный риск)» (`:591-597`). Итог: в JSON
  `stability=True` при текстовом «НЕ стабилен» — потребительском поле нельзя доверять без учёта
  `mode_unique`/`k_f_list`. Канон-отчёт и commit-сообщение трактуют результат как unstable корректно.
  Рекомендация: `stability = (k_mode==3) and mode_unique` или переименовать поле.

### LOW
- **LOW-01 — RuntimeWarning «Mean of empty slice»** в `d_at_k` (`:357`) на полностью-NaN слоте. В самом
  скрипте подавлено `warnings.filterwarnings` (`:59`), в тесте вылезает как лишний warning
  (`test_d_at_k_screen_undersized_empty`). Косметика.
- **LOW-02 — `_md` формальный гейт печатает `'PASS'` или `'—'`, а не явный `'FAIL'`** (`:822`); при
  невыполнении читатель видит «—». Косметика, число в JSON есть.

---

## 3. Pytest (светлый гейт)
Команда: `.\scripts\run.ps1 -m pytest tests/test_surge_a1_accept_20261227.py -q -k "not heavy"`
Результат: **18 passed, 4 skipped, exit 0** (skipped = 4 heavy data-теста, отключены гейтом NNR_HEAVY≠1, ADR-0043).

---

## 4. Ключевые доказательства
- **PIT/нет-lookahead:** пороги только train — q90вола `:153`, масштаб/медиана логита `:189-196`, q-квантиль
  `:210`; аудит `n_test==0` в каждом judge-вызове `:235`; `audit.n_test_in_aggregates` определён по
  slot_day>VAL_END (`surge_judge_v5.py:462-464`) — панель df-h1 обрезана на VAL_END (n_test=0).
- **Канон параметров:** `_run_judge` `:226-234` == probe `:70-73` == verify `:69-72` байт-в-байт.
- **Детерминизм:** `payload_sha256` a==b==`0aa84b30…`; payload-файлы a/b SHA256 `E516E945…` (байт-идентичны);
  seeds фиксированы; Pool spawn (не fork) с per-process данными.
- **Периферия судьи:** cost = `costs/(avg_eq·months)` — `hh_harvest_judge.py:470-472`; месячные метрики
  `:475-480`; v5-семантика sizing/floor — `surge_judge_v5.py:210-214,303-356` — вызов совпадает с каноном.
- **Нет тест-сегмента:** входы скрипта — df-h1 (immutable, ≤VAL_END), gbdt70-скор, панель; судья не читает test.
- **Честность:** вердикт строго по пре-рег словесной форме; PBO/FDR/nested-числа в отчёте; нет post-hoc.

**Итог:** код реализует пре-рег-батарею T-20261227-102 (все 8 пунктов) без отклонения канона параметров и PIT;
2 медианных замечания касаются прозрачности вердикта (PBO/FDR в маргине, метка stability), не искажают числа.
Вердикт A2: **PASS** (рекомендуется устранить MED-01/MED-02 до финальной приёмки «готов»).
