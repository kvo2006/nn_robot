# VER-20261228-013 — A2 (SURGE-3, кандидат-2, T-20261228-104): ревью фикса build_composite + маргин-батарея

- **Агент:** A2 (ревью кода против спецификации; слепой; GPU-батарея активна — CUDA не запускалось, только CPU-анализ)
- **Проверяемое:** фикс `build_composite` (AMEND-1, конечный 0 для не-кандидатов внутри cov) + контракт батареи `surge_cand2_accept_20261228.py` против пре-рега T-20261228-104 (TRIALS.md:4817-4838)
- **Объекты:** `scripts/diag/surge_cand2_chain_20261228.py` · `scripts/diag/surge_cand2_accept_20261228.py` · `src/nn_robot/signal/surge_judge_v5.py` · `src/nn_robot/signal/hh_harvest_judge.py` · `tests/test_surge_cand2_{chain,accept}_20261228.py` · `reports/surge-cand2-chain-20261228-{a,b}.S.npz` · `.S.npz`
- **Не читалось:** вердикт батареи `reports/surge-cand2-accept-20261228-a.{json,md}` (blinding), прочие вердикты, `test`
- **Дата:** 2026-12-28

## Вердикт: **PASS** (фикс соответствует пре-регу + AMEND-1; маргин-проводка корректна; 0 BLOCKER)

---

## Таблица проверок

| # | Проверка | file:line | Результат |
|---|---|---|---|
| C1 | `G = sign(gbdt70_cs)·c_full` **только для кандидатов** (cand = cov & qgate(p_tp≥q85) & w_inplay≥0.5 & \|c_full\|>1e-15) | `surge_cand2_chain_20261228.py:407-418` | PASS. Восстановление кандидатов из saved-aux (c_full/w_inplay/p_tp/sign_skeleton/q85_thr) == ненулевой паттерн G бит-в-бит; G[cand]==sign·c_full точно |
| C2 | Не-кандидаты **внутри cov = конечный 0**; NaN только вне cov | `:413-417` | PASS. CPU: `cov&~cand` == «нулевые конечные» ровно (769303 ячейки); `isfinite(G)==cov` на полной панели и на срезе 200 слотов |
| C3 | `w_inplay = 1[rank(p_inplay) ≥ 0.5]` (≥ не >), NaN вне ранга | `:403` | PASS. `(r_ip>=0.5).astype(float64)` внутри `np.where(finite)`. Эквивалентно `==1` (w_inplay∈{0,1}); сходится с тестом `test_build_composite_pure_small` |
| C4 | `w_mag = 0.5+0.5·rank(p_mag)` (только уменьшение) | `:404` | PASS. Диапазон [0.5,1.0], ≤1 (downsize-only) |
| C5 | Ранги per-слот на конечном знаменателе `(r−1)/(k−1)` | `:112-127, 396-404` | PASS. `_slot_percentile` по конечным ячейкам слота; n=1 → 1.0 |
| C6 | `q85_thr` — train-only 0.85-квантиль p_tp (day≤TRAIN_END, is_train, PIT); фиксом не тронут | `:529-530` | PASS. Вычисляется в main до `build_composite`; `build_composite` получает скаляром, не пересчитывает; сходится с npz `q85_thr` / отчётом |
| C7 | Знак = CS-центрированный frozen gbdt70: `sign(gbdt70−mean_row)` из frozen npz, не выводится заново | `:367-381, 534` | PASS. Знак из `reports/surge-p2-20261225-real-b.S.npz['gbdt70']`; sign_mismatch=0 (1.0 совпадение на ненулевых) |
| C8 | Фикс **не меняет** кирпичи/ранги/пороги — только запись G | `:388-419` vs helper-функции | PASS. Ранги/conviction/c_full считаются по cov до записи G; повторная сборка `build_composite` на случайном срезе 200 слотов == saved G/c_full/w_inplay/w_mag (бит-в-бит, equal_nan) |
| C9 | Сетка батареи: торгуемые k{4,5}×q3 (6), k=3 — только nested-k/PBO над {3,4,5} (9) | `surge_cand2_accept_20261228.py:89-93,150-157,796-798` | PASS. `grid_configs_full`=9 (факты/PBO/nested), `grid_configs_traded`=6 (placebo/FDR/кандидат); k=3 в torгуемом наборе отсутствует |
| C10 | deployment k: k_f из nested (mode), fallback-4 | `:825-836,899-903` | PASS. `deploy_k = k_f if k_f in (4,5) else 4`; k=3 исключён; `k_f_in_45` — отдельный NEXT-гейт |
| C11 | q-гейты = train-квантили \|G\| (PIT, M_BOTH & is_train) | `:336-343` | PASS. CPU-повтор на реальном npz: q0.85→**0.0**, q0.88→**0.0**, q0.90→0.644786 |
| C12 | Маргин gate/inner/NEXT — все пороги == пре-рег, без магических констант поверх множителей | `:712-757` + константы `:101-126` | PASS. gate (mean≥3, p5≥−3, worst≥−3, maxdd≥−10, CI LB>0, placebo p≤0.05, n≥100), inner (worst≥−2.5, cost≤0.27, val-mean≥3.0, by-year≥5/7), next (PBO≤0.2, k_f∈{4,5}, FDR q≤0.10, placebo≥100, month-block p≤0.05, cluster≤1×, conc≤20/30 % NAV, stress20 mean≥2.7 ∧ n≥100, n_test=0). Консервативный маргин: min по {канон, SL-worst, conc}, cost=max — соответствует докстрингу `:36-40` |
| C13 | cost = costs/(avg_eq·месяцы) — ADR-0056 | `src/nn_robot/signal/hh_harvest_judge.py:472`, `surge_cand2_accept_20261228.py:529` | PASS. `cost_drag = costs_total/avg_eq/n_m·100` в обеих ветках (канон через судью, adj через `adjusted_monthly_metrics`) |
| C14 | val-приёмка на **val-сегменте**, не pooled | `:848-851, 971` | PASS. `val_seg = _month_metrics_in(eq, hidx, FIRST_VAL_DAY, VAL_END)`; `margin['val_mean']` именно из него; inнеr_val_mean_ge_3 смотрит на него |
| C15 | `mask_gate` на 0-заполненном плотном скоре НЕ воскрешает разрежение; фикс-интент сохранён | `:346-348` + судья `surge_judge_v5.py:359-366` | PASS (с оговоркой → MED-1). При thr=0.0 (q0.85/q0.88) `mask_gate` оставляет нули (0≥0) → судья `MIN_NAMES_PER_SLOT=10` видит плотные cov-слоты (медиана 48, 15423/20087 ≥10); top-k по |G−mu| (mu≈0) — нули всегда под кандидатами. Гейт — фильтр кандидатов, не счётчик плотности: с 0-fill pre-gate ограничение судьи удовлетворено |
| C16 | n_test аудит = 0 | `:368, 739, 765-768, 962` | PASS. assert в каждом прогоне судьи; `next_n_test_0`; `day_ps.max()≤2025-04-23` подтверждено |
| C17 | CPU-повтор чисел -a | (C-проверка) | PASS. **fin_share 0.2941** (=903752/3073311 finite/total), **медиана 48** finite/слот, **15423/20087** слотов ≥10 — совпало; sign-match 1.0; \|G\|∈[0.5,1.0] (≤1); G≡sign·c_full |
| C18 | Артефакты -a/-b/canon | — | PASS. payload_sha256 -a == -b == `f1c4bee5…b27d32`; G npz `-a`==`-b`==`.S.npz` (байт-экв., equal_nan); `json.sha == npz.sha` |

**pytest (лёгкие, NNR_HEAVY off):** `tests/test_surge_cand2_chain_20261228.py` + `tests/test_surge_cand2_accept_20261228.py` → **46 passed, 3 skipped** (24.0 с). Skips: 3 NNR_HEAVY-гейта в chain-файле (test_n_test_audit_zero_and_split, test_chain_reproducible_from_aux, test_canon_rerun_G_byte_identical). Уточнение: `test_build_composite_pure_small` обновлён и **ассертит конечный 0** (`G[0,1]==0.0 and np.isnan(G[0,3])`, :91-95) — соответствует AMEND-1.

---

## Вывод по соответствию фикса

**Фикс `build_composite` МАТЧИТ пре-рег T-20261228-104 + AMEND-1** (TRIALS.md:4817-4838) по букве:
- G = sign·c только для кандидатов; не-кандидаты внутри cov = конечный 0, NaN — только вне cov;
- формула, порог q85, k∈{4,5}, NEXT-приёмка, знак из frozen gbdt70 — без изменений (C1–C8, C18);
- плотность: cov 903752 ячеек / 48 на слот / 15423 слотов ≥10 — ровно как в AMEND-1;
- подтверждено воспроизводимостью `G` из aux (светлый тест) и срезом 200 слотов.

**Маргин-проводка батареи корректна** против пре-рега (C9–C16): торгуемая сетка 6, k=3 только для PBO/nested, fallback-4, train-квантили |G| PIT, пороги без подмен, cost=ADR-0056, val на val-сегменте, n_test=0.

---

## Находки

**BLOCKER: 0**

**HIGH: 0** — нарушений пре-рега/AMEND-1 не найдено; магических переопределений маргина нет; судья frozen (MIN_NAMES_PER_SLOT=10), батарея его не переопределяет.

**MED: 1**
- **MED-1 (мягкое место маргина, хрупкость).** Сохранение фикс-интента зависит от того, что **train-q85 (и q88) квантилей |G| по M_BOTH & is_train = 0.0** (доля кандидатов в train-базе 10.47 % < 15 %). Только при thr=0 `mask_gate` оставляет нули и судья видит плотные слоты; при thr>0 нули снова стали бы NaN и MIN_NAMES считал бы только кандидатов (риск повтора n=0). В коде батареи **нет явной страховки** (например, assert `median finite(post-mask) ≥ MIN_NAMES` или `thr_by_q[DEPLOY_Q]==0`). Сейчас это подтверждено эмпирически (q0.85→0.0), но распределение может сдвинуться. Рекомендация: добавить явный assert на плотность после `mask_gate` в `run_experiment`.

**LOW: 2**
- **LOW-1 (поведенческая деталь, в рамках пре-рега).** При thr=0 и cov≥10 в слоте с кандидатами < k судья добирает до k «нулевыми убеждённости» именами (стабильный tie-break по индексу колонки, w>0) — потенциальные мелкие сделки-заполнители с |G|≈0. Пре-рег это допускает («нули ниже кандидатов», не «без нулей вообще»), но в отчёте/приёмке стоит ожидать их на малолюдных слотах. Количественно не проверялось (судью не запускал — границы задачи).
- **LOW-2 (окно проверки концентрации).** `concentration_panel_stats`/`conc_ok` считаются по **всей книге deployment (train+val до 2025-04-23 включительно)**, не по val-сегменту. Это допустимо (пре-рег окно не фиксирует; консервативнее — больше сделок в проверке), но `max_name/max_sector` в отчёте отражают полное окно. Рекомендация: зафиксировать в отчёте окно проверки (уже видно по `res_dep.eq`/`trade_geo` — добавить явную пометку).

---

## Доказательства

- CPU-сценарий: `.tmp/a2_cpu_check_104.py`, `.tmp/a2_gate_thr_check_104.py` (выводы — ниже).
- Ключевые числа:
  - `fin_share 0.2941` (finite/total) · медиана 48 finite/слот · слотов ≥10 = **15423** — совпало;
  - кандидатов (ненулевых) 134449 (10.47 % от train-M_BOTH-базы); zero-ячеек внутри cov 769303;
  - `sign(G)==sign_skeleton` на ненулевых: 1.0, mismatch 0; |G| ∈ [0.5, 1.0] (≤1 подтв.); `G[cand]==sign·c_full` точно;
  - воспроизводимость: 200-slot slice → G/c_full/w_inplay/w_mag — бит-в-бит;
  - gейт-пороги (батарейная формула, M_BOTH & is_train): q0.85=0.0, q0.88=0.0, q0.90=0.6448;
  - payload_sha256 (-a/-b): `f1c4bee5279f8423e544a5e620f8110ecf254128015b9634c5da778578b27d32` (равны);
  - npz G: -a == -b == canonical `.S.npz` (байт-экв.). `test` не читался (day_ps.max() ≤ 2025-04-23);
  - pytest: 46 passed / 3 skipped.

## Команда воспроизведения

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_surge_cand2_chain_20261228.py tests\test_surge_cand2_accept_20261228.py -q
.\.venv\Scripts\python.exe .tmp\a2_cpu_check_104.py
.\.venv\Scripts\python.exe .tmp\a2_gate_thr_check_104.py
```
