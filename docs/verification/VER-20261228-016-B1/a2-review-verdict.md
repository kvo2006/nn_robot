# VER-20261228-016 B1 — A2 ревью кода против спецификации (Stage B1, T-20261228-109/AMEND-T109-B1)

## Вердикт: PASS

Реализация `scripts/diag/surge_b1_book_train_20261228.py` полностью соответствует пре-регу AMEND-T109-B1
(`docs/experiments/TRIALS.md` L5021–5041), frozen-заморозкам и дисциплине (no-test ADR-0044, GPU fail-fast
RULES §6, без post-hoc). Утечек/заглядывания в будущее не найдено; канон==RERUN байт-в-байт подтверждён
сравнением ВСЕХ результатов (не только хешей с вычищенными полями).

## Доказательства по пунктам (file:line)

1. **Данные = base+cal 70, ≤ VAL_END, n_test=0 — PASS.** `feat_idx = cfg['+cal']` + жёсткий AssertionError при
   `len != 70` (`surge_b1_book_train_20261228.py:182-184`); no-test guard в загрузке df-c1
   (`surge_p1_20261225.py:228-232` — `day_max > VAL_END → AssertionError`); повторный fail-fast аудит
   `n_test_days = (hidx_dt > val_end).sum()` (`:200-202`); отчёт `n_test_days: 0`, батарея `n_test_in_aggregates: 0`.
   Оговорка: «колонка без группы → raise» реализован косвенно — `config_indices` молча помещает негруппированные
   колонки в `"other"` (`surge_p1...:264-266`), но тогда `len != 70` и B1 падает; для frozen-набора (62 base+8 cal)
   эффект эквивалентен прямому raise.
2. **Target: per-slot pct-rank Y_book без утечек — PASS.** `per_slot_rank_pct` — `groupby("slot").rank(pct=True,
   method="average")` по финитным ячейкам, NaN→NaN, запись только `out[fin]` (`:96-111`); группировка строго по
   `slot_row` ⇒ нет кросс-слотовой утечки. Y_book: вход delay-7 (`surge_d0_20261224.py:137 build_entry_map(ent,
   delay_min=7)`), форвард-окно `idx+1..idx+H_CANON`, sl/tp от entry, gap-fill SL-first,
   `r_net=(x/e·(1−c))/(1+c)−1` (`surge_b0_book_target_20261228.py:82-123`); NaN где нет fill/ATR — совпадает с судьёй
   v5 (`surge_judge_v5.py:410-412`).
3. **CV: WFCV 8, impute только fold-train, OOF только eval — PASS.** `make_folds`: relabel split→train +
   `cv_folds(8, purge_own=8, embargo_own=24)`, fold-0 warm-up исключён (`surge_p1...:288-297`, B1 `:212`); `fold_stats
   (Xc, trm)` — медиана строго по train-маске фолда (`:130`); `standardize=False` GBDT / z-score MLP (`:131-141`);
   impute применяет train-медиану к eval (один импит-протокол, статистика НЕ с eval). Обучение `Xp[trm]` (финитный
   y_rank), прогноз `Xp[evm]`, `oof[evm]=preds` (`:133-136, 144`) — ни одна eval-строка не участвует в обучении своего
   фолда.
4. **Модель: frozen-hp, min_rows=2, GPU fail-fast, auto→xgboost — PASS.** Frozen hp `hh_b1_gbdr_rank.py:35-43`
   (LR .05, depth 6, mcw 200, ss .8, cs .8, N_EST 400, seed 0, N_GRADES 32, MIN_ROWS_PER_GROUP=2);
   `fit_predict_gbdt_rank(engine='auto', device='gpu')` (`:133-136`), fail-fast без CUDA (`hh_b1_gbdr_rank.py:265-271`),
   выбор движка (`:109-117`); отчёт engine `xgboost`/device `gpu` на всех фолдах. RankГропы `build_rank_groups`
   (`:137-165`), `group=` в XGB (`:231-245`). Fallback MLP 5 сидов/hidden 128/z-score/GPU (`surge_model.py:425-471`);
   «один выстрел за раз» через `--model` (procedural, не нарушение).
5. **Kill-гейт D_book@k только на val, CI seed 20261228, B=2000 — PASS.** Маска
   `row_val=(hidx_dt>train_end)&(hidx_dt<=val_end)` ∧ M_BOTH (`:248-249`); `SEED=20261228`, `B_BOOT=2000`
   (`surge_b0...:44-45, 152-155`); de-centered `sd=sign(G−μ)`; гейт `D_book@8>0 ∧ ci_lo>0` (`:250-254`); факт
   D_book@8(val) **+56.49** (CI 49.7…63.0) → PASS.
6. **Батарея: только при PASS, cache_clear, frozen, placebo≥100, судья v5 — PASS.** Условие + `_shared.cache_clear()`
   перед RERUN (`:258-259`); `run_experiment(..., placebo_n=PLACEBO_N=128)` (`:260-261`), guard `placebo_n<100→raise`
   (`surge_cand2...:776-777`); placebo_p 0.078125 = 10/128 — согласовано; `surge_cand2_accept_20261228.py` НЕ тронут
   (`git log` → комит 8408c9c = создание, diff HEAD → только TRIALS.md); судья v5 signed, направление sign(G−μ) по
   топ-|G−μ|, сайзинг W_RANK dec 0.65 (`_run_judge :356-369`, `surge_judge_v5.py:367-402`).
7. **Дисциплина: без post-hoc, канон==RERUN по всем результатам — PASS.** Равенство S-масок + `max|dS|≤1e-3`
   (`:235-240`); payload-сверка `_sha_obj` выкидывает ТОЛЬКО `elapsed_s/generated_utc/payload_sha256/score_npz/rerun`
   — весь числовой результат (d_book, kill_gate, battery: book/segments/ci/placebo/by_year/verdict/audit, n_sup,
   score_finite…) сравнивается, иначе raise (`:306-310`). Факт: max_dS=0.0, payload_matches=true,
   battery_payload_matches=true, SHA256 S.npz канона==RERUN `0695EA7A…`, payload_sha256 `3237ce1f…`. Батарея в RERUN
   кормится канон-файлом скора (`:241-244`) — корректно при GPU-толерантности S (S реально сравнен: 0 расхождений).
8. **Тесты — PASS** (5 passed, 3.4 с): монотонность/bounds, NaN-пропагация, avg-ти (`tests/test_surge_b1...:30-58`),
   config=70 (`:61-70`), GPU fail-fast (`:73-82`).

## Замечания (не влияют на вердикт)

- Fallback MLP не активируется автоматически при провале kill-гейта primary — только через `--model`; согласуется
  с пре-регом (условно, порядок зафиксирован), автоматической цепочки в коде нет (procedural).
- «Колонка без группы → raise» — косвенно через контроль длины 70; для frozen-набора эффект эквивалентен.

## Согласованность фактов

Kill PASS + батарея mean +0.138 → честный FAIL + test не читался — совместимо с зафиксированным кавеатом B0-K4
(val-сегмент оракула 2.08 < 3.0); числа внутренне непротиворечивы (n_sup 1 192 844, exit-mix, CI, placebo).
