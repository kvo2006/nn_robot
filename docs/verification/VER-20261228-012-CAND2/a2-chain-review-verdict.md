# VER-20261228-012-CAND2 — A2 (ревью кода против спецификации) — кандидат-2 chain

- Артефакт: `scripts/diag/surge_cand2_chain_20261228.py` (+ `tests/test_surge_cand2_chain_20261228.py`,
  отчёты `reports/surge-cand2-chain-20261228-{a,b}.{json,payload.json,md,S.npz}`, канон `…-20261228.S.npz`).
- Контракт: `docs/experiments/TRIALS.md###T-20261228-104` (геометрия-first, цепочка подзадач).
- Агент: **A2 — ревью кода против спецификации** (слепой; вердикты других агентов не читались).
- Дата: 2026-12-28. Git HEAD: `d50b669d6158cd9d9efb90bcd7cccbc3c7bda2e5`.

## Вердикт: **PASS** (0 BLOCKER / 0 HIGH / 0 MED / 3 LOW)

Ревью line-by-line + CPU-проверки (без CUDA — GPU занят параллельной батареей `surge_cand2_accept`,
training не запускался; требование RULES §6 «CUDA обязателен» проверено по коду гейта `require_cuda`).

## Таблица проверок

| # | Проверка | Доказательство (`file:line`) | Результат |
|---|---|---|---|
| 1 | **Формула**: `G = sign(gbdt70_cs) * c` | `build_composite` 388–414; `G[cand] = sign_skel[cand] * c_full[cand]` (413); `c` = CS-rank conviction; `conviction = r_tp*w_inplay*w_mag` (405) | PASS |
| 2 | `gbdt70_cs = gbdt70 − rowmean` per slot (не column/global) | `build_sign_skeleton` 367–381: `mu = mean(row[fin])` по строке (слоту), `dev = row − mu`, `sign(dev)`; NaN где строка пуста | PASS |
| 3 | Знаменатель рангов per-slot finite (не панель/глобально) | `_slot_percentile` 112–127: per-строка, `k=fin.sum()`, `(r−1)/(k−1)`; в `build_composite` ранги на маске `cov` (покрытые ячейки) 396–402 | PASS |
| 4 | `w_inplay = 1[rank(p_inplay) >= 0.5]` точно `>=`, не `>` | 403 `(r_ip >= 0.5)`; NaN-ячейки → NaN (исключены), не 0 | PASS |
| 5 | `w_mag = 0.5 + 0.5*rank` (только уменьшение) | 404 `0.5 + 0.5 * r_mg` ∈ [0.5, 1.0] | PASS |
| 6 | q-гейт `p_tp >= train-q85`, порог PIT train-only | 524–525: `tr_mask = is_train & (day<=TRAIN_END)`, quantile 0.85 по **OOF**-строкам train; val/test не участвуют; гейт 409–410 | PASS |
| 7 | **Align/G железо**: npz-панель (20087×153) row=slot/hidx, col=name == df-c1 grid p2 | **CPU-проверка**: `chain.gbdt70 == frozen gbdt70` элемент-в-элемент (NaN-aware) `True`, finite 1 117 419; `sign_skeleton == build_sign_skeleton(frozen)` `True` (полная панель); точечные ячейки (10000,77)/(15000,120) знак −1 совпал; `G == build_composite(aux+frozen+q85)` exact `True` (полная панель) | PASS |
| 8 | Знак берётся из РЕАЛЬНОГО npz элемент-в-элемент, не синтезирован | 529 `np.load(FROZEN_NPZ)["gbdt70"]` с assert shape (530); sign_skel = `build_sign_skeleton(gbdt70)` (531); CPU-сверка (#7); p2 сохранён как `S[slot_row,name_col]` (`hh_b1_gbdr_rank.build_oof_score_matrix` 287–304; `surge_p2_20261225.py:656`) | PASS |
| 9 | Подзадачи по контракту лестницы: df-c1, 70 фич base62+cal8, train-only std, 8-F WFCV purge8/embargo24, seed 20261227, n_jobs=1 | `feature_columns_70` 89–93 (70 фич); `standardize(Zraw, is_train & fin)` во всех `_run_sX`; `build_folds` 119–158 (8 фолдов, purge 8, embargo 24, fold 0 warm-up), фит на train-строках фолда, финальный fit на train 85 % (`FIT_SHARE`); reuse `sX.fit_*` — seed/n_jobs=1 из модулей лестницы | PASS |
| 10 | Модели обучены только на train-строках; val только predict | `tr_all = is_train & fin` во всех `_run_sX`; val_rows = `(~is_train) & fin` только `predict`; в thresholds val/test не участвуют | PASS |
| 11 | `spw` S4 = n_neg/n_pos по train (12.8005), не re-fit на val | 239–243: `fin & is_train`; мат. s34 (226–229); spw применяется как в лестнице (неокруглённый, как s34 267/305) | PASS |
| 12 | `q90_train` PIT (3.543) | `s2.build_inplay_label(Y, ti, is_train)` 196 — quantile по train (s2:102); отчёт q90_train_pct=3.543 | PASS |
| 13 | Детерминизм: seed, n_jobs=1, payload без generated_utc/elapsed_s, canon==RERUN | 77, 619–623 (payload без utc/elapsed), `_run_sX` reuse; **CPU**: sha256 `-a`/`-b`/канон `.S.npz` = `c0d7ed43…` (байт-идентичны); payload.json a==b шa `d51a44ef…` (байт-идентичны); `a.G==b.G`, `a.payload_sha==b.payload_sha`, `a.chain==b.chain` (True) | PASS |
| 14 | Freshness/leak: n_test=0, day<=VAL_END, split train/val | 486–489 (assert day<=VAL_END, split ∈ {train,val}); **CPU**: splits train 926752/val 271033/тест 0, day.max=2025-04-23; gap-строки 207601 → NaN в G документированы (518–521, 604–606) | PASS |
| 15 | GAP (train, 2023-09-13..2024-06-03) → NaN в G задокументировано | 24–26, 594, 604–606 (`gap_note`), `audit.gap_rows=207601`, tested (test_report_q85_and_gap_documented) | PASS |
| 16 | Честность отчёта: q85 помечен OOF/train PIT; mean\|G\|, share_nonzero, coverage; кавеаты | `params.q85_method` (591), `g_stats` (123–127 в JSON: n_g_nonzero 134449, mean_abs_G 0.840973, share 0.1433), coverage (609–611); концентрационный превью помечен «НЕ гейт» (md:22, код 418); направление явно «из frozen gbdt70 (S7 FAIL)», не overclaim (md:4) | PASS |
| 17 | Тесты: инварианты/якоря/формула/детерминизм/n_test=0; тяжёлые — skip | Unit-формул: `test_build_composite_pure_small` (79–92), `test_build_sign_skeleton` (69–76), `test_slot_percentile_*` (57–66); якоря exact ≤1e-4 (161–177); `test_payload_sha_fields_consistent` (95–113); shape/dtype/ranges/coverage_region (131–151); n_test=0 (155–157); тяжелые `NNR_HEAVY=1` + `pytest.mark.heavy` (46–49, 194–247) — в CI light-путь asserts НЕ ослаблены | PASS |
| 18 | **Лёгкие pytest** (CPU), команда ниже | `.\scripts\run.ps1 -m pytest tests\test_surge_cand2_chain_20261228.py -q -k "not heavy"` → **10 passed, 3 deselected**, exit 0 | PASS |

## Замечания (LOW, не блокеры)

1. **LOW — кавеат «двойное центрирование G» отсутствует в отчёте.** Превью концентрации помечен «НЕ гейт»
   (md:22), но отчёт не содержит явной оговорки, что frozen judge (слой книги) может повторно CS-центрировать
   G при конструировании книги (потенциальное двойное центрирование слоя уверенности c при деке). Это
   документационный пробел для NEXT-приёмки, не ошибка артефакта (G сам по себе корректен).
2. **LOW — знаменатель рангов.** `rank(p_tp)/rank(p_inplay)/rank(p_mag)` считаются среди ячеек `cov`
   (все кирпичи + знак конечны), а не среди всех конечных p_tp — внутрислотовая конечная база (не глобальная),
   слегка уже буквальной трактовки «среди FINITE имён». Дизайн-решение, документировано «per-slot finite»;
   на формулу/утечку не влияет.
3. **LOW — `qv_pred` хранит raw QV-предсказание S8 (не sqrt).** Пре-рег называет qv_pred «S8 sqrt(QV)»;
   в скрипте это aux для раннего выхода, sqrt должен браться при потреблении в книге. Влияет только на
   потребителя aux, не на G. Рекомендация: зафиксировать в NEXT-приёмке `qv_use = sqrt(qv_pred)`.

## Evidence / hash

- Лёгкие тесты: **10 passed, 3 deselected** (deselected = 3 heavy: `test_n_test_audit_zero_and_split`,
  `test_chain_reproducible_from_aux`, `test_canon_rerun_G_byte_identical` — требуют `NNR_HEAVY=1`).
- CPU-проверки (скрипт `%TEMP%\a2_check.py`, numpy+минимальные загрузки, CUDA не использовался):
  - `chain.gbdt70 == frozen.gbdt70` (`reports/surge-p2-20261225-real-b.S.npz["gbdt70"]`) — exact, NaN-aware, True;
  - `chain.sign_skeleton == build_sign_skeleton(frozen)` — exact, True (полная панель 20 087×153);
  - `G == build_composite(aux + frozen + q85)`, `c_full` тоже — exact, True (полная панель);
  - спот-ячейки (10000,77) и (15000,120): frozen gbdt70 −1.x → sign −1, saved −1;
  - q85_thr=0.587032, q90_train_pct=3.543; day.max=2025-04-23; splits train/val = 926752/271033;
  - canon==RERUN: sha256 `-a.S.npz`==`-b.S.npz`==канон `surge-cand2-chain-20261228.S.npz` = `c0d7ed43dd9bde86c51600d5…`;
    payload.json a==b, sha `d51a44efbb0d3e07…`; payload_sha256 отчёта `103d013b322d925d315a13d5bb188c5af436e5e32a9730302f3340d5543b4a17`.
- CUDA-обучение НЕ запускалось (правило параллельной батареи); светлый путь не требует GPU.
- Список прочитанного: `TRIALS.md:4817-4838`, `surge_cand2_chain_20261228.py` (все 718 строк),
  `test_surge_cand2_chain_20261228.py`, `surge_s1_volnext_20261227.py`, `surge_s2_inplay_20261227.py`,
  `surge_s3_s4_barriers_20261227.py`, `surge_s6_magnitude_20261227.py`, `surge_s8_path_20261227.py`,
  `surge_d0_20261224.py`, `surge_p2_20261225.py`, `surge_a1_accept_20261227(_shared)`,
  `hh_b1_gbdr_rank.py(build_oof_score_matrix)`, отчёты chain -a/b.
