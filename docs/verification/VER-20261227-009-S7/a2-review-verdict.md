# VER-20261227-009-S7 — A2: ревью кода против спецификации

- **Артефакт:** `scripts/diag/surge_s7_direction_20261227.py` (+ `tests/test_surge_s7_direction_20261227.py`)
- **Trial / шаг:** T-20261227-103, S7 «знак при top-10 % |r8|» (PLAN-20261227x SURGE-3, ADR-0064)
- **Планка (пре-рег):** accuracy ≥ 0.53 на обученной модели; «большинство 0.492» — S0-ориентир
- **Агент:** A2 (ревью кода против спецификации; BLIND, отчёты не читал у других верификаторов)
- **Дата:** 2026-12-28
- **Вердикт: PASS** (блокеров нет; код честный, соответствует пре-регу)

## Резюме

Код `surge_s7_direction_20261227.py` полностью соответствует спецификации (пре-рег T-20261227-103 + ADR-0064 +
S1/S2-скаффолдинг). Метка PIT-корректна (q90 только по train-строкам), обе базы q90 (train-q90 рабочая и
глобальная S0-канон) воспроизводятся и явно разделены в отчёте, модель обучается/оценивается ТОЛЬКО на строках
подмножества, гейт — accuracy_OOF ≥ 0.53 без пост-хок подгонки, val-устойчивость оформлена как заметка (не
ворота), канон==RERUN байт-идентичен (проверено SHA256: `d35d2059…` у обоих payload). Лёгкие тесты: **10 passed,
2 skipped (heavy)**. Итог «НЕ решается» — честный FAIL по обученной модели (OOF accuracy 0.50331 < 0.53).

## Таблица проверок

| # | Проверка | file:line | Результат |
|---|---|---|---|
| 1a | **PIT q90_train**: квантиль | |r8| ТОЛЬКО по train-строкам | `surge_s7_direction_20261227.py:127` (`np.quantile(a8[is_train & fin], 0.90)`; val/test не участвуют) | PASS |
| 1b | подмножество = fin & (a8 ≥ q90_train); y = 1[r8>0] | `:129-132` | PASS |
| 1c | S0-глобальная q90 отдельно (ориентир) | `:128,130`, `:227-232` | PASS |
| 1d | subset применяется согласованно: train `tr_all = flatnonzero(is_train & subset)`; OOF `ev_mask=…&subset`; val `~is_train & subset` | `:251`, `:265`, `:294` | PASS |
| 1e | признаки current/past; `ret_net_h8` — таргет (не признак) | `:235-237`; проверено: `ret_net_h8` есть в `target_names.json` и НЕТ в `feature_names.json`; 70 фич = base+cal без ret_net_h8 | PASS |
| 2a | **S0-canon repro**: обе базы в отчёте, честно подписаны | `:322-330`, `:367-374`; тест `test_label_s0_global_q90_repro` — совпало n=119 657 / up 0.49229 / q90 3.575 % (`reports/surge-s7-20261227-a.payload.json`) | PASS |
| 2b | гейт-метрика НЕ переключается между базами | BAR только accuracy_oof 0.53 `:67`; вердикт `:310-311`; S0-база — справочно | PASS |
| 3 | **Фичи 70** = base62+cal8 (микро/cross исключены) | `:235` → `surge_s1_volnext_20261227.py:89-93` (assert len==70, гр.base/cal); train-only std `:238` → `s1.standardize` (`is_train & fin`); гр base 62 / cal 8 в отчёте | PASS |
| 4a | **CV**: 8 purged WFCV verbatim build_folds (purge 8 / embargo 24), fold 0 warm-up | `:248` → `s1:119-158`; c=[0,146,…,1167] (отчёт `cv.c_boundaries`); warm-up `:257-258`; тест `test_build_folds_verbatim_r1` | PASS |
| 4b | val — финальный fit на train; фит/оценка ТОЛЬКО на подмножестве | `:260-267` (fit/stop/ev из tr_all-subset), `:290-301` (val_rows=subset) | PASS (*замечание LOW-1) |
| 5a | **Метрика**: accuracy = mean(argmax(P)==y), pred=(p≥0.5) | `:140-149` (порог 0.5 = argmax бинарного); pooled OOF `:281-287` | PASS |
| 5b | мажоритарный базлайн на ТОЙ ЖЕ популяции: max(up, 1-up) | `:152-159` → OOF **0.51165** (отчёт), НЕ глобальный 0.492 (который идёт справочно как S0-ориентир) | PASS |
| 5c | AUC — вспомогательно, не ворота | `:162-174`; BAR/WFCV-гейт не содержит AUC; вердикт только от accuracy | PASS |
| 6a | **Детерминизм**: seed 20261227, n_jobs=1, early-stop в ctor (xgb 3.4.1) | `:64,79,81`, `:186-188`; xgboost __version__ = 3.4.1 | PASS |
| 6b | payload без generated_utc/elapsed_s | `:441` | PASS |
| 6c | канон==RERUN байт-идентичен | проверено: `a.payload.json == b.payload.json`, SHA256 `d35d2059d94af9f8e2886aab0a4dbfd8be28279b93178317b3e422ee194cb6a1` (оба); тест `test_canon_rerun_payload_byte_identical` (heavy) | PASS |
| 6d | вердикт «НЕ решается» ТОЛЬКО от accuracy<0.53 обученной модели; val_by_year — заметка, не ворота | `:71-75`, `:305-311`, `:377`; тест `:209` (`ok == accuracy_oof_ok`) | PASS |
| 6e | нет пост-хок подбора порога/гейта на OOF/val | порог 0.5 и гейт 0.53 фиксированы; циклов подстройки нет | PASS |
| 7a | **Тесты**: лёгкие asserts с разумными допусками | `test_label_q90_from_train_pit`, `test_label_coverage_counts`, `test_accuracy_synthetic`, `test_majority_accuracy_synthetic`, `test_auc_synthetic`, `test_build_folds_verbatim_r1`, `test_n_test_zero_audit`, `test_label_build_deterministic` | PASS |
| 7b | heavy-тесты под NNR_HEAVY=1 (skip); asserts гейт-логики не ослаблены | `:39-46`, `:200-210` (проверяют `ok==accuracy_oof_ok`, а не подгоняют вердикт) | PASS |
| 7c | n_test=0 аудит | `:401-404`; отчёт n_test=0, day_max 2025-04-23 | PASS |

## Замечания

**BLOCKER: 0 · HIGH: 0 · MED: 0 · LOW: 2**

- **LOW-1 (не-блокер):** финальный fit-сплит train/stop — усечение `tr_all[:cut]`/`tr_all[cut:]` по номеру строки
  (`:290-292`). Строки df-c1 упорядочены slot-major (хронологично по дням), но 152/1 197 785 (0.013 %) строк —
  вне порядка слота (проверка: `np.diff(slot_row)<0` → 152; форвардные довесочные строки). Влияние — только на
  val-оценку (non-gate заметку), OOF-гейт от порядка строк не зависит (маски слотов). Идентично S1-скаффолду
  (`surge_s1:316-319`) — не отклонение, но стоит задокументировать.
- **LOW-2 (косметика):** заголовок MD `## Val (2023-09-13 .. 2025-04-23 …)` (`.py:560`) указывает TRAIN_END как
  начало val, тогда как фактический val-сегмент датасета — 2024-06-04 .. 2025-04-23 (аудит в json корректен:
  `val_day_min/max`). Не влияет на числа/вердикт.

## Свидетельства (доказательства)

- **pytest (лёгкие, heavy пропущен):** `10 passed, 2 skipped in 8.00s`, exit 0
  (команда: `.\scripts\run.ps1 -m pytest tests\test_surge_s7_direction_20261227.py -q -k "not heavy"`).
- **Канон==RERUN:** `reports/surge-s7-20261227-a.payload.json == -b.payload.json` байт-идентичны;
  SHA256 `d35d2059d94af9f8e2886aab0a4dbfd8be28279b93178317b3e422ee194cb6a1`.
- **Среда:** xgboost 3.4.1 (ранний стоп в ctor — корректно), device=cuda (отчёт).
- **Отчёт (sanity, не ground truth):** q90_train 3.543 %, train-q90 subset n=121 483 / up 0.49186
  (рабочая база); S0-canon (глобальная q90) n=119 657 / up 0.49229 / q90 3.575 % / `matches_s0: true`;
  OOF accuracy **0.50331** < 0.53 → `accuracy_oof_ok: false`, вердикт **«НЕ решается»**;
  OOF majority baseline **0.51165** (та же OOF-популяция); OOF AUC 0.5117 (вспомогательно);
  val accuracy 0.5667, val_by_year_ok=true (2024: 0.58173 > 0.55641; 2025: 0.53899 > 0.50276) — но это заметка,
  не ворота (`ok: false`); n_test=0; фичей 70 (base 62 + cal 8); c=[0,146,…,1167]; 5 OOF-лет 2019–2023.
- Проверка вне порядка: `ret_net_h8` есть в `target_names.json` и отсутствует среди 70 признаков
  (признаки current/past, метка — форвардный own-8h net-возврат).

## Команда воспроизведения проверки

```
.\scripts\run.ps1 -m pytest tests\test_surge_s7_direction_20261227.py -q -k "not heavy"
.\scripts\run.ps1 scripts\diag\surge_s7_direction_20261227.py --out reports\surge-s7-20261227-a
.\scripts\run.ps1 scripts\diag\surge_s7_direction_20261227.py --out reports\surge-s7-20261227-b
```
