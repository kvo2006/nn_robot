# VER-20261227-005-S1 — A2: ревью кода против спецификации

- **Шаг:** SURGE-3 S1 «вола next» (T-20261227-103, PLAN-20261227x, ADR-0064, пре-рег `TRIALS.md` → `### T-20261227-103`)
- **Артефакт:** `scripts/diag/surge_s1_volnext_20261227.py` + `tests/test_surge_s1_volnext_20261227.py`
- **Агент:** A2 (ревью кода против спецификации), слепой, работы A1 не читал.
- **Вердикт: PASS** (0 BLOCKER, 0 HIGH, 1 MED, 3 LOW)
- **body: pytest** → `7 passed, 2 skipped in 10.60s` (`-k "not heavy"`; 2 heavy — корректно скипнуты по `NNR_HEAVY!=1`)
- **payload canon==RERUN:** `reports/surge-s1-20261227-{a,b}.payload.json` байт-идентичны (sha256 `b5d1bac5…`)
- **Команда воспроизведения:** `.\scripts\run.ps1 -m pytest tests/test_surge_s1_volnext_20261227.py -q -k "not heavy"`
  и `.\.venv\Scripts\python.exe scripts\diag\surge_s1_volnext_20261227.py --out reports\surge-s1-20261227-a` (канон; заявляется канон==RERUN ×2)

---

## 1. Таблица проверок

| # | проверка | результат | доказательство (`file:line`) |
|---|---|---|---|
| 1 | Метка PIT: `rv_next[s,n]=rv_1m[n,s+1]`, last-slot-per-name дроп, фичи ≤ текущего слота | **PASS** | `build_rv_next` 100–112: панель `p[slot,name]`, `yp[:-1,:]=p[1:,:]` — сдвиг только по оси слотов, имя сохраняется (кросс-имён нет); тест `test_label_rv_next_pit_shift` проверяет последний слот 20086 → все NaN и сдвиг +1 по ряду имён. Проверено на данных: `(slot,name)` уникальны (0 дублей), 0 слотов с >1 day/hour, все 153 имени хронологичны по day; `features.raw` читается по строкам текущего слота |
| 2 | Подмножество фич: 70 = base62+cal8 | **PASS** | `feature_columns_70` 89–93: `[c for c in fn if grp[c] in ("base","cal")]`, assert len==70. `group.json` (считано): `base 62 / micro 20 / cross 13 / cal 8` → base+cal=70, micro/cross **исключены** (не «все 103»). Порядок = порядок `fn` (совпадает с `fi_use` 257). Стандартизация train-only: `standardize(Zraw, is_train & fin)` 259 → fit med/mu/sd только на train-строках (185–191), val/test не входят в статистику |
| 3 | CV: 8 purged WFCV, purge 8 / embargo 24, фолд 0 warm-up, OOF pooled | **PASS** | `build_folds` 119–158 (slot-уровень, verbatim r1: `train_days=hidx<=TRAIN_END`, c=round(n·j/8), purge=последние 8 слотов хронологически, embargo=первые 24); `test_build_folds_verbatim_r1` сверяет trainmask/evalmask/c с `r1.build_folds` — PASS. Фолд 0 пропущен (277–278); OOF pooled по фолдам 1..7 (299–302); `fold_fit_stop_split` 161–171 по слот-маскам → хронологический 85/15 |
| 4 | Детерминизм: seed, n_jobs=1, early-stop ctor, payload без runtime-полей | **PASS** | `SEED=20261227` 51; `MODEL_PARAMS["n_jobs"]=1` 60; `early_stopping_rounds` в ctor 207 (проверено на xgboost **2.1.0**: `best_iteration`=123 на синтетике, 0 warnings — ctor-kwarg корректен); payload исключает `generated_utc`/`elapsed_s` (435–439); canon==RERUN байт-идентичен (sha256 `b5d1bac5…`, оба файла) |
| 5 | Метрики: R² и RankIC на правильных популяциях, pooled | **PASS** | `r2_score` 214–224 (1−SS_res/SS_tot), `rankic` 227–238 (Spearman rankdata) — обе pooled по OOF (301–302) и pooled по val (323–324); не «среднее лёгкое». by_year val 2024/2025 (329–335). n_test audit 0 (421–431; проверено: max day==2025-04-23, строк > VAL_END == 0) |
| 6 | Честность вердикта: только обученная модель vs пре-рег планка; интерпретация 5/7 | **PASS** | Вердикт (338–344): `bar_ok = OOF R²≥0.25 ∧ OOF RankIC≥0.50 ∧ val_years_ok`, ровно пре-рег (T-20261227-103/`pre_registered.bar`). S0-оракул (R²≈0.49) в вердикт **не входит** (использован в коде только как lag-референс persistence, 313/325, и в комментарии теста). Интерпретация «>=5/7» задокументирована (56, 378–384): val = 2 календарных года (2024–2025) → требуется RankIC>0 и R²≥0.10 во **всех** (строже 5/7). Overclaim «вола кластеризуется a priori» отсутствует |
| 7 | Тесты: якоря с разумным допуском, heavy-gate, нет ослабленных assert'ов | **PASS** | `test_r2_rankic_synthetic_anchor` (162–171): R² 0.9931±0.003, RankIC ±1e-9; `test_label_coverage_counts` (89–103): допуск 1000/1.08M — разумно; `test_standardize_deterministic` (130–159): abs 1e-6/1e-3; `test_build_folds_verbatim_r1` 106–127; `test_n_test_zero_audit` 174–179. Heavy-тесты (189–214) загатечены `_NNR_HEAVY` (43–46) и `_HEAVY_GATE`. `assert True`/пустых проверок нет |

---

## 2. Находки

### MED-1 — финальный fit: 85/15 по номеру строки (по-имённо), а не хронологически
- **Место:** `run_experiment` 316–320: `cut=int(round(0.85*len(tr_all))); fit_all=tr_all[:cut]; stop_all=tr_all[cut:]`, где `tr_all = np.flatnonzero(is_train & fin)` — **индексы строк**, а `index.parquet` отсортирован по `(secid, day, hour)` (по имени, не по времени — проверено: `slot_row` немонотонен, первые 1000 слотов = одно имя 0).
- **Суть:** last-15 % «хвост» для early-stop финальной модели — это **по-имённый срез** (полные истории последних имён), а не временной хвост train. Фолд-уровень корректен (слот-маски → хронологический 85/15, `fold_fit_stop_split` 161–171), а для финального fit заявленное в докстринге/отчёте «early-stop на хвосте 15% train-части» фактически срез по именам.
- **Риск:** не look-ahead (val/test не участвуют) и не влияет на валидность val-метрик (финальная модель обучается строго на train до 2024-06-03, val с 2024-06-04). Но `best_iteration` подбирается по набору, не являющемуся временным хвостом; интерпретация «tail» в отчёте неточна.
- **Рекомендация:** резать по слотам (как на фолдах) или явно задокументировать по-имённый срез. Не блокер.

### LOW-1 — разрыв покрытия OOF vs final fit
- **Место:** `build_folds` 130–132 (fold-TRAIN_END=2023-09-12, канон d0) при том, что dataset-split (df-c1 index) `train_day_max=2024-06-03 / val_day_min=2024-06-04` (отчёт `audit` 26–27; проверено на index.parquet).
- **Суть:** период 2023-09-13..2024-06-03 присутствует только в train финального fit, в OOF-эвал-блоках и val не участвует (OOF покрывает годы 2019..2023-09-12). По спец-заданию фолды обязаны повторять r1 **verbatim** (и тест это подтверждает), поэтому это ожидаемая конвенция, а не отклонение; но md-строка «OOF … полный train-горизонт 2019–2023» и интерпретация «5 лет train» слегка завышают (2023 неполный).

### LOW-2 — заявка «xgboost>=3» vs установленная 2.1.0
- **Место:** комментарий `fit_gbdt` 200–201.
- **Суть:** докстринг пишет «xgboost>=3: early_stopping_rounds в ctor», фактически установлен xgboost 2.1.0 (проверено), и в 2.1.0 ctor-kwarg тоже работает (эмпирически `best_iteration` выставляется, warnings 0). Косметика (уточнить версию в комментарии).

### LOW-3 — lag-референс persistence в сводных OOF/val
- **Место:** 313–314, 325–326; отчёт `oof.lag_reference` r2 0.3325 / rankic 0.7558, val 0.2035/0.685.
- **Суть:** референс `pred = rv_1m` текущего слота включён и помечен корректно — справочная величина (не сравнивается с планкой), претензий нет. LOW — только для прозрачности в этом отчёте (сам по себе ок).

---

## 3. Подтверждённые факты (увидел лично)

- `group.json`: `Counter({'base':62, 'micro':20, 'cross':13, 'cal':8})`, base+cal=70; manifest: `n_features 103`, split copied from df-h1, `n_test=0`, no-lookahead для base/cal (caveats).
- index.parquet: 1 197 785 строк, 20 087 слотов (0..20086 непрерывно), 153 имени, `(slot,name)` дублей 0, слотов с >1 day/hour 0, строк day>2025-04-23 == 0; строки отсортированы по `(secid,day,hour)` (по-имённо).
- `reports/surge-s1-20261227-a.json`: OOF R² 0.6544 / RankIC 0.8194 (n 603 696) ≥ планка; val R² 0.5272 / RankIC 0.7639; val by_year {2024:0.5625/0.7786, 2025:0.4656/0.7409}; `bar.ok=true`, verdict «РЕШАЕТСЯ»; audit train_day_max 2024-06-03 / val_day_min 2024-06-04 / val_day_max 2025-04-23; n_test 0; device cuda; payload_sha256 `73e420d7…`.
- `reports/surge-s1-20261227-a.payload.json` == `-b.payload.json` (байты), sha256 `b5d1bac5…`.
- xgboost 2.1.0: ctor `early_stopping_rounds` + eval_set в fit работает (best_iteration=123, 0 warnings).

## 4. Запреты соблюдены
- `test` не читался (n_test==0 подтверждён); артефакт/тесты/данные не изменялись; git не использовался; субагенты не запускались; вердикты других агентов (в т.ч. a1-repro-verdict.md) не читались.

*Замечание по методу:* A2 ревьюил код по спецификации (пре-рег + ADR-0064 + факты df-c1). Числа отчёта использованы только как сверка якорей, не как ground truth.
