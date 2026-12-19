# EXP-20261219-003 — D2: признаки и таргеты под зоны D1 (DATA-FIRST → GPU-NN, PLAN-20261219s, T-20261219-63)

- **Статус:** **ВЫПОЛНЕНО — immutable тензор-кэш 153u + QA, инварианты PASS, канон == RERUN:
  `reports/df-d2-20261219.{json,md}` (payload `6429437e…`, canon == RERUN ×2), переход **отчёт → D3** (модели на GPU).**
  Волна информационная (гейта нет; единственный числовой порог T-20261217-54 — только D5). Метрики — в решательном
  пространстве; средний IC — диагностика (не трогали).
- **Гипотеза/критерии — ДО прогонов:** пре-рег T-20261219-63 в `docs/experiments/TRIALS.md` (вселенная 153u,
  37 PIT-признаков, 9 таргетов, сплит 85/15, инварианты, no-lookahead-тесты, бюджет CPU/I-O).
- **Автор/оркестратор:** opencode (владелец: kvo2006). **Дата:** 2026-12-19.
- **Git SHA:** ветка `wip/lp-net`; HEAD `a7a233c` (на момент генерации канона; финальный коммит волны — в чек-листе
  задачи); payload `6429437e54fca2d076492d1611fbdbc24fa5a63d937f759948fcc698f5308f2c`.
- **Конфиг/данные:** `.tmp/hg_hourly_300.parquet` (153u после 1m-QA), `.tmp/hg_hourly_entry_300.parquet` (delay 7/15/60),
  `data/raw/moex_shares/RUN-20261207-224128-ca68936/candles/<SECID>/1m.parquet`,
  `data/raw/imoex/RUN-20261208-imoex-full/imoex_daily.parquet`,
  `data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet`; издержки 14.5 бп RT; барьеры SL 0.08 / TP 0.2 / H 24.

## 1. Объект и наблюдения

- **Валидный часовой бар** имён из `hg_hourly_300` (QA: ≥1000 дней, ≥40 1m-строк/час, ≥500 баров) → **153 имени**
  из 300 в 1m-хранилище. Панель: `build_hourly_panels(h)` — hidx/слот_день/час/day_idx, OHLCV(value)/valid/hbp;
  **N = 1 197 785 валидных баров, 20087 слотов, 1589 торговых дней, период 2019-01-03…2025-04-23**.
- `test` (≥ 2025-04-24) **не читался** (hard-cut `VAL_END` 2025-04-23, assert; max_day 2025-04-23).
- **Сплит (по торговым дням):** train **85.02 %** / val **14.98 %** (последние ≤15 %; obs-доля val 17.23 % —
  информативно: позже сессии длиннее); внешний test отсутствует (`n_test_in_aggregates=0`).

## 2. Признаки (37) и таргеты (9) — как в пре-реге

- **1m-микро (бакет = MSK-час, только строки begin < конца часа):** `rv_1m`, `skew_1m`, `kurt_1m`, `jump_max_1m`,
  `jump_n_3sig`, `vwap_dev`, `active_min_density`, `range_pos`, `hour_dir`, `ret_intraday`, `log_value`.
- **own-bar:** `ret_1h`, `ret_overnight` (только первый бар дня), `vol_z`, `val_z` (окно 200, MINP 50), `hour_int`
  + 6 dummy часов (HOUR_LABELS).
- **рынок/residual/ранги:** `imx_ret20_pit` + `imx_ret20_q` (IMOEX 20д, shift 1 — PIT), `ret_xs_mkt` (ret_1h −
  EW-среднее слота), `ret_xs_sector` (только SECTOR_MAP_40, иначе NaN), `rank_ret_1h`, `rank_vwap_dev`, `rank_vol_z`.
- **события:** `days_to_div` (до экс-дивиденда, ex = last_buy_date+1; PIT-оговорка объявления — в манифесте),
  `div_pre_window` (days_to_div ∈ [1,5] — зона H-div-pre SHORT), `div_ex_day`, `days_to_exp`, `exp_window`,
  `sector_id`, `sector_cov`, `opts_cov`.
- **Таргеты:** `ret_net_h{1,4,8,24}` (fwd own-H close-to-close − 14.5 бп), `tp_before_sl_24` (SL=entry·0.92,
  TP=entry·1.20 — **TP ≥ 2·SL**, entry = fill delay-7, `has=False → NaN`), `barrier_outcome_24`, `meta_ok`,
  `is_top5_h8`, `rank_pct_h8` (суррогат ранга, анализ).

## 3. Кэш / манифест / клиппинг

- Тензор-кэш `data/processed/datasets/df-d2-20261219/` (gitignored): `features.raw` float16 **1197785×37**
  (sha `b9187185f2ad…`), `targets.raw` float32 **1197785×9** (sha `b9e68e2e12c1…`), `index.parquet`
  (secid, day, hour, slot_row, name_col, split), `feature_names.json` (37), `target_names.json` (9), `manifest.json`
  (пофайловый SHA256, параметры, git sha a7a233c, val_end, N_obs, схема, кавеаты, клип).
- **Канон-решение по аномалиям:** диагностика выявила искажение масштаба value/volume в raw 1m-озере у 7 имён
  (VTBR/PLZL/T/GMKN/TRNFP/ROLO/LENT; vwap_dev до 5.2e7 бп, канонный float16-гад 6e4 fail-fast) ⇒ применены
  **пер-фич абсолютные PIT-safe кэп-кэпы** (количество кэппированных наблюдений по каждому признаку фиксируется;
  клип только в кэш, raw-фрейм сохраняется для QA-статистики выбросов). Пороговые значения — в манифесте
  (`FEATURE_CLIP_CAPS`); покрывают искажённые имена и далёкие горизонты div/exp.
- **Манифест без самозаписи (фикс после A1):** `manifest.json` не содержит хеша самого себя (самоссылка циклична по
  построению; предыдущая версия хранила устаревшие sha/размер черновика — вскрыто верификатором A1). Целостность
  самого манифеста обеспечивается payload-sha канона + канон==RERUN; список `files` — 5 файлов данных/имён.
- **Clip (зафиксировано):** `n_clipped_total = 94 283 obs (7.87 %)`: `vwap_dev` **74 100** + `days_to_div` **20 183**;
  других кэппированных признаков 0; после клипа float16 |max| ≤ 60000.
- **Coverage:** сектора `SECTOR_MAP_40` — 40/153 имён (names 26.1 %, obs **57.8 %**; остальным sector-признак NaN,
  `sector_cov`=0); опционы `SHARE_TO_ASSETCODE` — 4 имени (2.6 % < 25 %) ⇒ опционные признаки **НЕ входят** в датасет,
  флаг `opts_cov` оставлен.

## 4. QA (report, не гейт)

- **Пропуски (train/val раздельно, в отчёте):** `ret_overnight` ~88 % (NaN на не-первых барах дня — это овернайт-гэп,
  ожидаемо), forward-таргеты ~0.61 (хвосты нет полного горизонта), остальное — по признакам в отчёте.
- **Выбросы (|z|>6 MAD, count + clip fraction):** активные минуты 15.3 % (техническая плотность), искажённые имена
  в `vwap_dev` 10.0 % (до клипа), `jump_max_1m`/`rv_1m`/`ret_1h` ~6.3–6.9 % (жирные хвосты 1m), остальные < ~6 %;
  всего затронуто 16/37 признаков. Диагностика.
- **Стационарность:** средние/σ по календарным годам ключевых признаков (`ret_1h`, `vol_z`, `log_value`, `vwap_dev`,
  `rv_1m`, `rank_ret_1h`) — в отчёте (дрейф волатильности и объёмов ожидаем; кросс-секционные ранги устойчивы).

## 5. Инварианты — **PASS (все)**

`n_test_in_aggregates_is_zero` True (аудит: max day ≤ VAL_END), `panel_bounded_le_val_end` True,
`lookahead_ok` True, `val_days_le_15pct` True (14.98 %), `obs_equals_valid_bars` True (1 197 785),
`feature_columns_match` True; детерминизм внутри прогона — `determinism_cache_manifest`, `determinism_qa`,
`determinism_split`, `determinism_targets`, `determinism_payload_x2` — все True (два построения в одном прогоне
байт-идентичны). **Канон == RERUN ×2** (payload `6429437e…` и кэш байт-идентичны в двух отдельных процессах,
diff только `generated_utc`/`timing_s`). Тайминг (CPU/I-O): load ~1.2 с, features ~61…70 с, dataset_build_x2 ~30 с,
total ~92…103 с.

## 6. Test (один раз)

Не проводился и не читался (hard-cut `VAL_END` 2025-04-23; `n_test_in_aggregates=0`; `test` — только D5 по
T-20261217-54).

## 7. Проверка

- [x] Волна 1: воспроизведение (A1) + код (A2) — **reduced 2/2, PASS (2/2)** (research-артефакт, решение владельца
  2026-12-06). A1: первый прогон FAIL по самозаписи `manifest.json` → исправлено → перепроверка PASS
  (payload `6429437e…` == RERUN ×2, сверка хешей 5/5, spot-check 50/50). A2: PASS, 0 блокеров, 7 non-blocking.
- Ссылка: `docs/verification/VER-20261219-003/` + `logs/verification/VER-20261219-003/`.
- Материальный артефакт — датасет/кэш + числа отчёта; VER фиксирует перечень и данные.

## 8. Решение

D2 ЗАКРЫТ. Immutable датасет/кэш 153u построен, QA и инварианты PASS, канон == RERUN. **Переход D2 → D3**
(модели на GPU, T-20261219-64, ≤12 GPU-ч): лестница L1 ridge → L2 GBDT → L3 low-cap MLP → L4 TCN → L5
TCN+cross-attention на одних purged-фолдах (8 блоков, purge 8 + embargo 24 own-bar); метрики — top-k EV /
precision@k / hit + книга судьи (средний IC — диагностика); правило парсимонии и правило выбора кандидата
зафиксированы в пре-реге ДО кода D3; `run.json` обязателен. `test` не читался; frozen (цель 3 %, риск, сплит,
порог T-20261217-54) не тронуты; живая торговля запрещена (G7/G8); GPU в D2 не использован (CPU/I-O ~92 с;
GPU-обучение — обязательный D3), использован в предшествующих циклах (RTX 5060 Ti 16 ГБ).

## 9. Воспроизведение

```powershell
.\scripts\run.ps1 scripts\diag\hg_d2_20261219.py        # канон (payload 6429437e…, кэш data/processed/datasets/df-d2-20261219/)
.\scripts\run.ps1 scripts\diag\hg_d2_20261219.py        # RERUN (канон == RERUN)
.\scripts\run.ps1 -m pytest tests\test_d2_features.py tests\test_d2_dataset.py -q   # 24 passed
```

## Ссылки

- План: `docs/research/PLAN-20261219s-data-first-gpu-nn.md` (§3 D2/D3); ADR-0042; PROMPT-short.
- Пре-рег: `docs/experiments/TRIALS.md` T-20261219-63 (детализация D2), T-20261219-64 (пре-рег D3).
- Код: `src/nn_robot/data/hg_d2_features.py`, `src/nn_robot/data/hg_d2_dataset.py`,
  `scripts/diag/hg_d2_20261219.py`, `tests/test_d2_features.py`, `tests/test_d2_dataset.py`.
- Отчёт: `reports/df-d2-20261219.{json,md}` (payload `6429437e…`), канон==RERUN; кэш `data/processed/datasets/df-d2-20261219/`.
- Проверка: `docs/verification/VER-20261219-003/` (reduced 2/2).
