# VER-20261208-002 — W0 xsec-alpha-factory: данные + сплит (PLAN-20261208d, reduced-scope 2/2)

- **Артефакт:** `src/nn_robot/data/split.py` (`split_day_grid`, 166-237) + `src/nn_robot/data/ingest_shares.py`
  (`build_split`/`_split_summary`/`qa_report`) + `src/nn_robot/data/xsec_panel.py`
  (`_ohlc_valid`/`normalize_daily`/`build_panel`/`build_feature_rows`/`panel_summary`) +
  `scripts/build_xsec_panel.py` + `scripts/fetch_imoex.py` + `tests/test_split.py` +
  `tests/test_ingest_shares.py` + `tests/test_xsec_panel.py` (9) + `configs/ingest_shares.yaml`.
- **Артефакт данных:** frozen panel `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet` +
  `manifest.json` + `run.json`; отчёт `reports/xsec-panel-RUN-20261208-xsec1.json`;
  IMOEX-кэш `data/raw/imoex/RUN-20261208-imoex-full/imoex_daily.parquet`.
- **Масштаб 2/2:** волна данных до первого кандидата — reduced-scope A1+A2 (решение владельца 2026-12-06;
  полная 3×2 только для кандидата, перед merge в `main`).
- **Git SHA:** `04f87f4` (commit на `wip/xsec-alpha-factory`; push `cc7c4c1..04f87f4`; тег `xsec-W0-done`).
  Пометка: `git_sha` в отчёте панели = `cc7c4c1` — HEAD на момент *сборки* панели (05:34 UTC); между сборкой
  и коммитом менялись только доки, код идентичен. Повторная сборка на `04f87f4` должна дать байт-тот же sha.
- **Автор (не проверяет):** opencode; **оркестратор:** opencode; **владелец:** kvo2006.
- **Мотивация:** материал — дефект S0 (split 70/15/15 per-secid → 413/415 test-дней в train, block_changes
  1532). W0 = глобальная day-axis хронология + frozen panel для W1–W4.
- **Критерии приёмки (W0 done_when, PLAN §2):** overlap test∩train = 0; `chronology_ok=true`; rows ≥ 550 000;
  forward-coverage ≥ 0.95 при h ≤ 10; sha256 стабилен (reuse). Плюс RULES §3.1: val/test ≤ 15% (day-доли).

## Канонические числа (для слепой сверки A1; не подсказывать «правильный ответ»)

- panel: **rows 583 260 / secids 494 / days 2749** / 2016-01-04…2026-12-07; purge 11 / embargo 5;
  n_excluded 7462; rows-frac train 0.6241 / val 0.1594 / test 0.2166; **day_fractions 0.7003 / 0.1499 / 0.1499**;
  val_ok true, test_ok true; train_day_max 2023-09-12 < val_day_min 2023-09-13; n_test_days 412,
  n_test_days_overlap_train 0, n_val_days_overlap_train 0; day_axis_block_changes 2, block_changes 2,
  block_changes_max_per_name 2; chronology_ok true.
- forward_coverage 1:0.9948, 3:0.9894, 5:0.9843, 10:0.9721, 21:0.9472; forward_coverage_ok (h≤10) все true.
- gates: overlap_zero/chronology_ok/rows_ge/forward_coverage_ok/sha_stable/all_pass = true.
- **sha256 panel = `a04866cda0442063573f5fc8c356b58d7b36d03575810d407e6757109ebaa9b0` == manifest**;
  IMOEX rows 2750, sha `d15ea8886dd4a7f0013599a088d8e7f3076620118c74b1a057abb750c9305f77`.
- Тесты: батч `test_split.py test_ingest_shares.py test_xsec_panel.py` = **39 passed**; полный pytest = **1527 passed**.
- Дефект S0 ДО фикса (сверять «исправлено»): 413/415 test-дней и 93 815/94 836 test-строк (98.9 %) делили
  день с train; `segment_block_changes` 1532.

## Пакет контекста A1 — независимое воспроизведение с нуля (слепое)

1. Проверить, что сплит-код на HEAD `04f87f4` собран; запустить:
   ```powershell
   .\scripts\run.ps1 -m pytest tests\test_split.py tests\test_ingest_shares.py tests\test_xsec_panel.py -q
   .\scripts\run.ps1 -m pytest -q            # полный non-GPU (ожидание ~2 мин, 1527 passed)
   ```
2. Пересчитать панель НЕЗАВИСИМО (не через `build_xsec_panel.py` целиком — свой путь): загрузить лейк
   `data/raw/moex_shares/RUN-20261207-224128-ca68936/daily/*.parquet` (511 файлов, 632 304 строки) +
   IMOEX `data/raw/imoex/RUN-20261208-imoex-full/imoex_daily.parquet`; построить `(secid,day)`, глобальный
   календарь **только по валидным OHLC-дням** (open/high/low/close > 0 & notna), хронологический 70/15/15
   (val/test = floor(0.15·n_days), tail), purge 11 / embargo 5 дневными окнами, forward-returns h∈{1,3,5,10,21}
   raw + market-adj (IMOEX ffill), флаги bad_event/age_days/liquid20. Сверить: rows/secids/days, day-доли,
   хроно-инварианты (train_day_max < val_day_min, 0 пересечений), n_excluded, coverage, block_changes,
   sha256 == `a04866cd…`.
3. Проверить `chronology_ok` независимо из колонок `segment`/`day` панели (не из отчёта):
   `max(day|train) < min(day|val)`; `set(test_day) ∩ set(train_day) = ∅`; `set(val_day) ∩ set(train_day) = ∅`;
   per-name day-sorted segment: ≤ 2 переходов.
4. **Байт-детерминизм:** повторная сборка через `--reuse` на том же run-id (sha==manifest, без перезаписи);
   при желании — свежий run-id на HEAD `04f87f4` и сверка sha с `a04866cd…`.
5. Проверить, что defekt S0 устранён: в панели 0 test-строк, делящих день с train (это и есть
   `n_test_days_overlap_train == 0`), и each-name блок-переходов ≤ 2.
6. Сверить, что замороженный S0 split `data/reference/shares_split/RUN-2026*/split.parquet` **не изменён**
   (git status / mtime / sha).

## Пакет контекста A2 — слепое ревью кода против RULES/PLAN (слепое)

- `split.py::split_day_grid` (166-237) + `chrono_split` (107-163): глобальный календарь, «test — последний
  непрерывный хвост», день-окна purge/embargo, hard-инварианты n_val/n_test ≤ 15%.
- `ingest_shares.py::build_split` (952-1023) / `_split_summary` (882-950): day-доли в `val_ok`/`test_ok`
  (time-axis семантика 70/15/15), reuse-идемпотентность (sha==manifest), гейт-бит `chronology_ok`.
- `xsec_panel.py`: `_ohlc_valid` (маска качества), `build_panel` (сплит-календарь = валидные OHLC-дни,
  excludes халт-плейсхолдеры 2022-02-28…03-23 — иначе 415/2767=0.151>0.15), `_fwd_returns`/`_imoex_forward`
  (PIT: forward-доходности — таргеты, не фичи; bad_event |r|>25 %), `panel_summary` (day-доли, block_changes,
  chronology_ok, forward_coverage).
- `scripts/build_xsec_panel.py`: `--lake/--run-id/--out-root/--reuse`, fail-fast на отсутствие IMOEX
  (`_discover_imoex` сверяет sha), done_when-гейты с exit 1 при FAIL, манифест+run.json, no перезапись frozen.
- Критично проверить:
  1. **Никакого lookahead/утечки**: forward-returns считаются только на «сегодняшних» данных входа; халт-дни
     не дают валидных панельных строк; сплит строго хронологичен на day-axis; IMOEX-признаки входа — только ≤ D.
  2. **Семантика 70/15/15**: day-доли ≤ 0.15 (RULES §3.1) — панель 0.1499/0.1499; row-доли могут отличаться.
  3. **Не перезаписаны** frozen S0 split / labels / F2–F5 сторы.
  4. Гигиена: без абсолютных путей, без секретов, детерминизм, типизация, `pathlib`.
  5. Полный pytest 1527 passed.
- Формат ответа: ≤ 300 слов + `file:line` + команды/числа/доказательства; вердикт PASS/FAIL/BLOCKED.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля | **PASS** | См. ниже |
| A2 | Ревью кода/логики против спеки/гейта | **PASS** | См. ниже |

## Доказательства A1 (2026-12-08, слепое)

- Тесты: `run.ps1 -m pytest tests\test_split.py tests\test_ingest_shares.py tests\test_xsec_panel.py -q`
  → exit 0, **39 passed**; полный pytest → **1527 passed** (110 с).
- **Независимый пересчёт панели** (свой код `.tmp/a1_rebuild.py`, без импортов `nn_robot.*`; 511 файлов
  daily-лейка + IMOEX, OHLC-маска, глобальный day-календарь, хроно-сплит val=test=floor(0.15·2749)=412,
  purge 11/embargo 5, forward raw+mkt, bad_event>25 %, age/liquid20): rows **583 260 / secids 494 /
  days 2749** / excluded 7462 / segments 361 736/95 593/125 931; **мой parquet sha256 =
  `a04866cda044…` — байт-идентичен frozen**; покадровое сравнение всех 25 колонок — 0 различающихся ячеек.
- Summary из колонок панели (не из отчёта): day_fractions 0.7003/0.1499/0.1499, val_ok/test_ok True,
  train_day_max 2023-09-12 < val_day_min 2023-09-13, overlap test∩train=0 и val∩train=0 (в т.ч. на уровне
  (secid,day) — 0 общих пар), block_changes 2 (per-name max 2), chronology_ok True,
  forward_coverage 1:0.9948/3:0.9894/5:0.9843/10:0.9721/21:0.9472 — всё совпало.
- Детерминизм: `--reuse` → exit 0, panel не переписан (sha `a04866cd…`), gates.all_pass=true; свежий
  run-id через build-скрипт → sha `a04866cd…` байт-идентичен (артефакт прибран, worktree очищен).
- Дефект S0 устранён: 0 test-дней и 0 (secid,day) пар, делящих день с train; 0 имён с регрессией сегмента;
  S0 `shares_split/*.parquet` не тронуты (mtime прежние). test-строки присутствуют (125 931), их
  возвраты для решений не читались. IMOEX sha `d15ea888…`/2750 строк — ок.

## Доказательства A2 (2026-12-08, слепое)

- Тесты: 39 passed + полный pytest **1527 passed**, exit 0.
- Глобальная хронология: `split.py::split_day_grid`(166-237) ложит `chrono_split` на union-календарь, seg
  через searchsorted; независимый пересчёт frozen-панели: day-axis transitions **2**, overlap test∩train
  **0**, max per-name transitions **2**, `chronology_ok` (xsec_panel.py:299-301); `_split_summary`
  (ingest_shares.py:916-929) — те же инварианты.
- Day-axis семантика 70/15/15: day-frac 0.1499 ≤ 0.15 (row-доли 0.624/0.159/0.217 — рост вселенной,
  документировано; RULES §3.1 кап на оси времени).
- No-lookahead: `_fwd_returns` — таргеты с NaN-маской по contaminated-окну; фичи PIT (age, trailing
  rolling(20), bad_event из close[t]/close[t-1]); IMOEX ffill — только прошлое (138-152);
  purge/embargo — day-окна на границах (split.py:227-232).
- Халт-дни: split-календарь из `_ohlc_valid` строк (xsec_panel.py:221-229); placeholder-строки SBER
  2022-02-28…03-23 (NaN CLOSE, VALUE=0) подтверждены в лейке.
- Frozen не перезаписан: панель — FileExistsError без `--reuse`; sha файла == manifest `a04866cd…`;
  S0 split RUN-20261207-224128-ca68936 нетронут (run.json purge:1).
- done_when: overlap_zero/chronology_ok/rows_ge/coverage_h≤10/sha_stable → all_pass=true; exit 1 через
  SystemExit (build_xsec_panel.py:209-210). Гигиена: без абсолютных путей/секретов, sort/mergesort,
  детерминизм byte-тестом.
- Findings (не блокируют, в трекер): **MED-1** — `build_split` (ingest_shares.py:986-1003) строит grid из
  всех TRADEDATE (вкл. халт-плейсхолдеры, 2767 vs 2749 дн) → потенциально иные границы, чем панель;
  не утечка, но требует унификации к S1-у `build_split`\панель. **LOW-1** split.py:41-42 «pin test» для
  purge=11 без теста-пина; **LOW-2** fetch_imoex.py:81 reach-in приватного `client._page_limit`;
  **LOW-3** — закрыт (tree чист на момент закрытия тикета).

## Итог

**2/2 PASS (reduced-scope 2/2 для data-волны, решение владельца 2026-12-06).** W0 done_when met все
биты (overlap 0, chronology_ok=true, rows 583 260 ≥ 550k, coverage h≤10 ≥ 0.95, sha стабилен на --reuse).
Замороженная панель `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet` подтверждена двумя
независимыми путями (A1 байт-репро + A2 code-review). MED-1 и LOW-1/2 — в трекер S1/дальнейших волн
(не затронули panel). Код/данные после вердиктов не менялись; test не читался/не сжигался; цель/риск/
сплит/purge не менялись; frozen-сторы не тронуты; живая торговля запрещена (G7/G8).
