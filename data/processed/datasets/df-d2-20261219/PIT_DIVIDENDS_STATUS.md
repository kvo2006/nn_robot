# Дивиденды PIT — статус в df-d2-20261219 (кавеат A2) и план исправления (H0 → H2)

- **Дата:** 2026-12-20 · **волна:** H0 плана `PLAN-20261220t` «HARVESTER-1H»
- **Относится к:** `data/processed/datasets/df-d2-20261219/` (immutable, D2, payload `6429437e…`),
  кавеат ревью A2 — см. `docs/verification/VER-20261219-003/`.
- **Тензорные файлы НЕ пересобираются** (immutable + годая fingerprint в `manifest.json`):
  `features.raw sha256 b9187185…`, `targets.raw b9e68e2e…`, `index.parquet ede53c8b…` — не меняются.

## Проблема

В `df-d2` div-признаки (`days_to_div`, `div_pre_window`, `div_ex_day`) строились из
`last_buy_date + 1d` (дата последней покупки/исполнения, источник `hg_d2_features._div_day`),
что для покупателя (long) эквивалентно ex-date. Это **lookahead/PIT-кавеат**: дата
объявления дивиденда (`declared_date`) может быть позже ex-date/последней даты покупки,
а сигнал, доступный в момент t, — только по `declared_date ≤ t`.

Источник: `data/raw/dividends/RUN-20261215-075954-4f86c04/` — 1752 события, колонка
`declared_date` присутствует на всех записях (проверено в H0).

## Решение (двухэтапная)

1. **H0 (эта волна) — «исключить»:** база H1 — **`S_nodiv`** (LGBM rank-pct на 34
   признаках, без div-фич; индексы drop `days_to_div/div_pre_window/div_ex_day`).
   Именно `S_nodiv` — рабочая точка H1/H2 (cap16, SL 2 %, H8: mean +2.730 %/мес,
   EV 58.5 бп, 414 сделок — канон `reports/hh-h0-20261220.md`).
   `S_all` (37 фич, с div-фичами) остаётся только как диагностика эффекта.
2. **H2 (`df-h1`)** — полная пересборка: div-признаки по **`declared_date ≤ t`**
   (PIT-корректно), т.е. известные объявленные дивиденды до слота. Тензоры пересобираются
   с новым manifest. Если объявление отсутствует в достаточном окне — признак NaN.

## Что для этого нужно

- `data/raw/dividends/` → parquet/CSV с `declared_date`, `secid`-маппингом на `name_col`;
- правило PIT: на слоте `s` используется дивиденд только если `declared_date ≤ hidx[s]`;
- ex-date/amount-признаки остаются как цели-механика (не фичи).

## Проверка

- Канон==RERUN ×2 `reports/hh-h0-20261220.{json,md}` (H0) — на `S_nodiv`;
- тензорные SHA256 df-d2 не меняются (immutable);
- H2: отдельный манифест + VER 2/2.
