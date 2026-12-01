# F2 — feature store v2 (E1 GBDT baseline)

- **Статус:** черновик → принят (ADR-0016) после ревью
- **Дата:** 2026-12-01
- **Входы (frozen):** labels `RUN-20261201-112000-b4cbe99` (1.5/3.0/H7, ADR-0015),
  daily-лейк merged v1+v2 (`load_daily_lake`), front-календарь
  `RUN-20261201-062645-b199927`, 1m coverage `qa/coverage.parquet` (28 исключений),
  `contract_families.yaml` (mpp/fee).
- **Цель:** PIT-tabular признаки для daily-решения (одно решение/день/контракт);
  первый артефакт E1 (неделя 3 плана): **dataset F2 + GBDT baseline, purged WFCV,
  калибровка, порог на val**. Test не используется для выбора ни на каком этапе.

## 1. PIT-правила (пер-contract, день решения D, decision_ts = 16:05 UTC дня D)

1. **daily-бары:** ТОЛЬКО `TRADEDATE <= D-1` (последний завершённый торговый день
   строго до D). `CLOSE[D-1]` известен к моменту решения. Никогда не читается
   `CLOSE[D]`/`HIGH[D]`/`LOW[D]` (кроме `OPEN[D]`, см. ниже).
2. **intraday (1m) дня D:** бары с `begin < decision_ts` — завершённые до решения;
   сам бар решения не читается (его close лежит в будущем на 16:05). Для 1m-фич:
   `L = последний бар с begin < decision_ts`.
3. **`OPEN[D]`** дозволен только для `gap_d0 = OPEN[D]/CLOSE[D-1] − 1` (единственное
   чтение дня D из daily; то же правило, что в v1 features.py).
4. **front-метаданные:** `days_to_expiry` и `is_roll_window` — календарные (известны
   в D); `cluster`, `mpp/fee`, возраст контракта — константы/ленточные (PIT).
   `front_switch`/`oi`/`volume` дня D в фичи **не входят** (OI(D) — конец дня D,
   PIT-риск; метка уже выбрала контракт, дефиниционно ок, но фича — нет).
5. Окна: неполные → NaN + флаг `*_na` (XGBoost переживает NaN; logit — импутация на train).

## 2. Группы признаков (F2/v1: daily-first; intraday — за гейтом, config `include_intraday`)

### G1 daily (всегда, per contract)
- `ret_{1,2,5,10,21}` (log-returns, daily ≤D-1), `abs_ret_21`, `ret_std_21` (realized vol);
- `vol_atr` = Wilder ATR(14) по daily ≤D-1 / `CLOSE[D-1]` (та же формула, что и в
  labels, но независимый расчёт); входной контроль: совпадает с `atr_pct` метки;
- `range_{1,5,21}`, `range_avg_21` (`(H−L)/C`);
- `gap_d0` (п.1.3);
- `volume_z` (z-score 21 по ≤D-1), `vol_ratio` = `VOL[D-1]/mean(VOL,21)`;
- `oi_z`, `oi_ratio` (то же по OPENPOSITION);
- `ret_vol_corr_21`, `body_{1,3,5}` (|C−O|/range), `upbar_ratio_21`;
- `atr_pct` (несущая метка — PIT D-1; сверка с `vol_atr` как контрол качества);

### G2 контракт/фронт (из front-календаря на день D + families)
- `days_to_expiry`, `ln_days_to_expiry`, `is_roll_window` (0/1), `roll_days_left`;
- `cluster` one-hot (stocks/fx/commod/…), `ln_mpp`, `ln_fee`, `contract_age_days`;
- `front_switch_lag1` = был ли switch на D-1 (из front_switch, PIT ≤D-1);

### G3 cross-asset (фронтовые close-серии по front-календарю, все бары ≤D-1)
- per asset: front-close → `fret_asset_{1,5,21}`;
- рыночное среднее 16 активов → `fret_mkt_{1,5,21}`; `spread_{1,5}` = `fret_asset − fret_mkt`;
- `corr_asset_vs_mkt_21` (rolling correlation фронтовых close-тейпов);

### G4 intraday (опционально, только если `include_intraday`)
- за гейтом coverage ≥0.95 на (secid, year): иначе все G4 = NaN + флаг `intraday_na`;
- `intraday_ret_1630` (от open дня D до L), `intraday_realized_vol`,
  `intraday_range`, `intraday_vol_sum`, `intraday_close_loc` (L-позиция в дневном
  диапазоне), `intraday_count`.

> Первая итерация E1 — **G1+G2+G3, `include_intraday=false`** (дневной baseline,
> не зависит от 1m-гейтов). G4 включается после того, как daily-baseline валиден,
> той же схемой без смены границ/меток (добавление фич = новая версия F2/v1b).

## 3. Гейты (dataset, PIT, НЕ зависят от сегмента)

- `min_daily_days = 30`: строки с короче — дропаются, drop-stat в manifest;
- 1m-гейт — только для G4 (см. §2);
- границы сплита фиксируются на **полной популяции до гейтов** (та же логика, что в v1 §7).

## 4. Сплит и сегмент

- day_axis_split по front-дням (70/15/15), masks `purge=H(7)`, `embargo=5` — **ровно те
  числа, что в `run.json` frozen labels** (rows 15 799/3 827/3 898). В dataset
  `segment` выставляется из `day` строки; assert сумм == run.json.

## 5. Weights и схема

- `au` (average uniqueness по contract_id+day окну t1), `cls_w` (class weights —
  только train); `segment` train/val/test.
- Схема датасета F2/v1 (фикс. порядок колонок, детерминизм):
  `contract_id, day, decision_ts, side, y, r_multiple, barrier, is_timeout,
   is_gap_sl, segment, au, cls_w, <G1>, <G2>, <G3>, <G4>, cluster, <flags _na>`.

## 6. Артефакты

- `data/processed/features_v2/F2/v1/` (parquet per contract или единый + manifest)
  + `run.json` + отчёт `reports/features-F2-v1.json` (числа, drop-stats, сверка
  segment_counts с run.json labels, детерминизм-хеш).
- **Команда воспроизведения:** `.\scripts\run.ps1 scripts\features_v2.py --run-id RUN-<id> --out-root <dst>`
  (пути по умолчанию — из `configs/features_v2.yaml`; для байт-сверки с эталоном задай
  другой `--out-root` и сравни sha256 515 parquet с `manifest.json`). Фактическая команда
  эталонного прогона: `.\scripts\run.ps1 scripts\features_v2.py --run-id RUN-20261201-154118`.
  Идентичные входы → идентичные байты (детерминизм, две независимые сборки A1 — 515/515).

## 7. Критерии приёмки E1 (ДО test; test — только power-check)

- purged WFCV ≥6 фолдов на train; early stopping внутри train;
- калибровка isotonic/Platt на OOF train+val: ECE ≤0.05;
- порог на val: **8–10 сделок/мес при ~251 реш/мес → селективность ≤4%**;
  precision на val ≥0.70 (hit), `EV = p·b − (1−p) − c > 0` с полными издержками
  (c_R ≤0.10 фильтр) — мед-вводные A5 (cost_ok-чувствительность) задокументировать;
- сравнение: random-entry и always-long бейзлайны на том же F2 (val), WFCV PR-AUC;
- test: НЕ выбираем; только проверка мощности n≥100 (3 898 решений в test → при
  4% ~156 сделок ≥100).

### Контракт фич и калибровка (по VER-20261201-009, A4 MED1/MED2)

- `train_gbdt` подаёт **РОВНО** `FEATURE_V2_NAMES` (40) + `cluster` + 4 `*_na`-флага.
  В served-паркете есть и label-колонки (`r_multiple/barrier/is_timeout/is_gap_sl`,
  `y/segment`) — подача всех 55 колонок = **протечка таргета/метаданных**.
- y_rate нестационарен по сегментам: 11.4 % (train) → 10.5 % (val) → 9.3 % (test),
  значимо (χ² p=0.0006; режим рынка по годам 8.0–14.6 %, rate test НИЖЕ, не завышен).
  Калибровку считать **по сегментам** (ECE train/val/test отдельно), EV — по
  фактическому test-rate; OOF train+val ECE≤0.05 может не переноситься на test.

## 8. Что НЕ входит в F2/v1

- Sequences (для E2/E3 NN — отдельный store); turnover из T-Invest (нет в лейке —
  откладывается); терм-структура front/next (нет хранимого runner-up — зависит от
  `n_candidates`; отдельный EXP); VWAP-отклонение (value=0 для fьючерсов — v1-блокер).

## Прил. A — аудит данных против спеки (E1-B, 2026-12-01, `.tmp/audit_f2/`)

Независимая проверхка выполнимости на frozen-данных до обучения. **Вердикт: PASS
(блокеров нет)**. Фактура (23 890 меток / front 28 843 / merged daily 1 129 secid):

| # | Проверка | Результат |
|---|---|---|
| 1 | daily-комплектность | 0 меток без бара `< day`; min n_before=14 (warmup ATR); **гейт `min_daily_days=30`** — см. ниже про расхождение счётчиков |
| 2 | ATR-QC | **23 890/23 890 = `atr_pct` точно** (rel 0.0) при очистке daily, **идентичной лейблеру** (drop NaN-OHLC placeholder-строк — они есть: MAU6:10, PTZ1:15 и т.п.) |
| 3 | D-1 корректa | 0 меток с day == max(TRADEDATE); 0 на is_gap-днях front; 0 NaN days_to_expiry |
| 4 | front/кластеры | 23 890/23 890 имеют front-запись; кластеры commodities 8 130/stocks 6 850/currency 4 475/index 4 435 (16 активов); **доля front-дней с daily-close = 1.0 у всех активов** (MMI 1216, CR 1165, NA 1073, SF 1399) → для G3-серий гейт не нужен |
| 5 | 1m coverage<0.95 | **670 меток (2.8%)**: train 410 / val 169 / test 84 (MMI 428/595; halt-2022 пары; PT 24; BR 12) — относится только к G4 (`include_intraday=false` в v1) |
| 6 | сплит | точное совпадение: rows 15 799/3 827/3 898, y 1 800/403/362, дни 1400/299/299, границы 2024-07-26/2025-09-26; excluded 366 |
| 7 | PIT | OI(D)/front_switch(D) — конец дня, в фичи не входят (согласен); в G1–G3 нет CLOSE[D]/HIGH[D]/LOW[D], только OPEN[D] в gap_d0; gap_d0 PIT (OPEN известен к 10:00 MSK << 19:05 MSK); label day = naive midnight, TRADEDATE = naive date (0 с временем) — совпадают 1-в-1 |
| 8 | contract_id==front secid | **0/23 890 расхождений** — G3-маппинг безопасен |

### Счётчики гейта `min_daily_days=30` (аудит vs реализация)

- Аудит E1-B считал бары `< day` в **raw merged daily**: 234 train-строки < 30.
- Реализация `features_v2._normalize_daily` дропает NaN-OHLC placeholder-строки
  (та же очистка, что у лейблера — без неё ATR-QC не сходится), затем `n_daily_closed`:
  **403 insufficient_daily_days** (334 train / 62 val / 0 test), из них 7 пересекаются
  с purge-сегментом → 396 уникальных сетевых дропов.
- Разница 234 vs 334 объяснена семантикой очистки; test не задет (0 дропов).
  Независимый переcчёт с той же очисткой — в VER-20261201-009 (A1).

### Прочие находки (LOW/INFO)

- 517 пустых daily-parquet в лейке (вне 523 контрактов меток) — код обязан пропускать.
- 80 NaN-secid front-строк (все после 2026-11-11, вне label-диапазона) — дроп/assert.
