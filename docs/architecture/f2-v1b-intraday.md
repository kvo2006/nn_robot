# F2/v1b — G4 intraday (1m) feature store + повтор E1-протокола

- **Статус:** черновик → постановка (после VER-20261201-010/merge E1-NO_GO)
- **Дата:** 2026-12-01
- **Входы (frozen, read-only):**
  - labels `RUN-20261201-112000-b4cbe99/long` (ADR-0015, 1.5/3.0/H7; split rows
    15 799/3 827/3 898, y 1 800/403/362; границы 2024-07-26/2025-09-26);
  - F2/v1 `RUN-20261201-154118` (23 128 строк, 515 parquet) — эталонная версия
    для A1-байт-репро v1 (НЕ перегенерируется);
  - daily-лейк merged v1+v2 (`load_daily_lake`), front-календарь
    `RUN-20261201-062645-b199927`, `contract_families.yaml`;
  - **1m-лейк** `data/raw/moex_iss_v2/RUN-20261130-214437-b199927/candles/<SECID>/1m.parquet`
    (523 канонических файла, ~28.9 млн строк; гейты/квесты те же, что в VER-20261201-008).
- **Цель:** аддитивная версия F2/v1b — G1+G2+G3 (без изменений) **+ G4 (1m)** за
  coverage-гейтом; затем **повтор E1-протокола** (train_gbdt) на train/val с фиксами
  MED (VER-20261201-009/010). test не используется (power-check только).
- **ADR-0016:** G4 — отдельная версия F2/v1b «той же схемой и без смены
  границ/меток». Границы split, population, gate `min_daily_days=30` — идентичны v1.

## 1. Правила PIT для G4 (пер-contract, день решения D)

1. **Завершённость баров:** используются 1m-бары с `begin < decision_ts[D]`
   (решение 16:05 UTC дня D; проверено: `begin` tz-aware UTC; последний бар
   `begin=16:04` закрывается в 16:05:00 — «только закрылся», не будущее).
   Никогда не читаются бары `>= decision_ts` (иначе утечка вечерней сессии).
2. **Принадлежность дню:** бар относится к дню D, если его UTC-дата
   (`begin.tz_convert(None).normalize()`? — UTC-дата) == D. Сессия 06:00—20:49 UTC
   лежит в одной UTC-дате, кросс-дня нет.
3. **open дня D** (`OPEN[D]`) — известен к решению (10:00 MSK << 16:05 UTC),
   используется как база нормализации (как в `gap_d0`); скрытые бары дня D НЕ
   читаются в daily-группе.
4. **Coverage-гейт (пер (secid, year)):** пара из `qa/coverage.parquet`
   (колонки `secid, year, front_days, days_with_1m, coverage`). Гейт пройден, если
   `coverage >= coverage_min` (0.95). Провал гейта → все G4-производные = NaN +
   флаг `intraday_na=True` (строка НЕ дропается — missingness, population не меняется).
5. **Порог минут на день:** если баров дня D (до решения) меньше
   `min_intraday_minutes` (30) — производные G4 = NaN + `intraday_na=True`
   (данные слишком тонкие: реализованная волатильность по <30 мин — мусор).
   `intraday_count` (сырой) сохраняется в любом случае при наличии баров.
6. **Нет баров дня D вовсе:** все G4 (включая count) = NaN, `intraday_na=True`.
7. Строки **не дропаются** G4 (population F2/v1 сохраняется 1-в-1, байт-идентично
   по identity-колонкам; в v1b добавляются только G4-столбцы).

## 2. G4-признаки (числовые, float64; 7 столбцов)

Бары `B = {begin < decision_ts}`, `n = |B|`; `L` — последний бар; `typ_i=(h+l+c)/3`.

| # | Имя | Определение | NaN-условие |
|---|---|---|---|
| 1 | `intraday_ret` | `ln(L.close / OPEN[D])` | OPEN[D]<=0 / threshold / gate / no bars |
| 2 | `intraday_realized_vol` | `sqrt(sum_{i>=1} ln(c_i/c_{i-1})^2)` | n<2 / threshold / gate |
| 3 | `intraday_range` | `(max(high)-min(low)) / OPEN[D]` | OPEN[D]<=0 / threshold / gate |
| 4 | `intraday_vol_sum` | `sum(volume)` | threshold / gate (0 допустимо) |
| 5 | `intraday_close_loc` | `(L.close-min(low))/(max(high)-min(low))`, clip [0,1] | range==0 / threshold / gate |
| 6 | `intraday_vwap_dev` | `L.close / (sum(typ_i*vol_i)/sum(vol_i)) - 1` | sum(vol)==0 / threshold / gate |
| 7 | `intraday_count` | `n` (число баров до решения) | no bars |

- `intraday_count` — неявный сигнал ликвидности (входит в фичи).
- `intraday_vwap_dev` **добавлен сверх спеки §2** — закрывает v1-блокер
  «value=0 для фьючерсов→vwap_dev NaN» через `px*vol` (volume реальный, 100%>0).
- Флаг: `intraday_na` (bool): 1 ⇔ gate-fail ∪ (n < min_intraday_minutes) ∪ (n==0).
- Порядок: G4 дописываются в конец `FEATURE_V2_NAMES` (после G3).

## 3. Изменения кода

### 3.1 `src/nn_robot/data/features_v2.py`
- `FeatureV2Config`: добавить `min_intraday_minutes: int = 30`; снять
  `check_intraday_flag()` с raise при `include_intraday=true` (G4 теперь реализуем).
- Новые константы (не трогать v1-контракты!):
  - `G4_COLUMNS: list[str]` (7 имён из §2);
  - `FEATURE_V2B_NAMES = FEATURE_V2_NAMES + G4_COLUMNS`;
  - `FLAG_COLUMNS_V2B = FLAG_COLUMNS_V2 + ["intraday_na"]`;
  - `FEATURES_V2B_SCHEMA = FEATURES_V2_SCHEMA + G4_COLUMNS + ["intraday_na"]`
    (порядок: identity/labels, G1..G3, G4, cluster, flags(4+intraday_na), gate);
  - селектор `features_schema(cfg)`, `feature_names(cfg)`, `flag_columns(cfg)` —
    возвращают v1-набор при `include_intraday=false` (байт-идентичность v1 на
    повторе), v1b — при true.
- `_normalize_daily`: **MED-2 guard** — строка с `OPEN==0` (после обычной очистки)
  даёт `gap_d0=NaN` (не −1.0); логика: `ok_gap &= open_day > 0.0`.
  (Поведение на real-данных не меняется: 0 строк OPEN==0; защита от грязного фида.)
- Новая чистая функция `build_intraday_features(bars, label_days, decision_ts_row,
  coverage_ok, cfg) -> dict[str, np.ndarray]` (7 G4-массивов + intraday_na), где
  `bars` — DataFrame `begin(UTC)/open/high/low/close/volume` контракта (читает CLI),
  `coverage_ok` — per-row bool (покрытие пары (secid,year), считает CLI). Без I/O/RNG.
- `build_features_for_contract(..., intraday=None, coverage_ok=None)`: при
  `include_intraday=true` вычисляет G4 и объединяет; выход — `features_schema(cfg)`.
  При false — ровно v1-выход.

### 3.2 `src/nn_robot/data/dataset_v2.py`
- `DATASET_V2_SCHEMA_V2B = DATASET_V2_SCHEMA + G4_COLUMNS + ["intraday_na"]`
  (G4 перед `cluster`, `intraday_na` в `*_na`-блоке).
- `assemble_dataset`/`apply_liquidity_gate` выбирают схему по `cfg.include_intraday`
  (или по наличию G4-колонок во входе) — v1-повтор байт-идентичен.

### 3.3 `scripts/features_v2.py`
- Загрузить `qa/coverage.parquet` → `{(secid, year): coverage}`;
  для каждого контракта построить `coverage_ok` per-label-row
  (`coverage[(secid, year(row))] >= coverage_min`).
- Для каждого контракта читать `candles_roots/<secid>/1m.parquet` (канонический;
  при отсутствии в старшем руте — искать в старшем из `candles_roots`; отсутствие
  файла у контракта меток = SystemExit, см. §5). Передавать в
  `build_features_for_contract` (только при `include_intraday=true`).
- `code_hashes`/meta: добавить sha модулей (features_v2/dataset_v2 уже есть) и
  зафиксировать `min_intraday_minutes`/`candles_roots` в run.json.

### 3.4 `src/nn_robot/models/gbdt_v2.py` + `configs/train_gbdt.yaml` (повтор E1)
- Контракт фич берётся **динамически из констант**: `feature_cols()` →
  `feature_names(cfg/v1b)` + `cluster` + `flag_columns(v1b)` (47+1+5 = 53 для v1b;
  для v1 — ровно 45, как сейчас; assert против числа).
- **M4 (A5-12):** assert отсутствия таргет/мета-колонок во входе обучения
  (`y/r_multiple/barrier/is_timeout/is_gap_sl/decision_ts/t1_ts/segment/au/cls_w`).
- **M3 (A5-10):** перед фитом дропать колонки, все-NaN/all-Inf на train, с warning
  (XGB падает на all-Inf); обрабатывать рационально (NaN оставить).
- **MED-4:** винзоризация `gap_d0` на `[-0.10, +0.10]` (константа, PIT-безопасна;
  в preprocessor, единообразно train/val/test).
- **M1 (A2/A5):** `max_selectivity: 0.0372 → 0.0250` (≈10/399.3, плотность val).
- **WFCV folds (A2/A4):** конфиг `n_folds` (цель ≥6 использованных). Для
  expanding-WFCV fold0 всегда вырожден → стартовать с `n_folds=7,
  min_train_fraction=0.10` и **assert used_folds >= 6**; если не проходит —
  уменьшить `min_train_fraction` (не ниже 0.05) и задокументировать фактическое.
- au/cls_w — по-прежнему пересчёт на отгейтченном train (MED-3).
- EV (MED-1), cost-фильтр c_R≤0.10 после порога, cost_ok на итоговом наборе,
  ECE по сегментам, калибровка isotonic/Platt на OOF train+val — без изменений.
- Порог precision≥0.70 на val; базы always_long/random(5); test — только power-check.

## 4. Критерии приёмки повтора E1 (Х1–Х4, ДО test; test — power-check)

- **Х1:** WFCV PR-AUC v1b заметно выше base rate (валидно > random 5 сидов на val)
  и выше v1 (0.116/0.121) — «1m-фичи дают lift».
- **Х2:** на val достижима precision ≥0.70 при селективности ≤2.5 %
  (≤10 сделок/мес, плотность val 399.3). Если нет — честный NO_GO (как v1).
- **Х3:** cost_ok на финальном кандидатном наборе ≥0.70 (base) и ≥0.665 при
  slippage×1.2/fee×1.1; EV>0 с полными издержками; ECE по сегментам ≤0.05.
- **Х4:** XGB v1b не хуже logit; детерминизм (dual-fit, verified=True);
  стресс ×1.5/×2 не уничтожает сигнал (если сигнал есть).
- Решение: PASS (Х1+Х2+Х3+Х4) → преход к E2 (TCN); иначе — EXP фиксирует
  NO_GO с диагнозом (как v1), E2 по-прежнему сдерживается до сигнальных фич.
- **test не сжигается ни в одном исходе** (нет изменения тест-границ/порога).

## 5. Данные/гарантии

- Входы не перезаписываются; G4 читает 1m-лейк read-only.
- Population v1b == v1 (23 128 строк) **байт-идентично по колонкам v1**; разница —
  только добавленные G4-столбцы. Split-assert (rows/y по сегментам vs labels
  run.json) — обязателен (как в v1).
- Все 519 контрактов меток имеют `1m.parquet` в v2-лейке (проверено разведкой).
- 517 пустых daily-parquet вне меток — код обязан пропускать (как в v1).
- Детерминизм: без RNG/сети; groupby по (secid,day) с фиксированным порядком
  сортировки; повторный прогон → байт-идентичные parquet (проверка A1).

## 6. Команда воспроизведения

```powershell
.\scripts\run.ps1 scripts\features_v2.py --run-id RUN-<ts>-v1b --features-yaml configs\features_v2_v1b.yaml
.\scripts\run.ps1 scripts\train_gbdt.py --dataset data/processed/features_v2/F2/v1b --select <xgb|logit> --run-id RUN-<ts>-e1v1b-<model>
```

Байт-сверка v1: `.\scripts\run.ps1 scripts\features_v2.py --run-id RUN-<ts>-v1-repro --out-root .tmp\v1-repro`
(515/515 sha == manifest `F2/v1/`).

## 7. Медиум-чеклист (унаследованные трекеры, не блокируют v1b)

- MED6 cost-чувствительность (порог stress-sensitive) — отчёт, фиксация в доке;
- MED8 корреляции/селективность (≤10 сделок/мес; oracle под лимитами берёт
  ~86 % TP) — в отчёт повтора E1;
- LOW: `_normalize_daily` унификация labels/features (0 dup в данных — guard);
  4 битые минуты ISS 2022-04-27 — вне пайплайна (QA-исключение);
  `deterministic_histogram` инертен — фиксировать эмпирический same-env детерминизм.
