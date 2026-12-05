# EXP-20261204-002 — O_* опционный блок (входные данные F5) + lift-гейт (ADR-0023, TRIALS T-20261204-01/02)

- **Статус:** **ЗАКРЫТ — честный NO_GO** (блок O REJECTED на long+short; TCN на F5 — NO_GO; test не читался; ceiling-отчёт `reports/ceiling-OPTIONS-NO-GO.md`)
- **Автор/оркестратор:** opencode
- **Дата:** 2026-12-04
- **Git:** ветка `wip/no-wait-options` (коммит/пуш — оркестратор, после приёмки)
- **Контракт:** [options-o-block.md](../architecture/options-o-block.md) — 22 фичи (§4), PIT `TRADEDATE < D`, NaN-not-drop, крайние сроки колонок
- **Конфиги:** `configs/options_ingest.yaml`, `configs/features_o.yaml`, `configs/f5_store.yaml`; pre-registration гейта — [TRIALS.md](TRIALS.md) T-20261204-01/02 (зарегистрированы до прогона)

## 1. Гипотеза и критерии (pre-registered, до результатов)

- **T-20261204-01 (данные):** опционный лейк ISS `?date=` 2019–2026 для 13 F4-семейств
  (PT/PD/MMI = 0 опционов), PIT `settleprice ≤ D−1`; personal/идентичность (SECID →
  strike/type/expiry) — план `option_identity.parquet` с `decoder_mismatch == 0`.
- **T-20261204-02 (фичи):** блок ПРИНЯТ ⇔ ∃ фиче-ячейка (терциль O_* фичи)
  `lift ≥ 1.20` @ `n_cost_ok ≥ 300` на confirm, per-cell perm p ≤ 0.05 (shared-relabel 999),
  WFCV ≥ 4/5, block max-cell null p < 0.05. Test не читается.

## 2. Реализация (файлы)

- `src/nn_robot/data/options_ingest.py` + `scripts/ingest_options.py` — ISS `?date=&assetcode=`
  с пагинацией `start`, чанки по (дата,assetcode), лейк `<AC>/<YYYY>.parquet` + `days/`, manifest/SHA256.
- `src/nn_robot/data/option_identity.py` + `scripts/option_identity.py` — SECID-декодер
  (3/4-хвост), живой листинг ROPD, последняя TRADEDATE в лейке = экспирация, desc-fallback с кэшем.
- `src/nn_robot/data/options_iv.py` — Black-76 IV-инверсия (brent/bisection), no-arb guard.
- `src/nn_robot/data/features_o.py` + `scripts/build_o_features.py` — 22 O_* фичи, PIT as-of, 0 дроп.
- `src/nn_robot/data/f5_store.py` + `scripts/build_f5.py` — F5 = F4 (160) + O_* (22) = 182, 0 дроп.
- Тесты: `tests/test_{option_identity,options_iv,features_o,f5_store}.py`.

### 2.1. Ключевые находки по идентичности (измерено 2026-12-04)

1. **История не содержит strike/тип/экспирацию; листинг — только живые.** Решение —
   массовый декодер SECID. Схема (измерена, 20/20 против desc):
   `SECID = <актив><цифры-strike><L1><L2><Y>` (3-символьный хвост, `Si51250BC9`) или
   `<...><L1><L2><Y><X>` (4-символьный, `Si68750BN1A`, хвостовой X — суффикс подсерии, игнор);
   десятичные страйки (`.`) → desc. `type` = 2-я буква (`A–L` call / `M–Z` put),
   месяц = смещение 2-й буквы (A/M = Jan … L/X = Dec).
2. **Экспирация в SHORTNAME — `M<DDMMYY>`/`P<DDMMYY>`, НЕ YYMMDD.** По первым версиям
   парсер читал YYMMDD (самореферентные «совпадения» 8 722/8 722 были ложными). Независимый
   пере-кросс с SECID-декодером: `Si72500BX3 → M211223 = 2023-12-21` (BX=Dec-2023), 
   `Si51250BC9 → M210319 = 2019-03-21`, `Si86500BS6A → M020726 = 2026-07-02`,
   еженедельная `Si100.5CA5B → P090125 = 2025-01-09` (CA=Jan-2025, FRSTTRADE 2024-12-18).
   Регулярки: `(?:M|P)(\d{6})` и `(?:M|P)\d{6}([CP])`.
3. **Desc-эндпоинт отдаёт `description` = список строк `[name, title, value, …]`** (не
   колоночную таблицу) — первый парсер давал all-None; исправлено `{r[0]: r[2] for r in rows}`
   + guard на пустой payload (предотвращает отравление кэша).
4. **Экспирация для lake+decode = последняя TRADEDATE серии в лейке**, валидировано
   `month == decoded_month ∧ year%10 == year_digit`; расхождения (вкл. месячные сдвиги
   квартальных и обрезанных окон) → desc-fallback (bounded).

## 3. Данные и прогоны

### 3.1. Ингест опционного лейка (T-20261204-01, RUN-20261204-142502-dbebb05)

- Источник: ISS `securities/options/.../history.json?date=<D>&assetcode=<AC>` (13 ASSETCODE).
- Диапазон: `[2019-01-01, 2026-10-08]`; front-календарь = 1 962 торговых дня.
- **Полный 13-активный ингест завершён (resume, RUN-20261204-142502-dbebb05):** 13/13 семейств ×
  1962/1962 дн, **физический лейк 24 361 348 строк** (полный список по семействам: Si 3 604 211 /
  RI 1 859 937 / BR 2 859 139 / GD 2 535 956 /
  SV 467 318 / SR 3 044 158 / GZ 3 550 156 / EU 1 514 716 / AF 472 631 / LK 1 881 884 /
  CR 1 780 224 / NA 164 380 / SF 626 638); run.json sha `bce5f2fc…`, errors 0.
  **Примечание (VER-20261204-003, MED-doc):** `run.json rows_total=3 474 934` — resume-кредит
  последней инвокации (только LK/CR/NA/SF), не полный объём; производные артефакты читают
  физические файлы → на O_*/F5/TCN влияния нет.
- Идентичность (полная, RUN-20261204-IDENT-ALL): **401 314 SECID**, by_source
  lake+decode 311 894 / desc 82 154 / listing 7 250 / **none 16** (десятичные страйки SILV
  `SV119.5BD6` и подобные с пустым desc-payload; 0.004 %, NaN по контракту),
  `decoder_mismatch == 0`, sha `53bf672092…`.
- Смок-прогоны: `RUN-20261204-si-sanity` (Si identity), `RUN-O7-si-smoke/-repro` (O_*),
  `RUN-F5-si-smoke/-repro` (F5).

### 3.2. Идентичность: Si (75 168 SECID, RUN-20261204-si-sanity)

| Метрика | Значение |
|---|---|
| SECID всего / уникальных | 75 168 / 75 168 |
| by_source | lake+decode 64 450 / desc 10 246 / listing 472 |
| n_errors / decoder_mismatch | 0 / 0 |
| LASTDELDATE / STRIKE / OPTIONTYPE null | 0 / 0 / 0 |
| desc-кросс с декодером (год) | 0 расхождений (10 246/10 246) |
| desc месяц-mismatch | 260 (by-design desc-fallback: квартальные/обрезанные) |
| lake+decode месяц-mismatch | 0 |
| STRIKE (min/max) | 61 / 180 000; C/P = 37 584 / 37 584 |
| SHA256 option_identity.parquet | `634f588f36e0f95714fcf3cd7578c666bfd400530a807c89b34ce1d42c020824` |

### 3.3. O_* блок + F5 (полный лейк)

- O_* (RUN-20261205-OALL): grid 25 880 → **12 940 ключей, 0 дроп**; 22 колонки
  (спец-порядок §4); **coverage 0.8226** (10 645/12 940): 12 семейств 100 %, CR 98.8 %,
  SF 96.1 %, **MMI/PD/PT = 0 %** (no options, контракт §4); sha `dbe824451a47…`;
  покрытие по семействам — `coverage_by_family.csv`.
- F5 (RUN-20261205-F5ALL): 25 880 строк, **0 дроп**, **182 = 160 F4 + 22 O_***;
  split train/val/test 17 512/4 224/4 144 (2024-07-26/2025-09-26); sha `a64bf55bbaee…`.
- Lift-гейт полный: long `reports/w1-O-long-W1-O-ALL-long.{json,md}`,
  short `reports/w1-O-short-O-short-W1-O-ALL-short.{json,md}` (оба REJECTED, см. §4).
- TCN на F5 (RUN-20261205-D5tcn-F5): см. §4.1.
- **Пометка:** смок-прогоны шли на частичном лейке (Si-данные) — coverage O_* 0.0773
  только по загруженным активам; **вердикт T-02 — только по полному 13-активному лейку (выше).**

## 4. **Вердикт гейта (T-20261204-02) — REJECTED (long+short)**

- **long** (`reports/w1-O-long-W1-O-ALL-long.json`, seed 20261203, 999 perm):
  - confirm global base_cost_ok **0.36037** (n_pool 4 895); 88 ячеек (66 accept), **0 passing**.
  - Max по lift: `o_term_spread_13 mid` **1.267** @ n_cost_ok **138 < 300**, p 0.017, wfcv 2/5.
  - Лучшая при n≥300: `o_atm_iv_rank_252 lo` **1.126** (n 951, p 0.001, wfcv 4/5) — **lift < 1.20**.
  - **max-cell null emp_p 0.052** > 0.05: obs_max 0.4565 == q95 null 0.45652 → артефакт
    множественных сравнений (лучшая ячейка на границе null-распределения).
- **short** (`reports/w1-O-short-O-short-W1-O-ALL-short.json`):
  - confirm global base_cost_ok **0.37352** (n_pool 4 894); 88 ячеек, **0 passing**.
  - Max по lift: `o_oi_atm_share lo` **1.09** (n 631, p 0.035, wfcv **1/5**).
  - **max-cell null emp_p 0.859**: obs_max 0.4073 < null mean 0.4297 → сигнала нет вовсе.
- **Вердикт:** блок O НЕ принят ни на одной стороне — O_* 22 фичи не содержат
  самостоятельной ячейки `lift ≥ 1.20` (© n≥300, p≤0.05, wfcv≥4/5, max-cell p<0.05).
- **test: не читался.**

### 4.1. T-03 — TCN на F5 (RUN-20261205-D5tcn-F5) → NO_GO

Несмотря на REJECT блока, по ADR-0023 §1 запущен pre-registered TCN (5 сидов [7,11,15,19,23],
конфиг `train_d5.yaml`, адаптер `dataset_v5.py`, мультивариатная проверка — O_* может
работать только в комбинации):

- `train_d5`: F5 25 880×198, 182 фичи, split 17 512/4 224/4 144, O_* NaN 186 764 (→канал 0);
  **status=NO_GO** (`precision_below_min_precision`, thr=0, precision 0.36638), EV −0.081R,
  WFCV PR-AUC 0.3637±0.0328, used_folds 6, params 371 213, conformal q 0.6319 (25 rejected),
  525.2 с, predictor sha `ca27520258…`.
- **Судья v2** (`eval-judge-D5tcn-F5-val-thr`, val, threshold, p_raw, cluster-calendar 15 кластеров):
  prec@74 **0.2973** (< base 0.3664, < random 0.3703±0.048), **EV −0.235R (c_R_cash) < 0**,
  AUC-PR 0.3699 (cal 0.3752) ≈ base, p_min 0.99998 (дегенерат.), per-seed prec 0.270–0.351,
  curve 10/20/40/мес вся 0.2973.
- **Δ vs F4-бейзлайн** (judge-D5tcn-F4: prec 0.2703, EV −0.319R, AUC-PR 0.3718):
  F5 ≈ F4 в пределах шума → **O_* не добавила ранжирующей информации** (lift ≈ 1.0).
- **Вердикт T-03/04:** кандидата нет (hit 0.297 ≪ 0.70, EV<0, AUC-PR ≈ base) →
  **NO_GO без test** (stop-rule) + ceiling-отчёт `reports/ceiling-OPTIONS-NO-GO.md`.
  test не читался (power-check не требуется — критериев приёмки нет).

## 5. Ограничения

- CR/NA/SF — опционы с 2021–2023 (раньше 0) → ранние годы NaN (структурно).
- MMI/PT/PD → O_* NaN по контракту.
- `r = 0.10` константа Black-76 (приближение; чувствительность IV при H≤30 мала).
- ISS `value=0` для объёмов → `VOLUME` может быть 0 в ранние годы (OI — из OPENPOSITION).

## 6. Воспроизведение

```powershell
# 1) ингест лейка (полный 13-активный)
.\scripts\run.ps1 scripts\ingest_options.py --config configs/options_ingest.yaml --run-id RUN-<id>
# 2) идентичность
.\scripts\run.ps1 scripts\option_identity.py --config configs/options_ingest.yaml --lake data/raw/options_history/RUN-<id> --run-id RUN-<id2>
# 3) O_* блок
.\scripts\run.ps1 scripts\build_o_features.py --config configs/features_o.yaml --identity data/processed/options_identity/RUN-<id2>/option_identity.parquet --lake data/raw/options_history/RUN-<id> --run-id RUN-<id3>
# 4) F5 store
.\scripts\run.ps1 scripts\build_f5.py --run-id RUN-<id4>
# 5) lift-гейт (long; short — с RUN-20261203-W03lab-short)
.\scripts\run.ps1 scripts\w1_lift_harness.py --block data/processed/features_v4/O/v1/o.parquet --block-name O --labels-dir data/processed/labels_v2/RUN-20261203-W02lab-1/long --front data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet --families-config configs/contract_families.yaml --side long --run-id <RID> --out-prefix reports/w1
.\scripts\run.ps1 -m pytest -q   # 1027+ passed (смок: 997 + 30 опцион/фикс-тестов)
```
