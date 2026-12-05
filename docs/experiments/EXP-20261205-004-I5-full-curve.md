# EXP-20261205-004 — I5: полная дневная кривая (дальние ранги за S/K), lift-гейт long+short

- **Статус:** failed (block REJECTED long+short) — честный NO_GO по пред-зарегистрированному гейту W1
- **Автор/оркестратор:** opencode (T-20261205-16)
- **Дата:** 2026-12-05
- **Git SHA:** `10c1aa2` (рабочее дерево; commit/push запрещены Т-20261205-16)
- **Конфиг:** `configs/features_i5.yaml` (SHA256 `c2d11f5122f2217c41098895d07820f4c5b81f2e9794cb7d9c54a4860ad65d10`)
- **Код:** `src/nn_robot/data/features_i5.py` (`f44650ad…`), `scripts/build_i5.py` (`a2c13ee5…`), `scripts/features_i5.py`, `scripts/w1_lift_harness.py` (whitelist + I5)
- **Данные (манифест):** `data/processed/features_v4/I5/v1/manifest.json`; `i5.parquet` SHA256 `548d1b97dea59f7fc0f2e244d7a1d1c805c385c9c75bd60ff0c3b0bb594eef36` (byte-детерминизм: 2 прогона, 0 mismatch)
- **Сплит:** унаследован от W0.2 (frozen, не менялся): train/val/test по дням front-календаря 1400/299/299 (границы 2024-07-26/2025-09-26); блок 1:1 к сетке long-лейблов 12 940 строк, 0 дропов
- **GPU:** не требуется (I/O + чистый расчёт, CPU < 5 мин)
- **Связанные ADR / записи:** ADR-0017 amend (lift-гейт в lift-единицах), ADR-0022/0023/0024 (all-available-data no-idle), TRIALS T-20261205-16 (pre-reg), EXP-20261205-001/002/003 (touch-grid, oracle-headroom, W2/W3)

## 1. Гипотеза (до просмотра test; pre-registered TRIALS T-20261205-16)

S_*/K_* (features_v4) ранжируют только front..4th контракты (`n_contracts=4`). Гипотеза: информация лежит **за пределами 3rd/4th** — в хвосте кривой (5-й/6-й/10-й и последний конечный ранг, дальний OI-профиль, дисперсия/ко-вариация сроков, z-скор уровней) есть term-structure/co-variation/OI-контент, которого нет в существующих блоках. Блок **I5_*** строится по **всей** v3 daily-кривой.

**Критерий гейта (verbatim, pre-registered):** блок ПРИНЯТ ⇔ ∃ ячейка `lift ≥ 1.20` @ `n_cost_ok ≥ 300`, per-cell perm `p ≤ 0.05`, `WFCV ≥ 4/5`, block max-cell null `p < 0.05` (long ИЛИ short). Порог/кап/геометрия/цель/риск/сплит/test не меняются.

## 2. Метод

- **Источник:** v3 daily-лейк `data/raw/moex_iss_v3/RUN-20261202-114407-209a008/daily` (11 колонок DAILY_HISTORY_COLUMNS) merged с v1/v2 later-wins (`front_v2.load_daily_lake`, 1490 контрактов) — **вся кривая каждой семьи**, не только front..3rd.
- **Ранги (закон S/K/C):** на завершённом дне `t` контракты семьи ранжируются по `(OPENPOSITION desc, SECID asc)` дня `t`; ранг `r` = (r+1)-й контракт. Отсутствующие дальние контракты -> NaN по (contract_id, day); строки не дропаются.
- **Параметры (config):** `n_contracts=12`, `far_start=4` (5-й контракт), `far_ref=9` (10-й), `ma_window=21` (полное окно), `days_per_year=365`.
- **Формулы (24 фичи, фиксированный порядок):**
  - дальние наклоны: `i5_basis_5/6/10/far` = `F_r/F_0 − 1`; `i5_roll_yield_far5/far` = год. `ln(F_r/F_0)·365/dte_r`;
  - дисперсия/форма: `i5_cv_price`, `i5_cv_oi`, `i5_skew_price`, `i5_curvature_far = (F0−F1−F4+F5)/F0`, `i5_slope_far_vs_mid`;
  - OI-профиль хвоста: `i5_oi_far_share` (OI вне топ-4/oi_tot), `i5_oi_far_front_ratio`, `i5_oi_hhi_far`, `i5_oi_depth_share` (заполнение кривой), `i5_oi_total_rank5`;
  - зрелость: `i5_dte_span = dte_last − dte_front`;
  - ко-вариантность: `i5_ret_cs_std` (кросс-секционное расхождение лог-доходностей), `i5_corr_1_4`, `i5_corr_1_far`, `i5_corr_4_far` (rolling 21, полное окно; far = последний конечный ранг дня);
  - z-скор: `i5_far_basis_z`, `i5_mid_oiw_z`, `i5_slope_z` (trailing 21).
- **PIT:** решение дня `D` берёт последнюю строку семьи с `day < D` (`attach_curve_to_labels`, тот же закон S/K); ранги только по данным завершённого дня `t ≤ D−1`. 0 дропов (rows = 12 940 = len(labels)).
- **Гейт:** `scripts/w1_lift_harness.py --block-name I5` (терцильные пороги только на search-половине train, shared-relabeling null 999, purged WFCV 5 фолдов purge=30/embargo=5) — тот же харнесс, что W/Q/M/O.
- **Детерминизм:** 2 прогона с одним `--run-id` — `i5.parquet` byte-идентичен (SHA `548d1b97…`); без RNG/сети.

## 3. Результаты (гейт, val/confirm)

| Метрика | long | short |
|---|---:|---:|
| confirm global base_cost_ok | 0.3604 | 0.3735 |
| ячеек всего / n_cost_ok≥300 | 90 / — | 90 / — |
| passing cells (lift≥1.20 ∧ n≥300 ∧ p≤0.05 ∧ WFCV≥4/5) | **0** | **0** |
| max lift @ n_cost_ok≥300 | **1.156** (`i5_cv_price mid`, n 828, p 0.001) | **1.164** (`i5_oi_total_rank5 hi`, n 497, p 0.004; WFCV pos 4/5) |
| max-cell null confirm (observed / mean±sd / emp_p) | 0.583 / 0.478±0.066 / **0.115 NS** | 0.495 / 0.497±0.070 / **0.435 NS** |
| лучшие номинал. lift (тонкие ячейки, n<300) | `i5_corr_1_far lo` 1.62 @n 12 (шум) | `i5_corr_1_far hi` 1.33 @n 107 |

- **Вердикт судьи (обоих сторон):** `block_accepted: false`, `n_passing_cells: 0`.
- **Лифт-гейт не достигается нигде на устойчивых ячейках:** лучшие при n≥300 — 1.156/1.164 < 1.20 (ближайшие прецеденты: W_* 1.221 @ WFCV 2/4, M_* 1.199 — I5 ниже обоих). Блок-уровень max-cell null NS (long p=0.115, short p=0.435).
- **Покрытие по году (доля конечных строк, long-сетка; test-сегмент 2025-09-26…):** basis_5: 2019 0.120, 2020 0.185, 2021 0.227, 2022 0.195, 2023 0.257, 2024 0.247, 2025 0.244, **2026 0.000**; `i5_cv_price`: 0.93–0.99 (2026 0.84); `i5_oi_depth_share`/`i5_ret_cs_std`: 1.0 всюду; `i5_corr_1_far`: 0.00–0.06. **Причина 2026-нулей — данные, не код:** merged-лейк содержит в 2026 лишь 4 Si-контракта (SiH6/M6/U6/Z6, март) и 2 (сент.) — дальние контракты 2026 г. не ингестились (никогда не были front/близкими). Дальние фичи корректно NaN на 2026/test-строках.
- **Фиче-уровень (finite share по 12 940):** `i5_cv_price`/`i5_cv_oi` 0.956, `i5_skew_price` 0.749, `i5_basis_5`/`i5_basis_far`/`i5_oi_far_share`/`i5_oi_far_front_ratio`/`i5_oi_total_rank5`/`i5_dte_span` 0.191, `i5_roll_yield_far5` 0.183, `i5_basis_6`/`i5_curvature_far` 0.081, `i5_corr_1_4` 0.070, z-фичи 0.071, `i5_corr_1_far` 0.030, `i5_corr_4_far` 0.011, **`i5_basis_10` 0.000** (единственная семья с ≥10 рангами — BR, отсутствует в frozen long-сетке: BR-фронт не в population).

## 4. Test (один раз)

**Тест не читался и не сжигался.** Харнесс гейта использует только search (первая половина train, 700 дн) и confirm (2-я половина + val); test-сегмент в решениях не участвует. 2026 (частично test) фиче-NaN — следствие покрытия данных, задокументировано в §3.

## 5. Проверка

- [ ] Волна 1: A1 воспроизведение (детерминизм: 2 прогона byte-идентичны, i5.parquet `548d1b97…`; pytest `tests/test_features_i5.py` 6 passed) + A2 code-review
- [ ] Волна 2: A3 утечки (PIT `day<D`, ранги по OPENPOSITION завершённого дня, rolling 21 полное окно; встроенные тесты PIT/no-lookahead) + A4 статистика (max-cell null 999 пермов, wfcv 5/5 требования)
- [ ] Волна 3: A5 red team + A6 приёмка
- **Статус:** полный 3×2 verification — задача оркестратора перед merge в `main` (артефакт материален; `wip/no-idle` прецедент). Коммит/push в рамках T-20261205-16 запрещены.

## 6. Решение

**Блок I5 отклонён long+short (REJECTED):** ни одна ячейка не достигает lift ≥1.20 @ n_cost_ok≥300; лучшие устойчивые 1.156/1.164 < 1.20; max-cell null NS (0.115/0.435); блок-уровень не значим. Проект остановился ниже ближайших прецедентов (M_* 1.199, W_* 1.221@WFCV 2/4, O_* 1.126) — **полная дневная кривая (дальние ранги 5/6/10/last, OI-хвост, dispersion, co-variation, z-скор) не добавила ранжирующей информации сверх фронт-кривой S/K**. Это согласуется с блокером #0 (информация в фичах, не в моделях/коде) и выводом I1 (Q_*/M_* REJECTED): 1m-канал исчерпан, daily-кривая — тоже. До требуемого lift 1.85× (ADR-0020) разрыв остаётся. Цель/риск/геометрия/сплит не менялись; живая торговля запрещена; W3-сбор (ADR-0022) — фоном.

**Следующее (по ADR-0024 no-idle, «на всех доступных данных»):** I2 (1m-последовательности окна D как векторные признаки для TCN/D2) и W2-execution-readiness — остаются кандидатами; непроверенного ежедневного-сырья после I5 практически не осталось (v3-лейк использован полностью: S/K/C/M на front..4th, I5 на всей кривой).

## 7. Воспроизведение

```powershell
# тесты
.\scripts\run.ps1 -m pytest tests\test_features_i5.py -q

# raw status (дальний ранг coverage)
.\scripts\run.ps1 scripts\features_i5.py --run-id RUN-20261205-235000-i5raw

# сборка блока (2 прогона, byte-идентичны)
.\scripts\run.ps1 scripts\build_i5.py --run-id RUN-20261205-235500-i5b

# lift-гейт long
.\scripts\run.ps1 scripts\w1_lift_harness.py --block data/processed/features_v4/I5/v1/i5.parquet `
  --block-name I5 --labels-dir data/processed/labels_v2/RUN-20261203-W02lab-1/long `
  --front data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet `
  --families-config configs/contract_families.yaml --side long --run-id W1-I5-ALL-long --out-prefix reports/w1

# lift-гейт short
.\scripts\run.ps1 scripts\w1_lift_harness.py --block data/processed/features_v4/I5/v1/i5.parquet `
  --block-name I5 --labels-dir data/processed/labels_v2/RUN-20261203-W03lab-short/short `
  --front data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet `
  --families-config configs/contract_families.yaml --side short --run-id W1-I5-ALL-short --out-prefix reports/w1
```

**Артефакты:** `data/processed/features_v4/I5/v1/{i5.parquet,run.json,manifest.json,coverage_by_family.csv}`;
отчёты `reports/w1-I5-long-W1-I5-ALL-long.{json,md}`, `reports/w1-I5-short-W1-I5-ALL-short.{json,md}`,
`reports/features-I5-v1-RUN-20261205-235500-i5b.json`, `reports/w1-I5-raw-RUN-20261205-235000-i5raw.{json,md}`.
