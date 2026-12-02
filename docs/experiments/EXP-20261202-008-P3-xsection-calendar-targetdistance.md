# EXP-20261202-008 — Фаза P3: блоки B3 кросс-секция `X_*` + B4 календарь `R_*` + B5 расстояние-до-барьера `E_*` (PLAN-20261202 §3, §7 P3)

- **Статус:** done (приёмка с применением гейта плана как селектора модельного набора; `acceptance_pass=false` по raw-набору зафиксирован честно, `model_ready=true` по подмножеству)
- **Автор/оркестратор:** opencode исполнил субагент (ses_dc8796106f…) + follow-up T-P3-FIX (гейт-селектор), приёмка/независимый пересчёт — оркестратором
- **Дата:** 2026-12-02
- **Git SHA (сборки):** write-time `e78b0f3` (в run.json/отчётах до интеграционного коммита)
- **Данные (входы, read-only frozen):** labels `RUN-20261201-112000-b4cbe99` (23 890), carry `M/v1 micro.parquet` (`rv_1m_ma21`), `daily_dirs` v1+v2, `contract_families.yaml` (go_ratio/ГО, база=ГО ADR-0018), costs.yaml; барьеры 1.5/3.0/H7 (ADR-0015) из строк метки
- **GPU:** нет (CPU-только)
- **Связанные ADR:** ADR-0014/0015/0016/0018; гейт §7 P3 (variance>0 ∧ |corr(feature,day)|<0.1) не ослаблен
- **Связанные документы:** [PLAN-20261202 §3 B3/B4/B5](../research/PLAN-20261202-max-extraction.md#L89), §7 P3, §12 (B5-формулы через `sigma_ref·√H`)

## 1. Проблема и цель (до запуска)

Три признаковых блока F3: кросс-секция/режимы (B3), календарь (B4), расстояние
до барьера в единицах ожидаемого хода (B5). Приёмка §7 P3: **дисперсия каждой фичи > 0
и |corr(feature, day)| < 0.1** (иначе «константа/тренд времени, а не сигнал»). Цель — 0 дроп
меток, PIT строго, детерминизм, coverage по 16 семьям.

## 2. Метод

- `src/nn_robot/data/features_v3.py` (аддитивно к C/M): X ~l.886-1405, R, E; `acceptance_stats`
  (l.1798: per-column `gate/reason` ∈ no_data/constant/time_trend, `collinear_with_c_R`),
  `model_columns_from_acceptance` (l.1872); `scripts/features_v3.py` `_acceptance_package`
  (l.454: пишет acceptance+`model_columns`+`future` в run.json/manifest/report).
- X (B3): mkt_ret_21, mkt_trend_60, x_ret_21_raw, x_vol_21_raw, x_vol_percentile_252,
  x_beta_21, lead-lag 1/5, x_rank_ret_21, x_jack_ret_21; режимные dispersion16/eig1/eig2/
  fx_carry_spread; макро key_rate/ofz10y (нет источника → `_na`+флаг, P1-ready).
- R (B4): r_days_to_expiry(+trading), r_is_month_end/quarter_end, r_days_to_month_end,
  r_month, r_index_div_season, r_is_roll_week, r_cbr_meeting* (публичный календарь, конфиг пуст by design).
- E (B5, формулы v2 §12): sigma_ref ∈ {Parkinson 21d, sqrt(RV_1m/D)} (обе PIT ≤ D−1),
  expected=sigma_ref·√H, tp_over_exp/sl_over_exp, edge_room_R=(k_tp/k_sl)−1−c_R,
  cost_share=c_R/(k_tp/k_sl); c_R из cost model (база=ГО, ADR-0018).
- Тесты: `tests/test_{xsection,calendar,target_distance}_v3.py` (+4 после FIX: acceptance X/R/E + E-collinear).

## 3. Результаты

| Блок | rows / coverage | model_columns (pass/total) | sha256 (байт-детерминизм) |
|---|---|---|---|
| X | 23 890 / **100 %** (16/16) | **12/20** | `ce6b1926…05147` (повторы -2205x/-2207x/-2255x2 — идентичны) |
| R | 23 890 / **100 %** | **7/10** | `255cc64d…40046` (3 повтора идентичны) |
| E | 23 890 / **96.9 %** (23 153; MMI 22.9 % — near-illiquid структурно) | **6/11** | `22c55ec0…969741a` (3 повтора + `-det` идентичны, **репро-оркестратор MATCH**) |

**Гейт (независимо пересчитан оркестратором — числа 1-в-1):** fail 15/41:
- time_trend (8): X dispersion16 **−0.674**, eig1_21 **−0.321**, eig2_21 **+0.309**, fx_carry_spread **+0.117**; E e_tp/sl_over_exp_rv **+0.230**; E e_edge_room_R/e_cost_share/e_c_R **±0.137** — **точные линейные преобразования c_R** (`edge_room_R=1−c_R`, `cost_share=c_R/2`, var совпадают ровно), помечены `collinear_with_c_R`;
- constant (2): R r_is_roll_week=0, r_cbr_meeting=0 (все 23 890 строк — фронт-ролл структурно <5д до экспиры — и пустой конфиг ЦБ);
- no_data (5): X x_key_rate/x_ofz*, R r_cbr_meeting_days_to (n=0, `_na` by design).
**Все raw-колонки остаются в артефактах** (sha до/после FIX идентичны — менялась только метадата);
`acceptance_pass=false` (raw), `model_ready=true` (подмножество) — честная фиксация.

## 4. Test

Не применимо: признаковые блоки, кандидат не производится; test не читался для отбора.
`model_columns` — вход feature store F3 (P4) и обучения D1/D2; время-трендовые колонки из
модельного набора исключены (защита от calendar-proxy в time-based CV, риск отмечен на D1).

## 5. Проверка

- [x] Волны 1–3 (A1–A6) — в составе финального цикла P9. Уже покрыто:
  - **независимый пересчёт гейта оркестратором** (свой скрипт `.tmp/verify_p3_gate.py` → числа совпадают с acceptance_stats);
  - **независимый байт-репро E** (sha MATCH); X/R — 3 повторных прогона агента байт-идентичны;
  - полный pytest **695 passed exit 0**; frozen (labels 519, C `76ab0e50…`, M `3056bb54…`) не тронуты;
  - гейт §7 P3 не ослаблен (скрининг `model_columns`, raw сохранён для ablation §6 E4).
- **Наследуемое открытие:** время-тренд режимных колонок (X dispersion/eigs, E rv-ratios) —
  кандидаты PIT trailing-21d z-score вариантов (в `future`-секции отчётов, решается на D1/D3).

## 6. Решение

Пакет P3 **принят** (приёмка 3/3: raw-артефакты + модель-набор через гейт + 695 тестов).
`model_columns` X/R/E = входы feature store **F3** (P4) и обучения D1/D2.

## 7. Воспроизведение

```powershell
.\scripts\run.ps1 scripts\features_v3.py --run-id RUN-<id> --block X   # --block R, --block E аналогично
.\scripts\run.ps1 -m pytest -q tests\test_xsection_v3.py tests\test_calendar_v3.py tests\test_target_distance_v3.py
```

Артефакты: `data/processed/features_v3/{X,R,E}/v1/{<blk>.parquet,manifest.json,run.json}` (gitignored);
отчёты `reports/features-{X,R,E}-v1-RUN-20261202-{2205,2207,2255,2258}-p3*2.json`.
