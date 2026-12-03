# EXP-20261203-005 — W0: судья v2 (protocol threshold|forced_k, EV на c_R_cash) + канонические метки 1.0/1.65/H30

- **Статус:** running (реализация + приёмка PASS; полный 3×2 verification — в составе VER-20261203-004 PENDING)
- **Автор/оркестратор:** opencode (субагенты W0.1 `ses_dc49c82d9ffe3qVf9vLxPceSyu`, W0.2 `ses_dc48b1c10ffesbC9dg3irzWXr2`)
- **Дата:** 2026-12-03
- **Git SHA (wip/goal-recovery):** HEAD `c3bb668` → этот коммит включает W0
- **Конфиг:** `configs/labels_v2.yaml` (labels_v2: k_sl 1.00, k_tp 1.65, h_trading_days 30, purge=H, embargo 5, split 0.70/0.15/0.15)
- **Данные (манифест):** `data/processed/labels_v2/RUN-20261203-W02lab-1/long/manifest.json` — 523 контракта, 12 940 меток; SHA256 артефактов см. §3 (байт-детерминизм при повторе)
- **Сплит:** по торговым дням 1400/299/299 (границы 2024-07-26 / 2025-09-26), purge=H=30, embargo 5
- **GPU:** не использовался (CPU: labels 26–35 с, pytest 71 с)
- **Связанные ADR:** [ADR-0020](decisions/ADR-0020-label-geometry-refreeze.md), [ADR-0017 amend](decisions/ADR-0017-edge-screen-gate-and-kpi-tiers.md) (судья threshold, EV `c_R_cash`, lift), [ADR-0018](decisions/ADR-0018-commission-base-margin.md) (margin-базис), [ADR-0015](decisions/ADR-0015-cost-aware-barriers-freeze.md) (legacy 1.5/3.0/H7, заменён ADR-0020)

## 1. Гипотеза (до просмотра test)

- **W0.1 (судья v2):** текущий судья не способен показать hit 0.70 и считает частоту по доле строк, EV на `c_R` (MED-1 A5). Обновлённый судья с протоколом `threshold|forced_k`, rate по дням и EV на `c_R_cash` должен: (a) на P9-каноне D1 (`RUN-20261203-P5D1C`) воспроизвести `forced_k` prec 0.1458 / AUC-PR 0.1243 (регрессионная приёмка), (b) быть байт-детерминированным.
- **W0.2 (метки 1.0/1.65/H30):** канонический прогон `labels_daily.py` с геометрией ADR-0020 должен воспроизвести recheck-протокол `RECHECK-FINAL` (база ~0.379 на cost-ok train+val) с полосой ±0.005 и дать n_total ≥ 12 000 (пере-базировано оркестратором, решение в commit `7cd64ed`; исходная оценка «≥20 000» унаследована от H=7 и отозвана).

## 2. Метод

- **W0.1:** `scripts/eval_harness.py` — `--protocol {threshold,forced_k}` (default threshold), `--max-trades-per-month` (10.0); rate = n_selected/(n_days/21) по обоим протоколам; threshold: k_cap = floor(max_rate · n_days/21), отбор top-k_cap by within-day rank, p_min; EV = mean(r_multiple − c_R_cash) при наличии колонки, fallback на c_R + пометка `ev_basis`; random@20 сидов (первые 20 простых); per-seed `p_seed_<i>` → секция `per_seed`; `selected.parquet` (детерминированный); `validate_predictions` не требует `c_R_cash`.
- **W0.2:** `configs/labels_v2.yaml` labels_v2 → 1.0/1.65/30 (legacy 1.5/3.0/H7 закомментирован как история; `sweep` не тронут); `src/nn_robot/backtest/costs.py::attach_costs_to_labels` — единый источник cost-attachment (margin-базис ADR-0018, байт-эквивалент `label_sweep._attach_costs`, который теперь делегирует); `scripts/labels_daily.py` — `report_stats` по recheck-протоколу (сегментация по границам day_axis_split без purge/embargo, t1_k по front-календарю, база по годам при n≥50, capacity/throughput) + детерминированный `created_utc`/`ingest_ts_utc`.

## 3. Результаты (validation / приёмка)

**W0.1 — судья v2 на P9-каноне (val, `RUN-20261203-P5D1C/xgb_ranker/predictions.parquet`):**

| Метрика | Значение | Комментарий |
|---|---:|---|
| forced_k prec | **0.1458333** (14/96) | эталон P9 ✓ |
| forced_k AUC-PR (p_raw) | **0.124303** | ✓ |
| k / n_days / rate | 96 / 287 / 7.02/мес | n_days=287 (уточнение: не 299) |
| wilson_lb_95 | 0.0889 | ≪ 0.60 (потолок протокола, ADR-0017) |
| ev_net / ev_basis | 0.1156 / c_R | fallback: в P5D1C нет c_R_cash |
| threshold (10/мес) | k_cap 136 → 122 entered, prec 0.1311, rate 8.93/мес | abstention работает |
| байт-детерминизм | json SHA `D6553327…` (forcedk vs forcedk-2) | идентичны вне зависимости от run-id |
| pytest | **799 passed exit 0** | было 782 (+17) |

**W0.2 — канонические метки `RUN-20261203-W02lab-1/long` (recheck-протокол из отчёта):**

| Метрика | Полоса | Результат |
|---|---:|---:|
| samples_total | ≥ 12 000 | **12 940** ✓ |
| base_cost_ok (cost-ok train+val) | 0.3753±0.005 | **0.375649** ✓ |
| base_all | — | 0.396577 |
| n_tv / n_cost_ok | — | 10 868 / 7 318 |
| timeout_share (cost-ok) | ≤ 0.05 | **0.012982** ✓ |
| avg_holding_days (t1_k) | — | 5.853 |
| c_R_median | 0.065±0.01 | **0.065204** ✓ |
| cost_ok_share (tv) | — | 0.673 |
| b_net / ev_at_p070 | — | 1.584796 / 0.809357 |
| base по годам | 2022 ~0.31 … 2023 ~0.46 | 0.3068(2022) … 0.4569(2023), все ≥ 0.28 ✓ |
| throughput_cap_per_month | ~10.8 | **10.76** ✓ |
| split (run.json) | 1400/299/299, 2024-07-26/2025-09-26, purge 30, embargo 5 | ✓ |
| байт-детерминизм rerun | sha идентичны | manifest `79A3FAF7…`, run.json `59CE702C…`, report `F3EF85BE…`, AFH0 `2C448DB1…`, SRZ6 `3C81A98C…` — повтор с тем же run-id → **0 mismatch** |

**Сверка с recheck (`scripts/recheck_geometry.py` пересчёт, независимый субагент):** base_all 0.3966 vs 0.3985, n_tv 10 868 vs 10 883, n_cost_ok 7 318 vs 7 327, hold 5.85 vs 5.78, cost_ok_share 0.673 vs 0.672, throughput 10.76 vs 10.9 — off-by-one сегментации/популяции, в заявленной дельте протокола (решение оркестратора commit `7cd64ed`).

## 4. Test (один раз)

Не выполнялся. **test не читать/не сжигать** (стоп-правило §9, цель не менялась). Метки отчётно содержат сумму по сегментам (split_summary: rows 8 345/1 894/1 997, y 3 407/733/728), test — числовая сводка без решений.

## 5. Проверка

- [ ] Волна 1: A1 (независимый байт-репро меток + судьи) + A2 (code review)
- [ ] Волна 2: A3 (утечки/PIT) + A4 (статистика/мощность)
- [ ] Волна 3: A5 (red team) + A6 (приёмка)
- Ссылка: **VER-20261203-004** (PENDING, включает ADR-0020/W0.2; W0.1-судья запрошен к тому же тикету или отдельный VER при необходимости)

## 6. Решение

- **W0.1:** судья v2 **принят** (приёмка числами выше; регрессионный эталон P9 не сломан; байт-детерминизм подтверждён). Дальше: W2/W3 будут гоняться под судьёй v2 с протоколом threshold.
- **W0.2:** канонические метки **приняты** как новая база обучения (ADR-0020); frozen ADR-0015 не изменён на диске (519 файлов, F3 store не тронут). Дальше: W0.3 карта достижимости, W1 блоки S/K/B/V, W2 модель.
- Запись в `STATE.md`, `TRIALS.md` (T-20261203-04), journal — в этом коммите.

## 7. Воспроизведение

```powershell
# W0.1 — судья v2 (forced_k, P9-канон, подтверждение эталона):
.\scripts\run.ps1 scripts\eval_harness.py --pred data\processed\models_v3\E1r\v1\xgb_ranker\RUN-20261203-P5D1C\predictions.parquet --segment val --protocol forced_k --score p_raw --selectivity 0.025 --run-id ORCH-W01-forcedk
.\scripts\run.ps1 scripts\eval_harness.py --pred data\processed\models_v3\E1r\v1\xgb_ranker\RUN-20261203-P5D1C\predictions.parquet --segment val --protocol threshold --score p_raw --selectivity 0.025 --max-trades-per-month 10 --run-id ORCH-W01-thr

# W0.2 — канонические метки (детерминированный релейбел, тот же run-id → байт-идентичны):
.\scripts\run.ps1 scripts\labels_daily.py --run-id RUN-20261203-W02lab-1 --config configs\labels_v2.yaml --front data\reference\front_v2\RUN-20261201-062645-b199927\front_calendar.parquet --side long

# Полные тесты:
.\scripts\run.ps1 -m pytest -q   # 799 passed
```
