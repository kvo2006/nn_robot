# spread-RUN-20261205-235000-daily-long — SP/v1 front/next spread labels (T-20261205-12)

- **Run:** `RUN-20261205-235000-daily` · side `long` · verdict **NO_GO**
- **n_trainval:** 21981 · **n_cost_ok:** 629
- **base_cost_ok:** 0.155803 (gate ≥ 0.55, stop < 0.5)
- **throughput:** 6.056/мес (gate ≥ 7.5/мес)
- **c_R_median:** 0.657878 (gate ≤ 0.1), cost_ok share: 0.028616
- **hold:** 10.402 дн · **b_net:** 0.992122
- **EV@measured:** -0.689622 R (CI (-0.7474873475478865, -0.6299850079106921)) · EV@0.70: 0.394485 R
- **required_lift (0.70/base):** 4.492857 · **returns_quarter_pct:** -5.011947
- **gate_ok:** False · underpowered(<300): False
- **base_cost_ok_ci_95:** (0.12675561179577466, 0.1857391154084183)

| asset | contracts | labels | y_rate |
|---|---|---:|---:|
| AF | 32 | 1604 | 0.2425 |
| BR | 96 | 1965 | 0.4153 |
| CR | 19 | 1076 | 0.3243 |
| EU | 32 | 1923 | 0.2855 |
| GD | 32 | 1934 | 0.259 |
| GZ | 32 | 1889 | 0.2657 |
| LK | 32 | 1723 | 0.2966 |
| MMI | 19 | 104 | 0.2019 |
| NA | 17 | 1010 | 0.3149 |
| PD | 32 | 1685 | 0.3187 |
| PT | 32 | 1877 | 0.3175 |
| RI | 32 | 1917 | 0.3516 |
| SF | 23 | 1332 | 0.2763 |
| SR | 32 | 1849 | 0.325 |
| SV | 32 | 1934 | 0.3154 |
| Si | 32 | 1933 | 0.2856 |

**Сплит:** {"n_days_total": 1998, "n_days_train": 1400, "n_days_val": 299, "n_days_test": 299, "boundary_train_val": "2024-07-26", "boundary_val_test": "2025-09-26", "purge_days": 30, "embargo_days": 5, "rows_train": 17123, "rows_val": 3893, "rows_test": 3707, "y_train": 5059, "y_val": 1227, "y_test": 1305}

**Предположения SP/v1 (документированы):** close-resolution барьеры (интрадей high/low спреда нет), ATR вдоль фиксированной пары (front,next) на D, пара зафиксирована по OI-ранкингу дня D (закон features_v4), двух-нога издержки c_R от ГО (ADR-0018) без ГО-неттинга, entry-слиппедж в ценах ног, слиппедж round-trip в c_R.

Воспроизведение:
```text
  .\scripts\run.ps1 scripts\build_spread_labels.py --run-id RUN-20261205-235000-daily
```