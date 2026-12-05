# spread-RUN-20261205-235000-daily-short — SP/v1 front/next spread labels (T-20261205-12)

- **Run:** `RUN-20261205-235000-daily` · side `short` · verdict **NO_GO**
- **n_trainval:** 21981 · **n_cost_ok:** 629
- **base_cost_ok:** 0.166932 (gate ≥ 0.55, stop < 0.5)
- **throughput:** 6.106/мес (gate ≥ 7.5/мес)
- **c_R_median:** 0.657877 (gate ≤ 0.1), cost_ok share: 0.028616
- **hold:** 10.318 дн · **b_net:** 0.992123
- **EV@measured:** -0.667452 R (CI (-0.7268250116968615, -0.6088076157117743)) · EV@0.70: 0.394486 R
- **required_lift (0.70/base):** 4.193333 · **returns_quarter_pct:** -4.890436
- **gate_ok:** False · underpowered(<300): False
- **base_cost_ok_ci_95:** (0.13712760123961304, 0.19636963696369636)

| asset | contracts | labels | y_rate |
|---|---|---:|---:|
| AF | 32 | 1604 | 0.2537 |
| BR | 96 | 1965 | 0.3532 |
| CR | 19 | 1076 | 0.2928 |
| EU | 32 | 1923 | 0.2735 |
| GD | 32 | 1934 | 0.2963 |
| GZ | 32 | 1889 | 0.297 |
| LK | 32 | 1723 | 0.2641 |
| MMI | 19 | 104 | 0.1442 |
| NA | 17 | 1010 | 0.3535 |
| PD | 32 | 1685 | 0.3092 |
| PT | 32 | 1877 | 0.3346 |
| RI | 32 | 1917 | 0.3349 |
| SF | 23 | 1332 | 0.3851 |
| SR | 32 | 1849 | 0.2942 |
| SV | 32 | 1934 | 0.3051 |
| Si | 32 | 1933 | 0.2556 |

**Сплит:** {"n_days_total": 1998, "n_days_train": 1400, "n_days_val": 299, "n_days_test": 299, "boundary_train_val": "2024-07-26", "boundary_val_test": "2025-09-26", "purge_days": 30, "embargo_days": 5, "rows_train": 17123, "rows_val": 3893, "rows_test": 3707, "y_train": 4822, "y_val": 1396, "y_test": 1220}

**Предположения SP/v1 (документированы):** close-resolution барьеры (интрадей high/low спреда нет), ATR вдоль фиксированной пары (front,next) на D, пара зафиксирована по OI-ранкингу дня D (закон features_v4), двух-нога издержки c_R от ГО (ADR-0018) без ГО-неттинга, entry-слиппедж в ценах ног, слиппедж round-trip в c_R.

Воспроизведение:
```text
  .\scripts\run.ps1 scripts\build_spread_labels.py --run-id RUN-20261205-235000-daily
```