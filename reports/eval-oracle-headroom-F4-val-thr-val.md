# eval — oracle-headroom-F4-val-thr (segment val)

- pred: `data\processed\oracle\v1\oracle-headroom.parquet` sha256 `cc962277c364adc9…`
- git_sha: `ea00c3e`; judge: rank-within-day -> c_R<=0.1 -> limits (<=1 cluster / <=3 pos / H=7) -> protocol=threshold
- holding_source: `flat` (P0(a): per-row release from t1_ts when present, else flat H)
- threshold (default): abstention allowed; k_cap=floor(10.0·n_days/21); p_min = score of the k_cap-th selected row; frequency measured per trading day (ADR-0017 amend #1)

- cluster granularity: `calendar:front_calendar.parquet` (15 clusters used)

| metric | value |
|---|---|
| n | 4224 |
| n_days | 197 |
| k (requested / entered) | 93 / 74 |
| n_cost_ok | 3106 |
| rate (trades / month) | 7.888325 |
| precision@k (=hit rate) | 0.932432 |
| wilson_lb_95 | 0.8513861389507532 |
| precision_ci_95 (day-block) | (0.853650, 0.987179) |
| ev_ci_95 (day-block) | (1.202321, 1.556457) |
| ev_net (c_R) | 1.410811 |
| auc_pr (p_raw) | 1.000000 |
| auc_pr (p_calibrated, diag) | 1.000000 |

| curve | precision |
|---|---|
| 10/mo (k) | 0.932432 |
| 20/mo | 0.932432 |
| 40/mo | 0.932432 |

## Controls

| control | value |
|---|---|
| always_long precision | 0.366388 (1138/3106) |
| random@k mean ± std | 0.370270 ± 0.047854 (n_pick=74, seeds=20) |
| random seed 2 | 0.405405 (30) |
| random seed 3 | 0.364865 (27) |
| random seed 5 | 0.297297 (22) |
| random seed 7 | 0.378378 (28) |
| random seed 11 | 0.378378 (28) |
| random seed 13 | 0.324324 (24) |
| random seed 17 | 0.310811 (23) |
| random seed 19 | 0.391892 (29) |
| random seed 23 | 0.310811 (23) |
| random seed 29 | 0.405405 (30) |
| random seed 31 | 0.472973 (35) |
| random seed 37 | 0.310811 (23) |
| random seed 41 | 0.405405 (30) |
| random seed 43 | 0.445946 (33) |
| random seed 47 | 0.391892 (29) |
| random seed 53 | 0.351351 (26) |
| random seed 59 | 0.391892 (29) |
| random seed 61 | 0.378378 (28) |
| random seed 67 | 0.391892 (29) |
| random seed 71 | 0.297297 (22) |
