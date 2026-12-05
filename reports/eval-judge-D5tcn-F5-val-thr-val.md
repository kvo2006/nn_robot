# eval — judge-D5tcn-F5-val-thr (segment val)

- pred: `data\processed\models_v5\D5tcn\v1\RUN-20261205-D5tcn-F5\predictions.parquet` sha256 `ca27520258020db7…`
- git_sha: `dbebb05`; judge: rank-within-day -> c_R<=0.1 -> limits (<=1 cluster / <=3 pos / H=7) -> protocol=threshold
- threshold (default): abstention allowed; k_cap=floor(10.0·n_days/21); p_min = score of the k_cap-th selected row; frequency measured per trading day (ADR-0017 amend #1)

- cluster granularity: `calendar:front_calendar.parquet` (15 clusters used)

| metric | value |
|---|---|
| n | 4224 |
| n_days | 197 |
| k (requested / entered) | 93 / 74 |
| n_cost_ok | 3106 |
| rate (trades / month) | 7.888325 |
| precision@k (=hit rate) | 0.297297 |
| wilson_lb_95 | 0.20527071065162364 |
| ev_net (c_R_cash) | -0.235121 |
| auc_pr (p_raw) | 0.369895 |
| auc_pr (p_calibrated, diag) | 0.375246 |

| curve | precision |
|---|---|
| 10/mo (k) | 0.297297 |
| 20/mo | 0.297297 |
| 40/mo | 0.297297 |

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

## Per-seed (MED-3)

| seed | n_selected | precision | n_hits | auc_pr |
|---|---|---|---|---|
| 7 | 74 | 0.2702702702702703 | 20 | 0.3690961324488059 |
| 11 | 74 | 0.35135135135135137 | 26 | 0.3772583252120474 |
| 15 | 74 | 0.2972972972972973 | 22 | 0.360351743134173 |
| 19 | 74 | 0.3108108108108108 | 23 | 0.3751827326829993 |
| 23 | 74 | 0.2972972972972973 | 22 | 0.3670142710527615 |
