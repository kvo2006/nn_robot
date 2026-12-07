# eval — race-RUN-20261207-W2REPRO2 (segment val)

- pred: `D:\Projects\nn_robot\data\processed\race_predictions\v1\RUN-20261207-W2REPRO2\predictions.parquet` sha256 `30be70e58e335f66…`
- git_sha: `47d4969`; judge: rank-within-day -> c_R<=0.1 -> limits (<=1 cluster / <=3 pos / H=7) -> protocol=threshold
- holding_source: `t1_ts` (P0(a): per-row release from t1_ts when present, else flat H)
- threshold (default): abstention allowed; k_cap=floor(10.0·n_days/21); p_min = score of the k_cap-th selected row; frequency measured per trading day (ADR-0017 amend #1)

- cluster granularity: `calendar:front_calendar.parquet` (15 clusters used)

| metric | value |
|---|---|
| n | 2114 |
| n_days | 197 |
| k (requested / entered) | 93 / 93 |
| n_cost_ok | 1552 |
| rate (trades / month) | 9.913706 |
| precision@k (=hit rate) | 0.344086 |
| wilson_lb_95 | 0.25544922494036565 |
| precision_ci_95 (day-block) | (0.252747, 0.442105) |
| ev_ci_95 (day-block) | (-0.352121, 0.145507) |
| ev_net (c_R_cash) | -0.110350 |
| auc_pr (p_raw) | 0.382892 |
| auc_pr (p_calibrated, diag) | 0.417326 |

| curve | precision |
|---|---|
| 10/mo (k) | 0.344086 |
| 20/mo | 0.328125 |
| 40/mo | 0.328125 |

## Controls

| control | value |
|---|---|
| always_long precision | 0.334407 (519/1552) |
| random@k mean ± std | 0.334409 ± 0.038001 (n_pick=93, seeds=20) |
| random seed 2 | 0.301075 (28) |
| random seed 3 | 0.344086 (32) |
| random seed 5 | 0.408602 (38) |
| random seed 7 | 0.311828 (29) |
| random seed 11 | 0.365591 (34) |
| random seed 13 | 0.322581 (30) |
| random seed 17 | 0.322581 (30) |
| random seed 19 | 0.344086 (32) |
| random seed 23 | 0.365591 (34) |
| random seed 29 | 0.322581 (30) |
| random seed 31 | 0.236559 (22) |
| random seed 37 | 0.354839 (33) |
| random seed 41 | 0.344086 (32) |
| random seed 43 | 0.268817 (25) |
| random seed 47 | 0.354839 (33) |
| random seed 53 | 0.301075 (28) |
| random seed 59 | 0.322581 (30) |
| random seed 61 | 0.376344 (35) |
| random seed 67 | 0.365591 (34) |
| random seed 71 | 0.354839 (33) |
