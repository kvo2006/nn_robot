# eval — w2side-W2SIDE3A1 (segment val)

- pred: `D:\Projects\nn_robot\data\processed\side_predictions\v1\W2SIDE3A1\predictions.parquet` sha256 `39c20f83eff3aa60…`
- git_sha: `26741c4`; judge: rank-within-day -> c_R<=0.1 -> limits (<=1 cluster / <=3 pos / H=7) -> protocol=threshold
- holding_source: `t1_ts` (P0(a): per-row release from t1_ts when present, else flat H)
- threshold (default): abstention allowed; k_cap=floor(10.0·n_days/21); p_min = score of the k_cap-th selected row; frequency measured per trading day (ADR-0017 amend #1)

- cluster granularity: `as_provided` (15 clusters used)

| metric | value |
|---|---|
| n | 2114 |
| n_days | 197 |
| k (requested / entered) | 93 / 93 |
| n_cost_ok | 1552 |
| rate (trades / month) | 9.913706 |
| precision@k (=hit rate) | 0.290323 |
| wilson_lb_95 | 0.20785269347957885 |
| precision_ci_95 (day-block) | (0.206178, 0.388904) |
| ev_ci_95 (day-block) | (-0.465620, 0.018811) |
| ev_net (c_R_cash) | -0.242908 |
| auc_pr (p_raw) | 0.425417 |
| auc_pr (p_calibrated, diag) | 0.382125 |

| curve | precision |
|---|---|
| 10/mo (k) | 0.290323 |
| 20/mo | 0.320312 |
| 40/mo | 0.320312 |

## Controls

| control | value |
|---|---|
| always_long precision | 0.340206 (528/1552) |
| random@k mean ± std | 0.335484 ± 0.030716 (n_pick=93, seeds=20) |
| random seed 2 | 0.333333 (31) |
| random seed 3 | 0.311828 (29) |
| random seed 5 | 0.376344 (35) |
| random seed 7 | 0.333333 (31) |
| random seed 11 | 0.344086 (32) |
| random seed 13 | 0.268817 (25) |
| random seed 17 | 0.376344 (35) |
| random seed 19 | 0.344086 (32) |
| random seed 23 | 0.365591 (34) |
| random seed 29 | 0.301075 (28) |
| random seed 31 | 0.333333 (31) |
| random seed 37 | 0.322581 (30) |
| random seed 41 | 0.344086 (32) |
| random seed 43 | 0.290323 (27) |
| random seed 47 | 0.387097 (36) |
| random seed 53 | 0.322581 (30) |
| random seed 59 | 0.311828 (29) |
| random seed 61 | 0.376344 (35) |
| random seed 67 | 0.354839 (33) |
| random seed 71 | 0.311828 (29) |
