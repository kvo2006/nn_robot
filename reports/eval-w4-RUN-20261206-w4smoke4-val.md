# eval — w4-RUN-20261206-w4smoke4 (segment val)

- pred: `D:\Projects\nn_robot\data\processed\models_v4\train_multigeom\v1\RUN-20261206-w4smoke4\predictions.parquet` sha256 `b4f18feb69ceeb7e…`
- git_sha: `a36f747`; judge: rank-within-day -> c_R<=0.1 -> limits (<=1 cluster / <=3 pos / H=7) -> protocol=threshold
- holding_source: `t1_ts` (P0(a): per-row release from t1_ts when present, else flat H)
- threshold (default): abstention allowed; k_cap=floor(10.0·n_days/21); p_min = score of the k_cap-th selected row; frequency measured per trading day (ADR-0017 amend #1)

- cluster granularity: `as_provided` (15 clusters used)

| metric | value |
|---|---|
| n | 4224 |
| n_days | 197 |
| k (requested / entered) | 93 / 56 |
| n_cost_ok | 4224 |
| rate (trades / month) | 5.969543 |
| precision@k (=hit rate) | 0.410714 |
| wilson_lb_95 | 0.29166578979562857 |
| precision_ci_95 (day-block) | (0.283019, 0.563696) |
| ev_ci_95 (day-block) | (-0.580667, 0.727521) |
| ev_net (c_R_cash) | 0.026715 |
| auc_pr (p_raw) | 0.397910 |
| auc_pr (p_calibrated, diag) | 0.397910 |

| curve | precision |
|---|---|
| 10/mo (k) | 0.410714 |
| 20/mo | 0.410714 |
| 40/mo | 0.410714 |

## Controls

| control | value |
|---|---|
| always_long precision | 0.435133 (1838/4224) |
| random@k mean ± std | 0.442857 ± 0.068139 (n_pick=56, seeds=20) |
| random seed 2 | 0.464286 (26) |
| random seed 3 | 0.410714 (23) |
| random seed 5 | 0.482143 (27) |
| random seed 7 | 0.517857 (29) |
| random seed 11 | 0.517857 (29) |
| random seed 13 | 0.446429 (25) |
| random seed 17 | 0.446429 (25) |
| random seed 19 | 0.464286 (26) |
| random seed 23 | 0.482143 (27) |
| random seed 29 | 0.589286 (33) |
| random seed 31 | 0.428571 (24) |
| random seed 37 | 0.428571 (24) |
| random seed 41 | 0.500000 (28) |
| random seed 43 | 0.375000 (21) |
| random seed 47 | 0.428571 (24) |
| random seed 53 | 0.428571 (24) |
| random seed 59 | 0.446429 (25) |
| random seed 61 | 0.267857 (15) |
| random seed 67 | 0.321429 (18) |
| random seed 71 | 0.410714 (23) |

## Per-seed (MED-3)

| seed | n_selected | precision | n_hits | auc_pr |
|---|---|---|---|---|
| 7 | 77 | 0.4155844155844156 | 32 | 0.39316978506329303 |
| 11 | 56 | 0.4107142857142857 | 23 | 0.4060088172153513 |
