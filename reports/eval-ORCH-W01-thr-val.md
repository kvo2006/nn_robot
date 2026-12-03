# eval — ORCH-W01-thr (segment val)

- pred: `data\processed\models_v3\E1r\v1\xgb_ranker\RUN-20261203-P5D1C\predictions.parquet` sha256 `a7f472b7bb0722c2…`
- git_sha: `7cd64ed`; judge: rank-within-day -> c_R<=0.1 -> limits (<=1 cluster / <=3 pos / H=7) -> protocol=threshold
- threshold (default): abstention allowed; k_cap=floor(10.0·n_days/21); p_min = score of the k_cap-th selected row; frequency measured per trading day (ADR-0017 amend #1)

| metric | value |
|---|---|
| n | 3827 |
| n_days | 287 |
| k (requested / entered) | 136 / 122 |
| n_cost_ok | 3644 |
| rate (trades / month) | 8.926829 |
| precision@k (=hit rate) | 0.131148 |
| wilson_lb_95 | 0.08236340083536885 |
| ev_net (c_R) | 0.091163 |
| auc_pr (p_raw) | 0.124303 |
| auc_pr (p_calibrated, diag) | 0.117004 |

| curve | precision |
|---|---|
| 10/mo (k) | 0.131148 |
| 20/mo | 0.131148 |
| 40/mo | 0.131148 |

## Controls

| control | value |
|---|---|
| always_long precision | 0.103458 (377/3644) |
| random@k mean ± std | 0.099180 ± 0.029084 (n_pick=122, seeds=20) |
| random seed 2 | 0.139344 (17) |
| random seed 3 | 0.114754 (14) |
| random seed 5 | 0.139344 (17) |
| random seed 7 | 0.131148 (16) |
| random seed 11 | 0.057377 (7) |
| random seed 13 | 0.090164 (11) |
| random seed 17 | 0.081967 (10) |
| random seed 19 | 0.098361 (12) |
| random seed 23 | 0.049180 (6) |
| random seed 29 | 0.139344 (17) |
| random seed 31 | 0.098361 (12) |
| random seed 37 | 0.122951 (15) |
| random seed 41 | 0.081967 (10) |
| random seed 43 | 0.065574 (8) |
| random seed 47 | 0.081967 (10) |
| random seed 53 | 0.122951 (15) |
| random seed 59 | 0.131148 (16) |
| random seed 61 | 0.065574 (8) |
| random seed 67 | 0.106557 (13) |
| random seed 71 | 0.065574 (8) |
