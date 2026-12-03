# eval — RUN-20261203-P8D4-cal (segment val)

- pred: `data\processed\models_v3\E4ens\v1\RUN-20261203-035518-ens\predictions.parquet` sha256 `8baa1667cebddfc8…`
- git_sha: `cbed7fd`; judge: rank-within-day -> c_R<=0.1 -> limits (<=1 cluster / <=3 pos / H=7) -> k=round(0.025·N)

| metric | value |
|---|---|
| n | 3827 |
| k (requested / entered) | 96 / 96 |
| n_cost_ok | 3644 |
| precision@k (=hit rate) | 0.072917 |
| wilson_lb_95 | 0.035767126237989506 |
| ev_net | 0.007320 |
| auc_pr (p_calibrated) | 0.110765 |
| auc_pr (p_calibrated, diag) | 0.110765 |

| curve | precision |
|---|---|
| 10/mo (k) | 0.072917 |
| 20/mo | 0.065574 |
| 40/mo | 0.065574 |

## Controls

| control | value |
|---|---|
| always_long precision | 0.103458 (377/3644) |
| random@k mean ± std | 0.118750 ± 0.014130 (n_pick=96) |
| random seed 11 | 0.135417 (13) |
| random seed 17 | 0.114583 (11) |
| random seed 23 | 0.135417 (13) |
| random seed 29 | 0.104167 (10) |
| random seed 31 | 0.104167 (10) |
