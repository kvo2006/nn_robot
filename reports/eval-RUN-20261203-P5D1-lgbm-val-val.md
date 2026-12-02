# eval — RUN-20261203-P5D1-lgbm-val (segment val)

- pred: `data\processed\models_v3\E1r\v1\lgbm\RUN-20261203-P5D1\predictions.parquet` sha256 `a6ab0820d935bb0c…`
- git_sha: `da32412`; judge: rank-within-day -> c_R<=0.1 -> limits (<=1 cluster / <=3 pos / H=7) -> k=round(0.025·N)

| metric | value |
|---|---|
| n | 3827 |
| k (requested / entered) | 96 / 96 |
| n_cost_ok | 3644 |
| precision@k (=hit rate) | 0.104167 |
| wilson_lb_95 | 0.0575709119553797 |
| ev_net | 0.051608 |
| auc_pr (p_raw) | 0.118801 |
| auc_pr (p_calibrated, diag) | 0.105304 |

| curve | precision |
|---|---|
| 10/mo (k) | 0.104167 |
| 20/mo | 0.113821 |
| 40/mo | 0.113821 |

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
