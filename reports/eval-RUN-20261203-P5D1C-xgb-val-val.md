# eval — RUN-20261203-P5D1C-xgb-val (segment val)

- pred: `data\processed\models_v3\E1r\v1\xgb_ranker\RUN-20261203-P5D1C\predictions.parquet` sha256 `a7f472b7bb0722c2…`
- git_sha: `aa48950`; judge: rank-within-day -> c_R<=0.1 -> limits (<=1 cluster / <=3 pos / H=7) -> k=round(0.025·N)

| metric | value |
|---|---|
| n | 3827 |
| k (requested / entered) | 96 / 96 |
| n_cost_ok | 3644 |
| precision@k (=hit rate) | 0.145833 |
| wilson_lb_95 | 0.08890124617831179 |
| ev_net | 0.115601 |
| auc_pr (p_raw) | 0.124303 |
| auc_pr (p_calibrated, diag) | 0.117004 |

| curve | precision |
|---|---|
| 10/mo (k) | 0.145833 |
| 20/mo | 0.131148 |
| 40/mo | 0.131148 |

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
