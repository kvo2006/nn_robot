# eval — ORCH-W01-forcedk-2 (segment val)

- pred: `data\processed\models_v3\E1r\v1\xgb_ranker\RUN-20261203-P5D1C\predictions.parquet` sha256 `a7f472b7bb0722c2…`
- git_sha: `7cd64ed`; judge: rank-within-day -> c_R<=0.1 -> limits (<=1 cluster / <=3 pos / H=7) -> protocol=forced_k
- forced_k: k=round(0.025·N) (back-compat reproduction of P9 reports; abstention is NOT allowed)

| metric | value |
|---|---|
| n | 3827 |
| n_days | 287 |
| k (requested / entered) | 96 / 96 |
| n_cost_ok | 3644 |
| rate (trades / month) | 7.024390 |
| precision@k (=hit rate) | 0.145833 |
| wilson_lb_95 | 0.08890124617831179 |
| ev_net (c_R) | 0.115601 |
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
| random@k mean ± std | 0.106250 ± 0.026882 (n_pick=96, seeds=20) |
| random seed 2 | 0.135417 (13) |
| random seed 3 | 0.125000 (12) |
| random seed 5 | 0.135417 (13) |
| random seed 7 | 0.083333 (8) |
| random seed 11 | 0.135417 (13) |
| random seed 13 | 0.135417 (13) |
| random seed 17 | 0.114583 (11) |
| random seed 19 | 0.104167 (10) |
| random seed 23 | 0.135417 (13) |
| random seed 29 | 0.104167 (10) |
| random seed 31 | 0.104167 (10) |
| random seed 37 | 0.083333 (8) |
| random seed 41 | 0.052083 (5) |
| random seed 43 | 0.125000 (12) |
| random seed 47 | 0.083333 (8) |
| random seed 53 | 0.135417 (13) |
| random seed 59 | 0.083333 (8) |
| random seed 61 | 0.114583 (11) |
| random seed 67 | 0.083333 (8) |
| random seed 71 | 0.052083 (5) |
