# eval — RUN-20261202-t3val-xgb (segment val)

- pred: `data\processed\models_v2\E1\v1b\xgb\RUN-20261202-135500-t0pred\predictions.parquet` sha256 `510588b2e1da69b5…`
- git_sha: `9c6a5b2`; judge: rank-within-day -> c_R<=0.1 -> limits (<=1 cluster / <=3 pos / H=7) -> k=round(0.025·N)
- **report-only power-check**: test is read once, never used for selection or tuning (RULES §3, PLAN §6 E5).

| metric | value |
|---|---|
| n | 3765 |
| k (requested / entered) | 94 / 94 |
| n_cost_ok | 3582 |
| precision@k (=hit rate) | 0.106383 |
| wilson_lb_95 | 0.05881825646839621 |
| ev_net | 0.184637 |
| auc_pr (p_raw) | 0.128826 |
| auc_pr (p_calibrated, diag) | 0.112963 |

| curve | precision |
|---|---|
| 10/mo (k) | 0.106383 |
| 20/mo | 0.098361 |
| 40/mo | 0.098361 |

## Controls

| control | value |
|---|---|
| always_long precision | 0.104690 (375/3582) |
| random@k mean ± std | 0.119149 ± 0.031844 (n_pick=94) |
| random seed 11 | 0.138298 (13) |
| random seed 17 | 0.117021 (11) |
| random seed 23 | 0.117021 (11) |
| random seed 29 | 0.159574 (15) |
| random seed 31 | 0.063830 (6) |
