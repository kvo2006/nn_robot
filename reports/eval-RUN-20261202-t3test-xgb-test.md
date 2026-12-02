# eval — RUN-20261202-t3test-xgb (segment test)

- pred: `data\processed\models_v2\E1\v1b\xgb\RUN-20261202-135500-t0pred\predictions.parquet` sha256 `510588b2e1da69b5…`
- git_sha: `3339536`; judge: rank-within-day -> c_R<=0.1 -> limits (<=1 cluster / <=3 pos / H=7) -> k=round(0.025·N)
- **report-only power-check**: test is read once, never used for selection or tuning (RULES §3, PLAN §6 E5).

| metric | value |
|---|---|
| n | 3898 |
| k (requested / entered) | 97 / 97 |
| n_cost_ok | 3802 |
| precision@k (=hit rate) | 0.175258 |
| wilson_lb_95 | 0.11239961612750933 |
| ev_net | 0.121499 |
| auc_pr (p_raw) | 0.114535 |
| auc_pr (p_calibrated, diag) | 0.097528 |

| curve | precision |
|---|---|
| 10/mo (k) | 0.175258 |
| 20/mo | 0.141667 |
| 40/mo | 0.141667 |

## Controls

| control | value |
|---|---|
| always_long precision | 0.095213 (362/3802) |
| random@k mean ± std | 0.092784 ± 0.018442 (n_pick=97) |
| random seed 11 | 0.072165 (7) |
| random seed 17 | 0.082474 (8) |
| random seed 23 | 0.103093 (10) |
| random seed 29 | 0.123711 (12) |
| random seed 31 | 0.082474 (8) |
