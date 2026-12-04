# eval — W2tcn1-val-asis (segment val)

- pred: `data\processed\models_v4\W2tcn\v1\RUN-20261204-W2tcn1\predictions.parquet` sha256 `f0d4cca7fb567518…`
- git_sha: `a51ee46`; judge: rank-within-day -> c_R<=0.1 -> limits (<=1 cluster / <=3 pos / H=7) -> protocol=threshold
- threshold (default): abstention allowed; k_cap=floor(10.0·n_days/21); p_min = score of the k_cap-th selected row; frequency measured per trading day (ADR-0017 amend #1)

- cluster granularity: `as_provided` (1 clusters used)
- **cluster warning**: cluster column is constant (nunique=1) -> the <=1 per-cluster rule collapses into a global <=1-position cap, so rate/precision do NOT reflect max_positions=3. Re-cluster via --cluster-map / --cluster-calendar before interpreting the rate or comparing to throughput.

| metric | value |
|---|---|
| n | 4224 |
| n_days | 197 |
| k (requested / entered) | 93 / 27 |
| n_cost_ok | 3106 |
| rate (trades / month) | 2.878173 |
| precision@k (=hit rate) | 0.296296 |
| wilson_lb_95 | 0.15852853317647564 |
| ev_net (c_R) | -0.291346 |
| auc_pr (p_raw) | 0.371789 |
| auc_pr (p_calibrated, diag) | 0.376112 |

| curve | precision |
|---|---|
| 10/mo (k) | 0.296296 |
| 20/mo | 0.296296 |
| 40/mo | 0.296296 |

## Controls

| control | value |
|---|---|
| always_long precision | 0.366388 (1138/3106) |
| random@k mean ± std | 0.385185 ± 0.081481 (n_pick=27, seeds=20) |
| random seed 2 | 0.481481 (13) |
| random seed 3 | 0.259259 (7) |
| random seed 5 | 0.370370 (10) |
| random seed 7 | 0.370370 (10) |
| random seed 11 | 0.370370 (10) |
| random seed 13 | 0.222222 (6) |
| random seed 17 | 0.370370 (10) |
| random seed 19 | 0.444444 (12) |
| random seed 23 | 0.518519 (14) |
| random seed 29 | 0.296296 (8) |
| random seed 31 | 0.555556 (15) |
| random seed 37 | 0.481481 (13) |
| random seed 41 | 0.444444 (12) |
| random seed 43 | 0.407407 (11) |
| random seed 47 | 0.370370 (10) |
| random seed 53 | 0.370370 (10) |
| random seed 59 | 0.370370 (10) |
| random seed 61 | 0.333333 (9) |
| random seed 67 | 0.333333 (9) |
| random seed 71 | 0.333333 (9) |

## Per-seed (MED-3)

| seed | n_selected | precision | n_hits | auc_pr |
|---|---|---|---|---|
| 7 | 27 | 0.25925925925925924 | 7 | 0.36909036966551767 |
| 11 | 27 | 0.4444444444444444 | 12 | 0.3722379513271126 |
| 15 | 27 | 0.37037037037037035 | 10 | 0.3725754931969567 |
| 19 | 27 | 0.3333333333333333 | 9 | 0.3807979168933188 |
| 23 | 27 | 0.2222222222222222 | 6 | 0.36181951896467146 |
