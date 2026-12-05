# eval — edgebank-20261205-eb2-B (segment val)

- pred: `data\processed\models_edgebank\v1\RUN-20261205-eb2\B\predictions.parquet` sha256 `d5beb0ab5c5300b6…`
- git_sha: `f1f48ea`; judge: rank-within-day -> c_R<=0.1 -> limits (<=1 cluster / <=3 pos / H=7) -> protocol=threshold
- holding_source: `t1_ts` (P0(a): per-row release from t1_ts when present, else flat H)
- threshold (default): abstention allowed; k_cap=floor(10.0·n_days/21); p_min = score of the k_cap-th selected row; frequency measured per trading day (ADR-0017 amend #1)

- cluster granularity: `calendar:front_calendar.parquet` (15 clusters used)

| metric | value |
|---|---|
| n | 2112 |
| n_days | 197 |
| k (requested / entered) | 93 / 93 |
| n_cost_ok | 1553 |
| rate (trades / month) | 9.913706 |
| precision@k (=hit rate) | 0.290323 |
| wilson_lb_95 | 0.20785269347957885 |
| precision_ci_95 (day-block) | (0.192298, 0.406593) |
| ev_ci_95 (day-block) | (-0.554104, 0.014013) |
| ev_net (c_R) | -0.294444 |
| auc_pr (p_raw) | 0.376325 |
| auc_pr (p_calibrated, diag) | 0.376325 |

| curve | precision |
|---|---|
| 10/mo (k) | 0.290323 |
| 20/mo | 0.319672 |
| 40/mo | 0.319672 |

## Controls

| control | value |
|---|---|
| always_long precision | 0.339987 (528/1553) |
| random@k mean ± std | 0.344086 ± 0.028245 (n_pick=93, seeds=20) |
| random seed 2 | 0.376344 (35) |
| random seed 3 | 0.333333 (31) |
| random seed 5 | 0.322581 (30) |
| random seed 7 | 0.333333 (31) |
| random seed 11 | 0.333333 (31) |
| random seed 13 | 0.376344 (35) |
| random seed 17 | 0.387097 (36) |
| random seed 19 | 0.290323 (27) |
| random seed 23 | 0.311828 (29) |
| random seed 29 | 0.354839 (33) |
| random seed 31 | 0.322581 (30) |
| random seed 37 | 0.322581 (30) |
| random seed 41 | 0.387097 (36) |
| random seed 43 | 0.333333 (31) |
| random seed 47 | 0.354839 (33) |
| random seed 53 | 0.387097 (36) |
| random seed 59 | 0.376344 (35) |
| random seed 61 | 0.333333 (31) |
| random seed 67 | 0.311828 (29) |
| random seed 71 | 0.333333 (31) |
