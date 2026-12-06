# eval — w4-RUN-20261206-w4canon2 (segment val)

- pred: `D:\Projects\nn_robot\data\processed\models_v4\train_multigeom\v1\RUN-20261206-w4canon2\predictions.parquet` sha256 `161cc9c8a8287958…`
- git_sha: `a36f747`; judge: rank-within-day -> c_R<=0.1 -> limits (<=1 cluster / <=3 pos / H=7) -> protocol=threshold
- holding_source: `t1_ts` (P0(a): per-row release from t1_ts when present, else flat H)
- threshold (default): abstention allowed; k_cap=floor(10.0·n_days/21); p_min = score of the k_cap-th selected row; frequency measured per trading day (ADR-0017 amend #1)

- cluster granularity: `as_provided` (15 clusters used)

| metric | value |
|---|---|
| n | 4224 |
| n_days | 197 |
| k (requested / entered) | 93 / 81 |
| n_cost_ok | 4224 |
| rate (trades / month) | 8.634518 |
| precision@k (=hit rate) | 0.370370 |
| wilson_lb_95 | 0.27331523697645854 |
| precision_ci_95 (day-block) | (0.259248, 0.500000) |
| ev_ci_95 (day-block) | (-0.380405, 0.507089) |
| ev_net (c_R_cash) | 0.042534 |
| auc_pr (p_raw) | 0.306898 |
| auc_pr (p_calibrated, diag) | 0.306898 |

| curve | precision |
|---|---|
| 10/mo (k) | 0.370370 |
| 20/mo | 0.370370 |
| 40/mo | 0.370370 |

## Controls

| control | value |
|---|---|
| always_long precision | 0.379025 (1601/4224) |
| random@k mean ± std | 0.385802 ± 0.051922 (n_pick=81, seeds=20) |
| random seed 2 | 0.320988 (26) |
| random seed 3 | 0.320988 (26) |
| random seed 5 | 0.407407 (33) |
| random seed 7 | 0.345679 (28) |
| random seed 11 | 0.419753 (34) |
| random seed 13 | 0.469136 (38) |
| random seed 17 | 0.320988 (26) |
| random seed 19 | 0.370370 (30) |
| random seed 23 | 0.382716 (31) |
| random seed 29 | 0.469136 (38) |
| random seed 31 | 0.456790 (37) |
| random seed 37 | 0.419753 (34) |
| random seed 41 | 0.345679 (28) |
| random seed 43 | 0.395062 (32) |
| random seed 47 | 0.358025 (29) |
| random seed 53 | 0.370370 (30) |
| random seed 59 | 0.419753 (34) |
| random seed 61 | 0.333333 (27) |
| random seed 67 | 0.469136 (38) |
| random seed 71 | 0.320988 (26) |

## Per-seed (MED-3)

| seed | n_selected | precision | n_hits | auc_pr |
|---|---|---|---|---|
| 7 | 79 | 0.2911392405063291 | 23 | 0.31590997818099964 |
| 11 | 88 | 0.3409090909090909 | 30 | 0.31939956549628734 |
| 15 | 83 | 0.3493975903614458 | 29 | 0.31615756746398416 |
| 19 | 76 | 0.3026315789473684 | 23 | 0.30490056987498776 |
| 23 | 82 | 0.3170731707317073 | 26 | 0.3290525914904728 |
