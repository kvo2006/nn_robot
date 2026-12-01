# train_gbdt E1 logit — RUN-20261201-194802-e1logit

- git_sha: `87a45f2d71c8b3c2be7d5cec3a714fcb294894af`; seed: 7; model_kind: logit
- WFCV PR-AUC: 0.1214 ± 0.0366 (used folds 4/6)
- conditional returns: E[r|y=1]=2.0000, E[r|y=0]=-0.1808

## Threshold (val, final set)

| metric | value |
|---|---|
| status | NO_GO |
| threshold | 0.027777777777777776 |
| reason | precision_below_min_precision |
| n_candidates_per_month_est | 399.33 |
| expected_trades_per_month (prob-sel) | 397.84 |
| final_trades_per_month | 305.14 |
| n_selected (all val) | 3751 |
| n_final (cost-ok) | 2877 |
| n_hits | 290 |
| precision | 0.1007994438651373 |
| recall | 1.0 |
| c_R median (final) | 0.06253629698329967 |
| cost_ok base share | 0.768 |
| cost_ok after threshold | 0.767 |
| EV (honest) | -0.023544642570109617 |
| p_min (EV>0) | 0.11159560174008192 |

## Segments (calibrated)

| segment | n | y_rate | ece | brier |
|---|---|---|---|---|
| train | 15465 | 0.1148 | 0.0137 | 0.1003 |
| val | 3765 | 0.1065 | 0.0064 | 0.0947 |
| test | 3898 | 0.0929 | 0.0167 | 0.0844 |

## Test (power-check, one run, not used for selection)

| metric | value |
|---|---|
| n_candidates | 3898 |
| n_cost_ok_base | 3315 |
| n_selected | 3170 |
| n_hits | 306 |
| precision | 0.0965 |
| wilson_lb_95 | 0.0867 |
| final_trades_per_month | 343.3979 |
| c_r_median_final | 0.0592 |
