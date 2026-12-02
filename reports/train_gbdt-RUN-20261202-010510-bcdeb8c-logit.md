# train_gbdt E1 logit — RUN-20261202-010510-bcdeb8c

- git_sha: `bcdeb8cae2485fd969278115dec6e9697f88c7ae`; seed: 7; model_kind: logit
- WFCV PR-AUC: 0.1435 ± 0.0336 (used folds 7/7)
- conditional returns: E[r|y=1]=2.0000, E[r|y=0]=-0.1808

## Threshold (val, final set)

| metric | value |
|---|---|
| status | NO_GO |
| threshold | 0.03753753753753754 |
| reason | precision_below_min_precision |
| n_candidates_per_month_est | 399.33 |
| expected_trades_per_month (prob-sel) | 399.33 |
| final_trades_per_month | 306.63 |
| n_selected (all val) | 3765 |
| n_final (cost-ok) | 2891 |
| n_hits | 290 |
| precision | 0.10031131096506399 |
| recall | 1.0 |
| c_R median (final) | 0.06242471436112601 |
| cost_ok base share | 0.768 |
| cost_ok after threshold | 0.768 |
| EV (honest) | -0.024497597424329276 |
| p_min (EV>0) | 0.11154443665649653 |

## Segments (calibrated)

| segment | n | y_rate | ece | brier |
|---|---|---|---|---|
| train | 15465 | 0.1148 | 0.0110 | 0.0999 |
| val | 3765 | 0.1065 | 0.0047 | 0.0944 |
| test | 3898 | 0.0929 | 0.0223 | 0.0847 |

## Test (power-check, one run, not used for selection)

| metric | value |
|---|---|
| n_candidates | 3898 |
| n_cost_ok_base | 3315 |
| n_selected | 3315 |
| n_hits | 312 |
| precision | 0.0941 |
| wilson_lb_95 | 0.0846 |
| final_trades_per_month | 359.1053 |
| c_r_median_final | 0.0567 |
