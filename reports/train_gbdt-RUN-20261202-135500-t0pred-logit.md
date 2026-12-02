# train_gbdt E1 logit — RUN-20261202-135500-t0pred

- git_sha: `fa8e0aa0a4de1b84915275578e4b739ce508e78b`; seed: 7; model_kind: logit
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
| final_trades_per_month | 379.92 |
| n_selected (all val) | 3765 |
| n_final (cost-ok) | 3582 |
| n_hits | 375 |
| precision | 0.10469011725293133 |
| recall | 1.0 |
| c_R median (final) | 0.04744052650900829 |
| cost_ok base share | 0.951 |
| cost_ok after threshold | 0.951 |
| EV (honest) | 3.604590313402434e-05 |
| p_min (EV>0) | 0.10467358876838027 |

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
| n_cost_ok_base | 3802 |
| n_selected | 3802 |
| n_hits | 362 |
| precision | 0.0952 |
| wilson_lb_95 | 0.0863 |
| final_trades_per_month | 411.8608 |
| c_r_median_final | 0.0444 |
