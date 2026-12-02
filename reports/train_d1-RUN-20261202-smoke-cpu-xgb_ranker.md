# train_d1 D1 xgb_ranker — RUN-20261202-smoke-cpu

- git_sha: `a7994051279a6d953428f6c5be0a33d639bbf8cc`; seed: 7; model_kind: xgb_ranker
- WFCV PR-AUC: 0.4244 ± 0.0841 (used folds 4/4)
- conditional returns: E[r|y=1]=2.0000, E[r|y=0]=-0.2000

## Threshold (val, final set)

| metric | value |
|---|---|
| status | NO_GO |
| threshold | 0.3308550185873606 |
| reason | precision_below_min_precision |
| n_candidates_per_month_est | 240.00 |
| expected_trades_per_month (prob-sel) | 240.00 |
| final_trades_per_month | 240.00 |
| n_selected (all val) | 240 |
| n_final (cost-ok) | 240 |
| n_hits | 88 |
| precision | 0.36666666666666664 |
| recall | 1.0 |
| c_R median (final) | 0.0873491128665938 |
| cost_ok base share | 1.000 |
| cost_ok after threshold | 1.000 |
| EV (honest) | 0.5193175538000727 |
| p_min (EV>0) | 0.130613233121179 |

## Segments (calibrated)

| segment | n | y_rate | ece | brier |
|---|---|---|---|---|
| train | 960 | 0.3719 | 0.0691 | 0.2263 |
| val | 240 | 0.3667 | 0.0245 | 0.2322 |
| test | 240 | 0.4167 | 0.0230 | 0.2434 |

## Test (power-check, one run, not used for selection)

| metric | value |
|---|---|
| n_candidates | 240 |
| n_cost_ok_base | 240 |
| n_selected | 240 |
| n_hits | 100 |
| precision | 0.4167 |
| wilson_lb_95 | 0.3561 |
| final_trades_per_month | 240.0000 |
| c_r_median_final | 0.0873 |
