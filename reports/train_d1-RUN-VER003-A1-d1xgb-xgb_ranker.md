# train_d1 D1 xgb_ranker — RUN-VER003-A1-d1xgb

- git_sha: `15899eab1ac233d4b95440a4548ac7473e5e14a4`; seed: 7; model_kind: xgb_ranker
- WFCV PR-AUC: 0.1312 ± 0.0299 (used folds 7/7)
- conditional returns: E[r|y=1]=2.0000, E[r|y=0]=-0.1801

## Threshold (val, final set)

| metric | value |
|---|---|
| status | NO_GO |
| threshold | 0.12581344902386118 |
| reason | precision_below_min_precision |
| n_candidates_per_month_est | 405.90 |
| expected_trades_per_month (prob-sel) | 405.90 |
| final_trades_per_month | 386.49 |
| n_selected (all val) | 3827 |
| n_final (cost-ok) | 3644 |
| n_hits | 377 |
| precision | 0.10345773874862788 |
| recall | 1.0 |
| c_R median (final) | 0.047047590439851655 |
| cost_ok base share | 0.952 |
| cost_ok after threshold | 0.952 |
| EV (honest) | -0.001633440246885165 |
| p_min (EV>0) | 0.10420697583775651 |

## Segments (calibrated)

| segment | n | y_rate | ece | brier |
|---|---|---|---|---|
| train | 15799 | 0.1139 | 0.0142 | 0.1004 |
| val | 3827 | 0.1053 | 0.0225 | 0.0946 |
| test | 3898 | 0.0929 | 0.0350 | 0.0854 |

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
