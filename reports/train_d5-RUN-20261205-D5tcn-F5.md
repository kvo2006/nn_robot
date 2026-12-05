# train_d5 D5 tail-first TCN — RUN-20261205-D5tcn-F5

- git_sha: `dbebb051301d74de8e06d7d40008007ea7f38489`; seeds: [7, 11, 15, 19, 23]; smoke: False
- WFCV PR-AUC (mean/std across seeds): 0.3637 ± 0.0328 (used folds 6); per-seed: ['0.3636', '0.3623', '0.3669', '0.3638', '0.3616']
- conditional returns: E[r|y=1]=1.6500, E[r|y=0]=-0.9822
- conformal: {'enabled': True, 'alpha': 0.1, 'score': '1_minus_p', 'fit_frac': 0.5, 'n_fit_oof_rows': 5468, 'n_cal_oof_rows': 7250, 'conformal_quantile': 0.6319385140905209, 'n_rejected_total': 43, 'coverage': 0.998338485316847, 'n_rejected_val': 25, 'coverage_val': 0.9940814393939394}

## Input matrix (explicit adapter feature list, store schema order)

| parameter | value |
|---|---|
| window (W) | 90 |
| n_features (channels, no cat) | 182 |
| categorical | side |
| d_model | 128 |
| blocks | 7 |
| kernel / dropout | 3 / 0.15 |
| max_epochs / lr / batch | 30 / 0.001 / 256 |
| seeds (ensemble 5) | [7, 11, 15, 19, 23] |
| WFCV folds / purge / embargo | 7 / 30 / 5 |
| params (per seed, < 2M) | 371213 |
| device / amp_bf16 | cuda / True |

## Threshold (val, final set, cost-ok)

| metric | value |
|---|---|
| status | NO_GO |
| threshold | 0.0 |
| reason | precision_below_min_precision |
| final_trades_per_month | 479.93 |
| n_selected (all val) | 4224 |
| n_final (cost-ok) | 3106 |
| n_hits | 1138 |
| precision | 0.3663876368319382 |
| EV (honest) | -0.08073461158438386 |
| p_min (EV>0) | 0.39705986925019365 |

## Segments (calibrated)

| segment | n | y_rate | ece | brier |
|---|---|---|---|---|
| train | 17512 | 0.3703 | 0.0008 | 0.2331 |
| val | 4224 | 0.3674 | 0.0055 | 0.2331 |
| test | 4144 | 0.3849 | 0.0152 | 0.2373 |

## Test (power-check, one run, not used for selection)

| metric | value |
|---|---|
| n_candidates | 4144 |
| n_cost_ok_base | 3452 |
| n_selected | 3452 |
| n_hits | 1344 |
| precision | 0.3893 |
| wilson_lb_95 | 0.3732 |
| final_trades_per_month | 660.8735 |
| c_r_median_final | 0.0597 |
