# train_w2 W2 TCN — RUN-20261204-A1REPRO

- git_sha: `7654753ad59a452d05c2751c609665150d99de70`; seeds: [7, 11, 15, 19, 23]; smoke: False
- WFCV PR-AUC (mean/std across seeds): 0.3667 ± 0.0331 (used folds 6); per-seed: ['0.3600', '0.3683', '0.3705', '0.3655', '0.3693']
- conditional returns: E[r|y=1]=1.6500, E[r|y=0]=-0.9822

## Input matrix (explicit W2 feature list, F4 schema order)

| parameter | value |
|---|---|
| window (W) | 90 |
| n_features (channels, no cat) | 160 |
| categorical | side |
| d_model | 128 |
| blocks | 7 |
| kernel / dropout | 3 / 0.15 |
| max_epochs / lr / batch | 30 / 0.001 / 256 |
| seeds (ensemble 5) | [7, 11, 15, 19, 23] |
| WFCV folds / purge / embargo | 7 / 30 / 5 |
| params (per seed, < 2M) | 368397 |
| device / amp_bf16 | cuda / True |

## Threshold (val, final set, cost-ok)

| metric | value |
|---|---|
| status | NO_GO |
| threshold | 0.36049883990719256 |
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
| train | 17512 | 0.3703 | 0.0020 | 0.2330 |
| val | 4224 | 0.3674 | 0.0035 | 0.2324 |
| test | 4144 | 0.3849 | 0.0128 | 0.2370 |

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
