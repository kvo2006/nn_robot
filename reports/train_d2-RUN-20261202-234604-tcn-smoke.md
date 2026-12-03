# train_d2 D2 TCN — RUN-20261202-234604-tcn-smoke

- git_sha: `aa4895002246873214ba47a4edabaf5be9ee5b9f`; seeds: [3, 7]; smoke: True
- WFCV PR-AUC (mean/std across seeds): 0.3893 ± 0.0615 (used folds 4); per-seed: ['0.3970', '0.3817']
- conditional returns: E[r|y=1]=2.0000, E[r|y=0]=-0.2000

## Input matrix (from config / manifest, not hardcoded)

| parameter | value |
|---|---|
| window (W) | 20 |
| n_features (channels, no cat) | 52 |
| categorical | cluster |
| d_model | 16 |
| blocks (dilated causal 6-8) | 3 |
| kernel / dropout | 3 / 0.1 |
| max_epochs / lr / batch | 2 / 0.001 / 64 |
| seeds (ensemble 5) | [3, 7] |
| WFCV folds / purge / embargo | 4 / 7 / 5 |
| params (per seed, < 2M) | 3501 |
| device / amp_bf16 | cpu / False |
| p_std (cross-seed) mean / p90 / max | 0.10171 / 0.18291 / 0.31890 |

## Threshold (val, final set, cost-ok)

| metric | value |
|---|---|
| status | NO_GO |
| threshold | 0.4131455399061033 |
| reason | precision_below_min_precision |
| n_candidates_per_month_est | 150.00 |
| final_trades_per_month | 150.00 |
| n_selected (all val) | 150 |
| n_final (cost-ok) | 150 |
| n_hits | 57 |
| precision | 0.38 |
| EV (honest) | 0.5486229888686898 |
| p_min (EV>0) | 0.13062591415059557 |

## Segments (calibrated)

| segment | n | y_rate | ece | brier |
|---|---|---|---|---|
| train | 540 | 0.3667 | 0.0463 | 0.2342 |
| val | 150 | 0.3800 | 0.0331 | 0.2367 |
| test | 150 | 0.3600 | 0.0531 | 0.2332 |

## Test (power-check, one run, not used for selection)

| metric | value |
|---|---|
| n_candidates | 150 |
| n_cost_ok_base | 150 |
| n_selected | 150 |
| n_hits | 54 |
| precision | 0.3600 |
| wilson_lb_95 | 0.2876 |
| final_trades_per_month | 150.0000 |
| c_r_median_final | 0.0874 |
