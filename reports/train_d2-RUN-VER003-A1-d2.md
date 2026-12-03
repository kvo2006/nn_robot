# train_d2 D2 TCN — RUN-VER003-A1-d2

- git_sha: `15899eab1ac233d4b95440a4548ac7473e5e14a4`; seeds: [7, 11, 15, 19, 23]; smoke: False
- WFCV PR-AUC (mean/std across seeds): 0.1400 ± 0.0364 (used folds 7); per-seed: ['0.1385', '0.1341', '0.1642', '0.1379', '0.1251']
- conditional returns: E[r|y=1]=2.0000, E[r|y=0]=-0.1801

## Input matrix (from config / manifest, not hardcoded)

| parameter | value |
|---|---|
| window (W) | 90 |
| n_features (channels, no cat) | 134 |
| categorical | cluster |
| d_model | 128 |
| blocks (dilated causal 6-8) | 7 |
| kernel / dropout | 3 / 0.15 |
| max_epochs / lr / batch | 30 / 0.001 / 256 |
| seeds (ensemble 5) | [7, 11, 15, 19, 23] |
| WFCV folds / purge / embargo | 7 / 7 / 5 |
| params (per seed, < 2M) | 365325 |
| device / amp_bf16 | cuda / True |
| p_std (cross-seed) mean / p90 / max | 0.00129 / 0.00006 / 0.39890 |

## Threshold (val, final set, cost-ok)

| metric | value |
|---|---|
| status | NO_GO |
| threshold | 0.0 |
| reason | precision_below_min_precision |
| n_candidates_per_month_est | 405.90 |
| final_trades_per_month | 386.49 |
| n_selected (all val) | 3827 |
| n_final (cost-ok) | 3644 |
| n_hits | 377 |
| precision | 0.10345773874862788 |
| EV (honest) | -0.001633440246885165 |
| p_min (EV>0) | 0.10420697583775651 |

## Segments (calibrated)

| segment | n | y_rate | ece | brier |
|---|---|---|---|---|
| train | 15799 | 0.1139 | 0.0197 | 0.0983 |
| val | 3827 | 0.1053 | 0.0077 | 0.0931 |
| test | 3898 | 0.0929 | 0.0152 | 0.0847 |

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
