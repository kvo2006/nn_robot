# train_d3 D3 cross-asset attention — RUN-VER003-A1-d3

- git_sha: `15899eab1ac233d4b95440a4548ac7473e5e14a4`; seeds: [7, 11, 15, 19, 23]; smoke: False
- WFCV PR-AUC (mean/std across seeds): 0.1259 ± 0.0322 (used folds 7); per-seed: ['0.1247', '0.1226', '0.1301', '0.1260', '0.1263']
- conditional returns: E[r|y=1]=2.0000, E[r|y=0]=-0.1801

## Input matrix (from config / manifest, not hardcoded)

| parameter | value |
|---|---|
| window (panel days W) | 8 |
| n_channels (no cat / no days_to_expiry) | 133 |
| d_model / layers / heads | 128 / 3 / 4 |
| dim_feedforward / dropout | 512 / 0.15 |
| n_d2e_bins (days-to-expiry embedding) | 32 |
| max_epochs / lr / batch | 30 / 0.001 / 256 |
| seeds (ensemble 5) | [7, 11, 15, 19, 23] |
| WFCV folds / purge / embargo | 7 / 7 / 5 |
| params (per seed, < 3M) | 621325 |
| device / amp_bf16 | cuda / True |
| calibration.method | platt |
| n_unique p_calibrated (val) / n_unique p_raw (val) | 1368 / 1368 |
| p_std (cross-seed) mean / p90 / max | 0.00001 / 0.00002 / 0.00544 |

## Threshold (val, final set, cost-ok)

| metric | value |
|---|---|
| status | NO_GO |
| threshold | 0.10058468923361803 |
| reason | precision_below_min_precision |
| n_candidates_per_month_est | 405.90 |
| final_trades_per_month | 385.64 |
| n_selected (all val) | 3819 |
| n_final (cost-ok) | 3636 |
| n_hits | 377 |
| precision | 0.10368536853685369 |
| EV (honest) | -0.0011784735469743055 |
| p_min (EV>0) | 0.10422591851511818 |

## Segments (calibrated)

| segment | n | y_rate | ece | brier |
|---|---|---|---|---|
| train | 15799 | 0.1139 | 0.0023 | 0.1007 |
| val | 3827 | 0.1053 | 0.0062 | 0.0941 |
| test | 3898 | 0.0929 | 0.0193 | 0.0846 |

## Test (power-check, one run, not used for selection)

| metric | value |
|---|---|
| n_candidates | 3898 |
| n_cost_ok_base | 3802 |
| n_selected | 3770 |
| n_hits | 358 |
| precision | 0.0950 |
| wilson_lb_95 | 0.0860 |
| final_trades_per_month | 408.3943 |
| c_r_median_final | 0.0446 |
