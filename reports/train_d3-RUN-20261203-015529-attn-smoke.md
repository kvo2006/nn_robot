# train_d3 D3 cross-asset attention — RUN-20261203-015529-attn-smoke

- git_sha: `f3007aea1464109b3d94d100590123d293d64311`; seeds: [3, 7]; smoke: True
- WFCV PR-AUC (mean/std across seeds): 0.3987 ± 0.0890 (used folds 4); per-seed: ['0.3749', '0.4224']
- conditional returns: E[r|y=1]=2.0000, E[r|y=0]=-0.2000

## Input matrix (from config / manifest, not hardcoded)

| parameter | value |
|---|---|
| window (panel days W) | 4 |
| n_channels (no cat / no days_to_expiry) | 51 |
| d_model / layers / heads | 16 / 2 / 4 |
| dim_feedforward / dropout | 64 / 0.1 |
| n_d2e_bins (days-to-expiry embedding) | 32 |
| max_epochs / lr / batch | 2 / 0.001 / 64 |
| seeds (ensemble 5) | [3, 7] |
| WFCV folds / purge / embargo | 4 / 7 / 5 |
| params (per seed, < 3M) | 8317 |
| device / amp_bf16 | cpu / False |
| calibration.method | platt |
| n_unique p_calibrated (val) / n_unique p_raw (val) | 108 / 108 |
| p_std (cross-seed) mean / p90 / max | 0.08423 / 0.17404 / 0.32583 |

## Threshold (val, final set, cost-ok)

| metric | value |
|---|---|
| status | NO_GO |
| threshold | 0.3527895990830138 |
| reason | precision_below_min_precision |
| n_candidates_per_month_est | 108.00 |
| final_trades_per_month | 106.00 |
| n_selected (all val) | 106 |
| n_final (cost-ok) | 106 |
| n_hits | 42 |
| precision | 0.39622641509433965 |
| EV (honest) | 0.5843521775928193 |
| p_min (EV>0) | 0.1306117889157854 |

## Segments (calibrated)

| segment | n | y_rate | ece | brier |
|---|---|---|---|---|
| train | 360 | 0.3722 | 0.0058 | 0.2340 |
| val | 108 | 0.3889 | 0.0218 | 0.2383 |
| test | 108 | 0.3426 | 0.0241 | 0.2268 |

## Test (power-check, one run, not used for selection)

| metric | value |
|---|---|
| n_candidates | 108 |
| n_cost_ok_base | 108 |
| n_selected | 101 |
| n_hits | 35 |
| precision | 0.3465 |
| wilson_lb_95 | 0.2609 |
| final_trades_per_month | 101.0000 |
| c_r_median_final | 0.0874 |
