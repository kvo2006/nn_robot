# train_d4 D4/D5 constrained ensemble stack — RUN-20261203-REPRO-ens

- git_sha: `cbed7fdbab0d76916d7cc18cc28c44365fcab98e`; smoke: False; mode: rank; loss: brier
- features (6): p_tree_rank, p_tcn_rank, p_attn_rank, carry_norm, trend_norm, regime_norm
- final weights: ['0.6298', '0.0872', '0.0629', '0.1272', '0.0000', '0.0929']; std: ['0.0484', '0.0127', '0.0278', '0.0230', '0.0000', '0.0900']
- WFCV folds used: 7/7 (coverage 0.580, n_oof 13637)
- conditional returns: E[r|y=1]=2.0000, E[r|y=0]=-0.1801
- calibration: global isotonic; per-cluster 4
- conformal: alpha=0.1 score=1_minus_p q=1.0000 (fit 5238 / conf 8399)
- veto: enabled=True q33 carry=0.3333 trend=0.6169

## Threshold (val, final set, cost-ok)

| metric | value |
|---|---|
| status | NO_GO |
| threshold | 0.0000 |
| reason | precision_below_min_precision |
| final_trades_per_month | 386.49 |
| n_final (cost-ok) | 3644 |
| n_hits | 377 |
| precision | 0.1035 |
| EV (honest) | -0.0016 |
| p_min | 0.1042 |

## Val metrics (base models vs stack)

| metric | value |
|---|---|
| AUC-PR on p_raw (stack, no abstention) | 0.1172 |
| AUC-PR on p_cal_no_abstain | 0.1149 |
| val rejected / conformal / threshold / veto | 2285 / 0 / 2095 / 190 |

## Segments (calibrated, no abstention)

| segment | n | y_rate | ece | brier |
|---|---|---|---|---|
| train | 15799 | 0.1139 | 0.0279 | 0.0915 |
| val | 3827 | 0.1053 | 0.1186 | 0.1184 |
| test | 3898 | 0.0929 | 0.1145 | 0.1130 |

## Cluster ECE (no abstention)

| cluster | n | n_pos | ece | mean_prob |
|---|---|---|---|---|
| commodities | 8023 | 983 | 0.0566 | 0.1405 |
| currency | 4403 | 476 | 0.0495 | 0.0926 |
| index | 4344 | 326 | 0.0965 | 0.1421 |
| stocks | 6754 | 780 | 0.0376 | 0.1208 |
| _overall | 23524 | 2565 | 0.0566 | 0.1261 |

## Test (power-check, one run, not used for selection)

| metric | value |
|---|---|
| n | 3898 |
| n_selected | 1490 |
| n_hits | 140 |
| precision | 0.0940 |
| final_trades_per_month | 172.4548 |
| c_r_median_final | 0.0455 |
| ev_net | -0.0208 |

