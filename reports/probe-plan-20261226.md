# probe-plan-20261226 — числовые основания PLAN-20261226w

- payload_sha256: `64250279d5aaac66290c7a4130be32e195872997f6d6bc4f41eb6c0728e13b63`
- elapsed_s: 45.5

## dataset

```json
{
 "rows": 1197785,
 "features": 103,
 "train_rows": 926752,
 "val_rows": 271033,
 "train_frac": 0.7737,
 "names": 153,
 "slots": 20087,
 "names_per_slot_p10_p50_p90": [
  29,
  51,
  93
 ],
 "slots_ge20_share": 0.9907,
 "index_sha256_12": "ede53c8b7bcb"
}
```

## target_ret_net_h24

```json
{
 "n": 1194113,
 "mean": 0.00068,
 "sd": 0.05803,
 "q01_q05_q50_q95_q99": [
  -0.1467,
  -0.064,
  -0.0014,
  0.0655,
  0.1718
 ],
 "share_abs_ge_4pct": 0.20986,
 "share_abs_ge_8pct": 0.06918
}
```

## cross_section

```json
{
 "slot_sd_h24_p25_p50_p75": [
  0.0222,
  0.0321,
  0.0493
 ],
 "slot_abs_mean_h24_p50_p95": [
  0.0113,
  0.0449
 ]
}
```

## ic_and_ev

```json
{
 "n1": {
  "ic_raw_h8": 0.0695,
  "ic_raw_h24": 0.0599,
  "ev20_net_bp": 13.2,
  "ev8_net_bp": 30.6,
  "n_slots_ev20": 17960
 },
 "gbdt70": {
  "ic_raw_h8": 0.0698,
  "ic_raw_h24": 0.0717,
  "ev20_net_bp": 20.9,
  "ev8_net_bp": 47.2,
  "n_slots_ev20": 17960
 },
 "mlp70": {
  "ic_raw_h8": 0.0594,
  "ic_raw_h24": 0.0482,
  "ev20_net_bp": 6.7,
  "ev8_net_bp": 20.0,
  "n_slots_ev20": 17960
 },
 "gbdt62": {
  "ic_raw_h8": 0.0612,
  "ic_raw_h24": 0.0584,
  "ev20_net_bp": 15.7,
  "ev8_net_bp": 32.2,
  "n_slots_ev20": 17960
 },
 "stack70": {
  "ic_raw_h8": 0.0766,
  "ic_raw_h24": 0.0704,
  "ev20_net_bp": 20.8,
  "ev8_net_bp": 46.0,
  "n_slots_ev20": 16125
 },
 "m0b70": {
  "ic_raw_h8": 0.0171,
  "ic_raw_h24": 0.0214,
  "ev20_net_bp": 15.9,
  "ev8_net_bp": 43.3,
  "n_slots_ev20": 17960
 },
 "orc": {
  "ic_raw_h8": 1.0,
  "ic_raw_h24": 0.5189,
  "ev20_net_bp": 269.9,
  "ev8_net_bp": 439.7,
  "n_slots_ev20": 19909
 },
 "mix0.1": {
  "ic_raw_h8": 0.2162,
  "ic_raw_h24": 0.1353,
  "ev20_net_bp": 47.9,
  "ev8_net_bp": 76.6,
  "n_slots_ev20": 17960
 },
 "rv_1m": {
  "ic_raw_h8": -0.0217,
  "ic_raw_h24": -0.0119,
  "ev20_net_bp": 20.5,
  "ev8_net_bp": 46.7,
  "n_slots_ev20": 19909
 },
 "log_value": {
  "ic_raw_h8": 0.0096,
  "ic_raw_h24": -0.0042,
  "ev20_net_bp": -38.2,
  "ev8_net_bp": -41.0,
  "n_slots_ev20": 19909
 }
}
```

## oracle_ladder

```json
[
 {
  "lambda": 0.05,
  "ic_raw_h24": 0.0983,
  "ev20_net_bp": 31.0
 },
 {
  "lambda": 0.075,
  "ic_raw_h24": 0.1171,
  "ev20_net_bp": 39.4
 },
 {
  "lambda": 0.1,
  "ic_raw_h24": 0.1353,
  "ev20_net_bp": 47.9
 },
 {
  "lambda": 0.15,
  "ic_raw_h24": 0.1707,
  "ev20_net_bp": 63.7
 },
 {
  "lambda": 0.2,
  "ic_raw_h24": 0.204,
  "ev20_net_bp": 78.8
 },
 {
  "lambda": 0.3,
  "ic_raw_h24": 0.2629,
  "ev20_net_bp": 105.6
 }
]
```

## by_year_ev20_net_bp

```json
{
 "n1": {
  "2019": 17.1,
  "2020": 8.2,
  "2021": 0.8,
  "2022": 37.6,
  "2023": 4.4,
  "2024": 16.6,
  "2025": 19.8
 },
 "gbdt70": {
  "2019": 20.2,
  "2020": 19.5,
  "2021": 10.9,
  "2022": 44.3,
  "2023": 14.8,
  "2024": 23.0,
  "2025": 14.2
 },
 "stack70": {
  "2019": NaN,
  "2020": 11.1,
  "2021": 16.0,
  "2022": 46.5,
  "2023": 8.1,
  "2024": 24.1,
  "2025": 16.3
 },
 "m0b70": {
  "2019": 17.6,
  "2020": 1.9,
  "2021": 20.5,
  "2022": 40.2,
  "2023": 34.5,
  "2024": -8.5,
  "2025": -1.4
 },
 "rv_1m": {
  "2019": 26.9,
  "2020": 38.6,
  "2021": 16.8,
  "2022": 19.8,
  "2023": 76.2,
  "2024": -40.7,
  "2025": -1.9
 },
 "mix0.1": {
  "2019": 38.0,
  "2020": 36.7,
  "2021": 32.0,
  "2022": 76.8,
  "2023": 45.5,
  "2024": 54.0,
  "2025": 47.5
 },
 "orc": {
  "2019": 190.2,
  "2020": 255.2,
  "2021": 247.4,
  "2022": 326.8,
  "2023": 326.1,
  "2024": 273.9,
  "2025": 218.6
 }
}
```

## by_year_ic_h24

```json
{
 "n1": {
  "2019": 0.0772,
  "2020": 0.0583,
  "2021": 0.0489,
  "2022": 0.0611,
  "2023": 0.0574,
  "2024": 0.0681,
  "2025": 0.0696
 },
 "gbdt70": {
  "2019": 0.089,
  "2020": 0.0619,
  "2021": 0.0648,
  "2022": 0.076,
  "2023": 0.0725,
  "2024": 0.0814,
  "2025": 0.0684
 },
 "stack70": {
  "2019": NaN,
  "2020": 0.0569,
  "2021": 0.0687,
  "2022": 0.0723,
  "2023": 0.0661,
  "2024": 0.0801,
  "2025": 0.0712
 },
 "rv_1m": {
  "2019": 0.0001,
  "2020": 0.0049,
  "2021": -0.0051,
  "2022": -0.0165,
  "2023": 0.0083,
  "2024": -0.0589,
  "2025": -0.0051
 },
 "mix0.1": {
  "2019": 0.1465,
  "2020": 0.1263,
  "2021": 0.127,
  "2022": 0.1365,
  "2023": 0.1372,
  "2024": 0.1462,
  "2025": 0.1369
 }
}
```

## feature_ic

```json
{
 "rv_1m": {
  "ic_raw_h8": -0.0217,
  "ic_raw_h24": -0.0119
 },
 "jump_max_1m": {
  "ic_raw_h8": -0.0175,
  "ic_raw_h24": -0.0086
 },
 "amihud": {
  "ic_raw_h8": -0.0133,
  "ic_raw_h24": -0.0014
 },
 "log_value": {
  "ic_raw_h8": 0.0096,
  "ic_raw_h24": -0.0042
 },
 "active_min_density": {
  "ic_raw_h8": 0.0038,
  "ic_raw_h24": -0.0114
 },
 "va_share_prev": {
  "ic_raw_h8": -0.0001,
  "ic_raw_h24": 0.0011
 },
 "ret_1h": {
  "ic_raw_h8": -0.0382,
  "ic_raw_h24": -0.0208
 },
 "ret_intraday": {
  "ic_raw_h8": -0.0377,
  "ic_raw_h24": -0.0205
 },
 "ret_tod_z": {
  "ic_raw_h8": -0.0379,
  "ic_raw_h24": -0.0203
 },
 "range_pos": {
  "ic_raw_h8": -0.0352,
  "ic_raw_h24": -0.0175
 },
 "vwap_dev": {
  "ic_raw_h8": -0.037,
  "ic_raw_h24": -0.0227
 },
 "rank_ret_1h": {
  "ic_raw_h8": -0.0382,
  "ic_raw_h24": -0.0208
 },
 "ret_overnight": {
  "ic_raw_h8": -0.0208,
  "ic_raw_h24": -0.0117
 },
 "bvc_signed_vol": {
  "ic_raw_h8": -0.0174,
  "ic_raw_h24": -0.0067
 },
 "vpin_proxy": {
  "ic_raw_h8": 0.0052,
  "ic_raw_h24": 0.0067
 },
 "auc_open_ret": {
  "ic_raw_h8": -0.0118,
  "ic_raw_h24": -0.0186
 },
 "auc_close_ret": {
  "ic_raw_h8": -0.0697,
  "ic_raw_h24": -0.0113
 },
 "ret_xs_sector": {
  "ic_raw_h8": -0.0402,
  "ic_raw_h24": -0.0213
 },
 "rskew_60": {
  "ic_raw_h8": -0.0218,
  "ic_raw_h24": -0.0109
 },
 "rkurt_60": {
  "ic_raw_h8": -0.0189,
  "ic_raw_h24": -0.0127
 },
 "vol_z": {
  "ic_raw_h8": -0.0002,
  "ic_raw_h24": -0.0134
 },
 "val_z": {
  "ic_raw_h8": 0.0004,
  "ic_raw_h24": -0.0125
 },
 "hour_int": {
  "ic_raw_h8": NaN,
  "ic_raw_h24": NaN
 }
}
```

## gate_stats

```json
{
 "share": 0.326,
 "ALL": {
  "n": 1194113,
  "mean_bp": 6.8,
  "p_pos": 0.475,
  "p_ge_4pct": 0.105,
  "p_le_m4pct": 0.105,
  "e_r_ge4pct": 0.0947,
  "e_r_le_m4pct": -0.082
 },
 "GATE": {
  "n": 389297,
  "mean_bp": 36.7,
  "p_pos": 0.481,
  "p_ge_4pct": 0.169,
  "p_le_m4pct": 0.162,
  "e_r_ge4pct": 0.1147,
  "e_r_le_m4pct": -0.0924
 },
 "NOT_GATE": {
  "n": 804816,
  "mean_bp": -7.7,
  "p_pos": 0.473,
  "p_ge_4pct": 0.074,
  "p_le_m4pct": 0.077,
  "e_r_ge4pct": 0.0727,
  "e_r_le_m4pct": -0.0714
 }
}
```

## sign_acc_single

```json
{
 "ret_1h": {
  "tr_plus": 0.496,
  "va_plus": 0.495,
  "tr_minus": 0.504,
  "va_minus": 0.505,
  "n_tr": 97462,
  "n_va": 30643,
  "zero_share": 0.008
 },
 "ret_tod_z": {
  "tr_plus": 0.492,
  "va_plus": 0.494,
  "tr_minus": 0.508,
  "va_minus": 0.506,
  "n_tr": 91571,
  "n_va": 30058,
  "zero_share": 0.024
 },
 "range_pos": {
  "tr_plus": 0.488,
  "va_plus": 0.49,
  "tr_minus": 0.512,
  "va_minus": 0.51,
  "n_tr": 97155,
  "n_va": 30561,
  "zero_share": 0.008
 },
 "vwap_dev": {
  "tr_plus": 0.491,
  "va_plus": 0.491,
  "tr_minus": 0.509,
  "va_minus": 0.509,
  "n_tr": 97467,
  "n_va": 30626,
  "zero_share": 0.008
 },
 "ret_overnight": {
  "tr_plus": 0.509,
  "va_plus": 0.487,
  "tr_minus": 0.491,
  "va_minus": 0.513,
  "n_tr": 18751,
  "n_va": 4759,
  "zero_share": 0.887
 },
 "bvc_signed_vol": {
  "tr_plus": 0.497,
  "va_plus": 0.494,
  "tr_minus": 0.503,
  "va_minus": 0.506,
  "n_tr": 97221,
  "n_va": 30587,
  "zero_share": 0.008
 },
 "vol_z": {
  "tr_plus": 0.47,
  "va_plus": 0.501,
  "tr_minus": 0.53,
  "va_minus": 0.499,
  "n_tr": 94036,
  "n_va": 30573,
  "zero_share": 0.015
 },
 "val_z": {
  "tr_plus": 0.471,
  "va_plus": 0.499,
  "tr_minus": 0.529,
  "va_minus": 0.501,
  "n_tr": 94037,
  "n_va": 30567,
  "zero_share": 0.015
 },
 "rkurt_60": {
  "tr_plus": 0.518,
  "va_plus": 0.456,
  "tr_minus": 0.482,
  "va_minus": 0.544,
  "n_tr": 97386,
  "n_va": 30609,
  "zero_share": 0.008
 },
 "hour_int": {
  "tr_plus": 0.532,
  "va_plus": 0.442,
  "tr_minus": 0.468,
  "va_minus": 0.558,
  "n_tr": 97887,
  "n_va": 30741,
  "zero_share": 0.0
 },
 "rv_1m": {
  "tr_plus": 0.529,
  "va_plus": 0.458,
  "tr_minus": 0.471,
  "va_minus": 0.542,
  "n_tr": 97632,
  "n_va": 30659,
  "zero_share": 0.008
 },
 "log_value": {
  "tr_plus": 0.457,
  "va_plus": 0.526,
  "tr_minus": 0.543,
  "va_minus": 0.474,
  "n_tr": 97380,
  "n_va": 30609,
  "zero_share": 0.008
 },
 "active_min_density": {
  "tr_plus": 0.456,
  "va_plus": 0.535,
  "tr_minus": 0.544,
  "va_minus": 0.465,
  "n_tr": 97610,
  "n_va": 30683,
  "zero_share": 0.005
 },
 "jump_max_1m": {
  "tr_plus": 0.524,
  "va_plus": 0.463,
  "tr_minus": 0.476,
  "va_minus": 0.537,
  "n_tr": 97587,
  "n_va": 30649,
  "zero_share": 0.008
 }
}
```

## sign_acc_ols

```json
{
 "all_rows__val_gate_big": {
  "n": 30741,
  "acc": 0.5033,
  "corr": 0.0204
 },
 "all_rows__val_gate": {
  "n": 88466,
  "acc": 0.5136,
  "corr": 0.0128
 },
 "all_rows__val_all": {
  "n": 267384,
  "acc": 0.5318,
  "corr": 0.0059
 },
 "gated_only__val_gate_big": {
  "n": 30741,
  "acc": 0.5005,
  "corr": 0.0341
 },
 "gated_only__val_gate": {
  "n": 88466,
  "acc": 0.5069,
  "corr": 0.0197
 },
 "gated_only__val_all": {
  "n": 267384,
  "acc": 0.5273,
  "corr": 0.0065
 }
}
```

## barrier_alignment

```json
{
 "train": {
  "n": 926338,
  "shares": {
   "0": 379519.0,
   "1": 149469.0,
   "2": 397350.0
  },
  "up4_sl_first": 0.275,
  "up4_tp_first": 0.723,
  "up4_timeout": 0.002,
  "dn4_sl_first": 0.924,
  "dn4_tp_first": 0.075,
  "dn4_timeout": 0.001,
  "mid_sl_first": 0.288,
  "mid_tp_first": 0.051,
  "mid_timeout": 0.662,
  "sign_agree_hit": 0.557,
  "hit_share": 0.571
 },
 "val": {
  "n": 267199,
  "shares": {
   "0": 141377.0,
   "1": 49511.0,
   "2": 76311.0
  },
  "up4_sl_first": 0.227,
  "up4_tp_first": 0.769,
  "up4_timeout": 0.003,
  "dn4_sl_first": 0.956,
  "dn4_tp_first": 0.044,
  "dn4_timeout": 0.0,
  "mid_sl_first": 0.413,
  "mid_tp_first": 0.08,
  "mid_timeout": 0.507,
  "sign_agree_hit": 0.587,
  "hit_share": 0.714
 }
}
```
