# T-20261228-109/AMEND-B0 — book-осознанное целевое (Y_book) + судья-мера D_book + oracle
payload `892378f3…` | val [2023-09-13 00:00:00, 2025-04-23 23:00:00] | geom {"sl_floor": 0.02, "k_sl": 2.0, "tp_mult": 4.0, "H": 24, "wall": 48, "cost_bp_side": 7.25}

## Coverage (B0-K1)
- `{"y_finite": 1192844, "tr_share": 48.3925, "va_share": 76.5555, "val_slots_ge_k_share": 0.9994}` · gates `{"B0_K1_coverage": true, "B0_K2_gbdt70_pos_and_order": true, "B0_K3_n_test": true}`

## D_book@k (val, сanity frozen) → бп
| score | k | D_book | CI | n_slots |
|---|---|---|---|---|
| gbdt70 | 4 | 71.17 | 64.77…77.57 | 4639 |
| gbdt70 | 5 | 61.84 | 56.46…67.48 | 4639 |
| gbdt70 | 8 | 42.78 | 38.71…47.01 | 4639 |
| mlp70 | 4 | 30.15 | 24.08…36.4 | 4639 |
| mlp70 | 5 | 25.89 | 20.45…31.31 | 4639 |
| mlp70 | 8 | 18.55 | 14.66…22.52 | 4639 |

## Oracle (G=Y_book, frozen battery) — B0-K4
- payload `cc6c45b74f572d48d9a9029a7df23a7eb416107dddca6d6c47fe7ec6ad01b4d1` · deployment `{"k": 4, "q": 0.85, "k_f": 3, "k_mode": 3, "k_f_in_45": false, "fallback_rule": "k_f if in {4,5} else 4 (k=3 excluded from trading)"}`
- book `{"n": 1453, "ev_gross_bp": 476.5, "ev_net14_bp": 462.0, "se_bp": 21.37, "nw_free": 5.05, "trades_per_month": 20.18, "mean_pct": 4.892, "std_pct": 5.366, "p5_pct": 0.55, "worst_pct": 0.0, "maxdd_pct": -5.41, "cost_drag_pct": 0.125, "exit_mix": {"time": 705, "sl": 447, "tp": 301}}`
- segments `{"train": {"months": 52, "mean_pct": 6.006, "p5_pct": 0.55, "worst_pct": 0.0, "maxdd_pct": -5.41}, "val": {"months": 19, "mean_pct": 2.076, "p5_pct": 0.83, "worst_pct": 0.58, "maxdd_pct": -0.51}}` · CI LB 4.002 · placebo p 0.0
- by_year `{"2019": 4.7715, "2020": 9.3708, "2021": 4.9851, "2022": 5.2733, "2023": 4.4091, "2024": 1.8125, "2025": 1.1275}` · verdict МАРГИН-ПРИЁМКА FAIL — inner_val_mean_ge_3, next_pbo_le_02, next_kf_in_45, next_month_block_p_le_005, next_concentration_ok · решение CONTINUE_StageB
