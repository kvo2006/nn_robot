# surge-c0-ensemble-20261228 — C0 L2-ансамбль G_B1+G_gbdt70+G_n1 (T-20261228-109/C0)

payload `23bf93ca…` | selected ['gbdt70', 'n1', 'B1'] | selected_all True | n_finite 1117419 | n_test_read 0

## Декорреляция (train-only, |rank-corr| <= 0.70, MAPLE)
- `{"gbdt70~n1": {"rho": 0.437285, "abs_rho": 0.437285}, "gbdt70~B1": {"rho": 0.449935, "abs_rho": 0.449935}, "n1~B1": {"rho": 0.240513, "abs_rho": 0.240513}}` · n_train_cells 498279

## Ворота C0 (кирпич)
- `{"gate_mean_ens_gt_max": false, "mean_ens": 0.384, "mean_max_comp": 1.948, "gate_delta_ci_lb_gt_0": false, "delta_ci_lb": -2.432, "delta_ci_note": "month-block bootstrap B=2000 seed=20261228 на попарной разнице месяц-серий", "gate_pbo_le_02": false, "pbo": 0.4286, "gate_placebo_n_ge_100": true, "placebo_n": 128, "gate_cost_le_027": false, "cost_drag_pct": 0.448}`
- C0 gate_pass: **False**

## Ансамбль (батарея frozen, судья v5)
- книга `{"n": 1047, "ev_gross_bp": 22.6, "ev_net14_bp": 8.1, "se_bp": 11.81, "nw_free": 3.64, "trades_per_month": 14.54, "mean_pct": 0.384, "std_pct": 3.013, "p5_pct": -2.49, "worst_pct": -3.42, "maxdd_pct": -23.07, "cost_drag_pct": 0.448, "exit_mix": {"time": 558, "sl": 373, "dstop": 81, "tp": 35}}`
- deployment `{"k": 4, "q": 0.85, "k_f": 3, "k_mode": 3, "k_f_in_45": false, "fallback_rule": "k_f if in {4,5} else 4 (k=3 excluded from trading)"}` · CI LB -0.187 · placebo p 0.0 (n=128) · PBO 0.4286
- verdict: МАРГИН-ПРИЁМКА FAIL — gate_mean_ge_3, gate_p5_ge_m3, gate_worst_ge_m3, gate_maxdd_ge_m10, gate_ci_lb_gt_0, inner_worst_ge_m2p5, inner_cost_le_027, inner_val_mean_ge_3, inner_by_year_5of7, next_pbo_le_02, next_kf_in_45, next_month_block_p_le_005, next_concentration_ok, next_stress20_mean_ge_27

## Компоненты (референс книги)
- `{"gbdt70": {"book": {"n": 1716, "ev_gross_bp": 45.1, "ev_net14_bp": 30.6, "se_bp": 9.1, "nw_free": 5.96, "trades_per_month": 23.83, "mean_pct": 1.948, "std_pct": 3.579, "p5_pct": -2.22, "worst_pct": -2.51, "maxdd_pct": -8.27, "cost_drag_pct": 0.647, "exit_mix": {"time": 1060, "sl": 542, "tp": 57, "dstop": 57}}, "ci_lb": 1.331, "placebo_p": 0.0, "pbo": 0.3, "n_test_read": 0}, "n1": {"book": {"n": 1124, "ev_gross_bp": 16.8, "ev_net14_bp": 2.3, "se_bp": 11.28, "nw_free": 3.9, "trades_per_month": 15.61, "mean_pct": -0.086, "std_pct": 2.567, "p5_pct": -2.74, "worst_pct": -3.4, "maxdd_pct": -19.63, "cost_drag_pct": 0.512, "exit_mix": {"time": 641, "sl": 380, "dstop": 78, "tp": 25}}, "ci_lb": -0.577, "placebo_p": 0.2109375, "pbo": 0.5143, "n_test_read": 0}, "B1": {"book": {"n": 1028, "ev_gross_bp": 5.3, "ev_net14_bp": -9.2, "se_bp": 13.5, "nw_free": 2.86, "trades_per_month": 14.28, "mean_pct": 0.138, "std_pct": 2.943, "p5_pct": -2.46, "worst_pct": -3.26, "maxdd_pct": -21.7, "cost_drag_pct": 0.301, "exit_mix": {"time": 482, "sl": 452, "dstop": 62, "tp": 32}}, "ci_lb": -0.382, "placebo_p": 0.078125, "pbo": 0.4714, "n_test_read": 0}}`

## Аудит
- n_test_read: 0 · rerun `{"base": "reports\\surge-c0-ensemble-20261228", "max_dG": 0.0, "payload_matches": true, "battery_payload_matches": true}`

> test не читается (ADR-0044). Канон==RERUN байт-в-байт (payload + G).
