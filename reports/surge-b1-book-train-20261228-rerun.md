# T-20261228-109/AMEND-B1 — Stage B GPU (gbdt) на Y_book
payload `3237ce1f…` | model gbdt | фич +cal=70 | n_sup 1192844 | val [2023-09-13 00:00:00, 2025-04-23 23:00:00] | n_test_days 0

## D_book@k (val) kill-гейт G-B1.1 → бп
| model | k | D_book | CI | n_slots |
|---|---|---|---|---|
| gbdt | 4 | 78.54 | 70.1…87.28 | 4639 |
| gbdt | 5 | 70.48 | 62.37…78.18 | 4639 |
| gbdt | 8 | 56.49 | 49.7…62.96 | 4639 |
- G-B1.1 (D_book@8 > 0 ∧ CI LB > 0): PASS

## Frozen-battery (G = B1 score)
- payload `d9b20ae80b7702d7d60a61e7618080cb90d6873585486fc4684a85d5482f23bc` · deployment `{"k": 5, "q": 0.85, "k_f": 5, "k_mode": 5, "k_f_in_45": true, "fallback_rule": "k_f if in {4,5} else 4 (k=3 excluded from trading)"}`
- book `{"n": 1028, "ev_gross_bp": 5.3, "ev_net14_bp": -9.2, "se_bp": 13.5, "nw_free": 2.86, "trades_per_month": 14.28, "mean_pct": 0.138, "std_pct": 2.943, "p5_pct": -2.46, "worst_pct": -3.26, "maxdd_pct": -21.7, "cost_drag_pct": 0.301, "exit_mix": {"time": 482, "sl": 452, "dstop": 62, "tp": 32}}`
- segments `{"train": {"months": 52, "mean_pct": 0.403, "p5_pct": -2.3, "worst_pct": -3.26, "maxdd_pct": -11.78}, "val": {"months": 19, "mean_pct": -0.57, "p5_pct": -2.84, "worst_pct": -2.89, "maxdd_pct": -20.7}}` · CI LB -0.382 · placebo p 0.078125
- by_year `{"2019": 0.0265, "2020": -0.0768, "2021": 0.9424, "2022": 1.357, "2023": -0.3214, "2024": -1.2211, "2025": 0.5845}` · verdict МАРГИН-ПРИЁМКА FAIL — gate_mean_ge_3, gate_p5_ge_m3, gate_worst_ge_m3, gate_maxdd_ge_m10, gate_ci_lb_gt_0, gate_placebo_p_le_005, inner_worst_ge_m2p5, inner_cost_le_027, inner_val_mean_ge_3, inner_by_year_5of7, next_pbo_le_02, next_month_block_p_le_005, next_concentration_ok, next_stress20_mean_ge_27
- RERUN==канoн: payload ✓, max|dS| 0.0
