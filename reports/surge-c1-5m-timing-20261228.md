# surge-c1-5m-timing-20261228 — C1 5m-тайминг входа (T-20261228-110/C1)

payload `d6ce4881` · smoke False · cfg_dep {'k': 4, 'q': 0.85, 'dec': 0.65, 'floor': -0.02, 'mask': 'both', 'k_sl': 2.0} · gate_pass **False**

- `{"best5m_variant": "T10", "gate_mean_best5m_gt_e7": false, "mean_best5m": 1.835, "mean_e7": 1.948, "gate_delta_ci_lb_gt_0": false, "delta_ci_lb": -0.505, "delta_ci_note": "парный месяц-блок bootstrap B=2000 seed=20261228 q=0.05", "gate_pbo_le_02": true, "pbo_best5m": 0.1286, "gate_placebo_p_le_005": false, "placebo_p_best5m": 0.5938, "placebo_n": 128, "gate_cost_ok": false, "cost_best5m": 0.653, "cost_e7": 0.647, "gate_n_trades_ge_100": true, "n_trades_best5m": 1700, "n_trades_e7": 1716, "n_missed_best5m": 1, "n_attempts_best5m": 1723, "gate_pass": false}`
- parity `{"parity_d_mean": 0.0, "parity_gate": true, "e7_reduced_mean": 1.948, "e7_battery_mean": 1.948, "e7_battery_ci_lb": 1.331, "n_test_read": 0}`

## Варианты (книги reduced, судья v5 frozen, только ep различается)
- `{"E7": {"book": {"n": 1716, "ev_gross_bp": 45.1, "ev_net14_bp": 30.6, "se_bp": 9.1, "nw_free": 5.96, "trades_per_month": 23.83, "mean_pct": 1.948, "std_pct": 3.579, "p5_pct": -2.22, "worst_pct": -2.51, "maxdd_pct": -8.27, "cost_drag_pct": 0.647, "exit_mix": {"time": 1060, "sl": 542, "tp": 57, "dstop": 57}}, "ci_lb": 1.331, "mbp_p": 0.8359, "pbo": 0.3, "n": 1716}, "T10": {"book": {"n": 1700, "ev_gross_bp": 39.1, "ev_net14_bp": 24.6, "se_bp": 8.95, "nw_free": 5.9, "trades_per_month": 23.61, "mean_pct": 1.835, "std_pct": 3.476, "p5_pct": -2.19, "worst_pct": -2.72, "maxdd_pct": -10.47, "cost_drag_pct": 0.653, "exit_mix": {"time": 1039, "sl": 559, "tp": 56, "dstop": 46}}, "ci_lb": 1.226, "mbp_p": 0.5938, "pbo": 0.1286, "n": 1700}, "C15": {"book": {"n": 1285, "ev_gross_bp": 12.1, "ev_net14_bp": -2.4, "se_bp": 9.24, "nw_free": 4.46, "trades_per_month": 17.85, "mean_pct": 0.411, "std_pct": 3.534, "p5_pct": -2.48, "worst_pct": -2.73, "maxdd_pct": -20.0, "cost_drag_pct": 0.493, "exit_mix": {"time": 714, "sl": 469, "dstop": 65, "tp": 37}}, "ci_lb": -0.233, "mbp_p": 0.0703, "pbo": 0.5286, "n": 1285}}`

## Канон==RERUN: `{"base": "D:\\Projects\\nn_robot\\reports\\surge-c1-5m-timing-20261228", "payload_matches": true}`

> test не читается (ADR-0044). Судья v5 frozen; меняется только ep входа. C1 = малый кирпич очереди дальних: ворота по AMEND-C1.
