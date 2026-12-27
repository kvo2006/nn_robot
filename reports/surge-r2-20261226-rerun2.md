# surge-r2-20261226 — статистическая валидность политики judge v5 (T-20261226-97)

- payload_sha256: `ba023b4356ece7ffa287378cdfbe13cb28d555fbd1d10fad9115decbb30c7acd` · elapsed_s: 13019.5 · n_test_read: 0

## Рабочая политика (ФИКС из R1)
- per_fold_configs: k5/none/dec0.55/floor-0.025/ksl1.5, k5/none/dec0.55/floor-0.025/ksl3.0, k5/none/dec0.55/floor-0.025/ksl3.0, k5/h11/dec0.55/floor-0.02/ksl2.0, k5/h11/dec0.55/floor-0.02/ksl2.0, k5/h11/dec0.65/floor-0.02/ksl2.0, k5/h11/dec0.65/floor-0.02/ksl2.0
- modal_config: k5/h11/dec0.55/floor-0.02/ksl2.0
- R1-консистентность: val {'val_mean_matches_r1': True, 'val_metrics': {'mean_pct': 4.819, 'worst_pct': -3.02, 'maxdd_pct': -9.15, 'months': 19}, 'r1_val_expected': {'mean_pct': 4.819, 'worst_pct': -3.02, 'dd': -9.15, 'months': 19}, 'by_year_matches_r1': True}

## G2
- `{"ci_ok": true, "placebo_ok": true, "fdr_ok": true, "pbo_ok": false, "pass": false}`

## CI (OOF-pool)
- `{"lb": 2.353, "mean": 4.139, "months": 49, "B": 1000, "seed": 20261225, "ub95": 6.154}`

## CI val (модальный конфиг)
- `{"lb": 0.324, "mean": 5.739, "months": 19, "B": 1000, "seed": 20261225, "ub95": 11.799}`

## Placebo
- `{"n": 128, "p_value": 0.0, "mean_fact": 4.139, "mean_max_placebo": 0.357, "mean_max_placebo_pct_of_fact": 8.6, "p_le_005": true, "seed": 20261225, "n_above": 0}`

## FDR (BH, 36 политик)
- `{"grid_spec_36": {"k": [5, 8, 20], "dec": [null, 0.55, 0.65, 0.7], "floor": [null, -0.02, -0.025], "mask": "none", "k_sl": 2.0, "n": 36}, "n_p_values": 36, "p_values": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "significant": 36, "significant_policies": ["k5/none/dec0.55/floor-0.025/ksl2.0", "k5/none/dec0.55/floor-0.02/ksl2.0", "k5/none/dec0.55/floorNone/ksl2.0", "k5/none/dec0.65/floor-0.025/ksl2.0", "k5/none/dec0.65/floor-0.02/ksl2.0", "k5/none/dec0.65/floorNone/ksl2.0", "k5/none/dec0.7/floor-0.025/ksl2.0", "k5/none/dec0.7/floor-0.02/ksl2.0", "k5/none/dec0.7/floorNone/ksl2.0", "k5/none/decNone/floor-0.025/ksl2.0", "k5/none/decNone/floor-0.02/ksl2.0", "k5/none/decNone/floorNone/ksl2.0", "k8/none/dec0.55/floor-0.025/ksl2.0", "k8/none/dec0.55/floor-0.02/ksl2.0", "k8/none/dec0.55/floorNone/ksl2.0", "k8/none/dec0.65/floor-0.025/ksl2.0", "k8/none/dec0.65/floor-0.02/ksl2.0", "k8/none/dec0.65/floorNone/ksl2.0", "k8/none/dec0.7/floor-0.025/ksl2.0", "k8/none/dec0.7/floor-0.02/ksl2.0", "k8/none/dec0.7/floorNone/ksl2.0", "k8/none/decNone/floor-0.025/ksl2.0", "k8/none/decNone/floor-0.02/ksl2.0", "k8/none/decNone/floorNone/ksl2.0", "k20/none/dec0.55/floor-0.025/ksl2.0", "k20/none/dec0.55/floor-0.02/ksl2.0", "k20/none/dec0.55/floorNone/ksl2.0", "k20/none/dec0.65/floor-0.025/ksl2.0", "k20/none/dec0.65/floor-0.02/ksl2.0", "k20/none/dec0.65/floorNone/ksl2.0", "k20/none/dec0.7/floor-0.025/ksl2.0", "k20/none/dec0.7/floor-0.02/ksl2.0", "k20/none/dec0.7/floorNone/ksl2.0", "k20/none/decNone/floor-0.025/ksl2.0", "k20/none/decNone/floor-0.02/ksl2.0", "k20/none/decNone/floorNone/ksl2.0"], "q_bh_min": 0.0, "pass_le_010": true, "fdr_placebo_n": 100, "deviation_note": "fdr_placebo_n=100 (>= 100, гейт плана не нарушен; TRIALS упоминает 128) — задокументированное отступление по бюджеты CPU"}`

## PBO/CPCV
- `{"n_groups": 16, "n_pairs": 12870, "group_sizes": [4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3], "pbo": 0.2629, "cp_cv": 0.0039}`

## by_year
- OOF-pool:
  `{"years": {"2019": {"mean": -1.054, "months": 5}, "2020": {"mean": 5.626, "months": 12}, "2021": {"mean": 8.749, "months": 12}, "2022": {"mean": 2.184, "months": 12}, "2023": {"mean": 1.168, "months": 8}, "2024": {"mean": null, "months": 0}, "2025": {"mean": null, "months": 0}}, "n_years_available": 5, "n_positive": 4, "pass_5of5_present": false, "note": "OOF-pool покрывает только train-годы (2019..2023); 2024/2025 в OOF-pool отсутствуют — 2025 отдельной строкой по reference-модальному конфигу."}`
- reference модальный:
  `{"config": "k5/h11/dec0.55/floor-0.02/ksl2.0", "years": {"2019": {"mean": 0.757, "months": 8}, "2020": {"mean": 6.959, "months": 12}, "2021": {"mean": 5.644, "months": 12}, "2022": {"mean": 2.159, "months": 12}, "2023": {"mean": 2.424, "months": 12}, "2024": {"mean": 1.946, "months": 12}, "2025": {"mean": 1.227, "months": 4}}, "n_positive": 7, "pass_5of7": true, "pass_2025": true}`

## stress10 (10 бп RT)
- `{"mean": 6.248, "p5": -2.84, "worst": -5.19, "dd": -7.89, "months": 49, "missed": 0.0002, "missed_le_1pct": true, "cost_drag": 0.837, "cost_drag_le_0_30": false, "n_trades": 1226, "n_ge_100": true, "cost_bp_per_side": 5.0, "cost_bp_rt": 10.0}`

## segments
- train: `{"mean": 3.779, "worst": -3.15, "dd": -12.04, "months": 52}`
- val: `{"mean": 5.739, "worst": -17.56, "dd": -25.43, "months": 19}`

## baseline OOF-pool
- `{"mean": 4.139, "p5": -2.78, "worst": -3.22, "dd": -12.69, "months": 49}`

## parity_control
- ok=True `{"ok": true, "n": 3115, "evg_bp": 64.4, "mean": 2.376, "p5": -3.69, "worst": -4.19, "dd": -11.21}`
