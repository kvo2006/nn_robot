# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\barrier_outcome_8_r1_ridge_a1.S.npz` (key-форма, sha `cc47a4ef601d…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `e27a8c6d89…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.2 %/мес · r_w 5.34 бп · T 2.265 · c 14.17 бп · Ω 1.28 % · maxDD -33.59 · n 790**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.2 | -2.56 | -2.96 | -33.59 | 790 | 2.265 | 0.321 | 14.17 | 5.34 | 1.28 | -13.36 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 4 | 8 | 0.131 | 0.117 | 126.43 | 76.4 |
| 2020 | 67 | 12 | 0.51 | 1.267 | 54.46 | 38.5 |
| 2021 | 168 | 12 | -0.56 | 2.809 | -5.75 | 11.4 |
| 2022 | 125 | 12 | -1.543 | 2.0 | -62.97 | -41.4 |
| 2023 | 175 | 12 | -0.297 | 3.043 | 4.43 | 2.7 |
| 2024 | 184 | 12 | 1.079 | 3.221 | 47.66 | 27.6 |
| 2025 | 67 | 4 | -1.433 | 3.506 | -26.69 | -3.4 |
| ALL | 790 | 72 | -0.2 | 2.265 | 5.34 | 6.3 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-13.36 бп/сделку** · n_bets 57513 · hit 0.4479 · prec@k 0.3458
- по-годовая `{"2019": -0.0, "2020": -20.0, "2021": -30.0, "2022": -0.0, "2023": -20.0, "2024": -0.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 50, "ic_spearman_mean": 0.037, "ic_spearman_se": 0.0378, "n_slots_auc": 46, "auc_dir_mean": 0.5036, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.244511, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\barrier_outcome_8_r1_ridge_a1.S.npz --out reports\g5-target-20261230-scores\barrier_outcome_8_r1_ridge_a1-20261230

