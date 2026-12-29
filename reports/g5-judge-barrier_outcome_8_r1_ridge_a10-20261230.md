# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\barrier_outcome_8_r1_ridge_a10.S.npz` (key-форма, sha `4455249ecdb2…`, shape [20087, 153], n_finite 1129180, CS mean 0.0) · payload `ebc344fd08…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.223 %/мес · r_w 4.24 бп · T 2.243 · c 14.18 бп · Ω 1.02 % · maxDD -31.76 · n 789**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.223 | -2.57 | -2.95 | -31.76 | 789 | 2.243 | 0.318 | 14.18 | 4.24 | 1.02 | -13.57 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 4 | 8 | 0.131 | 0.117 | 126.43 | 76.4 |
| 2020 | 70 | 12 | 0.589 | 1.28 | 60.16 | 36.7 |
| 2021 | 168 | 12 | -0.689 | 2.747 | -10.91 | 12.8 |
| 2022 | 129 | 12 | -1.146 | 2.0 | -43.15 | -26.8 |
| 2023 | 177 | 12 | -0.398 | 3.088 | 1.29 | -2.0 |
| 2024 | 174 | 12 | 0.7 | 3.096 | 36.77 | 22.9 |
| 2025 | 67 | 4 | -1.433 | 3.506 | -26.69 | -3.4 |
| ALL | 789 | 72 | -0.223 | 2.243 | 4.24 | 6.3 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-13.57 бп/сделку** · n_bets 57653 · hit 0.4482 · prec@k 0.3466
- по-годовая `{"2019": -10.0, "2020": -20.0, "2021": -30.0, "2022": -0.0, "2023": -20.0, "2024": -0.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 50, "ic_spearman_mean": 0.0356, "ic_spearman_se": 0.0382, "n_slots_auc": 46, "auc_dir_mean": 0.5037, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.244115, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\barrier_outcome_8_r1_ridge_a10.S.npz --out reports\g5-target-20261230-scores\barrier_outcome_8_r1_ridge_a10-20261230

