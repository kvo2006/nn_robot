# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\trend_ret_8_r1_ridge_a10.S.npz` (key-форма, sha `c63fcfc794ab…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `4d03433d09…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.159 %/мес · r_w 27.0 бп · T 1.204 · c 13.79 бп · Ω 6.48 % · maxDD -16.98 · n 481**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.159 | -2.51 | -2.95 | -16.98 | 481 | 1.204 | 0.166 | 13.79 | 27.0 | 6.48 | 2.981 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 39 | 8 | -0.417 | 0.702 | -45.57 | 4.1 |
| 2020 | 162 | 12 | -0.904 | 2.48 | -22.67 | -26.7 |
| 2021 | 190 | 12 | 1.294 | 2.752 | 60.81 | 29.2 |
| 2022 | 25 | 12 | -0.122 | 0.388 | -17.63 | 63.4 |
| 2023 | 50 | 12 | 0.067 | 0.88 | 21.37 | 31.0 |
| 2024 | 11 | 12 | 0.614 | 0.172 | 369.74 | 319.0 |
| 2025 | 4 | 4 | 0.849 | 0.25 | 352.6 | 303.4 |
| ALL | 481 | 72 | 0.159 | 1.204 | 27.0 | 19.2 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **2.981 бп/сделку** · n_bets 27325 · hit 0.4749 · prec@k 0.3075
- по-годовая `{"2019": 20.0, "2020": -0.0, "2021": 30.0, "2022": -40.0, "2023": 20.0, "2024": 0.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 914, "ic_spearman_mean": 0.0175, "ic_spearman_se": 0.008, "n_slots_auc": 896, "auc_dir_mean": 0.5085, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.003769, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\trend_ret_8_r1_ridge_a10.S.npz --out reports\g5-target-20261230-scores\trend_ret_8_r1_ridge_a10-20261230

