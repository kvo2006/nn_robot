# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\trend_ret_8_xgb_md8_lr02.S.npz` (key-форма, sha `24d3a83b0d00…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `ca27737569…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.548 %/мес · r_w 41.94 бп · T 1.986 · c 14.35 бп · Ω 10.06 % · maxDD -17.48 · n 681**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.548 | -2.58 | -2.87 | -17.48 | 681 | 1.986 | 0.285 | 14.35 | 41.94 | 10.06 | -0.106 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 8 | 8 | 0.178 | 0.207 | 100.39 | 194.3 |
| 2020 | 107 | 12 | -0.504 | 1.877 | -12.51 | -15.7 |
| 2021 | 253 | 12 | 3.794 | 4.468 | 99.28 | 106.9 |
| 2022 | 8 | 12 | -0.217 | 0.118 | -170.26 | -168.7 |
| 2023 | 167 | 12 | -0.294 | 2.824 | 3.95 | -4.8 |
| 2024 | 134 | 12 | 0.476 | 2.415 | 34.05 | 20.9 |
| 2025 | 4 | 4 | -0.264 | 0.234 | -98.16 | -93.9 |
| ALL | 681 | 72 | 0.548 | 1.986 | 41.94 | 39.9 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-0.106 бп/сделку** · n_bets 27800 · hit 0.4629 · prec@k 0.2977
- по-годовая `{"2019": 100.0, "2020": 0.0, "2021": 30.0, "2022": -120.0, "2023": 0.0, "2024": -10.0, "2025": -40.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 1605, "ic_spearman_mean": 0.0046, "ic_spearman_se": 0.0054, "n_slots_auc": 1554, "auc_dir_mean": 0.5044, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.001504, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\trend_ret_8_xgb_md8_lr02.S.npz --out reports\g5-target-20261230-scores\trend_ret_8_xgb_md8_lr02-20261230

