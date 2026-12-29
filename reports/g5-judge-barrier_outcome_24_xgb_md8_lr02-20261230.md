# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\barrier_outcome_24_xgb_md8_lr02.S.npz` (key-форма, sha `484c3f702c12…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `4a660f6fde…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.184 %/мес · r_w 24.33 бп · T 1.875 · c 14.51 бп · Ω 5.83 % · maxDD -18.49 · n 605**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.184 | -2.75 | -5.43 | -18.49 | 605 | 1.875 | 0.272 | 14.51 | 24.33 | 5.83 | -11.663 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 0 | 8 | 0.0 | 0.0 | None | None |
| 2020 | 75 | 12 | -0.057 | 1.502 | 10.73 | 22.5 |
| 2021 | 175 | 12 | 0.728 | 3.341 | 36.28 | 55.1 |
| 2022 | 32 | 12 | 0.363 | 0.53 | 82.93 | -22.1 |
| 2023 | 169 | 12 | -0.002 | 3.008 | 14.44 | 8.7 |
| 2024 | 122 | 12 | 0.08 | 2.3 | 17.99 | 12.7 |
| 2025 | 32 | 4 | -0.022 | 1.7 | 13.24 | -4.5 |
| ALL | 605 | 72 | 0.184 | 1.875 | 24.33 | 22.3 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-11.663 бп/сделку** · n_bets 45120 · hit 0.4522 · prec@k 0.3379
- по-годовая `{"2019": -50.0, "2020": -10.0, "2021": -30.0, "2022": -0.0, "2023": -10.0, "2024": -0.0, "2025": 0.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 334, "ic_spearman_mean": 0.0345, "ic_spearman_se": 0.0155, "n_slots_auc": 323, "auc_dir_mean": 0.5175, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.14742, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\barrier_outcome_24_xgb_md8_lr02.S.npz --out reports\g5-target-20261230-scores\barrier_outcome_24_xgb_md8_lr02-20261230

