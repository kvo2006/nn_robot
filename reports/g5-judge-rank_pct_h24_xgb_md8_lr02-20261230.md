# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\rank_pct_h24_xgb_md8_lr02.S.npz` (key-форма, sha `08b5d6e44cd6…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `0168e08f9b…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.003 %/мес · r_w 14.72 бп · T 2.948 · c 14.62 бп · Ω 3.53 % · maxDD -21.42 · n 824**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.003 | -3.05 | -4.98 | -21.42 | 824 | 2.948 | 0.431 | 14.62 | 14.72 | 3.53 | -23.655 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 28 | 8 | 0.392 | 0.811 | 62.93 | 32.4 |
| 2020 | 121 | 12 | -0.435 | 2.635 | -1.88 | 1.1 |
| 2021 | 25 | 12 | 1.071 | 0.48 | 237.85 | 214.2 |
| 2022 | 144 | 12 | -0.179 | 3.081 | 8.8 | 15.6 |
| 2023 | 208 | 12 | -0.301 | 4.453 | 7.86 | 5.4 |
| 2024 | 222 | 12 | -0.346 | 4.833 | 7.46 | 6.8 |
| 2025 | 76 | 4 | -0.164 | 4.998 | 11.34 | 4.1 |
| ALL | 824 | 72 | 0.003 | 2.948 | 14.72 | 14.1 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-23.655 бп/сделку** · n_bets 57841 · hit 0.4726 · prec@k 0.2263
- по-годовая `{"2019": -20.0, "2020": -30.0, "2021": -50.0, "2022": -10.0, "2023": -30.0, "2024": -20.0, "2025": -20.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 4462, "ic_spearman_mean": 0.0394, "ic_spearman_se": 0.0038, "n_slots_auc": 4286, "auc_dir_mean": 0.5246, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.096772, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\rank_pct_h24_xgb_md8_lr02.S.npz --out reports\g5-target-20261230-scores\rank_pct_h24_xgb_md8_lr02-20261230

