# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\signed_path_area_8_r1_ridge_a10.S.npz` (key-форма, sha `ae3305f53c93…`, shape [20087, 153], n_finite 1129180, CS mean 0.0) · payload `4a328f8b3c…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.163 %/мес · r_w 2.25 бп · T 1.332 · c 14.49 бп · Ω 0.54 % · maxDD -22.61 · n 525**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.163 | -2.55 | -2.93 | -22.61 | 525 | 1.332 | 0.193 | 14.49 | 2.25 | 0.54 | 3.956 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 41 | 8 | -0.754 | 0.834 | -75.95 | -47.5 |
| 2020 | 177 | 12 | -1.232 | 2.483 | -35.11 | -20.5 |
| 2021 | 183 | 12 | 0.736 | 2.801 | 40.76 | 23.5 |
| 2022 | 38 | 12 | -0.125 | 0.601 | -6.35 | 27.6 |
| 2023 | 62 | 12 | -0.311 | 1.12 | -13.28 | -28.3 |
| 2024 | 12 | 12 | 0.119 | 0.195 | 75.88 | 170.2 |
| 2025 | 12 | 4 | 1.019 | 0.702 | 159.59 | 124.2 |
| ALL | 525 | 72 | -0.163 | 1.332 | 2.25 | 2.9 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **3.956 бп/сделку** · n_bets 27264 · hit 0.4819 · prec@k 0.3079
- по-годовая `{"2019": 20.0, "2020": -0.0, "2021": 20.0, "2022": -20.0, "2023": 20.0, "2024": -0.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 978, "ic_spearman_mean": 0.0259, "ic_spearman_se": 0.0081, "n_slots_auc": 958, "auc_dir_mean": 0.5113, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.022442, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\signed_path_area_8_r1_ridge_a10.S.npz --out reports\g5-target-20261230-scores\signed_path_area_8_r1_ridge_a10-20261230

