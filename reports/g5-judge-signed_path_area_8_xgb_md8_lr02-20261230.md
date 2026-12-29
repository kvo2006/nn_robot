# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\signed_path_area_8_xgb_md8_lr02.S.npz` (key-форма, sha `fb64da564fda…`, shape [20087, 153], n_finite 1129180, CS mean 0.0) · payload `249ee8f319…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.216 %/мес · r_w 27.55 бп · T 1.67 · c 14.61 бп · Ω 6.61 % · maxDD -16.86 · n 579**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.216 | -2.51 | -4.49 | -16.86 | 579 | 1.67 | 0.244 | 14.61 | 27.55 | 6.61 | 4.696 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 0 | 8 | 0.0 | 0.0 | None | None |
| 2020 | 71 | 12 | 0.186 | 1.284 | 29.09 | 8.4 |
| 2021 | 173 | 12 | -0.077 | 2.912 | 11.95 | -0.1 |
| 2022 | 14 | 12 | -0.283 | 0.222 | -113.15 | -95.3 |
| 2023 | 154 | 12 | 0.768 | 2.667 | 43.4 | 8.8 |
| 2024 | 145 | 12 | 0.639 | 2.547 | 39.72 | 27.0 |
| 2025 | 22 | 4 | 0.182 | 1.166 | 30.22 | 26.3 |
| ALL | 579 | 72 | 0.216 | 1.67 | 27.55 | 8.8 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **4.696 бп/сделку** · n_bets 28044 · hit 0.4706 · prec@k 0.3032
- по-годовая `{"2020": -0.0, "2021": 30.0, "2022": -70.0, "2023": 0.0, "2024": -0.0, "2025": -0.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 1566, "ic_spearman_mean": 0.0119, "ic_spearman_se": 0.0055, "n_slots_auc": 1518, "auc_dir_mean": 0.5041, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.007841, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\signed_path_area_8_xgb_md8_lr02.S.npz --out reports\g5-target-20261230-scores\signed_path_area_8_xgb_md8_lr02-20261230

