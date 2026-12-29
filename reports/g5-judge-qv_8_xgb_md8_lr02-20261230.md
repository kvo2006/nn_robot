# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\qv_8_xgb_md8_lr02.S.npz` (key-форма, sha `6aee6ffbedfe…`, shape [20087, 153], n_finite 1129180, CS mean 0.0) · payload `3a98dee72c…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.146 %/мес · r_w 18.38 бп · T 3.765 · c 14.5 бп · Ω 4.41 % · maxDD -17.21 · n 1061**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.146 | -2.52 | -2.99 | -17.21 | 1061 | 3.765 | 0.546 | 14.5 | 18.38 | 4.41 | 0.41 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 18 | 8 | 0.014 | 0.514 | 17.21 | 18.3 |
| 2020 | 77 | 12 | -0.84 | 1.547 | -39.83 | -33.5 |
| 2021 | 257 | 12 | 0.222 | 5.339 | 18.67 | 19.4 |
| 2022 | 139 | 12 | 0.387 | 2.836 | 28.14 | 36.3 |
| 2023 | 224 | 12 | -0.495 | 4.915 | 4.43 | 10.9 |
| 2024 | 227 | 12 | 0.78 | 5.028 | 30.02 | 20.0 |
| 2025 | 119 | 4 | 2.437 | 7.74 | 45.99 | 26.3 |
| ALL | 1061 | 72 | 0.146 | 3.765 | 18.38 | 16.9 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **0.41 бп/сделку** · n_bets 53304 · hit 0.4631 · prec@k 0.2833
- по-годовая `{"2019": 20.0, "2020": 10.0, "2021": 10.0, "2022": 10.0, "2023": -0.0, "2024": -10.0, "2025": -0.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 1601, "ic_spearman_mean": 0.0574, "ic_spearman_se": 0.0068, "n_slots_auc": 1547, "auc_dir_mean": 0.5594, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.790692, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\qv_8_xgb_md8_lr02.S.npz --out reports\g5-target-20261230-scores\qv_8_xgb_md8_lr02-20261230

