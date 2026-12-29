# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\rank_pct_h24_r1_ridge_a10.S.npz` (key-форма, sha `11a57701571c…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `4b4c2a24d6…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.081 %/мес · r_w 17.88 бп · T 2.668 · c 14.84 бп · Ω 4.29 % · maxDD -14.0 · n 866**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.081 | -2.21 | -3.01 | -14.0 | 866 | 2.668 | 0.396 | 14.84 | 17.88 | 4.29 | -4.068 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 71 | 8 | 0.36 | 1.735 | 35.61 | 36.0 |
| 2020 | 176 | 12 | -0.607 | 2.79 | -6.91 | -15.3 |
| 2021 | 91 | 12 | 0.51 | 1.449 | 50.05 | 79.6 |
| 2022 | 135 | 12 | 0.481 | 2.48 | 34.26 | 44.2 |
| 2023 | 53 | 12 | -0.406 | 1.085 | -22.55 | -17.8 |
| 2024 | 298 | 12 | 0.718 | 6.128 | 26.56 | 31.2 |
| 2025 | 42 | 4 | -1.348 | 2.754 | -34.11 | -24.7 |
| ALL | 866 | 72 | 0.081 | 2.668 | 17.88 | 23.5 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-4.068 бп/сделку** · n_bets 55923 · hit 0.4898 · prec@k 0.2827
- по-годовая `{"2019": -0.0, "2020": -10.0, "2021": 0.0, "2022": -0.0, "2023": 0.0, "2024": -0.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 1570, "ic_spearman_mean": 0.0445, "ic_spearman_se": 0.0065, "n_slots_auc": 1485, "auc_dir_mean": 0.5238, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.027405, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\rank_pct_h24_r1_ridge_a10.S.npz --out reports\g5-target-20261230-scores\rank_pct_h24_r1_ridge_a10-20261230

