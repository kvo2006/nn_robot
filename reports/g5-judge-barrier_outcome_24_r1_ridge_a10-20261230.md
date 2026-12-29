# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\barrier_outcome_24_r1_ridge_a10.S.npz` (key-форма, sha `2860cd63259b…`, shape [20087, 153], n_finite 1129180, CS mean 0.0) · payload `e29df9af99…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.366 %/мес · r_w -0.37 бп · T 2.405 · c 14.84 бп · Ω -0.09 % · maxDD -31.29 · n 772**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.366 | -2.88 | -3.79 | -31.29 | 772 | 2.405 | 0.357 | 14.84 | -0.37 | -0.09 | -13.33 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 47 | 8 | 0.679 | 1.544 | 58.84 | 22.8 |
| 2020 | 178 | 12 | -0.54 | 3.491 | -0.64 | -11.6 |
| 2021 | 200 | 12 | -0.663 | 3.814 | -2.53 | 17.9 |
| 2022 | 31 | 12 | -0.037 | 0.491 | 7.32 | -59.2 |
| 2023 | 112 | 12 | 0.19 | 1.829 | 25.25 | -9.0 |
| 2024 | 138 | 12 | -0.91 | 2.616 | -19.96 | -10.8 |
| 2025 | 66 | 4 | -2.073 | 3.485 | -44.63 | -45.6 |
| ALL | 772 | 72 | -0.366 | 2.405 | -0.37 | -6.2 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-13.33 бп/сделку** · n_bets 57535 · hit 0.45 · prec@k 0.3463
- по-годовая `{"2019": -10.0, "2020": -10.0, "2021": -20.0, "2022": -10.0, "2023": -20.0, "2024": -0.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 60, "ic_spearman_mean": 0.0546, "ic_spearman_se": 0.0369, "n_slots_auc": 51, "auc_dir_mean": 0.5026, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.138652, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\barrier_outcome_24_r1_ridge_a10.S.npz --out reports\g5-target-20261230-scores\barrier_outcome_24_r1_ridge_a10-20261230

