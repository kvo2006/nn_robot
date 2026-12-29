# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\_ver_a1_g5t-scores\barrier_outcome_24_r1_ridge_a1.S.npz` (key-форма, sha `33297ad959a3…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `56a00a3c77…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.562 %/мес · r_w -9.73 бп · T 2.282 · c 14.9 бп · Ω -2.33 % · maxDD -37.39 · n 744**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.562 | -2.74 | -4.69 | -37.39 | 744 | 2.282 | 0.34 | 14.9 | -9.73 | -2.33 | -12.706 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 40 | 8 | 0.33 | 1.197 | 42.51 | 29.9 |
| 2020 | 169 | 12 | -0.917 | 3.295 | -12.93 | -14.1 |
| 2021 | 193 | 12 | -1.247 | 3.552 | -20.21 | -8.8 |
| 2022 | 24 | 12 | -0.034 | 0.402 | 6.44 | -37.5 |
| 2023 | 113 | 12 | 0.209 | 1.839 | 26.27 | -7.1 |
| 2024 | 138 | 12 | -0.911 | 2.616 | -19.94 | -10.9 |
| 2025 | 67 | 4 | -2.083 | 3.576 | -43.36 | -40.7 |
| ALL | 744 | 72 | -0.562 | 2.282 | -9.73 | -11.9 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-12.706 бп/сделку** · n_bets 57605 · hit 0.451 · prec@k 0.3477
- по-годовая `{"2019": -10.0, "2020": -10.0, "2021": -20.0, "2022": -10.0, "2023": -20.0, "2024": -0.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 59, "ic_spearman_mean": 0.0373, "ic_spearman_se": 0.0376, "n_slots_auc": 50, "auc_dir_mean": 0.4996, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.138974, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\_ver_a1_g5t-scores\barrier_outcome_24_r1_ridge_a1.S.npz --out reports\_ver_a1_g5t-scores\barrier_outcome_24_r1_ridge_a1-20261230

