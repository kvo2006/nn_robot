# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\_ver_a1_g5t-scores\trend_ret_8_r1_ridge_a1.S.npz` (key-форма, sha `85152ca2b26e…`, shape [20087, 153], n_finite 1129180, CS mean 0.0) · payload `217573e35d…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.011 %/мес · r_w 15.12 бп · T 1.158 · c 14.17 бп · Ω 3.63 % · maxDD -21.72 · n 460**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.011 | -2.52 | -3.13 | -21.72 | 460 | 1.158 | 0.164 | 14.17 | 15.12 | 3.63 | 2.756 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 41 | 8 | -0.417 | 0.754 | -41.1 | 0.8 |
| 2020 | 141 | 12 | -1.314 | 2.197 | -45.66 | -50.0 |
| 2021 | 181 | 12 | 0.984 | 2.623 | 51.69 | 18.1 |
| 2022 | 32 | 12 | -0.206 | 0.474 | -29.28 | 31.1 |
| 2023 | 50 | 12 | -0.015 | 0.893 | 12.47 | 20.6 |
| 2024 | 11 | 12 | 0.614 | 0.172 | 370.12 | 319.0 |
| 2025 | 4 | 4 | 0.849 | 0.25 | 352.98 | 303.4 |
| ALL | 460 | 72 | 0.011 | 1.158 | 15.12 | 6.5 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **2.756 бп/сделку** · n_bets 27640 · hit 0.4739 · prec@k 0.3081
- по-годовая `{"2019": 10.0, "2020": -0.0, "2021": 30.0, "2022": -40.0, "2023": 20.0, "2024": 0.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 891, "ic_spearman_mean": 0.0203, "ic_spearman_se": 0.0081, "n_slots_auc": 872, "auc_dir_mean": 0.5091, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.003757, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\_ver_a1_g5t-scores\trend_ret_8_r1_ridge_a1.S.npz --out reports\_ver_a1_g5t-scores\trend_ret_8_r1_ridge_a1-20261230

