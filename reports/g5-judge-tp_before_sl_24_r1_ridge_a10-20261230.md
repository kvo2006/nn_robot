# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\tp_before_sl_24_r1_ridge_a10.S.npz` (key-форма, sha `c12e02a67610…`, shape [20087, 153], n_finite 1129180, CS mean 0.0) · payload `ad08af3757…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.225 %/мес · r_w 2.75 бп · T 1.967 · c 14.18 бп · Ω 0.66 % · maxDD -25.5 · n 669**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.225 | -2.59 | -3.64 | -25.5 | 669 | 1.967 | 0.279 | 14.18 | 2.75 | 0.66 | -0.067 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 21 | 8 | -0.168 | 0.644 | -11.88 | -19.9 |
| 2020 | 119 | 12 | -0.877 | 1.954 | -30.68 | -23.1 |
| 2021 | 68 | 12 | 0.449 | 0.956 | 61.21 | 43.1 |
| 2022 | 80 | 12 | -0.293 | 1.27 | -8.89 | -5.0 |
| 2023 | 134 | 12 | -0.671 | 2.395 | -13.81 | -0.3 |
| 2024 | 201 | 12 | 0.033 | 3.89 | 15.04 | 3.7 |
| 2025 | 46 | 4 | 0.361 | 2.722 | 27.44 | 9.9 |
| ALL | 669 | 72 | -0.225 | 1.967 | 2.75 | 0.8 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-0.067 бп/сделку** · n_bets 34438 · hit 0.4408 · prec@k 0.2927
- по-годовая `{"2019": 30.0, "2020": -0.0, "2021": 40.0, "2022": -10.0, "2023": -10.0, "2024": -10.0, "2025": -20.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 702, "ic_spearman_mean": -0.0117, "ic_spearman_se": 0.0095, "n_slots_auc": 669, "auc_dir_mean": 0.4988, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.091085, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\tp_before_sl_24_r1_ridge_a10.S.npz --out reports\g5-target-20261230-scores\tp_before_sl_24_r1_ridge_a10-20261230

