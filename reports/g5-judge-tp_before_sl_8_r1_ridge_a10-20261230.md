# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\tp_before_sl_8_r1_ridge_a10.S.npz` (key-форма, sha `b533826cd012…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `66664c2987…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.094 %/мес · r_w 19.68 бп · T 1.819 · c 14.51 бп · Ω 4.72 % · maxDD -20.51 · n 716**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.094 | -2.49 | -2.89 | -20.51 | 716 | 1.819 | 0.264 | 14.51 | 19.68 | 4.72 | 7.185 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 27 | 8 | -0.206 | 0.527 | -24.48 | -44.0 |
| 2020 | 103 | 12 | -0.574 | 1.347 | -28.06 | -34.5 |
| 2021 | 67 | 12 | -0.613 | 0.902 | -53.41 | -55.3 |
| 2022 | 130 | 12 | -0.007 | 1.649 | 14.11 | 10.9 |
| 2023 | 174 | 12 | -0.145 | 2.762 | 9.27 | -6.6 |
| 2024 | 160 | 12 | 1.837 | 2.801 | 80.11 | 50.7 |
| 2025 | 55 | 4 | 0.609 | 3.304 | 32.95 | 23.4 |
| ALL | 716 | 72 | 0.094 | 1.819 | 19.68 | 1.7 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **7.185 бп/сделку** · n_bets 24596 · hit 0.4718 · prec@k 0.2632
- по-годовая `{"2019": 40.0, "2020": 10.0, "2021": 40.0, "2022": -20.0, "2023": 10.0, "2024": 20.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 2357, "ic_spearman_mean": -0.0052, "ic_spearman_se": 0.0054, "n_slots_auc": 2262, "auc_dir_mean": 0.5039, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.077391, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\tp_before_sl_8_r1_ridge_a10.S.npz --out reports\g5-target-20261230-scores\tp_before_sl_8_r1_ridge_a10-20261230

