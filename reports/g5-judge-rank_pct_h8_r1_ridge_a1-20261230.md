# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\_ver_a1_g5t-scores\rank_pct_h8_r1_ridge_a1.S.npz` (key-форма, sha `44a63b9d95b0…`, shape [20087, 153], n_finite 1129180, CS mean 0.0) · payload `719d66053b…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.22 %/мес · r_w 5.94 бп · T 2.729 · c 14.0 бп · Ω 1.42 % · maxDD -36.88 · n 816**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.22 | -2.47 | -3.45 | -36.88 | 816 | 2.729 | 0.382 | 14.0 | 5.94 | 1.42 | -2.876 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 23 | 8 | -0.525 | 0.589 | -75.15 | -67.5 |
| 2020 | 113 | 12 | -0.967 | 1.762 | -40.87 | -54.3 |
| 2021 | 28 | 12 | -0.107 | 0.477 | -8.36 | 1.6 |
| 2022 | 151 | 12 | -0.528 | 2.776 | -5.03 | 15.7 |
| 2023 | 154 | 12 | -1.592 | 3.047 | -38.26 | -39.9 |
| 2024 | 258 | 12 | 1.64 | 5.951 | 41.55 | 45.2 |
| 2025 | 89 | 4 | 1.76 | 5.898 | 43.84 | 46.2 |
| ALL | 816 | 72 | -0.22 | 2.729 | 5.94 | 5.4 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-2.876 бп/сделку** · n_bets 61271 · hit 0.495 · prec@k 0.2877
- по-годовая `{"2019": -10.0, "2020": -10.0, "2021": 0.0, "2022": 10.0, "2023": -0.0, "2024": -0.0, "2025": -0.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 2639, "ic_spearman_mean": 0.0718, "ic_spearman_se": 0.0048, "n_slots_auc": 2447, "auc_dir_mean": 0.539, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.023686, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\_ver_a1_g5t-scores\rank_pct_h8_r1_ridge_a1.S.npz --out reports\_ver_a1_g5t-scores\rank_pct_h8_r1_ridge_a1-20261230

