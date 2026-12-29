# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\rank_pct_h8_r1_ridge_a10.S.npz` (key-форма, sha `291389f32321…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `c20a34cfde…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.21 %/мес · r_w 6.36 бп · T 2.721 · c 14.07 бп · Ω 1.53 % · maxDD -36.58 · n 815**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.21 | -2.47 | -3.45 | -36.58 | 815 | 2.721 | 0.383 | 14.07 | 6.36 | 1.53 | -2.86 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 23 | 8 | -0.493 | 0.589 | -69.72 | -61.4 |
| 2020 | 106 | 12 | -1.122 | 1.595 | -56.31 | -66.0 |
| 2021 | 32 | 12 | 0.031 | 0.567 | 19.61 | 12.3 |
| 2022 | 153 | 12 | -0.473 | 2.809 | -2.76 | 17.7 |
| 2023 | 154 | 12 | -1.592 | 3.047 | -38.18 | -39.9 |
| 2024 | 258 | 12 | 1.64 | 5.951 | 41.63 | 45.2 |
| 2025 | 89 | 4 | 1.76 | 5.898 | 43.91 | 46.2 |
| ALL | 815 | 72 | -0.21 | 2.721 | 6.36 | 5.3 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-2.86 бп/сделку** · n_bets 61206 · hit 0.4951 · prec@k 0.2872
- по-годовая `{"2019": -10.0, "2020": -10.0, "2021": 0.0, "2022": 10.0, "2023": -0.0, "2024": -0.0, "2025": -0.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 2630, "ic_spearman_mean": 0.072, "ic_spearman_se": 0.0048, "n_slots_auc": 2438, "auc_dir_mean": 0.539, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.023675, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\rank_pct_h8_r1_ridge_a10.S.npz --out reports\g5-target-20261230-scores\rank_pct_h8_r1_ridge_a10-20261230

