# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\rank_pct_h24_r1_el_09.S.npz` (key-форма, sha `3485f730aaeb…`, shape [20087, 153], n_finite 1129180, CS mean 0.0) · payload `7b1a6909db…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.073 %/мес · r_w 17.54 бп · T 2.737 · c 14.87 бп · Ω 4.21 % · maxDD -15.58 · n 880**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.073 | -2.24 | -2.64 | -15.58 | 880 | 2.737 | 0.407 | 14.87 | 17.54 | 4.21 | -4.054 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 58 | 8 | 0.535 | 1.426 | 52.42 | 19.1 |
| 2020 | 174 | 12 | -1.053 | 2.734 | -23.63 | -20.1 |
| 2021 | 79 | 12 | 0.479 | 1.248 | 53.28 | 91.8 |
| 2022 | 163 | 12 | 0.668 | 3.074 | 36.61 | 37.2 |
| 2023 | 49 | 12 | -0.345 | 0.988 | -20.04 | -23.5 |
| 2024 | 261 | 12 | 0.149 | 5.44 | 17.61 | 22.9 |
| 2025 | 96 | 4 | 0.546 | 5.966 | 24.03 | 19.7 |
| ALL | 880 | 72 | 0.073 | 2.737 | 17.54 | 20.1 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **-4.054 бп/сделку** · n_bets 56003 · hit 0.4896 · prec@k 0.2823
- по-годовая `{"2019": -0.0, "2020": -10.0, "2021": 0.0, "2022": -0.0, "2023": 0.0, "2024": -0.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 1585, "ic_spearman_mean": 0.0427, "ic_spearman_se": 0.0064, "n_slots_auc": 1500, "auc_dir_mean": 0.5226, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.027374, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\rank_pct_h24_r1_el_09.S.npz --out reports\g5-target-20261230-scores\rank_pct_h24_r1_el_09-20261230

