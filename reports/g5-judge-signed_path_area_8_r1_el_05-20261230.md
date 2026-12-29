# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\signed_path_area_8_r1_el_05.S.npz` (key-форма, sha `663a93c62c1b…`, shape [20087, 153], n_finite 1129180, CS mean -0.0) · payload `27daf4f53a…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean -0.023 %/мес · r_w 12.88 бп · T 1.39 · c 14.53 бп · Ω 3.09 % · maxDD -15.35 · n 550**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -0.023 | -2.45 | -2.93 | -15.35 | 550 | 1.39 | 0.202 | 14.53 | 12.88 | 3.09 | 3.931 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 42 | 8 | -0.654 | 0.895 | -58.59 | -25.8 |
| 2020 | 198 | 12 | -0.379 | 2.748 | 0.74 | 13.7 |
| 2021 | 187 | 12 | 0.612 | 2.862 | 35.92 | 20.0 |
| 2022 | 38 | 12 | -0.087 | 0.593 | -0.06 | 27.6 |
| 2023 | 61 | 12 | -0.309 | 1.111 | -13.26 | -26.0 |
| 2024 | 12 | 12 | 0.119 | 0.195 | 75.92 | 170.2 |
| 2025 | 12 | 4 | 1.019 | 0.702 | 159.63 | 124.2 |
| ALL | 550 | 72 | -0.023 | 1.39 | 12.88 | 15.2 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **3.931 бп/сделку** · n_bets 27399 · hit 0.4813 · prec@k 0.3085
- по-годовая `{"2019": 20.0, "2020": -0.0, "2021": 20.0, "2022": -20.0, "2023": 20.0, "2024": 0.0, "2025": -10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 958, "ic_spearman_mean": 0.0256, "ic_spearman_se": 0.0082, "n_slots_auc": 939, "auc_dir_mean": 0.5108, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.022366, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\signed_path_area_8_r1_el_05.S.npz --out reports\g5-target-20261230-scores\signed_path_area_8_r1_el_05-20261230

