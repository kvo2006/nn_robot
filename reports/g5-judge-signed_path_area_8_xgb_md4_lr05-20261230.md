# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-target-20261230-scores\signed_path_area_8_xgb_md4_lr05.S.npz` (key-форма, sha `e994f73731ac…`, shape [20087, 153], n_finite 1129180, CS mean 0.0) · payload `5accc03e7a…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.076 %/мес · r_w 18.75 бп · T 1.813 · c 14.56 бп · Ω 4.5 % · maxDD -18.86 · n 596**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.076 | -2.69 | -3.11 | -18.86 | 596 | 1.813 | 0.264 | 14.56 | 18.75 | 4.5 | 1.723 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 0 | 8 | 0.0 | 0.0 | None | None |
| 2020 | 96 | 12 | -0.649 | 1.757 | -22.39 | -24.2 |
| 2021 | 230 | 12 | 1.125 | 3.99 | 42.75 | 33.2 |
| 2022 | 11 | 12 | -0.5 | 0.203 | -232.13 | -233.9 |
| 2023 | 135 | 12 | 0.598 | 2.576 | 37.77 | 22.8 |
| 2024 | 108 | 12 | -0.34 | 2.028 | -2.2 | -9.7 |
| 2025 | 16 | 4 | 0.658 | 0.974 | 82.11 | 72.1 |
| ALL | 596 | 72 | 0.076 | 1.813 | 18.75 | 10.0 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **1.723 бп/сделку** · n_bets 31064 · hit 0.4656 · prec@k 0.2804
- по-годовая `{"2020": -10.0, "2021": 20.0, "2022": -60.0, "2023": 10.0, "2024": 0.0, "2025": 10.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 1790, "ic_spearman_mean": 0.0132, "ic_spearman_se": 0.0051, "n_slots_auc": 1748, "auc_dir_mean": 0.5067, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "74b9368622ad987d761141e597a5d4e7a37a6d6b", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.006507, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-target-20261230-scores\signed_path_area_8_xgb_md4_lr05.S.npz --out reports\g5-target-20261230-scores\signed_path_area_8_xgb_md4_lr05-20261230

