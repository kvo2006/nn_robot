# G5 судья-харнесс — канон-книга judge v5 на dividend-adjusted (мультипликативной) цене
score `reports\g5-r1r2-20261230-scores\r1_ridge_a10.S.npz` (key-форма, sha `6363747b27d7…`, shape [20087, 153], n_finite 666379, CS mean -0.0) · payload `76d9e6674e…` · CPU · n_test=0 · CFG {"k": 4, "q": 0.85, "dec": 0.65, "floor": -0.02, "mask": "both", "k_sl": 2.0} · shortable 73 · маска G3 (87 слотов)

**Книга (adjusted, judge v5 risk_cap_nav=True): mean 0.23 %/мес · r_w 30.46 бп · T 1.375 · c 13.74 бп · Ω 7.3 % · maxDD -20.42 · n 532**

| mean %/мес | p5 | worst | maxDD % | n | T | cost %/мес | c бп | r_w бп | Ω % | EV бп |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.23 | -2.44 | -3.05 | -20.42 | 532 | 1.375 | 0.189 | 13.74 | 30.46 | 7.3 | 6.525 |

## По-годовая (mean %/мес, r_w бп/сделку; справка ADR-0067 §4)
| год | n | n_мес | mean %/мес | T | r_w бп | r_net бп |
|---|---:|---:|---:|---:|---:|---:|
| 2019 | 76 | 8 | -0.661 | 1.661 | -26.09 | -24.8 |
| 2020 | 174 | 12 | 0.061 | 2.727 | 15.98 | 1.8 |
| 2021 | 195 | 12 | 2.31 | 2.994 | 90.9 | 57.1 |
| 2022 | 41 | 12 | -0.275 | 0.63 | -29.89 | -55.1 |
| 2023 | 46 | 12 | -0.279 | 0.794 | -21.32 | -30.1 |
| 2024 | 0 | 12 | 0.0 | 0.0 | None | None |
| 2025 | 0 | 4 | 0.0 | 0.0 | None | None |
| ALL | 532 | 72 | 0.23 | 1.375 | 30.46 | 11.1 |

## EV@top-k (k=5/H=8/cost 14.5 бп RT)
- **6.525 бп/сделку** · n_bets 24685 · hit 0.4715 · prec@k 0.3006
- по-годовая `{"2019": -0.0, "2020": -10.0, "2021": 30.0, "2022": 0.0, "2023": 20.0}`

## IC/AUC (справка, не гейт)
- `{"horizon_h": 8, "min_names": 20, "n_slots_ic": 948, "ic_spearman_mean": 0.0243, "ic_spearman_se": 0.0076, "n_slots_auc": 932, "auc_dir_mean": 0.5091, "note": "справка (не гейт): IC — средний Spearman G↔fwd-H по слотам; AUC — направленность (Mann-Whitney, P(выше score при fwd>0))"}`

## Аудит
- `{"git_sha": "a4c7760c599bf44d2fbae8211d65446f668969c4", "script_sha256": "cc970a6b48c211f66ae37965eaf57319141a907855fc6565af43eb4bda9af604", "judge_sha256": "2d37b938c1c39b2c7c14bc7baa4458dddc04ce5390c24469dd525d06bde4b207", "n_test_read": 0, "panel_max_date": "2025-04-23", "thr_q85": 0.00366, "n_test": 0, "mask_entry_violations": 0, "seed": 20261230}`

Воспроизведение:
    .\scripts\run.ps1 scripts\diag\g5_judge_20261230.py --score reports\g5-r1r2-20261230-scores\r1_ridge_a10.S.npz --out reports\g5-r1r2-20261230-scores\r1_ridge_a10-20261230

